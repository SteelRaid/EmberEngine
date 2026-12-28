"""Wave38 agent_runtime GPT-roadmap: exercised audit, export_scene
tool + run_goal export tail, colors_present target, lesson replay,
server export/state round-trip."""
import base64
import copy
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/

from ashen_easy import server as srv  # noqa: E402
from ashen_easy.agent_runtime import (  # noqa: E402
    AgentPolicy, AgentSession, roadmap_audit)
from ashen_easy.ai_native import analyze_frame, compare_to_target  # noqa: E402
from ashen_easy.formats import load_model_bytes  # noqa: E402


class TestExercisedAudit(unittest.TestCase):
    def test_every_area_exercised(self):
        audit = roadmap_audit()
        self.assertEqual(audit["counts"],
                         {"present": 16, "partial": 1, "missing": 0})
        self.assertTrue(all(r["exercised"] for r in audit["areas"]),
                        audit["areas"])
        by = {r["area"]: r for r in audit["areas"]}
        self.assertEqual(by["visual_understanding"]["status"], "partial")
        self.assertIn("ember_agent_export_scene",
                      audit["ai_tools_on_server"])
        self.assertIn("ember_agent_export_state",
                      audit["ai_tools_on_server"])


class TestExport(unittest.TestCase):
    def test_export_glb_reload_and_gates(self):
        s = AgentSession()
        self.assertTrue(s.say("add two teal cones and a gold sphere")["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scene.glb")
            out = s.call_tool("export_scene", {"path": path})
            self.assertTrue(out["ok"], out)
            res = out["result"]
            data = Path(path).read_bytes()
            self.assertEqual(len(data), res["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(),
                             res["sha256"])
            model = load_model_bytes(data, "glb")
            self.assertEqual(model.face_count, res["faces"])
            self.assertEqual(model.vertex_count, res["vertices"])
            self.assertEqual(res["items"], 3)
        denied = AgentSession(policy=AgentPolicy(allow_export=False))
        denied.say("add a red cube")
        self.assertEqual(
            denied.call_tool("export_scene", {})["error"]["code"],
            "E_POLICY")
        self.assertEqual(
            AgentSession().call_tool("export_scene", {})["error"]["code"],
            "E_EXPORT_EMPTY")
        capped = AgentSession(policy=AgentPolicy(max_export_bytes=1024))
        capped.say("add a gold sphere")
        self.assertEqual(
            capped.call_tool("export_scene", {})["error"]["code"],
            "E_EXPORT_CAP")

    def test_run_goal_export_tail_and_replay_sha(self):
        s = AgentSession()
        with tempfile.TemporaryDirectory() as tmp:
            out = s.run_goal("add two red cubes in a row",
                             verify_render=False,
                             export_path=os.path.join(tmp, "out.glb"))
            self.assertTrue(out["ok"], out["errors"])
            self.assertEqual(out["export"]["format"], "glb")
            replay = AgentSession.replay(out["record"])
            self.assertTrue(replay["matches"], replay)
            self.assertIs(replay["export_matches"], True)


class TestVisualAndLessons(unittest.TestCase):
    def test_colors_present_target(self):
        frame = [[(200, 30, 30)] * 8 for _ in range(4)] + \
                [[(20, 20, 60)] * 8 for _ in range(4)]
        a = analyze_frame(frame)
        self.assertTrue(compare_to_target(
            a, {"colors_present": ["red"]})["ok"])
        miss = compare_to_target(a, {"colors_present": ["green"]})
        self.assertFalse(miss["ok"])
        self.assertEqual(miss["checks"][0]["target"]["missing"],
                         ["green"])

    def test_lesson_recovery_replays(self):
        spec = {"lighting": "morning", "camera": "hero",
                "items": [{"shape": "sphere", "color": "xyzzy",
                           "at": [0, 0, 0]}]}
        s = AgentSession(spec=copy.deepcopy(spec))
        s.memory.record_lesson("typo:xyzzy", {"to": "red"})
        out = s.run_goal("add a gold sphere", verify_render=False)
        self.assertTrue(out["ok"], out["errors"])
        self.assertTrue(out["recovered"])
        self.assertTrue(AgentSession.replay(out["record"])["matches"])


class TestServerExportState(unittest.TestCase):
    def test_export_base64_and_state_round_trip(self):
        core = srv.EmberCore()
        srv.call_tool(core, "ember_agent_say",
                      {"text": "add a teal cone"})
        exp, _ = srv.call_tool(core, "ember_agent_export_scene",
                               {"format": "glb", "path": "/tmp/evil.glb"})
        self.assertTrue(exp["ok"], exp)
        self.assertIsNone(exp["path"])
        data = base64.b64decode(exp["base64"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), exp["sha256"])
        state, _ = srv.call_tool(core, "ember_agent_export_state", {})
        srv.call_tool(core, "ember_agent_reset", {})
        imp, _ = srv.call_tool(core, "ember_agent_import_state",
                               {"state": state["state"]})
        self.assertTrue(imp["ok"], imp)
        self.assertEqual(imp["object_count"], 1)
        tampered = copy.deepcopy(state["state"])
        tampered["tool_calls"] = 999
        bad, _ = srv.call_tool(core, "ember_agent_import_state",
                               {"state": tampered})
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "E_STATE")
        # Session survived the rejected import.
        seen, _ = srv.call_tool(core, "ember_agent_inspect_scene", {})
        self.assertEqual(seen["result"]["object_count"], 1)


if __name__ == "__main__":
    unittest.main()
