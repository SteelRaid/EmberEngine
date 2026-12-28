"""Wave37 agent runtime: unseen prompt end-to-end, structured inspect
JSON, forced-error recovery, persistent state save/load repeat hash,
and the policy/atomicity/transcript holes found while verifying."""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/

from ashen_easy.agent_runtime import (  # noqa: E402
    AgentPolicy, AgentRuntimeError, AgentSession, verify_transcript)
from ashen_easy.ai_language import plan_goal, query_scene  # noqa: E402
from ashen_easy.ai_native import AgentMemory, MemoryError_  # noqa: E402

# Unseen prompt: not in AGENT_RUNTIME.md or any earlier test.
UNSEEN = ("overcast light mein saat teal shanku ghera mein lagao; "
          "beech mein ek bada sunehra gola rakho; camera upar se")


class TestUnseenPrompt(unittest.TestCase):
    def test_unseen_goal_inspect_json_and_visual(self):
        with tempfile.TemporaryDirectory() as tmp:
            shot = os.path.join(tmp, "shot.png")
            s = AgentSession(memory_path=os.path.join(tmp, "mem.json"))
            out = s.run_goal(UNSEEN,
                             target={"brightness": (0.05, 0.98),
                                     "min_objects": 1},
                             render_path=shot, auto_fix=True,
                             width=320, height=180)
            self.assertTrue(out["ok"], out["errors"])
            insp = json.loads(json.dumps(out["inspect"]))  # pure JSON
            self.assertEqual(insp["schema"], "ember.ai_language.inspect/1")
            self.assertEqual(insp["object_count"], 8)
            self.assertEqual(insp["counts"]["by_shape"],
                             {"cone": 7, "sphere": 1})
            self.assertEqual(insp["counts"]["by_color"],
                             {"teal": 7, "gold": 1})
            self.assertEqual((insp["lighting"], insp["camera"]),
                             ("overcast", "top"))
            self.assertIsNotNone(insp["bounds"])
            q = s.call_tool("query_scene",
                            {"query": "shape=cone color=teal"})
            self.assertEqual(q["result"]["match_count"], 7)
            self.assertTrue(out["visual"]["verdict"]["ok"])
            self.assertGreater(os.path.getsize(shot), 1000)
            self.assertTrue(verify_transcript(out["record"])["ok"])
            self.assertTrue(AgentSession.replay(out["record"])["matches"])


class TestForcedErrorRecovery(unittest.TestCase):
    def test_partial_unknown_clause_fails_and_rolls_back(self):
        s = AgentSession()
        out = s.run_goal("add 2 red cubes in a row; frobnicate the wizzle")
        self.assertFalse(out["ok"])
        self.assertEqual(out["errors"][0]["code"], "E_PLAN_PARTIAL")
        self.assertTrue(out["rolled_back"])
        self.assertEqual(out["inspect"]["object_count"], 0)

    def test_failed_say_via_call_tool_is_atomic(self):
        s = AgentSession()
        out = s.call_tool("say",
                          {"text": "add 2 red cubes; frobnicate the wizzle"})
        self.assertFalse(out["ok"])
        self.assertEqual(len(s.scene.items), 0)  # no partial scene

    def test_bad_spec_typos_auto_recovered_in_run_goal(self):
        spec = {"lighting": "sunsett", "camera": "hero",
                "items": [{"shape": "sphere", "color": "reed",
                           "at": [0, 0, 0]}]}
        s = AgentSession(spec=copy.deepcopy(spec))
        out = s.run_goal("add a gold sphere", verify_render=False)
        self.assertTrue(out["ok"], out["errors"])
        self.assertTrue(out["check"]["ok"])
        fixes = {(r["from"], r["to"]) for r in out["recovered"]}
        self.assertIn(("sunsett", "sunset"), fixes)
        self.assertIn(("reed", "red"), fixes)
        self.assertEqual(s.scene.lighting, "sunset")
        self.assertTrue(AgentSession.replay(out["record"])["matches"])

    def test_repair_tool_apply_is_mutation_gated(self):
        spec = {"lighting": "sunsett", "camera": "hero", "items": []}
        ro = AgentSession(spec=copy.deepcopy(spec),
                          policy=AgentPolicy(allow_mutation=False))
        out = ro.call_tool("repair_spec", {"apply": True})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"]["code"], "E_POLICY")
        self.assertEqual(ro.scene.lighting, "sunsett")
        rw = AgentSession(spec=copy.deepcopy(spec))
        out = rw.call_tool("repair_spec", {"apply": True})
        self.assertTrue(out["ok"], out)
        self.assertEqual(rw.scene.lighting, "sunset")

    def test_nested_render_cannot_bypass_render_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                s = AgentSession(policy=AgentPolicy(allow_render=False))
                self.assertTrue(s.say("add a red cube")["ok"])
                self.assertFalse(s.say("render photo banao")["ok"])
                out = s.call_tool("apply_op",
                                  {"op": {"op": "render",
                                          "path": "shot2.png"}})
                self.assertFalse(out["ok"])
                self.assertEqual(out["error"]["code"], "E_POLICY")
                self.assertFalse(os.path.exists("shot.png"))
                self.assertFalse(os.path.exists("shot2.png"))
            finally:
                os.chdir(cwd)

    def test_template_plan_does_not_swallow_extra_clauses(self):
        plan = plan_goal("subah ki light mein teen ped lagao aur "
                         "ek chhota safed dabba dayein rakho")
        shapes = [st["args"]["op"]["shape"] for st in plan["steps"]
                  if st["tool"] == "apply_op"
                  and st["args"]["op"]["op"] == "add"]
        self.assertEqual(shapes, ["tree", "box"])  # box not dropped
        temple = plan_goal("sunset mein ek mandir banao")
        self.assertEqual(temple["steps"][0]["args"]["shape"], "temple")

    def test_partial_memory_file_loads_wrong_type_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mem.json")
            Path(path).write_text('{"schema": 1}')
            self.assertEqual(AgentMemory(path).facts(), {})
            Path(path).write_text('{"schema": 1, "facts": []}')
            with self.assertRaises(MemoryError_):
                AgentMemory(path)

    def test_query_bad_numeric_filter_is_structured(self):
        s = AgentSession()
        s.say("add a red cube")
        with self.assertRaises(Exception) as ctx:
            query_scene(s.scene, {"min_height": "tall"})
        self.assertEqual(getattr(ctx.exception, "code", None), "E_QUERY")


class TestPersistentState(unittest.TestCase):
    def test_save_load_repeat_hash_and_continue(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = AgentSession(memory_path=os.path.join(tmp, "mem.json"))
            s.say("add 3 teal cones in a circle; sunset light")
            s.call_tool("remember_fact", {"key": "hero", "value": "cones"})
            state_path = os.path.join(tmp, "state.json")
            first = s.save_state(state_path)
            loaded = AgentSession.load_state(
                state_path, memory_path=os.path.join(tmp, "mem2.json"))
            second = loaded.save_state()
            self.assertEqual(first["state_hash"], second["state_hash"])
            self.assertEqual(loaded.spec(), s.spec())
            self.assertEqual(loaded.memory.facts(), {"hero": "cones"})
            self.assertEqual(loaded.tool_calls, s.tool_calls)
            self.assertTrue(verify_transcript(
                {"events": second["events"],
                 "transcript_hash": second["transcript_hash"]})["ok"])
            # Session continues from loaded state; hash then moves on.
            self.assertTrue(loaded.say("add a gold sphere")["ok"])
            self.assertNotEqual(loaded.save_state()["state_hash"],
                                first["state_hash"])

    def test_tampered_state_and_truncated_transcript_rejected(self):
        s = AgentSession()
        s.say("add a blue sphere")
        state = s.save_state()
        bad = copy.deepcopy(state)
        bad["spec"]["lighting"] = "noon"
        with self.assertRaises(AgentRuntimeError):
            AgentSession.load_state(bad)
        record = s.export_transcript()
        truncated = copy.deepcopy(record)
        truncated["events"] = truncated["events"][:-1]
        self.assertFalse(verify_transcript(truncated)["ok"])
        self.assertFalse(verify_transcript({})["ok"])
        self.assertFalse(verify_transcript({"events": [{"x": 1}]})["ok"])


if __name__ == "__main__":
    unittest.main()
