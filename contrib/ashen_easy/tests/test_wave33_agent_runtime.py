"""Wave33 agent_runtime: closed loop, policy gate, replay, MCP shape,
and every python block in AGENT_RUNTIME.md executed."""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/

from ashen_easy.agent_runtime import (  # noqa: E402
    AgentPolicy, AgentSession, roadmap_audit, verify_transcript)


class TestAudit(unittest.TestCase):
    def test_audit_is_live_and_honest(self):
        audit = roadmap_audit()
        by = {r["area"]: r for r in audit["areas"]}
        for area in ("natural_language", "structured_inspect", "planning",
                     "tool_calling", "agent_memory",
                     "self_correction", "scheduler_jobs", "plugin",
                     "sandbox", "deterministic", "phase5_production",
                     "phase6_production", "unified_agent_loop"):
            self.assertEqual(by[area]["status"], "present", by[area])
        # Wave34: server mounts the loop (audit probe-calls dispatch).
        self.assertEqual(by["mcp_rest_websocket"]["status"], "present")
        self.assertIn("ember_agent_say", audit["ai_tools_on_server"])
        self.assertIn("ember_agent_run_goal", audit["ai_tools_on_server"])
        # Still honest: measured metrics, no semantic/vision model.
        self.assertEqual(by["visual_understanding"]["status"], "partial")
        self.assertEqual(audit["counts"],
                         {"present": 16, "partial": 1, "missing": 0})
        self.assertEqual(audit["counts"]["missing"], 0)
        self.assertEqual(sum(audit["counts"].values()), len(audit["areas"]))


class TestClosedLoop(unittest.TestCase):
    def test_goal_render_measure_remember_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = os.path.join(tmp, "mem.json")
            shot = os.path.join(tmp, "shot.png")
            s = AgentSession(memory_path=mem)
            out = s.run_goal(
                "sunset mein ek mandir banao",
                target={"brightness": (0.1, 0.95), "min_objects": 1},
                render_path=shot, auto_fix=True)
            self.assertTrue(out["ok"], out["errors"])
            self.assertGreaterEqual(out["inspect"]["object_count"], 5)
            self.assertTrue(out["check"]["ok"])
            self.assertTrue(out["visual"]["verdict"]["ok"])
            self.assertGreater(os.path.getsize(shot), 1000)
            self.assertTrue(all(st["ok"] for st in out["steps"]))
            json.dumps(out["record"])  # fully JSON-serialisable record
            self.assertTrue(verify_transcript(out["record"])["ok"])
            replay = AgentSession.replay(out["record"])
            self.assertTrue(replay["matches"], replay)
            self.assertTrue(replay["ok"], replay)
            # Memory survives into a fresh session on the same file.
            s2 = AgentSession(memory_path=mem)
            self.assertEqual(s2.memory.recall_fact("last_goal"),
                             "sunset mein ek mandir banao")
            hits = s2.call_tool("memory_recall", {"query": "mandir"})
            self.assertTrue(hits["ok"] and hits["result"]["hits"])

    def test_auto_fix_loop_actually_runs_and_syncs_back(self):
        # Unreachable brightness: the loop must still iterate the real
        # render->measure->fix cycle, sync the changed lighting into
        # the session scene, and report failure honestly (not ok=True).
        # (0.5, 0.95) became reachable when auto-fix/lighting improved
        # (wave37: ok=True in 2 iters), so the unreachable band is now
        # (0.9, 0.95) -- verified ok=False, 3 iters, E_VISUAL.
        s = AgentSession()
        out = s.run_goal("sunset mein ek mandir banao",
                         target={"brightness": (0.9, 0.95),
                                 "min_objects": 1},
                         verify_render=True, auto_fix=True,
                         max_fix_iters=3, width=160, height=90)
        self.assertFalse(out["ok"])
        fix = out["visual"]["auto_fix"]
        self.assertGreaterEqual(fix["iterations"], 2)
        self.assertNotEqual(fix["final_lighting"], "sunset")
        self.assertEqual(s.scene.lighting, fix["final_lighting"])
        self.assertEqual(out["errors"][0]["code"], "E_VISUAL")

    def test_say_query_and_structured_errors(self):
        s = AgentSession()
        out = s.say("add 3 red cubes in a row; sunset light")
        self.assertTrue(out["ok"], out)
        q = s.call_tool("query_scene", {"query": "shape=cube color=red"})
        self.assertEqual(q["result"]["match_count"], 3)
        bad = s.call_tool("no_such_tool", {})
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"]["code"], "E_TOOL")
        bad_args = s.call_tool("add_object", {"shape": "pyramid"})
        self.assertFalse(bad_args["ok"])  # enum validation, no crash

    def test_failed_say_rolls_back(self):
        s = AgentSession()
        self.assertTrue(s.say("add a red cube")["ok"])
        before = s.spec()
        out = s.say("frobnicate the wizzle")
        self.assertFalse(out["ok"])
        self.assertTrue(out["rolled_back"])
        self.assertEqual(s.spec(), before)

    def test_unplannable_goal_rolls_back_and_reports(self):
        s = AgentSession()
        out = s.run_goal("frobnicate the wizzle")
        self.assertFalse(out["ok"])
        self.assertEqual(out["inspect"]["object_count"], 0)
        self.assertTrue(out["errors"])


class TestPolicyGate(unittest.TestCase):
    def test_mutation_render_memory_denied_everywhere(self):
        s = AgentSession(policy=AgentPolicy(allow_mutation=False,
                                            allow_render=False,
                                            allow_memory_write=False))
        for name, args in (("add_object", {"shape": "cube"}),
                           ("say", {"text": "add a cube"}),
                           ("render", {"path": "x.png"}),
                           ("visual_check", {}),
                           ("remember_fact", {"key": "k", "value": "v"})):
            out = s.call_tool(name, args)
            self.assertFalse(out["ok"], name)
            self.assertEqual(out["error"]["code"], "E_POLICY", name)
        # Direct registry access cannot bypass the gate.
        direct = s.registry.call("add_object", {"shape": "cube"})
        self.assertFalse(direct["ok"])
        self.assertEqual(len(s.scene.items), 0)
        # Reads still work under a read-only policy.
        self.assertTrue(s.call_tool("inspect_scene", {})["ok"])

    def test_budget_and_object_cap(self):
        s = AgentSession(policy=AgentPolicy(max_tool_calls=2))
        self.assertTrue(s.call_tool("inspect_scene", {})["ok"])
        self.assertTrue(s.call_tool("inspect_scene", {})["ok"])
        out = s.call_tool("inspect_scene", {})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"]["code"], "E_BUDGET")

        capped = AgentSession(policy=AgentPolicy(max_objects=2))
        out = capped.call_tool("add_object",
                               {"shape": "cube", "count": 3})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"]["code"], "E_OBJECT_CAP")
        self.assertEqual(len(capped.scene.items), 0)  # rolled back

    def test_transcript_tamper_detected(self):
        s = AgentSession()
        s.say("add a blue sphere")
        record = s.export_transcript()
        self.assertTrue(verify_transcript(record)["ok"])
        record["events"][1]["payload"]["tool"] = "clear"
        self.assertFalse(verify_transcript(record)["ok"])


class TestMcpShape(unittest.TestCase):
    def test_mcp_tools_and_call(self):
        s = AgentSession()
        tools = {t["name"]: t for t in s.mcp_tools()}
        for name in ("say", "inspect_scene", "query_scene", "plan_goal",
                     "visual_check", "memory_recall", "check_spec",
                     "roadmap_audit"):
            self.assertIn(name, tools)
            self.assertEqual(tools[name]["inputSchema"]["type"], "object")
        result = s.mcp_call("say", {"text": "add a gold sphere"})
        self.assertFalse(result["isError"])
        payload = json.loads(result["content"][0]["text"])
        self.assertTrue(payload["ok"])
        self.assertEqual(len(s.to_openai_tools()), len(tools))
        self.assertEqual(len(s.to_anthropic_tools()), len(tools))


class TestDocsExamples(unittest.TestCase):
    def test_agent_runtime_md_blocks_run(self):
        doc = Path(__file__).resolve().parents[1] / "AGENT_RUNTIME.md"
        blocks = re.findall(r"```python\n(.*?)```", doc.read_text(), re.S)
        self.assertGreaterEqual(len(blocks), 2)
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                for block in blocks:
                    exec(compile(block, "AGENT_RUNTIME.md", "exec"), {})
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
