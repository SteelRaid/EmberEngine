"""Wave34: agent_runtime mounted on server (MCP/REST/WS dispatch) +
lazy __init__ export + GPT-roadmap audit update.

Real sockets for REST/MCP-HTTP; WS agent tool + agent.tool event push covered with the raw
RFC6455 client from proof_wave26_server.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/

from ashen_easy.agent_runtime import AgentPolicy, AgentSession, roadmap_audit  # noqa: E402
from ashen_easy.server import (  # noqa: E402
    AGENT_TOOL_NAMES, TOOLS, EmberCore, EmberServer, all_tools, call_tool,
    mcp_handle)


class TestInitExport(unittest.TestCase):
    def test_lazy_export_fresh_interpreter(self):
        code = (
            "import sys, ashen_easy\n"
            "assert 'ashen_easy.agent_runtime' not in sys.modules, "
            "'import ashen_easy must stay lazy'\n"
            "assert ashen_easy.AgentSession is "
            "ashen_easy.agent_runtime.AgentSession\n"
            "from ashen_easy import (AgentPolicy, AgentRuntimeError,\n"
            "    roadmap_audit, verify_transcript)\n"
            "assert 'agent_runtime' in ashen_easy.__all__\n"
            "assert 'AgentSession' in dir(ashen_easy)\n"
            "print('lazy export ok')\n")
        env = dict(os.environ,
                   PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        out = subprocess.run([sys.executable, "-c", code], env=env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("lazy export ok", out.stdout)


class TestMountRegistry(unittest.TestCase):
    def test_agent_names_match_live_session_no_drift(self):
        live = {f"ember_agent_{t['name']}"
                for t in AgentSession().mcp_tools()}
        self.assertEqual(set(AGENT_TOOL_NAMES),
                         live | {"ember_agent_run_goal",
                                 "ember_agent_reset"})
        tools = all_tools()
        self.assertEqual(len(tools), len(TOOLS) + len(AGENT_TOOL_NAMES))
        for t in tools:
            self.assertEqual(t["inputSchema"]["type"], "object", t["name"])
            # No client filesystem path anywhere on the agent surface.
            if t["name"].startswith("ember_agent_"):
                self.assertNotIn(
                    "path", t["inputSchema"].get("properties", {}),
                    t["name"])


class TestMountDispatch(unittest.TestCase):
    def test_stateful_say_inspect_query_memory(self):
        core = EmberCore()
        out, _ = call_tool(core, "ember_agent_say",
                           {"text": "add 3 red cubes in a row; sunset light"})
        self.assertTrue(out["ok"], out)
        seen, _ = call_tool(core, "ember_agent_inspect_scene", {})
        self.assertEqual(seen["result"]["object_count"], 3)
        q, _ = call_tool(core, "ember_agent_query_scene",
                         {"query": "shape=cube color=red"})
        self.assertEqual(q["result"]["match_count"], 3)
        bad, _ = call_tool(core, "ember_agent_say",
                           {"text": "frobnicate the wizzle"})
        self.assertFalse(bad["ok"])               # structured, no crash
        self.assertTrue(bad["rolled_back"])       # session.say semantics
        seen, _ = call_tool(core, "ember_agent_inspect_scene", {})
        self.assertEqual(seen["result"]["object_count"], 3)
        call_tool(core, "ember_agent_remember_fact",
                  {"key": "hero", "value": "gold temple"})
        hits, _ = call_tool(core, "ember_agent_memory_recall",
                            {"query": "temple"})
        self.assertTrue(hits["ok"] and hits["result"]["hits"], hits)
        kinds = [e["kind"] for e in core.events_since(0)]
        self.assertIn("agent.tool", kinds)

    def test_run_goal_visual_render_and_path_stripping(self):
        core = EmberCore()
        with tempfile.TemporaryDirectory() as tmp:
            evil = os.path.join(tmp, "evil.png")
            goal, _ = call_tool(core, "ember_agent_run_goal", {
                "goal": "sunset mein ek mandir banao",
                "target": {"brightness": [0.1, 0.95], "min_objects": 1},
                "width": 160, "height": 90, "auto_fix": True,
                "render_path": evil})
            self.assertTrue(goal["ok"], goal["errors"])
            self.assertGreaterEqual(goal["inspect"]["object_count"], 5)
            self.assertTrue(goal["visual"]["verdict"]["ok"])
            self.assertTrue(AgentSession.replay(goal["record"])["matches"])
            vis, _ = call_tool(core, "ember_agent_visual_check",
                               {"path": evil, "width": 160, "height": 90})
            self.assertTrue(vis["ok"], vis)
            meta, png = call_tool(core, "ember_agent_render",
                                  {"path": evil, "width": 160, "height": 90})
            self.assertTrue(meta["ok"], meta)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(meta["bytes"], len(png))
            self.assertFalse(os.path.exists(evil),
                             "client path must never be written")

    def test_reset_and_unknown_and_policy(self):
        core = EmberCore()
        call_tool(core, "ember_agent_say", {"text": "add a gold sphere"})
        out, _ = call_tool(core, "ember_agent_reset", {})
        self.assertTrue(out["ok"] and out["object_count"] == 0)
        seen, _ = call_tool(core, "ember_agent_inspect_scene", {})
        self.assertEqual(seen["result"]["object_count"], 0)
        with self.assertRaises(KeyError):
            call_tool(core, "ember_agent_nope", {})

        ro = EmberCore(agent_policy=AgentPolicy(
            allow_mutation=False, allow_render=False,
            allow_memory_write=False))
        denied, _ = call_tool(ro, "ember_agent_say",
                              {"text": "add a cube"})
        self.assertFalse(denied["ok"])
        denied, _ = call_tool(ro, "ember_agent_add_object",
                              {"shape": "cube"})
        self.assertEqual(denied["error"]["code"], "E_POLICY")
        denied, png = call_tool(ro, "ember_agent_render", {})
        self.assertFalse(denied["ok"])
        self.assertIsNone(png)
        seen, _ = call_tool(ro, "ember_agent_inspect_scene", {})
        self.assertTrue(seen["ok"])
        self.assertEqual(seen["result"]["object_count"], 0)

    def test_mcp_list_call_and_is_error(self):
        core = EmberCore()
        listed = mcp_handle(core, {"jsonrpc": "2.0", "id": 1,
                                   "method": "tools/list"})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertTrue(set(AGENT_TOOL_NAMES) <= names)
        self.assertEqual(len(names), len(TOOLS) + len(AGENT_TOOL_NAMES))
        call = mcp_handle(core, {"jsonrpc": "2.0", "id": 2,
                                 "method": "tools/call", "params": {
                                     "name": "ember_agent_say",
                                     "arguments": {
                                         "text": "add a gold sphere"}}})
        self.assertFalse(call["result"]["isError"])
        self.assertTrue(call["result"]["structuredContent"]["ok"])
        bad = mcp_handle(core, {"jsonrpc": "2.0", "id": 3,
                                "method": "tools/call", "params": {
                                    "name": "ember_agent_say",
                                    "arguments": {
                                        "text": "frobnicate the wizzle"}}})
        self.assertTrue(bad["result"]["isError"])


class TestHttpMount(unittest.TestCase):
    def test_rest_and_mcp_over_real_http(self):
        srv = EmberServer(host="127.0.0.1", port=0, token="t34").start()
        try:
            def http(method, path, body=None, token="t34"):
                req = urllib.request.Request(
                    srv.url + path, method=method,
                    data=json.dumps(body).encode() if body is not None
                    else None,
                    headers={"Content-Type": "application/json",
                             **({"Authorization": f"Bearer {token}"}
                                if token else {})})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        return r.status, json.loads(r.read() or b"{}")
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read() or b"{}")

            code, health = http("GET", "/health", token=None)
            self.assertEqual(code, 200)
            self.assertEqual(health["tools"],
                             len(TOOLS) + len(AGENT_TOOL_NAMES))
            self.assertEqual(health["agent_tools"], len(AGENT_TOOL_NAMES))
            code, _ = http("POST", "/api/v1/agent/say",
                           {"text": "add a cube"}, token=None)
            self.assertEqual(code, 401)
            code, out = http("POST", "/api/v1/agent/say",
                             {"text": "add 2 blue spheres"})
            self.assertEqual(code, 200)
            self.assertTrue(out["ok"], out)
            code, seen = http("POST", "/api/v1/agent/inspect_scene", {})
            self.assertEqual(seen["result"]["object_count"], 2)
            code, rpc = http("POST", "/mcp", {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "ember_agent_query_scene",
                           "arguments": {"query": "shape=sphere"}}})
            self.assertEqual(code, 200)
            self.assertFalse(rpc["result"]["isError"])
            self.assertEqual(
                rpc["result"]["structuredContent"]["result"]["match_count"],
                2)
            code, tools = http("GET", "/api/v1/tools")
            self.assertEqual(len(tools["tools"]),
                             len(TOOLS) + len(AGENT_TOOL_NAMES))
        finally:
            srv.stop()


class TestWebSocketMount(unittest.TestCase):
    def test_agent_tool_and_event_over_ws(self):
        from ashen_easy.proof_wave26_server import WS
        srv = EmberServer(host="127.0.0.1", port=0, token="t26").start()
        try:
            ws = WS(srv.host, srv.port)
            hello, _ = ws.recv_json("hello")
            self.assertIn("agent", hello["topics"])
            ws.send({"type": "subscribe", "topics": ["agent"]})
            ws.recv_json("subscribed")
            ws.send({"type": "tool", "name": "ember_agent_say",
                     "arguments": {"text": "add a gold sphere"}})
            msg, seen = ws.recv_json("tool_result")
            self.assertTrue(msg["result"]["ok"], msg)
            self.assertIn("agent.tool",
                          [m["event"]["kind"] for m in seen
                           if m.get("type") == "event"])
            ws.send({"type": "tool", "name": "ember_agent_inspect_scene",
                     "arguments": {}})
            msg, _ = ws.recv_json("tool_result")
            self.assertEqual(msg["result"]["result"]["object_count"], 1)
            ws.sock.close()
        finally:
            srv.stop()


class TestAuditUpdate(unittest.TestCase):
    def test_gpt_roadmap_counts_after_mount(self):
        audit = roadmap_audit()
        by = {r["area"]: r for r in audit["areas"]}
        self.assertEqual(audit["counts"],
                         {"present": 16, "partial": 1, "missing": 0})
        self.assertEqual(by["mcp_rest_websocket"]["status"], "present")
        self.assertEqual(by["unified_agent_loop"]["status"], "present")
        # The one partial stays partial, with the gap named.
        self.assertEqual(by["visual_understanding"]["status"], "partial")
        self.assertIn("semantic", by["visual_understanding"]["gap"])
        self.assertTrue({"ember_agent_say", "ember_agent_run_goal",
                         "ember_agent_visual_check",
                         "ember_agent_memory_recall"}
                        <= set(audit["ai_tools_on_server"]))


if __name__ == "__main__":
    unittest.main()
