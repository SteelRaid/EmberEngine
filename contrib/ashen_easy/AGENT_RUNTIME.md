# EmberEngine agent runtime — the closed AI loop

Wave33, server-mounted wave34. The AI-native pieces already existed as isolated modules
(`ai_language`, `ai_native`, `ai_director`, `ai_twin`, `infra`, `server`,
`plugins`, `api_stability`, `reliability`); `agent_runtime.AgentSession`
wires them into one loop an external agent can actually drive:
**plan → gated tool calls → structured inspect/check → real render →
measured visual verdict → self-correction → memory**, with a
hash-chained, replayable transcript. No LLM or vision model is bundled
or called — parsing is the `ai_language` grammar and visual
understanding is `ai_native`'s classical frame measurement.

Run from repo root with `PYTHONPATH=contrib`. Every `python` block on
this page is executed by `tests/test_wave33_agent_runtime.py`.

## 1. One goal, end to end

```python
import os, tempfile
from ashen_easy.agent_runtime import AgentSession, verify_transcript

with tempfile.TemporaryDirectory() as tmp:
    shot = os.path.join(tmp, "shot.png")
    s = AgentSession(memory_path=os.path.join(tmp, "mem.json"))
    out = s.run_goal("sunset mein ek mandir banao",
                     target={"brightness": (0.1, 0.95), "min_objects": 1},
                     render_path=shot, auto_fix=True)
    assert out["ok"], out["errors"]
    assert out["inspect"]["object_count"] >= 5     # structured inspect
    assert out["visual"]["verdict"]["ok"]          # measured, not claimed
    assert os.path.getsize(shot) > 1000            # a real PNG render
    assert verify_transcript(out["record"])["ok"]  # hash chain intact
    replay = AgentSession.replay(out["record"])    # deterministic re-run
    assert replay["matches"] and replay["ok"]
    print(out["inspect"]["object_count"], "objects,",
          out["tool_calls"], "tool calls, brightness",
          out["visual"]["analysis"]["brightness"])
```

A failed step or unparseable command rolls the scene back to the exact
pre-run snapshot and returns structured errors — never a half-built
scene and never an exception:

```python
from ashen_easy.agent_runtime import AgentSession

s = AgentSession()
assert s.say("add 3 red cubes in a row; sunset light")["ok"]
q = s.call_tool("query_scene", {"query": "shape=cube color=red"})
assert q["result"]["match_count"] == 3
before = s.spec()
bad = s.say("frobnicate the wizzle")
assert not bad["ok"] and bad["rolled_back"] and s.spec() == before
print("rollback ok,", len(s.scene.items), "objects kept")
```

## 2. Policy gate: budget, permissions, caps

Every tool invocation — including direct `session.registry.call(...)` —
goes through `AgentPolicy`. Denials are structured results.

```python
from ashen_easy.agent_runtime import AgentPolicy, AgentSession

ro = AgentSession(policy=AgentPolicy(allow_mutation=False,
                                     allow_render=False,
                                     allow_memory_write=False))
for name, args in (("add_object", {"shape": "cube"}),
                   ("visual_check", {}),
                   ("remember_fact", {"key": "k", "value": "v"})):
    out = ro.call_tool(name, args)
    assert not out["ok"] and out["error"]["code"] == "E_POLICY"
assert ro.call_tool("inspect_scene", {})["ok"]     # reads still work
assert len(ro.scene.items) == 0                    # nothing slipped in

capped = AgentSession(policy=AgentPolicy(max_objects=2, max_tool_calls=8))
out = capped.call_tool("add_object", {"shape": "cube", "count": 3})
assert out["error"]["code"] == "E_OBJECT_CAP"
assert len(capped.scene.items) == 0                # rolled back
print("policy gate ok")
```

## 3. Tool surfaces for external agents

The same session exports MCP `tools/list` / `tools/call` payloads plus
OpenAI and Anthropic tool formats. Since wave34 `server.py` mounts the
whole loop (next section), so `roadmap_audit()` reports
`mcp_rest_websocket` present — it probe-calls the server dispatch
instead of trusting the tool list. The one remaining partial is
`visual_understanding`: measured classical-CV metrics, no semantic or
vision model, by design.

```python
import json
from ashen_easy.agent_runtime import AgentSession, roadmap_audit

s = AgentSession()
tools = {t["name"] for t in s.mcp_tools()}
assert {"say", "inspect_scene", "query_scene", "plan_goal",
        "visual_check", "memory_recall", "check_spec"} <= tools
result = s.mcp_call("say", {"text": "add a gold sphere"})
assert not result["isError"]
assert json.loads(result["content"][0]["text"])["ok"]
assert len(s.to_openai_tools()) == len(s.to_anthropic_tools()) == len(tools)

audit = roadmap_audit()
print(audit["counts"],
      [r["area"] for r in audit["areas"] if r["status"] != "present"])
assert audit["counts"]["missing"] == 0
```

## 4. Mounted on the server (MCP + REST + WebSocket)

`EmberServer`/`EmberCore` hold one stateful, in-memory, policy-gated
`AgentSession` (created lazily; render capped at the server's 320x180;
client-supplied filesystem paths are stripped — `ember_agent_render`
returns PNG bytes like `ember_render`). Every session tool is exposed
as `ember_agent_<tool>`, plus `ember_agent_run_goal` (the unified
loop) and `ember_agent_reset`, identically over MCP `tools/call`,
REST `POST /api/v1/agent/<tool>` and WebSocket `{"type":"tool",...}`
(agent activity also pushes `agent.tool`/`agent.reset` events).
`ashen_easy` re-exports `AgentSession`/`AgentPolicy`/`roadmap_audit`/
`verify_transcript` lazily, so `import ashen_easy` still loads nothing.

```python
import json
from ashen_easy import AgentSession, roadmap_audit  # lazy __init__ export
from ashen_easy.server import EmberCore, all_tools, call_tool, mcp_handle

core = EmberCore()
names = {t["name"] for t in all_tools()}
assert {"ember_agent_say", "ember_agent_inspect_scene",
        "ember_agent_run_goal", "ember_agent_visual_check",
        "ember_agent_reset"} <= names

out, _ = call_tool(core, "ember_agent_say",
                   {"text": "add 3 red cubes in a row; sunset light"})
assert out["ok"]
seen, _ = call_tool(core, "ember_agent_inspect_scene", {})
assert seen["result"]["object_count"] == 3      # state persists

rpc = mcp_handle(core, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": "ember_agent_query_scene",
                                   "arguments": {
                                       "query": "shape=cube color=red"}}})
assert not rpc["result"]["isError"]
assert rpc["result"]["structuredContent"]["result"]["match_count"] == 3

goal, _ = call_tool(core, "ember_agent_run_goal",
                    {"goal": "sunset mein ek mandir banao",
                     "target": {"brightness": [0.1, 0.95], "min_objects": 1},
                     "width": 160, "height": 90, "auto_fix": True})
assert goal["ok"], goal["errors"]
assert AgentSession.replay(goal["record"])["matches"]

audit = roadmap_audit()
assert audit["counts"] == {"present": 16, "partial": 1, "missing": 0}
print(len(names), "server tools,", goal["inspect"]["object_count"],
      "objects after run_goal, audit", audit["counts"])
```
