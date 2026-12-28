"""Wave38 AGENT-RUNTIME-GPT-ROADMAP proof.

Unseen prompt -> plan -> render -> inspect -> visual verdict FAILS ->
auto-fix (lighting ladder) -> verdict passes -> export GLB -> replay
(re-export sha compared).  Plus exercised roadmap audit, server
export/state base64+JSON round-trip, lesson-based recovery replay.
Writes wave38_agent.json/.png/.glb beside this file.
Run: PYTHONPATH=contrib python3 <this>"""
import base64
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
from ashen_easy import server as srv  # noqa: E402
from ashen_easy.agent_runtime import (  # noqa: E402
    AgentPolicy, AgentSession, roadmap_audit, verify_transcript)
from ashen_easy.formats import load_model_bytes  # noqa: E402

HERE = Path(__file__).resolve().parent
UNSEEN = ("paanch narangi shanku ghera mein lagao; beech mein ek bada "
          "baingani gola rakho; camera upar se")


def main():
    t0 = time.time()
    proof = {"wave": 38, "area": "agent_runtime_gpt_roadmap",
             "unseen_prompt": UNSEEN}
    with tempfile.TemporaryDirectory() as tmp:
        shot = str(HERE / "wave38_agent.png")
        glb = str(HERE / "wave38_agent.glb")
        s = AgentSession(memory_path=os.path.join(tmp, "mem.json"))
        # Brightness floor 0.31: morning measures ~0.303 (verdict
        # fails), auto-fix steps lighting up until it passes.
        out = s.run_goal(
            UNSEEN, target={"brightness": (0.31, 0.95), "min_objects": 1},
            render_path=shot, width=160, height=90, auto_fix=True,
            max_fix_iters=4, export_path=glb)
        assert out["ok"], out["errors"]
        assert out["visual"].get("auto_fix"), "self-fix did not run"
        assert out["visual"]["auto_fix"]["ok"], out["visual"]["auto_fix"]
        insp = out["inspect"]
        model = load_model_bytes(Path(glb).read_bytes(), "glb")
        replay = AgentSession.replay(out["record"])
        proof["e2e"] = {
            "ok": out["ok"], "plan_source": out["plan"]["source"],
            "plan_steps": [(st["tool"], st["ok"]) for st in out["steps"]],
            "object_count": insp["object_count"], "counts": insp["counts"],
            "lighting_after_fix": insp["lighting"],
            "camera": insp["camera"],
            "brightness_after_fix":
                out["visual"]["analysis"]["brightness"],
            "auto_fix": out["visual"]["auto_fix"],
            "visual_objects_measured":
                out["visual"]["analysis"]["object_count"],
            "render_png_bytes": os.path.getsize(shot),
            "render_png_sha256": hashlib.sha256(
                Path(shot).read_bytes()).hexdigest(),
            "export": out["export"],
            "export_reloaded": {"vertices": model.vertex_count,
                                "faces": model.face_count,
                                "materials": len(model.materials)},
            "transcript": verify_transcript(out["record"]),
            "replay_matches": replay["matches"],
            "replay_export_matches": replay["export_matches"],
            "memory_facts": s.memory.facts(),
        }
        assert insp["object_count"] == 6 and replay["matches"]
        assert replay["export_matches"] is True
        assert model.face_count == out["export"]["faces"]

        # Export policy gate + empty scene + unknown format: no files.
        gated = AgentSession(policy=AgentPolicy(allow_export=False))
        gated.say("add a red cube")
        denied = gated.call_tool("export_scene", {"format": "glb"})
        empty = AgentSession().call_tool("export_scene", {})
        bad_fmt_path = os.path.join(tmp, "x.zzz")
        bad = s.call_tool("export_scene",
                          {"path": bad_fmt_path, "format": "zzz"})
        proof["export_gates"] = {
            "denied_code": denied["error"]["code"],
            "empty_code": empty["error"]["code"],
            "bad_format_ok": bad["ok"],
            "bad_format_file_left": os.path.exists(bad_fmt_path),
        }
        assert denied["error"]["code"] == "E_POLICY"
        assert empty["error"]["code"] == "E_EXPORT_EMPTY"
        assert not bad["ok"] and not os.path.exists(bad_fmt_path)

        # Lesson-based recovery now replays (record carries lessons).
        spec = {"lighting": "morning", "camera": "hero",
                "items": [{"shape": "sphere", "color": "xyzzy",
                           "at": [0, 0, 0]}]}
        les = AgentSession(spec=copy.deepcopy(spec))
        les.memory.record_lesson("typo:xyzzy", {"to": "red"})
        rec = les.run_goal("add a gold sphere", verify_render=False)
        proof["lesson_recovery"] = {
            "ok": rec["ok"], "recovered": rec["recovered"],
            "replay_matches":
                AgentSession.replay(rec["record"])["matches"],
        }
        assert rec["ok"] and rec["recovered"]
        assert proof["lesson_recovery"]["replay_matches"]

        # Server: export base64 + state export/import + tamper reject.
        core = srv.EmberCore()
        srv.call_tool(core, "ember_agent_say",
                      {"text": "add a teal cone"})
        exp, _ = srv.call_tool(core, "ember_agent_export_scene",
                               {"format": "glb", "path": "/tmp/evil.glb"})
        data = base64.b64decode(exp["base64"])
        state, _ = srv.call_tool(core, "ember_agent_export_state", {})
        srv.call_tool(core, "ember_agent_reset", {})
        imp, _ = srv.call_tool(core, "ember_agent_import_state",
                               {"state": state["state"]})
        tampered = copy.deepcopy(state["state"])
        tampered["tool_calls"] = 999
        bad_imp, _ = srv.call_tool(core, "ember_agent_import_state",
                                   {"state": tampered})
        proof["server"] = {
            "export_ok": exp["ok"], "export_bytes": exp["bytes"],
            "export_sha_matches":
                hashlib.sha256(data).hexdigest() == exp["sha256"],
            "export_path_returned": exp["path"],
            "state_hash": state["state"]["state_hash"],
            "import": imp, "tamper_code": bad_imp["error"]["code"],
            "tools_total": len(srv.all_tools()),
        }
        assert exp["ok"] and proof["server"]["export_sha_matches"]
        assert imp["ok"] and imp["object_count"] == 1
        assert bad_imp["error"]["code"] == "E_STATE"

    audit = roadmap_audit()
    proof["roadmap"] = {
        "counts": audit["counts"],
        "areas": [{"area": r["area"], "status": r["status"],
                   "exercised": r["exercised"], "gap": r["gap"]}
                  for r in audit["areas"]],
        "ai_tools_on_server": audit["ai_tools_on_server"],
    }
    assert audit["counts"] == {"present": 16, "partial": 1,
                                "missing": 0}
    assert all(r["exercised"] for r in audit["areas"])
    proof["seconds"] = round(time.time() - t0, 2)
    (HERE / "wave38_agent.json").write_text(
        json.dumps(proof, indent=1) + "\n")
    print(json.dumps(proof, indent=1))


if __name__ == "__main__":
    main()
