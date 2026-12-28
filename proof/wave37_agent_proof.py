"""Wave37 AGENT-RUNTIME proof: unseen prompt -> plan/tools/inspect JSON/
render+visual verdict/memory/replay; forced-error recovery; persistent
state save/load repeat hash. Writes wave37_agent.json + PNG + inspect/
state JSON beside this file. Run: PYTHONPATH=contrib python3 <this>"""
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
from ashen_easy.agent_runtime import (  # noqa: E402
    AgentPolicy, AgentSession, roadmap_audit, verify_transcript)

HERE = Path(__file__).resolve().parent
UNSEEN = ("overcast light mein saat teal shanku ghera mein lagao; "
          "beech mein ek bada sunehra gola rakho; camera upar se")


def main():
    t0 = time.time()
    proof = {"wave": 37, "area": "agent_runtime", "unseen_prompt": UNSEEN}
    with tempfile.TemporaryDirectory() as tmp:
        shot = str(HERE / "wave37_agent.png")
        s = AgentSession(memory_path=os.path.join(tmp, "mem.json"))
        out = s.run_goal(UNSEEN, target={"brightness": (0.05, 0.98),
                                         "min_objects": 1},
                         render_path=shot, auto_fix=True,
                         width=320, height=180)
        assert out["ok"], out["errors"]
        insp = out["inspect"]
        (HERE / "wave37_agent_inspect.json").write_text(
            json.dumps(insp, indent=1) + "\n")
        q = s.call_tool("query_scene", {"query": "shape=cone color=teal"})
        replay = AgentSession.replay(out["record"])
        proof["unseen_run"] = {
            "ok": out["ok"], "plan_source": out["plan"]["source"],
            "plan_steps": [(st["tool"], st["ok"]) for st in out["steps"]],
            "object_count": insp["object_count"], "counts": insp["counts"],
            "lighting": insp["lighting"], "camera": insp["camera"],
            "bounds_size": insp["bounds"]["size"],
            "query_teal_cones": q["result"]["match_count"],
            "inspect_json_bytes": len(json.dumps(insp)),
            "render_png_bytes": os.path.getsize(shot),
            "render_png_sha256": hashlib.sha256(
                Path(shot).read_bytes()).hexdigest(),
            "brightness": out["visual"]["analysis"]["brightness"],
            "visual_verdict_ok": out["visual"]["verdict"]["ok"],
            "visual_objects_measured":
                out["visual"]["analysis"]["object_count"],
            "transcript": verify_transcript(out["record"]),
            "replay_matches": replay["matches"],
            "memory_facts": s.memory.facts(),
        }
        assert q["result"]["match_count"] == 7 and replay["matches"]

        # Forced errors: partial clause, atomic say, render-policy bypass.
        bad = AgentSession().run_goal(
            "add 2 red cubes in a row; frobnicate the wizzle")
        atomic = AgentSession()
        atomic_out = atomic.call_tool(
            "say", {"text": "add 2 red cubes; frobnicate the wizzle"})
        cwd = os.getcwd()
        os.chdir(tmp)
        try:
            gated = AgentSession(policy=AgentPolicy(allow_render=False))
            gated.say("add a red cube")
            bypass = gated.say("render photo banao")
            bypass_file = os.path.exists("shot.png")
        finally:
            os.chdir(cwd)
        proof["forced_errors"] = {
            "partial_clause": {"ok": bad["ok"],
                               "code": bad["errors"][0]["code"],
                               "rolled_back": bad["rolled_back"],
                               "objects": bad["inspect"]["object_count"]},
            "atomic_say": {"ok": atomic_out["ok"],
                           "objects_left": len(atomic.scene.items)},
            "render_bypass": {"ok": bypass["ok"], "file_written": bypass_file},
        }
        assert not bad["ok"] and bad["inspect"]["object_count"] == 0
        assert not atomic_out["ok"] and len(atomic.scene.items) == 0
        assert not bypass["ok"] and not bypass_file

        # Forced bad spec -> automatic recovery inside run_goal.
        spec = {"lighting": "sunsett", "camera": "hero",
                "items": [{"shape": "sphere", "color": "reed",
                           "at": [0, 0, 0]}]}
        rec_s = AgentSession(spec=copy.deepcopy(spec))
        rec = rec_s.run_goal("add a gold sphere", verify_render=False)
        proof["spec_recovery"] = {
            "ok": rec["ok"], "recovered": rec["recovered"],
            "check_ok": rec["check"]["ok"],
            "final_lighting": rec_s.scene.lighting,
            "replay_matches": AgentSession.replay(rec["record"])["matches"],
        }
        assert rec["ok"] and rec["recovered"]

        # Persistent state: save -> load -> save repeats identical hash.
        state_path = str(HERE / "wave37_agent_state.json")
        first = s.save_state(state_path)
        loaded = AgentSession.load_state(
            state_path, memory_path=os.path.join(tmp, "mem2.json"))
        second = loaded.save_state()
        trunc = copy.deepcopy(s.export_transcript())
        trunc["events"] = trunc["events"][:-1]
        proof["persistent_state"] = {
            "state_hash_1": first["state_hash"],
            "state_hash_2": second["state_hash"],
            "repeat_hash_equal": first["state_hash"] == second["state_hash"],
            "spec_equal": loaded.spec() == s.spec(),
            "tool_calls": [s.tool_calls, loaded.tool_calls],
            "memory_facts_loaded": loaded.memory.facts(),
            "truncated_transcript_ok": verify_transcript(trunc)["ok"],
        }
        assert first["state_hash"] == second["state_hash"]

    audit = roadmap_audit()
    proof["roadmap_counts"] = audit["counts"]
    proof["partial_areas"] = [r["area"] for r in audit["areas"]
                              if r["status"] != "present"]
    proof["seconds"] = round(time.time() - t0, 2)
    (HERE / "wave37_agent.json").write_text(json.dumps(proof, indent=1) + "\n")
    print(json.dumps(proof, indent=1))


if __name__ == "__main__":
    main()
