"""Wave26 AI-NATIVE proof: agent memory + frame metrics + self-correction.

Exact metrics on a hand-computable synthetic frame, memory persistence
across two sessions, an auto-fix loop against a labelled test-double
renderer, and (attempted, honestly reported) analysis of a real
render_png frame. No vision model is used or claimed anywhere.

    PYTHONPATH=contrib python -m ashen_easy.proof_wave26_ai_memory
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ashen_easy.ai_native import (  # noqa: E402
    AgentMemory, analyze_frame, auto_fix_loop, compare_to_target,
    repair_spec)

HERE = Path(__file__).resolve().parent


def main():
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")

    # 1. Exact frame metrics (40x30, red 10x10 rect at x5..15,y10..20)
    rows = [[(255, 255, 255)] * 40 for _ in range(30)]
    for y in range(10, 20):
        for x in range(5, 15):
            rows[y][x] = (192, 57, 43)
    a = analyze_frame(rows)
    check("exact_object_metrics",
          a["object_count"] == 1
          and abs(a["objects"][0]["area_fraction"] - 100 / 1200) < 1e-4
          and a["objects"][0]["centroid"] == [0.25, 0.5]
          and a["objects"][0]["color_name"] == "red",
          f"objects={a['object_count']} area={a['objects'][0]['area_fraction']} "
          f"(exact {round(100/1200,4)}) centroid={a['objects'][0]['centroid']} "
          f"brightness={a['brightness']} dominant={a['dominant_colors'][0]}")

    # 2. Memory across sessions + learned typo repair
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mem.json"
        mem = AgentMemory(path, project="wave26-proof")
        mem.remember_fact("hero_color", "gold", source="user")
        mem.remember_decision("lighting", "sunset", "warm")
        r1 = repair_spec({"lighting": "sunsett",
                          "items": [{"shape": "sphre", "color": "gold"}]},
                         memory=mem)
        session2 = AgentMemory(path)  # new session, same file
        r2 = repair_spec({"lighting": "sunsett",
                          "items": [{"shape": "sphre", "color": "gold"}]},
                         memory=session2)
        check("memory_persistence_and_learning",
              r1["ok"] and r2["ok"]
              and session2.recall_fact("hero_color") == "gold"
              and any(x["source"] == "memory" for x in r2["applied"]),
              f"stats={session2.stats()} recall_top="
              f"{session2.recall('gold sphere lighting')[0]['kind']}/"
              f"{session2.recall('gold sphere lighting')[0]['score']}")

        # 3. Auto-fix loop (test-double renderer: preset -> brightness)
        level = {"dramatic": 12, "sunset": 60, "morning": 120,
                 "noon": 150, "studio": 175, "overcast": 200}

        def render(spec, _it):
            v = level[spec.get("lighting", "morning")]
            out = [[(v, v, v)] * 40 for _ in range(30)]
            for y in range(10, 20):
                for x in range(15, 25):
                    out[y][x] = (240, 240, 240)
            return out

        report = auto_fix_loop(
            {"lighting": "dramatic",
             "items": [{"shape": "sphere", "color": "gold"}]},
            render, target={"brightness": (0.35, 0.8), "min_objects": 1},
            max_iters=6, memory=session2)
        trail = [(h["spec"].get("lighting"),
                  h["analysis"]["brightness"], h["score"])
                 for h in report["history"]]
        check("auto_fix_converges", report["ok"] and report["iterations"] >= 2,
              f"trail(lighting,brightness,score)={trail} "
              f"final={report['final_spec'].get('lighting')} "
              f"memory={session2.stats()}")

    # 4. Real render analysis (attempted; failure reported, not hidden)
    real = {"attempted": True}
    try:
        from ashen_easy import make_scene, render_png
        proof_dir = HERE / "proof"
        proof_dir.mkdir(exist_ok=True)
        png = proof_dir / "wave26_ai_memory_frame.png"
        scene = make_scene({"lighting": "sunset", "items": [
            {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1],
             "color": "gold"},
            {"shape": "box", "size": [2, 2, 1], "at": [2.5, 0, 0],
             "color": "terracotta"}]})
        render_png(scene, str(png), width=320, height=180)
        ra = analyze_frame(str(png))
        verdict = compare_to_target(ra, {"brightness": (0.05, 0.95),
                                         "min_objects": 1})
        real.update(ok=True, png=str(png), analysis=ra, verdict=verdict)
        check("real_render_analyzed", verdict["ok"],
              f"320x180 brightness={ra['brightness']} objects="
              f"{ra['object_count']} dominant={ra['dominant_colors'][:2]} "
              f"centroid={ra['salience_centroid']}")
    except Exception as exc:  # moderngl absent here: analyze an
        # existing real rendered proof frame instead, labelled as such.
        fallback = HERE / "proof" / "a12_hero_720p.png"
        ra = analyze_frame(str(fallback))
        verdict = compare_to_target(ra, {"brightness": (0.05, 0.95),
                                         "min_objects": 1})
        real.update(ok=verdict["ok"], fresh_render_error=
                    f"{type(exc).__name__}: {exc}",
                    source=f"existing rendered frame {fallback.name}",
                    analysis=ra, verdict=verdict)
        check("real_render_analyzed", verdict["ok"],
              f"fresh render blocked ({real['fresh_render_error'][:60]}...); "
              f"{fallback.name} {ra['width']}x{ra['height']} sampled="
              f"{ra['sampled']} brightness={ra['brightness']} objects="
              f"{ra['object_count']} dominant={ra['dominant_colors'][:2]} "
              f"centroid={ra['salience_centroid']}")

    report = {"wave": "26-ai-native-worker2",
              "method": "classical-cv metrics; no vision model",
              "checks": checks, "real_render": real,
              "ok": all(c["ok"] for c in checks)}
    out = HERE / "proof" / "wave26_ai_memory.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"proof: {out} ok={report['ok']} "
          f"({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
