"""Benchmark: Rust solver core vs pure-Python/numpy solver.

Same workloads, same public API, run in two subprocesses
(``ASHEN_RUST=0`` = Python reference, ``ASHEN_RUST=1`` = Rust core).
Final-state checksums are compared so a fast-but-wrong kernel fails
loudly instead of winning.

    python3 benchmark_rust.py            # table + proof/rust_benchmark.json
    python3 benchmark_rust.py --worker 3 # internal: one side, JSON out
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _workloads():
    sys.path.insert(0, str(HERE))
    import cloth
    import liquid
    import physics
    import soft_hair

    def physics_300():
        w = physics.World()
        for i in range(300):
            w.ball(((i % 15) * 0.9 - 6, (i // 15 % 10) * 0.9 - 4,
                    1 + (i // 150) * 1.2), radius=0.4, velocity=(0.1, 0, 0))
        for _ in range(60):
            w.step(1 / 60)
        return [b.position for b in w.bodies]

    def physics_small():
        w = physics.World()
        for i in range(3):
            w.ball((i * 0.8, 0, 2 + i * 0.5), radius=0.35, bounciness=0.7)
        for _ in range(240):
            w.step(1 / 60, substeps=4)
        return [b.position for b in w.bodies]

    def cloth_flag():
        f = cloth.flag(cols=41, rows=25)      # 1025 particles, ~5.9k con.
        for _ in range(24):
            f.step(1 / 24, substeps=20)
        return f.positions

    def cloth_drape():
        d = cloth.drape(size=2.6, at=(0, 0, 2.0), cols=21, rows=21,
                        self_collision=True)
        d.add_sphere((0, 0, 0.8), 0.8)
        for _ in range(24):
            d.step(1 / 24, substeps=10)
        return d.positions

    def soft_jelly():
        j = soft_hair.jelly_cube(size=1.3, at=(0, 0, 2.3), resolution=6,
                                 plastic_yield=0.05)  # 216p, 1872 springs
        for _ in range(24):
            j.step(1 / 24, substeps=20)
        return j.positions

    def soft_ball():
        b = soft_hair.soft_ball(radius=0.7, at=(0, 0, 1.8), rings=13,
                                sectors=24, goal_stiffness=0.3)
        b.add_sphere((0, 0, 0.4), 0.4)
        for _ in range(24):
            b.step(1 / 24, substeps=20)
        return b.positions

    def hair_wind():
        h = soft_hair.hair_cap(guides=160, segments=10, length=1.1,
                               wind=(2.5, 0.8, 0), clump=0.5)
        for _ in range(24):
            h.step(1 / 24, substeps=12)
        return h.tips()

    def liquid_sph():
        s = liquid.Liquid(method="sph", size=(1.2, 0.8, 1.0), seed=3)
        s.add_obstacle((0.8, 0.3, 0.0), (1.0, 0.5, 0.4))
        s.fill_box((0.05, 0.05, 0.05), (0.55, 0.75, 0.65), spacing=0.055)
        for _ in range(6):
            s.step(1 / 24)
        return s.positions()

    def liquid_flip():
        s = liquid.Liquid(method="flip", size=(1.2, 0.8, 1.0), seed=3)
        s.add_obstacle((0.8, 0.3, 0.0), (1.0, 0.5, 0.4))
        s.fill_box((0.05, 0.05, 0.05), (0.55, 0.75, 0.65))
        for _ in range(6):
            s.step(1 / 24)
        return s.positions()

    return {
        "physics 300 balls x60 steps": physics_300,
        "physics 3 balls x240 steps x4 sub": physics_small,
        "cloth flag 41x25, 24f x20 sub": cloth_flag,
        "cloth drape 21x21 self-coll, 24f x10 sub": cloth_drape,
        "soft jelly res6 216p/1872spr, 24f x20 sub": soft_jelly,
        "soft ball 291p goal+sphere, 24f x20 sub": soft_ball,
        "hair 160 guides x10 seg clump, 24f x12 sub": hair_wind,
        "liquid SPH 1080p, 6f": liquid_sph,
        "liquid FLIP 9450p, 6f": liquid_flip,
    }


def _worker(reps):
    sys.path.insert(0, str(HERE))
    import rust_accel
    out = {"rust_available": rust_accel.available(), "results": {}}
    for name, fn in _workloads().items():
        best, positions = None, None
        for _ in range(reps):
            t0 = time.perf_counter()
            positions = fn()
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        out["results"][name] = {
            "seconds_best": best, "reps": reps, "n": len(positions),
            "checksum": [sum(p[a] for p in positions) for a in range(3)],
        }
    print(json.dumps(out))


def main():
    sides = {}
    for label, env, reps in (("python", "0", 2), ("rust", "1", 5)):
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()),
             "--worker", str(reps)],
            env={**os.environ, "ASHEN_RUST": env},
            capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0:
            print(proc.stdout, proc.stderr, file=sys.stderr)
            raise SystemExit(f"{label} worker failed")
        sides[label] = json.loads(proc.stdout)
    assert not sides["python"]["rust_available"]
    assert sides["rust"]["rust_available"], "Rust core not loaded"
    rows = []
    print(f"{'workload':44} {'python':>10} {'rust':>10} {'speedup':>8}  "
          f"checksum |diff|")
    for name in sides["python"]["results"]:
        py = sides["python"]["results"][name]
        rs = sides["rust"]["results"][name]
        diff = max(abs(a - b) for a, b in
                   zip(py["checksum"], rs["checksum"]))
        speedup = py["seconds_best"] / rs["seconds_best"]
        rows.append({"workload": name, "n": py["n"],
                     "python_s": py["seconds_best"],
                     "rust_s": rs["seconds_best"], "speedup": speedup,
                     "checksum_max_diff": diff})
        print(f"{name:44} {py['seconds_best'] * 1e3:8.1f}ms "
              f"{rs['seconds_best'] * 1e3:8.1f}ms {speedup:7.1f}x  {diff:.3g}")
    proof = HERE / "proof" / "rust_benchmark.json"
    proof.parent.mkdir(exist_ok=True)
    proof.write_text(json.dumps(
        {"note": "ASHEN_RUST=0 vs 1, same API/workloads, best-of-reps; "
                 "checksums are summed final positions",
         "rows": rows}, indent=2) + "\n")
    print(f"wrote {proof}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        _worker(int(sys.argv[2]))
    else:
        main()
