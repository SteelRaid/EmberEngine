"""Benchmark: Rust solver core vs pure-Python/numpy solver.

Same workloads, same public API, run in two subprocesses
(``ASHEN_RUST=0`` = Python reference, ``ASHEN_RUST=1`` = Rust core).
Final-state checksums are compared so a fast-but-wrong kernel fails
loudly instead of winning.

    python3 benchmark_rust.py            # table + proof/rust_benchmark.json
    python3 benchmark_rust.py --worker 3 # internal: one side, JSON out
    python3 benchmark_rust.py --matrix   # wave25 small ABBA-median matrix:
        pathtrace step, cloth/liquid/particles, scatter, formats IO,
        image ops (wave26 Rust blur/resize kernels vs fallback)
"""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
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


# ------------------------------------------------- wave25 small matrix
def _abba(name, py_fn, rust_fn, tol=1e-6, rounds=3, owner=None,
          gated=False):
    """ABBA interleaving (py,rust,rust,py per round), median ratio.
    Each fn returns a float checksum; mismatch beyond tol fails loud.
    rust_fn=None -> no Rust kernel exists: python timed, ratio None."""
    py_chk = py_fn()
    if rust_fn is None:
        times = []
        for _ in range(rounds * 2):
            t = time.perf_counter(); py_fn()
            times.append((time.perf_counter() - t) * 1e3)
        med = statistics.median(times)
        print(f"{name:38s} py {med:9.2f}ms  rust     none  "
              f"  n/a   owner={owner}")
        return {"op": name, "python_ms_median": round(med, 3),
                "rust_ms_median": None, "ratio_median": None,
                "checksum_py": py_chk, "checksum_rust": None,
                "owner_no_rust": owner, "samples_per_side": len(times)}
    rs_chk = rust_fn()
    diff = abs(py_chk - rs_chk)
    assert diff <= tol * max(1.0, abs(py_chk)), \
        f"{name}: checksum py={py_chk} rust={rs_chk} diff={diff}"
    py_t, rs_t = [], []
    for _ in range(rounds):
        for fn, acc in ((py_fn, py_t), (rust_fn, rs_t),
                        (rust_fn, rs_t), (py_fn, py_t)):
            t = time.perf_counter(); fn()
            acc.append((time.perf_counter() - t) * 1e3)
    pm, rm = statistics.median(py_t), statistics.median(rs_t)
    print(f"{name:38s} py {pm:9.2f}ms  rust {rm:8.2f}ms  "
          f"{pm / rm:7.2f}x  chkdiff={diff:.3g}")
    return {"op": name, "python_ms_median": round(pm, 3),
            "rust_ms_median": round(rm, 3),
            "ratio_median": round(pm / rm, 3),
            "python_ms_min": round(min(py_t), 3),
            "rust_ms_min": round(min(rs_t), 3),
            "checksum_py": py_chk, "checksum_rust": rs_chk,
            "checksum_diff": diff, "samples_per_side": len(py_t),
            "gated_to_python": gated}


def matrix(rounds=3):
    """Small Rust-vs-Python matrix (LIGHT: seconds, not minutes).
    Python side = same public API with the Rust bridge forced off
    in-process; checksums compared before any ratio is trusted."""
    sys.path.insert(0, str(HERE))
    import cloth
    import compositor
    import formats as F
    import liquid
    import pathtrace as pt
    import physics
    import rust_accel
    import rust_scatter
    import scatter

    assert rust_accel.available(), "rust_accel core not loaded"
    rows = []
    real = {k: getattr(rust_accel, k) for k in
            ("cloth_step", "physics_step", "sph_step", "flip_step")}

    def py_sim(fn):
        def run():
            rust_accel.cloth_step = lambda *a: None
            rust_accel.physics_step = lambda *a: None
            rust_accel.sph_step = lambda *a: False
            rust_accel.flip_step = lambda *a: None
            try:
                return fn()
            finally:
                for k, v in real.items():
                    setattr(rust_accel, k, v)
        return run

    def chk(positions):
        return float(sum(p[0] + 2 * p[1] + 3 * p[2] for p in positions))

    # pathtrace step (one small render; rust threads=1 = fair vs py)
    scene = pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1, pt.Material("#b03a2e",
                                                      roughness=0.4)),
                 pt.Sphere((1.6, 0.6, 0.5), 0.5,
                           pt.Material("#2e6f8e", roughness=0.6)),
                 pt.Sphere((-1.4, 1.2, 2.2), 0.25,
                           pt.Material("#ffffff", emission=(6, 5, 4)))],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material("#d8d2c4", roughness=0.9))])
    cam = pt.Camera(eye=(3.5, -4.5, 2.2), target=(0, 0, 0.8))

    def pt_render(backend):
        img = pt.render(scene, cam, width=48, height=27, spp=2,
                        max_depth=2, seed=3, backend=backend, threads=1)
        assert img.backend == backend, (backend, img.backend)
        return float(sum(sum(px) for px in img.pixels))
    rows.append(_abba("pathtrace render 48x27 spp2 d2",
                      lambda: pt_render("python"),
                      lambda: pt_render("rust"),
                      tol=5e-2, rounds=rounds))

    # cloth / particles(physics) / liquid, via rust_accel
    def cloth_run():
        f = cloth.flag(cols=25, rows=15)
        for _ in range(6):
            f.step(1 / 24, substeps=10)
        return chk(f.positions)
    rows.append(_abba("cloth flag 25x15 6f x10sub",
                      py_sim(cloth_run), cloth_run, rounds=rounds))

    def cloth_small():
        f = cloth.flag(cols=9, rows=7)
        for _ in range(6):
            f.step(1 / 24, substeps=2)
        return chk(f.positions)
    rows.append(_abba("cloth small 9x7 6f x2sub",
                      py_sim(cloth_small), cloth_small, rounds=rounds))

    def phys_run(n, steps):
        w = physics.World()
        for i in range(n):
            w.ball(((i % 10) * 0.9 - 4, (i // 10 % 6) * 0.9 - 2,
                    1 + (i // 60) * 1.1), radius=0.4, velocity=(0.1, 0, 0))
        for _ in range(steps):
            w.step(1 / 60)
        return chk([b.position for b in w.bodies])
    rows.append(_abba("particles physics 120 balls x30",
                      py_sim(lambda: phys_run(120, 30)),
                      lambda: phys_run(120, 30), rounds=rounds))
    rows.append(_abba("particles physics 3 balls x60",
                      py_sim(lambda: phys_run(3, 60)),
                      lambda: phys_run(3, 60), rounds=max(rounds, 9), gated=True))
    # was 0.70x before the rust_accel tiny-world gate (wave25)
    rows.append(_abba("particles physics 1 ball x60 (gated)",
                      py_sim(lambda: phys_run(1, 60)),
                      lambda: phys_run(1, 60), rounds=max(rounds, 9), gated=True))

    def liquid_run(method):
        s = liquid.Liquid(method=method, size=(1.0, 0.7, 0.9), seed=3)
        if method == "sph":
            s.fill_box((0.05, 0.05, 0.05), (0.5, 0.6, 0.55),
                       spacing=0.06)
        else:
            s.fill_box((0.05, 0.05, 0.05), (0.5, 0.6, 0.55))
        for _ in range(3):
            s.step(1 / 24)
        return chk(s.positions())
    for method in ("sph", "flip"):
        rows.append(_abba(f"liquid {method} 3f",
                          py_sim(lambda m=method: liquid_run(m)),
                          lambda m=method: liquid_run(m),
                          tol=2e-2, rounds=rounds))

    # scatter (rust_scatter bridge; py = available() forced False)
    def scatter_run(count, **kw):
        cloud = scatter.scatter_points(count, size=(60, 40), seed=7, **kw)
        return chk(cloud.positions)

    def py_scatter(count, **kw):
        def run():
            orig = rust_scatter.available
            rust_scatter.available = lambda: False
            try:
                return scatter_run(count, **kw)
            finally:
                rust_scatter.available = orig
        return run
    assert rust_scatter.available(), "rust_scatter not loaded"
    rows.append(_abba("scatter 20000 rect",
                      py_scatter(20000), lambda: scatter_run(20000),
                      rounds=rounds))
    rows.append(_abba("scatter 2000 min_dist=0.8",
                      py_scatter(2000, min_distance=0.8),
                      lambda: scatter_run(2000, min_distance=0.8),
                      rounds=rounds))

    # formats IO (wave16 binary STL + wave21 OBJ bridges)
    n = 80
    verts = [(i / n, j / n, math.sin(i * .1) * math.cos(j * .1))
             for j in range(n) for i in range(n)]
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [(a, a + 1, a + n), (a + 1, a + n + 1, a + n)]
    model = F.Model(verts, faces, name="grid")
    model.normals = model.computed_normals()
    model.uvs = [(x, y) for x, y, _ in verts]
    with tempfile.TemporaryDirectory() as td:
        for ext in ("obj", "stl"):
            path = Path(td) / f"g.{ext}"

            def fmt_run(ext=ext, path=path, rust=True):
                F._WAVE16_RUST = None if rust else False
                F._WAVE21_RUST = None if rust else False
                try:
                    F.save_model(model, path)
                    m = F.load_model(path)
                finally:
                    F._WAVE16_RUST = F._WAVE21_RUST = None
                return chk(m.vertices) + len(m.faces)
            rows.append(_abba(f"formats {ext} save+load {len(faces)}f",
                              lambda e=ext, p=path: fmt_run(e, p, False),
                              lambda e=ext, p=path: fmt_run(e, p, True),
                              tol=1e-4, rounds=rounds))

    # image ops: wave26 Rust kernels (rust_core v4) wired into
    # compositor._blur/_blur_axis/resize; python side = same public
    # API with the Rust image path forced off (numpy blur / rows
    # resize fallback, bit-identical checksums asserted by _abba).
    import numpy as np
    img = np.random.default_rng(1).random((256, 256, 3))
    img_list = img.tolist()
    assert compositor._rust_image() is not None, "rust image kernel missing"

    def py_image(fn):
        def run():
            compositor._RUST_IMAGE = False
            try:
                return fn()
            finally:
                compositor._RUST_IMAGE = None
        return run
    rows.append(_abba("image blur 256x256 sigma2",
                      py_image(lambda: float(compositor._blur(img, 2.0).sum())),
                      lambda: float(compositor._blur(img, 2.0).sum()),
                      tol=1e-9, rounds=rounds))
    rows.append(_abba("image blur axis 256x256 sigma2",
                      py_image(lambda: float(
                          compositor._blur_axis(img, 2.0, 1).sum())),
                      lambda: float(compositor._blur_axis(img, 2.0, 1).sum()),
                      tol=1e-9, rounds=rounds))
    rows.append(_abba("image resize 256->128 bilinear",
                      py_image(lambda: float(np.asarray(compositor.resize(
                          img_list, 128, 128)).sum())),
                      lambda: float(np.asarray(compositor.resize(
                          img_list, 128, 128)).sum()),
                      tol=1e-9, rounds=rounds))
    rows.append(_abba("image resize 256->512 bilinear",
                      py_image(lambda: float(np.asarray(compositor.resize(
                          img_list, 512, 512)).sum())),
                      lambda: float(np.asarray(compositor.resize(
                          img_list, 512, 512)).sum()),
                      tol=1e-9, rounds=rounds))
    rows.append(_abba("image resize 256->128 nearest",
                      py_image(lambda: float(np.asarray(compositor.resize(
                          img_list, 128, 128, "nearest")).sum())),
                      lambda: float(np.asarray(compositor.resize(
                          img_list, 128, 128, "nearest")).sum()),
                      tol=1e-9, rounds=rounds))
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        _worker(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--matrix":
        print(json.dumps(matrix(), indent=2))
    else:
        main()
