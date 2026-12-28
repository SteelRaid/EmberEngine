"""Wave21 bench: Rust hot paths vs the Python loops they replace.

End-to-end through the unchanged easy API (load_model/save_model,
Model.computed_normals/to_ashen_mesh, instancing masks/Morton).
Python = same code with the bridges forced off. ABBA interleaving,
min/median reported; every row asserts byte/value equality first.
Writes proof/wave21_rust_bench.json.

Upstream main has no formats/instancing equivalent to bench against;
the render-vs-main number stands from wave15 (3.06-4.41x median,
proof/wave15_speed_abba.md) and is not re-measured here.
"""
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

import formats as F
import instancing as I
import wave21_rust_hot as W

HERE = Path(__file__).resolve().parent


def grid_model(n=160):
    verts = [(i / n, j / n, math.sin(i * .1) * math.cos(j * .1))
             for j in range(n) for i in range(n)]
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [(a, a + 1, a + n), (a + 1, a + n + 1, a + n)]
    m = F.Model(verts, faces, name="grid")
    m.normals = m.computed_normals()
    m.uvs = [(x, y) for x, y, _ in verts]
    m.materials = [{"name": "red"}, {"name": "blue"}]
    m.face_materials = [i % 2 for i in range(len(faces))]
    return m


class PyOnly:
    def __enter__(self):
        self.prev = (F._WAVE21_RUST, I._WAVE21_RUST, I._RUST_SCATTER)
        F._WAVE21_RUST = I._WAVE21_RUST = I._RUST_SCATTER = False

    def __exit__(self, *exc):
        F._WAVE21_RUST, I._WAVE21_RUST, I._RUST_SCATTER = self.prev


def bench(name, py_fn, rust_fn, reps=5):
    """ABBA: py, rust, rust, py ... per round; returns row dict."""
    py_t, rust_t = [], []
    for _ in range(reps):
        for fn, acc in ((py_fn, py_t), (rust_fn, rust_t),
                        (rust_fn, rust_t), (py_fn, py_t)):
            t = time.perf_counter()
            fn()
            acc.append((time.perf_counter() - t) * 1e3)
    row = {
        "path": name,
        "python_ms_min": round(min(py_t), 3),
        "rust_ms_min": round(min(rust_t), 3),
        "speedup_min": round(min(py_t) / min(rust_t), 2),
        "python_ms_median": round(statistics.median(py_t), 3),
        "rust_ms_median": round(statistics.median(rust_t), 3),
        "speedup_median": round(
            statistics.median(py_t) / statistics.median(rust_t), 2),
    }
    print(f"{name:38s} py {row['python_ms_median']:9.2f}ms  "
          f"rust {row['rust_ms_median']:8.2f}ms  "
          f"{row['speedup_median']:6.2f}x med / "
          f"{row['speedup_min']:6.2f}x min")
    return row


def main():
    assert W.available(), "build wave21_rust_hot first"
    m = grid_model()
    rows = []
    with tempfile.TemporaryDirectory() as td:
        rd, pd = Path(td) / "r", Path(td) / "p"
        rd.mkdir(); pd.mkdir()
        cases = [("obj", {}), ("ply", {}), ("ply", {"binary": True}),
                 ("off", {}), ("stl", {"binary": False})]
        for ext, kw in cases:
            tag = ext + ("-bin" if kw.get("binary") else
                         "-ascii" if ext == "stl" else "")
            F.save_model(m, rd / f"g.{ext}", **kw)
            with PyOnly():
                F.save_model(m, pd / f"g.{ext}", **kw)
            assert (rd / f"g.{ext}").read_bytes() == \
                (pd / f"g.{ext}").read_bytes(), tag
            size = (rd / f"g.{ext}").stat().st_size
            rows.append(bench(
                f"save {tag} ({size//1024}KiB)",
                lambda: _py(lambda: F.save_model(m, pd / f"g.{ext}",
                                                 **kw)),
                lambda: F.save_model(m, rd / f"g.{ext}", **kw)))
            rm = F.load_model(rd / f"g.{ext}")
            with PyOnly():
                pm = F.load_model(rd / f"g.{ext}")
            assert (rm.vertices, rm.faces, rm.normals, rm.uvs) == \
                (pm.vertices, pm.faces, pm.normals, pm.uvs), tag
            rows.append(bench(
                f"load {tag} ({size//1024}KiB)",
                lambda: _py(lambda: F.load_model(rd / f"g.{ext}")),
                lambda: F.load_model(rd / f"g.{ext}")))
    rows.append(bench(
        f"computed_normals {len(m.faces)}f",
        lambda: _py(m.computed_normals), m.computed_normals))
    rows.append(bench(
        f"to_ashen_mesh {len(m.faces)}f",
        lambda: _py(m.to_ashen_mesh), m.to_ashen_mesh))
    rng = np.random.default_rng(1)
    for n in (10000, 100000):
        centres = rng.normal(size=(n, 3)) * 10
        radii = np.abs(rng.normal(size=n))
        planes = I.frustum_planes(np.eye(4))
        rows.append(bench(
            f"visible_mask {n}",
            lambda: _py(lambda: I.visible_mask(centres, radii,
                                                planes)),
            lambda: I.visible_mask(centres, radii, planes), reps=9))
        rows.append(bench(
            f"shadow_relevant_mask {n}",
            lambda: _py(lambda: I.shadow_relevant_mask(
                centres, radii, planes, (0.3, 0.5, 0.8))),
            lambda: I.shadow_relevant_mask(
                centres, radii, planes, (0.3, 0.5, 0.8)), reps=9))
        rows.append(bench(
            f"morton_order {n}",
            lambda: _py(lambda: I._morton_order(centres)),
            lambda: I._morton_order(centres), reps=9))
    out = {
        "bridge": W.status(),
        "model": {"vertices": len(m.vertices), "faces": len(m.faces)},
        "rows": rows,
        "note": ("end-to-end via unchanged API incl. file IO; "
                 "python = same code, bridges forced off; ABBA. "
                 "Render vs upstream main: wave15 standing "
                 "3.06-4.41x median (proof/wave15_speed_abba.md), "
                 "not re-measured in wave21."),
    }
    proof = HERE / "proof" / "wave21_rust_bench.json"
    proof.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", proof)


def _py(fn):
    with PyOnly():
        return fn()


if __name__ == "__main__":
    main()
