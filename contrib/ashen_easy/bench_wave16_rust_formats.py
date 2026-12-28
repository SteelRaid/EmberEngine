"""Wave16 benchmark: binary STL load/save, Python vs Rust (PyO3).

End-to-end through the unchanged easy API (``formats.load_model`` /
``formats.save_model``, file IO included on both sides), plus the
bridge kernels alone. Python side = same code with the bridge
disabled (``formats._WAVE16_RUST = False``). ABBA ordering per rep,
min + median reported, byte/value identity asserted before timing.

    python3 bench_wave16_rust_formats.py   # writes proof/*.json
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import formats as F  # noqa: E402
import wave16_rust_formats as W  # noqa: E402


def make_model(nfaces, seed=7):
    rng = random.Random(seed)
    verts = [(rng.uniform(-10, 10), rng.uniform(-10, 10),
              rng.uniform(-10, 10)) for _ in range(nfaces * 3)]
    faces = [(i, i + 1, i + 2) for i in range(0, nfaces * 3, 3)]
    return F.Model(verts, faces, name="wave16bench")


def time_abba(py_fn, rs_fn, reps):
    """Alternate order each rep; return (py_times, rs_times)."""
    py_fn(); rs_fn()  # warmup
    py_t, rs_t = [], []
    for rep in range(reps):
        pair = [(py_fn, py_t), (rs_fn, rs_t)]
        if rep % 2:
            pair.reverse()
        for fn, acc in pair:
            t = time.perf_counter()
            fn()
            acc.append(time.perf_counter() - t)
    return py_t, rs_t


def row(name, py_t, rs_t):
    py_min, rs_min = min(py_t) * 1e3, min(rs_t) * 1e3
    print(f"{name:34s} python {py_min:9.2f}ms  rust {rs_min:9.2f}ms  "
          f"{py_min / rs_min:6.1f}x  (median "
          f"{statistics.median(py_t) * 1e3:.2f} / "
          f"{statistics.median(rs_t) * 1e3:.2f}ms)")
    return {"path": name, "python_ms_min": round(py_min, 3),
            "rust_ms_min": round(rs_min, 3),
            "speedup_min": round(py_min / rs_min, 2),
            "python_ms_median": round(statistics.median(py_t) * 1e3, 3),
            "rust_ms_median": round(statistics.median(rs_t) * 1e3, 3)}


def main():
    assert W.available(), "build first: cd wave16_rust_formats && ./build.sh"
    print("bridge:", W.status())
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for nfaces in (256, 1_000, 10_000, 100_000):
            reps = 30 if nfaces <= 1_000 else (11 if nfaces <= 10_000 else 7)
            m = make_model(nfaces)
            p_py, p_rs = Path(d) / "py.stl", Path(d) / "rs.stl"

            def save_py():
                F._WAVE16_RUST = False
                F.save_model(m, p_py)
            def save_rs():
                F._WAVE16_RUST = None
                F.save_model(m, p_rs)
            save_py(); save_rs()
            assert p_py.read_bytes() == p_rs.read_bytes(), "save bytes differ"
            rows.append(row(f"save_model binary STL {nfaces} tri",
                            *time_abba(save_py, save_rs, reps)))

            data = p_rs.read_bytes()
            def load_py():
                F._WAVE16_RUST = False
                return F.load_model(p_py)
            def load_rs():
                F._WAVE16_RUST = None
                return F.load_model(p_rs)
            a, b = load_py(), load_rs()
            assert a.vertices == b.vertices and a.faces == b.faces
            rows.append(row(f"load_model binary STL {nfaces} tri",
                            *time_abba(load_py, load_rs, reps)))
            F._WAVE16_RUST = None
    out = {"bridge": W.status(), "rows": rows,
           "note": "end-to-end via load_model/save_model incl. file IO; "
                   "python = same code, bridge disabled; ABBA, min/median"}
    proof = HERE / "proof" / "wave16_rust_formats_bench.json"
    proof.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", proof)


if __name__ == "__main__":
    main()
