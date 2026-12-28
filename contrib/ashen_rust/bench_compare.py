"""A/B harness: naive vs fast_geometry (numpy) vs Rust (if built).

Interleaved rounds so machine drift hits every mode; median/min ms;
correctness = max abs diff vs naive. Synthetic meridian-sized scene
(748 objects, ~133k verts) so it runs anywhere, no GL, light RAM.

    PYTHONPATH="contrib:contrib/ashen_rust/python" \
        python3 contrib/ashen_rust/bench_compare.py [--json out.json] [--repeats 15]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, "contrib")
sys.path.insert(0, "contrib/ashen_rust/python")
from ashen_easy.benchmark import fast_geometry, naive_geometry  # noqa: E402
import ashen_rust  # noqa: E402


def synthetic_scene(objects=748, verts_per=178, meshes=46, seed=7):
    rng = np.random.default_rng(seed)
    mesh_pool = [
        SimpleNamespace(
            positions=rng.normal(size=(verts_per, 3)),
            normals=np.tile([0.0, 1.0, 0.0], (verts_per, 1)),
        )
        for _ in range(meshes)
    ]
    from dataclasses import dataclass

    @dataclass(frozen=True)  # hashable: fast_geometry caches attrs by material
    class Material:
        roughness: float = 0.8
        metallic: float = 0.1
        grain: float = 0.0
        reflection: float = 0.3

        def linear_rgb(self):
            return (0.5, 0.25, 0.125)

    material = Material()
    objs = []
    for i in range(objects):
        ang = i * 0.01
        rot = np.array([[np.cos(ang), -np.sin(ang), 0],
                        [np.sin(ang), np.cos(ang), 0],
                        [0, 0, 1.0]])
        objs.append(SimpleNamespace(
            mesh=mesh_pool[i % meshes], material=material,
            transform=rot @ np.diag([1.0, 2.0, 1.0]),
            position=np.array([i * 0.01, 0.0, 0.0]),
            casts_shadow=(i % 2 == 0),
        ))
    return SimpleNamespace(objects=objs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--json")
    args = ap.parse_args()

    scene = synthetic_scene()
    modes = {"naive": naive_geometry, "fast_numpy": fast_geometry}
    if ashen_rust.HAVE_RUST:
        modes["rust"] = ashen_rust.pack_scene
    ref_v, ref_c = naive_geometry(scene)

    samples = {name: [] for name in modes}
    diffs = {}
    for name, fn in modes.items():  # warmup + correctness once
        v, c = fn(scene)
        diffs[name] = float(np.max(np.abs(v - ref_v))) if v is not None else None
    for _ in range(args.repeats):  # interleaved
        for name, fn in modes.items():
            t0 = time.perf_counter()
            fn(scene)
            samples[name].append((time.perf_counter() - t0) * 1e3)

    result = {
        "have_rust": ashen_rust.HAVE_RUST,
        "rust_version": ashen_rust.version(),
        "objects": len(scene.objects),
        "vertices": int(ref_v.shape[0]),
        "modes": {
            name: {
                "median_ms": round(statistics.median(s), 3),
                "min_ms": round(min(s), 3),
                "max_abs_diff_vs_naive": diffs[name],
            }
            for name, s in samples.items()
        },
    }
    print(json.dumps(result, indent=2))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
