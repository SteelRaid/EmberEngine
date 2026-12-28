"""Proof + benchmark: Rust scatter/instancing at 100k instances vs Python.

Run: python3 bench_scatter_100k.py [--json proof/scatter_100k.json]
Writes proof/scatter_100k.json and proof/scatter_100k.md.

Correctness is checked first and any mismatch aborts before timing:
scatter points/attributes and instance draws must be bit-identical to
the pure-Python scatter module (same seed), pack36 rows must match
instancing._pack_instances (NumPy path), visible_mask must match.

Timing is min-of-reps (shared box; least-contended sample is the
honest estimator for both sides). Python scatter with min_distance is
O(n^2) and cannot run 100k in reasonable time, so it is measured at
4k and extrapolated quadratically, labelled as an estimate wherever
it appears. Everything else at 100k is measured directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy import rust_scatter as rs  # noqa: E402
from ashen_easy.scatter import (  # noqa: E402
    PointCloud, instance_on_points, scatter_points)
import ashen_easy.instancing as inst  # noqa: E402

N = 100_000


class py_only:
    """Force the pure-Python scatter path (wired Rust off) so Python
    baselines/references are really Python."""

    def __enter__(self):
        self._orig = rs.available
        rs.available = lambda: False
        return self

    def __exit__(self, *exc):
        rs.available = self._orig


def min_ms(fn, reps):
    fn()  # warm
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return round(best, 3)


class Mat:
    roughness, metallic, grain, reflection = 0.5, 0.1, 0.0, 0.2

    def linear_rgb(self):
        return np.array([0.2, 0.4, 0.6])


def correctness():
    checks = {}

    def scatter_exact(name, count, **kw):
        with py_only():
            py = scatter_points(count, **kw)
        pos, rnd, uv = rs.scatter_arrays(count, **kw)
        ok = (np.array_equal(np.array(py.positions), pos)
              and np.array_equal(np.array(py.attributes["random"]), rnd)
              and np.array_equal(
                  np.array([py.attributes["u"], py.attributes["v"]]).T, uv))
        checks[name] = bool(ok)
        assert ok, name

    scatter_exact("scatter_rect_2000_exact", 2000, size=(30, 20), seed=7)
    scatter_exact("scatter_min_distance_avoid_2000_exact", 2000,
                  size=(80, 80), seed=3, min_distance=1.0, avoid=[(0, 0, 5)])
    scatter_exact("scatter_disc_2000_exact", 2000, shape="disc",
                  radius=30, seed=9)
    scatter_exact("scatter_ring_min_distance_2000_exact", 2000,
                  shape="ring", radius=40, inner_radius=10, seed=9,
                  min_distance=0.8)
    scatter_exact("scatter_line_2000_exact", 2000, shape="line",
                  size=(80, 3), seed=5)

    cloud = scatter_points(2000, size=(50, 50), seed=7)
    made = instance_on_points(
        cloud, variants={"pine": {"shape": "cone"},
                         "oak": {"shape": "sphere"}},
        weights={"pine": 3, "oak": 1}, seed=7,
        scale=((0.8, 1.2), (0.8, 1.2), (1.0, 2.0)), tilt=(2, 8),
        rotation_z=(-30, 30))
    var, scl, rot = rs.instance_draws(
        2000, seed=7, weights=[3, 1],
        scale=((0.8, 1.2), (0.8, 1.2), (1.0, 2.0)), tilt=(2, 8),
        rotation_z=(-30, 30))
    names = ["pine", "oak"]
    checks["instance_draws_2000_exact"] = bool(
        all(names[v] == i.variant for v, i in zip(var, made.instances))
        and np.array_equal(scl, np.array([i.scale for i in made.instances]))
        and np.array_equal(rot, np.array([i.rotation
                                          for i in made.instances])))
    assert checks["instance_draws_2000_exact"]

    rng = np.random.default_rng(4)
    items = [types.SimpleNamespace(
        transform=rng.random((3, 3)) + np.eye(3),
        position=rng.random(3) * 10, material=Mat()) for _ in range(400)]
    rows_py, centres_py, radii_py = inst._pack_instances(
        items, np.array([0.1, -0.2, 0.3]), 1.7)
    rows, centres, radii = rs.pack36(
        np.stack([o.transform for o in items]),
        np.stack([o.position for o in items]),
        inst._material_attrs(items[0].material), (0.1, -0.2, 0.3), 1.7)
    checks["pack36_rows_exact_except_inv_det"] = bool(np.array_equal(
        np.delete(rows, 19, axis=1), np.delete(rows_py, 19, axis=1)))
    checks["pack36_inv_det_max_abs_diff"] = float(
        np.abs(rows[:, 19] - rows_py[:, 19]).max())
    checks["pack36_centres_max_abs_diff"] = float(
        np.abs(centres - centres_py).max())
    checks["pack36_radii_max_rel_diff"] = float(
        (np.abs(radii - radii_py) / radii_py).max())
    assert checks["pack36_rows_exact_except_inv_det"]
    assert checks["pack36_radii_max_rel_diff"] < 1e-9

    centres_r = rng.random((5000, 3)) * 20 - 10
    radii_r = rng.random(5000)
    planes = inst.frustum_planes(np.eye(4))
    checks["visible_mask_5000_exact"] = bool(np.array_equal(
        rs.visible_mask(centres_r, radii_r, planes),
        inst.visible_mask(centres_r, radii_r, planes)))
    assert checks["visible_mask_5000_exact"]
    return checks


def min_distance_ok(pos, d):
    """Full check via spatial buckets (independent of the Rust grid)."""
    cells = {}
    for x, y, _z in pos:
        gx, gy = int(x // d), int(y // d)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for px, py in cells.get((gx + dx, gy + dy), ()):
                    if (x - px) ** 2 + (y - py) ** 2 < d * d - 1e-12:
                        return False
        cells.setdefault((gx, gy), []).append((x, y))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(
        Path(__file__).parent / "proof" / "scatter_100k.json"))
    args = ap.parse_args()
    if not rs.available():
        sys.exit("rust_scatter not built: cd rust_scatter && "
                 "cargo build --release")
    report = {"n": N, "machine": platform.machine(),
              "python": platform.python_version(),
              "rust_lib": rs.status()["path"],
              "correctness": correctness()}
    rows = []

    def row(name, py_fn, rs_fn, py_reps=3, rs_reps=11, py_note=""):
        py, rust = min_ms(py_fn, py_reps), min_ms(rs_fn, rs_reps)
        rows.append({"path": name, "python_ms": py, "rust_ms": rust,
                     "speedup": round(py / rust, 2), "python_note": py_note})
        print(f"{name:58s} py {py:10.3f} ms  rust {rust:9.3f} ms  "
              f"{py / rust:8.2f}x {py_note}")

    # --- scatter 100k, no min_distance (both measured) ---
    def py_scatter():
        with py_only():
            return scatter_points(N, size=(500, 500), seed=7)

    row("scatter_points 100k rect (arrays vs PointCloud lists)",
        py_scatter,
        lambda: rs.scatter_arrays(N, size=(500, 500), seed=7),
        py_reps=3, rs_reps=21)
    # Wired scatter_points (>=512 uses Rust, then builds Python lists).
    wired = min_ms(lambda: scatter_points(N, size=(500, 500), seed=7), 5)
    rows.append({"path": "scatter_points 100k wired (Rust + PointCloud)",
                 "python_ms": None, "rust_ms": wired, "speedup": None,
                 "python_note": "list conversion included"})
    print(f"{'scatter_points 100k wired (Rust + PointCloud)':58s} "
          f"rust {wired:9.3f} ms")

    # --- scatter 100k with min_distance (Rust measured; Python O(n^2)
    # measured at 4k and extrapolated quadratically) ---
    rust_md = min_ms(lambda: rs.scatter_arrays(
        N, size=(500, 500), seed=7, min_distance=1.0), 11)
    def py_scatter_4k():
        with py_only():
            return scatter_points(4000, size=(500, 500), seed=7,
                                  min_distance=1.0)

    py_4k = min_ms(py_scatter_4k, 1)
    py_md_est = py_4k * (N / 4000) ** 2
    rows.append({
        "path": "scatter_points 100k min_distance=1.0",
        "python_ms": round(py_md_est, 1), "rust_ms": rust_md,
        "speedup": round(py_md_est / rust_md, 1),
        "python_note": f"ESTIMATE: measured {py_4k:.1f} ms at 4k, "
                       f"x{(N // 4000) ** 2} quadratic; rejection rate "
                       "at 100k makes Python worse still"})
    print(f"{'scatter_points 100k min_distance=1.0':58s} "
          f"py ~{py_md_est:,.0f} ms (est)  rust {rust_md:9.3f} ms  "
          f"~{py_md_est / rust_md:,.0f}x")

    # --- instance draws 100k ---
    pos, rnd, _uv = rs.scatter_arrays(N, size=(500, 500), seed=7)
    cloud = PointCloud([tuple(p) for p in pos.tolist()],
                       {"id": list(range(N)), "random": rnd.tolist()},
                       seed=7)
    variants = {"pine": {"shape": "cone"}, "oak": {"shape": "sphere"}}
    row("instance_on_points 100k (weighted, scale range, tilt)",
        lambda: instance_on_points(cloud, variants=variants,
                                   weights={"pine": 3, "oak": 1}, seed=7,
                                   scale=(0.8, 1.5), tilt=5),
        lambda: rs.instance_draws(N, seed=7, weights=[3, 1],
                                  scale=(0.8, 1.5), tilt=5),
        py_reps=3, rs_reps=21)

    # --- pack36 100k: NumPy inv+det+svd body vs Rust ---
    var, scl, rot = rs.instance_draws(N, seed=7, weights=[3, 1],
                                      scale=(0.8, 1.5), tilt=5)
    transforms = rs.transforms_trs(rot, scl)
    attrs = inst._material_attrs(Mat())
    centre = np.array([0.0, 0.0, 1.2])

    def py_pack():
        np.linalg.inv(transforms)  # singularity check, as in instancing
        out = np.empty((N, 36), dtype="f8")
        out[:, 0:3], out[:, 3] = transforms[:, 0], pos[:, 0]
        out[:, 4:7], out[:, 7] = transforms[:, 1], pos[:, 1]
        out[:, 8:11], out[:, 11] = transforms[:, 2], pos[:, 2]
        out[:, 12:] = attrs
        out[:, 19] = 1.0 / np.linalg.det(transforms)
        centres = np.einsum("j,nij->ni", centre, transforms) + pos
        radii = 1.6 * np.linalg.svd(transforms, compute_uv=False)[:, 0]
        return out.astype("f4"), centres, radii

    row("pack36 100k (numpy inv+det+svd vs Rust)",
        py_pack, lambda: rs.pack36(transforms, pos, attrs, centre, 1.6),
        py_reps=3, rs_reps=21)

    # Wired _pack_instances with 100k fake items (stack + attr loop incl.)
    mat = Mat()
    items = [types.SimpleNamespace(transform=transforms[i],
                                   position=pos[i], material=mat)
             for i in range(N)]
    wired_pack = min_ms(
        lambda: inst._pack_instances(items, centre, 1.6), 11)
    rows.append({"path": "_pack_instances 100k wired (stack+loop+Rust)",
                 "python_ms": None, "rust_ms": wired_pack,
                 "speedup": None,
                 "python_note": "np.array stacking of 100k transforms included"})
    print(f"{'_pack_instances 100k wired (stack+loop+Rust)':58s} "
          f"rust {wired_pack:9.3f} ms")

    # --- frustum cull 100k ---
    _rows, centres, radii = rs.pack36(transforms, pos, attrs, centre, 1.6)
    planes = inst.frustum_planes(np.eye(4))
    row("visible_mask 100k (numpy vs Rust)",
        lambda: inst.visible_mask(centres, radii, planes),
        lambda: rs.visible_mask(centres, radii, planes),
        py_reps=11, rs_reps=21)

    # --- end to end: scatter(min_dist) -> draws -> transforms -> rows ---
    variant_attrs = np.stack([attrs, attrs])
    e2e = min_ms(lambda: rs.scatter_to_rows(
        N, size=(500, 500), seed=7, min_distance=1.0, weights=[3, 1],
        variant_attrs=variant_attrs, local_centre=(0, 0, 1.2),
        local_radius=1.6, scale=(0.8, 1.5), tilt=5), 11)
    out = rs.scatter_to_rows(
        N, size=(500, 500), seed=7, min_distance=1.0, weights=[3, 1],
        variant_attrs=variant_attrs, local_centre=(0, 0, 1.2),
        local_radius=1.6, scale=(0.8, 1.5), tilt=5)
    digest = hashlib.sha256(out["rows"].tobytes()).hexdigest()[:16]
    report["end_to_end_100k"] = {
        "rust_ms": e2e, "rows_sha256_16": digest,
        "variant_counts": np.bincount(out["variant"],
                                      minlength=2).tolist(),
        "min_distance_verified_full": bool(
            min_distance_ok(out["positions"], 1.0)),
        "rows_finite": bool(np.isfinite(out["rows"]).all()),
        "bytes": {"rows_f32_36": int(out["rows"].nbytes),
                  "centres_f64": int(out["centres"].nbytes),
                  "radii_f64": int(out["radii"].nbytes),
                  "positions_f64": int(out["positions"].nbytes),
                  "expanded_36vert_30float_f32": N * 36 * 30 * 4},
    }
    print(f"{'END TO END scatter_to_rows 100k (min_dist, 2 variants)':58s} "
          f"rust {e2e:9.3f} ms  sha {digest}  "
          f"counts {report['end_to_end_100k']['variant_counts']}")
    assert report["end_to_end_100k"]["min_distance_verified_full"]

    report["rows"] = rows
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2))
    md = [f"# Scatter/instancing 100k proof ({platform.machine()}, "
          f"Python {platform.python_version()})", "",
          "Correctness (all must pass; script aborts otherwise):", ""]
    md += [f"- {k}: {v}" for k, v in report["correctness"].items()]
    md += ["", "| path | Python ms | Rust ms | speedup | note |",
           "|---|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['path']} | {r['python_ms']} | {r['rust_ms']} | "
                  f"{r['speedup']} | {r['python_note']} |")
    e = report["end_to_end_100k"]
    md += ["", f"End-to-end `scatter_to_rows` 100k: {e['rust_ms']} ms, "
           f"rows sha256[:16] `{e['rows_sha256_16']}`, variant counts "
           f"{e['variant_counts']}, min_distance verified over all pairs "
           f"(bucket check): {e['min_distance_verified_full']}.",
           f"Bytes: rows {e['bytes']['rows_f32_36']:,}, centres "
           f"{e['bytes']['centres_f64']:,}, radii {e['bytes']['radii_f64']:,}, "
           f"positions {e['bytes']['positions_f64']:,}; expanding a "
           f"36-vertex mesh per instance at 30 floats/vertex would be "
           f"{e['bytes']['expanded_36vert_30float_f32']:,} bytes."]
    md_path = json_path.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n")
    print("wrote", json_path, "and", md_path)


if __name__ == "__main__":
    main()
