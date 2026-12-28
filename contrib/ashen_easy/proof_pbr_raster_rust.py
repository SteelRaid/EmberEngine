"""Proof + benchmark: Rust tile-parallel f32 pbr_raster vs Python.

Same scene, same options, rendered by pbr_raster.render (f64 numpy)
and pbr_raster_rust.render_rust (f32 Rust, 64px tiles, all cores).
Interleaved timing (load drift hits both sides), pixel-diff stats,
contact sheet. Writes proof/pbr_raster_rust.png + .json.

Run: python3 proof_pbr_raster_rust.py   (from contrib/ashen_easy)
Build first: sh rust/ashen_pbr_raster/build.sh
"""
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

import pbr_raster as m
import pbr_raster_rust as mr

HERE = Path(__file__).resolve().parent
OUT = HERE / "proof"
W, H, REPS = 640, 360, 5


def build_scene():
    s = m.Scene(env=m.Environment.procedural_sky(width=512), ibl_intensity=1.0)
    s.add(m.plane(20), m.PBRMaterial("#22262c", roughness=0.18))
    s.add(m.sphere(0.5, 48, 32),
          m.PBRMaterial("#c9973f", roughness=0.25, metallic=1.0),
          position=(0, 0.5, 0))
    s.add(m.sphere(0.35, 40, 28), m.PBRMaterial("#b03030", roughness=0.45),
          position=(-1.1, 0.35, 0.3))
    s.add(m.box((0.7, 0.7, 0.7)), m.PBRMaterial("#3050a0", roughness=0.6),
          position=(1.05, 0.35, -0.2), rotate_y=0.5)
    s.add(m.cylinder(0.28, 1.1, 40),
          m.PBRMaterial("#888888", roughness=0.3, metallic=0.9),
          position=(0.2, 0.55, -1.2))
    s.add(m.box((1.6, 0.08, 0.08)),
          m.PBRMaterial("#000000", emissive="#ffb45e", emissive_strength=12),
          position=(0, 1.7, -0.8))
    s.light = m.DirectionalLight(direction=(0.4, 0.6, 0.3), intensity=3.0)
    s.point_lights = [m.PointLight(position=(-2, 2, 2), intensity=8)]
    return s


def main():
    assert mr.available(), mr.build_hint()
    scene = build_scene()
    cam = m.Camera(position=(0, 1.6, 4.5), look_at=(0, 0.5, 0))
    tris = sum(len(mesh.indices) for mesh, _ in scene._items)

    # Cold first render each (includes one-time env split-sum build,
    # shared/cached on the Environment for both backends after this).
    t = time.perf_counter()
    py = m.render(scene, cam, width=W, height=H)
    py_cold = time.perf_counter() - t
    t = time.perf_counter()
    rs = mr.render_rust(scene, cam, width=W, height=H)
    rs_first = time.perf_counter() - t

    py_t, rs_t, rs1_t = [], [], []
    jobs = [("py", lambda: m.render(scene, cam, width=W, height=H), py_t),
            ("rs", lambda: mr.render_rust(scene, cam, width=W, height=H), rs_t),
            ("rs1", lambda: mr.render_rust(scene, cam, width=W, height=H,
                                           threads=1), rs1_t)]
    for rep in range(REPS):                     # interleaved, order rotated
        for name, fn, acc in jobs[rep % 3:] + jobs[:rep % 3]:
            t = time.perf_counter()
            out = fn()
            acc.append(time.perf_counter() - t)
            if name == "py":
                py = out
            elif name == "rs":
                rs = out

    a = py["image"].astype(int)
    b = rs["image"].astype(int)
    d = np.abs(a - b)
    dmax = d.max(2)
    mse = float(((a - b) ** 2).mean())
    stats = {
        "scene": {"width": W, "height": H, "triangles": tris,
                  "objects": len(scene._items), "point_lights": 1,
                  "features": "GGX direct + PCF shadow + split-sum IBL "
                              "+ SSAO + SSR + bloom + ACES (all on)"},
        "machine": {"cpus": os.cpu_count()},
        "timing_s": {
            "python_cold_first": round(py_cold, 4),
            "rust_first_warm_env": round(rs_first, 4),
            "python_runs": [round(x, 4) for x in py_t],
            "rust_runs": [round(x, 4) for x in rs_t],
            "rust_1thread_runs": [round(x, 4) for x in rs1_t],
            "python_median": round(statistics.median(py_t), 4),
            "rust_median": round(statistics.median(rs_t), 4),
            "rust_1thread_median": round(statistics.median(rs1_t), 4),
            "speedup_median": round(statistics.median(py_t)
                                    / statistics.median(rs_t), 2),
            "speedup_1thread_median": round(statistics.median(py_t)
                                            / statistics.median(rs1_t), 2),
            "python_min": round(min(py_t), 4),
            "rust_min": round(min(rs_t), 4),
            "rust_1thread_min": round(min(rs1_t), 4),
            "speedup_min": round(min(py_t) / min(rs_t), 2),
            "note": "shared VM under swarm load, times drift; order " 
                    "rotated per rep, min = least-contended; warm env "
                    "split-sum cache for both (one-time build "
                    "in python_cold_first); interleaved reps; rust time "
                    "includes Python-side triangle/env packing",
        },
        "pixel_diff": {
            "mean_abs": round(float(d.mean()), 5),
            "max_abs": int(d.max()),
            "exact_pixels_pct": round(float((dmax == 0).mean() * 100), 3),
            "within_1_pct": round(float((dmax <= 1).mean() * 100), 3),
            "within_2_pct": round(float((dmax <= 2).mean() * 100), 3),
            "pixels_over_2": int((dmax > 2).sum()),
            "psnr_db": round(float(10 * np.log10(255 ** 2 / max(mse, 1e-12))), 2),
            "hdr_mean_abs": float(np.abs(py["hdr"] - rs["hdr"]).mean()),
            "note": "f32 vs f64; the few >2 outliers are silhouette "
                    "edge pixels where coverage flips",
        },
        "pass_mean_abs": {
            k: float(np.abs(
                py["passes"][k][np.isfinite(py["passes"][k])
                                & np.isfinite(rs["passes"][k])]
                - rs["passes"][k][np.isfinite(py["passes"][k])
                                  & np.isfinite(rs["passes"][k])]).mean())
            for k in py["passes"]},
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "pbr_raster_rust.json").write_text(json.dumps(stats, indent=2))
    # contact sheet: python | rust | diff x20
    diff_vis = np.clip(d * 20, 0, 255).astype(np.uint8)
    sheet = np.concatenate([py["image"], rs["image"], diff_vis], axis=1)
    m.save_png(sheet, OUT / "pbr_raster_rust.png")
    m.save_png(rs["image"], OUT / "pbr_raster_rust_beauty.png")
    print(json.dumps(stats, indent=2))
    ok = stats["timing_s"]["speedup_median"] >= 3.0
    print("PASS >=3x" if ok else "FAIL <3x",
          f"speedup {stats['timing_s']['speedup_median']}x, "
          f"exact {stats['pixel_diff']['exact_pixels_pct']}% pixels")
    assert ok


if __name__ == "__main__":
    main()
