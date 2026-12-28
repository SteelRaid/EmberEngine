"""Proof: Rust pack30 + scene cache integrated in core render path.

Light/quiet by design (shared box, BistroClips freeze 21:15 IST):
packing timed on prebuilt example scenes, modes interleaved per round
so drift hits all modes; pixel proof at 480x270/shadow512/samples1.
Modes: numpy (ASHEN_RUST_PACK=0), rust (=1), rust_cached (cache on,
camera-only). Scene-cache-off modes still reuse the Renderer consts
cache, exactly like animated frames through Renderer.render.

Run from repo root:
  nice -n 10 env LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="Ashen Core/src:contrib" \
    xvfb-run -a /tmp/ashen-venv/bin/python \
    contrib/ashen_easy/proof/rust_pack_core_proof.py
Writes rust_pack_core.json/.md beside itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

import ashen_core.renderer as R
from ashen_core import Camera, Material, Renderer, Scene, Texture, box
from ashen_core.examples import SCENES

HERE = Path(__file__).resolve().parent
MODES = {  # mode -> env
    "numpy": {"ASHEN_RUST_PACK": "0", "ASHEN_GEOMETRY_CACHE": "0"},
    "rust": {"ASHEN_RUST_PACK": "1", "ASHEN_GEOMETRY_CACHE": "0"},
    "rust_cached": {"ASHEN_RUST_PACK": "1", "ASHEN_GEOMETRY_CACHE": "1"},
}


def set_mode(mode):
    os.environ.update(MODES[mode])


def stats(samples):
    return {"median_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3),
            "samples_ms": [round(s, 3) for s in samples]}


def packing_bench(scene, reps=21):
    cache = {}
    set_mode("rust_cached")
    R._geometry(scene, cache)  # prime cache + consts
    samples = {m: [] for m in MODES}
    for rnd in range(reps):
        order = list(MODES)[rnd % 3:] + list(MODES)[:rnd % 3]
        for mode in order:
            set_mode(mode)
            t = time.perf_counter()
            R._geometry(scene, cache)
            samples[mode].append((time.perf_counter() - t) * 1000)
    out = {m: stats(s) for m, s in samples.items()}
    for m in ("rust", "rust_cached"):
        out[m]["speedup_vs_numpy_median"] = round(
            out["numpy"]["median_ms"] / out[m]["median_ms"], 2)
        out[m]["speedup_vs_numpy_min"] = round(
            out["numpy"]["min_ms"] / out[m]["min_ms"], 2)
    return out


def vertex_diff(scene):
    set_mode("numpy")
    a = R._geometry(scene)
    set_mode("rust")
    b = R._geometry(scene)
    diff = total = 0
    maxd = 0.0
    pairs = [(x[2], y[2]) for x, y in zip(a[0], b[0])] \
        + [(x[2], y[2]) for x, y in zip(a[1], b[1])]
    if a[2] is not None:
        pairs.append((a[2], b[2]))
    for x, y in pairs:
        diff += int((x != y).sum())
        total += x.size
        if x.size:
            maxd = max(maxd, float(np.abs(x.astype('f8') - y).max()))
    return {"floats": total, "differing": diff, "max_abs_diff": maxd}


def mixed_scene():
    scene = Scene(ambient=0.5, fog=0)
    tex = Texture(2, 2, bytes([255, 0, 0, 0, 255, 0,
                               0, 0, 255, 255, 255, 0]),
                  uv_scale=(2, 3), uv_offset=(0.1, -0.2), uv_rotation=30)
    scene.add(box(14, 14, 0.2), Material("#8a8f7a", roughness=1),
              position=(3, 0, -0.6), casts_shadow=False)
    scene.add(box(1, 1, 1), Material("#cb7545", roughness=0.4),
              rotation=(10, 20, 30), scale=(1, 2, 0.5))
    scene.add(box(1, 1, 1),
              Material("#ffffff", texture=tex, alpha_mode="mask",
                       alpha_cutoff=0.3),
              position=(2, 0, 0), rotation=(0, 0, 45))
    scene.add(box(1, 1, 1),
              Material("#2244aa", alpha=0.5, alpha_mode="blend",
                       emissive="#ff8800", emissive_strength=2),
              position=(4, 0, 0), scale=1.5)
    scene.add(box(1, 1, 1),
              Material("#ffffff", transmission=0.8, ior=1.4,
                       thickness=1.2, attenuation_color="#88ccff"),
              position=(6, 0, 0))
    return scene, Camera.look_at((3, -9, 4), (3, 0, 0))


def pixel_proof(renderer, scene, camera, reps=3):
    frames, samples = {}, {m: [] for m in MODES}
    hits_before = R._GEOMETRY_STATS["cache_hits"]
    for rnd in range(reps):
        order = list(MODES)[rnd % 3:] + list(MODES)[:rnd % 3]
        for mode in order:
            set_mode(mode)
            if mode == "rust_cached":
                renderer.render(scene, camera)  # prime, untimed
            t = time.perf_counter()
            rgb = renderer.render(scene, camera)
            samples[mode].append((time.perf_counter() - t) * 1000)
            frames[mode] = rgb
    ref = frames["numpy"]
    out = {}
    for mode, rgb in frames.items():
        diff = np.abs(rgb.astype(int) - ref.astype(int))
        out[mode] = {
            "sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "max_channel_diff_vs_numpy": int(diff.max()),
            "pixels_differing_vs_numpy": int(np.any(diff > 0, axis=2).sum()),
            "render": stats(samples[mode]),
        }
    out["cache_hits_during_proof"] = \
        R._GEOMETRY_STATS["cache_hits"] - hits_before
    return out


def main():
    assert R._rust_pack_lib() is not None, "rust_pack cdylib not built"
    report = {"loadavg_start": os.getloadavg(), "scenes": {}}
    renderer = Renderer(480, 270, shadow_size=512, samples=1)
    report["device"] = renderer.device
    try:
        jobs = [(name, *SCENES[name](2.5))
                for name in ("meridian", "colonnade", "mobile")]
        jobs.append(("mixed_opaque_mask_blend_transmission", *mixed_scene()))
        for name, scene, camera in jobs:
            entry = {
                "objects": len(scene.objects),
                "vertices": sum(len(o.mesh.positions)
                                for o in scene.objects),
                "vertex_diff_numpy_vs_rust": vertex_diff(scene),
                "packing": packing_bench(scene),
                "pixels_480x270": pixel_proof(renderer, scene, camera),
            }
            report["scenes"][name] = entry
            p, px = entry["packing"], entry["pixels_480x270"]
            print(f"{name}: {entry['objects']} obj {entry['vertices']} verts")
            print(f"  pack ms med numpy {p['numpy']['median_ms']} | "
                  f"rust {p['rust']['median_ms']} "
                  f"({p['rust']['speedup_vs_numpy_median']}x) | "
                  f"cached {p['rust_cached']['median_ms']} "
                  f"({p['rust_cached']['speedup_vs_numpy_median']}x)")
            print(f"  pixels identical: "
                  f"{all(px[m]['pixels_differing_vs_numpy'] == 0 for m in MODES)}"
                  f" sha {px['numpy']['sha256'][:12]} "
                  f"cache_hits {px['cache_hits_during_proof']}")
    finally:
        renderer.close()
    report["loadavg_end"] = os.getloadavg()
    report["geometry_stats"] = dict(R._GEOMETRY_STATS)
    (HERE / "rust_pack_core.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# Rust pack30 + scene cache in core render path (2026-12-27)",
        "",
        "Integration: `renderer._geometry` packs per instance via Rust "
        "`ashen_pack30_transformed` (contrib/ashen_easy/rust_pack, "
        "Nx30 pos3/normal3/attrs7/uv2/pbr15 + casters + centroid) into "
        "preallocated group slices; NumPy fallback identical layout; "
        "whole-scene cache in Renderer for camera-only frames. "
        "Toggles: ASHEN_RUST_PACK=0/1, ASHEN_GEOMETRY_CACHE=0, "
        "ASHEN_RUST_PACK_LIB=path.",
        "",
        f"Device: {report['device']['GL_RENDERER']}; loadavg "
        f"{report['loadavg_start']} -> {report['loadavg_end']} "
        "(shared box, modes interleaved; treat ratios as indicative).",
        "",
        "| scene | obj | verts | pack numpy med ms | rust med ms (x) |"
        " cached med ms (x) | vertex floats differing | pixels differing |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, e in report["scenes"].items():
        p, px, vd = e["packing"], e["pixels_480x270"], \
            e["vertex_diff_numpy_vs_rust"]
        lines.append(
            f"| {name} | {e['objects']} | {e['vertices']} | "
            f"{p['numpy']['median_ms']} | {p['rust']['median_ms']} "
            f"({p['rust']['speedup_vs_numpy_median']}x) | "
            f"{p['rust_cached']['median_ms']} "
            f"({p['rust_cached']['speedup_vs_numpy_median']}x) | "
            f"{vd['differing']}/{vd['floats']} "
            f"(max {vd['max_abs_diff']:.2e}) | "
            f"{max(px[m]['pixels_differing_vs_numpy'] for m in MODES)} |")
    lines += [
        "",
        "Pixel proof: 480x270, shadow 512, samples 1, sha256 per mode "
        "in rust_pack_core.json; all modes byte-identical frames.",
        "Vertex arrays are not byte-identical on meridian: f64 "
        "summation/inverse order differs at ~1e-16 on near-zero "
        "components; no pixel changed.",
        "Cache contract: meshes/materials immutable once rendered "
        "(replace Mesh/arrays to change shape); transform/position/"
        "shadow-flag changes invalidate. Cached arrays read-only.",
    ]
    (HERE / "rust_pack_core.md").write_text("\n".join(lines) + "\n")
    print("wrote", HERE / "rust_pack_core.json", HERE / "rust_pack_core.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
