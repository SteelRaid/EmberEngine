"""Wave-14 proof: shadow catcher pass, direct/indirect AOVs beyond
light groups, pixel-identical vs upstream Ashen (git HEAD).

Renders one real scene (480x270) with full 20 passes + 8
direct/indirect splits + shadow_catcher (29 known passes in one EXR),
composites the catcher shadow over a gradient plate with the objects
alpha-overed on top, and -- unless --skip-pixel -- renders the
upstream example scenes with both the fork core and upstream HEAD
(extracted via benchmark_abba.load_upstream) at 640x360 and compares
them with benchmark.pixel_diff (sha256 + differing pixels).

Run from the repo root (GL part needs a display / xvfb):
    LP_NUM_THREADS=2 PYTHONPATH="Ashen Core/src:contrib" xvfb-run -a \
        python3 contrib/ashen_easy/proof_wave14_shadow_aov_pixel.py

Writes proof/wave14_shadow_aov_pixel.png/.json/.exr and
proof/wave14_pixel_upstream.png / wave14_pixel_fork.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE.parent), str(HERE), str(ROOT / "Ashen Core/src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ashen_easy.scene_easy import make_scene  # noqa: E402
import passes as p  # noqa: E402
from benchmark import pixel_diff  # noqa: E402

PROOF = HERE / "proof"
NAMES = ["ground", "ball", "box", "glass", "lamp"]


def build_scene():
    return make_scene([
        {"shape": "sphere", "radius": 0.85, "at": [-1.6, 0, 0],
         "color": "terracotta", "sides": 28},
        {"shape": "box", "size": [1.3, 1.3, 1.8], "at": [1.5, 0, 0],
         "color": "teal"},
        {"shape": "sphere", "radius": 0.65, "at": [0.1, 1.7, 0],
         "color": "#cfe8ff", "material": "glossy", "sides": 24},
        {"shape": "cylinder", "radius": 0.28, "height": 1.7,
         "at": [2.9, -0.6, 0], "color": "#ffb347", "sides": 20},
    ], lighting="noon", camera="hero", distance=10)


def plate(width, height):
    """Synthetic background plate: warm horizon gradient + sun glow."""
    yy, xx = np.mgrid[0:height, 0:width].astype("float64")
    t = yy / max(height - 1, 1)
    img = np.empty((height, width, 3))
    img[:] = (np.array([0.55, 0.68, 0.85]) * (1 - t[..., None])
              + np.array([0.92, 0.80, 0.62]) * t[..., None])
    glow = np.exp(-(((xx - width * 0.78) / (width * 0.22)) ** 2
                    + ((yy - height * 0.25) / (height * 0.30)) ** 2))
    img += glow[..., None] * np.array([0.35, 0.25, 0.10])
    return img.astype(np.float32)


def sheet(panels, path, cols=4):
    pw = max(img.shape[1] for _, img in panels)
    ph = max(img.shape[0] for _, img in panels)
    label_h, gap = 14, 6
    rows = (len(panels) + cols - 1) // cols
    out = np.full((rows * (ph + label_h + gap) + gap,
                   cols * (pw + gap) + gap, 3), 24, dtype=np.uint8)
    for i, (name, img) in enumerate(panels):
        y0 = gap + (i // cols) * (ph + label_h + gap)
        x0 = gap + (i % cols) * (pw + gap)
        p._draw_label(out, name.upper().replace("_", " "), x0 + 2, y0 + 3)
        out[y0 + label_h:y0 + label_h + img.shape[0],
            x0:x0 + img.shape[1]] = img
    p._write_png(path, out)
    return str(path)


def pixel_vs_upstream(scenes=("meridian", "colonnade"), width=640,
                      height=360):
    """Fork core vs upstream HEAD, same scene objects, one Renderer
    at a time (interleaved contexts corrupt on Mesa -- see
    benchmark_abba). Warmup frame first, then the compared frame."""
    import benchmark_abba
    import ashen_core as fork
    from ashen_core.examples import SCENES
    upstream = benchmark_abba.load_upstream()
    results = {}
    for name in scenes:
        scene, camera = SCENES[name](2.5)
        images = {}
        for label, module in (("upstream", upstream), ("fork", fork)):
            with module.Renderer(width, height) as renderer:
                renderer.render(scene, camera)  # warmup
                images[label] = renderer.render(scene, camera)
        report = pixel_diff(images["upstream"], images["fork"])
        results[name] = report
        if name == scenes[0]:
            p._write_png(PROOF / "wave14_pixel_upstream.png",
                         np.asarray(images["upstream"])[:, :, :3])
            p._write_png(PROOF / "wave14_pixel_fork.png",
                         np.asarray(images["fork"])[:, :, :3])
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-pixel", action="store_true",
                        help="skip the GL upstream comparison")
    args = parser.parse_args(argv)
    PROOF.mkdir(exist_ok=True)
    width, height = 480, 270
    start = time.perf_counter()
    result = p.render_passes(
        build_scene(), width=width, height=height, names=NAMES,
        passes=["full", "direct_indirect", "shadow_catcher"],
        emission={"lamp": ("#ffb347", 3.0)},
        transmission={"glass": 0.9}, shadow_catcher="ground")
    render_s = time.perf_counter() - start

    alpha = result.shadow_catcher[..., 3]
    ground = result.object_id == 1
    bg = plate(width, height)
    on_plate = p.composite_shadow_catcher(bg, result.shadow_catcher)
    # objects (beauty, ground excluded) alpha-over the plate+shadow
    beauty = result.preview("color").astype("float64") / 255.0
    obj_mask = (result.object_id > 1)[..., None]
    composite = np.where(obj_mask, beauty, on_plate[..., :3])
    composite_u8 = np.rint(np.clip(composite, 0, 1) * 255).astype(np.uint8)
    plate_u8 = np.rint(np.clip(bg, 0, 1) * 255).astype(np.uint8)

    di_errors = {}
    for lobe in ("diffuse", "glossy", "transmission", "volume"):
        di_errors[lobe] = float(np.abs(
            getattr(result, lobe + "_direct")
            + getattr(result, lobe + "_indirect")
            - getattr(result, lobe)).max())

    exr_path = PROOF / "wave14_shadow_aov_pixel.exr"
    result.save_exr(exr_path, compression="zip")
    back = p.load_exr(exr_path)
    channels = p.read_exr(exr_path)

    panels = [
        ("beauty", result.preview("color")),
        ("shadow_catcher", result.preview("shadow_catcher")),
        ("plate", plate_u8),
        ("objects+shadow on plate", composite_u8),
        ("shadow", result.preview("shadow")),
        ("ao", result.preview("ao")),
        ("diffuse_direct", result.preview("diffuse_direct")),
        ("diffuse_indirect", result.preview("diffuse_indirect")),
        ("glossy_direct", result.preview("glossy_direct")),
        ("glossy_indirect", result.preview("glossy_indirect")),
        ("transmission_direct", result.preview("transmission_direct")),
        ("volume_indirect", result.preview("volume_indirect")),
    ]
    png_path = sheet(panels, PROOF / "wave14_shadow_aov_pixel.png")

    stats = {
        "render_seconds": round(render_s, 2),
        "resolution": [width, height],
        "passes_rendered": result.names(),
        "pass_count": len(result.names()),
        "known_pass_count": len(p.KNOWN_PASS_NAMES),
        "shadow_catcher": {
            "objects": result.metadata["shadow_catcher"]["objects"],
            "lights": result.metadata["shadow_catcher"]["lights"],
            "rays": result.metadata["shadow_catcher"]["rays"],
            "ground_pixels": int(ground.sum()),
            "shadow_pixels_alpha_gt_0.99": int((alpha > 0.99).sum()),
            "transparent_pixels": int((alpha == 0).sum()),
            "alpha_outside_ground_max": float(alpha[~ground].max()),
            "alpha_vs_1_minus_shadow_max_err": float(np.abs(
                alpha[ground] - (1.0 - result.shadow[ground])).max()),
            "composite_lit_pixels_bg_identical": bool(np.array_equal(
                on_plate[alpha == 0, :3], bg[alpha == 0])),
        },
        "direct_indirect_pair_sum_max_err": di_errors,
        "volume_direct_max": float(np.abs(result.volume_direct).max()),
        "exr": {
            "bytes": exr_path.stat().st_size,
            "channels": len(channels),
            "has_shadow_catcher_rgba": all(
                f"shadow_catcher.{s}" in channels for s in "RGBA"),
            "reload_shadow_catcher_exact": bool(np.array_equal(
                back.shadow_catcher, result.shadow_catcher)),
            "reload_diffuse_direct_exact": bool(np.array_equal(
                back.diffuse_direct, result.diffuse_direct)),
            "reload_pass_count": len(back.names()),
        },
        "png_panels": [name for name, _ in panels],
        "png_bytes": Path(png_path).stat().st_size,
    }
    if args.skip_pixel:
        stats["pixel_vs_upstream"] = {"skipped": True}
    else:
        try:
            stats["pixel_vs_upstream"] = pixel_vs_upstream()
        except Exception as exc:  # GL/display unavailable: record, don't fake
            stats["pixel_vs_upstream"] = {
                "error": f"{type(exc).__name__}: {exc}"}
    json_path = PROOF / "wave14_shadow_aov_pixel.json"
    json_path.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    assert stats["pass_count"] == 29
    assert stats["shadow_catcher"]["shadow_pixels_alpha_gt_0.99"] > 100
    assert stats["shadow_catcher"]["alpha_outside_ground_max"] == 0.0
    assert max(di_errors.values()) < 1e-6
    assert stats["exr"]["reload_shadow_catcher_exact"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
