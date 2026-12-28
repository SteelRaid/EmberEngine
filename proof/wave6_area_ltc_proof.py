"""Wave-6 proof: area-light LTC shading + PCSS soft shadows, real GL 720p.

Run from repo root (headless needs xvfb-run):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \\
    /tmp/ashen-venv/bin/python contrib/ashen_easy/proof/wave6_area_ltc_proof.py

One warm softbox over grey spheres/box on grey ground, dark ambient.
Small (0.7m) vs big (4.5m) softbox at the same total power, each with
and without shadows: the big light's shadow must have a measurably
wider penumbra (intermediate-drop pixels) than the small light's, the
umbra must go dark, lit ground must stay lit, and a cyan strip light
must throw an elongated LTC highlight on the glossy sphere. CPU side:
LTC vs brute-force quadrature error + exact sampled visibility
gradient. Writes wave6_area_ltc.png (contact sheet) +
wave6_area_ltc.json here. Exit 1 if any check fails.
"""
import json
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # contrib/

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_core.output import save_png
from ashen_core.renderer import Renderer
from ashen_core.scene import Camera
from ashen_easy import area_ltc as ltc
from ashen_easy.multilight import install_multilight
from ashen_easy.scene_easy import EasyScene

W, H = 1280, 720
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)


def build_scene():
    easy = EasyScene(lighting="dramatic", ground="grey", ground_size=60,
                     camera="hero", target=(0, 0, 0.7), distance=10)
    easy.sphere(radius=0.85, at=(-1.4, 0.0, 0), color="grey",
                material="glossy")
    easy.sphere(radius=0.65, at=(1.5, 0.4, 0), color="grey",
                material="glossy")
    easy.box(size=(1.1, 1.1, 1.8), at=(0.1, 1.9, 0), color="grey")
    scene, _camera = easy.build()
    scene.ambient = 0.05          # dark: the softbox does the work
    scene.fog = 0.0
    camera = Camera.look_at((0.0, -7.6, 4.4), (0.0, 0.3, 0.5), fov=42)
    return scene, camera


def softbox(size, cast_shadow=True, power=90.0):
    return [{"type": "area", "name": "softbox",
             "position": (-1.2, -2.2, 4.6), "target": (0.1, 0.4, 0.3),
             "width": size, "height": size, "power": power,
             "color": (1.0, 0.85, 0.62), "cast_shadow": cast_shadow}]


def strip_light():
    return [{"type": "area", "name": "strip",
             "position": (-3.2, -2.6, 3.0), "target": (-1.4, 0.0, 0.8),
             "width": 0.35, "height": 3.6, "power": 70.0,
             "color": (0.25, 0.75, 1.0), "cast_shadow": False}]


def shadow_stats(unshadowed, shadowed):
    """Drop image analysis: umbra / penumbra / lit pixel accounting.

    drop = luminance removed by the shadow. Umbra pixels lose most of
    their light, penumbra pixels lose an intermediate fraction of the
    maximum drop -- a softer shadow has more of the latter relative to
    its total shadow footprint.
    """
    drop = (unshadowed.astype(float) - shadowed.astype(float)).mean(axis=2)
    base = unshadowed.astype(float).mean(axis=2)
    max_drop = float(np.percentile(drop, 99.5))
    shadow = drop > 0.12 * max_drop
    penumbra = (drop > 0.25 * max_drop) & (drop < 0.75 * max_drop)
    umbra = drop > 0.85 * max_drop
    lit = base > 60
    return {
        "max_drop": round(max_drop, 1),
        "shadow_px": int(shadow.sum()),
        "penumbra_px": int(penumbra.sum()),
        "umbra_px": int(umbra.sum()),
        "penumbra_ratio": round(float(penumbra.sum())
                                / max(int(shadow.sum()), 1), 4),
        "lit_mean_lum": round(float(base[lit].mean()), 1) if lit.any() else 0,
        "shadowed_lit_mean_lum": round(
            float(shadowed.astype(float).mean(axis=2)[lit].mean()), 1)
        if lit.any() else 0,
    }


def highlight_aspect(frame):
    """Cyan highlight shape on the left glossy sphere: bright-cyan pixel
    bbox aspect (height/width). A vertical strip light -> tall highlight."""
    img = frame.astype(int)
    cyan = (img[:, :, 2] > 200) & (img[:, :, 2] > img[:, :, 0] + 55)
    cyan[:, W // 2:] = False              # left sphere only
    cyan[int(H * 0.62):, :] = False       # above the ground pool
    ys, xs = np.nonzero(cyan)
    if len(xs) < 50:
        return {"cyan_px": int(len(xs)), "aspect_h_w": 0.0}
    h = int(ys.max() - ys.min() + 1)
    w = int(xs.max() - xs.min() + 1)
    return {"cyan_px": int(len(xs)), "bbox_h": h, "bbox_w": w,
            "aspect_h_w": round(h / max(w, 1), 2)}


def cpu_validation():
    """LTC vs quadrature + exact visibility gradient (ground truth)."""
    soft = {"type": "area", "position": (0, 0, 3), "target": (0, 0, 0),
            "width": 2.0, "height": 1.0, "power": 30.0,
            "color": (1.0, 1.0, 1.0)}
    cases = [
        ({}, (0, 0, 0), (0, 0, 1), 0.55, 0.0),
        ({}, (0, 0, 0), (0.6, 0, 0.8), 0.3, 0.0),
        ({"position": (1.5, 0, 2.5), "width": 2, "height": 2},
         (0, 0, 0), (0.6, 0, 0.8), 0.55, 1.0),
        ({"position": (-2, 0, 2), "width": 3, "height": 1},
         (0, 0, 0), (0.94, 0, 0.34), 0.15, 1.0),
        ({"position": (0, 0, 1.2), "width": 4, "height": 4},
         (0, 0, 0), (0, 0, 1), 0.8, 0.0),
        ({"position": (0, 0, 5), "width": 1, "height": 1},
         (0, 0, 0), (0, 0, 1), 0.1, 1.0),
        ({"position": (0.5, -1, 2), "width": 0.4, "height": 3},
         (0.3, 0.2, 0), (0.3, -0.4, 0.87), 0.25, 1.0),
        ({"shape": "disk", "width": 2.0}, (0, 0, 0), (0.6, 0, 0.8),
         0.35, 0.0),
    ]
    errors = []
    for overrides, point, view, rough, metal in cases:
        light = {**soft, **overrides}
        view = tuple(v / math.sqrt(sum(c * c for c in view)) for v in view)
        got = ltc.ltc_shade(point, (0, 0, 1), view, (0.7, 0.7, 0.7),
                            light, roughness=rough, metallic=metal)
        truth = ltc.rect_quadrature(point, (0, 0, 1), view,
                                    (0.7, 0.7, 0.7), light,
                                    roughness=rough, metallic=metal,
                                    grid=160)
        for k in range(3):
            if truth[k] > 0.01:
                errors.append(abs(got[k] - truth[k]) / truth[k])
    light = {**soft, "position": (0, 0, 4), "width": 2.0, "height": 2.0}
    ball = [{"sphere": ((0, 0, 1.0), 0.7)}]
    gradient = [round(ltc.area_visibility((x, 0, 0), (0, 0, 1), light,
                                          ball, samples=24), 3)
                for x in (0.0, 0.8, 1.0, 1.2, 1.4, 4.0)]
    return {
        "ltc_vs_quadrature_median_rel_err": round(statistics.median(errors), 4),
        "ltc_vs_quadrature_max_rel_err": round(max(errors), 4),
        "quadrature_channels": len(errors),
        "visibility_gradient_x_0_to_4": gradient,
    }


def main():
    scene, camera = build_scene()
    started = time.perf_counter()
    with Renderer(width=W, height=H) as renderer:
        device = renderer.device
        stock = renderer.render(scene, camera)
        frames, stats = {}, {}
        for label, size in (("small", 0.7), ("big", 4.5)):
            with install_multilight(renderer, softbox(size),
                                    shadows=True) as handle:
                t0 = time.perf_counter()
                frames[label + "_shadow"] = renderer.render(scene, camera)
                stats[label + "_frame_ms"] = round(
                    (time.perf_counter() - t0) * 1000, 1)
                stats[label + "_atlas"] = dict(handle.stats)
                handle.set_lights(softbox(size, cast_shadow=False))
                frames[label + "_unshadowed"] = renderer.render(scene, camera)
                handle.set_lights(softbox(size))
                frames[label + "_shadows_off"] = renderer.render(
                    scene, camera, shadows=False)
        with install_multilight(renderer, strip_light()) as handle:
            frames["strip"] = renderer.render(scene, camera)
        restored = renderer.render(scene, camera)

    save_png(str(HERE / "wave6_area_big_shadow_720p.png"),
             frames["big_shadow"])
    save_png(str(HERE / "wave6_area_strip_720p.png"), frames["strip"])

    small = shadow_stats(frames["small_unshadowed"], frames["small_shadow"])
    big = shadow_stats(frames["big_unshadowed"], frames["big_shadow"])
    strip = highlight_aspect(frames["strip"])
    cpu = cpu_validation()

    def panel(frame):
        return Image.fromarray(frame).resize((640, 360))

    sheet = Image.new("RGB", (1280, (360 + 30) * 3), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    panels = [
        ("1 small softbox 0.7m, LTC, no shadow", frames["small_unshadowed"]),
        ("2 small softbox PCSS shadow (hard edge)", frames["small_shadow"]),
        ("3 big softbox 4.5m, LTC, no shadow", frames["big_unshadowed"]),
        ("4 big softbox PCSS shadow (wide penumbra)", frames["big_shadow"]),
        ("5 cyan strip light: elongated LTC highlight", frames["strip"]),
        ("6 stock one-sun (restored)", restored),
    ]
    for idx, (label, frame) in enumerate(panels):
        x, y = (idx % 2) * 640, (idx // 2) * 390
        sheet.paste(panel(frame), (x, y))
        draw.text((x + 10, y + 365), label, font=FONT, fill=(235, 240, 250))
    sheet.save(HERE / "wave6_area_ltc.png")

    checks = {
        "atlas_one_tile_per_area_light":
            stats["small_atlas"]["tiles_used"] == 1
            and stats["big_atlas"]["tiles_used"] == 1
            and stats["big_atlas"]["shadow_lights"] == ["softbox"]
            and stats["big_atlas"]["dropped"] == [],
        "casters_rendered": stats["big_atlas"]["caster_vertices"] > 1000,
        "small_shadow_exists": small["shadow_px"] > 3000
            and small["umbra_px"] > 500,
        "big_shadow_exists": big["shadow_px"] > 3000,
        "big_penumbra_wider_than_small":
            big["penumbra_ratio"] > small["penumbra_ratio"] * 1.4
            and big["penumbra_px"] > small["penumbra_px"],
        "lit_ground_stays_lit":
            big["shadowed_lit_mean_lum"] > 0.55 * big["lit_mean_lum"],
        "shadows_off_equals_unshadowed_exact":
            int(np.abs(frames["big_shadows_off"].astype(int)
                       - frames["big_unshadowed"].astype(int)).max()) == 0,
        "restore_returns_stock_exact":
            int(np.abs(restored.astype(int) - stock.astype(int)).max()) == 0,
        "strip_highlight_elongated": strip["cyan_px"] > 40
            and strip["aspect_h_w"] > 1.4,
        "ltc_median_err_under_12pct":
            cpu["ltc_vs_quadrature_median_rel_err"] < 0.12,
        "visibility_gradient_umbra_to_lit":
            cpu["visibility_gradient_x_0_to_4"][0] == 0.0
            and cpu["visibility_gradient_x_0_to_4"][-1] == 1.0
            and all(0.0 < v < 1.0
                    for v in cpu["visibility_gradient_x_0_to_4"][1:-1]),
    }
    report = {
        "width": W, "height": H, "device": device,
        "small_softbox": small, "big_softbox": big, "strip": strip,
        "cpu": cpu, "stats": stats, "checks": checks,
        "ok": all(checks.values()),
        "wall_seconds": round(time.perf_counter() - started, 1),
        "limits": "PCSS one centre depth map per area light; receivers "
                  "beyond the 120deg tile frustum unshadowed; LTC "
                  "roughness clamped 0.05..1",
    }
    (HERE / "wave6_area_ltc.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
