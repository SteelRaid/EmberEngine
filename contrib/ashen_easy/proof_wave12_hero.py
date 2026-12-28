"""Wave12 hero proof: core PBR + multilight + AgX, integrated, 720p.

One scene (proof_pbr_hero stone normal/AO + transmission glass + emissive
+ alpha blend/mask, plus a metal/dielectric roughness row), one camera,
three renders at 1280x720:
  stock       Core one-sun + baked exp/gamma tonemap
  multilight  sun+point+spot+area+point via multilight.install_multilight
  hero        multilight + AgX (color_management.patch_agx_fragment)
Writes proof/wave12_hero{,_stock,_multilight}.png + wave12_hero.json and
asserts pixel checks. Run: xvfb-run -a python proof_wave12_hero.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE))
from ashen_core import Camera, Material, Renderer  # noqa: E402

import color_management as cm  # noqa: E402
import lights as L  # noqa: E402
import multilight as ml  # noqa: E402
from proof_pbr_hero import build_scene, sphere  # noqa: E402

OUT = HERE / "proof"


def hero_scene():
    scene = build_scene()
    row = [("#d4af37", 0.18, 1.0), ("#b87333", 0.32, 1.0),
           ("#e8ecef", 0.06, 1.0), ("#c0272d", 0.35, 0.0),
           ("#f2f0eb", 0.85, 0.0)]  # gold copper chrome red matte-white
    for i, (colour, rough, metal) in enumerate(row):
        scene.add(sphere(0.34), Material(colour, roughness=rough,
                                          metallic=metal),
                  position=(-1.8 + 0.9 * i, -1.7, 0.34))
    return scene


def rig():
    return [
        L.sun(name="key_sun", direction=(-0.5, -0.45, 0.75), power=1.1,
              color="#fff1dd"),
        L.point(name="warm_left", position=(-3.4, -2.0, 2.2), power=30.0,
                color="#ff9a3d", radius=0.25),
        L.spot(name="cool_right", position=(3.6, -2.0, 4.2),
               target=(0, 0, 1.2), power=120.0, color="#3da9ff",
               cone_deg=50, blend=0.5),
        L.area(name="soft_top", position=(0, -3.5, 5.0),
               target=(0, 0.5, 1.0), power=18.0, color="#cfe8ff",
               width=3.0, height=1.5),
        L.point(name="magenta_back", position=(0, 3.5, 3.0), power=10.0,
                color="#ff3d9a", radius=0.3),
    ]


def stats(img):
    flat = img.reshape(-1, 3).astype(float)
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(v), 1) for v in flat.mean(axis=0)],
        "clipped_frac": round(float((img.max(axis=2) >= 254).mean()), 4),
        "black_frac": round(float((img.max(axis=2) <= 4).mean()), 4),
    }


def main():
    OUT.mkdir(exist_ok=True)
    scene, lights = hero_scene(), rig()
    camera = Camera.look_at((4.4, -7.4, 3.7), (0, 0.8, 1.8), fov=42)
    _, stock_frag = ml.stock_shaders()
    agx_frag = cm.patch_agx_fragment(stock_frag)
    frames, times = {}, {}
    with Renderer(1280, 720, shadow_size=1536, samples=4) as renderer:
        for name, frag in (("stock", None), ("multilight", stock_frag),
                           ("hero", agx_frag)):
            t0 = time.perf_counter()
            if name == "stock":
                frames[name] = renderer.render(scene, camera)
            else:
                with ml.install_multilight(renderer, lights,
                                           fragment_shader=frag):
                    frames[name] = renderer.render(scene, camera)
            times[name] = round((time.perf_counter() - t0) * 1000)
        device = {k: str(v) for k, v in renderer.device.items()}
    for name, img in frames.items():
        suffix = "" if name == "hero" else f"_{name}"
        Image.fromarray(img).save(OUT / f"wave12_hero{suffix}.png")

    a, b, c = (frames[k].astype(float) for k in ("stock", "multilight",
                                                 "hero"))
    bright = b.max(axis=2) > 240
    sat = lambda img: float((img.max(axis=2) - img.min(axis=2))[bright].mean())
    centre = c[290:440, 540:740].reshape(-1, 3).mean(axis=0)
    # floor patches under warm point (left) / cool spot (right)
    warm_cool = lambda img: (
        float((img[520:680, 80:380, 0] - img[520:680, 80:380, 2]).mean()),
        float((img[520:680, 950:1250, 0]
               - img[520:680, 950:1250, 2]).mean()))
    left_rb, right_rb = warm_cool(c)
    s_left, s_right = warm_cool(a)  # stock baseline: bricks/sky skew raw R-B
    checks = {
        "all_1280x720": all(f.shape == (720, 1280, 3)
                            for f in frames.values()),
        "multilight_changes_frame": float(np.abs(b - a).mean()) > 8,
        "agx_changes_frame": float(np.abs(c - b).mean()) > 3,
        "agx_highlight_desat_cpu": min(cm.agx((8.0, 0.5, 0.1))) > 0.5
        and (max(cm.agx((8.0, 0.5, 0.1)))
             - min(cm.agx((8.0, 0.5, 0.1)))) < 0.4,
        "agx_highlight_desaturates": sat(c) < sat(b),
        "warm_left_cool_right_vs_stock": (left_rb - s_left) > (right_rb - s_right) + 5,
        "emissive_core_through_glass": bool(centre[0] > centre[2] + 25),
        "hero_rich_not_black": stats(frames["hero"])["unique_colours"] > 15000
        and stats(frames["hero"])["black_frac"] < 0.02,
        "hero_no_black_blobs": int((c.max(axis=2) <= 8).sum()) < 50,
        "cpu_agx_mid_grey": abs(cm.agx((0.18, 0.18, 0.18))[0] - 0.497) < 0.01,
    }
    report = {
        "scene": "core PBR hero (normal/AO stone, transmission glass, "
                 "emissive, alpha blend/mask) + 5-sphere metal/dielectric row",
        "lights": [f"{l.kind}:{l.name} power={l.power}" for l in lights],
        "agx": "GLSL twin of color_management.agx, exposure 0 stops; "
               "sky shader + fog/transmission/mirror blend stay "
               "display-referred as stock",
        "render_ms": times, "device": device,
        "frames": {k: stats(v) for k, v in frames.items()},
        "mean_abs_diff": {"multilight_vs_stock": round(float(np.abs(b - a).mean()), 2),
                          "agx_vs_multilight": round(float(np.abs(c - b).mean()), 2)},
        "bright_saturation": {"multilight": round(sat(b), 1),
                              "agx": round(sat(c), 1)},
        "hero_left_right_RminusB": [round(left_rb, 1), round(right_rb, 1)],
        "stock_left_right_RminusB": [round(s_left, 1), round(s_right, 1)],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave12_hero.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
