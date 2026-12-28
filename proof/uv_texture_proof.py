"""Wave-4 UV texture proof: core GL renderer + easy bridge, inspected.

Run from repo root (headless needs xvfb-run):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
    /tmp/ashen-venv/bin/python contrib/ashen_easy/proof/uv_texture_proof.py

Scene: checker crate (SceneGraph slot texture + active UVMap), brick
cylinder (EasyScene texture=), 4-quadrant sphere (tiling), checker ground
(uv_scale tiling). Control: identical geometry, flat materials.
Writes uv_texture.png / uv_texture_flat.png / uv_texture.json; asserts
checker contrast, quadrant colours, strong diff vs flat, and that
multilight (patched shader) still shades textured surfaces. Exit 1 on fail.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # contrib/

import numpy as np

from ashen_core.output import save_png
from ashen_core.renderer import Renderer
from ashen_easy import SceneGraph
from ashen_easy.lights import light_rig
from ashen_easy.multilight import install_multilight
from ashen_easy.scene_easy import EasyScene
from ashen_easy.textures import Texture, brick, checker

W, H = 960, 540


def quadrant_texture():
    rows = []
    for y in range(64):
        row = []
        for x in range(64):
            row.append("#e03028" if y < 32 and x < 32 else
                       "#28c840" if y < 32 else
                       "#2848e0" if x < 32 else "#f2f2f2")
        rows.append(row)
    return Texture.from_pixels(rows).with_params(filter="nearest", wrap="clamp")


def build(textured=True):
    g = SceneGraph(lighting="studio")
    g.add_box("Crate", size=(1.4, 1.4, 1.4), at=(-1.9, 0, 0.7),
              texture=checker(size=256, squares=8) if textured else None,
              color=None if textured else "grey")
    scene, camera = g.build_core(
        ground=None, camera=None)
    # brick cylinder + quadrant sphere + tiled ground via EasyScene parts
    easy = EasyScene(lighting="studio", ground=None,
                     camera="hero", target=(0, 0, 0.8), distance=8.5)
    easy.cylinder(radius=0.62, height=1.7, at=(0.1, 0.4, 0),
                  texture=brick(size=(256, 256), rows=8, cols=4) if textured else None,
                  color=None if textured else "terracotta")
    easy.sphere(radius=0.8, at=(1.95, -0.1, 0), rotate=(0, 0, 90),
                texture=quadrant_texture() if textured else None,
                color=None if textured else "grey", material="glossy")
    easy.box(size=(9, 7, 0.2), at=(0, 0.6, -0.2),
             texture=checker(size=256, squares=4, tiling=(6, 5),
                             color1="#3a4a3a", color2="#c8c0a8") if textured else None,
             color=None if textured else "sage")
    scene2, camera = easy.build()
    scene.objects.extend(scene2.objects)
    scene.ambient, scene.fog = 0.5, 0.0
    return scene, camera


def main():
    scene, camera = build(True)
    flat_scene, _ = build(False)
    with Renderer(width=W, height=H) as renderer:
        device = renderer.device
        img = renderer.render(scene, camera)
        again = renderer.render(scene, camera)
        flat = renderer.render(flat_scene, camera)
        with install_multilight(renderer, light_rig(
                "three_point", target=(0, 0, 0.8), scale=3.0)):
            multi = renderer.render(scene, camera)
    save_png(str(HERE / "uv_texture.png"), img)
    save_png(str(HERE / "uv_texture_flat.png"), flat)
    a = img.astype(int)
    diff = float(np.abs(a - flat.astype(int)).mean())
    multi_diff = float(np.abs(a - multi.astype(int)).mean())
    repeat_max = int(np.abs(a - again.astype(int)).max())
    # checker contrast: near-black and near-white pixels both present
    lum = a.mean(axis=2)
    dark_frac = float((lum < 45).mean())
    bright_frac = float((lum > 205).mean())
    # saturated red/green/blue texels from the quadrant sphere + brick
    red = float(((a[:, :, 0] > 130) & (a[:, :, 0] > a[:, :, 1] + 60)).mean())
    green = float(((a[:, :, 1] > 110) & (a[:, :, 1] > a[:, :, 0] + 50)).mean())
    blue = float(((a[:, :, 2] > 110) & (a[:, :, 2] > a[:, :, 0] + 50)).mean())
    checks = {
        "repeat_render_identical": repeat_max == 0,
        "textured_vs_flat_mean_diff_gt_8": diff > 8,
        "checker_dark_pixels_gt_1pct": dark_frac > 0.01,
        "checker_bright_pixels_gt_1pct": bright_frac > 0.01,
        "quadrant_red_present": red > 0.002,
        "quadrant_green_present": green > 0.002,
        "quadrant_blue_present": blue > 0.002,
        "multilight_textured_differs": multi_diff > 1,
        "image_std_gt_30": float(img.std()) > 30,
    }
    report = {"device": device, "size": [W, H], "checks": checks,
              "mean_diff_vs_flat": round(diff, 2),
              "mean_diff_multilight": round(multi_diff, 2),
              "dark_frac": round(dark_frac, 4),
              "bright_frac": round(bright_frac, 4),
              "red_frac": round(red, 4), "green_frac": round(green, 4),
              "blue_frac": round(blue, 4),
              "std": round(float(img.std()), 2),
              "pass": all(checks.values())}
    (HERE / "uv_texture.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
