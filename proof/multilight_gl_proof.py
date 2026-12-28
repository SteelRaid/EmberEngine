"""Real GL multi-light proof: stock one-sun vs sun+point+spot+area, 720p.

Run from repo root (headless needs xvfb-run):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
    /tmp/ashen-venv/bin/python contrib/ashen_easy/proof/multilight_gl_proof.py

Grey spheres/ground, dark ambient: colour in frame = light colour.
Writes multilight_gl_720p.png + multilight_stock_720p.png + multilight_gl.json
here; asserts left third is magenta-owned, right third cyan-owned, and the
multi frame differs strongly from stock. Exit 1 if any check fails.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # contrib/

from ashen_core.output import save_png
from ashen_core.renderer import Renderer
from ashen_easy.lights import light_rig
from ashen_easy.multilight import install_multilight, proof_lights
from ashen_easy.scene_easy import EasyScene

W, H = 1280, 720


def build_scene():
    easy = EasyScene(lighting="dramatic", ground="grey", ground_size=30,
                     camera="hero", target=(0, 0, 0.7), distance=9.5)
    easy.sphere(radius=0.85, at=(-1.5, 0, 0), color="grey", material="glossy")
    easy.sphere(radius=0.65, at=(0.1, 0.9, 0), color="grey", material="matte")
    easy.sphere(radius=0.75, at=(1.6, -0.2, 0), color="grey", material="glossy")
    easy.box(size=(0.9, 0.9, 1.6), at=(0.2, 2.2, 0), color="grey")
    scene, camera = easy.build()
    scene.ambient = 0.05  # dark: lights must do the work
    scene.fog = 0.0
    return scene, camera


def region_means(rgb):
    """Mean RGB of lower-2/3 left/right thirds (where light pools land)."""
    import numpy as np
    lower = rgb[H // 3:, :, :].astype(float)
    left = lower[:, : W // 3].reshape(-1, 3).mean(axis=0)
    right = lower[:, 2 * W // 3:].reshape(-1, 3).mean(axis=0)
    return [round(float(v), 1) for v in left], [round(float(v), 1) for v in right]


def main():
    scene, camera = build_scene()
    lights = proof_lights()  # warm sun + magenta point + cyan spot + violet area
    with Renderer(width=W, height=H) as renderer:
        device = renderer.device
        stock = renderer.render(scene, camera)
        with install_multilight(renderer, lights) as handle:
            multi = renderer.render(scene, camera)
            # set_lights between frames: real lights.py rig must also shade
            handle.set_lights(light_rig("three_point", target=(0, 0, 0.8),
                                        scale=3.0))
            rig_frame = renderer.render(scene, camera)
            handle.set_lights([])  # ml_count==0 -> stock sun fallback
            empty_frame = renderer.render(scene, camera)
        restored = renderer.render(scene, camera)
    save_png(str(HERE / "multilight_gl_720p.png"), multi)
    save_png(str(HERE / "multilight_stock_720p.png"), stock)
    import numpy as np
    left, right = region_means(multi)
    s_left, s_right = region_means(stock)
    diff = float(np.abs(multi.astype(int) - stock.astype(int)).mean())
    rig_diff = float(np.abs(rig_frame.astype(int) - stock.astype(int)).mean())
    restore_diff = float(np.abs(restored.astype(int) - stock.astype(int)).max())
    empty_diff = float(np.abs(empty_frame.astype(int) - stock.astype(int)).max())
    img = multi.astype(int)
    magenta_frac = float(((img[:, :W//2, 0] > img[:, :W//2, 2] + 30)).mean())
    cyan_frac = float(((img[:, W//2:, 2] > img[:, W//2:, 0] + 40)).mean())
    checks = {
        "left_magenta_R_gt_B": left[0] > left[2] + 15,
        "magenta_pixels_left_half_gt_3pct": magenta_frac > 0.03,
        "cyan_pixels_right_half_gt_3pct": cyan_frac > 0.03,
        "multi_differs_from_stock_meanabs_gt_10": diff > 10,
        "three_point_rig_differs_meanabs_gt_5": rig_diff > 5,
        "restore_returns_stock_exact": restore_diff == 0,
        "empty_rig_fallback_equals_stock": empty_diff == 0,
    }
    out = {"width": W, "height": H, "device": device,
           "lights": [l["name"] for l in lights],
           "multi_left_mean_rgb": left, "multi_right_mean_rgb": right,
           "stock_left_mean_rgb": s_left, "stock_right_mean_rgb": s_right,
           "mean_abs_diff_multi_vs_stock": round(diff, 2),
           "mean_abs_diff_three_point_vs_stock": round(rig_diff, 2),
           "magenta_pixel_frac_left": round(magenta_frac, 4),
           "cyan_pixel_frac_right": round(cyan_frac, 4),
           "restore_max_abs_diff": restore_diff, "empty_max_abs_diff": empty_diff, "checks": checks,
           "ok": all(checks.values())}
    (HERE / "multilight_gl.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
