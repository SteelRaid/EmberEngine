"""Wave-5 proof: point + spot shadows via the shadow atlas, real GL 720p.

Run from repo root (headless needs xvfb-run):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
    /tmp/ashen-venv/bin/python contrib/ashen_easy/proof/wave5_shadow_atlas_proof.py

Grey spheres/box on grey ground, dark ambient: colour = light colour.
Magenta point (left) + cyan spot (right) + weak warm sun (stock map).
Renders unshadowed / both-shadowed / point-only / spot-only / shadows-off
/ restored-stock, asserts each light's shadow lands on its own side of
frame with its own colour removed, and writes a labelled contact sheet
(including the atlas depth tiles) + JSON here. Exit 1 if any check fails.
"""
import json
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
from ashen_easy.multilight import install_multilight
from ashen_easy.scene_easy import EasyScene

W, H = 1280, 720
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)


def build_scene():
    easy = EasyScene(lighting="dramatic", ground="grey", ground_size=60,
                     camera="hero", target=(0, 0, 0.7), distance=10)
    easy.sphere(radius=0.85, at=(-1.7, 0.0, 0), color="grey",
                material="glossy")
    easy.sphere(radius=0.75, at=(1.7, 0.2, 0), color="grey",
                material="glossy")
    easy.box(size=(0.9, 0.9, 1.7), at=(0.0, 1.7, 0), color="grey")
    scene, _camera = easy.build()
    scene.ambient = 0.06          # dark: lights must do the work
    scene.fog = 0.0
    camera = Camera.look_at((0.0, -7.4, 4.3), (0.0, 0.3, 0.5), fov=42)
    return scene, camera


def lights(point_shadow=True, spot_shadow=True):
    return [
        {"type": "sun", "name": "sun", "direction": (-0.4, -0.3, 0.86),
         "power": 0.25, "color": (1.0, 0.78, 0.52)},
        {"type": "point", "name": "magenta_point",
         "position": (-3.6, -1.8, 2.0), "power": 34.0,
         "color": (1.0, 0.08, 0.35), "radius": 0.12,
         "cast_shadow": point_shadow},
        {"type": "spot", "name": "cyan_spot", "position": (3.8, -1.6, 3.6),
         "target": (1.7, 0.2, 0.3), "cone_deg": 50, "blend": 0.45,
         "power": 115.0, "color": (0.05, 0.55, 1.0), "radius": 0.12,
         "cast_shadow": spot_shadow},
    ]


def drop_stats(unshadowed, frame):
    """Per-half luminance-drop sums + shadow-pixel counts/channel drops."""
    diff = unshadowed.astype(int) - frame.astype(int)
    lum = diff.mean(axis=2)
    out = {}
    for side, cols in (("left", slice(0, W // 2)),
                       ("right", slice(W // 2, W))):
        side_lum = lum[:, cols]
        mask = side_lum > 25
        out[side] = {
            "drop_sum": int(np.clip(side_lum, 0, None).sum()),
            "shadow_px": int(mask.sum()),
            "channel_drop": [round(float(diff[:, cols, k][mask].mean()), 1)
                             if mask.any() else 0.0 for k in range(3)],
        }
    return out


def atlas_panel(depth, plan):
    """Atlas depth -> RGB panel: bright = near caster, dark = empty/far,
    tile grid + labels (point faces P0..P5, spot S)."""
    size = depth.shape[0]
    img = np.sqrt(np.clip((1.0 - depth) * 6.0, 0, 1))  # depth is near 1
    rgb = np.stack([img * 255, img * 200, 40 + img * 120], axis=2)
    panel = Image.fromarray(rgb.astype("uint8")).resize((640, 640))
    draw = ImageDraw.Draw(panel)
    scale = 640 / size
    names = {}
    for tile, (index, face, x, y) in enumerate(plan.tiles):
        label = f"P{face}" if face >= 0 else "SPOT"
        names[tile] = label
        # depth array row 0 is top; tile y is GL bottom-origin.
        top = size - y - plan.tile_size
        box = [x * scale, top * scale, (x + plan.tile_size) * scale - 1,
               (top + plan.tile_size) * scale - 1]
        draw.rectangle(box, outline=(255, 220, 80), width=2)
        draw.text((box[0] + 8, box[1] + 6), label, font=FONT,
                  fill=(255, 240, 180))
    return panel


def contact_sheet(panels):
    """panels: [(label, PIL image 640x360 or 640x640)] -> sheet image."""
    label_h = 30
    sheet = Image.new("RGB", (1280, (360 + label_h) * 2 + 640 + label_h),
                      (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    positions = [(0, 0), (640, 0), (0, 390), (640, 390), (320, 780)]
    for (label, img), (x, y) in zip(panels, positions):
        sheet.paste(img, (x, y))
        draw.text((x + 10, y + img.height + 5), label, font=FONT,
                  fill=(235, 240, 250))
    return sheet


def main():
    scene, camera = build_scene()
    started = time.perf_counter()
    with Renderer(width=W, height=H) as renderer:
        device = renderer.device
        stock = renderer.render(scene, camera)
        with install_multilight(renderer, lights()) as handle:
            unshadowed = renderer.render(scene, camera)
            unshadowed_no_sun = renderer.render(scene, camera,
                                                shadows=False)
        with install_multilight(renderer, lights(),
                                shadows=True) as handle:
            t0 = time.perf_counter()
            both = renderer.render(scene, camera)
            frame_ms = (time.perf_counter() - t0) * 1000
            stats = dict(handle.stats)
            plan = handle.atlas.plan
            depth = handle.atlas.read_depth()
            handle.set_lights(lights(spot_shadow=False))
            point_only = renderer.render(scene, camera)
            handle.set_lights(lights(point_shadow=False))
            spot_only = renderer.render(scene, camera)
            handle.set_lights(lights())
            shadows_off = renderer.render(scene, camera, shadows=False)
        # Full atlas: 2 points (12 tiles) + 4 spots (4 tiles) = 16/16.
        full_rig = [
            {"type": "point", "name": "p_red", "position": (-3.5, -2, 2.5),
             "power": 30.0, "color": (1, 0.1, 0.1)},
            {"type": "point", "name": "p_green", "position": (3.5, 2.5, 2.5),
             "power": 30.0, "color": (0.1, 1, 0.3)},
        ] + [{"type": "spot", "name": f"s{i}",
              "position": (-3 + 2 * i, -3.5, 4.0), "target": (0, 0.5, 0),
              "cone_deg": 55, "power": 60.0,
              "color": (0.3, 0.5, 1.0)} for i in range(4)]
        with install_multilight(renderer, full_rig, shadows=True) as handle:
            full_frame = renderer.render(scene, camera)
            full_stats = dict(handle.stats)
        # Overflow: 3 points need 18 tiles > 16 -> third reported dropped,
        # still renders (unshadowed), never crashes or half-shadows.
        over_rig = full_rig[:2] + [
            {"type": "point", "name": "p_extra", "position": (0, -3, 3),
             "power": 30.0, "color": (1, 1, 0.2)}]
        with install_multilight(renderer, over_rig, shadows=True) as handle:
            over_frame = renderer.render(scene, camera)
            over_stats = dict(handle.stats)
        restored = renderer.render(scene, camera)

    save_png(str(HERE / "wave5_shadow_both_720p.png"), both)
    save_png(str(HERE / "wave5_shadow_unshadowed_720p.png"), unshadowed)

    def panel(frame):
        return Image.fromarray(frame).resize((640, 360))

    sheet = contact_sheet([
        ("1 unshadowed (multilight, no atlas)", panel(unshadowed)),
        ("2 BOTH shadows: magenta point + cyan spot + sun", panel(both)),
        ("3 point shadow only (spot cast_shadow=False)", panel(point_only)),
        ("4 spot shadow only (point cast_shadow=False)", panel(spot_only)),
        ("5 shadow atlas depth tiles (P0-P5 point faces, SPOT)",
         atlas_panel(depth, plan)),
    ])
    sheet.save(HERE / "wave5_shadow_atlas.png")

    both_drop = drop_stats(unshadowed, both)
    point_drop = drop_stats(unshadowed, point_only)
    spot_drop = drop_stats(unshadowed, spot_only)
    # Atlas occupancy: used tiles hold casters, unused tiles stay at far.
    used = np.zeros_like(depth, dtype=bool)
    for _index, _face, x, y in plan.tiles:
        top = plan.atlas_size - y - plan.tile_size
        used[top:top + plan.tile_size, x:x + plan.tile_size] = True
    checks = {
        "tiles_7_of_16_no_dropped": stats["tiles_used"] == 7
            and stats["dropped"] == []
            and stats["shadow_lights"] == ["magenta_point", "cyan_spot"],
        "casters_rendered": stats["caster_vertices"] > 1000,
        "left_shadow_pixels_gt_1500": both_drop["left"]["shadow_px"] > 1500,
        "right_shadow_pixels_gt_1500": both_drop["right"]["shadow_px"] > 1500,
        "left_shadow_removes_magenta_R_gt_B":
            both_drop["left"]["channel_drop"][0]
            > both_drop["left"]["channel_drop"][2] + 10,
        "right_shadow_removes_cyan_B_gt_R":
            both_drop["right"]["channel_drop"][2]
            > both_drop["right"]["channel_drop"][0] + 10,
        # Point shadow stretches right/back from the low left light, so
        # attribute it by colour removed (magenta R), not just by side.
        "point_only_removes_magenta":
            point_drop["left"]["drop_sum"] > point_drop["right"]["drop_sum"]
            and point_drop["left"]["channel_drop"][0]
            > point_drop["left"]["channel_drop"][2] + 20
            and point_drop["right"]["channel_drop"][0]
            > point_drop["right"]["channel_drop"][2] + 20,
        "spot_only_darkens_right_mostly":
            spot_drop["right"]["drop_sum"] > 2 * spot_drop["left"]["drop_sum"],
        "both_darker_than_either_alone":
            both_drop["left"]["drop_sum"] + both_drop["right"]["drop_sum"]
            > 1.15 * max(point_drop["left"]["drop_sum"]
                         + point_drop["right"]["drop_sum"],
                         spot_drop["left"]["drop_sum"]
                         + spot_drop["right"]["drop_sum"]),
        "shadows_off_equals_unshadowed_exact":
            int(np.abs(shadows_off.astype(int)
                       - unshadowed_no_sun.astype(int)).max()) == 0,
        "restore_returns_stock_exact":
            int(np.abs(restored.astype(int) - stock.astype(int)).max()) == 0,
        "atlas_used_tiles_hold_casters":
            float((depth[used] < 0.999).mean()) > 0.03,
        "atlas_unused_tiles_empty":
            bool((depth[~used] >= 0.999).all()),
        "full_atlas_16_of_16_tiles": full_stats["tiles_used"] == 16
            and full_stats["dropped"] == []
            and len(full_stats["shadow_lights"]) == 6,
        "full_atlas_frame_differs": float(np.abs(
            full_frame.astype(int) - unshadowed.astype(int)).mean()) > 5,
        "overflow_point_dropped_reported": over_stats["dropped"] == ["p_extra"]
            and over_stats["tiles_used"] == 12,
        # No shadow acne in the bright magenta pool (bottom-left, no
        # occluder between it and the point light).
        "no_acne_in_lit_pool": float(np.abs(
            both[540:, :320].astype(int)
            - unshadowed[540:, :320].astype(int)).mean()) < 3.0,
    }
    out = {"width": W, "height": H, "device": device,
           "lights": [l["name"] for l in lights()],
           "atlas_stats": stats,
           "full_atlas_stats": full_stats, "overflow_stats": over_stats, "plan": plan.describe(),
           "frame_ms_both_shadows": round(frame_ms, 1),
           "drop_both": both_drop, "drop_point_only": point_drop,
           "drop_spot_only": spot_drop,
           "atlas_used_tile_caster_frac":
               round(float((depth[used] < 0.999).mean()), 4),
           "checks": checks, "ok": all(checks.values()),
           "wall_seconds": round(time.perf_counter() - started, 1)}
    (HERE / "wave5_shadow_atlas.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
