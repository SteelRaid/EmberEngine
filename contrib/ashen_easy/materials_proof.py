"""Materials proof sheet: render every preset with the real Ashen Core.

    xvfb-run -a python contrib/ashen_easy/materials_proof.py

Writes proof/materials.png (labelled sheet, one tile per preset) and
proof/materials.json (per-preset render stats + failure list).
Each tile is the same scene -- a sphere plus a flat slab of the preset on
a neutral ground, studio rig on a mid-tone sky, reflection_z=0 so the
glass/water/mirror reflection term acts on the slab top -- rendered by
ashen_core.Renderer.  Only the material changes between tiles, so tiles
are directly comparable.  A preset fails if its tile is (near-)identical
to the empty scene, flat/unshaded, or a near-duplicate of another tile.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # materials.py (no package __init__ side effects)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "Ashen Core", "src")))

import materials as mat  # noqa: E402

TILE_W, TILE_H, LABEL_H, COLS = 240, 180, 30, 6
CATEGORIES = ("metal", "glass", "glow", "flag", "map", "basic")
BAND = {"metal": "#8a6d3b", "glass": "#3b6d8a", "glow": "#7b3b8a",
        "flag": "#8a3b3b", "map": "#3b8a5a", "basic": "#555555"}


def _sphere(radius=0.85, sides=48, rings=20):
    from ashen_core.geometry import lathe
    profile = []
    for i in range(rings + 1):
        a = -math.pi / 2 + math.pi * i / rings
        profile.append((max(radius * math.cos(a), radius * 0.001),
                        radius + radius * math.sin(a)))
    return lathe(profile, sides)


def _scene(spec):
    """(Scene, Camera) for one preset; spec=None renders the empty baseline."""
    from ashen_core import Camera, Material
    from ashen_core.geometry import box

    rig = mat.light_rig("studio").replace(
        horizon=(0.32, 0.38, 0.45), zenith=(0.16, 0.22, 0.31),
        ambient=0.55, reflection_z=0.0)
    scene = rig.to_scene()
    scene.add(box(80, 80, 0.1), Material("#6b7280", roughness=0.95),
              position=(0, 0, -0.1), casts_shadow=False)
    if spec is not None:
        real = spec.to_ashen()
        scene.add(_sphere(), real, position=(-0.55, 0.35, 0.0))
        # flat slab in front: shows flat colour + reflection_z term
        scene.add(box(2.3, 1.15, 0.09), real, position=(0.75, -1.05, 0.0))
    camera = Camera.look_at((3.4, -4.6, 2.9), (0, -0.1, 0.65), fov=40)
    return scene, camera


def render_all():
    """Return (ordered_specs, tiles, empty_tile, device, seconds)."""
    import numpy as np
    from ashen_core.renderer import Renderer

    specs = [mat.material(name) for cat in CATEGORIES
             for name in mat.list_materials(cat)]
    start = time.perf_counter()
    with Renderer(width=TILE_W, height=TILE_H, shadow_size=512, samples=1) as r:
        device = r.device
        empty = np.asarray(r.render(*_scene(None)), dtype=np.int16)
        tiles = [np.asarray(r.render(*_scene(spec)), dtype=np.int16)
                 for spec in specs]
    return specs, tiles, empty, device, time.perf_counter() - start


def analyse(specs, tiles, empty):
    """Per-preset stats; failures = invisible / unshaded / duplicate tile."""
    import numpy as np

    rows, failures = [], []
    for spec, tile in zip(specs, tiles):
        diff = np.abs(tile - empty)
        changed = float((diff.max(axis=2) > 12).mean())
        centre = tile[TILE_H // 4:3 * TILE_H // 4, TILE_W // 4:3 * TILE_W // 4]
        std = float(centre.std())
        row = {"name": spec.name, "category": spec.category,
               "color": spec.color, "roughness": spec.roughness,
               "metallic": spec.metallic, "grain": spec.grain,
               "reflection": spec.reflection,
               "changed_vs_empty": round(changed, 4),
               "centre_std": round(std, 2),
               "centre_mean_rgb": [round(float(v), 1)
                                   for v in centre.reshape(-1, 3).mean(axis=0)]}
        rows.append(row)
        if changed < 0.02:
            failures.append(f"{spec.name}: invisible (changed={changed:.3f})")
        if std < 4.0:
            failures.append(f"{spec.name}: unshaded/flat (centre_std={std:.2f})")
    # Duplicate check on object pixels only (mask = changed vs empty in
    # either tile); whole-tile diff is ~80% identical background and
    # flags every pair of whites.  Object MAD < 4/255 = look-alike.
    masks = [(np.abs(tile - empty).max(axis=2) > 12) for tile in tiles]
    closest = []
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            mask = masks[i] | masks[j]
            mad = float(np.abs(tiles[i] - tiles[j])[mask].mean())
            closest.append((mad, specs[i].name, specs[j].name))
            if mad < 4.0:
                failures.append(
                    f"near-duplicate tiles: {specs[i].name} vs {specs[j].name} "
                    f"(object_mean_abs_diff={mad:.2f})")
    closest.sort()
    return rows, failures, [{"a": a, "b": b, "object_mean_abs_diff": round(mad, 2)}
                            for mad, a, b in closest[:8]]


def sheet(specs, tiles, path):
    from PIL import Image, ImageDraw, ImageFont

    rows = math.ceil(len(specs) / COLS)
    title_h = 58
    img = Image.new("RGB", (COLS * TILE_W, title_h + rows * (TILE_H + LABEL_H)),
                    (18, 20, 24))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    counts = "  ".join(f"{c} {len(mat.list_materials(c))}" for c in CATEGORIES)
    draw.text((14, 8), f"Ashen materials proof -- {len(specs)} presets, real Ashen Core render",
              fill=(255, 255, 255), font=font)
    draw.text((14, 34), counts + "   sphere + flat slab, studio rig, reflection_z=0",
              fill=(180, 190, 200), font=small)
    for idx, (spec, tile) in enumerate(zip(specs, tiles)):
        x, y = (idx % COLS) * TILE_W, title_h + (idx // COLS) * (TILE_H + LABEL_H)
        img.paste(Image.fromarray(tile.astype("uint8")), (x, y))
        draw.rectangle([x, y + TILE_H, x + TILE_W, y + TILE_H + LABEL_H],
                       fill=BAND[spec.category])
        draw.text((x + 8, y + TILE_H + 6), f"{idx + 1}. {spec.name}",
                  fill=(255, 255, 255), font=small)
        label = spec.category
        draw.text((x + TILE_W - 8 - draw.textlength(label, font=small),
                   y + TILE_H + 6), label, fill=(255, 255, 255), font=small)
    img.save(path)
    return img.size


def main():
    out = os.path.join(HERE, "proof")
    os.makedirs(out, exist_ok=True)
    specs, tiles, empty, device, seconds = render_all()
    rows, failures, closest = analyse(specs, tiles, empty)
    size = sheet(specs, tiles, os.path.join(out, "materials.png"))
    report = {"presets": len(specs),
              "categories": {c: len(mat.list_materials(c)) for c in CATEGORIES},
              "tile": [TILE_W, TILE_H], "sheet_px": list(size),
              "renderer": device, "render_seconds": round(seconds, 2),
              "failures": failures, "closest_pairs": closest, "rows": rows}
    with open(os.path.join(out, "materials.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"{len(specs)} presets {report['categories']} sheet={size} "
          f"render={seconds:.2f}s device={device.get('GL_RENDERER')}")
    print("closest:", [(c["a"], c["b"], c["object_mean_abs_diff"]) for c in closest[:5]])
    print("FAILURES:", failures if failures else "none")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
