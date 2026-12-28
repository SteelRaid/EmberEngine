"""Hero proof: core GL PBR — emissive / alpha / transmission / normal / AO.

Renders proof/pbr_hero.png (1280x720) + proof/pbr_hero.json with pixel
checks. Run: xvfb-run -a python proof_pbr_hero.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Ashen Core" / "src"))
from ashen_core import (Camera, Material, Renderer, Scene, Sun, Texture,
                        box, cylinder, lathe, ring)

OUT = Path(__file__).resolve().parent / "proof"


def stone_maps(size=256):
    """Brick albedo + matching tangent normal + AO, generated procedurally."""
    y, x = np.mgrid[0:size, 0:size].astype(float)
    row = (y // 32).astype(int)
    mortar = ((y % 32) < 3) | (((x + (row % 2) * 32) % 64) < 3)
    noise = np.random.default_rng(7).random((size, size)) * 0.25
    height = np.where(mortar, 0.15, 0.75 + noise)
    base = np.dstack([np.where(mortar, 70, 150 + noise * 120),
                      np.where(mortar, 66, 128 + noise * 90),
                      np.where(mortar, 62, 112 + noise * 70)]).clip(0, 255)
    gy, gx = np.gradient(height)
    normal = np.dstack([-gx * 2.2, gy * 2.2, np.ones_like(height)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    ao = np.where(mortar, 90, 235).astype(float)
    tex = lambda arr, ch, space: Texture(size, size, arr.astype('u1').tobytes(),
                                         channels=ch, color_space=space,
                                         uv_scale=(4, 4))
    return (tex(base, 3, "srgb"),
            tex((normal * 0.5 + 0.5) * 255, 3, "linear"),
            tex(ao, 1, "linear"))


def grate_texture(size=128):
    y, x = np.mgrid[0:size, 0:size]
    holes = ((x % 32) > 8) & ((x % 32) < 24) & ((y % 32) > 8) & ((y % 32) < 24)
    rgba = np.zeros((size, size, 4), dtype='u1')
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 38, 42, 52
    rgba[..., 3] = np.where(holes, 0, 255)
    return Texture(size, size, rgba.tobytes(), channels=4, filter="nearest")


def sphere(radius, rows=28, sides=56):
    profile = [(max(radius * math.sin(math.pi * i / rows), 0.001),
                radius * (1 - math.cos(math.pi * i / rows)))
               for i in range(rows + 1)]
    return lathe(profile, sides=sides)


def build_scene():
    albedo, normal, ao = stone_maps()
    stone = Material("#ffffff", roughness=0.92, texture=albedo,
                     normal_map=normal, normal_strength=1.6,
                     ao_map=ao, ao_strength=1.0)
    scene = Scene(sun=Sun(direction=(-0.5, -0.45, 0.75), power=2.4),
                  ambient=0.34, fog=0.004)
    scene.add(box(16, 14, 0.3), stone, position=(0, 1.5, -0.3))          # floor
    scene.add(box(16, 0.4, 7), stone, position=(0, 4.6, 0))              # back wall
    for sx in (-3.4, 3.4):                                               # pillars
        scene.add(box(0.9, 0.9, 4.6), stone, position=(sx, 2.2, 0))
    scene.add(cylinder(1.55, 0.5, sides=56), stone, position=(0, 0, 0))  # plinth
    scene.add(cylinder(1.15, 0.35, sides=56),
              Material("#232830", roughness=0.35, metallic=0.85),
              position=(0, 0, 0.5))
    # Emissive core inside a transmission glass sphere.
    scene.add(sphere(0.52), Material("#1a0d02", roughness=0.4,
                                     emissive="#ff6a00", emissive_strength=2.1),
              position=(0, 0, 1.35), casts_shadow=False)
    scene.add(sphere(1.05), Material("#ffffff", roughness=0.06, metallic=0.0,
                                     transmission=1.0, ior=1.5, thickness=1.1,
                                     attenuation_color="#bfe8ff"),
              position=(0, 0, 1.0), casts_shadow=False)
    # Emissive ring orbiting the sphere.
    scene.add(ring(1.75, 0.07, segments=96, sides=14),
              Material("#02141a", roughness=0.3, emissive="#19d3ff",
                       emissive_strength=2.6),
              position=(0, 0, 2.05), rotation=(68, 0, 18), casts_shadow=False)
    # Alpha-blend panes over emissive bars (left magenta, right teal).
    for sx, tint, glow in ((-2.55, "#ff3d9a", "#ffd23d"), (2.55, "#19c8ff", "#7dff5e")):
        scene.add(box(0.28, 0.18, 3.4),
                  Material("#111111", emissive=glow, emissive_strength=2.2),
                  position=(sx, 1.5, 0.1), casts_shadow=False)
        scene.add(box(1.25, 0.06, 3.8),
                  Material(tint, roughness=0.15, alpha=0.38, alpha_mode="blend"),
                  position=(sx, 0.55, 0.1), casts_shadow=False)
    # Alpha-mask grate in front of a violet emissive slab (centre back).
    scene.add(box(2.6, 0.15, 2.2),
              Material("#0d0518", emissive="#8b3dff", emissive_strength=2.4),
              position=(0, 3.6, 1.1), casts_shadow=False)
    scene.add(box(2.6, 0.06, 2.2),
              Material("#ffffff", roughness=0.6, texture=grate_texture(),
                       alpha_mode="mask", alpha_cutoff=0.5),
              position=(0, 3.25, 1.1), casts_shadow=False)
    return scene


def main():
    OUT.mkdir(exist_ok=True)
    scene = build_scene()
    camera = Camera.look_at((4.4, -7.4, 3.7), (0, 0.8, 1.8), fov=42)
    with Renderer(1280, 720, shadow_size=1536, samples=4) as renderer:
        img = renderer.render(scene, camera)
        device = renderer.device
    Image.fromarray(img).save(OUT / "pbr_hero.png")
    centre = img[290:440, 540:740].reshape(-1, 3).mean(axis=0)
    checks = {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(v), 1) for v in img.reshape(-1, 3).mean(axis=0)],
        "glass_centre_mean_rgb": [round(float(v), 1) for v in centre],
        "emissive_core_visible_through_glass": bool(centre[0] > centre[2] + 25),
        "bright_emissive_pixels": int((img.max(axis=2) > 235).sum()),
        "device": {k: str(v) for k, v in device.items()},
    }
    (OUT / "pbr_hero.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
