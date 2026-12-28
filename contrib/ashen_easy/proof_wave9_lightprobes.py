"""Wave9 proof: Eevee light probes GI bake (bake once, query cheap).

Cornell-ish box (red/green walls, emissive ceiling ball, occluder
sphere, sun OFF so probe light is pure GI) baked with real pathtrace
rays into a 5x5x3 SH irradiance grid + a 32px reflection cubemap.
Panels: top-down floor GI (colour bleed), side-slice GI (occlusion
shadow under sphere), reflection cubemap faces.  Writes
proof/wave9_lightprobes.png/.json.  Run: python proof_wave9_lightprobes.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lightprobes import ReflectionProbe, SH, bake_scene_grid, fibonacci_sphere
from pathtrace import Material, Plane, Scene, Sphere

HERE = Path(__file__).parent
PROOF = HERE / "proof"


def cornell():
    return Scene(
        spheres=[Sphere((0, 0, 2.6), 0.5,
                        Material("#ffffff", emission=(6.0, 6.0, 6.0))),
                 Sphere((0, 0, 0.6), 0.6, Material("#cccccc"))],
        planes=[Plane((0, 0, 0), (0, 0, 1), Material("#dddddd")),
                Plane((-2, 0, 0), (1, 0, 0), Material("#cc2222")),
                Plane((2, 0, 0), (-1, 0, 0), Material("#22cc44")),
                Plane((0, 2.5, 0), (0, -1, 0), Material("#dddddd"))],
        sun_power=0)


def display(img):
    x = np.clip(img, 0, None)
    return np.clip((x / (1 + x)) ** (1 / 2.2) * 1.6, 0, 1)


def panel(draw_img, arr, xy, label, sat=1.0):
    if sat != 1.0:  # visibility only; raw numbers are in the JSON
        m = arr.mean(axis=-1, keepdims=True)
        arr = np.clip(m + (arr - m) * sat, 0, None)
    im = Image.fromarray((display(arr) * 255).astype(np.uint8))
    draw_img.paste(im, xy)
    ImageDraw.Draw(draw_img).text(
        (xy[0] + 2, xy[1] + arr.shape[0] + 3), label, fill=(255, 255, 0))


def main():
    PROOF.mkdir(exist_ok=True)
    scene = cornell()
    t0 = time.perf_counter()
    grid = bake_scene_grid(scene, ((-1.8, -1.8, 0.2), (1.8, 1.8, 2.2)),
                           resolution=(5, 5, 3), samples=128, bounces=2,
                           seed=7)
    bake_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    # 4 seeded captures averaged (capture() is 1 ray/texel: noisy alone).
    faces_avg = np.mean([ReflectionProbe.capture(
        scene, center=(0, 0, 1.2), size=32, bounces=2, seed=sd).mips[0]
        for sd in (3, 4, 5, 6)], axis=0)
    refl = ReflectionProbe((0, 0, 1.2), faces_avg)
    refl_s = time.perf_counter() - t0

    # Panel 1: top-down floor GI, white albedo, normal up (bleed map).
    n = 120
    floor = np.zeros((n, n, 3))
    for j, y in enumerate(np.linspace(1.8, -1.8, n)):
        for i, x in enumerate(np.linspace(-1.8, 1.8, n)):
            floor[j, i] = grid.diffuse_gi((x, y, 0.25), (0, 0, 1),
                                          (1, 1, 1))
    # Panel 2: side slice x-z at y=0, normal up (occlusion shadow).
    side = np.zeros((n, n, 3))
    for j, z in enumerate(np.linspace(2.2, 0.2, n)):
        for i, x in enumerate(np.linspace(-1.8, 1.8, n)):
            side[j, i] = grid.diffuse_gi((x, 0, z), (0, 0, 1), (1, 1, 1))
    # Panel 3: reflection cubemap faces strip (+X,-X,+Y,-Y,+Z,-Z), x2.
    faces = np.concatenate([refl.mips[0][f] for f in range(6)], axis=1)
    faces = np.repeat(np.repeat(faces, 2, 0), 2, 1)          # 64 x 384
    faces = np.pad(faces, ((28, 28), (0, 0), (0, 0)))        # -> 120 tall

    canvas = Image.new("RGB", (n * 2 + 384 + 16, n + 26), (16, 16, 16))
    panel(canvas, floor, (4, 4), "floor GI (sat x3)", sat=3.0)
    panel(canvas, side, (n + 8, 4), "side GI (sat x3)", sat=3.0)
    panel(canvas, faces, (2 * n + 12, 4), "refl cubemap +X -X +Y -Y +Z -Z (4 captures avg)")
    out_png = PROOF / "wave9_lightprobes.png"
    canvas.save(out_png)

    # Query cost: the Eevee payoff (bake once, lookup per pixel).
    t0 = time.perf_counter()
    for _ in range(2000):
        grid.diffuse_gi((0.1, 0.0, 1.0), (0, 0, 1), (0.8, 0.8, 0.8))
    query_us = (time.perf_counter() - t0) / 2000 * 1e6

    left = grid.irradiance((-1.2, -1.0, 0.25), (0, 0, 1))
    right = grid.irradiance((1.2, -1.0, 0.25), (0, 0, 1))
    under = grid.irradiance((0, 0, 0.25), (0, 0, 1))
    open_ = grid.irradiance((1.2, 1.2, 0.25), (0, 0, 1))
    const_err = abs(SH.from_samples(fibonacci_sphere(2048),
                                    np.ones((2048, 3))
                                    ).irradiance((0, 0, 1))[0] - math.pi)
    metrics = {
        "bake": {"grid": "5x5x3", "probes": 75, "samples_per_probe": 128,
                 "bounces": 2, "seconds": round(bake_s, 3)},
        "reflection_4captures_avg_seconds": round(refl_s, 3),
        "query_us_per_diffuse_gi": round(query_us, 1),
        "floor_left_irradiance": [round(float(v), 4) for v in left],
        "floor_right_irradiance": [round(float(v), 4) for v in right],
        "red_bleed_left_R_over_G": round(float(left[0] / left[1]), 3),
        "green_bleed_right_G_over_R": round(float(right[1] / right[0]), 3),
        "occlusion_under_over_open": round(
            float(under.mean() / open_.mean()), 3),
        "refl_up_sharp": [round(v, 3) for v in refl.sample((0, 0, 1))],
        "refl_up_rough1": [round(v, 3)
                           for v in refl.sample((0, 0, 1), roughness=1.0)],
        "const_env_irradiance_err_vs_pi": round(float(const_err), 6),
        "honest_limits": "baked GI (re-bake on light/object move), L2 SH "
                         "diffuse only, box-blur mip prefilter approx, "
                         "thin walls < probe spacing leak some light",
    }
    assert left[0] > left[1] and right[1] > right[0], "colour bleed"
    assert under.mean() < open_.mean() * 0.8, "occlusion"
    assert refl.sample((0, 0, 1))[0] > 2.0, "emissive in cubemap"
    (PROOF / "wave9_lightprobes.json").write_text(
        json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("wrote", out_png)


if __name__ == "__main__":
    main()
