"""Light-probe depth proof: visibility leak cut, GGX prefilter, batch.

Panels: two-room wall slice GI with visibility OFF vs ON (red room
left of x=0 wall, dark room right -- leak is red on the right),
Cornell floor GI from a visibility bake, GGX roughness strip.
Writes proof/lightprobes_depth.png/.json.
Run: python proof_lightprobes_depth.py
"""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lightprobes import (ProbeGrid, ReflectionProbe, bake_scene_grid)
from pathtrace import Material, Plane, Scene, Sphere

HERE = Path(__file__).parent
PROOF = HERE / "proof"


def two_room():
    def fn(p, d):
        return (2.0, 0.2, 0.2) if p[0] < 0 else (0.05, 0.05, 0.05)

    def dist(p, d):
        if p[0] < 0 and d[0] > 0.05:
            return min((0 - p[0]) / d[0], 6.0)
        if p[0] >= 0 and d[0] < -0.05:
            return min((0 - p[0]) / d[0], 6.0)
        return 6.0
    return ProbeGrid.from_function(fn, ((-2, -1, 0), (2, 1, 2)),
                                   (4, 3, 3), samples=256, distance_fn=dist)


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


def panel(canvas, arr, xy, label):
    im = Image.fromarray((display(arr) * 255).astype(np.uint8))
    canvas.paste(im, xy)
    ImageDraw.Draw(canvas).text((xy[0] + 2, xy[1] + arr.shape[0] + 3),
                                 label, fill=(255, 255, 0))


def main():
    PROOF.mkdir(exist_ok=True)
    metrics = {}

    # 1. Wall leak: slice x-z, batch query (also the batch proof).
    grid = two_room()
    n = 140
    xs, zs = np.meshgrid(np.linspace(-2, 2, n), np.linspace(2, 0, n))
    pts = np.stack([xs.ravel(), np.zeros(n * n), zs.ravel()], axis=1)
    nrm = np.tile([0.0, 0, 1], (n * n, 1))
    t0 = time.perf_counter()
    on = grid.irradiance_batch(pts, nrm, visibility=True).reshape(n, n, 3)
    batch_s = time.perf_counter() - t0
    off = grid.irradiance_batch(pts, nrm, visibility=False).reshape(n, n, 3)
    leak_on = float(grid.irradiance((0.3, 0, 1), (0, 0, 1))[0])
    leak_off = float(grid.irradiance((0.3, 0, 1), (0, 0, 1),
                                     visibility=False)[0])
    metrics["wall_leak_at_x0.3"] = {
        "visibility_on_R": round(leak_on, 4),
        "visibility_off_R": round(leak_off, 4),
        "leak_ratio_on_over_off": round(leak_on / leak_off, 3)}
    assert leak_on < leak_off * 0.5

    # Scalar-vs-batch agreement + speedup on the same points.
    sub = pts[::37]
    t0 = time.perf_counter()
    scalar = np.array([grid.irradiance(p, (0, 0, 1)) for p in sub])
    scalar_s = time.perf_counter() - t0
    batch_sub = grid.irradiance_batch(sub, np.tile([0.0, 0, 1],
                                                   (len(sub), 1)))
    metrics["batch"] = {
        "points": int(n * n),
        "batch_seconds": round(batch_s, 4),
        "batch_us_per_point": round(batch_s / (n * n) * 1e6, 2),
        "scalar_us_per_point": round(scalar_s / len(sub) * 1e6, 1),
        "max_abs_err_vs_scalar": float(np.abs(batch_sub - scalar).max())}
    assert metrics["batch"]["max_abs_err_vs_scalar"] < 1e-9

    # 2. Cornell visibility bake + invalid-probe repair + floor GI.
    t0 = time.perf_counter()
    cgrid = bake_scene_grid(cornell(), ((-1.8, -1.8, 0.2), (1.8, 1.8, 2.2)),
                            resolution=(5, 5, 3), samples=128, bounces=2,
                            seed=7, visibility=True)
    metrics["cornell_bake"] = {
        "seconds": round(time.perf_counter() - t0, 3),
        "stats_before_fill": cgrid.stats()}
    metrics["cornell_bake"]["filled_invalid"] = cgrid.fill_invalid()
    fx, fy = np.meshgrid(np.linspace(-1.8, 1.8, n),
                         np.linspace(1.8, -1.8, n))
    fpts = np.stack([fx.ravel(), fy.ravel(), np.full(n * n, 0.25)], axis=1)
    floor = cgrid.diffuse_gi_batch(fpts, nrm, np.ones((n * n, 3))
                                   ).reshape(n, n, 3)
    left = cgrid.irradiance((-1.2, -1.0, 0.25), (0, 0, 1))
    right = cgrid.irradiance((1.2, -1.0, 0.25), (0, 0, 1))
    metrics["cornell_bleed"] = {
        "left_R_over_G": round(float(left[0] / left[1]), 3),
        "right_G_over_R": round(float(right[1] / right[0]), 3)}
    assert left[0] > left[1] and right[1] > right[0]

    # 3. GGX prefilter vs box blur on a captured probe.
    t0 = time.perf_counter()
    refl = ReflectionProbe.capture(cornell(), center=(0, 0, 1.2), size=32,
                                   bounces=1, seed=3,
                                   box=((-2, -2, 0), (2, 2, 3)))
    box_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ggx = refl.prefilter_ggx(samples=128)
    ggx_s = time.perf_counter() - t0
    const = ReflectionProbe((0, 0, 0), np.full((6, 16, 16, 3), 0.7))
    const_err = float(np.abs(np.array(
        const.prefilter_ggx(64).sample((1, 2, 3), roughness=0.8))
        - 0.7).max())
    metrics["reflection"] = {
        "capture_seconds": round(box_s, 3),
        "ggx_prefilter_seconds_128samples": round(ggx_s, 3),
        "ggx_const_env_err": const_err,
        "up_sharp": [round(v, 3) for v in ggx.sample((0, 0, 1))],
        "up_rough1_ggx": [round(v, 3)
                          for v in ggx.sample((0, 0, 1), roughness=1.0)],
        "up_rough1_boxblur": [round(v, 3)
                              for v in refl.sample((0, 0, 1), roughness=1.0)],
        "stats": ggx.stats()}
    assert const_err < 1e-9
    # Roughness strip: +Z face at mip levels, upscaled to panel height.
    strip = []
    for lvl in (0, 2, 4, 5):
        face = ggx.mips[lvl][4]
        k = max(1, n // face.shape[0])
        up = np.repeat(np.repeat(face, k, 0), k, 1)
        strip.append(np.pad(up, ((0, max(0, n - up.shape[0])),
                                 (0, max(0, n - up.shape[1])), (0, 0))
                            )[:n, :n])
    strip = np.concatenate(strip, axis=1)

    canvas = Image.new("RGB", (n * 3 + strip.shape[1] + 20, n + 26),
                       (16, 16, 16))
    panel(canvas, off / np.pi, (4, 4), "wall leak visibility OFF")
    panel(canvas, on / np.pi, (n + 8, 4), "wall leak visibility ON")
    panel(canvas, floor * 1.2, (2 * n + 12, 4), "cornell floor GI")
    panel(canvas, strip / 4, (3 * n + 16, 4), "GGX +Z mip 0/2/4/5 /4")
    out_png = PROOF / "lightprobes_depth.png"
    canvas.save(out_png)
    metrics["honest_limits"] = (
        "baked GI (re-bake/update_probe on light move), L2 SH diffuse "
        "only, Chebyshev visibility reduces not erases thin-wall leak, "
        "GGX split-sum without BRDF LUT, invalid detection = inside "
        "spheres only (meshes not tested)")
    (PROOF / "lightprobes_depth.json").write_text(
        json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("wrote", out_png)


if __name__ == "__main__":
    main()
