"""Wave5 proof: denoiser PSNR vs high-spp reference + baked GI probes.

Run: python proof/denoiser_probes_proof.py   (from contrib/ashen_easy)
Writes proof/denoiser_probes.png, proof/denoiser_probes.json,
proof/probe_grid.npz. Exits non-zero if any check fails.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from denoiser import denoise, psnr, render_aovs, rmse, ssim  # noqa: E402
from lightprobes import ReflectionProbe, bake_scene_grid  # noqa: E402
from pathtrace import Camera, Image, default_scene, denoise as old_denoise  # noqa: E402
from pathtrace import render, save_png  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 128, 72
scene = default_scene()
cam = Camera(eye=(4.2, -6.5, 3.0), target=(0, 0, 0.8))

t0 = time.perf_counter()
noisy = render(scene, cam, width=W, height=H, spp=4, seed=11)
ref = render(scene, cam, width=W, height=H, spp=160, seed=99)
aovs = render_aovs(scene, cam, W, H)
clean = denoise(noisy, **aovs, quality="balanced")
clean_no_aov = denoise(noisy, quality="balanced")
old = Image(W, H, old_denoise(noisy.pixels, W, H))
render_s = time.perf_counter() - t0

metrics = {
    "noisy_4spp": {"psnr_db": psnr(noisy, ref), "ssim": ssim(noisy, ref),
                   "rmse": rmse(noisy, ref)},
    "old_3x3_bilateral": {"psnr_db": psnr(old, ref),
                          "ssim": ssim(old, ref), "rmse": rmse(old, ref)},
    "atrous_no_aov": {"psnr_db": psnr(clean_no_aov, ref),
                      "ssim": ssim(clean_no_aov, ref)},
    "atrous_albedo_normal_depth": {"psnr_db": psnr(clean, ref),
                                   "ssim": ssim(clean, ref),
                                   "rmse": rmse(clean, ref)},
}

# --- light probes / GI ---------------------------------------------------
t0 = time.perf_counter()
grid = bake_scene_grid(scene, bounds=((-3, -3, 0.2), (3, 3, 3.0)),
                       resolution=(5, 5, 4), samples=192, bounces=2)
bake_s = time.perf_counter() - t0
grid.save(os.path.join(HERE, "probe_grid.npz"))
refl = ReflectionProbe.capture(scene, center=(0, -3.0, 1.5), size=32)
# GI ground map: irradiance facing up, sampled from probes only (no rays).
gi_map = np.zeros((48, 96, 3))
for y in range(48):
    for x in range(96):
        p = (-3 + 6 * x / 95, -3 + 6 * y / 47, 0.25)
        gi_map[y, x] = grid.diffuse_gi(p, (0, 0, 1), (0.9, 0.9, 0.9))
centre_gi = grid.diffuse_gi((0, -2.5, 0.25), (0, 0, 1), (1, 1, 1))
corner_gi = grid.diffuse_gi((-2.9, -2.9, 0.25), (0, 0, 1), (1, 1, 1))
up_gi = grid.irradiance((0, -2.5, 1), (0, 0, 1))
down_gi = grid.irradiance((0, -2.5, 1), (0, 0, -1))
probe_info = {
    "grid_resolution": list(grid.resolution),
    "bake_seconds": round(bake_s, 2),
    "centre_gi": [round(v, 4) for v in centre_gi],
    "corner_gi": [round(v, 4) for v in corner_gi],
    "irradiance_up": [round(float(v), 4) for v in up_gi],
    "irradiance_down": [round(float(v), 4) for v in down_gi],
    "reflection_up_rough0": [round(v, 4) for v in refl.sample((0, 0, 1))],
    "reflection_up_rough1": [round(v, 4)
                             for v in refl.sample((0, 0, 1), roughness=1.0)],
}

# --- contact sheet: noisy | denoised | reference, then GI map -----------
def to_arr(img):
    return np.asarray(img.pixels).reshape(H, W, 3)

top = np.concatenate([to_arr(noisy), to_arr(clean), to_arr(ref)], axis=1)
gi_big = np.repeat(np.repeat(gi_map, 1, 0), 4, 1)[:, :W * 3]
sheet = np.concatenate([top, gi_big], axis=0)
save_png(Image(sheet.shape[1], sheet.shape[0],
               [tuple(p) for p in sheet.reshape(-1, 3)]),
         os.path.join(HERE, "denoiser_probes.png"))

report = {"image": f"{W}x{H}", "noisy_spp": 4, "reference_spp": 160,
          "render_seconds": round(render_s, 2), "metrics": metrics,
          "probes": probe_info,
          "note": "top row noisy|denoised|reference; bottom = probe GI map"}
with open(os.path.join(HERE, "denoiser_probes.json"), "w") as fh:
    json.dump(report, fh, indent=2)
print(json.dumps(report, indent=2))

gain = metrics["atrous_albedo_normal_depth"]["psnr_db"] - \
    metrics["noisy_4spp"]["psnr_db"]
assert gain > 3.0, f"PSNR gain too small: {gain:.2f} dB"
assert metrics["atrous_albedo_normal_depth"]["psnr_db"] > \
    metrics["old_3x3_bilateral"]["psnr_db"], "must beat old bilateral"
assert float(np.mean(up_gi)) > float(np.mean(down_gi)), "sky GI direction"
assert sum(centre_gi) != sum(corner_gi), "GI must vary spatially"
print(f"PROOF OK: PSNR gain {gain:.2f} dB over noisy 4spp")
