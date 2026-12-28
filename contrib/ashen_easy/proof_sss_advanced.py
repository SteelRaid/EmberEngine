"""Proof: advanced SSS (sss_advanced.py) -- radius, anisotropy, methods.

Panels (all driven by the real API, no faked shading):
 1. Backlit wax spheres, anisotropy g = -0.6 / 0 / +0.7
    (transmission_shade: forward scatter glows toward viewer).
 2. Backlit skin spheres, radius scale x0.25 / x1 / x4
    (shade_sss wrap + transmission; bigger radius = wider red glow).
 3. Separable screen-space SSS: hard shapes | separable_blur_rgb result
    (red kernel wider than blue).
 4. Approx vs random-walk reflectance/transmittance bars (wax, 4 thicknesses).
Numeric ground truths (approx MAE vs walk, fixed-radius vs RW, profile
integrals, anisotropy bounce growth) in proof/sss_advanced.json.
Run: python proof_sss_advanced.py
"""
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sss_advanced import (SSS_METHODS, advanced_sss, separable_blur_rgb,
                          separable_kernel_1d, shade_sss, subfeature_count,
                          transmission_shade, walk_advanced)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
S = 384
N = 128  # per-sphere render res, upscaled


def label(draw, xy, text):
    draw.rectangle([xy[0], xy[1], xy[0] + 8 + 7 * len(text), xy[1] + 18],
                   fill=(0, 0, 0))
    draw.text((xy[0] + 4, xy[1] + 4), text, fill=(255, 255, 255))


def sphere_panel(params_list, captions, mode):
    """Row of backlit spheres; chord thickness from sphere geometry."""
    panel = Image.new("RGB", (S, S), (10, 10, 16))
    cell = S // len(params_list)
    for idx, params in enumerate(params_list):
        img = np.zeros((N, N, 3))
        img[:] = (0.02, 0.02, 0.04)
        ball_r = 0.02  # 40 mm ball; thickness = chord
        for j in range(N):
            for i in range(N):
                x, y = (i / N - 0.5) * 2.2, (0.5 - j / N) * 2.2
                r2 = x * x + y * y
                if r2 >= 1.0:
                    continue
                nz = math.sqrt(1.0 - r2)
                normal = (x, y, nz)
                thickness = 2.0 * ball_r * nz
                if mode == "transmission":
                    col = transmission_shade(normal, (0, 0, 1), (0.25, 0.15, -1),
                                             params, thickness,
                                             light_color=(1.4, 1.25, 1.1))
                    diffuse = tuple(0.05 * params.albedo[c] * nz
                                    for c in range(3))
                    img[j, i] = tuple(col[c] + diffuse[c] for c in range(3))
                else:
                    col = shade_sss(normal, (0, 0, 1), (0.55, 0.35, -0.75),
                                    params, thickness,
                                    light_color=(1.5, 1.35, 1.2))
                    diffuse = tuple(0.18 * params.albedo[c]
                                    * max(0.0, 0.55 * x + 0.35 * y - 0.75 * nz)
                                    for c in range(3))
                    img[j, i] = tuple(col[c] + diffuse[c] for c in range(3))
        sphere = Image.fromarray(
            (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        ).resize((cell, cell), Image.BILINEAR)
        panel.paste(sphere, (idx * cell, (S - cell) // 2))
    d = ImageDraw.Draw(panel)
    for idx, cap in enumerate(captions):
        label(d, (idx * cell + 6, S - 30), cap)
    return panel


def panel_separable():
    # Hard-edged shapes (skin disc + red bar), blurred per channel.
    h = w = 160
    img = [[(0.08, 0.08, 0.12)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            if (x - 55) ** 2 + (y - 80) ** 2 < 42 ** 2:
                img[y][x] = (0.85, 0.45, 0.35)
            if 105 < x < 135 and 25 < y < 135:
                img[y][x] = (0.9, 0.25, 0.15)
    blurred = separable_blur_rgb(img, advanced_sss("skin", method="separable"),
                                 radius_px=(7.0, 3.5, 1.8), taps=25)
    def to_img(data):
        arr = np.array(data)
        return Image.fromarray(
            (np.clip(arr, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        ).resize((S // 2, S), Image.BILINEAR)
    panel = Image.new("RGB", (S, S))
    panel.paste(to_img(img), (0, 0))
    panel.paste(to_img(blurred), (S // 2, 0))
    d = ImageDraw.Draw(panel)
    label(d, (8, S - 30), "hard shapes")
    label(d, (S // 2 + 8, S - 30), "separable SSS blur")
    return panel


def panel_approx_vs_walk():
    wax = advanced_sss("wax")
    thicknesses = [0.001, 0.003, 0.01, 0.03]
    rows = []
    for t in thicknesses:
        ar, at = wax.approx_reflectance_transmittance(t)
        w = walk_advanced(wax, thickness=t, samples=1500, seed=7)
        rows.append((t, ar, at, w))
    panel = Image.new("RGB", (S, S), (14, 14, 18))
    d = ImageDraw.Draw(panel)
    # Red channel R (left bar pair) and T (right pair) per thickness.
    for i, (t, ar, at, w) in enumerate(rows):
        x0 = 30 + i * 88
        for k, (approx, walk, col) in enumerate((
                (ar[0], w.reflectance[0], (220, 90, 70)),
                (at[0], w.transmittance[0], (240, 180, 90)))):
            bx = x0 + k * 36
            d.rectangle([bx, S - 60 - approx * 260, bx + 14, S - 60],
                        fill=tuple(v // 2 for v in col))
            d.rectangle([bx + 16, S - 60 - walk * 260, bx + 30, S - 60],
                        fill=col)
        label(d, (x0, S - 40), f"{t*1000:.0f}mm")
    label(d, (8, 8), "wax red: dark=approx bright=walk  R | T pairs")
    return panel, rows


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    wax = advanced_sss("wax")
    p1 = sphere_panel([replace(wax, anisotropy=g) for g in (-0.6, 0.0, 0.7)],
                      ["g=-0.6", "g=0", "g=+0.7"], "transmission")
    skin = advanced_sss("skin")
    p2 = sphere_panel([replace(skin, scale=s) for s in (0.25, 1.0, 4.0)],
                      ["radius x0.25", "x1", "x4"], "shade")
    p3 = panel_separable()
    p4, wax_rows = panel_approx_vs_walk()

    # Numeric checks: approx error vs walk across presets/thicknesses.
    errors = []
    for name in ("skin", "wax", "marble", "jade"):
        p = advanced_sss(name)
        for t in (0.001, 0.003, 0.01, 0.03):
            ar, at = p.approx_reflectance_transmittance(t)
            w = walk_advanced(p, thickness=t, samples=1000, seed=3)
            errors += [abs(ar[c] - w.reflectance[c]) for c in range(3)]
            errors += [abs(at[c] - w.transmittance[c]) for c in range(3)]
    fixed = advanced_sss("wax", method="random_walk_fixed_radius")
    fixed_walk = walk_advanced(fixed, thickness=0.05, samples=1200, seed=1)
    rw_walk = walk_advanced(wax, thickness=0.05, samples=1200, seed=1)
    marble = advanced_sss("marble")
    iso = walk_advanced(marble, thickness=0.01, samples=800, seed=2)
    fwd = walk_advanced(replace(marble, anisotropy=0.8), thickness=0.01,
                        samples=800, seed=2)
    oblique = walk_advanced(skin, thickness=0.01, samples=800, seed=1,
                            incidence_deg=80.0)
    normal = walk_advanced(skin, thickness=0.01, samples=800, seed=1)
    kernel = separable_kernel_1d(skin, radius_px=(8.0, 4.0, 2.0), taps=17)
    checks = {
        "subfeature_count": subfeature_count(),
        "methods": list(SSS_METHODS),
        "approx_vs_walk_mae": sum(errors) / len(errors),
        "approx_vs_walk_max_err": max(errors),
        "approx_vs_walk_n": len(errors),
        "wax_red_approx_vs_walk": [
            {"thickness_m": t, "approx_R": ar[0], "walk_R": w.reflectance[0],
             "approx_T": at[0], "walk_T": w.transmittance[0]}
            for t, ar, at, w in wax_rows],
        "thick_wax_reflectance_random_walk": list(rw_walk.reflectance),
        "thick_wax_reflectance_fixed_radius": list(fixed_walk.reflectance),
        "wax_albedo": list(wax.albedo),
        "anisotropy_bounces_g0": iso.mean_bounces,
        "anisotropy_bounces_g0.8": fwd.mean_bounces,
        "anisotropy_reflectance_g0": list(iso.reflectance),
        "anisotropy_reflectance_g0.8": list(fwd.reflectance),
        "oblique80_vs_normal_reflectance": [list(oblique.reflectance),
                                            list(normal.reflectance)],
        "profile_integrals_by_method": {
            m: list(advanced_sss("wax", method=m).profile_integral())
            for m in SSS_METHODS},
        "skin_mean_exit_radius_mm": [v * 1000 for v in skin.mean_exit_radius()],
        "skin_exit_quantile50_90_red_mm": [skin.exit_quantile(0.5) * 1000,
                                           skin.exit_quantile(0.9) * 1000],
        "separable_kernel_channel_sums": [sum(row[c] for row in kernel)
                                          for c in range(3)],
        "radius_sweep_skin": skin.sweep_radius(thickness=0.004),
        "seconds": time.perf_counter() - t0,
    }
    sheet = Image.new("RGB", (2 * S, 2 * S))
    sheet.paste(p1, (0, 0)); sheet.paste(p2, (S, 0))
    sheet.paste(p3, (0, S)); sheet.paste(p4, (S, S))
    d = ImageDraw.Draw(sheet)
    label(d, (8, 8), "1 backlit wax anisotropy g -0.6/0/+0.7")
    label(d, (S + 8, 8), "2 skin radius scale x0.25/x1/x4")
    label(d, (8, S + 8), "3 separable SSS blur (R wider)")
    label(d, (S + 8, S + 8), "4 approx vs random walk")
    sheet.save(PROOF / "sss_advanced.png")
    (PROOF / "sss_advanced.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps({k: checks[k] for k in (
        "subfeature_count", "approx_vs_walk_mae", "approx_vs_walk_max_err",
        "thick_wax_reflectance_random_walk",
        "thick_wax_reflectance_fixed_radius", "anisotropy_bounces_g0",
        "anisotropy_bounces_g0.8", "seconds")}, indent=2))
    print("wrote", PROOF / "sss_advanced.png")


if __name__ == "__main__":
    main()
