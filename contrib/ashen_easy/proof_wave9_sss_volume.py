"""Wave9 proof: SSS random walk + Principled Volume.

Panels (all driven by the real code in sss_volume.py, no faked shading):
 1. Skin random-walk exit points (thick slab, per channel) -- red spreads
    millimetres, blue stays near entry.
 2. Backlit wax sphere: per-pixel chord thickness -> transmittance
    interpolated from actual random_walk_slab runs at 8 thicknesses.
 3. Principled Volume cloud sphere: march_ray through analytic noise
    density, HG anisotropy 0.6, light behind-left.
 4. Principled Volume fire sphere: emission + blackbody 1800 K.
Plus numeric ground truths in proof/wave9_sss_volume.json.
Run: python proof_wave9_sss_volume.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sss_volume import (henyey_greenstein, principled_volume, random_walk_slab,
                        random_walk_sphere, skin_sss, wax_sss, marble_sss)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
S = 384  # panel size


def label(draw, xy, text):
    draw.rectangle([xy[0], xy[1], xy[0] + 8 + 7 * len(text), xy[1] + 18],
                   fill=(0, 0, 0))
    draw.text((xy[0] + 4, xy[1] + 4), text, fill=(255, 255, 255))


def panel_scatter():
    r = random_walk_slab(skin_sss(), thickness=0.03, samples=2500, seed=11,
                         collect_exits=True)
    img = Image.new("RGB", (S, S), (12, 10, 14))
    px = img.load()
    scale = S / 0.024  # +-12 mm window
    for x, y, c, w in r.exit_points:
        ix, iy = int(S / 2 + x * scale), int(S / 2 - y * scale)
        if 0 <= ix < S and 0 <= iy < S:
            old = px[ix, iy]
            add = [0, 0, 0]
            add[c] = int(160 * min(1.0, w * 3))
            px[ix, iy] = tuple(min(255, old[i] + add[i]) for i in range(3))
    return img, r


def panel_wax_sphere():
    thicknesses = [0.001, 0.002, 0.003, 0.005, 0.008, 0.013, 0.021, 0.034]
    table = []
    for t in thicknesses:
        r = random_walk_slab(wax_sss(), thickness=t, samples=700, seed=6)
        table.append(r.transmittance)
    table = np.array(table)                       # (8, 3)
    radius = 0.017                                # wax ball, 34 mm across
    yy, xx = np.mgrid[0:S, 0:S]
    nx, ny = (xx - S / 2) / (S * 0.42), (yy - S / 2) / (S * 0.42)
    r2 = nx ** 2 + ny ** 2
    chord = 2 * radius * np.sqrt(np.clip(1 - r2, 0, None))
    img = np.zeros((S, S, 3))
    img[:] = (0.03, 0.03, 0.05)
    for c in range(3):
        trans = np.interp(chord, thicknesses, table[:, c],
                          left=table[0, c], right=table[-1, c])
        # Backlight warm white * transmittance; thin rim glows red.
        img[..., c] = np.where(r2 <= 1, trans * (1.0, 0.85, 0.7)[c] * 1.6,
                               img[..., c])
    return Image.fromarray((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)), table


def _noise(p):
    x, y, z = p
    return max(0.0, 0.55 + 0.28 * math.sin(5.1 * x + 3.7 * z + 2.9 * y)
               + 0.24 * math.sin(7.3 * y - 4.1 * x + 5.3 * z)
               + 0.18 * math.sin(11.7 * z + 6.3 * y - 8.1 * x)
               + 0.12 * math.sin(17.3 * x * y + 13.1 * z))


def panel_volume(preset, light_dir, ambient, background, gain=1.0, **over):
    vol = principled_volume(preset, **over)
    img = np.zeros((S, S, 3))
    n = 128
    small = np.zeros((n, n, 3))
    for j in range(n):
        for i in range(n):
            x, y = (i / n - 0.5) * 2.6, (0.5 - j / n) * 2.6
            r2 = x * x + y * y
            if r2 >= 1.0:
                small[j, i] = background
                continue
            half = math.sqrt(1 - r2)

            def density_at(p, half=half):
                fall = max(0.0, 1.0 - (p[0] ** 2 + p[1] ** 2 + p[2] ** 2))
                return (_noise(p) * (0.25 + fall)) ** 2 * 1.8

            res = vol.march_ray((x, y, -half), (0, 0, 1), 2 * half,
                                density_at=density_at, background=background,
                                ambient=ambient, light_dir=light_dir,
                                light_color=(1.2 * gain, 1.1 * gain, gain), steps=36)
            small[j, i] = res.color
    img = np.asarray(Image.fromarray(
        (np.clip(small, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    ).resize((S, S), Image.BILINEAR))
    return Image.fromarray(img)


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    p1, skin = panel_scatter()
    print("skin thick R", [round(v, 3) for v in skin.reflectance],
          "exitR mm", [round(v * 1000, 2) for v in skin.mean_exit_radius])
    p2, wax_table = panel_wax_sphere()
    print("wax T table (red):", [round(float(v), 3) for v in wax_table[:, 0]])
    p3 = panel_volume("cloud", light_dir=(-0.55, 0.45, 0.7),
                      ambient=(0.07, 0.09, 0.13), background=(0.10, 0.18, 0.35), gain=0.5, density=0.65)
    p4 = panel_volume("fire", light_dir=(0.4, 0.3, 0.85),
                      ambient=(0.05, 0.03, 0.02), background=(0.02, 0.02, 0.03), gain=0.7)
    marble = random_walk_sphere(marble_sss(), radius=0.02, samples=1000, seed=4)
    cloud = principled_volume("cloud")
    checks = {
        "skin_reflectance": list(skin.reflectance),
        "skin_albedo": list(skin_sss().albedo),
        "skin_mean_exit_radius_mm": [v * 1000 for v in skin.mean_exit_radius],
        "skin_unresolved": skin.unresolved,
        "wax_transmittance_by_thickness_m": {
            str(t): list(map(float, row)) for t, row in zip(
                [0.001, 0.002, 0.003, 0.005, 0.008, 0.013, 0.021, 0.034],
                wax_table)},
        "marble_sphere_reflectance": list(marble.reflectance),
        "marble_sphere_transmittance": list(marble.transmittance),
        "hg_forward_over_back_g0.6": (henyey_greenstein(1.0, 0.6)
                                      / henyey_greenstein(-1.0, 0.6)),
        "cloud_transmittance_2m": list(cloud.transmittance(2.0)),
        "fire_emission": list(principled_volume("fire").emission()),
        "seconds": time.perf_counter() - t0,
    }
    sheet = Image.new("RGB", (2 * S, 2 * S))
    sheet.paste(p1, (0, 0)); sheet.paste(p2, (S, 0))
    sheet.paste(p3, (0, S)); sheet.paste(p4, (S, S))
    d = ImageDraw.Draw(sheet)
    label(d, (8, 8), "1 skin random-walk exits +-12mm R/G/B")
    label(d, (S + 8, 8), "2 backlit wax sphere (walk T table)")
    label(d, (8, S + 8), "3 principled volume cloud g=0.6")
    label(d, (S + 8, S + 8), "4 principled volume fire BB 1800K")
    sheet.save(PROOF / "wave9_sss_volume.png")
    (PROOF / "wave9_sss_volume.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    print("wrote", PROOF / "wave9_sss_volume.png")


if __name__ == "__main__":
    main()
