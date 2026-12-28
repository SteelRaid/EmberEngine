"""Volumes proof: fog / smoke / fire rendered with volumes.march().

Run:  python3 contrib/ashen_easy/volumes_proof.py   (from the repo root)
Writes proof/volumes.png (3 labelled panels) + proof/volumes.json (stats).

Each panel is an orthographic side view: one ray per pixel along +Y through
the preset's density/temperature field, composited over a sky + pillars +
ground background as ``bg * transmittance + color`` (the march contract).
No canned image: change the seed and the panels change.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from volumes import campfire, fog, smoke  # noqa: E402

PANEL_W, PANEL_H, LABEL_H = 192, 216, 34  # march() is pure Python; keep light


def background(x, z, width, height):
    """Sky gradient, dark pillars (occlusion reference), ground strip."""
    if z < 0.12:
        return (0.16, 0.15, 0.14)
    t = min(1.0, z / height)
    sky = (0.62 + 0.25 * t, 0.72 + 0.18 * t, 0.88 + 0.08 * t)
    for px in (-0.36 * width, 0.0, 0.36 * width):
        if abs(x - px) < 0.045 * width and z < 0.72 * height:
            return (0.20, 0.22, 0.28)
    return sky


def render_panel(vol):
    """Return (rows of RGB tuples, mean opacity, bottom/top opacity)."""
    width, depth, height = vol.size
    rows, opacities = [], []
    for py in range(PANEL_H):
        z = height * (1.0 - (py + 0.5) / PANEL_H)
        row = []
        for px in range(PANEL_W):
            x = width * ((px + 0.5) / PANEL_W - 0.5)
            hit = vol.march((x, -depth / 2 - 2.0, z), (0.0, 1.0, 0.0),
                            step=max(vol.cell))
            bg = background(x, z, width, height)
            row.append(tuple(min(1.0, bg[c] * hit.transmittance
                                 + hit.color[c]) for c in range(3)))
            opacities.append(hit.opacity)
        rows.append(row)
    band = PANEL_W * PANEL_H // 4
    return rows, {
        "mean_opacity": round(sum(opacities) / len(opacities), 4),
        "top_quarter_opacity": round(sum(opacities[:band]) / band, 4),
        "bottom_quarter_opacity": round(sum(opacities[-band:]) / band, 4),
    }


def main():
    from PIL import Image, ImageDraw, ImageFont

    started = time.time()
    scenes = []
    fog_vol = fog(size=(11.0, 11.0, 5.0), resolution=(36, 36, 18),
                  density=0.85, height=1.7, seed=7)
    fog_vol.prewarm(2.0)
    scenes.append(("FOG ground-hugging", fog_vol))
    smoke_vol = smoke(seed=7)
    smoke_vol.prewarm(4.0)
    scenes.append(("SMOKE rising column", smoke_vol))
    fire_vol = campfire(seed=7)
    fire_vol.prewarm(2.5)
    scenes.append(("FIRE hot base+smoke", fire_vol))

    img = Image.new("RGB", (PANEL_W * 3 + 8, PANEL_H + LABEL_H), (12, 12, 14))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    report = {"seed": 7, "panels": {}}
    for i, (label, vol) in enumerate(scenes):
        rows, opacity = render_panel(vol)
        panel = Image.new("RGB", (PANEL_W, PANEL_H))
        panel.putdata([tuple(int(round(c * 255)) for c in px)
                       for row in rows for px in row])
        img.paste(panel, (i * (PANEL_W + 4), LABEL_H))
        draw.text((i * (PANEL_W + 4) + 8, 8), label, fill=(240, 240, 240),
                  font=font)
        s = vol.stats()
        report["panels"][label.split()[0].lower()] = {
            "size": list(vol.size), "resolution": list(vol.resolution),
            "sim_seconds": round(vol.time, 2), "cells": s.cells,
            "filled": s.filled, "max_density": round(s.max_density, 3),
            "max_temperature_K": round(s.max_temperature, 1),
            "centroid": [round(c, 3) for c in s.centroid],
            "column_top_m": round(max((p[2] for p in vol.points(0.05, 100000)), default=0.0), 2), **opacity,
        }
        print(label, report["panels"][label.split()[0].lower()])
    # Pixel-level checks on the actual rendered panels (anti-canned).
    px = img.load()
    fire_orange = sum(
        1 for y in range(LABEL_H, LABEL_H + PANEL_H)
        for x in range(2 * (PANEL_W + 4), 2 * (PANEL_W + 4) + PANEL_W)
        if px[x, y][0] > 150 and px[x, y][0] > px[x, y][1] + 40
        and px[x, y][1] > px[x, y][2])
    report["fire_orange_pixels"] = fire_orange
    report["render_seconds"] = round(time.time() - started, 2)
    assert report["panels"]["fog"]["bottom_quarter_opacity"] > \
        report["panels"]["fog"]["top_quarter_opacity"] + 0.2, report
    assert report["panels"]["smoke"]["column_top_m"] > 3.0, report
    assert report["panels"]["fire"]["max_temperature_K"] > 900, report
    assert fire_orange > 500, fire_orange
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proof")
    os.makedirs(out, exist_ok=True)
    img.save(os.path.join(out, "volumes.png"))
    with open(os.path.join(out, "volumes.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", os.path.join(out, "volumes.png"), img.size,
          "fire_orange_pixels", fire_orange,
          "in", report["render_seconds"], "s")


if __name__ == "__main__":
    main()
