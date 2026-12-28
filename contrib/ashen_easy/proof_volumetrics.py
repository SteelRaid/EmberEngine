"""Proof frames for volumetrics.py: fire / smoke / fog x 3 times + phase.

Writes proof/volumetrics_contact.png, proof/volumetrics_{fire,smoke,fog}.png
and proof/volumetrics.json.  Run: python3 proof_volumetrics.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import volumetrics as V

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "proof"
OUT.mkdir(exist_ok=True)
W, H = 264, 330
TIMES = (0.0, 0.6, 1.2)


def fire_scene(t):
    field = V.fire_field(origin=(0, 0, 0.15), height=2.15, radius=0.62,
                         density=1.55, wind=(0.14, 0, 0), smoke_amount=0.85,
                         smoke_height=2.7, time=t, seed=4)
    stones = [V.Sphere((0.95 * math.cos(a), 0.95 * math.sin(a), 0.16), 0.24,
                       color=(0.23, 0.22, 0.21))
              for a in [i * math.tau / 9 for i in range(9)]]
    logs = [V.Box((-0.75, -0.14, 0.02), (0.75, 0.14, 0.22),
                  color=(0.16, 0.09, 0.05)),
            V.Box((-0.14, -0.75, 0.02), (0.14, 0.75, 0.20),
                  color=(0.13, 0.07, 0.04))]
    return V.render(
        field, V.fire_material(), V.Camera((0.4, -6.4, 2.1), (0, 0, 1.55),
                                           fov_deg=44),
        width=W, height=H, sun_dir=(-0.55, 0.65, 0.30),
        sun_color=(0.55, 0.42, 0.32), ambient=(0.08, 0.10, 0.16),
        background_top=(0.015, 0.03, 0.09),
        background_bottom=(0.09, 0.06, 0.05),
        ground_color=(0.075, 0.065, 0.055), occluders=stones + logs,
        steps=52, shadow_steps=8, bake_resolution=(56, 56, 80))


def smoke_scene(t):
    field = V.smoke_field(origin=(0, 0, 2.55), height=4.7, radius=0.62,
                          density=2.1, wind=(0.55, 0, 0), time=t, seed=9)
    chimney = V.Box((-0.42, -0.42, 0.9), (0.42, 0.42, 2.6),
                    color=(0.42, 0.20, 0.14))
    cap = V.Box((-0.55, -0.55, 2.5), (0.55, 0.55, 2.68),
                color=(0.25, 0.22, 0.20))
    roof = V.Box((-2.6, -1.5, 0.0), (2.6, 1.5, 0.95),
                 color=(0.20, 0.16, 0.14))
    return V.render(
        field, V.smoke_material(color=(0.24, 0.24, 0.27), density=1.7, absorption_color=(0.52, 0.52, 0.55)), V.Camera((0.6, -10.5, 3.6), (0.7, 0, 3.7),
                                            fov_deg=46),
        width=W, height=H, sun_dir=(-1.0, 0.12, 0.38),
        sun_color=(1.05, 0.82, 0.58), ambient=(0.15, 0.18, 0.26),
        background_top=(0.10, 0.20, 0.42),
        background_bottom=(0.62, 0.48, 0.34),
        ground_color=(0.14, 0.16, 0.12), occluders=[chimney, cap, roof],
        steps=52, shadow_steps=8, bake_resolution=(64, 48, 80))


def fog_scene(t):
    field = V.fog_field(bounds=((-16, -4, 0), (16, 26, 8)), density=0.8,
                        height=1.7, patchiness=0.7, noise_scale=0.14,
                        wind=(0.85, 0, 0), time=t, seed=2)
    trees = []
    for x, y, s in ((-4.5, 3.0, 1.0), (-1.8, 6.5, 1.35), (2.6, 4.2, 0.9),
                    (5.2, 8.5, 1.5), (0.4, 11.0, 1.7), (-6.5, 10.0, 1.6)):
        trees.append(V.Box((x - 0.14 * s, y - 0.14 * s, 0),
                           (x + 0.14 * s, y + 0.14 * s, 1.7 * s),
                           color=(0.10, 0.07, 0.05)))
        trees.append(V.Sphere((x, y, 2.5 * s), 1.15 * s,
                              color=(0.045, 0.10, 0.055)))
        trees.append(V.Sphere((x + 0.5 * s, y, 3.3 * s), 0.8 * s,
                              color=(0.05, 0.115, 0.06)))
    return V.render(
        field, V.fog_material(density=0.058, anisotropy=0.55),
        V.Camera((0, -8.5, 2.3), (0, 5, 1.5), fov_deg=46),
        width=W, height=H, sun_dir=(0.25, 1.0, 0.22),
        sun_color=(0.85, 0.66, 0.46), ambient=(0.15, 0.18, 0.25),
        background_top=(0.16, 0.28, 0.50),
        background_bottom=(0.55, 0.44, 0.32),
        ground_color=(0.12, 0.15, 0.10), occluders=trees,
        steps=52, shadow_steps=8, bake_resolution=(56, 56, 32))


SCENES = [("fire", fire_scene), ("smoke", smoke_scene), ("fog", fog_scene)]


def phase_panel(width, height=190):
    """Phase curves p(cos) log-ish scaled: g=-0.5, 0, 0.5, 0.85, dual."""
    img = Image.new("RGB", (width, height), (16, 18, 24))
    draw = ImageDraw.Draw(img)
    curves = [("g=-0.5", lambda mu: V.phase_hg(mu, -0.5), (120, 170, 255)),
              ("g=0 iso", lambda mu: V.phase_hg(mu, 0.0), (170, 170, 170)),
              ("g=0.5", lambda mu: V.phase_hg(mu, 0.5), (255, 190, 90)),
              ("g=0.85", lambda mu: V.phase_hg(mu, 0.85), (255, 110, 70)),
              ("dual 0.8/-0.5", lambda mu: V.phase_dual(mu, 0.8, -0.5, 0.3),
               (140, 255, 170))]
    left, right, top, bottom = 46, width - 130, 18, height - 34
    draw.rectangle([left, top, right, bottom], outline=(90, 95, 110))
    for frac, label in ((0.0, "-1 back"), (0.5, "0 side"), (1.0, "+1 forward")):
        x = left + frac * (right - left)
        draw.line([x, top, x, bottom], fill=(45, 50, 62))
        draw.text((x - 22, bottom + 6), label, fill=(200, 205, 215))
    draw.text((6, top), "p(cos)\nlog", fill=(200, 205, 215))
    for i, (label, func, color) in enumerate(curves):
        points = []
        for px in range(left, right + 1):
            mu = -1.0 + 2.0 * (px - left) / (right - left)
            value = math.log10(func(mu) * 4 * math.pi)   # 0 = isotropic
            frac = (value + 1.3) / 3.1
            points.append((px, bottom - frac * (bottom - top)))
        draw.line(points, fill=color, width=2)
        ly = top + 6 + i * 20
        draw.line([right + 12, ly + 5, right + 34, ly + 5], fill=color, width=3)
        draw.text((right + 40, ly), label, fill=(220, 225, 235))
    return img


def main():
    report = {"times": list(TIMES), "scenes": {}}
    rows = []
    for name, scene in SCENES:
        frames = []
        for t in TIMES:
            result = scene(t)
            frames.append(Image.fromarray(result.to_uint8(exposure=1.15)))
            report["scenes"].setdefault(name, []).append(
                {"time": t, **{k: round(v, 5) if isinstance(v, float) else v
                               for k, v in result.stats.items()}})
            print(name, t, {k: round(result.stats[k], 4) for k in
                            ("mean_opacity", "max_emission",
                             "mean_scattering", "render_seconds")})
        frames[-1].save(OUT / f"volumetrics_{name}.png")
        rows.append(frames)
    label_h, pad = 22, 6
    sheet_w = W * 3 + pad * 4
    sheet_h = (H + label_h) * 3 + pad * 4 + 190 + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 11, 14))
    draw = ImageDraw.Draw(sheet)
    for r, (name, _) in enumerate(SCENES):
        for c, t in enumerate(TIMES):
            x = pad + c * (W + pad)
            y = pad + r * (H + label_h + pad)
            draw.text((x + 4, y + 4), f"{name}  t={t:.1f}s",
                      fill=(230, 233, 240))
            sheet.paste(rows[r][c], (x, y + label_h))
    sheet.paste(phase_panel(sheet_w - pad * 2),
                (pad, pad + 3 * (H + label_h + pad)))
    sheet.save(OUT / "volumetrics_contact.png")
    report["phase"] = {
        "hg_g0.65_forward": V.phase_hg(1.0, 0.65),
        "hg_g0.65_back": V.phase_hg(-1.0, 0.65),
        "dual_forward": V.phase_dual(1.0, 0.8, -0.5, 0.3),
        "dual_back": V.phase_dual(-1.0, 0.8, -0.5, 0.3),
        "isotropic": V.phase_isotropic(),
    }
    (OUT / "volumetrics.json").write_text(json.dumps(report, indent=2))
    print("wrote", OUT / "volumetrics_contact.png", sheet.size)


if __name__ == "__main__":
    main()
