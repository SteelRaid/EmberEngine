"""Advanced hair BSDF proof: Marschner/Chiang R/TT/TRT on real curves.

Run from repo root (no GPU/xvfb needed -- CPU curve renderer):
  PYTHONPATH=contrib python3 contrib/ashen_easy/proof/hair_bsdf_proof.py

Light: 12 panels at 480x270 stitched to hair_bsdf.png + hair_bsdf.json
with measured lobe/groom/variation numbers.  Strands are real
soft_hair guide+child curves (panel 8: Bezier curls; panels 9-12:
clump/frizz/kink groom modifiers + melanin variation on the same
cap), shaded per point by hair_bsdf.
"""
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
from ashen_easy.hair_bsdf import (absorption, apply_groom_modifiers,
                                  cap_strands, clump_strands, curl_strands,
                                  frizz_strands, groom_stats, hair_lobes,
                                  hair_material, kink_strands, render_curves,
                                  sample_hair, shade_hair,
                                  varied_hair_params)

PANEL_W, PANEL_H = 480, 270
SCALP = ((0, 0, 1.6), 0.55, "#c89878")
FRONT = (-0.5, -0.6, 0.8)
BACK = (0.3, 0.9, 0.35)
T, VIEW = (0, 0, -1), (0, -1, 0.2)


def lum(rgb):
    return round(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2], 4)


strands = cap_strands(guides=70, children_per_guide=4, steps=30)
curls = curl_strands(count=260, seed=4)
panels_spec = [
    ("black front (R shine)", strands, hair_material("black"), FRONT),
    ("brown front", strands, hair_material("brown"), FRONT),
    ("blonde front", strands, hair_material("blonde"), FRONT),
    ("red front (pheomelanin)", strands, hair_material("red"), FRONT),
    ("grey front (rough)", strands, hair_material("grey"), FRONT),
    ("brown BACKLIT (TT glow)", strands, hair_material("brown"), BACK),
    ("blonde smooth rough=0.08", strands,
     hair_material("blonde", roughness=0.08), FRONT),
    ("blue dyed Bezier curls", curls, hair_material("blue_dyed"), FRONT),
    ("brown clump=0.65", clump_strands(strands, factor=0.65, seed=2),
     hair_material("brown"), FRONT),
    ("brown frizz=0.035", frizz_strands(strands, amount=0.035, seed=2),
     hair_material("brown"), FRONT),
    ("brown kink curl a=0.045 f=4",
     kink_strands(strands, amplitude=0.045, frequency=4.0, seed=2),
     hair_material("brown"), FRONT),
    ("brown melanin_variation=0.65", strands,
     hair_material("brown", melanin_variation=0.65, variation_seed=2),
     FRONT),
]

out = {"strands": {"cap": len(strands), "curls": len(curls),
                   "points_per_strand": len(strands[0])},
       "panels": {}}
images = []
for label, groom, params, light in panels_spec:
    img = render_curves(groom, params, width=PANEL_W, height=PANEL_H,
                        light_dir=light, scalp=SCALP, eye=(0, -3.05, 1.82),
                        target=(0, 0, 1.22), light_color=(2.0, 1.95, 1.8),
                        strand_radius_px=1.55, exposure=0.92)
    images.append((label, img))
    out["panels"][label] = img.stats()
    print(label, img.stats())

# Measured lobe behaviour (single fibre, front vs back geometry)
out["lobes"] = {}
for name in ("black", "brown", "blonde", "red"):
    p = hair_material(name)
    front = hair_lobes(p, T, VIEW, (0.15, -1, 0.02))
    back = hair_lobes(p, T, VIEW, (0, 1, -0.3))
    out["lobes"][name] = {
        "absorption_sigma_a": [round(v, 3) for v in absorption(p)],
        "front_R_lum": lum(front["R"]), "front_TT_lum": lum(front["TT"]),
        "back_TT_lum": lum(back["TT"]), "back_R_lum": lum(back["R"]),
        "back_TT_rgb": [round(v, 4) for v in back["TT"]],
    }

# Roughness: R peak height; cuticle: R peak position; reciprocity; MC.
out["roughness_R_peak"] = {
    str(r): lum(hair_lobes(hair_material("blonde", roughness=r),
                           T, VIEW, (0.15, -1, 0.02))["R"])
    for r in (0.08, 0.3, 0.7)}


def r_peak_theta(cuticle):
    p = hair_material("brown", cuticle_angle_deg=cuticle, roughness=0.12)
    best = max(range(-60, 61), key=lambda d: lum(hair_lobes(
        p, T, VIEW, (0.1 * math.cos(math.radians(d)),
                     -math.cos(math.radians(d)),
                     -math.sin(math.radians(d))))["R"]))
    return best


out["cuticle_R_peak_theta_i_deg"] = {str(c): r_peak_theta(c)
                                     for c in (0.0, 3.0, 7.0)}
p = hair_material("chestnut")
fwd = shade_hair(p, T, VIEW, (0.15, -1, 0.02))
rev = shade_hair(p, T, (0.15, -1, 0.02), VIEW)
out["reciprocity_max_error"] = max(abs(a - b) for a, b in zip(fwd, rev))
rng = random.Random(7)
vals = []
for _ in range(2000):
    wi, pdf, value = sample_hair(hair_material("brown"), T, VIEW, rng)
    vals.append(lum(value) / pdf)
out["sampling_mc_integrated_reflectance"] = round(sum(vals) / len(vals), 4)

# Groom modifiers + melanin variation + retuned MS, measured.
groomed = apply_groom_modifiers(strands, clump=0.55, frizz=0.02,
                                kink=0.03, kink_type="curl", seed=2)
out["groom"] = {
    "base": groom_stats(strands),
    "clump_0.65": groom_stats(clump_strands(strands, factor=0.65, seed=2)),
    "frizz_0.035": groom_stats(frizz_strands(strands, amount=0.035, seed=2)),
    "kink_curl": groom_stats(kink_strands(strands, amplitude=0.045,
                                          frequency=4.0, seed=2)),
    "combined_clump_frizz_kink": groom_stats(groomed),
    "roots_planted": all(a[0] == b[0]
                         for a, b in zip(strands, groomed)),
}
varied = varied_hair_params(
    hair_material("brown", melanin_variation=0.65, variation_seed=2),
    len(strands))
melanins = [p.melanin for p in varied]
out["melanin_variation"] = {
    "preset": "brown", "variation": 0.65, "strands": len(varied),
    "melanin_min": round(min(melanins), 3),
    "melanin_mean": round(sum(melanins) / len(melanins), 3),
    "melanin_max": round(max(melanins), 3),
}
out["multiple_scattering_retune"] = {}
for name in ("black", "brown", "blonde"):
    p = hair_material(name)
    front = hair_lobes(p, T, VIEW, (0.15, -1, 0.02))
    back = hair_lobes(p, T, VIEW, (0, 1, -0.3))
    out["multiple_scattering_retune"][name] = {
        "front_MS_lum": lum(front["multiple_scattering"]),
        "front_R_lum": lum(front["R"]),
        "back_MS_lum": lum(back["multiple_scattering"]),
        "back_TT_lum": lum(back["TT"]),
    }

# Contact sheet with labels (PIL, as in the other proofs)
from PIL import Image, ImageDraw

sheet = Image.new("RGB", (PANEL_W * 4, PANEL_H * 3), (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for i, (label, img) in enumerate(images):
    panel = Image.frombytes("RGB", (PANEL_W, PANEL_H), img.pixels)
    x, y = (i % 4) * PANEL_W, (i // 4) * PANEL_H
    sheet.paste(panel, (x, y))
    draw.rectangle([x, y, x + 8 + 7 * len(label), y + 18], fill=(0, 0, 0))
    draw.text((x + 5, y + 4), label, fill=(255, 255, 255))
sheet.save(HERE / "hair_bsdf.png")
out["sheet"] = {"path": "hair_bsdf.png", "size": list(sheet.size),
                "panels": [label for label, _ in images]}
(HERE / "hair_bsdf.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
