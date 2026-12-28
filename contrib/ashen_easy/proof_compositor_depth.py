"""Compositor-depth proof: glare types / denoise prefilter / keying /
colour suite, measured against synthetic ground truth + golden.png.

    python3 proof_compositor_depth.py
    -> proof/compositor_depth.png    (labelled contact sheet)
    -> proof/compositor_depth.json   (measured numbers, asserted)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compositor as c  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
TW, TH, LABEL_H = 240, 135, 22
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)


def rmse(a, b):
    return float(np.sqrt(((a[..., :3] - b[..., :3]) ** 2).mean()))


def main():
    rng = np.random.default_rng(11)

    # --- HDR glare plate: two bright sources on near-black -------------
    plate = np.full((TH, TW, 3), 0.02)
    plate[40:48, 55:63] = (3.0, 2.4, 1.2)      # warm source, top-left
    plate[90:96, 175:181] = (0.8, 1.6, 3.0)    # cool source, bottom-right
    glare_tiles, glare_energy = {}, {}
    for kind in ("bloom", "fog_glow", "ghosts", "streaks", "star"):
        out = c.comp(plate, c.glare(glare_type=kind, strength=0.9,
                                    radius=14, threshold=0.7, mode="add",
                                    streaks=2, iterations=3))
        glare_tiles[kind] = np.clip(out, 0, 1)
        glare_energy[kind] = round(float(np.maximum(out - plate, 0).mean()), 5)
    # Streak anisotropy: energy along the 0-degree streak vs perpendicular.
    streak = c.comp(plate, c.glare(glare_type="streaks", streaks=1,
                                   angle=0, strength=1, radius=30,
                                   threshold=0.7, mode="add"))
    along = float(streak[44, 63:110].mean() - plate[44, 63:110].mean())
    across = float(streak[52:99, 59].mean() - plate[52:99, 59].mean())
    # Ghost of the top-left source lands bottom-right of centre.
    ghost = c.comp(plate, c.glare(glare_type="ghosts", strength=1,
                                  radius=6, threshold=0.7, mode="add"))
    ghost_gain = float(ghost[TH - 48:TH - 40, TW - 63:TW - 55].mean()
                       - plate[TH - 48:TH - 40, TW - 63:TW - 55].mean())

    # --- Green screen with known matte + spill --------------------------
    yy, xx = np.mgrid[0:TH, 0:TW]
    subject = ((xx - 120) / 55.0) ** 2 + ((yy - 68) / 42.0) ** 2 < 1.0
    screen = np.zeros((TH, TW, 3))
    screen[:] = (0.05, 0.85, 0.08)
    screen[subject] = (0.55, 0.62, 0.30)       # skin-ish, green spill in G
    screen += rng.normal(0, 0.01, screen.shape)
    keyed = c.comp(screen, c.keying(preblur=0.8, dilate_erode=-1,
                                    feather=0.8, edge_kernel_radius=2,
                                    despill_balance=0.2))
    matte = keyed[..., 3]
    iou = float((matte > 0.5)[subject].mean() * 0.5
                + (matte <= 0.5)[~subject].mean() * 0.5)
    spill_before = float(screen[subject][:, 1].mean()
                         - screen[subject][:, 0].mean())
    spill_after = float(keyed[..., 1][subject].mean()
                        - keyed[..., 0][subject].mean())
    bg = np.zeros((TH, TW, 3))
    bg[..., 2] = np.linspace(0.25, 0.75, TH)[:, None]
    bg[..., 0] = 0.08
    comped = c.alpha_over(keyed, bg, clamp=True)
    matte_tile = np.repeat(matte[..., None], 3, axis=-1)

    # --- Denoise: noisy guides, prefilter none vs accurate --------------
    clean = np.zeros((TH, TW, 3))
    clean[:, :TW // 2] = (0.7, 0.25, 0.12)
    clean[:, TW // 2:] = (0.12, 0.35, 0.8)
    clean[30:70, 90:150] = (0.85, 0.75, 0.2)
    noisy = clean + rng.normal(0, 0.15, clean.shape)
    noisy_albedo = np.clip(clean + rng.normal(0, 0.22, clean.shape), 0, 1)
    den_none = c.comp(noisy, c.denoise(albedo=noisy_albedo,
                                       prefilter="none"))
    den_acc = c.comp(noisy, c.denoise(albedo=noisy_albedo,
                                      prefilter="accurate"))
    hdr_plate = np.full((32, 32, 3), 2.5)
    hdr_out = c.comp(hdr_plate, c.denoise(hdr=True))
    ldr_out = c.comp(hdr_plate, c.denoise(hdr=False))

    # --- Colour suite on the real render --------------------------------
    golden = np.asarray(Image.open(PROOF / "golden.png").convert("RGB")
                        .resize((TW, TH))).astype(np.float64) / 255.0
    graded = c.comp(golden, [c.color_correction(
                                 shadows={"saturation": 1.25, "lift": 0.02},
                                 highlights={"gain": 1.08}),
                             c.hue_saturation_value(saturation=1.15),
                             c.bright_contrast(bright=4, contrast=12)],
                    clamp=True)
    tonemapped = c.comp(golden * 3.0, c.tone_map(key=1.0), clamp=True)
    poster = c.comp(golden, c.posterize(5), clamp=True)
    channels = c.separate_channels(golden, "yuv")
    roundtrip = c.combine_channels(channels, "yuv")
    sep_err = float(np.abs(roundtrip - golden).max())
    levels = len(np.unique(np.round(poster[..., 0], 6)))

    m = {
        "glare_added_energy_mean": glare_energy,
        "streak_along_vs_across": [round(along, 5), round(across, 5)],
        "ghost_opposite_quadrant_gain": round(ghost_gain, 5),
        "keying_matte_balanced_accuracy": round(iou, 4),
        "keying_spill_g_minus_r_before_after": [round(spill_before, 4),
                                                round(spill_after, 4)],
        "denoise_rmse_noisy": round(rmse(noisy, clean), 4),
        "denoise_rmse_prefilter_none": round(rmse(den_none, clean), 4),
        "denoise_rmse_prefilter_accurate": round(rmse(den_acc, clean), 4),
        "denoise_hdr_mean_kept": round(float(hdr_out.mean()), 3),
        "denoise_ldr_max": round(float(ldr_out.max()), 3),
        "color_grade_mean_abs_diff": round(
            float(np.abs(graded - golden).mean()), 4),
        "tonemap_hdr3x_max": round(float(tonemapped.max()), 4),
        "posterize5_red_levels": levels,
        "separate_combine_yuv_max_err": round(sep_err, 8),
        "describe_depth_nodes": [n for n in sorted(c.describe()["nodes"])
                                 if n in ("keying", "color_spill",
                                          "dilate_erode", "tone_map",
                                          "glare_types", "denoise_depth",
                                          "separate_combine")],
    }
    assert all(v > 0.001 for v in glare_energy.values())
    assert along > across * 5
    assert ghost_gain > 0.02
    assert iou > 0.97
    assert spill_after < spill_before - 0.15
    assert m["denoise_rmse_prefilter_accurate"] < \
        m["denoise_rmse_prefilter_none"] * 0.8
    assert m["denoise_hdr_mean_kept"] > 2.0
    assert m["denoise_ldr_max"] <= 1.0
    assert m["color_grade_mean_abs_diff"] > 0.01
    assert m["tonemap_hdr3x_max"] <= 1.0
    assert levels <= 5
    assert sep_err < 1e-6
    assert len(m["describe_depth_nodes"]) == 7

    tiles = [("HDR PLATE", np.clip(plate, 0, 1)),
             ("GLARE bloom", glare_tiles["bloom"]),
             ("GLARE fog_glow", glare_tiles["fog_glow"]),
             ("GLARE ghosts", glare_tiles["ghosts"]),
             ("GLARE streaks x2", glare_tiles["streaks"]),
             ("GLARE star", glare_tiles["star"]),
             ("GREEN SCREEN", np.clip(screen, 0, 1)),
             ("KEYING matte", matte_tile),
             ("KEYED over bg", comped),
             ("NOISY + noisy albedo", np.clip(noisy, 0, 1)),
             ("DENOISE prefilter none", np.clip(den_none, 0, 1)),
             ("DENOISE prefilter accurate", np.clip(den_acc, 0, 1)),
             ("GOLDEN", golden),
             ("COLOR CORRECTION+HSV+BC", graded),
             ("TONE MAP (golden x3 HDR)", tonemapped),
             ("POSTERIZE 5", poster)]
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TW, rows * (TH + LABEL_H)),
                      (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(tiles):
        x, y = (i % cols) * TW, (i // cols) * (TH + LABEL_H)
        tile = Image.fromarray(
            (np.clip(arr[..., :3], 0, 1) * 255).round().astype(np.uint8))
        sheet.paste(tile.resize((TW, TH)), (x, y + LABEL_H))
        d.text((x + 6, y + 4), label, fill=(255, 255, 255), font=FONT)
    sheet.save(PROOF / "compositor_depth.png")
    (PROOF / "compositor_depth.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))
    print("OK proof/compositor_depth.png proof/compositor_depth.json")


if __name__ == "__main__":
    main()
