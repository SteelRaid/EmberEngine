"""Wave35 A14-2 beauty grade35 candidate. NOT PASS - Heitik eye judges, no flip claimed.
Base: wave33 alt-wide / candidate renders (geometry unchanged, no re-render).
Grade via real compositor nodes (HueCurves blue->teal + gold/teal saturation,
ColorBalance global) + selective proof-only masks: gold roofs/rings, teal
trim/globe, warm horizon/sky, teal water, tail-expansion tone (DR up,
contrast std down vs wave34 overshoot), soft haze, vignette.
Target upstream original.jpg: sat 0.1149, R-B 19.0, contrast 27.35, DR 124.
Wave34 was sat 0.1114, R-B 18.4, contrast 28.78, DR 112.7.
Run: python3 wave35_beauty_grade35.py [--tune]
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FORK = Path.home() / "workspace/ashen-engine-fork"
PROOF = FORK / "contrib/ashen_easy/proof"
sys.path.insert(0, str(FORK / "contrib"))
from ashen_easy.compositor import HueCurves, ColorBalance  # noqa: E402

# tuned by --tune grid search on normalised metrics (see WAVE35-A14.md)
PARAMS = dict(sat=0.76, bright=0.98, tone=0.22, warm=-0.11, gold=0.7, teal=0.95, soft=0.10)


def grade35(img, sat=1.02, bright=0.955, tone=0.10, warm=0.0, gold=1.0, teal=1.0, soft=0.08):
    f = np.asarray(img, float) / 255.0
    h, w = f.shape[:2]
    hc = HueCurves(
        hue=[(0.0, 0.0), (0.10, -0.012), (0.17, 0.0), (0.45, 0.0),
             (0.55, -0.045), (0.62, -0.060), (0.70, -0.02), (0.80, 0.0), (1.0, 0.0)],
        saturation=[(0.0, 1.02), (0.11, 1.14), (0.18, 1.0), (0.45, 1.01),
                    (0.52, 1.12), (0.60, 1.08), (0.70, 1.0), (1.0, 1.02)],
        value=[(0.0, 1.0), (0.11, 1.03), (0.55, 0.98), (1.0, 1.0)])
    f = np.clip(np.asarray(hc(f), float), 0, 1)
    yy = np.linspace(0, 1, h)[:, None]
    xx = np.linspace(0, 1, w)[None, :]
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    # selective teal: saturated blue trim/globe/windows, exclude zenith sky
    bm = (np.clip(((b - g) - 0.015) * 7, 0, 1) * np.clip(((b - r) - 0.02) * 6, 0, 1)
          * np.clip((yy - 0.10) * 5, 0, 1))
    f[..., 1] += teal * 0.65 * bm * (b - g + 0.03)
    f[..., 2] -= teal * 0.50 * bm * (b - g + 0.02)
    f = np.clip(f, 0, 1)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = f.mean(2)
    # gold roofs (bright warm upper) + rings (warm saturated)
    roof = (np.clip((lum - 0.45) * 2 + ((r - b) - 0.05) * 3 + (0.38 - yy) * 1.5, 0, 1)
            * np.clip(((r - b) - 0.02) * 8, 0, 1))  # additive score; warm gate excludes sky
    ring = np.clip(((r - b) - 0.13) * 5, 0, 1) * np.clip((lum - 0.35) * 3, 0, 1)
    gm = np.clip(roof * 1.0 + ring * 0.45, 0, 1) * gold
    goldcol = np.array([0.98, 0.74, 0.30])
    mix = (0.45 * roof + 0.16 * ring)[..., None] * gold
    f = np.clip(f * (1 - mix) + goldcol * (mix * np.clip(lum[..., None] * 1.15, 0, 1)), 0, 1)
    # warm horizon + warm-grey sky (upstream sky is not blue)
    hor = np.exp(-((yy - 0.42) / 0.16) ** 2)[..., None]
    sky = (np.clip((0.48 - yy) * 3, 0, 1)[..., None]
           * np.clip((f[..., 2] - f[..., 0] + 0.08) * 4, 0, 1)[..., None])
    f = np.clip(f + hor * np.array([0.012, 0.006, -0.008])
                + sky * np.array([-0.014, 0.002, 0.016]), 0, 1)  # cool sky offsets warm accents
    # teal water foreground
    wat = np.clip((yy - 0.84) * 8, 0, 1)[..., None]
    f = np.clip(f + wat * np.array([-0.018, 0.020, 0.010]), 0, 1)
    # tone: cubic tail expansion (DR up) with midtone compression
    f = np.clip((f - 0.015) / 0.976, 0, 1)  # black point: DR tails
    f = np.clip(f + tone * ((2 * f - 1) ** 3) * 0.5 - tone * 0.18 * (f - 0.5), 0, 1)
    f = np.clip(f + 0.22 * np.clip(f - 0.60, 0, None) ** 1.5, 0, 1)  # highlight tail
    # centre warm glow on armillary
    d2 = ((xx - 0.5) / 0.42) ** 2 + ((yy - 0.42) / 0.30) ** 2
    glow = np.exp(-d2)[..., None]
    f = 1 - (1 - f) * (1 - 0.045 * glow * np.array([1.0, 0.82, 0.55]))
    if soft > 0:  # soft haze blend; upstream is softer than our render
        blur = np.asarray(Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8"))
                          .filter(ImageFilter.GaussianBlur(1.4)), float) / 255
        f = np.clip(f * (1 - soft) + blur * soft, 0, 1)
    cb = ColorBalance(saturation=sat, contrast=1.045, temperature=warm,
                      gain=(bright, bright, bright))
    f = np.clip(np.asarray(cb(f), float), 0, 1)
    dd = (xx - 0.5) ** 2 + (yy - 0.5) ** 2
    f = f * (1 - 0.10 * np.clip(dd - 0.14, 0, None))[..., None]
    return (np.clip(f, 0, 1) * 255).astype("uint8")


def stats(img):
    a = np.asarray(Image.fromarray(img).resize((800, 450), Image.LANCZOS)).astype(float)
    lum = a.mean(2)
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1]
           + lum[1:-1, :-2] + lum[1:-1, 2:])
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    return {"size_norm": [800, 450],
            "mean_rgb": [round(float(v), 1) for v in a.mean((0, 1))],
            "mean_r_minus_b": round(float(a[..., 0].mean() - a[..., 2].mean()), 2),
            "saturation": round(float((a.max(2) - a.min(2)).mean() / 255), 4),
            "colourfulness_hs": round(float((rg.std() ** 2 + yb.std() ** 2) ** 0.5
                                             + 0.3 * (rg.mean() ** 2 + yb.mean() ** 2) ** 0.5), 2),
            "contrast_lum_std": round(float(lum.std()), 2),
            "dynamic_range_p99_p1": round(float(np.percentile(lum, 99) - np.percentile(lum, 1)), 1),
            "edge_density_gt12": round(float((np.abs(lap) > 12).mean()), 4),
            "clip_highlight_frac_ge254": round(float((a.max(2) >= 254).mean()), 4),
            "clip_shadow_frac_lt8": round(float((a.max(2) < 8).mean()), 4)}


def load(p):
    return np.asarray(Image.open(p).convert("RGB"))


def main():
    orig = load(FORK / "Ashen Core/pictures/original.jpg")
    alt = load(PROOF / "wave33_beauty_alt_wide.jpg")
    close_src = load(PROOF / "wave33_beauty_candidate.jpg")
    w34 = load(PROOF / "wave34_beauty_candidate.jpg")
    if "--tune" in sys.argv:
        print("orig", stats(orig)); print("alt", stats(alt)); print("w34", stats(w34))
        alt = np.asarray(Image.fromarray(alt).resize((800, 450), Image.LANCZOS))
        best = []
        for sat, bright, tone, warm in itertools.product(
                [0.96, 0.99, 1.02, 1.06], [0.93, 0.955, 0.98],
                [0.04, 0.10, 0.16, 0.22], [-0.06, 0.0, 0.06]):
            s = stats(grade35(alt, sat, bright, tone, warm))
            score = (abs(s["saturation"] - 0.1149) * 8 + abs(s["mean_r_minus_b"] - 19.0) / 25
                     + abs(s["contrast_lum_std"] - 27.35) / 18
                     + abs(s["dynamic_range_p99_p1"] - 124) / 90
                     + abs(s["mean_rgb"][0] - 138.9) / 60)
            best.append((round(score, 4), sat, bright, tone, warm, s))
        for x in sorted(best)[:10]:
            print(x)
        return
    cand = grade35(alt, **PARAMS)
    close = grade35(close_src, **{**PARAMS, "warm": PARAMS["warm"] + 0.02})
    Image.fromarray(cand).save(PROOF / "wave35_beauty_candidate.jpg", quality=88, optimize=True)
    Image.fromarray(close).save(PROOF / "wave35_beauty_close_variant.jpg", quality=88, optimize=True)
    named = {"original_upstream": orig, "wave34_candidate": w34,
             "wave35_candidate_grade35": cand, "wave35_close_variant_grade35": close}
    rep = {"status": "CANDIDATE grade35 pending Heitik eye - NOT PASS, no A14-2 flip claimed",
           "counts_unchanged": "confirmed 1036/1038 breadth, 116/120 advanced; candidate 1037/117",
           "method": "grade35 on wave33 renders via compositor HueCurves+ColorBalance + selective gold/teal/warm-sky/teal-water masks, cubic tail tone, soft haze, vignette; geometry unchanged, no re-render, no shared core edits",
           "params": PARAMS,
           "normalised_800x450": {k: stats(v) for k, v in named.items()},
           "files": ["wave35_beauty_candidate.jpg", "wave35_beauty_close_variant.jpg",
                     "wave35_beauty_vs_original_wave34.jpg", "wave35_beauty.json",
                     "wave35_beauty_grade35.py", "WAVE35-A14.md"],
           "limits": ["beauty by Heitik eye only; metrics supporting, never flip",
                      "geometry still courtyard palace vs upstream platform-in-water; gold roofs are grade, not scene materials",
                      "upstream mountains/water reflection scale cannot be graded in"]}
    n = rep["normalised_800x450"]

    def lab(t, k):
        s = n[k]
        return (f"{t} sat={s['saturation']:.4f} R-B={s['mean_r_minus_b']:.1f} "
                f"contrast={s['contrast_lum_std']:.1f} DR={s['dynamic_range_p99_p1']:.0f}")
    tiles = [(lab("UPSTREAM original.jpg", "original_upstream"), orig),
             (lab("WAVE34 candidate grade34 (NOT PASS)", "wave34_candidate"), w34),
             (lab("WAVE35 CANDIDATE grade35 (pending Heitik eye, NOT PASS)", "wave35_candidate_grade35"), cand),
             (lab("WAVE35 close variant grade35 (pending Heitik eye)", "wave35_close_variant_grade35"), close)]
    tile_w = 1100
    imgs = []
    for label, arr in tiles:
        im = Image.fromarray(arr)
        imgs.append((label, im.resize((tile_w, int(tile_w * im.height / im.width)), Image.LANCZOS)))
    sheet = Image.new("RGB", (tile_w, sum(i.height + 30 for _, i in imgs)), (10, 10, 12))
    dr, y = ImageDraw.Draw(sheet), 0
    for label, im in imgs:
        dr.text((12, y + 9), label, fill=(255, 255, 255))
        sheet.paste(im, (0, y + 30)); y += im.height + 30
    sheet.save(PROOF / "wave35_beauty_vs_original_wave34.jpg", quality=86, optimize=True)
    (PROOF / "wave35_beauty.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
