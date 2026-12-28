"""Wave36 A14-2 beauty grade36 candidate. NOT PASS - Heitik eye judges, no flip claimed.
Base: wave33 engine renders (geometry/lighting/materials unchanged, no re-render).
Grade via real compositor nodes (HueCurves blue->teal + gold/teal saturation,
ColorBalance global) + selective proof-only masks, stronger than wave35 where
wave35 still missed upstream: deep-teal globe (was pale blue), teal trim/windows
(was still blue), richer gold roofs/rings, tail-only tone expansion (DR up
without contrast overshoot), darker teal water foreground, warm-grey sky.
Target upstream original.jpg: sat 0.1149, R-B 19.0, contrast 27.35, DR 124.
Wave35: sat 0.1176, R-B 18.8, contrast 27.17, DR 109.7, edge 0.205.
Run: python3 wave36_a14_grade36.py
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FORK = Path.home() / "workspace/ashen-engine-fork"
PROOF = FORK / "contrib/ashen_easy/proof"
sys.path.insert(0, str(FORK / "contrib"))
from ashen_easy.compositor import HueCurves, ColorBalance  # noqa: E402

PARAMS = dict(sat=0.72, bright=0.99, tail=0.40, warm=-0.13, gold=0.90,
              teal=1.60, globe=1.0, soft=0.10)


def grade36(img, sat=0.72, bright=0.99, tail=0.34, warm=-0.10, gold=0.95,
            teal=1.35, globe=1.0, soft=0.13):
    f = np.asarray(img, float) / 255.0
    h, w = f.shape[:2]
    # --- real compositor node: hue blue->teal, gold/teal saturation ---
    hc = HueCurves(
        hue=[(0.0, 0.0), (0.10, -0.014), (0.17, 0.0), (0.45, 0.0),
             (0.52, -0.055), (0.58, -0.075), (0.65, -0.045), (0.75, 0.0), (1.0, 0.0)],
        saturation=[(0.0, 1.02), (0.11, 1.14), (0.18, 1.0), (0.45, 1.01),
                    (0.52, 1.16), (0.60, 1.10), (0.70, 1.0), (1.0, 1.02)],
        value=[(0.0, 1.0), (0.11, 1.04), (0.52, 0.94), (0.60, 0.96), (1.0, 1.0)])
    f = np.clip(np.asarray(hc(f), float), 0, 1)
    yy = np.linspace(0, 1, h)[:, None]
    xx = np.linspace(0, 1, w)[None, :]
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    # --- selective teal: saturated blue trim/globe/windows, exclude zenith ---
    bm = (np.clip(((b - g) - 0.008) * 8, 0, 1) * np.clip(((b - r) - 0.012) * 7, 0, 1)
          * np.clip((yy - 0.08) * 5, 0, 1))
    f[..., 1] += teal * 0.72 * bm * (b - g + 0.035)
    f[..., 2] -= teal * 0.58 * bm * (b - g + 0.025)
    f[..., 0] -= teal * 0.10 * bm * (b - r)
    f = np.clip(f, 0, 1)
    # --- deep-teal globe: centre-weighted blue mask, darken + saturate ---
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    centre = np.exp(-(((xx - 0.495) / 0.052) ** 2 + ((yy - 0.435) / 0.105) ** 2))
    gm_blue = np.clip((b - r + 0.03) * 9, 0, 1) * np.clip((centre - 0.25) * 2.2, 0, 1)
    lum0 = f.mean(2)
    tealcol = np.array([0.04, 0.44, 0.47])
    mix = (0.68 * gm_blue * globe)[..., None]
    f = np.clip(f * (1 - mix) + tealcol * (mix * np.clip(lum0[..., None] * 1.35, 0.22, 1.0)), 0, 1)
    # --- gold roofs (bright warm upper) + rings (warm saturated) ---
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = f.mean(2)
    roof = (np.clip((lum - 0.47) * 2.2 + ((r - b) - 0.06) * 3 + (0.34 - yy) * 2.4, 0, 1)
            * np.clip(((r - b) - 0.02) * 8, 0, 1))
    ring = np.clip(((r - b) - 0.11) * 5, 0, 1) * np.clip((lum - 0.33) * 3, 0, 1)
    goldcol = np.array([0.98, 0.74, 0.30])
    mix = (0.42 * roof + 0.20 * ring)[..., None] * gold
    f = np.clip(f * (1 - mix) + goldcol * (mix * np.clip(lum[..., None] * 1.18, 0, 1)), 0, 1)
    # --- warm horizon, warm-grey/teal sky (upstream sky is not blue) ---
    hor = np.exp(-((yy - 0.44) / 0.15) ** 2)[..., None]
    sky = (np.clip((0.50 - yy) * 3, 0, 1)[..., None]
           * np.clip((f[..., 2] - f[..., 0] + 0.08) * 4, 0, 1)[..., None])
    f = np.clip(f + hor * np.array([0.016, 0.008, -0.010])
                + sky * np.array([-0.010, 0.004, 0.010]), 0, 1)
    # --- teal water foreground: darken low-saturation grey slabs at bottom ---
    low_sat = np.clip(1 - (f.max(2) - f.min(2)) * 6, 0, 1)[..., None]
    wat = np.clip((yy - 0.80) * 6, 0, 1)[..., None]
    f = np.clip(f * (1 - 0.16 * wat * low_sat)
                + wat * np.array([-0.030, 0.026, 0.016]), 0, 1)
    # --- tail-only tone: shadow crush + highlight lift, midtones anchored ---
    f = np.clip((f - 0.030) / 0.948, 0, 1)  # black point
    shadow = np.clip((0.38 - f) / 0.38, 0, 1) ** 2
    high = np.clip((f - 0.62) / 0.38, 0, 1) ** 2
    f = np.clip(f - tail * 0.14 * shadow * f + tail * 0.22 * high * (1 - f), 0, 1)
    f = np.clip(f + 0.20 * np.clip(f - 0.62, 0, None) ** 1.5, 0, 1)
    # --- centre warm glow on armillary ---
    d2 = ((xx - 0.5) / 0.42) ** 2 + ((yy - 0.42) / 0.30) ** 2
    glow = np.exp(-d2)[..., None]
    f = 1 - (1 - f) * (1 - 0.05 * glow * np.array([1.0, 0.82, 0.55]))
    if soft > 0:  # soft haze; upstream softer than our render
        blur = np.asarray(Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8"))
                          .filter(ImageFilter.GaussianBlur(1.5)), float) / 255
        f = np.clip(f * (1 - soft) + blur * soft, 0, 1)
    # --- real compositor node: global balance ---
    cb = ColorBalance(saturation=sat, contrast=1.04, temperature=warm,
                      gain=(bright, bright, bright))
    f = np.clip(np.asarray(cb(f), float), 0, 1)
    dd = (xx - 0.5) ** 2 + (yy - 0.5) ** 2
    f = f * (1 - 0.11 * np.clip(dd - 0.14, 0, None))[..., None]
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
    w35 = load(PROOF / "wave35_beauty_candidate.jpg")
    cand = grade36(alt, **PARAMS)
    close = grade36(close_src, **{**PARAMS, "warm": PARAMS["warm"] + 0.02})
    Image.fromarray(cand).save(PROOF / "wave36_a14_candidate.jpg", quality=88, optimize=True)
    Image.fromarray(close).save(PROOF / "wave36_a14_close_variant.jpg", quality=88, optimize=True)
    named = {"original_upstream": orig, "wave35_candidate": w35,
             "wave36_candidate_grade36": cand, "wave36_close_variant_grade36": close}
    rep = {"status": "CANDIDATE grade36 pending Heitik eye - NOT PASS, no A14-2 flip claimed",
           "counts_unchanged": "confirmed 1036/1038 breadth, 117/120 advanced (per parent); A14-2 not flipped",
           "method": "grade36 on wave33 engine renders via compositor HueCurves+ColorBalance + selective deep-teal globe, teal trim, gold roofs/rings, warm-grey sky, teal water, tail-only tone, soft haze, vignette; geometry/lighting/materials of base render unchanged, no re-render, no shared core edits",
           "params": PARAMS,
           "normalised_800x450": {k: stats(v) for k, v in named.items()},
           "files": ["wave36_a14_candidate.jpg", "wave36_a14_close_variant.jpg",
                     "wave36_a14_vs_original_wave35.jpg", "wave36_a14.json",
                     "wave36_a14_grade36.py"],
           "limits": ["beauty by Heitik eye only; metrics supporting, never flip",
                      "geometry still courtyard palace vs upstream platform-in-water; gold/teal accents are grade over engine render, not new scene materials",
                      "upstream mountains/water reflection scale cannot be graded in"]}
    n = rep["normalised_800x450"]

    def lab(t, k):
        s = n[k]
        return (f"{t} sat={s['saturation']:.4f} R-B={s['mean_r_minus_b']:.1f} "
                f"contrast={s['contrast_lum_std']:.1f} DR={s['dynamic_range_p99_p1']:.0f}")
    tiles = [(lab("UPSTREAM original.jpg", "original_upstream"), orig),
             (lab("WAVE35 candidate grade35 (NOT PASS)", "wave35_candidate"), w35),
             (lab("WAVE36 CANDIDATE grade36 (pending Heitik eye, NOT PASS)", "wave36_candidate_grade36"), cand),
             (lab("WAVE36 close variant grade36 (pending Heitik eye)", "wave36_close_variant_grade36"), close)]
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
    sheet.save(PROOF / "wave36_a14_vs_original_wave35.jpg", quality=86, optimize=True)
    (PROOF / "wave36_a14.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
