"""Wave32 A14-2 beauty CANDIDATE (pending Heitik eye, never PASS).

Light post only -- no new GL render (host RAM avail ~0.53GiB at run,
wave31 hero peak RSS 576.8MiB). Base = wave31 B_low_centre variant
(960x540, armillary/stairs dominant) graded toward upstream
original.jpg (sat 0.1149, R-B 19.0): selective teal desat, cool
sky gradient, warm horizon glow, haze soften, shadow lift.
Alt tile = wave31 F_water hero full-frame, same grade.
Run: python3 proof/wave32_beauty_grade.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROOF = Path(__file__).resolve().parent
FORK = PROOF.parents[2]


def stats(img):
    f = img.astype(float)
    lum = f.mean(axis=2)
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1]
           + lum[1:-1, :-2] + lum[1:-1, 2:])
    rg, yb = f[..., 0] - f[..., 1], 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
        "mean_r_minus_b": round(float(f[..., 0].mean() - f[..., 2].mean()), 1),
        "saturation": round(float((img.max(axis=2) - img.min(axis=2)).mean() / 255), 4),
        "colourfulness_hs": round(float(
            (rg.std() ** 2 + yb.std() ** 2) ** 0.5
            + 0.3 * (rg.mean() ** 2 + yb.mean() ** 2) ** 0.5), 2),
        "contrast_lum_std": round(float(lum.std()), 2),
        "dynamic_range_p99_p1": round(float(
            np.percentile(lum, 99) - np.percentile(lum, 1)), 2),
        "sharpness_laplacian_var": round(float(lap.var()), 2),
        "edge_density_gt12": round(float((np.abs(lap) > 12).mean()), 4),
        "black_frac": round(float((img.max(axis=2) < 8).mean()), 4),
    }


def grade32(img):
    f = np.asarray(img, float) / 255.0
    h, w = f.shape[:2]
    # selective teal/blue desat (trims/globe pop vs original)
    grey = f.mean(axis=2, keepdims=True)
    teal = np.clip((f[..., 2] - f[..., 0]) * 3.0, 0, 1)[..., None]
    f = f * (1 - 0.38 * teal) + grey * (0.38 * teal)
    # gentle global desat + cool toward original warmth
    grey = f.mean(axis=2, keepdims=True)
    f = grey + (f - grey) * 0.94
    f = f * np.array([0.992, 1.0, 1.018])
    # shadow lift, soft contrast (original is hazy, not punchy)
    f = np.clip(0.030 + f * 0.985, 0, 1)  # lift+brighten toward orig mean
    f = np.clip(f + 0.05 * f * (1 - f) * (f - 0.5) * 2, 0, 1)
    # sky: blue-grey zenith gradient (top 38%)
    y = np.linspace(0, 1, h)[:, None, None]
    sky = np.clip(1 - y / 0.38, 0, 1) ** 1.5
    f = np.clip(f + sky * np.array([-0.020, -0.005, 0.026]), 0, 1)
    # warm horizon glow behind armillary
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = ((xx / w - 0.50) / 0.42) ** 2 + ((yy / h - 0.40) / 0.30) ** 2
    glow = np.exp(-d2)[..., None]
    f = 1 - (1 - f) * (1 - 0.10 * glow * np.array([1.0, 0.82, 0.55]))
    # haze soften: blend blurred copy (edges/ridges toward original)
    blur = np.asarray(Image.fromarray((f * 255).astype("uint8")).filter(
        ImageFilter.GaussianBlur(2.2)), float) / 255.0
    f = f * 0.82 + blur * 0.18
    # light vignette
    dd = (xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2
    f = f * (1 - 0.14 * np.clip(dd - 0.12, 0, None))[..., None]
    return (np.clip(f, 0, 1) * 255).astype("uint8")


def load(p):
    return np.asarray(Image.open(p).convert("RGB"))


def norm800(img):
    return np.asarray(Image.fromarray(img).resize((800, 450), Image.LANCZOS))


def sheet(tiles, out, tile_w=960):
    imgs = []
    for label, arr in tiles:
        im = Image.fromarray(arr)
        im = im.resize((tile_w, int(tile_w * im.height / im.width)), Image.LANCZOS)
        imgs.append((label, im))
    s = Image.new("RGB", (tile_w, sum(i.height + 28 for _, i in imgs)), (10, 10, 12))
    dr, y = ImageDraw.Draw(s), 0
    for label, im in imgs:
        dr.text((12, y + 8), label, fill=(255, 255, 255))
        s.paste(im, (0, y + 28))
        y += im.height + 28
    s.save(out, quality=88)
    return out


if __name__ == "__main__":
    orig = load(FORK / "Ashen Core" / "pictures" / "original.jpg")
    w31f = load(PROOF / "wave31_beauty_hero_1080p.png")
    w28 = load(PROOF / "wave28_beauty_hero_1080p.png")
    base_b = load(PROOF / "wave31_beauty_variant_B_low_centre.jpg")
    cand = grade32(base_b)
    alt = grade32(np.asarray(Image.fromarray(w31f).resize((960, 540), Image.LANCZOS)))
    Image.fromarray(cand).save(PROOF / "wave32_beauty_candidate.jpg", quality=92)
    Image.fromarray(alt).save(PROOF / "wave32_beauty_alt_fullframe.jpg", quality=92)
    names = {"original_upstream": orig, "wave28_hero": w28,
             "wave31_F_hero": w31f, "wave31_B_base": base_b,
             "wave32_candidate_B_graded": cand, "wave32_alt_F_graded": alt}
    report = {
        "status": "CANDIDATE pending Heitik eye - NOT PASS, no A14-2 flip claimed",
        "method": "light post grade32 on existing wave31 renders; no new GL "
                  "render (host RAM avail ~0.53GiB, wave31 peak 576.8MiB); "
                  "crop-recompose tested and rejected (cut tower roofs)",
        "native": {k: stats(v) for k, v in names.items()},
        "normalised_800x450": {k: stats(norm800(v)) for k, v in names.items()},
        "files": ["wave32_beauty_candidate.jpg", "wave32_beauty_alt_fullframe.jpg",
                  "wave32_beauty_vs_original_wave31.jpg", "wave32_beauty.json",
                  "wave32_beauty_grade.py"],
    }
    cs, os_ = report["native"]["wave32_candidate_B_graded"], report["native"]["original_upstream"]
    sheet([("UPSTREAM original.jpg 800x450 sat=%.4f R-B=%.1f" % (os_["saturation"], os_["mean_r_minus_b"]), orig),
           ("WAVE31 F_water hero 1920x1080 sat=0.1230 R-B=25.9", w31f),
           ("WAVE32 CANDIDATE B_low_centre+grade32 960x540 sat=%.4f R-B=%.1f "
            "(pending Heitik eye, NOT PASS)" % (cs["saturation"], cs["mean_r_minus_b"]), cand),
           ("WAVE32 ALT F full-frame+grade32 960x540 (pending Heitik eye)", alt)],
          PROOF / "wave32_beauty_vs_original_wave31.jpg")
    (PROOF / "wave32_beauty.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
