"""Wave31 A14-2 beauty proof: variants + hero + side-by-sides.

PASS-ready candidate only -- Heitik's eye is final, no flip claimed.
Run (from fork root):
  xvfb-run -a env PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:Ashen Core/src" \
    PYTHONDONTWRITEBYTECODE=1 python3 contrib/ashen_easy/wave31_beauty_proof.py variants
  ... wave31_beauty_proof.py hero [variant]
Outputs only proof/wave31_beauty* (own files).
"""
import json
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORK = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(FORK / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE))
PROOF = HERE / "proof"


def stats(img):
    import numpy as np
    f = img.astype(float)
    lum = f.mean(axis=2)
    hist, _ = np.histogram(lum, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1]
           + lum[1:-1, :-2] + lum[1:-1, 2:])
    rg, yb = f[..., 0] - f[..., 1], 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    colourfulness = float((rg.std() ** 2 + yb.std() ** 2) ** 0.5
                          + 0.3 * (rg.mean() ** 2 + yb.mean() ** 2) ** 0.5)
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
        "mean_r_minus_b": round(float(f[..., 0].mean() - f[..., 2].mean()), 1),
        "black_frac": round(float((img.max(axis=2) < 8).mean()), 4),
        "saturation": round(float(
            (img.max(axis=2) - img.min(axis=2)).mean() / 255), 4),
        "colourfulness_hs": round(colourfulness, 2),
        "luminance_entropy_bits": round(float(
            -(hist * np.log2(hist)).sum()), 4),
        "sharpness_laplacian_var": round(float(lap.var()), 2),
        "dynamic_range_p99_p1": round(float(
            np.percentile(lum, 99) - np.percentile(lum, 1)), 2),
        "edge_density_gt12": round(float((np.abs(lap) > 12).mean()), 4),
    }


def render_variant(name, w, h):
    from ashen_core import Renderer
    from ashen_easy.wave31_beauty import build_variant31, grade31
    scene, cam, info = build_variant31(name)
    t0 = time.time()
    with Renderer(w, h, 2048, samples=4) as r:
        device = {k: str(v) for k, v in r.device.items()}
        raw = r.render(scene, cam)
    return grade31(raw), raw, info, device, round(time.time() - t0, 2)


def sheet(tiles, out, tile_w=1280):
    from PIL import Image, ImageDraw
    imgs = []
    for label, arr in tiles:
        im = Image.fromarray(arr)
        im = im.resize((tile_w, int(tile_w * im.height / im.width)),
                       Image.LANCZOS)
        imgs.append((label, im))
    H = sum(im.height + 28 for _, im in imgs)
    s = Image.new("RGB", (tile_w, H), (10, 10, 12))
    dr, y = ImageDraw.Draw(s), 0
    for label, im in imgs:
        dr.text((12, y + 8), label, fill=(255, 255, 255))
        s.paste(im, (0, y + 28))
        y += im.height + 28
    s.save(out, quality=92)
    return out


def variants_leg():
    from PIL import Image
    from ashen_easy.wave31_beauty import VARIANTS31
    tiles, meta = [], {}
    for name in VARIANTS31:
        hero, raw, info, _dev, secs = render_variant(name, 960, 540)
        Image.fromarray(hero).save(
            PROOF / f"wave31_beauty_variant_{name}.jpg", quality=92)
        meta[name] = {"stats": stats(hero), "raw_saturation":
                      stats(raw)["saturation"], "render_s": secs,
                      "camera": info["camera"]}
        tiles.append((f"WAVE31 {name} 960x540 sat="
                      f"{meta[name]['stats']['saturation']} "
                      f"R-B={meta[name]['stats']['mean_r_minus_b']}", hero))
        print(name, meta[name]["stats"], secs)
    sheet(tiles, PROOF / "wave31_beauty_variants.jpg", tile_w=960)
    (PROOF / "wave31_beauty_variants.json").write_text(
        json.dumps(meta, indent=2))
    print("wrote variants sheet + json")


def hero_leg(variant=None):
    import numpy as np
    from PIL import Image
    from ashen_easy.wave31_beauty import HERO31
    variant = variant or HERO31
    hero, raw, info, device, secs = render_variant(variant, 1920, 1080)
    Image.fromarray(hero).save(PROOF / "wave31_beauty_hero_1080p.png")
    Image.fromarray(hero).save(PROOF / "wave31_beauty_hero_1080p.jpg",
                               quality=92)
    Image.fromarray(raw).save(PROOF / "wave31_beauty_raw_1080p.jpg",
                              quality=92)
    orig = np.asarray(Image.open(
        FORK / "Ashen Core" / "pictures" / "original.jpg"
    ).convert("RGB"))
    w28 = np.asarray(Image.open(
        PROOF / "wave28_beauty_hero_1080p.png").convert("RGB"))
    hs, os_, w28s = stats(hero), stats(orig), stats(w28)
    sheet([("UPSTREAM original.jpg 800x450 (eye reference) "
            f"sat={os_['saturation']} R-B={os_['mean_r_minus_b']}", orig),
           (f"WAVE28 E_balanced sat={w28s['saturation']} "
            f"R-B={w28s['mean_r_minus_b']}", w28),
           (f"WAVE31 {variant} 1920x1080 sat={hs['saturation']} "
            f"R-B={hs['mean_r_minus_b']} "
            "(PASS-ready candidate, Heitik judges)", hero)],
          PROOF / "wave31_beauty_vs_original_wave28.jpg")
    checks = {
        "hero_1920x1080": hero.shape == (1080, 1920, 3),
        "not_black": hs["black_frac"] < 0.01,
        "sat_closer_to_original_than_wave28":
            abs(hs["saturation"] - os_["saturation"])
            < abs(w28s["saturation"] - os_["saturation"]),
        "sat_still_above_original": hs["saturation"] > os_["saturation"],
        "warmth_closer_to_original_than_wave28":
            abs(hs["mean_r_minus_b"] - os_["mean_r_minus_b"])
            < abs(w28s["mean_r_minus_b"] - os_["mean_r_minus_b"]),
        "colourfulness_between_original_and_wave28":
            os_["colourfulness_hs"] < hs["colourfulness_hs"]
            < w28s["colourfulness_hs"],
    }
    report = {
        "candidate": ["A14-2 PASS-READY CANDIDATE ONLY - Heitik eye "
                      "final, no eye-pass / flip claimed"],
        "hero_variant": variant,
        "hero": hs, "raw_saturation": stats(raw)["saturation"],
        "wave28": w28s, "original": os_,
        "hero_s": secs, "device": device,
        "scene": {k: info[k] for k in
                  ("objects", "dropped_clutter", "dropped_trees",
                   "ridge_layers", "palette", "camera", "counts")},
        "checks": checks, "all_checks_pass": all(checks.values()),
        "files": ["wave31_beauty_hero_1080p.png",
                  "wave31_beauty_hero_1080p.jpg",
                  "wave31_beauty_raw_1080p.jpg",
                  "wave31_beauty_vs_original_wave28.jpg",
                  "wave31_beauty_variants.jpg"],
        "limits": ["beauty by Heitik eye; metrics supporting only",
                   "stylised low-poly ridges, planar reflection, "
                   "no GI; bloom/grade is post"],
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    (PROOF / "wave31_beauty.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    leg = sys.argv[1] if len(sys.argv) > 1 else "variants"
    if leg == "hero":
        hero_leg(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        variants_leg()
