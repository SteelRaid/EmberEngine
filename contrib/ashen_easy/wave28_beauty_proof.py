"""Wave28 A14-2 beauty proof: variants + hero + side-by-sides.

NO eye-pass / flip claimed -- Heitik judges. File stats only.

Run (from fork root):
  xvfb-run -a env PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:Ashen Core/src" \
    PYTHONDONTWRITEBYTECODE=1 python3 contrib/ashen_easy/wave28_beauty_proof.py variants
  ... wave28_beauty_proof.py hero
Outputs only proof/wave28_beauty* (own files).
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
    from ashen_easy.wave28_beauty import build_variant, grade28
    scene, cam, info = build_variant(name)
    t0 = time.time()
    with Renderer(w, h, 2048, samples=4) as r:
        device = {k: str(v) for k, v in r.device.items()}
        raw = r.render(scene, cam)
    return grade28(raw), raw, info, device, round(time.time() - t0, 2)


def sheet(tiles, out, tile_w=1280):
    """tiles: [(label, np_img)] stacked vertically, labelled."""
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
    from ashen_easy.wave28_beauty import VARIANTS
    tiles, meta = [], {}
    for name in VARIANTS:
        hero, raw, info, _dev, secs = render_variant(name, 960, 540)
        Image.fromarray(hero).save(
            PROOF / f"wave28_beauty_variant_{name}.jpg", quality=92)
        meta[name] = {"stats": stats(hero), "raw_saturation":
                      stats(raw)["saturation"], "render_s": secs,
                      "camera": info["camera"]}
        tiles.append((f"WAVE28 {name} 960x540 sat="
                      f"{meta[name]['stats']['saturation']}", hero))
        print(name, meta[name]["stats"], secs)
    sheet(tiles, PROOF / "wave28_beauty_variants.jpg", tile_w=960)
    (PROOF / "wave28_beauty_variants.json").write_text(
        json.dumps(meta, indent=2))
    print("wrote variants sheet + json")


def hero_leg():
    import numpy as np
    from PIL import Image
    from ashen_easy.wave28_beauty import HERO_VARIANT
    hero, raw, info, device, secs = render_variant(
        HERO_VARIANT, 1920, 1080)
    Image.fromarray(hero).save(PROOF / "wave28_beauty_hero_1080p.png")
    Image.fromarray(hero).save(PROOF / "wave28_beauty_hero_1080p.jpg",
                               quality=92)
    Image.fromarray(raw).save(PROOF / "wave28_beauty_raw_1080p.jpg",
                              quality=92)
    orig = np.asarray(Image.open(
        FORK / "Ashen Core" / "pictures" / "original.jpg"
    ).convert("RGB"))
    w27 = np.asarray(Image.open(
        PROOF / "wave27_final_gaps_beauty_1080p.png").convert("RGB"))
    hs, os_, w27s = stats(hero), stats(orig), stats(w27)
    sheet([("UPSTREAM original.jpg 800x450 (eye reference)", orig),
           (f"WAVE27 muted 1920x1080 sat={w27s['saturation']}", w27),
           (f"WAVE28 {HERO_VARIANT} rich 1920x1080 "
            f"sat={hs['saturation']} (Heitik judges, no flip claimed)",
            hero)],
          PROOF / "wave28_beauty_vs_original_wave27.jpg")
    sheet([(f"WAVE27 muted sat={w27s['saturation']}", w27),
           (f"WAVE28 {HERO_VARIANT} rich sat={hs['saturation']}", hero)],
          PROOF / "wave28_beauty_vs_wave27.jpg")
    checks = {
        "hero_1920x1080": hero.shape == (1080, 1920, 3),
        "not_black": hs["black_frac"] < 0.01,
        "richer_than_wave27_sat_0.1388": hs["saturation"] > 0.1388,
        "below_wave26_garish_sat_0.2684": hs["saturation"] < 0.2684,
        "colourfulness_gt_wave27":
            hs["colourfulness_hs"] > w27s["colourfulness_hs"],
    }
    report = {
        "candidate": ["A14-2 EYE ONLY - no flip / no eye-pass claimed; "
                      "Heitik judges"],
        "hero_variant": HERO_VARIANT,
        "hero": hs, "raw_saturation": stats(raw)["saturation"],
        "wave27": w27s, "original": os_,
        "wave26_saturation": 0.2684, "hero_s": secs, "device": device,
        "scene": {k: info[k] for k in
                  ("objects", "dropped_clutter", "ridge_layers",
                   "palette", "camera", "counts")},
        "checks": checks, "all_checks_pass": all(checks.values()),
        "files": ["wave28_beauty_hero_1080p.png",
                  "wave28_beauty_hero_1080p.jpg",
                  "wave28_beauty_raw_1080p.jpg",
                  "wave28_beauty_vs_original_wave27.jpg",
                  "wave28_beauty_vs_wave27.jpg",
                  "wave28_beauty_variants.jpg"],
        "limits": ["beauty by Heitik eye; metrics supporting only",
                   "stylised low-poly foliage/ridges, planar "
                   "reflection, no GI; bloom/grade is post"],
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    (PROOF / "wave28_beauty.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    leg = sys.argv[1] if len(sys.argv) > 1 else "variants"
    {"variants": variants_leg, "hero": hero_leg}[leg]()
