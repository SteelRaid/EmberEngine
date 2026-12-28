"""Wave33 A14 BEAUTY grade33 CANDIDATE (pending Heitik eye, never PASS).

Wave32 verdict input: grade32 sat 0.1190 vs orig 0.1149, R-B 19.4 vs
19.0 -- metrics close, Heitik eye NOT PASS. Diagnosis vs original.jpg:
wave32 was a post-grade of a wide palace shot (blue arch band in the
foreground, sprawling wings, flat grey sky, edge density 0.25 vs
orig 0.14, contrast 30.5 vs 27.4). Grade alone could not fix that.

Wave33 (new renders, scene tweaks in-memory only, no modelling/GUI/2D):
- Camera closer/lower (P: eye -2,-16.5,3 target armillary) so the
  armillary + stairs dominate, towers frame, wings recede.
- Foreground deep-teal arch objects (y<-2.5) dropped: blue band gone.
- Trim recoloured slate-teal (#55767c/#4c666c), paler water, deeper
  blue-grey zenith -> warm horizon, fog 0.003, ambient 0.38,
  sun 2.7 (1,.88,.72).
- grade33: selective teal desat, tiny gold pop, global desat 0.68,
  highlight expansion, soft S-curve, cool balance, sky gradient,
  warm centre glow, haze soften, light vignette.
Alt tile = wider camera (water/mountain edges) same scene+grade.
Run: xvfb-run -a env PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 python3 contrib/ashen_easy/proof/wave33_beauty_grade33.py
Outputs only proof/wave33_beauty* .
"""
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROOF = Path(__file__).resolve().parent
FORK = PROOF.parents[2]
sys.path.insert(0, str(FORK / "contrib"))
sys.path.insert(0, str(FORK / "Ashen Core" / "src"))

RECOL = {"#38626b": "#55767c", "#2c4f57": "#4c666c", "#5d858c": "#6d9296"}
CAMS = {  # name: (eye, target, fov)
    "candidate": ((-2.0, -16.5, 3.0), (0.2, 3.2, 5.8), 40),
    "alt_wide": ((-3.0, -19.5, 4.2), (0.2, 3.4, 5.4), 40),
}


def build33(eye, target, fov):
    from ashen_core.scene import Camera
    from ashen_easy.wave31_beauty import build_variant31
    scene, _cam, info = build_variant31("B_low_centre")
    kept, dropped_arch = [], 0
    for o in scene.objects:
        c, y = o.material.color, o.position[1]
        if c == "#2c4f57" and y < -2.5:      # foreground blue arch band
            dropped_arch += 1
            continue
        if c in RECOL:
            o.material = replace(o.material, color=RECOL[c])
        kept.append(o)
    scene.objects = kept
    d = np.array([-0.58, -0.34, 0.52])
    d = d / np.linalg.norm(d)
    scene.sun = replace(scene.sun, direction=tuple(d), power=2.7,
                        color=(1.0, 0.88, 0.72))
    scene.ambient, scene.fog = 0.38, 0.0030
    scene.zenith, scene.horizon = (0.15, 0.30, 0.47), (0.89, 0.77, 0.61)
    return scene, Camera.look_at(eye, target, fov=fov), dropped_arch


def grade33(img):
    f = np.asarray(img, float) / 255.0
    h, w = f.shape[:2]
    grey = f.mean(2, keepdims=True)                       # teal/blue desat
    tm = np.clip((f[..., 2] - f[..., 0]) * 3.2, 0, 1)[..., None]
    f = f * (1 - 0.50 * tm) + grey * (0.50 * tm)
    gold = np.clip(((f[..., 0] - f[..., 2]) - 0.10) * 3.0, 0, 1)[..., None]
    grey = f.mean(2, keepdims=True)
    f = np.clip(f + (f - grey) * 0.10 * gold, 0, 1)       # tiny gold pop
    grey = f.mean(2, keepdims=True)
    f = grey + (f - grey) * 0.68                          # global desat
    f = np.clip(0.022 + f * 1.005, 0, 1)                  # lift toward orig
    f = np.clip(f + 0.12 * f * (1 - f) * (f - 0.5) * 2, 0, 1)   # soft S
    f = np.clip(f + 0.35 * np.clip(f - 0.55, 0, None) ** 1.5, 0, 1)  # hi
    f = f * np.array([0.978, 1.0, 1.042])                 # cool balance
    y = np.linspace(0, 1, h)[:, None, None]               # sky gradient
    sky = np.clip(1 - y / 0.40, 0, 1) ** 1.6
    f = np.clip(f + sky * np.array([-0.028, -0.008, 0.030]), 0, 1)
    yy, xx = np.mgrid[0:h, 0:w]                           # warm glow
    d2 = ((xx / w - 0.50) / 0.45) ** 2 + ((yy / h - 0.38) / 0.30) ** 2
    glow = np.exp(-d2)[..., None]
    f = 1 - (1 - f) * (1 - 0.11 * glow * np.array([1.0, 0.82, 0.55]))
    blur = np.asarray(Image.fromarray(                    # haze soften
        (np.clip(f, 0, 1) * 255).astype("uint8")).filter(
        ImageFilter.GaussianBlur(2.6 * w / 960)), float) / 255.0
    f = f * 0.80 + blur * 0.20
    dd = (xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2         # vignette
    f = f * (1 - 0.13 * np.clip(dd - 0.12, 0, None))[..., None]
    return (np.clip(f, 0, 1) * 255).astype("uint8")


def stats(img):
    f = img.astype(float)
    lum = f.mean(2)
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1]
           + lum[1:-1, :-2] + lum[1:-1, 2:])
    rg, yb = f[..., 0] - f[..., 1], 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "mean_rgb": [round(float(v), 1) for v in img.mean((0, 1))],
        "mean_r_minus_b": round(float(f[..., 0].mean() - f[..., 2].mean()), 1),
        "saturation": round(float((img.max(2) - img.min(2)).mean() / 255), 4),
        "colourfulness_hs": round(float(
            (rg.std() ** 2 + yb.std() ** 2) ** 0.5
            + 0.3 * (rg.mean() ** 2 + yb.mean() ** 2) ** 0.5), 2),
        "contrast_lum_std": round(float(lum.std()), 2),
        "dynamic_range_p99_p1": round(float(
            np.percentile(lum, 99) - np.percentile(lum, 1)), 2),
        "edge_density_gt12": round(float((np.abs(lap) > 12).mean()), 4),
        "clip_highlight_frac_ge254": round(float((img.max(2) >= 254).mean()), 4),
        "clip_shadow_frac_lt8": round(float((img.max(2) < 8).mean()), 4),
    }


def norm800(img):
    return np.asarray(Image.fromarray(img).resize((800, 450), Image.LANCZOS))


def sheet(tiles, out, tile_w=1280):
    imgs = []
    for label, arr in tiles:
        im = Image.fromarray(arr)
        im = im.resize((tile_w, int(tile_w * im.height / im.width)),
                       Image.LANCZOS)
        imgs.append((label, im))
    s = Image.new("RGB", (tile_w, sum(i.height + 28 for _, i in imgs)),
                  (10, 10, 12))
    dr, y = ImageDraw.Draw(s), 0
    for label, im in imgs:
        dr.text((12, y + 8), label, fill=(255, 255, 255))
        s.paste(im, (0, y + 28))
        y += im.height + 28
    s.save(out, quality=90)


if __name__ == "__main__":
    from ashen_core import Renderer
    orig = np.asarray(Image.open(
        FORK / "Ashen Core" / "pictures" / "original.jpg").convert("RGB"))
    w32 = np.asarray(Image.open(
        PROOF / "wave32_beauty_candidate.jpg").convert("RGB"))
    imgs, meta = {}, {}
    for name, (eye, tgt, fov) in CAMS.items():
        scene, cam, dropped = build33(eye, tgt, fov)
        t0 = time.time()
        with Renderer(1920, 1080, 2048, samples=4) as r:
            device = {k: str(v) for k, v in r.device.items()}
            raw = r.render(scene, cam)
        imgs[name] = grade33(raw)
        meta[name] = {"camera": {"eye": eye, "target": tgt, "fov": fov},
                      "dropped_foreground_arch_objects": dropped,
                      "objects": len(scene.objects),
                      "render_s": round(time.time() - t0, 2),
                      "raw_saturation": stats(raw)["saturation"]}
        print(name, stats(imgs[name]), meta[name])
    Image.fromarray(imgs["candidate"]).save(
        PROOF / "wave33_beauty_candidate.jpg", quality=92)
    Image.fromarray(imgs["alt_wide"]).save(
        PROOF / "wave33_beauty_alt_wide.jpg", quality=92)
    named = {"original_upstream": orig, "wave32_candidate": w32,
             "wave33_candidate": imgs["candidate"],
             "wave33_alt_wide": imgs["alt_wide"]}
    report = {
        "status": "CANDIDATE grade33 pending Heitik eye - NOT PASS, "
                  "no A14-2 flip claimed",
        "method": "new 1920x1080 renders (closer camera, foreground arch "
                  "band dropped, slate-teal trim, deeper zenith, fog) + "
                  "grade33; alt = wider camera same scene/grade",
        "cameras": meta, "device": device,
        "native": {k: stats(v) for k, v in named.items()},
        "normalised_800x450": {k: stats(norm800(v))
                               for k, v in named.items()},
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "files": ["wave33_beauty_candidate.jpg", "wave33_beauty_alt_wide.jpg",
                  "wave33_beauty_vs_original_wave32.jpg",
                  "wave33_beauty.json", "wave33_beauty_grade33.py"],
        "limits": ["beauty by Heitik eye; metrics supporting only",
                   "scene geometry still differs from upstream (courtyard "
                   "palace vs platform-in-water); no water/mountains in "
                   "candidate frame, alt_wide shows edges only",
                   "dynamic range still below original (haze vs orig "
                   "highlight spread)"],
    }
    cs = report["normalised_800x450"]["wave33_candidate"]
    os_ = report["normalised_800x450"]["original_upstream"]
    sheet([("UPSTREAM original.jpg sat=%.4f R-B=%.1f contrast=%.1f"
            % (os_["saturation"], os_["mean_r_minus_b"],
               os_["contrast_lum_std"]), orig),
           ("WAVE32 candidate (Heitik eye NOT PASS) sat=0.1190 R-B=19.4", w32),
           ("WAVE33 CANDIDATE grade33 1920x1080 sat=%.4f R-B=%.1f "
            "contrast=%.1f (pending Heitik eye, NOT PASS)"
            % (cs["saturation"], cs["mean_r_minus_b"],
               cs["contrast_lum_std"]), imgs["candidate"]),
           ("WAVE33 ALT wide (pending Heitik eye)", imgs["alt_wide"])],
          PROOF / "wave33_beauty_vs_original_wave32.jpg")
    (PROOF / "wave33_beauty.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
