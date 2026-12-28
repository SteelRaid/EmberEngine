"""Wave37 A14-2 beauty scene/material re-render candidate. NOT PASS.

Wave36 was grade-only over wave33 renders (selective masks painted the
deep-teal globe / gold roofs / teal trim on in post). Wave37 is the
remaining lever named there: change the SCENE MATERIALS and re-render,
so the colour is in the render itself, then only a mild GLOBAL grade
(no selective masks) to sit near upstream saturation/DR.

Material changes (in-memory on wave31 scene, no core edits):
- globe sphere (centre, ~2.16 cube bounds): deep teal #0d6673,
  roughness 0.28, metallic 0.10 (was muted #38626b) + teal ring #12808c
- trim bands / colonnade / tower bands (#38626b): saturated teal
  #1a6a72 (wave33 had recoloured these slate blue-grey -- the blue
  trim Heitik's eye kept rejecting); windows (#2c4f57): #1c5f68
- tower pyramid roofs (#8f7648 aged gold): bright gold #b9822c,
  metallic 0.85, roughness 0.32; gold rings/dentils (#b28e4e): #b98f3e
- water (#5d858c): teal #4d7f83; warm horizon sky
  zenith (0.22,0.40,0.54) -> horizon (0.95,0.81,0.62), sun warm
  (1.0,0.92,0.82) power 2.5, ambient 0.40, fog 0.0032
- foreground arch band dropped, same cameras as wave36 sources
  (candidate = wave33 alt_wide, close = wave33 candidate) so the
  sheet compares like-for-like framing vs wave36.

Run: xvfb-run -a env PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 python3 contrib/ashen_easy/proof/wave37_a14_scene37.py
Preview: WAVE37_PREVIEW=1 ... (960x540, writes /tmp only)
Outputs only proof/wave37_a14* . Candidate only, no push, no flip:
beauty is Heitik's eye, metrics never flip A14-2.
"""
import json, os, resource, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROOF = Path(__file__).resolve().parent
FORK = PROOF.parents[2]
sys.path.insert(0, str(FORK / "contrib"))
sys.path.insert(0, str(FORK / "Ashen Core" / "src"))

CAMS = {  # same framing as wave36 candidate / close sources
    "candidate": ((-3.0, -19.5, 4.2), (0.2, 3.4, 5.4), 40),
    "close_variant": ((-2.0, -16.5, 3.0), (0.2, 3.2, 5.8), 40),
}
MAT = {  # role -> (colour, roughness, metallic)
    "globe": ("#0d6673", 0.28, 0.10),
    "teal_ring": ("#12808c", 0.32, 0.35),
    "trim": ("#1a6a72", 0.42, 0.20),
    "windows": ("#1c5f68", 0.35, 0.15),
    "roofs_gold": ("#b9822c", 0.42, 0.45),
    "gold": ("#b98f3e", 0.40, 0.72),
    "bronze": ("#7d5c33", 0.42, 0.70),
    "water": ("#4d7f83", 0.08, 0.05),
}


def bounds(o):
    v = np.asarray(o.mesh.positions, float)
    w = v @ o.transform.T + o.position
    return w.min(0), w.max(0)


def build37(eye, target, fov):
    from ashen_core.scene import Camera
    from ashen_easy.wave31_beauty import build_variant31
    scene, _cam, _info = build_variant31("B_low_centre")
    kept, dropped, roles = [], 0, {}
    for o in scene.objects:
        c, pos = o.material.color, o.position
        mn, mx = bounds(o)
        size = mx - mn
        if c == "#2c4f57" and pos[1] < -2.5:      # foreground arch band
            dropped += 1
            continue
        role = None
        if abs(pos[0]) < 0.01 and abs(pos[1] - 3.6) < 0.01 and abs(pos[2] - 6.55) < 0.01:
            if c == "#38626b" and abs(size[0] - size[2]) < 0.05 and size[0] < 2.4:
                role = "globe"                    # centre sphere 2.16^3
            elif c == "#38626b":
                role = "teal_ring"                # tilted teal ring
        elif c == "#8f7648":
            role = "roofs_gold"                   # 4 tower pyramids
        elif c == "#38626b":
            role = "trim"
        elif c == "#2c4f57":
            role = "windows"
        elif c == "#b28e4e":
            role = "gold"
        elif c == "#6e5638":
            role = "bronze"
        elif c == "#5d858c":
            role = "water"
        if role:
            col, rough, metal = MAT[role]
            o.material = replace(o.material, color=col, roughness=rough,
                                 metallic=metal)
            roles[role] = roles.get(role, 0) + 1
        kept.append(o)
    scene.objects = kept
    d = np.array([-0.58, -0.34, 0.52]); d = d / np.linalg.norm(d)
    scene.sun = replace(scene.sun, direction=tuple(d), power=2.5,
                        color=(1.0, 0.92, 0.82))
    scene.ambient, scene.fog = 0.40, 0.0032
    scene.zenith, scene.horizon = (0.22, 0.40, 0.54), (0.95, 0.81, 0.62)
    return scene, Camera.look_at(eye, target, fov=fov), dropped, roles


def grade37(img):
    """Mild GLOBAL grade only -- no selective masks. Colour is scene."""
    f = np.asarray(img, float) / 255.0
    h, w = f.shape[:2]
    grey = f.mean(2, keepdims=True)
    f = np.clip(grey + (f - grey) * 0.74, 0, 1)          # desat to upstream
    f = np.clip(f * np.array([0.985, 1.0, 1.025]), 0, 1)  # cool balance
    f = np.clip((f - 0.020) / 0.962, 0, 1)               # black point
    shadow = np.clip((0.38 - f) / 0.38, 0, 1) ** 2       # tail tone (DR)
    high = np.clip((f - 0.62) / 0.38, 0, 1) ** 2
    f = np.clip(f - 0.03 * shadow * f + 0.04 * high * (1 - f), 0, 1)
    yy, xx = np.mgrid[0:h, 0:w]
    glow = np.exp(-(((xx / w - 0.5) / 0.45) ** 2 + ((yy / h - 0.40) / 0.32) ** 2))[..., None]
    f = 1 - (1 - f) * (1 - 0.035 * glow * np.array([1.0, 0.82, 0.55]))
    blur = np.asarray(Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8"))
                      .filter(ImageFilter.GaussianBlur(1.4)), float) / 255
    f = np.clip(f * 0.88 + blur * 0.12, 0, 1)            # soft haze
    dd = (xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2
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
    from ashen_core import Renderer
    preview = bool(os.environ.get("WAVE37_PREVIEW"))
    W, H = (960, 540) if preview else (1920, 1080)
    orig = load(FORK / "Ashen Core/pictures/original.jpg")
    w36 = load(PROOF / "wave36_a14_candidate.jpg")
    imgs, raws, meta = {}, {}, {}
    for name, (eye, tgt, fov) in CAMS.items():
        scene, cam, dropped, roles = build37(eye, tgt, fov)
        t0 = time.time()
        with Renderer(W, H, 2048, samples=4) as r:
            device = {k: str(v) for k, v in r.device.items()}
            raw = r.render(scene, cam)
        raws[name], imgs[name] = raw, grade37(raw)
        meta[name] = {"camera": {"eye": eye, "target": tgt, "fov": fov},
                      "dropped_foreground_arch_objects": dropped,
                      "objects": len(scene.objects), "material_roles": roles,
                      "render_s": round(time.time() - t0, 2),
                      "raw_stats_norm": stats(raw)}
        print(name, "raw", stats(raw), "\ngraded", stats(imgs[name]), meta[name])
        if preview:
            Image.fromarray(imgs[name]).save(f"/tmp/wave37_preview_{name}.jpg", quality=90)
            Image.fromarray(raw).save(f"/tmp/wave37_preview_{name}_raw.jpg", quality=90)
    if preview:
        print("preview only -> /tmp/wave37_preview_*.jpg")
        return
    Image.fromarray(imgs["candidate"]).save(PROOF / "wave37_a14_candidate.jpg", quality=88, optimize=True)
    Image.fromarray(raws["candidate"]).save(PROOF / "wave37_a14_candidate_raw.jpg", quality=88, optimize=True)
    Image.fromarray(imgs["close_variant"]).save(PROOF / "wave37_a14_close_variant.jpg", quality=88, optimize=True)
    named = {"original_upstream": orig, "wave36_candidate_grade36": w36,
             "wave37_candidate_raw_rerender": raws["candidate"],
             "wave37_candidate_scene37": imgs["candidate"],
             "wave37_close_variant_scene37": imgs["close_variant"]}
    rep = {"status": "CANDIDATE scene37 re-render pending Heitik eye - NOT PASS, no A14-2 flip claimed",
           "counts_unchanged": "confirmed 1036/1038 breadth, 117/120 advanced (per parent); A14-2 not flipped",
           "method": "scene/material re-render (deep teal globe, teal trim/windows, gold roofs/rings, teal water, warm horizon sky) at wave36 cameras + mild global grade only, no selective masks; no shared core edits",
           "materials": MAT, "cameras": meta, "device": device,
           "sky": {"zenith": [0.22, 0.40, 0.54], "horizon": [0.95, 0.81, 0.62],
                   "sun": "power 2.5 colour (1.0,0.92,0.82)", "ambient": 0.40, "fog": 0.0032},
           "normalised_800x450": {k: stats(v) for k, v in named.items()},
           "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "files": ["wave37_a14_candidate.jpg", "wave37_a14_candidate_raw.jpg",
                     "wave37_a14_close_variant.jpg", "wave37_a14_vs_original_wave36.jpg",
                     "wave37_a14.json", "wave37_a14_scene37.py"],
           "limits": ["beauty by Heitik eye only; metrics supporting, never flip",
                      "geometry still courtyard palace vs upstream compact platform-in-water; mountains/water-reflection scale absent",
                      "colour now from scene materials (raw tile proves it), grade is global only"]}
    n = rep["normalised_800x450"]

    def lab(t, k):
        s = n[k]
        return (f"{t} sat={s['saturation']:.4f} R-B={s['mean_r_minus_b']:.1f} "
                f"contrast={s['contrast_lum_std']:.1f} DR={s['dynamic_range_p99_p1']:.0f}")
    tiles = [(lab("UPSTREAM original.jpg", "original_upstream"), orig),
             (lab("WAVE36 candidate grade36 masks (NOT PASS)", "wave36_candidate_grade36"), w36),
             (lab("WAVE37 RAW re-render, no grade (pending Heitik eye)", "wave37_candidate_raw_rerender"), raws["candidate"]),
             (lab("WAVE37 CANDIDATE scene37 materials + global grade (pending Heitik eye, NOT PASS)", "wave37_candidate_scene37"), imgs["candidate"]),
             (lab("WAVE37 close variant scene37 (pending Heitik eye)", "wave37_close_variant_scene37"), imgs["close_variant"])]
    tile_w, imgs2 = 1100, []
    for label, arr in tiles:
        im = Image.fromarray(arr)
        imgs2.append((label, im.resize((tile_w, int(tile_w * im.height / im.width)), Image.LANCZOS)))
    sheet = Image.new("RGB", (tile_w, sum(i.height + 30 for _, i in imgs2)), (10, 10, 12))
    dr, y = ImageDraw.Draw(sheet), 0
    for label, im in imgs2:
        dr.text((12, y + 9), label, fill=(255, 255, 255))
        sheet.paste(im, (0, y + 30)); y += im.height + 30
    sheet.save(PROOF / "wave37_a14_vs_original_wave36.jpg", quality=86, optimize=True)
    (PROOF / "wave37_a14.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
