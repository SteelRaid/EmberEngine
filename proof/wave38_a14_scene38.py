"""Wave38 A14-2 beauty iteration. NOT PASS, awaiting Heitik eye.

Wave37 diagnosis (sheet-inspected vs upstream): roofs lemon-yellow and
huge in frame, trim/windows/globe bright cyan (upstream: deep green-teal),
stone warm cream, contrast 31.3 vs upstream 27.4, R-B 22.7 vs 19.0,
palace edge-to-edge so water/mountains/horizon barely visible.
Wave38 (materials/lighting/composition only, no scene cheat, no masks,
no geometry added/removed beyond wave37 foreground-arch drop):
- roofs muted brown-gold, trim/windows/globe darker greener teal,
  gold dentils muted, stone cooled/desaturated, water paler teal
- softer light: sun 2.35, ambient 0.46, fog 0.0042 (upstream haze)
- composition: camera pulled back + lower, fov 36, building smaller
  in frame with sky/water/mountain margins, stairs diagonal lead-in
- mild GLOBAL grade only (desat 0.93, cool balance, gentle tail)
Run: xvfb-run -a env PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 python3 contrib/ashen_easy/proof/wave38_a14_scene38.py
Preview: WAVE38_PREVIEW=1 ... (960x540, /tmp only)
Outputs only proof/wave38_a14*. No push, no A14-2 flip (Heitik eye only).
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

CAMS = {  # wave38: pulled back + lower vs wave37, margins for sky/water
    "candidate": ((-4.6, -23.5, 3.1), (0.2, 3.2, 5.1), 36),
    "close_variant": ((-3.2, -19.0, 3.0), (0.2, 3.3, 5.6), 36),
}
MAT = {  # role -> (colour, roughness, metallic); wave38 muted vs wave37
    "globe": ("#0c5552", 0.32, 0.08),
    "teal_ring": ("#14625e", 0.36, 0.30),
    "trim": ("#15534f", 0.50, 0.10),
    "windows": ("#18514e", 0.40, 0.10),
    "roofs_gold": ("#9d7836", 0.50, 0.30),
    "gold": ("#a07c42", 0.45, 0.55),
    "bronze": ("#705231", 0.45, 0.65),
    "water": ("#4f7f85", 0.06, 0.05),
}
STONE = {"#ddd0b2": "#d6cbb2", "#e9e0ca": "#e2d9c6",
         "#ab9878": "#a2937c", "#d8c9a8": "#d0c2a6"}  # cooled cream stone


def bounds(o):
    v = np.asarray(o.mesh.positions, float)
    w = v @ o.transform.T + o.position
    return w.min(0), w.max(0)


def build38(eye, target, fov):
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
        elif c in STONE:
            o.material = replace(o.material, color=STONE[c])
            roles["stone_cooled"] = roles.get("stone_cooled", 0) + 1
        if role:
            col, rough, metal = MAT[role]
            o.material = replace(o.material, color=col, roughness=rough,
                                 metallic=metal)
            roles[role] = roles.get(role, 0) + 1
        kept.append(o)
    scene.objects = kept
    d = np.array([-0.58, -0.34, 0.52]); d = d / np.linalg.norm(d)
    scene.sun = replace(scene.sun, direction=tuple(d), power=2.35,
                        color=(1.0, 0.93, 0.85))
    scene.ambient, scene.fog = 0.46, 0.0042
    scene.zenith, scene.horizon = (0.16, 0.33, 0.52), (0.94, 0.83, 0.67)
    return scene, Camera.look_at(eye, target, fov=fov), dropped, roles


def grade38(img):
    """Mild GLOBAL grade only -- no selective masks. Colour is scene."""
    f = np.asarray(img, float) / 255.0
    h, w = f.shape[:2]
    grey = f.mean(2, keepdims=True)
    f = np.clip(grey + (f - grey) * 0.93, 0, 1)          # desat to upstream
    f = np.clip(f * np.array([0.955, 0.985, 1.02]), 0, 1)  # exposure+cool
    f = np.clip((f - 0.018) / 0.964, 0, 1)               # black point
    shadow = np.clip((0.38 - f) / 0.38, 0, 1) ** 2       # tail tone (DR)
    high = np.clip((f - 0.62) / 0.38, 0, 1) ** 2
    f = np.clip(f - 0.034 * shadow * f + 0.045 * high * (1 - f), 0, 1)
    yy, xx = np.mgrid[0:h, 0:w]
    glow = np.exp(-(((xx / w - 0.5) / 0.45) ** 2 + ((yy / h - 0.40) / 0.32) ** 2))[..., None]
    f = 1 - (1 - f) * (1 - 0.035 * glow * np.array([1.0, 0.82, 0.55]))
    blur = np.asarray(Image.fromarray((np.clip(f, 0, 1) * 255).astype("uint8"))
                      .filter(ImageFilter.GaussianBlur(1.4)), float) / 255
    f = np.clip(f * 0.88 + blur * 0.12, 0, 1)            # soft haze
    dd = (xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2
    f = f * (1 - 0.08 * np.clip(dd - 0.14, 0, None))[..., None]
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
    preview = bool(os.environ.get("WAVE38_PREVIEW"))
    W, H = (960, 540) if preview else (1920, 1080)
    orig = load(FORK / "Ashen Core/pictures/original.jpg")
    w37 = load(PROOF / "wave37_a14_candidate.jpg")
    imgs, raws, meta = {}, {}, {}
    for name, (eye, tgt, fov) in CAMS.items():
        scene, cam, dropped, roles = build38(eye, tgt, fov)
        t0 = time.time()
        with Renderer(W, H, 2048, samples=4) as r:
            device = {k: str(v) for k, v in r.device.items()}
            raw = r.render(scene, cam)
        raws[name], imgs[name] = raw, grade38(raw)
        meta[name] = {"camera": {"eye": eye, "target": tgt, "fov": fov},
                      "dropped_foreground_arch_objects": dropped,
                      "objects": len(scene.objects), "material_roles": roles,
                      "render_s": round(time.time() - t0, 2),
                      "raw_stats_norm": stats(raw)}
        print(name, "raw", stats(raw), "\ngraded", stats(imgs[name]), meta[name])
        if preview:
            Image.fromarray(imgs[name]).save(f"/tmp/wave38_preview_{name}.jpg", quality=90)
            Image.fromarray(raw).save(f"/tmp/wave38_preview_{name}_raw.jpg", quality=90)
    if preview:
        print("preview only -> /tmp/wave38_preview_*.jpg")
        return
    Image.fromarray(imgs["candidate"]).save(PROOF / "wave38_a14_candidate.jpg", quality=88, optimize=True)
    Image.fromarray(raws["candidate"]).save(PROOF / "wave38_a14_candidate_raw.jpg", quality=88, optimize=True)
    Image.fromarray(imgs["close_variant"]).save(PROOF / "wave38_a14_close_variant.jpg", quality=88, optimize=True)
    named = {"original_upstream": orig, "wave37_candidate_scene37": w37,
             "wave38_candidate_raw_rerender": raws["candidate"],
             "wave38_candidate_scene38": imgs["candidate"],
             "wave38_close_variant_scene38": imgs["close_variant"]}
    rep = {"status": "CANDIDATE scene38 re-render pending Heitik eye - NOT PASS, no A14-2 flip claimed",
           "counts_unchanged": "confirmed 1036/1038 breadth, 117/120 advanced (per parent); A14-2 not flipped",
           "method": "wave38: muted brown-gold roofs, darker green-teal globe/trim/windows, cooled stone, softer sun/ambient/fog, pulled-back lower camera fov36 + mild global grade only, no selective masks, no geometry cheat; no shared core edits",
           "materials": MAT, "cameras": meta, "device": device,
           "sky": {"zenith": [0.16, 0.33, 0.52], "horizon": [0.94, 0.83, 0.67], "sun": "power 2.35 colour (1.0,0.93,0.85)", "ambient": 0.46, "fog": 0.0042}, "stone_cooled": STONE,
           "normalised_800x450": {k: stats(v) for k, v in named.items()},
           "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "files": ["wave38_a14_candidate.jpg", "wave38_a14_candidate_raw.jpg",
                     "wave38_a14_close_variant.jpg", "wave38_a14_vs_original_wave37.jpg",
                     "wave38_a14.json", "wave38_a14_scene38.py"],
           "limits": ["beauty by Heitik eye only; metrics supporting, never flip",
                      "geometry still courtyard palace vs upstream compact platform-in-water; mountains/water-reflection scale absent",
                      "colour now from scene materials (raw tile proves it), grade is global only"]}
    n = rep["normalised_800x450"]

    def lab(t, k):
        s = n[k]
        return (f"{t} sat={s['saturation']:.4f} R-B={s['mean_r_minus_b']:.1f} "
                f"contrast={s['contrast_lum_std']:.1f} DR={s['dynamic_range_p99_p1']:.0f}")
    tiles = [(lab("UPSTREAM original.jpg", "original_upstream"), orig),
             (lab("WAVE37 candidate scene37 (NOT PASS)", "wave37_candidate_scene37"), w37),
             (lab("WAVE38 RAW re-render, no grade (pending Heitik eye)", "wave38_candidate_raw_rerender"), raws["candidate"]),
             (lab("WAVE38 CANDIDATE scene38 materials/light/camera + global grade (pending Heitik eye, NOT PASS)", "wave38_candidate_scene38"), imgs["candidate"]),
             (lab("WAVE38 close variant scene38 (pending Heitik eye)", "wave38_close_variant_scene38"), imgs["close_variant"])]
    tile_w, imgs2 = 1100, []
    for label, arr in tiles:
        im = Image.fromarray(arr)
        imgs2.append((label, im.resize((tile_w, int(tile_w * im.height / im.width)), Image.LANCZOS)))
    sheet = Image.new("RGB", (tile_w, sum(i.height + 30 for _, i in imgs2)), (10, 10, 12))
    dr, y = ImageDraw.Draw(sheet), 0
    for label, im in imgs2:
        dr.text((12, y + 9), label, fill=(255, 255, 255))
        sheet.paste(im, (0, y + 30)); y += im.height + 30
    sheet.save(PROOF / "wave38_a14_vs_original_wave37.jpg", quality=86, optimize=True)
    (PROOF / "wave38_a14.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
