"""Wave23 advanced light flips: A05 sub6 + A20 sub3 only. No heavy work.

Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  python3 contrib/ashen_easy/proof_wave23_advanced_light.py

Predeclared light budget: each 720p hero <=60 s, total wall <=150 s.
A05 sub6: external CC0 Poly Haven marble_01 PBR set (diff/nor/rough,
already on disk from wave19, licence record proof/wave19_a19_LICENSE.md)
shading in stock core GL at 1280x720, textures-off ablation.
A20 sub3: structured self-fix error loop (wave21 proof, was 960x540
with no ablation) driving a 1280x720 hero, scale-off ablation.
"""
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
PROOF = HERE / "proof"
MARBLE = PROOF / "wave19_a19_library" / "textures" / "marble_01"
FILES = {"diff": "marble_01_diff_1k.jpg", "nor": "marble_01_nor_gl_1k.jpg",
         "rough": "marble_01_rough_1k.jpg"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stats(img):
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
            "black_frac": round(float((img.max(axis=2) < 8).mean()), 4)}


def diff(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"mean_abs_diff": round(float(d.mean()), 2),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4)}


def a05():
    from ashen_core import Camera, Material, Renderer, Scene, Sun, Texture
    from ashen_core import box, cylinder, lathe
    tex = {}
    meta = {}
    for role, name in FILES.items():
        p = MARBLE / name
        im = Image.open(p)
        meta[role] = {"file": str(p.relative_to(HERE)), "bytes": p.stat().st_size,
                      "sha256": sha(p), "image_size": list(im.size),
                      "mode": im.mode}
        if role == "rough":
            arr = np.asarray(im.convert("L"))
            tex[role] = Texture(arr.shape[1], arr.shape[0], arr.tobytes(),
                                channels=1, color_space="linear")
        elif role == "nor":
            arr = np.asarray(im.convert("RGB"))
            tex[role] = Texture(arr.shape[1], arr.shape[0], arr.tobytes(),
                                color_space="linear")
        else:
            arr = np.asarray(im.convert("RGB"))
            tex[role] = Texture(arr.shape[1], arr.shape[0], arr.tobytes())

    def marble(scale, tint="#ffffff"):
        return Material(tint, roughness=1.0, texture=tex["diff"],
                        normal_map=tex["nor"], normal_strength=1.0,
                        roughness_map=tex["rough"], mapping="triplanar",
                        triplanar_scale=scale, triplanar_blend=6.0)

    def build(on=True):
        plain = lambda c: Material(c, roughness=0.8)  # noqa: E731
        m = (lambda s, t="#ffffff": marble(s, t)) if on else \
            (lambda s, t="#9e9e9e": plain(t))
        scene = Scene(ambient=0.42, fog=0.004)
        scene.sun = Sun(direction=(-0.55, -0.45, 0.85), power=2.4)
        scene.add(box(16, 16, 0.2), m(0.32), position=(0, 0, -0.2),
                  casts_shadow=False)
        scene.add(box(16, 0.3, 7), m(0.22, "#cfd8dc"), position=(0, 3.4, 0),
                  casts_shadow=False)
        scene.add(box(1.5, 1.5, 1.5), m(0.8, "#ffe0b2"),
                  position=(-2.5, 0.7, 0.75), rotation=(18, 0, 32))
        prof = [(max(0.85 * math.cos(a), 0.02), 0.85 + 0.85 * math.sin(a))
                for a in np.linspace(-math.pi / 2, math.pi / 2, 33)]
        scene.add(lathe(prof, sides=96), m(1.1), position=(0.4, -0.3, 0.55))
        scene.add(cylinder(1.15, 0.55, 64), m(0.9), position=(0.4, -0.3, 0))
        scene.add(box(1.7, 0.22, 2.3), m(0.5, "#d7ccc8"),
                  position=(2.75, 1.15, 1.15), rotation=(0, 0, -24))
        return scene

    cam = Camera.look_at((5.2, -7.5, 3.4), (0, 0, 1.1), fov=42)
    t0 = time.time()
    r = Renderer(1280, 720, 1536, samples=4)
    hero = r.render(build(True), cam)
    hero_s = time.time() - t0
    r.close()
    Image.fromarray(hero).save(PROOF / "wave23_a05_external_pbr_720p.png")
    small = Renderer(640, 360, 768, samples=2)
    on = small.render(build(True), cam)
    off = small.render(build(False), cam)
    small.close()
    Image.fromarray(off).save(PROOF / "wave23_a05_textures_off_640x360.png")
    d = diff(on, off)
    checks = {"hero_1280x720": hero.shape == (720, 1280, 3),
              # pale marble set: 9,762 colours measured first run;
              # threshold is a not-blank guard, ablation is the proof
              "hero_rich_not_black": stats(hero)["unique_colours"] > 5000
              and stats(hero)["black_frac"] < 0.05,
              "hero_within_60s": hero_s <= 60,
              "textures_off_moves_pixels": d["changed_frac_gt8"] > 0.10,
              "external_files_present": all(
                  (MARBLE / n).stat().st_size > 10000 for n in FILES.values())}
    return {"sub": "A05 sub6 external PBR texture set in, render out",
            "source": "Poly Haven marble_01 CC0 1K diff/nor/rough, on disk "
                      "since wave19; licence proof/wave19_a19_LICENSE.md",
            "files": meta, "hero": stats(hero), "hero_s": round(hero_s, 2),
            "ablation_textures_off_640x360": d, "checks": checks,
            "all_checks_pass": all(checks.values()),
            "limits": ["1K set, triplanar mapping (not UV-authored)",
                       "core shading is the existing approx, maps modulate it",
                       "no metallic/AO map in this set (diff/nor/rough only)"]}


def a20():
    from ashen_easy import check, fix_spec, make_scene, preview
    from ashen_easy.passes import render_passes
    broken = {"lighting": "sunset", "ground": "sand", "camera": "hero",
              "target": [0, 0, 1.0], "distance": 10,
              "items": [
                  {"shape": "box", "size": [5, 2.4, 0.4],
                   "color": "terracotta", "name": "plinth"},
                  {"shape": "sphre", "radius": 0.8, "at": [-1.8, 0, 0.4],
                   "colour": "teal", "material": "glossy", "name": "uniform"},
                  {"shape": "sphere", "radius": 0.8, "at": [0, 0, 0.4],
                   "scale": [1.3, 0.15, 1.3], "material": "gold",
                   "name": "disc"},
                  {"shape": "sphere", "radius": 0.8, "at": [1.8, 0, 0.4],
                   "scale": [0.45, 0.45, 1.6], "color": "lapis",
                   "material": "glossy", "name": "tall"}]}
    before = check(broken)
    assert not before["ok"] and len(before["errors"]) == 2
    fixed = fix_spec(broken)
    assert fixed["ok"] and len(fixed["applied"]) == 2
    spec = fixed["spec"]
    assert check(spec)["ok"] and preview(spec)["scene_objects"] == 5
    stubborn = fix_spec({"lighting": "midnight", "items": [
        {"shape": "sphere", "scale": [1, 0, 1]}]})
    assert not stubborn["ok"] and stubborn["applied"] == []

    def render(sp):
        scene, camera = make_scene(sp)
        t0 = time.time()
        res = render_passes((scene, camera), width=1280, height=720,
                            names=["ground", "plinth", "uniform", "disc",
                                   "tall"])
        rgb = np.clip(res.color[:, :, :3], 0, None) ** (1 / 2.2)
        img = (np.clip(rgb, 0, 1) * 255).astype("uint8")
        return img, res, round(time.time() - t0, 2)

    hero, res, hero_s = render(spec)
    Image.fromarray(hero).save(PROOF / "wave23_a20_errors_720p.png")
    off_spec = copy.deepcopy(spec)
    for it in off_spec["items"]:
        it.pop("scale", None)
    off, _, off_s = render(off_spec)
    Image.fromarray(off).save(PROOF / "wave23_a20_scale_off_720p.png")
    pixels = {}
    for e in res.objects:
        mask = res.object_id == e["id"]
        ys, xs = np.nonzero(mask)
        pixels[e["name"]] = {"pixels": int(mask.sum()),
                             "bbox_w": int(xs.max() - xs.min() + 1),
                             "bbox_h": int(ys.max() - ys.min() + 1)}
    d = diff(hero, off)
    checks = {"hero_1280x720": hero.shape == (720, 1280, 3),
              "errors_structured": all(
                  set(e) == {"code", "what", "where", "fix", "try_this",
                             "message"} and all(e.values())
                  for e in before["errors"]),
              "fix_applied_2": len(fixed["applied"]) == 2,
              "never_guesses": not stubborn["ok"],
              "hero_within_60s": hero_s <= 60,
              "scale_off_moves_pixels": d["changed_frac_gt8"] > 0.01,
              "disc_and_tall_visible": pixels["disc"]["pixels"] > 1000
              and pixels["tall"]["bbox_h"] > 2 * pixels["tall"]["bbox_w"]}
    return {"sub": "A20 sub3 structured self-fix errors",
            "errors_before": before["errors"], "applied": fixed["applied"],
            "never_guesses_codes": [e["code"] for e in stubborn["errors"]],
            "hero": stats(hero), "hero_s": hero_s, "off_s": off_s,
            "object_pixels": pixels, "ablation_scale_off_720p": d,
            "checks": checks, "all_checks_pass": all(checks.values()),
            "limits": ["hero is flat primitives (error loop is the subject, "
                       "not beauty); CPU passes renderer, not core GL",
                       "only typo-class fixes auto-apply; ambiguous errors "
                       "stay structured errors (never guesses)"]}


def main():
    t0 = time.time()
    out = {"wave": 23, "kind": "advanced light flips only, no heavy",
           "budget_predeclared": {"hero_s_max_each": 60, "wall_s_max": 150},
           "a05": a05(), "a20": a20()}
    out["wall_s"] = round(time.time() - t0, 2)
    out["all_checks_pass"] = (out["a05"]["all_checks_pass"]
                              and out["a20"]["all_checks_pass"]
                              and out["wall_s"] <= 150)
    (PROOF / "wave23_advanced_light.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in
                      ("wall_s", "all_checks_pass")}, indent=2))
    print("a05", out["a05"]["hero"], out["a05"]["hero_s"],
          out["a05"]["ablation_textures_off_640x360"], out["a05"]["checks"])
    print("a20", out["a20"]["hero"], out["a20"]["hero_s"],
          out["a20"]["ablation_scale_off_720p"], out["a20"]["checks"])


if __name__ == "__main__":
    main()
