"""Wave17 external truth proof: truly external CC0 HDRI, hero 720p.

Asset (NOT procedural, NOT local-generated): Poly Haven "Studio
Small 09" 1K Radiance .hdr by Sergej Majboroda, CC0, downloaded
2026-12-28 from dl.polyhaven.org; full record + SHA-256 in
proof/wave17_external_LICENSE.md. This script asserts the on-disk
hash before rendering, so the hero cannot silently be lit by a
stand-in. Scene geometry/materials are local Ashen (stated plainly);
the ONLY light is the external HDRI (sun_power=0, no emissive
lights): background, reflections and diffuse env lighting all come
from that file, via pathtrace Scene(environment=load_environment()).

Hero 1280x720 spp3 + denoise (CPU Python path: HDRI scenes render
there by design; moderngl is also absent from this Python, so no GL
claim is made). Ablations at 320x180 spp2, same seed: environment
off (stock sky, sun still 0) and external HDRI rotated 180 degrees.
Both must move pixels vs the same-size external-HDRI render.

PREDECLARED BUDGET (declared here before running, asserted below):
  hero 1280x720 spp3 wall           <= 1200 s
  total wall (hero + 3 ablations)   <= 1800 s
  peak RSS                          <= 1200 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
  python contrib/ashen_easy/proof_wave17_external.py
"""
import hashlib
import json
import resource
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                       # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_easy import pathtrace as pt
from ashen_easy.textures import load_environment

OUT = HERE / "proof"
HDR = OUT / "wave17_external_studio_small_09_1k.hdr"
SHA256 = "e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45"
ASSET = {
    "file": "proof/wave17_external_studio_small_09_1k.hdr",
    "original_filename": "studio_small_09_1k.hdr",
    "asset": "Studio Small 09 HDRI 1K (1024x512 Radiance .hdr)",
    "source": "Poly Haven", "author": "Sergej Majboroda",
    "licence": "CC0 1.0 (public domain, no attribution required)",
    "licence_url": "https://polyhaven.com/license",
    "download_url": "https://dl.polyhaven.org/file/ph-assets/HDRIs/"
                    "hdr/1k/studio_small_09_1k.hdr",
    "licence_record": "proof/wave17_external_LICENSE.md",
    "bytes": 1615248, "sha256": SHA256,
    "downloaded": "2026-12-28 ~03:30 IST",
    "external": True, "procedural": False,
}
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
IST = timezone(timedelta(hours=5, minutes=30))
CAMERA = pt.Camera(eye=(0, -8.6, 3.6), target=(0, 0.2, 1.15), fov_deg=42)


def build_scene(env, rotation_deg=0.0):
    spheres = [
        pt.Sphere((0, 0.4, 1.55), 0.95,
                  pt.Material("#f2f4f6", roughness=0.05, metallic=1.0)),
        pt.Sphere((-2.2, -0.6, 0.62), 0.62,
                  pt.Material("#c97a3e", roughness=0.28, metallic=0.95)),
        pt.Sphere((2.2, -0.6, 0.62), 0.62,
                  pt.Material("#e0b83a", roughness=0.2, metallic=0.95)),
        pt.Sphere((-3.6, 0.9, 0.5), 0.5,
                  pt.Material("#b03a2e", roughness=0.45)),
        pt.Sphere((3.6, 0.9, 0.5), 0.5,
                  pt.Material("#2e6f8e", roughness=0.45)),
    ]
    for i, rough in enumerate((0.05, 0.25, 0.45, 0.65, 0.9)):
        spheres.append(pt.Sphere(
            (-1.6 + 0.8 * i, -2.0, 0.34), 0.34,
            pt.Material("#d8dbe0", roughness=rough, metallic=0.95)))
    return pt.Scene(
        spheres=spheres,
        meshes=[pt.box_mesh((0, 0.4, 0.18), (5.6, 2.8, 0.36),
                            pt.Material("#8a919c", roughness=0.85))],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material("#565d66", roughness=0.9),
                         checker=("#7e858f", 1.0))],
        environment=env, env_strength=3.0 if env is not None else 0.0,
        env_rotation_deg=rotation_deg,
        sun_power=0.0, backend="python")


def tonemapped(img):
    """Linear Image -> uint8 array, same ACES-ish curve as save_png."""
    v = np.maximum(np.asarray(img.pixels, dtype=np.float64), 0.0)
    mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)
    out = np.clip(np.round(255.0 * np.minimum(1.0, mapped) ** (1 / 2.2)),
                  0, 255).astype(np.uint8)
    return out.reshape(img.height, img.width, 3)


def frame_stats(arr):
    return {"size": [int(arr.shape[1]), int(arr.shape[0])],
            "unique_colours": int(len(np.unique(arr.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1)
                         for v in arr.reshape(-1, 3).mean(0)],
            "clipped_frac": round(float((arr.max(axis=2) >= 254).mean()), 4),
            "black_frac": round(float((arr.max(axis=2) <= 4).mean()), 4)}


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_px_gt8": int((d.max(axis=2) > 8).sum()),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4),
            "mean_abs_diff": round(float(d.mean()), 2)}


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return round(max(mib, kids), 1)


def render(scene, width, height, spp):
    t0 = time.perf_counter()
    img = pt.render(scene, CAMERA, width=width, height=height, spp=spp,
                    max_depth=2, seed=17, workers=4, clamp=8.0,
                    backend="python", denoise_image=True)
    return img, time.perf_counter() - t0


def main():
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()
    raw = HDR.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == SHA256 and len(raw) == ASSET["bytes"], \
        "external HDRI on disk does not match the licence record"
    assert raw.startswith(b"#?RADIANCE\n")
    env = load_environment(str(HDR))
    mean_rad = [sum(p[c] for p in env.pixels) / len(env.pixels)
                for c in range(3)]

    hero_img, hero_s = render(build_scene(env), 1280, 720, spp=3)
    Image.fromarray(tonemapped(hero_img)).save(
        OUT / "wave17_external_hero_720p.png")  # checkpoint
    print(f"hero done {hero_s:.1f}s", flush=True)
    small_img, small_s = render(build_scene(env), 320, 180, spp=2)
    off_img, off_s = render(build_scene(None), 320, 180, spp=2)
    rot_img, rot_s = render(build_scene(env, rotation_deg=180),
                            320, 180, spp=2)
    finished_ist = datetime.now(IST)

    hero, small = tonemapped(hero_img), tonemapped(small_img)
    off, rot = tonemapped(off_img), tonemapped(rot_img)
    Image.fromarray(hero).save(OUT / "wave17_external_hero_720p.png")
    Image.fromarray(off).save(OUT / "wave17_external_env_off_320x180.png")
    Image.fromarray(rot).save(
        OUT / "wave17_external_rotated180_320x180.png")
    panels = [("HERO 720p: EXTERNAL CC0 HDRI ONLY LIGHT", hero),
              ("ENV OFF 320x180 (stock sky, sun=0)", off),
              ("EXTERNAL HDRI ROTATED 180 320x180", rot),
              ("EXTERNAL HDRI 320x180 (ablation base)", small)]
    sheet = Image.new("RGB", (1280, 2 * (360 + 30)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(panels):
        x0, y0 = (i % 2) * 640, (i // 2) * 390
        sheet.paste(Image.fromarray(arr).resize((640, 360)), (x0, y0))
        draw.text((x0 + 8, y0 + 364), label, font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / "wave17_external_contact.png")

    hero_stats = frame_stats(hero)
    d_off, d_rot = diff_stats(small, off), diff_stats(small, rot)
    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    checks = {
        "asset_hash_matches_licence_record": digest == SHA256,
        "asset_dims_1024x512": (env.width, env.height) == (1024, 512),
        "asset_real_hdr_peak_gt_100": env.max_radiance > 100.0,
        "hero_1280x720": hero.shape == (720, 1280, 3),
        "hero_backend_python_hdri": hero_img.backend == "python",
        "hero_rich_not_black": hero_stats["unique_colours"] > 15000
            and hero_stats["black_frac"] < 0.05,
        "hero_not_blown_out": hero_stats["clipped_frac"] < 0.08,
        "env_off_moves_pixels_and_darkens":
            d_off["changed_frac_gt8"] > 0.30
            and float(off.mean()) < float(small.mean()) - 10,
        "rotation_180_moves_pixels": d_rot["changed_frac_gt8"] > 0.20
            and d_rot["mean_abs_diff"] > 3.0,
        "hero_within_budget": hero_s <= 1200.0,
        "wall_within_budget": wall_s <= 1800.0,
        "peak_rss_within_budget": rss_mib <= 1200.0,
        "freeze_heavy_before_0800_ist": finished_ist.hour < 8,
    }
    report = {
        "wave": "wave17 external truth (CC0 HDRI)",
        "external_asset": ASSET,
        "env_measured": {"size": [env.width, env.height],
                         "mean_radiance": [round(v, 4) for v in mean_rad],
                         "peak_radiance": env.max_radiance,
                         "env_strength": 3.0, "sun_power": 0.0},
        "scene": "local Ashen geometry/materials (chrome hero sphere, "
                 "copper/gold/red/teal spheres, roughness row x5, "
                 "plinth box, checker floor); ONLY light is the "
                 "external HDRI",
        "budget_predeclared": {"hero_s_max": 1200.0, "wall_s_max": 1800.0,
                               "peak_rss_mib_max": 1200.0,
                               "freeze_heavy_before": "08:00 IST"},
        "measured": {"hero_s": round(hero_s, 1),
                     "ablation_s": {"base_320": round(small_s, 1),
                                    "env_off": round(off_s, 1),
                                    "rotated180": round(rot_s, 1)},
                     "wall_s": round(wall_s, 1), "peak_rss_mib": rss_mib,
                     "hero_rays": hero_img.rays,
                     "started_ist": started_ist.isoformat(timespec="seconds"),
                     "finished_ist":
                         finished_ist.isoformat(timespec="seconds")},
        "hero": hero_stats, "base_320": frame_stats(small),
        "env_off_320": frame_stats(off), "rotated180_320": frame_stats(rot),
        "diff_base_vs_env_off": d_off, "diff_base_vs_rotated180": d_rot,
        "honest_limits": [
            "external asset is the HDRI only; geometry/materials are "
            "local Ashen, no external texture/model in this proof",
            "1K HDRI (1024x512): background soft at 720p, lighting/"
            "reflections are the point",
            "CPU pathtrace spp3 + denoise: visible noise remains, not "
            "a clean high-spp reference; no GL claim (moderngl absent "
            "from this Python, HDRI pathtrace is Python by design)"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave17_external_proof.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
