"""Wave19 A04: principled glass/SSS/sheen/coat/emission in FINAL pixels.

One hero scene, five spheres, each driven only through the easy API
(``materials.PrincipledParams`` -> ``pathtrace_kwargs()`` ->
``pathtrace.Material``, Rust backend forced).  Proof is ablation, not
field inspection: the same scene/seed/camera is re-rendered five times
with exactly one lobe zeroed (transmission / subsurface / sheen / coat /
emission_strength); each lobe must move its own sphere's pixels far above
the measured noise floor (same scene, different seed) and in the lobe's
expected colour direction.  A lobe that is parsed but not shaded fails.

Outputs (proof/):
  wave19_a04_hero_720p.png   1280x720 hero, labelled
  wave19_a04_contact.png     hero + on/off/diff crops per lobe
  wave19_a04.json            per-lobe pixel deltas, noise floor, checks

    python wave19_a04_materials.py [--preview]   # preview: 640x360, no write
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import materials as mat          # noqa: E402
import pathtrace as pt           # noqa: E402

SEED = 1904
CAMERA = pt.Camera(eye=(0.0, -8.2, 2.7), target=(0.0, 0.35, 1.02), fov_deg=38)

# name -> (x, PrincipledParams, ablation changes, expected signed delta
#          of (on-off) mean RGB inside the sphere ROI, as (channel, sign))
LOBES = {
    "glass": (-3.3, mat.PrincipledParams(
        name="glass", base_color="#cfeef5", roughness=0.03,
        transmission=1.0, ior=1.5), {"transmission": 0.0}, None),
    "sss": (-1.65, mat.PrincipledParams(
        name="sss_wax", base_color="#e8b08a", roughness=0.5,
        subsurface=1.0, subsurface_color="#ff5a2a",
        subsurface_radius=(1.6, 0.5, 0.25)), {"subsurface": 0.0}, (0, +1)),
    "sheen": (0.0, mat.PrincipledParams(
        name="sheen_velvet", base_color="#2a1450", roughness=0.95,
        sheen=1.0, sheen_color="#ff7ad9", sheen_roughness=0.55),
        {"sheen": 0.0}, (0, +1)),
    "coat": (1.65, mat.PrincipledParams(
        name="coat_lacquer", base_color="#7a1020", roughness=0.85,
        coat=1.0, coat_roughness=0.25), {"coat": 0.0}, (2, +1)),
    "emission": (3.3, mat.PrincipledParams(
        name="emission_lamp", base_color="#201005", roughness=0.6,
        emission="#ff7a1a", emission_strength=6.0),
        {"emission_strength": 0.0}, (0, +1)),
}
RADIUS, CENTRE_Z = 0.68, 1.08


def build_scene(off=None):
    """Hero scene; ``off`` zeroes exactly one lobe (ablation)."""
    spheres = []
    for name, (x, params, abl, _sig) in LOBES.items():
        p = params.replace(**abl) if off == name else params
        spheres.append(pt.Sphere((x, 0.0, CENTRE_Z), RADIUS,
                                 pt.Material(**p.pathtrace_kwargs())))
    # Warm back-lamp behind the SSS sphere: constant in every render, so
    # the SSS ablation delta is the wrap/backscatter term alone.
    spheres.append(pt.Sphere((-2.35, 1.5, 2.15), 0.22, pt.Material(
        "#ffffff", roughness=1.0, emission=(10.0, 5.0, 2.0))))
    meshes = []
    # Striped backdrop: glass must refract/invert it, opaque ablation cannot.
    for i, colour in enumerate(("#274b73", "#c8d6e2", "#8c2f39", "#e5c15c",
                                "#2e6e5e", "#c8d6e2", "#274b73")):
        meshes.append(pt.box_mesh(center=(-4.5 + 1.5 * i, 2.6, 1.7),
                                  size=(1.5, 0.25, 3.4),
                                  material=pt.Material(colour, roughness=0.85)))
    for name, (x, _p, _a, _s) in LOBES.items():   # plinths
        meshes.append(pt.box_mesh(center=(x, 0.0, 0.2), size=(1.05, 1.05, 0.4),
                                  material=pt.Material("#3a3f47", roughness=0.4,
                                                       metallic=0.35)))
    floor = pt.Plane(point=(0, 0, 0), normal=(0, 0, 1),
                     material=pt.Material("#565d66", roughness=0.55),
                     checker=("#2c3138", 0.75))
    return pt.Scene(spheres=spheres, planes=[floor], meshes=meshes,
                    sky_horizon=(0.32, 0.38, 0.46), sky_zenith=(0.10, 0.17, 0.30),
                    sun_direction=(-0.75, -0.35, 0.55), sun_power=2.6,
                    sun_colour=(1.0, 0.96, 0.90), sun_angle_deg=2.0)


def _project(point, width, height):
    """World -> pixel (same pinhole model as pathtrace._render_strip)."""
    fwd = pt._norm(pt._sub(CAMERA.target, CAMERA.eye))
    right = pt._norm(pt._cross(fwd, CAMERA.up))
    up = pt._cross(right, fwd)
    d = pt._sub(point, CAMERA.eye)
    z = pt._dot(d, fwd)
    tan_half = math.tan(math.radians(CAMERA.fov_deg) / 2.0)
    aspect = width / height
    x = (pt._dot(d, right) / (z * aspect * tan_half) * 0.5 + 0.5) * width
    y = (0.5 - pt._dot(d, up) / (z * tan_half) * 0.5) * height
    r_px = RADIUS / (z * tan_half) * height / 2.0
    return x, y, r_px


def roi_mask(name, width, height):
    """Disc mask (0.82R, inside the silhouette) for one hero sphere."""
    import numpy as np
    cx, cy, r = _project((LOBES[name][0], 0.0, CENTRE_Z), width, height)
    yy, xx = np.mgrid[0:height, 0:width]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.82 * r) ** 2, (cx, cy, r)


def _arr(image):
    import numpy as np
    return np.asarray(image.pixels, dtype=float).reshape(
        image.height, image.width, 3)


def render(off=None, width=1280, height=720, spp=64, seed=SEED):
    return pt.render(build_scene(off), CAMERA, width=width, height=height,
                     spp=spp, max_depth=7, seed=seed, backend="rust",
                     adaptive=True, adaptive_min_spp=8,
                     adaptive_threshold=0.03, clamp=8.0, threads=4,
                     denoiser="balanced")


def analyse(on, offs, noise_ref):
    """Per-lobe final-pixel delta vs ablation and vs the noise floor."""
    import numpy as np
    a, ref = _arr(on), _arr(noise_ref)
    rows = {}
    for name, (_x, _p, _abl, sig) in LOBES.items():
        mask, (cx, cy, r) = roi_mask(name, on.width, on.height)
        b = _arr(offs[name])
        delta = a[mask] - b[mask]
        mad = float(np.abs(delta).mean())
        noise_mad = float(np.abs(a[mask] - ref[mask]).mean())
        mean_delta = [round(float(v), 4) for v in delta.mean(axis=0)]
        changed = float((np.abs(delta).max(axis=1) > 0.04).mean())
        p99 = float(np.percentile(np.abs(delta).max(axis=1), 99))
        noise_p99 = float(np.percentile(
            np.abs(a[mask] - ref[mask]).max(axis=1), 99))
        # Broad lobes move most ROI pixels; a sharp coat glint (Fresnel
        # ~4%, so mean delta is physically tiny) moves few pixels a lot.
        # Either signature passes; both are judged against the measured
        # different-seed noise floor, so noise alone cannot pass.
        ok = (mad > 5.0 * noise_mad
              and (changed > 0.25 or p99 > max(0.05, 10.0 * noise_p99)))
        if sig is not None:
            ok = ok and mean_delta[sig[0]] * sig[1] > 3.0 * noise_mad
        rows[name] = {
            "roi_centre_px": [round(cx, 1), round(cy, 1)],
            "roi_radius_px": round(r, 1), "roi_pixels": int(mask.sum()),
            "mean_abs_delta_linear": round(mad, 4),
            "noise_floor_mad_linear": round(noise_mad, 4),
            "delta_over_noise": round(mad / noise_mad, 2) if noise_mad else None,
            "mean_delta_rgb_linear": mean_delta,
            "frac_roi_pixels_changed_gt_0.04": round(changed, 3),
            "p99_abs_delta_linear": round(p99, 4),
            "noise_p99_linear": round(noise_p99, 4),
            "on_mean_rgb_linear": [round(float(v), 4)
                                   for v in a[mask].mean(axis=0)],
            "off_mean_rgb_linear": [round(float(v), 4)
                                    for v in b[mask].mean(axis=0)],
            "pass": bool(ok),
        }
    return rows


def _to_u8(arr):
    import numpy as np
    return np.clip(np.array([[pt._tonemap_byte(float(c)) for c in px]
                             for row in arr for px in row],
                            dtype=np.uint8).reshape(arr.shape), 0, 255)


def write_images(on, offs, path_hero, path_contact):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    small = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    hero = Image.fromarray(_to_u8(_arr(on)))
    d = ImageDraw.Draw(hero)
    for name in LOBES:
        cx, cy, r = _project((LOBES[name][0], 0.0, CENTRE_Z),
                             on.width, on.height)
        label = {"glass": "GLASS transmission", "sss": "SSS subsurface",
                 "sheen": "SHEEN velvet", "coat": "COAT clearcoat",
                 "emission": "EMISSION"}[name]
        w = d.textlength(label, font=small)
        d.rectangle([cx - w / 2 - 8, cy + r + 26, cx + w / 2 + 8,
                     cy + r + 62], fill=(10, 12, 16))
        d.text((cx - w / 2, cy + r + 32), label, fill=(255, 255, 255),
               font=small)
    hero.save(path_hero)

    # Contact: hero (640 wide) over on | off | |diff|x4 crops per lobe.
    crop = 150
    sheet = Image.new("RGB", (1280, 360 + 5 * (crop + 34)), (14, 16, 20))
    sheet.paste(hero.resize((640, 360)), (320, 0))
    d = ImageDraw.Draw(sheet)
    d.text((16, 12), "wave19 A04 principled lobes: on | lobe-off | |diff| x4",
           fill=(255, 255, 255), font=font)
    on_u8 = _to_u8(_arr(on))
    for i, name in enumerate(LOBES):
        cx, cy, _r = _project((LOBES[name][0], 0.0, CENTRE_Z),
                              on.width, on.height)
        x0 = int(min(max(cx - crop / 2, 0), on.width - crop))
        y0 = int(min(max(cy - crop / 2, 0), on.height - crop))
        off_u8 = _to_u8(_arr(offs[name]))
        diff = np.clip(np.abs(_arr(on) - _arr(offs[name])) * 4.0, 0, 1)
        diff_u8 = (diff ** (1 / 2.2) * 255).astype(np.uint8)
        y = 360 + i * (crop + 34)
        d.text((16, y + crop // 2 - 12), name.upper(),
               fill=(255, 255, 255), font=font)
        for j, src in enumerate((on_u8, off_u8, diff_u8)):
            sheet.paste(Image.fromarray(src[y0:y0 + crop, x0:x0 + crop]),
                        (250 + j * (crop + 24), y + 26))
        d.text((250, y + 2), "on", fill=(180, 200, 220), font=small)
        d.text((250 + crop + 24, y + 2), "off", fill=(180, 200, 220),
               font=small)
        d.text((250 + 2 * (crop + 24), y + 2), "|diff| x4",
               fill=(180, 200, 220), font=small)
    sheet.save(path_contact)
    return hero.size, sheet.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true",
                    help="640x360 spp32, print checks, write nothing")
    args = ap.parse_args()
    w, h, spp = (640, 360, 32) if args.preview else (1280, 720, 48)
    t0 = time.perf_counter()
    on = render(width=w, height=h, spp=spp)
    print(f"hero {w}x{h} backend={on.backend} threads={on.threads} "
          f"mean_spp={on.mean_spp} {on.elapsed_ms / 1000:.1f}s")
    offs = {}
    for name in LOBES:
        offs[name] = render(off=name, width=w, height=h, spp=spp)
        print(f"  ablation {name}: {offs[name].elapsed_ms / 1000:.1f}s")
    noise_ref = render(width=w, height=h, spp=spp, seed=SEED + 777)
    rows = analyse(on, offs, noise_ref)
    for name, row in rows.items():
        print(f"{name:9s} MAD={row['mean_abs_delta_linear']:.4f} "
              f"noise={row['noise_floor_mad_linear']:.4f} "
              f"x{row['delta_over_noise']} changed="
              f"{row['frac_roi_pixels_changed_gt_0.04']:.2f} "
              f"dRGB={row['mean_delta_rgb_linear']} "
              f"{'PASS' if row['pass'] else 'FAIL'}")
    passed = all(r["pass"] for r in rows.values())
    if not args.preview:
        out = os.path.join(HERE, "proof")
        os.makedirs(out, exist_ok=True)
        hero_size, contact_size = write_images(
            on, offs, os.path.join(out, "wave19_a04_hero_720p.png"),
            os.path.join(out, "wave19_a04_contact.png"))
        report = {
            "wave": 19, "agent": "A04", "task": "materials principled "
                    "glass/SSS/sheen/coat/emission in final pixels",
            "api": "materials.PrincipledParams.pathtrace_kwargs() -> "
                   "pathtrace.Material, backend='rust' (forced)",
            "hero": {"size": list(hero_size), "spp_cap": spp,
                     "mean_spp": on.mean_spp, "backend": on.backend,
                     "threads": on.threads, "seed": SEED,
                     "render_s": round(on.elapsed_ms / 1000, 2)},
            "contact_size": list(contact_size),
            "ablation": "same scene/seed/camera, one lobe zeroed per render; "
                        "noise floor = same scene, seed+777",
            "lobes": rows, "all_pass": passed,
            "wall_s": round(time.perf_counter() - t0, 2),
            "note": "Ashen Core GL Material has transmission/emissive but no "
                    "SSS/sheen/coat fields; those lobes shade in pathtrace "
                    "(Rust). No shared/core files edited (Freeze08).",
        }
        with open(os.path.join(out, "wave19_a04.json"), "w") as fh:
            json.dump(report, fh, indent=1)
        print(f"wrote proof/wave19_a04_hero_720p.png {hero_size}, "
              f"wave19_a04_contact.png {contact_size}, wave19_a04.json")
    print("ALL PASS" if passed else "FAILURES PRESENT")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
