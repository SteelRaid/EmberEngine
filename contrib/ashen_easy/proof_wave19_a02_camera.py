"""Wave19 A02 proof: camera DOF + lens shift + overscan IN the render.

One spec drives all three in camera_projection.render_camera:
  CameraSpec(fov_deg=34, shift_x=0.05, shift_y=0.10,
             focus_distance=4.0, f_stop=1.0, blades=6, overscan=0.08)
* lens shift: frustum offset (view up/right, camera unmoved, world
  verticals stay parallel -- projected column px asserted constant);
* DOF: thin-lens aperture sampling in ray generation (hexagonal
  aperture, diameter = focal/f-stop from fov+sensor), focus plane at
  4 m sharp, foreground/background orbs form real bokeh;
* overscan: 8% border per side rendered at identical pixel angular
  size (1484x836 for a 1280x720 window); crop_overscan() reproduces
  the plain shifted+DOF render at the same seed (asserted at 320x180,
  and the hero is that crop of the full overscanned frame).

Scene (new): "shift-lens colonnade at dusk" -- level camera, copper
hero sphere on a plinth between two stone columns at the 4 m focus
plane, warm foreground orbs at ~1.5 m, cyan background orbs/towers at
11-15 m, checker floor.  Pathtrace estimator (pt._trace), max_depth=3.

Outputs (proof/): wave19_a02_hero720p.png (1280x720 crop),
wave19_a02_overscan_full.png (1484x836, crop box drawn),
wave19_a02_contact.png (ablations), wave19_a02_proof.json.
Ablations at 320x180 spp8 same seed: pinhole / shift only / DOF only /
shift+DOF / shift+DOF f/8 / overscan full with crop box.

PREDECLARED BUDGET (declared before running, asserted in JSON):
  hero overscanned frame 1484x836 spp8 workers=3   <= 1500 s
  total wall (hero + 6 ablations + sheets)         <= 2100 s
  peak RSS                                         <= 900 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).
Local only; nothing uploaded.

Run: PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
  python contrib/ashen_easy/proof_wave19_a02_camera.py
Preview: same + --preview (480x270 window, spp4, no budget asserts)
"""
import argparse
import json
import math
import resource
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                       # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

from ashen_easy import camera_projection as cp              # noqa: E402
from ashen_easy import pathtrace as pt                      # noqa: E402

OUT = HERE / "proof"
P = "wave19_a02_"
EYE, TGT = (0.0, 0.0, 1.55), (0.0, 10.0, 1.55)   # level camera
FOCUS = 4.0
BUDGET_HERO_S = 1500.0
BUDGET_WALL_S = 2100.0
BUDGET_RSS_MIB = 900.0


def scene():
    def orb(pos, r, colour, emit):
        return pt.Sphere(pos, r, pt.Material(colour, roughness=0.45,
                                             emission=emit))
    meshes = [
        # plinth + two focus-plane columns (world verticals)
        pt.box_mesh((0.2, 4.0, 0.48), (1.05, 0.85, 0.95),
                    pt.Material("#8d8578", roughness=0.85)),
        pt.box_mesh((-1.6, 4.0, 1.7), (0.3, 0.3, 3.4),
                    pt.Material("#e6d7b8", roughness=0.75)),
        pt.box_mesh((-1.6, 4.0, 3.45), (0.5, 0.5, 0.2),
                    pt.Material("#b87333", roughness=0.45)),
        pt.box_mesh((2.0, 4.0, 1.7), (0.3, 0.3, 3.4),
                    pt.Material("#e6d7b8", roughness=0.75)),
        pt.box_mesh((2.0, 4.0, 3.45), (0.5, 0.5, 0.2),
                    pt.Material("#b87333", roughness=0.45)),
        # background towers
        pt.box_mesh((-3.6, 14.0, 2.6), (1.3, 1.3, 5.2),
                    pt.Material("#5a6d84", roughness=0.9)),
        pt.box_mesh((4.2, 16.0, 3.2), (1.7, 1.7, 6.4),
                    pt.Material("#4c6076", roughness=0.9)),
    ]
    return pt.Scene(
        spheres=[
            orb((0.2, 4.0, 1.45), 0.5, "#c47a3a", (0.45, 0.16, 0.04)),
            orb((-0.55, 1.45, 1.85), 0.09, "#ffd9a0", (3.2, 2.0, 0.8)),
            orb((0.75, 1.6, 1.2), 0.085, "#ffe6bb", (3.0, 2.1, 1.0)),
            orb((-0.42, 2.0, 1.1), 0.07, "#ffd9a0", (2.8, 1.8, 0.7)),
            orb((-2.2, 11.0, 2.4), 0.55, "#7fd4ff", (0.15, 0.65, 1.35)),
            orb((2.6, 12.5, 1.1), 0.45, "#9fe8ff", (0.2, 0.8, 1.5)),
            orb((0.4, 14.0, 3.4), 0.7, "#6fc4f0", (0.1, 0.5, 1.1)),
        ],
        meshes=meshes,
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material("#a89e8c", roughness=0.9),
                         checker=("#2e333b", 0.5))],
        sky_horizon=(0.55, 0.25, 0.10), sky_zenith=(0.02, 0.05, 0.20),
        sun_power=1.6)


def hero_spec():
    return cp.CameraSpec(fov_deg=34, shift_x=0.05, shift_y=0.10,
                         focus_distance=FOCUS, f_stop=1.0, blades=6,
                         overscan=0.08)


def tonemap(img):
    img = np.clip(np.asarray(img, float), 0, None)
    return (np.clip(img / (1.0 + img), 0, 1) ** (1 / 2.2)
            * 255).astype("uint8")


def grad_energy(img, box):
    """3x3-smoothed gradient energy (noise is not sharpness)."""
    x0, y0, x1, y1 = box
    lum = img[y0:y1, x0:x1].mean(axis=2)
    lum = (lum[:-2, :-2] + lum[:-2, 1:-1] + lum[:-2, 2:]
           + lum[1:-1, :-2] + lum[1:-1, 1:-1] + lum[1:-1, 2:]
           + lum[2:, :-2] + lum[2:, 1:-1] + lum[2:, 2:]) / 9.0
    # peak (p99) gradient: mean |grad| is blur-invariant (total
    # variation), peak edge slope is not
    g = np.abs(np.diff(lum, axis=1))[:-1, :] \
        + np.abs(np.diff(lum, axis=0))[:, :-1]
    return float(np.percentile(g, 99))


def centroid(img, channel, other):
    w = np.clip(img[..., channel] - img[..., other], 0, None)
    ys, xs = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return (float((w * xs).sum() / w.sum()),
            float((w * ys).sum() / w.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    W, H, SPP = (480, 270, 4) if args.preview else (1280, 720, 8)
    started = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    t0 = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    sc = scene()
    spec = hero_spec()
    win = cp.overscan_window(spec, W, H)
    kw = dict(eye=EYE, target=TGT, seed=19, max_depth=3, workers=3)

    # ---- hero: one overscanned render, hero is its exact crop -------
    t = time.perf_counter()
    full = cp.render_camera(sc, spec, W, H, spp=SPP, **kw)
    hero_s = time.perf_counter() - t
    hero = cp.crop_overscan(full, spec, W, H)
    assert hero.shape == (H, W, 3) and np.isfinite(hero).all()
    Image.fromarray(tonemap(hero)).save(OUT / f"{P}hero720p.png")
    full_img = Image.fromarray(tonemap(full))
    draw = ImageDraw.Draw(full_img)
    x0, y0, x1, y1 = win["crop"]
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 210, 60),
                   width=3)
    full_img.save(OUT / f"{P}overscan_full.png")
    print(f"hero {W}x{H} from {win['width']}x{win['height']} "
          f"spp{SPP} in {hero_s:.1f}s", flush=True)

    # ---- ablations 320x180 ------------------------------------------
    aw, ah, aspp = 320, 180, 8
    ak = dict(eye=EYE, target=TGT, seed=19, max_depth=3, workers=3)
    panels = []
    pin = cp.render_camera(sc, cp.CameraSpec(fov_deg=34), aw, ah,
                           spp=aspp, **ak)
    panels.append(("pinhole (no shift/DOF/overscan)", pin))
    shift_only = cp.render_camera(
        sc, cp.CameraSpec(fov_deg=34, shift_x=0.05, shift_y=0.10),
        aw, ah, spp=aspp, **ak)
    panels.append(("lens shift only x+0.05 y+0.10", shift_only))
    dof_only = cp.render_camera(
        sc, cp.CameraSpec(fov_deg=34, focus_distance=FOCUS, f_stop=1.0,
                          blades=6), aw, ah, spp=aspp, **ak)
    panels.append(("DOF only f/1.0 focus 4m hex", dof_only))
    both_spec = cp.CameraSpec(fov_deg=34, shift_x=0.05, shift_y=0.10,
                              focus_distance=FOCUS, f_stop=1.0, blades=6)
    both = cp.render_camera(sc, both_spec, aw, ah, spp=aspp, **ak)
    panels.append(("shift + DOF", both))
    f8 = cp.render_camera(
        sc, cp.CameraSpec(fov_deg=34, shift_x=0.05, shift_y=0.10,
                          focus_distance=FOCUS, f_stop=8.0, blades=6),
        aw, ah, spp=aspp, **ak)
    panels.append(("shift + DOF f/8 (near pinhole)", f8))
    over_spec = cp.CameraSpec(fov_deg=34, shift_x=0.05, shift_y=0.10,
                              focus_distance=FOCUS, f_stop=1.0, blades=6,
                              overscan=0.08)
    over = cp.render_camera(sc, over_spec, aw, ah, spp=aspp, **ak)
    over_crop = cp.crop_overscan(over, over_spec, aw, ah)
    panels.append(("overscan full (box = 320x180 window)", over))

    # ---- ground truths ----------------------------------------------
    # shift: hero-sphere centroid moves by exactly shift fraction
    # whole-frame translation by FFT cross-correlation (lens shift
    # is a pure frustum translation; edge content differs, peak wins)
    la = np.log1p(np.clip(pin, 0, None).mean(axis=2))
    lb = np.log1p(np.clip(shift_only, 0, None).mean(axis=2))
    corr = np.fft.irfft2(np.fft.rfft2(lb - lb.mean())
                         * np.conj(np.fft.rfft2(la - la.mean())),
                         s=la.shape)
    py_, px_ = np.unravel_index(int(np.argmax(corr)), corr.shape)
    shift_dx = int(px_ if px_ <= aw // 2 else px_ - aw)
    shift_dy = int(py_ if py_ <= ah // 2 else py_ - ah)
    # verticals parallel under shift (analytic projection)
    lo = cp.project(both_spec, (-1.6, 4.0, 0.0), aw, ah, eye=EYE, target=TGT)
    hi = cp.project(both_spec, (-1.6, 4.0, 3.4), aw, ah, eye=EYE, target=TGT)
    # overscan crop reproduces plain shift+DOF render, same seed
    crop_maxdiff = float(np.abs(over_crop - both).max())
    # DOF: focus region keeps gradient, foreground loses it
    focus_box = (142, 64, 208, 130)
    fg_box = (22, 4, 74, 56)
    g_focus_pin, g_focus_dof = grad_energy(pin, focus_box), \
        grad_energy(dof_only, focus_box)
    g_fg_pin, g_fg_dof = grad_energy(pin, fg_box), \
        grad_energy(dof_only, fg_box)
    g_fg_f8 = grad_energy(f8, fg_box)
    checks = {
        "hero_size_1280x720": bool(hero.shape == (720, 1280, 3))
        if not args.preview else bool(hero.shape == (H, W, 3)),
        "hero_finite": bool(np.isfinite(hero).all()),
        "overscan_full_size": [win["width"], win["height"]],
        "overscan_crop_box": list(win["crop"]),
        "overscan_crop_vs_plain_maxdiff": crop_maxdiff,
        "overscan_crop_exact": bool(crop_maxdiff < 1e-9),
        "shift_xcorr_delta_px": [round(shift_dx, 2), round(shift_dy, 2)],
        "shift_expected_px": [-0.05 * aw, 0.10 * ah],
        "shift_ok": bool(abs(shift_dx + 0.05 * aw) < 5
                         and abs(shift_dy - 0.10 * ah) < 5),
        "vertical_column_px_drift": abs(hi["px"] - lo["px"]),
        "verticals_parallel": bool(abs(hi["px"] - lo["px"]) < 1e-9),
        "dof_focus_grad_ratio": round(g_focus_dof / g_focus_pin, 3),
        "dof_fg_grad_ratio": round(g_fg_dof / g_fg_pin, 3),
        "dof_ok": bool(g_focus_dof > 0.55 * g_focus_pin
                       and g_fg_dof < 0.8 * g_fg_pin),
        "f8_fg_grad_ratio_vs_f14": round(g_fg_f8 / g_fg_dof, 3),
        "aperture_diameter_m": round(cp.aperture_diameter(spec), 5),
        "hero_unique_colours": int(len(np.unique(
            tonemap(hero).reshape(-1, 3), axis=0))),
        "hero_mean_luminance": round(float(hero.mean()), 4),
    }
    assert checks["overscan_crop_exact"] and checks["shift_ok"] \
        and checks["verticals_parallel"] and checks["dof_ok"], checks

    # ---- contact sheet ----------------------------------------------
    cell_w, label_h = 480, 24
    rows = []
    for label, img in panels:
        tile = Image.fromarray(tonemap(img))
        scale = cell_w / tile.width
        tile = tile.resize((cell_w, int(tile.height * scale)))
        if "overscan full" in label:
            d = ImageDraw.Draw(tile)
            ow = cp.overscan_window(over_spec, aw, ah)
            bx = [c * scale for c in ow["crop"]]
            d.rectangle([bx[0], bx[1], bx[2] - 1, bx[3] - 1],
                        outline=(255, 210, 60), width=2)
        rows.append((label, tile))
    sheet_h = sum(t.height + label_h for _, t in rows[:3])
    sheet = Image.new("RGB", (cell_w * 2, sheet_h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, tile) in enumerate(rows):
        x = (i % 2) * cell_w
        y = sum(t.height + label_h for _, t in rows[:i // 2 * 2]) \
            if i >= 2 else 0
        # simpler: fixed row offsets from first column heights
        y = sum(rows[j][1].height + label_h for j in range(0, i - i % 2, 2))
        draw.text((x + 8, y + 5), label, fill=(235, 235, 235))
        sheet.paste(tile, (x, y + label_h))
    sheet.save(OUT / f"{P}contact.png")

    wall_s = time.perf_counter() - t0
    finished = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    freeze = finished.replace(hour=8, minute=0, second=0, microsecond=0)
    if freeze <= started:
        freeze += timedelta(days=1)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    budget = {"hero_s": round(hero_s, 1), "wall_s": round(wall_s, 1),
              "peak_rss_mib": round(rss_mib, 1),
              "hero_budget_s": BUDGET_HERO_S, "wall_budget_s": BUDGET_WALL_S,
              "rss_budget_mib": BUDGET_RSS_MIB,
              "within_budget": bool(hero_s <= BUDGET_HERO_S
                                    and wall_s <= BUDGET_WALL_S
                                    and rss_mib <= BUDGET_RSS_MIB),
              "preview": bool(args.preview)}
    if not args.preview:
        assert budget["within_budget"], budget
    report = {
        "wave": "wave19", "agent": "A02",
        "feature": "camera DOF + lens shift + overscan in render_camera",
        "spec": {"fov_deg": 34, "shift_x": 0.05, "shift_y": 0.10,
                 "focus_distance_m": FOCUS, "f_stop": 1.0, "blades": 6,
                 "overscan": 0.08,
                 "aperture_diameter_m": cp.aperture_diameter(spec)},
        "hero": {"window": [W, H], "spp": SPP, "workers": 3,
                 "max_depth": 3, "file": f"{P}hero720p.png",
                 "overscan_full_file": f"{P}overscan_full.png",
                 "contact_file": f"{P}contact.png"},
        "checks": checks, "budget": budget,
        "started_ist": started.isoformat(),
        "finished_ist": finished.isoformat(),
        "finished_before_0800_ist": bool(finished < freeze),
        "freeze_0800_ist": freeze.isoformat(),
        "limits": [
            "DOF is aperture-sampled: spp8 bokeh still shows sampling "
            "grain; no denoiser applied (would smear the hex discs)",
            "pathtrace Python estimator (no Rust camera slots for "
            "shift/DOF/overscan yet); workers=3 row strips",
            "overscan pad rounds to whole pixels (102x58 at 720p)",
        ],
        "describe": cp.describe(),
    }
    (OUT / f"{P}proof.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"checks": checks, "budget": budget}, indent=2))
    print(f"wrote {P}hero720p.png {W}x{H}, contact {sheet.size}, "
          f"wall {wall_s:.1f}s, before08={finished < freeze}")


if __name__ == "__main__":
    main()
