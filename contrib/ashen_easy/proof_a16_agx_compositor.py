"""A16 hero proof: AgX view transform + compositor grade, >=720p.

Wave13 near-miss was "A16 AgX (colour patches/OCIO, no hero grade on a
good input)". This closes that leg on a good input: the wave12 PBR hero
scene (stone normal/AO maps, transmission glass, emissive core/ring/bars,
alpha blend/mask, metal/dielectric row) under a 5-light rig, rendered
through the main GL path at 1280x720 three ways, same scene/camera:

  multilight_stock  multilight + Core baked exp/gamma tonemap (AgX OFF)
  agx               multilight + AgX GLSL (color_management.patch_agx_fragment)
  agx_compositor    agx frame -> compositor chain: glare bloom ->
                    color_balance -> rgb_curves -> vignette

PREDECLARED BUDGET (declared here before running, asserted below):
  wall time for all 3 renders + compositor chain <= 90 s (llvmpipe)
  peak RSS (ru_maxrss / VmHWM)                    <= 800 MiB

Writes proof/a16_agx_compositor{,_agx,_stock,_contact}.png + .json.
Run: xvfb-run -a python3 proof_a16_agx_compositor.py
Honest limits: AgX covers surface radiance; sky/fog/transmission/mirror
blend stay display-referred as stock (color_management header). The
compositor chain grades the display-referred AgX frame (as Blender's
compositor grades scene-linear before the view transform would be
ideal; here the GL path has no linear framebuffer export, so the chain
is post-AgX -- stated, not hidden).
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE))
# Camera/Renderer imported lazily in main(): Renderer needs moderngl,
# but the grade-chain helpers (and their tests) need no GL.

import color_management as cm  # noqa: E402
import compositor as comp_mod  # noqa: E402
import multilight as ml  # noqa: E402
# proof_wave12_hero also imported lazily in main() (it pulls Renderer).

OUT = HERE / "proof"
WIDTH, HEIGHT = 1280, 720
BUDGET_WALL_S = 90.0
BUDGET_RSS_MIB = 800.0


def peak_rss_mib():
    # ru_maxrss is KiB on Linux; VmHWM cross-check when available.
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(mib, 1)


def grade_chain():
    """The A16 compositor chain (also unit-tested on synthetic input)."""
    return [
        comp_mod.glare(glare_type="bloom", strength=0.55, radius=18,
                       threshold=0.72, soft_knee=0.25, mode="screen"),
        comp_mod.color_balance(temperature=0.25, saturation=1.08,
                               contrast=1.04),
        comp_mod.rgb_curves(master=[(0.0, 0.0), (0.25, 0.23),
                                    (0.75, 0.78), (1.0, 1.0)]),
        comp_mod.vignette(strength=0.42, radius=0.55, softness=0.5),
    ]


def apply_grade(frame_uint8):
    img = frame_uint8.astype(np.float64) / 255.0
    out = comp_mod.comp(img, grade_chain(), clamp=True)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def main():
    from ashen_core import Camera, Renderer
    from proof_wave12_hero import hero_scene, rig, stats
    OUT.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    scene, lights = hero_scene(), rig()
    camera = Camera.look_at((4.4, -7.4, 3.7), (0, 0.8, 1.8), fov=42)
    _, stock_frag = ml.stock_shaders()
    agx_frag = cm.patch_agx_fragment(stock_frag)
    frames, times = {}, {}
    with Renderer(WIDTH, HEIGHT, shadow_size=1536, samples=4) as renderer:
        # Warmup: a multilight render as the first render in a fresh
        # context returns sky-only (observed 112 colours, no geometry);
        # a stock Core render first (wave12 order) fixes it. Discarded,
        # but its time/RSS still count toward the budget below.
        renderer.render(scene, camera)
        for name, frag in (("multilight_stock", stock_frag),
                           ("agx", agx_frag)):
            t0 = time.perf_counter()
            with ml.install_multilight(renderer, lights,
                                       fragment_shader=frag):
                frames[name] = renderer.render(scene, camera)
            times[name] = round((time.perf_counter() - t0) * 1000)
        device = {k: str(v) for k, v in renderer.device.items()}
    t0 = time.perf_counter()
    frames["agx_compositor"] = apply_grade(frames["agx"])
    times["compositor_chain"] = round((time.perf_counter() - t0) * 1000)
    wall_s = round(time.perf_counter() - t_start, 2)
    rss_mib = peak_rss_mib()

    Image.fromarray(frames["multilight_stock"]).save(
        OUT / "a16_agx_compositor_stock.png")
    Image.fromarray(frames["agx"]).save(OUT / "a16_agx_compositor_agx.png")
    Image.fromarray(frames["agx_compositor"]).save(
        OUT / "a16_agx_compositor.png")
    # Labelled contact sheet: AgX off | AgX on | AgX + compositor.
    panels = [("MULTILIGHT stock tonemap (AgX OFF)", "multilight_stock"),
              ("AgX ON", "agx"),
              ("AgX + COMPOSITOR glare/balance/curves/vignette",
               "agx_compositor")]
    pw, ph, label_h = 640, 360, 26
    sheet = Image.new("RGB", (pw * 3, ph + label_h), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, (label, key) in enumerate(panels):
        sheet.paste(Image.fromarray(frames[key]).resize((pw, ph)),
                    (i * pw, label_h))
        draw.text((i * pw + 8, 5), label, fill=(255, 255, 255), font=font)
    sheet.save(OUT / "a16_agx_compositor_contact.png")

    stock = frames["multilight_stock"].astype(float)
    agx = frames["agx"].astype(float)
    graded = frames["agx_compositor"].astype(float)
    bright = stock.max(axis=2) > 200
    sat = lambda img: float((img.max(axis=2) - img.min(axis=2))[bright].mean()) \
        if bright.any() else float("nan")
    corner = lambda img: float(np.concatenate([
        img[:60, :107].reshape(-1, 3), img[:60, -107:].reshape(-1, 3),
        img[-60:, :107].reshape(-1, 3),
        img[-60:, -107:].reshape(-1, 3)]).mean())
    centre = lambda img: float(img[293:427, 540:740].mean())
    checks = {
        "all_1280x720_ge_720p": all(
            f.shape == (HEIGHT, WIDTH, 3) for f in frames.values()),
        "agx_changes_frame": float(np.abs(agx - stock).mean()) > 3,
        "agx_highlight_desaturates": sat(agx) < sat(stock),
        "agx_highlight_desat_cpu": min(cm.agx((8.0, 0.5, 0.1))) > 0.5
        and (max(cm.agx((8.0, 0.5, 0.1)))
             - min(cm.agx((8.0, 0.5, 0.1)))) < 0.4,
        "cpu_agx_mid_grey": abs(cm.agx((0.18, 0.18, 0.18))[0] - 0.497) < 0.01,
        "compositor_changes_frame": float(np.abs(graded - agx).mean()) > 1,
        "vignette_darkens_corners": corner(graded) < corner(agx) - 3,
        "centre_not_crushed": centre(graded) > centre(agx) * 0.8,
        "graded_rich_not_black":
            stats(frames["agx_compositor"])["unique_colours"] > 15000
            and stats(frames["agx_compositor"])["black_frac"] < 0.05,
        "graded_clipped_low":
            stats(frames["agx_compositor"])["clipped_frac"] < 0.02,
        "wall_within_budget": wall_s <= BUDGET_WALL_S,
        "rss_within_budget": rss_mib <= BUDGET_RSS_MIB,
    }
    report = {
        "a16": "passes/compositor/colour: AgX hero grade + compositor chain",
        "scene": "wave12 PBR hero (normal/AO stone, transmission glass, "
                 "emissive, alpha blend/mask) + metal/dielectric row, "
                 "5-light rig (sun/point/spot/area/point)",
        "size": [WIDTH, HEIGHT],
        "budget_predeclared": {"wall_s_max": BUDGET_WALL_S,
                               "peak_rss_mib_max": BUDGET_RSS_MIB},
        "measured": {"wall_s": wall_s, "peak_rss_mib": rss_mib,
                     "stage_ms": times},
        "device": device,
        "frames": {k: stats(v) for k, v in frames.items()},
        "mean_abs_diff": {
            "agx_vs_stock": round(float(np.abs(agx - stock).mean()), 2),
            "compositor_vs_agx": round(float(np.abs(graded - agx).mean()), 2)},
        "bright_saturation": {"stock": round(sat(stock), 1),
                              "agx": round(sat(agx), 1),
                              "graded": round(sat(graded), 1)},
        "corner_mean": {"agx": round(corner(agx), 1),
                        "graded": round(corner(graded), 1)},
        "centre_mean": {"agx": round(centre(agx), 1),
                        "graded": round(centre(graded), 1)},
        "compositor_chain": [n.to_dict()["type"] for n in grade_chain()],
        "limits": "AgX = surface radiance only (sky/fog/transmission/mirror "
                  "display-referred as stock); compositor grades post-AgX "
                  "frame (no linear framebuffer export in GL path)",
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "a16_agx_compositor.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
