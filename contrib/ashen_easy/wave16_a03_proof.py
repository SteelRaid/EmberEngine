"""Wave16 A03 proof: HDRI IBL + Kelvin/watt lights, unseen hero, 720p GL.

Scene (new, not a prior proof): "chrome orrery atrium" -- chrome orb in
two tilted gold rings, roughness-gradient metal sphere row (lookdev
style), copper/gold/silver spheres, columns, cones, vases, back wall
for kelvin light pools, stepped plinth, dark ground. World is a custom
HDRI (warm softbox + cool window + sun disc emitters over a gradient)
written to proof/wave16_a03_world.hdr and loaded back through
hdri_world(path) so the file path is exercised, not just arrays.
Rig: 6 Blender-unit lights (sun 5600K 1.0 W/m2, area 2700K 90 W,
spot 3200K 16 W, point 1900K 30 W, point 7500K 45 W, area 4500K
70 W) with shadow atlas (14/16 tiles) + SH/GGX IBL + HDRI background.

On/off proof in one installed program (uniform toggles, same scene):
hero (IBL+lights) vs IBL-off vs lights-off vs both-off, plus all-6500K
kelvin swap and double-power variants. Every toggle must move pixels.

PREDECLARED BUDGET (declared here before running, asserted below):
  HDRI bake (SH + 6-level GGX prefilter, 64 samples/texel) <= 20 s
  hero frame median (of 3, 1280x720, samples=4, llvmpipe)  <= 8 s
  total wall (bake + 7 frames + contact sheet)             <= 240 s
  peak RSS (ru_maxrss / VmHWM)                             <= 800 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 python contrib/ashen_easy/wave16_a03_proof.py
(needs moderngl; see contrib/linux/linux-requirements.txt)
"""
import json
import math
import resource
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_core.output import save_png
from ashen_core.renderer import Renderer
from ashen_core.scene import Camera
from ashen_easy import wave16_a03_hdri_kelvin as w16
from ashen_easy.scene_easy import EasyScene
from ashen_easy.textures import EnvironmentTexture

W, H = 1280, 720
BUDGET_BAKE_S = 20.0
BUDGET_HERO_MEDIAN_S = 8.0
BUDGET_WALL_S = 240.0
BUDGET_RSS_MIB = 800.0
OUT = HERE / "proof"
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
IST = timezone(timedelta(hours=5, minutes=30))


def build_world():
    """Custom HDRI -> .hdr file -> loaded back (real file path)."""
    world = w16.make_hdri(
        emitters=[
            {"azimuth_deg": 210, "elevation_deg": 55, "kelvin": 2700,
             "power": 14, "angle_deg": 18, "softness": 0.8},     # softbox
            {"azimuth_deg": 20, "elevation_deg": 35, "kelvin": 7500,
             "power": 10, "angle_deg": 14, "softness": 0.7},     # window
            {"azimuth_deg": 300, "elevation_deg": 60, "kelvin": 5600,
             "power": 40, "angle_deg": 4, "softness": 0.3},      # sun disc
            {"azimuth_deg": 90, "elevation_deg": -45, "kelvin": 3200,
             "power": 3, "angle_deg": 30, "softness": 0.9},      # bounce
        ],
        sky=(0.03, 0.09, 0.26), horizon=(0.88, 0.44, 0.20),
        ground=(0.14, 0.11, 0.09), name="orrery_atrium")
    hdr_path = OUT / "wave16_a03_world.hdr"
    env = world.env
    EnvironmentTexture(env.shape[1], env.shape[0],
                       [tuple(px) for px in env.reshape(-1, 3)],
                       name=world.name).save_hdr(str(hdr_path))
    loaded = w16.hdri_world(str(hdr_path), strength=0.55, rotation_deg=25,
                            background_strength=0.95,
                            name="orrery_atrium")
    return loaded, hdr_path


def build_scene():
    easy = EasyScene(lighting="dramatic", ground="#262a31", ground_size=60,
                     camera="hero", target=(0, 0, 1.2), distance=11)
    easy.box(size=(11.5, 0.3, 4.2), at=(0, 3.7, 0), color="#7e858f",
             material="matte")                                # back wall
    easy.box(size=(8.4, 5.2, 0.32), at=(0, 0.7, 0), color="#565d66")
    easy.box(size=(6.8, 4.0, 0.32), at=(0, 0.8, 0.32), color="#9aa1a9")
    # chrome orb + tilted gold rings (hero centre)
    easy.cylinder(radius=0.34, height=1.15, at=(0, 0.7, 0.64),
                  material="silver")
    easy.sphere(radius=0.85, sides=64, at=(0, 0.7, 1.72), color="#f2f4f6",
                material={"color": "#f2f4f6", "roughness": 0.03,
                          "metallic": 1.0})
    easy.torus(radius=1.45, tube=0.07, at=(0, 0.7, 2.45), rotate=(68, 0, 18),
               material="gold")
    easy.torus(radius=1.75, tube=0.05, at=(0, 0.7, 2.45), rotate=(102, 0, -24),
               material="copper")
    for x in (-4.6, -3.1, 3.1, 4.6):                          # columns
        easy.column(radius=0.30, sides=40, height=3.4, at=(x, 2.7, 0),
                    color="white")
    easy.cone(radius=0.8, height=2.3, sides=56, at=(-3.9, -0.4, 0),
              color="white", material="plastic")
    easy.cone(radius=0.8, height=2.3, sides=56, at=(3.9, -0.4, 0),
              color="white", material="plastic")
    easy.vase(radius=0.4, height=1.3, sides=48, at=(-5.2, -1.6, 0),
              color="white", material="glossy")
    easy.vase(radius=0.4, height=1.3, sides=48, at=(5.2, -1.6, 0),
              color="white", material="glossy")
    for x, mat in ((-2.6, "copper"), (2.6, "gold")):          # flank spheres
        easy.box(size=(0.66, 0.66, 0.85), at=(x, -1.5, 0), color="grey")
        easy.sphere(radius=0.52, sides=56, at=(x, -1.5, 0.85),
                    color="white", material=mat)
    # roughness-gradient metal row (IBL prefilter made visible)
    for i, rough in enumerate((0.05, 0.25, 0.45, 0.65, 0.9)):
        x = -1.6 + 0.8 * i
        easy.box(size=(0.5, 0.5, 0.5), at=(x, -2.7, 0), color="grey")
        easy.sphere(radius=0.34, sides=48, at=(x, -2.7, 0.5),
                    color="#d8dbe0",
                    material={"color": "#d8dbe0", "roughness": rough,
                              "metallic": 0.95})
    scene, _cam = easy.build()
    scene.ambient = 0.22
    scene.zenith = (0.10, 0.17, 0.30)
    scene.horizon = (0.45, 0.42, 0.38)
    scene.fog = 0.0
    camera = Camera.look_at((0.0, -9.4, 3.9), (0.0, 0.5, 1.5), fov=44)
    return scene, camera


def rig(kelvin_override=None, power_scale=1.0):
    def k(default):
        return kelvin_override if kelvin_override else default
    sun_dir = (math.cos(math.radians(300)) * math.cos(math.radians(60)),
               math.sin(math.radians(300)) * math.cos(math.radians(60)),
               math.sin(math.radians(60)))
    return [
        w16.kelvin_light("sun", name="sun_5600k", kelvin=k(5600),
                         power=1.0 * power_scale, direction=sun_dir),
        w16.kelvin_light("area", name="key_softbox_2700k", kelvin=k(2700),
                         power=90 * power_scale, at=(-4.2, -3.0, 4.6),
                         target=(0, 0.4, 1.0), size=(3.0, 1.6)),
        w16.kelvin_light("spot", name="spot_3200k", kelvin=k(3200),
                         power=16 * power_scale, at=(4.6, -2.6, 5.0),
                         target=(0.6, 0.2, 0.8), cone_deg=42, blend=0.5,
                         radius=0.12),
        w16.kelvin_light("point", name="candle_1900k", kelvin=k(1900),
                         power=30 * power_scale, at=(-2.6, -2.9, 1.25),
                         radius=0.08),
        w16.kelvin_light("point", name="cool_7500k", kelvin=k(7500),
                         power=45 * power_scale, at=(3.1, 2.4, 2.6),
                         radius=0.15),
        w16.kelvin_light("area", name="top_4500k", kelvin=k(4500),
                         power=70 * power_scale, at=(0, 1.2, 6.2),
                         target=(0, 0.4, 0.8), size=(2.6, 2.6),
                         cast_shadow=False),
    ]


def frame_stats(img):
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(v), 1) for v in img.reshape(-1, 3).mean(0)],
        "clipped_frac": round(float((img.max(axis=2) >= 254).mean()), 4),
        "black_frac": round(float((img.max(axis=2) <= 4).mean()), 4),
    }


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_px_gt8": int((d.max(axis=2) > 8).sum()),
            "mean_abs_diff": round(float(d.mean()), 2)}


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(mib, 1)


def main():
    OUT.mkdir(exist_ok=True)
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()
    world, hdr_path = build_world()
    t0 = time.perf_counter()
    baked = world.bake()
    bake_s = time.perf_counter() - t0
    scene, camera = build_scene()
    lights = rig()

    with Renderer(width=W, height=H, shadow_size=1536, samples=4) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        with w16.install(renderer, world, lights, shadows=True) as handle:
            hero = handle.render(scene, camera)          # warmup + hero
            atlas_stats = dict(handle.stats)
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                hero = handle.render(scene, camera)
                times.append((time.perf_counter() - t0) * 1000)
            handle.set_ibl(False)
            ibl_off = handle.render(scene, camera)
            handle.set_ibl(True).set_lights_enabled(False)
            lights_off = handle.render(scene, camera)
            handle.set_ibl(False)
            both_off = handle.render(scene, camera)
            handle.set_ibl(True).set_lights_enabled(True)
            handle.set_lights(rig(kelvin_override=6500))
            kelvin_6500 = handle.render(scene, camera)
            handle.set_lights(rig(power_scale=2.0))
            power_double = handle.render(scene, camera)
            handle.set_lights(lights)
    finished_ist = datetime.now(IST)

    save_png(str(OUT / "wave16_a03_hero_720p.png"), hero)
    save_png(str(OUT / "wave16_a03_ibl_off_720p.png"), ibl_off)
    save_png(str(OUT / "wave16_a03_lights_off_720p.png"), lights_off)
    panels = [("HERO: HDRI IBL + KELVIN/WATT LIGHTS", hero),
              ("IBL OFF (lights + stock ambient/sky)", ibl_off),
              ("LIGHTS OFF (HDRI IBL only)", lights_off),
              ("ALL 6500K (kelvin swap, same watts)", kelvin_6500)]
    sheet = Image.new("RGB", (1280, 2 * (360 + 30)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(panels):
        x0, y0 = (i % 2) * 640, (i // 2) * 390
        sheet.paste(Image.fromarray(img).resize((640, 360)), (x0, y0))
        draw.text((x0 + 8, y0 + 364), label, font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / "wave16_a03_contact.png")

    hero_stats = frame_stats(hero)
    d_ibl = diff_stats(hero, ibl_off)
    d_lights = diff_stats(hero, lights_off)
    d_both = diff_stats(hero, both_off)
    d_kelvin = diff_stats(hero, kelvin_6500)
    sky_diff = float(np.abs(hero[:70].astype(int)
                            - ibl_off[:70].astype(int)).mean())
    rb_hero = hero_stats["mean_rgb"][0] / max(hero_stats["mean_rgb"][2], 1)
    k_stats = frame_stats(kelvin_6500)
    rb_6500 = k_stats["mean_rgb"][0] / max(k_stats["mean_rgb"][2], 1)
    hero_median_s = statistics.median(times) / 1000.0
    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    freeze_ok = finished_ist.hour < 8 or started_ist.hour >= 8
    checks = {
        "hero_1280x720": hero.shape == (H, W, 3),
        "hero_rich_not_black": hero_stats["unique_colours"] > 15000
            and hero_stats["black_frac"] < 0.05,
        "hero_not_blown_out": hero_stats["clipped_frac"] < 0.08,
        "ibl_on_off_moves_pixels": d_ibl["changed_px_gt8"] > 30000
            and d_ibl["mean_abs_diff"] > 2.0,
        "lights_on_off_moves_pixels": d_lights["changed_px_gt8"] > 30000
            and d_lights["mean_abs_diff"] > 2.0,
        "both_off_differs_and_darker":
            d_both["changed_px_gt8"] > 30000
            and float(both_off.mean()) < float(hero.mean()) - 3,
        "hdri_background_visible_sky_rows": sky_diff > 3.0,
        "kelvin_swap_moves_pixels_and_cools": d_kelvin["changed_px_gt8"] > 20000
            and rb_6500 < rb_hero,
        "double_power_brightens": float(power_double.mean())
            > float(hero.mean()) + 2,
        "atlas_14_of_16_no_dropped": atlas_stats.get("tiles_used") == 14
            and atlas_stats.get("dropped") == [],
        "hdri_hdr_roundtrip_peak": baked.stats["peak_radiance"] > 10,
        "irradiance_up_gt_down":
            baked.stats["irradiance_up"][0] > baked.stats["irradiance_down"][0],
        "bake_within_budget": bake_s <= BUDGET_BAKE_S,
        "hero_median_within_budget": hero_median_s <= BUDGET_HERO_MEDIAN_S,
        "wall_within_budget": wall_s <= BUDGET_WALL_S,
        "peak_rss_within_budget": rss_mib <= BUDGET_RSS_MIB,
        "freeze_heavy_before_0800_ist": bool(freeze_ok),
    }
    report = {
        "wave": "wave16 A03 HDRI IBL + kelvin/power lights",
        "scene": "unseen chrome orrery atrium: chrome orb, 2 tilted "
                 "gold/copper rings, roughness-gradient metal row x5, "
                 "copper/gold flank spheres, 4 columns, 2 cones, 2 vases, "
                 "back wall, stepped plinth, dark ground",
        "world": world.to_dict(),
        "world_hdr_file": str(hdr_path),
        "bake": baked.stats,
        "lights": w16.power_report(lights),
        "atlas": {k: atlas_stats.get(k) for k in
                  ("tiles_used", "capacity", "shadow_lights", "dropped",
                   "caster_vertices", "atlas_ms")},
        "budget_predeclared": {
            "bake_s_max": BUDGET_BAKE_S,
            "hero_median_s_max": BUDGET_HERO_MEDIAN_S,
            "wall_s_max": BUDGET_WALL_S, "peak_rss_mib_max": BUDGET_RSS_MIB,
            "freeze_heavy_before": "08:00 IST"},
        "measured": {
            "bake_s": round(bake_s, 2),
            "hero_frame_ms_median_of_3": round(statistics.median(times), 1),
            "hero_frame_ms_all": [round(t, 1) for t in times],
            "wall_s": round(wall_s, 1), "peak_rss_mib": rss_mib,
            "started_ist": started_ist.isoformat(timespec="seconds"),
            "finished_ist": finished_ist.isoformat(timespec="seconds")},
        "hero": hero_stats,
        "ibl_off": frame_stats(ibl_off),
        "lights_off": frame_stats(lights_off),
        "both_off": frame_stats(both_off),
        "kelvin_6500": k_stats,
        "diff_hero_vs_ibl_off": d_ibl,
        "diff_hero_vs_lights_off": d_lights,
        "diff_hero_vs_both_off": d_both,
        "diff_hero_vs_kelvin_6500": d_kelvin,
        "sky_rows_mean_abs_diff_ibl": round(sky_diff, 2),
        "mean_r_over_b": {"hero": round(rb_hero, 3),
                          "kelvin_6500": round(rb_6500, 3)},
        "power_double_mean": round(float(power_double.mean()), 2),
        "hero_mean": round(float(hero.mean()), 2),
        "objects_in_scene": len(scene.objects),
        "device": device,
        "honest_limits": [
            "one world HDRI, no probes/occlusion (AO term only)",
            "equirect prefilter atlas: pole pinch + seam clamp, not cubemap",
            "HDRI background not ray-traced (no refraction of env)",
            "EXR env files unsupported (textures.py limit)",
            "kelvin colour max-normalised, not absolute spectral radiance",
            "wave16 carries its own IBL+multilight patch; multilight.py "
            "patch re-synced to surface.frag in wave18"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave16_a03_proof.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
