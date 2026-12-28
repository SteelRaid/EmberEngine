"""Wave17 A03 sub2 proof: area shadows + volumetrics, unseen hero, 720p GL.

Scene (new, not a prior proof): "misty colonnade at dawn" -- two rows
of columns with architrave beams, central plinth with gold sphere,
flank cones/vases, back wall, stepped floor. A large warm area
softbox (3200K, 430 W, 3.4x2.0 m) sits back-left high so its light
rakes through the column gaps toward camera: PCSS soft shadows on the
floor and volumetric shafts in the mist must agree. Cool spot +
warm point + cool area fill (no shadow) + dawn HDRI IBL complete the
rig. Volume: density 0.045/m, height falloff 2.2 m, anisotropy 0.62,
patchy noise, bounded box, 16 march steps, shadow visibility every
2 steps from the same atlas as the surface.

On/off proof in one installed program (uniform toggles, same scene):
hero (volume+shadows) vs volume-off vs shadows-off vs both-off, plus
density x2.2, anisotropy -0.45, and a small-area variant (same watts,
0.35x0.35 m softbox) with volume on and off -- the small/large pair
isolates area-shadow penumbra softness. Every toggle must move pixels
in the expected direction.

PREDECLARED BUDGET (declared here before running, asserted below):
  HDRI bake (SH + 6-level GGX prefilter)                  <= 20 s
  hero frame median (of 3, 1280x720, samples=4, llvmpipe) <= 20 s
  total wall (bake + 10 frames + contact sheet)           <= 480 s
  peak RSS (ru_maxrss / VmHWM)                            <= 900 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 /tmp/ashen-venv/bin/python \
  contrib/ashen_easy/proof_wave17_a03vol.py
Smoke (640x360 hero only, /tmp): add --smoke
"""
import json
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
from ashen_easy import wave17_a03vol as w17
from ashen_easy.scene_easy import EasyScene
from ashen_easy.textures import EnvironmentTexture

W, H = 1280, 720
BUDGET_BAKE_S = 20.0
BUDGET_HERO_MEDIAN_S = 20.0
BUDGET_WALL_S = 480.0
BUDGET_RSS_MIB = 900.0
OUT = HERE / "proof"
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
IST = timezone(timedelta(hours=5, minutes=30))
VOLUME = w17.Volume(
    density=0.045, height=2.2, anisotropy=0.62, back_anisotropy=-0.35,
    back_weight=0.18, noise_amount=0.70, noise_scale=0.32,
    color=(0.92, 0.95, 1.0), absorption=(0.02, 0.02, 0.02),
    ambient=(0.04, 0.055, 0.09),
    bounds=((-8.0, -5.0, 0.0), (8.0, 6.5, 5.5)),
    steps=16, shadow_every=2)


def build_world():
    world = w16.make_hdri(
        emitters=[
            {"azimuth_deg": 235, "elevation_deg": 28, "kelvin": 3200,
             "power": 16, "angle_deg": 16, "softness": 0.85},   # dawn glow
            {"azimuth_deg": 40, "elevation_deg": 45, "kelvin": 7500,
             "power": 7, "angle_deg": 20, "softness": 0.8},     # cool sky
            {"azimuth_deg": 120, "elevation_deg": -40, "kelvin": 4500,
             "power": 2.5, "angle_deg": 32, "softness": 0.9},   # bounce
        ],
        sky=(0.05, 0.10, 0.24), horizon=(0.85, 0.48, 0.26),
        ground=(0.12, 0.10, 0.09), name="colonnade_dawn")
    hdr_path = OUT / "wave17_a03vol_world.hdr"
    env = world.env
    EnvironmentTexture(env.shape[1], env.shape[0],
                       [tuple(px) for px in env.reshape(-1, 3)],
                       name=world.name).save_hdr(str(hdr_path))
    loaded = w16.hdri_world(str(hdr_path), strength=0.35, rotation_deg=15,
                            background_strength=0.9, name="colonnade_dawn")
    return loaded, hdr_path


def build_scene():
    easy = EasyScene(lighting="dramatic", ground="#23262c", ground_size=60,
                     camera="hero", target=(0, 0.8, 1.4), distance=11)
    easy.box(size=(13.0, 0.3, 5.6), at=(0, 4.6, 0), color="#3f444b",
             material="matte")                                # back wall
    easy.box(size=(9.6, 6.4, 0.3), at=(0, 0.9, 0), color="#343941")
    easy.box(size=(8.0, 5.0, 0.3), at=(0, 0.9, 0.3), color="#565d66")
    # back colonnade (shaft casters) + architrave beam
    for x in (-4.8, -3.2, -1.6, 0.0, 1.6, 3.2, 4.8):
        easy.column(radius=0.30, sides=40, height=4.3, at=(x, 2.6, 0.45),
                    color="white")
    easy.box(size=(11.0, 0.7, 0.55), at=(0, 2.6, 4.75), color="#9aa1a9")
    # front partial row (near casters, framing)
    for x in (-5.4, 5.4):
        easy.column(radius=0.34, sides=40, height=4.6, at=(x, -1.8, 0),
                    color="white")
    easy.box(size=(1.6, 0.8, 0.5), at=(-5.4, -1.8, 4.6), color="#9aa1a9")
    easy.box(size=(1.6, 0.8, 0.5), at=(5.4, -1.8, 4.6), color="#9aa1a9")
    # central plinth + gold sphere + ring
    easy.cylinder(radius=0.42, height=1.2, at=(0, 0.6, 0.6),
                  material="silver")
    easy.sphere(radius=0.78, sides=64, at=(0, 0.6, 2.15), color="#d4af37",
                material={"color": "#d4af37", "roughness": 0.22,
                          "metallic": 1.0})
    easy.torus(radius=1.25, tube=0.06, at=(0, 0.6, 2.75), rotate=(72, 0, 14),
               material="copper")
    for x in (-3.4, 3.4):                                     # flank cones
        easy.cone(radius=0.75, height=2.4, sides=56, at=(x, -0.6, 0.45),
                  color="white", material="plastic")
    for x in (-2.2, 2.2):                                     # vases
        easy.vase(radius=0.38, height=1.25, sides=48, at=(x, -1.9, 0.3),
                  color="white", material="glossy")
    for x, mat in ((-4.4, "copper"), (4.4, "silver")):        # flank spheres
        easy.box(size=(0.62, 0.62, 0.8), at=(x, 0.9, 0.45), color="grey")
        easy.sphere(radius=0.48, sides=56, at=(x, 0.9, 1.7),
                    color="white", material=mat)
    scene, _cam = easy.build()
    scene.ambient = 0.12
    scene.zenith = (0.08, 0.14, 0.28)
    scene.horizon = (0.50, 0.38, 0.30)
    scene.fog = 0.0                       # wave17 volume replaces stock fog
    camera = Camera.look_at((0.0, -10.6, 3.7), (0.0, 0.9, 1.7), fov=44)
    return scene, camera


def rig(area_size=(3.4, 2.0)):
    return [
        w16.kelvin_light("area", name="dawn_softbox_3200k", kelvin=3200,
                         power=430, at=(-7.5, 4.0, 5.2),
                         target=(1.0, -1.0, 0.5), size=area_size),
        w16.kelvin_light("spot", name="cool_spot_6500k", kelvin=6500,
                         power=70, at=(5.5, -3.0, 6.5),
                         target=(0.5, 0.8, 1.0), cone_deg=46, blend=0.55,
                         radius=0.12),
        w16.kelvin_light("point", name="lantern_2400k", kelvin=2400,
                         power=18, at=(3.2, -2.6, 1.6), radius=0.09,
                         cast_shadow=False),
        w16.kelvin_light("area", name="fill_5600k", kelvin=5600,
                         power=25, at=(0, -6.5, 5.0),
                         target=(0, 0.8, 1.2), size=(4.0, 2.0),
                         cast_shadow=False),
    ]


def frame_stats(img):
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(v), 1) for v in img.reshape(-1, 3).mean(0)],
        "mean": round(float(img.mean()), 2),
        "std": round(float(img.std()), 2),
        "clipped_frac": round(float((img.max(axis=2) >= 254).mean()), 4),
        "black_frac": round(float((img.max(axis=2) <= 4).mean()), 4),
    }


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_px_gt8": int((d.max(axis=2) > 8).sum()),
            "mean_abs_diff": round(float(d.mean()), 2)}


def region_mean(img, x0, x1, y0, y1):
    return round(float(img[y0:y1, x0:x1].mean()), 2)


def edge_energy(img, x0, x1, y0, y1):
    """Mean gradient magnitude in a crop (shadow-edge sharpness proxy)."""
    crop = img[y0:y1, x0:x1].astype(float).mean(axis=2)
    gx = np.abs(np.diff(crop, axis=1))
    gy = np.abs(np.diff(crop, axis=0))
    return round(float(gx.mean() + gy.mean()), 3)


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
    smoke = "--smoke" in sys.argv
    OUT.mkdir(exist_ok=True)
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()
    world, hdr_path = build_world()
    t0 = time.perf_counter()
    baked = world.bake()
    bake_s = time.perf_counter() - t0
    scene, camera = build_scene()
    lights = rig()
    width, height = (640, 360) if smoke else (W, H)

    with Renderer(width=width, height=height, shadow_size=1536,
                  samples=4) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        with w17.install(renderer, world, lights, volume=VOLUME,
                         shadows=True) as handle:
            hero = handle.render(scene, camera)          # warmup + hero
            atlas_stats = dict(handle.stats)
            if smoke:
                save_png("/tmp/wave17_a03vol_smoke.png", hero)
                print("smoke", hero.shape, frame_stats(hero),
                      "atlas", atlas_stats)
                return
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                hero = handle.render(scene, camera)
                times.append((time.perf_counter() - t0) * 1000)
            handle.set_volume(False)
            vol_off = handle.render(scene, camera)
            handle.set_volume(True).set_shadows(False)
            shadows_off = handle.render(scene, camera)
            handle.set_volume(False)
            both_off = handle.render(scene, camera)
            handle.set_volume(True).set_shadows(True)
            handle.set_density(VOLUME.density * 2.2)
            density_x2 = handle.render(scene, camera)
            handle.set_density(VOLUME.density).set_anisotropy(-0.45)
            aniso_back = handle.render(scene, camera)
            handle.set_anisotropy(VOLUME.anisotropy)
            handle.set_lights(rig(area_size=(0.35, 0.35)))
            small_area = handle.render(scene, camera)
            handle.set_volume(False)
            small_area_vol_off = handle.render(scene, camera)
            handle.set_volume(True).set_lights(lights)
    finished_ist = datetime.now(IST)

    save_png(str(OUT / "wave17_a03vol_hero_720p.png"), hero)
    save_png(str(OUT / "wave17_a03vol_volume_off_720p.png"), vol_off)
    save_png(str(OUT / "wave17_a03vol_shadows_off_720p.png"), shadows_off)
    panels = [("HERO: AREA PCSS SHADOWS + VOLUME", hero),
              ("VOLUME OFF (area shadows only)", vol_off),
              ("SHADOWS OFF (volume, no caster occlusion)", shadows_off),
              ("SMALL AREA 0.35m (same W, harder shadow)", small_area)]
    sheet = Image.new("RGB", (1280, 2 * (360 + 30)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(panels):
        x0, y0 = (i % 2) * 640, (i // 2) * 390
        sheet.paste(Image.fromarray(img).resize((640, 360)), (x0, y0))
        draw.text((x0 + 8, y0 + 364), label, font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / "wave17_a03vol_contact.png")

    hero_stats = frame_stats(hero)
    d_vol = diff_stats(hero, vol_off)
    d_shadow = diff_stats(hero, shadows_off)
    d_both = diff_stats(hero, both_off)
    d_density = diff_stats(hero, density_x2)
    d_aniso = diff_stats(hero, aniso_back)
    d_small = diff_stats(hero, small_area)
    # Shaft region: upper-left/centre where softbox rakes through gaps.
    shaft = dict(x0=120, x1=760, y0=60, y1=420)
    # Floor shadow region: lower centre where column shadows land.
    floor = dict(x0=300, x1=980, y0=470, y1=700)
    metrics = {
        "shaft_mean": {name: region_mean(img, **shaft) for name, img in
                       (("hero", hero), ("vol_off", vol_off),
                        ("shadows_off", shadows_off),
                        ("density_x2", density_x2),
                        ("aniso_back", aniso_back))},
        "floor_mean": {name: region_mean(img, **floor) for name, img in
                       (("hero", hero), ("vol_off", vol_off),
                        ("shadows_off", shadows_off),
                        ("both_off", both_off))},
        "floor_edge_energy_vol_off": {
            "large_area_3.4m": edge_energy(vol_off, **floor),
            "small_area_0.35m": edge_energy(small_area_vol_off, **floor)},
        "std": {name: frame_stats(img)["std"] for name, img in
                (("hero", hero), ("vol_off", vol_off),
                 ("density_x2", density_x2))},
    }
    hero_median_s = statistics.median(times) / 1000.0
    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    freeze_ok = finished_ist.hour < 8 or started_ist.hour >= 8
    checks = {
        "hero_1280x720": hero.shape == (H, W, 3),
        "hero_rich_not_black": hero_stats["unique_colours"] > 12000
            and hero_stats["black_frac"] < 0.08,
        "hero_not_blown_out": hero_stats["clipped_frac"] < 0.08,
        "volume_on_off_moves_pixels": d_vol["changed_px_gt8"] > 40000
            and d_vol["mean_abs_diff"] > 1.5,
        "volume_brightens_shaft_region":
            metrics["shaft_mean"]["hero"]
            > metrics["shaft_mean"]["vol_off"] + 2.0,
        "volume_reduces_contrast":
            metrics["std"]["hero"] < metrics["std"]["vol_off"],
        "shadows_on_off_moves_pixels": d_shadow["changed_px_gt8"] > 20000
            and d_shadow["mean_abs_diff"] > 1.0,
        "shadows_off_brightens_floor_and_shaft":
            metrics["floor_mean"]["shadows_off"]
            > metrics["floor_mean"]["hero"] + 1.0
            and metrics["shaft_mean"]["shadows_off"]
            > metrics["shaft_mean"]["hero"],
        "both_off_differs": d_both["changed_px_gt8"] > 40000,
        "density_x2_moves_and_thickens": d_density["changed_px_gt8"] > 30000
            and metrics["shaft_mean"]["density_x2"]
            > metrics["shaft_mean"]["hero"] + 2.0,
        "anisotropy_forward_brighter_toward_softbox":
            d_aniso["changed_px_gt8"] > 20000
            and metrics["shaft_mean"]["hero"]
            > metrics["shaft_mean"]["aniso_back"] + 1.0,
        "small_area_same_watts_moves_pixels":
            d_small["changed_px_gt8"] > 15000,
        "large_area_shadow_softer_than_small":
            metrics["floor_edge_energy_vol_off"]["large_area_3.4m"]
            < metrics["floor_edge_energy_vol_off"]["small_area_0.35m"],
        "atlas_no_dropped": atlas_stats.get("dropped") == []
            and atlas_stats.get("tiles_used", 0) >= 2,
        "bake_within_budget": bake_s <= BUDGET_BAKE_S,
        "hero_median_within_budget": hero_median_s <= BUDGET_HERO_MEDIAN_S,
        "wall_within_budget": wall_s <= BUDGET_WALL_S,
        "peak_rss_within_budget": rss_mib <= BUDGET_RSS_MIB,
        "freeze_heavy_before_0800_ist": bool(freeze_ok),
    }
    report = {
        "wave": "wave17 A03 sub2 area shadows + volumetrics",
        "scene": "unseen misty colonnade at dawn: 7 back columns + "
                 "architrave, 2 front columns, gold sphere on plinth, "
                 "copper ring, 2 cones, 2 vases, flank spheres, back "
                 "wall, stepped floor, dawn HDRI",
        "world": world.to_dict(),
        "world_hdr_file": str(hdr_path),
        "volume": VOLUME.to_dict(),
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
        "vol_off": frame_stats(vol_off),
        "shadows_off": frame_stats(shadows_off),
        "both_off": frame_stats(both_off),
        "density_x2": frame_stats(density_x2),
        "aniso_back": frame_stats(aniso_back),
        "small_area": frame_stats(small_area),
        "diff_hero_vs_vol_off": d_vol,
        "diff_hero_vs_shadows_off": d_shadow,
        "diff_hero_vs_both_off": d_both,
        "diff_hero_vs_density_x2": d_density,
        "diff_hero_vs_aniso_back": d_aniso,
        "diff_hero_vs_small_area": d_small,
        "metrics": metrics,
        "objects_in_scene": len(scene.objects),
        "device": device,
        "honest_limits": [
            "single scattering + ambient multiple-scattering term; "
            "no Monte-Carlo volume path tracing",
            "volume does not shadow itself (density does not occlude "
            "light to deeper samples; casters do via the atlas)",
            "sun in-scatter unshadowed in volume (no sun light in rig; "
            "surface sun shadows unaffected)",
            "area in-scatter centre-sampled with PCSS visibility, "
            "not integrated over the rect",
            "one bounded volume box; no VDB grid in GL path",
            "sky background linearised approximately before marching",
            "HDRI authored by proof script, loaded from disk -- "
            "not external truth (sub6 untouched)",
            "shadow visibility refreshed every 2 march steps, "
            "per-pixel jitter hides banding"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave17_a03vol_proof.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
