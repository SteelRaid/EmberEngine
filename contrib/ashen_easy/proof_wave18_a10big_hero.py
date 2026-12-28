"""Wave18 A10 sub4+sub5 hero proof: 100k-vert rig + cloth + multilight.

One 3.0 s take (36 frames, 12 fps, 1280x720) combining everything:
  sub4  Character18: wave17 facial/IK/NLA rig subdivided to >=100k
        verts (adaptive midpoint split, weights/shape deltas exact)
  sub5  XPBD cape (2,091 particles) pinned to the animated shoulder
        line, streaming in wind against torso/hips/thigh colliders,
        lit by a 7-light multilight rig (sun + 2 area + 2 spot +
        2 point) in the same GL renders.  Motion frames use multilight
        shading with the stock sun shadow map; the hero still also
        enables the point/spot/area shadow atlas (atlas on all 36
        frames measured ~7 s/frame at 210k tris on llvmpipe -- the
        atlas re-renders 633k caster verts per tile set).

Writes proof/wave18_a10big_hero_720p.png (t=1.5 s expression peak,
arm IK overhead, cape streaming), wave18_a10big_contact.png (6 tiles),
wave18_a10big_motion.mp4 (3.0 s), wave18_a10big_lights_off.png (same
hero frame, multilight restored to stock one-sun -- pixel diff proves
the extra lights shade), wave18_a10big_hero.json (checks + budget).

PREDECLARED BUDGET (asserted against exactly these numbers):
  character verts >= 100,000    character tris <= 260,000
  eval mean <= 700 ms/frame     cape step mean <= 700 ms/frame
  render mean <= 9,000 ms/frame peak RSS <= 1,600 MiB
  (RSS is llvmpipe + 105k-vert dict weights/meta + renderer caches;
  measured ~0.9-1.3 GiB under swarm load, declared with headroom)
  cape mean strain <= 0.03      cape max strain <= 1.0 (pin corners)
  pin error <= 1e-9 m           hem travel (y range) >= 0.10 m

Ground truths asserted, not eyeballed: original-vertex posed positions
match wave17 at t=1.5, foot/hand IK exact at full weight, flexions in
limits, expression peak shapes, cape finite every frame, lights-off
diff, atlas dropped == [].
Run: xvfb-run -a /tmp/ashen18-venv/bin/python proof_wave18_a10big_hero.py
"""
import json
import math
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from ashen_core import (Camera, Material, Mesh, Renderer, Scene, Sun,  # noqa: E402
                        box, cylinder, ring)
from multilight import install_multilight  # noqa: E402
from wave17_a10_rig import IK_LIMITS, build_character17, make_nla17  # noqa: E402
from wave18_a10big_rig import (build_character18, make_cape18,  # noqa: E402
                               make_light_rig18)

OUT = HERE / "proof"
WIDTH, HEIGHT, FPS, DURATION = 1280, 720, 12, 3.0
FRAMES = int(DURATION * FPS)
CONTACT_T = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
BUDGET = {"vertices_min": 100000, "triangles_max": 260000,
          "eval_ms_mean_max": 700.0, "cape_ms_mean_max": 700.0,
          "render_ms_mean_max": 9000.0, "peak_rss_mb_max": 1600.0,
          "cape_mean_strain_max": 0.03, "cape_max_strain_max": 1.0}

PART_MATERIALS = {
    "skin": Material("#c68863", roughness=0.55),
    "shirt": Material("#0e7c86", roughness=0.7),
    "pants": Material("#2b3a67", roughness=0.8),
    "shoes": Material("#e8e3d8", roughness=0.45),
    "hair": Material("#2a1c12", roughness=0.85),
    "eyes": Material("#14100c", roughness=0.25),
    "mouth": Material("#7a2e2e", roughness=0.6),
    "teeth": Material("#f4efe2", roughness=0.35),
    "tongue": Material("#b04a5a", roughness=0.5),
    "lips": Material("#9c4a42", roughness=0.55),
    "eyewhite": Material("#f2ede4", roughness=0.3),
    "cape": Material("#8e1f2f", roughness=0.75),
    "cape_dark": Material("#5d1420", roughness=0.8),
    "cape_hem": Material("#d9b96a", roughness=0.5, metallic=0.35),
}


def stage_scene(meshes):
    scene = Scene(sun=Sun(direction=(-0.45, 0.55, 0.75), power=1.55),
                  ambient=0.30, fog=0.004)
    scene.add(box(18, 14, 0.24), Material("#3a4149", roughness=0.95),
              position=(0, -1.0, -0.36))
    scene.add(box(18, 0.4, 7), Material("#232830", roughness=0.95),
              position=(0, -4.2, -0.12))
    scene.add(cylinder(1.05, 0.12, sides=64),
              Material("#59626e", roughness=0.4, metallic=0.6),
              position=(0, 0, -0.12))
    scene.add(ring(1.35, 0.035, segments=96, sides=12),
              Material("#02141a", roughness=0.3, emissive="#19d3ff",
                       emissive_strength=2.2),
              position=(0, -1.35, 1.25), rotation=(90, 0, 0),
              casts_shadow=False)
    for sx, glow in ((-2.6, "#ff9a3d"), (2.6, "#19c8ff")):
        scene.add(box(0.13, 0.13, 3.0),
                  Material("#111111", emissive=glow, emissive_strength=1.8),
                  position=(sx, -2.3, -0.12), casts_shadow=False)
    for part, (positions, normals) in meshes.items():
        scene.add(Mesh(positions, normals), PART_MATERIALS[part])
    return scene


def camera_at(t):
    """Slow orbit front-left -> front-right so the cape (behind, -Y)
    sweeps into profile; slight push-in."""
    u = min(1.0, max(0.0, t / DURATION))
    u = u * u * (3.0 - 2.0 * u)
    angle = math.radians(-52.0 + 90.0 * u)     # azimuth from +Y axis
    radius = 3.35 - 0.50 * u
    pos = (radius * math.sin(angle), radius * math.cos(angle),
           1.66 - 0.10 * u)
    return Camera.look_at(pos, (0.0, -0.05, 0.98), fov=42)


def main():
    wall0 = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    character = build_character18()
    nla = make_nla17(character)
    cape = make_cape18()
    lights = make_light_rig18()
    cape.warmup(character.evaluate(0.0, nla)["joints"], seconds=0.5)

    eval_ms, cape_ms, render_ms = [], [], []
    frame_info, hems, strains = {}, [], []
    hero = hero_off = None
    with tempfile.TemporaryDirectory() as tmp, \
            Renderer(WIDTH, HEIGHT, shadow_size=1024, samples=2) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        handle = install_multilight(renderer, lights, shadows=False)
        for i in range(FRAMES):
            t = i / FPS
            t0 = time.perf_counter()
            info = character.evaluate(t, nla)
            meshes = character.meshes_from_frame(info)
            eval_ms.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            cape.step(1.0 / FPS, info["joints"])
            cape_ms.append((time.perf_counter() - t0) * 1000)
            meshes.update(cape.band_meshes())
            hems.append(cape.hem())
            strains.append(cape.cloth.strain())
            frame_info[t] = {
                "shapes": {k: round(v, 3)
                           for k, v in info["shapes"].items()},
                "ik": {k: {"distance": round(v["distance"], 6),
                           "flexion_deg": round(v["flexion_deg"], 2),
                           "weight": round(v["weight"], 3)}
                       for k, v in info["ik"].items()},
                "z_min": round(float(info["vertices"][:, 2].min()), 4),
                "cape_finite": all(math.isfinite(x)
                                   for p in cape.cloth.positions
                                   for x in p),
                "pin_error_m": cape.pin_error,
            }
            t0 = time.perf_counter()
            frame = renderer.render(stage_scene(meshes), camera_at(t))
            render_ms.append((time.perf_counter() - t0) * 1000)
            Image.fromarray(frame).save(Path(tmp) / f"frame_{i:03d}.png")
            if t in CONTACT_T:
                Image.fromarray(frame).save(Path(tmp) / f"contact_{t}.png")
            if t == 1.5:
                hero_meshes, hero_cam = meshes, camera_at(t)
            if i % 6 == 5:
                print(f"frame {i + 1}/{FRAMES} eval={eval_ms[-1]:.0f}ms "
                      f"cape={cape_ms[-1]:.0f}ms "
                      f"render={render_ms[-1]:.0f}ms", flush=True)
        # Hero still: same t=1.5 meshes/camera, shadow atlas on.
        handle.restore()
        atlas = install_multilight(renderer, lights, shadows=True)
        t0 = time.perf_counter()
        hero = renderer.render(stage_scene(hero_meshes), hero_cam)
        atlas_stats = dict(atlas.stats)   # after render: real atlas_ms
        hero_atlas_ms = (time.perf_counter() - t0) * 1000
        atlas.restore()
        # Same hero frame with multilight removed (stock one-sun).
        hero_off = renderer.render(stage_scene(hero_meshes), hero_cam)
        mp4 = OUT / "wave18_a10big_motion.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-framerate", str(FPS), "-i", str(Path(tmp) / "frame_%03d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             str(mp4)], check=True)
        sheet = Image.new("RGB", (1920, 720), (16, 16, 20))
        draw = ImageDraw.Draw(sheet)
        for n, t in enumerate(CONTACT_T):
            tile = Image.open(Path(tmp) / f"contact_{t}.png") \
                .resize((640, 360))
            x, y = (n % 3) * 640, (n // 3) * 360
            sheet.paste(tile, (x, y))
            shapes = frame_info[t]["shapes"]
            draw.rectangle([x + 8, y + 8, x + 460, y + 30], fill=(0, 0, 0))
            draw.text((x + 14, y + 13),
                      f"t={t:.1f}s smile={shapes['smile']:.2f} "
                      f"jaw={shapes['jaw_open']:.2f} "
                      f"hem_y={hems[int(t * FPS)][1]:.2f} "
                      f"strain={strains[int(t * FPS)][0]:.3f}",
                      fill=(255, 255, 255))
    sheet.save(OUT / "wave18_a10big_contact.png")
    Image.fromarray(hero).save(OUT / "wave18_a10big_hero_720p.png")
    Image.fromarray(hero_off).save(OUT / "wave18_a10big_lights_off.png")
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", str(mp4)], capture_output=True, text=True,
        check=True).stdout)

    # Sub4 ground truth: original vertices pose exactly as wave17.
    base = build_character17()
    base_frame = base.evaluate(1.5, make_nla17(base))
    big_frame = character.evaluate(1.5, nla)
    orig_dev = float(np.abs(
        big_frame["vertices"][:base.vertex_count]
        - np.asarray(base_frame["vertices"])).max())
    lights_diff = float(np.abs(hero.astype(float)
                               - hero_off.astype(float)).mean())
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    budget = {
        "vertices": character.vertex_count,
        "triangles": character.triangle_count,
        "cape_particles": cape.cloth.particle_count,
        "cape_constraints": len(cape.cloth.constraints),
        "eval_ms_mean": round(float(np.mean(eval_ms)), 2),
        "eval_ms_max": round(float(np.max(eval_ms)), 2),
        "cape_ms_mean": round(float(np.mean(cape_ms)), 2),
        "render_ms_mean": round(float(np.mean(render_ms)), 1),
        "render_ms_max": round(float(np.max(render_ms)), 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "wall_s": round(time.perf_counter() - wall0, 1),
        "hero_atlas_ms": round(hero_atlas_ms, 1),
        "caps": BUDGET,
    }
    peak_shapes = frame_info[1.5]["shapes"]
    checks = {
        "hero_1280x720": hero.shape == (HEIGHT, WIDTH, 3),
        "contact_1920x720": sheet.size == (1920, 720),
        "motion_frames": FRAMES,
        "motion_duration_s": float(probe["format"]["duration"]),
        "motion_at_least_2s": float(probe["format"]["duration"]) >= 2.0,
        "mp4_1280x720": (probe["streams"][0]["width"],
                         probe["streams"][0]["height"]) == (WIDTH, HEIGHT),
        "vertices_at_least_100k": character.vertex_count >= 100000,
        "original_verts_match_wave17_max_dev_m": orig_dev,
        "original_verts_exact": orig_dev < 1e-9,
        "foot_ik_exact_all_frames": all(
            info["ik"][f"foot.{side}"]["distance"] < 1e-6
            for info in frame_info.values() for side in ("L", "R")),
        "hand_ik_exact_at_full_weight": all(
            info["ik"]["hand.R"]["distance"] < 1e-6
            for info in frame_info.values()
            if info["ik"].get("hand.R", {}).get("weight", 0) >= 0.9999),
        "flexions_within_limits_full_weight": all(
            IK_LIMITS[chain][0] - 1e-6 <= info["ik"][chain]["flexion_deg"]
            <= IK_LIMITS[chain][1] + 1e-6
            for info in frame_info.values() for chain in info["ik"]
            if info["ik"][chain]["weight"] >= 0.99),
        "expression_peak": (peak_shapes["smile"] > 0.9
                            and peak_shapes["jaw_open"] > 0.5
                            and peak_shapes["brow_raise"] > 0.9),
        "feet_above_plinth": all(info["z_min"] > -0.01
                                 for info in frame_info.values()),
        "cape_finite_all_frames": all(info["cape_finite"]
                                      for info in frame_info.values()),
        "cape_pin_error_max_m": max(info["pin_error_m"]
                                    for info in frame_info.values()),
        "cape_pins_exact": max(info["pin_error_m"]
                               for info in frame_info.values()) <= 1e-9,
        "cape_mean_strain_max": round(max(s[0] for s in strains), 4),
        "cape_max_strain_max": round(max(s[1] for s in strains), 4),
        "cape_hem_y_travel_m": round(max(h[1] for h in hems)
                                     - min(h[1] for h in hems), 4),
        "cape_hem_flaps": max(h[1] for h in hems)
        - min(h[1] for h in hems) >= 0.10,
        "cape_streams_behind": min(h[1] for h in hems) < -0.35,
        "lights_count": len(lights),
        "light_types": sorted({light.kind for light in lights}),
        "all_light_types": sorted({light.kind for light in lights})
        == ["area", "point", "spot", "sun"],
        "atlas_dropped": atlas_stats.get("dropped"),
        "atlas_no_dropped": atlas_stats.get("dropped") == [],
        "multilight_mean_abs_diff_vs_stock": round(lights_diff, 2),
        "multilight_changes_pixels": lights_diff > 1.0,
        "hero_unique_colours": int(len(np.unique(
            hero.reshape(-1, 3), axis=0))),
        "budget_within_caps": (
            budget["vertices"] >= BUDGET["vertices_min"]
            and budget["triangles"] <= BUDGET["triangles_max"]
            and budget["eval_ms_mean"] <= BUDGET["eval_ms_mean_max"]
            and budget["cape_ms_mean"] <= BUDGET["cape_ms_mean_max"]
            and budget["render_ms_mean"] <= BUDGET["render_ms_mean_max"]
            and budget["peak_rss_mb"] <= BUDGET["peak_rss_mb_max"]
            and max(s[0] for s in strains)
            <= BUDGET["cape_mean_strain_max"]
            and max(s[1] for s in strains)
            <= BUDGET["cape_max_strain_max"]),
    }
    report = {"character": character.summary(), "duration_s": DURATION,
              "fps": FPS, "device": device, "budget": budget,
              "cape": cape.stats(), "atlas": atlas_stats,
              "lights": [{"name": light.name, "type": light.kind,
                          "power": light.power,
                          "cast_shadow": light.cast_shadow}
                         for light in lights],
              "frames": {str(t): frame_info[t] for t in CONTACT_T},
              "checks": checks, "ffmpeg": shutil.which("ffmpeg")}
    (OUT / "wave18_a10big_hero.json").write_text(json.dumps(
        report, indent=2, default=str))
    print(json.dumps({"budget": budget, "checks": checks}, indent=2,
                     default=str))
    failed = [k for k, v in checks.items() if v is False]
    assert not failed, f"failed checks: {failed}"
    print(f"wrote hero/contact/mp4/lights_off/json under "
          f"{OUT}/wave18_a10big_*")


if __name__ == "__main__":
    main()
