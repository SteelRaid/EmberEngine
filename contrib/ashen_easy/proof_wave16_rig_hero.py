"""Wave16 hero proof: rigged character, skinning+IK+shape keys+Action/NLA.

Renders the 2.4 s NLA take (locomotion Action x2 + wave IK layer +
additive flex + blink) at 1280x720, 10 fps, 24 frames, and writes:
  proof/wave16_rig_hero.png          hero frame t=1.2 s (1280x720)
  proof/wave16_rig_contact_sheet.png 6 tiles t=0..2.0 s (1920x720)
  proof/wave16_rig_motion.mp4        full take, 1280x720, 2.4 s
  proof/wave16_rig_hero.json         checks + budget/RSS measurements

Ground truths asserted, not eyeballed: foot IK error < 1e-6 m on every
frame, hand IK exact at full wave weight, smile/flex/blink channels at
their keyed values, feet never below the plinth, silhouette (vs an
empty-scene render) covers a sane fraction and moves between frames,
frame budget and peak RSS inside the stated caps.
Run: xvfb-run -a python proof_wave16_rig_hero.py
"""
import json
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
from ashen_core import (Camera, Material, Mesh, Renderer, Scene, Sun,  # noqa: E402
                        box, cylinder, ring)

from wave16_rig_character import (DURATION, build_character,  # noqa: E402
                                 make_nla)

OUT = HERE / "proof"
WIDTH, HEIGHT, FPS = 1280, 720, 10
FRAMES = int(DURATION * FPS)                    # 24 frames, 2.4 s
CONTACT_T = (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)
BUDGET = {"vertices_max": 12000, "triangles_max": 25000,
          "eval_ms_mean_max": 500.0, "render_ms_mean_max": 4000.0,
          "peak_rss_mb_max": 768.0}

PART_MATERIALS = {
    "skin": Material("#c68863", roughness=0.55),
    "shirt": Material("#0e7c86", roughness=0.7),
    "pants": Material("#2b3a67", roughness=0.8),
    "shoes": Material("#e8e3d8", roughness=0.45),
    "hair": Material("#2a1c12", roughness=0.85),
    "eyes": Material("#14100c", roughness=0.25),
    "mouth": Material("#7a2e2e", roughness=0.6),
}


def stage_scene(character_meshes=None):
    scene = Scene(sun=Sun(direction=(-0.45, -0.55, 0.75), power=2.6),
                  ambient=0.36, fog=0.004)
    scene.add(box(18, 14, 0.24), Material("#3a4149", roughness=0.95),
              position=(0, 1.0, -0.36))                       # floor
    scene.add(box(18, 0.4, 7), Material("#232830", roughness=0.95),
              position=(0, 4.2, -0.12))                       # back wall
    scene.add(cylinder(1.05, 0.12, sides=64),
              Material("#59626e", roughness=0.4, metallic=0.6),
              position=(0, 0, -0.12))                         # plinth, top z=0
    scene.add(ring(1.35, 0.035, segments=96, sides=12),
              Material("#02141a", roughness=0.3, emissive="#19d3ff",
                       emissive_strength=2.2),
              position=(0, 1.35, 1.25), rotation=(90, 0, 0),
              casts_shadow=False)                             # halo
    for sx, glow in ((-2.6, "#ff9a3d"), (2.6, "#19c8ff")):
        scene.add(box(0.13, 0.13, 3.0),
                  Material("#111111", emissive=glow, emissive_strength=1.8),
                  position=(sx, 2.3, -0.12), casts_shadow=False)
    if character_meshes:
        for part, (positions, normals) in character_meshes.items():
            scene.add(Mesh(positions, normals), PART_MATERIALS[part])
    return scene


def main():
    OUT.mkdir(exist_ok=True)
    character = build_character()
    nla = make_nla(character)
    camera = Camera.look_at((-1.5, -2.95, 1.58), (0, 0, 0.92), fov=42)
    frames, eval_ms, render_ms, frame_info = {}, [], [], {}
    with Renderer(WIDTH, HEIGHT, shadow_size=1536, samples=4) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        t0 = time.perf_counter()
        empty = renderer.render(stage_scene(), camera)
        empty_ms = (time.perf_counter() - t0) * 1000
        for i in range(FRAMES):
            t = i / FPS
            t0 = time.perf_counter()
            info = character.evaluate(t, nla)
            meshes = character.meshes_from_frame(info)
            eval_ms.append((time.perf_counter() - t0) * 1000)
            frame_info[t] = {
                "shapes": {k: round(v, 3) for k, v in info["shapes"].items()},
                "ik_distance_m": {k: round(v["distance"], 6)
                                  for k, v in info["ik"].items()},
                "wrist_R": [round(c, 3) for c in
                            info["joints"]["forearm.R"]["tail"]],
                "z_min": round(min(v[2] for v in info["vertices"]), 4),
            }
            t0 = time.perf_counter()
            frames[t] = renderer.render(stage_scene(meshes), camera)
            render_ms.append((time.perf_counter() - t0) * 1000)

    hero = frames[1.2]
    Image.fromarray(hero).save(OUT / "wave16_rig_hero.png")
    sheet = Image.new("RGB", (1920, 720), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    for n, t in enumerate(CONTACT_T):
        tile = Image.fromarray(frames[t]).resize((640, 360))
        x, y = (n % 3) * 640, (n // 3) * 360
        sheet.paste(tile, (x, y))
        shapes = frame_info[t]["shapes"]
        draw.rectangle([x + 8, y + 8, x + 330, y + 30], fill=(0, 0, 0))
        draw.text((x + 14, y + 13),
                  f"t={t:.1f}s smile={shapes['smile']:.2f} "
                  f"flex={shapes['flex']:.2f} blink={shapes['blink']:.2f}",
                  fill=(255, 255, 255))
    sheet.save(OUT / "wave16_rig_contact_sheet.png")

    mp4 = OUT / "wave16_rig_motion.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(FRAMES):
            Image.fromarray(frames[i / FPS]).save(
                Path(tmp) / f"frame_{i:03d}.png")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-framerate", str(FPS), "-i", str(Path(tmp) / "frame_%03d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             str(mp4)], check=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", str(mp4)], capture_output=True, text=True,
        check=True)
    probe = json.loads(probe.stdout)

    def silhouette(img):
        return np.abs(img.astype(int) - empty.astype(int)).max(axis=2) > 18

    hero_mask = silhouette(hero)
    rows = np.where(hero_mask.any(axis=1))[0]
    diff_0_12 = float(np.abs(frames[0.0].astype(float)
                             - hero.astype(float)).mean())
    centroids = []
    for t in CONTACT_T:
        mask = silhouette(frames[t])
        ys, xs = np.where(mask)
        centroids.append([round(float(xs.mean()), 1),
                          round(float(ys.mean()), 1)])
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    budget = {
        "vertices": character.vertex_count,
        "triangles": character.triangle_count,
        "eval_ms_mean": round(float(np.mean(eval_ms)), 2),
        "eval_ms_max": round(float(np.max(eval_ms)), 2),
        "render_ms_mean": round(float(np.mean(render_ms)), 1),
        "render_ms_max": round(float(np.max(render_ms)), 1),
        "empty_render_ms": round(empty_ms, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "caps": BUDGET,
    }
    checks = {
        "hero_1280x720": hero.shape == (HEIGHT, WIDTH, 3),
        "contact_sheet_1920x720": sheet.size == (1920, 720),
        "motion_frames": FRAMES,
        "motion_duration_s": float(probe["format"]["duration"]),
        "motion_at_least_2s": float(probe["format"]["duration"]) >= 2.0,
        "mp4_1280x720": (probe["streams"][0]["width"],
                         probe["streams"][0]["height"]) == (WIDTH, HEIGHT),
        "foot_ik_exact_all_frames": all(
            info["ik_distance_m"].get(f"foot.{side}", 1.0) < 1e-6
            for info in frame_info.values() for side in ("L", "R")),
        "hand_ik_exact_at_full_wave": all(
            frame_info[t]["ik_distance_m"]["hand.R"] < 1e-6
            for t in (0.9, 1.2, 1.5)),
        "feet_above_plinth": all(info["z_min"] > -0.01
                                 for info in frame_info.values()),
        "smile_rises_and_falls": (frame_info[0.0]["shapes"]["smile"] == 0.0
                                  and frame_info[1.2]["shapes"]["smile"] > 0.9
                                  and frame_info[2.3]["shapes"]["smile"] < 0.05),
        "flex_pulse_visible": frame_info[1.0]["shapes"]["flex"] > 0.5,
        "blink_visible": max(info["shapes"]["blink"]
                             for info in frame_info.values()) > 0.9,
        "breathe_cycles": (max(info["shapes"]["breathe"]
                               for info in frame_info.values())
                           - min(info["shapes"]["breathe"]
                                 for info in frame_info.values())) > 0.4,
        "wrist_travels": float(np.linalg.norm(
            np.array(frame_info[1.2]["wrist_R"])
            - np.array(frame_info[0.0]["wrist_R"]))) > 0.5,
        "silhouette_fraction": round(float(hero_mask.mean()), 4),
        "silhouette_sane": 0.03 < float(hero_mask.mean()) < 0.6,
        "silhouette_height_frac": round(
            float(rows.max() - rows.min()) / HEIGHT, 3),
        "silhouette_tall": float(rows.max() - rows.min()) / HEIGHT > 0.55,
        "frame0_vs_hero_mean_abs_diff": round(diff_0_12, 2),
        "motion_changes_pixels": diff_0_12 > 0.5,
        "hero_unique_colours": int(len(np.unique(
            hero.reshape(-1, 3), axis=0))),
        "hero_rich": int(len(np.unique(hero.reshape(-1, 3), axis=0))) > 6000,
        "budget_within_caps": (
            budget["vertices"] <= BUDGET["vertices_max"]
            and budget["triangles"] <= BUDGET["triangles_max"]
            and budget["eval_ms_mean"] <= BUDGET["eval_ms_mean_max"]
            and budget["render_ms_mean"] <= BUDGET["render_ms_mean_max"]
            and budget["peak_rss_mb"] <= BUDGET["peak_rss_mb_max"]),
    }
    report = {"character": character.summary(), "duration_s": DURATION,
              "fps": FPS, "device": device, "budget": budget,
              "contact_centroids_px": centroids,
              "frames": {str(t): frame_info[t] for t in CONTACT_T},
              "checks": checks,
              "ffmpeg": shutil.which("ffmpeg")}
    (OUT / "wave16_rig_hero.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"budget": budget, "checks": checks}, indent=2))
    failed = [k for k, v in checks.items()
              if v is False]
    assert not failed, f"failed checks: {failed}"
    print(f"wrote {OUT / 'wave16_rig_hero.png'}, "
          f"{OUT / 'wave16_rig_contact_sheet.png'}, {mp4}, "
          f"{OUT / 'wave16_rig_hero.json'}")


if __name__ == "__main__":
    main()
