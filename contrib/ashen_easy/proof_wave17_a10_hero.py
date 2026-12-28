"""Wave17 A10 hero proof: facial shape keys + drivers, IK limits/pole/
FK-blend + constraints, Action/NLA motion >= 2 s at 720p.

Renders the 3.0 s NLA take (locomotion Action + facial Action on ctrl
channels + arm IK/FK Clip + additive flex) with a camera dolly from
full-body to face close-up, 1280x720, 12 fps, 36 frames, and writes:
  proof/wave17_a10_closeup_720p.png   expression peak t=1.5 s close-up
  proof/wave17_a10_closeup_off.png    same pose/camera, drivers zeroed
  proof/wave17_a10_hero_720p.png      full body t=1.5 s (arm IK overhead)
  proof/wave17_a10_contact.png        6 tiles t=0..2.5 s (1920x720)
  proof/wave17_a10_motion.mp4         full take, 1280x720, 3.0 s
  proof/wave17_a10_hero.json          checks + budget/RSS measurements

Predeclared budget (caps below): <=14k verts, <=30k tris, eval mean
<=600 ms/frame, render mean <=4000 ms/frame, peak RSS <=768 MiB.
Ground truths asserted, not eyeballed: foot IK exact every frame, hand
IK exact at full weight, every full-weight flexion inside anatomical
limits, over-fold/over-extend targets clamp at exactly the limit
angles, pole flip moves the elbow, expression peak/frown/pucker/blink
shape values, close-up on/off pixel difference, jaw teeth gap grows.
Run: xvfb-run -a python proof_wave17_a10_hero.py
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
from rigging import humanoid  # noqa: E402
from wave17_a10_rig import (DURATION17, IK_LIMITS, build_character17,  # noqa: E402
                            make_nla17, solve_ik_limited)

OUT = HERE / "proof"
WIDTH, HEIGHT, FPS = 1280, 720, 12
FRAMES = int(DURATION17 * FPS)                  # 36 frames, 3.0 s
CONTACT_T = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
BUDGET = {"vertices_max": 14000, "triangles_max": 30000,
          "eval_ms_mean_max": 600.0, "render_ms_mean_max": 4000.0,
          "peak_rss_mb_max": 768.0}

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
}


def stage_scene(character_meshes=None):
    scene = Scene(sun=Sun(direction=(-0.45, 0.55, 0.75), power=2.6),
                  ambient=0.36, fog=0.004)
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
    if character_meshes:
        for part, (positions, normals) in character_meshes.items():
            scene.add(Mesh(positions, normals), PART_MATERIALS[part])
    return scene


def camera_at(t):
    """Dolly: full body (t=0) -> face close-up (t>=2.2), smoothstep."""
    u = min(1.0, max(0.0, t / 2.2))
    u = u * u * (3.0 - 2.0 * u)
    wide_pos, wide_tgt = (-1.5, 2.95, 1.58), (0.0, 0.0, 0.92)
    close_pos, close_tgt = (0.30, 0.88, 1.70), (0.0, 0.04, 1.60)
    pos = tuple(wide_pos[i] + u * (close_pos[i] - wide_pos[i])
                for i in range(3))
    tgt = tuple(wide_tgt[i] + u * (close_tgt[i] - wide_tgt[i])
                for i in range(3))
    return Camera.look_at(pos, tgt, fov=42 - 6 * u)


def ik_limit_probes():
    """Numeric IK-limit / pole / FK-blend ground truths (no rendering)."""
    arm = humanoid(1.8)
    shoulder = arm.rest_head("upper_arm.R")
    over_fold = solve_ik_limited(
        arm, "upper_arm.R", "forearm.R",
        (shoulder[0] - 0.05, 0.10, shoulder[2]), pole=(-0.45, -1.0, 0.55),
        min_flexion=IK_LIMITS["hand.R"][0],
        max_flexion=IK_LIMITS["hand.R"][1])
    arm.reset_pose()
    over_extend = solve_ik_limited(
        arm, "upper_arm.R", "forearm.R",
        (shoulder[0] - 2.0, 0.0, shoulder[2]), pole=(-0.45, -1.0, 0.55),
        min_flexion=IK_LIMITS["hand.R"][0],
        max_flexion=IK_LIMITS["hand.R"][1])
    elbows = []
    for pole in ((-0.45, -1.0, 0.55), (-0.45, 1.5, 0.55)):
        arm.reset_pose()
        elbows.append(solve_ik_limited(
            arm, "upper_arm.R", "forearm.R", (-0.48, 0.16, 1.72),
            pole=pole, min_flexion=IK_LIMITS["hand.R"][0],
            max_flexion=IK_LIMITS["hand.R"][1])["elbow"])
    return {"over_fold": over_fold, "over_extend": over_extend,
            "pole_elbows": elbows}


def main():
    OUT.mkdir(exist_ok=True)
    character = build_character17()
    nla = make_nla17(character)
    frames, eval_ms, render_ms, frame_info = {}, [], [], {}
    with Renderer(WIDTH, HEIGHT, shadow_size=1536, samples=4) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        empty_close = renderer.render(stage_scene(), camera_at(2.2))
        for i in range(FRAMES):
            t = i / FPS
            t0 = time.perf_counter()
            info = character.evaluate(t, nla)
            meshes = character.meshes_from_frame(info)
            eval_ms.append((time.perf_counter() - t0) * 1000)
            frame_info[t] = {
                "shapes": {k: round(v, 3)
                           for k, v in info["shapes"].items()},
                "ik": {k: {"distance": round(v["distance"], 6),
                           "flexion_deg": round(v["flexion_deg"], 2),
                           "limited": v["limited"],
                           "weight": round(v["weight"], 3)}
                       for k, v in info["ik"].items()},
                "constraints": sorted(info["constraints"]),
                "z_min": round(min(v[2] for v in info["vertices"]), 4),
            }
            t0 = time.perf_counter()
            frames[t] = renderer.render(stage_scene(meshes), camera_at(t))
            render_ms.append((time.perf_counter() - t0) * 1000)
        # Stills: close-up peak + drivers-zeroed twin, full-body hero.
        close_cam = camera_at(2.2)
        peak = character.evaluate(1.5, nla)
        closeup = renderer.render(
            stage_scene(character.meshes_from_frame(peak)), close_cam)
        neutral_channels = dict(nla.sample(1.5))
        neutral_channels.update({"ctrl:jaw": 0.0, "ctrl:smile": 0.0,
                                 "ctrl:brow": 0.0, "shape:blink": 0.0,
                                 "shape:lip_pucker": 0.0})
        neutral = character.evaluate(1.5, channels=neutral_channels)
        closeup_off = renderer.render(
            stage_scene(character.meshes_from_frame(neutral)), close_cam)
        hero = renderer.render(
            stage_scene(character.meshes_from_frame(peak)), camera_at(0.0))

    Image.fromarray(closeup).save(OUT / "wave17_a10_closeup_720p.png")
    Image.fromarray(closeup_off).save(OUT / "wave17_a10_closeup_off.png")
    Image.fromarray(hero).save(OUT / "wave17_a10_hero_720p.png")
    sheet = Image.new("RGB", (1920, 720), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    for n, t in enumerate(CONTACT_T):
        tile = Image.fromarray(frames[t]).resize((640, 360))
        x, y = (n % 3) * 640, (n // 3) * 360
        sheet.paste(tile, (x, y))
        shapes = frame_info[t]["shapes"]
        ikw = frame_info[t]["ik"].get("hand.R", {}).get("weight", 0.0)
        draw.rectangle([x + 8, y + 8, x + 420, y + 30], fill=(0, 0, 0))
        draw.text((x + 14, y + 13),
                  f"t={t:.1f}s smile={shapes['smile']:.2f} "
                  f"jaw={shapes['jaw_open']:.2f} "
                  f"brow+={shapes['brow_raise']:.2f}/"
                  f"-={shapes['brow_frown']:.2f} ikw={ikw:.2f}",
                  fill=(255, 255, 255))
    sheet.save(OUT / "wave17_a10_contact.png")

    mp4 = OUT / "wave17_a10_motion.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(FRAMES):
            Image.fromarray(frames[i / FPS]).save(
                Path(tmp) / f"frame_{i:03d}.png")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-framerate", str(FPS), "-i", str(Path(tmp) / "frame_%03d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             str(mp4)], check=True)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", str(mp4)], capture_output=True, text=True,
        check=True).stdout)

    probes = ik_limit_probes()
    # Jaw geometry: teeth gap, neutral vs peak channels.
    def teeth_gap(frame):
        upper = [v[2] for v, m in zip(frame["vertices"], character.meta)
                 if m["tag"] == "teeth_upper"]
        lower = [v[2] for v, m in zip(frame["vertices"], character.meta)
                 if m["tag"] == "teeth_lower"]
        return sum(upper) / len(upper) - sum(lower) / len(lower)

    def silhouette(img, empty):
        return np.abs(img.astype(int) - empty.astype(int)).max(axis=2) > 18

    close_mask = silhouette(closeup, empty_close)
    rows = np.where(close_mask.any(axis=1))[0]
    roi = (slice(120, 620), slice(340, 940))
    on_off_diff = float(np.abs(closeup[roi].astype(float)
                               - closeup_off[roi].astype(float)).mean())
    peak_shapes = frame_info[1.5]["shapes"]
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    budget = {
        "vertices": character.vertex_count,
        "triangles": character.triangle_count,
        "eval_ms_mean": round(float(np.mean(eval_ms)), 2),
        "eval_ms_max": round(float(np.max(eval_ms)), 2),
        "render_ms_mean": round(float(np.mean(render_ms)), 1),
        "render_ms_max": round(float(np.max(render_ms)), 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "caps": BUDGET,
    }
    checks = {
        "closeup_1280x720": closeup.shape == (HEIGHT, WIDTH, 3),
        "hero_1280x720": hero.shape == (HEIGHT, WIDTH, 3),
        "contact_1920x720": sheet.size == (1920, 720),
        "motion_frames": FRAMES,
        "motion_duration_s": float(probe["format"]["duration"]),
        "motion_at_least_2s": float(probe["format"]["duration"]) >= 2.0,
        "mp4_1280x720": (probe["streams"][0]["width"],
                         probe["streams"][0]["height"]) == (WIDTH, HEIGHT),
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
        "over_fold_clamps_at_max": (
            probes["over_fold"]["limited"]
            and abs(probes["over_fold"]["flexion_deg"]
                    - IK_LIMITS["hand.R"][1]) < 1e-4),
        "over_extend_clamps_at_min": (
            probes["over_extend"]["limited"]
            and abs(probes["over_extend"]["flexion_deg"]
                    - IK_LIMITS["hand.R"][0]) < 1e-4),
        "pole_flip_moves_elbow": (
            probes["pole_elbows"][1][1] - probes["pole_elbows"][0][1]
            > 0.15),
        "expression_peak": (peak_shapes["smile"] > 0.9
                            and peak_shapes["jaw_open"] > 0.5
                            and peak_shapes["brow_raise"] > 0.9
                            and peak_shapes["cheek_puff"] > 0.3),
        "frown_at_2_2": frame_info[2.25]["shapes"]["brow_frown"] > 0.8,
        "pucker_visible": max(info["shapes"]["lip_pucker"]
                              for info in frame_info.values()) > 0.8,
        "blink_visible": max(info["shapes"]["blink"]
                             for info in frame_info.values()) > 0.8,
        "ik_fk_arc": ("hand.R" not in frame_info[0.25]["ik"]
                      and frame_info[1.5]["ik"]["hand.R"]["weight"] >= 0.99
                      and abs(frame_info[2.75]["ik"]["hand.R"]["weight"]
                              - 0.5) < 0.01),
        "constraints_engaged_in_take": any(
            "HeadCtrl" in info["constraints"]
            for info in frame_info.values()),
        "feet_above_plinth": all(info["z_min"] > -0.01
                                 for info in frame_info.values()),
        "closeup_silhouette_height_frac": round(
            float(rows.max() - rows.min()) / HEIGHT, 3),
        "closeup_fills_frame": float(rows.max() - rows.min()) / HEIGHT
        > 0.55,
        "closeup_on_off_roi_mean_abs_diff": round(on_off_diff, 2),
        "closeup_expression_changes_pixels": on_off_diff > 1.0,
        "jaw_teeth_gap_growth_m": round(teeth_gap(peak)
                                        - teeth_gap(neutral), 4),
        "jaw_opens_geometry": teeth_gap(peak) - teeth_gap(neutral) > 0.02,
        "hero_unique_colours": int(len(np.unique(
            hero.reshape(-1, 3), axis=0))),
        "budget_within_caps": (
            budget["vertices"] <= BUDGET["vertices_max"]
            and budget["triangles"] <= BUDGET["triangles_max"]
            and budget["eval_ms_mean"] <= BUDGET["eval_ms_mean_max"]
            and budget["render_ms_mean"] <= BUDGET["render_ms_mean_max"]
            and budget["peak_rss_mb"] <= BUDGET["peak_rss_mb_max"]),
    }
    report = {"character": character.summary(), "duration_s": DURATION17,
              "fps": FPS, "device": device, "budget": budget,
              "ik_probes": {
                  k: ({kk: (list(vv) if isinstance(vv, tuple) else vv)
                       for kk, vv in v.items()}
                      if isinstance(v, dict) else v)
                  for k, v in probes.items()},
              "frames": {str(t): frame_info[t] for t in CONTACT_T},
              "checks": checks, "ffmpeg": shutil.which("ffmpeg")}
    (OUT / "wave17_a10_hero.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"budget": budget, "checks": checks}, indent=2))
    failed = [k for k, v in checks.items() if v is False]
    assert not failed, f"failed checks: {failed}"
    print(f"wrote closeup/hero/contact/mp4/json under {OUT}/wave17_a10_*")


if __name__ == "__main__":
    main()
