"""Wave20 A10 hero proof: external CC0 rigged glTF in motion.

Downloads nothing: Knight.glb (KayKit, CC0) is on disk under
proof/wave20_a10_assets/ with hashes asserted by verify_asset()
before any render (licence record proof/wave20_a10_LICENSE.md).

Writes proof/wave20_a10_hero_720p.png (attack chop, t=5.20 s),
wave20_a10_contact.png (6 labelled tiles: Idle/Walking/Running/
Jump/Chop/Cheer), wave20_a10_motion.mp4 (full 6.90 s take,
640x360 @12 fps), wave20_a10_ablations.png (bind/T-Pose and
texture-off at the hero frame -- pixel diffs prove skinning and the
embedded texture reach the render), wave20_a10_proof.json (asset +
clip inventory, all-76-clip sweep, deformation/travel stats,
ablation diffs, budget).

PREDECLARED BUDGET: wall <= 900 s, peak RSS <= 1200 MiB, heavy work
before the 07:15 IST freeze.

Run: PYTHONDONTWRITEBYTECODE=1 python3 proof_wave20_a10_hero.py
(from contrib/ashen_easy; imports are flat-or-package tolerant)
"""
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy.pbr_raster import render  # noqa: E402
from ashen_easy.wave20_a10_hero_motion import (  # noqa: E402
    CROSSFADE, DURATION, TAKE, Hero, verify_asset)

OUT = HERE / "proof"
P = "wave20_a10_"
FPS = 12
HERO_T = 5.20
CONTACT_T = (0.40, 1.35, 2.70, 4.05, 5.20, 6.50)
BUDGET = {"wall_s_max": 900.0, "peak_rss_mb_max": 1200.0}
IST = timezone(timedelta(hours=5, minutes=30))


def peak_rss_mb():
    return round(max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        / 1024.0, 1)


def main():
    wall0 = time.perf_counter()
    started = datetime.now(IST).isoformat(timespec="seconds")
    asset = verify_asset()
    hero = Hero()

    # --- numeric proof: every clip evaluates, deformation is real ---
    sweep = {}
    for name, clip in sorted(hero.clips.items()):
        posed = hero.evaluate_clip(name, clip["duration"] / 2)
        pos = posed["positions"]
        assert np.isfinite(pos).all(), name
        disp = np.linalg.norm(pos - hero.bind["positions"], axis=1)
        sweep[name] = {
            "duration_s": round(clip["duration"], 4),
            "channels": len(clip["channels"]),
            "mid_disp_mean_m": round(float(disp.mean()), 4),
            "mid_disp_max_m": round(float(disp.max()), 4),
            "mid_bounds_y": [round(float(pos[:, 1].min()), 3),
                             round(float(pos[:, 1].max()), 3)],
        }
    assert sweep["T-Pose"]["mid_disp_max_m"] < 0.001  # float32 IBM
    moving = [n for n, s in sweep.items()
              if s["mid_disp_mean_m"] > 0.05]
    assert len(moving) >= 60, len(moving)

    # crossfade continuity: pose jump across a boundary is small
    bounds, acc = [], 0.0
    for clip, secs, _speed, _loop in TAKE[:-1]:
        acc += secs
        b = hero.evaluate(acc - 1 / FPS)
        a = hero.evaluate(acc + 1 / FPS)
        bounds.append({
            "at_s": round(acc, 3), "after_clip": clip,
            "mean_vert_step_m": round(float(np.linalg.norm(
                (a["positions"] - [a["travel_x"], 0, 0])
                - (b["positions"] - [b["travel_x"], 0, 0]),
                axis=1).mean()), 4)})
    assert all(b["mean_vert_step_m"] < 0.35 for b in bounds), bounds

    frames = int(round(DURATION * FPS))
    eval_ms, render_ms, samples = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in range(frames + 1):
            t = min(i / FPS, DURATION)
            t0 = time.perf_counter()
            posed = hero.evaluate(t)
            eval_ms.append((time.perf_counter() - t0) * 1000)
            scene, camera = hero.build_scene(t, posed=posed)
            t0 = time.perf_counter()
            img = render(scene, camera, 640, 360)["image"]
            render_ms.append((time.perf_counter() - t0) * 1000)
            Image.fromarray(img).save(tmp / f"frame_{i:03d}.png")
            samples[round(t, 3)] = (posed["clip"], posed["travel_x"])
        # contact tiles at exact labelled times (fresh 640x360 renders)
        tiles = []
        for t in CONTACT_T:
            posed = hero.evaluate(t)
            scene, camera = hero.build_scene(t, posed=posed)
            img = render(scene, camera, 640, 360)["image"]
            tiles.append((t, posed["clip"], posed["travel_x"], img))
        # hero 720p + ablations at the same instant/camera
        posed = hero.evaluate(HERO_T)
        scene, camera = hero.build_scene(HERO_T, posed=posed)
        hero_img = render(scene, camera, 1280, 720)["image"]
        Image.fromarray(hero_img).save(OUT / f"{P}hero_720p.png")
        scene, camera = hero.build_scene(HERO_T, textured=False,
                                         posed=posed)
        untextured = render(scene, camera, 640, 360)["image"]
        bind_posed = dict(hero.bind)
        yaw = math.radians(48.0)
        rot = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0],
                        [-math.sin(yaw), 0, math.cos(yaw)]])
        bind_posed["positions"] = hero.bind["positions"] @ rot.T + \
            np.array([posed["travel_x"], 0.0, 0.0])
        bind_posed["normals"] = hero.bind["normals"] @ rot.T
        bind_posed["travel_x"] = posed["travel_x"]
        scene, camera = hero.build_scene(HERO_T, posed=bind_posed)
        bind_img = render(scene, camera, 640, 360)["image"]
        posed_small = np.asarray(Image.fromarray(hero_img)
                                 .resize((640, 360))).astype(float)
        abl = {
            "bind_vs_posed_mean_abs_px": round(float(np.abs(
                posed_small - bind_img.astype(float)).mean()), 3),
            "texture_off_mean_abs_px": round(float(np.abs(
                posed_small - untextured.astype(float)).mean()), 3),
        }
        assert abl["bind_vs_posed_mean_abs_px"] > 2.0, abl
        assert abl["texture_off_mean_abs_px"] > 1.0, abl
        sheet = Image.new("RGB", (1920, 360), (16, 16, 20))
        draw = ImageDraw.Draw(sheet)
        for n, (label, img) in enumerate((
                (f"posed {posed['clip']} t={HERO_T:.2f}s",
                 posed_small.astype(np.uint8)),
                ("bind / T-Pose (no skinning pose)", bind_img),
                ("texture off (embedded atlas dropped)", untextured))):
            sheet.paste(Image.fromarray(img), (n * 640, 0))
            draw.rectangle([n * 640 + 8, 8, n * 640 + 430, 30],
                           fill=(0, 0, 0))
            draw.text((n * 640 + 14, 13), label, fill=(255, 255, 255))
        sheet.save(OUT / f"{P}ablations.png")
        mp4 = OUT / f"{P}motion.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-framerate", str(FPS), "-i", str(tmp / "frame_%03d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             str(mp4)], check=True)
    contact = Image.new("RGB", (1920, 720), (16, 16, 20))
    draw = ImageDraw.Draw(contact)
    for n, (t, clip, travel, img) in enumerate(tiles):
        x, y = (n % 3) * 640, (n // 3) * 360
        contact.paste(Image.fromarray(img), (x, y))
        draw.rectangle([x + 8, y + 8, x + 470, y + 30], fill=(0, 0, 0))
        draw.text((x + 14, y + 13),
                  f"t={t:.2f}s {clip} travel={travel:.2f}m",
                  fill=(255, 255, 255))
    contact.save(OUT / f"{P}contact.png")

    wall = time.perf_counter() - wall0
    report = {
        "wave": "20 A10", "started_ist": started,
        "asset": asset, "take": [
            {"clip": c, "seconds": s, "travel_mps_added": v,
             "loop": loop} for c, s, v, loop in TAKE],
        "crossfade_s": CROSSFADE, "duration_s": round(DURATION, 3),
        "clips_sweep": sweep, "clips_moving_at_mid": len(moving),
        "crossfade_boundaries": bounds,
        "ablations": abl,
        "frames_rendered": frames + 1, "fps": FPS,
        "eval_ms_mean": round(float(np.mean(eval_ms)), 2),
        "render_640x360_ms_mean": round(float(np.mean(render_ms)), 1),
        "wall_s": round(wall, 1), "peak_rss_mb": peak_rss_mb(),
        "budget": BUDGET,
        "outputs": [f"proof/{P}hero_720p.png", f"proof/{P}contact.png",
                    f"proof/{P}motion.mp4", f"proof/{P}ablations.png",
                    f"proof/{P}proof.json",
                    "proof/wave20_a10_LICENSE.md",
                    "proof/wave20_a10_assets/Knight.glb",
                    "proof/wave20_a10_assets/LICENSE.txt"],
    }
    assert wall <= BUDGET["wall_s_max"], wall
    assert report["peak_rss_mb"] <= BUDGET["peak_rss_mb_max"]
    (OUT / f"{P}proof.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in (
        "duration_s", "clips_moving_at_mid", "ablations",
        "frames_rendered", "eval_ms_mean", "render_640x360_ms_mean",
        "wall_s", "peak_rss_mb")}, indent=1))
    print("hero clip:", hero.evaluate(HERO_T)["clip"],
          "travel end:", round(hero.evaluate(DURATION)["travel_x"], 2))


if __name__ == "__main__":
    main()
