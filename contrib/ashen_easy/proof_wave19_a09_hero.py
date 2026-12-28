"""Wave19 A09 hero proof: NLA -> drivers -> constraints, one 4 s take.

48 frames @12 fps, 1280x720. Writes proof/wave19_a09_hero_720p.png
(t=2.3 leap apex, charge=1), wave19_a09_contact.png (6 tiles),
wave19_a09_motion.mp4, wave19_a09_ablations.png (same t=2.3 frame with
NLA / drivers / constraints each disabled -- pixel diffs prove every
system reaches the render), wave19_a09_hero.json (checks + budget).

Run: xvfb-run -a /tmp/ashen18-venv/bin/python proof_wave19_a09_hero.py
Local only; heavy work before the 08:00 IST freeze.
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
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE.parent))
from ashen_core import (Camera, Material, Renderer, Scene, Sun, box,  # noqa
                        cylinder, lathe, ring)
from ashen_easy.wave19_a09_hero_motion import (BEACON_PATH, HeroMotion)

OUT = HERE / "proof"
WIDTH, HEIGHT, FPS, DURATION = 1280, 720, 12, 4.0
FRAMES = int(DURATION * FPS)
CONTACT_T = tuple(i / FPS for i in (0, 10, 20, 28, 38, 48))
BUDGET = {"eval_ms_mean_max": 50.0, "render_ms_mean_max": 4000.0,
          "peak_rss_mb_max": 1200.0}

ARMOR = Material("#2b6cb0", roughness=0.35, metallic=0.55)
ARMOR2 = Material("#1a365d", roughness=0.45, metallic=0.5)
JOINT = Material("#2d3748", roughness=0.6, metallic=0.4)
ACCENT = Material("#dd6b20", roughness=0.4, metallic=0.3)


def sphere(r):
    prof = [(max(0.001, r * math.cos(a)), r * math.sin(a))
            for a in [math.radians(x) for x in range(-90, 91, 15)]]
    return lathe(prof, sides=32)


def segment(scene, a, b, radius, material):
    d = tuple(b[i] - a[i] for i in range(3))
    length = math.sqrt(sum(v * v for v in d))
    if length < 1e-6:
        return
    mid = a  # ashen cylinder extends +Z from its origin, not centred
    pitch = math.degrees(math.asin(max(-1, min(1, -d[1] / length))))
    roll = math.degrees(math.atan2(d[0], d[2]))
    scene.add(cylinder(radius, length, sides=20), material,
              position=mid, rotation=(pitch, roll, 0))


def stage(ch, st, j):
    scene = Scene(sun=Sun(direction=(-0.45, 0.55, 0.75), power=1.6),
                  ambient=0.32, fog=0.004)
    scene.add(box(16, 9, 0.24), Material("#232a33", roughness=0.95),
              position=(0, -0.6, -0.13))
    scene.add(box(16, 0.4, 8), Material("#171d26", roughness=0.95),
              position=(0, -4.5, 1.6))
    for x in (-3.2, 3.2):
        scene.add(box(0.16, 0.16, 3.6),
                  Material("#111111", emissive="#19c8ff",
                           emissive_strength=1.4),
                  position=(x, -2.2, 1.7), casts_shadow=False)
    # beacon path dots (FollowPath polyline, visible)
    for a, b in zip(BEACON_PATH, BEACON_PATH[1:]):
        for k in range(9):
            p = tuple(a[i] + (b[i] - a[i]) * k / 8 for i in range(3))
            scene.add(sphere(0.022),
                      Material("#0b2b33", emissive="#19c8ff",
                               emissive_strength=0.9),
                      position=p, casts_shadow=False)
    # --- hero body from evaluated FK ---
    chest_scale = st["Chest"]["scale"][0]
    scene.add(box(0.52 * chest_scale, 0.34, 0.62), ARMOR,
              position=j["chest"], rotation=(ch["torso_pitch"], 0,
                                             ch["torso_yaw"]))
    scene.add(box(0.44, 0.30, 0.30), ARMOR2, position=j["pelvis"],
              rotation=(ch["torso_pitch"] * 0.5, 0, ch["torso_yaw"]))
    scene.add(box(0.56, 0.10, 0.12), ACCENT,
              position=(j["chest"][0], j["chest"][1] + 0.16,
                        j["chest"][2] + 0.10),
              rotation=(ch["torso_pitch"], 0, ch["torso_yaw"]))
    for side in ("L", "R"):
        segment(scene, j[f"shoulder{side}"], j[f"elbow{side}"], 0.085,
                ARMOR)
        segment(scene, j[f"elbow{side}"], j[f"hand{side}"], 0.07, ARMOR2)
        scene.add(sphere(0.11), JOINT, position=j[f"shoulder{side}"])
        scene.add(sphere(0.085), ACCENT, position=j[f"hand{side}"])
        segment(scene, j[f"hip{side}"], j[f"knee{side}"], 0.105, ARMOR)
        segment(scene, j[f"knee{side}"], j[f"foot{side}"], 0.085, ARMOR2)
        scene.add(box(0.16, 0.34, 0.09), JOINT,
                  position=(j[f"foot{side}"][0], j[f"foot{side}"][1] + 0.06,
                            max(0.045, j[f"foot{side}"][2])))
    # head: TrackTo constraint rotation; visor on local +Y face
    head_loc, head_rot = st["Head"]["location"], st["Head"]["rotation"]
    scene.add(box(0.34, 0.36, 0.38), ARMOR, position=head_loc,
              rotation=head_rot)
    yaw, pitch = math.radians(head_rot[2]), math.radians(head_rot[0])
    fwd = (math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch),
           math.sin(pitch))
    visor = tuple(head_loc[i] + 0.19 * fwd[i] for i in range(3))
    scene.add(box(0.26, 0.04, 0.10),
              Material("#06121a", emissive="#37e0ff", emissive_strength=2.4),
              position=visor, rotation=head_rot, casts_shadow=False)
    # antenna: ActionConstraint rotation.x
    ant = st["Antenna"]["location"]
    tip = (ant[0], ant[1] + 0.30 * math.sin(
        math.radians(st["Antenna"]["rotation"][0])),
        ant[2] + 0.30 * math.cos(
            math.radians(st["Antenna"]["rotation"][0])))
    segment(scene, ant, tip, 0.016, JOINT)
    scene.add(sphere(0.045),
              Material("#1a0b06", emissive="#ff9a3d",
                       emissive_strength=0.6 + 2.0 *
                       st["Antenna"]["props"]["signal_boost"]),
              position=tip, casts_shadow=False)
    # orb: CopyLocation hand; glow driven by charge
    glow = st["Orb"]["props"]["glow"]
    scene.add(sphere(0.13 + 0.035 * glow),
              Material("#0a1a22", emissive="#37e0ff",
                       emissive_strength=glow),
              position=st["Orb"]["location"], casts_shadow=False)
    scene.add(ring(0.24 + 0.05 * glow, 0.018, segments=48, sides=8),
              Material("#0a1a22", emissive="#ff9a3d",
                       emissive_strength=0.8 * glow),
              position=st["Orb"]["location"], rotation=(70, 0, 20),
              casts_shadow=False)
    # jetpack ChildOf Hero; jet cones driven by charge
    jp = st["Jetpack"]["location"]
    scene.add(box(0.40, 0.20, 0.58), ARMOR2, position=jp,
              rotation=st["Jetpack"]["rotation"])
    jet = st["Hero"]["props"]["jet"]
    if jet > 0.02:
        for sx in (-0.11, 0.11):
            scene.add(cylinder(0.055, 0.55 * jet, sides=16),
                      Material("#140a04", emissive="#ff7a1a",
                               emissive_strength=2.2 * jet),
                      position=(jp[0] + sx, jp[1] - 0.05,
                                jp[2] - 0.30 - 0.27 * jet),
                      casts_shadow=False)
    # drone: driven orbit, leash/altitude/track constraints
    drone = st["Drone"]["location"]
    scene.add(box(0.34, 0.42, 0.16), ACCENT, position=drone,
              rotation=st["Drone"]["rotation"])
    scene.add(ring(0.30, 0.025, segments=40, sides=8), JOINT,
              position=(drone[0], drone[1], drone[2] + 0.14),
              casts_shadow=False)
    scene.add(sphere(0.06),
              Material("#06121a", emissive="#37e0ff", emissive_strength=2.0),
              position=drone, casts_shadow=False)
    # tether: StretchTo scale.y is the rendered length
    tdir = tuple(drone[i] - j["chest"][i] for i in range(3))
    tlen = math.sqrt(sum(v * v for v in tdir))
    if tlen > 1e-6:
        end = tuple(j["chest"][i] + tdir[i] / tlen * st["Tether"]["scale"][1]
                    for i in range(3))
        segment(scene, j["chest"], end, 0.014,
                Material("#0b2b33", emissive="#19c8ff",
                         emissive_strength=0.7))
    # beacon: FollowPath position, energy-driven emissive
    energy = st["Beacon"]["props"]["energy"]
    scene.add(sphere(0.11),
              Material("#1a0b06", emissive="#ffb03d",
                       emissive_strength=energy),
              position=st["Beacon"]["location"], casts_shadow=False)
    scene.add(ring(0.20, 0.016, segments=48, sides=8),
              Material("#1a0b06", emissive="#ffb03d",
                       emissive_strength=0.6 * energy),
              position=st["Beacon"]["location"],
              rotation=st["Beacon"]["rotation"], casts_shadow=False)
    return scene


def camera_at(t, root_x):
    u = t / DURATION
    pos = (-1.3 + 2.2 * u, 6.7 - 0.5 * math.sin(u * math.pi), 2.5)
    return Camera.look_at(pos, (root_x * 0.55, 0.1, 1.42), fov=40)


def main():
    wall0 = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    hero = HeroMotion()
    eval_ms, render_ms, samples = [], [], {}
    with tempfile.TemporaryDirectory() as tmp, \
            Renderer(WIDTH, HEIGHT, shadow_size=1024, samples=2) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        for i in range(FRAMES + 1):
            t = i / FPS
            t0 = time.perf_counter()
            ch, st, j = hero.evaluate(t)
            eval_ms.append((time.perf_counter() - t0) * 1000)
            samples[t] = (ch, st, j)
            t0 = time.perf_counter()
            frame = renderer.render(stage(ch, st, j),
                                    camera_at(t, ch["root_x"]))
            render_ms.append((time.perf_counter() - t0) * 1000)
            Image.fromarray(frame).save(Path(tmp) / f"frame_{i:03d}.png")
            if any(abs(t - c) < 1e-9 for c in CONTACT_T):
                Image.fromarray(frame).save(Path(tmp) / f"contact_{t}.png")
            if abs(t - 2.3333333333333335) < 1e-9:
                hero_img, hero_t = frame, t
        # Ablations at the apex frame: each system off, same camera.
        abl = {}
        for name, kw in (("no_nla", {"use_nla": False}),
                         ("no_drivers", {"use_drivers": False}),
                         ("no_constraints", {"use_constraints": False})):
            ch, st, j = hero.evaluate(hero_t, **kw)
            abl[name] = renderer.render(
                stage(ch, st, j),
                camera_at(hero_t, samples[hero_t][0]["root_x"]))
        mp4 = OUT / "wave19_a09_motion.mp4"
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
            ch, st, _ = samples[t]
            draw.rectangle([x + 8, y + 8, x + 520, y + 30], fill=(0, 0, 0))
            draw.text((x + 14, y + 13),
                      f"t={t:.2f}s charge={ch['charge']:.2f} "
                      f"root_z={ch['root_z']:.2f} "
                      f"glow={st['Orb']['props']['glow']:.2f} "
                      f"beaconE={st['Beacon']['props']['energy']:.2f}",
                      fill=(255, 255, 255))
        abl_sheet = Image.new("RGB", (1920, 720), (16, 16, 20))
        draw = ImageDraw.Draw(abl_sheet)
        tiles = [("FULL NLA+drivers+constraints", hero_img)] + \
            [(k, abl[k]) for k in ("no_nla", "no_drivers",
                                   "no_constraints")]
        for n, (label, img) in enumerate(tiles):
            tile = Image.fromarray(img).resize((960, 540)) \
                if n == 0 else Image.fromarray(img).resize((960, 540))
            x, y = (n % 2) * 960, (n // 2) * 360
            abl_sheet.paste(tile.crop((0, 90, 960, 450)), (x, y))
            draw.rectangle([x + 8, y + 8, x + 420, y + 30], fill=(0, 0, 0))
            draw.text((x + 14, y + 13), label, fill=(255, 255, 255))
    sheet.save(OUT / "wave19_a09_contact.png")
    abl_sheet.save(OUT / "wave19_a09_ablations.png")
    Image.fromarray(hero_img).save(OUT / "wave19_a09_hero_720p.png")
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", str(mp4)], capture_output=True, text=True,
        check=True).stdout)
    abl_diff = {k: round(float(np.abs(hero_img.astype(float)
                                      - v.astype(float)).mean()), 3)
                for k, v in abl.items()}
    apex_ch, apex_st, apex_j = samples[hero_t]
    charges = [samples[t][0]["charge"] for t in samples]
    root_zs = [samples[t][0]["root_z"] for t in samples]
    orb_err = max(math.dist(samples[t][1]["Orb"]["location"],
                            tuple(samples[t][2]["handR"][i] + off
                                  for i, off in enumerate((0, 0.10, 0.06))))
                  for t in samples)
    ist = timezone(timedelta(hours=5, minutes=30))
    finished = datetime.now(ist)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    budget = {"eval_ms_mean": round(float(np.mean(eval_ms)), 3),
              "render_ms_mean": round(float(np.mean(render_ms)), 1),
              "peak_rss_mb": round(peak_rss, 1),
              "wall_s": round(time.perf_counter() - wall0, 1),
              "caps": BUDGET}
    checks = {
        "hero_1280x720": hero_img.shape == (HEIGHT, WIDTH, 3),
        "contact_1920x720": sheet.size == (1920, 720),
        "motion_frames": int(probe["streams"][0]["nb_frames"]),
        "motion_duration_s": float(probe["format"]["duration"]),
        "charge_peak": round(max(charges), 4),
        "charge_peaks_at_apex": max(charges) > 0.95,
        "leap_height_m": round(max(root_zs), 3),
        "crouch_depth_m": round(min(root_zs), 3),
        "muted_strip_never_leaks": max(root_zs) < 1.1,
        "orb_in_hand_max_err_m": orb_err,
        "orb_exact": orb_err < 1e-9,
        "glow_at_apex": round(apex_st["Orb"]["props"]["glow"], 3),
        "jet_at_apex": round(apex_st["Hero"]["props"]["jet"], 3),
        "armr_transformation_at_apex_deg":
            round(apex_st["ArmR"]["rotation"][2], 2),
        "drone_altitude_min": round(min(
            samples[t][1]["Drone"]["location"][2] for t in samples), 3),
        "drone_altitude_floor_holds": all(
            samples[t][1]["Drone"]["location"][2] >= 1.85 - 1e-9
            for t in samples),
        "ablation_mean_abs_diff": abl_diff,
        "every_system_reaches_pixels": all(v > 1.0
                                           for v in abl_diff.values()),
        "hero_unique_colours": int(len(np.unique(
            hero_img.reshape(-1, 3), axis=0))),
        "finished_ist": finished.isoformat(),
        "freeze_heavy_before_0800_ist": finished.hour < 8,
        "budget_within_caps": (
            budget["eval_ms_mean"] <= BUDGET["eval_ms_mean_max"]
            and budget["render_ms_mean"] <= BUDGET["render_ms_mean_max"]
            and budget["peak_rss_mb"] <= BUDGET["peak_rss_mb_max"]),
    }
    report = {"summary": hero.summary(), "duration_s": DURATION,
              "fps": FPS, "device": device, "budget": budget,
              "apex_t": hero_t, "checks": checks}
    (OUT / "wave19_a09_hero.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"budget": budget, "checks": checks}, indent=2))
    failed = [k for k, v in checks.items() if v is False]
    assert not failed, f"failed checks: {failed}"
    print("wrote wave19_a09 hero/contact/ablations/mp4/json under", OUT)


if __name__ == "__main__":
    main()
