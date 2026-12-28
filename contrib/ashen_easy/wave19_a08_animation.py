"""Wave19 A08: rich animation scene, >=2 s at 720p (local only).

Freeze08: this file + proof/wave19_a08_* are the only writes; no shared
module (animation.py / Ashen Core / other agents' files) is modified.

One 2.5 s take (60 frames, 24 fps, 1280x720) driven for real by
ashen_easy.animation:
  * Shot = OrbitPath camera + LookAtConstraint tracking the hero +
    NLA Mixer (repeating walk clip, additive wave strip w/ blend in/out)
  * Tracks with distinct easings: hero path (vector), bouncing balls
    (bounce_out), gate (ease_in_out_cubic), pendulum, elevator, sun
  * FCurve + Cycles/Noise modifiers: beacon pulse / sparkle scale
Scene: articulated walking/waving robot hero, gyro rings + orbiting
moons around a floating core, windmill, pendulum, sliding gate,
elevator + crate, conveyor rollers + crates, 5 bouncing balls,
120 spiralling sparkles, pulsing emissive towers.  Sun swings too.

Writes proof/wave19_a08_motion.mp4, wave19_a08_hero_720p.png,
wave19_a08_contact.png, wave19_a08_proof.json (asserted checks).
Run: xvfb-run -a /tmp/ashen18-venv/bin/python wave19_a08_animation.py
"""
import json
import math
import resource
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
import animation as anim  # noqa: E402
from ashen_core import (Camera, Material, Mesh, Renderer, Scene, Sun,  # noqa: E402
                        box, cylinder, lathe, ring)

OUT = HERE / "proof"
WIDTH, HEIGHT, FPS, DURATION = 1280, 720, 24, 2.5
FRAMES = int(DURATION * FPS)              # 60
CONTACT_T = (0.0, 0.5, 1.0, 1.25, 2.0, 2.4583333333333335)
BUDGET = {"objects_min": 180, "animated_channels_min": 25,
          "render_ms_mean_max": 4000.0, "peak_rss_mb_max": 1200.0}

# ---------------------------------------------------------------- meshes
def sphere(r, sides=28, rows=13):
    prof = []
    for i in range(rows):
        a = -math.pi / 2 + math.pi * i / (rows - 1)
        prof.append((max(0.02 * r, r * math.cos(a)), r * math.sin(a)))
    return lathe(prof, sides=sides)

M = {
    "ground": box(22, 15, 0.24), "wall": box(22, 0.4, 8),
    "plinth": cylinder(1.5, 0.16, sides=56),
    "torso": box(0.62, 0.44, 0.78), "pelvis": box(0.52, 0.4, 0.3),
    "head": sphere(0.34), "eye": sphere(0.055, 14, 8),
    "arm": box(0.16, 0.16, 0.72), "leg": box(0.2, 0.2, 0.82),
    "hand": sphere(0.11, 16, 9), "foot": box(0.34, 0.2, 0.12),
    "antenna": cylinder(0.025, 0.42, sides=10),
    "core": sphere(0.52, 36, 17), "moon": sphere(0.13, 18, 10),
    "ball": sphere(0.3, 26, 13),
    "gyro1": ring(1.05, 0.05, segments=72, sides=10),
    "gyro2": ring(1.28, 0.04, segments=72, sides=10),
    "gyro3": ring(0.82, 0.045, segments=64, sides=10),
    "column": cylinder(0.22, 4.6, sides=24),
    "tower": box(0.9, 0.9, 5.2), "strip": box(0.12, 0.06, 4.4),
    "blade": box(0.18, 0.06, 1.5), "hub": sphere(0.2, 18, 10),
    "rod": cylinder(0.035, 2.2, sides=10), "bob": sphere(0.34, 26, 13),
    "gate": box(1.7, 0.18, 3.4), "crate": box(0.62, 0.62, 0.62),
    "platform": box(1.5, 1.5, 0.14), "roller": cylinder(0.16, 1.1, sides=20),
    "belt": box(7.5, 1.3, 0.18), "spark": box(0.07, 0.07, 0.07),
    "flagpole": cylinder(0.03, 2.6, sides=10),
    "flag": box(0.85, 0.04, 0.5), "arch": ring(2.6, 0.12, segments=72, sides=12),
}
MAT = {
    "ground": Material("#2e3540", roughness=0.95),
    "wall": Material("#1b2029", roughness=0.95),
    "plinth": Material("#59626e", roughness=0.4, metallic=0.6),
    "body": Material("#0e7c86", roughness=0.45, metallic=0.25),
    "body2": Material("#e8e3d8", roughness=0.4),
    "dark": Material("#232830", roughness=0.6, metallic=0.4),
    "accent": Material("#d94f30", roughness=0.5),
    "gold": Material("#d9b96a", roughness=0.32, metallic=0.85),
    "copper": Material("#b87333", roughness=0.35, metallic=0.9),
    "chrome": Material("#c9d4dc", roughness=0.18, metallic=0.95),
    "violet": Material("#6c4bd8", roughness=0.45),
    "green": Material("#2fae6e", roughness=0.55),
    "pink": Material("#d84b8a", roughness=0.5),
    "blue": Material("#2b6fd9", roughness=0.5),
    "crate": Material("#8a6b42", roughness=0.85),
    "eye": Material("#0a0a0a", emissive="#19d3ff", emissive_strength=2.4),
}
BALL_MATS = [MAT[k] for k in ("accent", "gold", "green", "pink", "blue")]
MOON_MATS = [MAT[k] for k in ("gold", "copper", "chrome", "violet", "pink", "green")]

# ------------------------------------------------------------- animation
walk = anim.Clip("walk", {
    "bob": [(0, 0.0, "ease_in_out"), (0.25, 0.07, "ease_in_out"),
            (0.5, 0.0, "ease_in_out"), (0.75, 0.07, "ease_in_out"), (1, 0.0)],
    "arm_swing": [(0, -38, "ease_in_out"), (0.5, 38, "ease_in_out"), (1, -38)],
    "leg_swing": [(0, 34, "ease_in_out"), (0.5, -34, "ease_in_out"), (1, 34)],
    "head_yaw": [(0, -14, "ease_in_out"), (0.5, 14, "ease_in_out"), (1, -14)],
    "lean": [(0, 4, "ease_in_out"), (0.5, 7, "ease_in_out"), (1, 4)],
})
wave = anim.Clip("wave", {   # additive right-arm raise, blended in/out
    "wave_raise": [(0, 0, "back_out"), (0.4, 150, "ease_in_out"),
                   (0.7, 128, "ease_in_out"), (1.0, 150)],
})
mixer = anim.Mixer([
    anim.Layer("base", [anim.Strip(walk, repeat=3)]),
    anim.Layer("top", [anim.Strip(wave, start=0.9, blend_in=0.35,
                                   blend_out=0.4, mode="add")]),
], base={"bob": 0.0, "arm_swing": 0.0, "leg_swing": 0.0,
         "head_yaw": 0.0, "lean": 0.0, "wave_raise": 0.0})

hero_path = anim.Track("hero_pos", [
    (0, (-2.6, 0.6, 0.0), "ease_in_out"), (1.25, (0.0, 0.9, 0.0), "ease_in_out"),
    (2.5, (2.6, 0.6, 0.0))])
gate = anim.Track("gate", [(0, 0.0, "ease_in_out_cubic"),
                           (1.4, 1.0, "ease_in_out_cubic"), (2.5, 0.25)])
elevator = anim.Track("elevator", [(0, 0.0, "ease_in_out"), (1.25, 2.2, "bounce_out"),
                                   (2.5, 0.4)])
pendulum = anim.Track("pendulum", [(0, -42, "ease_in_out_sine"),
                                   (0.625, 42, "ease_in_out_sine"),
                                   (1.25, -42, "ease_in_out_sine"),
                                   (1.875, 42, "ease_in_out_sine"), (2.5, -42)])
sun_az = anim.Track("sun", [(0, -50, "ease_in_out"), (2.5, 45)])
core_z = anim.Track("core_z", [(0, 3.1, "elastic_out"), (1.25, 3.75, "ease_in_out"),
                               (2.5, 3.25)])
balls = [anim.Track(f"ball{i}", [(0, 1.0, "bounce_out"), (1.25, 0.0, "ease_in"),
                                 (2.5, 1.0)], extrapolation="clamp")
         for i in range(5)]
beacon = anim.FCurve("beacon", 0, [(0, 0.6, "linear"), (12, 2.6), (24, 0.6)])
beacon.add_modifier(anim.CyclesModifier("repeat", "repeat"))
sparkle = anim.FCurve("sparkle", 0, [(0, 1.0), (60, 1.0)])
sparkle.add_modifier(anim.NoiseModifier(0.45, 0.3, seed=8, depth=2))

shot = anim.Shot(
    camera=anim.orbit(target=(0, 0, 1.5), radius=(9.6, 7.8),
                      azimuth=(52, 128), elevation=(17, 9),
                      duration=DURATION, easing="ease_in_out", fov=(46, 40)),
    clip=mixer,
    constraints=[anim.LookAtConstraint(
        lambda t: (hero_path.sample(t)[0] * 0.55, 0.2, 1.55))],
    duration=DURATION)

CHANNELS = (["bob", "arm_swing", "leg_swing", "head_yaw", "lean", "wave_raise",
             "hero_pos.x", "hero_pos.y", "gate", "elevator", "pendulum",
             "sun_az", "core_z", "beacon", "sparkle", "camera.azimuth",
             "camera.radius", "camera.fov", "windmill", "gyro1", "gyro2",
             "gyro3", "conveyor", "flag_wave"] +
            [f"ball{i}" for i in range(5)] + [f"moon{i}" for i in range(6)])


def build_scene(t, values):
    hx, hy, _ = hero_path.sample(t)
    bob, swing = values["bob"], values["arm_swing"]
    leg, yaw = values["leg_swing"], math.radians(values["head_yaw"])
    raise_r = values.get("wave_raise", 0.0)
    az = math.radians(sun_az.sample(t))
    scene = Scene(sun=Sun(direction=(math.sin(az), 0.45, 0.85), power=1.7),
                  ambient=0.32, fog=0.004)
    pulse = max(0.2, beacon.evaluate(t * FPS))
    glow_cyan = Material("#02141a", emissive="#19d3ff", emissive_strength=pulse)
    glow_orange = Material("#1a0d02", emissive="#ff9a3d", emissive_strength=pulse)

    scene.add(M["ground"], MAT["ground"], position=(0, 0, -0.24))
    scene.add(M["wall"], MAT["wall"], position=(0, -4.6, -0.24))
    scene.add(M["plinth"], MAT["plinth"], position=(0, 0.7, 0.0))
    scene.add(M["arch"], glow_cyan, position=(0, -4.2, 2.7),
              rotation=(90, 0, 0), casts_shadow=False)
    for sx, gm in ((-5.6, glow_orange), (5.6, glow_cyan)):
        scene.add(M["tower"], MAT["dark"], position=(sx, -3.6, 0))
        scene.add(M["strip"], gm, position=(sx, -3.1, 0.3), casts_shadow=False)
    for i, cx in enumerate((-4.2, -2.1, 2.1, 4.2)):
        scene.add(M["column"], MAT["chrome"] if i % 2 else MAT["copper"],
                  position=(cx, -3.4, 0))
        scene.add(M["hub"], glow_orange if i % 2 else glow_cyan,
                  position=(cx, -3.4, 4.85), casts_shadow=False)

    # --- hero robot (faces +X, walks -2.6 -> +2.6, waves mid-take)
    hip_z = 0.95 + bob
    for side, phase in ((-1, 1), (1, -1)):        # legs, opposite phase
        a = math.radians(leg * phase)
        scene.add(M["leg"], MAT["dark"], position=(hx, hy + 0.16 * side, hip_z),
                  rotation=(0, 180 + leg * phase, 0))
        scene.add(M["foot"], MAT["accent"],
                  position=(hx + 0.82 * math.sin(a) + 0.06, hy + 0.16 * side,
                            max(0.0, hip_z - 0.82 * math.cos(a) - 0.1)))
    scene.add(M["pelvis"], MAT["body2"], position=(hx, hy, hip_z))
    scene.add(M["torso"], MAT["body"], position=(hx, hy, hip_z + 0.28),
              rotation=(0, values["lean"], 0))
    scene.add(M["strip"], glow_cyan, position=(hx + 0.33, hy, hip_z + 0.45),
              scale=(1, 1, 0.12), casts_shadow=False)
    sh_z = hip_z + 0.95
    for side, phase, extra in ((-1, -1, 0.0), (1, 1, raise_r)):
        ang = swing * phase + extra
        scene.add(M["arm"], MAT["body2"], position=(hx, hy + 0.34 * side, sh_z),
                  rotation=(0, 180 + ang, 0))
        a = math.radians(ang)
        scene.add(M["hand"], MAT["accent"],
                  position=(hx + 0.72 * math.sin(a), hy + 0.34 * side,
                            sh_z - 0.72 * math.cos(a)))
    head = (hx + 0.08, hy, sh_z + 0.42)
    scene.add(M["head"], MAT["body2"], position=head)
    for side in (-1, 1):                          # eyes follow head yaw
        ex = head[0] + 0.3 * math.cos(yaw) - 0.13 * side * math.sin(yaw)
        ey = head[1] + 0.3 * math.sin(yaw) + 0.13 * side * math.cos(yaw)
        scene.add(M["eye"], MAT["eye"], position=(ex, ey, head[2] + 0.05),
                  casts_shadow=False)
    scene.add(M["antenna"], MAT["chrome"], position=(head[0], head[1], head[2] + 0.3))
    scene.add(M["eye"], glow_orange, position=(head[0], head[1], head[2] + 0.78),
              scale=1.6, casts_shadow=False)

    # --- gyro core + moons (back centre, above gate)
    cz = core_z.sample(t)
    scene.add(M["core"], MAT["violet"], position=(0, -2.6, cz))
    scene.add(M["gyro1"], MAT["gold"], position=(0, -2.6, cz),
              rotation=(t * 140, t * 60, 0))
    scene.add(M["gyro2"], glow_cyan, position=(0, -2.6, cz),
              rotation=(90, t * 110, t * 40), casts_shadow=False)
    scene.add(M["gyro3"], MAT["copper"], position=(0, -2.6, cz),
              rotation=(t * 70, 90, t * 170))
    for i in range(6):
        a = t * (1.6 + 0.22 * i) + i * math.tau / 6
        r = 1.7 + 0.16 * math.sin(t * 2 + i)
        scene.add(M["moon"], MOON_MATS[i],
                  position=(r * math.cos(a), -2.6 + 0.55 * math.sin(a),
                            cz + 0.5 * math.sin(a * 2 + i)))

    # --- sliding gate (opens, partly closes)
    g = gate.sample(t) * 1.55
    for side in (-1, 1):
        scene.add(M["gate"], MAT["blue"] if side < 0 else MAT["pink"],
                  position=(side * (0.87 + g), -4.25, 0))

    # --- windmill (left) + pendulum (right of gate)
    wx, wy, wz = -4.6, -1.6, 3.3
    scene.add(M["column"], MAT["dark"], position=(wx, wy, 0), scale=(1, 1, 0.72))
    for i in range(4):
        scene.add(M["blade"], BALL_MATS[i % 5], position=(wx, wy + 0.15, wz),
                  rotation=(0, t * 220 + i * 90, 0))
    scene.add(M["hub"], MAT["gold"], position=(wx, wy + 0.2, wz))
    pa = math.radians(pendulum.sample(t))
    px, py, pz = 4.6, -1.8, 4.4
    scene.add(M["rod"], MAT["chrome"], position=(px, py, pz),
              rotation=(0, 180 + pendulum.sample(t), 0))
    scene.add(M["bob"], MAT["accent"],
              position=(px + 2.2 * math.sin(pa), py, pz - 2.2 * math.cos(pa)))

    # --- elevator + crate (right), conveyor + crates (front)
    ez = elevator.sample(t)
    scene.add(M["platform"], MAT["chrome"], position=(4.4, 1.2, ez))
    scene.add(M["crate"], MAT["crate"], position=(4.4, 1.2, ez + 0.14),
              rotation=(0, 0, t * 35))
    scene.add(M["belt"], MAT["dark"], position=(0, 3.1, 0.28))
    for i in range(9):
        scene.add(M["roller"], MAT["copper"], position=(-3.4 + i * 0.85, 3.1, 0.55),
                  rotation=(90, 0, 0))
    for i in range(4):
        cx = -3.6 + ((t * 1.5 + i * 1.9) % 7.2)
        scene.add(M["crate"], BALL_MATS[i], position=(cx, 3.1, 0.72),
                  scale=0.72, rotation=(0, 0, 8 * math.sin(t * 3 + i)))

    # --- bouncing balls (bounce_out, staggered by phase shift)
    for i in range(5):
        u = balls[i].sample((t + i * 0.31) % DURATION)
        scene.add(M["ball"], BALL_MATS[i],
                  position=(-3.6 + i * 1.8, 2.15, 0.26 + 1.45 * u),
                  scale=(1 + 0.18 * (1 - u), 1 + 0.18 * (1 - u), 0.78 + 0.22 * u))

    # --- flags + spiralling sparkles
    for sx, fm in ((-3.2, MAT["accent"]), (3.2, MAT["green"])):
        scene.add(M["flagpole"], MAT["chrome"], position=(sx, -2.9, 0))
        scene.add(M["flag"], fm, position=(sx + 0.44, -2.9, 2.15),
                  rotation=(0, 14 * math.sin(t * 6 + sx), 10 * math.sin(t * 5 + sx)))
    sp = max(0.3, sparkle.evaluate(t * FPS))
    for i in range(120):
        a = i * 2.39996 + t * 2.2                  # golden-angle spiral
        r = 0.9 + 3.4 * ((i * 37 % 120) / 120)
        z = 0.4 + 3.6 * ((i * 53 % 120) / 120) + 0.25 * math.sin(t * 3 + i)
        scene.add(M["spark"], glow_cyan if i % 3 else glow_orange,
                  position=(r * math.cos(a), 0.2 + 0.75 * r * math.sin(a), z),
                  rotation=(t * 180 + i, t * 120, i * 7),
                  scale=sp * 0.62 * (0.7 + (i % 4) * 0.25), casts_shadow=False)
    return scene


def main():
    wall0 = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    render_ms, samples, hero = [], {}, None
    object_count = 0
    with tempfile.TemporaryDirectory() as tmp, \
            Renderer(WIDTH, HEIGHT, shadow_size=1024, samples=2) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        for i in range(FRAMES):
            t = i / FPS
            frame = shot.sample(t)
            scene = build_scene(t, frame.values)
            object_count = len(scene.objects)
            cam = Camera.look_at(frame.eye, frame.target, frame.fov)
            t0 = time.perf_counter()
            img = renderer.render(scene, cam)
            render_ms.append((time.perf_counter() - t0) * 1000)
            Image.fromarray(img).save(Path(tmp) / f"frame_{i:03d}.png")
            if i in (0, 12, 24, 30, 48, 59):
                samples[i] = img
                Image.fromarray(img).save(Path(tmp) / f"contact_{i}.png")
            if i == 30:
                hero = img
            if i % 12 == 11:
                print(f"frame {i + 1}/{FRAMES} render={render_ms[-1]:.0f}ms "
                      f"objects={object_count}", flush=True)
        mp4 = OUT / "wave19_a08_motion.mp4"
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-framerate", str(FPS), "-i", str(Path(tmp) / "frame_%03d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
                        str(mp4)], check=True)
        sheet = Image.new("RGB", (1920, 720), (16, 16, 20))
        draw = ImageDraw.Draw(sheet)
        for n, i in enumerate((0, 12, 24, 30, 48, 59)):
            tile = Image.open(Path(tmp) / f"contact_{i}.png").resize((640, 360))
            x, y = (n % 3) * 640, (n // 3) * 360
            sheet.paste(tile, (x, y))
            draw.rectangle([x + 8, y + 8, x + 300, y + 30], fill=(0, 0, 0))
            draw.text((x + 14, y + 13), f"t={i / FPS:.2f}s frame {i}",
                      fill=(255, 255, 255))
    sheet.save(OUT / "wave19_a08_contact.png")
    Image.fromarray(hero).save(OUT / "wave19_a08_hero_720p.png")
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", str(mp4)], capture_output=True, text=True,
        check=True).stdout)
    dur = float(probe["format"]["duration"])
    # motion proof: mean abs pixel diff between sampled frames
    idx = sorted(samples)
    diffs = [round(float(np.abs(samples[a].astype(float)
                                 - samples[b].astype(float)).mean()), 2)
             for a, b in zip(idx, idx[1:])]
    wave_peak = max(shot.sample(t / FPS).values.get("wave_raise", 0)
                    for t in range(FRAMES))
    budget = {"objects_per_frame": object_count,
              "animated_channels": len(CHANNELS),
              "render_ms_mean": round(float(np.mean(render_ms)), 1),
              "render_ms_max": round(float(np.max(render_ms)), 1),
              "peak_rss_mb": round(
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
              "wall_s": round(time.perf_counter() - wall0, 1), "caps": BUDGET}
    checks = {
        "hero_1280x720": hero.shape == (HEIGHT, WIDTH, 3),
        "contact_1920x720": sheet.size == (1920, 720),
        "mp4_1280x720": (probe["streams"][0]["width"],
                         probe["streams"][0]["height"]) == (WIDTH, HEIGHT),
        "mp4_frames": int(probe["streams"][0]["nb_frames"]),
        "duration_s": dur, "duration_at_least_2s": dur >= 2.0,
        "fps": FPS, "objects_per_frame": object_count,
        "rich_scene_objects": object_count >= BUDGET["objects_min"],
        "animated_channels": len(CHANNELS),
        "rich_animation_channels": len(CHANNELS) >= BUDGET["animated_channels_min"],
        "frame_mean_abs_diffs": diffs,
        "every_sample_moves": all(d > 2.0 for d in diffs),
        "wave_raise_peak_deg": round(wave_peak, 1),
        "wave_fires": wave_peak > 100,
        "hero_travel_m": round(hero_path.sample(DURATION)[0]
                               - hero_path.sample(0)[0], 2),
        "gate_opens": gate.sample(1.4) == 1.0,
        "beacon_cycles": abs(beacon.evaluate(0) - beacon.evaluate(24)) < 1e-9,
        "hero_unique_colours": int(len(np.unique(hero.reshape(-1, 3), axis=0))),
        "budget_within_caps": (
            budget["render_ms_mean"] <= BUDGET["render_ms_mean_max"]
            and budget["peak_rss_mb"] <= BUDGET["peak_rss_mb_max"]),
    }
    report = {"wave": 19, "agent": "A08", "duration_s": DURATION, "fps": FPS,
              "frames": FRAMES, "device": device, "budget": budget,
              "channels": CHANNELS, "checks": checks}
    (OUT / "wave19_a08_proof.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"budget": budget, "checks": checks}, indent=2))
    failed = [k for k, v in checks.items() if v is False]
    assert not failed, f"failed checks: {failed}"
    print(f"wrote {OUT}/wave19_a08_motion.mp4 + hero/contact/proof.json")


if __name__ == "__main__":
    main()
