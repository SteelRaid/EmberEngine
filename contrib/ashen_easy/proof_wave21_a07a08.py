"""Wave21 A07 sub4-6 + A08 sub3-5 proof: hero 720p, on/off, budget.

One 250-frame 1280x720 take (24 fps) composing, in final pixels:
  A07 sub4  10,000-segment Catmull-Rom curve swept to a gold tube
  A07 sub5  30 lamps scattered along that curve + an orb animated
            along it (follow_curve_pose)
  A07 sub6  external font file (LiberationSerif-Bold.ttf, explicit
            path, hashed) as extruded text + imported SVG curve
            (proof/wave11_freestyle.svg longest path, hashed) as tube
  A08 sub3  F-curve modifiers (Cycles/Noise/Limits/FNG/Stepped)
            driving pulse/bob/beacon, baked with bake_fcurve and
            Mixer.bake; the orb rides the BAKED bob curve
  A08 sub4  250 frames at 720p inside the predeclared budget below
  A08 sub5  rigged humanoid (armature FK wave/walk) + XPBD cloth
            flag + orbiting LookAt camera, all animated together

PREDECLARED BUDGET (declared before running, asserted in JSON):
  10k curve sample+tube build      <= 5 s
  render mean per 720p frame       <= 1200 ms
  total wall (build+250f+encode)   <= 600 s
  peak RSS                         <= 1500 MiB
Freeze: finish before 07:40 IST (recorded + asserted in JSON).
On/off contact: hero / no_curve / no_motion / no_text_svg.

Run: xvfb-run -a env PYTHONDONTWRITEBYTECODE=1 python3 \\
  contrib/ashen_easy/proof_wave21_a07a08.py
Preview: --preview (640x360, 12 frames, no budget asserts)
"""
import argparse
import hashlib
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                 # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw

from ashen_core.renderer import Renderer
from ashen_core.scene import Camera, Material, Mesh, Scene, Sun
from ashen_core import box, cylinder, lathe
from ashen_easy import animation as anim
from ashen_easy.cloth import flag as cloth_flag
from ashen_easy.rigging import humanoid
from ashen_easy.scene_graph import IndexedMesh, cylinder_mesh
from ashen_easy.text3d import text_object
from ashen_easy.wave19_a07_modifiers import to_indexed
from ashen_easy.wave21_a07a08 import (
    bake_fcurve, catmull_rom_sample, curve_length, curve_tube_fast,
    follow_curve_pose, import_svg_curve, scatter_along_curve)

W, H, FPS, FRAMES = 1280, 720, 24, 250
DURATION = FRAMES / FPS
BUDGET = {"curve_build_s_max": 5.0, "render_ms_mean_max": 1200.0,
          "wall_s_max": 600.0, "rss_mib_max": 1500.0}
OUT = HERE / "proof"
IST = timezone(timedelta(hours=5, minutes=30))
FONT = Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf")
SVG = OUT / "wave11_freestyle.svg"
CTRL = [(-4.6, -1.4, 0.5), (-2.3, -0.4, 1.6), (0.0, -1.8, 2.3),
        (2.3, -0.4, 1.5), (4.6, -1.4, 0.6)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def core_mesh(indexed, smooth=True):
    verts = [tuple(v) for v in indexed.vertices]
    tris = [tri for _fi, tri in indexed.triangulate()]
    if smooth:
        acc = [[0.0, 0.0, 0.0] for _ in verts]
        for tri in tris:
            a, b, c = (verts[i] for i in tri)
            u = tuple(b[k] - a[k] for k in range(3))
            v = tuple(c[k] - a[k] for k in range(3))
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                 u[0] * v[1] - u[1] * v[0])
            for i in tri:
                for k in range(3):
                    acc[i][k] += n[k]
        normals = []
        for n in acc:
            ln = math.sqrt(sum(x * x for x in n)) or 1.0
            normals.append(tuple(x / ln for x in n))
        pos, nor = [], []
        for tri in tris:
            a, b, c = (verts[i] for i in tri)
            u = tuple(b[k] - a[k] for k in range(3))
            v = tuple(c[k] - a[k] for k in range(3))
            if sum((u[1] * v[2] - u[2] * v[1]) ** 2
                   + (u[2] * v[0] - u[0] * v[2]) ** 2
                   + (u[0] * v[1] - u[1] * v[0]) ** 2 for _ in (0,)) < 1e-18:
                continue
            for i in tri:
                pos.append(verts[i])
                nor.append(normals[i])
    else:
        expanded = indexed.expanded()
        pos, nor = expanded["positions"], expanded["normals"]
    return Mesh(np.asarray(pos, dtype="f4"), np.asarray(nor, dtype="f4"))


def moved(mesh, dx=0.0, dy=0.0, dz=0.0):
    return IndexedMesh(mesh.name,
                       [(x + dx, y + dy, z + dz) for x, y, z in mesh.vertices],
                       list(mesh.faces))


def sphere_mesh(r, sides=24, rows=13):
    prof = []
    for i in range(rows):
        a = -math.pi / 2 + math.pi * i / (rows - 1)
        prof.append((max(0.02 * r, r * math.cos(a)), r * math.sin(a) - r))
    return lathe(prof, sides=sides)


# ------------------------------------------------------------ animation
walk = anim.Clip("walk", {
    "arm_swing": [(0, -35, "ease_in_out"), (0.5, 35, "ease_in_out"),
                  (1, -35)],
    "leg_swing": [(0, 30, "ease_in_out"), (0.5, -30, "ease_in_out"),
                  (1, 30)],
    "wave_raise": [(0, 0, "ease_in_out"), (0.5, 140, "ease_in_out"),
                   (1, 0)],
    "bob": [(0, 0.0, "ease_in_out"), (0.25, 0.06, "ease_in_out"),
            (0.5, 0.0, "ease_in_out"), (0.75, 0.06, "ease_in_out"),
            (1, 0.0)],
})
mixer = anim.Mixer([anim.Layer("base", [anim.Strip(walk, repeat=11)])],
                   base={"arm_swing": 0.0, "leg_swing": 0.0,
                         "wave_raise": 0.0, "bob": 0.0})
baked_clip = mixer.bake(fps=FPS, name="wave21_baked")

pulse = anim.FCurve("pulse", 0, [(1, 0.7, "linear"), (25, 2.6, "linear"),
                                 (49, 0.7, "linear")])
pulse.add_modifier(anim.CyclesModifier("repeat", "repeat"))
pulse.add_modifier(anim.LimitsModifier(min_y=0.5, max_y=2.8))
bob_fc = anim.FCurve("bob", 2, [(1, 0.0), (250, 0.0)])
bob_fc.add_modifier(anim.FNGModifier("sin", amplitude=0.18, phase=0.0))
bob_fc.add_modifier(anim.NoiseModifier(0.02, 0.05, seed=11, depth=1))
baked_bob, bob_report = bake_fcurve(bob_fc, 1, FRAMES)
baked_pulse, pulse_report = bake_fcurve(pulse, 1, FRAMES)
beacon = anim.FCurve("beacon", 0, [(1, 0.4, "linear"), (250, 2.4, "linear")])
beacon.add_modifier(anim.SteppedModifier(step=25.0))

shot = anim.Shot(
    camera=anim.orbit(target=(0, 0, 1.45), radius=(10.2, 8.8),
                      azimuth=(-122, -58), elevation=(16, 10),
                      duration=DURATION, easing="ease_in_out",
                      fov=(46, 42)),
    constraints=[anim.LookAtConstraint(lambda t: (0.0, -0.2, 1.5))],
    duration=DURATION)

MAT = {
    "ground": Material("#2c333f", roughness=0.95),
    "gold": Material("#e8a83c", roughness=0.28, metallic=0.95),
    "violet": Material("#7a55e0", roughness=0.4, metallic=0.2),
    "stone": Material("#cfc8ba", roughness=0.65),
    "body": Material("#0e7c86", roughness=0.45, metallic=0.25),
    "body2": Material("#e8e3d8", roughness=0.4),
    "accent": Material("#d94f30", roughness=0.5),
    "cloth": Material("#159a8c", roughness=0.7, double_sided=True),
    "dark": Material("#232830", roughness=0.6, metallic=0.4),
}
SPHERE = sphere_mesh(1.0)
POLE = cylinder(0.035, 1.0, sides=10)
GROUND = core_mesh(moved(cylinder_mesh("Ground", radius=7.0, height=0.12,
                                       sides=64), dz=-0.12))


def build_static():
    """10k tube, scatter, SVG tube, external-font text. Timed."""
    t0 = time.perf_counter()
    pts, _tan = catmull_rom_sample(CTRL, segments=10_000)
    tube = curve_tube_fast(pts, radius=0.055, sides=6, taper=(0.4, 1.0))
    curve_build_s = time.perf_counter() - t0
    lamps = scatter_along_curve(pts, count=30, seed=7, lateral_jitter=0.35)
    svg_pts, svg_info = import_svg_curve(SVG, width=4.6, at=(0, -2.8, 2.35))
    svg_tube = curve_tube_fast(svg_pts, radius=0.04, sides=6,
                               name="svg-imported-curve")
    text_obj = text_object("ASHEN", size=0.95, depth=0.22, font=str(FONT),
                           bevel=0.02, bevel_segments=2)
    text = moved(to_indexed(text_obj.mesh), dy=1.9, dz=3.35)
    return {
        "pts": pts, "tube_mesh": core_mesh(tube),
        "tube_verts": len(tube.vertices), "tube_faces": len(tube.faces),
        "curve_length_m": round(curve_length(pts), 3),
        "curve_build_s": round(curve_build_s, 3), "lamps": lamps,
        "svg_mesh": core_mesh(svg_tube), "svg_info": svg_info,
        "svg_faces": len(svg_tube.faces),
        "text_mesh": core_mesh(text, smooth=False),
        "text_faces": len(text.faces), "font_info": text_obj.info,
    }


def rig_meshes(values):
    """Posed humanoid -> [(core Mesh, material)] bone tubes + joints."""
    arm = humanoid(height=2.7)
    swing, leg = values["arm_swing"], values["leg_swing"]
    arm.set_rotation("upper_arm.L", (0, 1, 0), swing)
    arm.set_rotation("upper_arm.R", (0, 1, 0), -swing - values["wave_raise"])
    arm.set_rotation("forearm.R", (0, 1, 0), -25)
    arm.set_rotation("thigh.L", (1, 0, 0), leg)
    arm.set_rotation("thigh.R", (1, 0, 0), -leg)
    arm.set_rotation("shin.L", (1, 0, 0), -max(0.0, -leg) * 0.7)
    arm.set_rotation("shin.R", (1, 0, 0), -max(0.0, leg) * 0.7)
    origin = (-2.7, 0.9, values["bob"])
    out = []
    for name, (head, tail) in arm.joint_positions().items():
        h = tuple(head[k] + origin[k] for k in range(3))
        t = tuple(tail[k] + origin[k] for k in range(3))
        r = 0.16 if name in ("spine", "chest", "hips") else 0.085
        tube = curve_tube_fast([h, t], radius=r, sides=7, name=name)
        mat = MAT["body"] if name in ("spine", "chest", "hips", "neck") \
            else MAT["body2"]
        out.append((core_mesh(tube), mat))
        out.append((SPHERE, MAT["accent"], h, 0.10))
    head_top = arm.tail("head")
    out.append((SPHERE, MAT["body2"],
                tuple(head_top[k] + origin[k] for k in range(3)), 0.30))
    return out


def build_scene(static, frame, cloth, variant="hero"):
    t = frame / FPS
    values = baked_clip.sample(min(t, baked_clip.duration))
    if variant == "no_motion":
        values = baked_clip.sample(0.0)
        frame_eff = 0
    else:
        frame_eff = frame
    scene = Scene(sun=Sun(direction=(-0.48, -0.38, 0.85), power=2.7,
                          color=(1.0, 0.87, 0.70)),
                  ambient=0.40, fog=0.004,
                  horizon=(0.62, 0.66, 0.70), zenith=(0.05, 0.16, 0.32))
    pulse_v = max(0.3, baked_pulse.evaluate(frame_eff + 1))
    glow = Material("#02141a", emissive="#19d3ff",
                    emissive_strength=pulse_v)
    glow_orange = Material("#1a0d02", emissive="#ff9a3d",
                           emissive_strength=max(0.3, beacon.evaluate(frame_eff + 1)))
    scene.add(GROUND, MAT["ground"])
    scene.add(box(6.4, 1.6, 0.4), MAT["stone"], position=(0, 1.9, 0))
    if variant != "no_curve":
        scene.add(static["tube_mesh"], MAT["gold"], casts_shadow=False)
        for lamp in static["lamps"]:
            x, y, z = lamp["position"]
            h = 0.55 * lamp["scale"]
            scene.add(POLE, MAT["dark"], position=(x, y, z - h),
                      scale=(1, 1, h))
            scene.add(SPHERE, glow, position=(x, y, z + 0.05),
                      scale=0.09 * lamp["scale"], casts_shadow=False)
    if variant != "no_text_svg":
        scene.add(static["svg_mesh"], MAT["violet"], casts_shadow=False)
        scene.add(static["text_mesh"], MAT["gold"], casts_shadow=False)
    # orb riding the curve, height from the BAKED bob F-curve
    u = frame_eff / max(FRAMES - 1, 1)
    pose = follow_curve_pose(static["pts"], u)
    ox, oy, oz = pose["position"]
    scene.add(SPHERE, glow_orange,
              position=(ox, oy, oz + 0.38 + baked_bob.evaluate(frame_eff + 1)),
              scale=0.22, casts_shadow=False)
    # rig + cloth
    for item in rig_meshes(values):
        if len(item) == 2:
            scene.add(item[0], item[1])
        else:
            scene.add(item[0], item[1], position=item[2], scale=item[3])
    # cloth's own smooth normals; single-sided faces (double-sided
    # copies would cancel the vertex normals to zero)
    cnorm = cloth.normals()
    cpos, cnor = [], []
    for tri in cloth.faces:
        for i in tri:
            cpos.append(cloth.positions[i])
            cnor.append(cnorm[i])
    scene.add(Mesh(np.asarray(cpos, dtype="f4"),
                   np.asarray(cnor, dtype="f4")), MAT["cloth"])
    scene.add(POLE, MAT["dark"], position=(1.55, 0.9, 0), scale=(1.6, 1.6, 3.4))
    return scene


def diff_frac(a, b):
    return round(float((np.abs(a.astype(int) - b.astype(int)).max(axis=2)
                        > 8).mean()), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    width, height = (640, 360) if args.preview else (W, H)
    frames = 12 if args.preview else FRAMES
    OUT.mkdir(exist_ok=True)
    wall0 = time.perf_counter()
    static = build_static()
    cloth = cloth_flag(width=2.3, height=1.35, cols=17, rows=13,
                       at=(2.7, 0.9, 2.65), wind=(4.0, 2.2, 0.3))
    for _ in range(24):                      # pre-roll: flag already waving
        cloth.step(1 / FPS, substeps=8)
    cloth_start = list(cloth.positions)
    hero_frame = frames // 2
    render_ms, samples, variants = [], {}, {}
    with tempfile.TemporaryDirectory() as tmp, \
            Renderer(width, height, shadow_size=512, samples=2) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        for i in range(frames):
            if i:
                cloth.step(1 / FPS, substeps=8)
            scene = build_scene(static, i, cloth)
            sf = shot.sample(i / FPS)
            cam = Camera.look_at(sf.eye, sf.target, sf.camera.fov)
            t0 = time.perf_counter()
            img = renderer.render(scene, cam)
            render_ms.append((time.perf_counter() - t0) * 1000)
            Image.fromarray(img).save(Path(tmp) / f"frame_{i:03d}.png")
            if i in (0, hero_frame, frames - 1):
                samples[i] = img
            if i % 50 == 49:
                print(f"frame {i + 1}/{frames} "
                      f"render={render_ms[-1]:.0f}ms", flush=True)
        # on/off stills at hero frame / hero camera
        sf = shot.sample(hero_frame / FPS)
        cam = Camera.look_at(sf.eye, sf.target, sf.camera.fov)
        variants["hero"] = samples[hero_frame]
        for name in ("no_curve", "no_motion", "no_text_svg"):
            scene = build_scene(static, hero_frame, cloth, variant=name)
            variants[name] = renderer.render(scene, cam)
        suffix = "_preview" if args.preview else "_720p"
        mp4 = OUT / f"wave21_a07a08_motion{suffix}.mp4"
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-framerate", str(FPS), "-i",
                        str(Path(tmp) / "frame_%03d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        str(mp4)], check=True)
    hero = variants["hero"]
    hero_path = OUT / f"wave21_a07a08_hero{suffix}.png"
    Image.fromarray(hero).save(hero_path)
    sheet = Image.new("RGB", (1252, 756), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    for n, name in enumerate(("hero", "no_curve", "no_motion", "no_text_svg")):
        x, y = 4 + (n % 2) * 624, 4 + (n // 2) * 378
        sheet.paste(Image.fromarray(variants[name]).resize((620, 349)),
                    (x, y + 26))
        draw.text((x + 6, y + 6), f"wave21_a07a08 {name}",
                  fill=(240, 240, 240))
    contact_path = OUT / f"wave21_a07a08_contact{suffix}.png"
    sheet.save(contact_path)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,nb_frames:format=duration", "-of", "json",
         str(mp4)], capture_output=True, text=True, check=True).stdout)
    cloth_move = float(np.mean([math.dist(a, b) for a, b in
                                zip(cloth_start, cloth.positions)]))
    idx = sorted(samples)
    diffs = [round(float(np.abs(samples[a].astype(float)
                                 - samples[b].astype(float)).mean()), 2)
             for a, b in zip(idx, idx[1:])]
    wall = time.perf_counter() - wall0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    finished = datetime.now(IST)
    budget = {"curve_build_s": static["curve_build_s"],
              "render_ms_mean": round(float(np.mean(render_ms)), 1),
              "render_ms_max": round(float(np.max(render_ms)), 1),
              "wall_s": round(wall, 1), "peak_rss_mib": round(rss, 1),
              "caps": BUDGET}
    checks = {
        "hero_1280x720": hero.shape == (H, W, 3) if not args.preview else True,
        "mp4_frames": int(probe["streams"][0]["nb_frames"]),
        "mp4_250_frames": int(probe["streams"][0]["nb_frames"]) == FRAMES,
        "duration_s": round(float(probe["format"]["duration"]), 3),
        "curve_segments": 10_000,
        "tube_verts": static["tube_verts"], "tube_faces": static["tube_faces"],
        "curve_length_m": static["curve_length_m"],
        "scatter_lamps": len(static["lamps"]),
        "svg_paths_in_file": static["svg_info"]["paths_in_file"],
        "svg_chosen_points": static["svg_info"]["chosen_points"],
        "text_faces": static["text_faces"],
        "bake_bob": bob_report, "bake_pulse": pulse_report,
        "baked_clip_duration_s": round(baked_clip.duration, 3),
        "cloth_mean_move_m": round(cloth_move, 3),
        "frame_mean_abs_diffs": diffs,
        "every_sample_moves": all(d > 2.0 for d in diffs),
        "diff_vs_hero": {k: diff_frac(variants[k], hero)
                         for k in ("no_curve", "no_motion", "no_text_svg")},
        "hero_unique_colours": int(len(np.unique(hero.reshape(-1, 3), axis=0))),
        "budget_within_caps": (
            budget["curve_build_s"] <= BUDGET["curve_build_s_max"]
            and budget["render_ms_mean"] <= BUDGET["render_ms_mean_max"]
            and budget["wall_s"] <= BUDGET["wall_s_max"]
            and budget["peak_rss_mib"] <= BUDGET["rss_mib_max"]),
        "finished_ist": finished.isoformat(timespec="seconds"),
        "freeze_0740_ist_ok": (finished.hour, finished.minute) < (7, 40),
    }
    report = {"wave": 21, "agents": "A07 sub4-6 + A08 sub3-5",
              "size": [width, height], "fps": FPS, "frames": frames,
              "device": device, "budget": budget, "checks": checks,
              "external": {
                  "font_path": str(FONT), "font_sha256": sha256(FONT),
                  "font_info": static["font_info"],
                  "svg_path": str(SVG), "svg_sha256": sha256(SVG),
                  "svg_info": static["svg_info"]},
              "artifacts": [f"proof/{hero_path.name}",
                            f"proof/{contact_path.name}",
                            f"proof/{mp4.name}"]}
    (OUT / f"wave21_a07a08_proof{suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps({"budget": budget, "checks": checks}, indent=2))
    if not args.preview:
        assert checks["mp4_250_frames"], checks
        assert checks["every_sample_moves"], checks
        assert all(v > 0.002 for v in checks["diff_vs_hero"].values()), checks
        assert checks["budget_within_caps"], budget
        assert checks["freeze_0740_ist_ok"], checks["finished_ist"]
        assert bob_report["max_error_at_keys"] < 1e-9
        assert cloth_move > 0.05
    print(f"wrote proof/wave21_a07a08_* {suffix}")


if __name__ == "__main__":
    main()
