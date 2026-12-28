"""Wave6 UNSEEN-scene proof (anti-canned): a scene invented for this run,
not any preset/example.  "Tide-clock lighthouse on a spiral-shell island":
brass ring orbiting the beacon, physics balls/crates bouncing on the
plateau, XPBD cloth flag, spark particles, scattered pines/rocks, a swept
curve rail, real extruded WAVE6 text, rotating multilight spot whose power
is a driver expression, animation-track camera, compositor grade/glare/
vignette on every frame, ring exported+reimported via formats (GLB+OBJ),
synth chime muxed into the mp4.  640x360, 36 frames @12fps (light).

Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  /tmp/ashen-venv/bin/python contrib/ashen_easy/proof_wave6_unseen.py
Writes proof/wave6_unseen.{mp4,png,json} + wave6_ring.{glb,obj}.
"""
import json, math, subprocess, sys, time, wave
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
from ashen_core.renderer import Renderer
from ashen_core.scene import Camera, Material
from ashen_easy.animation import Keyframe, Track
from ashen_easy.cloth import flag
from ashen_easy.compositor import ColorBalance, Glare, Vignette
from ashen_easy.curves import circle_profile, curve_through, sweep_profile
from ashen_easy.drivers import evaluate_expression
from ashen_easy.formats import Model, load_model, save_model
from ashen_easy.lights import AreaLight, PointLight, SpotLight, SunLight
from ashen_easy.multilight import install_multilight
from ashen_easy.physics import Emitter, World
from ashen_easy.scatter import ring_points, scatter_points
from ashen_easy.scene_easy import EasyScene
from ashen_easy.text3d import text_object

W, H, FRAMES, FPS, SEED = 640, 360, 36, 12, 20261227
OUT = HERE / "proof"; OUT.mkdir(exist_ok=True)

# --- fresh layout from scatter (seeded, not a preset) ---
pines = [p for p in scatter_points(60, size=(6.4, 6.4), seed=SEED,
                                   min_distance=0.55).points
         if 1.9 < math.hypot(p[0], p[1]) < 3.05 and p[1] > -1.2][:14]
rocks = ring_points(16, radius=4.6, jitter=0.5, seed=SEED + 1).points
shell_curve = curve_through([(2.6, -1.8, 0.25), (3.4, -0.4, 0.7),
                             (2.7, 1.1, 1.15), (1.6, 1.7, 1.5)])[0]
shell_pts = shell_curve.sample(9)
rail_pts = [(3.15 * math.sin(a), -3.15 * math.cos(a) + 0.4, 1.55)
            for a in np.linspace(-1.15, 1.15, 17)]
rail = sweep_profile(circle_profile(0.045, sides=8), rail_pts, name="rail")
sign = text_object("WAVE6", size=0.62, depth=0.1, bevel=0.01)

# formats round-trip of the rail mesh (real export + reimport)
model = Model(vertices=list(rail.vertices), faces=list(rail.faces), name="rail")
save_model(model, OUT / "wave6_ring.glb"); save_model(model, OUT / "wave6_ring.obj")
rt = {ext: (load_model(OUT / f"wave6_ring.{ext}").vertex_count,
            load_model(OUT / f"wave6_ring.{ext}").face_count)
      for ext in ("glb", "obj")}
assert rt["glb"] == rt["obj"] == (rail.vertex_count, rail.face_count), rt

# --- simulations stepped once, states recorded per frame ---
world = World(ground_z=1.08)
balls = [world.ball((0.7, -1.1, 3.4), radius=0.30, velocity=(0.7, 0.2, 0),
                    bounciness=0.72, name="ball_a"),
         world.ball((1.5, -0.5, 4.1), radius=0.22, velocity=(-0.5, -0.3, 0),
                    bounciness=0.8, name="ball_b")]
crates = [world.box((-0.4, -1.5, 3.0), size=(0.5, 0.5, 0.5),
                    velocity=(0.3, 0, 0), bounciness=0.35, name="crate")]
cloth = flag(width=1.15, height=0.68, at=(2.15, 0.55, 3.35),
             wind=(3.2, -1.4, 0.35), cols=15, rows=10)
sparks = Emitter.sparks(origin=(-1.5, 0.9, 4.05), rate=70, seed=SEED)
cam_az = Track("az", [Keyframe(0, -34, "ease_in_out"),
                      Keyframe(FRAMES / FPS, 30)])
ring_tilt = Track("tilt", [Keyframe(0, 62, "ease_in_out"),
                           Keyframe(FRAMES / FPS, 118)])
states = []
for f in range(FRAMES):
    states.append({
        "balls": [tuple(b.position) for b in balls],
        "crates": [tuple(c.position) for c in crates],
        "crate_rot": [tuple(math.degrees(v) for v in c.rotation) for c in crates],
        "cloth": cloth.mesh_data(), "cloth_bounds": cloth.bounds(),
        "sparks": list(sparks.positions())[:46],
        "spot_power": evaluate_expression("55+35*sin(frame*0.45)", frame=f),
    })
    world.step(1 / FPS, substeps=4); cloth.step(1 / FPS, substeps=8)
    sparks.step(1 / FPS)


def build(f):
    st, t = states[f], f / FPS
    e = EasyScene(lighting="sunset", ground="teal", ground_size=46)
    e.cylinder(radius=3.3, height=1.1, at=(0, 0.4, 0), color="sand",
               material="stone")                                   # plateau
    e.cone(radius=2.7, height=2.4, at=(0, 0.4, -2.35), rotate=(180, 0, 0),
           color="terracotta", material="clay")                    # island underside
    # lighthouse: striped tapered stack + gallery + beacon + roof
    for i, col in enumerate(["cream", "red", "cream", "red"]):
        e.cylinder(radius=0.62 - 0.07 * i, height=0.72,
                   at=(-1.5, 0.9, 1.05 + 0.72 * i), color=col, material="glossy")
    e.cylinder(radius=0.58, height=0.16, at=(-1.5, 0.9, 3.93), color="charcoal")
    e.sphere(radius=0.34, at=(-1.5, 0.9, 4.02), color="#ffd98a", material="glossy")
    e.cone(radius=0.62, height=0.7, at=(-1.5, 0.9, 4.55), color="lapis")
    # orbiting brass ring around beacon (animation track tilt + spin)
    e.torus(radius=1.25, tube=0.085, at=(-1.5, 0.9, 3.55),
            rotate=(ring_tilt.sample(t), 0, f * 9), material="gold")
    e.sphere(radius=0.3, scale=0.57,  # r<~0.2 lathe degenerate (bug, see limits)
              at=(-1.5 + 1.25 * math.cos(f * 0.42),
             0.9 + 1.25 * math.sin(f * 0.42), 4.35 + 0.35 * math.sin(f * 0.3)),
             color="purple", material="glossy")                    # ring moonlet
    # two cottages
    for x, y, col in [(0.9, 1.5, "cream"), (2.0, 1.1, "sage")]:
        e.box(size=(1.0, 0.9, 0.75), at=(x, y, 1.08), color=col)
        e.roof(size=(1.2, 1.05, 0.55), at=(x, y, 1.83), color="terracotta")
    e.cylinder(radius=0.035, height=2.6, at=(1.55, 0.55, 1.08), color="charcoal")
    for (x, y, _z) in pines:                                       # scatter pines
        e.cylinder(radius=0.07, height=0.35, at=(x, y + 0.4, 1.08), color="brown")
        e.cone(radius=0.34, height=0.95, at=(x, y + 0.4, 1.38), color="green")
    for i, (x, y, _z) in enumerate(rocks):                         # scatter rocks
        e.sphere(radius=0.32 + 0.1 * (i % 3), at=(x, y, -0.12),
                 scale=(1, 0.8, 0.55), color="stone", material="stone")
    for i, (x, y, z) in enumerate(shell_pts):                      # shell spiral
        e.sphere(radius=0.42, scale=1 - 0.07 * i, at=(x, y, z), color="pink",
                 material="glossy")
    for (x, y, z), col, r in zip(st["balls"], ["red", "sky"], [0.30, 0.22]):
        e.sphere(radius=r, at=(x, y, z - r), color=col, material="glossy")
    for (x, y, z), rot in zip(st["crates"], st["crate_rot"]):
        e.box(size=(0.5, 0.5, 0.5), at=(x, y, z - 0.25), rotate=rot,
              color="wood" if False else "brown", material="wood")
    for (x, y, z) in st["sparks"]:
        e.sphere(radius=0.3, scale=0.12, at=(x, y, z), color="#ffe9a8", material="glossy")
    scene, _ = e.build()
    scene.ambient, scene.fog = 0.16, 0.006
    scene.add(rail.to_ashen_mesh(), Material("#8a5a2b", roughness=0.35, metallic=0.8))
    scene.add(sign.to_ashen_mesh(), Material("#f4b942", roughness=0.3, metallic=0.6),
              position=(0, -3.85, 0.05))  # in front of plateau, on water
    scene.add(st["cloth"].to_ashen_mesh(),
              Material("#d94f70", roughness=0.85))
    az = math.radians(cam_az.sample(t))
    eye = (11.5 * math.sin(az), -11.5 * math.cos(az), 4.6 + 0.7 * math.sin(t))
    return scene, Camera.look_at(eye, (0, 0.3, 1.9), fov=42)


def lights(f):
    a = f * 0.42
    return [SunLight(power=1.7, kelvin=3400, direction=(-0.6, -0.35, 0.55)),
            PointLight(position=(-1.5, 0.9, 4.35), power=26, kelvin=2700),
            SpotLight(position=(-1.5, 0.9, 4.35),
                      target=(-1.5 + 6 * math.cos(a), 0.9 + 6 * math.sin(a), 0.4),
                      power=states[f]["spot_power"], kelvin=3000, cone_deg=26),
            AreaLight(position=(6, -6, 5), target=(0, 0, 1.5), power=38,
                      color="#7fd4ff", width=5, height=3)]


grade = [ColorBalance(saturation=1.12, contrast=1.05),
         Glare(strength=0.35, radius=5, threshold=0.72),
         Vignette(strength=0.42)]
t0, frames_rgb, raw_means = time.time(), [], []
with Renderer(width=W, height=H) as r:
    with install_multilight(r, lights(0), shadows=False) as handle:
        for f in range(FRAMES):
            handle.set_lights(lights(f))
            scene, cam = build(f)
            rgb = np.asarray(r.render(scene, cam))[:, :, :3].astype(np.uint8)
            raw_means.append(float(rgb.mean()))
            for node in grade:
                rgb = node(rgb)
            frames_rgb.append(np.asarray(rgb, dtype=np.uint8))
render_s = time.time() - t0

# synth chime (beacon toll) + mux
sr, dur = 22050, FRAMES / FPS
tt = np.arange(int(sr * dur)) / sr
audio = sum(np.exp(-2.2 * ((tt - s) % 1.0)) * np.sin(2 * np.pi * fq * tt)
            * (tt >= s) for s, fq in [(0, 660), (1, 880), (2, 660)]) * 0.22
with wave.open(str(OUT / "wave6_chime.wav"), "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
    wf.writeframes((audio * 32767).astype("<i2").tobytes())
proc = subprocess.run(
    ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
     "-r", str(FPS), "-i", "-", "-i", str(OUT / "wave6_chime.wav"),
     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
     "-c:a", "aac", "-shortest", str(OUT / "wave6_unseen.mp4")],
    input=b"".join(f.tobytes() for f in frames_rgb), capture_output=True)
assert proc.returncode == 0, proc.stderr.decode()[-800:]

# contact sheet from the actual rendered frames
sheet = Image.new("RGB", (W, H + 64), (14, 16, 22))
for i, f in enumerate([0, 11, 23, 35]):
    sheet.paste(Image.fromarray(frames_rgb[f]).resize((W // 2, H // 2)),
                ((i % 2) * W // 2, (i // 2) * H // 2))
d = ImageDraw.Draw(sheet)
d.text((8, H + 6), "WAVE6 unseen: tide-clock lighthouse / shell island  "
       f"frames 0/11/23/35  objects~{len(build(0)[0].objects)}", fill=(235, 235, 235))
d.text((8, H + 30), "physics+cloth+sparks+scatter+curve+text3d+multilight"
       "+drivers+animation+compositor+formats", fill=(180, 200, 220))
sheet.save(OUT / "wave6_unseen.png")

diffs = [float(np.abs(frames_rgb[i + 1].astype(int) -
                      frames_rgb[i].astype(int)).mean()) for i in range(FRAMES - 1)]
stats = {
    "scene": "tide-clock lighthouse on spiral-shell island (invented wave6, no preset)",
    "seed": SEED, "frames": FRAMES, "fps": FPS, "size": [W, H],
    "render_seconds": round(render_s, 2),
    "objects_frame0": len(build(0)[0].objects),
    "pines_scattered": len(pines), "rocks_scattered": len(rocks),
    "shell_spheres": len(shell_pts), "rail_verts_faces": [rail.vertex_count, rail.face_count],
    "sign_verts": sign.mesh.vertex_count,
    "formats_roundtrip_glb_obj": rt,
    "ball_a_z_first_last": [round(states[0]["balls"][0][2], 3),
                            round(states[-1]["balls"][0][2], 3)],
    "ball_a_min_z": round(min(s["balls"][0][2] for s in states), 3),
    "crate_z_first_last": [round(states[0]["crates"][0][2], 3),
                           round(states[-1]["crates"][0][2], 3)],
    "cloth_bounds_f0": states[0]["cloth_bounds"],
    "cloth_bounds_f35": states[-1]["cloth_bounds"],
    "sparks_per_frame_max": max(len(s["sparks"]) for s in states),
    "spot_power_range_driver": [round(min(s["spot_power"] for s in states), 1),
                                round(max(s["spot_power"] for s in states), 1)],
    "camera_azimuth_deg": [round(cam_az.sample(0), 1),
                           round(cam_az.sample(FRAMES / FPS), 1)],
    "frame_mean_rgb_range": [round(min(raw_means), 1), round(max(raw_means), 1)],
    "interframe_diff_mean_min_max": [round(float(np.mean(diffs)), 2),
                                     round(min(diffs), 2), round(max(diffs), 2)],
    "systems": ["scene_easy", "scatter", "curves(sweep)", "text3d", "physics",
                "cloth XPBD", "particles", "animation Track", "drivers",
                "lights+multilight GL", "compositor x3", "formats GLB/OBJ",
                "ffmpeg mux + synth audio"],
    "limits": "BUG FOUND: EasyScene sphere radius <~0.2 raises degenerate triangle in core lathe (0.035/0.1/0.17 fail, 0.22 ok) - worked around via scale; multilight shadows off (speed; shadow atlas proven wave5); "
              "beacon glow is glossy sphere+glare, no emissive channel in core",
}
(OUT / "wave6_unseen.json").write_text(json.dumps(stats, indent=2, default=str))
print(json.dumps(stats, indent=2, default=str))
