"""Wave25 physics proof: cache bake frames, colliders, presets, fields.

Run: python3 proof_wave25_physics.py
Writes proof/wave25_physics.png + proof/wave25_physics.json, asserts
every check, prints step timing.  Small sims only (BistroClips slot).
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import force_fields as ff
from disk_cache import BakeCache
from physics import (Emitter, StaticMesh, World, bake_emitter_cached,
                     bake_world_cached, combine_value, scatter)

checks, data = {}, {}


def check(name, ok, detail):
    checks[name] = bool(ok)
    data[name] = detail
    assert ok, f"{name}: {detail}"


# ---- cache / bake frames (disk artifact + in-memory dict + clear) ----
def factory():
    w = World()
    w.ball((0, 0, 3), radius=0.4, bounciness=0.6, name="ball")
    w.box((1.2, 0, 2), size=(0.6, 0.6, 0.6), bounciness=0.2, name="crate")
    return w


w = factory()
frames = w.bake(duration=1.0, fps=12)
check("bake_duration_fps", len(frames) == 13 and frames[-1]["time"] == 1.0,
      {"frames": len(frames), "last_time": frames[-1]["time"]})
check("cache_frames_dict", sorted(w.cache_frames()) == list(range(13))
      and w.cached_frame(12)["bodies"]["ball"] == frames[12]["bodies"]["ball"],
      {"keys": sorted(w.cache_frames())})
check("cache_clear", w.clear_cache() == 13 and w.cache_frames() == {},
      {"dropped": 13})
w2 = factory()
check("deterministic_world", w2.bake(1.0, 12) == frames,
      {"identical": True})
with tempfile.TemporaryDirectory() as td:
    f1, s1 = bake_world_cached(factory, td, {"seed": 1}, duration=1, fps=12)
    f2, s2 = bake_world_cached(factory, td, {"seed": 1}, duration=1, fps=12)
    cache = BakeCache(td, spec={"seed": 1}, name="physics")
    fdict = cache.frames_dict()
    cache.clear()
    cleared = cache.cached_indices()
check("cache_resume", (s1["computed"], s1["reused"]) == (13, 0)
      and (s2["computed"], s2["reused"]) == (0, 13) and f1 == f2
      and len(fdict) == 13 and cleared == [],
      {"first": [s1["computed"], s1["reused"]],
       "second": [s2["computed"], s2["reused"]], "frames_dict": len(fdict),
       "after_clear": cleared, "final_ball": f2[-1]["bodies"]["ball"]})
bake_z = [f["bodies"]["ball"][2] for f in frames]

# ---- colliders: margin, mesh ramp, substeps stability ----
w = World()
b = w.ball((0, 0, 2), radius=0.5, collision_margin=0.25, bounciness=0)
for _ in range(120):
    w.step(1 / 60)
check("collision_margin", abs(b.position[2] - 0.75) < 1e-9 and b.sleeping,
      {"rest_z": b.position[2], "radius+margin": 0.75})

w = World(ground_z=None)
w.colliders.append(StaticMesh.ramp(width=4, depth=3, height=1.5))
b = w.ball((0, 0.8, 3), radius=0.3, bounciness=0, friction=0.9)
ramp_path = []
for i in range(180):
    w.step(1 / 60)
    if i % 6 == 0:
        ramp_path.append(b.position)
# perpendicular distance from ball centre to slope plane z=0.5(y+1.5)
perp = abs(b.position[2] - 0.5 * (b.position[1] + 1.5)) / math.sqrt(1.25)
check("collider_shapes_mesh", abs(perp - 0.3) < 0.02,
      {"ball": [round(v, 3) for v in b.position], "perp_dist": round(perp, 4),
       "radius": 0.3})

tunnel = {}
for sub in (1, 16):
    w = World(ground_z=None)
    w.add_static_box((0, 0, 0), size=(0.1, 4, 4), name="wall")
    b = w.ball((-2, 0, 0), radius=0.2, velocity=(30, 0, 0), bounciness=0.5)
    hits = sum(len(w.step(1 / 30, substeps=sub)) for _ in range(10))
    tunnel[sub] = (round(b.position[0], 3), round(b.velocity[0], 2), hits)
check("substeps_stability", tunnel[1][0] > 0 and tunnel[1][2] == 0
      and tunnel[16][0] < 0 and tunnel[16][1] == -15.0 and tunnel[16][2] == 1,
      {"substeps1_x_vx_hits": tunnel[1], "substeps16": tunnel[16]})

# ---- body-body combine modes ----
sep = {}
for mode in ("average", "multiply", "maximum", "minimum"):
    w = World(ground_z=None)
    a = w.ball((-0.49, 0, 0), radius=0.5, velocity=(2, 0, 0),
               bounciness=0.9, restitution_combine=mode)
    c = w.ball((0.49, 0, 0), radius=0.5, velocity=(-2, 0, 0),
               bounciness=0.1, restitution_combine=mode)
    w.step(0.001)
    sep[mode] = round(c.velocity[0] - a.velocity[0], 4)
check("restitution_combine",
      all(abs(sep[m] - 4 * combine_value(0.9, 0.1, m)) < 1e-6 for m in sep),
      {"separation_speed": sep})
rel_t = {}
for mode in ("multiply", "average", "maximum"):
    w = World(ground_z=None)
    a = w.ball((-0.49, 0, 0), radius=0.5, velocity=(2, 1, 0), bounciness=0,
               friction=0.8, friction_combine=mode)
    c = w.ball((0.49, 0, 0), radius=0.5, velocity=(-2, -1, 0), bounciness=0,
               friction=0.2, friction_combine=mode)
    w.step(0.001)
    rel_t[mode] = round(abs(a.velocity[1] - c.velocity[1]), 4)
check("friction_combine", rel_t["maximum"] < rel_t["average"] < rel_t["multiply"] < 2.0,
      {"tangential_rel_speed_from_2": rel_t})

# ---- API+TEST rows: bodies ----
w = World()
b = w.ball((0, 0, 1), radius=0.5, bounciness=0)
for _ in range(90):
    w.step(1 / 60)
check("bounciness_zero", b.sleeping and abs(b.position[2] - 0.5) < 1e-9,
      {"rest_z": b.position[2]})
w = World(ground_z=None)
b = w.ball((0, 0, 0), angular_velocity=(0, 0, 90))
w.step(1.0)
check("angular_velocity_rotates", b.rotation[2] == 90.0, {"rotation": b.rotation})
w = World(ground_z=None)
slow = w.ball((0, 0, 10), gravity_scale=0.5, name="slow")
dragged = w.ball((5, 0, 10), velocity=(4, 0, 0), drag=1.0, name="drag")
w.step(1.0)
check("drag_gravity_scale", abs(slow.velocity[2] + 4.905) < 1e-9
      and abs(dragged.velocity[0] - 4 * math.exp(-1)) < 0.05,
      {"gravity_scale_vz": slow.velocity[2], "drag_vx": round(dragged.velocity[0], 4)})
w = World()
ball = w.ball((-0.8, 0, 0.5), radius=0.5, velocity=(2, 0, 0))
crate = w.box((0.8, 0, 0.5), size=(1, 1, 1))
for _ in range(120):
    w.step(1 / 60)
gap = abs(crate.position[0] - ball.position[0]) - 1.0
check("box_ball_no_overlap", gap >= -0.02,
      {"centre_dx": round(abs(crate.position[0] - ball.position[0]), 3)})
b.sleeping = True
b.velocity = (0, 0, 0)
b.apply_impulse((b.mass, 0, 0))
check("impulse_wakes_sleeping", not b.sleeping and b.velocity[0] == 1.0,
      {"vx": b.velocity[0]})
errors = 0
for bad in (lambda: World(gravity=(0, 0, float("nan"))),
            lambda: World(rest_speed=-1),
            lambda: World().step(0),
            lambda: World().step(0.1, substeps=0),
            lambda: World().bake(duration=1, fps=0),
            lambda: World().ball((0, 0, 0), restitution_combine="bogus")):
    try:
        bad()
    except ValueError:
        errors += 1
check("world_validation", errors == 6, {"value_errors": errors})

# ---- force fields: wind, drag, falloff (wired into World) ----
curve = [round(ff.falloff(d, 4), 4) for d in (0, 1, 2, 3, 4, 5)]
w = World(ground_z=None)
b = w.ball((0, 0, 0), velocity=(4, 0, 0))
wind_path = []
for i in range(60):
    ff.step_with_fields(w, [ff.wind((0, 1, 0), strength=3),
                            ff.drag(linear=0.5)], 1 / 60)
    if i % 4 == 0:
        wind_path.append(b.position)
check("wind_field", b.velocity[1] > 2.0, {"vy": round(b.velocity[1], 3)})
check("drag_field", 0 < b.velocity[0] < 4 * math.exp(-0.4),
      {"vx_from_4": round(b.velocity[0], 3)})
check("force_falloff", curve[0] == 1.0 and curve[2] == 0.5
      and curve[4] == 0.0 and curve == sorted(curve, reverse=True),
      {"falloff_at_0_1_2_3_4_5_r4": curve})
w = World(ground_z=None)
b = w.ball((0, 0, 10), gravity_scale=0.25)
w.step(1.0)
check("gravity_scale_per_body", abs(b.velocity[2] + 9.81 * 0.25) < 1e-9,
      {"vz": b.velocity[2]})

# ---- presets / emitter shape area / particle bake / validation ----
counts = {}
for name, e in (("rain", Emitter.rain(seed=1)), ("snow", Emitter.snow(seed=1)),
                ("sparks", Emitter.sparks(seed=1))):
    e.prewarm(1.0)
    counts[name] = len(e)
check("prewarm_emitter", all(v > 50 for v in counts.values()),
      {"prewarmed_counts": counts})
shapes = {}
for shape in ("disc", "sphere", "point"):
    e = Emitter(origin=(1, 2, 3), rate=0, emit_shape=shape,
                emit_radius=2, seed=5, ground_z=None)
    e.burst(400)
    ps = e.positions()
    shapes[shape] = {
        "max_xy": round(max(math.hypot(p[0] - 1, p[1] - 2) for p in ps), 3),
        "max_3d": round(max(math.dist(p, (1, 2, 3)) for p in ps), 3),
        "mean_xy_r": round(sum(math.hypot(p[0] - 1, p[1] - 2)
                               for p in ps) / len(ps), 3)}
    if shape == "disc":
        disc_pts = ps
check("emitter_shape_area", shapes["disc"]["max_xy"] <= 2.0
      and 1.2 < shapes["disc"]["mean_xy_r"] < 1.45  # uniform area: 2R/3=1.33
      and shapes["sphere"]["max_3d"] <= 2.0
      and shapes["point"]["max_3d"] == 0.0, shapes)
e = Emitter.rain(rate=120, seed=0)
pframes = e.bake(duration=0.5, fps=10)
check("particle_bake", len(pframes) == 6 and sorted(e.cache_frames()) == list(range(6))
      and e.clear_cache() == 6 and len(pframes[-1]["particles"]) > 0,
      {"frames": len(pframes), "last_particles": len(pframes[-1]["particles"])})
with tempfile.TemporaryDirectory() as td:
    _, ps1 = bake_emitter_cached(lambda: Emitter.sparks(seed=2), td,
                                 {"seed": 2}, duration=0.5, fps=10)
    _, ps2 = bake_emitter_cached(lambda: Emitter.sparks(seed=2), td,
                                 {"seed": 2}, duration=0.5, fps=10)
check("particle_cache_resume", (ps1["computed"], ps2["reused"]) == (6, 6),
      {"computed_then_reused": [ps1["computed"], ps2["reused"]]})
errors = 0
for bad in (lambda: Emitter(emit_shape="cone"),
            lambda: Emitter(emit_radius=-1),
            lambda: Emitter(direction=(0, 0, 0)),
            lambda: Emitter(ground_action="explode"),
            lambda: Emitter(lifetime=(2, 1))):
    try:
        bad()
    except ValueError:
        errors += 1
check("emitter_validation", errors == 5, {"value_errors": errors})

# ---- physics scatter API+TEST rows ----
try:
    scatter(50, size=(2, 2), min_distance=5, seed=0)
    impossible = False
except ValueError:
    impossible = True
terrain = scatter(20, size=(10, 10), seed=3,
                  height=lambda x, y: 0.1 * x + 0.2 * y)
check("scatter_rows", impossible and all(
    abs(p.position[2] - (0.1 * p.position[0] + 0.2 * p.position[1])) < 1e-9
    for p in terrain) and set(terrain[0].as_dict()) ==
    {"position", "rotation", "scale", "index"},
    {"min_distance_impossible_raises": impossible,
     "height_terrain_follow": True, "placement_dict_keys":
     sorted(terrain[0].as_dict())})

# ---- step timing (small) ----
w = World()
for i in range(30):
    w.ball((i * 0.35 - 5, 0, 2 + (i % 5) * 0.3), radius=0.25)
t0 = time.perf_counter()
for _ in range(120):
    w.step(1 / 60)
step_ms = (time.perf_counter() - t0) * 1000
data["timing"] = {"30_bodies_120_steps_ms": round(step_ms, 2),
                  "per_step_ms": round(step_ms / 120, 3)}

# ---- contact sheet ----
from PIL import Image, ImageDraw
W, H = 1200, 800
img = Image.new("RGB", (W, H), (18, 20, 28))
d = ImageDraw.Draw(img)
panels = [("cache bake frames: ball z per frame (disk resume 13->0 computed)",
           [(i / 12, z) for i, z in enumerate(bake_z)], (0, 1), (0, 3.2)),
          ("mesh ramp collider: ball path y/z",
           [(p[1], p[2]) for p in ramp_path], (-2.7, 2.7), (0, 3.2)),
          ("wind+drag fields: ball path x/y",
           [(p[0], p[1]) for p in wind_path], (0, 3.4), (0, 1.5)),
          ("emitter disc area spawn (top view, R=2)",
           [(p[0] - 1, p[1] - 2) for p in disc_pts[::4]], (-3.75, 3.75), (-2.2, 2.2))]
for idx, (title, pts, xr, yr) in enumerate(panels):
    ox, oy = 20 + (idx % 2) * 590, 20 + (idx // 2) * 390
    d.rectangle([ox, oy, ox + 570, oy + 370], outline=(90, 100, 130))
    d.text((ox + 10, oy + 8), title, fill=(230, 235, 245))
    xy = [(ox + 20 + (x - xr[0]) / (xr[1] - xr[0]) * 530,
           oy + 350 - (y - yr[0]) / (yr[1] - yr[0]) * 310) for x, y in pts]
    if idx == 3:
        for x, y in xy:
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(120, 200, 255))
        d.ellipse([ox + 20 + (-2 - xr[0]) / (xr[1] - xr[0]) * 530,
                   oy + 350 - (2 - yr[0]) / (yr[1] - yr[0]) * 310,
                   ox + 20 + (2 - xr[0]) / (xr[1] - xr[0]) * 530,
                   oy + 350 - (-2 - yr[0]) / (yr[1] - yr[0]) * 310],
                  outline=(255, 190, 90))
    else:
        d.line(xy, fill=(120, 200, 255), width=3)
        for x, y in xy:
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 190, 90))
    if idx == 1:  # ramp slope line
        d.line([(ox + 20 + (-1.5 - xr[0]) / (xr[1] - xr[0]) * 530, oy + 350),
                (ox + 20 + (1.5 - xr[0]) / (xr[1] - xr[0]) * 530,
                 oy + 350 - 1.5 / (yr[1] - yr[0]) * 310)],
               fill=(150, 160, 180), width=2)
        fx, fy = xy[-1]  # final ball, radius 0.3 at panel scale ~97px/unit
        d.ellipse([fx - 29, fy - 29, fx + 29, fy + 29],
                  outline=(255, 190, 90), width=2)
out = Path(__file__).resolve().parent / "proof"
out.mkdir(exist_ok=True)
img.save(out / "wave25_physics.png")
(out / "wave25_physics.json").write_text(json.dumps(
    {"checks": checks, "data": data}, indent=1, default=str))
print(f"{sum(checks.values())}/{len(checks)} checks PASS")
print(json.dumps(data["timing"]))
print("wrote", out / "wave25_physics.png", out / "wave25_physics.json")
