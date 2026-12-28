"""Wave24 physics breadth proof: exercise every new helper family,
render a contact sheet, write proof/wave24_physics_breadth.json.
Light only (small grids, <2s)."""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph
import cloth as cl
import liquid as lq
import soft_hair as sh
import destruction as de
import force_fields as ff
import joints as jo
import rust_accel

OUT = Path(__file__).resolve().parent / "proof"
OUT.mkdir(exist_ok=True)
checks = {}

# physics: explosion + raycast + energy
world = ph.World()
ball = world.ball((0, 0, 3), radius=0.4, bounciness=0.6)
ph.apply_density(ball, 500)
hit = ph.raycast_world(world, (-3, 0, 3), (1, 0, 0))
checks["raycast_distance"] = round(hit["distance"], 3)
checks["explosion_hit"] = len(ph.explosion(world, (0, 0, 2), power=3, radius=4))
t0 = time.perf_counter()
for _ in range(48):
    world.step(1 / 24, substeps=2)
checks["world_step_48_s"] = round(time.perf_counter() - t0, 4)
checks["energy_total_j"] = round(ph.world_energy(world)["total"], 2)

# cloth: sew + wrinkles + wet, stepped (Rust XPBD when present)
flag = cl.flag(cols=13, rows=9, wind=(3, 1, 0))
checks["sewn"] = cl.sew_edges(flag, "top", "bottom", shrink=0.2)
cl.add_wrinkles(flag, 0.03)
cl.wet_cloth(flag, 0.5)
t0 = time.perf_counter()
for _ in range(24):
    flag.step(1 / 24, substeps=8)
checks["cloth_step_24_s"] = round(time.perf_counter() - t0, 4)
checks["cloth_area"] = round(cl.cloth_area(flag), 3)

# liquid: honey material + splash + stir, stepped
sim = lq.Liquid(size=(1.2, 0.8, 1.0), resolution=(18, 12, 15), seed=1,
                **lq.fluid_material("honey"))
sim.fill_box((0.05, 0.05, 0.05), (0.7, 0.75, 0.55), spacing=0.07)
checks["liquid_particles"] = len(sim)
checks["splash_hit"] = lq.splash(sim, (0.4, 0.4, 0.5), power=1.5)
lq.stir(sim, center=(0.4, 0.4, 0), strength=1.0)
t0 = time.perf_counter()
for _ in range(12):
    sim.step(1 / 24)
checks["liquid_step_12_s"] = round(time.perf_counter() - t0, 4)
checks["surface_height"] = round(lq.surface_height(sim) or 0, 3)

# soft + hair groom presets
body = sh.jelly_cube(resolution=3, **sh.soft_material("clay"))
sh.squash(body, amount=0.3)
for _ in range(12):
    body.step(1 / 24, substeps=8)
checks["soft_volume_ratio"] = round(sh.volume_ratio(body), 3)
hair = sh.ponytail(guides=24)
sh.curl_hair(hair, 0.5)
checks["hair_guides"] = hair.guide_count

# destruction preview + shatter
wall = de.brick_wall(seed=2)
checks["damage_preview"] = len(de.damage_preview(wall, 400, point=(0, 0, 1),
                                                 radius=2.5))
checks["support_edges"] = len(de.support_edges(wall))

# force fields wrappers + joints presets
field = ff.clamped(ff.pulsed(ff.gravity_well(center=(0, 0, 2)), period=1),
                   max_accel=20)
checks["field_max"] = round(ff.field_stats(
    [field], [(x * 0.5, 0, 1) for x in range(-4, 5)], time=0.25)["max"], 3)
jworld = ph.World()
jo.pendulum(jworld)
jo.chain(jworld, start=(-2, 0, 4), links=5)
for _ in range(24):
    jworld.step(1 / 24, substeps=2)
checks["joint_max_load_n"] = round(jo.max_joint_load(jworld), 2)
checks["rust"] = rust_accel.status()

# contact sheet: cloth grid + liquid points + chain, orthographic XZ
from PIL import Image, ImageDraw
img = Image.new("RGB", (960, 360), (18, 20, 26))
draw = ImageDraw.Draw(img)
panels = [("cloth sew+wet", [(p[0], p[2]) for p in flag.positions], (80, 200, 255)),
          ("liquid honey splash", [(p[0], p[2]) for p in sim.positions()],
           (255, 170, 60)),
          ("chain+pendulum", [(b.position[0], b.position[2])
                              for b in jworld.bodies], (140, 255, 160))]
for idx, (label, pts, colour) in enumerate(panels):
    ox = idx * 320
    draw.rectangle([ox + 4, 4, ox + 316, 356], outline=(70, 76, 90))
    draw.text((ox + 12, 10), label, fill=(230, 230, 230))
    if pts:
        xs = [p[0] for p in pts]; zs = [p[1] for p in pts]
        span_x = max(max(xs) - min(xs), 0.1); span_z = max(max(zs) - min(zs), 0.1)
        for x, z in pts:
            px = ox + 20 + (x - min(xs)) / span_x * 280
            pz = 340 - (z - min(zs)) / span_z * 300
            draw.ellipse([px - 2, pz - 2, px + 2, pz + 2], fill=colour)
img.save(OUT / "wave24_physics_breadth_contact.png")
(OUT / "wave24_physics_breadth.json").write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))
