"""Wave3 proof: rigid-body + particle sequence, XPBD flag, XPBD drape.

Run from repo root (headless needs xvfb-run):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" python3 \
      contrib/ashen_easy/proof/physics_cloth_proof.py

Light: 12 panels at 480x270 stitched to one 1920x810 contact sheet
(physics_cloth.png) + physics_cloth.json with measured numbers.
Every panel is the real Ashen renderer; positions come from the real
physics.World / physics.Emitter / cloth.Cloth simulations.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # contrib/
from ashen_easy.cloth import drape, flag
from ashen_easy.physics import Emitter, World
from ashen_easy.scene_easy import EasyScene, make_material, render_png

PANEL_W, PANEL_H = 480, 270
out = {}
panels = []          # (label, png_path)


def render(label, easy, extra=()):
    scene, camera = easy.build()
    for mesh, material in extra:
        scene.add(mesh, material, (0, 0, 0), casts_shadow=True)
    path = HERE / f"_panel_{len(panels):02d}.png"
    render_png((scene, camera), str(path), PANEL_W, PANEL_H)
    panels.append((label, path))


# ---------------------------------------------------------- row 1: rigid
# Balls + crate bouncing on ground/step, sparks bursting at t=0.
world = World()
world.add_static_box((1.6, 0, 0.35), size=(2.2, 2.2, 0.7), name="step")
balls = [
    (world.ball((-1.8, 0, 3.2), radius=0.45, velocity=(1.2, 0, 0),
                bounciness=0.72, name="red"), "red"),
    (world.ball((0.2, 0.4, 2.4), radius=0.32, velocity=(-0.6, 0, 0),
                bounciness=0.6, name="teal"), "teal"),
    (world.ball((1.6, 0, 3.6), radius=0.38, bounciness=0.45,
                name="gold"), "gold"),
]
crate = world.box((-0.6, -0.5, 2.6), size=(0.8, 0.8, 0.8),
                  velocity=(0.4, 0, 0), bounciness=0.25, name="crate")
sparks = Emitter.sparks(origin=(-1.8, 0, 0.15), rate=0, seed=4)
sparks.burst(90)

rigid_times = [0.0, 0.45, 0.9, 1.5]
events, peak_after_bounce, bounced = [], 0.0, False
t_now = 0.0
for target in rigid_times:
    while t_now < target - 1e-9:
        step = min(1 / 48, target - t_now)
        ev = world.step(step, substeps=4)
        events += ev
        sparks.step(step)
        t_now += step
        bounced = bounced or any(e.body == "red" and e.other == "ground"
                                 for e in ev)
        if bounced:
            peak_after_bounce = max(peak_after_bounce,
                                    balls[0][0].position[2])
    easy = EasyScene(lighting="morning", ground="sage", ground_size=26,
                     camera="hero", target=(0, 0, 1.1), distance=9.0)
    easy.box(size=(2.2, 2.2, 0.7), at=(1.6, 0, 0), color="stone")
    for body, color in balls:
        x, y, z = body.position
        easy.sphere(radius=body.radius, at=(x, y, z - body.radius),
                    color=color, material="glossy")
    x, y, z = crate.position
    easy.box(size=(0.8, 0.8, 0.8), at=(x, y, z - 0.4), color="brown",
             material="wood")
    for p in sparks.particles[::2]:       # every 2nd spark, light panels
        r = max(0.05, p.size * 2.2)   # tiny core spheres are degenerate
        easy.box(size=(r, r, r), at=(p.position[0], p.position[1],
                                     max(0.0, p.position[2] - r / 2)),
                 color="orange")
    render(f"rigid+particles t={target:.2f}s", easy)

out["rigid_particles"] = {
    "bodies": {b.name: [round(v, 3) for v in b.position]
               for b, _ in balls} | {"crate": [round(v, 3)
                                                for v in crate.position]},
    "collision_events": len(events),
    "red_ball_drop_z": 3.2,
    "red_ball_peak_after_first_bounce_z": round(peak_after_bounce, 3),
    "sparks_alive_at_1.5s": len(sparks),
    "never_below_ground": all(b.position[2] >= b.radius - 1e-9
                              for b, _ in balls),
}

# ---------------------------------------------------------- row 2: flag
flag_cloth = flag(cols=21, rows=13)
flag_start = list(flag_cloth.positions)
flag_times = [0.0, 0.5, 1.0, 1.75]
t_now = 0.0
for target in flag_times:
    while t_now < target - 1e-9:
        flag_cloth.step(1 / 24, substeps=15)
        t_now += 1 / 24
    easy = EasyScene(lighting="noon", ground="sage", ground_size=26,
                     camera="hero", target=(0, 0.2, 1.7), distance=8.5)
    easy.cylinder(radius=0.045, height=3.4, at=(-1.2, 0, 0),
                  color="charcoal", material="metal")
    render(f"XPBD flag t={target:.2f}s", easy,
           extra=[(flag_cloth.to_ashen_mesh(),
                   make_material(color="red"))])
tip = flag_cloth.positions[flag_cloth.index(20, 6)]
out["flag"] = {
    "particles": flag_cloth.particle_count,
    "constraints": flag_cloth.stats()["constraints"],
    "pinned_edge_moved_m": max(
        math.dist(flag_cloth.positions[i], flag_start[i])
        for i in flag_cloth.pinned),
    "tip_at_1.75s": [round(v, 3) for v in tip],
    "mean_strain": round(flag_cloth.strain()[0], 4),
    "max_strain": round(flag_cloth.strain()[1], 4),
}

# ---------------------------------------------------------- row 3: drape
drape_cloth = drape(size=2.4, at=(0, 0, 1.95), cols=17, rows=17)
drape_cloth.add_sphere((0, 0, 0.8), radius=0.8)
drape_times = [0.0, 0.4, 1.0, 2.5]
t_now = 0.0
for target in drape_times:
    while t_now < target - 1e-9:
        drape_cloth.step(1 / 24, substeps=15)
        t_now += 1 / 24
    easy = EasyScene(lighting="morning", ground="sand", ground_size=26,
                     camera="hero", target=(0, 0, 0.9), distance=8.0)
    easy.sphere(radius=0.8, at=(0, 0, 0), color="stone", material="stone")
    render(f"XPBD drape t={target:.2f}s", easy,
           extra=[(drape_cloth.to_ashen_mesh(),
                   make_material(color="teal"))])
centre = (0, 0, 0.8)
out["drape"] = {
    "particles": drape_cloth.particle_count,
    "closest_particle_to_sphere_centre_m": round(
        min(math.dist(p, centre) for p in drape_cloth.positions), 4),
    "sphere_radius_m": 0.8,
    "centre_particle": [round(v, 3) for v in
                        drape_cloth.positions[drape_cloth.index(8, 8)]],
    "corner_z": round(drape_cloth.positions[0][2], 3),
    "kinetic_energy_at_2.5s": round(drape_cloth.kinetic_energy(), 4),
    "mean_strain": round(drape_cloth.strain()[0], 4),
    "max_strain": round(drape_cloth.strain()[1], 4),
}

# Determinism: same flag twice -> identical positions hash.
def flag_hash():
    c = flag(cols=13, rows=9)
    for _ in range(24):
        c.step(1 / 24, substeps=12)
    return hashlib.sha256(repr(c.positions).encode()).hexdigest()[:16]

out["determinism"] = {"flag_hash_run1": flag_hash(),
                      "flag_hash_run2": flag_hash()}

# ---------------------------------------------------------- contact sheet
from PIL import Image, ImageDraw

sheet = Image.new("RGB", (PANEL_W * 4, PANEL_H * 3), (20, 20, 20))
draw = ImageDraw.Draw(sheet)
for i, (label, path) in enumerate(panels):
    img = Image.open(path)
    x, y = (i % 4) * PANEL_W, (i // 4) * PANEL_H
    sheet.paste(img, (x, y))
    draw.rectangle([x, y, x + 8 + 7 * len(label), y + 18], fill=(0, 0, 0))
    draw.text((x + 5, y + 4), label, fill=(255, 255, 255))
    path.unlink()
sheet_path = HERE / "physics_cloth.png"
sheet.save(sheet_path)
out["sheet"] = {"path": sheet_path.name, "size": list(sheet.size),
                "panels": [label for label, _ in panels]}
(HERE / "physics_cloth.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
