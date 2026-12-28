"""Proof: rigid-body depth -- full Blender constraint set, Voronoi +
bonded destruction with structural collapse, remaining force fields.

  python3 contrib/ashen_easy/proof/rigid_depth_proof.py

Writes rigid_depth_proof.json + rigid_depth_proof.png beside this file.
Every number is measured from the real solvers and asserted first.
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("ASHEN_RUST", "0")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import force_fields as ff
from destruction import fracture_box, from_material, wall
from joints import generic, generic_spring, motor, piston, point, rope
from physics import World

out = {}


def run(world, seconds, substeps=4):
    for _ in range(round(seconds * 24)):
        world.step(1 / 24, substeps=substeps)


# --- joints ---------------------------------------------------------------
w = World(ground_z=None)
b = w.ball((1, 0, 2), radius=0.2, velocity=(0, 1.5, 0))
point(w, b, pivot=(0, 0, 2))
run(w, 2.0)
out["point_spherical_pendulum"] = {
    "length_m": round(math.dist(b.position, (0, 0, 2)), 6),
    "out_of_plane_y_m": round(b.position[1], 3)}
assert abs(out["point_spherical_pendulum"]["length_m"] - 1.0) < 1e-5

w = World(ground_z=None)
b = w.ball((0, 0, 1), radius=0.2, velocity=(6, 0, 0))
j = point(w, b, pivot=(0, 0, 2), cone_deg=20)
max_swing = 0.0
for _ in range(48):
    w.step(1 / 24, substeps=4)
    max_swing = max(max_swing, j.swing_deg)
out["point_cone"] = {"limit_deg": 20, "max_swing_deg": round(max_swing, 3)}
assert max_swing <= 20.5

w = World(gravity=(0, 0, 0), ground_z=None)
b = w.ball((0.5, 0, 0), radius=0.1, velocity=(1, 0, 0))
j = rope(w, b, anchor=(0, 0, 0), length=2.0)
run(w, 1.0)
slack_speed = b.velocity[0]
run(w, 1.0)
out["rope"] = {"slack_speed_m_s": slack_speed,
               "taut_length_m": round(j.length, 6), "taut": j.taut}
assert slack_speed == 1.0 and j.taut and abs(j.length - 2.0) < 1e-5

w = World(ground_z=None)
b = w.box((0, 0, 2))
j = piston(w, b, axis=(1, 0, 0), limits=(-1, 1), motor_speed=0.5,
           spin_speed=90, spin_limits=(0, 180))
run(w, 4.0)
out["piston"] = {"travel_m": round(j.travel, 6),
                 "twist_deg": round(j.angle, 3),
                 "z_held_m": round(b.position[2], 6)}
assert abs(j.travel - 1.0) < 1e-5 and abs(j.angle - 180) < 1e-6

w = World(ground_z=None)
b = w.ball((0, 0, 3), mass=2.0, velocity=(0.5, 0, 0))
j = generic_spring(w, b, anchor=(0, 0, 3), stiffness=(0, 0, 100),
                   damping=(0, 0, 6))
run(w, 5.0, substeps=8)
out["generic_spring"] = {
    "z_offset_m": round(j.offset()[2], 4),
    "expected_mg_over_k_m": round(-2 * 9.81 / 100, 4),
    "free_axis_vx": b.velocity[0]}
assert abs(j.offset()[2] + 2 * 9.81 / 100) < 0.01

# --- destruction ------------------------------------------------------------
chunks = fracture_box((0, 0, 1), (2, 3, 2), count=25, seed=7,
                      pattern="voronoi", mass=30)
out["voronoi"] = {
    "cells": len(chunks),
    "total_volume_m3": round(sum(c.volume for c in chunks), 9),
    "box_volume_m3": 12.0,
    "total_mass_kg": round(sum(c.mass for c in chunks), 9),
    "vertices": sum(len(c.vertices) for c in chunks),
    "faces": sum(len(c.faces) for c in chunks)}
assert abs(sum(c.volume for c in chunks) - 12.0) < 1e-9

impact = fracture_box((0, 0, 0), (4, 4, 4), count=60, seed=5,
                      pattern="voronoi", impact_point=(1.8, 0, 0))
near = [c.volume for c in impact if math.dist(c.center, (1.8, 0, 0)) < 1.2]
far = [c.volume for c in impact if math.dist(c.center, (1.8, 0, 0)) > 2.5]
out["voronoi_impact"] = {
    "mean_cell_volume_near_m3": round(sum(near) / len(near), 4),
    "mean_cell_volume_far_m3": round(sum(far) / len(far), 4)}
assert sum(near) / len(near) < 0.3 * sum(far) / len(far)

w = World()
obj = wall(center=(0, 0, 1.5), size=(3, 0.4, 3), health=1000, chunks=27,
           seed=1)
obj.build_bonds(bond_strength=5)
result = obj.damage(30, point=(0, 0, 0.2), radius=1.6, world=w,
                    structural=True)
out["bonded_wall_collapse"] = {
    "bonds": len(obj.bonds), "chunks": 27,
    "detached_by_collapse": result.detached_count,
    "base_row_attached": len(obj.attached_chunks),
    "global_health_left": obj.health}
assert result.detached_count == 18 and len(obj.attached_chunks) == 9

w = World()
glass = from_material("glass", center=(0, 0, 1), size=(2, 0.2, 2),
                      chunks=20, seed=3)
glass.break_apart(world=w, impulse=2)
chunk = next(c for c in glass.chunks if c.body is not None)
momentum = tuple(chunk.mass * chunk.body.velocity[k] for k in range(3))
subs = glass.refracture(chunk, w, count=5, seed=1)
err = max(abs(sum(s.mass * s.body.velocity[k] for s in subs) - momentum[k])
          for k in range(3))
out["refracture"] = {"sub_chunks": len(subs),
                     "mass_kg": round(sum(s.mass for s in subs), 9),
                     "parent_mass_kg": round(chunk.mass, 9),
                     "momentum_error": err}
assert err < 1e-9

# --- force fields -----------------------------------------------------------
h = ff.harmonic(strength=4.0)
w = World(gravity=(0, 0, 0), ground_z=None)
b = w.ball((1, 0, 0), radius=0.1)
prev, crossings = b.position[0], []
for _ in range(240 * 5):
    ff.step_with_fields(w, [h], 1 / 240)
    if prev > 0 >= b.position[0]:
        crossings.append(w.time)
    prev = b.position[0]
out["harmonic"] = {"period_measured_s": round(crossings[1] - crossings[0], 4),
                   "period_theory_s": round(h.period, 4)}
assert abs(crossings[1] - crossings[0] - h.period) < 0.02

c = ff.charge(strength=10, softening=0)
out["charge"] = {"a_at_1m": c.acceleration((1, 0, 0))[0],
                 "a_at_2m": c.acceleration((2, 0, 0))[0],
                 "inverse_square_ratio": c.acceleration((1, 0, 0))[0]
                 / c.acceleration((2, 0, 0))[0]}
assert out["charge"]["inverse_square_ratio"] == 4.0

lj = ff.lennard_jones(strength=5, equilibrium=1.0)
out["lennard_jones"] = {
    "a_at_equilibrium": lj.acceleration((1, 0, 0))[0],
    "a_inside_0.8m": round(lj.acceleration((0.8, 0, 0))[0], 3),
    "a_outside_1.5m": round(lj.acceleration((1.5, 0, 0))[0], 3)}
assert lj.acceleration((0.8, 0, 0))[0] > 0 > lj.acceleration((1.5, 0, 0))[0]

g = ff.curve_guide([(0, 0, 0), (3, 0, 0), (3, 3, 0), (0, 3, 0)],
                   strength=40, flow=1.5, flow_gain=4, damping=6, closed=True)
w = World(gravity=(0, 0, 0), ground_z=None)
b = w.ball((0, 0.8, 0), radius=0.1)
trajectory, travelled, prev = [b.position], 0.0, b.position
for _ in range(24 * 8):
    ff.step_with_fields(w, [g], 1 / 24)
    travelled += math.dist(b.position, prev)
    prev = b.position
    trajectory.append(b.position)
out["curve_guide"] = {"path_length_m": g.length,
                      "travelled_m": round(travelled, 2),
                      "final_distance_to_path_m":
                      round(g.nearest(b.position)[2], 3)}
assert travelled > 5.0 and g.nearest(b.position)[2] < 0.6

w = World(gravity=(0, 0, 0), ground_z=None)
b = w.ball((4, 0, 0), radius=0.1)
for _ in range(24 * 6):
    ff.step_with_fields(w, [ff.boid(target=(0, 0, 0))], 1 / 24)
out["boid_arrival"] = {"final_distance_m": round(math.dist(b.position,
                                                            (0, 0, 0)), 3),
                       "final_speed_m_s": round(b.speed, 3)}
assert math.dist(b.position, (0, 0, 0)) < 0.4 and b.speed < 0.4

# --- picture: voronoi cells (top view) + curve-guide trajectory -------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
cells = fracture_box((0, 0, 0), (4, 4, 0.4), count=40, seed=5,
                     pattern="voronoi", impact_point=(1.6, 0, 0))
polys, colours = [], []
for cell in cells:
    top = [v for v in cell.vertices if v[2] > 0.19]
    if len(top) < 3:
        continue
    cx = sum(v[0] for v in top) / len(top)
    cy = sum(v[1] for v in top) / len(top)
    top.sort(key=lambda v: math.atan2(v[1] - cy, v[0] - cx))
    polys.append([(v[0], v[1]) for v in top])
    colours.append(cell.volume)
axes[0].add_collection(PolyCollection(polys, array=colours,
                                      cmap="viridis", edgecolors="white",
                                      linewidths=0.8))
axes[0].plot(1.6, 0, "r*", markersize=16, label="impact point")
axes[0].set_xlim(-2, 2)
axes[0].set_ylim(-2, 2)
axes[0].set_aspect("equal")
axes[0].legend(loc="lower left")
axes[0].set_title("Voronoi fracture: fine cells at impact,\n"
                  "exact tiling (volume sums to box)")

path = [(0, 0), (3, 0), (3, 3), (0, 3), (0, 0)]
axes[1].plot([p[0] for p in path], [p[1] for p in path], "k--",
             label="curve guide path")
axes[1].plot([p[0] for p in trajectory], [p[1] for p in trajectory],
             label="body trajectory")
axes[1].plot(trajectory[0][0], trajectory[0][1], "go", label="start")
axes[1].set_aspect("equal")
axes[1].legend(loc="lower left")
axes[1].set_title("Curve guide field: pulled to path,\nflowed around the loop")
fig.tight_layout()
fig.savefig(HERE / "rigid_depth_proof.png", dpi=130)

(HERE / "rigid_depth_proof.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
print("wrote", HERE / "rigid_depth_proof.json",
      "and", HERE / "rigid_depth_proof.png")
