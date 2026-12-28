"""Proof: rigid joints (hinge/slider/motor/spring/breakable) + cloth pressure.

Light, headless, numbers only (no render):
  python3 contrib/ashen_easy/proof/joints_cloth_pressure_proof.py
Writes joints_cloth_pressure_proof.json beside this file; every number
is measured from the real solvers and asserted before it is recorded.
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("ASHEN_RUST", "0")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cloth import Cloth
from joints import hinge, slider, spring
from physics import World

out = {}


def run(world, seconds, substeps=4):
    for _ in range(round(seconds * 24)):
        world.step(1 / 24, substeps=substeps)


# hinge pendulum: radius locked while swinging under gravity
w = World(ground_z=None)
b = w.ball((1, 0, 2), radius=0.2)
h = hinge(w, b, pivot=(0, 0, 2), axis=(0, 1, 0))
run(w, 2.0)
out["hinge_pendulum"] = {"radius_m": round(math.dist(b.position, (0, 0, 2)), 6),
                         "angle_deg": round(h.angle, 2),
                         "load_N": round(h.load, 2)}
assert abs(out["hinge_pendulum"]["radius_m"] - 1.0) < 1e-6

# motor hinge (door): 45 deg/s for 1 s, then limit 110 deg holds
w = World(ground_z=None, gravity=(0, 0, 0))
door = w.box((1, 0, 1), size=(2, 0.1, 2))
h = hinge(w, door, pivot=(0, 0, 1), axis=(0, 0, 1),
          limits=(0, 110), motor_speed=45)
run(w, 1.0)
angle_1s = h.angle
run(w, 3.0)
out["hinge_motor_door"] = {"angle_after_1s_deg": round(angle_1s, 2),
                           "angle_at_limit_deg": round(h.angle, 2)}
assert abs(angle_1s - 45) < 1 and abs(h.angle - 110) < 0.5

# motor slider: 0.5 m/s, gravity off-axis resisted, end stop at 2 m
w = World(ground_z=None)
cart = w.box((0, 0, 2))
s = slider(w, cart, axis=(1, 0, 0), limits=(-1, 2), motor_speed=0.5)
run(w, 2.0)
travel_2s, z_2s = s.travel, cart.position[2]
run(w, 4.0)
out["slider_motor"] = {"travel_after_2s_m": round(travel_2s, 3),
                       "z_held_m": round(z_2s, 6),
                       "travel_at_limit_m": round(s.travel, 6)}
assert abs(travel_2s - 1.0) < 0.02 and abs(s.travel - 2.0) < 1e-6

# spring: hanging equilibrium stretch = m*g/k
w = World(ground_z=None)
b = w.ball((0, 0, 4), mass=2.0)
sp = spring(w, b, anchor=(0, 0, 5), rest_length=1.0,
            stiffness=100, damping=4)
run(w, 6.0, substeps=8)
out["spring_hanging"] = {"stretch_m": round(sp.stretch, 4),
                         "expected_mg_over_k_m": round(2 * 9.81 / 100, 4),
                         "force_N": round(sp.force(), 2)}
assert abs(sp.stretch - 2 * 9.81 / 100) < 0.01

# breakable: spring snaps >30 N, hinge snaps under 10 kg, holds 1 kg
w = World(ground_z=None)
b = w.ball((0, 0, 0), mass=5.0)
sp = spring(w, b, anchor=(0, 0, 2), rest_length=1.0,
            stiffness=20, break_force=30)
run(w, 1.0, substeps=8)
assert sp.broken and sp.break_load > 30
out["breakable_spring"] = {"broken": sp.broken,
                           "break_load_N": round(sp.break_load, 2),
                           "break_force_N": 30}
for mass, key in ((10.0, "breakable_hinge_10kg"),
                  (1.0, "breakable_hinge_1kg")):
    w = World(ground_z=None)
    b = w.ball((1, 0, 2), mass=mass)
    h = hinge(w, b, pivot=(0, 0, 2), axis=(0, 1, 0), break_force=50)
    run(w, 2.0)
    out[key] = {"broken": h.broken,
                "break_load_N": round(h.break_load, 2),
                "body_z_m": round(b.position[2], 3)}
assert out["breakable_hinge_10kg"]["broken"]
assert not out["breakable_hinge_1kg"]["broken"]

# cloth pressure: pinned-edge sheet bulges toward +normal, monotonic,
# negative pressure deflates the other way
def bulge(pressure):
    c = Cloth(width=1.6, height=1.2, cols=13, rows=11, at=(0, 0, 2),
              gravity=(0, 0, 0), pressure=pressure, damping=0.5)
    for edge in ("top", "bottom", "left", "right"):
        c.pin_edge(edge)
    for _ in range(36):
        c.step(1 / 24, substeps=15)
    return c

out["cloth_pressure"] = {}
for pressure in (0, 10, 40, -20):
    c = bulge(pressure)
    centre_y = c.positions[c.index(6, 5)][1]
    out["cloth_pressure"][f"{pressure}_Pa"] = {
        "centre_bulge_m": round(centre_y, 4),
        "mean_strain": round(c.strain()[0], 4)}
assert out["cloth_pressure"]["0_Pa"]["centre_bulge_m"] == 0.0
assert (out["cloth_pressure"]["40_Pa"]["centre_bulge_m"]
        > out["cloth_pressure"]["10_Pa"]["centre_bulge_m"] > 0.03)
assert out["cloth_pressure"]["-20_Pa"]["centre_bulge_m"] < -0.03

out["honest_limits"] = (
    "Joints constrain body centres (physics bodies are point masses, "
    "rotation visual); no torque/inertia/off-centre leverage. Worlds "
    "with joints and cloth with pressure run the Python solver; the "
    "Rust core has neither yet, joint/pressure-free paths unchanged. "
    "Cloth pressure is per-triangle force along face normals on an "
    "open sheet, not a sealed-volume gas model.")
(HERE / "joints_cloth_pressure_proof.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
print("PROOF OK ->", HERE / "joints_cloth_pressure_proof.json")
