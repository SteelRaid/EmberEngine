"""Tests for the Rust solver core (rust_accel.py + rust_core/).

The core claim: same public API, same results.  Each solver is run
in two subprocesses -- ASHEN_RUST=0 (Python reference) and
ASHEN_RUST=1 (Rust) -- and final state is compared.  Physics/cloth
mirror the Python operation order and must match bit-for-bit;
liquid (SPH/FLIP) may differ by floating-point reduction order only.

Run: python -m pytest this file, or plain: python this file.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

SCENARIO = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import physics, cloth, liquid, rust_accel
out = {"rust": rust_accel.available()}

w = physics.World()
w.add_static_sphere((2, 0, 0.5), 0.8)
w.add_static_box((-2, 1, 0.5), (1, 1, 1))
w.add_plane((0, 1, 0), -3, "wall")
for i in range(30):
    pos = ((i % 6) * 0.7 - 1.8, (i // 6) * 0.7 - 1.4, 1 + i * 0.15)
    if i % 3:
        w.ball(pos, radius=0.32, velocity=(0.3, -0.2, 0), bounciness=0.6,
               friction=0.3, drag=0.05, angular_velocity=(10, 20, 30))
    else:
        w.box(pos, size=(0.6, 0.5, 0.7), velocity=(-0.2, 0.1, 0))
events = []
for _ in range(60):
    events += [[e.body, e.other, e.normal, e.impact_speed, e.point]
               for e in w.step(1 / 60, substeps=2)]
out["physics"] = {"pos": [b.position for b in w.bodies],
                  "vel": [b.velocity for b in w.bodies],
                  "rot": [b.rotation for b in w.bodies],
                  "sleeping": [b.sleeping for b in w.bodies],
                  "events": events}

f = cloth.flag(cols=17, rows=11)
for _ in range(12):
    f.step(1 / 24, substeps=20)
d = cloth.drape(size=2.0, at=(0, 0, 1.6), cols=13, rows=13,
                tear_strain=0.5, self_collision=True)
d.add_sphere((0, 0, 0.7), 0.7)
d.add_box((0.8, 0.8, 0.3), (0.6, 0.6, 0.6))
for _ in range(12):
    d.step(1 / 24, substeps=10, iterations=2)
p = cloth.Cloth(width=1.2, height=0.9, cols=9, rows=7, at=(0, 0, 1.5),
                wind=(1.5, 2.5, 0), pressure=30.0)
p.pin_corners("all")
for _ in range(6):
    p.step(1 / 24, substeps=10)
out["cloth"] = {"flag": f.positions, "flag_vel": f.velocities,
                "drape": d.positions, "torn": d.torn,
                "alive": sum(c.alive for c in d.constraints),
                "pressure": p.positions, "pressure_vel": p.velocities}

s = liquid.Liquid(method="sph", size=(1.0, 0.8, 1.0), seed=3)
s.add_obstacle((0.7, 0.3, 0.0), (0.9, 0.5, 0.4))
s.fill_box((0.05, 0.05, 0.05), (0.45, 0.75, 0.6), spacing=0.06)
for _ in range(6):
    s.step(1 / 24)
out["sph"] = {"pos": s.positions(), "vel": s.velocities()}

g = liquid.Liquid(method="flip", size=(1.0, 0.8, 1.0), seed=3)
g.add_obstacle((0.7, 0.3, 0.0), (0.9, 0.5, 0.4))
g.fill_box((0.05, 0.05, 0.05), (0.45, 0.75, 0.6))
for _ in range(6):
    g.step(1 / 24)
out["flip"] = {"pos": g.positions(), "vel": g.velocities(),
               "div": g.stats().divergence_rms}
print(json.dumps(out))
"""


def run_scenario(rust):
    proc = subprocess.run(
        [sys.executable, "-c", SCENARIO, str(HERE)],
        env={**os.environ, "ASHEN_RUST": "1" if rust else "0"},
        capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def max_diff(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b)
    if isinstance(a, list):
        assert len(a) == len(b), (len(a), len(b))
        return max((max_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, dict):
        return max(max_diff(a[k], b[k]) for k in a)
    assert a == b, (a, b)
    return 0.0


class TestRustCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.py = run_scenario(rust=False)
        cls.rs = run_scenario(rust=True)

    def test_env_toggle(self):
        self.assertFalse(self.py["rust"])
        if not self.rs["rust"]:
            self.skipTest("Rust core not built on this platform "
                          "(see rust_accel.py build instructions)")

    def test_physics_bit_identical(self):
        self.assertEqual(max_diff(self.py["physics"], self.rs["physics"]),
                         0.0)

    def test_cloth_bit_identical(self):
        self.assertEqual(max_diff(self.py["cloth"], self.rs["cloth"]), 0.0)

    def test_sph_matches_to_tolerance(self):
        self.assertLess(max_diff(self.py["sph"], self.rs["sph"]), 1e-6)

    def test_flip_matches_to_tolerance(self):
        self.assertLess(max_diff(self.py["flip"], self.rs["flip"]), 1e-6)

    def test_status_shape(self):
        import rust_accel
        status = rust_accel.status()
        self.assertIn("available", status)
        self.assertIn("path", status)
        if status["available"]:
            self.assertIn(status["version"], (2, 3, 4))


if __name__ == "__main__":
    unittest.main()
