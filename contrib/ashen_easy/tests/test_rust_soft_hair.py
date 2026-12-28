"""Tests for the Rust soft-body / hair kernels (rust_core v3).

Claim: ``soft_hair.SoftBody.step`` and ``soft_hair.Hair.step`` run in
Rust when the core is present and are **bit-identical** to the pure
Python solver -- positions, velocities, plastic rest lengths, spring
lambdas, hair prev/vel included.  Each scenario runs in two
subprocesses (ASHEN_RUST=0 reference, ASHEN_RUST=1 Rust) and the full
final state is compared with exact equality.

Covered: jelly cube (volume pass, ground friction, sphere collider,
pin, plastic creep, iterations=2), soft ball (goal stiffness +
move_goal, sphere), goal weights, ground_z=None, reset() after a Rust
step, hair (wind, clumping neighbours, comb, add_guide, move_scalp
mid-run, scalp collision), empty hair, and validation errors still
raising before either solver runs.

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
import rust_accel, soft_hair as sh
out = {"rust": rust_accel.status()}

# jelly: volume + plastic + pin + sphere + iterations
j = sh.jelly_cube(size=1.3, at=(0, 0, 2.3), resolution=4,
                  plastic_yield=0.05, plastic_rate=0.8)
j.pin(0)
j.add_sphere((0.8, 0, 0.5), 0.5)
heights = []
for _ in range(36):
    j.step(1 / 24, substeps=20, iterations=2)
    lo, hi = j.bounds()
    heights.append(hi[2] - lo[2])
out["jelly"] = {"pos": j.positions, "vel": j.velocities,
                "rest": [s.rest for s in j.springs],
                "lambda": [s._lambda for s in j.springs],
                "volume": j.volume(), "min_height": min(heights),
                "time": j.time}

# reset after stepping must restore rest state in both solvers
j.reset()
for _ in range(6):
    j.step(1 / 24, substeps=20)
out["jelly_reset"] = {"pos": j.positions,
                      "rest": [s.rest for s in j.springs]}

# soft ball: goal stiffness, moved goal, per-particle goal weights
b = sh.soft_ball(radius=0.7, at=(0, 0, 1.8), goal_stiffness=0.4)
b.set_goal(weights=[1.0 if i % 3 else 0.25
                    for i in range(b.particle_count)])
b.move_goal((0.3, 0, 0.2))
b.add_sphere((0, 0, 0.4), 0.4)
for _ in range(24):
    b.step(1 / 24, substeps=15)
out["ball"] = {"pos": b.positions, "vel": b.velocities,
               "centroid": b.centroid()}

# floating jelly (no ground), volume off, very soft
f = sh.jelly_cube(size=1.0, at=(0, 0, 3.0), resolution=3,
                  ground_z=None, volume_stiffness=0.0, compliance=2e-2,
                  velocity=(0.5, -0.2, 0.0))
for _ in range(18):
    f.step(1 / 24, substeps=10)
out["float"] = {"pos": f.positions, "vel": f.velocities}

# hair: wind + clump + comb + groom guide + scalp move mid-run
h = sh.hair_cap(guides=60, length=1.1, wind=(2.5, 0.8, 0), clump=0.6)
h.comb((1, 0, -0.3), 0.5)
h.add_guide((0, 0, 2.2), (0.2, 0, 1), 1.4)
for i in range(24):
    if i == 12:
        h.move_scalp((0.4, 0.1, 1.7))
    h.step(1 / 24, substeps=12)
out["hair"] = {"guides": [[g["points"], g["prev"], g["vel"]]
                          for g in h._guides],
               "mean_tip": h.stats()["mean_tip"], "time": h.time}

# hair without clumping, strong bend compliance, no wind
h2 = sh.hair_cap(guides=25, segments=6, clump=0.0,
                 bend_compliance=5e-2, damping=0.2)
for _ in range(24):
    h2.step(1 / 24, substeps=8)
out["hair_stiff"] = {"strands": h2.strands()}

# empty hair steps cleanly in both paths
h3 = sh.Hair(guides=0)
h3.step(1 / 24)
out["hair_empty"] = {"guides": h3.guide_count, "time": h3.time}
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


class TestRustSoftHair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.py = run_scenario(rust=False)
        cls.rs = run_scenario(rust=True)
        cls.rust_ok = (cls.rs["rust"]["available"]
                       and (cls.rs["rust"]["version"] or 0) >= 3)

    def require_rust(self):
        if not self.rust_ok:
            self.skipTest("Rust core v3 not built on this platform "
                          "(see rust_accel.py build instructions)")

    def test_env_toggle_and_version(self):
        self.assertFalse(self.py["rust"]["available"])
        self.require_rust()
        self.assertGreaterEqual(self.rs["rust"]["version"], 3)

    def test_jelly_bit_identical(self):
        self.require_rust()
        self.assertEqual(max_diff(self.py["jelly"], self.rs["jelly"]), 0.0)
        # and it really fell (pinned corner holds one corner up, so
        # height stays ~1.3 while the centroid drops well below 2.3)
        pos = self.rs["jelly"]["pos"]
        self.assertLess(sum(p[2] for p in pos) / len(pos), 1.8)

    def test_jelly_reset_bit_identical(self):
        self.require_rust()
        self.assertEqual(
            max_diff(self.py["jelly_reset"], self.rs["jelly_reset"]), 0.0)

    def test_soft_ball_goal_bit_identical(self):
        self.require_rust()
        self.assertEqual(max_diff(self.py["ball"], self.rs["ball"]), 0.0)

    def test_floating_soft_bit_identical(self):
        self.require_rust()
        self.assertEqual(max_diff(self.py["float"], self.rs["float"]), 0.0)

    def test_hair_clump_bit_identical(self):
        self.require_rust()
        self.assertEqual(max_diff(self.py["hair"], self.rs["hair"]), 0.0)
        # wind + scalp move really displaced the tips
        self.assertGreater(self.rs["hair"]["mean_tip"][0], 0.2)

    def test_hair_no_clump_bit_identical(self):
        self.require_rust()
        self.assertEqual(
            max_diff(self.py["hair_stiff"], self.rs["hair_stiff"]), 0.0)

    def test_empty_hair(self):
        self.assertEqual(self.py["hair_empty"], self.rs["hair_empty"])

    def test_validation_still_raises(self):
        import soft_hair as sh
        body = sh.jelly_cube(resolution=3)
        with self.assertRaises(sh.SoftHairError):
            body.step(dt=0)
        with self.assertRaises(sh.SoftHairError):
            body.step(substeps=0)
        hair = sh.hair_cap(guides=4)
        with self.assertRaises(sh.SoftHairError):
            hair.step(dt=-1)


if __name__ == "__main__":
    unittest.main()
