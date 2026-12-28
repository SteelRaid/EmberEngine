"""Wave18 A12: mid-simulation parameter changes must take effect.

Regression: Rust path cached cloth/soft compliance after first step,
so set_compliance mid-run was silently ignored (twin diff exactly 0).
Run: python3 this file.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloth import ClothError, flag
from soft_hair import SoftHairError, jelly_cube


def run_flag(change):
    c = flag(wind=(2.0, 2.0, 0.0), cols=17, rows=11)
    for _ in range(10):
        c.step(1 / 30, substeps=20)
    if change == "compliance":
        c.set_compliance(structural=0.05, shear=0.05, bend=0.05)
    elif change == "wind":
        c.wind = (8.0, 5.0, 1.0)
    for _ in range(20):
        c.step(1 / 30, substeps=20)
    return c


class TestParameterChange(unittest.TestCase):
    def test_compliance_change_mid_sim_diverges(self):
        a, b = run_flag(None), run_flag("compliance")
        diff = max(math.dist(x, y) for x, y in zip(a.positions, b.positions))
        self.assertGreater(diff, 0.05)
        self.assertGreater(b.strain()[0], a.strain()[0])

    def test_wind_change_mid_sim_diverges(self):
        a, b = run_flag(None), run_flag("wind")
        diff = max(math.dist(x, y) for x, y in zip(a.positions, b.positions))
        self.assertGreater(diff, 0.05)

    def test_set_compliance_partial_and_validated(self):
        c = flag(cols=9, rows=7)
        before = dict(c.compliances)
        out = c.set_compliance(bend=0.01)
        self.assertEqual(out["bend"], 0.01)
        self.assertEqual(out["structural"], before["structural"])
        for bad in ({"structural": -1.0}, {"shear": float("inf")}, {}):
            with self.assertRaises(ClothError):
                c.set_compliance(**bad)
        self.assertEqual(c.compliances, out)  # failed calls are atomic

    def test_soft_compliance_change_mid_sim(self):
        def run(change):
            b = jelly_cube(size=1.0, at=(0, 0, 1.2), resolution=4)
            for _ in range(15):
                b.step(1 / 30)
            if change:
                b.set_compliance(structural=0.08, shear=0.08, bend=0.08)
            for _ in range(30):
                b.step(1 / 30)
            return b
        a, b = run(False), run(True)
        diff = max(math.dist(x, y) for x, y in zip(a.positions, b.positions))
        self.assertGreater(diff, 0.01)
        with self.assertRaises(SoftHairError):
            b.set_compliance(structural=-0.1)

    def test_extreme_changes_stay_finite(self):
        c = flag(wind=(1.0, 1.0, 0.0), cols=15, rows=10)
        for apply in (lambda: setattr(c, "wind", (30.0, 18.0, 6.0)),
                      lambda: c.set_compliance(structural=0.1, shear=0.1,
                                               bend=0.1),
                      lambda: c.set_compliance(structural=0.0, shear=0.0,
                                               bend=0.0),
                      lambda: setattr(c, "pressure", 100.0)):
            apply()
            for _ in range(20):
                c.step(1 / 30, substeps=20)
            self.assertTrue(all(math.isfinite(v) for p in c.positions
                                for v in p))


if __name__ == "__main__":
    unittest.main(verbosity=2)
