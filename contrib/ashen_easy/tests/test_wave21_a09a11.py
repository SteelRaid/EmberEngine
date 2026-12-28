"""Wave21 A09 sub2/3 + A11 sub1/3/4/5/6."""
import math, pathlib, sys, unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ashen_easy.wave21_a09a11 import (OBB, World21, a09_evaluate,
    a09_driver_errors, build_a11, step_a11, fire_bullet, scale_bench,
    sat_obb, swept_point_obb)

class A09Tests(unittest.TestCase):
    def test_ik_fk_switch_sweep(self):
        hands = []
        for raw, w in ((-1.0, 0.0), (0.5, 0.5), (1.4, 1.0)):
            e = a09_evaluate(ik_weight_raw=raw)
            self.assertAlmostEqual(e["ik_weight"], w)   # scale+offset+clamp
            hands.append(e["ik_hand"])
        self.assertEqual(hands[0], a09_evaluate()["fk_hand"])  # pure FK
        self.assertTrue(a09_evaluate()["ik_reached"])          # pure IK
        self.assertLess(math.dist(hands[0], hands[1]),
                        math.dist(hands[0], hands[2]))
    def test_driver_modifiers_and_constraints(self):
        e = a09_evaluate()
        self.assertEqual(e["glow"], 2.5)               # Limits FModifier
        self.assertAlmostEqual(e["beacon_u"], 0.482)   # Generator FModifier
        orb, hand = e["state"]["Orb"]["location"], e["ik_hand"]
        self.assertAlmostEqual(math.dist(orb, hand), 0.0, places=6)
        self.assertGreater(e["state"]["Tether"]["scale"][1], 1.5)  # StretchTo
        self.assertNotEqual(e["state"]["Head"]["rotation"], (0, 0, 0))
    def test_scripted_errors_behave(self):
        out = a09_driver_errors()
        for k in ("div_zero", "sqrt_neg", "nonfinite", "unbound", "injection"):
            self.assertTrue(out[k].startswith("DriverError"), (k, out[k]))
        self.assertTrue(out["state_untouched"] and out["muted_keeps_value"])

class A11Tests(unittest.TestCase):
    def test_obb_sat_not_aabb(self):
        a = OBB((0, 0, 0.5), (1, 1, 1), euler=(0, 0, 45))
        # AABBs overlap here but rotated boxes do not touch
        b = OBB((1.25, 1.25, 0.5), (1, 1, 1), euler=(0, 0, 45))
        self.assertIsNone(sat_obb(a, b))
        c = OBB((0.8, 0, 0.5), (1, 1, 1), euler=(0, 0, 30))
        self.assertIsNotNone(sat_obb(a, c))
    def test_obb_stack_stable_with_torque(self):
        w = World21()
        a = w.add(OBB((0, 0, 0.51), (1, 1, 1), euler=(0, 0, 16), mass=2))
        b = w.add(OBB((0.1, 0, 1.53), (1, 1, 1), euler=(0, 0, 19), mass=2))
        for _ in range(120): w.step(1/60)
        self.assertAlmostEqual(b.pos[2], 1.52, delta=0.08)
        self.assertLess(np.linalg.norm(b.vel), 0.5)
    def test_ccd_swept_vs_thin_obb(self):
        wall = OBB((3.9, -0.9, 1.9), (0.08, 3.2, 3.8), euler=(0, 0, 12),
                   static=True)
        hit = swept_point_obb((2.8, -0.9, 2.6), (4.8, -0.9, 2.6), wall,
                              radius=0.11)
        self.assertIsNotNone(hit); self.assertLess(hit[0], 0.6)
        self.assertIsNone(swept_point_obb((-1, -0.9, 2.6), (0, -0.9, 2.6),
                                          wall, radius=0.11))
    def test_compose_cloth_fields_debris(self):
        w, refs = build_a11()
        cloth0 = np.mean(refs["cloth"].positions, axis=0)
        for i in range(36): step_a11(w, refs, 1/60, i/60)
        self.assertGreater(np.linalg.norm(
            np.mean(refs["cloth"].positions, axis=0) - cloth0), 0.01)
        self.assertEqual(len(refs["debris_pos"]), 280)
        self.assertGreater(refs["debris_size"].min(), 0.1)  # instances
        self.assertTrue(np.isfinite(refs["debris_pos"]).all())
        self.assertLessEqual(refs["rope_len"], 1.86)
    def test_scale_bench(self):
        r = scale_bench(steps=30)
        self.assertEqual((r["bodies"], r["particles"]), (10000, 100000))
        self.assertGreaterEqual(r["body_min_z"], 0.19)
        self.assertLess(r["bodies_s"] + r["particles_s"], 30)

if __name__ == "__main__":
    unittest.main()
