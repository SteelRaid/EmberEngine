"""Wave21 breadth4 animation/rig: 12 unflipped rows (breadth 481 base).

Base = CHECKLIST-FINAL 457 + wave20 breadth1/2 +24 = 481. Rows chosen
from Areas 8/9/10, none PASS in CHECKLIST-FINAL, none in wave20
breadth1/2 or wave21 breadth1/2/3 candidate lists (checked in proof).
Closes Keyframe tracks, Easing library, NLA strips, FK posing and
Two-bone IK to 6/6; Armature bones 2->3/6.
Run: python3 -m unittest tests.test_wave21_breadth4_animation_rig
     (from contrib/ashen_easy/)
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy.animation import (  # noqa: E402
    Clip, Layer, Mixer, Strip, Track, ease, easing_names, get_easing)
from ashen_easy.rigging import Armature, transform_point  # noqa: E402


def arm_chain():
    arm = Armature()
    arm.add_chain(["upper", "fore", "hand"],
                  [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4),
                   (0.7, 0, 1.4)])
    return arm


class VecCase(unittest.TestCase):
    def assertVec(self, got, want, places=6):
        self.assertEqual(len(got), 3)
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=places)


class TestWave21Breadth4(VecCase):
    def test_w21_invalid_track_errors(self):
        # Keyframe tracks: invalid track errors
        bad = [lambda: Track("empty").sample(0),
               lambda: Track("mix", [(0, 1), (1, (1, 2))]),
               lambda: Track("mix", [(0, (1, 2)), (1, (1, 2, 3))]),
               lambda: Track("x", [(0, 0)], extrapolation="bounce"),
               lambda: Track("x", [(0, 0, "nope"), (1, 1)])]
        for fn in bad:
            with self.assertRaises(ValueError):
                fn()
        self.assertEqual(Track("one", [(3, 7)]).sample(99), 7.0)

    def test_w21_monotonic_family(self):
        # Easing library: monotonic family
        for name in ("linear", "smoothstep", "ease_in_out",
                     "ease_out_cubic", "ease_in_sine", "ease_out_expo"):
            vals = [ease(name, t / 50) for t in range(51)]
            self.assertEqual(vals, sorted(vals), name)
            self.assertAlmostEqual(vals[0], 0.0, places=9, msg=name)
            self.assertAlmostEqual(vals[-1], 1.0, places=9, msg=name)

    def test_w21_unknown_easing_names(self):
        # Easing library: unknown easing names
        with self.assertRaises(ValueError) as cm:
            get_easing("wobbly")
        msg = str(cm.exception)
        self.assertIn("unknown easing 'wobbly'", msg)
        for name in ("linear", "smoothstep", "hold"):
            self.assertIn(name, msg)
        self.assertEqual(len(easing_names()), 27)
        self.assertIn("ease_in_out", easing_names())

    def test_w21_strip_validation(self):
        # NLA strips: strip validation
        walk = Clip("walk", {"x": [(0, 0), (2, 10)]})
        for kw in ({"speed": 0}, {"mode": "bogus_blend"},
                   {"repeat": 0}, {"blend_in": -1},
                   {"extrapolation": "forever"}):
            with self.assertRaises(ValueError, msg=str(kw)):
                Strip(walk, **kw)
        with self.assertRaises(ValueError):  # zero-duration clip
            Strip(Clip("empty"))
        self.assertEqual(Strip(walk).end, 2.0)

    def test_w21_end_value_hold(self):
        # NLA strips: end value hold
        clip = Clip("c", {"x": [(0, 0), (2, 10)]})
        held = Mixer([Layer("l", [Strip(clip, start=1,
                                         extrapolation="hold_forward")])],
                     base={"x": -1})
        self.assertEqual(held.sample(0)["x"], -1.0)    # before: base
        self.assertEqual(held.sample(2)["x"], 5.0)     # mid-strip
        self.assertEqual(held.sample(3)["x"], 10.0)    # strip end
        self.assertEqual(held.sample(99)["x"], 10.0)   # end value held
        dropped = Mixer([Layer("l", [Strip(clip, start=1)])],
                        base={"x": -1})
        self.assertEqual(dropped.sample(99)["x"], -1.0)  # nothing: base

    def test_w21_rotate_world_axis(self):
        # FK posing: rotate world axis
        arm = arm_chain()
        arm.rotate("upper", axis=(0, 1, 0), degrees=-90)
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        self.assertVec(arm.tail("fore"), (0, 0, 1.95))
        self.assertVec(arm.tail("hand"), (0, 0, 2.1))

    def test_w21_rotation_accumulates(self):
        # FK posing: rotation accumulates
        arm = arm_chain()
        arm.rotate("upper", (0, 1, 0), -45).rotate("upper", (0, 1, 0), -45)
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))  # -45 + -45 = -90
        arm.set_rotation("upper", (0, 1, 0), 0)         # set replaces
        self.assertVec(arm.tail("upper"), (0.3, 0, 1.4))

    def test_w21_euler_single_axis(self):
        # FK posing: euler single axis
        arm = arm_chain()
        arm.set_euler("upper", (90, 0, 0))  # local X of +X bone = world -Y
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        arm.set_euler("upper", (0, 0, 0))
        self.assertVec(arm.tail("upper"), (0.3, 0, 1.4))

    def test_w21_default_pole_bend(self):
        # Two-bone IK: default pole bend
        arm = arm_chain()
        arm.rotate("upper", (0, 1, 0), 30)   # elbow dropped below line
        arm.rotate("fore", (0, 1, 0), -60)
        result = arm.solve_ik("upper", "fore", target=(0.4, 0, 1.4))
        self.assertTrue(result.reached)
        self.assertLess(result.elbow[2], 1.4)  # keeps bend side, no pole
        self.assertVec(result.end, (0.4, 0, 1.4))

    def test_w21_too_close_folds(self):
        # Two-bone IK: too close folds
        arm = arm_chain()
        result = arm.solve_ik("upper", "fore", target=(0.01, 0, 1.4),
                              pole=(0, 0, 0))
        self.assertFalse(result.reached)  # min reach |0.3-0.25| = 0.05
        self.assertAlmostEqual(math.dist(arm.head("upper"), result.end),
                               0.05, places=6)
        self.assertAlmostEqual(math.dist(result.elbow, result.end),
                               0.25, places=6)

    def test_w21_ik_validation(self):
        # Two-bone IK: ik validation
        arm = arm_chain()
        bad = [lambda: arm.solve_ik("upper", "hand", (0.4, 0, 1.4)),
               lambda: arm.solve_ik("upper", "fore", (0, 0, float("nan"))),
               lambda: arm.solve_ik("nope", "fore", (0.4, 0, 1.4)),
               lambda: arm.solve_ik("upper", "fore", (0.4, 0, 1.4),
                                     blend=2.0)]
        for fn in bad:
            with self.assertRaises(ValueError):
                fn()
        self.assertVec(arm.tail("fore"), (0.55, 0, 1.4))  # pose untouched

    def test_w21_rest_pose_identity(self):
        # Armature bones: rest pose identity
        arm = arm_chain()
        self.assertVec(arm.head("upper"), (0, 0, 1.4))
        self.assertVec(arm.tail("fore"), (0.55, 0, 1.4))
        for pose in arm.evaluate().values():
            self.assertVec(transform_point(pose.skin_matrix, (1, 2, 3)),
                           (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
