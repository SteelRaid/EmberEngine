"""Wave19 breadth2 isolated rows: animation/rig/physics/output.

One test per API+TEST-no-proof row claimed by
proof_wave19_breadth2_isolated.py; all 12 differ from wave14/16/17/18.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import (  # noqa: E402
    Clip, Layer, Mixer, Strip, Track, ease, get_easing)
from ashen_easy.physics import Emitter, World  # noqa: E402
from ashen_easy.rigging import Armature, humanoid  # noqa: E402


def arm():
    a = Armature()
    a.add_chain(["upper", "fore", "hand"],
                [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    return a


class TestWave19Animation(unittest.TestCase):
    def test_a1_easing_aliases_clamp(self):
        self.assertEqual(get_easing("ease-in-out"), get_easing("ease_in_out"))
        self.assertEqual(get_easing("smooth"), get_easing("smoothstep"))
        self.assertEqual(ease(lambda t: t * t, 0.5), 0.25)
        self.assertEqual(ease(None, 0.4), 0.4)
        self.assertEqual(ease("linear", 5), 1.0)
        self.assertEqual(ease("linear", -5), 0.0)

    def test_a2_rekey_replaces_sort(self):
        tr = Track("x").add(2, 10).add(0, 0).add(2, 20)
        self.assertEqual(len(tr), 2)
        self.assertEqual(tr.sample(2), 20.0)
        self.assertEqual(tr.sample(1), 10.0)
        self.assertEqual((tr.start, tr.end, tr.duration), (0.0, 2.0, 2.0))

    def test_a3_crossfade(self):
        a = Clip("a", {"x": [(0, 0), (4, 0)]})
        b = Clip("b", {"x": [(0, 100), (2, 100)]})
        mixer = Mixer.crossfade(a, b, at=1, duration=2)
        self.assertEqual(mixer.sample(0.5)["x"], 0.0)
        self.assertAlmostEqual(mixer.sample(2)["x"], 50.0)
        self.assertAlmostEqual(mixer.sample(3)["x"], 100.0)
        with self.assertRaises(ValueError):
            Mixer.crossfade(a, b, at=0, duration=0)

    def test_a4_vector_channels_mix(self):
        a = Clip("a", {"pos": [(0, (0, 0, 0)), (1, (0, 0, 0))]})
        b = Clip("b", {"pos": [(0, (2, 4, 6)), (1, (2, 4, 6))]})
        mixer = Mixer([Layer("l", [Strip(a), Strip(b, mode="add")])])
        self.assertEqual(mixer.sample(0)["pos"], (2.0, 4.0, 6.0))
        bad = Mixer([Layer("l", [Strip(a),
                                  Strip(Clip("s", {"pos": [(0, 1), (1, 1)]}))])])
        with self.assertRaises(ValueError):
            bad.sample(0)


class TestWave19Rigging(unittest.TestCase):
    def test_r1_bone_lengths_preserved(self):
        rig = humanoid()
        rest = {n: rig[n].length for n in rig.names}
        rig.rotate("chest", (1, 0, 0), 20)
        rig.rotate("upper_arm.L", (0, 1, 0), -35)
        rig.rotate("thigh.R", (1, 0, 0), 50)
        for name, pose in rig.evaluate().items():
            self.assertAlmostEqual(math.dist(pose.head, pose.tail),
                                   rest[name], places=9)

    def test_r2_local_twist_keeps_tail(self):
        local, world = arm(), arm()
        local.rotate("upper", axis=(0, 1, 0), degrees=90, space="local")
        world.rotate("upper", axis=(0, 1, 0), degrees=90)
        for got, want in zip(local.tail("fore"), (0.55, 0, 1.4)):
            self.assertAlmostEqual(got, want, places=9)
        self.assertGreater(abs(world.tail("fore")[2] - 1.4), 0.1)

    def test_r3_move_root_translates(self):
        rig = arm()
        rig.move("upper", (1, 2, 0.5))
        for got, want in zip(rig.head("upper"), (1, 2, 1.9)):
            self.assertAlmostEqual(got, want, places=9)
        for got, want in zip(rig.tail("hand"), (1.7, 2, 1.9)):
            self.assertAlmostEqual(got, want, places=9)
        rig.reset_pose()
        for got, want in zip(rig.tail("hand"), (0.7, 0, 1.4)):
            self.assertAlmostEqual(got, want, places=9)


class TestWave19Physics(unittest.TestCase):
    def test_p1_gravity_accelerates(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 10))
        w.step(1.0)
        self.assertAlmostEqual(b.velocity[2], -9.81, places=6)
        self.assertLess(b.position[2], 10)

    def test_p2_friction_slows_sliding(self):
        def slide(friction):
            w = World()
            b = w.ball((0, 0, 0.5), radius=0.5, velocity=(4, 0, 0),
                       bounciness=0, friction=friction)
            for _ in range(24):
                w.step(1 / 24, substeps=2)
            return b.position[0]
        self.assertLess(slide(0.9), slide(0.0))

    def test_p3_emitter_deterministic_seed(self):
        def run(seed):
            e = Emitter.sparks(rate=120, seed=seed)
            for _ in range(30):
                e.step(1 / 30)
            return e.positions()
        self.assertEqual(run(7), run(7))
        self.assertNotEqual(run(7), run(8))


class TestWave19Output(unittest.TestCase):
    def test_o1_frame_math(self):
        s = out.get_preset("shorts")
        self.assertEqual(s.frames_for(30), 1800)
        self.assertEqual(s.duration_for(1800), 30.0)
        with self.assertRaises(ValueError):
            s.frames_for(0)

    def test_o2_safe_contains_clamp(self):
        area = out.safe_area("shorts")
        self.assertTrue(area.contains_point(*area.rect.center))
        self.assertFalse(area.contains_point(1079, 1919))
        clamped = out.clamp_rect_to_safe((900, 1800, 400, 200), area)
        self.assertTrue(area.contains_rect(clamped))
        huge = out.clamp_rect_to_safe((0, 0, 5000, 5000), area)
        self.assertEqual((huge.width, huge.height),
                         (area.rect.width, area.rect.height))


if __name__ == "__main__":
    unittest.main()
