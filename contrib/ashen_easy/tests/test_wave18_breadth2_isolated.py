"""Wave18 breadth2 isolated rows: animation/rig/physics/output.

One test per CHECKLIST-FINAL API+TEST-no-proof row claimed by
proof_wave18_breadth2_isolated.py; each isolates one switch/mode.
All 12 differ from wave14/16/17 breadth rows.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import Clip, Layer, Mixer, Strip, Track, ease  # noqa: E402
from ashen_easy.physics import Emitter, World  # noqa: E402
from ashen_easy.rigging import Armature, auto_weights, skin  # noqa: E402


def arm():
    a = Armature()
    a.add_chain(["upper", "fore", "hand"],
                [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    return a


def const_clip(name="c", chan="x", val=100):
    return Clip(name, {chan: [(0, val), (2, val)]})


class TestWave18Animation(unittest.TestCase):
    def test_a1_easing_known_values(self):
        self.assertEqual(ease("linear", 0.3), 0.3)
        self.assertEqual(ease("ease_in", 0.5), 0.25)
        self.assertEqual(ease("ease_out", 0.5), 0.75)
        self.assertEqual(ease("smoothstep", 0.5), 0.5)
        self.assertAlmostEqual(ease("ease_in_out_cubic", 0.5), 0.5)
        for n in ("linear", "ease_in", "ease_out", "smoothstep",
                  "ease_in_out_cubic"):
            self.assertEqual((ease(n, 0), ease(n, 1)), (0.0, 1.0))

    def test_a2_linear_scalar_vector_keys(self):
        self.assertEqual(Track("x", [(0, 0), (2, 10)]).sample(1), 5.0)
        vec = Track("pos", [(0, (0, 0, 0)), (2, (2, 4, 6))])
        self.assertEqual(vec.sample(1), (1.0, 2.0, 3.0))
        self.assertEqual(vec.sample(0.5), (0.5, 1.0, 1.5))

    def test_a3_strip_blend_in_out(self):
        clip = const_clip()
        plain = Mixer([Layer("l", [Strip(clip)])], base={"x": 0})
        bin_ = Mixer([Layer("l", [Strip(clip, blend_in=2)])], base={"x": 0})
        bout = Mixer([Layer("l", [Strip(clip, blend_out=2)])], base={"x": 0})
        ts = (0, 0.5, 1, 1.5, 2)
        self.assertEqual([plain.sample(t)["x"] for t in ts], [100.0] * 5)
        self.assertEqual([bin_.sample(t)["x"] for t in ts],
                         [0.0, 15.625, 50.0, 84.375, 100.0])
        self.assertEqual([bout.sample(t)["x"] for t in ts],
                         [100.0, 84.375, 50.0, 15.625, 0.0])

    def test_a4_strip_weight_mute_solo(self):
        clip, wave = const_clip(), const_clip("w", "arm", 7)
        full = Mixer([Layer("l", [Strip(clip)])], base={"x": 0})
        half = Mixer([Layer("l", [Strip(clip, weight=0.5)])], base={"x": 0})
        self.assertEqual((full.sample(1)["x"], half.sample(1)["x"]),
                         (100.0, 50.0))
        muted = Mixer([Layer("a", [Strip(clip)], mute=True),
                       Layer("b", [Strip(wave)])]).sample(0)
        self.assertNotIn("x", muted)
        self.assertEqual(muted["arm"], 7.0)
        solo = Mixer([Layer("a", [Strip(clip)]),
                      Layer("b", [Strip(wave)], solo=True)]).sample(0.5)
        self.assertEqual(set(solo), {"arm"})


class TestWave18Rigging(unittest.TestCase):
    def test_r1_child_does_not_move_parent(self):
        a = arm()
        a.rotate("fore", (0, 1, 0), 90)
        for got, want in zip(a.tail("upper"), (0.3, 0, 1.4)):
            self.assertAlmostEqual(got, want, places=9)
        for got, want in zip(a.tail("fore"), (0.3, 0, 1.15)):
            self.assertAlmostEqual(got, want, places=9)
        for got, want in zip(a.tail("hand"), (0.3, 0, 1.0)):
            self.assertAlmostEqual(got, want, places=9)

    def test_r2_full_weight_follows_bone(self):
        a = arm()
        a.rotate("upper", (0, 1, 0), -90)
        for got, want in zip(skin([(0.3, 0, 1.4)], ["upper"], a)[0],
                             (0, 0, 1.7)):
            self.assertAlmostEqual(got, want, places=9)
        for got, want in zip(skin([(0.3, 0.1, 1.4)], [{"upper": 1}], a)[0],
                             (0, 0.1, 1.7)):
            self.assertAlmostEqual(got, want, places=9)

    def test_r3_auto_weights_distance(self):
        weights = auto_weights([(0.05, 0, 1.4), (0.5, 0, 1.4),
                                (0.3, 0, 1.4)], arm(), max_bones=2)
        for w in weights:
            self.assertAlmostEqual(sum(w.values()), 1.0)
            self.assertLessEqual(len(w), 2)
        self.assertGreater(weights[0]["upper"], 0.8)
        self.assertGreater(weights[1]["fore"], 0.8)
        self.assertIn("upper", weights[2])
        self.assertIn("fore", weights[2])


class TestWave18Physics(unittest.TestCase):
    def test_p1_two_balls_exchange_momentum(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        a = w.ball((-2, 0, 0), radius=0.5, velocity=(2, 0, 0),
                   bounciness=1, friction=0)
        b = w.ball((2, 0, 0), radius=0.5, velocity=(-2, 0, 0),
                   bounciness=1, friction=0)
        for _ in range(48):
            w.step(1 / 24, substeps=2)
        self.assertAlmostEqual(a.velocity[0], -2, places=5)
        self.assertAlmostEqual(b.velocity[0], 2, places=5)
        self.assertLess(a.position[0], -1)
        self.assertGreater(b.position[0], 1)

    def test_p2_emitter_rate_fractional(self):
        e = Emitter(rate=7, lifetime=10, ground_z=None, seed=0)
        counts = []
        for _ in range(10):
            e.step(0.1)
            counts.append(len(e))
        self.assertEqual(counts[0], 0)   # 0.7 accumulated, not yet 1
        self.assertEqual(counts[1], 1)   # 1.4 accumulated
        self.assertEqual(counts[-1], 7)  # exactly 7 after 1s
        e2 = Emitter(rate=10, lifetime=10, ground_z=None, seed=0)
        for _ in range(10):
            e2.step(0.1)
        self.assertEqual(len(e2), 10)

    def test_p3_max_particles_cap(self):
        e = Emitter(rate=10000, lifetime=10, max_particles=50, seed=0,
                    ground_z=None)
        e.step(1.0)
        self.assertEqual(len(e), 50)
        e.burst(100)
        self.assertEqual(len(e), 50)
        free = Emitter(rate=10000, lifetime=10, max_particles=5000, seed=0,
                       ground_z=None)
        free.step(0.1)
        self.assertGreater(len(free), 500)


class TestWave18Output(unittest.TestCase):
    def test_o1_custom_preset(self):
        p = out.custom_preset(720, 1280, fps=30)
        self.assertEqual((p.width, p.height, p.fps), (720, 1280, 30.0))
        self.assertAlmostEqual(p.width / p.height, 9 / 16, places=12)
        named = out.get_preset("shorts")
        self.assertNotEqual((named.width, named.height), (p.width, p.height))

    def test_o2_safe_area_4k_scale(self):
        a, b = out.safe_area("shorts"), out.safe_area("shorts_4k")
        self.assertEqual(b.rect.x, 2 * a.rect.x)
        self.assertEqual(b.rect.width, 2 * a.rect.width)
        self.assertLessEqual(abs(b.rect.y - 2 * a.rect.y), 1)
        self.assertLessEqual(abs(b.rect.height - 2 * a.rect.height), 1)


if __name__ == "__main__":
    unittest.main()
