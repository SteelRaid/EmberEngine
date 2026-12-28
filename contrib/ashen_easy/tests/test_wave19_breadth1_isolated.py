"""Wave19 breadth1 isolated rows: textures / curves / scatter (12 rows).

One test per API+TEST-no-proof row claimed by
proof_wave19_breadth1_isolated.py; none flipped in wave14/16/17/18.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashen_easy.curves import (  # noqa: E402
    CurveError, bezier, cubic_bezier, quadratic_bezier, route)
from ashen_easy.physics import scatter  # noqa: E402
from ashen_easy.textures import (  # noqa: E402
    Sampler, Texture, TextureError, checker, gradient)


def tex2x2():
    return Texture.from_pixels(
        [[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 255)]],
        sampler=Sampler.make(filter="nearest"))


class TestWave19Textures(unittest.TestCase):
    def test_wrap_modes(self):
        tex = tex2x2()
        self.assertEqual(tex.sample(1.25, 0.75), (1.0, 0.0, 0.0))
        self.assertEqual(tex.sample(-0.75, 0.75), (1.0, 0.0, 0.0))
        clamped = tex.with_params(wrap="clamp")
        self.assertEqual(clamped.sample(5.0, 0.75), (0.0, 1.0, 0.0))
        self.assertEqual(clamped.sample(-5.0, 0.75), (1.0, 0.0, 0.0))
        mirrored = tex.with_params(wrap="mirrored")
        self.assertEqual(mirrored.sample(1.25, 0.75), (0.0, 1.0, 0.0))
        self.assertEqual(mirrored.sample(2.25, 0.75), (1.0, 0.0, 0.0))

    def test_bilinear_midpoint(self):
        mid = tex2x2().with_params(filter="linear").sample(0.5, 0.5)
        for c in mid:
            self.assertAlmostEqual(c, 0.5, places=6)

    def test_checker_pattern(self):
        tex = checker(size=64, squares=2, color1="#000000", color2="#ffffff")
        self.assertEqual(tex.pixel(0, 0), (0, 0, 0))
        self.assertEqual(tex.pixel(63, 0), (255, 255, 255))
        self.assertEqual(tex.pixel(0, 63), (255, 255, 255))
        self.assertEqual(tex.pixel(63, 63), (0, 0, 0))
        self.assertEqual(checker(size=(64, 32), squares=(4, 2)).size, (64, 32))

    def test_gradient_directions_stops(self):
        g = gradient(size=101, color1="#000000", color2="#ffffff")
        self.assertLess(g.pixel(0, 0)[0], 5)
        self.assertGreater(g.pixel(100, 0)[0], 250)
        self.assertAlmostEqual(g.pixel(50, 0)[0], 128, delta=2)
        stops = gradient(size=101, stops=[(0, "#000000"), (0.5, "#ff0000"),
                                          (1, "#ffffff")])
        self.assertEqual(stops.pixel(50, 0), (255, 0, 0))
        radial = gradient(size=101, color1="#000000", color2="#ffffff",
                          direction="radial")
        self.assertLess(radial.pixel(50, 50)[0], 5)
        self.assertGreater(radial.pixel(0, 0)[0], 250)
        with self.assertRaises(TextureError):
            gradient(direction="diagonal-ish")


class TestWave19Curves(unittest.TestCase):
    def test_sample_evenly_spacing(self):
        c = cubic_bezier((0, 0, 0), (0, 10, 0), (10, 10, 0), (10, 0, 0))
        pts = c.sample_evenly(11)
        gaps = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
        self.assertLess(max(gaps) / min(gaps), 1.15)
        self.assertAlmostEqual(sum(gaps), c.length(), delta=0.05 * c.length())

    def test_point_at_distance_clamps(self):
        c = bezier([(0, 0, 0), (10, 0, 0)])
        self.assertEqual(c.point_at_distance(-5), (0.0, 0.0, 0.0))
        self.assertEqual(c.point_at_distance(99), (10.0, 0.0, 0.0))
        self.assertAlmostEqual(c.point_at_distance(2.5)[0], 2.5, places=6)

    def test_bounds_contain_samples(self):
        c = quadratic_bezier((0, 0, 0), (5, 10, 4), (10, 0, 0))
        lo, hi = c.bounds()
        self.assertEqual((lo[0], hi[0]), (0.0, 10.0))
        self.assertAlmostEqual(hi[1], 5.0, delta=0.05)
        self.assertAlmostEqual(hi[2], 2.0, delta=0.05)
        for i in range(101):
            s = c.point(i / 100)
            for k in range(3):
                # sampled bounds: apex excursion 0.00013, tolerance stated
                self.assertTrue(lo[k] - 0.001 <= s[k] <= hi[k] + 0.001)

    def test_dashes_dash_gap(self):
        dashes = route([(0, 0), (10, 0)]).dashes(dash=2, gap=1)
        self.assertEqual([(s[0][0], s[-1][0]) for s in dashes],
                         [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 10.0)])
        bent = route([(0, 0), (1, 0), (1, 9)]).dashes(dash=3, gap=1)[0]
        self.assertIn((1.0, 0.0, 0.0), bent)
        with self.assertRaises(CurveError):
            route([(0, 0), (10, 0)]).dashes(dash=0)


class TestWave19Scatter(unittest.TestCase):
    def test_scatter_rect_determinism(self):
        a = scatter(50, center=(10, 0, 1), size=(20, 10), seed=5)
        self.assertEqual(a, scatter(50, center=(10, 0, 1), size=(20, 10),
                                     seed=5))
        self.assertEqual(len(a), 50)
        self.assertTrue(all(0 <= p.position[0] <= 20
                            and -5 <= p.position[1] <= 5
                            and p.position[2] == 1 for p in a))
        self.assertNotEqual(a, scatter(50, center=(10, 0, 1),
                                       size=(20, 10), seed=6))

    def test_scatter_disc_ring_shape(self):
        disc = scatter(100, radius=5, seed=1)
        self.assertTrue(all(math.hypot(p.position[0], p.position[1]) <= 5.001
                            for p in disc))
        ring = scatter(20, radius=5, shape="ring", seed=1)
        self.assertTrue(all(abs(math.hypot(p.position[0], p.position[1]) - 5)
                            < 1e-9 for p in ring))

    def test_min_distance_respected(self):
        pts = scatter(40, size=(30, 30), seed=2, min_distance=2.0)
        pair_min = min(math.hypot(p.position[0] - q.position[0],
                                  p.position[1] - q.position[1])
                       for i, p in enumerate(pts) for q in pts[i + 1:])
        self.assertGreaterEqual(pair_min, 2.0 - 1e-9)

    def test_avoid_clearing_rect(self):
        pts = scatter(80, size=(20, 20), seed=3, avoid=[(0, 0, 4)],
                      avoid_rects=[(6, 6, 4, 4)])
        self.assertTrue(all(math.hypot(p.position[0], p.position[1]) >= 4
                            for p in pts))
        self.assertTrue(all(not (4 < p.position[0] < 8
                                 and 4 < p.position[1] < 8) for p in pts))


if __name__ == "__main__":
    unittest.main()
