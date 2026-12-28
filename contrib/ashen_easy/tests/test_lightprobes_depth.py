"""Light-probe depth: DDGI visibility, validity/fill, batch queries,
GGX prefilter, box projection, probe-set blending, grid dynamics.

Run: python -m unittest tests.test_lightprobes_depth
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lightprobes import (ProbeGrid, ReflectionProbe, ReflectionProbeSet,  # noqa: E402
                         SH, bake_scene_grid, fibonacci_sphere, shade_point)
from pathtrace import Material, Plane, Scene, Sphere  # noqa: E402


def two_room():
    """Bright red room x<0, dark room x>0, wall at x=0 (analytic)."""
    def fn(p, d):
        return (2.0, 0.2, 0.2) if p[0] < 0 else (0.05, 0.05, 0.05)

    def dist(p, d):
        if p[0] < 0 and d[0] > 0.05:
            return min((0 - p[0]) / d[0], 6.0)
        if p[0] >= 0 and d[0] < -0.05:
            return min((0 - p[0]) / d[0], 6.0)
        return 6.0
    return ProbeGrid.from_function(fn, ((-2, -1, 0), (2, 1, 2)),
                                   (4, 3, 3), samples=256, distance_fn=dist)


def cornell():
    return Scene(
        spheres=[Sphere((0, 0, 2.6), 0.5,
                        Material("#ffffff", emission=(6.0, 6.0, 6.0))),
                 Sphere((0, 0, 0.6), 0.6, Material("#cccccc"))],
        planes=[Plane((0, 0, 0), (0, 0, 1), Material("#dddddd")),
                Plane((-2, 0, 0), (1, 0, 0), Material("#cc2222")),
                Plane((2, 0, 0), (-1, 0, 0), Material("#22cc44")),
                Plane((0, 2.5, 0), (0, -1, 0), Material("#dddddd"))],
        sun_power=0)


class VisibilityTests(unittest.TestCase):
    def test_chebyshev_cuts_wall_leak(self):
        grid = two_room()
        on = grid.irradiance((0.3, 0, 1), (0, 0, 1), visibility=True)
        off = grid.irradiance((0.3, 0, 1), (0, 0, 1), visibility=False)
        self.assertLess(on[0], off[0] * 0.5)      # measured ~0.26x
        # Bright side stays bright (renormalised, not darkened).
        bright = grid.irradiance((-0.5, 0, 1), (0, 0, 1))
        self.assertGreater(bright[0], 3.0)

    def test_no_distance_no_visibility_effect(self):
        grid = ProbeGrid.from_function(lambda p, d: (0.4, 0.3, 0.2),
                                       ((-1, -1, 0), (1, 1, 1)),
                                       (2, 2, 2), samples=32)
        np.testing.assert_allclose(
            grid.irradiance((0, 0, 0.5), (0, 0, 1), visibility=True),
            grid.irradiance((0, 0, 0.5), (0, 0, 1), visibility=False))

    def test_scene_bake_visibility_and_invalid_probe(self):
        grid = bake_scene_grid(cornell(), ((-1.8, -1.8, 0.2),
                                           (1.8, 1.8, 2.2)),
                               resolution=(5, 5, 3), samples=64, bounces=1,
                               seed=7, visibility=True)
        self.assertIsNotNone(grid.distance_coeffs)
        stats = grid.stats()
        self.assertEqual(stats["probes"], 75)
        self.assertLess(stats["valid_probes"], 75)   # inside occluder
        self.assertTrue(stats["visibility"])
        filled = grid.fill_invalid()
        self.assertGreater(filled, 0)
        self.assertTrue(grid.validity.all())
        left = grid.irradiance((-1.2, -1.0, 0.25), (0, 0, 1))
        self.assertGreater(left[0], left[1])         # bleed survives


class BatchTests(unittest.TestCase):
    def test_batch_matches_scalar_with_visibility_and_invalid(self):
        grid = two_room()
        grid.validity[0, 0, 0] = False
        rng = np.random.default_rng(3)
        pts = rng.uniform([-1.9, -0.9, 0.1], [1.9, 0.9, 1.9], (200, 3))
        nrm = rng.normal(size=(200, 3))
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        batch = grid.irradiance_batch(pts, nrm)
        scalar = np.array([grid.irradiance(p, n) for p, n in zip(pts, nrm)])
        np.testing.assert_allclose(batch, scalar, atol=1e-9)
        gi = grid.diffuse_gi_batch(pts, nrm, np.full((200, 3), 0.5))
        np.testing.assert_allclose(gi, batch * 0.5 / math.pi, atol=1e-12)
        with self.assertRaises(ValueError):
            grid.irradiance_batch(pts, nrm[:10])

    def test_reflection_batch_matches_scalar(self):
        faces = np.random.default_rng(1).random((6, 16, 16, 3))
        probe = ReflectionProbe((0, 0, 0), faces)
        dirs = np.random.default_rng(2).normal(size=(100, 3))
        rough = np.linspace(0, 1, 100)
        batch = probe.sample_batch(dirs, rough)
        scalar = np.array([probe.sample(d, r) for d, r in zip(dirs, rough)])
        np.testing.assert_allclose(batch, scalar, atol=1e-12)
        with self.assertRaises(ValueError):
            probe.sample_batch(dirs, 1.5)


class GridDynamicsTests(unittest.TestCase):
    def test_fill_invalid_analytic(self):
        grid = ProbeGrid.from_function(
            lambda p, d: (0.6, 0.3, 0.1), ((-1, -1, 0), (1, 1, 1)),
            (3, 3, 3), samples=32,
            validity_fn=lambda p: not (abs(p[0]) < 0.1 and abs(p[1]) < 0.1))
        self.assertFalse(grid.validity.all())
        before = grid.irradiance((0, 0, 0.5), (0, 0, 1))
        self.assertGreater(grid.fill_invalid(), 0)
        self.assertTrue(grid.validity.all())
        np.testing.assert_allclose(
            grid.irradiance((0, 0, 0.5), (0, 0, 1)), before, atol=0.05)
        dead = ProbeGrid(((-1, -1, 0), (1, 1, 1)), (2, 2, 2),
                         np.zeros((2, 2, 2, 9, 3)),
                         validity=np.zeros((2, 2, 2), bool))
        with self.assertRaises(ValueError):
            dead.fill_invalid()
        # All-invalid query still returns something (plain fallback).
        self.assertTrue(np.all(dead.irradiance((0, 0, 0), (0, 0, 1)) == 0))

    def test_blend_scale_update_probe(self):
        day = ProbeGrid.from_function(lambda p, d: (1.0, 1.0, 1.0),
                                      ((-1, -1, 0), (1, 1, 1)),
                                      (2, 2, 2), samples=32)
        night = ProbeGrid.from_function(lambda p, d: (0.0, 0.0, 0.2),
                                        ((-1, -1, 0), (1, 1, 1)),
                                        (2, 2, 2), samples=32)
        mid = day.blend(night, 0.5)
        np.testing.assert_allclose(mid.coeffs,
                                   (day.coeffs + night.coeffs) / 2)
        np.testing.assert_allclose((2 * day).coeffs, 2 * day.coeffs)
        with self.assertRaises(ValueError):
            day.blend(night, 1.5)
        other = ProbeGrid.from_function(lambda p, d: (0, 0, 0),
                                        ((-2, -1, 0), (1, 1, 1)),
                                        (2, 2, 2), samples=32)
        with self.assertRaises(ValueError):
            day.blend(other, 0.5)
        pos = day.update_probe((0, 0, 0), lambda p, d: (0.0, 0.0, 0.0),
                               samples=32)
        self.assertEqual(pos, (-1.0, -1.0, 0.0))
        self.assertTrue(np.all(day.coeffs[0, 0, 0] == 0))

    def test_io_roundtrip_visibility_validity(self):
        grid = two_room()
        grid.validity[1, 1, 1] = False
        with tempfile.TemporaryDirectory() as tmp:
            loaded = ProbeGrid.load(grid.save(os.path.join(tmp, "g.npz")))
        np.testing.assert_allclose(loaded.distance_coeffs,
                                   grid.distance_coeffs)
        np.testing.assert_array_equal(loaded.validity, grid.validity)
        np.testing.assert_allclose(
            loaded.irradiance((0.3, 0, 1), (0, 0, 1)),
            grid.irradiance((0.3, 0, 1), (0, 0, 1)))

    def test_sh_windowed_reduces_ringing_keeps_dc(self):
        sh = SH.from_directional((0, 0, 1), (3, 3, 3))
        dirs = fibonacci_sphere(2048)
        raw_min = min(sh.radiance(d)[0] for d in dirs)
        win = sh.windowed(1.0)
        win_min = min(win.radiance(d)[0] for d in dirs)
        self.assertLess(raw_min, -0.2)
        self.assertGreater(win_min, raw_min * 0.5)
        self.assertAlmostEqual(win.coeffs[0, 0], sh.coeffs[0, 0])
        np.testing.assert_allclose(sh.windowed(0).coeffs, sh.coeffs)
        with self.assertRaises(ValueError):
            sh.windowed(-1)


class ReflectionDepthTests(unittest.TestCase):
    def test_ggx_constant_env_preserved_and_highlight_spreads(self):
        const = ReflectionProbe((0, 0, 0), np.full((6, 16, 16, 3), 0.7))
        ggx = const.prefilter_ggx(samples=64)
        for rough in (0.0, 0.4, 1.0):
            np.testing.assert_allclose(ggx.sample((1, 2, 3), rough),
                                       (0.7, 0.7, 0.7), atol=1e-9)
        faces = np.zeros((6, 32, 32, 3))
        faces[4, 14:18, 14:18] = 10.0            # bright spot on +Z
        spot = ReflectionProbe((0, 0, 0), faces)
        ggx = spot.prefilter_ggx(samples=128)
        peaks = [ggx.sample((0, 0, 1), r)[0] for r in (0, 0.25, 0.5, 0.75)]
        self.assertTrue(all(b < a for a, b in zip(peaks, peaks[1:])))
        # GGX has a real tail at 45 degrees; box blur has none.
        self.assertGreater(ggx.sample((0, 1, 1), 0.5)[0], 0.01)
        self.assertEqual(spot.sample((0, 1, 1), 0.5)[0], 0.0)
        with self.assertRaises(ValueError):
            spot.prefilter_ggx(samples=4)

    def test_box_projection_parallax(self):
        probe = ReflectionProbe((0, 0, 1), np.ones((6, 8, 8, 3)),
                                box=((-2, -2, 0), (2, 2, 3)))
        # Near +X wall reflecting straight up: corrected direction tilts
        # toward +X (ceiling point above the shading point).
        d = probe.project_direction((1.5, 0, 1), (0, 0, 1))
        self.assertGreater(d[0], 0.3)
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0)
        # Outside the box / no box: unchanged.
        np.testing.assert_allclose(
            probe.project_direction((9, 0, 1), (0, 0, 1)), (0, 0, 1))
        plain = ReflectionProbe((0, 0, 1), np.ones((6, 8, 8, 3)))
        np.testing.assert_allclose(
            plain.project_direction((1.5, 0, 1), (0, 0, 1)), (0, 0, 1))
        with self.assertRaises(ValueError):
            ReflectionProbe((0, 0, 0), np.ones((6, 8, 8, 3)),
                            box=((2, 0, 0), (-2, 1, 1)))

    def test_influence_and_probe_set_blending(self):
        red = ReflectionProbe((-2, 0, 1), np.tile([1.0, 0, 0], (6, 4, 4, 1)),
                              influence_radius=3.0, blend=2.0)
        blue = ReflectionProbe((2, 0, 1), np.tile([0.0, 0, 1.0],
                                                   (6, 4, 4, 1)),
                               influence_radius=3.0, blend=2.0)
        probes = ReflectionProbeSet([red, blue], ambient=(0.1, 0.1, 0.1))
        mid = probes.sample((0, 0, 1), (0, 0, 1))
        self.assertAlmostEqual(mid[0], mid[2], places=6)   # even mix
        self.assertGreater(mid[0], 0.3)
        near_red = probes.sample((-2, 0, 1), (0, 0, 1))
        self.assertGreater(near_red[0], near_red[2])
        far = probes.sample((50, 0, 1), (0, 0, 1))
        np.testing.assert_allclose(far, (0.1, 0.1, 0.1))   # ambient fill
        self.assertEqual(red.influence_weight((50, 0, 1)), 0.0)
        with self.assertRaises(ValueError):
            ReflectionProbeSet([])

    def test_specular_fresnel_and_shade_point(self):
        probe = ReflectionProbe((0, 0, 1), np.ones((6, 8, 8, 3)))
        head_on = probe.specular((0, 0, 0), (0, 0, 1), (0, 0, 1),
                                 roughness=0.2)
        grazing = probe.specular((0, 0, 0), (0, 0, 1),
                                 (0.999, 0, 0.045), roughness=0.2)
        self.assertAlmostEqual(head_on[0], 0.04, places=6)  # f0
        self.assertGreater(grazing[0], 0.5)                 # -> 1
        grid = ProbeGrid.from_function(lambda p, d: (0.5, 0.5, 0.5),
                                       ((-1, -1, 0), (1, 1, 2)),
                                       (2, 2, 2), samples=32)
        out = shade_point(grid, probe, point=(0, 0, 1), normal=(0, 0, 1),
                          view_dir=(0, 0, 1), albedo=(1, 1, 1))
        np.testing.assert_allclose(
            out["total"],
            np.array(out["diffuse"]) + np.array(out["specular"]))
        self.assertGreater(out["diffuse"][0], 0.4)

    def test_reflection_io_roundtrip(self):
        probe = ReflectionProbe((1, 2, 3),
                                np.random.default_rng(0).random((6, 8, 8, 3)),
                                box=((-1, -1, 0), (3, 3, 4)),
                                influence_radius=5.0, blend=1.5)
        with tempfile.TemporaryDirectory() as tmp:
            loaded = ReflectionProbe.load(
                probe.save(os.path.join(tmp, "r.npz")))
            with self.assertRaises(ValueError):
                probe.save(os.path.join(tmp, "r.bin"))
        self.assertEqual(loaded.center, (1.0, 2.0, 3.0))
        np.testing.assert_allclose(loaded.mips[0], probe.mips[0])
        np.testing.assert_allclose(loaded.box[1], (3, 3, 4))
        self.assertEqual(loaded.influence_radius, 5.0)
        self.assertTrue(loaded.stats()["box_projection"])


if __name__ == "__main__":
    unittest.main()
