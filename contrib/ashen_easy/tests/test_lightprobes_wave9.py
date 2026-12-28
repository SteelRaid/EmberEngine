"""Wave9: Eevee-style light probes / baked GI proof tests.

Real pathtrace bake (Cornell-ish box: red/green walls, emissive ceiling
ball, occluder sphere, sun off so every photon in the probes is GI),
plus analytic SH ground truths.  Run:
    python -m pytest tests/test_lightprobes_wave9.py -q
    python -m unittest tests.test_lightprobes_wave9
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lightprobes import (ProbeGrid, ReflectionProbe, SH,  # noqa: E402
                         bake_scene_grid, fibonacci_sphere, sh_basis)
from pathtrace import Material, Plane, Scene, Sphere  # noqa: E402


def cornell():
    """Red left wall, green right wall, white floor/back, emissive
    ceiling ball, grey occluder sphere.  sun_power=0: GI only."""
    return Scene(
        spheres=[Sphere((0, 0, 2.6), 0.5,
                        Material("#ffffff", emission=(6.0, 6.0, 6.0))),
                 Sphere((0, 0, 0.6), 0.6, Material("#cccccc"))],
        planes=[Plane((0, 0, 0), (0, 0, 1), Material("#dddddd")),
                Plane((-2, 0, 0), (1, 0, 0), Material("#cc2222")),
                Plane((2, 0, 0), (-1, 0, 0), Material("#22cc44")),
                Plane((0, 2.5, 0), (0, -1, 0), Material("#dddddd"))],
        sun_power=0)


class SHAnalyticTests(unittest.TestCase):
    def test_fibonacci_unit_and_errors(self):
        d = fibonacci_sphere(256)
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0,
                                   atol=1e-12)
        for bad in (0, 7, 3.5, "256"):
            with self.assertRaises(ValueError):
                fibonacci_sphere(bad)

    def test_constant_env_irradiance_pi_all_normals(self):
        sh = SH.from_samples(fibonacci_sphere(2048),
                             np.tile([1.0, 0.5, 0.25], (2048, 1)))
        for n in [(0, 0, 1), (1, 0, 0), (0, -1, 0), (1, 1, 1)]:
            np.testing.assert_allclose(
                sh.irradiance(n), np.pi * np.array([1.0, 0.5, 0.25]),
                rtol=2e-3)
        np.testing.assert_allclose(sh.radiance((0, 0, 1)),
                                   [1.0, 0.5, 0.25], rtol=2e-3)

    def test_convergence_with_samples(self):
        errs = []
        for n in (32, 256, 2048):
            sh = SH.from_samples(fibonacci_sphere(n), np.ones((n, 3)))
            errs.append(abs(sh.irradiance((0.3, -0.2, 1))[0] - math.pi))
        self.assertLess(errs[-1], errs[0])
        self.assertLess(errs[-1], 0.01)

    def test_directional_and_ambient(self):
        sh = SH.from_directional((0, 0, 1), (3, 3, 3),
                                 ambient=(0.1, 0.1, 0.1))
        self.assertGreater(sh.irradiance((0, 0, 1))[0],
                           sh.irradiance((0, 0, -1))[0])
        np.testing.assert_allclose(sh.dominant_direction(), [0, 0, 1],
                                   atol=1e-9)
        # Ambient alone is isotropic: E = pi * ambient for any normal.
        amb = SH.from_directional((1, 0, 0), (0, 0, 0),
                                  ambient=(0.2, 0.2, 0.2))
        np.testing.assert_allclose(amb.irradiance((0, 1, 0)),
                                   math.pi * 0.2, rtol=1e-9)
        self.assertTrue(np.all(SH.zero().dominant_direction() == 0))

    def test_sh_arithmetic_and_shape_errors(self):
        a = SH.from_directional((0, 0, 1), (1, 2, 3))
        np.testing.assert_allclose((a + a).coeffs, 2 * a.coeffs)
        np.testing.assert_allclose((2.5 * a).coeffs, 2.5 * a.coeffs)
        with self.assertRaises(ValueError):
            SH(np.zeros((8, 3)))
        with self.assertRaises(ValueError):
            SH.from_samples(np.zeros((4, 3)), np.zeros((5, 3)))
        self.assertEqual(sh_basis(np.array([0.0, 0.0, 1.0])).shape, (9,))


class ProbeGridTests(unittest.TestCase):
    def test_trilinear_continuity_and_clamp(self):
        grid = ProbeGrid.from_function(
            lambda p, d: (0.5 + 0.25 * p[0], 0.2, 0.1),
            ((-1, -1, 0), (1, 1, 2)), (3, 3, 3), samples=64)
        xs = np.linspace(-0.95, 0.95, 40)
        vals = [grid.diffuse_gi((x, 0, 1), (0, 0, 1), (1, 1, 1))[0]
                for x in xs]
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])))
        self.assertLess(max(abs(b - a) for a, b in zip(vals, vals[1:])),
                        0.05)  # no cell-boundary jumps
        # Outside bounds clamps to the edge probe, never extrapolates.
        np.testing.assert_allclose(
            grid.irradiance((99, 0, 1), (0, 0, 1)),
            grid.irradiance((1, 0, 1), (0, 0, 1)))

    def test_albedo_scaling_and_nonnegative(self):
        grid = ProbeGrid.from_function(lambda p, d: (0.4, 0.3, 0.2),
                                       ((-1, -1, 0), (1, 1, 1)),
                                       (2, 2, 2), samples=64)
        full = np.array(grid.diffuse_gi((0, 0, 0.5), (0, 0, 1),
                                        (1, 1, 1)))
        half = np.array(grid.diffuse_gi((0, 0, 0.5), (0, 0, 1),
                                        (0.5, 0.5, 0.5)))
        np.testing.assert_allclose(half, full / 2, rtol=1e-9)
        self.assertEqual(grid.diffuse_gi((0, 0, 0.5), (0, 0, 1),
                                         (0, 0, 0)), (0.0, 0.0, 0.0))
        self.assertTrue(np.all(grid.irradiance((0, 0, 0.5),
                                               (0, 0, -1)) >= 0))

    def test_normal_weighted_leak_guard(self):
        # Left probe lit red from +X, right probe lit blue from -X.
        coeffs = np.zeros((2, 1, 1, 9, 3))
        coeffs[0, 0, 0] = SH.from_directional(
            (1, 0, 0), (4, 0, 0)).coeffs
        coeffs[1, 0, 0] = SH.from_directional(
            (-1, 0, 0), (0, 0, 4)).coeffs
        grid = ProbeGrid(((-1, 0, 0), (1, 1, 1)), (2, 1, 1), coeffs)
        plain = grid.probe_sh((0, 0.5, 0.5))
        guarded = grid.probe_sh((0, 0.5, 0.5), normal=(1, 0, 0))
        # Facing +X, the red (agreeing) probe must gain weight vs plain.
        self.assertGreater(guarded.irradiance((1, 0, 0))[0],
                           plain.irradiance((1, 0, 0))[0])
        self.assertLess(guarded.irradiance((1, 0, 0))[2],
                        plain.irradiance((1, 0, 0))[2])

    def test_io_roundtrip_and_errors(self):
        grid = ProbeGrid.from_function(lambda p, d: (0.3, 0.3, 0.3),
                                       ((-1, -1, 0), (1, 1, 1)),
                                       (2, 3, 2), samples=32)
        with tempfile.TemporaryDirectory() as tmp:
            path = grid.save(os.path.join(tmp, "gi.npz"))
            loaded = ProbeGrid.load(path)
            with self.assertRaises(ValueError):
                grid.save(os.path.join(tmp, "gi.bin"))
        np.testing.assert_allclose(loaded.coeffs, grid.coeffs)
        self.assertEqual(loaded.resolution, (2, 3, 2))
        np.testing.assert_allclose(
            loaded.irradiance((0, 0, 0.5), (0, 0, 1)),
            grid.irradiance((0, 0, 0.5), (0, 0, 1)))
        with self.assertRaises(ValueError):   # inverted bounds
            ProbeGrid(((1, 0, 0), (-1, 1, 1)), (2, 2, 2),
                      np.zeros((2, 2, 2, 9, 3)))
        with self.assertRaises(ValueError):   # coeffs/res mismatch
            ProbeGrid(((-1, -1, 0), (1, 1, 1)), (3, 3, 3),
                      np.zeros((2, 2, 2, 9, 3)))


class BakeSceneGITests(unittest.TestCase):
    """The Eevee bake itself: real rays, colour bleed + occlusion."""

    @classmethod
    def setUpClass(cls):
        cls.grid = bake_scene_grid(
            cornell(), ((-1.8, -1.8, 0.2), (1.8, 1.8, 2.2)),
            resolution=(5, 5, 3), samples=128, bounces=2, seed=7)

    def test_colour_bleeding_red_left_green_right(self):
        left = self.grid.irradiance((-1.2, -1.0, 0.25), (0, 0, 1))
        right = self.grid.irradiance((1.2, -1.0, 0.25), (0, 0, 1))
        self.assertGreater(left[0], left[1])    # red wall bleeds red
        self.assertGreater(right[1], right[0])  # green wall bleeds green
        self.assertGreater(left[0], right[0])
        self.assertGreater(right[1], left[1])

    def test_occlusion_under_sphere_darker_than_open_floor(self):
        under = self.grid.irradiance((0, 0, 0.25), (0, 0, 1))
        open_ = self.grid.irradiance((1.2, 1.2, 0.25), (0, 0, 1))
        self.assertLess(under.mean(), open_.mean() * 0.8)

    def test_up_facing_brighter_than_down_facing(self):
        up = self.grid.irradiance((0, -1.2, 1.0), (0, 0, 1))
        down = self.grid.irradiance((0, -1.2, 1.0), (0, 0, -1))
        self.assertGreater(up.mean(), down.mean() * 2)

    def test_bake_deterministic_per_seed(self):
        kw = dict(resolution=(3, 3, 2), samples=48, bounces=1)
        a = bake_scene_grid(cornell(), ((-1.8, -1.8, 0.2),
                                        (1.8, 1.8, 2.2)), seed=11, **kw)
        b = bake_scene_grid(cornell(), ((-1.8, -1.8, 0.2),
                                        (1.8, 1.8, 2.2)), seed=11, **kw)
        np.testing.assert_allclose(a.coeffs, b.coeffs)


class ReflectionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refl = ReflectionProbe.capture(cornell(), center=(0, 0, 1.2),
                                           size=32, bounces=1)

    def test_cubemap_sees_emissive_and_walls(self):
        up = self.refl.sample((0, 0, 1))       # emissive ceiling ball
        red = self.refl.sample((-1, 0, 0))     # red wall
        green = self.refl.sample((1, 0, 0))    # green wall
        self.assertGreater(up[0], 2.0)
        self.assertGreater(red[0], red[1])
        self.assertGreater(green[1], green[0])

    def test_roughness_prefilter_spreads_energy(self):
        sharp = self.refl.sample((0, 0, 1), roughness=0.0)
        rough = self.refl.sample((0, 0, 1), roughness=1.0)
        self.assertLess(rough[0], sharp[0] * 0.5)
        self.assertGreater(rough[0], 0.0)      # energy spread, not lost
        sizes = [m.shape[1] for m in self.refl.mips]
        self.assertEqual(sizes, [32, 16, 8, 4, 2, 1])

    def test_face_edge_continuity_and_to_sh(self):
        a = np.array(self.refl.sample((1, 0.001, 0.2)))
        b = np.array(self.refl.sample((1, -0.001, 0.2)))
        self.assertLess(np.abs(a - b).max(), 0.2)
        sh = self.refl.to_sh(samples=256)
        self.assertTrue(np.all(sh.irradiance((0, 0, 1)) > 0))

    def test_errors(self):
        with self.assertRaises(ValueError):
            self.refl.sample((0, 0, 0))
        with self.assertRaises(ValueError):
            self.refl.sample((0, 0, 1), roughness=1.5)
        with self.assertRaises(ValueError):
            ReflectionProbe.capture(cornell(), size=15)
        with self.assertRaises(ValueError):
            ReflectionProbe((0, 0, 0), np.zeros((5, 8, 8, 3)))


if __name__ == "__main__":
    unittest.main()
