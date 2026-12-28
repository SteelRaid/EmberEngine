"""Wave5: denoiser (OIDN-style) + light probes/GI tests. Fast/synthetic."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from denoiser import Denoiser, denoise, psnr, render_aovs, ssim  # noqa: E402
from lightprobes import (ProbeGrid, ReflectionProbe, SH,  # noqa: E402
                         bake_scene_grid, fibonacci_sphere)
from pathtrace import Camera, Image, Sphere, Material, Plane, Scene  # noqa: E402


def synthetic():
    rng = np.random.default_rng(0)
    h, w = 72, 128
    ref = np.zeros((h, w, 3))
    ref[:, :, :] = np.linspace(0.1, 0.8, w)[None, :, None]
    ref[:, 64:] *= [1.5, 0.4, 0.4]
    ref[20:50, 20:50] = [0.2, 0.9, 0.3]
    noisy = np.maximum(ref + rng.normal(0, 0.15, ref.shape), 0)
    albedo = np.where(np.arange(w)[None, :, None] >= 64,
                      [0.9, 0.2, 0.2], [0.5, 0.5, 0.5]) * np.ones_like(ref)
    normal = np.zeros_like(ref)
    normal[..., 2] = 1.0
    return ref, noisy, albedo, normal


class DenoiserTests(unittest.TestCase):
    def test_psnr_gain_with_aovs(self):
        ref, noisy, albedo, normal = synthetic()
        clean = denoise(noisy, albedo=albedo, normal=normal)
        self.assertGreater(psnr(clean, ref, peak=1.0),
                           psnr(noisy, ref, peak=1.0) + 5.0)
        self.assertGreater(ssim(clean, ref), ssim(noisy, ref))

    def test_edge_preserved(self):
        ref, noisy, albedo, normal = synthetic()
        clean = denoise(noisy, albedo=albedo, normal=normal)
        # Red side stays red-dominant right up to the albedo edge.
        self.assertGreater(clean[10, 66, 0], clean[10, 66, 1] * 1.5)

    def test_image_roundtrip_and_class(self):
        ref, noisy, albedo, normal = synthetic()
        img = Image(128, 72, [tuple(p) for p in noisy.reshape(-1, 3)])
        out = Denoiser("fast")(img, albedo=albedo, normal=normal)
        self.assertIsInstance(out, Image)
        self.assertEqual(len(out.pixels), 128 * 72)

    def test_errors(self):
        ref, noisy, albedo, normal = synthetic()
        with self.assertRaises(ValueError):
            denoise(noisy, quality="ultra")
        with self.assertRaises(ValueError):
            denoise(noisy, albedo=albedo[:10])
        with self.assertRaises(ValueError):
            denoise(noisy, bogus_option=1)

    def test_render_aovs(self):
        scene = Scene(spheres=[Sphere((0, 0, 1), 1.0, Material("#ff0000"))],
                      planes=[Plane()])
        aovs = render_aovs(scene, Camera(eye=(0, -5, 1.5),
                                         target=(0, 0, 1)), 32, 18)
        self.assertEqual(aovs["albedo"].shape, (18, 32, 3))
        centre = aovs["albedo"][9, 16]
        self.assertGreater(centre[0], 0.9)  # red sphere albedo
        self.assertTrue(np.isfinite(aovs["depth"][9, 16]))


class ProbeTests(unittest.TestCase):
    def test_constant_env_irradiance_is_pi(self):
        sh = SH.from_samples(fibonacci_sphere(1024), np.ones((1024, 3)))
        np.testing.assert_allclose(sh.irradiance((0, 0, 1)), np.pi,
                                   rtol=1e-3)
        np.testing.assert_allclose(sh.irradiance((1, 0, 0)), np.pi,
                                   rtol=1e-3)

    def test_directional_sun(self):
        sh = SH.from_directional((0, 0, 1), (3, 3, 3),
                                 ambient=(0.1, 0.1, 0.1))
        self.assertGreater(sh.irradiance((0, 0, 1))[0],
                           sh.irradiance((0, 0, -1))[0])
        np.testing.assert_allclose(sh.dominant_direction(), [0, 0, 1],
                                   atol=1e-6)

    def test_grid_interpolation_and_io(self):
        grid = ProbeGrid.from_function(
            lambda p, d: (0.5 + 0.1 * p[0], 0.2, 0.1),
            ((-1, -1, 0), (1, 1, 2)), (3, 3, 3), samples=64)
        left = grid.diffuse_gi((-0.9, 0, 1), (0, 0, 1), (1, 1, 1))[0]
        right = grid.diffuse_gi((0.9, 0, 1), (0, 0, 1), (1, 1, 1))[0]
        self.assertGreater(right, left)  # trilinear gradient survives
        with tempfile.TemporaryDirectory() as tmp:
            path = grid.save(os.path.join(tmp, "g.npz"))
            loaded = ProbeGrid.load(path)
        np.testing.assert_allclose(loaded.coeffs, grid.coeffs)

    def test_bake_scene_grid_colour_bleed(self):
        # Red emissive wall ball: probes near it pick up red GI.
        scene = Scene(
            spheres=[Sphere((0, 2.0, 1.0), 0.8,
                            Material("#ffffff", emission=(4.0, 0.2, 0.2)))],
            planes=[Plane()])
        grid = bake_scene_grid(scene, ((-2, -2, 0.2), (2, 2, 2.5)),
                               resolution=(3, 3, 2), samples=96, bounces=1)
        near = grid.irradiance((0, 0.8, 0.5), (0, 1, 0))
        far = grid.irradiance((0, -1.8, 0.5), (0, 1, 0))
        self.assertGreater(near[0], far[0])
        self.assertGreater(near[0], near[1])  # red-dominant bleed

    def test_reflection_probe(self):
        scene = Scene(
            spheres=[Sphere((0, 3.0, 1.0), 1.0,
                            Material("#ffffff", emission=(5.0, 1.0, 1.0)))],
            planes=[Plane()])
        refl = ReflectionProbe.capture(scene, center=(0, 0, 1.0), size=16)
        toward = refl.sample((0, 1, 0))
        away = refl.sample((0, -1, 0))
        self.assertGreater(toward[0], away[0])
        rough = refl.sample((0, 1, 0), roughness=1.0)
        self.assertLess(rough[0], toward[0])  # prefilter spreads energy
        with self.assertRaises(ValueError):
            refl.sample((0, 0, 0))
        with self.assertRaises(ValueError):
            ReflectionProbe.capture(scene, size=15)


if __name__ == "__main__":
    unittest.main()
