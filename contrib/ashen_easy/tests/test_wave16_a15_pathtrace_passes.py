"""Wave16 A15: pathtrace light passes + compositor compose + external
HDRI/texture files. Tiny renders; run from anywhere:

    python contrib/ashen_easy/tests/test_wave16_a15_pathtrace_passes.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))

import pathtrace as pt  # noqa: E402
import textures as tx  # noqa: E402
import wave16_a15_pathtrace_passes as w16  # noqa: E402


def rich_scene(env=None, tex=None):
    """Glass + emissive + textured + fog: every pass gets energy."""
    return pt.Scene(
        spheres=[
            pt.Sphere((0, 0, 1), 1.0, pt.Material(
                "#ffffff", roughness=0.35, texture=tex)),
            pt.Sphere((1.7, 0.4, 0.5), 0.5,
                      pt.Material.glass("#cfe8ff", roughness=0.05)),
            pt.Sphere((-1.7, -0.6, 2.1), 0.18, pt.Material(
                "#ffffff", emission=(12.0, 7.0, 3.0))),
        ],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1), pt.Material(
            "#ffffff", roughness=0.8, texture=tex), uv_scale=0.4)],
        environment=env, sun_power=1.5,
        medium=pt.Medium(density=0.03, box=((-4, -4, 0), (4, 4, 4))))


class TestPathtracePasses(unittest.TestCase):
    def test_passes_sum_to_beauty_and_beauty_unchanged(self):
        scene = rich_scene(tx.procedural_environment("studio",
                                                     size=(128, 64)),
                           tx.checker(size=128, squares=6))
        cam = pt.Camera()
        plain = pt.render(scene, cam, 48, 27, spp=6, max_depth=5,
                          backend="python")
        with_passes = pt.render(scene, cam, 48, 27, spp=6, max_depth=5,
                                backend="python", return_passes=True)
        self.assertIsNone(plain.passes)
        self.assertEqual(plain.pixels, with_passes.pixels)
        self.assertEqual(sorted(with_passes.passes), sorted(pt.PASS_NAMES))
        for name in pt.PASS_NAMES:
            self.assertEqual(len(with_passes.passes[name]), 48 * 27 * 3)
            self.assertGreater(sum(with_passes.passes[name]), 0.0,
                               f"{name} pass is black")
        err = max(abs(sum(with_passes.passes[n][3 * i + c]
                          for n in pt.PASS_NAMES)
                      - with_passes.pixels[i][c])
                  for i in range(48 * 27) for c in range(3))
        self.assertLess(err, 1e-9)

    def test_clamp_and_adaptive_workers_keep_identity(self):
        scene = rich_scene()
        cam = pt.Camera()
        clamped = pt.render(scene, cam, 32, 18, spp=8, clamp=1.5,
                            backend="python", return_passes=True)
        self.assertLessEqual(max(max(px) for px in clamped.pixels), 1.5)
        err = max(abs(sum(clamped.passes[n][3 * i + c]
                          for n in pt.PASS_NAMES)
                      - clamped.pixels[i][c])
                  for i in range(32 * 18) for c in range(3))
        self.assertLess(err, 1e-9)
        one = pt.render(scene, cam, 32, 18, spp=12, adaptive=True,
                        adaptive_min_spp=4, backend="python",
                        return_passes=True)
        two = pt.render(scene, cam, 32, 18, spp=12, adaptive=True,
                        adaptive_min_spp=4, backend="python", workers=2,
                        return_passes=True)
        self.assertEqual(one.pixels, two.pixels)
        self.assertEqual({k: list(v) for k, v in one.passes.items()},
                         {k: list(v) for k, v in two.passes.items()})

    def test_rust_passes_raise_auto_falls_back_and_validation(self):
        scene = pt.default_scene()  # Rust-renderable without passes
        with self.assertRaises(ValueError):
            pt.render(scene, pt.Camera(), 16, 9, spp=2, backend="rust",
                      return_passes=True)
        img = pt.render(scene, pt.Camera(), 16, 9, spp=2, backend="auto",
                        return_passes=True)
        self.assertEqual(img.backend, "python")
        self.assertIsNotNone(img.passes)
        with self.assertRaises(ValueError):
            pt.render(scene, pt.Camera(), 16, 9, spp=2,
                      return_passes="yes")


class TestFarLightPdf(unittest.TestCase):
    def test_cone_pdf_finite_for_far_points(self):
        # Regression: 1-cos_max underflowed to 0 -> ZeroDivisionError
        # on grazing hits far from a small emissive sphere.
        scene = pt.Scene(spheres=[pt.Sphere(
            (0, 0, 2), 0.16, pt.Material("#ffffff",
                                         emission=(3.0, 7.0, 13.0)))])
        hit = scene.intersect((0, -5, 2), (0, 1, 0))
        for dist in (10.0, 1e4, 1e7, 1e9):
            pdf = scene._light_pdf((dist, 0, 0), hit)
            self.assertTrue(pdf > 0 and pdf != float("inf"))


class TestCompose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = w16.render_pass_bundle(
            rich_scene(tx.procedural_environment("sunset",
                                                 size=(128, 64)),
                       tx.brick(size=(256, 128))),
            pt.Camera(), 64, 36, spp=6, max_depth=5, workers=2)

    def test_bundle_shapes_and_reconstruction(self):
        b = self.bundle
        self.assertEqual(b.beauty.shape, (36, 64, 3))
        self.assertEqual(sorted(b.passes), sorted(w16.PASS_NAMES))
        self.assertEqual(b.depth.shape, (36, 64))
        self.assertTrue(set(np.unique(b.alpha)) <= {0.0, 1.0})
        self.assertLess(b.reconstruction_error()["max_abs"], 1e-9)
        stats = b.pass_stats()
        self.assertAlmostEqual(
            sum(s["energy_share_pct"] for s in stats.values()), 100.0,
            delta=0.1)

    def test_compose_identity_and_relight_math(self):
        b = self.bundle
        raw = w16.compose(b)
        self.assertLess(float(np.abs(raw - b.beauty).max()), 1e-9)
        relit = w16.compose(b, gains={"glossy": 2.0, "environment": 0.0})
        expect = b.beauty + b.passes["glossy"] - b.passes["environment"]
        self.assertLess(float(np.abs(relit - expect).max()), 1e-9)
        black = w16.compose(b, gains={n: 0.0 for n in w16.PASS_NAMES})
        self.assertEqual(float(np.abs(black).max()), 0.0)

    def test_compose_validation_and_grade(self):
        b = self.bundle
        for bad in ({"nope": 1.0}, {"glossy": -1.0}, {"glossy": "x"}):
            with self.assertRaises(ValueError):
                w16.compose(b, gains=bad)
        with self.assertRaises(ValueError):
            w16.compose("not a bundle")
        graded = w16.compose(b, gains={"glossy": 1.4}, grade=True,
                             denoise_quality="balanced")
        self.assertEqual(graded.shape, b.beauty.shape)
        self.assertTrue(np.all(np.isfinite(graded)))
        self.assertGreater(float(np.abs(graded - b.beauty).mean()), 1e-4)

    def test_exr_roundtrip_reconstructs(self):
        import passes
        with tempfile.TemporaryDirectory() as tmp:
            path = w16.save_exr(self.bundle, os.path.join(tmp, "p.exr"))
            channels = passes.read_exr(path)
        for name in ("beauty",) + w16.PASS_NAMES + ("albedo", "normal"):
            for suffix in "RGB":
                self.assertIn(f"{name}.{suffix}", channels)
        self.assertIn("depth.Z", channels)
        total = sum(channels[f"{n}.R"] for n in w16.PASS_NAMES)
        self.assertLess(
            float(np.abs(total - channels["beauty.R"]).max()), 1e-5)


class TestExternalFiles(unittest.TestCase):
    def test_external_hdr_and_png_texture_drive_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            hdr = os.path.join(tmp, "env.hdr")
            tx.procedural_environment("studio", size=(256, 128)
                                      ).save_hdr(hdr)
            png = os.path.join(tmp, "albedo.png")
            tx.brick(size=(256, 128)).save(png)
            env = tx.load_environment(hdr)
            tex = tx.load_texture(png)
            self.assertEqual(env.source, hdr)
            self.assertGreater(env.max_radiance, 4.0)  # real HDR range
            self.assertEqual(tex.source, png)
            bundle = w16.render_pass_bundle(
                rich_scene(env, tex), pt.Camera(), 48, 27, spp=6,
                max_depth=5)
            self.assertLess(bundle.reconstruction_error()["max_abs"], 1e-9)
            # HDRI is visible: environment pass has sky energy and the
            # textured floor makes albedo vary.
            self.assertGreater(bundle.passes["environment"].mean(), 0.001)
            self.assertGreater(bundle.albedo.std(), 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
