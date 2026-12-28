"""Tests for contrib/ashen_easy/pbr_raster.py (GGX/IBL/ACES/bloom/SSAO/SSR).

Run: python3 contrib/ashen_easy/tests/test_pbr_raster.py
     python3 -m pytest contrib/ashen_easy/tests/test_pbr_raster.py
"""
import importlib.util
import pathlib
import sys
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve()
spec = importlib.util.spec_from_file_location(
    "pbr_raster", HERE.parent.parent / "pbr_raster.py")
m = importlib.util.module_from_spec(spec)
sys.modules["pbr_raster"] = m
spec.loader.exec_module(m)


def tiny_scene():
    scene = m.Scene(env=m.Environment.procedural_sky(width=128),
                    ibl_intensity=0.9)
    scene.add(m.plane(20), m.PBRMaterial("#15171d", roughness=0.1))
    scene.add(m.sphere(0.5, 24, 16),
              m.PBRMaterial("#d4a24a", roughness=0.25, metallic=1.0),
              position=(0, 0.5, 0))
    scene.add(m.box((1.4, 0.08, 0.08)),
              m.PBRMaterial("#000000", emissive="#ffb45e", emissive_strength=12),
              position=(0, 1.5, -0.8))
    return scene


CAM = m.Camera(position=(0, 1.4, 3.6), look_at=(0, 0.5, 0))


class TestBRDF(unittest.TestCase):
    def test_ggx_peak_sharpens_with_smoothness(self):
        self.assertGreater(m.ggx_d(1.0, 0.1), m.ggx_d(1.0, 0.9))
        self.assertGreater(m.ggx_d(1.0, 0.5), m.ggx_d(0.5, 0.5))

    def test_fresnel_grazing_to_one(self):
        f0 = np.array([0.04, 0.04, 0.04])
        self.assertAlmostEqual(float(m.fresnel_schlick(1.0, f0)[0]), 0.04, 5)
        self.assertAlmostEqual(float(m.fresnel_schlick(0.0, f0)[0]), 1.0, 5)

    def test_smith_in_range(self):
        g = m.smith_g(np.array([0.2, 0.8]), np.array([0.5, 0.9]), 0.4)
        self.assertTrue(((g > 0) & (g <= 1)).all())

    def test_brdf_lut_sane(self):
        lut = m.brdf_lut(size=64, samples=256)
        self.assertEqual(lut.shape, (64, 64, 2))
        self.assertTrue(np.isfinite(lut).all())
        # smooth surface, head-on: scale+bias near 1 (energy preserved)
        self.assertGreater(lut[2, -2].sum(), 0.7)
        self.assertLess(lut[2, -2].sum(), 1.15)
        # rough surface loses more energy
        self.assertLess(lut[-2, -2].sum(), lut[2, -2].sum())


class TestTonemapBloom(unittest.TestCase):
    def test_aces_monotonic_and_bounded(self):
        x = np.array([0.0, 0.18, 1.0, 4.0, 100.0])
        y = m.aces_tonemap(x)
        self.assertTrue((np.diff(y) > 0).all())
        self.assertLessEqual(y.max(), 1.0)
        self.assertGreater(y[1], 0.2)          # mid grey not crushed
        self.assertLess(y[1], 0.45)

    def test_bloom_only_from_bright(self):
        dark = np.full((64, 64, 3), 0.2)
        self.assertLess(m.bloom_pass(dark).max(), 1e-6)
        bright = dark.copy(); bright[30:34, 30:34] = 8.0
        b = m.bloom_pass(bright)
        self.assertGreater(b.max(), 0.1)
        self.assertGreater(b[20, 32].max(), 0.0)   # glow spreads


class TestRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = tiny_scene()
        cls.out = m.render(cls.scene, CAM, width=256, height=144,
                           ssao_strength=1.5, ssao_radius=0.5)

    def test_image_shape_and_range(self):
        img = self.out["image"]
        self.assertEqual(img.shape, (144, 256, 3))
        self.assertEqual(img.dtype, np.uint8)
        self.assertGreater(img.std(), 10)          # not blank/flat

    def test_hdr_no_fireflies(self):
        self.assertTrue(np.isfinite(self.out["hdr"]).all())
        self.assertLess(self.out["hdr"].max(), 500)

    def test_ssao_occludes_somewhere_not_everywhere(self):
        ao = self.out["passes"]["ssao"]
        self.assertLess(ao.min(), 0.9)
        self.assertGreater((ao > 0.95).mean(), 0.3)

    def test_ssr_hits_on_glossy_floor(self):
        self.assertGreater((self.out["passes"]["ssr_weight"] > 0.02).sum(), 50)

    def test_bloom_present_from_emissive(self):
        self.assertGreater(self.out["passes"]["bloom"].max(), 0.05)

    def test_toggles_change_output(self):
        plain = m.render(self.scene, CAM, width=256, height=144,
                         bloom=False, ssao=False, ssr=False)
        self.assertFalse(np.array_equal(plain["image"], self.out["image"]))
        raw = m.render(self.scene, CAM, width=256, height=144, tonemap="none")
        self.assertFalse(np.array_equal(raw["image"], self.out["image"]))

    def test_metal_vs_dielectric_ibl(self):
        # chrome sphere centre should be brighter/more env-driven than matte
        def centre(mat):
            s = m.Scene(env=m.Environment.procedural_sky(width=128))
            s.add(m.sphere(0.6, 24, 16), mat, position=(0, 0.6, 0))
            o = m.render(s, CAM, width=96, height=54, bloom=False, ssr=False)
            return o["hdr"].max()  # glint peak
        chrome = centre(m.PBRMaterial("#ffffff", roughness=0.05, metallic=1.0))
        matte = centre(m.PBRMaterial("#ffffff", roughness=0.95, metallic=0.0))
        self.assertGreater(chrome, matte)

    def test_primitive_winding_faces_outward(self):
        for mesh in (m.box((1, 1, 1)), m.plane(4), m.sphere(0.5, 24, 16),
                     m.cylinder(0.5, 1.0)):
            scene = m.Scene()
            scene.add(mesh, m.PBRMaterial("#ffffff"), position=(0, 0.5, 0))
            g = m._rasterize(scene._items,
                             m.Camera(position=(0, 2.5, 3.5), look_at=(0, 0.5, 0)),
                             128, 128)
            n = g["normal"][64, 64]
            self.assertGreater(n[1] + n[2], 0.5, f"inward face: {n}")

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            m.PBRMaterial("#ffffff", roughness=1.5)
        with self.assertRaises(ValueError):
            m.render(self.scene, CAM, width=32, height=18, tonemap="filmic-ish")


if __name__ == "__main__":
    unittest.main(verbosity=2)
