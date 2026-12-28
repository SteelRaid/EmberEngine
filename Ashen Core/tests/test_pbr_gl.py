"""Core PBR in the GL renderer: emissive, alpha, transmission, normal, AO."""
import unittest

import numpy as np

from ashen_core import Camera, Material, Renderer, Scene, Sun, Texture, box

CAM = Camera.look_at((0, -6, 1), (0, 0, 1))
RED = Material("#ff0000", roughness=1)


class DataTests(unittest.TestCase):
    def test_pbr_validation(self):
        for kwargs in ({"alpha": 2}, {"alpha_mode": "ghost"}, {"transmission": -0.1},
                       {"ior": 0.5}, {"emissive": "red"}, {"normal_strength": 9},
                       {"ao_strength": 2}, {"emissive_map": "glow.png"}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                Material("#ffffff", **kwargs)
        mat = Material("#ffffff", alpha_mode="BLEND", transmission=0.5)
        self.assertEqual(mat.alpha_mode, "blend")
        self.assertTrue(mat.is_transparent)
        self.assertFalse(Material("#ffffff", alpha_mode="mask").is_transparent)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = Renderer(200, 200, 256, samples=1)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def shot(self, material, ambient=0.6, sun=None, behind=None):
        scene = Scene(ambient=ambient, fog=0)
        if sun is not None:
            scene.sun = sun
        if behind is not None:
            scene.add(box(3, 0.2, 3), behind, position=(0, 0.8, 0),
                      casts_shadow=False)
        scene.add(box(2, 0.2, 2), material, casts_shadow=False)
        return self.renderer.render(scene, CAM, shadows=False)

    def test_emissive_unlit_and_map(self):
        dark = Sun(power=0.0)
        plain = self.shot(Material("#808080"), ambient=0, sun=dark)
        glow = self.shot(Material("#000000", emissive="#ff2200",
                                  emissive_strength=2), ambient=0, sun=dark)
        self.assertEqual(int(plain[100, 100].max()), 0)
        self.assertGreater(int(glow[100, 100, 0]), 200)
        self.assertGreater(int(glow[100, 100, 0]), int(glow[100, 100, 1]) + 100)
        green = Texture(1, 1, bytes([0, 255, 0]))
        mapped = self.shot(Material("#000000", emissive="#ffffff",
                                    emissive_map=green), ambient=0, sun=dark)
        self.assertGreater(int(mapped[100, 100, 1]), int(mapped[100, 100, 0]) + 100)

    def test_alpha_blend_and_mask(self):
        quarter = self.shot(Material("#0000ff", alpha=0.25, alpha_mode="blend"),
                            behind=RED)
        invisible = self.shot(Material("#0000ff", alpha=0.0, alpha_mode="blend"),
                              behind=RED)
        self.assertGreater(int(invisible[100, 100, 0]), 200)   # red shows through
        self.assertLess(int(invisible[100, 100, 2]), 60)
        self.assertGreater(int(quarter[100, 100, 2]), int(invisible[100, 100, 2]) + 30)
        self.assertLess(int(quarter[100, 100, 0]), int(invisible[100, 100, 0]) - 30)
        half = Texture(2, 1, bytes([255, 255, 255, 255, 255, 255, 255, 0]),
                       channels=4, filter="nearest", wrap="clamp")
        masked = self.shot(Material("#ffffff", texture=half, alpha_mode="mask"),
                           behind=RED)
        self.assertGreater(int(masked[100, 70].min()), 180)    # kept half: white
        self.assertGreater(int(masked[100, 130, 0]), 200)      # discarded: red
        self.assertLess(int(masked[100, 130, 1]), 80)

    def test_transmission_sees_behind_and_attenuates(self):
        glass = Material("#ffffff", roughness=0.05, transmission=1.0, ior=1.5)
        over_red = self.shot(glass, behind=RED)
        over_green = self.shot(glass, behind=Material("#00ff00", roughness=1))
        opaque = self.shot(Material("#ffffff", roughness=0.05), behind=RED)
        self.assertGreater(int(over_red[100, 100, 0]), int(over_red[100, 100, 1]) + 100)
        self.assertGreater(int(over_green[100, 100, 1]), int(over_green[100, 100, 0]) + 100)
        self.assertGreater(int(opaque[100, 100].min()), 180)   # opaque occludes
        tinted = self.shot(Material("#ffffff", roughness=0.05, transmission=1.0,
                                    thickness=2.0, attenuation_color="#00ffff"),
                           behind=Material("#ffffff", roughness=1))
        self.assertLess(int(tinted[100, 100, 0]), int(tinted[100, 100, 1]) - 80)

    def test_normal_map_perturbs_lighting(self):
        flat = Texture(1, 1, bytes([128, 128, 255]), color_space="linear")
        tilt = Texture(1, 1, bytes([255, 128, 128]), color_space="linear")
        a = self.shot(Material("#c0c0c0", roughness=0.4, normal_map=flat))
        b = self.shot(Material("#c0c0c0", roughness=0.4, normal_map=tilt,
                               normal_strength=2))
        self.assertGreater(np.abs(a.astype(int) - b.astype(int)).mean(), 3)
        self.assertLess(int(b[100, 100, 0]), int(a[100, 100, 0]) - 30)

    def test_ao_dims_indirect_not_direct(self):
        black = Texture(1, 1, bytes([0]), channels=1, color_space="linear")
        dark = Sun(power=0.0)
        lit = self.shot(Material("#c0c0c0", roughness=1), ambient=0.8, sun=dark)
        occluded = self.shot(Material("#c0c0c0", roughness=1, ao_map=black),
                             ambient=0.8, sun=dark)
        scalar = self.shot(Material("#c0c0c0", roughness=1, occlusion=0.2),
                           ambient=0.8, sun=dark)
        self.assertGreater(int(lit[100, 100, 0]), 100)
        self.assertEqual(int(occluded[100, 100].max()), 0)
        self.assertLess(int(scalar[100, 100, 0]), int(lit[100, 100, 0]) - 40)
        sun_plain = self.shot(Material("#c0c0c0", roughness=1), ambient=0)
        sun_ao = self.shot(Material("#c0c0c0", roughness=1, ao_map=black), ambient=0)
        np.testing.assert_array_equal(sun_plain[100, 100], sun_ao[100, 100])


if __name__ == "__main__":
    unittest.main()
