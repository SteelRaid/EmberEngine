"""UV albedo texture rendering: data, geometry UVs, real GL sampling."""
import unittest

import numpy as np

from ashen_core import (Camera, Material, Mesh, Renderer, Scene, Texture,
                        box, cylinder, ring, triangles)

QUAD = bytes([255, 0, 0, 0, 255, 0,      # top row: red, green
              0, 0, 255, 255, 255, 255])  # bottom row: blue, white


def quad_scene(texture, color="#ffffff"):
    scene = Scene(ambient=0.6, fog=0)
    scene.add(box(2, 0.2, 2), Material(color, roughness=1, texture=texture),
              casts_shadow=False)
    return scene, Camera.look_at((0, -6, 1), (0, 0, 1))


class DataTests(unittest.TestCase):
    def test_texture_validation(self):
        with self.assertRaises(ValueError):
            Texture(2, 2, b"\x00" * 5)
        with self.assertRaises(ValueError):
            Texture(1, 1, b"\x00\x00\x00", wrap="tile")
        with self.assertRaises(ValueError):
            Texture(1, 1, b"\x00\x00\x00", uv_scale=(0, 1))
        with self.assertRaises(ValueError):
            Material("#ffffff", texture="checker.png")
        tex = Texture(2, 2, QUAD, wrap_u="clamp", uv_scale=2)
        self.assertEqual(tex.wrap_modes, ("clamp", "repeat"))
        self.assertEqual(tex.uv_scale, (2.0, 2.0))

    def test_mesh_uv_validation_and_primitive_uvs(self):
        with self.assertRaises(ValueError):
            Mesh(np.zeros((3, 3)), np.tile([0, 0, 1], (3, 1)),
                 uvs=np.zeros((3, 3)))
        for mesh in (box(2, 3, 4), cylinder(), ring(1, 0.3)):
            self.assertEqual(mesh.uvs.shape, (len(mesh.positions), 2))
            self.assertGreaterEqual(float(mesh.uvs.min()), 0.0)
            self.assertLessEqual(float(mesh.uvs.max()), 1.0)
        tri = triangles([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
                        uvs=[(0, 0), (1, 0), (0, 1)])
        np.testing.assert_allclose(tri.uvs, [(0, 0), (1, 0), (0, 1)])

    def test_uv_transform_matches_easy_convention(self):
        tex = Texture(1, 1, b"\xff\xff\xff", uv_scale=(2, 1),
                      uv_offset=(0.25, 0), uv_rotation=90)
        out = tex.transform_uvs(np.array([[1.0, 0.5]]))
        # centre-relative (0.5,0) scaled (1,0) rotated 90 -> (0,1);
        # + centre + offset -> (0.75, 1.5)
        np.testing.assert_allclose(out, [(0.75, 1.5)], atol=1e-6)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = Renderer(200, 200, 256, samples=1)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def render(self, texture, color="#ffffff"):
        scene, camera = quad_scene(texture, color)
        return self.renderer.render(scene, camera, shadows=False)

    def test_quadrant_orientation_top_row_on_top(self):
        img = self.render(Texture(2, 2, QUAD, filter="nearest", wrap="clamp"))
        self.assertGreater(int(img[60, 60, 0]), int(img[60, 60, 2]) + 80)   # red TL
        self.assertGreater(int(img[60, 140, 1]), int(img[60, 140, 0]) + 80)  # green TR
        self.assertGreater(int(img[140, 60, 2]), int(img[140, 60, 0]) + 80)  # blue BL
        self.assertGreater(int(img[140, 140].min()), 180)                    # white BR

    def test_repeat_vs_clamp_and_tint_and_srgb(self):
        base = self.render(Texture(2, 2, QUAD, filter="nearest", wrap="clamp"))
        tiled = self.render(Texture(2, 2, QUAD, filter="nearest",
                                    wrap="repeat", uv_scale=(3, 3)))
        self.assertGreater(np.abs(base.astype(int) - tiled.astype(int)).mean(), 5)
        tinted = self.render(Texture(2, 2, QUAD, filter="nearest",
                                     wrap="clamp"), color="#ff0000")
        self.assertLess(int(tinted[60, 140, 1]), int(base[60, 140, 1]) - 80)
        grey = bytes([128, 128, 128])
        srgb = self.render(Texture(1, 1, grey))
        linear = self.render(Texture(1, 1, grey, color_space="linear"))
        # 128 sRGB decodes darker than raw 128/255 linear
        self.assertLess(int(srgb[100, 100, 0]), int(linear[100, 100, 0]) - 20)

    def test_multiple_textures_and_untextured_in_one_scene(self):
        scene = Scene(ambient=0.6, fog=0)
        red = Texture(1, 1, bytes([255, 0, 0]))
        green = Texture(1, 1, bytes([0, 255, 0, 128]), channels=4)
        grey = Texture(1, 1, bytes([200]), channels=1)
        scene.add(box(1, 0.2, 1), Material("#ffffff", texture=red),
                  position=(-1.2, 0, 0), casts_shadow=False)
        scene.add(box(1, 0.2, 1), Material("#ffffff", texture=green),
                  position=(0, 0, 0), casts_shadow=False)
        scene.add(box(1, 0.2, 1), Material("#ffffff", texture=grey),
                  position=(1.2, 0, 0), casts_shadow=False)
        scene.add(box(3.6, 0.2, 0.4), Material("#2244cc"),
                  position=(0, 0, 1.2), casts_shadow=False)
        img = self.renderer.render(scene, Camera.look_at((0, -6, 0.8), (0, 0, 0.8)),
                                   shadows=False)
        self.assertGreater(int(img[120, 45, 0]), int(img[120, 45, 1]) + 60)
        self.assertGreater(int(img[120, 100, 1]), int(img[120, 100, 0]) + 60)
        self.assertGreater(int(img[120, 155].min()), 120)


if __name__ == "__main__":
    unittest.main()
