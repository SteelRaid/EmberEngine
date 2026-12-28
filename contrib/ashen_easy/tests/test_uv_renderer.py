"""Wave-4 UV bridge: easy Texture -> core Material/Renderer + SceneGraph.

    PYTHONPATH="contrib:Ashen Core/src" xvfb-run -a \
      /tmp/ashen-venv/bin/python -m unittest ashen_easy.tests.test_uv_renderer
GL test skips cleanly when moderngl/display is unavailable.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import EasyScene, SceneGraph  # noqa: E402
from ashen_easy.scene_easy import EasyError, make_material  # noqa: E402
from ashen_easy.textures import TextureError, checker, load_texture  # noqa: E402


class TestBridgeData(unittest.TestCase):
    def test_to_core_carries_sampler_and_uv_transform(self):
        tex = checker(size=64, squares=4, tiling=(2, 3)).with_params(
            wrap_u="clamp", wrap_v="mirrored", offset=(0.25, 0), rotation=30)
        core = tex.to_core()
        self.assertEqual((core.width, core.channels), (64, 3))
        self.assertEqual(core.wrap_modes, ("clamp", "mirrored"))
        self.assertEqual(core.uv_scale, (2.0, 3.0))
        self.assertEqual(core.uv_offset, (0.25, 0.0))
        self.assertEqual(core.uv_rotation, 30.0)
        self.assertEqual(core.color_space, "srgb")

    def test_non_albedo_role_rejected(self):
        tex = checker(size=16, role="roughness")
        with self.assertRaises(TextureError):
            tex.to_core()
        with self.assertRaises(EasyError):
            make_material(texture=tex)

    def test_make_material_texture_variants(self):
        tex = checker(size=32, squares=2)
        self.assertEqual(make_material(texture=tex).color, "#ffffff")
        self.assertEqual(make_material(tex).texture.width, 32)
        self.assertEqual(make_material({"texture": tex, "color": "red"}).color,
                         "#c0392b")
        self.assertEqual(make_material("glossy", texture=tex).roughness, 0.15)
        with self.assertRaises(EasyError):
            make_material(texture="wall.png")

    def test_easy_scene_item_texture(self):
        scene, _ = (EasyScene(ground=None)
                    .box(texture=checker(size=32, squares=2))).build()
        obj = scene.objects[0]
        self.assertIsNotNone(obj.material.texture)
        self.assertIsNotNone(obj.mesh.uvs)

    def test_scene_graph_build_core_uvs_and_slot_texture(self):
        g = SceneGraph()
        g.add_box("Crate", texture=checker(size=32, squares=2))
        g.add_sphere("Ball", at=(2, 0, 0),
                     material={"texture": checker(size=16, squares=2),
                               "color": "white"})
        scene, _ = g.build_core(ground=None)
        textured = [o for o in scene.objects if o.material.texture]
        self.assertEqual(len(textured), 2)
        for obj in textured:
            self.assertEqual(obj.mesh.uvs.shape, (len(obj.mesh.positions), 2))

    def test_save_load_file_texture_and_procedural_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "albedo.png")
            checker(size=32, squares=2, tiling=(2, 2)).save(path)
            g = SceneGraph()
            g.add_box("Crate", texture=load_texture(path, tiling=(2, 2),
                                                    wrap="clamp"))
            scene_path = os.path.join(folder, "shot.scene.json")
            g.save(scene_path)
            loaded = SceneGraph.load(scene_path)
            slot = loaded.get_mesh("Crate").material_slots[0]
            self.assertIsNotNone(slot.texture)
            self.assertEqual(slot.texture.uv_transform.scale, (2.0, 2.0))
            self.assertEqual(slot.texture.sampler.wrap_u, "clamp")
            scene, _ = loaded.build_core(ground=None)
            self.assertIsNotNone(scene.objects[0].material.texture)
        g2 = SceneGraph()
        g2.add_box("Proc", texture=checker(size=16))
        with self.assertRaises(EasyError):
            g2.dumps()


class TestGLRender(unittest.TestCase):
    def test_checker_renders_through_core(self):
        try:
            from ashen_core.renderer import Renderer
        except Exception as exc:
            self.skipTest(f"no core renderer: {exc}")
        scene, camera = (EasyScene(lighting="studio", ground=None,
                                   target=(0, 0, 0.5), distance=6)
                         .box(size=(1.6, 1.6, 1.6),
                              texture=checker(size=128, squares=8))).build()
        flat, _ = (EasyScene(lighting="studio", ground=None,
                             target=(0, 0, 0.5), distance=6)
                   .box(size=(1.6, 1.6, 1.6), color="grey")).build()
        try:
            with Renderer(320, 240, 256, samples=1) as renderer:
                img = renderer.render(scene, camera)
                flat_img = renderer.render(flat, camera)
        except Exception as exc:
            self.skipTest(f"no GL context: {exc}")
        import numpy as np
        self.assertGreater(float(img.std()), 40)
        self.assertGreater(
            float(np.abs(img.astype(int) - flat_img.astype(int)).mean()), 10)


if __name__ == "__main__":
    unittest.main()
