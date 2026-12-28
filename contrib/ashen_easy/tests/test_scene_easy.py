"""Tests for contrib/ashen_easy. Run from the repo root:

    python -m unittest discover -s contrib/ashen_easy/tests -v
    # or: python contrib/ashen_easy/tests/test_scene_easy.py

No GPU/renderer needed: these verify real Scene/Camera objects are built.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import (  # noqa: E402
    EasyError, EasyScene, cheat_sheet, make_camera, make_material,
    make_scene, preset_scene, render_png,
)
from ashen_easy.scene_easy import resolve_color  # noqa: E402


class TestOneCall(unittest.TestCase):
    def test_make_scene_builds_real_scene_and_camera(self):
        scene, camera = make_scene([
            {"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
            {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "material": "gold"},
        ], lighting="sunset", camera="hero")
        # ground + 2 objects, real ashen_core types
        self.assertEqual(len(scene.objects), 3)
        self.assertEqual(type(scene).__name__, "Scene")
        self.assertEqual(type(camera).__name__, "Camera")
        self.assertFalse(scene.objects[0].casts_shadow)  # ground
        self.assertTrue(scene.objects[1].casts_shadow)

    def test_empty_scene_is_ground_only(self):
        scene, _ = make_scene([])
        self.assertEqual(len(scene.objects), 1)

    def test_no_ground(self):
        scene, _ = make_scene([{"shape": "cube"}], ground=None)
        self.assertEqual(len(scene.objects), 1)

    def test_every_shape_builds(self):
        for shape in ("box", "cube", "cylinder", "cone", "sphere", "ball",
                      "torus", "ring", "vase", "column", "prism", "roof"):
            with self.subTest(shape=shape):
                scene, _ = make_scene([{"shape": shape, "height": 2}])
                self.assertGreaterEqual(len(scene.objects), 2)

    def test_column_is_three_parts(self):
        scene, _ = make_scene([{"shape": "column", "height": 3}], ground=None)
        self.assertEqual(len(scene.objects), 3)

    def test_presets_build(self):
        for name in ("studio", "sunset", "colonnade", "product"):
            with self.subTest(preset=name):
                scene, camera = preset_scene(name)
                self.assertGreater(len(scene.objects), 1)
                self.assertIsNotNone(camera.eye)

    def test_lighting_changes_sun(self):
        noon, _ = make_scene([], lighting="noon")
        sunset, _ = make_scene([], lighting="sunset")
        self.assertNotEqual(noon.sun.direction, sunset.sun.direction)
        self.assertLess(sunset.ambient, noon.ambient)


class TestBuilder(unittest.TestCase):
    def test_chain_and_describe(self):
        shot = (EasyScene(lighting="morning")
                .box(size=(2, 2, 1), color="sage")
                .sphere(radius=0.6, at=(0, 0, 1), material="glossy", color="red")
                .camera("hero", distance=10))
        info = shot.describe()
        self.assertEqual(info["objects"], 2)
        self.assertEqual(info["labels"], ["box", "sphere"])
        self.assertEqual(info["lighting"], "morning")
        scene, _ = shot.build()
        self.assertEqual(len(scene.objects), 3)

    def test_stack_places_on_top(self):
        shot = EasyScene().stack([
            {"shape": "box", "size": [2, 2, 1]},
            {"shape": "cylinder", "radius": 0.5, "height": 2},
            {"shape": "sphere", "radius": 0.5},
        ])
        scene, _ = shot.build()
        zs = [round(float(o.position[2]), 6) for o in scene.objects[1:]]
        self.assertEqual(zs, [0.0, 1.0, 3.0])  # each base = previous top

    def test_row_grid_circle_counts(self):
        shot = (EasyScene()
                .row({"shape": "column", "height": 3}, count=4, spacing=2)
                .grid({"shape": "cube", "size": 0.5}, rows=2, cols=3, spacing=1)
                .circle({"shape": "cone", "height": 1}, count=8, radius=4))
        self.assertEqual(len(shot), 4 + 6 + 8)
        scene, _ = shot.build()
        self.assertEqual(len(scene.objects), 1 + 4 * 3 + 6 + 8)  # columns = 3 parts

    def test_row_is_centred(self):
        shot = EasyScene(ground=None).row({"shape": "cube"}, count=3, spacing=2)
        scene, _ = shot.build()
        xs = sorted(float(o.position[0]) for o in scene.objects)
        self.assertEqual(xs, [-2.0, 0.0, 2.0])

    def test_torus_base_sits_at_at(self):
        shot = EasyScene(ground=None).torus(radius=0.7, tube=0.2, at=(0, 0, 1))
        scene, _ = shot.build()
        self.assertAlmostEqual(float(scene.objects[0].position[2]), 1.2)

    def test_add_returns_height(self):
        shot = EasyScene()
        self.assertEqual(shot.add("box", size=(1, 1, 2.5)), 2.5)
        self.assertEqual(shot.add("sphere", radius=0.75), 1.5)

    def test_custom_sun_and_camera_eye(self):
        scene, camera = (EasyScene().cube()
                         .sun(direction=(-1, -0.4, 0.7), power=3)
                         .camera(eye=(4, -7, 3), target=(0, 0, 0.5))).build()
        self.assertEqual(scene.sun.power, 3)
        self.assertEqual(camera.eye, (4.0, -7.0, 3.0))

    def test_mesh_reuse(self):
        shot = EasyScene(ground=None).grid({"shape": "cube"}, rows=2, cols=2)
        scene, _ = shot.build()
        self.assertIs(scene.objects[0].mesh, scene.objects[1].mesh)


class TestMaterialsAndCameras(unittest.TestCase):
    def test_color_names_and_hex(self):
        self.assertEqual(resolve_color("red"), "#c0392b")
        self.assertEqual(resolve_color("BC552C"), "#bc552c")
        self.assertEqual(resolve_color("#123abc"), "#123abc")

    def test_material_presets_and_overrides(self):
        gold = make_material("gold")
        self.assertEqual(gold.color, "#efb049")
        self.assertGreater(gold.metallic, 0.5)
        red_gloss = make_material("glossy", color="red")
        self.assertEqual(red_gloss.color, "#c0392b")
        self.assertLess(red_gloss.roughness, 0.3)

    def test_camera_views_differ_and_top_is_high(self):
        hero = make_camera("hero", distance=9)
        top = make_camera("top", distance=9)
        front = make_camera("front", distance=9)
        self.assertGreater(top.eye[2], hero.eye[2])
        self.assertEqual(front.eye[0], 0.0)
        self.assertLess(front.eye[1], 0.0)

    def test_cheat_sheet_lists_everything(self):
        text = cheat_sheet()
        for word in ("make_scene", "sphere", "sunset", "hero", "gold", "render_png"):
            self.assertIn(word, text)


class TestSelfFixErrors(unittest.TestCase):
    """Every error must name the fix, not just fail."""

    def assertFix(self, fn, *needles):
        with self.assertRaises(EasyError) as ctx:
            fn()
        msg = str(ctx.exception)
        for needle in needles:
            self.assertIn(needle, msg)

    def test_unknown_shape_suggests(self):
        self.assertFix(lambda: make_scene([{"shape": "sphre"}]),
                       "Unknown shape", "sphere", "Valid shapes")

    def test_unknown_color_suggests(self):
        self.assertFix(lambda: make_scene([{"shape": "box", "color": "reed"}]),
                       "Unknown color", "red", "#c0392b")

    def test_unknown_item_key_suggests(self):
        self.assertFix(lambda: make_scene([{"shape": "box", "colour": "red"}]),
                       "Unknown item key", "color")

    def test_unknown_lighting_and_camera_and_preset(self):
        self.assertFix(lambda: make_scene([], lighting="midnight"),
                       "Unknown lighting preset", "sunset")
        self.assertFix(lambda: make_scene([], camera="drone"),
                       "Unknown camera view", "hero")
        self.assertFix(lambda: preset_scene("castle"),
                       "Unknown scene preset", "colonnade")

    def test_bad_size_and_radius(self):
        self.assertFix(lambda: make_scene([{"shape": "box", "size": [1, -1, 2]}]),
                       "positive", "size=[1, 1, 2]")
        self.assertFix(lambda: make_scene([{"shape": "sphere", "radius": 0}]),
                       "radius", "positive")

    def test_bad_position(self):
        self.assertFix(lambda: make_scene([{"shape": "box", "at": [0, 0]}]),
                       "three", "at=(0, 0, 0)")

    def test_torus_tube_too_big(self):
        self.assertFix(lambda: make_scene([{"shape": "torus", "radius": 0.5, "tube": 0.9}]),
                       "tube", "smaller than radius", "Fix:")

    def test_material_out_of_range(self):
        self.assertFix(lambda: make_material("glossy", roughness=2),
                       "roughness", "0..1")

    def test_unknown_scene_option(self):
        self.assertFix(lambda: make_scene([], lightng="sunset"),
                       "Unknown make_scene option", "lighting")

    def test_item_must_be_dict(self):
        self.assertFix(lambda: make_scene(["box"]), "dict", '"shape": "box"')

    def test_render_png_path_and_input(self):
        self.assertFix(lambda: render_png(make_scene([]), "shot.jpg"), ".png")
        self.assertFix(lambda: render_png("nope", "shot.png"), "(scene, camera)")

    def test_render_png_without_renderer_explains(self):
        try:
            import moderngl  # noqa: F401
            self.skipTest("moderngl present; render path is exercised for real elsewhere")
        except ImportError:
            self.assertFix(lambda: render_png(make_scene([]), "shot.png"),
                           "moderngl", "Scene building works without it")


if __name__ == "__main__":
    unittest.main(verbosity=2)
