"""Core GL perf path: persistent buffers/VAOs, shadow reuse, plain
program, backface culling with double_sided opt-out, content caches.
"""
import os
import unittest

import numpy as np

from ashen_core import Camera, Material, Renderer, Scene, box, triangles

CAM = Camera.look_at((0, -6, 2), (0, 0, 0.5))


def box_scene(material=None):
    scene = Scene(fog=0)
    scene.add(box(2, 2, 1), material or Material("#b0603c", grain=0.4))
    scene.add(box(6, 6, 0.2), Material("#768d89"), position=(0, 0, -0.6))
    return scene


class PerfCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = Renderer(160, 120, 256, samples=1)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def test_repeat_frame_hits_all_caches(self):
        renderer = Renderer(160, 120, 256, samples=1)
        try:
            scene = box_scene()
            first = renderer.render(scene, CAM)
            for _ in range(3):
                again = renderer.render(scene, CAM)
            np.testing.assert_array_equal(first, again)
            stats = renderer.stats
            self.assertEqual(stats["gpu_uploads"], 1)
            # Wave17 whole-frame memo sits above the gpu/shadow
            # caches: identical repeats never reach them.
            self.assertEqual(stats["frame_hits"], 3)
            self.assertEqual(stats["gpu_hits"], 0)
            self.assertEqual(stats["shadow_draws"], 1)
            self.assertEqual(stats["shadow_hits"], 0)
            self.assertEqual(stats["shadow_min_builds"], 0)
            self.assertGreater(stats["plain_draws"], 0)
        finally:
            renderer.close()

    def test_rebuilt_identical_scene_hits_content_cache(self):
        renderer = Renderer(160, 120, 256, samples=1)
        try:
            first = renderer.render(box_scene(), CAM)
            # New Mesh/Material/Scene objects, identical content: the
            # render_sequence workflow must not re-upload or redraw
            # the shadow map.
            second = renderer.render(box_scene(), CAM)
            np.testing.assert_array_equal(first, second)
            # Wave17: identical content hits the frame memo first.
            self.assertEqual(renderer.stats["frame_hits"], 1)
            self.assertEqual(renderer.stats["gpu_uploads"], 1)
            self.assertEqual(renderer.stats["shadow_draws"], 1)
        finally:
            renderer.close()

    def test_moved_object_reuploads_into_same_allocation(self):
        renderer = Renderer(160, 120, 256, samples=1)
        try:
            scene = box_scene()
            first = renderer.render(scene, CAM)
            scene.objects[0].position = scene.objects[0].position + [0.7, 0, 0]
            moved = renderer.render(scene, CAM)
            self.assertFalse(np.array_equal(first, moved))
            stats = renderer.stats
            self.assertEqual(stats["gpu_uploads"], 2)
            self.assertEqual(stats["gpu_reallocs"], 1)  # allocation reused
            self.assertEqual(stats["shadow_draws"], 2)
        finally:
            renderer.close()

    def test_double_sided_open_triangle(self):
        # Single triangle facing away from the camera: culled for a
        # normal opaque material, visible when double_sided.
        mesh = triangles([(-1, 0, 0), (0, 0, 1.5), (1, 0, 0)], [(0, 1, 2)])
        for double_sided, visible in ((False, False), (True, True)):
            scene = Scene(fog=0, ambient=0.8)
            scene.add(mesh, Material("#ff0000", double_sided=double_sided),
                      casts_shadow=False)
            image = self.renderer.render(scene, CAM, shadows=False)
            red = int((image[:, :, 0].astype(int) > image[:, :, 1].astype(int) + 50).sum())
            if visible:
                self.assertGreater(red, 100)
            else:
                self.assertEqual(red, 0)

    def test_double_sided_validation(self):
        with self.assertRaises(ValueError):
            Material("#ffffff", double_sided="yes")


class Wave15ShadowTests(unittest.TestCase):
    def _animated(self, region):
        os.environ["ASHEN_SHADOW_REGION"] = "1" if region else "0"
        try:
            with Renderer(320, 240, 512, samples=4) as renderer:
                image = None
                for i in range(5):
                    scene = Scene(fog=0)
                    scene.add(box(1, 1, 1), Material("#b0603c", grain=0.4),
                              position=(i * 0.15, 0, 0.5))
                    scene.add(box(8, 8, 0.2), Material("#768d89"),
                              position=(0, 0, -0.6))
                    image = renderer.render(scene, CAM)
                return image, renderer.stats
        finally:
            os.environ.pop("ASHEN_SHADOW_REGION", None)

    def test_region_redraw_matches_full_redraw(self):
        region_image, region_stats = self._animated(True)
        full_image, _ = self._animated(False)
        self.assertGreater(region_stats["shadow_region_draws"], 0)
        diff = np.abs(region_image.astype(int) - full_image.astype(int))
        self.assertLessEqual(int(diff.max()), 1)

    def test_parity_and_earlyout_opt_ins_render_same(self):
        with Renderer(320, 240, 512, samples=4) as renderer:
            expected = renderer.render(box_scene(), CAM)
        for env in ("ASHEN_SHADOW_PARITY", "ASHEN_SHADOW_EARLYOUT"):
            os.environ[env] = "1"
            # Wave17 frame memo would skip the shadow passes this
            # test exercises; disable it here.
            os.environ["ASHEN_FRAME_CACHE"] = "0"
            try:
                with Renderer(320, 240, 512, samples=4) as renderer:
                    image = None
                    for _ in range(3):
                        image = renderer.render(box_scene(), CAM)
                    if env == "ASHEN_SHADOW_EARLYOUT":
                        self.assertGreaterEqual(
                            renderer.stats["shadow_min_builds"], 1)
            finally:
                os.environ.pop(env, None)
                os.environ.pop("ASHEN_FRAME_CACHE", None)
            diff = np.abs(image.astype(int) - expected.astype(int))
            self.assertLessEqual(int(diff.max()), 3, env)


class Wave16UniformCacheTests(unittest.TestCase):
    def test_changed_uniforms_take_effect_and_repeat_is_identical(self):
        # Wave16 caches last-written uniform values; a changed
        # ambient/sun between frames must still reach the shader,
        # and an unchanged repeat must stay pixel-identical.
        with Renderer(320, 240, 512, samples=4) as renderer:
            first = renderer.render(box_scene(), CAM)
            repeat = renderer.render(box_scene(), CAM)
            changed_scene = box_scene()
            changed_scene.ambient = 0.05
            changed = renderer.render(changed_scene, CAM)
            restored = renderer.render(box_scene(), CAM)
        self.assertTrue(np.array_equal(first, repeat))
        self.assertFalse(np.array_equal(first, changed))
        self.assertTrue(np.array_equal(first, restored))

    def test_resolve_samples_2_and_4_render(self):
        for samples in (2, 4):
            with Renderer(320, 240, 512, samples=samples) as renderer:
                image = renderer.render(box_scene(), CAM)
            self.assertEqual(image.shape, (240, 320, 3))


if __name__ == "__main__":
    unittest.main()
