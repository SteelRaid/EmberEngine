"""Wave17 speed tests: frame memo, lit fast-path, column bounds.

Run (needs moderngl + a GL context):
    LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 xvfb-run -a \
        python3 contrib/ashen_easy/wave17_speed_tests.py
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Ashen Core/src"))

import ashen_core
from ashen_core import renderer as renderer_module
from ashen_core.examples import SCENES


def render_with(env, scene_camera, width=320, height=180):
    with mock.patch.dict(os.environ, env):
        with ashen_core.Renderer(width, height) as renderer:
            return renderer.render(*scene_camera)


class ColBoundsTests(unittest.TestCase):
    def test_exact_vs_axis0(self):
        rng = np.random.default_rng(17)
        for shape, dtype in (((18444, 3), np.float32),
                             ((34560, 2), np.float64),
                             ((8, 3), np.float64), ((1, 3), np.float32)):
            array = rng.random(shape).astype(dtype)
            low, high = renderer_module._col_bounds(array)
            np.testing.assert_array_equal(low, array.min(axis=0))
            np.testing.assert_array_equal(high, array.max(axis=0))


class LitFastpathTests(unittest.TestCase):
    def test_pixel_identical_mobile_courtyard(self):
        for name in ("mobile", "courtyard"):
            frame = SCENES[name](2.5)
            off = render_with(
                {"ASHEN_FRAME_CACHE": "0", "ASHEN_LIT_FASTPATH": "0"},
                frame)
            on = render_with(
                {"ASHEN_FRAME_CACHE": "0", "ASHEN_LIT_FASTPATH": "1"},
                frame)
            np.testing.assert_array_equal(off, on, err_msg=name)


class FrameCacheTests(unittest.TestCase):
    def test_hit_miss_and_copy_isolation(self):
        scene, camera = SCENES["courtyard"](2.5)
        env = {"ASHEN_FRAME_CACHE": "1", "ASHEN_LIT_FASTPATH": "1"}
        with mock.patch.dict(os.environ, env):
            with ashen_core.Renderer(320, 180) as renderer:
                first = renderer.render(scene, camera)
                # Rebuilt identical scene (courtyard ignores time):
                # content key must hit.
                scene2, camera2 = SCENES["courtyard"](9.0)
                second = renderer.render(scene2, camera2)
                np.testing.assert_array_equal(first, second)
                self.assertEqual(renderer.stats["frame_hits"], 1)
                # Mutating a returned frame must not poison the memo.
                second[:] = 0
                third = renderer.render(scene2, camera2)
                np.testing.assert_array_equal(first, third)
                self.assertEqual(renderer.stats["frame_hits"], 2)
                # Camera move misses.
                moved = ashen_core.Camera.look_at(
                    (7, -11, 5), (0, 1, 0.95), 43)
                renderer.render(scene2, moved)
                self.assertEqual(renderer.stats["frame_hits"], 2)
                # Sun change misses.
                scene2.sun = ashen_core.Sun((-.8, -.5, .75), 3.0)
                renderer.render(scene2, camera2)
                self.assertEqual(renderer.stats["frame_hits"], 2)
                # Shadows flag misses.
                renderer.render(scene2, camera2, shadows=False)
                self.assertEqual(renderer.stats["frame_hits"], 2)

    def test_mobile_sequence_never_hits(self):
        env = {"ASHEN_FRAME_CACHE": "1", "ASHEN_LIT_FASTPATH": "1"}
        with mock.patch.dict(os.environ, env):
            with ashen_core.Renderer(320, 180) as renderer:
                for i in range(4):
                    renderer.render(*SCENES["mobile"](2.5 + i / 24))
                self.assertEqual(renderer.stats["frame_hits"], 0)

    def test_disabled_never_hits(self):
        env = {"ASHEN_FRAME_CACHE": "0", "ASHEN_LIT_FASTPATH": "1"}
        with mock.patch.dict(os.environ, env):
            with ashen_core.Renderer(320, 180) as renderer:
                frame = SCENES["courtyard"](2.5)
                renderer.render(*frame)
                renderer.render(*frame)
                self.assertEqual(renderer.stats["frame_hits"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
