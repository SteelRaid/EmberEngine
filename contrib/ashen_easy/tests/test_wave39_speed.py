"""Wave39 SPEED tests: courtyard sequence path.

Courtyard's builder ignores time, so a render_sequence of it is
identical content in fresh Scene/Mesh/Material objects every frame.
With the whole-frame memo OFF (ASHEN_FRAME_CACHE=0, the benchmark
configuration -- no memo counted as render speed), every sequence
frame after the first must still hit the geometry/GPU/shadow
content caches: one upload, one shadow draw, frame_hits == 0, and
pixels identical to the same-frame render. This guards the path
wave39 investigated for the sub-3x courtyard median (bimodal
llvmpipe frame times, not a cache miss).

    PYTHONPATH=~/workspace/.w26gaps/pylibs xvfb-run -a \
        python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_wave39_speed.py
Skips when moderngl / a GL context is unavailable.
"""
import os
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "Ashen Core" / "src"))


class TestCourtyardSequence(unittest.TestCase):
    def test_sequence_hits_caches_frame_memo_off(self):
        try:
            import moderngl  # noqa: F401
            from ashen_core import Renderer
            from ashen_core.examples import SCENES
        except Exception as exc:  # no GL stack on this box
            self.skipTest(f"moderngl unavailable: {exc}")
        sequence = [SCENES["courtyard"](2.5 + i / 24) for i in range(5)]
        with mock.patch.dict(os.environ, {"ASHEN_FRAME_CACHE": "0"}):
            try:
                renderer = Renderer(320, 180, samples=1)
            except Exception as exc:
                self.skipTest(f"no GL context: {exc}")
            try:
                images = [renderer.render(scene, camera)
                          for scene, camera in sequence]
                stats = renderer.stats
            finally:
                renderer.close()
        for image in images[1:]:
            np.testing.assert_array_equal(images[0], image)
        self.assertEqual(stats["frames"], 5)
        self.assertEqual(stats["frame_hits"], 0)  # memo OFF, named
        self.assertEqual(stats["gpu_uploads"], 1)
        self.assertEqual(stats["gpu_hits"], 4)
        self.assertEqual(stats["shadow_draws"], 1)
        self.assertEqual(stats["shadow_hits"], 4)
        self.assertEqual(stats["shadow_min_builds"], 0)


    def test_render_sequence_memo_hits_static_courtyard(self):
        # Wave39 fix: render_sequence keeps the previous frame
        # referenced, so the whole-frame memo (weakref-only since
        # wave27) can hit on a static sequence. Frame cache ON is
        # the shipped default; OFF must still re-render every frame.
        import tempfile
        try:
            import moderngl  # noqa: F401
            from ashen_core import Renderer, render_sequence
            from ashen_core.examples import SCENES
        except Exception as exc:
            self.skipTest(f"moderngl unavailable: {exc}")
        for cache, expected_hits in (("1", 4), ("0", 0)):
            with mock.patch.dict(os.environ,
                                 {"ASHEN_FRAME_CACHE": cache}):
                try:
                    renderer = Renderer(320, 180, samples=1)
                except Exception as exc:
                    self.skipTest(f"no GL context: {exc}")
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        paths = render_sequence(
                            renderer, SCENES["courtyard"], tmp, 5)
                        payloads = [pathlib.Path(p).read_bytes()
                                    for p in paths]
                    stats = renderer.stats
                finally:
                    renderer.close()
            self.assertEqual(len(set(payloads)), 1)  # identical PNGs
            self.assertEqual(stats["frames"], 5)
            self.assertEqual(stats["frame_hits"], expected_hits)


if __name__ == "__main__":
    unittest.main()
