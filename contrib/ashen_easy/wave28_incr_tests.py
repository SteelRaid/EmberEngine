"""Wave28 incremental tests: python3 -m pytest wave28_incr_tests.py
or plain python3 wave28_incr_tests.py (unittest)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from ashen_easy import wave26_4k60 as w26
from ashen_easy.wave28_incr import IncrementalFrame, describe, rust_available


def _frame(w=640, h=352):
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([xx * 255 // w, yy * 255 // h,
                    (xx + yy) * 255 // (w + h)], -1).astype(np.uint8)
    img[80:240, 160:400] = [200, 60, 40]
    return img


def _half(img):
    h, w = img.shape[:2]
    return np.ascontiguousarray(
        img.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
        .astype(np.uint8))


class Wave28IncrTests(unittest.TestCase):
    def test_rust_present_and_describe(self):
        self.assertTrue(rust_available())
        self.assertIn("dirty-tile", describe()["incr_4k"])

    def test_keyframe_yuv_matches_wave26(self):
        img = _frame()
        inc = IncrementalFrame(640, 352)
        yuv = inc.keyframe(img)
        ref = w26.rgb24_to_yuv420p(img, threads=1, as_array=True)
        self.assertEqual(len(yuv), 640 * 352 * 3 // 2)
        self.assertEqual(
            int(np.abs(np.frombuffer(yuv, np.uint8).astype(int)
                       - ref.astype(int)).max()), 0)

    def test_update_dirty_only_and_yuv_exact(self):
        img = _frame()
        inc = IncrementalFrame(640, 352, threshold=6)
        inc.keyframe(img)
        half = _half(img)
        half[60:140, 100:220] = [30, 220, 90]
        yuv, st = inc.update(half)
        self.assertGreater(st["changed_tiles"], 0)
        self.assertLess(st["changed_frac"], 0.5)
        # unchanged corner keeps native pixels exactly
        self.assertTrue((inc.rgb[:64, :128] == img[:64, :128]).all())
        # maintained YUV equals a full reconversion of current RGB
        ref = w26.rgb24_to_yuv420p(inc.rgb, threads=1, as_array=True)
        self.assertEqual(
            int(np.abs(np.frombuffer(yuv, np.uint8).astype(int)
                       - ref.astype(int)).max()), 0)
        # same half frame again: zero dirty tiles
        _yuv, st2 = inc.update(half)
        self.assertEqual(st2["changed_tiles"], 0)

    def test_threads_identical(self):
        img = _frame(1280, 720)
        half = _half(img)
        half[100:260, 200:440] = [10, 40, 230]
        results = []
        for th in (1, 2, 4):
            inc = IncrementalFrame(1280, 720, threads=th)
            inc.keyframe(img)
            yuv, st = inc.update(half)
            results.append((inc.rgb.copy(), yuv, st["changed_tiles"]))
        self.assertTrue((results[0][0] == results[1][0]).all())
        self.assertTrue((results[0][0] == results[2][0]).all())
        self.assertEqual(results[0][1], results[1][1])
        self.assertEqual(results[0][1], results[2][1])
        self.assertEqual(len({r[2] for r in results}), 1)

    def test_python_fallback(self):
        img = _frame()
        inc = IncrementalFrame(640, 352, force_python=True)
        inc.keyframe(img)
        half = _half(img)
        half[60:140, 100:220] = [30, 220, 90]
        _yuv, st = inc.update(half)
        self.assertFalse(st["rust"])
        self.assertGreater(st["changed_tiles"], 0)
        _yuv, st2 = inc.update(half)
        self.assertEqual(st2["changed_tiles"], 0)

    def test_bad_args(self):
        with self.assertRaises(ValueError):
            IncrementalFrame(641, 352)
        inc = IncrementalFrame(640, 352)
        with self.assertRaises(ValueError):
            inc.update(np.zeros((176, 320, 3), np.uint8))  # no keyframe
        inc.keyframe(_frame())
        with self.assertRaises(ValueError):
            inc.update(np.zeros((100, 100, 3), np.uint8))


if __name__ == "__main__":
    unittest.main(verbosity=2)
