"""Wave27 final gaps: beauty grade/scene, Rust dirty-tile upscale
composite, library status honesty. No GL / no external libs required
(library presence is reported, never faked)."""
import unittest

import numpy as np

try:
    from contrib.ashen_easy import wave27_final_gaps as w27
except ImportError:
    try:  # canonical runner: PYTHONPATH=contrib, package ashen_easy
        from ashen_easy import wave27_final_gaps as w27
    except ImportError:
        import wave27_final_gaps as w27  # type: ignore


class TestBeauty(unittest.TestCase):
    def test_grade_muted_and_shape(self):
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
        out = w27.grade_beauty(img)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)
        sat = lambda a: (a.max(axis=2) - a.min(axis=2)).mean()
        self.assertLess(sat(out.astype(float)), sat(img.astype(float)))

    def test_beauty_camera_keeps_water_mountains(self):
        cam = w27.BEAUTY_CAMERA
        self.assertLess(cam["eye"][1], -20)      # far enough for water fg
        self.assertGreaterEqual(cam["fov"], 38)


class TestIncrComposite(unittest.TestCase):
    def test_unchanged_tiles_keep_prev(self):
        prev = np.full((64, 96, 3), 100, np.uint8)
        half = np.full((32, 48, 3), 102, np.uint8)   # diff 2 <= thr 6
        out, st = w27.upscale_tile_composite(prev, half, threshold=6)
        self.assertEqual(st["changed_tiles"], 0)
        self.assertTrue(np.array_equal(out, prev))

    def test_changed_tiles_take_upscale(self):
        prev = np.full((64, 96, 3), 100, np.uint8)
        half = np.full((32, 48, 3), 100, np.uint8)
        half[2:14, 2:14] = 220  # inside one 32x32 tile
        out, st = w27.upscale_tile_composite(prev, half, threshold=6)
        self.assertEqual(st["changed_tiles"], 1)
        self.assertEqual(st["tiles_total"], 6)
        self.assertGreater(int(out[:32, :32].mean()), 150)
        self.assertTrue(np.array_equal(out[32:], prev[32:]))

    def test_bad_shapes_raise(self):
        with self.assertRaises(ValueError):
            w27.upscale_tile_composite(np.zeros((64, 96, 3), np.uint8),
                                       np.zeros((16, 48, 3), np.uint8))
        with self.assertRaises(ValueError):
            w27.upscale_tile_composite(np.zeros((61, 96, 3), np.uint8),
                                       np.zeros((30, 48, 3), np.uint8))

    def test_threads_agree(self):
        rng = np.random.default_rng(3)
        prev = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        half = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        a, sa = w27.upscale_tile_composite(prev, half, threads=1)
        b, sb = w27.upscale_tile_composite(prev, half, threads=4)
        self.assertEqual(sa["changed_tiles"], sb["changed_tiles"])
        self.assertTrue(np.array_equal(a, b))


class TestLibraryStatus(unittest.TestCase):
    def test_status_shape_honest(self):
        st = w27.library_status()
        for key in ("alembic_cpp", "assimp", "pxr_usd_core"):
            self.assertIn(key, st)
        self.assertIsInstance(st["alembic_cpp"]["installed"], bool)
        self.assertIsInstance(st["pxr_usd_core"]["pxr"], bool)

    def test_describe_no_realtime_claim(self):
        d = w27.describe()
        self.assertIn("dirty-tile", d["incr_4k"])
        self.assertNotIn("realtime 60", str(d).lower())


if __name__ == "__main__":
    unittest.main()
