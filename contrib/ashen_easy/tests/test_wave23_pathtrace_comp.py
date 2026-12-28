"""Wave23: pathtrace + passes/compositor/color remaining rows (12).

Light only: tiny renders (<=48x27, spp<=2, python backend), synthetic
compositor plates. Run: python3 -m unittest discover -s
contrib/ashen_easy/tests -p test_wave23_pathtrace_comp.py -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import color_management as cm  # noqa: E402
import compositor as c  # noqa: E402
import pathtrace as pt  # noqa: E402


def solid(h, w, px):
    return [[list(px) for _ in range(w)] for _ in range(h)]


class TestWave23Pathtrace(unittest.TestCase):
    def test_world_strength_scales_sky(self):
        full = pt.Scene().sky((0, 0, 1), include_sun_disc=False)
        half = pt.Scene(world_strength=0.5).sky((0, 0, 1),
                                                include_sun_disc=False)
        zero = pt.Scene(world_strength=0).sky((0, 0, 1),
                                              include_sun_disc=False)
        for a, b in zip(full, half):
            self.assertAlmostEqual(b, a * 0.5, places=12)
        self.assertEqual(zero, (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            pt.Scene(world_strength=-1)

    def test_tonemap_byte(self):
        self.assertEqual(pt.tonemap_byte(0), 0)
        self.assertEqual(pt.tonemap_byte(-2), 0)
        vals = [pt.tonemap_byte(v) for v in (0.01, 0.18, 0.5, 1.0, 4.0, 64.0)]
        self.assertEqual(vals, sorted(vals))          # monotonic
        self.assertLess(vals[-2], 255)                # HDR rolls off
        self.assertLessEqual(vals[-1], 255)
        with self.assertRaises(ValueError):
            pt.tonemap_byte(float("nan"))

    def _tiny(self):
        return pt.render(pt.default_scene(), pt.Camera(), width=32,
                         height=18, spp=2, seed=3, backend="python")

    def test_linear_exr_output(self):
        img = pt.Image(2, 1, [(2.0, 0.5, 0.25), (0.0, 1.0, 4.0)],
                       spp=2, seed=3)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "lin.exr")
            pt.save_exr(img, path)
            import passes
            chans = passes.read_exr(path)
            hdr = passes.read_exr_header(path)
        self.assertAlmostEqual(float(chans["R"][0][0]), 2.0, places=6)
        self.assertAlmostEqual(float(chans["B"][0][1]), 4.0, places=6)
        self.assertIn("software", str(hdr))
        with self.assertRaises(ValueError):
            pt.save_exr(img, "x.png")

    def test_float_buffer(self):
        img = self._tiny()
        buf = img.float_buffer()
        self.assertEqual(buf.typecode, "f")
        self.assertEqual(len(buf), 32 * 18 * 3)
        self.assertAlmostEqual(buf[0], img.pixel(0, 0)[0], places=6)
        self.assertTrue(all(v == v for v in buf))     # finite, no NaN

    def test_render_metadata(self):
        meta = self._tiny().metadata()
        json.dumps(meta)
        self.assertEqual((meta["width"], meta["height"]), (32, 18))
        self.assertEqual((meta["spp"], meta["seed"], meta["max_depth"]),
                         (2, 3, 4))
        self.assertEqual(meta["backend"], "python")
        self.assertEqual(meta["color_space"], "Linear Rec.709")
        self.assertGreater(meta["rays"], 0)


class TestWave23CompositorColor(unittest.TestCase):
    def test_glare_threshold(self):
        img = solid(15, 15, (0.0, 0.0, 0.0))
        img[7][7] = [0.8, 0.8, 0.8]
        low = c.comp(img, c.glare(strength=1.0, radius=3, threshold=0.2,
                                  soft_knee=0.0, mode="add"))
        high = c.comp(img, c.glare(strength=1.0, radius=3, threshold=0.95,
                                   soft_knee=0.0, mode="add"))
        self.assertGreater(low[7][9][0], 0.01)        # blooms sideways
        self.assertEqual(high[7][9][0], 0.0)          # below threshold

    def test_film_grain(self):
        img = solid(12, 12, (0.5, 0.5, 0.5, 1.0))
        a = c.comp(img, c.film_grain(amount=0.1, seed=7))
        b = c.comp(img, c.film_grain(amount=0.1, seed=7))
        d = c.comp(img, c.film_grain(amount=0.1, seed=8))
        self.assertEqual(a, b)                        # deterministic
        self.assertNotEqual(a, d)                     # seed re-rolls
        self.assertNotEqual(a, img)
        self.assertTrue(all(px[3] == 1.0 for row in a for px in row))
        self.assertEqual(c.comp(img, c.film_grain(amount=0)), img)

    def test_sharpen_filter(self):
        img = solid(9, 9, (0.2, 0.2, 0.2))
        for y in range(9):
            for x in range(5, 9):
                img[y][x] = [0.8, 0.8, 0.8]
        out = c.comp(img, c.sharpen(amount=1.0, radius=1.5))
        self.assertLess(out[4][4][0], 0.2)            # dark side darker
        self.assertGreater(out[4][5][0], 0.8)         # bright side brighter
        flat = solid(6, 6, (0.5, 0.5, 0.5))
        out_flat = c.comp(flat, c.sharpen(amount=2.0))
        self.assertLess(max(abs(a - b) for ra, rb in zip(out_flat, flat)
                            for pa, pb in zip(ra, rb)
                            for a, b in zip(pa, pb)), 1e-9)

    def test_max_blur(self):
        self.assertEqual(c.Defocus(radius=20, max_blur=3).radius, 3.0)
        self.assertEqual(c.Defocus(radius=2, max_blur=3).radius, 2.0)
        img = solid(15, 15, (0.0, 0.0, 0.0))
        img[7][7] = [1.0, 1.0, 1.0]
        capped = c.comp(img, c.defocus(radius=20, max_blur=1.0))
        wide = c.comp(img, c.defocus(radius=20))
        self.assertGreater(capped[7][7][0], wide[7][7][0])
        with self.assertRaises(ValueError):
            c.Defocus(max_blur=-1)

    def test_describe_json_complete(self):
        d = c.describe()
        json.dumps(d)
        for node in ("glare/bloom", "color_balance", "vignette", "defocus",
                     "alpha_over", "film_grain", "sharpen"):
            self.assertIn(node, d["nodes"])
        for fn in ("film_grain", "sharpen"):
            self.assertIn(fn, d["functions"])
        self.assertEqual(set(d["presets"]), set(c.list_presets()))

    def test_node_to_dict(self):
        for node in (c.glare(strength=0.6), c.film_grain(seed=3),
                     c.sharpen(amount=2), c.defocus(radius=9, max_blur=4)):
            spec = node.to_dict()
            json.dumps(spec)
            back = c.parse_node(spec)
            self.assertEqual(back.to_dict(), spec)    # round-trips

    def test_white_balance(self):
        self.assertEqual(cm.white_balance_gains(6500), (1.0, 1.0, 1.0))
        warm = cm.white_balance((0.5, 0.5, 0.5), 3200)
        self.assertLess(warm[0], 0.5)                 # red cut
        self.assertGreater(warm[2], 0.5)              # blue boosted
        cool = cm.white_balance((0.5, 0.5, 0.5), 10000)
        self.assertGreater(cool[0], 0.5)
        self.assertLess(cool[2], 0.5)
        self.assertEqual(cm.white_balance((0.5, 0.5, 0.5, 0.7), 3200)[3],
                         0.7)
        with self.assertRaises(ValueError):
            cm.white_balance((0.5, 0.5, 0.5), 500)


if __name__ == "__main__":
    unittest.main()
