"""Tests for contrib/ashen_easy/compositor.py (stdlib unittest).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_compositor.py -v
"""

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
import compositor as c  # noqa: E402

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


def solid(h, w, px):
    return [[list(px) for _ in range(w)] for _ in range(h)]


def centre_bright(h=15, w=15):
    img = solid(h, w, (0.0, 0.0, 0.0))
    img[h // 2][w // 2] = [1.0, 1.0, 1.0]
    return img


class TestPlumbing(unittest.TestCase):
    def test_identity_and_no_mutation(self):
        img = solid(4, 5, (0.2, 0.4, 0.6, 0.8))
        before = copy.deepcopy(img)
        self.assertEqual(c.comp(img, "clean"), img)
        c.comp(img, [c.glare(), c.vignette(), c.color_balance(gain=2)])
        self.assertEqual(img, before)

    def test_list_in_list_out_shape_kept(self):
        out = c.comp(solid(3, 7, (0.5, 0.5, 0.5)), "cinematic")
        self.assertIsInstance(out, list)
        self.assertEqual((len(out), len(out[0]), len(out[0][0])), (3, 7, 3))

    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_numpy_in_numpy_out_and_uint8_roundtrip(self):
        img = np.full((6, 6, 3), 128, dtype=np.uint8)
        out = c.comp(img, "clean")
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue((out == 128).all())
        f = c.comp(img.astype("float32") / 255.0, c.vignette(strength=0.5))
        self.assertIsInstance(f, np.ndarray)
        self.assertLess(float(f[0, 0, 0]), float(f[3, 3, 0]))  # corner darker

    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_list_and_numpy_paths_agree(self):
        img = centre_bright()
        nodes = [c.glare(strength=0.7, radius=3, threshold=0.3),
                 c.color_balance(temperature=0.4, saturation=1.2),
                 c.vignette(strength=0.5), c.defocus(radius=2, amount=0.5)]
        from_list = c.comp(img, nodes)
        from_np = c.comp(np.array(img), nodes).tolist()
        for row_a, row_b in zip(from_list, from_np):
            for px_a, px_b in zip(row_a, row_b):
                for a, b in zip(px_a, px_b):
                    self.assertAlmostEqual(a, b, places=9)

    def test_pure_python_fallback_agrees(self):
        """Force the no-numpy backend: same math on plain lists."""
        img = centre_bright(11, 11)
        img[2][2] = [0.8, 0.2, 0.1]
        nodes = lambda: [  # noqa: E731 - fresh nodes per run
            c.glare(strength=0.7, radius=3, threshold=0.3),
            c.color_balance(temperature=0.4, saturation=1.2, gamma=1.3),
            c.vignette(strength=0.5), c.defocus(radius=2, amount=0.5)]
        expected = c.comp(img, nodes())
        with mock.patch.object(c, "np", None):
            got = c.comp(img, nodes())
            over = c.alpha_over(solid(3, 3, (1, 0, 0, 0.5)),
                                solid(5, 5, (0, 0, 1)), offset=(1, 1))
        for row_a, row_b in zip(expected, got):
            for px_a, px_b in zip(row_a, row_b):
                for a, b in zip(px_a, px_b):
                    self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(over[2][2][0], 0.5)
        self.assertAlmostEqual(over[2][2][2], 0.5)
        self.assertEqual(over[0][0], [0.0, 0.0, 1.0, 1.0])

    def test_invalid_images_rejected(self):
        for bad in ([], [[(1, 2)]], [[(1, 0, 0)], [(1, 0, 0), (0, 1, 0)]],
                    [[(float("nan"), 0, 0)]], "not an image", [[(1, 0, 0, 1, 2)]]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                c.comp(bad, "clean")
        if np is not None:
            with self.assertRaises(ValueError):
                c.comp(np.zeros((4, 4)), "clean")

    def test_clamp(self):
        img = solid(2, 2, (0.9, 0.9, 0.9))
        self.assertGreater(c.comp(img, c.color_balance(gain=2))[0][0][0], 1.0)
        self.assertEqual(c.comp(img, c.color_balance(gain=2), clamp=True)[0][0],
                         [1.0, 1.0, 1.0])
        self.assertEqual(c.comp(img, c.color_balance(gain=2, clamp=True))[0][0][0], 1.0)


class TestGlare(unittest.TestCase):
    def test_bright_pixel_blooms_into_neighbours(self):
        out = c.comp(centre_bright(), c.glare(strength=0.8, radius=3, threshold=0.5))
        self.assertGreater(out[7][8][0], 0.01)          # neighbour lit
        self.assertGreater(out[7][7][0], 0.9)           # source stays bright
        self.assertLess(out[0][0][0], out[7][8][0])     # falls off with distance

    def test_dark_image_does_not_glow(self):
        img = solid(9, 9, (0.2, 0.2, 0.2))
        out = c.comp(img, c.glare(strength=1.0, radius=4, threshold=0.6, soft_knee=0.1))
        for row in out:
            for px in row:
                for v in px:
                    self.assertAlmostEqual(v, 0.2, places=9)

    def test_strength_zero_is_identity_and_add_mode_exceeds_screen(self):
        img = centre_bright()
        self.assertEqual(c.comp(img, c.glare(strength=0)), img)
        screen = c.comp(img, c.glare(strength=1, radius=3, threshold=0.5))
        add = c.comp(img, c.glare(strength=1, radius=3, threshold=0.5, mode="add"))
        self.assertLessEqual(screen[7][7][0], 1.0)
        self.assertGreater(add[7][7][0], screen[7][7][0])

    def test_tint_and_alpha_preserved(self):
        img = solid(9, 9, (1.0, 1.0, 1.0, 0.25))
        out = c.comp(img, c.bloom(strength=0.5, radius=2, threshold=0.5,
                                  tint=(1, 0, 0), mode="add"))
        self.assertGreater(out[4][4][0], out[4][4][1])
        self.assertEqual(out[4][4][3], 0.25)

    def test_bad_params(self):
        for kw in ({"strength": -1}, {"radius": 999}, {"mode": "multiply"}):
            with self.assertRaises(ValueError):
                c.glare(**kw)


class TestColorBalance(unittest.TestCase):
    def test_lift_gamma_gain(self):
        img = solid(2, 2, (0.25, 0.25, 0.25))
        self.assertAlmostEqual(
            c.comp(img, c.color_balance(lift=0.1))[0][0][0], 0.35)
        self.assertAlmostEqual(
            c.comp(img, c.color_balance(gain=(2, 1, 0.5)))[0][0][2], 0.125)
        # gamma > 1 brightens midtones, endpoints stay put
        mid = c.comp(img, c.color_balance(gamma=2.0))[0][0][0]
        self.assertAlmostEqual(mid, 0.5)
        ends = c.comp([[(0.0, 1.0, 0.5)]], c.color_balance(gamma=2.0))[0][0]
        self.assertEqual(ends[:2], [0.0, 1.0])

    def test_temperature_tint_saturation_contrast(self):
        img = solid(2, 2, (0.5, 0.5, 0.5))
        warm = c.comp(img, c.color_balance(temperature=1))[0][0]
        self.assertGreater(warm[0], warm[2])
        cool = c.comp(img, c.color_balance(temperature=-1))[0][0]
        self.assertLess(cool[0], cool[2])
        gray = c.comp(solid(2, 2, (1.0, 0.0, 0.0)),
                      c.color_balance(saturation=0))[0][0]
        self.assertAlmostEqual(gray[0], gray[1])
        self.assertAlmostEqual(gray[0], 0.2126, places=4)
        flat = c.comp(solid(2, 2, (0.9, 0.1, 0.1)),
                      c.color_balance(contrast=0))[0][0]
        self.assertEqual(flat, [0.5, 0.5, 0.5])

    def test_alpha_preserved_and_bad_params(self):
        out = c.comp(solid(2, 2, (0.5, 0.5, 0.5, 0.3)),
                     c.color_balance(gain=2, temperature=1))
        self.assertEqual(out[0][0][3], 0.3)
        with self.assertRaises(ValueError):
            c.color_balance(gamma=0)
        with self.assertRaises(ValueError):
            c.color_balance(temperature=2)


class TestVignette(unittest.TestCase):
    def test_corners_darker_than_centre(self):
        out = c.comp(solid(21, 21, (0.8, 0.8, 0.8)), c.vignette(strength=0.8))
        self.assertAlmostEqual(out[10][10][0], 0.8, places=6)
        self.assertLess(out[0][0][0], 0.3)
        self.assertLess(out[0][0][0], out[0][10][0])  # corner < edge

    def test_strength_zero_identity_and_colour(self):
        img = solid(5, 5, (0.5, 0.5, 0.5, 0.7))
        self.assertEqual(c.comp(img, c.vignette(strength=0)), img)
        out = c.comp(img, c.vignette(strength=1, radius=0, softness=0.01,
                                     color=(1, 0, 0)))
        self.assertAlmostEqual(out[0][0][0], 1.0, places=2)
        self.assertEqual(out[0][0][3], 0.7)  # alpha untouched


class TestDefocus(unittest.TestCase):
    def checker(self, n=16):
        return [[[1.0, 1.0, 1.0] if (x + y) % 2 else [0.0, 0.0, 0.0]
                 for x in range(n)] for y in range(n)]

    def test_uniform_defocus_smooths(self):
        img = self.checker()
        out = c.comp(img, c.defocus(radius=2, amount=1.0))
        values = [px[0] for row in out[4:-4] for px in row[4:-4]]
        self.assertTrue(all(0.35 < v < 0.65 for v in values))
        self.assertEqual(c.comp(img, c.defocus(radius=2, amount=0)), img)

    def test_depth_keeps_focus_plane_sharp(self):
        img = self.checker()
        depth = [[0.0 if x < 8 else 10.0 for x in range(16)] for _ in range(16)]
        out = c.comp(img, c.defocus(radius=2, depth=depth, focus=0, focus_range=2))
        self.assertEqual(out[8][2], img[8][2])            # in focus: untouched
        self.assertNotEqual(out[8][13], img[8][13])       # far: blurred
        self.assertTrue(0.2 < out[8][13][0] < 0.8)

    def test_bad_depth_rejected(self):
        with self.assertRaises(ValueError):
            c.comp(self.checker(8), c.defocus(depth=[[0.0]]))
        with self.assertRaises(ValueError):
            c.defocus(focus_range=0)


class TestAlphaOver(unittest.TestCase):
    def test_opaque_transparent_and_half(self):
        bg = solid(3, 3, (0.0, 0.0, 1.0))
        self.assertEqual(c.alpha_over(solid(3, 3, (1, 0, 0, 1)), bg)[1][1],
                         [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(c.alpha_over(solid(3, 3, (1, 0, 0, 0)), bg)[1][1],
                         [0.0, 0.0, 1.0, 1.0])
        half = c.alpha_over(solid(3, 3, (1, 0, 0, 0.5)), bg)[1][1]
        self.assertEqual(half, [0.5, 0.0, 0.5, 1.0])
        self.assertEqual(c.alpha_over(solid(3, 3, (1, 0, 0, 1)), bg,
                                      opacity=0.5)[1][1], half)

    def test_rgb_over_rgb_stays_rgb_and_offset_clips(self):
        bg = solid(5, 5, (0.0, 0.0, 0.0))
        out = c.alpha_over(solid(3, 3, (1, 1, 1)), bg, offset=(3, -1))
        self.assertEqual(len(out[0][0]), 3)
        self.assertEqual(out[0][4], [1.0, 1.0, 1.0])   # clipped fg lands here
        self.assertEqual(out[0][2], [0.0, 0.0, 0.0])
        self.assertEqual(out[4][4], [0.0, 0.0, 0.0])
        fully_off = c.alpha_over(solid(2, 2, (1, 1, 1, 1)), bg, offset=(99, 0))
        self.assertEqual(fully_off[0][0], [0.0, 0.0, 0.0, 1.0])

    def test_premultiplied_and_translucent_background(self):
        bg = solid(2, 2, (0.0, 0.0, 0.0, 0.0))
        # premultiplied red at a=0.5 stores rgb=0.5; un-premultiplies to 1
        out = c.alpha_over(solid(2, 2, (0.5, 0, 0, 0.5)), bg, premultiplied=True)
        self.assertEqual(out[0][0], [1.0, 0.0, 0.0, 0.5])
        straight = c.alpha_over(solid(2, 2, (0.5, 0, 0, 0.5)), bg)
        self.assertEqual(straight[0][0], [0.5, 0.0, 0.0, 0.5])

    def test_as_chain_node(self):
        out = c.comp(solid(3, 3, (0, 0, 1)),
                     [c.alpha_over(solid(3, 3, (1, 0, 0, 0.5)))])
        self.assertEqual(out[1][1], [0.5, 0.0, 0.5, 1.0])
        with self.assertRaises(ValueError):
            c.alpha_over([[(1, 2)]], solid(2, 2, (0, 0, 0)))


class TestPresetsAndPipeline(unittest.TestCase):
    def test_every_preset_runs_and_differs_from_clean(self):
        img = solid(21, 21, (0.4, 0.35, 0.3, 1.0))
        img[10][10] = [1.0, 1.0, 1.0, 1.0]
        for name in c.list_presets():
            out = c.apply_preset(img, name)
            self.assertEqual((len(out), len(out[0])), (21, 21), name)
            if name != "clean":
                self.assertNotEqual(out, img, name)
        self.assertEqual(c.apply_preset(img, "glow"), c.apply_preset(img, "soft_glow"))

    def test_unknown_preset_and_node_errors_list_choices(self):
        with self.assertRaisesRegex(ValueError, "cinematic"):
            c.comp(solid(2, 2, (0, 0, 0)), "blockbuster")
        with self.assertRaisesRegex(ValueError, "glare"):
            c.comp(solid(2, 2, (0, 0, 0)), [{"type": "lens_flare"}])
        with self.assertRaises(ValueError):
            c.comp(solid(2, 2, (0, 0, 0)), [{"type": "glare", "bogus": 1}])

    def test_dict_specs_and_mixed_chain(self):
        img = centre_bright()
        a = c.comp(img, [{"type": "glare", "strength": 0.6, "radius": 3},
                         {"vignette": {"strength": 0.4}}, "clean"])
        b = c.comp(img, [c.glare(strength=0.6, radius=3), c.vignette(strength=0.4)])
        self.assertEqual(a, b)

    def test_pipeline_fluent(self):
        img = centre_bright(15, 15)
        pipe = c.Pipeline().glare(strength=0.6, radius=3).vignette(0.4) \
            .color_balance(temperature=0.2).over(solid(3, 3, (1, 0, 0, 0.5)),
                                                  offset=(6, 6))
        self.assertEqual(len(pipe), 4)
        out = pipe(img)
        self.assertGreater(out[7][7][0], 0.5)
        self.assertEqual(len(out[0][0]), 4)  # alpha_over added alpha
        json.dumps(pipe.to_dict())

    def test_describe_is_json_and_complete(self):
        d = c.describe()
        json.dumps(d)
        self.assertEqual(set(d["presets"]), set(c.list_presets()))
        for node in ("glare/bloom", "color_balance", "vignette", "defocus",
                     "alpha_over"):
            self.assertIn(node, d["nodes"])
        for nodes in d["presets"].values():
            for node in nodes:
                c.parse_node(node)  # preset dicts round-trip into nodes


class TestRGBCurves(unittest.TestCase):
    def test_master_then_channel(self):
        img = solid(2, 2, (0.25, 0.5, 0.75, 0.3))
        out = c.comp(img, c.rgb_curves(master=[(0, 0), (0.5, 0.75), (1, 1)],
                                       red=[(0, 0), (1, 0.5)]))
        # master: .25->.375, .5->.75, .75->.875; red halves .375
        self.assertAlmostEqual(out[0][0][0], 0.1875)
        self.assertAlmostEqual(out[0][0][1], 0.75)
        self.assertAlmostEqual(out[0][0][2], 0.875)
        self.assertEqual(out[0][0][3], 0.3)  # alpha untouched

    def test_identity_invert_and_flat_extrapolation(self):
        img = [[(0.2, 0.4, 0.6), (2.0, -1.0, 0.5)]]
        self.assertEqual(c.comp(img, c.rgb_curves()), [[list(img[0][0]),
                                                        [1.0, 0.0, 0.5]]])
        inv = c.comp(img, c.rgb_curves(master=[(0, 1), (1, 0)]))
        self.assertAlmostEqual(inv[0][0][0], 0.8)

    def test_bad_curves_rejected(self):
        for kw in ({"master": [(0, 0)]}, {"red": [(0.5, 0), (0.5, 1)]},
                   {"blue": [(0, 0), (1.5, 1)]}, {"green": [(0, 0), (1, 9)]}):
            with self.assertRaises(ValueError, msg=str(kw)):
                c.rgb_curves(**kw)


class TestHueCurves(unittest.TestCase):
    def test_hue_shift_red_to_green_and_wrap(self):
        out = c.comp([[(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]],
                     c.hue_curves(hue=[(0, 1 / 3), (1, 1 / 3)]))
        self.assertAlmostEqual(out[0][0][1], 1.0, places=6)  # red -> green
        self.assertAlmostEqual(out[0][1][0], 1.0, places=6)  # blue -> red (wrap)

    def test_saturation_and_value_curves_keyed_on_hue(self):
        img = [[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]]  # red hue0, green hue1/3
        out = c.comp(img, c.hue_curves(
            saturation=[(0, 0), (0.2, 0), (0.3, 1), (1, 1)],
            value=[(0, 0.5), (0.2, 0.5), (0.3, 1), (1, 1)]))
        self.assertEqual(out[0][0], [0.5, 0.5, 0.5])   # red desat + halved
        self.assertAlmostEqual(out[0][1][1], 1.0, places=6)  # green kept

    def test_grey_unchanged_by_saturation_curve(self):
        out = c.comp(solid(2, 2, (0.4, 0.4, 0.4)),
                     c.hue_curves(saturation=[(0, 3), (1, 3)]))
        self.assertEqual(out[0][0], [0.4, 0.4, 0.4])


CUBE_SWAP = ('TITLE "swap RB"\nLUT_3D_SIZE 2\n' + "\n".join(
    f"{b} {g} {r}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))


class TestLUT(unittest.TestCase):
    def test_cube_3d_swap_and_trilinear_midpoint(self):
        img = [[(0.25, 0.5, 0.75), (0.5, 0.5, 0.5)]]
        out = c.comp(img, c.lut(CUBE_SWAP))
        self.assertEqual(out[0][0], [0.75, 0.5, 0.25])
        self.assertEqual(out[0][1], [0.5, 0.5, 0.5])

    def test_cube_1d_domain_and_strength(self):
        cube = "LUT_1D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n0 0 0\n1 0.5 0\n"
        out = c.comp([[(1.0, 1.0, 1.0)]], c.lut(cube))
        self.assertEqual(out[0][0], [0.5, 0.25, 0.0])  # half domain
        half = c.comp([[(0.25, 0.5, 0.75)]], c.lut(CUBE_SWAP, strength=0.5))
        self.assertEqual(half[0][0], [0.5, 0.5, 0.5])
        self.assertEqual(c.comp([[(0.25, 0.5, 0.75)]], c.lut()), [[[0.25, 0.5, 0.75]]])

    def test_lut_file_and_table_and_alpha(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "swap.cube")
            with open(path, "w") as fh:
                fh.write(CUBE_SWAP)
            node = c.load_cube(path)
        self.assertEqual(node.title, "swap RB")
        out = c.comp([[(1.0, 0.0, 0.0, 0.4)]], node)
        self.assertEqual(out[0][0], [0.0, 0.0, 1.0, 0.4])

    def test_bad_cube_rejected(self):
        for text in ("LUT_3D_SIZE 2\n0 0 0\n", "0 0 0\n",
                     "LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n0 0 0\n1 1 1\n",
                     "LUT_1D_SIZE 2\n0 0\n1 1 1\n"):
            with self.assertRaises(ValueError, msg=text):
                c.lut(text)


class TestChromaKey(unittest.TestCase):
    def test_green_screen_alpha_and_despill(self):
        img = [[(0.0, 1.0, 0.0), (0.8, 0.6, 0.5), (0.4, 0.9, 0.4)]]
        out = c.comp(img, c.chroma_key())
        self.assertEqual(out[0][0][3], 0.0)          # pure green keyed out
        self.assertEqual(out[0][1][3], 1.0)          # skin kept
        self.assertTrue(0.0 < out[0][2][3] < 1.0)    # edge feathered
        self.assertLessEqual(out[0][2][1], 0.4)      # green spill removed
        self.assertEqual(len(out[0][0]), 4)          # RGB in -> RGBA out

    def test_blue_key_hex_key_and_existing_alpha(self):
        out = c.comp([[(0.0, 0.0, 1.0, 0.5), (1.0, 0.0, 0.0, 0.5)]],
                     c.chroma_key(key="#0000ff"))
        self.assertEqual(out[0][0][3], 0.0)
        self.assertEqual(out[0][1][3], 0.5)
        with self.assertRaises(ValueError):
            c.chroma_key(key="purple")
        with self.assertRaises(ValueError):
            c.chroma_key(tolerance=9)

    def test_key_then_alpha_over_chain(self):
        fg = solid(3, 3, (0.0, 1.0, 0.0))
        fg[1][1] = [1.0, 0.0, 0.0]
        out = c.comp(fg, [c.chroma_key(),
                          c.alpha_over(solid(3, 3, (0, 0, 1, 0)))])
        # keyed fg is now the background of alpha_over... instead check
        # the documented route: key, then over a blue plate
        keyed = c.comp(fg, c.chroma_key())
        over = c.alpha_over(keyed, solid(3, 3, (0.0, 0.0, 1.0)))
        self.assertEqual(over[0][0], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(over[1][1], [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(len(out[0][0]), 4)


class TestBranching(unittest.TestCase):
    def test_branch_mask_blends_sides(self):
        img = solid(2, 2, (0.5, 0.5, 0.5))
        mask = [[1, 0], [0.5, 0]]
        out = c.comp(img, c.branch(
            mask, then=c.color_balance(gain=(2, 1, 1)),
            otherwise=c.color_balance(gain=(1, 1, 0))))
        self.assertEqual(out[0][0], [1.0, 0.5, 0.5])
        self.assertEqual(out[0][1], [0.5, 0.5, 0.0])
        self.assertEqual(out[1][0], [0.75, 0.5, 0.25])

    def test_masked_invert_feather_and_image_mask(self):
        img = solid(9, 9, (0.5, 0.5, 0.5))
        mask = [[1.0 if x < 4 else 0.0 for x in range(9)] for _ in range(9)]
        out = c.comp(img, c.masked(c.color_balance(gain=2), mask))
        self.assertEqual(out[4][0][0], 1.0)
        self.assertEqual(out[4][8][0], 0.5)
        inv = c.comp(img, c.masked(c.color_balance(gain=2), mask, invert=True))
        self.assertEqual(inv[4][0][0], 0.5)
        self.assertEqual(inv[4][8][0], 1.0)
        feathered = c.comp(img, c.masked(c.color_balance(gain=2), mask,
                                         feather=1.5))
        self.assertTrue(0.5 < feathered[4][4][0] < 1.0)  # soft edge
        rgba_mask = solid(9, 9, (0, 0, 0, 1.0))  # alpha drives the mask
        self.assertEqual(c.comp(img, c.masked(c.color_balance(gain=2),
                                              rgba_mask))[4][4][0], 1.0)

    def test_parallel_modes_and_weights(self):
        img = solid(2, 2, (0.4, 0.4, 0.4))
        avg = c.comp(img, c.parallel([[c.color_balance(gain=2)],
                                      [c.color_balance(gain=0)]]))
        self.assertAlmostEqual(avg[0][0][0], 0.4)
        weighted = c.comp(img, c.parallel(
            [[c.color_balance(gain=2)], [c.color_balance(gain=0)]],
            weights=[3, 1]))
        self.assertAlmostEqual(weighted[0][0][0], 0.6)
        screen = c.comp(img, c.parallel([[], []], mode="screen"))
        self.assertAlmostEqual(screen[0][0][0], 1 - 0.6 * 0.6)
        mx = c.comp(img, c.parallel([[c.color_balance(gain=2)], []],
                                    mode="max"))
        self.assertAlmostEqual(mx[0][0][0], 0.8)
        with self.assertRaises(ValueError):
            c.parallel([], mode="average")
        with self.assertRaises(ValueError):
            c.parallel([[]], mode="overlay")

    def test_switch_and_dict_specs_round_trip(self):
        img = solid(2, 2, (0.5, 0.5, 0.5))
        node = c.switch([[c.color_balance(gain=2)], [c.vignette(strength=0)]],
                        index=0)
        self.assertEqual(c.comp(img, node)[0][0][0], 1.0)
        with self.assertRaises(ValueError):
            c.switch([[]], index=3)
        for spec_node in (
                c.rgb_curves(master=[(0, 0), (1, 0.5)]),
                c.hue_curves(hue=[(0, 0.1), (1, 0.1)]),
                c.lut(CUBE_SWAP), c.chroma_key(key="blue"),
                c.branch([[1, 0], [0, 1]], then=[c.vignette(strength=0.2)],
                         otherwise="clean"),
                c.masked([c.glare(strength=0.2)], [[1, 0], [0, 1]]),
                c.parallel([[c.vignette(strength=0.2)], []], weights=[1, 2]),
                node):
            rebuilt = c.parse_node(json.loads(json.dumps(spec_node.to_dict())))
            self.assertEqual(c.comp(img, rebuilt), c.comp(img, spec_node),
                             spec_node.type_name)

    def test_wave3_pure_python_fallback_agrees(self):
        img = [[(0.25, 0.5, 0.75), (0.0, 1.0, 0.0)],
               [(1.0, 0.0, 0.0), (0.8, 0.6, 0.5)]]
        mask = [[1, 0], [0.5, 0.25]]

        def nodes():
            return [c.rgb_curves(master=[(0, 0), (0.5, 0.7), (1, 1)]),
                    c.hue_curves(saturation=[(0, 1.5), (1, 0.5)]),
                    c.lut(CUBE_SWAP, strength=0.7),
                    c.branch(mask, then=c.chroma_key(),
                             otherwise=c.color_balance(gain=0.5)),
                    c.parallel([[], [c.color_balance(gain=0.5)]])]

        expected = c.comp(img, nodes())
        with mock.patch.object(c, "np", None):
            got = c.comp(img, nodes())
        for row_a, row_b in zip(expected, got):
            for px_a, px_b in zip(row_a, row_b):
                for a, b in zip(px_a, px_b):
                    self.assertAlmostEqual(a, b, places=9)

    def test_pipeline_wave3_and_describe(self):
        img = solid(4, 4, (0.0, 1.0, 0.0))
        pipe = c.Pipeline().chroma_key().rgb_curves(
            master=[(0, 0), (1, 1)]).lut().hue_curves()
        self.assertEqual(pipe(img)[0][0][3], 0.0)
        d = c.describe()
        json.dumps(d)
        for node in ("rgb_curves", "hue_curves", "lut", "chroma_key",
                     "branch", "masked", "parallel", "switch"):
            self.assertIn(node, d["nodes"])



class TestWave8BlurDenoise(unittest.TestCase):
    def test_blur_spreads_and_solid_stays_solid(self):
        out = c.comp(centre_bright(), c.blur(sigma=2))
        self.assertLess(out[7][7][0], 1.0)
        self.assertGreater(out[7][9][0], 0.0)
        self.assertAlmostEqual(out[7][9][0], out[9][7][0], places=9)
        solid_out = c.comp(solid(5, 5, (0.3, 0.6, 0.9)), c.blur(sigma=3))
        for row in solid_out:
            for px in row:
                for a, b in zip(px, (0.3, 0.6, 0.9)):
                    self.assertAlmostEqual(a, b, places=9)
        self.assertEqual(c.comp(centre_bright(), c.blur(sigma=0)),
                         centre_bright())

    def test_blur_aniso_and_alpha(self):
        out = c.comp(centre_bright(), c.blur(sigma_x=3, sigma_y=0))
        self.assertGreater(out[7][10][0], 0.0)   # spreads along x
        self.assertEqual(out[10][7][0], 0.0)     # not along y
        rgba = solid(9, 9, (0.0, 0.0, 0.0, 0.0))
        rgba[4][4] = [1.0, 1.0, 1.0, 1.0]
        self.assertGreater(c.comp(rgba, c.blur(sigma=2))[4][6][3], 0.0)
        kept = c.comp(rgba, c.blur(sigma=2, blur_alpha=False))
        self.assertEqual(kept[4][6][3], 0.0)
        self.assertEqual(kept[4][4][3], 1.0)
        with self.assertRaises(ValueError):
            c.blur(sigma=-1)

    def test_denoise_cuts_noise_keeps_edge_and_alpha(self):
        # deterministic pseudo-noise on a two-tone frame (no numpy needed)
        img = []
        for y in range(24):
            row = []
            for x in range(24):
                base = 0.25 if x < 12 else 0.75
                noise = 0.18 if (x * 7 + y * 13) % 2 else -0.18
                row.append([base + noise] * 3 + [0.6])
            img.append(row)
        out = c.comp(img, c.denoise())
        def rmse(a):
            return (sum((px[0] - (0.25 if x < 12 else 0.75)) ** 2
                        for row in a for x, px in enumerate(row))
                    / (24 * 24)) ** 0.5
        self.assertLess(rmse(out), rmse(img) * 0.6)
        self.assertLess(out[12][2][0], 0.45)     # left tone kept
        self.assertGreater(out[12][21][0], 0.55)  # right tone kept
        self.assertEqual(out[0][0][3], 0.6)      # alpha untouched
        self.assertEqual(c.comp(img, c.denoise(strength=0)), img)
        half = c.comp(img, c.denoise(strength=0.5))
        self.assertAlmostEqual(half[3][3][0],
                               0.5 * img[3][3][0] + 0.5 * out[3][3][0],
                               places=9)
        with self.assertRaises(ValueError):
            c.denoise(quality="ultra")

    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_denoise_aov_guides_and_bad_guide(self):
        rng = np.random.default_rng(3)
        clean = np.full((24, 24, 3), 0.5)
        noisy = clean + rng.normal(0, 0.15, clean.shape)
        albedo = np.full((24, 24, 3), 0.5)
        out = c.comp(noisy, c.denoise(albedo=albedo,
                                      normal=np.zeros((24, 24, 3)),
                                      depth=np.ones((24, 24))))
        self.assertLess(float(np.sqrt(((out - clean) ** 2).mean())),
                        float(np.sqrt(((noisy - clean) ** 2).mean())) * 0.5)
        with self.assertRaises(ValueError):
            c.comp(noisy, c.denoise(albedo=np.zeros((4, 4, 3))))
        with self.assertRaises(ValueError):
            c.comp(noisy, c.denoise(depth=np.ones((4, 4))))


class TestWave8TransformBlendFile(unittest.TestCase):
    def test_transform_translate_scale_rotate(self):
        img = centre_bright()
        moved = c.comp(img, c.transform(translate=(3, -2)))
        self.assertEqual(moved[5][10][0], 1.0)
        self.assertEqual(moved[7][7][0], 0.0)
        self.assertEqual(c.comp(img, c.transform()), img)  # identity exact
        small = solid(5, 5, (0.0, 0.0, 0.0))
        small[0][0] = [1.0, 0.0, 0.0]
        rot = c.comp(small, c.transform(rotate=90, interpolation="nearest"))
        self.assertEqual(rot[0][4], [1.0, 0.0, 0.0])  # TL -> TR (clockwise)
        zoom = c.comp(img, c.transform(scale=2))
        self.assertEqual(zoom[7][7][0], 1.0)
        self.assertGreater(zoom[7][8][0], 0.0)  # centre pixel now covers more
        with self.assertRaises(ValueError):
            c.transform(scale=0)
        with self.assertRaises(ValueError):
            c.transform(wrap="mirror")

    def test_transform_wrap_modes(self):
        img = solid(3, 3, (0.0, 0.0, 0.0, 1.0))
        img[1][2] = [1.0, 0.0, 0.0, 1.0]
        # shift right by 1: left column samples outside the source
        trans = c.comp(img, c.transform(translate=(1, 0)))
        self.assertEqual(trans[1][0], [0.0, 0.0, 0.0, 0.0])  # transparent
        clamped = c.comp(img, c.transform(translate=(1, 0), wrap="clamp"))
        self.assertEqual(clamped[1][0][3], 1.0)
        repeated = c.comp(img, c.transform(translate=(1, 0), wrap="repeat"))
        self.assertEqual(repeated[1][0], [1.0, 0.0, 0.0, 1.0])  # wraps to x=2

    def test_blend_modes_factor_mask(self):
        base = solid(2, 2, (0.5, 0.5, 0.5))
        top = solid(2, 2, (0.5, 0.25, 1.0))
        self.assertEqual(c.blend(top, base, mode="screen", factor=1)[0][0],
                         [0.75, 0.625, 1.0])
        self.assertEqual(c.blend(top, base, mode="multiply", factor=1)[0][0],
                         [0.25, 0.125, 0.5])
        self.assertEqual(c.blend(top, base, mode="mix", factor=0)[0][0],
                         [0.5, 0.5, 0.5])
        self.assertEqual(c.mix(top, base, factor=1)[0][0], [0.5, 0.25, 1.0])
        masked = c.blend(top, base, factor=1,
                         mask=[[1, 0], [0.5, 0]])
        self.assertEqual(masked[0][0], [0.5, 0.25, 1.0])
        self.assertEqual(masked[0][1], [0.5, 0.5, 0.5])
        self.assertAlmostEqual(masked[1][0][1], 0.375)
        # chain-node form + alpha from base
        rgba_base = solid(2, 2, (0.5, 0.5, 0.5, 0.4))
        self.assertEqual(c.comp(rgba_base, c.blend(top, factor=1))[0][0][3],
                         0.4)
        with self.assertRaises(ValueError):
            c.blend(solid(3, 3, (0, 0, 0)), base)
        with self.assertRaises(ValueError):
            c.blend(top, base, mode="vivid")

    def test_file_output_png_ppm_frame_and_passthrough(self):
        import os
        import tempfile
        img = solid(4, 6, (1.0, 0.5, 0.0, 0.5))
        with tempfile.TemporaryDirectory() as tmp:
            node = c.file_output(os.path.join(tmp, "sub", "f_####.png"),
                                 frame=7)
            out = c.comp(img, [node])
            self.assertEqual(out, img)  # passthrough, alpha unclamped flow
            self.assertTrue(node.last_written.endswith("f_0007.png"))
            with open(node.last_written, "rb") as fh:
                magic = fh.read(8)
            self.assertEqual(magic, b"\x89PNG\r\n\x1a\n")
            if np is not None:
                from PIL import Image
                arr = np.asarray(Image.open(node.last_written))
                self.assertEqual(arr.shape, (4, 6, 4))
                self.assertEqual(list(arr[0, 0]), [255, 128, 0, 128])
            ppm = c.file_output(os.path.join(tmp, "x_{frame}.ppm"), frame=3)
            c.comp(img, ppm)
            self.assertTrue(ppm.last_written.endswith("x_3.ppm"))
            with open(ppm.last_written, "rb") as fh:
                self.assertEqual(fh.readline().strip(), b"P6")
            muted = c.file_output(os.path.join(tmp, "nope.png"),
                                  enabled=False)
            c.comp(img, muted)
            self.assertIsNone(muted.last_written)
            self.assertFalse(os.path.exists(os.path.join(tmp, "nope.png")))
        with self.assertRaises(ValueError):
            c.file_output("out.exr")
        with self.assertRaises(ValueError):
            c.file_output("out.png", quality=0)

    def test_wave8_dict_pipeline_describe_and_fallback(self):
        img = centre_bright(11, 11)
        dict_out = c.comp(img, [{"type": "blur", "sigma": 1.5},
                                {"transform": {"translate": [1, 0]}},
                                {"type": "denoise", "quality": "fast",
                                 "strength": 0.5}])
        pipe = c.Pipeline().blur(sigma=1.5).transform(translate=(1, 0)) \
            .denoise(quality="fast", strength=0.5)
        self.assertEqual(pipe(img), dict_out)
        for node in (c.blur(sigma_x=2, sigma_y=1), c.denoise(),
                     c.transform(rotate=30, scale=(2, 1)),
                     c.file_output("o_##.png", frame=2)):
            rebuilt = c.parse_node(json.loads(json.dumps(node.to_dict())))
            self.assertEqual(rebuilt.to_dict(), node.to_dict(),
                             node.type_name)
        d = c.describe()
        json.dumps(d)
        for name in ("blur", "denoise", "transform", "blend/mix",
                     "file_output"):
            self.assertIn(name, d["nodes"])
        # pure-python fallback agrees for blur/transform/blend
        def nodes():
            return [c.blur(sigma_x=2, sigma_y=1),
                    c.transform(translate=(1.5, -0.5), rotate=20),
                    c.blend(solid(11, 11, (0.2, 0.4, 0.6)),
                            mode="overlay", factor=0.7)]
        expected = c.comp(img, nodes())
        with mock.patch.object(c, "np", None):
            got = c.comp(img, nodes())
            dn = c.comp(img, c.denoise(quality="fast"))  # bilateral fallback
        for row_a, row_b in zip(expected, got):
            for px_a, px_b in zip(row_a, row_b):
                for a, b in zip(px_a, px_b):
                    self.assertAlmostEqual(a, b, places=9)
        self.assertEqual((len(dn), len(dn[0])), (11, 11))


if __name__ == "__main__":
    unittest.main()
