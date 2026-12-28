"""Depth tests: glare types / denoise prefilter+HDR / keying suite /
colour suite in contrib/ashen_easy/compositor.py.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_compositor_depth.py -v
"""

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


def bright_dot(h=25, w=25, y=12, x=12, value=2.0):
    img = solid(h, w, (0.0, 0.0, 0.0))
    img[y][x] = [value, value, value]
    return img


def green_screen():
    """Red disc-ish subject (with green spill fringe) on pure green."""
    img = solid(15, 15, (0.0, 1.0, 0.0))
    for y in range(4, 11):
        for x in range(4, 11):
            img[y][x] = [0.8, 0.25, 0.15]        # subject, some spill
    img[7][7] = [0.3, 0.55, 0.3]                 # heavy spill patch
    return img


class TestGlareTypes(unittest.TestCase):
    def test_fog_glow_wider_than_bloom(self):
        img = bright_dot()
        bloom = c.comp(img, c.glare(glare_type="bloom", strength=1,
                                    radius=3, threshold=0.5, mode="add"))
        fog = c.comp(img, c.glare(glare_type="fog_glow", strength=1,
                                  radius=3, threshold=0.5, mode="add",
                                  iterations=4))
        # Far field: fog's multi-scale halo reaches where bloom cannot.
        self.assertGreater(fog[12][23][0], bloom[12][23][0] * 3)
        self.assertGreater(fog[12][15][0], 0.0)

    def test_streaks_are_anisotropic(self):
        img = bright_dot()
        out = c.comp(img, c.glare(glare_type="streaks", streaks=1,
                                  angle=0, strength=1, radius=10,
                                  threshold=0.5, mode="add"))
        self.assertGreater(out[12][20][0], 0.05)   # along the streak
        self.assertLess(out[20][12][0], 0.001)     # perpendicular: dark
        diag = c.comp(img, c.glare(glare_type="streaks", streaks=1,
                                   angle=45, strength=1, radius=10,
                                   threshold=0.5, mode="add"))
        self.assertGreater(diag[18][18][0], diag[12][20][0])

    def test_star_has_diagonal_spikes(self):
        out = c.comp(bright_dot(), c.glare(glare_type="star", strength=1,
                                           radius=10, threshold=0.5,
                                           mode="add"))
        self.assertGreater(out[18][18][0], 0.02)   # 45-degree spike
        self.assertGreater(out[12][18][0], 0.0)    # bloom base

    def test_ghosts_reflect_through_centre(self):
        img = bright_dot(y=5, x=5)                  # top-left source
        out = c.comp(img, c.glare(glare_type="ghosts", strength=1,
                                  radius=4, threshold=0.5, mode="add",
                                  iterations=2))
        self.assertGreater(out[19][19][0], 0.05)   # opposite quadrant
        self.assertLess(out[5][19][0], out[19][19][0])

    def test_mix_minus_one_is_glare_only_and_plus_one_is_identity(self):
        img = solid(9, 9, (0.1, 0.1, 0.1))
        img[4][4] = [2.0, 2.0, 2.0]
        only = c.comp(img, c.glare(mix=-1, radius=3, threshold=0.5,
                                   strength=2.0))
        self.assertLess(only[0][0][0], 0.05)       # plate removed
        self.assertGreater(only[4][4][0], only[0][0][0] * 5)  # glow remains
        self.assertEqual(c.comp(img, c.glare(mix=1, radius=3)), img)
        half = c.comp(img, c.glare(mix=0.5, radius=3, threshold=0.5,
                                   strength=1, mode="add"))
        full = c.comp(img, c.glare(mix=0, radius=3, threshold=0.5,
                                   strength=1, mode="add"))
        self.assertLess(half[4][6][0], full[4][6][0])

    def test_glare_validation_and_dict_roundtrip(self):
        for kw in ({"glare_type": "nope"}, {"iterations": 0},
                   {"streaks": 99}, {"fade": 2}, {"mix": -2},
                   {"color_modulation": -0.1}):
            with self.assertRaises(ValueError, msg=str(kw)):
                c.glare(**kw)
        node = c.glare(glare_type="streaks", angle=30, streaks=2)
        clone = c.parse_node(node.to_dict())
        img = bright_dot(15, 15, 7, 7)
        self.assertEqual(c.comp(img, node), c.comp(img, clone))
        self.assertEqual(c.glare(glare_type="Simple Star").glare_type,
                         "star")

    def test_typed_glare_pure_python_parity(self):
        img = bright_dot(15, 15, 7, 7)
        node = lambda: c.glare(glare_type="ghosts", radius=4,  # noqa: E731
                               threshold=0.5, mode="add")
        expected = c.comp(img, node())
        with mock.patch.object(c, "np", None):
            got = c.comp(img, node())
        for row_a, row_b in zip(expected, got):
            for px_a, px_b in zip(row_a, row_b):
                for a, b in zip(px_a, px_b):
                    self.assertAlmostEqual(a, b, places=9)


class TestDenoiseDepth(unittest.TestCase):
    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_hdr_toggle(self):
        img = np.full((16, 16, 3), 2.0)             # HDR plate
        img[::2, ::2] = 3.0
        hdr = c.comp(img, c.denoise(hdr=True))
        ldr = c.comp(img, c.denoise(hdr=False))
        self.assertGreater(float(hdr.mean()), 1.5)  # HDR preserved
        self.assertLessEqual(float(ldr.max()), 1.0)

    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_prefilter_and_guide_toggles(self):
        rng = np.random.default_rng(3)
        clean = np.zeros((24, 24, 3))
        clean[:, :12] = (0.7, 0.2, 0.1)
        clean[:, 12:] = (0.1, 0.3, 0.8)
        noisy = clean + rng.normal(0, 0.15, clean.shape)
        albedo = np.clip(clean + rng.normal(0, 0.2, clean.shape), 0, 1)
        rmse = {}
        for prefilter in ("none", "fast", "accurate"):
            out = c.comp(noisy, c.denoise(albedo=albedo,
                                          prefilter=prefilter))
            rmse[prefilter] = float(np.sqrt(((out - clean) ** 2).mean()))
        # Noisy guides without prefilter hurt; prefiltering them is
        # the whole point of Blender/OIDN's Prefilter setting.
        self.assertLess(rmse["fast"], rmse["none"] * 0.75)
        self.assertLess(rmse["accurate"], rmse["none"] * 0.75)
        self.assertLess(rmse["accurate"], 0.09)
        off = c.comp(noisy, c.denoise(albedo=albedo, use_albedo=False))
        on = c.comp(noisy, c.denoise(albedo=albedo, use_albedo=True,
                                     prefilter="none"))
        self.assertGreater(float(np.abs(off - on).mean()), 1e-4)
        with self.assertRaises(ValueError):
            c.denoise(prefilter="turbo")
        node = c.denoise(prefilter="fast", hdr=False)
        self.assertEqual(c.parse_node(node.to_dict()).prefilter, "fast")


class TestKeying(unittest.TestCase):
    def test_keying_matte_and_despill(self):
        out = c.comp(green_screen(), c.keying())
        self.assertEqual(len(out[0][0]), 4)         # RGBA out
        self.assertAlmostEqual(out[0][0][3], 0.0)   # screen transparent
        self.assertAlmostEqual(out[5][5][3], 1.0)   # subject opaque
        # Spill patch: green pulled down to the other channels.
        self.assertLessEqual(out[7][7][1], 0.31)
        self.assertAlmostEqual(out[5][5][0], 0.8)   # subject colour kept

    def test_keying_controls_move_the_matte(self):
        img = green_screen()
        base = c.comp(img, c.keying())
        eroded = c.comp(img, c.keying(dilate_erode=-2))
        dilated = c.comp(img, c.keying(dilate_erode=2))
        area = lambda o: sum(px[3] for row in o for px in row)  # noqa: E731
        self.assertLess(area(eroded), area(base))
        self.assertGreater(area(dilated), area(base))
        clipped = c.comp(img, c.keying(clip_black=0.4, clip_white=0.6))
        self.assertAlmostEqual(clipped[0][0][3], 0.0)
        feathered = c.comp(img, c.keying(feather=2.0, edge_kernel_radius=2))
        edge = [feathered[3][7][3], feathered[4][7][3]]
        self.assertTrue(0.0 < edge[0] < edge[1] <= 1.0)
        preblurred = c.comp(img, c.keying(preblur=1.5))
        self.assertAlmostEqual(preblurred[7][7][3], 1.0, places=1)
        for kw in ({"clip_black": 0.9, "clip_white": 0.1},
                   {"dilate_erode": 999}, {"screen": "purple"}):
            with self.assertRaises(ValueError, msg=str(kw)):
                c.keying(**kw)
        clone = c.parse_node(c.keying(preblur=1, dilate_erode=-1).to_dict())
        self.assertEqual(clone.dilate_erode, -1)

    def test_color_spill_methods_and_unspill(self):
        img = [[ [0.2, 0.9, 0.4] ]]
        simple = c.comp(img, c.color_spill(channel="g"))[0][0]
        self.assertAlmostEqual(simple[1], 0.4)      # max of others
        average = c.comp(img, c.color_spill(
            limit_method="average"))[0][0]
        self.assertAlmostEqual(average[1], 0.3)     # mean of others
        half = c.comp(img, c.color_spill(ratio=0.5))[0][0]
        self.assertAlmostEqual(half[1], 0.65)
        unspill = c.comp(img, c.color_spill(unspill=(0.5, 0, 0)))[0][0]
        self.assertAlmostEqual(unspill[0], 0.2 + 0.5 * 0.5)
        with self.assertRaises(ValueError):
            c.color_spill(channel="alpha")

    def test_dilate_erode_node(self):
        img = solid(9, 9, (1.0, 0.0, 0.0, 0.0))
        img[4][4] = [1.0, 0.0, 0.0, 1.0]
        grown = c.comp(img, c.dilate_erode(2))
        self.assertEqual(grown[4][6][3], 1.0)
        self.assertEqual(grown[4][7][3], 0.0)
        shrunk = c.comp(grown, c.dilate_erode(-2))
        self.assertEqual(shrunk[4][4][3], 1.0)
        self.assertEqual(shrunk[4][6][3], 0.0)
        feathered = c.comp(img, c.dilate_erode(1, feather=1.0))
        self.assertTrue(0.0 < feathered[4][6][3] < 1.0)
        self.assertEqual(c.comp(img, c.dilate_erode(0, invert=True))[0][0][3],
                         1.0)

    def test_matte_keys(self):
        img = [[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
               [[0.9, 0.9, 0.9], [0.05, 0.05, 0.05]]]
        self.assertAlmostEqual(c.comp(img, c.distance_key())[0][0][3], 0.0)
        self.assertAlmostEqual(c.comp(img, c.distance_key())[0][1][3], 1.0)
        self.assertAlmostEqual(c.comp(img, c.color_matte())[0][0][3], 0.0)
        self.assertAlmostEqual(c.comp(img, c.color_matte())[0][1][3], 1.0)
        lum = c.comp(img, c.luminance_key(low=0.3, high=0.6))
        self.assertAlmostEqual(lum[1][0][3], 1.0)
        self.assertAlmostEqual(lum[1][1][3], 0.0)
        chan = c.comp(img, c.channel_key(channel="r", low=0.3, high=0.6))
        self.assertAlmostEqual(chan[0][1][3], 1.0)
        self.assertAlmostEqual(chan[0][0][3], 0.0)
        ref = solid(2, 2, (0.0, 1.0, 0.0))
        diff = c.comp(img, c.difference_key(ref))
        self.assertAlmostEqual(diff[0][0][3], 0.0)  # unchanged = keyed out
        self.assertAlmostEqual(diff[0][1][3], 1.0)
        with self.assertRaises(ValueError):
            c.comp(img, c.difference_key(solid(3, 3, (0, 1, 0))))

    def test_set_alpha_and_premultiply_roundtrip(self):
        img = solid(2, 2, (0.8, 0.4, 0.2))
        half = c.comp(img, c.set_alpha(0.5))
        self.assertEqual(half[0][0], [0.8, 0.4, 0.2, 0.5])
        premul = c.comp(half, c.premultiply())
        self.assertAlmostEqual(premul[0][0][0], 0.4)
        back = c.comp(premul, c.premultiply("unpremultiply"))
        self.assertAlmostEqual(back[0][0][0], 0.8)
        masked = c.comp(img, c.set_alpha([[1.0, 0.0], [0.5, 0.25]]))
        self.assertEqual(masked[1][0][3], 0.5)
        multiplied = c.comp(half, c.set_alpha(0.5, mode="multiply"))
        self.assertAlmostEqual(multiplied[0][0][3], 0.25)
        zero = c.comp(solid(1, 1, (1, 1, 1, 0)),
                      c.premultiply("unpremultiply"))
        self.assertEqual(zero[0][0], [0.0, 0.0, 0.0, 0.0])

    def test_key_then_over_background(self):
        keyed = c.comp(green_screen(), c.keying(dilate_erode=-1,
                                                feather=0.7))
        comped = c.alpha_over(keyed, solid(15, 15, (0.1, 0.1, 0.6)))
        self.assertAlmostEqual(comped[0][0][2], 0.6, places=2)  # bg shows
        self.assertAlmostEqual(comped[6][6][0], 0.8, places=1)  # subject


class TestColorSuite(unittest.TestCase):
    def test_hsv_node(self):
        red = [[[1.0, 0.0, 0.0]]]
        self.assertEqual(c.comp(red, c.hue_saturation_value())[0][0],
                         [1.0, 0.0, 0.0])           # 0.5 hue = neutral
        shifted = c.comp(red, c.hue_saturation_value(hue=0.75))[0][0]
        self.assertAlmostEqual(shifted[1], 1.0, places=6)  # red->green
        desat = c.comp(red, c.hue_saturation_value(saturation=0))[0][0]
        self.assertEqual(desat, [1.0, 1.0, 1.0])
        dark = c.comp(red, c.hue_saturation_value(value=0.5))[0][0]
        self.assertAlmostEqual(dark[0], 0.5)

    def test_bright_contrast_gamma_invert(self):
        img = [[[0.5, 0.25, 0.75, 0.6]]]
        out = c.comp(img, c.bright_contrast(bright=10, contrast=100))[0][0]
        self.assertAlmostEqual(out[0], 0.6)
        self.assertAlmostEqual(out[1], 0.1)
        flat = c.comp(img, c.bright_contrast(contrast=-100))[0][0]
        self.assertEqual(flat[:3], [0.5, 0.5, 0.5])
        self.assertAlmostEqual(
            c.comp(img, c.gamma_node(2.0))[0][0][1], 0.0625)
        inv = c.comp(img, c.invert(invert_alpha=True))[0][0]
        self.assertEqual(inv, [0.5, 0.75, 0.25, 0.4])
        half = c.comp(img, c.invert(factor=0.5))[0][0]
        self.assertEqual(half[:3], [0.5, 0.5, 0.5])
        with self.assertRaises(ValueError):
            c.bright_contrast(bright=101)

    def test_color_correction_zones(self):
        dark = [[[0.1, 0.1, 0.1]]]
        bright = [[[0.9, 0.9, 0.9]]]
        node = c.color_correction(shadows={"gain": 2.0},
                                  highlights={"gain": 0.5})
        self.assertGreater(c.comp(dark, node)[0][0][0], 0.15)
        self.assertLess(c.comp(bright, node)[0][0][0], 0.75)
        identity = c.comp(dark, c.color_correction())
        self.assertAlmostEqual(identity[0][0][0], 0.1, places=9)
        tuple_zone = c.color_correction(master=(0.0, 1.0, 1.0, 1.0, 0.0))
        grey = c.comp([[[1.0, 0.0, 0.0]]], tuple_zone)[0][0]
        self.assertAlmostEqual(grey[0], grey[1])    # saturation 0
        with self.assertRaises(ValueError):
            c.color_correction(shadows={"hue": 1.0})
        clone = c.parse_node(node.to_dict())
        self.assertEqual(c.comp(dark, clone), c.comp(dark, node))

    def test_tone_map(self):
        hdr = [[[0.0, 0.18, 4.0]]]
        out = c.comp(hdr, c.tone_map())[0][0]
        self.assertEqual(out[0], 0.0)
        self.assertAlmostEqual(out[1], 0.5, places=6)  # key -> 0.5
        self.assertTrue(0.9 < out[2] < 1.0)            # HDR rolls off
        photo = c.comp(hdr, c.tone_map(tone_type="photoreceptor",
                                       adaptation=0.5,
                                       correction=0.0))[0][0]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in photo))
        # correction=1 preserves channel ratios (hue) exactly.
        hue_kept = c.comp(hdr, c.tone_map(tone_type="photoreceptor",
                                          adaptation=0.5,
                                          correction=1.0))[0][0]
        self.assertAlmostEqual(hue_kept[2] / hue_kept[1], 4.0 / 0.18,
                               places=4)
        mono = [c.comp([[[v, v, v]]], c.tone_map())[0][0][0]
                for v in (0.01, 0.1, 1.0, 10.0)]
        self.assertEqual(mono, sorted(mono))
        with self.assertRaises(ValueError):
            c.tone_map(tone_type="agx")  # AgX lives in color_management

    def test_normalize_map_value_posterize(self):
        img = [[[0.2, 0.2, 0.2], [0.6, 0.3, 0.3]]]
        out = c.comp(img, c.normalize())
        self.assertAlmostEqual(out[0][1][0], 1.0)
        self.assertAlmostEqual(out[0][0][0], 0.0)
        flat = solid(2, 2, (0.4, 0.4, 0.4))
        self.assertEqual(c.comp(flat, c.normalize()), flat)
        mapped = c.comp(img, c.map_value(offset=0.1, scale=2,
                                         use_max=True, max_value=1.0))
        self.assertAlmostEqual(mapped[0][0][0], 0.5)
        self.assertAlmostEqual(mapped[0][1][0], 1.0)
        post = c.comp([[[0.13, 0.51, 0.97]]], c.posterize(4))[0][0]
        self.assertEqual(post, [0.0, 2 / 3, 1.0])
        with self.assertRaises(ValueError):
            c.posterize(1)

    def test_convert_color_space_node(self):
        img = [[[0.18, 0.18, 0.18, 0.7]]]
        out = c.comp(img, c.convert_color_space())[0][0]
        self.assertAlmostEqual(out[0], 0.4614, places=3)  # linear->sRGB
        self.assertEqual(out[3], 0.7)
        back = c.comp([[[out[0]] * 3]],
                      c.convert_color_space("sRGB", "Linear Rec.709"))
        self.assertAlmostEqual(back[0][0][0], 0.18, places=6)
        with self.assertRaises(ValueError):
            c.convert_color_space("nope", "sRGB")

    def test_separate_combine_roundtrips(self):
        img = [[[0.8, 0.25, 0.15, 0.9], [0.1, 0.6, 0.9, 0.5]],
               [[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.25]]]
        for mode in ("rgba", "hsv", "hsl", "yuv", "yiq", "ycbcr"):
            channels = c.separate_channels(img, mode)
            back = c.combine_channels(channels, mode)
            for y in range(2):
                for x in range(2):
                    for i in range(3):
                        self.assertAlmostEqual(back[y][x][i],
                                               img[y][x][i], places=5,
                                               msg=f"{mode} {y},{x},{i}")
        # Edit one channel between separate and combine (the point).
        channels = c.separate_channels(img, "hsv")
        channels["s"] = solid(2, 2, (0.0, 0.0, 0.0))
        grey = c.combine_channels(channels, "hsv")
        self.assertAlmostEqual(grey[0][0][0], grey[0][0][1], places=6)
        with self.assertRaises(ValueError):
            c.separate_channels(img, "cmyk")
        with self.assertRaises(ValueError):
            c.combine_channels({"r": img, "zzz": img}, "rgba")
        scalar = c.combine_channels({"r": img, "g": 0.5, "b": 0.0,
                                     "a": 1.0}, "rgba")
        self.assertAlmostEqual(scalar[0][0][1], 0.5)

    @unittest.skipUnless(np is not None, "numpy not installed")
    def test_numpy_kind_preserved(self):
        img = np.array(green_screen())
        out = c.comp(img, [c.keying(), c.tone_map(),
                           c.hue_saturation_value(saturation=1.2)])
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (15, 15, 4))
        channels = c.separate_channels(img, "yuv")
        self.assertIsInstance(channels["y"], np.ndarray)
        self.assertIsInstance(c.combine_channels(channels, "yuv"),
                              np.ndarray)


class TestDepthIntegration(unittest.TestCase):
    def test_describe_and_pipeline_and_dict_specs(self):
        desc = c.describe()
        json.dumps(desc)  # serialisable
        for name in ("keying", "color_spill", "dilate_erode",
                     "hue_saturation_value", "bright_contrast", "gamma",
                     "invert", "tone_map", "normalize", "posterize",
                     "convert_color_space", "glare_types",
                     "denoise_depth", "separate_combine"):
            self.assertIn(name, desc["nodes"])
        img = green_screen()
        piped = c.Pipeline().keying().dilate_erode(-1) \
            .hue_saturation_value(saturation=1.1).tone_map()(img)
        chained = c.comp(img, [c.keying(), c.dilate_erode(-1),
                               c.hue_saturation_value(saturation=1.1),
                               c.tone_map()])
        self.assertEqual(piped, chained)
        via_dict = c.comp(img, [{"type": "keying"},
                                {"type": "posterize", "steps": 4}])
        self.assertEqual(len(via_dict[0][0]), 4)

    def test_full_comp_chain(self):
        """Key -> despill -> grade -> glare -> tonemap, one chain."""
        img = green_screen()
        img[7][7] = [2.0, 2.0, 2.0]                 # HDR highlight
        out = c.comp(img, [c.keying(edge_kernel_radius=1),
                           c.color_spill(channel="g"),
                           c.color_correction(
                               shadows={"saturation": 1.2}),
                           c.glare(glare_type="fog_glow", radius=3,
                                   threshold=0.8, strength=0.4),
                           c.tone_map()], clamp=True)
        self.assertEqual((len(out), len(out[0]), len(out[0][0])),
                         (15, 15, 4))
        self.assertAlmostEqual(out[0][0][3], 0.0)
        self.assertTrue(all(0.0 <= v <= 1.0
                            for row in out for px in row for v in px))


if __name__ == "__main__":
    unittest.main()
