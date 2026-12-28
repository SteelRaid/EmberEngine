"""Wave21 breadth8 tests: compositor / passes / color, 12 frozen rows.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL area 16
(Passes, Compositor, Color) at breadth 481; none flipped wave20/21
breadth1-3. Alpha over / keying closes 4/6 -> 6/6; Compositor
glare/bloom 2/6 -> 5/6, Color balance / grade 2/6 -> 5/6, Vignette
3/6 -> 4/6, Defocus 4/6 -> 5/6, Compositor pipeline 3/6 -> 4/6,
Color management 3/6 -> 4/6. Left unflipped in area: describe json
complete + node to_dict (pipeline), glare threshold, color balance
params, film grain, sharpen, max blur, look contrast, white balance.
Run: python3 -m unittest tests.test_wave21_breadth8  (from ashen_easy/)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import compositor as c              # noqa: E402
from ashen_easy.textures import (linear_to_srgb,    # noqa: E402
                                 srgb_to_linear)


def solid(h, w, px):
    return [[list(px) for _ in range(w)] for _ in range(h)]


def centre_bright(h=15, w=15):
    img = solid(h, w, (0.0, 0.0, 0.0))
    img[h // 2][w // 2] = [1.0, 1.0, 1.0]
    return img


class TestWave21Breadth8(unittest.TestCase):
    def test_wave21_dark_no_glow(self):
        # Compositor glare/bloom: dark no glow (below threshold)
        out = c.comp(solid(9, 9, (0.2, 0.2, 0.2)),
                     c.glare(strength=1.0, radius=4, threshold=0.6,
                             soft_knee=0.1))
        self.assertTrue(all(abs(v - 0.2) < 1e-9
                            for row in out for px in row for v in px))
        # control: same node on a bright centre DOES glow into neighbours
        glow = c.comp(centre_bright(9, 9),
                      c.glare(strength=1.0, radius=4, threshold=0.6))
        self.assertGreater(glow[4][6][0], 0.0)

    def test_wave21_glare_strength_zero_identity(self):
        # Compositor glare/bloom: strength zero identity
        img = centre_bright()
        self.assertEqual(c.comp(img, c.glare(strength=0)), img)
        self.assertEqual(c.comp(img, c.bloom(strength=0.0, radius=5,
                                             threshold=0.0)), img)
        # control: strength 1 changes neighbours, add exceeds screen
        screen = c.comp(img, c.glare(strength=1, radius=3, threshold=0.5))
        add = c.comp(img, c.glare(strength=1, radius=3, threshold=0.5,
                                  mode="add"))
        self.assertGreater(screen[7][9][0], 0.0)
        self.assertGreater(add[7][7][0], screen[7][7][0])

    def test_wave21_tint_alpha_preserved(self):
        # Compositor glare/bloom: tint alpha preserved
        out = c.comp(solid(9, 9, (1.0, 1.0, 1.0, 0.25)),
                     c.bloom(strength=0.5, radius=2, threshold=0.5,
                             tint=(1, 0, 0), mode="add"))
        self.assertGreater(out[4][4][0], out[4][4][1])   # red tint wins
        self.assertGreater(out[4][4][0], 1.0)            # add mode blooms
        self.assertTrue(all(px[3] == 0.25 for row in out for px in row))

    def test_wave21_lift_gamma_gain(self):
        # Color balance / grade: lift gamma gain
        img = solid(2, 2, (0.25, 0.25, 0.25))
        self.assertAlmostEqual(
            c.comp(img, c.color_balance(lift=0.1))[0][0][0], 0.35)
        self.assertAlmostEqual(
            c.comp(img, c.color_balance(gain=(2, 1, 0.5)))[0][0],
            [0.5, 0.25, 0.125])
        self.assertAlmostEqual(
            c.comp(img, c.color_balance(gamma=2.0))[0][0][0], 0.5)
        ends = c.comp([[(0.0, 1.0, 0.5)]], c.color_balance(gamma=2.0))[0][0]
        self.assertEqual(ends[:2], [0.0, 1.0])           # endpoints pinned

    def test_wave21_contrast_control(self):
        # Color balance / grade: contrast control
        flat = c.comp(solid(2, 2, (0.9, 0.1, 0.1)),
                      c.color_balance(contrast=0))[0][0]
        self.assertEqual(flat, [0.5, 0.5, 0.5])          # contrast 0 = grey
        img = [[(0.25, 0.5, 0.75)]]
        self.assertEqual(c.comp(img, c.color_balance(contrast=1))[0][0],
                         [0.25, 0.5, 0.75])               # contrast 1 = id
        steep = c.comp(img, c.color_balance(contrast=2))[0][0]
        self.assertEqual(steep, [0.0, 0.5, 1.0])         # pivot 0.5, steep

    def test_wave21_unknown_preset_choices(self):
        # Color balance / grade: unknown preset choices
        with self.assertRaises(ValueError) as cm:
            c.comp(solid(2, 2, (0, 0, 0)), "blockbuster")
        msg = str(cm.exception)
        self.assertIn("blockbuster", msg)
        for name in c.list_presets():
            self.assertIn(name, msg)                      # choices listed
        with self.assertRaisesRegex(ValueError, "glare"):
            c.comp(solid(2, 2, (0, 0, 0)), [{"type": "lens_flare"}])
        with self.assertRaises(ValueError):
            c.comp(solid(2, 2, (0, 0, 0)), [{"type": "glare", "bogus": 1}])

    def test_wave21_vignette_strength_zero(self):
        # Vignette / lens effects: vignette strength zero
        img = solid(5, 5, (0.5, 0.25, 0.75, 0.7))
        self.assertEqual(c.comp(img, c.vignette(strength=0)), img)
        # control: strength 0.8 darkens corners, centre + alpha untouched
        out = c.comp(solid(21, 21, (0.8, 0.8, 0.8, 0.7)),
                     c.vignette(strength=0.8))
        self.assertAlmostEqual(out[10][10][0], 0.8, places=6)
        self.assertLess(out[0][0][0], 0.3)
        self.assertTrue(all(px[3] == 0.7 for row in out for px in row))

    def test_wave21_bad_depth_rejected(self):
        # Defocus compositor: bad depth rejected
        checker = [[[1.0] * 3 if (x + y) % 2 else [0.0] * 3
                    for x in range(8)] for y in range(8)]
        with self.assertRaises(ValueError):               # wrong shape
            c.comp(checker, c.defocus(depth=[[0.0]]))
        with self.assertRaises(ValueError):               # bad focus_range
            c.defocus(focus_range=0)
        # control: matching depth runs, focus plane stays sharp
        depth = [[0.0 if x < 4 else 10.0 for x in range(8)]
                 for _ in range(8)]
        out = c.comp(checker, c.defocus(radius=2, depth=depth, focus=0,
                                        focus_range=2))
        self.assertEqual(out[4][1], checker[4][1])
        self.assertNotEqual(out[4][6], checker[4][6])

    def test_wave21_offset_clips(self):
        # Alpha over / keying: offset clips
        bg = solid(5, 5, (0.0, 0.0, 0.0))
        out = c.alpha_over(solid(3, 3, (1, 1, 1)), bg, offset=(3, -1))
        self.assertEqual(len(out[0][0]), 3)              # rgb stays rgb
        self.assertEqual(out[0][4], [1.0, 1.0, 1.0])     # clipped fg lands
        self.assertEqual(out[0][2], [0.0, 0.0, 0.0])     # outside fg: bg
        self.assertEqual(out[4][4], [0.0, 0.0, 0.0])
        fully_off = c.alpha_over(solid(2, 2, (1, 1, 1, 1)), bg,
                                 offset=(99, 0))
        self.assertEqual(fully_off[0][0], [0.0, 0.0, 0.0, 1.0])

    def test_wave21_premultiplied_background(self):
        # Alpha over / keying: premultiplied background
        bg = solid(2, 2, (0.0, 0.0, 0.0, 0.0))           # transparent bg
        # premultiplied red at a=0.5 stores rgb=0.5; un-premultiplies to 1
        out = c.alpha_over(solid(2, 2, (0.5, 0, 0, 0.5)), bg,
                           premultiplied=True)
        self.assertEqual(out[0][0], [1.0, 0.0, 0.0, 0.5])
        straight = c.alpha_over(solid(2, 2, (0.5, 0, 0, 0.5)), bg)
        self.assertEqual(straight[0][0], [0.5, 0.0, 0.0, 0.5])

    def test_wave21_dict_node_specs(self):
        # Compositor pipeline code: dict node specs
        img = centre_bright()
        a = c.comp(img, [{"type": "glare", "strength": 0.6, "radius": 3},
                         {"vignette": {"strength": 0.4}}, "clean"])
        b = c.comp(img, [c.glare(strength=0.6, radius=3),
                         c.vignette(strength=0.4)])
        self.assertEqual(a, b)                            # dict == nodes
        self.assertNotEqual(a, img)                       # and it ran
        node = c.parse_node({"type": "glare", "strength": 0.6})
        self.assertIsInstance(node, c.Glare)

    def test_wave21_srgb_linear_convert(self):
        # Color management: srgb linear convert
        self.assertAlmostEqual(srgb_to_linear(0.5), 0.2140, places=3)
        self.assertAlmostEqual(srgb_to_linear(128 / 255), 0.2158605,
                               places=6)                 # known sRGB value
        self.assertEqual((srgb_to_linear(0.0), srgb_to_linear(1.0)),
                         (0.0, 1.0))
        for v in (0.0, 0.02, 0.25, 0.75, 1.0):           # roundtrip exact
            self.assertAlmostEqual(linear_to_srgb(srgb_to_linear(v)), v,
                                   places=6)
        self.assertEqual(len(srgb_to_linear((0.5, 0.5, 0.5))), 3)


if __name__ == "__main__":
    unittest.main()
