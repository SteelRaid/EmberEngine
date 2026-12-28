"""Tests for contrib/ashen_easy/color_management.py (stdlib unittest).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_color_management.py -v
"""

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
import color_management as cm  # noqa: E402


class TestTransfers(unittest.TestCase):
    def test_srgb_exact_known_values(self):
        self.assertAlmostEqual(cm.srgb_to_linear(0.5), 0.21404114, places=7)
        self.assertAlmostEqual(cm.linear_to_srgb(0.18), 0.46135613, places=7)
        self.assertEqual(cm.srgb_to_linear(0.0), 0.0)
        self.assertAlmostEqual(cm.linear_to_srgb(1.0), 1.0, places=9)

    def test_transfer_roundtrips(self):
        for enc, dec in ((cm.linear_to_srgb, cm.srgb_to_linear),
                         (cm.linear_to_rec709, cm.rec709_to_linear),
                         (cm.linear_to_pq, cm.pq_to_linear),
                         (cm.linear_to_hlg, cm.hlg_to_linear),
                         (cm.filmic_log_encode, cm.filmic_log_decode),
                         (cm.logc3_encode, cm.logc3_decode),
                         (cm.acescct_encode, cm.acescct_decode)):
            for v in (0.001, 0.01, 0.18, 0.5, 1.0):
                self.assertAlmostEqual(dec(enc(v)), v, places=6,
                                       msg=f"{enc.__name__} {v}")

    def test_pq_known_1000_nits(self):
        # linear 0.1 of 10000-nit peak == 1000 nits -> PQ ~0.7518.
        self.assertAlmostEqual(cm.linear_to_pq(0.1), 0.7518, places=3)
        self.assertAlmostEqual(cm.linear_to_pq(1.0), 1.0, places=6)

    def test_logc3_mid_grey(self):
        self.assertAlmostEqual(cm.logc3_encode(0.18), 0.391, places=3)

    def test_filmic_log_mid_grey_and_range(self):
        self.assertAlmostEqual(cm.filmic_log_encode(0.18), 0.606, places=3)
        self.assertEqual(cm.filmic_log_encode(0.0), 0.0)
        self.assertEqual(cm.filmic_log_encode(10 ** 6), 1.0)

    def test_alpha_passthrough(self):
        out = cm.linear_to_srgb((0.18, 0.18, 0.18, 0.25))
        self.assertEqual(out[3], 0.25)
        self.assertEqual(len(out), 4)


class TestSpaces(unittest.TestCase):
    def test_catalogue_and_aliases(self):
        self.assertIn("ACEScg", cm.list_color_spaces())
        self.assertEqual(cm.get_color_space("aces-cg").name, "ACEScg")
        self.assertEqual(cm.get_color_space("linear").name,
                         "Linear Rec.709")
        with self.assertRaises(ValueError):
            cm.get_color_space("Kodak Vision3")

    def test_white_maps_to_white_point(self):
        m = cm.rgb_to_xyz_matrix("Linear Rec.709")
        xyz = tuple(sum(m[i][j] for j in range(3)) for i in range(3))
        self.assertAlmostEqual(xyz[1], 1.0, places=9)
        self.assertAlmostEqual(xyz[0] / sum(xyz), 0.3127, places=4)
        self.assertAlmostEqual(xyz[1] / sum(xyz), 0.3290, places=4)

    def test_neutral_grey_stays_neutral_across_whites(self):
        # ACES AP1 (~D60) -> sRGB (D65): Bradford keeps grey neutral.
        out = cm.convert((0.18, 0.18, 0.18), "ACEScg", "sRGB")
        self.assertAlmostEqual(out[0], out[1], places=9)
        self.assertAlmostEqual(out[1], out[2], places=9)
        self.assertAlmostEqual(out[0], cm.linear_to_srgb(0.18), places=6)

    def test_roundtrip_all_spaces(self):
        px = (0.30, 0.20, 0.10)
        for space in cm.COLOR_SPACES:
            if space == "Non-Color":
                continue
            there = cm.convert(px, "Linear Rec.709", space)
            back = cm.convert(there, space, "Linear Rec.709")
            for a, b in zip(px, back):
                self.assertAlmostEqual(a, b, places=5, msg=space)

    def test_out_of_gamut_not_clamped_in_linear(self):
        out = cm.convert((1.0, 0.0, 0.0),
                         "Linear Rec.2020", "Linear Rec.709")
        self.assertGreater(out[0], 1.6)
        self.assertLess(out[1], 0.0)  # negative kept, not clipped

    def test_non_color_identity_and_same_space(self):
        self.assertEqual(cm.convert((5.0, -1.0, 0.5),
                                    "Non-Color", "sRGB"), (5.0, -1.0, 0.5))
        self.assertEqual(cm.convert((0.2, 0.3, 0.4), "sRGB", "sRGB"),
                         (0.2, 0.3, 0.4))

    def test_chromatic_adaptation_identity_and_methods(self):
        ident = cm.chromatic_adaptation_matrix((0.3127, 0.3290),
                                               (0.3127, 0.3290))
        self.assertEqual(ident[0][0], 1.0)
        for method in ("bradford", "von-kries", "cat02"):
            m = cm.chromatic_adaptation_matrix((0.32168, 0.33767),
                                               (0.3127, 0.3290), method)
            self.assertEqual(len(m), 3)
        with self.assertRaises(ValueError):
            cm.chromatic_adaptation_matrix((0.3, 0.3), (0.31, 0.33),
                                           "magic")


class TestExposureGamma(unittest.TestCase):
    def test_exposure_stops(self):
        self.assertEqual(cm.apply_exposure((0.18, 0.09, 0.0), 1.0),
                         (0.36, 0.18, 0.0))
        self.assertEqual(cm.apply_exposure((0.18, 0.18, 0.18), -2.0),
                         (0.045, 0.045, 0.045))

    def test_camera_gain(self):
        self.assertAlmostEqual(
            cm.camera_exposure_gain(shutter_s=1 / 25), 2.0)
        self.assertAlmostEqual(
            cm.camera_exposure_gain(aperture=4.0, ref_aperture=2.828427),
            0.5, places=5)
        self.assertAlmostEqual(cm.camera_exposure_gain(iso=400), 4.0)
        with self.assertRaises(ValueError):
            cm.camera_exposure_gain(aperture=0)

    def test_gamma(self):
        self.assertAlmostEqual(cm.apply_gamma((0.25, 0.25, 0.25), 2.0)[0],
                               0.5)
        with self.assertRaises(ValueError):
            cm.apply_gamma((0.5, 0.5, 0.5), 0)


class TestViews(unittest.TestCase):
    def test_agx_filmic_mid_grey(self):
        self.assertAlmostEqual(cm.agx((0.18,) * 3)[0], 0.497, places=2)
        self.assertAlmostEqual(cm.filmic((0.18,) * 3)[0], 0.50, places=6)
        self.assertAlmostEqual(
            cm.view_transform((0.18,) * 3, "Standard")[0],
            cm.linear_to_srgb(0.18), places=9)

    def test_views_monotonic_and_bounded(self):
        ramp = [0.0, 0.001, 0.01, 0.05, 0.18, 0.5, 1, 2, 8, 64, 1000]
        for view in ("AgX", "Filmic", "Standard", "ACES", "Reinhard"):
            vals = [cm.view_transform((v, v, v), view)[0] for v in ramp]
            self.assertTrue(all(b >= a for a, b in zip(vals, vals[1:])),
                            msg=f"{view} {vals}")
            self.assertTrue(all(0.0 <= v <= 1.0 for v in vals), msg=view)
            self.assertEqual(vals[0], 0.0, msg=view)

    def test_agx_highlight_desaturates(self):
        # Saturated red 64x: AgX channels converge (no hue clip),
        # Standard stays clipped pure red.
        agx = cm.agx((64.0, 0.0, 0.0))
        std = cm.view_transform((64.0, 0.0, 0.0), "Standard")
        self.assertGreater(agx[1], 0.7)
        self.assertLess(agx[0] - agx[1], 0.3)
        self.assertEqual(std, (1.0, 0.0, 0.0))

    def test_exposure_before_view_equivalence(self):
        px = (0.4, 0.1, 0.05)
        self.assertEqual(cm.view_transform(px, "AgX", exposure=1.0),
                         cm.view_transform(tuple(c * 2 for c in px), "AgX"))

    def test_looks_contrast_ordering(self):
        dark, bright = (0.01,) * 3, (2.0,) * 3
        for fn in (cm.agx, cm.filmic):
            self.assertLess(fn(dark, "Very High Contrast")[0],
                            fn(dark, "Very Low Contrast")[0])
            self.assertGreater(fn(bright, "Very High Contrast")[0],
                               fn(bright, "Very Low Contrast")[0])
            # Mid-grey anchor: Filmic exact, AgX near.
            self.assertAlmostEqual(fn((0.18,) * 3,
                                      "Very High Contrast")[0],
                                   fn((0.18,) * 3)[0], delta=0.02)

    def test_punchy_and_greyscale(self):
        px = (0.5, 0.18, 0.05)
        base, punchy = cm.filmic(px), cm.filmic(px, "Punchy")
        self.assertGreater(punchy[0] - punchy[2], base[0] - base[2])
        grey = cm.agx(px, "Greyscale")
        self.assertEqual(grey[0], grey[1])
        self.assertEqual(grey[1], grey[2])

    def test_standard_contrast_look_not_ignored(self):
        px = (0.01, 0.01, 0.01)
        self.assertLess(
            cm.view_transform(px, "Standard",
                              look="Very High Contrast")[0],
            cm.view_transform(px, "Standard")[0])

    def test_false_color(self):
        self.assertEqual(cm.false_color((0.18,) * 3), (0.2, 0.9, 0.2))
        self.assertEqual(cm.false_color((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))
        hot = cm.false_color((0.18 * 32,) * 3)  # +5 EV: clipped white
        self.assertEqual(hot, (1.0, 1.0, 1.0))
        cold = cm.false_color((0.18 / 64,) * 3)  # -6 EV: deep blue
        self.assertEqual(cold, (0.0, 0.0, 0.5))

    def test_raw_passthrough_and_displays(self):
        self.assertEqual(cm.view_transform((4.0, -0.5, 0.2), "Raw",
                                           display="None"),
                         (4.0, -0.5, 0.2))
        p3 = cm.view_transform((0.18,) * 3, "AgX", display="Display P3")
        # AgX inset row sums are ~1.0001, so grey is neutral to ~1e-4.
        self.assertAlmostEqual(p3[0], p3[1], places=3)
        pq = cm.view_transform((0.18,) * 3, "AgX", display="Rec.2020 PQ")
        self.assertTrue(all(0.0 <= c <= 1.0 for c in pq))
        xyz = cm.view_transform((0.18,) * 3, "Standard", display="XYZ")
        self.assertAlmostEqual(xyz[1], 0.18, places=6)

    def test_working_space_input(self):
        # Same grey authored in ACEScg renders like Rec.709 grey.
        a = cm.view_transform((0.18,) * 3, "AgX", input_space="ACEScg")
        b = cm.view_transform((0.18,) * 3, "AgX")
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=6)

    def test_errors(self):
        for bad in (lambda: cm.view_transform((0.1, 0.2), "AgX"),
                    lambda: cm.view_transform((0.1,) * 3, "Kodachrome"),
                    lambda: cm.view_transform((0.1,) * 3, "AgX",
                                              look="Sparkly"),
                    lambda: cm.view_transform((0.1,) * 3, "AgX",
                                              display="CRT"),
                    lambda: cm.agx((math.inf, 0, 0))):
            with self.assertRaises(ValueError):
                bad()

    def test_image_no_mutation_alpha(self):
        img = [[(0.18, 0.18, 0.18, 0.5), (4.0, 0.2, 0.05, 1.0)]]
        before = copy.deepcopy(img)
        out = cm.apply_to_image(img, "Filmic", exposure=1.0)
        self.assertEqual(img, before)
        self.assertEqual(out[0][0][3], 0.5)
        self.assertEqual((len(out), len(out[0])), (1, 2))


class TestCDL(unittest.TestCase):
    def test_apply_known(self):
        cdl = cm.CDL(slope=2.0, offset=0.0, power=1.0, saturation=1.0)
        self.assertEqual(cdl.apply((0.25, 0.1, 0.0)), (0.5, 0.2, 0.0))
        grey = cm.CDL(saturation=0.0).apply((1.0, 0.0, 0.0))
        self.assertAlmostEqual(grey[0], 0.2126, places=9)
        self.assertEqual(grey[0], grey[1])

    def test_cc_ccc_roundtrip(self):
        cdl = cm.CDL(slope=(1.1, 1.0, 0.9), offset=0.01, power=1.2,
                     saturation=0.85, id="shot_010")
        back = cm.cdl_from_cc(cm.cdl_to_cc(cdl))
        self.assertEqual(back.id, "shot_010")
        self.assertAlmostEqual(back.slope[0], 1.1)
        self.assertAlmostEqual(back.saturation, 0.85)
        many = cm.cdls_from_ccc(cm.cdls_to_ccc([cdl, cm.CDL(id="b")]))
        self.assertEqual([c.id for c in many], ["shot_010", "b"])
        with self.assertRaises(ValueError):
            cm.cdl_from_cc("<notcdl/>")


class TestSettingsAndOCIO(unittest.TestCase):
    def test_settings_and_save_as(self):
        s = cm.ColorManagementSettings(view="Filmic", look="Punchy",
                                       exposure=0.5)
        self.assertEqual(s.apply((0.18,) * 3),
                         cm.view_transform((0.18,) * 3, "Filmic",
                                           look="Punchy", exposure=0.5))
        exr = cm.save_as_plan("exr", s)
        self.assertFalse(exr["bake_display_transform"])
        self.assertEqual(exr["view_transform"], "Raw")
        png = cm.save_as_plan(".png", s)
        self.assertTrue(png["bake_display_transform"])
        self.assertEqual(png["view_transform"], "Filmic")
        with self.assertRaises(ValueError):
            cm.save_as_plan("dng", s)

    def test_ocio_export_and_parse_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = cm.export_ocio_config(tmp)
            for path in (paths["config"], paths["agx_lut"],
                         paths["filmic_lut"]):
                self.assertTrue(Path(path).is_file(), path)
            lut = Path(paths["agx_lut"]).read_text().splitlines()
            self.assertIn("Length 1024", lut)
            values = [float(x) for x in lut[5:-1]]
            self.assertEqual(len(values), 1024)
            self.assertTrue(all(b >= a - 1e-9
                                for a, b in zip(values, values[1:])))
            parsed = cm.parse_ocio_config(paths["config"])
            self.assertEqual(parsed["version"], "2.1")
            self.assertIn("ACEScg", parsed["colorspaces"])
            self.assertIn("AgX", parsed["view_transforms"])
            self.assertIn("Filmic", parsed["views"])
            self.assertIn("sRGB", parsed["displays"])
            self.assertEqual(parsed["roles"]["scene_linear"],
                             "Linear Rec.709")

    def test_parse_rejects_non_ocio(self):
        with self.assertRaises(ValueError):
            cm.parse_ocio_config("hello world")

    def test_describe_json(self):
        text = json.dumps(cm.describe())
        self.assertIn("AgX", text)
        self.assertIn("honest_limits", text)



class TestDepthRound2(unittest.TestCase):
    """OCIO/AgX/Filmic depth: LUTs, inverse views, out-of-gamut."""

    def test_negative_out_of_gamut_mirrored_not_clamped(self):
        # Rec.2020 red is out of sRGB gamut: negative channels survive
        # the sRGB encode and the round-trip is exact.
        there = cm.convert((1.0, 0.0, 0.0), "Linear Rec.2020", "sRGB")
        self.assertLess(there[1], 0.0)
        back = cm.convert(there, "sRGB", "Linear Rec.2020")
        for a, b in zip((1.0, 0.0, 0.0), back):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(cm.linear_to_srgb(-0.01), -0.1292, places=9)
        self.assertAlmostEqual(cm.pq_to_linear(cm.linear_to_pq(-0.1)),
                               -0.1, places=9)

    def test_rec1886_and_xyz_e_spaces(self):
        self.assertAlmostEqual(
            cm.convert((0.5,) * 3, "Rec.1886", "Linear Rec.709")[0],
            0.5 ** 2.4, places=9)
        # E white -> D65 XYZ: Bradford adapts, grey stays ~neutral in 709.
        out = cm.convert((0.18,) * 3, "Linear CIE-XYZ E",
                         "Linear Rec.709")
        self.assertAlmostEqual(out[0], out[1], delta=0.02)
        back = cm.convert(out, "Linear Rec.709", "Linear CIE-XYZ E")
        for a in back:
            self.assertAlmostEqual(a, 0.18, places=6)

    def test_raw_display_no_srgb_decode(self):
        # Raw is scene-linear: display conversion must not sRGB-decode.
        self.assertEqual(
            cm.view_transform((0.18,) * 3, "Raw", display="Rec.2020 PQ"),
            cm.convert((0.18,) * 3, "Linear Rec.709", "Rec.2020 PQ"))

    def test_filmic_centre_cached(self):
        cm.filmic((0.18,) * 3, "Punchy")
        cm.filmic((0.18,) * 3, "High Contrast")
        # One cached centre per contrast k actually used, not per pixel.
        self.assertLessEqual(len(cm._FILMIC_CENTRE_CACHE), 8)

    def test_spi1d_and_cube_lut_apply(self):
        lut = cm.parse_lut("Version 1\nFrom 0 1\nLength 3\n"
                           "Components 1\n{\n0\n0.25\n1\n}\n")
        self.assertEqual(cm.apply_lut((0.5, 0.0, 1.0, 0.7), lut),
                         (0.25, 0.0, 1.0, 0.7))
        cube = cm.parse_lut(cm.cube_lut_text("AgX", size=33,
                                             domain_max=4.0))
        self.assertEqual((cube["kind"], cube["size"]), ("3d", 33))
        for px in [(0.18,) * 3, (1.0, 0.2, 0.05), (0.01, 0.1, 1.0)]:
            for a, b in zip(cm.apply_lut(px, cube), cm.agx(px)):
                self.assertAlmostEqual(a, b, delta=0.03)  # trilinear, domain 4
        with self.assertRaises(ValueError):
            cm.parse_lut("LUT_3D_SIZE 2\n0 0 0\n")
        with self.assertRaises(ValueError):
            cm.apply_lut((0.1,) * 3, {"kind": "nope"})

    def test_inverse_view_roundtrips(self):
        for view in ("AgX", "Filmic", "Standard", "ACES", "Reinhard"):
            for px in [(0.18,) * 3, (4.0, 0.2, 0.05), (0.01, 0.5, 2.0)]:
                if view == "Standard" and max(px) > 1:
                    continue  # clipped by definition
                back = cm.inverse_view_transform(
                    cm.view_transform(px, view), view)
                for a, b in zip(px, back):
                    self.assertAlmostEqual(a, b, delta=1e-4,
                                           msg=f"{view} {px}")
        # Exposure and contrast look invert too.
        px = (0.4, 0.1, 0.05)
        back = cm.inverse_view_transform(
            cm.view_transform(px, "AgX", exposure=1.0,
                              look="High Contrast"),
            "AgX", exposure=1.0, look="High Contrast")
        for a, b in zip(px, back):
            self.assertAlmostEqual(a, b, delta=1e-4)
        with self.assertRaises(ValueError):
            cm.inverse_view_transform((0.5,) * 3, "AgX", look="Punchy")
        with self.assertRaises(ValueError):
            cm.inverse_view_transform((0.5,) * 3, "False Color")

    def test_ocio_export_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = cm.export_ocio_config(tmp)
            self.assertEqual(paths["displays"],
                             ["sRGB", "Rec.709", "Display P3",
                              "Rec.2020 PQ", "XYZ"])
            self.assertEqual(len(paths["luts"]), 21)
            text = Path(paths["config"]).read_text()
            for needle in ("default: Linear Rec.709", "file_rules:",
                           "ExponentWithLinearTransform",
                           "CURVE - ST-2084_to_LINEAR",
                           "LogAffineTransform",
                           "from_display_reference",
                           "AgX (Punchy)", "Filmic (Very High Contrast)"):
                self.assertIn(needle, text)
            parsed = cm.parse_ocio_config(paths["config"])
            self.assertEqual(parsed["displays"], paths["displays"])
            self.assertIn("EXR", parsed["file_rules"])
            self.assertIn("Rec.1886", parsed["colorspaces"])


try:
    import PyOpenColorIO as _ocio
except ImportError:  # optional verification only; module is stdlib
    _ocio = None


@unittest.skipUnless(_ocio, "PyOpenColorIO not installed (optional)")
class TestOCIORealProcessor(unittest.TestCase):
    """Exported config must load in real OCIO and match the Python."""

    PX = [(0.18,) * 3, (4.0, 0.2, 0.05), (0.01, 0.5, 2.0),
          (0.0, 0.0, 0.0), (64.0, 0.0, 0.0), (0.001,) * 3]

    def test_views_displays_looks_match_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = cm.export_ocio_config(tmp)
            cfg = _ocio.Config.CreateFromFile(paths["config"])
            for display in paths["displays"]:
                for view in paths["views"]:
                    if (display, view) == ("Rec.709", "Raw"):
                        continue  # decode LUT clamps HDR encode; noted
                    cpu = cfg.getProcessor(
                        "Linear Rec.709", display, view,
                        _ocio.TRANSFORM_DIR_FORWARD
                    ).getDefaultCPUProcessor()
                    for px in self.PX:
                        got = cpu.applyRGB(list(px))
                        want = cm.view_transform(px, view,
                                                 display=display)
                        for a, b in zip(got, want):
                            self.assertAlmostEqual(
                                a, b, delta=5e-5,
                                msg=f"{display}/{view} {px}")
            for view in ("AgX", "Filmic"):
                for look in cm.LOOKS[1:]:
                    cpu = cfg.getProcessor(
                        "Linear Rec.709", "sRGB", f"{view} ({look})",
                        _ocio.TRANSFORM_DIR_FORWARD
                    ).getDefaultCPUProcessor()
                    for px in self.PX:
                        got = cpu.applyRGB(list(px))
                        want = cm.view_transform(px, view, look=look)
                        for a, b in zip(got, want):
                            self.assertAlmostEqual(a, b, delta=5e-5)

    def test_colorspace_conversions_match_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = cm.export_ocio_config(tmp)
            cfg = _ocio.Config.CreateFromFile(paths["config"])
            for src in cm.COLOR_SPACES:
                if src == "Non-Color":
                    continue
                for dst in ("Linear Rec.709", "sRGB", "ACEScg",
                            "Rec.2020 PQ"):
                    cpu = cfg.getProcessor(src, dst) \
                        .getDefaultCPUProcessor()
                    for px in [(0.5, 0.2, 0.1), (0.18,) * 3]:
                        got = cpu.applyRGB(list(px))
                        want = cm.convert(px, src, dst)
                        for a, b in zip(got, want):
                            self.assertAlmostEqual(
                                a, b, delta=2e-3, msg=f"{src}->{dst}")


if __name__ == "__main__":
    unittest.main()
