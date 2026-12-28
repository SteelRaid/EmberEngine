"""Real glyph extrusion: font parsing, holes, bevel, layout, scene wiring."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashen_easy.text3d import (  # noqa: E402
    TextError, find_font, load_font, text_mesh, text_object,
)


class FontParse(unittest.TestCase):
    def test_default_font_loads_with_metrics(self):
        f = load_font()
        self.assertGreater(f.num_glyphs, 100)
        self.assertGreater(f.units_per_em, 0)
        self.assertTrue(0.5 < f.cap_height < 0.9)
        self.assertTrue(f.family)

    def test_advances_are_real_font_metrics(self):
        f = load_font()
        self.assertLess(f.glyph("i")[0], f.glyph("W")[0])
        self.assertGreater(f.glyph(" ")[0], 0)
        self.assertEqual(f.glyph(" ")[1], [])          # space: no outline

    def test_composite_glyph_resolves(self):
        f = load_font()
        _adv, contours, _gid, missing = f.glyph("é")   # e + acute composite
        self.assertFalse(missing)
        self.assertGreaterEqual(len(contours), 2)

    def test_find_font_by_name_and_bad_name(self):
        self.assertTrue(find_font("DejaVuSans-Bold").is_file())
        with self.assertRaises(TextError):
            find_font("NoSuchFontXYZ123")


class Extrusion(unittest.TestCase):
    def test_word_is_real_glyphs_not_slab(self):
        t = text_object("ASHEN", size=1.4, depth=0.35, bevel=0.03)
        self.assertGreater(t.mesh.face_count, 500)
        self.assertGreater(t.mesh.signed_volume(), 0)
        (x0, y0, z0), (x1, y1, z1) = t.bounds()
        self.assertAlmostEqual(y1 - y0, 0.35 + 2 * 0.03, places=6)
        self.assertAlmostEqual(z1 - z0, t.info["cap_height"], delta=0.15)
        self.assertEqual(sum(len(v) for v in t.mesh.groups.values()),
                         t.mesh.face_count)
        self.assertEqual(set(t.mesh.groups),
                         {"front", "back", "side", "bevel"})

    def test_hole_is_a_real_hole(self):
        # O: cap area must be far below its bounding box (counter empty),
        # and volume ~= cap area * depth.
        t = text_object("O", size=1.0, depth=0.4)
        (x0, _y0, z0), (x1, _y1, z1) = t.bounds()
        bbox_area = (x1 - x0) * (z1 - z0)
        self.assertLess(t.mesh.signed_volume() / 0.4, 0.75 * bbox_area)
        self.assertGreater(t.mesh.signed_volume(), 0)

    def test_multi_hole_and_multi_contour_glyphs(self):
        for ch in "B8%i:;j=@":
            t = text_object(ch, size=1.0, depth=0.3, bevel=0.02)
            self.assertGreater(t.mesh.signed_volume(), 0, ch)

    def test_bevel_expands_outline_and_depth(self):
        plain = text_object("H", size=1.0, depth=0.3)
        bev = text_object("H", size=1.0, depth=0.3, bevel=0.04)
        self.assertGreater(bev.width, plain.width)
        self.assertGreater(bev.mesh.face_count, plain.mesh.face_count)

    def test_per_glyph_meshes(self):
        t = text_object("Hi there", size=1.0, depth=0.2)
        self.assertEqual(len(t.glyphs), 8)
        self.assertIsNone(t.glyphs[2]["mesh"])         # space
        for g in t.glyphs:
            if g["mesh"] is not None:
                self.assertGreater(g["mesh"].signed_volume(), 0)

    def test_uvs_present_and_bounded(self):
        t = text_object("ASHEN", size=1.0, depth=0.2)
        self.assertEqual(len(t.mesh.uvs), t.mesh.vertex_count)
        for u, v in t.mesh.uvs:
            self.assertTrue(-0.1 <= u <= 1.1 and -0.1 <= v <= 1.1)


class Layout(unittest.TestCase):
    def test_align_left_center_right(self):
        left = text_object("HI", size=1, depth=0.2, align="left", at=(2, 0, 0))
        right = text_object("HI", size=1, depth=0.2, align="right", at=(2, 0, 0))
        centre = text_object("HI", size=1, depth=0.2, at=(2, 0, 0))
        self.assertAlmostEqual(left.bounds()[0][0], 2, delta=0.15)  # +side bearing
        self.assertAlmostEqual(right.bounds()[1][0], 2, delta=0.15)
        mid = sum(b[0] for b in centre.bounds()) / 2
        self.assertAlmostEqual(mid, 2, delta=0.05)

    def test_multiline_and_spacing(self):
        one = text_object("AB", size=1, depth=0.2)
        two = text_object("AB\nCD", size=1, depth=0.2)
        self.assertGreater(two.height, one.height * 1.8)
        spaced = text_object("AB", size=1, depth=0.2, letter_spacing=0.5)
        self.assertGreater(spaced.width, one.width + 0.4)

    def test_shear_slants(self):
        plain = text_object("H", size=1, depth=0.2)
        slanted = text_object("H", size=1, depth=0.2, shear=0.3)
        self.assertGreater(slanted.width, plain.width + 0.1)

    def test_missing_glyph_modes(self):
        t = text_object("A\U0010FFFF", size=1, depth=0.2)   # unassigned: .notdef
        self.assertIn("\U0010FFFF", t.info["missing"])
        with self.assertRaises(TextError):
            text_object("A\U0010FFFF", size=1, depth=0.2, missing="error")
        skipped = text_object("A\U0010FFFF", size=1, depth=0.2,
                              missing="skip")
        self.assertLess(skipped.width, t.width)

    def test_bad_input_errors_explain_fix(self):
        for kwargs in ({"text": ""}, {"text": "HI", "size": 0},
                       {"text": "HI", "depth": -1},
                       {"text": "HI", "align": "centre"},
                       {"text": "HI", "bevel": 9}):
            with self.assertRaises(TextError, msg=str(kwargs)):
                text_object(**kwargs)


class Integration(unittest.TestCase):
    def test_scene_shape_text_and_check(self):
        from ashen_easy import EasyScene, check, make_scene
        spec = {"items": [{"shape": "text", "text": "ASHEN", "size": 1.4,
                           "depth": 0.35, "bevel": 0.03, "color": "gold",
                           "at": [0, 0, 0.2]}]}
        self.assertTrue(check(spec)["ok"], check(spec))
        scene, _cam = make_scene(spec["items"], camera="front")
        self.assertEqual(len(scene.objects), 2)        # ground + text
        sc = EasyScene().text("O8%", size=1, depth=0.3, color="copper")
        self.assertEqual(sc.describe()["objects"], 1)

    def test_curves_spec_builds_real_mesh(self):
        from ashen_easy.curves import text_3d
        mesh = text_3d("ASHEN", size=1.0, depth=0.3, bevel=0.02).mesh()
        self.assertGreater(mesh.face_count, 500)
        self.assertGreater(mesh.signed_volume(), 0)

    def test_obj_export_and_mesh_data(self):
        import tempfile
        t = text_object("O8", size=1, depth=0.3, bevel=0.02)
        with tempfile.TemporaryDirectory() as d:
            path = t.save_obj(str(Path(d) / "o8.obj"))
            text = Path(path).read_text()
        self.assertIn("\ng front\n", text)
        self.assertIn("\nf ", text)
        data = t.mesh.to_mesh_data()                   # validated MeshData
        self.assertEqual(data.face_count, t.mesh.face_count)

    def test_other_font_and_shortcut(self):
        mesh = text_mesh("Ashen", size=1, depth=0.3,
                         font="LiberationSans-Regular")
        self.assertGreater(mesh.signed_volume(), 0)


if __name__ == "__main__":
    unittest.main()
