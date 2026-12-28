"""Wave11 tests: Freestyle line art (freestyle.py).
Run: python -m pytest this file, or plain: python this file."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ashen_easy.freestyle import (EDGE_TYPES, PRESETS, LineCamera, LineSet,
                                  LineStyle, cheat_sheet, classify_edges,
                                  line_art)
from ashen_easy.scene_graph import (IndexedMesh, SceneGraph, box_mesh,
                                    cylinder_mesh, plane_mesh, sphere_mesh)

CUBE = lambda: box_mesh("Cube", size=(1.4, 1.4, 1.4))  # noqa: E731


def scene():
    return [CUBE(),
            {"mesh": sphere_mesh("Ball", radius=0.8, segments=32, rings=20),
             "at": (1.9, 0, 0), "color": (0.35, 0.55, 0.85)},
            {"mesh": cylinder_mesh("Can", radius=0.45, height=1.6, sides=32),
             "at": (-1.9, 0.3, 0)}]


class TestClassification(unittest.TestCase):
    def test_cube_twelve_welded_ridge_edges(self):
        edges = classify_edges([CUBE()])
        self.assertEqual(len(edges), 12)          # split corners welded
        self.assertTrue(all("ridge" in e["types"] for e in edges))
        self.assertTrue(all(abs(e["dihedral_deg"] - 90) < 1e-6
                            for e in edges))

    def test_cube_six_silhouette_edges(self):
        edges = classify_edges([CUBE()])
        sil = [e for e in edges if "silhouette" in e["types"]]
        self.assertEqual(len(sil), 6)             # hexagon outline
        self.assertTrue(all("contour" in e["types"] for e in sil))

    def test_plane_border_and_contour(self):
        edges = classify_edges([plane_mesh("P")])
        self.assertEqual(len(edges), 4)
        self.assertTrue(all(e["types"] == ["border", "contour"]
                            for e in edges))

    def test_valley_concave_edge(self):
        # L-prism cross-section: the inner corner edge is a valley.
        prof = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
        verts = [(x, y, 0) for x, y in prof] + [(x, y, 1) for x, y in prof]
        faces = [tuple(range(5, -1, -1)), tuple(range(6, 12))]
        faces += [(i, (i + 1) % 6, 6 + (i + 1) % 6, 6 + i) for i in range(6)]
        edges = classify_edges([("L", verts, faces)[1:]])
        valley = [e for e in edges if "valley" in e["types"]]
        self.assertEqual(len(valley), 1)
        self.assertAlmostEqual(valley[0]["a"][0], 1.0)
        self.assertAlmostEqual(valley[0]["a"][1], 1.0)

    def test_material_boundary(self):
        mesh = IndexedMesh(
            "TwoMat",
            [(-1, -1, 0), (0, -1, 0), (1, -1, 0),
             (-1, 1, 0), (0, 1, 0), (1, 1, 0)],
            [(0, 1, 4, 3), (1, 2, 5, 4)],
            face_materials=[0, 1],
            material_slots=["red", "blue"])
        edges = classify_edges([mesh])
        mb = [e for e in edges if "material_boundary" in e["types"]]
        self.assertEqual(len(mb), 1)
        self.assertEqual({mb[0]["a"], mb[0]["b"]}, {(0.0, -1.0, 0.0),
                                                    (0.0, 1.0, 0.0)})

    def test_edge_mark_by_original_indices(self):
        mesh = plane_mesh("P", size=(2, 2))
        edges = classify_edges([{"mesh": mesh, "marked_edges": [(0, 2)]}])
        # diagonal is not a mesh edge, so nothing is marked...
        self.assertFalse(any("edge_mark" in e["types"] for e in edges))
        edges = classify_edges([{"mesh": mesh, "marked_edges": [(0, 1)]}])
        marked = [e for e in edges if "edge_mark" in e["types"]]
        self.assertEqual(len(marked), 1)

    def test_crease_angle_threshold_cylinder(self):
        can = cylinder_mesh("Can", radius=0.5, height=1.6, sides=24)
        # side facets meet at 15deg: crease 10 keeps them, 30 drops them
        low = line_art([can], line_sets=[LineSet("c", ("crease",),
                                                 crease_angle=10)],
                       width=480, height=360)
        high = line_art([can], line_sets=[LineSet("c", ("crease",),
                                                  crease_angle=30)],
                        width=480, height=360)
        self.assertGreater(low.counts()["segments_kept"],
                           high.counts()["segments_kept"] * 1.3)
        self.assertEqual(high.counts()["edges_selected"], 48)  # two rims


class TestHiddenLineRemoval(unittest.TestCase):
    def test_cube_nine_visible_three_hidden(self):
        art = line_art([CUBE()], width=640, height=480)
        c = art.counts()
        self.assertEqual(c["edges_total"], 12)
        self.assertEqual(c["segments_kept"], 9)
        self.assertEqual(c["segments_hidden"], 3)

    def test_hidden_set_is_complement(self):
        vis = line_art([CUBE()], width=640, height=480)
        hid = line_art([CUBE()], line_sets=[LineSet(
            "h", ("silhouette", "border", "crease"), visibility="hidden")],
            width=640, height=480)
        self.assertEqual(hid.counts()["segments_kept"], 3)
        self.assertLess(hid.counts()["length_px"],
                        vis.counts()["length_px"])

    def test_xray_all_keeps_everything(self):
        art = line_art([CUBE()], line_sets=[LineSet(
            "x", ("crease",), visibility="all")], width=640, height=480)
        self.assertEqual(art.counts()["segments_kept"], 12)

    def test_occluder_splits_long_edge(self):
        # Long thin bar behind a cube: its top front edge must survive as
        # two pieces (left and right of the cube), not one or zero.
        bar = {"mesh": box_mesh("Bar", size=(6, 0.3, 0.3)), "at": (0, 1.2, 0.6)}
        art = line_art([CUBE(), bar], width=800, height=600)
        bar_strokes = [s for s in art.strokes if s.object == "Bar"]
        self.assertGreaterEqual(len(bar_strokes), 2)
        xs = [p[0] for s in bar_strokes for p in s.points2d]
        self.assertLess(min(xs), 300)             # reaches left of cube
        self.assertGreater(max(xs), 500)          # and right of cube
        self.assertGreater(max(xs) - min(xs), 300)

    def test_sphere_silhouette_is_one_closed_round_chain(self):
        ball = sphere_mesh("B", radius=0.8, segments=48, rings=32)
        art = line_art([ball], style="silhouette", width=640, height=480,
                       target=(0, 0, 0.8))
        self.assertEqual(len(art.strokes), 1)
        pts = art.strokes[0].points2d
        self.assertGreater(len(pts), 60)
        self.assertLess(math.hypot(pts[0][0] - pts[-1][0],
                                   pts[0][1] - pts[-1][1]), 30)  # closed-ish
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        radii = [math.hypot(p[0] - cx, p[1] - cy) for p in pts]
        mean_r = sum(radii) / len(radii)
        self.assertLess(max(radii) - min(radii), 0.14 * mean_r)  # round


class TestStylesAndRender(unittest.TestCase):
    def test_all_presets_produce_strokes(self):
        for preset in PRESETS:
            art = line_art(scene(), style=preset, width=480, height=360)
            self.assertGreater(art.counts()["strokes"], 0, preset)
            self.assertGreater(art.counts()["length_px"], 100, preset)

    def test_toon_outline_thicker_than_detail(self):
        art = line_art(scene(), style="toon", width=480, height=360)
        thick = {s.line_set: s.style.thickness for s in art.strokes}
        self.assertGreater(thick["Outline"], thick["Detail"])

    def test_render_ink_pixels_and_fill(self):
        art = line_art(scene(), style="toon", width=480, height=360)
        img = art.render(fill=True)
        self.assertEqual(img.shape, (360, 480, 3))
        dark = (img.mean(axis=2) < 0.15).sum()
        self.assertGreater(dark, 1500)            # real stroke pixels
        blue = ((img[:, :, 2] > 0.5) & (img[:, :, 0] < 0.45)).sum()
        self.assertGreater(blue, 1000)            # sphere fill colour used

    def test_dash_has_less_ink_than_solid(self):
        solid = line_art([CUBE()], line_sets=[LineSet(
            "s", ("crease",), LineStyle(thickness=4))], width=480, height=360)
        dashed = line_art([CUBE()], line_sets=[LineSet(
            "d", ("crease",), LineStyle(thickness=4, dash=(6, 6)))],
            width=480, height=360)
        ink = lambda a: (a.render().mean(axis=2) < 0.5).sum()  # noqa: E731
        self.assertLess(ink(dashed), ink(solid) * 0.75)

    def test_taper_and_depth_scale_render(self):
        art = line_art(scene(), line_sets=[LineSet(
            "t", ("contour", "crease"),
            LineStyle(thickness=6, taper=(1.6, 0.1), depth_scale=0.7))],
            width=480, height=360)
        self.assertGreater((art.render().mean(axis=2) < 0.5).sum(), 500)

    def test_svg_paths(self):
        art = line_art(scene(), style="hidden_dashed", width=480, height=360)
        svg = art.svg(background="#102040")
        self.assertIn('viewBox="0 0 480 360"', svg)
        self.assertEqual(svg.count("<path"), len(art.strokes))
        self.assertIn("stroke-dasharray", svg)    # hidden set is dashed
        self.assertIn('data-object="Cube"', svg)

    def test_blueprint_white_on_blue(self):
        art = line_art([CUBE()], style="blueprint", width=320, height=240)
        img = art.render(background=(0.05, 0.15, 0.45))
        self.assertGreater((img.mean(axis=2) > 0.8).sum(), 300)

    def test_ortho_camera(self):
        art = line_art([CUBE()], ortho=True, ortho_scale=2.5,
                       width=480, height=360)
        self.assertEqual(art.counts()["segments_kept"], 9)
        cam = LineCamera(eye=(0, -6, 0.7), target=(0, 0, 0.7), ortho=True,
                         ortho_scale=2.0)
        a = cam.project((-1, 0, 0.7), 400, 400)
        b = cam.project((1, 0, 0.7), 400, 400)
        self.assertAlmostEqual(b[0] - a[0], 400.0)  # 2m across 2m scale

    def test_object_filter(self):
        art = line_art(scene(), line_sets=[LineSet(
            "only-ball", ("contour",), objects=["Ball"])],
            width=480, height=360)
        self.assertTrue(art.strokes)
        self.assertTrue(all(s.object == "Ball" for s in art.strokes))

    def test_scene_graph_input(self):
        g = SceneGraph()
        g.add_box("Crate", size=(1, 1, 1), at=(0, 0, 0))
        g.add_sphere("Orb", radius=0.6, at=(1.8, 0, 0))
        art = line_art(g, style="toon", width=480, height=360)
        self.assertEqual({s.object for s in art.strokes}, {"Crate", "Orb"})

    def test_raw_tuple_mesh(self):
        verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
        art = line_art([(verts, faces)], width=320, height=240)
        self.assertGreater(art.counts()["strokes"], 0)


class TestValidation(unittest.TestCase):
    def test_bad_inputs_raise_with_fix(self):
        with self.assertRaises(ValueError):
            line_art(scene(), style="watercolour")
        with self.assertRaises(ValueError):
            LineSet("x", ("sparkles",))
        with self.assertRaises(ValueError):
            LineSet("x", ("crease",), visibility="maybe")
        with self.assertRaises(ValueError):
            LineStyle(thickness=0)
        with self.assertRaises(ValueError):
            LineStyle(color="mauve-ish")
        with self.assertRaises(ValueError):
            LineCamera(eye=(1, 1, 1), target=(1, 1, 1))
        with self.assertRaises(ValueError):
            line_art([], width=320, height=240)
        with self.assertRaises(ValueError):
            line_art([CUBE()], width=4, height=240)

    def test_cheat_sheet_and_types(self):
        sheet = cheat_sheet()
        for word in ("line_art", "LineSet", "silhouette", "crease_angle"):
            self.assertIn(word, sheet)
        self.assertIn("edge_mark", EDGE_TYPES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
