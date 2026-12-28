"""Freestyle depth tests: silhouette / crease / material boundary.

Ground truths are analytic (cube top loop = 4 boundary edges, checker
cross = 4 coplanar boundaries, striped cylinder = 48, sphere silhouette
radius from asin(r/D), ortho occlusion cut at exactly x=375/425 px).
Run: python -m unittest this file, or plain: python this file."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy.freestyle import (LineSet, LineStyle, cheat_sheet,  # noqa: E402
                                  classify_edges, line_art)
from ashen_easy.scene_graph import (IndexedMesh, box_mesh,  # noqa: E402
                                    cylinder_mesh, sphere_mesh)


def two_mat_cube():
    # face 1 is the top (+z); paint it material 1, the rest material 0
    return {"mesh": box_mesh("Cube", size=(1.4, 1.4, 1.4)),
            "face_materials": [0, 1, 0, 0, 0, 0],
            "material_colors": {0: "#3366cc", 1: "#cc3333"}}


def checker():
    verts = [(x, y, 0) for y in (-1, 0, 1) for x in (-1, 0, 1)]
    faces = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]
    return IndexedMesh("Chk", verts, faces, face_materials=[0, 1, 1, 0],
                       material_slots=[{"name": "dark", "color": "#222222"},
                                       {"name": "light", "color": "#eeeeee"}])


class TestMaterialBoundary(unittest.TestCase):
    def test_cube_top_loop_is_one_closed_boundary_stroke(self):
        edges = classify_edges([two_mat_cube()])
        mb = [e for e in edges if "material_boundary" in e["types"]]
        self.assertEqual(len(mb), 4)               # the top face loop
        self.assertTrue(all(e["materials"] == [0, 1] for e in mb))
        art = line_art([two_mat_cube()], line_sets=[
            LineSet("mb", ("material_boundary",))], width=640, height=480)
        self.assertEqual(len(art.strokes), 1)
        stroke = art.strokes[0]
        self.assertEqual(stroke.types, {"material_boundary"})
        self.assertEqual(stroke.materials, {0, 1})
        self.assertEqual(len(stroke.points2d), 5)  # closed loop
        self.assertAlmostEqual(stroke.points2d[0][0], stroke.points2d[-1][0],
                               places=4)
        self.assertEqual(art.counts()["strokes_by_material"],
                         {"0": 1, "1": 1})
        self.assertIn('data-materials="0 1"', art.svg())

    def test_coplanar_boundary_is_not_a_crease(self):
        edges = classify_edges([checker()])
        mb = [e for e in edges if "material_boundary" in e["types"]]
        self.assertEqual(len(mb), 4)               # the checker cross
        self.assertTrue(all(e["dihedral_deg"] == 0 for e in mb))
        self.assertFalse(any("crease" in e["types"] for e in mb))
        art = line_art([checker()], line_sets=[
            LineSet("mb", ("material_boundary",))],
            width=480, height=360, target=(0, 0, 0))
        self.assertEqual(art.counts()["segments_kept"], 4)
        crease = line_art([checker()], line_sets=[
            LineSet("c", ("crease",))], width=480, height=360,
            target=(0, 0, 0))
        self.assertEqual(crease.counts()["edges_selected"], 0)

    def test_striped_cylinder_boundary_count(self):
        can = {"mesh": cylinder_mesh("Can", radius=0.5, height=1.6, sides=24),
               "face_materials": [i % 2 for i in range(24)] + [0, 0]}
        edges = classify_edges([can])
        # 24 vertical seams + 12 top-rim + 12 bottom-rim (cap vs odd stripe)
        self.assertEqual(
            sum("material_boundary" in e["types"] for e in edges), 48)
        art = line_art([can], line_sets=[
            LineSet("mb", ("material_boundary",))], width=480, height=360)
        self.assertEqual(art.counts()["edges_selected"], 48)
        self.assertGreater(art.counts()["segments_kept"], 20)

    def test_named_material_ids(self):
        mesh = {"name": "Named",
                "vertices": [(-1, -1, 0), (0, -1, 0), (1, -1, 0),
                             (-1, 1, 0), (0, 1, 0), (1, 1, 0)],
                "faces": [(0, 1, 4, 3), (1, 2, 5, 4)],
                "face_materials": ["red", "blue"],
                "material_colors": {"red": "#cc3333", "blue": "#3366cc"}}
        art = line_art([mesh], line_sets=[
            LineSet("mb", ("material_boundary",))],
            width=480, height=360, target=(0, 0, 0))
        self.assertEqual(art.strokes[0].materials, {"red", "blue"})
        img = art.render(fill=True)
        self.assertGreater(((img[:, :, 0] > 0.55)
                            & (img[:, :, 2] < 0.45)).sum(), 1000)
        self.assertGreater(((img[:, :, 2] > 0.5)
                            & (img[:, :, 0] < 0.45)).sum(), 1000)

    def test_face_materials_override_and_validation(self):
        # dict-item override beats the mesh's own (single) material
        edges = classify_edges([two_mat_cube()])
        self.assertEqual(
            sum("material_boundary" in e["types"] for e in edges), 4)
        with self.assertRaises(ValueError):
            classify_edges([{"mesh": box_mesh("C"),
                             "face_materials": [0, 1]}])       # too short
        with self.assertRaises(ValueError):
            classify_edges([{"name": "Bad",
                             "vertices": [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                             "faces": [(0, 1, 2)],
                             "face_materials": [[0]]}])        # unhashable
        with self.assertRaises(ValueError):
            line_art([two_mat_cube()], material_colors={0: "mauve-ish"},
                     width=320, height=240)

    def test_material_fill_precedence(self):
        # explicit material colours paint the two materials differently
        art = line_art([two_mat_cube()], style="toon", width=640, height=480)
        img = art.render(fill=True)
        self.assertGreater(((img[:, :, 0] > 0.55)
                            & (img[:, :, 2] < 0.45)).sum(), 1000)   # red top
        self.assertGreater(((img[:, :, 2] > 0.5)
                            & (img[:, :, 0] < 0.45)).sum(), 1000)   # blue sides
        # slot colours are automatic when no colour is given at all
        # (dark count includes the ink strokes themselves, ~1.1k px)
        dark = lambda item: int((line_art(  # noqa: E731
            [item], style="ink", width=480, height=360,
            target=(0, 0, 0)).render(fill=True).mean(axis=2) < 0.25).sum())
        slot_dark = dark(checker())
        self.assertGreater(slot_dark, 2500)        # dark squares + ink
        # an explicit object fill beats the automatic slot colour ...
        self.assertLess(dark({"mesh": checker(), "color": "#3366cc"}),
                        slot_dark * 0.6)
        # ... but explicit material colours beat the object fill
        self.assertGreater(dark({"mesh": checker(), "color": "#3366cc",
                                 "material_colors": {0: "#222222"}}), 2500)

    def test_boundary_hidden_by_occluder(self):
        occ = {"mesh": box_mesh("Occ", size=(0.8, 0.8, 0.8)),
               "at": (0, -1.2, -0.4)}
        art = line_art([checker(), occ], line_sets=[
            LineSet("mb", ("material_boundary",), objects=["Chk"])],
            eye=(0, -6, 0), target=(0, 0, 0), width=640, height=480)
        self.assertGreaterEqual(art.counts()["segments_hidden"], 1)
        self.assertGreaterEqual(art.counts()["segments_kept"], 1)


class TestCreaseDepth(unittest.TestCase):
    def test_classify_tags_crease_by_angle(self):
        cube = classify_edges([box_mesh("C", size=(1, 1, 1))])
        self.assertTrue(all("crease" in e["types"] for e in cube))
        steep = classify_edges([box_mesh("C", size=(1, 1, 1))],
                               crease_angle=100)
        self.assertFalse(any("crease" in e["types"] for e in steep))
        self.assertTrue(all("ridge" in e["types"] for e in steep))
        with self.assertRaises(ValueError):
            classify_edges([box_mesh("C")], crease_angle=0)

    def test_shallow_roof_threshold(self):
        h = math.tan(math.radians(10))             # dihedral exactly 20deg
        roof = IndexedMesh("Roof",
                           [(-1, -1, 0), (0, -1, h), (1, -1, 0),
                            (-1, 1, 0), (0, 1, h), (1, 1, 0)],
                           [(0, 1, 4, 3), (1, 2, 5, 4)])
        inner = [e for e in classify_edges([roof]) if e["faces"] == 2]
        self.assertEqual(len(inner), 1)
        self.assertAlmostEqual(inner[0]["dihedral_deg"], 20.0, places=6)
        self.assertIn("ridge", inner[0]["types"])
        for angle, kept in ((10, 1), (30, 0)):
            art = line_art([roof], line_sets=[
                LineSet("c", ("crease",), crease_angle=angle)],
                width=480, height=360, target=(0, 0, 0))
            self.assertEqual(art.counts()["edges_selected"], kept)
        # ridge-only selection obeys the same angle gate
        art = line_art([roof], line_sets=[
            LineSet("r", ("ridge",), crease_angle=30)],
            width=480, height=360, target=(0, 0, 0))
        self.assertEqual(art.counts()["edges_selected"], 0)

    def test_stroke_types_not_polluted(self):
        # silhouette-only strokes must not claim ridge/crease they did not draw
        art = line_art([box_mesh("C", size=(1, 1, 1))], line_sets=[
            LineSet("s", ("silhouette",))], width=320, height=240)
        self.assertEqual([s.types for s in art.strokes], [{"silhouette"}])
        self.assertEqual(art.counts()["strokes_by_type"], {"silhouette": 1})
        # a crease stroke does carry its ridge sign
        art = line_art([box_mesh("C", size=(1, 1, 1))], line_sets=[
            LineSet("c", ("crease",))], width=320, height=240)
        self.assertTrue(all("ridge" in s.types for s in art.strokes))


class TestSilhouetteDepth(unittest.TestCase):
    def test_cube_silhouette_closed_hexagon(self):
        art = line_art([box_mesh("C", size=(1, 1, 1))], line_sets=[
            LineSet("s", ("silhouette",))], width=640, height=480)
        self.assertEqual(len(art.strokes), 1)
        pts = art.strokes[0].points2d
        self.assertEqual(len(pts), 7)              # 6 edges, closed
        self.assertAlmostEqual(pts[0][0], pts[-1][0], places=4)
        self.assertAlmostEqual(pts[0][1], pts[-1][1], places=4)

    def test_sphere_silhouette_radius_analytic(self):
        ball = sphere_mesh("B", radius=0.8, segments=64, rings=40)
        art = line_art([ball], style="silhouette", width=640, height=480,
                       target=(0, 0, 0.8))
        self.assertEqual(len(art.strokes), 1)
        pts = art.strokes[0].points2d
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        radii = [math.hypot(p[0] - cx, p[1] - cy) for p in pts]
        dist = math.dist((4.5, -6.5, 3.2), (0, 0, 0.8))
        predicted = (480 / 2) / math.tan(math.radians(20)) \
            * math.tan(math.asin(0.8 / dist))
        self.assertLess(abs(sum(radii) / len(radii) - predicted),
                        0.03 * predicted)
        self.assertLess(abs(cx - 320), 5)          # centred on target
        self.assertLess(abs(cy - 240), 5)

    def test_occlusion_cut_lands_on_occluder_edge(self):
        # Ortho front view, 100 px/unit: occluder spans x=-0.25..0.25, so
        # the bar's edges must be cut at exactly 375 and 425 px (bisection,
        # not the ~15 px sample grid).
        bar = {"mesh": box_mesh("Bar", size=(6, 0.2, 0.2)), "at": (0, 0, -0.1)}
        occ = {"mesh": box_mesh("Occ", size=(0.5, 0.2, 1.0)),
               "at": (0, -1, -0.5)}
        art = line_art([bar, occ], line_sets=[
            LineSet("c", ("crease",), objects=["Bar"])],
            eye=(0, -10, 0), target=(0, 0, 0), ortho=True, ortho_scale=4,
            width=800, height=400)
        xs = sorted({round(x, 1) for s in art.strokes for x, _y in s.points2d})
        self.assertTrue(any(abs(x - 375) < 2.5 for x in xs), xs)
        self.assertTrue(any(abs(x - 425) < 2.5 for x in xs), xs)
        self.assertFalse(any(378 < x < 422 for x in xs), xs)


class TestCheatSheet(unittest.TestCase):
    def test_cheat_sheet_mentions_materials(self):
        sheet = cheat_sheet()
        for word in ("material_boundary", "material_colors", "face_materials",
                     "Stroke.materials"):
            self.assertIn(word, sheet)
        self.assertIsInstance(LineStyle(color="#123456").color, tuple)


if __name__ == "__main__":
    unittest.main(verbosity=2)
