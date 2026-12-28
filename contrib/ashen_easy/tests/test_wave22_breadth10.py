"""Wave22 breadth10 named tests: curves / routes / profiles / text spec.

One test per frozen CHECKLIST-FINAL area-7 row flipped by
proof_wave22_breadth10_isolated.py (all API+TEST, NO INSPECTED PROOF
before; none in wave21 breadth1-8). Run: python3 this file, or pytest.
"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curves import (CurveError, MeshData, bezier_points, extrude_profile,
                    rectangle_profile, route, sweep_profile, text_3d)


class TestWave22Breadth10(unittest.TestCase):
    def test_wave22_sample_counts(self):
        ctrl = [(0, 0), (1, 2), (2, 0)]
        for n in (2, 5, 33):
            pts = bezier_points(ctrl, count=n)
            self.assertEqual(len(pts), n)
            self.assertEqual(pts[0], (0.0, 0.0, 0.0))
            self.assertEqual(pts[-1], (2.0, 0.0, 0.0))
        self.assertEqual(bezier_points(ctrl, count=5)[2], (1.0, 1.0, 0.0))
        with self.assertRaises(CurveError):
            bezier_points(ctrl, count=1)

    def test_wave22_duplicate_points_dropped(self):
        r = route([(0, 0), (0, 0), (5, 0), (5, 0)])
        self.assertEqual(list(r.points), [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)])
        self.assertEqual(r.length, 5.0)
        with self.assertRaises(CurveError):
            route([(1, 1), (1, 1)])
        with self.assertRaises(CurveError):
            route([(0, 0), (1, 0)], closed=True)

    def test_wave22_ribbon_flat_top_sized(self):
        ribbon = route([(0, 0), (10, 0)]).ribbon(width=3, lift=0.02)
        lo, hi = ribbon.bounds()
        self.assertEqual((lo[1], hi[1], lo[2]), (-1.5, 1.5, 0.02))
        self.assertEqual((ribbon.vertex_count, ribbon.face_count), (4, 2))
        self.assertTrue(all(n[2] > 0.99 for n in ribbon.flat_normals()))

    def test_wave22_tube_volume_cylinder(self):
        tube = route([(0, 0, 1), (10, 0, 1)]).tube(radius=0.5, sides=32)
        expected = math.pi * 0.25 * 10
        self.assertAlmostEqual(tube.signed_volume(), expected,
                               delta=0.02 * expected)
        self.assertGreater(tube.signed_volume(), 0)
        lo, hi = tube.bounds()
        self.assertAlmostEqual(lo[2], 0.5, delta=0.01)
        self.assertAlmostEqual(hi[2], 1.5, delta=0.01)

    def test_wave22_closed_ribbon_tube_wrap(self):
        r = route([(0, 0), (4, 0), (4, 4), (0, 4)], closed=True)
        self.assertEqual(r.length, 16.0)
        self.assertEqual(r.ribbon(width=1).face_count, 8)
        lo, hi = r.tube(radius=0.2, sides=6).bounds()
        self.assertLess(lo[0], 0.0)
        self.assertGreater(hi[0], 4.0)

    def test_wave22_sweep_rectangle_slab(self):
        slab = sweep_profile(rectangle_profile(3, 0.1),
                             [(0, 0, 0), (10, 0, 0)])
        self.assertAlmostEqual(slab.signed_volume(), 3.0, places=9)
        lo, hi = slab.bounds()
        self.assertEqual((lo[0], hi[0]), (0.0, 10.0))
        self.assertAlmostEqual(lo[1], -1.5, places=9)
        self.assertAlmostEqual(hi[2], 0.1, places=9)

    def test_wave22_bad_profile_fix_error(self):
        cases = [(lambda: extrude_profile(
                      [(0, 0), (2, 2), (2, 0), (0, 2)], depth=1),
                  "crosses itself"),
                 (lambda: extrude_profile(
                      [(0, 0), (1, 0), (2, 0)], depth=1), "zero area"),
                 (lambda: extrude_profile([(0, 0), (1, 1)], depth=1),
                  "at least 3"),
                 (lambda: extrude_profile(rectangle_profile(1, 1), depth=0),
                  "depth")]
        for fn, needle in cases:
            with self.assertRaises(CurveError) as ctx:
                fn()
            self.assertIn(needle, str(ctx.exception))

    def test_wave22_text_spec_placeholder(self):
        spec = text_3d("ASHEN", size=2, depth=0.4)
        self.assertTrue(spec.is_placeholder)
        self.assertEqual(spec.status, "placeholder")
        self.assertTrue(any("not modelled" in w for w in spec.warnings()))
        slab = spec.placeholder_mesh()
        self.assertEqual(slab.name, "text-3d-placeholder")
        self.assertAlmostEqual(slab.signed_volume(), 7.2 * 2 * 0.4, places=9)

    def test_wave22_alignment_anchor(self):
        left = text_3d("HI", size=1, align="left", at=(10, 0, 3))
        right = text_3d("HI", size=1, align="right", at=(10, 0, 3))
        center = text_3d("HI", size=1, align="center", at=(10, 0, 3))
        self.assertEqual(left.bounds()[0][0], 10.0)
        self.assertEqual(left.bounds()[0][2], 3.0)
        self.assertEqual(right.bounds()[1][0], 10.0)
        self.assertAlmostEqual(
            (center.bounds()[0][0] + center.bounds()[1][0]) / 2, 10.0,
            places=9)
        with self.assertRaises(CurveError) as ctx:
            text_3d("HI", align="centre")
        self.assertIn("center", str(ctx.exception))

    def test_wave22_multiline_spacing(self):
        spec = text_3d("AB\nCDEFG", size=1, line_spacing=1.5,
                       letter_spacing=0.1)
        self.assertEqual(spec.lines, ["AB", "CDEFG"])
        self.assertAlmostEqual(spec.estimated_height, 2.5, places=9)
        self.assertAlmostEqual(spec.estimated_width, 4.0, places=9)
        slab = spec.placeholder_mesh()
        self.assertEqual(slab.vertex_count, 16)
        self.assertAlmostEqual(slab.bounds()[1][2], 2.5, places=9)

    def test_wave22_mesh_validation_dict(self):
        with self.assertRaises(CurveError) as ctx:
            MeshData(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 7),))
        self.assertIn("zero-based", str(ctx.exception))
        with self.assertRaises(CurveError) as ctx:
            MeshData(((0, 0, 0), (1, 0, 0), (2, 0, 0)), ((0, 1, 2),))
        self.assertIn("degenerate", str(ctx.exception))
        data = extrude_profile(rectangle_profile(1, 1), depth=1).to_dict()
        json.dumps(data)
        self.assertEqual(len(data["vertices"]), 8)
        self.assertEqual(len(data["faces"]), 12)

    def test_wave22_flat_normals(self):
        profile = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]
        mesh = extrude_profile(profile, depth=2)
        normals = mesh.flat_normals()
        self.assertEqual(len(normals), mesh.face_count)
        for n in normals:
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in n)), 1.0,
                                   places=9)
        self.assertIn((0.0, -1.0, 0.0), normals)
        self.assertIn((0.0, 1.0, 0.0), normals)
        ribbon = route([(0, 0), (10, 0)]).ribbon(width=3)
        self.assertTrue(all(n == (0.0, 0.0, 1.0)
                            for n in ribbon.flat_normals()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
