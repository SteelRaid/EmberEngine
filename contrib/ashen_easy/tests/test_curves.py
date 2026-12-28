"""Tests for contrib/ashen_easy/curves.py. Run: python -m pytest this file,
or plain: python this file (unittest)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curves import (BezierCurve, CurveError, MeshData, RouteLine, Text3DSpec,
                    bezier, bezier_points, cheat_sheet, circle_profile,
                    cubic_bezier, curve_through, extrude_profile,
                    quadratic_bezier, rectangle_profile, route,
                    sweep_profile, text_3d)


def dist(a, b):
    return math.dist(a, b)


class TestBezier(unittest.TestCase):
    def test_endpoints_and_midpoint_quadratic(self):
        c = quadratic_bezier((0, 0, 0), (1, 2, 0), (2, 0, 0))
        self.assertEqual(c.point(0), (0.0, 0.0, 0.0))
        self.assertEqual(c.point(1), (2.0, 0.0, 0.0))
        # B(0.5) = 0.25*P0 + 0.5*P1 + 0.25*P2
        self.assertEqual(c.point(0.5), (1.0, 1.0, 0.0))
        self.assertEqual(c.degree, 2)

    def test_cubic_midpoint_known_value(self):
        c = cubic_bezier((0, 0, 0), (0, 4, 3), (6, 4, 3), (6, 0, 0))
        self.assertEqual(c.point(0.5), (3.0, 3.0, 2.25))
        self.assertEqual(c.start, (0.0, 0.0, 0.0))
        self.assertEqual(c.end, (6.0, 0.0, 0.0))

    def test_2d_points_are_ground_plane(self):
        c = quadratic_bezier((0, 0), (1, 1), (2, 0))
        self.assertTrue(all(p[2] == 0.0 for p in c.sample(9)))

    def test_straight_line_degree1_length_and_tangent(self):
        c = bezier([(0, 0, 0), (3, 4, 0)])
        self.assertAlmostEqual(c.length(), 5.0, places=9)
        self.assertEqual(c.point(0.5), (1.5, 2.0, 0.0))
        t = c.tangent(0.3)
        self.assertAlmostEqual(t[0], 0.6, places=9)
        self.assertAlmostEqual(t[1], 0.8, places=9)

    def test_tangent_is_unit_and_points_along_curve(self):
        c = cubic_bezier((0, 0, 0), (0, 4, 3), (6, 4, 3), (6, 0, 0))
        for t in (0.0, 0.25, 0.5, 0.9, 1.0):
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in c.tangent(t))),
                                   1.0, places=9)
        # At the symmetric midpoint travel is purely +X.
        self.assertAlmostEqual(c.tangent(0.5)[0], 1.0, places=9)

    def test_sample_counts_and_bezier_points_shortcut(self):
        pts = bezier_points([(0, 0), (1, 2), (2, 0)], count=5)
        self.assertEqual(len(pts), 5)
        self.assertEqual(pts[0], (0.0, 0.0, 0.0))
        self.assertEqual(pts[-1], (2.0, 0.0, 0.0))

    def test_sample_evenly_equal_spacing(self):
        c = cubic_bezier((0, 0, 0), (0, 10, 0), (10, 10, 0), (10, 0, 0))
        pts = c.sample_evenly(11)
        gaps = [dist(a, b) for a, b in zip(pts, pts[1:])]
        # Chord gaps of an arc-length sampling are near-equal, unlike t steps.
        self.assertLess(max(gaps) / min(gaps), 1.15)
        self.assertAlmostEqual(sum(gaps), c.length(), delta=0.05 * c.length())

    def test_point_at_distance_clamps_and_midpoint(self):
        c = bezier([(0, 0, 0), (10, 0, 0)])
        self.assertEqual(c.point_at_distance(-5), (0.0, 0.0, 0.0))
        self.assertEqual(c.point_at_distance(99), (10.0, 0.0, 0.0))
        self.assertAlmostEqual(c.point_at_distance(2.5)[0], 2.5, places=6)

    def test_split_meets_and_preserves_shape(self):
        c = cubic_bezier((0, 0, 0), (0, 4, 3), (6, 4, 3), (6, 0, 0))
        left, right = c.split(0.4)
        self.assertEqual(left.end, c.point(0.4))
        self.assertEqual(right.start, c.point(0.4))
        self.assertAlmostEqual(left.length() + right.length(), c.length(),
                               delta=0.01)
        self.assertAlmostEqual(left.point(0.5)[0], c.point(0.2)[0], places=9)

    def test_bounds_contain_samples(self):
        c = quadratic_bezier((0, 0, 0), (5, 10, 4), (10, 0, 0))
        lo, hi = c.bounds()
        self.assertEqual(lo[0], 0.0)
        self.assertEqual(hi[0], 10.0)
        self.assertAlmostEqual(hi[1], 5.0, delta=0.05)   # apex y = 5
        self.assertAlmostEqual(hi[2], 2.0, delta=0.05)

    def test_bad_inputs_raise_curve_error_with_fix(self):
        with self.assertRaises(CurveError):
            BezierCurve(((0, 0, 0),))
        c = quadratic_bezier((0, 0), (1, 1), (2, 0))
        with self.assertRaises(CurveError):
            c.point(1.5)
        with self.assertRaises(CurveError):
            c.sample(1)
        with self.assertRaises(CurveError):
            quadratic_bezier((0, 0), (float("nan"), 1), (2, 0))
        # CurveError is a ValueError for callers that catch broadly.
        with self.assertRaises(ValueError):
            c.point(-0.1)

    def test_curve_through_passes_through_waypoints(self):
        waypoints = [(0, 0, 0), (4, 3, 1), (8, 0, 2), (12, 3, 0)]
        curves = curve_through(waypoints)
        self.assertEqual(len(curves), 3)
        for curve, wp in zip(curves, waypoints):
            self.assertEqual(curve.start, tuple(float(v) for v in wp))
        self.assertEqual(curves[-1].end, (12.0, 3.0, 0.0))
        # Segments join without a gap.
        for a, b in zip(curves, curves[1:]):
            self.assertEqual(a.end, b.start)

    def test_curve_through_closed_loops(self):
        curves = curve_through([(0, 0), (4, 0), (4, 4), (0, 4)], closed=True)
        self.assertEqual(len(curves), 4)
        self.assertEqual(curves[-1].end, (0.0, 0.0, 0.0))
        with self.assertRaises(CurveError):
            curve_through([(0, 0), (1, 1)], closed=True)
        with self.assertRaises(CurveError):
            curve_through([(0, 0), (1, 1)], tension=2)


class TestRoute(unittest.TestCase):
    def test_straight_route_length_point_at_segments(self):
        r = route([(0, 0), (3, 4)])
        self.assertIsInstance(r, RouteLine)
        self.assertAlmostEqual(r.length, 5.0, places=9)
        self.assertEqual(r.point_at(0), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(r.point_at(2.5)[0], 1.5, places=9)
        self.assertEqual(r.point_at(99), (3.0, 4.0, 0.0))   # clamped
        self.assertAlmostEqual(r.at(0.5)[1], 2.0, places=9)
        seg = r.segments()[0]
        self.assertAlmostEqual(seg["length"], 5.0, places=9)
        self.assertAlmostEqual(seg["yaw_degrees"],
                               math.degrees(math.atan2(4, 3)), places=9)
        self.assertAlmostEqual(seg["pitch_degrees"], 0.0, places=9)

    def test_climbing_segment_pitch_and_direction(self):
        r = route([(0, 0, 0), (0, 0, 5), (5, 0, 5)])
        segs = r.segments()
        self.assertAlmostEqual(segs[0]["pitch_degrees"], 90.0, places=9)
        self.assertAlmostEqual(segs[1]["yaw_degrees"], 0.0, places=9)
        d = r.direction_at(7.5)
        self.assertAlmostEqual(d[0], 1.0, places=6)
        self.assertAlmostEqual(r.direction_at(0)[2], 1.0, places=6)
        self.assertAlmostEqual(r.direction_at(10)[0], 1.0, places=6)

    def test_smooth_route_through_waypoints_is_longer_than_chords(self):
        waypoints = [(0, 0), (5, 5), (10, 0)]
        straight = route(waypoints)
        smooth = route(waypoints, smooth=True, samples_per_segment=20)
        self.assertGreater(len(smooth.points), len(waypoints))
        self.assertEqual(smooth.points[0], (0.0, 0.0, 0.0))
        self.assertEqual(smooth.points[-1], (10.0, 0.0, 0.0))
        # The smooth curve still passes through the middle waypoint.
        self.assertTrue(any(dist(p, (5.0, 5.0, 0.0)) < 1e-9
                            for p in smooth.points))
        self.assertGreater(smooth.length, 10.0)
        self.assertLess(smooth.length, straight.length + 2.0)

    def test_closed_route_wraps_and_counts_closing_leg(self):
        r = route([(0, 0), (4, 0), (4, 4), (0, 4)], closed=True)
        self.assertAlmostEqual(r.length, 16.0, places=9)
        self.assertEqual(len(r.segments()), 4)
        self.assertAlmostEqual(r.point_at(16)[0], 0.0, places=9)
        self.assertAlmostEqual(r.point_at(17)[0], 1.0, places=9)  # wraps
        self.assertAlmostEqual(r.point_at(-1)[1], 1.0, places=9)
        pts = r.sample(8)
        self.assertEqual(len(pts), 8)
        self.assertEqual(len(set(pts)), 8)  # no duplicated seam

    def test_sample_and_spacing_include_end(self):
        r = route([(0, 0), (10, 0)])
        pts = r.sample(6)
        self.assertEqual([p[0] for p in pts], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
        spaced = r.sample_spacing(3)
        self.assertEqual([p[0] for p in spaced], [0.0, 3.0, 6.0, 9.0, 10.0])
        with self.assertRaises(CurveError):
            r.sample_spacing(0)
        with self.assertRaises(CurveError):
            r.at(1.2)

    def test_dashes_cover_dash_gap_pattern(self):
        r = route([(0, 0), (10, 0)])
        dashes = r.dashes(dash=2, gap=1)
        self.assertEqual(len(dashes), 4)               # 0-2, 3-5, 6-8, 9-10
        self.assertEqual(dashes[0][0], (0.0, 0.0, 0.0))
        self.assertAlmostEqual(dashes[0][-1][0], 2.0, places=9)
        self.assertAlmostEqual(dashes[1][0][0], 3.0, places=9)
        self.assertAlmostEqual(dashes[-1][-1][0], 10.0, places=9)
        # A corner inside a dash is kept as a vertex.
        bent = route([(0, 0), (1, 0), (1, 9)])
        first = bent.dashes(dash=3, gap=1)[0]
        self.assertIn((1.0, 0.0, 0.0), first)
        with self.assertRaises(CurveError):
            r.dashes(dash=0)

    def test_duplicate_points_dropped_too_few_rejected(self):
        r = route([(0, 0), (0, 0), (5, 0), (5, 0)])
        self.assertEqual(len(r.points), 2)
        with self.assertRaises(CurveError):
            route([(1, 1), (1, 1)])
        with self.assertRaises(CurveError):
            route([(0, 0), (1, 0)], closed=True)

    def test_ribbon_is_flat_top_facing_and_sized(self):
        r = route([(0, 0), (10, 0)])
        ribbon = r.ribbon(width=3, lift=0.02)
        self.assertIsInstance(ribbon, MeshData)
        lo, hi = ribbon.bounds()
        self.assertAlmostEqual(lo[1], -1.5, places=9)
        self.assertAlmostEqual(hi[1], 1.5, places=9)
        self.assertAlmostEqual(lo[2], 0.02, places=9)
        self.assertTrue(all(n[2] > 0.99 for n in ribbon.flat_normals()))
        self.assertEqual(ribbon.face_count, 2)

    def test_closed_ribbon_and_tube_wrap(self):
        r = route([(0, 0), (4, 0), (4, 4), (0, 4)], closed=True)
        self.assertEqual(r.ribbon(width=1).face_count, 8)
        tube = r.tube(radius=0.2, sides=6)
        self.assertGreater(tube.face_count, 0)
        lo, hi = tube.bounds()
        self.assertLess(lo[0], 0.0)      # tube bulges past the corner line
        self.assertGreater(hi[0], 4.0)

    def test_tube_volume_matches_cylinder_approx(self):
        r = route([(0, 0, 1), (10, 0, 1)])
        tube = r.tube(radius=0.5, sides=32)
        expected = math.pi * 0.25 * 10
        self.assertAlmostEqual(tube.signed_volume(), expected,
                               delta=0.02 * expected)   # outward winding
        lo, hi = tube.bounds()
        self.assertAlmostEqual(lo[2], 0.5, delta=0.01)
        self.assertAlmostEqual(hi[2], 1.5, delta=0.01)


class TestExtrudeProfile(unittest.TestCase):
    def test_rectangle_extrusion_volume_bounds_counts(self):
        mesh = extrude_profile(rectangle_profile(2, 3), depth=0.5)
        self.assertEqual(mesh.vertex_count, 8)
        self.assertEqual(mesh.face_count, 12)          # 2 caps x2 + 4 walls x2
        self.assertAlmostEqual(mesh.signed_volume(), 2 * 3 * 0.5, places=9)
        lo, hi = mesh.bounds()
        self.assertEqual(lo, (-1.0, -0.25, 0.0))
        self.assertEqual(hi, (1.0, 0.25, 3.0))

    def test_house_pentagon_and_at_offset(self):
        profile = [(-1, 0), (1, 0), (1, 2), (0, 3), (-1, 2)]  # area 5
        mesh = extrude_profile(profile, depth=0.2, at=(10, 5, 1))
        self.assertAlmostEqual(mesh.signed_volume(), 5 * 0.2, places=9)
        lo, hi = mesh.bounds()
        self.assertEqual(lo, (9.0, 4.9, 1.0))
        self.assertEqual(hi, (11.0, 5.1, 4.0))

    def test_concave_l_profile(self):
        # L: 3x1 base + 1x2 stem = area 5.
        profile = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]
        mesh = extrude_profile(profile, depth=2)
        self.assertAlmostEqual(mesh.signed_volume(), 10.0, places=9)
        # Cap normals face exactly -Y / +Y.
        normals = mesh.flat_normals()
        self.assertTrue(any(n == (0.0, -1.0, 0.0) for n in normals))
        self.assertTrue(any(n == (0.0, 1.0, 0.0) for n in normals))

    def test_cw_input_normalised_same_as_ccw(self):
        ccw = [(0, 0), (2, 0), (2, 1), (0, 1)]
        a = extrude_profile(ccw, depth=1)
        b = extrude_profile(list(reversed(ccw)), depth=1)
        self.assertAlmostEqual(a.signed_volume(), b.signed_volume(), places=9)
        self.assertGreater(b.signed_volume(), 0)

    def test_closing_duplicate_and_collinear_points_tolerated(self):
        profile = [(0, 0), (1, 0), (2, 0), (2, 1), (0, 1), (0, 0)]
        mesh = extrude_profile(profile, depth=1)
        self.assertAlmostEqual(mesh.signed_volume(), 2.0, places=9)

    def test_bad_profiles_rejected_with_fix(self):
        with self.assertRaises(CurveError):   # self-crossing bow-tie
            extrude_profile([(0, 0), (2, 2), (2, 0), (0, 2)], depth=1)
        with self.assertRaises(CurveError):   # collinear / zero area
            extrude_profile([(0, 0), (1, 0), (2, 0)], depth=1)
        with self.assertRaises(CurveError):   # too few points
            extrude_profile([(0, 0), (1, 1)], depth=1)
        with self.assertRaises(CurveError):   # non-positive depth
            extrude_profile(rectangle_profile(1, 1), depth=0)
        with self.assertRaises(CurveError):   # 3D point in a 2D profile
            extrude_profile([(0, 0, 0), (1, 0, 0), (1, 1, 0)], depth=1)

    def test_circle_profile_extrudes_to_disc(self):
        mesh = extrude_profile(circle_profile(1, sides=64), depth=0.1)
        self.assertAlmostEqual(mesh.signed_volume(), math.pi * 0.1, delta=0.01)
        with self.assertRaises(CurveError):
            circle_profile(0)
        with self.assertRaises(CurveError):
            rectangle_profile(-1, 2)

    def test_sweep_rectangle_is_road_slab(self):
        slab = sweep_profile(rectangle_profile(3, 0.1), [(0, 0, 0), (10, 0, 0)])
        self.assertAlmostEqual(slab.signed_volume(), 3 * 0.1 * 10, places=9)
        lo, hi = slab.bounds()
        self.assertAlmostEqual(lo[1], -1.5, places=9)
        self.assertAlmostEqual(hi[2], 0.1, places=9)

    def test_sweep_along_route_and_vertical_path(self):
        r = route([(0, 0, 0), (0, 0, 6)])            # straight up: frame fallback
        pole = sweep_profile(circle_profile(0.2, sides=16), r)
        self.assertAlmostEqual(pole.signed_volume(),
                               math.pi * 0.04 * 6, delta=0.02)
        bent = sweep_profile(rectangle_profile(1, 1),
                             route([(0, 0), (5, 0), (5, 5)], smooth=True))
        self.assertGreater(bent.signed_volume(), 0)
        with self.assertRaises(CurveError):
            sweep_profile(rectangle_profile(1, 1), [(0, 0), (0, 0)])

    def test_mesh_data_validation_and_dict(self):
        with self.assertRaises(CurveError):   # index out of range
            MeshData(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 7),))
        with self.assertRaises(CurveError):   # degenerate face
            MeshData(((0, 0, 0), (1, 0, 0), (2, 0, 0)), ((0, 1, 2),))
        mesh = extrude_profile(rectangle_profile(1, 1), depth=1)
        data = mesh.to_dict()
        self.assertEqual(len(data["vertices"]), 8)
        self.assertEqual(len(data["faces"]), 12)
        moved = mesh.translated((5, 0, 0))
        self.assertAlmostEqual(moved.bounds()[0][0], 4.5, places=9)
        both = mesh.merged(moved)
        self.assertEqual(both.vertex_count, 16)
        self.assertAlmostEqual(both.signed_volume(), 2.0, places=9)
        self.assertEqual(len(mesh.expanded_positions()), 36)

    def test_to_ashen_mesh_real_core(self):
        mesh = extrude_profile(rectangle_profile(2, 1), depth=0.5)
        try:
            core_mesh = mesh.to_ashen_mesh()
        except ImportError:
            self.skipTest("numpy/ashen_core not available in this environment")
        self.assertEqual(core_mesh.positions.shape, (36, 3))
        self.assertEqual(core_mesh.normals.shape, (36, 3))
        # Module identity: same Mesh class scene_easy/core Scene use,
        # stable across calls (no private second copy of scene.py).
        import scene_easy
        self.assertIs(type(core_mesh), scene_easy.Mesh)
        self.assertIs(type(mesh.to_ashen_mesh()), type(core_mesh))


class TestText3DPlaceholder(unittest.TestCase):
    def test_spec_is_explicitly_placeholder(self):
        spec = text_3d("ASHEN", size=2, depth=0.4)
        self.assertIsInstance(spec, Text3DSpec)
        self.assertTrue(spec.is_placeholder)
        self.assertEqual(spec.status, "placeholder")
        self.assertTrue(any("not modelled" in w for w in spec.warnings()))

    def test_estimated_bounds_centered(self):
        spec = text_3d("ASHEN", size=2, depth=0.4)
        # 5 uppercase advances x 0.72 x size 2 = 7.2 wide, centred on x=0.
        self.assertAlmostEqual(spec.estimated_width, 7.2, places=9)
        self.assertAlmostEqual(spec.estimated_height, 2.0, places=9)
        lo, hi = spec.bounds()
        self.assertAlmostEqual(lo[0], -3.6, places=9)
        self.assertAlmostEqual(hi[0], 3.6, places=9)
        self.assertEqual((lo[1], hi[1], lo[2], hi[2]), (-0.2, 0.2, 0.0, 2.0))

    def test_alignment_and_anchor(self):
        left = text_3d("HI", size=1, align="left", at=(10, 0, 3))
        self.assertAlmostEqual(left.bounds()[0][0], 10.0, places=9)
        self.assertAlmostEqual(left.bounds()[0][2], 3.0, places=9)
        right = text_3d("HI", size=1, align="right", at=(10, 0, 3))
        self.assertAlmostEqual(right.bounds()[1][0], 10.0, places=9)
        with self.assertRaises(CurveError) as ctx:
            text_3d("HI", align="centre")
        self.assertIn("center", str(ctx.exception))

    def test_placeholder_mesh_is_bounding_slab(self):
        spec = text_3d("ASHEN", size=2, depth=0.4)
        slab = spec.placeholder_mesh()
        self.assertIsInstance(slab, MeshData)
        self.assertEqual(slab.name, "text-3d-placeholder")
        lo, hi = slab.bounds()
        elo, ehi = spec.bounds()
        for got, want in zip(lo + hi, elo + ehi):
            self.assertAlmostEqual(got, want, places=9)
        self.assertAlmostEqual(slab.signed_volume(), 7.2 * 2 * 0.4, places=9)

    def test_multiline_spacing_and_letter_spacing(self):
        spec = text_3d("AB\nCDEFG", size=1, line_spacing=1.5,
                       letter_spacing=0.1)
        self.assertEqual(spec.lines, ["AB", "CDEFG"])
        self.assertAlmostEqual(spec.estimated_height, 2.5, places=9)
        # Widest line: 5 x 0.72 + 4 gaps x 0.1 = 4.0.
        self.assertAlmostEqual(spec.estimated_width, 4.0, places=9)
        slab = spec.placeholder_mesh()
        self.assertEqual(slab.vertex_count, 16)      # one slab per line
        self.assertAlmostEqual(slab.bounds()[1][2], 2.5, places=9)

    def test_narrow_and_wide_characters_estimate(self):
        narrow = text_3d("ill", size=1)
        wide = text_3d("WWW", size=1)
        self.assertLess(narrow.estimated_width, wide.estimated_width)
        self.assertAlmostEqual(wide.estimated_width, 3 * 0.92, places=9)

    def test_font_and_bevel_recorded_not_applied(self):
        spec = text_3d("ASHEN", font="Some Display Font", bevel=0.05)
        self.assertEqual(spec.font, "Some Display Font")
        joined = " ".join(spec.warnings())
        self.assertIn("not loaded", joined)
        self.assertIn("bevel", joined)
        # Placeholder slab is unchanged by the recorded bevel.
        plain = text_3d("ASHEN")
        self.assertEqual(spec.placeholder_mesh().bounds(),
                         plain.placeholder_mesh().bounds())

    def test_dict_round_trip(self):
        spec = text_3d("ASHEN\nENGINE", size=1.5, depth=0.3, align="left",
                       at=(1, 2, 3), letter_spacing=0.05)
        data = spec.to_dict()
        self.assertEqual(data["kind"], "text-3d")
        self.assertTrue(data["is_placeholder"])
        clone = Text3DSpec.from_dict(data)
        self.assertEqual(clone, spec)
        with self.assertRaises(CurveError):
            Text3DSpec.from_dict({"kind": "mesh", "text": "x"})

    def test_bad_text_specs_rejected(self):
        for kwargs in ({"text": ""}, {"text": "   "}, {"text": "HI", "size": 0},
                       {"text": "HI", "depth": -1}, {"text": "HI", "bevel": -1},
                       {"text": "HI", "font": "  "}):
            with self.assertRaises(CurveError, msg=str(kwargs)):
                text_3d(**kwargs)


class TestCheatSheet(unittest.TestCase):
    def test_cheat_sheet_names_the_api_and_placeholder_limit(self):
        sheet = cheat_sheet()
        for word in ("cubic_bezier", "route", "extrude_profile", "text_3d",
                     "PLACEHOLDER"):
            self.assertIn(word, sheet)


if __name__ == "__main__":
    unittest.main(verbosity=2)
