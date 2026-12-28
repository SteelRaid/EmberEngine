"""Tests for microdisplacement + vector displacement (displacement.py).

    python contrib/ashen_easy/tests/test_microdisplacement.py

Ground truths: screen-space dicing (near camera dices finer than far,
smaller dicing_rate dices finer, off-screen detail dices coarser),
every triangle meets its screen-space tolerance (max_error_ratio
<= 1, not capped), independent heightfield error vs the analytic
surface, closed sphere stays closed, vector displacement arithmetic
exact in object and tangent space.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.displacement import (  # noqa: E402
    DisplacementError, adaptive_displace_report, displace,
    measure_heightfield_error, microdisplace, microdisplace_report,
    vector_displace,
)
from ashen_easy.mesh_ops import manifold_report, mesh_volume  # noqa: E402
from ashen_easy.scene_graph import plane_mesh, sphere_mesh  # noqa: E402

BUMP = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))  # noqa: E731
EXACT = lambda x, y: 0.8 * math.exp(-8 * (x * x + y * y))  # noqa: E731
PLANE = plane_mesh("Ground", size=(4, 4))


class TestMicrodisplace(unittest.TestCase):
    def test_near_camera_dices_finer_than_far(self):
        _o, near = microdisplace_report(
            PLANE, BUMP, camera=(0, -3, 2.5), scale=0.8, dicing_rate=1.0)
        _o, far = microdisplace_report(
            PLANE, BUMP, camera=(0, -20, 12), scale=0.8, dicing_rate=1.0)
        self.assertGreater(near["output_faces"], 2 * far["output_faces"])
        self.assertLess(near["tolerance_at_look_at"],
                        far["tolerance_at_look_at"])
        for rep in (near, far):
            self.assertLessEqual(rep["max_error_ratio"], 1.0)
            self.assertFalse(rep["capped"])
            self.assertEqual(rep["manifold"]["nonmanifold_edges"], 0)
            self.assertEqual(rep["manifold"]["euler"], 1)

    def test_smaller_dicing_rate_dices_finer(self):
        counts = []
        for rate in (4.0, 2.0, 1.0, 0.5):
            _o, rep = microdisplace_report(
                PLANE, BUMP, camera=(0, -6, 4), scale=0.8,
                dicing_rate=rate)
            counts.append(rep["output_faces"])
            self.assertLessEqual(rep["max_error_ratio"], 1.0)
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[-1], 3 * counts[0])

    def test_tolerance_at_look_at_formula(self):
        _o, rep = microdisplace_report(
            PLANE, BUMP, camera=(0, -6, 4), scale=0.8, dicing_rate=2.0,
            resolution=(1920, 1080), fov_degrees=50.0)
        focal = 540.0 / math.tan(math.radians(25.0))
        self.assertAlmostEqual(rep["focal_px"], focal)
        self.assertAlmostEqual(
            rep["tolerance_at_look_at"],
            0.5 * 2.0 * math.hypot(6, 4) / focal)
        self.assertGreater(rep["edge_px"]["count"], 0)
        self.assertGreater(rep["edge_px"]["median"], 0)

    def test_offscreen_detail_dices_coarser(self):
        # bump at x=1.5, camera aimed at x=-1.5 with a narrow fov:
        # the detail is off-screen, so offscreen_scale must save faces
        # while still meeting the (ramped) screen-space tolerance.
        edge = lambda x, y, z, u, v: math.exp(  # noqa: E731
            -8 * ((x - 1.5) ** 2 + y * y))
        _o, full = microdisplace_report(
            PLANE, edge, camera=(0, -6, 4), look_at=(-1.5, 0, 0),
            fov_degrees=25, scale=0.8, dicing_rate=1.0,
            offscreen_scale=1.0)
        _o, off = microdisplace_report(
            PLANE, edge, camera=(0, -6, 4), look_at=(-1.5, 0, 0),
            fov_degrees=25, scale=0.8, dicing_rate=1.0,
            offscreen_scale=8.0)
        self.assertLess(off["output_faces"], full["output_faces"])
        self.assertLessEqual(off["max_error_ratio"], 1.0)
        self.assertFalse(off["capped"])

    def test_true_surface_error_independent(self):
        # measured on the output mesh against the analytic surface,
        # on a finer grid than the estimator's quarter-step samples
        out, rep = microdisplace_report(
            PLANE, BUMP, camera=(0, -6, 4), scale=0.8, dicing_rate=1.0)
        err = measure_heightfield_error(out, EXACT, samples=12)
        self.assertGreater(err["points"], 50_000)
        # true max may exceed the sampled estimate slightly, but must
        # stay within ~1.5x the screen-space tolerance at look_at
        self.assertLessEqual(err["max"],
                             1.5 * rep["tolerance_at_look_at"])
        self.assertLess(err["rms"], err["max"])

    def test_adaptive_true_error(self):
        out, rep = adaptive_displace_report(
            PLANE, BUMP, scale=0.8, tolerance=0.005)
        err = measure_heightfield_error(out, EXACT, samples=16)
        self.assertLessEqual(err["max"], 1.1 * 0.005)
        self.assertLessEqual(rep["max_error_ratio"], 1.0)

    def test_closed_sphere_stays_closed(self):
        ball, rep = microdisplace_report(
            sphere_mesh("Ball", radius=1.0, segments=24, rings=16),
            lambda x, y, z, u, v: 0.08 * math.sin(3 * x)
            * math.cos(3 * y) + 0.05 * math.sin(4 * z),
            camera=(0, -4, 2), look_at=(0, 0, 1), dicing_rate=2.0)
        self.assertTrue(rep["manifold"]["closed"])
        self.assertEqual(rep["manifold"]["euler"], 2)
        self.assertGreater(mesh_volume(ball), 3.5)
        self.assertLessEqual(rep["max_error_ratio"], 1.0)
        self.assertFalse(rep["capped"])

    def test_height_grid_and_wrapper_deterministic(self):
        grid = [[math.exp(-6 * ((i / 15 - .5) ** 2 + (j / 15 - .5) ** 2))
                 for i in range(16)] for j in range(16)]
        a = microdisplace(PLANE, grid, camera=(0, -6, 4), dicing_rate=2.0)
        b = microdisplace(PLANE, grid, camera=(0, -6, 4), dicing_rate=2.0)
        self.assertEqual(a.vertices, b.vertices)
        self.assertEqual(a.faces, b.faces)
        self.assertGreater(len(a.faces), 2)

    def test_caps_report_honestly(self):
        out, rep = microdisplace_report(
            PLANE, BUMP, camera=(0, -3, 2.5), scale=0.8,
            dicing_rate=0.25, max_faces=200)
        self.assertLessEqual(len(out.faces), 200)
        self.assertTrue(rep["capped"])
        self.assertGreater(rep["max_error_ratio"], 1.0)

    def test_errors_are_loud(self):
        for bad in (
                lambda: microdisplace(PLANE, BUMP, dicing_rate=0),
                lambda: microdisplace(PLANE, BUMP, dicing_rate=-1),
                lambda: microdisplace(PLANE, BUMP, offscreen_scale=0.5),
                lambda: microdisplace(PLANE, BUMP, fov_degrees=180),
                lambda: microdisplace(PLANE, BUMP, resolution=(0, 1080)),
                lambda: microdisplace(PLANE, BUMP, camera=(0, 0, 0),
                                      look_at=(0, 0, 0)),
                lambda: microdisplace(PLANE, BUMP, camera=(0, 0, 5),
                                      look_at=(0, 0, 0), up=(0, 0, 1)),
                lambda: microdisplace(PLANE, [0, 0, 0, 0]),
                lambda: measure_heightfield_error(PLANE, EXACT, samples=0),
                lambda: measure_heightfield_error(PLANE, 3.0)):
            with self.assertRaises(DisplacementError):
                bad()


class TestVectorDisplace(unittest.TestCase):
    def test_object_space_exact(self):
        plane = plane_mesh("P", size=(2, 2))
        out = vector_displace(plane, (0.1, 0.2, 0.3))
        self.assertEqual(out.vertices[0], (-0.9, -0.8, 0.3))
        # Blender arithmetic: scale * (vector - midlevel)
        out = vector_displace(plane, (1, 1, 1), scale=2.0, midlevel=0.5)
        self.assertEqual(out.vertices[0], (0.0, 0.0, 1.0))

    def test_tangent_space_plane_axes(self):
        # plane UVs: tangent +x, bitangent +y, normal +z, so a
        # tangent-space (0.1, 0.2, 0.3) lands like object space here;
        # the sphere test below separates the two spaces.
        plane = plane_mesh("P", size=(2, 2))
        out = vector_displace(plane, (0.1, 0.2, 0.3), space="tangent")
        for got, want in zip(out.vertices[0], (-0.9, -0.8, 0.3)):
            self.assertAlmostEqual(got, want, places=9)

    def test_tangent_space_sphere_normal_is_radial(self):
        ball = sphere_mesh("S", radius=1.0, segments=48, rings=32)
        out = vector_displace(ball, (0, 0, 0.1), space="tangent")
        # z in tangent space = along normal = radial: identical to
        # scalar normal displacement, volume grows like radius 1.1,
        # and the mesh stays closed
        self.assertEqual(out.vertices, displace(ball, 0.1).vertices)
        expect = 4 / 3 * math.pi * 1.1 ** 3
        self.assertAlmostEqual(mesh_volume(out), expect,
                               delta=0.02 * expect)
        self.assertTrue(manifold_report(out)["closed"])
        # object-space (0,0,0.1) only translates: volume unchanged
        moved = vector_displace(ball, (0, 0, 0.1), space="object")
        self.assertAlmostEqual(mesh_volume(moved), mesh_volume(ball),
                               places=6)

    def test_per_vertex_and_callable(self):
        plane = plane_mesh("P", size=(2, 2))
        out = vector_displace(
            plane, [(0, 0, i * 0.1) for i in range(4)])
        self.assertEqual([round(v[2], 6) for v in out.vertices],
                         [0.0, 0.1, 0.2, 0.3])
        out = vector_displace(
            plane, lambda x, y, z, u, v: (0, 0, u + v))
        self.assertEqual(sorted(v[2] for v in out.vertices),
                         [0.0, 1.0, 1.0, 2.0])

    def test_input_not_mutated(self):
        plane = plane_mesh("P")
        before = list(plane.vertices)
        vector_displace(plane, (1, 2, 3), space="tangent")
        self.assertEqual(plane.vertices, before)

    def test_errors_are_loud(self):
        plane = plane_mesh("P")
        for bad in (
                lambda: vector_displace(plane, (0, 0, 1), space="camera"),
                lambda: vector_displace(plane, [(0, 0, 1)]),
                lambda: vector_displace(plane, (0, 0)),
                lambda: vector_displace(plane, lambda *a: (0, 0)),
                lambda: vector_displace("nope", (0, 0, 1)),
                lambda: vector_displace(plane, (0, 0, float("inf")))):
            with self.assertRaises(DisplacementError):
                bad()


if __name__ == "__main__":
    unittest.main()
