"""Tests for contrib/ashen_easy/displacement.py (wave 11).

    python -m unittest contrib.ashen_easy.tests.test_wave11_displacement
    # or: python contrib/ashen_easy/tests/test_wave11_displacement.py

Ground truths: Blender scale/midlevel arithmetic exactly, bilinear
height-map values exactly, sphere volume vs analytic, adaptive error
estimate <= tolerance, conforming splits (no non-manifold/flipped
edges, Euler preserved, closed stays closed), and adaptive face count
far below the uniform subdivision reaching the same tolerance.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.displacement import (  # noqa: E402
    DisplacementError, HeightMap, adaptive_displace,
    adaptive_displace_report, displace, vertex_normals,
)
from ashen_easy.mesh_ops import manifold_report, mesh_volume, subdivide  # noqa: E402
from ashen_easy.scene_graph import plane_mesh, sphere_mesh  # noqa: E402

BUMP = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))  # noqa: E731


class TestDisplace(unittest.TestCase):
    def test_constant_scale_midlevel_exact(self):
        out = displace(plane_mesh("P", size=(2, 2)), 0.75,
                       scale=2.0, midlevel=0.5)
        # (0.75 - 0.5) * 2 = +0.5 along +z normal, xy untouched
        self.assertEqual(out.vertices,
                         [(-1, -1, 0.5), (1, -1, 0.5),
                          (1, 1, 0.5), (-1, 1, 0.5)])

    def test_midlevel_zeroes_and_negative_scale_inverts(self):
        plane = plane_mesh("P")
        self.assertTrue(all(v[2] == 0 for v in
                            displace(plane, 0.5, midlevel=0.5).vertices))
        self.assertTrue(all(v[2] == -0.25 for v in
                            displace(plane, 0.25, scale=-1).vertices))

    def test_callable_and_direction_vector(self):
        out = displace(plane_mesh("P", size=(2, 2)),
                       lambda x, y, z, u, v: x + 2 * y,
                       direction=(0, 0, 5))  # normalised internally
        got = {(v[0], v[1]): v[2] for v in out.vertices}
        self.assertEqual(got[(-1, -1)], -3.0)
        self.assertEqual(got[(1, 1)], 3.0)

    def test_heightmap_bilinear_exact_and_wrap(self):
        hmap = HeightMap([[0.0, 1.0], [2.0, 3.0]])
        self.assertEqual(hmap.sample(0, 0), 0.0)
        self.assertEqual(hmap.sample(1, 1), 3.0)
        self.assertEqual(hmap.sample(0.5, 0.5), 1.5)
        self.assertEqual(hmap.sample(0.25, 0), 0.25)
        self.assertEqual(hmap.sample(2, 2), 3.0)          # clamped
        wrapped = HeightMap([[0.0, 1.0], [2.0, 3.0]], wrap=True)
        self.assertEqual(wrapped.sample(1.0, 0.0), 0.0)   # tiles
        out = displace(plane_mesh("P"), [[0.0, 1.0], [2.0, 3.0]])
        self.assertEqual(sorted(v[2] for v in out.vertices),
                         [0.0, 1.0, 2.0, 3.0])

    def test_per_vertex_heights(self):
        out = displace(plane_mesh("P"), [0.0, 0.1, 0.2, 0.3])
        self.assertEqual([round(v[2], 6) for v in out.vertices],
                         [0.0, 0.1, 0.2, 0.3])

    def test_sphere_inflates_to_analytic_volume(self):
        ball = sphere_mesh("S", radius=1.0, segments=48, rings=32)
        out = displace(ball, 0.1)     # radius 1 -> ~1.1 along normals
        expect = 4 / 3 * math.pi * 1.1 ** 3
        self.assertAlmostEqual(mesh_volume(out), expect, delta=0.02 * expect)
        self.assertTrue(manifold_report(out)["closed"])

    def test_vertex_normals_unit_and_outward(self):
        ball = sphere_mesh("S", radius=1.0, segments=24, rings=16)
        for pos, n in zip(ball.vertices, vertex_normals(ball)):
            self.assertAlmostEqual(math.sqrt(sum(c * c for c in n)), 1.0)
            centre = (0, 0, 1.0)
            self.assertGreater(sum(n[i] * (pos[i] - centre[i])
                                   for i in range(3)), 0.9)

    def test_input_not_mutated_and_uvs_kept(self):
        plane = plane_mesh("P")
        before = list(plane.vertices)
        out = displace(plane, BUMP, scale=0.5)
        self.assertEqual(plane.vertices, before)
        self.assertEqual(out.uv_layers["UVMap"],
                         plane.uv_layers["UVMap"])

    def test_errors_are_loud(self):
        plane = plane_mesh("P")
        for bad in (lambda: displace(plane, [0.1, 0.2]),
                    lambda: displace(plane, 0.1, direction=(0, 0, 0)),
                    lambda: displace(plane, 0.1, direction="sideways"),
                    lambda: displace("nope", 0.1),
                    lambda: displace(plane, lambda *a: float("nan")),
                    lambda: HeightMap([[1.0]]),
                    lambda: HeightMap([[0, 1], [2]])):
            with self.assertRaises(DisplacementError):
                bad()


class TestAdaptive(unittest.TestCase):
    def test_flat_height_never_subdivides(self):
        out, rep = adaptive_displace_report(
            plane_mesh("P", size=(4, 4)), 0.3, tolerance=0.001)
        self.assertEqual(rep["bisections"], 0)
        self.assertEqual(rep["output_faces"], 2)   # quad -> 2 tris
        self.assertTrue(all(abs(v[2] - 0.3) < 1e-12
                            for v in out.vertices))

    def test_bump_error_bound_and_peak(self):
        out, rep = adaptive_displace_report(
            plane_mesh("P", size=(4, 4)), BUMP,
            scale=0.8, tolerance=0.005)
        self.assertLessEqual(rep["max_error_estimate"], 0.005)
        self.assertGreater(rep["output_faces"], 50)
        self.assertAlmostEqual(max(v[2] for v in out.vertices), 0.8,
                               places=6)           # bump peak sampled
        # density follows the bump: most vertices near the centre
        near = sum(1 for v in out.vertices
                   if math.hypot(v[0], v[1]) < 1.0)
        self.assertGreater(near, 0.6 * len(out.vertices))

    def test_conforming_no_cracks_euler_preserved(self):
        _out, rep = adaptive_displace_report(
            plane_mesh("P", size=(4, 4)), BUMP,
            scale=0.8, tolerance=0.005)
        man = rep["manifold"]
        self.assertEqual(man["nonmanifold_edges"], 0)
        self.assertEqual(man["flipped_edges"], 0)
        self.assertEqual(man["euler"], 1)          # still a disk

    def test_closed_sphere_stays_closed(self):
        ball = sphere_mesh("S", radius=1.0, segments=24, rings=16)
        out, rep = adaptive_displace_report(
            ball, lambda x, y, z, u, v: 0.08 * math.sin(3 * x) * math.cos(3 * y),
            tolerance=0.01)
        self.assertTrue(rep["manifold"]["closed"])
        self.assertEqual(rep["manifold"]["euler"], 2)
        self.assertGreater(mesh_volume(out), 0)
        self.assertLessEqual(rep["max_error_estimate"], 0.01)
        self.assertFalse(rep["capped"])

    def test_adaptive_beats_uniform_at_same_tolerance(self):
        plane = plane_mesh("P", size=(4, 4))
        _out, rep = adaptive_displace_report(
            plane, BUMP, scale=0.8, tolerance=0.005)
        # uniform Simple subdivision until its own midpoint error
        # (same estimator, sampled on the result) meets tolerance
        level, uniform_faces, base = 0, None, plane
        while level < 7:
            level += 1
            base = subdivide(base, levels=1, mode="simple")
            dense = displace(base, BUMP, scale=0.8)
            # exact height vs linear interp at face centroids
            worst = 0.0
            for face in dense.faces:
                pts = [dense.vertices[i] for i in face]
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                exact = 0.8 * math.exp(-8 * (cx * cx + cy * cy))
                worst = max(worst, abs(exact - sum(p[2] for p in pts)
                                       / len(pts)))
            if worst <= 0.005:
                uniform_faces = len(dense.faces)
                break
        self.assertIsNotNone(uniform_faces)
        self.assertLess(rep["output_faces"], uniform_faces / 3)

    def test_height_grid_adaptive_and_caps(self):
        grid = [[math.exp(-6 * ((i / 15 - .5) ** 2 + (j / 15 - .5) ** 2))
                 for i in range(16)] for j in range(16)]
        out, rep = adaptive_displace_report(
            plane_mesh("P", size=(2, 2)), grid, tolerance=0.01)
        self.assertGreater(rep["output_faces"], 2)
        self.assertLessEqual(rep["max_error_estimate"], 0.01)
        capped, rep2 = adaptive_displace_report(
            plane_mesh("P", size=(4, 4)), BUMP, scale=0.8,
            tolerance=1e-6, max_faces=60)
        self.assertLessEqual(len(capped.faces), 60)
        self.assertTrue(rep2["capped"])

    def test_deterministic_and_wrapper(self):
        plane = plane_mesh("P", size=(4, 4))
        a = adaptive_displace(plane, BUMP, scale=0.8, tolerance=0.01)
        b = adaptive_displace(plane, BUMP, scale=0.8, tolerance=0.01)
        self.assertEqual(a.vertices, b.vertices)
        self.assertEqual(a.faces, b.faces)

    def test_errors_are_loud(self):
        plane = plane_mesh("P")
        for bad in (lambda: adaptive_displace(plane, [0, 0, 0, 0]),
                    lambda: adaptive_displace(plane, BUMP, tolerance=0),
                    lambda: adaptive_displace(plane, BUMP, max_levels=99),
                    lambda: adaptive_displace(plane, BUMP, max_faces=1)):
            with self.assertRaises(DisplacementError):
                bad()


if __name__ == "__main__":
    unittest.main()
