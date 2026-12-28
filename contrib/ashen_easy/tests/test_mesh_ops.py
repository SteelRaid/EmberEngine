"""Tests for contrib/ashen_easy/mesh_ops.py + wave-6 geometry nodes.

    python -m unittest contrib.ashen_easy.tests.test_mesh_ops -v
    # or: python contrib/ashen_easy/tests/test_mesh_ops.py

Boolean/remesh are grid-SDF ops: volumes are checked against analytic
values with a voxel-sized tolerance, watertightness exactly.
Subdivision is exact topology: counts/volumes checked tightly.
"""
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.geometry_nodes import (  # noqa: E402
    Geometry, GeometryNodeError, GeometryNodes, NODE_TYPES,
    transform_geometry,
)
from ashen_easy.mesh_ops import (  # noqa: E402
    MeshOpError, boolean, is_closed, manifold_report, mesh_area,
    mesh_volume, remesh, smooth_mesh, subdivide, weld,
)
from ashen_easy.scene_graph import (  # noqa: E402
    box_mesh, cylinder_mesh, plane_mesh, sphere_mesh,
)


def moved(mesh, dx=0.0, dy=0.0, dz=0.0):
    return transform_geometry(Geometry(mesh=mesh),
                              translate=(dx, dy, dz)).mesh


def unit_cube(dx=0.0):
    return moved(box_mesh("Cube", size=(1, 1, 1)), dx=dx)


class TestMeasureAndWeld(unittest.TestCase):
    def test_weld_merges_split_corners(self):
        cube = box_mesh("Cube", size=(2, 2, 2))
        self.assertEqual(len(cube.vertices), 24)      # split for UVs
        welded = weld(cube)
        self.assertEqual((len(welded.vertices), len(welded.faces)), (8, 6))
        self.assertEqual(len(welded.uv_layers["UVMap"]), 24)

    def test_sphere_poles_weld_closed(self):
        ball = sphere_mesh("Ball", radius=0.8, segments=24, rings=16)
        report = manifold_report(ball)
        self.assertTrue(report["closed"], report)
        self.assertEqual(report["euler"], 2)
        self.assertAlmostEqual(mesh_volume(ball),
                               4 / 3 * math.pi * 0.8 ** 3, delta=0.06)

    def test_volume_area_plane_open(self):
        self.assertAlmostEqual(mesh_volume(unit_cube()), 1.0)
        self.assertAlmostEqual(mesh_area(unit_cube()), 6.0)
        self.assertFalse(is_closed(plane_mesh("P", size=(2, 2))))


class TestBoolean(unittest.TestCase):
    """Two unit cubes offset 0.5 in x: overlap volume is exactly 0.5."""

    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = unit_cube(), unit_cube(dx=0.5)
        cls.results = {op: boolean(cls.a, cls.b, operation=op,
                                   resolution=36)
                       for op in ("union", "difference", "intersect")}

    def test_volumes_match_analytic(self):
        self.assertAlmostEqual(mesh_volume(self.results["union"]), 1.5,
                               delta=0.09)
        self.assertAlmostEqual(mesh_volume(self.results["difference"]),
                               0.5, delta=0.06)
        self.assertAlmostEqual(mesh_volume(self.results["intersect"]),
                               0.5, delta=0.06)

    def test_watertight_and_bounds(self):
        for op, mesh in self.results.items():
            report = manifold_report(mesh)
            self.assertTrue(report["closed"], (op, report))
            self.assertEqual(report["flipped_edges"], 0, op)
        lo, hi = self.results["union"].bounds()
        self.assertAlmostEqual(lo[0], -0.5, delta=0.05)
        self.assertAlmostEqual(hi[0], 1.0, delta=0.05)
        lo, hi = self.results["intersect"].bounds()
        self.assertAlmostEqual(hi[0] - lo[0], 0.5, delta=0.05)

    def test_both_material_slots_used(self):
        mesh = boolean(box_mesh("A", size=(1, 1, 1), color="red"),
                       moved(sphere_mesh("B", radius=0.45, segments=20,
                                         rings=14, color="blue"),
                             dz=0.5),
                       operation="difference", resolution=36)
        self.assertEqual(len(mesh.material_slots), 2)
        self.assertEqual(set(mesh.face_materials), {0, 1})  # cavity = B
        self.assertEqual(len(mesh.uv_layers["UVMap"]), mesh.corner_count)
        self.assertTrue(is_closed(mesh))

    def test_smooth_union_blends(self):
        a = sphere_mesh("A", radius=0.5, segments=20, rings=14)
        b = moved(sphere_mesh("B", radius=0.5, segments=20, rings=14),
                  dx=0.8)
        plain = boolean(a, b, operation="union", resolution=32)
        smooth = boolean(a, b, operation="union", resolution=32,
                         smooth=0.25)
        self.assertGreater(mesh_volume(smooth), mesh_volume(plain))
        self.assertTrue(is_closed(smooth))

    def test_errors_are_loud(self):
        with self.assertRaises(MeshOpError):
            boolean(unit_cube(), unit_cube(), operation="xor")
        with self.assertRaises(MeshOpError):        # open mesh
            boolean(plane_mesh("P"), unit_cube())
        with self.assertRaises(MeshOpError):        # disjoint intersect
            boolean(unit_cube(), unit_cube(dx=5), operation="intersect")
        with self.assertRaises(MeshOpError):        # grid cap
            boolean(unit_cube(), unit_cube(), resolution=400)
        with self.assertRaises(MeshOpError):        # smooth non-union
            boolean(unit_cube(), unit_cube(), operation="difference",
                    smooth=0.2)


class TestRemesh(unittest.TestCase):
    def test_voxel_remesh_sphere(self):
        ball = sphere_mesh("Ball", radius=0.8, segments=24, rings=16)
        out = remesh(ball, resolution=36)
        self.assertTrue(is_closed(out))
        self.assertAlmostEqual(mesh_volume(out), mesh_volume(ball),
                               delta=0.12)
        self.assertTrue(all(len(f) == 4 for f in out.faces))  # quads
        lo, hi = out.bounds()
        self.assertAlmostEqual(hi[2] - lo[2], 1.6, delta=0.08)

    def test_voxel_size_and_smoothing(self):
        out = remesh(cylinder_mesh("C", radius=0.5, height=1.4, sides=24),
                     voxel_size=0.09, smooth_iterations=2)
        self.assertTrue(is_closed(out))
        self.assertAlmostEqual(mesh_volume(out), math.pi * 0.25 * 1.4,
                               delta=0.16)

    def test_cleanup_keeps_surface_exactly(self):
        cube = box_mesh("Cube", size=(2, 2, 2))
        out = remesh(cube, mode="cleanup")
        self.assertEqual((len(out.vertices), len(out.faces)), (8, 6))
        self.assertAlmostEqual(mesh_volume(out), 8.0)
        open_out = remesh(plane_mesh("P"), mode="cleanup")  # open is ok
        self.assertEqual(len(open_out.faces), 1)

    def test_errors(self):
        with self.assertRaises(MeshOpError):
            remesh(plane_mesh("P"))                  # voxel needs closed
        with self.assertRaises(MeshOpError):
            remesh(unit_cube(), mode="quad")
        with self.assertRaises(MeshOpError):
            remesh(unit_cube(), voxel_size=0)


class TestSubdivision(unittest.TestCase):
    def test_catmull_clark_cube(self):
        cube = box_mesh("Cube", size=(2, 2, 2))
        one = subdivide(cube, levels=1)
        # V' = V + E + F = 8+12+6, F' = 4F, all quads, closed, euler 2
        self.assertEqual((len(one.vertices), len(one.faces)), (26, 24))
        self.assertTrue(all(len(f) == 4 for f in one.faces))
        self.assertEqual(manifold_report(one)["euler"], 2)
        self.assertTrue(is_closed(one))
        # CC limit surface pulls corners in: volume < 8, shrinking level
        two = subdivide(cube, levels=2)
        self.assertEqual(len(two.faces), 96)
        self.assertLess(mesh_volume(two), mesh_volume(one))
        self.assertGreater(mesh_volume(two), 2.5)  # CC limit blob
        self.assertEqual(len(two.uv_layers["UVMap"]), two.corner_count)

    def test_catmull_clark_sphere_stays_round(self):
        ball = sphere_mesh("Ball", radius=1.0, segments=16, rings=12)
        out = subdivide(ball, levels=2)
        self.assertTrue(is_closed(out))
        radii = [math.dist(v, (0, 0, 1.0)) for v in out.vertices]
        self.assertLess(max(radii), 1.02)
        self.assertGreater(min(radii), 0.85)

    def test_loop_triangulates_and_quadruples(self):
        cube = box_mesh("Cube", size=(1, 1, 1))
        out = subdivide(cube, levels=1, mode="loop")
        self.assertEqual(len(out.faces), 48)         # 12 tris x4
        self.assertTrue(all(len(f) == 3 for f in out.faces))
        self.assertTrue(is_closed(out))
        self.assertLess(mesh_volume(out), 1.0)       # corners pull in
        self.assertEqual(len(out.uv_layers["UVMap"]), out.corner_count)

    def test_simple_preserves_shape(self):
        cube = box_mesh("Cube", size=(2, 2, 2))
        out = subdivide(cube, levels=2, mode="simple")
        self.assertEqual(len(out.faces), 96)
        self.assertAlmostEqual(mesh_volume(out), 8.0, places=6)
        lo, hi = out.bounds()
        self.assertEqual((lo, hi), ((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0)))

    def test_open_mesh_boundary_rules(self):
        plane = plane_mesh("P", size=(2, 2))
        out = subdivide(plane, levels=1)
        self.assertEqual(len(out.faces), 4)
        lo, hi = out.bounds()                        # boundary stays put
        self.assertEqual((lo, hi), ((-1.0, -1.0, 0.0), (1.0, 1.0, 0.0)))
        loop = subdivide(plane, levels=1, mode="loop")
        self.assertEqual(len(loop.faces), 8)

    def test_material_slots_inherited(self):
        cube = box_mesh("Cube", size=(1, 1, 1), color="gold")
        out = subdivide(cube, levels=1)
        self.assertEqual(len(out.material_slots), 1)
        self.assertEqual(set(out.face_materials), {0})

    def test_errors_and_no_mutation(self):
        cube = box_mesh("Cube", size=(1, 1, 1))
        before = (len(cube.vertices), len(cube.faces))
        subdivide(cube, levels=2)
        self.assertEqual((len(cube.vertices), len(cube.faces)), before)
        for kwargs in ({"levels": 0}, {"levels": 5}, {"mode": "butterfly"}):
            with self.assertRaises(MeshOpError):
                subdivide(cube, **kwargs)


class TestGeometryNodesWave6(unittest.TestCase):
    def test_nodes_registered(self):
        for name in ("boolean", "remesh", "subdivision"):
            self.assertIn(name, NODE_TYPES)

    def test_boolean_node_difference(self):
        g = GeometryNodes("carve")
        cube = g.cube(size=(2, 2, 2), color="gold")
        ball = g.transform(g.sphere(radius=0.8, segments=20, rings=14,
                                    color="red"),
                           translate=(0, 0, 0.7))
        out = g.boolean(cube, ball, operation="difference",
                        resolution=32)
        geo = g.evaluate(out)
        self.assertTrue(is_closed(geo.mesh))
        self.assertLess(mesh_volume(geo.mesh), 8.0)
        self.assertGreater(mesh_volume(geo.mesh), 6.0)
        self.assertEqual(set(geo.mesh.face_materials), {0, 1})

    def test_subdivision_and_remesh_nodes_chain(self):
        g = GeometryNodes("chain")
        cube = g.cube(size=(1, 1, 1))
        smooth = g.subdivision(cube, levels=2)
        geo = g.evaluate(smooth)
        self.assertEqual(len(geo.mesh.faces), 96)
        g2 = GeometryNodes("remesh")
        out = g2.remesh(g2.sphere(radius=0.6, segments=20, rings=14),
                        voxel_size=0.09)
        self.assertTrue(is_closed(g2.evaluate(out).mesh))

    def test_aliases_and_json_round_trip(self):
        g = GeometryNodes("alias")
        out = g.subdiv(g.cube(size=(1, 1, 1)), levels=1)
        self.assertEqual(len(g.evaluate(out).mesh.faces), 24)
        restored = GeometryNodes.from_dict(
            json.loads(json.dumps(g.to_dict())))
        self.assertEqual(len(restored.evaluate().mesh.faces), 24)

    def test_node_errors_wrapped(self):
        g = GeometryNodes("bad")
        out = g.boolean(g.plane(size=(2, 2)), g.cube(size=(1, 1, 1)))
        with self.assertRaises(GeometryNodeError):
            g.evaluate(out)
        g2 = GeometryNodes("bad2")
        out2 = g2.subdivision(g2.scatter(count=5, seed=1))
        with self.assertRaises(GeometryNodeError):
            g2.evaluate(out2)

    def test_smooth_mesh_keeps_closed(self):
        ball = remesh(sphere_mesh("B", radius=0.6, segments=20, rings=14),
                      resolution=32)
        out = smooth_mesh(ball, iterations=3)
        self.assertTrue(is_closed(out))
        self.assertAlmostEqual(mesh_volume(out), mesh_volume(ball),
                               delta=0.08)


if __name__ == "__main__":
    unittest.main(verbosity=2)
