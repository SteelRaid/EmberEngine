"""Tests for contrib/ashen_easy/geometry_nodes.py (wave 5).

    python -m unittest contrib.ashen_easy.tests.test_geometry_nodes -v
    # or: python contrib/ashen_easy/tests/test_geometry_nodes.py

No GPU/renderer needed: graphs evaluate to points/mesh/instances.
"""
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.geometry_nodes import (  # noqa: E402
    Geometry, GeometryNodeError, GeometryNodes, NODE_TYPES, cheat_sheet,
    cone_mesh, forest_graph, instance_geometry, join_geometry,
    realize_geometry, transform_geometry,
)
from ashen_easy.scene_graph import box_mesh  # noqa: E402


def tree_graph(count=30, seed=7):
    g = GeometryNodes("t")
    pts = g.scatter(count=count, size=(20, 14), seed=seed,
                    min_distance=1.2, avoid=[(0, 0, 3)])
    pts = g.store_attribute(pts, name="scale", random=(0.7, 1.5), seed=3)
    tree = g.join(g.cylinder(radius=0.09, height=1.1, color="brown"),
                  g.transform(g.cone(radius=0.85, height=2.6,
                                     color="green"),
                              translate=(0, 0, 0.9)), name="Tree")
    return g, g.instance_on_points(pts, tree, scale_attribute="scale",
                                   rotation_z=(0, 360), seed=5)


class TestGraphBasics(unittest.TestCase):
    def test_scatter_transform_join_instance_chain(self):
        g, out = tree_graph()
        geo = g.evaluate(out)
        self.assertEqual(len(geo.instances), 30)
        self.assertIsNone(geo.points)               # points consumed
        self.assertEqual(len({id(i.mesh) for i in geo.instances}), 1)
        self.assertEqual(geo.instances[0].mesh.name, "Tree")
        for inst in geo.instances:                  # avoid clearing kept
            self.assertGreaterEqual(math.hypot(*inst.position[:2]), 3 - 1e-9)
            self.assertIn("scale", inst.attributes)
        order = g.last_stats["order"]
        self.assertEqual(order[-1], out.id)
        self.assertLess(order.index("scatter"), order.index(out.id))

    def test_deterministic_per_seed(self):
        g1, o1 = tree_graph(seed=7)
        g2, o2 = tree_graph(seed=7)
        g3, o3 = tree_graph(seed=8)
        pos = lambda geo: [i.position for i in geo.instances]  # noqa: E731
        self.assertEqual(pos(g1.evaluate(o1)), pos(g2.evaluate(o2)))
        self.assertNotEqual(pos(g1.evaluate(o1)), pos(g3.evaluate(o3)))

    def test_manual_add_connect_evaluate(self):
        g = GeometryNodes()
        g.add_node("scatter", "pts", count=10, seed=1)
        g.add_node("cube", "box", size=(0.4, 0.4, 0.4), color="gold")
        g.add_node("instance_on_points", "inst")
        g.connect("pts", "inst", "points")
        g.connect("box", "inst", "instance")
        self.assertEqual(len(g.evaluate("inst").instances), 10)

    def test_json_round_trip_identical(self):
        g, out = forest_graph(count=25)
        before = g.evaluate(out).describe()
        data = json.loads(json.dumps(g.to_dict()))
        after = GeometryNodes.from_dict(data).evaluate().describe()
        self.assertEqual(before, after)

    def test_group_input_and_value_vector_sockets(self):
        g = GeometryNodes()
        src = g.group_input(name="geo")
        moved = g.transform(src, g.vector(value=(1, 2, 0)),
                            g.value(value=2.0))
        geo = g.evaluate(moved, inputs={
            "geo": Geometry(mesh=box_mesh("B", size=(1, 1, 1)))})
        lo, hi = geo.bounds()
        self.assertEqual((lo, hi), ((0.0, 1.0, 0.0), (2.0, 3.0, 2.0)))
        with self.assertRaisesRegex(GeometryNodeError, "not supplied"):
            g.evaluate(moved)

    def test_ref_add_joins_and_evaluates(self):
        g = GeometryNodes()
        geo = (g.cube(color="red")
               + g.transform(g.cube(color="blue"),
                             translate=(2, 0, 0))).evaluate()
        self.assertEqual(len(geo.mesh.faces), 12)
        self.assertEqual(len(geo.mesh.material_slots), 2)
        self.assertEqual(geo.mesh.face_materials, [0] * 6 + [1] * 6)


class TestTransformJoinRealize(unittest.TestCase):
    def test_transform_all_domains_exact(self):
        g, out = tree_graph(count=5)
        geo = g.evaluate(out)
        moved = transform_geometry(geo, translate=(10, 0, 1),
                                   rotation=(0, 0, 90), scale=2)
        for before, after in zip(geo.instances, moved.instances):
            x, y, z = before.position
            self.assertAlmostEqual(after.position[0], 10 - 2 * y)
            self.assertAlmostEqual(after.position[1], 2 * x)
            self.assertAlmostEqual(after.position[2], 1 + 2 * z)

    def test_mirror_keeps_outward_normals(self):
        geo = Geometry(mesh=box_mesh("B", size=(1, 1, 1)))
        mirrored = transform_geometry(geo, scale=(-1, 1, 1))
        top = mirrored.mesh.face_normal(1)          # top face stays +z
        self.assertAlmostEqual(top[2], 1.0)
        self.assertEqual(mirrored.bounds()[0][0], -0.5)

    def test_join_merges_slots_uvs_attributes(self):
        a, b = box_mesh("A", color="red"), box_mesh("B", color="blue")
        a.add_attribute("face", "heat", [1.0] * 6)
        geo = join_geometry(Geometry(mesh=a), Geometry(mesh=b))
        self.assertEqual(len(geo.mesh.vertices), 48)
        self.assertEqual(len(geo.mesh.material_slots), 2)
        self.assertEqual(len(geo.mesh.uv_layers["UVMap"]), 48)
        self.assertEqual(geo.mesh.attributes["face"]["heat"],
                         [1.0] * 6 + [None] * 6)

    def test_realize_bakes_instances(self):
        g, out = tree_graph(count=10)
        geo = g.evaluate(out)
        baked = realize_geometry(geo)
        self.assertEqual(baked.instances, [])
        self.assertEqual(len(baked.mesh.faces),
                         sum(len(i.mesh.faces) for i in geo.instances))
        self.assertEqual(len(baked.mesh.uv_layers["UVMap"]),
                         baked.mesh.corner_count)
        lo, hi = baked.bounds()
        self.assertGreater(hi[2], 2.0)              # trees have height
        self.assertEqual(lo[2], 0.0)

    def test_instance_pick_attribute_and_variants(self):
        g = GeometryNodes()
        pts = g.points(positions=[(0, 0, 0), (2, 0, 0), (4, 0, 0)],
                       attributes={"pick": [0, 1, 0]})
        out = g.instance_on_points(pts, g.cube(name="A"),
                                   g.sphere(name="B", segments=8, rings=6),
                                   pick_attribute="pick")
        geo = g.evaluate(out)
        self.assertEqual([i.attributes["instance_index"]
                          for i in geo.instances], [0, 1, 0])
        self.assertEqual([i.mesh.name for i in geo.instances],
                         ["A", "B", "A"])

    def test_keep_points_and_base_mesh_pass_through(self):
        g = GeometryNodes()
        pts = g.scatter(count=4, seed=1)
        out = g.instance_on_points(pts, g.cube(), keep_points=True)
        geo = g.evaluate(out)
        self.assertEqual(len(geo.points), 4)
        self.assertEqual(len(geo.instances), 4)


class TestAttributeNodes(unittest.TestCase):
    def test_store_delete_set_position(self):
        g = GeometryNodes()
        pts = g.scatter(count=100, size=(10, 10), seed=2)
        pts = g.store_attribute(pts, name="dist", distance_to=(0, 0, 0))
        kept = g.delete(pts, attribute="dist", hi=3.0)
        geo = g.evaluate(kept)
        self.assertTrue(0 < len(geo.points) < 100)
        self.assertTrue(all(math.hypot(x, y) <= 3.0 + 1e-9
                            for x, y, _ in geo.points.positions))
        lifted = g.evaluate(g.set_position(kept, offset=(0, 0, 2)))
        self.assertTrue(all(z == 2.0 for _, _, z
                            in lifted.points.positions))

    def test_delete_instances_by_random(self):
        g, out = tree_graph(count=40)
        geo = g.evaluate(g.delete(out, attribute="random", lo=0.5,
                                  domain="instances"))
        self.assertTrue(0 < len(geo.instances) < 40)
        self.assertTrue(all(i.attributes["random"] >= 0.5
                            for i in geo.instances))

    def test_mesh_to_points_and_bounding_box(self):
        g = GeometryNodes()
        pts = g.evaluate(g.mesh_to_points(g.cube(size=(2, 2, 2)),
                                          mode="face_centers"))
        self.assertEqual(len(pts.points), 6)
        self.assertIn((0.0, 0.0, 2.0), pts.points.positions)
        box = g.evaluate(g.bounding_box(
            g.transform(g.sphere(radius=1.0), translate=(5, 0, 0))))
        lo, hi = box.bounds()
        self.assertAlmostEqual(lo[0], 4.0)
        self.assertAlmostEqual(hi[0], 6.0)

    def test_duplicate_array_and_switch_and_count(self):
        g = GeometryNodes()
        row = g.duplicate(g.cube(size=(0.5, 0.5, 0.5)), count=5,
                          offset=(1.0, 0, 0))
        geo = g.evaluate(row)
        self.assertEqual(len(geo.mesh.faces), 30)
        self.assertAlmostEqual(geo.bounds()[1][0], 4.25)
        pick = g.switch(g.cube(name="On"), g.sphere(name="Off"),
                        switch=False)
        self.assertEqual(g.evaluate(pick).mesh.name, "Off")
        n = g.count(g.scatter(count=17, seed=1), domain="points")
        self.assertEqual(g.evaluate(n), 17.0)

    def test_grid_and_ring_points(self):
        g = GeometryNodes()
        self.assertEqual(len(g.evaluate(
            g.grid_points(rows=3, cols=4)).points), 12)
        ring = g.evaluate(g.ring_points(count=8, radius=5))
        self.assertTrue(all(abs(math.hypot(x, y) - 5) < 1e-9
                            for x, y, _ in ring.points.positions))


class TestSceneGraphBridge(unittest.TestCase):
    def test_instances_share_mesh_data(self):
        g, out = forest_graph(count=30)
        geo = g.evaluate(out)
        scene = geo.to_scene_graph()
        desc = scene.describe()
        self.assertEqual(desc["objects"], len(geo.instances) + 1)
        self.assertEqual(desc["meshes"], 4)   # ground + pine/oak/rock
        self.assertEqual(desc["evaluated"], desc["objects"])
        self.assertTrue(scene.check()["ok"])

    def test_forest_preset_counts(self):
        g, out = forest_graph(count=40, seed=7)
        geo = g.evaluate(out)
        self.assertEqual(len(geo.instances), 50)    # 40 trees + 10 rocks
        self.assertEqual(len({id(i.mesh) for i in geo.instances}), 3)
        self.assertEqual(g.describe()["nodes"], 16)


class TestErrors(unittest.TestCase):
    def test_unknown_node_param_socket_suggest(self):
        g = GeometryNodes()
        with self.assertRaisesRegex(GeometryNodeError, "Did you mean"):
            g.add_node("scater")
        with self.assertRaisesRegex(GeometryNodeError, "colour"):
            g.cube(colour="red")
        a, b = g.cube(), g.transform()
        with self.assertRaisesRegex(GeometryNodeError, "no input socket"):
            g.connect(a, b, "geometri")

    def test_type_mismatch_and_double_connect(self):
        g = GeometryNodes()
        with self.assertRaisesRegex(GeometryNodeError, "type mismatch"):
            g.connect(g.value(value=1), g.transform(), "geometry")
        a, b, t = g.cube(), g.sphere(), g.transform()
        g.connect(a, t)
        with self.assertRaisesRegex(GeometryNodeError, "only one"):
            g.connect(b, t)

    def test_cycle_missing_input_ambiguous_output(self):
        g = GeometryNodes()
        a, b = g.transform(), g.transform()
        g.connect(a, b)
        g.connect(b, a)
        with self.assertRaisesRegex(GeometryNodeError, "cycle"):
            g.evaluate(b)
        g2 = GeometryNodes()
        t = g2.transform()
        with self.assertRaisesRegex(GeometryNodeError, "not connected"):
            g2.evaluate(t)
        g2.cube()
        with self.assertRaisesRegex(GeometryNodeError, "needs an output"):
            g2.evaluate()

    def test_bad_instance_inputs(self):
        with self.assertRaisesRegex(GeometryNodeError, "no points"):
            instance_geometry(Geometry(mesh=box_mesh("B")),
                              [Geometry(mesh=box_mesh("C"))])
        g = GeometryNodes()
        out = g.instance_on_points(g.scatter(count=3, seed=1),
                                   g.cube(), scale_attribute="nope")
        with self.assertRaisesRegex(GeometryNodeError, "scale"):
            g.evaluate(out)

    def test_cone_and_cheat_sheet(self):
        cone = cone_mesh(radius=1, height=2, sides=8)
        self.assertEqual(len(cone.faces), 9)
        self.assertEqual(cone.bounds(), ((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0)))
        sheet = cheat_sheet()
        for name in NODE_TYPES:
            self.assertIn(name, sheet)


if __name__ == "__main__":
    unittest.main(verbosity=2)
