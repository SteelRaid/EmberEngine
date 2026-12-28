"""Wave16 A06 tests: arbitrary GN graph fields/attributes,
delete/duplicate/switch, attribute store/filter, budget/RSS stats.

    python3 -m unittest contrib.ashen_easy.tests.test_wave16_a06_geometry_nodes
    # or: python3 contrib/ashen_easy/tests/test_wave16_a06_geometry_nodes.py
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.geometry_nodes import (  # noqa: E402
    Geometry, GeometryNodeError, GeometryNodes, domain_size,
)
from ashen_easy.scene_graph import box_mesh  # noqa: E402
from ashen_easy.wave16_a06_geometry_nodes import (  # noqa: E402
    Budget, BudgetExceeded, Wave16GeometryNodes, attribute_schema,
    cheat_sheet_wave16, delete_elements, duplicate_elements,
    field_expression, filter_attributes, has_attribute,
    remove_attribute, rename_attribute, store_attribute_filtered,
    switch_any, validate_graph,
)


def points_geo():
    g = Wave16GeometryNodes("pts")
    pts = g.points(positions=[(i, 0, 0) for i in range(5)],
                   attributes={"height": [0.5, 1.0, 2.0, 3.0, 4.0],
                               "tmp_junk": [9] * 5})
    return g, pts, g.evaluate(pts)


class TestFieldExpression(unittest.TestCase):
    def test_arbitrary_expression_all_constructs(self):
        _g, _pts, geo = points_geo()
        field = field_expression(
            "clamp(height * 2 + index * 0.1, 0, 5) "
            "if index % 2 == 0 else 0.25")
        self.assertEqual(field.evaluate(geo),
                         [1.0, 0.25, 4.2, 0.25, 5.0])
        field = field_expression(
            "vec(position.x, normal.z, length(vec(3, 4, 0)))")
        self.assertEqual(field.evaluate(geo)[2], (2.0, 1.0, 5.0))
        field = field_expression(
            "attr('missing', 7) + (1 if height > 1.5 and not "
            "index == 4 else 0)")
        self.assertEqual(field.evaluate(geo), [7, 7, 8, 8, 7])
        field = field_expression(
            "map_range(noise(seed=3, scale=0.5), 0, 1, 10, 20) "
            "+ random(seed=1, min=0, max=0)")
        values = field.evaluate(geo)
        self.assertTrue(all(10 <= v <= 20 for v in values))
        self.assertEqual(values, field.evaluate(geo))   # deterministic
        chained = field_expression("0.5 < height < 3.5")
        self.assertEqual(chained.evaluate(geo),
                         [False, True, True, True, False])

    def test_expression_rejects_unsafe_and_unknown(self):
        for expr in ("__import__('os')", "position.__class__",
                     "height[0]", "eval('1')", "[x for x in height]",
                     "clamp(height)", "unknown_fn(height)", ""):
            with self.assertRaises(GeometryNodeError, msg=expr):
                field_expression(expr)


class TestStoreFilterAttributes(unittest.TestCase):
    def test_store_filtered_preserves_unselected_and_default(self):
        _g, _pts, geo = points_geo()
        out = store_attribute_filtered(
            geo, [10, 20, 30, 40, 50], name="score",
            selection=[True, False, True, False, True], default=-1,
            data_type="int")
        self.assertEqual(out.points.attributes["score"],
                         [10, -1, 30, -1, 50])
        again = store_attribute_filtered(
            out, 99, name="score", selection=[False, True, False,
                                               False, False])
        self.assertEqual(again.points.attributes["score"],
                         [10, 99, 30, -1, 50])
        # input not mutated
        self.assertNotIn("score", geo.points.attributes)

    def test_store_filtered_mesh_and_instance_domains(self):
        geo = Geometry(mesh=box_mesh("Box", size=(1, 1, 1)))
        out = store_attribute_filtered(
            geo, [1, 2, 3, 4, 5, 6], name="face_id", domain="faces",
            selection=[True, False] * 3, default=0, data_type="int")
        self.assertEqual(out.mesh.attributes["face"]["face_id"],
                         [1, 0, 3, 0, 5, 0])
        self.assertEqual(attribute_schema(out)["faces"]["face_id"],
                         {"type": "int", "count": 6})
        self.assertTrue(has_attribute(out, "face_id", "faces"))
        self.assertFalse(has_attribute(out, "face_id", "points"))
        with self.assertRaises(GeometryNodeError):
            store_attribute_filtered(geo, 1, name="x", domain="edges")

    def test_filter_remove_rename(self):
        _g, _pts, geo = points_geo()
        out = filter_attributes(geo, remove="tmp_*")
        self.assertEqual(sorted(out.points.attributes), ["height"])
        out = filter_attributes(geo, keep=["height"])
        self.assertEqual(sorted(out.points.attributes), ["height"])
        out = rename_attribute(geo, "height", "tower_height")
        self.assertIn("tower_height", out.points.attributes)
        with self.assertRaises(GeometryNodeError):
            rename_attribute(geo, "height", "tmp_junk")
        with self.assertRaises(GeometryNodeError):
            remove_attribute(geo, "nope")
        self.assertIsNotNone(
            remove_attribute(geo, "nope", missing="ignore"))


class TestDeleteDuplicate(unittest.TestCase):
    def test_delete_points_blender_semantics(self):
        _g, _pts, geo = points_geo()
        out = delete_elements(geo,
                              field_expression("index % 2 == 0"))
        self.assertEqual([p[0] for p in out.points.positions],
                         [1.0, 3.0])
        empty = delete_elements(geo, True)
        self.assertEqual(len(empty.points), 0)
        kept = delete_elements(geo, True, invert=True)
        self.assertEqual(len(kept.points), 5)

    def test_delete_faces_vertices_edges_preserves_uv(self):
        geo = Geometry(mesh=box_mesh("Box", size=(1, 1, 1),
                                     color="teal"))
        out = delete_elements(geo, [True] + [False] * 5,
                              domain="faces")
        self.assertEqual(len(out.mesh.faces), 5)
        self.assertEqual(len(out.mesh.uv_layers["UVMap"]),
                         out.mesh.corner_count)
        gone = delete_elements(geo, True, domain="faces")
        self.assertIsNone(gone.mesh)
        self.assertTrue(gone.is_empty())
        edges = domain_size(geo, "edges")
        out = delete_elements(
            geo, [i == 0 for i in range(edges)], domain="edges")
        self.assertEqual(len(out.mesh.faces), 5)

    def test_duplicate_points_amount_field_and_selection(self):
        _g, _pts, geo = points_geo()
        out = duplicate_elements(
            geo, amount=field_expression("1 + (height > 1.5)"),
            selection=field_expression("index != 0"),
            offset=(0, 1, 0))
        self.assertEqual(len(out.points), 8)
        self.assertEqual(out.points.attributes["duplicate_index"],
                         [0, 0, 0, 1, 0, 1, 0, 1])
        self.assertEqual(out.points.attributes["duplicate_source"],
                         [0, 1, 2, 2, 3, 3, 4, 4])
        self.assertIn((2.0, 1.0, 0.0), out.points.positions)
        zero = duplicate_elements(geo, amount=0,
                                  selection=[True, False, False,
                                             False, False])
        self.assertEqual(len(zero.points), 4)
        with self.assertRaises(BudgetExceeded):
            duplicate_elements(geo, amount=100, max_output=10)

    def test_duplicate_faces_and_instances(self):
        geo = Geometry(mesh=box_mesh("Box", size=(1, 1, 1)))
        geo = store_attribute_filtered(
            geo, [10, 20, 30, 40, 50, 60], name="face_id",
            domain="faces")
        out = duplicate_elements(
            geo, domain="faces", amount=2,
            selection=[True, False, False, False, False, True],
            offset=(2, 0, 0))
        self.assertEqual(len(out.mesh.faces), 8)
        self.assertEqual(out.mesh.attributes["face"]["face_id"],
                         [10, 10, 20, 30, 40, 50, 60, 60])
        self.assertEqual(len(out.mesh.uv_layers["UVMap"]),
                         out.mesh.corner_count)
        g = Wave16GeometryNodes()
        pts = g.points(positions=[(0, 0, 0), (2, 0, 0)])
        inst = g.evaluate(g.instance_on_points(
            pts, g.cube(size=(1, 1, 1))))
        dup = duplicate_elements(inst, domain="instances",
                                 amount=[3, 1], offset=(0, 0, 2))
        self.assertEqual([i.position for i in dup.instances],
                         [(0, 0, 0), (0, 0, 2), (0, 0, 4), (2, 0, 0)])
        with self.assertRaises(GeometryNodeError):
            duplicate_elements(geo, domain="corners")


class TestGraphSwitchBudget(unittest.TestCase):
    def test_lazy_switch_never_evaluates_unchosen_branch(self):
        g, pts, _geo = points_geo()
        bad = g.group_input(name="missing")   # errors if evaluated
        out = g.switch_geometry(pts, bad, switch=True)
        geo = g.evaluate(out)
        self.assertEqual(len(geo.points), 5)
        self.assertEqual(g.last_stats["skipped"], [bad.id])
        # base switch node is lazy too in this graph class
        out2 = g.switch(pts, bad, switch=True)
        self.assertEqual(len(g.evaluate(out2).points), 5)
        # ...but the plain evaluator still evaluates both branches
        plain = GeometryNodes()
        p = plain.points(positions=[(0, 0, 0)])
        b = plain.group_input(name="missing")
        with self.assertRaises(GeometryNodeError):
            plain.evaluate(plain.switch_geometry(p, b, switch=True))

    def test_switch_value_vector_and_attribute_exists(self):
        g, pts, _geo = points_geo()
        value = g.switch_value(
            true_value=7, false_value=3,
            switch=g.attribute_exists(pts, name="height"))
        self.assertEqual(g.evaluate(value), 7.0)
        value = g.switch_value(
            true_value=7, false_value=3,
            switch=g.attribute_exists(pts, name="nope"))
        self.assertEqual(g.evaluate(value), 3.0)
        vec = g.switch_vector(true_value=(1, 2, 3),
                              false_value=(0, 0, 0), switch=False)
        self.assertEqual(g.evaluate(vec), (0.0, 0.0, 0.0))
        self.assertEqual(switch_any(True, 1.5, 2.5), 1.5)
        with self.assertRaises(GeometryNodeError):
            switch_any(True, 1.5, (0, 0, 0))

    def test_budget_and_stats(self):
        g, pts, _geo = points_geo()
        dup = g.duplicate_elements(pts, amount=4)
        geo = g.evaluate(dup, budget=Budget(max_elements=100,
                                            max_seconds=30,
                                            max_rss_mib=100_000))
        self.assertEqual(len(geo.points), 20)
        stats = g.last_stats
        self.assertGreater(stats["rss_mib_end"], 0)
        self.assertGreaterEqual(stats["rss_mib_peak"],
                                stats["rss_mib_end"] - 1)
        self.assertIn("seconds", stats["nodes"][dup.id])
        with self.assertRaises(BudgetExceeded):
            g.evaluate(dup, max_elements=10)
        with self.assertRaises(BudgetExceeded):
            g.evaluate(dup, max_nodes=1)
        with self.assertRaises(BudgetExceeded):
            g.evaluate(dup, max_rss_mib=0.001)

    def test_validate_and_json_round_trip(self):
        g = Wave16GeometryNodes("city")
        pts = g.grid_points(rows=3, cols=4, spacing=1.5)
        height = g.field_expression(
            expression="clamp(0.5 + noise(seed=3, scale=0.4) * 2, "
                       "0.3, 3)")
        pts = g.store_attribute_filtered(
            pts, height, name="height",
            selection=g.field_expression(expression="index % 5 != 0"),
            default=0.3)
        pts = g.duplicate_elements(
            pts, amount=2, offset=(0.2, 0.2, 0),
            selection=g.field_expression(expression="height > 1.8"))
        pts = g.filter_attributes(pts, remove="tmp_*")
        out = g.delete_elements(
            pts, g.field_expression(
                expression="duplicate_index > 0 and height < 2.2"))
        g.set_output(out)
        report = validate_graph(g)
        self.assertTrue(report["ok"])
        self.assertEqual(report["unreachable"], [])
        before = g.evaluate()
        data = json.loads(json.dumps(g.to_dict()))
        after = Wave16GeometryNodes.from_dict(data).evaluate()
        self.assertEqual(before.points.positions,
                         after.points.positions)
        self.assertEqual(before.points.attributes,
                         after.points.attributes)
        self.assertIn("field_expression", cheat_sheet_wave16())


if __name__ == "__main__":
    unittest.main(verbosity=2)
