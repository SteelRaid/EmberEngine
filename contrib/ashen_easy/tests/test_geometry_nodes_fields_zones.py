"""Tests: GN fields-as-sockets + Repeat Zone + Simulation Zone.

    python -m unittest contrib.ashen_easy.tests.test_geometry_nodes_fields_zones -v
    # or: python contrib/ashen_easy/tests/test_geometry_nodes_fields_zones.py
"""
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.geometry_nodes import (  # noqa: E402
    Field, Geometry, GeometryNodeError, GeometryNodes, RepeatZone,
    SimulationZone, attribute_field, constant_field, evaluate_field,
    index_field, math_field, position_field, random_field, repeat_zone,
    simulation_zone, transform_geometry, vector_field, zone_field,
)
from ashen_easy.scatter import PointCloud  # noqa: E402
from ashen_easy.scene_graph import box_mesh  # noqa: E402


def points_geo(positions, **attrs):
    return Geometry(points=PointCloud(
        [tuple(p) for p in positions],
        {k: list(v) for k, v in attrs.items()}))


def gravity_body(inner, cur):
    """velocity -= g*dt; position += velocity*dt (semi-implicit)."""
    vel = inner.field_math(
        inner.field_attribute(name="velocity"),
        inner.field_math(inner.field_constant(value=9.8),
                         inner.field_zone(name="delta_time"),
                         operation="multiply"),
        operation="subtract")
    cur = inner.store_attribute(cur, vel, name="velocity")
    offset = inner.field_vector(z=inner.field_math(
        inner.field_attribute(name="velocity"),
        inner.field_zone(name="delta_time"), operation="multiply"))
    return inner.set_position(cur, offset_field=offset)


class TestFieldPython(unittest.TestCase):
    def setUp(self):
        self.geo = points_geo([(0, 0, 1), (3, 4, 0), (6, 0, 2)],
                              scale=[1.0, 2.0, 3.0])

    def test_position_index_attribute_random(self):
        self.assertEqual(position_field().evaluate(self.geo),
                         [(0, 0, 1), (3, 4, 0), (6, 0, 2)])
        self.assertEqual(index_field().evaluate(self.geo), [0, 1, 2])
        self.assertEqual(attribute_field("scale").evaluate(self.geo),
                         [1.0, 2.0, 3.0])
        a = random_field(seed=3, min=0.7, max=1.5).evaluate(self.geo)
        b = random_field(seed=3, min=0.7, max=1.5).evaluate(self.geo)
        self.assertEqual(a, b)                      # deterministic
        self.assertTrue(all(0.7 <= v <= 1.5 for v in a))
        self.assertNotEqual(a, random_field(seed=4, min=0.7, max=1.5)
                            .evaluate(self.geo))

    def test_operators_scalar_vector_compare_clamp(self):
        self.assertEqual((index_field() * 2 + 1).evaluate(self.geo),
                         [1, 3, 5])
        self.assertEqual((10 - index_field()).evaluate(self.geo),
                         [10, 9, 8])
        self.assertEqual(position_field().length().evaluate(self.geo),
                         [1.0, 5.0, math.sqrt(40)])
        self.assertEqual(position_field().component("z")
                         .evaluate(self.geo), [1.0, 0.0, 2.0])
        self.assertEqual((position_field() + (0, 0, 10))
                         .evaluate(self.geo)[0], (0, 0, 11))
        self.assertEqual((attribute_field("scale") >= 2)
                         .evaluate(self.geo), [False, True, True])
        self.assertEqual((index_field() * 10).clamp(0, 15)
                         .evaluate(self.geo), [0, 10, 15])
        self.assertEqual(vector_field(x=index_field(), z=2)
                         .evaluate(self.geo),
                         [(0.0, 0.0, 2.0), (1.0, 0.0, 2.0),
                          (2.0, 0.0, 2.0)])
        self.assertEqual(position_field().dot((0, 0, 1))
                         .evaluate(self.geo), [1, 0, 2])
        self.assertEqual(math_field("sqrt", constant_field(9))
                         .evaluate(self.geo), [3.0, 3.0, 3.0])

    def test_domains_vertices_faces_instances(self):
        geo = Geometry(mesh=box_mesh("B", size=(2, 2, 2)))
        self.assertEqual(len(position_field()
                             .evaluate(geo, domain="vertices")), 24)
        self.assertEqual(len(index_field()
                             .evaluate(geo, domain="faces")), 6)
        g = GeometryNodes()
        inst = g.evaluate(g.instance_on_points(
            g.points(positions=[(0, 0, 0), (5, 0, 0)]), g.cube()))
        self.assertEqual(position_field().component("x")
                         .evaluate(inst, domain="instances"), [0.0, 5.0])

    def test_field_errors_and_spec_round_trip(self):
        with self.assertRaisesRegex(GeometryNodeError, "not found"):
            attribute_field("nope").evaluate(self.geo)
        self.assertEqual(attribute_field("nope", default=7)
                         .evaluate(self.geo), [7, 7, 7])
        with self.assertRaisesRegex(GeometryNodeError, "no points"):
            index_field().evaluate(Geometry(mesh=box_mesh("B")))
        with self.assertRaisesRegex(GeometryNodeError, "unknown"):
            math_field("frobnicate", index_field())
        field = (index_field() + 0.5).clamp(0, 2)
        restored = Field.from_dict(json.loads(json.dumps(field.to_dict())))
        self.assertEqual(restored.evaluate(self.geo),
                         field.evaluate(self.geo))
        with self.assertRaisesRegex(GeometryNodeError, "zone field"):
            zone_field("delta_time").evaluate(self.geo)
        self.assertEqual(zone_field("delta_time")
                         .evaluate(self.geo, zone={"delta_time": 0.5}),
                         [0.5, 0.5, 0.5])
        self.assertEqual(evaluate_field(index_field(), self.geo),
                         [0, 1, 2])


class TestFieldSockets(unittest.TestCase):
    def test_store_delete_set_position_via_fields(self):
        g = GeometryNodes()
        pts = g.points(positions=[(i, 0, 0) for i in range(5)])
        scale = g.field_math(g.field_index(),
                             g.field_constant(value=0.5),
                             operation="add")
        geo = g.evaluate(g.store_attribute(pts, scale, name="scale"))
        self.assertEqual(geo.points.attributes["scale"],
                         [0.5, 1.5, 2.5, 3.5, 4.5])
        sel = g.field_math(g.field_index(), g.field_constant(value=2),
                           operation="greater_equal")
        kept = g.evaluate(g.delete(pts, selection=sel))
        self.assertEqual([p[0] for p in kept.points.positions],
                         [2.0, 3.0, 4.0])
        # position field: z = x^2
        x = g.field_component(g.field_position(), axis="x")
        pos = g.field_vector(x=x, z=g.field_math(x, x,
                                                 operation="multiply"))
        lifted = g.evaluate(g.set_position(pts, position=pos))
        self.assertEqual([p[2] for p in lifted.points.positions],
                         [0.0, 1.0, 4.0, 9.0, 16.0])

    def test_instance_scale_and_rotation_fields(self):
        g = GeometryNodes()
        pts = g.points(positions=[(0, 0, 0), (3, 0, 0)])
        scale = g.field_math(g.field_index(),
                             g.field_constant(value=1), operation="add")
        geo = g.evaluate(g.instance_on_points(
            pts, g.cube(size=(1, 1, 1)), scale_field=scale))
        self.assertEqual([i.bounds()[1][2] for i in geo.instances],
                         [1.0, 2.0])                # heights 1x, 2x
        g2 = GeometryNodes()
        pts2 = g2.points(positions=[(0, 0, 0)])
        rot = g2.field_constant(value=(0, 0, 90))
        geo2 = g2.evaluate(g2.instance_on_points(
            pts2, g2.cube(size=(2, 1, 1)), rotation_field=rot))
        lo, hi = geo2.instances[0].bounds()        # 90deg: x/y swap
        self.assertAlmostEqual(hi[0] - lo[0], 1.0)
        self.assertAlmostEqual(hi[1] - lo[1], 2.0)

    def test_store_on_instances_and_vertices(self):
        g = GeometryNodes()
        inst = g.instance_on_points(
            g.points(positions=[(0, 0, 0), (1, 0, 0), (2, 0, 0)]),
            g.cube())
        tagged = g.store_attribute(inst, g.field_index(), name="tag",
                                   domain="instances")
        geo = g.evaluate(tagged)
        self.assertEqual([i.attributes["tag"] for i in geo.instances],
                         [0, 1, 2])
        g2 = GeometryNodes()
        mesh_geo = g2.store_attribute(
            g2.cube(size=(2, 2, 2)),
            g2.field_component(g2.field_position(), axis="z"),
            name="height", domain="vertices")
        geo2 = g2.evaluate(mesh_geo)
        self.assertEqual(sorted(set(geo2.mesh.attributes["point"]
                                    ["height"])), [0.0, 2.0])

    def test_field_graph_json_and_type_mismatch(self):
        g = GeometryNodes()
        pts = g.points(positions=[(0, 0, 0), (1, 0, 0)])
        out = g.store_attribute(
            pts, g.field_math(g.field_index(),
                              g.field_constant(value=0.5),
                              operation="add"), name="scale")
        g.set_output(out)
        before = g.evaluate().points.attributes["scale"]
        after = GeometryNodes.from_dict(
            json.loads(json.dumps(g.to_dict()))).evaluate()
        self.assertEqual(after.points.attributes["scale"], before)
        with self.assertRaisesRegex(GeometryNodeError, "type mismatch"):
            g.connect(g.field_index(), g.transform(), "geometry")


class TestRepeatZone(unittest.TestCase):
    def test_python_repeat_accumulates_and_zero_is_copy(self):
        geo = Geometry(mesh=box_mesh("B", size=(1, 1, 1)))
        moved = repeat_zone(geo, 4, lambda g, zone: transform_geometry(
            g, translate=(1, 0, 0)))
        self.assertEqual(moved.bounds()[0][0], 3.5)
        same = repeat_zone(geo, 0, lambda g, zone: g)
        self.assertEqual(same.bounds(), geo.bounds())
        self.assertIsNot(same, geo)
        seen = []
        RepeatZone(3, lambda g, zone: seen.append(zone["iteration"])
                   or g).run(geo)
        self.assertEqual(seen, [0, 1, 2])

    def test_graph_repeat_staircase_with_iteration(self):
        g = GeometryNodes()
        out = g.repeat(
            g.cube(size=(1, 1, 1)), iterations=3,
            body=lambda inner, cur: inner.join(
                cur, inner.transform(
                    inner.cube(size=(1, 1, 1)),
                    translate=inner.combine_vector(
                        x=inner.zone_value(name="iteration"),
                        z=inner.zone_value(name="iteration")))))
        g.set_output(out)
        geo = g.evaluate()
        self.assertEqual(len(geo.mesh.faces), 6 * 4)   # base + 3 steps
        lo, hi = geo.bounds()
        self.assertEqual((lo[0], hi[0], hi[2]), (-0.5, 2.5, 3.0))
        restored = GeometryNodes.from_dict(
            json.loads(json.dumps(g.to_dict()))).evaluate()
        self.assertEqual(restored.describe(), geo.describe())

    def test_repeat_errors(self):
        geo = Geometry(mesh=box_mesh("B"))
        with self.assertRaisesRegex(GeometryNodeError, "iterations"):
            repeat_zone(geo, -1, lambda g, z: g)
        with self.assertRaisesRegex(GeometryNodeError, "return a Geometry"):
            repeat_zone(geo, 1, lambda g, z: 42)
        g = GeometryNodes()
        with self.assertRaisesRegex(GeometryNodeError, "body="):
            g.repeat(g.cube(), iterations=2)


class TestSimulationZone(unittest.TestCase):
    def test_graph_gravity_matches_analytic(self):
        g = GeometryNodes()
        pts = g.points(positions=[(0, 0, 10)], attributes={"velocity": [0.0]})
        out = g.simulate(pts, frames=24, dt=1 / 24, body=gravity_body)
        g.set_output(out)
        geo = g.evaluate()
        # semi-implicit Euler: z = 10 - g*dt^2 * n(n+1)/2, v = -g*n*dt
        self.assertAlmostEqual(geo.points.positions[0][2],
                               10 - 9.8 * (1 / 24) ** 2 * 24 * 25 / 2)
        self.assertAlmostEqual(geo.points.attributes["velocity"][0], -9.8)
        restored = GeometryNodes.from_dict(
            json.loads(json.dumps(g.to_dict()))).evaluate()
        self.assertEqual(restored.points.positions, geo.points.positions)

    def test_python_step_seek_bake_agree(self):
        initial = points_geo([(0, 0, 10)], velocity=[0.0])

        def fall(geo, zone):
            dt = zone["delta_time"]
            vel = [v - 9.8 * dt for v in geo.points.attributes["velocity"]]
            return Geometry(points=PointCloud(
                [(x, y, z + vel[i] * dt)
                 for i, (x, y, z) in enumerate(geo.points.positions)],
                {"velocity": vel}))

        zone = SimulationZone(initial, fall, dt=1 / 24)
        stepped = zone.step(24)
        baked = simulation_zone(initial, fall, frames=24, dt=1 / 24)
        self.assertEqual(stepped.points.positions, baked.points.positions)
        self.assertEqual((zone.frame, zone.elapsed), (24, 1.0))
        back = zone.seek(12)                        # replay backwards
        fresh = simulation_zone(initial, fall, frames=12, dt=1 / 24)
        self.assertEqual(back.points.positions, fresh.points.positions)
        self.assertEqual(zone.seek(24).points.positions,
                         baked.points.positions)
        self.assertEqual(zone.reset().points.positions,
                         initial.points.positions)
        self.assertEqual(zone.bake(0).points.positions,
                         initial.points.positions)

    def test_simulation_errors_and_zone_value_outside(self):
        geo = points_geo([(0, 0, 0)])
        with self.assertRaisesRegex(GeometryNodeError, "dt"):
            SimulationZone(geo, lambda g, z: g, dt=0)
        with self.assertRaisesRegex(GeometryNodeError, "frames"):
            simulation_zone(geo, lambda g, z: g, frames=-2)
        g = GeometryNodes()
        with self.assertRaisesRegex(GeometryNodeError, "outside a zone"):
            g.evaluate(g.zone_value(name="frame"))
        self.assertEqual(
            g.evaluate(g.zone_value(name="frame", default=5)), 5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
