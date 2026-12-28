"""Tests: GN depth wave -- field statistics/accumulate/sample/nearest/
blur/domain interpolation/edges+corners/normal/id/noise/switch/
map-range/curve, foreach zone, zone state/break/nesting, sim
substeps/cache/bake_frames, delete faces/vertices, pick field.

    python -m unittest contrib.ashen_easy.tests.test_geometry_nodes_depth -v
"""
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.geometry_nodes import (  # noqa: E402
    DOMAIN_NAMES, Geometry, GeometryNodeError, GeometryNodes,
    SimulationZone, accumulate_field, attribute_field, blur_attribute,
    capture_attribute, constant_field, domain_size, evaluate_at_index,
    field_statistics, foreach_zone, id_field, index_field,
    index_of_nearest, interpolate_attribute, math_field, noise_field,
    normal_field, position_field, random_field, repeat_zone,
    sample_index, sample_nearest, simulate_frames, switch_field,
    transform_geometry, vector_field, zone_field,
)
from ashen_easy.scatter import PointCloud  # noqa: E402
from ashen_easy.scene_graph import box_mesh  # noqa: E402


def points_geo(positions, **attrs):
    return Geometry(points=PointCloud(
        [tuple(p) for p in positions],
        {k: list(v) for k, v in attrs.items()}))


class TestFieldDepth(unittest.TestCase):
    def setUp(self):
        self.geo = points_geo([(i, 0, 0) for i in range(5)],
                              scale=[1.0, 2, 3, 4, 5],
                              grp=[0, 0, 1, 1, 1])

    def test_statistics_scalar_vector_selection(self):
        stats = field_statistics(attribute_field("scale"), self.geo)
        self.assertEqual((stats["count"], stats["sum"], stats["mean"],
                          stats["min"], stats["max"], stats["median"]),
                         (5, 15.0, 3.0, 1.0, 5.0, 3.0))
        self.assertAlmostEqual(stats["variance"], 2.0)
        self.assertEqual((stats["min_index"], stats["max_index"]), (0, 4))
        sel = field_statistics("scale", self.geo,
                               selection=index_field() >= 3)
        self.assertEqual((sel["count"], sel["mean"]), (2, 4.5))
        vec = field_statistics(position_field(), self.geo)
        self.assertEqual(vec["max"], (4.0, 0.0, 0.0))
        self.assertEqual(vec["mean"], (2.0, 0.0, 0.0))
        with self.assertRaisesRegex(GeometryNodeError, "no elements"):
            field_statistics("scale", self.geo,
                             selection=constant_field(False))

    def test_accumulate_grouped_and_vector(self):
        out = accumulate_field("scale", self.geo, group="grp",
                               output="all")
        self.assertEqual(out["leading"], [0.0, 1.0, 0.0, 3.0, 7.0])
        self.assertEqual(out["trailing"], [1.0, 3.0, 3.0, 7.0, 12.0])
        self.assertEqual(out["total"], [3.0, 3.0, 12.0, 12.0, 12.0])
        vec = accumulate_field(vector_field(x=1, z=index_field()),
                               self.geo, output="trailing")
        self.assertEqual(vec[-1], (5.0, 0.0, 10.0))

    def test_sample_index_nearest(self):
        self.assertEqual(sample_index("scale", self.geo, 2), 3.0)
        self.assertEqual(evaluate_at_index("scale", self.geo, 99), 5.0)
        self.assertEqual(sample_index("scale", self.geo, [0, 7, -1],
                                      mode="wrap"), [1.0, 3.0, 5.0])
        with self.assertRaisesRegex(GeometryNodeError, "outside"):
            sample_index("scale", self.geo, 9, mode="error")
        self.assertEqual(index_of_nearest(self.geo, (2.4, 0, 0))[0], 2)
        self.assertEqual(sample_nearest("scale", self.geo, (4.9, 0, 0)),
                         5.0)
        self.assertEqual(sample_nearest("scale", self.geo,
                                        [(0.1, 0, 0), (3.6, 0, 0)]),
                         [1.0, 5.0])

    def test_blur_points_and_mesh_topology(self):
        blurred = blur_attribute(self.geo, "scale", neighbors=2,
                                 weight=1.0)
        self.assertEqual(blurred, [2.5, 2.0, 3.0, 4.0, 3.5])
        stored = blur_attribute(self.geo, "scale", name="soft",
                                neighbors=2, weight=0.5, iterations=2)
        self.assertIn("soft", stored.points.attributes)
        cube = Geometry(mesh=box_mesh("B", size=(2, 2, 2)))
        face_blur = blur_attribute(cube, index_field() * 1.0,
                                   domain="faces", weight=1.0)
        self.assertEqual(len(face_blur), 6)
        self.assertTrue(all(0 <= v <= 5 for v in face_blur))

    def test_noise_switch_map_range_curve_random_kinds(self):
        a = noise_field(seed=2, scale=0.4).evaluate(self.geo)
        self.assertEqual(a, noise_field(seed=2, scale=0.4)
                         .evaluate(self.geo))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in a))
        self.assertNotEqual(a, noise_field(seed=3, scale=0.4)
                            .evaluate(self.geo))
        picked = switch_field(index_field() >= 3, 10.0, -1.0)
        self.assertEqual(picked.evaluate(self.geo),
                         [-1.0, -1.0, -1.0, 10.0, 10.0])
        self.assertEqual((index_field() * 1.0)
                         .map_range(0, 4, 0, 100).evaluate(self.geo),
                         [0.0, 25.0, 50.0, 75.0, 100.0])
        self.assertEqual((index_field() * 0.25)
                         .curve([(0, 0), (0.5, 1), (1, 1)])
                         .evaluate(self.geo),
                         [0.0, 0.5, 1.0, 1.0, 1.0])
        bools = random_field(seed=1, kind="bool",
                             probability=1.0).evaluate(self.geo)
        self.assertEqual(bools, [True] * 5)
        vecs = random_field(seed=1, kind="vector", min=-1, max=1) \
            .evaluate(self.geo)
        self.assertTrue(all(len(v) == 3 for v in vecs))
        ints = random_field(seed=1, kind="int", min=0, max=2) \
            .evaluate(self.geo)
        self.assertTrue(all(v in (0, 1, 2) for v in ints))

    def test_extra_math_and_vector_ops(self):
        self.assertEqual(math_field("snap", constant_field(2.3), 0.5)
                         .evaluate(self.geo), [2.5] * 5)
        self.assertEqual(math_field("wrap", constant_field(7.5),
                                    lo=0, hi=3).evaluate(self.geo),
                         [1.5] * 5)
        self.assertEqual(math_field("sign", constant_field(-4))
                         .evaluate(self.geo), [-1] * 5)
        rotated = constant_field((1, 0, 0)).rotate((0, 0, 1), 90) \
            .evaluate(self.geo)[0]
        self.assertAlmostEqual(rotated[0], 0.0)
        self.assertAlmostEqual(rotated[1], 1.0)
        reflected = constant_field((1, -1, 0)).reflect((0, 1, 0)) \
            .evaluate(self.geo)[0]
        self.assertEqual(reflected, (1.0, 1.0, 0.0))
        self.assertEqual(constant_field((3, 4, 0))
                         .distance((0, 0, 0)).evaluate(self.geo),
                         [5.0] * 5)
        self.assertEqual(constant_field((2, 2, 0)).project((1, 0, 0))
                         .evaluate(self.geo)[0], (2.0, 0.0, 0.0))
        self.assertEqual(math_field("equal", index_field(), 2,
                                    epsilon=0.5).evaluate(self.geo),
                         [False, False, True, False, False])


class TestDomains(unittest.TestCase):
    def setUp(self):
        self.cube = Geometry(mesh=box_mesh("B", size=(2, 2, 2)))

    def test_edges_corners_sizes_normals(self):
        self.assertEqual({d: domain_size(self.cube, d)
                          for d in DOMAIN_NAMES},
                         {"points": 0, "instances": 0, "vertices": 24,
                          "faces": 6, "edges": 24, "corners": 24})
        normals = normal_field().evaluate(self.cube, domain="faces")
        self.assertIn((0.0, 0.0, 1.0), normals)
        self.assertTrue(all(abs(math.dist((0, 0, 0), n) - 1) < 1e-9
                            for n in normals))
        self.assertEqual(len(position_field()
                             .evaluate(self.cube, domain="corners")), 24)
        self.assertEqual(len(index_field()
                             .evaluate(self.cube, domain="edges")), 24)

    def test_domain_interpolation_and_capture(self):
        cap = capture_attribute(self.cube, index_field() * 1.0, "h",
                                domain="vertices")
        face_vals = interpolate_attribute(cap, "h", "vertices", "faces")
        self.assertEqual(face_vals,
                         attribute_field("h").evaluate(cap,
                                                       domain="faces"))
        corner_vals = interpolate_attribute(cap, "h", "vertices",
                                            "corners")
        self.assertEqual(len(corner_vals), 24)
        back = interpolate_attribute(cap, face_vals, "faces", "vertices")
        self.assertEqual(len(back), 24)
        stored = interpolate_attribute(cap, "h", "vertices", "corners",
                                       name="hc")
        self.assertEqual(len(stored.mesh.attributes["corner"]["hc"]),
                         24)
        with self.assertRaisesRegex(GeometryNodeError, "no edge"):
            capture_attribute(self.cube, index_field(), "e",
                              domain="edges")

    def test_id_field_and_instance_missing_attribute(self):
        geo = points_geo([(0, 0, 0), (1, 0, 0)], id=[7, 9])
        self.assertEqual(id_field().evaluate(geo), [7, 9])
        self.assertEqual(id_field().evaluate(
            points_geo([(0, 0, 0), (1, 0, 0)])), [0, 1])


class TestZoneDepth(unittest.TestCase):
    def test_repeat_state_and_break(self):
        geo = Geometry(mesh=box_mesh("B", size=(1, 1, 1)))

        def body(g, zone):
            n = zone["state"]["total"] + zone["iteration"]
            return transform_geometry(g, translate=(1, 0, 0)), \
                {"total": n, "break": zone["iteration"] >= 2}

        out, state = repeat_zone(geo, 10, body, state={"total": 0},
                                 return_state=True)
        self.assertEqual(state, {"total": 3})       # 0+1+2, then break
        self.assertEqual(out.bounds()[0][0], 2.5)  # moved 3 times

    def test_foreach_points_selection_and_state(self):
        geo = points_geo([(i * 2, 0, 0) for i in range(4)],
                         scale=[1.0, 2, 3, 4])

        def body(element, zone):
            height = zone["attributes"]["scale"]
            return transform_geometry(
                Geometry(mesh=box_mesh("P", size=(0.4, 0.4, height))),
                translate=zone["position"]), \
                {"placed": zone["state"]["placed"] + 1}

        out, state = foreach_zone(geo, body, state={"placed": 0},
                                  return_state=True)
        self.assertEqual(len(out.mesh.faces), 24)
        self.assertEqual(state, {"placed": 4})
        self.assertEqual(out.bounds()[1][2], 4.0)
        kept = foreach_zone(geo, lambda el, z: el,
                            selection=index_field() >= 2)
        self.assertEqual(len(kept.points), 2)

    def test_foreach_faces_and_graph_json(self):
        cube = Geometry(mesh=box_mesh("B", size=(2, 2, 2)))
        faces = foreach_zone(cube, lambda el, z: el, domain="faces")
        self.assertEqual(len(faces.mesh.faces), 6)
        g = GeometryNodes()
        pts = g.points(positions=[(0, 0, 0), (2, 0, 0), (4, 0, 0)])

        def body(inner, element):
            scale = inner.field_math(
                inner.field_zone(name="index"),
                inner.field_constant(value=1), operation="add")
            return inner.instance_on_points(
                element, inner.cube(size=(0.5, 0.5, 1)),
                scale_field=scale)

        g.set_output(g.foreach(pts, body=body))
        geo = g.evaluate()
        self.assertEqual([i.bounds()[1][2] for i in geo.instances],
                         [1.0, 2.0, 3.0])
        restored = GeometryNodes.from_dict(
            json.loads(json.dumps(g.to_dict()))).evaluate()
        self.assertEqual(restored.describe(), geo.describe())

    def test_nested_zone_parent_values(self):
        g = GeometryNodes()
        pts = g.points(positions=[(0, 0, 0)])

        def sim_body(inner, cur):
            return inner.repeat(
                cur, iterations=2,
                body=lambda i2, c2: i2.set_position(
                    c2, offset_field=i2.field_vector(
                        x=i2.field_zone(name="frame"))))

        out = g.simulate(pts, frames=3, dt=1.0, body=sim_body)
        # frames 1,2,3; each repeat adds 2*frame -> 2+4+6
        self.assertEqual(g.evaluate(out).points.positions,
                         [(12.0, 0.0, 0.0)])

    def test_sim_substeps_cache_bake_frames_state(self):
        initial = points_geo([(0, 0, 10)], v=[0.0])

        def fall(geo, zone):
            dt = zone["delta_time"]
            vel = [x - 9.8 * dt for x in geo.points.attributes["v"]]
            return Geometry(points=PointCloud(
                [(x, y, z + vel[i] * dt)
                 for i, (x, y, z) in enumerate(geo.points.positions)],
                {"v": vel})), {"steps": zone["state"]["steps"] + 1}

        zone = SimulationZone(initial, fall, dt=1 / 24, substeps=4,
                              cache=True, state={"steps": 0})
        frames = zone.bake_frames(24)
        self.assertEqual(len(frames), 25)           # initial + 24
        self.assertEqual(zone.state, {"steps": 96})  # 24 frames x 4 sub
        # substeps approach the analytic -4.9 drop closer than 1 step
        z_sub = frames[-1].points.positions[0][2]
        self.assertLess(abs(z_sub - 5.1), 0.06)
        back = zone.seek(12)                        # from frame cache
        self.assertEqual(back.points.positions,
                         frames[12].points.positions)
        self.assertEqual(zone.seek(24).points.positions,
                         frames[24].points.positions)
        listed = simulate_frames(initial, fall, frames=3, dt=1 / 24,
                                 state={"steps": 0})
        self.assertEqual(len(listed), 4)


class TestNodeDepth(unittest.TestCase):
    def test_statistics_accumulate_sample_nodes_json(self):
        g = GeometryNodes()
        pts = g.points(positions=[(i, 0, 0) for i in range(4)])
        mean = g.field_statistics(pts, g.field_index(), stat="mean")
        self.assertEqual(g.evaluate(mean), 1.5)
        acc = g.accumulate_field(pts, g.field_index(),
                                 output="trailing")
        stored = g.store_attribute(pts, acc, name="prefix")
        geo = g.evaluate(stored)
        self.assertEqual(geo.points.attributes["prefix"],
                         [0.0, 1.0, 3.0, 6.0])
        nearest = g.index_of_nearest(pts, position=(2.6, 0, 0))
        self.assertEqual(g.evaluate(nearest), 3.0)
        sampled = g.sample_index(pts, g.field_index(), index=2)
        self.assertEqual(g.evaluate(sampled), 2)
        size = g.domain_size(pts, domain="points")
        self.assertEqual(g.evaluate(size), 4.0)
        g.set_output(stored)
        restored = GeometryNodes.from_dict(
            json.loads(json.dumps(g.to_dict()))).evaluate()
        self.assertEqual(restored.points.attributes["prefix"],
                         [0.0, 1.0, 3.0, 6.0])

    def test_delete_faces_vertices_set_position_vertices(self):
        g = GeometryNodes()
        cube = g.cube(size=(2, 2, 2))
        top = g.field_math(g.field_component(g.field_normal(), axis="z"),
                           g.field_constant(value=0.5),
                           operation="greater")
        kept = g.evaluate(g.delete(cube, selection=top, domain="faces"))
        self.assertEqual(len(kept.mesh.faces), 1)   # only +Z face kept
        g2 = GeometryNodes()
        cube2 = g2.cube(size=(2, 2, 2))
        raised = g2.set_position(
            cube2, domain="vertices",
            offset_field=g2.field_vector(z=g2.field_constant(value=1)))
        self.assertEqual(g2.evaluate(raised).bounds()[1][2], 3.0)

    def test_pick_field_and_blur_interpolate_nodes(self):
        g = GeometryNodes()
        pts = g.points(positions=[(0, 0, 0), (3, 0, 0), (6, 0, 0)])
        pick = g.field_math(g.field_index(),
                            g.field_constant(value=2),
                            operation="modulo")
        geo = g.evaluate(g.instance_on_points(
            pts, g.cube(size=(1, 1, 1)), g.cone(radius=0.5, height=2),
            pick_field=pick))
        self.assertEqual([i.attributes["instance_index"]
                          for i in geo.instances], [0, 1, 0])
        g2 = GeometryNodes()
        cube = g2.cube(size=(2, 2, 2))
        tagged = g2.store_attribute(cube, g2.field_index(), name="h",
                                    domain="vertices")
        interp = g2.interpolate_attribute(
            tagged, g2.field_attribute(name="h"),
            from_domain="vertices", to_domain="faces", name="hf")
        self.assertEqual(len(g2.evaluate(interp)
                             .mesh.attributes["face"]["hf"]), 6)
        blurred = g2.blur_attribute(tagged, g2.field_attribute(name="h"),
                                    name="soft", domain="vertices",
                                    weight=0.5)
        self.assertEqual(len(g2.evaluate(blurred)
                             .mesh.attributes["point"]["soft"]), 24)

    def test_field_switch_noise_map_range_nodes(self):
        g = GeometryNodes()
        pts = g.points(positions=[(i, 0, 0) for i in range(3)])
        cond = g.field_math(g.field_index(), g.field_constant(value=1),
                            operation="greater_equal")
        picked = g.field_switch(cond, g.field_constant(value=10),
                                g.field_constant(value=-1))
        geo = g.evaluate(g.store_attribute(pts, picked, name="pick"))
        self.assertEqual(geo.points.attributes["pick"],
                         [-1.0, 10.0, 10.0])
        noisy = g.field_map_range(g.field_noise(seed=1, scale=0.3),
                                  from_min=0, from_max=1,
                                  to_min=0.5, to_max=1.5)
        geo2 = g.evaluate(g.store_attribute(pts, noisy, name="s"))
        self.assertTrue(all(0.5 <= v <= 1.5
                            for v in geo2.points.attributes["s"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
