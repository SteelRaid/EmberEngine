"""Wave10 tests: Glass/Transparent/Holdout/Volume/Geometry/ObjectInfo
shader nodes (materials.MaterialNodeGraph + pathtrace integration).

    python contrib/ashen_easy/tests/test_wave10_shader_nodes.py
"""
import importlib.util
import json
import math
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_HERE, "..", filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m = _load("ashen_easy_materials_wave10", "materials.py")
pt = _load("ashen_easy_pathtrace_wave10", "pathtrace.py")

CAM = pt.Camera(eye=(0, -6, 1.5), target=(0, 0, 1.2))


def graph_of(node_type, **inputs):
    g = m.MaterialNodeGraph("t")
    g.set_output(g.add_node(node_type, **inputs))
    return g


def scene_with(mat, sun_power=2.0):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0, 1.2), 1.0, mat),
                 pt.Sphere((0, 2.5, 1.2), 0.8,
                           pt.Material(albedo="#e03131",
                                       emission=(0.6, 0.0, 0.0)))],
        planes=[pt.Plane()], sun_power=sun_power)


def centre(mat, sun_power=2.0):
    img = pt.render(scene_with(mat, sun_power), CAM, width=25, height=25,
                    spp=12, max_depth=6, seed=3)
    return img.pixel(12, 12)


class TestNodeCompile(unittest.TestCase):
    def test_glass(self):
        p = graph_of("Glass BSDF", color="#a8d8b9", roughness=0.1,
                     ior=1.5).compile()
        self.assertEqual((p.transmission, p.ior, p.alpha), (1.0, 1.5, 1.0))
        self.assertEqual(p.base_color, "#a8d8b9")

    def test_transparent_and_holdout(self):
        p = graph_of("Transparent BSDF", color="#ff0000").compile()
        self.assertEqual((p.alpha, p.transparent_color), (0.0, "#ff0000"))
        p = graph_of("Holdout").compile()
        self.assertEqual(p.holdout, 1.0)

    def test_volumes_and_coefficients(self):
        p = graph_of("Principled Volume", density=0.8,
                     anisotropy=0.6).compile()
        self.assertEqual((p.alpha, p.volume_density, p.volume_anisotropy),
                         (0.0, 0.8, 0.6))
        sigma_s, sigma_a, sigma_t = m.volume_coefficients(p)
        self.assertEqual(sigma_s, (0.8, 0.8, 0.8))
        self.assertEqual(sigma_a, (0.0, 0.0, 0.0))
        p = graph_of("Volume Absorption", color="#00ff00",
                     density=2.0).compile()
        sigma_s, sigma_a, sigma_t = m.volume_coefficients(p)
        self.assertEqual(sigma_s, (0.0, 0.0, 0.0))   # no scatter
        self.assertEqual(sigma_a, (2.0, 0.0, 2.0))   # green survives
        p = graph_of("Volume Scatter", color="#ffffff", density=1.0,
                     anisotropy=-0.3).compile()
        self.assertEqual(m.volume_coefficients(p)[1], (0.0, 0.0, 0.0))
        self.assertEqual(p.volume_anisotropy, -0.3)

    def test_principled_alpha(self):
        p = graph_of("principled", alpha=0.25).compile()
        self.assertEqual(p.alpha, 0.25)

    def test_mix_and_add(self):
        g = m.MaterialNodeGraph()
        a = g.add_node("glass")
        b = g.add_node("diffuse", color="#3366cc")
        mix = g.add_node("mix_shader", fac=0.5)
        g.connect(a, mix, "shader1"); g.connect(b, mix, "shader2")
        g.set_output(mix)
        self.assertEqual(g.compile().transmission, 0.5)
        g = m.MaterialNodeGraph()
        a = g.add_node("volume_scatter", density=0.7)
        b = g.add_node("volume_absorption", density=0.5)
        add = g.add_node("add_shader")
        g.connect(a, add, "shader1"); g.connect(b, add, "shader2")
        g.set_output(add)
        self.assertAlmostEqual(g.compile().volume_density, 1.2)

    def test_invalid_values_raise(self):
        for node, kw in (("glass", {"ior": 0.5}),
                         ("principled_volume", {"density": -1.0}),
                         ("volume_scatter", {"anisotropy": 2.0}),
                         ("principled_volume", {"temperature": 10.0}),
                         ("principled", {"alpha": 2.0})):
            with self.assertRaises(ValueError, msg=node):
                graph_of(node, **kw).compile()

    def test_json_round_trip(self):
        g = m.MaterialNodeGraph("rt")
        geo = g.add_node("geometry")
        oi = g.add_node("object_info")
        glass = g.add_node("glass", color="#a8d8b9")
        hold = g.add_node("holdout")
        mix = g.add_node("mix_shader")
        g.connect(oi, mix, "fac", output="random")
        g.connect(glass, mix, "shader1"); g.connect(hold, mix, "shader2")
        g.set_output(mix)
        ctx = {"object_index": 2, "point": (1, 2, 3)}
        clone = m.MaterialNodeGraph.from_dict(
            json.loads(json.dumps(g.to_dict())))
        self.assertEqual(clone.compile(ctx).as_dict(),
                         g.compile(ctx).as_dict())
        self.assertIn(geo, clone.nodes)


class TestGeometryObjectInfo(unittest.TestCase):
    CTX = {"point": (1.0, 2.0, 3.0), "object": (0.5, -0.5, 0.25),
           "normal": (0.0, 0.0, 1.0), "tangent": (1.0, 0.0, 0.0),
           "view": (0.0, -1.0, 0.0), "uv": (0.25, 0.75),
           "backfacing": 1.0, "pointiness": 0.9, "object_index": 3,
           "material_index": 2, "object_color": "#112233",
           "object_alpha": 0.4}

    def test_geometry_outputs(self):
        g = graph_of("principled")
        geo = g.add_node("Geometry")
        ev = lambda out: g.evaluate_node(geo, self.CTX, output=out)
        self.assertEqual(ev("position"), (1.0, 2.0, 3.0))
        self.assertEqual(ev("normal"), (0.0, 0.0, 1.0))
        self.assertEqual(ev("true_normal"), (0.0, 0.0, 1.0))
        self.assertEqual(ev("tangent"), (1.0, 0.0, 0.0))
        self.assertEqual(ev("incoming"), (0.0, -1.0, 0.0))
        self.assertEqual(ev("parametric"), (0.25, 0.75, 0.0))
        self.assertEqual(ev("backfacing"), 1.0)
        self.assertEqual(ev("pointiness"), 0.9)
        self.assertTrue(0.0 <= ev("random_per_island") < 1.0)

    def test_object_info_outputs(self):
        g = graph_of("principled")
        oi = g.add_node("Object Info")
        ev = lambda out, ctx=self.CTX: g.evaluate_node(oi, ctx, output=out)
        self.assertEqual(ev("location"), (0.5, 2.5, 2.75))  # point-object
        self.assertEqual(ev("color"), "#112233")
        self.assertEqual(ev("alpha"), 0.4)
        self.assertEqual(ev("object_index"), 3.0)
        self.assertEqual(ev("material_index"), 2.0)
        self.assertTrue(0.0 <= ev("random") < 1.0)
        # Random is deterministic per index and differs across objects.
        self.assertEqual(ev("random"), ev("random"))
        self.assertNotEqual(ev("random"),
                            ev("random", dict(self.CTX, object_index=4)))

    def test_pathtrace_context_wiring(self):
        # Object index -> roughness: second sphere (index 1) hit directly.
        g = m.MaterialNodeGraph()
        oi = g.add_node("object_info")
        math_node = g.add_node("math", params={"operation": "multiply"},
                               value2=0.4)
        g.connect(oi, math_node, "value1", output="object_index")
        sh = g.add_node("principled")
        g.connect(math_node, sh, "roughness")
        g.set_output(sh)
        scene = pt.Scene(spheres=[
            pt.Sphere((5, 0, 1), 1.0, pt.Material()),
            pt.Sphere((0, 0, 1), 1.0, pt.Material(shader_graph=g))],
            planes=[])
        hit = scene._intersect((0, -6, 1), (0, 1, 0))
        self.assertAlmostEqual(hit.roughness, 0.4)
        # Geometry backfacing -> roughness: ray from inside hits backface.
        g2 = m.MaterialNodeGraph()
        geo = g2.add_node("geometry")
        sh2 = g2.add_node("principled")
        g2.connect(geo, sh2, "roughness", output="backfacing")
        g2.set_output(sh2)
        scene2 = pt.Scene(spheres=[
            pt.Sphere((0, 0, 1), 1.0, pt.Material(shader_graph=g2))],
            planes=[])
        front = scene2._intersect((0, -6, 1), (0, 1, 0))
        back = scene2._intersect((0, 0, 1), (0, 1, 0))
        self.assertEqual((front.roughness, back.roughness), (0.0, 1.0))
        self.assertFalse(back.front_face)


class TestPathtraceIntegration(unittest.TestCase):
    def test_transparent_sees_behind_holdout_hole(self):
        opaque = centre(pt.Material(albedo="#3366cc"))
        trans = centre(pt.Material.transparent())
        hold = centre(pt.Material.holdout_shader())
        self.assertGreater(trans[0], 3 * opaque[0])  # red ball behind
        self.assertEqual(hold, (0.0, 0.0, 0.0))      # hole, not red

    def test_graph_glass_transparent_holdout_volume(self):
        glass = centre(pt.Material(shader_graph=graph_of(
            "glass", color="#a8d8b9")))
        self.assertGreater(glass[0], glass[1])  # red seen through glass
        trans = centre(pt.Material(shader_graph=graph_of("transparent")))
        self.assertGreater(trans[0], 0.5)
        hold = centre(pt.Material(shader_graph=graph_of("holdout")))
        self.assertEqual(hold, (0.0, 0.0, 0.0))
        vol = centre(pt.Material(shader_graph=graph_of(
            "principled_volume", density=1.2)))
        self.assertGreater(sum(vol), sum(trans))  # in-scatter adds light

    def test_volume_absorption_tints_and_blackbody_emits(self):
        img = pt.render(scene_with(pt.Material.volume(
            2.0, color=(0, 0, 0), absorption_color="#00ff00")), CAM,
            width=25, height=25, spp=12, max_depth=6, seed=3)
        ps = [img.pixel(x, y) for y in range(10, 15) for x in range(10, 15)]
        absorb = tuple(sum(p[c] for p in ps) / len(ps) for c in range(3))
        self.assertGreater(absorb[1], 2 * absorb[0])
        self.assertGreater(absorb[1], 5 * absorb[2])
        # No sun: blackbody emission alone lights the volume, warm.
        fire = centre(pt.Material.volume(
            0.8, color=(0.2, 0.15, 0.12), absorption_color=(0.4, 0.3, 0.25),
            blackbody_intensity=2.0, temperature=1800.0), sun_power=0.0)
        self.assertGreater(fire[0], fire[2])
        self.assertGreater(fire[0], 0.05)

    def test_shadow_transmittance(self):
        def shadow(mat):
            scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1.2), 1.0, mat)],
                             planes=[])
            return scene._shadow_transmittance((0, 0, -1.0), (0, 0, 1.0))
        self.assertEqual(shadow(pt.Material(albedo="#888888")),
                         (0.0, 0.0, 0.0))
        red = shadow(pt.Material.transparent("#ff0000"))
        self.assertAlmostEqual(red[0], 1.0)
        self.assertEqual(red[1:], (0.0, 0.0))
        self.assertEqual(shadow(pt.Material.holdout_shader()),
                         (0.0, 0.0, 0.0))
        vol = shadow(pt.Material.volume(
            2.0, color=(0, 0, 0), absorption_color="#00ff00"))
        self.assertAlmostEqual(vol[1], 1.0)                 # green passes
        self.assertAlmostEqual(vol[0], math.exp(-4.0), places=3)  # chord 2m
        graph_red = shadow(pt.Material(shader_graph=graph_of(
            "transparent", color="#ff0000")))
        self.assertAlmostEqual(graph_red[0], 1.0)
        self.assertEqual(graph_red[1:], (0.0, 0.0))

    def test_material_validation_and_classmethods(self):
        for kw in ({"alpha": 2.0}, {"holdout": -0.1},
                   {"volume_density": -1.0}, {"volume_anisotropy": 1.5},
                   {"volume_temperature": 10.0}):
            with self.assertRaises(ValueError, msg=str(kw)):
                pt.Material(**kw)
        self.assertEqual(pt.Material.transparent().alpha, 0.0)
        self.assertEqual(pt.Material.holdout_shader().holdout, 1.0)
        self.assertEqual(pt.Material.volume(0.5).volume_density, 0.5)
        # Graph params round-trip into a pathtrace Material.
        p = graph_of("principled_volume", density=0.8).compile()
        self.assertEqual(pt.Material(**p.pathtrace_kwargs()).volume_density,
                         0.8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
