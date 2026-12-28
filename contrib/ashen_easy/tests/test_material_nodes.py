"""Tests: subsurface/coat/sheen lobes + material node-graph IR.

Covers CHECKLIST-FINAL parents "Subsurface / sheen / coat" (6 subs) and
"Material nodes (code IR)" (6 subs), incl. pathtrace shading integration.
Run: python -m pytest contrib/ashen_easy/tests/test_material_nodes.py
or standalone: python contrib/ashen_easy/tests/test_material_nodes.py
"""
import importlib.util
import json
import math
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve()


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, HERE.parent.parent / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m = _load("ashen_easy_materials_nodes", "materials.py")
pt = _load("ashen_easy_pathtrace_nodes", "pathtrace.py")

N = (0.0, 0.0, 1.0)
FACE = (0.0, 0.0, 1.0)
GRAZE = (0.99, 0.0, 0.14)
SUN = (-0.4, -0.3, 1.0)


def _render_centre(mat, sun=SUN, sun_power=2.2):
    scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1), 1.0, mat)],
                     sun_direction=sun, sun_power=sun_power)
    img = pt.render(scene, pt.Camera(eye=(0, -6, 1.6), target=(0, 0, 1)),
                    width=32, height=24, spp=2, max_depth=1)
    return img


class TestSubsurfaceSheenCoat(unittest.TestCase):
    def test_subsurface_scattering_wraps_and_backlights(self):
        # Terminator: light perpendicular -> diffuse 0, SSS still glows.
        side = m.subsurface_scattering(N, FACE, (1, 0, 0), amount=1.0)
        self.assertGreater(side[0], 0.0)
        self.assertGreater(side[0], side[2])  # red radius wraps furthest
        self.assertEqual(m.subsurface_scattering(N, FACE, SUN, amount=0.0),
                         (0.0, 0.0, 0.0))
        # Backlit: light behind surface toward viewer >> front-lit gain.
        back = m.subsurface_scattering(N, (0, -1, 0.2), (0, 1, 0.2),
                                       color="#e8862e",
                                       radius=(1.6, 0.8, 0.4))
        self.assertGreater(back[0], 0.3)
        self.assertGreater(back[0], back[1])
        with self.assertRaises(ValueError):
            m.subsurface_scattering(N, FACE, SUN, radius=(9, 0, 0))

    def test_clearcoat_layer_peaks_and_grazes(self):
        # Half-vector aligned (view mirrored about normal vs light).
        aligned = m.clearcoat_layer(N, (0.4, 0.3, 1.0), SUN, coat=1.0,
                                    coat_roughness=0.05)
        off = m.clearcoat_layer(N, (0.9, 0.0, 0.44), SUN, coat=1.0,
                                coat_roughness=0.05)
        self.assertGreater(aligned, off)
        self.assertEqual(m.clearcoat_layer(N, FACE, SUN, coat=0.0), 0.0)
        # Sharper coat = higher peak than rough coat.
        rough = m.clearcoat_layer(N, (0.4, 0.3, 1.0), SUN, coat=1.0,
                                  coat_roughness=0.6)
        self.assertGreater(aligned, rough)
        self.assertEqual(m.clearcoat, m.clearcoat_layer)

    def test_sheen_fabric_is_grazing_rim(self):
        graze = m.sheen_fabric(N, GRAZE, SUN, color="#c77dff", amount=1.0)
        face = m.sheen_fabric(N, FACE, SUN, color="#c77dff", amount=1.0)
        self.assertGreater(sum(graze), sum(face))
        self.assertEqual(m.sheen_fabric(N, GRAZE, SUN, amount=0.0),
                         (0.0, 0.0, 0.0))
        velvet = m.advanced_material("velvet")
        self.assertEqual(velvet.sheen, 1.0)

    def test_anisotropy_stretches_highlight(self):
        self.assertEqual(m.anisotropy_factor(N, (1, 0, 0), FACE, SUN,
                                             anisotropy=0.0), 1.0)
        rt, rb = m.anisotropic_roughness(0.35, 0.85)
        self.assertGreater(rt, rb)
        # Half-vector tilted along tangent vs along bitangent.
        along = m.anisotropy_factor(N, (1, 0, 0), (0.7, 0, 0.7),
                                    (0.7, 0, 0.7), anisotropy=0.85)
        across = m.anisotropy_factor(N, (1, 0, 0), (0, 0.7, 0.7),
                                     (0, 0.7, 0.7), anisotropy=0.85)
        self.assertNotAlmostEqual(along, across, places=2)

    def test_specular_tint_tints_f0(self):
        grey = m.specular_tint("#c0392b", metallic=0.0, tint_amount=0.0)
        self.assertTrue(all(abs(c - 0.04) < 1e-9 for c in grey))
        tinted = m.specular_tint("#c0392b", metallic=0.0, tint_amount=1.0)
        self.assertGreater(tinted[0], tinted[2])  # red-tinted reflection
        metal = m.specular_tint("#e4aa59", metallic=1.0, tint_amount=0.0)
        self.assertGreater(metal[0], 0.5)         # gold F0 is the colour

    def test_thin_film_iridescence_shifts_with_angle(self):
        face = m.thin_film_iridescence(1.0, thickness_nm=400)
        graze = m.thin_film_iridescence(0.15, thickness_nm=400)
        self.assertTrue(any(abs(a - b) > 0.05 for a, b in zip(face, graze)))
        thick = m.thin_film_iridescence(0.8, thickness_nm=700)
        thin = m.thin_film_iridescence(0.8, thickness_nm=250)
        self.assertTrue(any(abs(a - b) > 0.05 for a, b in zip(thick, thin)))
        self.assertEqual(m.thin_film_iridescence(0.5, amount=0.0),
                         (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            m.thin_film_iridescence(0.5, thickness_nm=0)

    def test_advanced_presets_and_lossy_downgrade(self):
        names = m.list_advanced_materials()
        for expected in ("skin", "wax", "car_paint", "velvet",
                         "brushed_steel", "soap_bubble"):
            self.assertIn(expected, names)
        wax = m.advanced_material("candle wax")  # alias + spaces
        self.assertEqual(wax.name, "wax")
        self.assertGreater(wax.subsurface, 0.9)
        spec = m.advanced_material("car_paint").to_material_spec()
        self.assertIn("lossy", spec.note)
        self.assertLess(spec.roughness, 0.42)  # coat sharpens downgrade
        with self.assertRaises(ValueError):
            m.advanced_material("nope")
        with self.assertRaises(ValueError):
            m.PrincipledParams(coat=2.0)
        # clearcoat alias in replace/from_dict
        self.assertEqual(m.PrincipledParams().replace(clearcoat=0.5).coat, 0.5)
        self.assertEqual(
            m.PrincipledParams.from_dict({"clearcoat": 0.7}).coat, 0.7)

    def test_shade_principled_lobes_change_pixels(self):
        plain = m.PrincipledParams(base_color="#8c1626", roughness=0.42)
        coated = plain.replace(coat=1.0, coat_roughness=0.05)
        view = (0.4, 0.3, 1.0)
        self.assertGreater(sum(m.shade_principled(coated, N, view, SUN)),
                           sum(m.shade_principled(plain, N, view, SUN)))
        backlit = m.shade_principled(m.advanced_material("wax"),
                                     N, (0, -1, 0.2), (0, 1, 0.2))
        self.assertGreater(backlit[0], 0.2)  # wax glows backlit


class TestMaterialNodeGraph(unittest.TestCase):
    def test_node_graph_as_code_compiles(self):
        graph = m.MaterialNodeGraph("car")
        paint = graph.add_node("principled", base_color="#8c1626", coat=1.0,
                               coat_roughness=0.05)
        graph.set_output(paint)
        params = graph.compile()
        self.assertEqual(params.base_color, "#8c1626")
        self.assertEqual(params.coat, 1.0)
        self.assertIn("principled", graph.describe())
        one = m.principled_graph(base_color="#123456", sheen=0.5).compile()
        self.assertEqual((one.base_color, one.sheen), ("#123456", 0.5))

    def test_mix_shader_blends_by_fac(self):
        graph = m.MaterialNodeGraph()
        a = graph.add_node("principled", base_color="#000000", roughness=0.9)
        b = graph.add_node("principled", base_color="#ffffff", roughness=0.1)
        mix = graph.add_node("mix_shader", fac=0.25)
        graph.connect(a, mix, "shader1")
        graph.connect(b, mix, "shader2")
        graph.set_output(mix)
        params = graph.compile()
        self.assertAlmostEqual(params.roughness, 0.7, places=6)
        graph.nodes[mix].inputs["fac"] = 1.0
        self.assertEqual(graph.compile().base_color, "#ffffff")

    def test_fresnel_node_rises_at_grazing(self):
        graph = m.fresnel_mix_graph()
        face = graph.compile({"normal": N, "view": FACE})
        graze = graph.compile({"normal": N, "view": GRAZE})
        # Grazing mixes toward the glossy metallic rim shader.
        self.assertLess(graze.roughness, face.roughness)
        self.assertGreater(graze.metallic, face.metallic)
        fr = graph.add_node("fresnel", ior=1.45)
        self.assertLess(graph.evaluate_node(fr, {"normal": N, "view": FACE}),
                        graph.evaluate_node(fr, {"normal": N, "view": GRAZE}))

    def test_layer_weight_facing_curve(self):
        graph = m.material_graph_preset("layer_weight_sheen")
        face = graph.compile({"normal": N, "view": FACE})
        graze = graph.compile({"normal": N, "view": GRAZE})
        self.assertGreater(graze.sheen, face.sheen)
        lw = graph.add_node("layer_weight", blend=0.5)
        self.assertAlmostEqual(
            graph.evaluate_node(lw, {"normal": N, "view": FACE}), 0.0)
        self.assertGreater(
            graph.evaluate_node(lw, {"normal": N, "view": GRAZE}), 0.5)

    def test_shader_to_rgb_feeds_color(self):
        graph = m.MaterialNodeGraph()
        src = graph.add_node("principled", base_color="#c0392b",
                             roughness=0.8)
        to_rgb = graph.add_node("shader_to_rgb")
        graph.connect(src, to_rgb, "shader")
        out = graph.add_node("principled", roughness=0.5)
        graph.connect(to_rgb, out, "base_color")
        graph.set_output(out)
        lit = graph.compile({"normal": N, "view": FACE, "light_dir": SUN})
        dark = graph.compile({"normal": N, "view": FACE,
                              "light_dir": (0, 0, -1)})
        self.assertNotEqual(lit.base_color, dark.base_color)
        rgb = graph.evaluate_node(to_rgb, {"normal": N, "view": FACE,
                                           "light_dir": SUN})
        self.assertGreater(rgb[0], rgb[2])  # red shader -> red colour

    def test_node_group_reuse_with_overrides(self):
        inner = m.MaterialNodeGraph("paint_group")
        body = inner.add_node("principled", base_color="#8c1626",
                              roughness=0.4, coat=1.0)
        inner.set_output(body)
        group = m.NodeGroup("paint", inner,
                            exposed={"color": (body, "base_color"),
                                     "roughness": (body, "roughness")})
        graph = m.MaterialNodeGraph("two_cars")
        graph.register_group(group)
        red = graph.add_group("paint")
        blue = graph.add_group("paint", color="#1446a0", roughness=0.15)
        mix = graph.add_node("mix_shader", fac=0.0)
        graph.connect(red, mix, "shader1")
        graph.connect(blue, mix, "shader2")
        graph.set_output(mix)
        self.assertEqual(graph.compile().base_color, "#8c1626")
        graph.nodes[mix].inputs["fac"] = 1.0
        params = graph.compile()
        self.assertEqual(params.base_color, "#1446a0")
        self.assertAlmostEqual(params.roughness, 0.15)
        self.assertEqual(params.coat, 1.0)  # group internals preserved
        # Overrides do not leak into the shared group definition.
        graph.nodes[mix].inputs["fac"] = 0.0
        self.assertEqual(graph.compile().base_color, "#8c1626")

    def test_graph_json_roundtrip_and_validation(self):
        graph = m.material_graph_preset("layer_weight_sheen")
        clone = m.MaterialNodeGraph.from_dict(
            json.loads(json.dumps(graph.to_dict())))
        ctx = {"normal": N, "view": GRAZE}
        self.assertEqual(clone.compile(ctx).as_dict(),
                         graph.compile(ctx).as_dict())
        # Socket kind mismatch, cycle, missing shader, unknown type.
        bad = m.MaterialNodeGraph()
        val = bad.add_node("value", value=0.5)
        mix = bad.add_node("mix_shader")
        bad.connect(val, mix, "shader1")
        bad.set_output(mix)
        with self.assertRaises(ValueError):
            bad.validate()
        cyc = m.MaterialNodeGraph()
        m1 = cyc.add_node("mix_shader")
        m2 = cyc.add_node("mix_shader")
        cyc.connect(m1, m2, "shader1")
        cyc.connect(m2, m1, "shader1")
        cyc.set_output(m1)
        with self.assertRaises(ValueError):
            cyc.validate()
        with self.assertRaises(ValueError):
            graph.add_node("not_a_node")
        with self.assertRaises(ValueError):
            m.MaterialNodeGraph().compile()

    def test_graph_presets_match_advanced(self):
        for name in ("wax", "car_paint", "velvet", "soap_bubble"):
            params = m.material_graph_preset(name).compile()
            direct = m.advanced_material(name)
            self.assertEqual(params.base_color, direct.base_color)
            self.assertEqual(params.coat, direct.coat)
            self.assertEqual(params.sheen, direct.sheen)
            self.assertEqual(params.subsurface, direct.subsurface)
            self.assertEqual(params.thin_film, direct.thin_film)


class TestPathtraceIntegration(unittest.TestCase):
    def test_pathtrace_material_accepts_lobes(self):
        params = m.material_graph_preset("car_paint").compile()
        mat = pt.Material(**params.pathtrace_kwargs())
        self.assertEqual(mat.coat, 1.0)
        with self.assertRaises(ValueError):
            pt.Material(coat=2.0)
        with self.assertRaises(ValueError):
            pt.Material(subsurface_radius=(9, 0, 0))

    def test_pathtrace_subsurface_backlit_glow(self):
        plain = _render_centre(
            pt.Material(albedo="#f2e3c2", roughness=0.45),
            sun=(0, 1, 0.3), sun_power=3.0)
        wax = _render_centre(
            pt.Material(**m.advanced_material("wax").pathtrace_kwargs()),
            sun=(0, 1, 0.3), sun_power=3.0)
        self.assertGreater(wax.pixel(16, 12)[0],
                           plain.pixel(16, 12)[0] + 0.3)

    def test_pathtrace_coat_and_sheen_and_film_differ(self):
        base = pt.Material(albedo="#8c1626", roughness=0.42)
        coated = pt.Material(albedo="#8c1626", roughness=0.42, coat=1.0,
                             coat_roughness=0.05)
        img_a, img_b = _render_centre(base), _render_centre(coated)
        peak_a = max(sum(p) for p in img_a.pixels)
        peak_b = max(sum(p) for p in img_b.pixels)
        self.assertGreater(peak_b, peak_a)  # sharp coat highlight
        velvet = _render_centre(pt.Material(
            **m.advanced_material("velvet").pathtrace_kwargs()))
        plain = _render_centre(pt.Material(albedo="#4a145e", roughness=0.92))
        rim = lambda img: sum(sum(img.pixel(x, 12)) for x in (11, 20))  # noqa
        self.assertGreater(rim(velvet), rim(plain))
        bubble = _render_centre(pt.Material(
            **m.advanced_material("soap_bubble").pathtrace_kwargs()))
        grey = _render_centre(pt.Material(albedo="#dfe9f2", roughness=0.06,
                                          coat=0.7, coat_roughness=0.03))
        # Thin film shifts hue on the sphere vs identical coat-only grey.
        diff = sum(abs(a[c] - b[c]) for a, b in
                   zip(bubble.pixels, grey.pixels) for c in range(3))
        self.assertGreater(diff, 0.05)


if __name__ == "__main__":
    unittest.main()
