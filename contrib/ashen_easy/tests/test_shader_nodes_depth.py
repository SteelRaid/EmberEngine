"""Tests: shader-node depth (wave/gradient nodes + deeper noise,
voronoi, color ramp, mix, bump, normal).

Run: python tests/test_shader_nodes_depth.py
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


m = _load("ashen_easy_materials_depth", "materials.py")
pt = _load("ashen_easy_pathtrace_depth", "pathtrace.py")

CTX = {"uv": (0.25, 0.75), "point": (1.0, 2.0, 3.0),
       "object": (0.5, -0.5, 0.25), "generated": (0.1, 0.2, 0.3),
       "normal": (0.0, 0.0, 1.0), "tangent": (1.0, 0.0, 0.0),
       "bitangent": (0.0, 1.0, 0.0), "view": (0.0, -1.0, 0.35)}


def _node(node_type, params=None, **inputs):
    graph = m.MaterialNodeGraph("t")
    node = graph.add_node(node_type, params=params, **inputs)
    graph.set_output(graph.add_node("principled"))
    return graph, node


class TestWaveGradient(unittest.TestCase):
    def test_wave_bands_profiles_and_period(self):
        # scale=1, bands along x: fac depends only on x, period 1.
        for profile, at in (("sin", {0.0: 0.5, 0.25: 1.0, 0.75: 0.0}),
                            ("saw", {0.0: 0.0, 0.25: 0.25, 0.75: 0.75}),
                            ("tri", {0.0: 0.0, 0.25: 0.5, 0.5: 1.0})):
            graph, wave = _node("Wave Texture", scale=1.0, params={
                "wave_type": "bands", "bands_direction": "x",
                "wave_profile": profile})
            for x, want in at.items():
                got = graph.evaluate_node(
                    wave, dict(CTX, object=(x, 9.0, -3.0)), output="fac")
                self.assertAlmostEqual(got, want, places=6,
                                       msg=(profile, x))
            a = graph.evaluate_node(wave, dict(CTX, object=(0.3, 0, 0)),
                                    output="fac")
            b = graph.evaluate_node(wave, dict(CTX, object=(1.3, 0, 0)),
                                    output="fac")
            self.assertAlmostEqual(a, b, places=6)   # period 1/scale
        # Colour output is the grey splat of fac.
        graph, wave = _node("wave", scale=2.0)
        fac = graph.evaluate_node(wave, CTX, output="fac")
        self.assertEqual(graph.evaluate_node(wave, CTX, output="color"),
                         (fac, fac, fac))

    def test_wave_rings_phase_distortion_directions(self):
        graph, wave = _node("wave", scale=1.0, params={
            "wave_type": "rings", "rings_direction": "spherical"})
        centre = graph.evaluate_node(wave, dict(CTX, object=(0, 0, 0)),
                                     output="fac")
        self.assertAlmostEqual(centre, 0.5, places=6)  # sin(0)
        shell = graph.evaluate_node(wave, dict(CTX, object=(0, 0, 0.25)),
                                    output="fac")
        self.assertAlmostEqual(shell, 1.0, places=6)
        # Rings about X ignore x.
        graph.nodes[wave].params["rings_direction"] = "x"
        a = graph.evaluate_node(wave, dict(CTX, object=(0, 0.3, 0.4)),
                                output="fac")
        b = graph.evaluate_node(wave, dict(CTX, object=(7, 0.3, 0.4)),
                                output="fac")
        self.assertAlmostEqual(a, b, places=6)
        # Phase offset shifts by exactly the offset; distortion moves it.
        graph.nodes[wave].inputs["phase_offset"] = 0.25
        shifted = graph.evaluate_node(wave, dict(CTX, object=(0, 0, 0)),
                                      output="fac")
        self.assertAlmostEqual(shifted, 1.0, places=6)
        graph.nodes[wave].inputs.update(phase_offset=0.0, distortion=1.5)
        warped = graph.evaluate_node(wave, CTX, output="fac")
        graph.nodes[wave].inputs["distortion"] = 0.0
        self.assertNotAlmostEqual(
            warped, graph.evaluate_node(wave, CTX, output="fac"), places=3)
        graph.nodes[wave].params["wave_type"] = "bogus"
        with self.assertRaises(ValueError):
            graph.validate()

    def test_gradient_types_ground_truth(self):
        cases = {
            "linear": ((0.25, 9, 9), 0.25),
            "quadratic": ((0.5, 0, 0), 0.25),
            "easing": ((0.5, 0, 0), 0.5),
            "diagonal": ((0.2, 0.6, 0), 0.4),
            "spherical": ((0.0, 0.0, 0.0), 1.0),
            "quadratic_sphere": ((0.5, 0.0, 0.0), 0.75),
            "radial": ((0.0, 1.0, 0.0), 0.75),
        }
        for kind, (vec, want) in cases.items():
            graph, grad = _node("Gradient Texture",
                                params={"gradient_type": kind})
            got = graph.evaluate_node(grad, dict(CTX, object=vec),
                                      output="fac")
            self.assertAlmostEqual(got, want, places=6, msg=kind)
        graph, grad = _node("gradient",
                            params={"gradient_type": "spherical"})
        self.assertEqual(graph.evaluate_node(
            grad, dict(CTX, object=(2, 0, 0)), output="fac"), 0.0)
        self.assertEqual(graph.evaluate_node(grad, CTX, output="color"),
                         (graph.evaluate_node(grad, CTX, output="fac"),) * 3)
        graph.nodes[grad].params["gradient_type"] = "bogus"
        with self.assertRaises(ValueError):
            graph.validate()


class TestNoiseVoronoiDepth(unittest.TestCase):
    def test_noise_types_all_differ_and_bounded(self):
        values = {}
        for kind in m.NOISE_TYPES:
            graph, noise = _node("noise", scale=3.0, detail=4.0,
                                 params={"noise_type": kind})
            fac = graph.evaluate_node(noise, CTX, output="fac")
            self.assertTrue(0.0 <= fac <= 1.0, (kind, fac))
            self.assertEqual(fac, graph.evaluate_node(noise, CTX,
                                                      output="fac"))
            color = graph.evaluate_node(noise, CTX, output="color")
            self.assertTrue(all(0.0 <= c <= 1.0 for c in color), kind)
            values[kind] = round(fac, 4)
        self.assertGreater(len(set(values.values())), 3, values)
        graph, noise = _node("noise", params={"noise_type": "bogus"})
        with self.assertRaises(ValueError):
            graph.validate()

    def test_noise_lacunarity_offset_gain_normalize(self):
        graph, noise = _node("noise", scale=3.0, detail=4.0,
                             params={"noise_type": "ridged_multifractal"})
        base = graph.evaluate_node(noise, CTX, output="fac")
        for change in ({"lacunarity": 3.5}, {"gain": 0.3}):
            graph.nodes[noise].inputs.update(change)
            self.assertNotAlmostEqual(
                graph.evaluate_node(noise, CTX, output="fac"), base,
                places=4, msg=change)
            graph.nodes[noise].inputs.update(lacunarity=2.0, gain=1.0)
        # Unnormalised fbm is the raw octave sum: >= normalised, and
        # detail=0 single octave is identical either way.
        graph, noise = _node("noise", scale=3.0, detail=4.0,
                             params={"normalize": False})
        raw = graph.evaluate_node(noise, CTX, output="fac")
        graph.nodes[noise].params["normalize"] = True
        self.assertGreater(raw, graph.evaluate_node(noise, CTX,
                                                    output="fac"))
        graph.nodes[noise].inputs["detail"] = 0.0
        one = graph.evaluate_node(noise, CTX, output="fac")
        graph.nodes[noise].params["normalize"] = False
        self.assertAlmostEqual(one, graph.evaluate_node(noise, CTX,
                                                        output="fac"))

    def test_voronoi_dimension_radius_w(self):
        # 1D: only x matters.
        graph, vor = _node("voronoi", scale=2.0, params={"dimension": 1})
        a = graph.evaluate_node(vor, dict(CTX, object=(0.3, 0, 0)),
                                output="distance")
        b = graph.evaluate_node(vor, dict(CTX, object=(0.3, 5, -2)),
                                output="distance")
        self.assertAlmostEqual(a, b, places=9)
        pos = graph.evaluate_node(vor, dict(CTX, object=(0.3, 5, -2)),
                                  output="position")
        self.assertEqual(pos[1:], (5.0, -2.0))   # pass-through
        # 2D: z ignored; 4D: w is a real axis (changes result, w output
        # is the feature point's w, near the input w).
        graph.nodes[vor].params["dimension"] = 2
        a = graph.evaluate_node(vor, CTX, output="distance")
        self.assertAlmostEqual(a, graph.evaluate_node(
            vor, dict(CTX, object=(0.5, -0.5, 99.0)),
            output="distance"), places=9)
        graph.nodes[vor].params["dimension"] = 4
        graph.nodes[vor].inputs["w"] = 0.0
        d0 = graph.evaluate_node(vor, CTX, output="distance")
        graph.nodes[vor].inputs["w"] = 2.7
        d1 = graph.evaluate_node(vor, CTX, output="distance")
        self.assertNotAlmostEqual(d0, d1, places=3)
        feat_w = graph.evaluate_node(vor, CTX, output="w")
        self.assertLess(abs(feat_w - 2.7), 1.0)
        # Radius is Euclidean F1 even under another metric, and equals
        # distance for euclidean f1.
        graph.nodes[vor].params.update(dimension=3, metric="manhattan")
        radius = graph.evaluate_node(vor, CTX, output="radius")
        graph.nodes[vor].params["metric"] = "euclidean"
        self.assertAlmostEqual(radius, graph.evaluate_node(
            vor, CTX, output="distance"), places=9)
        graph.nodes[vor].params["dimension"] = 5
        with self.assertRaises(ValueError):
            graph.validate()


class TestRampMixBumpNormalDepth(unittest.TestCase):
    def test_ramp_alpha_stops(self):
        graph, ramp = _node("color_ramp", fac=0.5, params={"stops": [
            (0.0, "#000000", 0.0), (1.0, "#ffffff", 1.0)]})
        self.assertAlmostEqual(graph.evaluate_node(ramp, CTX,
                                                   output="alpha"), 0.5)
        self.assertEqual(graph.evaluate_node(ramp, CTX, output="color"),
                         (0.5, 0.5, 0.5))
        # 4-tuple colour carries alpha; default alpha is 1.
        graph.nodes[ramp].params["stops"] = [(0.0, (1, 0, 0, 0.25)),
                                             (1.0, "#ffffff")]
        graph.nodes[ramp].inputs["fac"] = 0.0
        self.assertAlmostEqual(graph.evaluate_node(ramp, CTX,
                                                   output="alpha"), 0.25)
        graph.nodes[ramp].inputs["fac"] = 1.0
        self.assertAlmostEqual(graph.evaluate_node(ramp, CTX,
                                                   output="alpha"), 1.0)

    def test_mix_blend_modes(self):
        def mix(blend, fac=1.0, c1=(0.25, 0.5, 0.75), c2=(0.5, 0.5, 0.5),
                **params):
            graph, node = _node("Mix", fac=fac, color1=c1, color2=c2,
                                params=dict(blend_type=blend, **params))
            return graph.evaluate_node(node, CTX)
        self.assertEqual(mix("multiply"), (0.125, 0.25, 0.375))
        self.assertEqual(mix("screen"), (0.625, 0.75, 0.875))
        self.assertEqual(mix("darken"), (0.25, 0.5, 0.5))
        self.assertEqual(mix("lighten"), (0.5, 0.5, 0.75))
        self.assertEqual(mix("add"), (0.75, 1.0, 1.25))
        self.assertEqual(mix("add", clamp_result=True), (0.75, 1.0, 1.0))
        self.assertEqual(mix("difference"), (0.25, 0.0, 0.25))
        self.assertEqual(mix("subtract"), (-0.25, 0.0, 0.25))
        self.assertEqual(mix("divide", c2=(0.5, 0.25, 0.0)),
                         (0.5, 2.0, 0.0))
        # fac interpolates color1 -> blend result; clamp_factor default.
        self.assertEqual(mix("multiply", fac=0.0), (0.25, 0.5, 0.75))
        self.assertEqual(mix("multiply", fac=5.0), mix("multiply"))
        extra = mix("mix", fac=2.0, clamp_factor=False)
        self.assertEqual(extra, (0.75, 0.5, 0.25))   # extrapolated
        # HSV modes: hue of blue on red keeps red's sat/value.
        hue = mix("hue", c1=(1.0, 0.0, 0.0), c2=(0.0, 0.0, 1.0))
        self.assertAlmostEqual(hue[2], 1.0, places=6)
        self.assertAlmostEqual(hue[0], 0.0, places=6)
        for blend in m.MIX_BLEND_TYPES:   # every advertised mode works
            out = mix(blend, fac=0.7)
            self.assertTrue(all(math.isfinite(c) for c in out), blend)
        # Plain hex mix keeps the historic sRGB hex result.
        graph, node = _node("mix_color", fac=0.5, color1="#000000",
                            color2="#ffffff")
        self.assertEqual(graph.evaluate_node(node, CTX), "#808080")
        graph.nodes[node].params["blend_type"] = "bogus"
        with self.assertRaises(ValueError):
            graph.validate()

    def test_bump_invert_and_normal_map_invert_green(self):
        graph = m.MaterialNodeGraph()
        coord = graph.add_node("tex_coord")
        sep = graph.add_node("separate_xyz")
        graph.connect(coord, sep, "vector", output="uv")
        bump = graph.add_node("bump", strength=4.0)
        graph.connect(sep, bump, "height", output="x")
        graph.set_output(graph.add_node("principled"))
        normal = graph.evaluate_node(bump, CTX)
        graph.nodes[bump].params["invert"] = True
        flipped = graph.evaluate_node(bump, CTX)
        self.assertLess(normal[0], -0.1)
        self.assertGreater(flipped[0], 0.1)
        self.assertAlmostEqual(normal[0], -flipped[0], places=6)
        graph, node = _node("normal_map", color=(0.5, 1.0, 0.5))
        up = graph.evaluate_node(node, CTX)
        graph.nodes[node].params["invert_green"] = True
        down = graph.evaluate_node(node, CTX)
        self.assertGreater(up[1], 0.9)
        self.assertLess(down[1], -0.9)

    def test_normal_node_dot(self):
        graph, node = _node("normal", normal=(0.0, 0.0, 2.0))
        self.assertEqual(graph.evaluate_node(node, CTX,
                                             output="normal"),
                         (0.0, 0.0, 1.0))
        dot = graph.evaluate_node(node, CTX, output="dot")
        view = CTX["view"]
        want = view[2] / math.sqrt(sum(v * v for v in view))
        self.assertAlmostEqual(dot, want, places=9)


class TestPresetsRender(unittest.TestCase):
    def test_new_presets_json_roundtrip(self):
        for name in ("wave_rings_bump", "gradient_mix"):
            graph = m.procedural_graph_preset(name)
            clone = m.MaterialNodeGraph.from_dict(
                json.loads(json.dumps(graph.to_dict())))
            self.assertEqual(clone.evaluate_surface(CTX).as_dict(),
                             graph.evaluate_surface(CTX).as_dict(), name)
            self.assertEqual(m.material_graph_preset(name).name, name)

    def test_wave_and_gradient_presets_render_per_pixel(self):
        def render(mat):
            scene = pt.Scene(
                spheres=[pt.Sphere((0, 0, 1), 1.0, mat)],
                planes=[pt.Plane(material=pt.Material(albedo="#888888"))],
                sun_direction=(-0.4, -0.3, 1.0), sun_power=2.5)
            return pt.render(scene, pt.Camera(eye=(0, -6, 2.0),
                                              target=(0, 0, 0.8)),
                             width=48, height=32, spp=2, max_depth=1,
                             backend="python")
        flat = render(pt.Material(albedo="#7a7f87", roughness=0.5))
        for name in ("wave_rings_bump", "gradient_mix"):
            img = render(pt.Material(
                shader_graph=m.procedural_graph_preset(name)))
            unique = {tuple(round(c, 3) for c in img.pixel(x, 14))
                      for x in range(14, 35)}
            self.assertGreater(len(unique), 6, name)
            diff = sum(abs(a[c] - b[c]) for a, b in
                       zip(img.pixels, flat.pixels) for c in range(3))
            self.assertGreater(diff, 1.0, name)


if __name__ == "__main__":
    unittest.main()
