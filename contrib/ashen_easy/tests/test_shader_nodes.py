"""Tests: shader-node expansion + per-pixel pathtrace integration.

TexCoord / Mapping / Image / Noise / Voronoi / ColorRamp / Math / Bump /
NormalMap nodes in materials.MaterialNodeGraph, evaluated per hit by
pathtrace.Material(shader_graph=...).
Run: python -m pytest contrib/ashen_easy/tests/test_shader_nodes.py
or standalone: python contrib/ashen_easy/tests/test_shader_nodes.py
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


m = _load("ashen_easy_materials_shader", "materials.py")
pt = _load("ashen_easy_pathtrace_shader", "pathtrace.py")

CTX = {"uv": (0.25, 0.75), "point": (1.0, 2.0, 3.0),
       "object": (0.5, -0.5, 0.25), "generated": (0.1, 0.2, 0.3),
       "normal": (0.0, 0.0, 1.0), "tangent": (1.0, 0.0, 0.0),
       "bitangent": (0.0, 1.0, 0.0), "view": (0.0, -1.0, 0.35)}


def _graph_with(node_type, params=None, **inputs):
    graph = m.MaterialNodeGraph("t")
    node = graph.add_node(node_type, params=params, **inputs)
    shader = graph.add_node("principled")
    graph.set_output(shader)
    return graph, node


class TestTexCoordMapping(unittest.TestCase):
    def test_tex_coord_all_outputs(self):
        graph, coord = _graph_with("Texture Coordinate")
        self.assertEqual(graph.evaluate_node(coord, CTX, output="uv"),
                         (0.25, 0.75, 0.0))
        self.assertEqual(graph.evaluate_node(coord, CTX, output="object"),
                         (0.5, -0.5, 0.25))
        self.assertEqual(graph.evaluate_node(coord, CTX, output="generated"),
                         (0.1, 0.2, 0.3))
        self.assertEqual(graph.evaluate_node(coord, CTX, output="normal"),
                         (0.0, 0.0, 1.0))
        for name in ("camera", "window", "reflection"):
            value = graph.evaluate_node(coord, CTX, output=name)
            self.assertEqual(len(value), 3)
        # Reflection of view (0,-1,.35)n about +Z flips the z sign only
        # relative to the incoming direction.
        refl = graph.evaluate_node(coord, CTX, output="reflection")
        self.assertGreater(refl[1], 0.9)
        self.assertGreater(refl[2], 0.0)

    def test_mapping_point_texture_vector_normal(self):
        graph = m.MaterialNodeGraph()
        coord = graph.add_node("tex_coord")
        mapping = graph.add_node("mapping", location=(1, 0, 0),
                                 scale=(2, 3, 4))
        graph.connect(coord, mapping, "vector", output="object")
        self.assertEqual(graph.evaluate_node(mapping, CTX),
                         (2.0, -1.5, 1.0))
        # Texture type is the inverse transform.
        graph.nodes[mapping].params["type"] = "texture"
        back = graph.evaluate_node(mapping, dict(
            CTX, object=(2.0, -1.5, 1.0)))
        for got, want in zip(back, (0.5, -0.5, 0.25)):
            self.assertAlmostEqual(got, want)
        # Vector type ignores translation; Normal renormalises.
        graph.nodes[mapping].params["type"] = "vector"
        self.assertEqual(graph.evaluate_node(mapping, CTX),
                         (1.0, -1.5, 1.0))
        graph.nodes[mapping].params["type"] = "normal"
        normal = graph.evaluate_node(mapping, CTX)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in normal)), 1.0)
        # Rotation: 90 degrees about Z sends +X to +Y.
        rot = graph.add_node("mapping", vector=(1, 0, 0),
                             rotation=(0, 0, math.pi / 2))
        rotated = graph.evaluate_node(rot, CTX)
        self.assertAlmostEqual(rotated[0], 0.0, places=6)
        self.assertAlmostEqual(rotated[1], 1.0, places=6)
        graph.nodes[mapping].params["type"] = "bogus"
        graph.set_output(graph.add_node("principled"))
        with self.assertRaises(ValueError):
            graph.validate()


class TestImageNoiseVoronoi(unittest.TestCase):
    PIXELS = [[(1, 0, 0, 1), (0, 1, 0, 0.5)],
              [(0, 0, 1, 1), (1, 1, 1, 0)]]

    def _image(self, **params):
        params.setdefault("pixels", self.PIXELS)
        params.setdefault("color_space", "non-color")
        params.setdefault("interpolation", "closest")
        return _graph_with("Image Texture", params=params)

    def test_image_pixels_extensions_and_alpha(self):
        graph, image = self._image()
        # v up: (0.25, 0.75) is the top-left red texel.
        self.assertEqual(graph.evaluate_node(
            image, dict(CTX, uv=(0.25, 0.75))), (1.0, 0.0, 0.0))
        self.assertEqual(graph.evaluate_node(
            image, dict(CTX, uv=(0.75, 0.75)), output="alpha"), 0.5)
        # Repeat wraps; clip returns transparent black outside.
        self.assertEqual(graph.evaluate_node(
            image, dict(CTX, uv=(1.25, 0.75))), (1.0, 0.0, 0.0))
        clip, clip_img = self._image(extension="clip")
        self.assertEqual(clip.evaluate_node(
            clip_img, dict(CTX, uv=(1.25, 0.75)), output="alpha"), 0.0)
        mirror, mirror_img = self._image(extension="mirror")
        self.assertEqual(mirror.evaluate_node(
            mirror_img, dict(CTX, uv=(1.25, 0.75))), (0.0, 1.0, 0.0))
        # sRGB pixels decode to linear; 0..255 pixels are accepted.
        srgb, srgb_img = self._image(
            pixels=[[(128, 128, 128)]], color_space="srgb")
        value = srgb.evaluate_node(srgb_img, CTX)[0]
        self.assertAlmostEqual(value, (128 / 255) ** 2.2, places=4)

    def test_image_texture_object_duck_type(self):
        class FakeTexture:
            name = "fake"
            def sample_linear(self, u, v):
                return (u, v, 0.25, 0.75)
            def sample(self, u, v):
                return (0.1, 0.2, 0.3, 1.0)
        graph, image = _graph_with("image", params={"image": FakeTexture()})
        self.assertEqual(graph.evaluate_node(image, CTX), (0.25, 0.75, 0.25))
        graph.nodes[image].params["color_space"] = "non-color"
        self.assertEqual(graph.evaluate_node(image, CTX), (0.1, 0.2, 0.3))
        # JSON round-trip keeps a name ref, not the live object.
        data = json.loads(json.dumps(graph.to_dict()))
        self.assertEqual(data["nodes"][0]["params"]["image_ref"], "fake")

    def test_noise_deterministic_and_sensitive(self):
        graph, noise = _graph_with("Noise Texture", scale=3.0, detail=4.0)
        a = graph.evaluate_node(noise, CTX)
        self.assertEqual(a, graph.evaluate_node(noise, CTX))
        self.assertTrue(0.0 <= a <= 1.0)
        moved = graph.evaluate_node(
            noise, dict(CTX, object=(2.5, 1.0, -1.0)))
        self.assertNotAlmostEqual(a, moved, places=3)
        color = graph.evaluate_node(noise, CTX, output="color")
        self.assertEqual(len(color), 3)
        self.assertTrue(all(0.0 <= c <= 1.0 for c in color))
        for change in ({"scale": 9.0}, {"detail": 0.0},
                       {"distortion": 2.0}, {"w": 3.0}):
            graph.nodes[noise].inputs.update(change)
            self.assertNotAlmostEqual(
                graph.evaluate_node(noise, CTX), a, places=4, msg=change)
            graph.nodes[noise].inputs.update(
                {"scale": 3.0, "detail": 4.0, "distortion": 0.0, "w": 0.0})

    def test_voronoi_features_and_metrics(self):
        graph, vor = _graph_with("Voronoi Texture", scale=2.0)
        f1 = graph.evaluate_node(vor, CTX, output="distance")
        graph.nodes[vor].params["feature"] = "f2"
        f2 = graph.evaluate_node(vor, CTX, output="distance")
        self.assertGreaterEqual(f2, f1)
        graph.nodes[vor].params["feature"] = "distance_to_edge"
        edge = graph.evaluate_node(vor, CTX, output="distance")
        self.assertAlmostEqual(edge, (f2 - f1) / 2, places=6)
        graph.nodes[vor].params["feature"] = "f1"
        color = graph.evaluate_node(vor, CTX, output="color")
        position = graph.evaluate_node(vor, CTX, output="position")
        self.assertEqual(color, graph.evaluate_node(vor, CTX, output="color"))
        self.assertEqual(len(position), 3)
        # Zero randomness: feature points sit on cell centres.
        graph.nodes[vor].inputs["randomness"] = 0.0
        centred = graph.evaluate_node(
            vor, dict(CTX, object=(0.25, 0.25, 0.25)), output="distance")
        self.assertAlmostEqual(centred, 0.0, places=6)
        graph.nodes[vor].params["metric"] = "manhattan"
        graph.nodes[vor].inputs["randomness"] = 1.0
        self.assertNotAlmostEqual(
            graph.evaluate_node(vor, CTX, output="distance"), f1, places=4)


class TestRampMathBumpNormal(unittest.TestCase):
    def test_color_ramp_modes(self):
        stops = [(0.0, "#000000"), (0.5, "#ff0000"), (1.0, "#ffffff")]
        graph, ramp = _graph_with("ColorRamp", params={"stops": stops})
        self.assertEqual(graph.evaluate_node(ramp, CTX), (1.0, 0.0, 0.0))
        graph.nodes[ramp].inputs["fac"] = 0.25
        mid = graph.evaluate_node(ramp, CTX)
        self.assertAlmostEqual(mid[0], 0.5)     # linear in linear light
        graph.nodes[ramp].params["interpolation"] = "constant"
        self.assertEqual(graph.evaluate_node(ramp, CTX), (0.0, 0.0, 0.0))
        for mode in ("ease", "cardinal", "bspline"):
            graph.nodes[ramp].params["interpolation"] = mode
            value = graph.evaluate_node(ramp, CTX)
            self.assertTrue(all(0.0 <= c <= 1.0 for c in value), mode)
        graph.nodes[ramp].inputs["fac"] = 5.0   # clamps to last stop
        graph.nodes[ramp].params["interpolation"] = "linear"
        self.assertEqual(graph.evaluate_node(ramp, CTX), (1.0, 1.0, 1.0))

    def test_math_operations(self):
        cases = {"add": (2, 3, 0, 5), "subtract": (2, 3, 0, -1),
                 "multiply": (2, 3, 0, 6), "divide": (6, 3, 0, 2),
                 "multiply_add": (2, 3, 4, 10), "power": (2, 3, 0, 8),
                 "sqrt": (9, 0, 0, 3), "minimum": (2, 3, 0, 2),
                 "maximum": (2, 3, 0, 3), "less_than": (2, 3, 0, 1),
                 "greater_than": (2, 3, 0, 0), "compare": (2, 2.1, 0.2, 1),
                 "floor": (2.7, 0, 0, 2), "ceil": (2.1, 0, 0, 3),
                 "fraction": (2.25, 0, 0, 0.25),
                 "floored_modulo": (-1, 3, 0, 2), "wrap": (5, 0, 2, 1),
                 "snap": (2.7, 0.5, 0, 2.5), "ping_pong": (3, 2, 0, 1),
                 "sign": (-4, 0, 0, -1)}
        for op, (a, b, c, want) in cases.items():
            graph, node = _graph_with(
                "math", params={"operation": op},
                value1=a, value2=b, value3=c)
            self.assertAlmostEqual(graph.evaluate_node(node, CTX), want,
                                   msg=op)
        # Blender safety: divide/log by invalid -> 0, clamp option.
        graph, node = _graph_with("math", params={"operation": "divide"},
                                  value1=1, value2=0)
        self.assertEqual(graph.evaluate_node(node, CTX), 0.0)
        graph.nodes[node].params = {"operation": "add", "use_clamp": True}
        graph.nodes[node].inputs.update(value1=0.8, value2=0.8)
        self.assertEqual(graph.evaluate_node(node, CTX), 1.0)
        graph.nodes[node].params = {"operation": "bogus"}
        with self.assertRaises(ValueError):
            graph.validate()
        # Every advertised operation evaluates without raising.
        for op in m.MATH_OPERATIONS:
            g2, n2 = _graph_with("math", params={"operation": op},
                                 value1=0.7, value2=1.3, value3=0.2)
            self.assertTrue(math.isfinite(g2.evaluate_node(n2, CTX)), op)

    def test_bump_tilts_against_height_gradient(self):
        # Height = uv.x (TexCoord -> Separate XYZ): rising toward +tangent,
        # so the bumped normal tilts toward -tangent.
        graph = m.MaterialNodeGraph()
        coord = graph.add_node("tex_coord")
        sep = graph.add_node("separate_xyz")
        graph.connect(coord, sep, "vector", output="uv")
        bump = graph.add_node("bump", strength=4.0)
        graph.connect(sep, bump, "height", output="x")
        normal = graph.evaluate_node(bump, CTX)
        self.assertLess(normal[0], -0.1)
        self.assertAlmostEqual(normal[1], 0.0, places=6)
        self.assertGreater(normal[2], 0.9)
        graph.nodes[bump].inputs["strength"] = 0.0
        self.assertEqual(graph.evaluate_node(bump, CTX), (0.0, 0.0, 1.0))
        # Constant height: no gradient, no tilt.
        flat = graph.add_node("bump", strength=5.0, height=0.7)
        self.assertEqual(graph.evaluate_node(flat, CTX), (0.0, 0.0, 1.0))

    def test_normal_map_decode(self):
        graph, node = _graph_with("Normal Map", color=(0.5, 0.5, 1.0))
        self.assertEqual(graph.evaluate_node(node, CTX), (0.0, 0.0, 1.0))
        graph.nodes[node].inputs["color"] = (1.0, 0.5, 0.5)
        tilted = graph.evaluate_node(node, CTX)
        self.assertGreater(tilted[0], 0.9)     # +tangent encoded
        graph.nodes[node].inputs["strength"] = 0.0
        self.assertEqual(graph.evaluate_node(node, CTX), (0.0, 0.0, 1.0))


class TestSocketsAndSerialisation(unittest.TestCase):
    def test_implicit_socket_conversions(self):
        graph = m.MaterialNodeGraph()
        value = graph.add_node("value", value=0.4)
        shader = graph.add_node("principled")
        graph.connect(value, shader, "base_color")     # value -> colour
        graph.connect(value, shader, "normal")         # value -> vector
        graph.set_output(shader)
        params = graph.compile(CTX)
        # 0.4 linear grey -> sRGB hex via _as_hex gamma encode.
        self.assertEqual(params.base_color, "#a8a8a8")
        # Colour -> value is luminance; vector -> value is length.
        color = graph.add_node("color", color="#ffffff")
        math_node = graph.add_node("math", params={"operation": "add"},
                                   value2=0.0)
        graph.connect(color, math_node, "value1")
        self.assertAlmostEqual(graph.evaluate_node(math_node, CTX), 1.0)
        vec = graph.add_node("vector", vector=(3, 4, 0))
        graph.connect(vec, math_node, "value1")
        self.assertAlmostEqual(graph.evaluate_node(math_node, CTX), 5.0)

    def test_validation_rejects_bad_links(self):
        graph = m.MaterialNodeGraph()
        noise = graph.add_node("noise")
        mix = graph.add_node("mix_shader")
        graph.connect(noise, mix, "shader1", output="fac")
        graph.set_output(mix)
        with self.assertRaises(ValueError):     # value cannot feed shader
            graph.validate()
        graph2 = m.MaterialNodeGraph()
        coord = graph2.add_node("tex_coord")
        shader = graph2.add_node("principled")
        graph2.connect(coord, shader, "roughness", output="bogus")
        graph2.set_output(shader)
        with self.assertRaises(ValueError):     # unknown output socket
            graph2.validate()

    def test_json_roundtrip_procedural_presets(self):
        for name in ("noise_ramp_bump", "voronoi_cells", "image_checker"):
            graph = m.procedural_graph_preset(name)
            clone = m.MaterialNodeGraph.from_dict(
                json.loads(json.dumps(graph.to_dict())))
            self.assertEqual(clone.evaluate_surface(CTX).as_dict(),
                             graph.evaluate_surface(CTX).as_dict(), name)

    def test_principled_normal_blend_and_dict(self):
        a = m.PrincipledParams(normal=(0, 0, 1))
        b = m.PrincipledParams(normal=(1, 0, 0))
        blended = a.blend(b, 0.5)
        self.assertAlmostEqual(blended.normal[0], blended.normal[2])
        restored = m.PrincipledParams.from_dict(
            json.loads(json.dumps(a.as_dict())))
        self.assertEqual(restored.normal, (0.0, 0.0, 1.0))


def _render(mat, width=48, height=32, spp=2, plane_mat=None):
    scene = pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1.0, mat)],
        planes=[pt.Plane(material=plane_mat or pt.Material(albedo="#888888"))],
        sun_direction=(-0.4, -0.3, 1.0), sun_power=2.5)
    return pt.render(scene, pt.Camera(eye=(0, -6, 2.0), target=(0, 0, 0.8)),
                     width=width, height=height, spp=spp, max_depth=1,
                     backend="python")


class TestPathtracePerPixel(unittest.TestCase):
    def test_hit_level_graph_varies_per_point(self):
        graph = m.procedural_graph_preset("noise_ramp_bump")
        scene = pt.Scene(spheres=[pt.Sphere(
            (0, 0, 1), 1.0, pt.Material(shader_graph=graph))])
        hits = [scene.intersect((x, -6, 1.0), (0, 1, 0))
                for x in (-0.6, -0.2, 0.2, 0.6)]
        albedos = {tuple(round(c, 3) for c in hit.albedo) for hit in hits}
        normals = {tuple(round(c, 3) for c in hit.normal) for hit in hits}
        roughness = {round(hit.roughness, 3) for hit in hits}
        self.assertGreater(len(albedos), 2)     # not one flat colour
        self.assertGreater(len(normals), 2)     # bump per hit
        self.assertGreater(len(roughness), 1)   # math-driven roughness
        for hit in hits:                        # bump stays facing
            self.assertGreater(hit.normal[1], -1.0)

    def test_render_noise_graph_is_per_pixel_and_deterministic(self):
        mat = pt.Material(
            shader_graph=m.procedural_graph_preset("noise_ramp_bump"))
        img_a, img_b = _render(mat), _render(mat)
        self.assertEqual(img_a.pixels, img_b.pixels)   # same seed, same px
        sphere_px = [img_a.pixel(x, 14) for x in range(14, 35)]
        unique = {tuple(round(c, 3) for c in px) for px in sphere_px}
        self.assertGreater(len(unique), 8)
        flat = _render(pt.Material(albedo="#7a7f87", roughness=0.65))
        diff = sum(abs(a[c] - b[c]) for a, b in
                   zip(img_a.pixels, flat.pixels) for c in range(3))
        self.assertGreater(diff, 1.0)

    def test_render_voronoi_image_normalmap_graphs_differ(self):
        voronoi = _render(pt.Material(
            shader_graph=m.procedural_graph_preset("voronoi_cells")))
        image = _render(pt.Material(
            shader_graph=m.procedural_graph_preset("image_checker")))
        # NormalMap graph: encoded tilt pattern from an image node.
        graph = m.MaterialNodeGraph("nm")
        coord = graph.add_node("tex_coord")
        mapping = graph.add_node("mapping", scale=(6, 6, 1))
        graph.connect(coord, mapping, "vector", output="uv")
        pixels = [[(0.85, 0.5, 0.6), (0.15, 0.5, 0.6)] * 4] * 8
        img_node = graph.add_node("image", params={
            "pixels": pixels, "color_space": "non-color",
            "interpolation": "closest"})
        graph.connect(mapping, img_node, "vector")
        normal_map = graph.add_node("normal_map", strength=1.5)
        graph.connect(img_node, normal_map, "color")
        shader = graph.add_node("principled", base_color="#b8b2a4",
                                roughness=0.35)
        graph.connect(normal_map, shader, "normal")
        graph.set_output(shader)
        bumped = _render(pt.Material(shader_graph=graph))
        flat = _render(pt.Material(albedo="#b8b2a4", roughness=0.35))
        for label, img in (("voronoi", voronoi), ("image", image),
                           ("normal_map", bumped)):
            diff = sum(abs(a[c] - b[c]) for a, b in
                       zip(img.pixels, flat.pixels) for c in range(3))
            self.assertGreater(diff, 0.5, label)
            unique = {tuple(round(c, 3) for c in img.pixel(x, 14))
                      for x in range(14, 35)}
            self.assertGreater(len(unique), 4, label)

    def test_graph_on_plane_and_mesh_and_rust_blocker(self):
        plane_img = _render(
            pt.Material(albedo="#888888"),
            plane_mat=pt.Material(
                shader_graph=m.procedural_graph_preset("voronoi_cells")))
        plain = _render(pt.Material(albedo="#888888"))
        diff = sum(abs(a[c] - b[c]) for a, b in
                   zip(plane_img.pixels, plain.pixels) for c in range(3))
        self.assertGreater(diff, 0.5)
        mesh = pt.uv_sphere_mesh((0, 0, 1), 1.0, segments=16, rings=8,
                                 material=pt.Material(shader_graph=(
                                     m.procedural_graph_preset(
                                         "noise_ramp_bump"))))
        scene = pt.Scene(meshes=[mesh], sun_power=2.5)
        img = pt.render(scene, pt.Camera(eye=(0, -6, 2), target=(0, 0, 1)),
                        width=32, height=24, spp=1, max_depth=1,
                        backend="python")
        unique = {tuple(round(c, 3) for c in img.pixel(x, 12))
                  for x in range(8, 24)}
        self.assertGreater(len(unique), 4)
        # Graph materials are Python-path (like textures): explicit Rust
        # raises with the reason, auto falls back.
        if pt.backend_info().get("available"):
            with self.assertRaises(ValueError):
                pt.render(scene, pt.Camera(), width=8, height=8, spp=1,
                          backend="rust")
        with self.assertRaises(ValueError):
            pt.Material(shader_graph=object())


if __name__ == "__main__":
    unittest.main()
