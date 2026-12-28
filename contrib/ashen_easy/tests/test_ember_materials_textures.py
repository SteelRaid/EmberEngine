"""Ember breadth: extra Blender shader nodes + texture ops/procedurals.

Run: python -m pytest contrib/ashen_easy/tests/test_ember_materials_textures.py
or standalone: python contrib/ashen_easy/tests/test_ember_materials_textures.py
"""
import json
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import materials as m
import textures as t

CTX = {"uv": (0.3, 0.7), "point": (0.3, 0.7, 0.0),
       "normal": (0.0, 0.0, 1.0), "view": (0.0, -1.0, 0.35)}


def eval_node(node_type, output=None, ctx=None, params=None, **inputs):
    g = m.MaterialNodeGraph("t")
    nid = g.add_node(node_type, params=params, **inputs)
    return g.evaluate_node(nid, dict(CTX, **(ctx or {})), output=output)


class TestPrincipledSubInputs(unittest.TestCase):
    def test_new_fields_validate_blend_serialise(self):
        p = m.PrincipledParams(specular_ior_level=0.8, diffuse_roughness=0.4,
                               transmission=0.5, transmission_roughness=0.2,
                               subsurface_scale=2.0, subsurface_ior=1.33,
                               subsurface_anisotropy=0.3, coat_tint="#ffccaa",
                               coat_normal=(0, 0, 1), anisotropy_rotation=0.25,
                               thin_film_ior=1.4, tangent=(1, 0, 0))
        clone = m.PrincipledParams.from_dict(
            json.loads(json.dumps(p.as_dict())))
        self.assertEqual(clone, p)
        blended = p.blend(m.PrincipledParams(), 0.5)
        self.assertAlmostEqual(blended.specular_ior_level, 0.65)
        with self.assertRaises(ValueError):
            m.PrincipledParams(subsurface_ior=0.5)
        with self.assertRaises(ValueError):
            m.PrincipledParams(anisotropy_rotation=2.0)

    def test_principled_node_new_inputs(self):
        g = m.MaterialNodeGraph("g")
        g.set_output(g.add_node("principled", ior=1.33, transmission=0.9,
                                coat_tint="#aaccff", specular_ior_level=0.7,
                                subsurface_radius=(0.5, 0.2, 0.1)))
        p = g.compile(CTX)
        self.assertEqual((p.ior, p.transmission, p.coat_tint),
                         (1.33, 0.9, "#aaccff"))
        self.assertEqual(p.subsurface_radius, (0.5, 0.2, 0.1))

    def test_more_advanced_presets(self):
        names = m.list_advanced_materials()
        self.assertGreaterEqual(len(names), 36)
        for name in ("ceramic", "chrome", "ice", "water", "carbon_fiber",
                     "pearl", "rusted_iron", "leaf"):
            self.assertIn(name, names)
            self.assertEqual(m.validate_pbr(m.advanced_material(name)), [])
        self.assertTrue(m.validate_pbr(
            m.PrincipledParams(metallic=1.0, subsurface=0.5,
                               base_color="#050505")))

    def test_color_helpers(self):
        warm, cool = m.kelvin_to_rgb(2700), m.kelvin_to_rgb(10000)
        self.assertGreater(warm[0], warm[2])
        self.assertGreater(cool[2], cool[0] - 0.2)
        self.assertAlmostEqual(m.ior_from_f0(m.f0_from_ior(1.5)), 1.5)
        self.assertAlmostEqual(m.roughness_to_alpha(0.5), 0.25)
        self.assertGreater(m.contrast_ratio("#000000", "#ffffff"), 20)
        self.assertEqual(len(m.color_palette("#c0392b", "triadic")), 3)
        self.assertEqual(m.wavelength_to_rgb(650)[0], max(
            m.wavelength_to_rgb(650)))
        with self.assertRaises(ValueError):
            m.kelvin_to_rgb(50)


class TestExtraNodes(unittest.TestCase):
    def test_catalog_breadth(self):
        self.assertGreaterEqual(len(m.NODE_TYPES), 85)
        for cat in ("shader", "texture", "color", "converter", "input",
                    "vector", "output"):
            self.assertTrue(m.list_node_types(cat), cat)
        catalog = m.node_catalog()
        json.dumps(catalog)
        self.assertIn("brick_texture", catalog["brick_texture"]["aliases"]
                      + ["brick_texture"])

    def test_texture_nodes(self):
        brick_fac = eval_node("brick", output="fac", scale=5.0)
        self.assertTrue(0.0 <= brick_fac <= 1.0)
        self.assertIn(eval_node("checker", output="fac", scale=2.0),
                      (0.0, 1.0))
        a = eval_node("white_noise", output="value")
        self.assertEqual(a, eval_node("white_noise", output="value"))
        self.assertTrue(0.0 <= eval_node("musgrave", scale=3.0) <= 1.0)
        self.assertEqual(len(eval_node("magic", output="color")), 3)
        self.assertTrue(0.0 <= eval_node("gabor", output="value") <= 1.0)
        sky = eval_node("sky", params={"sun_elevation": 30})
        self.assertEqual(len(sky), 3)
        env = eval_node("environment", params={"zenith": "#336699"})
        self.assertEqual(len(env), 3)

    def test_color_converter_nodes(self):
        self.assertEqual(eval_node("invert", color="#000000", fac=1.0),
                         (1.0, 1.0, 1.0))
        gamma = eval_node("gamma", color=(0.25, 0.25, 0.25), gamma=2.0)
        self.assertAlmostEqual(gamma[0], 0.0625)
        self.assertEqual(len(eval_node("hue_saturation", color="#c0392b")), 3)
        self.assertEqual(len(eval_node("bright_contrast", color="#808080",
                                       bright=0.1, contrast=0.2)), 3)
        curved = eval_node("rgb_curves", color=(0.5, 0.5, 0.5),
                           params={"curve": [(0, 0), (0.5, 0.25), (1, 1)]})
        self.assertAlmostEqual(curved[0], 0.25)
        self.assertAlmostEqual(eval_node("clamp", value=2.0), 1.0)
        self.assertAlmostEqual(eval_node(
            "map_range", value=0.5, to_min=10.0, to_max=20.0,
            output="result"), 15.0)
        self.assertAlmostEqual(eval_node(
            "map_range", value=0.3, params={"interpolation": "stepped"},
            steps=4.0, output="result"), 0.25)
        self.assertAlmostEqual(eval_node("rgb_to_bw", color="#ffffff"), 1.0,
                               places=5)
        sep = eval_node("separate_color", color="#ff0000", output="red")
        self.assertAlmostEqual(sep, 1.0)
        comb = eval_node("combine_color", red=1.0, green=0.0, blue=0.0)
        self.assertEqual(comb, (1.0, 0.0, 0.0))
        self.assertEqual(len(eval_node("blackbody", temperature=3200)), 3)
        self.assertEqual(len(eval_node("wavelength", wavelength=530)), 3)
        self.assertAlmostEqual(eval_node(
            "float_curve", value=0.5,
            params={"points": [(0, 0), (1, 0.5)]}), 0.25)
        fall = eval_node("light_falloff", strength=100.0,
                         output="quadratic", ctx={"light_distance": 2.0})
        self.assertAlmostEqual(fall, 25.0)

    def test_vector_math_ops(self):
        for op in m.VECTOR_MATH_OPERATIONS:
            val = eval_node("vector_math", params={"operation": op},
                            vector1=(1.0, 2.0, 3.0), vector2=(0.5, 1.0, 2.0),
                            vector3=(4.0, 5.0, 6.0), scale=1.2,
                            output="value")
            self.assertTrue(math.isfinite(val), op)
        cross = eval_node("vector_math", params={"operation": "cross_product"},
                          vector1=(1, 0, 0), vector2=(0, 1, 0),
                          output="vector")
        self.assertEqual(cross, (0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            eval_node("vector_math", params={"operation": "bogus"})

    def test_input_nodes(self):
        ctx = {"attributes": {"wear": 0.75}, "uv_maps": {"UV2": (0.1, 0.2)},
               "vertex_colors": {"Col": "#ff0000"},
               "light_path": {"is_shadow_ray": 1.0, "ray_depth": 3},
               "hair": {"intercept": 0.4}, "particle": {"age": 12},
               "camera_distance": 5.0, "ao": 0.6,
               "barycentric": (0.01, 0.5, 0.49)}
        self.assertAlmostEqual(eval_node(
            "attribute", params={"name": "wear"}, output="fac", ctx=ctx), 0.75)
        self.assertEqual(eval_node("uv_map", params={"uv_map": "UV2"},
                                   ctx=ctx), (0.1, 0.2, 0.0))
        self.assertAlmostEqual(eval_node(
            "vertex_color", params={"layer": "Col"}, output="color",
            ctx=ctx)[0], 1.0)
        self.assertEqual(eval_node("light_path", output="is_shadow_ray",
                                   ctx=ctx), 1.0)
        self.assertEqual(eval_node("hair_info", output="intercept", ctx=ctx),
                         0.4)
        self.assertEqual(eval_node("particle_info", output="age", ctx=ctx),
                         12.0)
        self.assertEqual(eval_node("camera_data", output="view_distance",
                                   ctx=ctx), 5.0)
        self.assertAlmostEqual(eval_node("ambient_occlusion", output="ao",
                                         ctx=ctx), 0.6)
        self.assertEqual(eval_node("wireframe", size=0.05, ctx=ctx), 1.0)
        self.assertEqual(len(eval_node("bevel", radius=0.05, ctx=ctx)), 3)
        self.assertEqual(len(eval_node("tangent_input", ctx=ctx)), 3)
        self.assertEqual(eval_node("point_info", output="position",
                                   ctx=ctx), CTX["point"])
        self.assertEqual(eval_node("volume_info", output="density",
                                   ctx={"volume": {"density": 0.3}}), 0.3)

    def test_shader_lobe_nodes(self):
        cases = {
            "refraction": {"transmission": 1.0},
            "translucent": {"subsurface": 1.0},
            "sss": {"subsurface": 1.0},
            "toon": {"roughness": 0.4},
            "velvet": {"sheen": 1.0},
            "anisotropic_bsdf": {"metallic": 1.0},
            "hair": {"anisotropy": 0.9},
            "principled_hair": {"anisotropy": 0.9},
        }
        for node_type, expect in cases.items():
            params = eval_node(node_type, size=0.6) \
                if node_type == "toon" else eval_node(node_type)
            self.assertIsInstance(params, m.PrincipledParams, node_type)
            for field, value in expect.items():
                self.assertAlmostEqual(getattr(params, field), value,
                                       msg=f"{node_type}.{field}")

    def test_vector_and_output_nodes(self):
        disp = eval_node("displacement", height=0.8, midlevel=0.5, scale=2.0)
        self.assertAlmostEqual(disp[2], 0.6)
        rot = eval_node("vector_rotate", vector=(1, 0, 0), axis=(0, 0, 1),
                        angle=math.pi / 2)
        self.assertAlmostEqual(rot[1], 1.0, places=6)
        self.assertEqual(len(eval_node("vector_displacement")), 3)
        self.assertEqual(len(eval_node("vector_transform", vector=(1, 2, 3))),
                         3)
        g = m.MaterialNodeGraph("out")
        surf = g.add_node("principled", base_color="#336699")
        out = g.add_node("material_output")
        g.connect(surf, out, "surface")
        g.set_output(out)
        self.assertEqual(g.compile(CTX).base_color, "#336699")
        self.assertEqual(eval_node("aov_output", value=0.5, output="value"),
                         0.5)

    def test_easy_graph_presets(self):
        for name in ("brick_wall", "checker_floor", "wood_grain", "marble",
                     "rust_metal", "fabric_weave", "toon", "sky_world",
                     "fresnel_glass", "carbon"):
            params = m.easy_graph(name).compile(CTX)
            self.assertIsInstance(params, m.PrincipledParams, name)
        with self.assertRaises(ValueError):
            m.easy_graph("bogus")

    def test_graph_json_roundtrip_extra_nodes(self):
        g = m.easy_graph("rust_metal")
        clone = m.MaterialNodeGraph.from_dict(
            json.loads(json.dumps(g.to_dict())))
        self.assertEqual(clone.compile(CTX).as_dict(),
                         g.compile(CTX).as_dict())


class TestTextureOps(unittest.TestCase):
    def setUp(self):
        self.tex = t.noise(size=32, seed=3)
        self.rgba = t.solid("#80402080", size=8, channels=4)

    def test_colour_ops(self):
        self.assertNotEqual(t.invert(self.tex).data, self.tex.data)
        self.assertEqual(t.invert(t.invert(self.tex)).data, self.tex.data)
        for op in (lambda x: t.levels(x, 0.1, 0.9, 1.2),
                   lambda x: t.brightness_contrast(x, 0.05, 0.2),
                   lambda x: t.gamma_adjust(x, 1.4),
                   lambda x: t.hue_shift(x, 0.1, 1.2, 0.9),
                   lambda x: t.posterize(x, 4)):
            self.assertEqual(op(self.tex).size, self.tex.size)
        mask = t.threshold(self.tex, 0.5)
        self.assertEqual(set(mask.data) <= {0, 255}, True)
        with self.assertRaises(t.TextureError):
            t.levels(self.tex, 0.9, 0.1)

    def test_filter_ops(self):
        self.assertLess(t.texture_stats(t.blur(self.tex, 2))
                        ["per_channel"][0]["std"],
                        t.texture_stats(self.tex)["per_channel"][0]["std"])
        for op in (t.sharpen, t.emboss, t.edge_detect):
            self.assertEqual(op(self.tex).size, self.tex.size)
        self.assertGreater(max(t.edge_detect(self.tex).data), 0)

    def test_normal_ops(self):
        normal = t.height_to_normal(self.tex, 2.0)
        flat = t.normal_strength(normal, 0.0)
        self.assertTrue(all(abs(c - 128) <= 1 for c in flat.data[0::3]))
        flipped = t.normal_invert_green(normal)
        self.assertEqual(t.normal_invert_green(flipped).data, normal.data)
        blended = t.normal_blend(normal, normal)
        self.assertEqual(blended.role, "normal")
        for mode in ("udn", "linear"):
            self.assertEqual(t.normal_blend(normal, normal, mode).size,
                             normal.size)
        with self.assertRaises(t.TextureError):
            t.normal_blend(normal, t.solid(size=4))

    def test_channel_packing(self):
        ao = t.solid("#808080", size=8, channels=1, role="ao")
        rough = t.solid("#404040", size=8, channels=1, role="roughness")
        metal = t.solid("#ffffff", size=8, channels=1, role="metallic")
        orm = t.pack_orm(ao, rough, metal)
        self.assertEqual(orm.pixel(0, 0), (128, 64, 255))
        parts = t.unpack_orm(orm)
        self.assertEqual(parts["roughness"].pixel(0, 0), (64,))
        split = t.split_channels(self.tex)
        self.assertEqual(set(split), {"r", "g", "b"})
        self.assertEqual(t.gloss_to_roughness(rough).pixel(0, 0), (191,))

    def test_alpha_and_geometry_ops(self):
        pre = t.alpha_premultiply(self.rgba)
        self.assertLess(pre.pixel(0, 0)[0], self.rgba.pixel(0, 0)[0])
        self.assertEqual(t.alpha_unpremultiply(pre).pixel(0, 0)[3], 128)
        self.assertEqual(t.crop(self.tex, 4, 4, 8, 8).size, (8, 8))
        self.assertEqual(t.pad(self.tex, 2, 1, 2, 1).size, (36, 34))
        self.assertEqual(t.roll(t.roll(self.tex, 5, 3), -5, -3).data,
                         self.tex.data)
        self.assertEqual(t.rotate90(self.tex, 4).data, self.tex.data)
        self.assertEqual(t.rotate90(t.crop(self.tex, 0, 0, 8, 16)).size,
                         (16, 8))

    def test_stats_and_sampling(self):
        stats = t.texture_stats(self.tex)
        self.assertEqual(len(stats["per_channel"]), 3)
        self.assertEqual(sum(t.histogram(self.tex, 8)), 32 * 32)
        self.assertTrue(t.dominant_colors(self.tex, 3)[0].startswith("#"))
        self.assertEqual(len(t.sample_lod(self.tex, 0.5, 0.5, 1.5)), 3)
        weights = t.triplanar_weights((0, 0, 1))
        self.assertAlmostEqual(weights[2], 1.0)
        self.assertEqual(len(t.sample_triplanar(
            self.tex, (0.2, 0.3, 0.4), (0, 0, 1))), 3)
        uv = t.octahedral_encode((0.0, 0.0, 1.0))
        self.assertAlmostEqual(t.octahedral_decode(uv)[2], 1.0, places=6)

    def test_tileable_atlas_udim_sdf(self):
        fixed = t.make_tileable(self.tex, 0.25)
        self.assertLessEqual(t.seam_error(fixed), t.seam_error(self.tex))
        atlas, rects = t.pack_atlas([t.checker(size=16), t.dots(size=16)])
        self.assertEqual(atlas.size, (32, 16))
        self.assertEqual(len(rects), 2)
        self.assertEqual(t.udim_tile(0.2, 0.2), 1001)
        self.assertEqual(t.udim_tile(1.2, 2.2), 1022)
        self.assertEqual(t.udim_uv(1022), (1, 2))
        sdf = t.distance_field(t.dots(size=32), 0.5)
        self.assertEqual(sdf.size, (32, 32))


class TestProceduralsAndPBRSet(unittest.TestCase):
    def test_new_procedurals(self):
        names = t.list_procedurals()
        self.assertGreaterEqual(len(names), 26)
        for name in names:
            tex = t.procedural(name, size=32)
            self.assertEqual(tex.size, (32, 32), name)
            self.assertTrue(any(tex.data), name)
        # deterministic
        self.assertEqual(t.wood(size=32, seed=2).data,
                         t.wood(size=32, seed=2).data)
        self.assertNotEqual(t.wood(size=32, seed=2).data,
                            t.wood(size=32, seed=3).data)

    def test_derive_and_validate_pbr_set(self):
        pbr = t.derive_pbr_set(t.wood(size=32))
        self.assertEqual(set(pbr), {"albedo", "height", "normal",
                                    "roughness", "ao", "metallic"})
        self.assertEqual(t.validate_texture_set(pbr), [])
        bad = dict(pbr)
        bad["roughness"] = bad["roughness"].with_params(color_space="srgb")
        self.assertTrue(t.validate_texture_set(bad))
        from_height = t.derive_pbr_set(height=t.noise(size=16))
        self.assertEqual(from_height["albedo"].size, (16, 16))
        with self.assertRaises(t.TextureError):
            t.derive_pbr_set()

    def test_filename_classification(self):
        self.assertEqual(t.classify_texture_filename("rock_BaseColor.png"),
                         "albedo")
        self.assertEqual(t.classify_texture_filename("rock_Normal.png"),
                         "normal")
        self.assertEqual(t.classify_texture_filename("rock_AO.png"), "ao")
        self.assertIsNone(t.classify_texture_filename("rock.png"))
        grouped = t.texture_set_from_filenames(
            ["a_Albedo.png", "a_Roughness.png", "readme.txt"])
        self.assertEqual(grouped["albedo"], "a_Albedo.png")
        self.assertEqual(grouped["unknown"], ["readme.txt"])

    def test_cubemap_faces(self):
        faces = t.equirect_to_cubemap_faces(t.gradient(size=(64, 32)), 16)
        self.assertEqual(set(faces), {"px", "nx", "py", "ny", "pz", "nz"})
        self.assertTrue(all(f.size == (16, 16) for f in faces.values()))


if __name__ == "__main__":
    unittest.main()
