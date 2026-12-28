"""Wave25 MATERIALS tests: layer weight / shader-to-rgb / node-group
reuse / image PBR maps / musgrave+magic / texture file load (PNG, PPM,
HDR, EXR) / UV mips+LOD / white balance / look contrast / fog+god-rays.
Run: python -m pytest tests/test_wave25_materials.py  (or plain python)
"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import materials as m
import textures as t

N = (0.0, 0.0, 1.0)
FACE = (0.0, 0.0, 1.0)
GRAZE = (0.99, 0.0, 0.14)
CTX = {"normal": N, "view": FACE, "uv": (0.5, 0.5)}


def exr_bytes(w=4, h=2):
    chans = b""
    for name in (b"B", b"G", b"R"):
        chans += name + b"\0" + struct.pack("<iB3xii", 1, 0, 1, 1)
    chans += b"\0"
    header = b"\x76\x2f\x31\x01" + struct.pack("<I", 2)
    for name, typ, val in (
            (b"channels", b"chlist", chans),
            (b"compression", b"compression", b"\0"),
            (b"dataWindow", b"box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1)),
            (b"displayWindow", b"box2i",
             struct.pack("<iiii", 0, 0, w - 1, h - 1)),
            (b"lineOrder", b"lineOrder", b"\0"),
            (b"pixelAspectRatio", b"float", struct.pack("<f", 1.0)),
            (b"screenWindowCenter", b"v2f", struct.pack("<ff", 0, 0)),
            (b"screenWindowWidth", b"float", struct.pack("<f", 1.0))):
        header += name + b"\0" + typ + b"\0" + struct.pack("<I", len(val)) + val
    header += b"\0"
    chunks, offsets, pos = [], [], len(header) + 8 * h
    for y in range(h):
        blob = b""
        for c in range(3):
            blob += b"".join(struct.pack(
                "<e", (x / max(1, w - 1)) if c == 2 else 0.25)
                for x in range(w))
        chunk = struct.pack("<iI", y, len(blob)) + blob
        offsets.append(pos)
        pos += len(chunk)
        chunks.append(chunk)
    return header + b"".join(struct.pack("<Q", o) for o in offsets) \
        + b"".join(chunks)


class TestLayerWeightShaderToRgb(unittest.TestCase):
    def test_layer_weight_face_graze_blend(self):
        self.assertEqual(m.layer_weight(N, FACE), 0.0)
        self.assertAlmostEqual(m.layer_weight(N, (1, 0, 0)), 1.0)
        mid = (0.7071, 0, 0.7071)
        # higher blend tightens the facing curve toward grazing
        self.assertGreater(m.layer_weight(N, mid, blend=0.0),
                           m.layer_weight(N, mid, blend=1.0))
        with self.assertRaises(ValueError):
            m.layer_weight(N, FACE, blend=2.0)

    def test_layer_weight_node_matches_function(self):
        g = m.material_graph_preset("layer_weight_sheen")
        face = g.evaluate_surface(CTX)
        graze = g.evaluate_surface({**CTX, "view": GRAZE})
        self.assertNotEqual(face.base_color, graze.base_color)
        self.assertGreater(graze.sheen, face.sheen)

    def test_shader_to_rgb_forms(self):
        for shader in (m.advanced_material("car_paint"),
                       m.principled_graph(base_color="#2e9e6b"),
                       m.material("gold"), {"base_color": "#336699"}):
            rgb = m.shader_to_rgb(shader, N, FACE, (0.4, 0.4, 0.8))
            self.assertEqual(len(rgb), 3)
            self.assertTrue(all(0.0 <= c <= 1.0 for c in rgb))
        with self.assertRaises(ValueError):
            m.shader_to_rgb(42)

    def test_shader_to_rgb_node_in_graph(self):
        g = m.MaterialNodeGraph("s2")
        src = g.add_node("principled", base_color="#2e9e6b", roughness=0.3)
        s2 = g.add_node("shader_to_rgb")
        out = g.add_node("principled", roughness=0.9)
        g.connect(src, s2, "shader")
        g.connect(s2, out, "base_color", output="color")
        g.set_output(out)
        params = g.evaluate_surface(CTX)
        self.assertTrue(params.base_color.startswith("#"))


class TestNodeGroupReuse(unittest.TestCase):
    def test_one_group_two_instances(self):
        g = m.node_group_reuse_graph(color_a="#b03a2e", color_b="#2e6fb0")
        self.assertEqual(len(g.groups), 1)
        face = g.evaluate_surface(CTX)
        graze = g.evaluate_surface({**CTX, "view": GRAZE})
        self.assertEqual(face.base_color, "#b03a2e")
        # grazing mixes toward the blue instance
        self.assertGreater(m.hex_to_rgb(graze.base_color)[2],
                           m.hex_to_rgb(face.base_color)[2])
        # serialisation round-trip keeps the group
        g2 = m.MaterialNodeGraph.from_dict(g.to_dict())
        self.assertEqual(g2.evaluate_surface(CTX).base_color, "#b03a2e")

    def test_make_node_group_validation(self):
        inner = m.principled_graph()
        node_id = inner.output
        group = m.make_node_group("g", inner,
                                  {"base_color": (node_id, "base_color")})
        self.assertEqual(group.name, "g")
        with self.assertRaises(ValueError):
            m.make_node_group("bad", inner, {"x": ("missing", "base_color")})
        with self.assertRaises(ValueError):
            m.make_node_group("bad", inner, {"x": (node_id, "nope")})


class TestImagePbrMaps(unittest.TestCase):
    def test_metallic_and_emission_maps_drive_params(self):
        g = m.image_pbr_graph(
            albedo=t.checker(size=64, squares=4),
            metallic=t.gradient(size=64, color1="#000000",
                                color2="#ffffff"),
            emission=t.solid("#ff7722", size=8), emission_strength=2.0)
        lo = g.evaluate_surface({**CTX, "uv": (0.05, 0.5)})
        hi = g.evaluate_surface({**CTX, "uv": (0.95, 0.5)})
        self.assertLess(lo.metallic, 0.2)
        self.assertGreater(hi.metallic, 0.8)
        self.assertEqual(hi.emission_strength, 2.0)
        self.assertGreater(m.hex_to_rgb(hi.emission)[0], 0.9)


class TestColorFogGrain(unittest.TestCase):
    def test_hex_and_blend_endpoints(self):
        self.assertEqual(m.hex_to_rgb("#ff8000"), (1.0, 128 / 255, 0.0))
        self.assertEqual(m.rgb_to_hex(m.hex_to_rgb("#3a6ea5")), "#3a6ea5")
        self.assertEqual(m.mix_colors("#000000", "#ffffff", 0), "#000000")
        self.assertEqual(m.mix_colors("#000000", "#ffffff", 1), "#ffffff")

    def test_replace_no_mutate_alias_unknown(self):
        spec = m.material("gold")
        changed = spec.replace(roughness=0.1)
        self.assertNotEqual(spec.roughness, changed.roughness)
        self.assertTrue(m.material("rose gold"))
        with self.assertRaises(ValueError):
            m.material("unobtainium-xyz")

    def test_looks_and_recipes(self):
        self.assertEqual(m.look("neutral").apply_to_color("#808080"),
                         "#808080")
        warm = m.hex_to_rgb(m.look("warm").apply_to_color("#808080"))
        cool = m.hex_to_rgb(m.look("cool").apply_to_color("#808080"))
        self.assertGreater(warm[0], cool[0])
        self.assertGreater(cool[2], warm[2])
        noir = m.hex_to_rgb(m.look("noir").apply_to_color("#c04020"))
        self.assertLess(max(noir) - min(noir), 0.07)
        with self.assertRaises(ValueError):
            m.look("warm", bogus_field=1)
        for name in m.list_recipes():
            self.assertTrue(m.recipe(name))

    def test_fog_maths_and_god_rays(self):
        self.assertEqual(m.apply_fog("#ff0000", "#0000ff", 0, 10),
                         (1.0, 0.0, 0.0))
        far = m.apply_fog("#ff0000", "#0000ff", 1.0, 50)
        self.assertAlmostEqual(far[2], 1.0, places=6)
        toward = m.god_rays_factor((0, 0, 1), (0, 0, 1))
        away = m.god_rays_factor((0, 0, -1), (0, 0, 1))
        self.assertGreater(toward, away * 5)
        self.assertEqual(m.god_rays_factor((0, 0, 1), (0, 0, 1),
                                           density=0), 0.0)

    def test_grain_reflection(self):
        smooth = m.grain_reflection(N, FACE, FACE, grain=0.0)
        grained = m.grain_reflection(N, FACE, FACE, grain=1.0)
        self.assertGreater(smooth, 0)
        self.assertNotAlmostEqual(smooth, grained)
        self.assertEqual(m.grain_reflection(N, FACE, (0, 0, -1)), 0.0)


class TestTexturesWave25(unittest.TestCase):
    def test_musgrave_magic_deterministic(self):
        a, b = t.musgrave(size=64), t.musgrave(size=64)
        self.assertEqual(a.data, b.data)
        self.assertGreater(len(set(a.data)), 20)
        for kind in ("fbm", "multifractal", "ridged_multifractal",
                     "hybrid_multifractal", "hetero_terrain"):
            self.assertTrue(t.musgrave(size=32, musgrave_type=kind).data)
        mg = t.magic(size=64, depth=3)
        self.assertEqual(mg.data, t.magic(size=64, depth=3).data)
        self.assertGreater(len(set(mg.data)), 20)
        self.assertEqual(t.procedural("musgrave", size=32).name, "musgrave")
        self.assertEqual(t.procedural("magic", size=32).name, "magic")

    def test_mips_lod_trilinear(self):
        tex = t.checker(size=128, squares=16)
        levels = tex.mip_levels()
        self.assertEqual([lvl.size for lvl in levels],
                         [(128, 128), (64, 64), (32, 32), (16, 16),
                          (8, 8), (4, 4), (2, 2), (1, 1)])
        self.assertIs(tex.mip_levels(), levels)  # cached pyramid
        coarse = tex.sample_mip(0.5, 0.5, lod=7)
        self.assertAlmostEqual(coarse[0], tex.average_color()[0], places=2)
        self.assertEqual(t.lod_from_uv_derivatives(tex, 0, 0, 0, 0), 0.0)
        self.assertAlmostEqual(
            t.lod_from_uv_derivatives(tex, 0.25, 0, 0, 0), 5.0)
        foot = tex.sample_footprint(0.5, 0.5, dudx=0.25)
        self.assertAlmostEqual(foot[0], coarse[0], delta=0.1)

    def test_white_balance_and_look_contrast(self):
        grey = t.solid("#808080", size=8)
        ident = t.white_balance(grey, 6500).average_color()
        self.assertAlmostEqual(ident[0], ident[2], delta=0.02)
        cooled = t.white_balance(grey, 3200).average_color()
        warmed = t.white_balance(grey, 9000).average_color()
        self.assertGreater(cooled[2], cooled[0])
        self.assertGreater(warmed[0], warmed[2])
        grad = t.gradient(size=64)
        hi = t.look_contrast(grad, "very_high")
        self.assertLess(hi.pixel(2, 32)[0], grad.pixel(2, 32)[0])
        self.assertGreater(hi.pixel(61, 32)[0], grad.pixel(61, 32)[0])
        self.assertEqual(t.look_contrast(grad, "none").data, grad.data)
        with self.assertRaises(t.TextureError):
            t.look_contrast(grad, "bogus")

    def test_edit_ops_and_spaces(self):
        tex = t.checker(size=32, squares=4)
        self.assertEqual(tex.grayscale().channels, 1)
        self.assertEqual(tex.convert_channels(4).channels, 4)
        self.assertEqual(tex.flip_x().flip_x().data, tex.data)
        self.assertEqual(tex.resize((16, 16)).size, (16, 16))
        spec = tex.to_dict()
        self.assertEqual(spec["width"], 32)
        self.assertIn("sampler", spec)
        self.assertEqual(t.color_space_for_role("albedo"), "srgb")
        self.assertEqual(t.color_space_for_role("metallic"), "non-color")
        self.assertEqual(t.color_space_for_role("emissive"), "srgb")
        lin = tex.sample_linear(0.1, 0.1)
        raw = tex.sample(0.1, 0.1)
        self.assertLessEqual(lin[0], raw[0] + 1e-9)
        try:
            import numpy  # noqa: F401
            self.assertEqual(t.Texture.from_numpy(tex.to_numpy()).data,
                             tex.data)
        except ImportError:
            pass

    def test_file_load_png_ppm_hdr_exr(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            t.checker(size=32, squares=4).save(str(td / "a.png"))
            self.assertEqual(t.load_texture(str(td / "a.png")).format, "png")
            t.brick(size=(32, 16)).save(str(td / "b.ppm"))
            self.assertEqual(t.load_texture(str(td / "b.ppm")).size, (32, 16))
            env = t.procedural_environment("studio", size=(32, 16))
            env.save_hdr(str(td / "c.hdr"))
            hdr = t.load_texture(str(td / "c.hdr"))
            self.assertEqual((hdr.size, hdr.format), ((32, 16), "hdr"))
            (td / "d.exr").write_bytes(exr_bytes(8, 4))
            exr = t.load_texture(str(td / "d.exr"))
            self.assertEqual((exr.size, exr.format), ((8, 4), "exr"))
            # red gradient: right brighter than left
            self.assertGreater(exr.pixel(7, 0)[0], exr.pixel(0, 0)[0])
            with self.assertRaises(t.TextureError):
                t.load_texture(str(td / "missing.png"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
