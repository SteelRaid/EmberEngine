"""Wave21 breadth3 tests: materials/textures/color, 12 frozen rows.

Parents at 5/6 first (incl. wave20 flips): Principled material core,
Material presets library, Color handling, Texture sampling, UV transform,
Procedural noise, Procedural brick/patterns, HDRI / environment texture;
then Color spaces + Procedural material recipes (4/6 -> 6/6).
Run: python3 -m unittest tests.test_wave21_breadth3  (from ashen_easy/)
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import materials as mat          # noqa: E402
from ashen_easy import textures as tex           # noqa: E402
from ashen_easy.lights import WORLD_PRESETS, world_preset  # noqa: E402


class TestWave21Breadth3(unittest.TestCase):
    def test_wave21_material_kwargs_valid(self):
        # Principled material core: material kwargs valid
        for name in mat.list_materials():
            kw = mat.material(name).kwargs()
            self.assertEqual(set(kw), {"color", "roughness", "metallic",
                                       "grain", "reflection"})
            self.assertRegex(kw["color"], r"^#[0-9a-f]{6}$")
            for k in ("roughness", "metallic", "grain", "reflection"):
                self.assertTrue(0.0 <= kw[k] <= 1.0, (name, k, kw[k]))
        gold = mat.material("gold").kwargs()
        self.assertEqual(gold["color"], "#e4aa59")
        self.assertAlmostEqual(gold["metallic"], 0.90)

    def test_wave21_unknown_suggests_match(self):
        # Material presets library: unknown suggests match
        with self.assertRaises(ValueError) as cm:
            mat.material("goldd")
        msg = str(cm.exception)
        self.assertIn("Closest: gold", msg)
        self.assertIn("Available:", msg)
        with self.assertRaises(ValueError) as cm2:
            mat.material("chromee")
        self.assertIn("chrome", str(cm2.exception))

    def test_wave21_hex_to_rgb(self):
        # Color handling: hex to rgb
        self.assertEqual(mat.hex_to_rgb("#ff8000"), (1.0, 128 / 255, 0.0))
        self.assertEqual(mat.hex_to_rgb("#000000"), (0.0, 0.0, 0.0))
        self.assertEqual(mat.hex_to_rgb("#ffffff"), (1.0, 1.0, 1.0))
        self.assertEqual(mat.hex_to_rgb("#f80"), (1.0, 136 / 255, 0.0))
        for hx in ("#123456", "#abcdef", "#e4aa59"):
            self.assertEqual(mat.rgb_to_hex(mat.hex_to_rgb(hx)), hx)

    def test_wave21_sample_linear_srgb_decode(self):
        # Texture sampling: sample_linear srgb decode
        grey = tex.solid("#808080", size=4)
        self.assertEqual(grey.color_space, "srgb")
        raw = grey.sample(0.5, 0.5)
        lin = grey.sample_linear(0.5, 0.5)
        self.assertAlmostEqual(raw[0], 128 / 255, places=6)
        self.assertAlmostEqual(lin[0], 0.2158605, places=6)  # known sRGB
        self.assertLess(lin[0], raw[0])
        # alpha is never decoded
        rgba = tex.Texture(1, 1, bytes((128, 128, 128, 128)), channels=4,
                           color_space="srgb")
        self.assertAlmostEqual(rgba.sample_linear(0.5, 0.5)[3], 128 / 255)

    def test_wave21_mip_levels(self):
        # UV transform: mip levels
        levels = tex.checker(size=64, squares=8).mip_levels()
        self.assertEqual([l.size for l in levels],
                         [(64, 64), (32, 32), (16, 16), (8, 8),
                          (4, 4), (2, 2), (1, 1)])
        # box filter: 1x1 level is the checker mean, not a corner texel
        mean = levels[0].average_color()[0]
        self.assertAlmostEqual(levels[-1].pixel(0, 0)[0] / 255, mean,
                               delta=2 / 255)
        self.assertEqual(len(tex.solid("#123456", size=1).mip_levels()), 1)
        rect = tex.gradient(size=(64, 16)).mip_levels()
        self.assertEqual(rect[-1].size, (1, 1))

    def test_wave21_musgrave_fractal(self):
        # Procedural noise: musgrave fractal (new API, all 5 types)
        seen = {}
        for kind in tex.MUSGRAVE_TYPES:
            t = tex.musgrave(size=64, musgrave_type=kind, seed=3)
            self.assertEqual(t.size, (64, 64))
            self.assertGreater(len(set(t.data[::3])), 100, kind)
            seen[kind] = t.data
        self.assertEqual(len(set(seen.values())), 5)  # types truly differ
        a = tex.musgrave(size=48, seed=2, detail=3.5)
        self.assertEqual(a.data, tex.musgrave(size=48, seed=2,
                                              detail=3.5).data)
        self.assertNotEqual(a.data, tex.musgrave(size=48, seed=9,
                                                 detail=3.5).data)
        self.assertNotEqual(tex.musgrave(size=48, detail=0).data,
                            tex.musgrave(size=48, detail=4).data)
        self.assertEqual(tex.procedural("musgrave", size=32).size, (32, 32))
        with self.assertRaises(tex.TextureError):
            tex.musgrave(musgrave_type="bogus")

    def test_wave21_magic_pattern(self):
        # Procedural brick/patterns: magic pattern (new API)
        t = tex.magic(size=64, scale=5, depth=2, distortion=1.0)
        self.assertEqual(t.size, (64, 64))
        for ch in range(3):
            self.assertGreater(len(set(t.data[ch::3])), 50)
        self.assertEqual(t.data, tex.magic(size=64).data)  # deterministic
        self.assertNotEqual(tex.magic(size=48, depth=0).data,
                            tex.magic(size=48, depth=3).data)
        self.assertNotEqual(tex.magic(size=48, distortion=0).data,
                            tex.magic(size=48, distortion=2).data)
        self.assertEqual(tex.procedural("magic", size=32).size, (32, 32))
        with self.assertRaises(tex.TextureError):
            tex.magic(depth=99)

    def test_wave21_hdri_spec_preset(self):
        # HDRI / environment texture: hdri spec preset
        for name in WORLD_PRESETS:
            w = world_preset(name)
            self.assertEqual(w.name, name)
            self.assertTrue(all(0.0 <= c for c in w.zenith))
        w = world_preset("sunset", path="studio.hdr", strength=2.0,
                         rotation_deg=370)
        self.assertEqual((w.path, w.strength, w.rotation_deg),
                         ("studio.hdr", 2.0, 10.0))  # rotation wraps
        self.assertEqual(w.to_dict()["path"], "studio.hdr")
        self.assertNotEqual(world_preset("noon").sky_rgb(60),
                            world_preset("night").sky_rgb(60))
        with self.assertRaises(ValueError):
            world_preset("bogus_preset")
        with self.assertRaises(ValueError):
            world_preset("noon", path="sky.txt")

    def test_wave21_albedo_srgb(self):
        # Color spaces: albedo srgb
        for role in ("albedo", "base_color", "diffuse", "emissive"):
            self.assertEqual(tex.color_space_for_role(role), "srgb", role)
        self.assertEqual(tex.checker(size=8).color_space, "srgb")
        self.assertEqual(tex.solid("#808080", size=2,
                                   role="albedo").color_space, "srgb")

    def test_wave21_data_linear(self):
        # Color spaces: data linear (data maps are NOT sRGB-decoded)
        for role in ("roughness", "metallic", "normal", "ao", "height"):
            self.assertEqual(tex.color_space_for_role(role), "non-color",
                             role)
        self.assertEqual(tex.color_space_for_role("linear"), "linear")
        data = tex.solid("#808080", size=4, role="roughness")
        self.assertEqual(data.sample_linear(0.5, 0.5),
                         data.sample(0.5, 0.5))  # identity: no decode
        lin = tex.solid("#808080", size=4, role="linear")
        self.assertEqual(lin.color_space, "linear")
        self.assertEqual(lin.sample_linear(0.5, 0.5), lin.sample(0.5, 0.5))

    def test_wave21_recipe_builds(self):
        # Procedural material recipes: recipe builds
        names = mat.list_recipes()
        self.assertGreaterEqual(len(names), 7)
        for name in names:
            r = mat.recipe(name)
            self.assertEqual(set(r), {"name", "material", "rig",
                                      "atmosphere", "look"})
            self.assertEqual(r["name"], name)
            self.assertRegex(r["material"].color, r"^#[0-9a-f]{6}$")
            self.assertGreater(r["rig"].sun_power, 0)
            self.assertTrue(0.0 <= r["atmosphere"].fog <= 1.0)

    def test_wave21_map_pop_recipe(self):
        # Procedural material recipes: map pop recipe
        r = mat.recipe("map_pop")
        self.assertEqual(r["material"].name, "map_highlight")
        self.assertEqual(r["rig"].name, "map")
        self.assertEqual(r["look"].name, "map_pop")
        # look is already applied: colour differs from the raw preset
        self.assertNotEqual(r["material"].color,
                            mat.material("map_highlight").color)
        self.assertEqual(r["atmosphere"].name, "clear")
        self.assertTrue(math.isfinite(r["atmosphere"].fog))


if __name__ == "__main__":
    unittest.main()
