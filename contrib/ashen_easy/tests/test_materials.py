"""Tests for contrib/ashen_easy/materials.py.

Run with either:
    python -m unittest contrib.ashen_easy.tests.test_materials   (from repo root,
        if package __init__ files exist)
    python contrib/ashen_easy/tests/test_materials.py            (standalone)
    python -m pytest contrib/ashen_easy/tests/test_materials.py

The module under test is loaded by file path, so no package layout is
assumed.  Integration tests load the real Ashen ``scene.py`` (Material /
Sun / Scene) directly from ``Ashen Core/src`` -- that file needs only
NumPy, no GPU/OpenGL -- and construct every preset and rig with the real
classes.  They skip cleanly if NumPy or the Core sources are absent.
"""

import importlib.util
import json
import math
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve()
MODULE_PATH = HERE.parent.parent / "materials.py"
REPO_ROOT = HERE.parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m = _load("ashen_easy_materials", MODULE_PATH)


def _load_ashen_scene():
    path = REPO_ROOT / "Ashen Core" / "src" / "ashen_core" / "scene.py"
    if not path.exists():
        return None
    try:
        return _load("ashen_core_scene_under_test", path)
    except ImportError:  # e.g. NumPy unavailable
        return None


class TestMaterials(unittest.TestCase):
    def test_required_categories_present(self):
        for category in ("metal", "glass", "glow", "flag", "map"):
            self.assertGreaterEqual(len(m.list_materials(category)), 4, category)
        with self.assertRaises(ValueError):
            m.list_materials("sparkly")

    def test_every_preset_is_valid_ashen_material_data(self):
        for name in m.list_materials():
            spec = m.material(name)
            self.assertRegex(spec.color, r"^#[0-9a-f]{6}$", name)
            for field in ("roughness", "metallic", "grain", "reflection"):
                value = getattr(spec, field)
                self.assertTrue(0.0 <= value <= 1.0, (name, field, value))
            self.assertEqual(set(spec.kwargs()),
                             {"color", "roughness", "metallic", "grain",
                              "reflection"})

    def test_category_character(self):
        for name in m.list_materials("metal"):
            self.assertGreaterEqual(m.material(name).metallic, 0.45, name)
        for name in m.list_materials("glass"):
            self.assertLessEqual(m.material(name).roughness, 0.5, name)
        for name in m.list_materials("glow"):
            spec = m.material(name)
            self.assertEqual(spec.grain, 0.0, name)
            self.assertGreater(spec.metallic, 0.0, name)  # rim term fakes glow
        for name in m.list_materials("flag"):
            spec = m.material(name)
            self.assertGreaterEqual(spec.roughness, 0.8, name)  # matte cloth
            self.assertEqual(spec.metallic, 0.0, name)
        for name in m.list_materials("map"):
            self.assertLessEqual(m.material(name).grain, 0.2, name)  # readable

    def test_honest_limits_in_notes(self):
        self.assertIn("opaque", m.material("clear_glass").note)
        self.assertIn("reflection_z", m.material("clear_glass").note)
        self.assertIn("fake", m.material("glow_cyan").note)

    def test_aliases_and_normalisation(self):
        self.assertEqual(m.material("Rose Gold").name, "rose_gold")
        self.assertEqual(m.material("neon-cyan").name, "glow_cyan")
        self.assertEqual(m.material("ALUMINUM").name, "aluminium")
        self.assertEqual(m.preset("glass").name, "clear_glass")
        self.assertEqual(m.rig("golden hour").name, "sunset")

    def test_unknown_name_suggests_close_match(self):
        with self.assertRaises(ValueError) as ctx:
            m.material("gld")
        self.assertIn("gold", str(ctx.exception))
        with self.assertRaises(ValueError):
            m.light_rig("disco")
        with self.assertRaises(ValueError):
            m.material("")

    def test_recolour_and_overrides(self):
        spec = m.material("plastic", "#ff006e", roughness=0.1)
        self.assertEqual((spec.color, spec.roughness), ("#ff006e", 0.1))
        self.assertEqual(m.material("plastic").color, "#3a86ff")  # untouched
        with self.assertRaises(ValueError):
            m.material("gold", roughness=1.5)
        with self.assertRaises(ValueError):
            m.material("gold", shininess=0.5)
        with self.assertRaises(ValueError):
            m.material("gold", color="not-a-colour")

    def test_replace_and_blend_do_not_mutate(self):
        gold = m.material("gold")
        changed = gold.replace(roughness=0.9)
        self.assertEqual((gold.roughness, changed.roughness), (0.26, 0.9))
        self.assertEqual(gold.blend(m.material("silver"), 0.0).color, gold.color)
        self.assertEqual(gold.blend(m.material("silver"), 1.0).color,
                         m.material("silver").color)
        with self.assertRaises(ValueError):
            gold.blend(m.material("silver"), 2.0)


class TestColors(unittest.TestCase):
    def test_parse_color_forms(self):
        self.assertEqual(m.parse_color("#ABC"), "#aabbcc")
        self.assertEqual(m.parse_color("FF9933"), "#ff9933")
        self.assertEqual(m.parse_color("saffron"), "#ff9933")
        self.assertEqual(m.parse_color((255, 128, 0)), "#ff8000")
        self.assertEqual(m.parse_color((1.0, 0.5, 0.0)), "#ff8000")
        for bad in ("#12345", "#gggggg", (1, 2), (300, 0, 0), (2.0, 0, 0), 42):
            with self.assertRaises(ValueError, msg=repr(bad)):
                m.parse_color(bad)

    def test_mix_tint_shade(self):
        self.assertEqual(m.mix_colors("#000000", "#ffffff", 0.0), "#000000")
        self.assertEqual(m.mix_colors("#000000", "#ffffff", 1.0), "#ffffff")
        self.assertEqual(m.mix_colors("#000000", "#ffffff", 0.5), "#808080")
        self.assertEqual(m.tint("#000000", 1.0), "#ffffff")
        self.assertEqual(m.shade("#ffffff", 1.0), "#000000")
        r, g, b = m.hex_to_rgb("#ff8000")
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(g, 128 / 255)
        self.assertEqual(b, 0.0)


class TestFlagAndMap(unittest.TestCase):
    def test_flag_stripes(self):
        stripes = m.flag_stripes(["#ff9933", "white", "#138808"])
        self.assertEqual([s.color for s in stripes],
                         ["#ff9933", "#ffffff", "#138808"])
        self.assertTrue(all(s.category == "flag" and s.roughness >= 0.8
                            for s in stripes))
        with self.assertRaises(ValueError):
            m.flag_stripes([])

    def test_flag_palette_india(self):
        specs = m.flag_palette("india")
        self.assertEqual([s.color for s in specs],
                         ["#ff9933", "#ffffff", "#138808", "#000080"])
        with self.assertRaises(ValueError):
            m.flag_palette("atlantis")

    def test_map_roles(self):
        self.assertEqual(m.map_material("ocean").name, "map_ocean")
        self.assertEqual(m.map_material("glow outline").name, "map_glow_outline")
        self.assertEqual(m.map_material("country", "#123456").color, "#123456")
        with self.assertRaises(ValueError):
            m.map_material("compass_rose")

    def test_country_fills_distinct_and_deterministic(self):
        fills = m.country_fills(8)
        self.assertEqual(len({s.color for s in fills}), 8)
        self.assertEqual([s.color for s in fills],
                         [s.color for s in m.country_fills(8)])
        self.assertTrue(all(s.category == "map" for s in fills))
        for bad in (0, -1, 2.5, "6"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                m.country_fills(bad)


class TestLightRigs(unittest.TestCase):
    def test_required_rigs_and_character(self):
        for name in ("sunset", "studio", "night", "map"):
            self.assertIn(name, m.list_rigs())

        sunset = m.light_rig("sunset")
        self.assertLess(sunset.sun_direction[2], 0.25)        # low sun
        self.assertGreater(sunset.sun_color[0], sunset.sun_color[2])  # warm
        self.assertGreater(sunset.horizon[0], sunset.horizon[2])      # orange

        studio = m.light_rig("studio")
        self.assertEqual(studio.fog, 0.0)
        self.assertGreaterEqual(studio.ambient, 0.7)          # ambient fill
        self.assertAlmostEqual(studio.sun_color[0], studio.sun_color[2],
                               delta=0.1)                     # neutral

        night = m.light_rig("night")
        self.assertLess(night.sun_power, 1.0)
        self.assertLess(night.ambient, 0.2)
        self.assertGreater(night.sun_color[2], night.sun_color[0])    # blue
        self.assertLess(max(night.zenith), 0.1)               # dark sky

        map_rig = m.light_rig("map")
        self.assertGreater(map_rig.sun_direction[2], 0.9)     # near top-down
        self.assertEqual(map_rig.fog, 0.0)
        self.assertEqual(map_rig.horizon, map_rig.zenith)     # flat background
        self.assertGreaterEqual(map_rig.ambient, 0.7)         # even light

    def test_every_rig_is_valid_scene_data(self):
        for name in m.list_rigs():
            rig = m.light_rig(name)
            length = math.sqrt(sum(v * v for v in rig.sun_direction))
            self.assertAlmostEqual(length, 1.0, places=9, msg=name)
            self.assertGreaterEqual(rig.sun_power, 0.0, name)
            self.assertGreaterEqual(rig.ambient, 0.0, name)
            self.assertGreaterEqual(rig.fog, 0.0, name)
            for triple in (rig.horizon, rig.zenith):
                self.assertTrue(all(0.0 <= v <= 1.0 for v in triple), name)
            self.assertTrue(all(v >= 0 for v in rig.sun_color), name)
            self.assertEqual(set(rig.sun_kwargs()),
                             {"direction", "power", "color"})
            self.assertEqual(set(rig.scene_kwargs()),
                             {"ambient", "fog", "horizon", "zenith",
                              "reflection_z", "surface_time"})

    def test_sun_direction_convention(self):
        for got, want in zip(m.sun_direction(0, 90), (0.0, 0.0, 1.0)):
            self.assertAlmostEqual(got, want, places=12)
        x, y, z = m.sun_direction(90, 0)
        self.assertAlmostEqual(x, 0.0, places=12)
        self.assertAlmostEqual(y, 1.0, places=12)   # azimuth toward +Y
        self.assertAlmostEqual(z, 0.0, places=12)

    def test_intensity_and_sun_move(self):
        base, bright = m.light_rig("noon"), m.light_rig("noon", intensity=2.0)
        self.assertAlmostEqual(bright.sun_power, base.sun_power * 2)
        self.assertAlmostEqual(bright.ambient, base.ambient * 2)
        moved = m.light_rig("sunset", elevation=45)
        self.assertAlmostEqual(moved.sun_direction[2], math.sin(math.radians(45)))
        with self.assertRaises(ValueError):
            m.light_rig("noon", intensity=-1)
        with self.assertRaises(ValueError):
            m.light_rig("noon", bogus_field=1)

    def test_with_fog_preserves_sky_unless_asked(self):
        rig = m.light_rig("map").with_fog("mist")
        self.assertEqual(rig.fog, m.atmosphere("mist").fog)
        self.assertEqual(rig.horizon, m.light_rig("map").horizon)  # kept
        sky = m.light_rig("map").with_fog("mist", sky=True)
        self.assertEqual(sky.horizon, m.atmosphere("mist").horizon)
        self.assertEqual(m.light_rig("noon", fog=0.03).fog, 0.03)

    def test_blend_endpoints(self):
        a, b = m.light_rig("sunset"), m.light_rig("night")
        self.assertAlmostEqual(a.blend(b, 0.0).sun_power, a.sun_power)
        self.assertAlmostEqual(a.blend(b, 1.0).sun_power, b.sun_power)
        mid = a.blend(b, 0.5)
        self.assertAlmostEqual(mid.ambient, (a.ambient + b.ambient) / 2)
        length = math.sqrt(sum(v * v for v in mid.sun_direction))
        self.assertAlmostEqual(length, 1.0, places=9)


class TestAtmosphere(unittest.TestCase):
    def test_presets_and_volumetric_ranges(self):
        for name in m.list_atmospheres():
            atmo = m.atmosphere(name)
            self.assertGreaterEqual(atmo.fog, 0.0, name)
            params = atmo.volumetric_params()
            self.assertGreaterEqual(params["density"], 0.0, name)
            self.assertTrue(-1.0 <= params["anisotropy"] <= 1.0, name)
            self.assertGreaterEqual(params["height_falloff"], 0.0, name)
            self.assertRegex(params["color"], r"^#[0-9a-f]{6}$", name)
        self.assertLess(m.atmosphere("clear").fog, m.atmosphere("mist").fog)
        self.assertLess(m.atmosphere("mist").fog, m.atmosphere("dense_fog").fog)

    def test_fog_maths(self):
        self.assertEqual(m.fog_factor(0.0, 1000), 1.0)
        self.assertAlmostEqual(m.fog_factor(0.01, 100), math.exp(-1))
        density = m.fog_for_visibility(100)
        self.assertAlmostEqual(m.fog_factor(density, 100), 0.05, places=9)
        self.assertAlmostEqual(m.visibility_distance(density), 100, places=6)
        self.assertEqual(m.visibility_distance(0.0), math.inf)
        with self.assertRaises(ValueError):
            m.fog_for_visibility(0)
        with self.assertRaises(ValueError):
            m.fog_factor(-0.1, 10)

    def test_visibility_override_and_apply(self):
        atmo = m.atmosphere("mist", visibility_m=50)
        self.assertAlmostEqual(atmo.visibility_m, 50, places=6)
        rig = atmo.apply_to_rig(m.light_rig("noon"))
        self.assertEqual((rig.fog, rig.horizon), (atmo.fog, atmo.horizon))
        self.assertEqual(set(atmo.scene_kwargs()), {"fog", "horizon", "zenith"})


class TestLooks(unittest.TestCase):
    def test_neutral_is_identity(self):
        self.assertEqual(m.look("neutral").apply_to_color("#3a86ff"), "#3a86ff")

    def test_warm_cool_noir(self):
        warm = m.hex_to_rgb(m.look("warm").apply_to_color("#808080"))
        self.assertGreater(warm[0], warm[2])
        cool = m.hex_to_rgb(m.look("cool").apply_to_color("#808080"))
        self.assertGreater(cool[2], cool[0])
        original = m.hex_to_rgb("#e03131")
        noir = m.hex_to_rgb(m.look("noir").apply_to_color("#e03131"))
        self.assertLess(max(noir) - min(noir), max(original) - min(original))

    def test_apply_to_material_and_rig(self):
        spec = m.look("vivid").apply_to_material(m.material("plastic"))
        self.assertNotEqual(spec.color, m.material("plastic").color)
        self.assertEqual(spec.roughness, m.material("plastic").roughness)
        rig = m.look("warm").apply_to_rig(m.light_rig("noon"))
        self.assertGreater(rig.sun_color[0], m.light_rig("noon").sun_color[0])
        self.assertTrue(all(0.0 <= v <= 1.0 for v in rig.horizon + rig.zenith))

    def test_look_validation(self):
        with self.assertRaises(ValueError):
            m.look("warm", temperature=2.0)
        with self.assertRaises(ValueError):
            m.look("sepia_plus")


class TestRecipesAndCatalog(unittest.TestCase):
    def test_every_recipe_builds(self):
        for name in m.list_recipes():
            combo = m.recipe(name)
            self.assertIsInstance(combo["material"], m.MaterialSpec, name)
            self.assertIsInstance(combo["rig"], m.LightRig, name)
            self.assertIsInstance(combo["atmosphere"], m.Atmosphere, name)
            self.assertIsInstance(combo["look"], m.ColorLook, name)
            self.assertAlmostEqual(combo["rig"].fog,
                                   combo["atmosphere"].fog, msg=name)

    def test_map_pop_keeps_flat_map_background(self):
        rig = m.recipe("map_pop")["rig"]
        # look grades the sky slightly, but horizon stays ~= zenith (flat)
        for a, b in zip(rig.horizon, rig.zenith):
            self.assertAlmostEqual(a, b, delta=0.05)
        self.assertLess(rig.horizon[0], rig.horizon[2])  # still ocean blue

    def test_catalog_is_json_and_complete(self):
        catalog = m.catalog()
        json.dumps(catalog)  # must not raise
        self.assertEqual(set(catalog["materials"]), set(m.list_materials()))
        self.assertEqual(set(catalog["rigs"]), set(m.list_rigs()))
        self.assertEqual(set(catalog["atmospheres"]),
                         set(m.list_atmospheres()))
        self.assertEqual(set(catalog["looks"]), set(m.list_looks()))
        self.assertTrue(any("no emissive" in s
                            for s in catalog["ashen_limits"]))
        self.assertTrue(any("volumetric" in s
                            for s in catalog["ashen_limits"]))

    def test_preset_count_and_no_identical_specs(self):
        # Proof sheet (proof/materials.png, materials_proof.py) renders
        # exactly these 51; no two may share the full PBR tuple or their
        # tiles would be pixel-identical look-alikes.
        counts = {c: len(m.list_materials(c)) for c in
                  ("metal", "glass", "glow", "flag", "map", "basic")}
        self.assertEqual(counts, {"metal": 12, "glass": 6, "glow": 8,
                                  "flag": 8, "map": 10, "basic": 7})
        self.assertEqual(len(m.list_materials()), 51)
        seen = {}
        for name in m.list_materials():
            s = m.material(name)
            key = (s.color, s.roughness, s.metallic, s.grain, s.reflection)
            self.assertNotIn(key, seen, f"{name} identical to {seen.get(key)}")
            seen[key] = name

    def test_materials_proof_artifacts(self):
        proof = HERE.parent.parent / "proof"
        report = json.loads((proof / "materials.json").read_text())
        self.assertEqual(report["presets"], 51)
        self.assertEqual(report["failures"], [])
        self.assertEqual(len(report["rows"]), 51)
        self.assertGreater((proof / "materials.png").stat().st_size, 100_000)

    def test_no_modelling_gui_or_2d_surface(self):
        for forbidden in ("box", "cylinder", "ring", "lathe", "prism",
                          "triangles", "Renderer", "save_png", "draw"):
            self.assertFalse(hasattr(m, forbidden), forbidden)


class TestRealAshenIntegration(unittest.TestCase):
    """Every preset/rig must be accepted by the real Ashen classes."""

    @classmethod
    def setUpClass(cls):
        cls.scene = _load_ashen_scene()
        if cls.scene is None:
            raise unittest.SkipTest(
                "Ashen Core scene.py / NumPy unavailable; "
                "parameter-range tests above still cover the contract")

    def test_all_materials_construct_real_material(self):
        for name in m.list_materials():
            spec = m.material(name)
            real = spec.to_ashen(material_cls=self.scene.Material)
            self.assertEqual(real.color, spec.color, name)
            self.assertEqual(real.roughness, spec.roughness, name)
            self.assertEqual(real.metallic, spec.metallic, name)
            self.assertEqual(real.grain, spec.grain, name)
            self.assertEqual(real.reflection, spec.reflection, name)

    def test_flag_and_map_builders_construct(self):
        specs = (m.flag_palette("india") + m.country_fills(6)
                 + [m.map_material(role) for role in
                    ("country", "highlight", "outline", "ocean", "route")])
        for spec in specs:
            self.scene.Material(**spec.kwargs())  # must not raise

    def test_all_rigs_construct_real_scene(self):
        for name in m.list_rigs():
            rig = m.light_rig(name)
            world = rig.to_scene(scene_cls=self.scene.Scene,
                                 sun_cls=self.scene.Sun)
            self.assertEqual(world.ambient, rig.ambient, name)
            self.assertEqual(world.fog, rig.fog, name)
            self.assertEqual(tuple(world.horizon), rig.horizon, name)
            self.assertEqual(tuple(world.zenith), rig.zenith, name)
            self.assertEqual(world.sun.power, rig.sun_power, name)
            self.assertEqual(tuple(world.sun.color), rig.sun_color, name)

    def test_recipes_construct_real_scene_and_material(self):
        for name in m.list_recipes():
            combo = m.recipe(name)
            combo["material"].to_ashen(material_cls=self.scene.Material)
            combo["rig"].to_scene(scene_cls=self.scene.Scene,
                                  sun_cls=self.scene.Sun)


if __name__ == "__main__":
    unittest.main(verbosity=2)
