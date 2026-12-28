"""Tests for contrib/ashen_easy/lights.py. Run: python -m pytest this file,
or plain: python this file (unittest)."""
import json
import math
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lights import (AreaLight, HDRIWorld, LightRig, PointLight, RIGS,
                    ShadowParams, SpotLight, SunLight, WorldSpec, area,
                    cheat_sheet, kelvin_to_hex, kelvin_to_linear_rgb,
                    kelvin_to_rgb, light_from_dict, light_rig, make_light,
                    point, resolve_color, spot, sun, three_point_rig)


class TestKelvin(unittest.TestCase):
    def test_warm_is_redder_than_cool(self):
        warm, cool = kelvin_to_rgb(2700), kelvin_to_rgb(7500)
        self.assertGreater(warm[0], warm[2])
        self.assertGreater(cool[2], warm[2])
        self.assertTrue(all(0 <= c <= 1 for c in warm + cool))

    def test_daylight_near_white_and_hex(self):
        r, g, b = kelvin_to_rgb(6500)
        self.assertGreater(min(r, g, b), 0.9)
        self.assertRegex(kelvin_to_hex(3200), r"^#[0-9a-f]{6}$")
        self.assertEqual(kelvin_to_rgb("tungsten"), kelvin_to_rgb(3200))

    def test_linear_is_darker_than_srgb(self):
        self.assertLess(kelvin_to_linear_rgb(3200)[1], kelvin_to_rgb(3200)[1])

    def test_bad_kelvin_explains(self):
        for bad in (500, 99999, "lava"):
            with self.assertRaises(ValueError):
                kelvin_to_rgb(bad)


class TestColor(unittest.TestCase):
    def test_hex_name_tuple_kelvin(self):
        self.assertEqual(resolve_color("#ffffff"), (1.0, 1.0, 1.0))
        self.assertEqual(resolve_color(), (1.0, 1.0, 1.0))
        self.assertEqual(resolve_color("warm"), kelvin_to_linear_rgb(2700))
        self.assertEqual(resolve_color((1, 0.5, 0)), (1.0, 0.5, 0.0))
        self.assertEqual(resolve_color(kelvin=5600), kelvin_to_linear_rgb(5600))

    def test_color_wins_over_kelvin(self):
        self.assertEqual(sun(color="#ff0000", kelvin=6500).rgb[1], 0.0)

    def test_bad_color_suggests(self):
        with self.assertRaisesRegex(ValueError, "Unknown light color"):
            resolve_color("chartreuse-ish")
        with self.assertRaises(ValueError):
            resolve_color((-1, 0, 0))


class TestShadow(unittest.TestCase):
    def test_quality_presets_and_core_kwargs(self):
        self.assertFalse(ShadowParams.quality("off").enabled)
        self.assertEqual(ShadowParams.quality("high").renderer_kwargs(),
                         {"shadow_size": 4096})
        self.assertEqual(ShadowParams(enabled=False).render_kwargs(),
                         {"shadows": False})

    def test_validation(self):
        for kw in (dict(map_size=1000), dict(map_size=128), dict(near=5, far=1),
                   dict(cascades=9), dict(bias=-1)):
            with self.assertRaises(ValueError, msg=str(kw)):
                ShadowParams(**kw)
        with self.assertRaisesRegex(ValueError, "Did you mean"):
            ShadowParams.quality("hihg")

    def test_from_dict_forms(self):
        self.assertEqual(ShadowParams.from_dict("low").map_size, 1024)
        self.assertFalse(ShadowParams.from_dict(False).enabled)
        self.assertEqual(ShadowParams.from_dict(ShadowParams().to_dict()),
                         ShadowParams())


class TestSun(unittest.TestCase):
    def test_direction_normalised_and_core_kwargs(self):
        s = sun(direction=(-2, 0, 2), power=2, kelvin=5600)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in s.direction)), 1.0)
        kw = s.to_core_kwargs()
        self.assertEqual(kw["power"], 2.0)
        self.assertEqual(len(kw["color"]), 3)

    def test_from_angles_and_at_time(self):
        noon = SunLight.at_time(12)
        dusk = SunLight.at_time(17.8)
        self.assertGreater(noon.direction[2], dusk.direction[2])
        self.assertLess(dusk.kelvin, noon.kelvin)
        self.assertLess(dusk.power, noon.power)
        top = SunLight.from_angles(0, 90)
        self.assertAlmostEqual(top.direction[2], 1.0)

    def test_irradiance_uses_normal(self):
        s = sun(direction=(0, 0, 1), power=2)
        self.assertEqual(s.irradiance_at(normal=(0, 0, 1)), (2.0, 2.0, 2.0))
        self.assertEqual(s.irradiance_at(normal=(0, 0, -1)), (0.0, 0.0, 0.0))
        self.assertEqual(s.replace(enabled=False).irradiance_at(), (0, 0, 0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            sun(direction=(0, 0, 0))
        with self.assertRaises(ValueError):
            sun(power=-1)


class TestPointSpotArea(unittest.TestCase):
    def test_point_inverse_square_and_range(self):
        lamp = point(at=(0, 0, 2), power=40, radius=0)
        near = lamp.irradiance_at((0, 0, 0))[0]     # d=2 -> 10
        far = lamp.irradiance_at((0, 0, -2))[0]     # d=4 -> 2.5
        self.assertAlmostEqual(near, 10.0)
        self.assertAlmostEqual(near / far, 4.0)
        self.assertEqual(point(at=(0, 0, 2), range=1).irradiance_at((0, 0, 0)),
                         (0.0, 0.0, 0.0))

    def test_point_normal_facing_away_is_dark(self):
        lamp = point(at=(0, 0, 3))
        self.assertEqual(lamp.irradiance_at((0, 0, 0), normal=(0, 0, -1)),
                         (0.0, 0.0, 0.0))
        self.assertGreater(lamp.irradiance_at((0, 0, 0), normal=(0, 0, 1))[0], 0)

    def test_spot_cone_core_edge_outside(self):
        s = spot(at=(0, 0, 5), look_at=(0, 0, 0), cone_deg=40, blend=0.5)
        self.assertEqual(s.cone_factor((0, 0, 0)), 1.0)
        self.assertEqual(s.cone_factor((10, 0, 0)), 0.0)
        edge = s.cone_factor((math.tan(math.radians(15)) * 5, 0, 0))
        self.assertTrue(0 < edge < 1)
        self.assertGreater(s.irradiance_at((0, 0, 0))[0], 0)
        self.assertEqual(s.irradiance_at((10, 0, 0)), (0.0, 0.0, 0.0))

    def test_spot_direction_and_self_aim_rejected(self):
        s = spot(at=(0, 0, 5), direction=(0, 0, -2))
        self.assertEqual(s.direction, (0.0, 0.0, -1.0))
        self.assertIsNone(s.target)
        with self.assertRaises(ValueError):
            spot(at=(1, 1, 1), look_at=(1, 1, 1))
        with self.assertRaises(ValueError):
            spot(cone_deg=270)

    def test_area_faces_target_and_disk_area(self):
        a = area(at=(0, -4, 2), look_at=(0, 0, 1), size=(2, 1), power=60)
        self.assertEqual(a.area, 2.0)
        self.assertGreater(a.irradiance_at((0, 0, 1))[0], 0)
        self.assertEqual(a.irradiance_at((0, -10, 2)), (0.0, 0.0, 0.0))  # behind
        disk = area(shape="disk", size=2)
        self.assertAlmostEqual(disk.area, math.pi)
        with self.assertRaises(ValueError):
            area(shape="triangle")


class TestFactoryAndSerialise(unittest.TestCase):
    def test_aliases(self):
        lamp = make_light("bulb", at=(1, 2, 3), temp="warm_home", strength=12,
                          colour="amber", size=0.2)
        self.assertIsInstance(lamp, PointLight)
        self.assertEqual((lamp.position, lamp.power, lamp.radius),
                         ((1.0, 2.0, 3.0), 12.0, 0.2))
        self.assertIsInstance(make_light("softbox", size=2), AreaLight)

    def test_bad_kind_and_option_explain(self):
        with self.assertRaisesRegex(ValueError, "Unknown light kind"):
            make_light("laser")
        with self.assertRaisesRegex(ValueError, "Valid options"):
            make_light("point", wattage=9)
        with self.assertRaises(ValueError):
            make_light("point", at=(0, 0, 0), position=(0, 0, 0))

    def test_round_trip_all_kinds_via_json(self):
        lights = [sun(kelvin=4300, shadow="high"),
                  point(at=(1, 2, 3), color="#ffaa00", range=9),
                  spot(at=(0, -4, 5), look_at=(0, 0, 1), cone_deg=35),
                  area(at=(2, -2, 3), look_at=(0, 0, 0), shape="disk", size=1.5)]
        for light in lights:
            data = json.loads(json.dumps(light.to_dict()))
            again = light_from_dict(data)
            self.assertEqual(again.to_dict(), light.to_dict(), light.kind)
            self.assertEqual(type(again), type(light))

    def test_cast_shadow_off_disables_shadow(self):
        self.assertFalse(point(cast_shadow=False).shadow.enabled)
        self.assertTrue(point(shadow="low").shadow.enabled)


class TestWorld(unittest.TestCase):
    def test_presets_sky_and_hdri_spec(self):
        w = HDRIWorld.from_dict("sunset")
        self.assertGreater(w.sky_rgb(0)[0], w.sky_rgb(80)[0])  # warm horizon
        hdri = WorldSpec(path="studio.hdr", strength=1.5, rotation_deg=370)
        self.assertEqual(hdri.rotation_deg, 10.0)
        with self.assertRaises(ValueError):
            WorldSpec(path="studio.txt")
        with self.assertRaisesRegex(ValueError, "Did you mean"):
            WorldSpec.from_dict("sunste")

    def test_apply_to_scene_duck(self):
        scene = types.SimpleNamespace(ambient=0, fog=0, horizon=None, zenith=None)
        applied = WorldSpec.from_dict("studio").apply_to_scene(scene)
        self.assertEqual(set(applied), {"ambient", "fog", "horizon", "zenith"})
        self.assertGreater(scene.ambient, 0)


class TestRigs(unittest.TestCase):
    def test_all_rigs_build(self):
        for name in RIGS:
            rig = light_rig(name, target=(0, 0, 1), scale=3)
            self.assertGreater(len(rig), 0, name)
            self.assertIsNotNone(rig.world, name)
            self.assertIn(name if name != "three_point" else "three_point",
                          rig.describe())
        with self.assertRaisesRegex(ValueError, "Did you mean"):
            light_rig("three-piont")

    def test_three_point_roles_and_scale(self):
        rig = three_point_rig(target=(0, 0, 1), scale=4)
        self.assertEqual([l.name for l in rig], ["key", "fill", "rim"])
        self.assertFalse(rig.by_name("fill").shadow.enabled)
        big = three_point_rig(scale=8)
        self.assertGreater(big.by_name("key").power, rig.by_name("key").power)
        self.assertGreater(rig.irradiance_at((0, 0, 1), normal=(0, -1, 0))[0], 0)
        with self.assertRaises(ValueError):
            rig.by_name("nope")

    def test_chain_and_round_trip(self):
        rig = LightRig("mine", world="night").sun(power=1).point(at=(0, 0, 2))
        rig.add({"type": "spot", "at": [0, -3, 4], "look_at": [0, 0, 0]})
        data = json.loads(json.dumps(rig.to_dict()))
        again = LightRig.from_dict(data)
        self.assertEqual(again.to_dict(), rig.to_dict())
        self.assertEqual(len(again.enabled_lights), 3)

    def test_apply_to_scene_reports_honestly(self):
        class FakeSun:  # stands in for ashen_core Sun(direction, power, color)
            def __init__(self, direction, power, color):
                self.direction, self.power, self.color = direction, power, color
        scene = types.SimpleNamespace(sun=FakeSun((0, 0, 1), 1, (1, 1, 1)),
                                      ambient=0, fog=0, horizon=None, zenith=None)
        rig = light_rig("sunset")
        report = rig.apply_to_scene(scene)
        self.assertEqual(report["core_sun"], "sun")
        self.assertEqual(report["not_rendered_by_core"], ["bounce"])
        self.assertIsInstance(scene.sun, FakeSun)
        self.assertGreater(scene.sun.power, 0)
        self.assertEqual(scene.easy_light_rig["name"], "sunset")
        self.assertIn("shadow_size", report["renderer_kwargs"])

    def test_cheat_sheet(self):
        sheet = cheat_sheet()
        for word in ("sun(", "point(", "spot(", "area(", "light_rig", "kelvin"):
            self.assertIn(word, sheet)


if __name__ == "__main__":
    unittest.main(verbosity=2)
