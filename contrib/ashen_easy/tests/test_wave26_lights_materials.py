"""Wave26 AREA 3 Lights&World + 4 Materials: all 14 remaining frozen rows.

Reconstructed PASS: Area3 51/60, Area4 61/66 (CHECKLIST-FINAL PASS +
wave20/21/23 proof rows + wave25 adjudicated flips; parent-scoped
repeats in other areas not double-counted). Remaining rows tested here:
Point range cutoff / power watts, World HDRI spec / world strength,
Light rigs roles / rig roundtrip JSON, Lighting preset vocabulary /
custom sun override, Volumetric fog density, Atmosphere apply to rig /
atmosphere apply, Transparency alpha preserved / premultiplied alpha /
translucent background.
Run: python3 -m unittest tests.test_wave26_lights_materials (ashen_easy/)
"""
import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lights as L  # noqa: E402
import materials as M  # noqa: E402
import scene_easy as S  # noqa: E402


class TestWave26LightsMaterials(unittest.TestCase):
    # ---- Area 3 ----
    def test_wave26_point_range_cutoff(self):
        lamp = L.point(at=(0, 0, 0), power=40, range=5.0, radius=0.0)
        self.assertEqual(lamp.range_factor(0.0), 1.0)
        self.assertAlmostEqual(lamp.range_factor(2.5), (1 - 0.5 ** 4) ** 2)
        self.assertEqual(lamp.range_factor(5.0), 0.0)
        self.assertEqual(lamp.range_factor(9.0), 0.0)
        self.assertEqual(lamp.irradiance_at((6, 0, 0)), (0.0, 0.0, 0.0))
        near = lamp.irradiance_at((1, 0, 0))[0]
        free = L.point(at=(0, 0, 0), power=40, radius=0.0)
        self.assertLess(near, free.irradiance_at((1, 0, 0))[0])
        self.assertEqual(L.range_cutoff_factor(100.0, None), 1.0)
        with self.assertRaises(ValueError):
            L.range_cutoff_factor(1.0, 0.0)

    def test_wave26_point_power_watts(self):
        lamp = L.PointLight.from_watts(60, at=(0, 0, 3))
        self.assertEqual(lamp.power_watts, 60.0)
        self.assertAlmostEqual(lamp.intensity_candela, 60 / (4 * math.pi))
        self.assertEqual(L.point(watts=25).power, 25.0)
        dark = L.PointLight.from_watts(0, at=(0, 0, 3))
        self.assertEqual(dark.irradiance_at((0, 0, 0)), (0.0, 0.0, 0.0))
        half = L.PointLight.from_watts(30, at=(0, 0, 3))
        self.assertAlmostEqual(lamp.irradiance_at((0, 0, 0))[0],
                               2 * half.irradiance_at((0, 0, 0))[0])
        with self.assertRaises(ValueError):
            L.PointLight.from_watts(-5)

    def test_wave26_world_hdri_spec(self):
        spec = L.WorldSpec.hdri("studio.hdr", strength=1.2, rotation_deg=370)
        d = spec.hdri_spec()
        self.assertEqual(d, {"path": "studio.hdr", "format": "hdr",
                             "strength": 1.2, "rotation_deg": 10.0,
                             "visible": True, "is_hdri": True})
        self.assertFalse(L.WorldSpec().hdri_spec()["is_hdri"])
        self.assertEqual(L.WorldSpec.from_dict(spec.to_dict()), spec)
        json.dumps(d)
        with self.assertRaises(ValueError):
            L.WorldSpec.hdri("studio.txt")
        with self.assertRaises(ValueError):
            L.WorldSpec.hdri(None)

    def test_wave26_world_strength(self):
        base = L.world_preset("noon", strength=1.0)
        double = base.with_strength(2.0)
        zero = base.with_strength(0.0)
        for a, b in zip(double.sky_rgb(60), base.sky_rgb(60)):
            self.assertAlmostEqual(a, 2 * b)
        self.assertEqual(zero.sky_rgb(60), (0.0, 0.0, 0.0))
        scene = SimpleNamespace(ambient=0.0, fog=0.0, horizon=None,
                                zenith=None)
        applied = double.apply_to_scene(scene)
        self.assertIn("ambient", applied)
        self.assertAlmostEqual(scene.ambient, base.ambient * 2)
        rig1 = L.LightRig("r", lights=[], world=base)
        rig2 = L.LightRig("r", lights=[], world=double)
        self.assertGreater(rig2.irradiance_at()[0], rig1.irradiance_at()[0])
        with self.assertRaises(ValueError):
            base.with_strength(-1)

    def test_wave26_rig_roles_key_fill_rim(self):
        rig = L.three_point_rig(target=(0, 0, 1), scale=4.0)
        self.assertEqual(sorted(rig.roles()), ["fill", "key", "rim"])
        self.assertIs(rig.by_role("key"), rig.by_name("key"))
        self.assertGreater(rig.by_role("key").power,
                           rig.by_role("fill").power)
        self.assertFalse(rig.by_role("fill").cast_shadow)
        studio = L.light_rig("studio")
        self.assertEqual(sorted(studio.roles()), ["fill", "key", "rim"])
        custom = L.point(role=" Practical ")
        self.assertEqual(custom.role, "practical")
        with self.assertRaises(ValueError):
            rig.by_role("backlight")

    def test_wave26_rig_roundtrip_json(self):
        rig = L.light_rig("studio", target=(1, 0, 1), scale=3.0)
        text = rig.to_json()
        back = L.LightRig.from_json(text)
        self.assertEqual(back.to_dict(), rig.to_dict())
        self.assertEqual(sorted(back.roles()), ["fill", "key", "rim"])
        self.assertEqual(back.world.name, rig.world.name)
        for a, b in zip(back.irradiance_at((0, 0, 1)),
                        rig.irradiance_at((0, 0, 1))):
            self.assertAlmostEqual(a, b)
        self.assertEqual(L.LightRig.from_json(json.loads(text)).to_dict(),
                         rig.to_dict())

    def test_wave26_lighting_preset_vocabulary(self):
        vocab = S.lighting_presets()
        self.assertEqual(vocab, sorted(S.LIGHTING_PRESETS))
        self.assertEqual(vocab, S.plain_english_names()["lighting"])
        for name in vocab:  # every word in the vocabulary really builds
            scene, _cam = S.make_scene([], lighting=name)
            self.assertGreater(scene.sun.power, 0)
        self.assertIn("sunset", S.cheat_sheet())

    def test_wave26_custom_sun_override(self):
        scene, _ = S.make_scene(
            [{"shape": "sphere", "radius": 1, "color": "red"}],
            lighting="sunset", sun_direction=(1, 0, 0.2), sun_power=3.5)
        self.assertEqual(tuple(scene.sun.direction), (1.0, 0.0, 0.2))
        self.assertEqual(scene.sun.power, 3.5)
        # preset ambience survives the override (sunset ambient, not noon)
        self.assertEqual(scene.ambient, S.LIGHTING_PRESETS["sunset"]["ambient"])
        preset, _ = S.make_scene([], lighting="sunset")
        self.assertNotEqual(preset.sun.power, scene.sun.power)
        power_only, _ = S.make_scene([], lighting="noon", sun_power=0.5)
        self.assertEqual(power_only.sun.power, 0.5)
        with self.assertRaises(S.EasyError):
            S.make_scene([], sun_direction=(0, 0, 0))

    def test_wave26_fog_density(self):
        rig = M.light_rig("noon").with_fog(0.045)
        self.assertEqual(rig.fog, 0.045)
        self.assertAlmostEqual(M.fog_factor(0.045, 20), math.exp(-0.9))
        self.assertLess(M.fog_factor(0.09, 20), M.fog_factor(0.045, 20))
        self.assertEqual(M.fog_factor(0.0, 1000), 1.0)
        atmo = M.atmosphere("mist").with_density(0.09)
        self.assertEqual(atmo.fog, 0.09)
        self.assertAlmostEqual(atmo.visibility_m, -math.log(0.05) / 0.09)
        self.assertEqual(atmo.scene_kwargs()["fog"], 0.09)
        with self.assertRaises(ValueError):
            M.atmosphere("mist").with_density(-0.1)

    # ---- Area 4 ----
    def test_wave26_look_apply_to_rig(self):
        rig = M.light_rig("noon")
        warm = M.look("warm").apply_to_rig(rig)
        self.assertGreater(warm.sun_color[0], rig.sun_color[0])
        self.assertLess(warm.sun_color[2], rig.sun_color[2])
        self.assertNotEqual(warm.horizon, rig.horizon)
        self.assertAlmostEqual(warm.ambient, rig.ambient * 1.02)
        neutral = M.look("neutral").apply_to_rig(rig)
        self.assertEqual(neutral.sun_color, rig.sun_color)
        self.assertEqual(neutral.horizon, rig.horizon)

    def test_wave26_atmosphere_apply(self):
        atmo = M.atmosphere("fog")
        rig = atmo.apply_to_rig(M.light_rig("map"))
        self.assertEqual((rig.fog, rig.horizon, rig.zenith),
                         (atmo.fog, atmo.horizon, atmo.zenith))
        scene = SimpleNamespace()
        out = atmo.apply_to_scene(scene)
        self.assertIs(out, scene)
        self.assertEqual((scene.fog, scene.horizon, scene.zenith),
                         (atmo.fog, atmo.horizon, atmo.zenith))

    def test_wave26_alpha_preserved(self):
        mat = M.PrincipledParams(base_color="#ff0000", alpha=0.35)
        self.assertEqual(mat.rgba[3], 0.35)
        back = M.PrincipledParams.from_dict(mat.as_dict())
        self.assertEqual(back.alpha, 0.35)
        blended = mat.blend(M.PrincipledParams(alpha=0.85), t=0.5)
        self.assertAlmostEqual(blended.alpha, 0.6)
        over = mat.composite_over((0, 0, 1, 1))
        self.assertEqual(over[3], 1.0)
        self.assertAlmostEqual(over[0], 0.35)
        self.assertAlmostEqual(over[2], 0.65)

    def test_wave26_premultiplied_alpha(self):
        straight = (1.0, 0.5, 0.0, 0.5)
        premul = M.premultiply_rgba(straight)
        self.assertEqual(premul, (0.5, 0.25, 0.0, 0.5))
        self.assertEqual(M.unpremultiply_rgba(premul), straight)
        bg = (0.0, 0.0, 1.0, 1.0)
        self.assertEqual(M.alpha_over_rgba(premul, bg, premultiplied=True),
                         M.alpha_over_rgba(straight, bg))
        self.assertEqual(M.unpremultiply_rgba((0, 0, 0, 0)), (0.0,) * 4)
        with self.assertRaises(ValueError):
            M.premultiply_rgba((2, 0, 0, 1))

    def test_wave26_translucent_background(self):
        out = M.alpha_over_rgba((1, 0, 0, 0.5), (0, 0, 1, 0.5))
        self.assertAlmostEqual(out[3], 0.75)          # a + a_bg(1-a)
        self.assertAlmostEqual(out[0], 0.5 / 0.75)
        self.assertAlmostEqual(out[2], 0.25 / 0.75)
        clear = M.alpha_over_rgba((1, 0, 0, 0.0), (0, 0, 1, 0.5))
        self.assertEqual(clear, (0.0, 0.0, 1.0, 0.5))
        opaque = M.alpha_over_rgba((1, 0, 0, 0.5), (0, 0, 1, 1.0))
        self.assertEqual(opaque, (0.5, 0.0, 0.5, 1.0))
        self.assertEqual(M.alpha_over_rgba((1, 0, 0, 0), (0, 0, 1, 0)),
                         (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
