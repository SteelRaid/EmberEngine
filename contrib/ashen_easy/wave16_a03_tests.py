"""Wave16 A03 tests: HDRI IBL + Kelvin/watt lights (CPU, no GL needed).

Run: PYTHONDONTWRITEBYTECODE=1 python3 -m unittest wave16_a03_tests -v
(from contrib/ashen_easy, or with that dir on PYTHONPATH)
"""
import math
import unittest
from pathlib import Path

import numpy as np

import wave16_a03_hdri_kelvin as w

HERE = Path(__file__).resolve().parent
SHADERS = HERE.parents[1] / "Ashen Core" / "src" / "ashen_core" / "shaders"


class KelvinTests(unittest.TestCase):
    def test_warm_to_cool_monotonic(self):
        temps = [1000, 1900, 2700, 3200, 4500, 5600, 6500, 10000, 20000]
        ratios = []
        for k in temps:
            r, g, b = w.kelvin_to_linear_rgb(k)
            self.assertAlmostEqual(max(r, g, b), 1.0, places=6)
            ratios.append(b / max(r, 1e-9))
        self.assertEqual(ratios, sorted(ratios))          # bluer with K
        self.assertLess(ratios[2], 0.2)                   # 2700K warm
        self.assertGreater(ratios[-1], 2.0)               # 20000K blue

    def test_known_points(self):
        r, g, b = w.kelvin_to_linear_rgb(2700)
        self.assertTrue(r > g > b and 0.35 < g < 0.5 and b < 0.2)
        r, g, b = w.kelvin_to_linear_rgb(6500)
        self.assertTrue(all(0.9 < c <= 1.0 for c in (r, g, b)))
        self.assertEqual(w.kelvin_to_linear_rgb("tungsten"),
                         w.kelvin_to_linear_rgb(3200))
        self.assertTrue(w.kelvin_to_hex(2700).startswith("#ff"))

    def test_mired_and_white_balance(self):
        self.assertAlmostEqual(w.kelvin_from_mired(w.mired(3200)), 3200,
                               places=6)
        gains = w.white_balance_gains(2700)
        self.assertGreater(gains[2], gains[0])            # boost blue
        self.assertEqual(gains[1], 1.0)

    def test_bad_kelvin(self):
        for bad in (500, 30000, "purple", None):
            with self.assertRaises(ValueError):
                w.kelvin_to_linear_rgb(bad)


class PowerTests(unittest.TestCase):
    def test_blender_conversions(self):
        self.assertEqual(w.blender_power_to_multilight("sun", 3.0), 3.0)
        self.assertAlmostEqual(
            w.blender_power_to_multilight("point", 100.0),
            100.0 / (4 * math.pi))
        omega = 2 * math.pi * (1 - math.cos(math.radians(22.5)))
        self.assertAlmostEqual(
            w.blender_power_to_multilight("spot", 100.0, cone_deg=45),
            100.0 / omega)
        self.assertAlmostEqual(
            w.blender_power_to_multilight("area", 100.0), 100.0 / math.pi)
        # Narrower spot cone = brighter inside it (same total watts).
        self.assertGreater(
            w.blender_power_to_multilight("spot", 100.0, cone_deg=20),
            w.blender_power_to_multilight("spot", 100.0, cone_deg=90))

    def test_kelvin_light_dict_multilight_ready(self):
        import multilight
        lights = [
            w.kelvin_light("sun", kelvin=5600, power=2.5,
                           direction=(-0.4, -0.3, 0.8)),
            w.kelvin_light("point", kelvin=2700, power=60, at=(-3, -2, 3)),
            w.kelvin_light("spot", kelvin=3200, power=120, at=(4, -3, 5),
                           target=(0, 0, 1), cone_deg=45),
            w.kelvin_light("area", kelvin=4500, power=180, at=(0, -4, 4),
                           target=(0, 0, 1), size=(2.4, 1.2)),
        ]
        norm = multilight.normalize_lights(lights)
        self.assertEqual([n["kind"] for n in norm],
                         ["sun", "point", "spot", "area"])
        self.assertEqual(norm[3]["area_m2"], 2.4 * 1.2)
        report = w.power_report(lights)
        self.assertEqual([r["power_blender"] for r in report],
                         [2.5, 60.0, 120.0, 180.0])
        self.assertEqual(report[0]["unit"], "W/m2")

    def test_bad_light(self):
        with self.assertRaises(ValueError):
            w.kelvin_light("laser", kelvin=5600, power=10)
        with self.assertRaises(ValueError):
            w.kelvin_light("point", kelvin=5600, power=-5)


class IBLTests(unittest.TestCase):
    def test_constant_env_exact(self):
        env = np.full((64, 128, 3), 0.5)
        baked = w.bake_ibl(env, samples=16)
        for n in ((0, 0, 1), (0, 0, -1), (1, 0, 0), (0.3, -0.4, 0.85)):
            e = baked.irradiance(n)
            for c in e:                       # E = pi * L for constant L
                self.assertAlmostEqual(c, math.pi * 0.5, delta=0.02)
        spec = baked.specular((0, 0, 1), 0.4)
        for c in spec:
            self.assertAlmostEqual(c, 0.5, delta=0.02)
        # Diffuse shade of white matte = albedo * L (energy conserved).
        out = baked.shade((0, 0, 1), (0, 0, 1), albedo=(1, 1, 1),
                          roughness=1.0, metallic=0.0)
        self.assertAlmostEqual(out[0], 0.5, delta=0.05)

    def test_directional_env_and_rotation(self):
        world = w.make_hdri(
            emitters=[{"azimuth_deg": 225, "elevation_deg": 50,
                       "kelvin": 5600, "power": 20, "angle_deg": 10}],
            sky=(0.05, 0.08, 0.14), ground=(0.02, 0.02, 0.02))
        baked = world.bake()
        self.assertGreater(baked.irradiance((0, 0, 1))[0],
                           2 * baked.irradiance((0, 0, -1))[0])
        dom = baked.stats["dominant_direction"]
        self.assertLess(dom[0], 0)
        self.assertLess(dom[1], 0)            # azimuth 225 = -x,-y
        self.assertGreater(dom[2], 0.5)
        rotated = w.HDRIWorld(world.env, rotation_deg=180).bake()
        rdom = rotated.stats["dominant_direction"]
        self.assertGreater(rdom[0], 0)
        self.assertGreater(rdom[1], 0)

    def test_strength_and_tint_scale(self):
        env = np.full((32, 64, 3), 0.4)
        base = w.bake_ibl(env, samples=8).irradiance((0, 0, 1))
        double = w.bake_ibl(env, strength=2.0, samples=8).irradiance((0, 0, 1))
        for a, b in zip(base, double):
            self.assertAlmostEqual(b, 2 * a, delta=1e-6)
        warm = w.HDRIWorld(env, kelvin=2700).bake().irradiance((0, 0, 1))
        self.assertGreater(warm[0], warm[2])

    def test_prefilter_blurs_with_roughness(self):
        world = w.make_hdri(
            emitters=[{"direction": (0, 0, 1), "power": 30,
                       "angle_deg": 6, "softness": 0.2}],
            sky=(0.0, 0.0, 0.0), horizon=(0.0, 0.0, 0.0),
            ground=(0.0, 0.0, 0.0))
        baked = world.bake()
        sharp = baked.specular((0, 0, 1), 0.0)[0]
        rough = baked.specular((0, 0, 1), 1.0)[0]
        self.assertGreater(sharp, 5 * rough)
        self.assertGreater(rough, 0.0)
        self.assertEqual(len(baked.levels), 6)
        self.assertEqual(baked.atlas.shape, (252, 256, 3))

    def test_metal_vs_matte_shade(self):
        world = w.hdri_world("studio")
        baked = world.bake()
        chrome = baked.shade((0, 0, 1), (0, -0.6, 0.8),
                             albedo=(0.9, 0.9, 0.9), roughness=0.08,
                             metallic=1.0)
        matte = baked.shade((0, 0, 1), (0, -0.6, 0.8),
                            albedo=(0.9, 0.9, 0.9), roughness=0.95,
                            metallic=0.0)
        self.assertTrue(all(c > 0 for c in chrome + matte))
        self.assertNotAlmostEqual(chrome[0], matte[0], places=2)

    def test_world_sources(self):
        for source in ("studio", "sunset", "sky"):
            world = w.hdri_world(source, strength=0.7)
            self.assertEqual(world.env.shape, (256, 512, 3))
            self.assertGreater(world.env.max(), 1.0)   # real HDR range
        arr = np.random.default_rng(3).random((16, 32, 3))
        self.assertEqual(w.hdri_world(arr).env.shape, (16, 32, 3))
        bg = w.hdri_world("sunset").background_rgb((0, 0, 1))
        self.assertTrue(all(c >= 0 for c in bg))

    def test_bad_env(self):
        with self.assertRaises(ValueError):
            w.bake_ibl(np.zeros((8, 8)))
        with self.assertRaises(ValueError):
            w.bake_ibl(-np.ones((8, 16, 3)))
        with self.assertRaises(ValueError):
            w.make_hdri(emitters=[{"power": 5, "bogus": 1}])


class PatchTests(unittest.TestCase):
    def test_patch_current_stock_fragment(self):
        frag = (SHADERS / "surface.frag").read_text()
        patched = w.patch_fragment(frag)
        self.assertIn("w16_ibl(n, v, base", patched)
        self.assertIn("ashen_multilight(world_pos", patched)
        self.assertIn("w16_multilight_on", patched)
        # Stock sun body preserved as the else branch.
        self.assertIn("lit*power*light_color", patched)
        with self.assertRaises(ValueError):
            w.patch_fragment(patched)                 # double patch
        with self.assertRaises(ValueError):
            w.patch_fragment("void main() {}")        # anchors missing

    def test_patch_sky_fragment(self):
        sky = (SHADERS / "sky.frag").read_text()
        patched = w.patch_sky_fragment(sky)
        self.assertIn("w16_bg_sample(ray)", patched)
        self.assertIn("mix(sky, bg, w16_bg_mix)", patched)

    def test_multilight_own_patch_matches_current_frag(self):
        # Wave18 fixed multilight._STOCK_BLOCK (shadow_grad + wave16
        # shine); wave16 still carries its own patch because it also
        # rewrites the ambient term for IBL, not because multilight
        # is stale. Guard both patches against the real frag.
        import multilight
        frag = (SHADERS / "surface.frag").read_text()
        self.assertIn("ashen_multilight(world_pos",
                      multilight.patch_surface_fragment(frag))


if __name__ == "__main__":
    unittest.main()
