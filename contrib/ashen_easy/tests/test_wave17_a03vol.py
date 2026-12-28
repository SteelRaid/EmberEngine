"""Wave17 A03 sub2 tests: area shadows + volumetrics (CPU, no GL needed).

Run: PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \
  tests.test_wave17_a03vol -v   (from contrib/ashen_easy)
or:  PYTHONPATH=contrib/ashen_easy python3 -m unittest \
  test_wave17_a03vol -v         (from contrib/ashen_easy/tests)
"""
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # contrib/ashen_easy
sys.path.insert(0, str(HERE.parents[1]))      # contrib/

import wave17_a03vol as w17  # noqa: E402
import wave16_a03_hdri_kelvin as w16  # noqa: E402
import multilight  # noqa: E402

SHADERS = HERE.parents[2] / "Ashen Core" / "src" / "ashen_core" / "shaders"


class VolumeValidationTests(unittest.TestCase):
    def test_defaults_and_presets(self):
        for vol in (w17.Volume(), w17.mist(), w17.fog_bank(),
                    w17.smoke_haze(), w17.mist(density=0.02)):
            self.assertGreaterEqual(vol.density, 0.0)
            self.assertEqual(len(vol.bounds), 2)
        self.assertGreater(w17.fog_bank().density, w17.mist().density)
        self.assertGreater(sum(w17.smoke_haze().absorption),
                           sum(w17.fog_bank().absorption))

    def test_bad_values_raise(self):
        for kw in ({"density": -1}, {"anisotropy": 1.5},
                   {"noise_amount": 2}, {"steps": 2}, {"shadow_every": 0},
                   {"bounds": ((0, 0, 0), (0, 1, 1))},
                   {"color": (1, 1)}, {"color": (-1, 0, 0)},
                   {"height": -1}):
            with self.assertRaises(ValueError, msg=str(kw)):
                w17.Volume(**kw)

    def test_to_dict_roundtrip_shape(self):
        d = w17.Volume(density=0.07).to_dict()
        self.assertEqual(d["density"], 0.07)
        self.assertEqual(d["bounds"][0], [-8.0, -5.0, 0.0])
        self.assertEqual(w17.Volume(**{**d, "bounds": tuple(
            tuple(v) for v in d["bounds"])}).density, 0.07)


class PhaseTests(unittest.TestCase):
    def test_hg_integrates_to_one(self):
        for g in (-0.6, 0.0, 0.35, 0.7, 0.9):
            n = 4000
            total = 0.0
            for i in range(n):
                cos_t = -1.0 + 2.0 * (i + 0.5) / n
                total += w17.phase_hg(cos_t, g) * 2.0 * math.pi * (2.0 / n)
            self.assertAlmostEqual(total, 1.0, places=2, msg=f"g={g}")

    def test_forward_beats_back_for_fog_g(self):
        self.assertGreater(w17.phase_dual(0.95, 0.65),
                           5 * w17.phase_dual(-0.95, 0.65))
        self.assertAlmostEqual(w17.phase_hg(0.3, 0.0), 1.0 / (4 * math.pi))


class DensityTests(unittest.TestCase):
    def test_height_falloff_and_bounds(self):
        vol = w17.Volume(density=0.1, height=2.0, noise_amount=0.0,
                         bounds=((-5, -5, 0), (5, 5, 6)))
        low = w17.density_at(vol, (0, 0, 0.6))
        high = w17.density_at(vol, (0, 0, 3.6))
        self.assertGreater(low, high)
        self.assertAlmostEqual(high / low, math.exp(-3.0 / 2.0), places=6)
        self.assertEqual(w17.density_at(vol, (0, 0, 7)), 0.0)
        self.assertEqual(w17.density_at(vol, (9, 0, 1)), 0.0)
        self.assertEqual(w17.density_at(vol, (0, 0, 0)), 0.0)  # soft edge

    def test_uniform_height_and_noise_patchiness(self):
        vol = w17.Volume(density=0.1, height=0.0, noise_amount=0.0,
                         bounds=((-5, -5, 0), (5, 5, 6)))
        self.assertAlmostEqual(w17.density_at(vol, (0, 0, 1)),
                               w17.density_at(vol, (0, 0, 4)))
        noisy = vol.with_(noise_amount=0.8)
        samples = [w17.density_at(noisy, (x * 0.7, y * 0.9, 2.0))
                   for x in range(-4, 5) for y in range(-4, 5)]
        self.assertGreater(max(samples), 1.5 * min(samples))


class MarchCpuTests(unittest.TestCase):
    def _uniform(self, **kw):
        base = dict(density=0.1, height=0.0, noise_amount=0.0,
                    color=(1.0, 1.0, 1.0), absorption=(0.0, 0.0, 0.0),
                    ambient=(0.0, 0.0, 0.0),
                    bounds=((-5, -5, -5), (5, 5, 5)))
        base.update(kw)
        return w17.Volume(**base)

    def test_beer_lambert_transmittance(self):
        # Interior ray, away from soft edges: sigma_t = 0.1/m over 4 m.
        vol = self._uniform()
        out = w17.march_cpu(vol, (-2, 0, 0), (1, 0, 0), 4.0,
                            background=(1.0, 1.0, 1.0), steps=200)
        # Edge fade trims a little optical depth vs exp(-0.4)=0.670.
        self.assertGreater(out["transmittance"][0], 0.64)
        self.assertLess(out["transmittance"][0], 0.72)
        self.assertAlmostEqual(out["opacity"],
                               1.0 - out["transmittance"][0], places=9)

    def test_no_volume_no_change(self):
        vol = self._uniform(density=0.0)
        out = w17.march_cpu(vol, (0, -9, 1), (0, 1, 0), 20.0,
                            background=(0.2, 0.3, 0.4))
        self.assertEqual(out["color"], (0.2, 0.3, 0.4))
        self.assertEqual(out["opacity"], 0.0)

    def test_denser_scatters_more_and_hides_background(self):
        light = [{"direction": (0, 1, 0.3), "irradiance": (2.0, 1.6, 1.2)}]
        thin = w17.march_cpu(self._uniform(density=0.03), (0, -4, 0),
                             (0, 1, 0), 8.0, background=(0.1,) * 3,
                             lights=light, steps=96)
        thick = w17.march_cpu(self._uniform(density=0.25), (0, -4, 0),
                              (0, 1, 0), 8.0, background=(0.1,) * 3,
                              lights=light, steps=96)
        self.assertGreater(thick["scattering"][0], thin["scattering"][0])
        self.assertLess(thick["transmittance"][0], thin["transmittance"][0])

    def test_shadow_visibility_kills_shaft(self):
        base = {"direction": (0, 1, 0.2), "irradiance": (3.0, 3.0, 3.0)}
        lit = w17.march_cpu(self._uniform(), (0, -4, 0), (0, 1, 0), 8.0,
                            lights=[{**base, "visibility": 1.0}], steps=64)
        shadowed = w17.march_cpu(self._uniform(), (0, -4, 0), (0, 1, 0),
                                 8.0, lights=[{**base, "visibility": 0.0}],
                                 steps=64)
        self.assertGreater(lit["scattering"][0], 0.05)
        self.assertEqual(shadowed["scattering"], (0.0, 0.0, 0.0))

    def test_anisotropy_forward_brighter_toward_light(self):
        light = [{"direction": (0, 1, 0), "irradiance": (2.0, 2.0, 2.0)}]
        fwd = w17.march_cpu(self._uniform(anisotropy=0.7), (0, -4, 0),
                            (0, 1, 0), 8.0, lights=light, steps=64)
        back = w17.march_cpu(self._uniform(anisotropy=-0.5), (0, -4, 0),
                             (0, 1, 0), 8.0, lights=light, steps=64)
        self.assertGreater(fwd["scattering"][0], 2 * back["scattering"][0])

    def test_absorption_darkens(self):
        light = [{"direction": (0, 1, 0), "irradiance": (2.0, 2.0, 2.0)}]
        clear = w17.march_cpu(self._uniform(), (0, -4, 0), (0, 1, 0), 8.0,
                              background=(0.5,) * 3, lights=light, steps=64)
        sooty = w17.march_cpu(
            self._uniform(color=(0.4, 0.4, 0.4),
                          absorption=(0.6, 0.6, 0.6)),
            (0, -4, 0), (0, 1, 0), 8.0, background=(0.5,) * 3,
            lights=light, steps=64)
        self.assertLess(sooty["color"][0], clear["color"][0])


class PatchTests(unittest.TestCase):
    def test_surface_patch(self):
        frag = (SHADERS / "surface.frag").read_text()
        patched = w17.patch_volume_fragment(w16.patch_fragment(frag))
        self.assertIn("w17_march(radiance, eye, -v, eye_dist)", patched)
        self.assertIn("ashen_shadow_vis(i, type, p, l)", patched)
        self.assertIn("w17_density_at", patched)
        # Volume march happens before the stock tonemap.
        self.assertLess(patched.index("w17_march(radiance"),
                        patched.index("vec3 tonemapped"))
        with self.assertRaises(ValueError):
            w17.patch_volume_fragment(patched)          # double patch
        with self.assertRaises(ValueError):
            w17.patch_volume_fragment(frag)             # stock: no atlas vis

    def test_sky_patch(self):
        sky = (SHADERS / "sky.frag").read_text()
        patched = w17.patch_volume_sky(w16.patch_sky_fragment(sky))
        self.assertIn("w17_march(w17_rad, eye, ray, 60.0)", patched)
        self.assertIn("uniform vec3 eye;", patched)
        self.assertIn("ml_shadow_map", patched)
        with self.assertRaises(ValueError):
            w17.patch_volume_sky(sky)                   # not wave16-patched

    def test_area_light_packs_for_volume(self):
        lights = [
            w16.kelvin_light("area", kelvin=3200, power=260, at=(-5, 4, 5),
                             target=(0, 0, 1), size=(3.2, 1.8)),
            w16.kelvin_light("point", kelvin=6500, power=40, at=(4, -2, 3)),
        ]
        packed = multilight.pack_lights(lights)
        self.assertEqual(packed.count, 2)
        self.assertEqual(packed.params[0][0], 3.0)      # area type
        # radius = sqrt(area/pi): shader recovers area = pi r^2.
        self.assertAlmostEqual(math.pi * packed.pos_radius[0][3] ** 2,
                               3.2 * 1.8, places=5)

    def test_frame_memo_invalidation(self):
        class FakeRenderer:
            _frame_key = ("scene",)
            _frame_image = object()
        fake = FakeRenderer()
        w17._invalidate_frame_memo(fake)
        self.assertIsNone(fake._frame_key)
        self.assertIsNone(fake._frame_image)
        w17._invalidate_frame_memo(object())   # no memo attrs: no-op

    def test_no_plain_cache_refuses_plain_key(self):
        cache = w17._NoPlainCache({"key": 1, "plain": [True]})
        cache.pop("plain", None)
        cache["plain"] = [True, True]
        self.assertNotIn("plain", cache)
        cache["value"] = 2
        self.assertEqual(cache["value"], 2)

    def test_cheat_sheet_mentions_limits(self):
        sheet = w17.cheat_sheet()
        self.assertIn("set_volume(False)", sheet)
        self.assertIn("no volume self-shadow", sheet)


if __name__ == "__main__":
    unittest.main()
