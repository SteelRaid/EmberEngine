"""Tests for contrib/ashen_easy/sss_volume.py (wave9 SSS random walk +
Principled Volume). Run: python -m pytest this file, or plain python."""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sss_volume import (SSSParams, PrincipledVolume, SSS_PRESETS, VOLUME_PRESETS,
                        blackbody_rgb, burley_profile, dipole_profile,
                        fresnel_dielectric, henyey_greenstein, jade_sss,
                        marble_sss, principled_volume, random_walk_slab,
                        random_walk_sphere, sample_hg_direction, skin_sss,
                        sss_coefficients, wax_sss)


class TestPhaseFresnelBlackbody(unittest.TestCase):
    def test_hg_isotropic_and_forward_peak(self):
        self.assertAlmostEqual(henyey_greenstein(0.3, 0.0), 1 / (4 * math.pi))
        self.assertGreater(henyey_greenstein(1.0, 0.6),
                           10 * henyey_greenstein(-1.0, 0.6))
        self.assertGreater(henyey_greenstein(-1.0, -0.5),
                           henyey_greenstein(1.0, -0.5))

    def test_hg_integrates_to_one(self):
        for g in (-0.5, 0.0, 0.6, 0.9):
            n, total = 4000, 0.0
            for i in range(n):
                cos_t = -1 + 2 * (i + 0.5) / n
                total += henyey_greenstein(cos_t, g) * 2 * math.pi * 2 / n
            self.assertAlmostEqual(total, 1.0, delta=0.01)

    def test_hg_sampling_mean_cosine_is_g(self):
        rng = random.Random(7)
        for g in (0.0, 0.6):
            mean = sum(sample_hg_direction((0, 0, 1), g, rng)[2]
                       for _ in range(4000)) / 4000
            self.assertAlmostEqual(mean, g, delta=0.04)

    def test_fresnel_normal_and_tir(self):
        self.assertAlmostEqual(fresnel_dielectric(1.0, 1.0, 1.5), 0.04, places=6)
        self.assertEqual(fresnel_dielectric(0.1, 1.5, 1.0), 1.0)  # TIR
        self.assertGreater(fresnel_dielectric(0.05, 1.0, 1.5), 0.5)  # grazing

    def test_blackbody_hotter_is_bluer(self):
        cool, hot = blackbody_rgb(1800), blackbody_rgb(9000)
        self.assertEqual(cool[2], 0.0)
        self.assertGreater(hot[2], cool[2])
        self.assertAlmostEqual(max(hot), 1.0)


class TestSSSParams(unittest.TestCase):
    def test_validation(self):
        for kw in ({"albedo": (1.2, 0, 0)}, {"radius": (0, 1, 1)},
                   {"ior": 0.5}, {"anisotropy": 1.0}, {"scale": 0}):
            with self.assertRaises(ValueError):
                SSSParams(**kw)

    def test_dict_roundtrip_and_presets(self):
        for make in SSS_PRESETS.values():
            p = make()
            self.assertEqual(SSSParams.from_dict(p.to_dict()), p)

    def test_coefficients_red_travels_furthest_in_skin(self):
        sigma_s, sigma_a, sigma_t = sss_coefficients(skin_sss())
        self.assertLess(sigma_t[0], sigma_t[1])
        self.assertLess(sigma_t[1], sigma_t[2])
        for c in range(3):
            self.assertAlmostEqual(sigma_s[c] + sigma_a[c], sigma_t[c])

    def test_dipole_integral_recovers_albedo(self):
        p = skin_sss()
        total = [0.0] * 3
        n, r_max = 20000, 0.2
        for i in range(n):
            r = (i + 0.5) * r_max / n
            prof = dipole_profile(r, p)
            for c in range(3):
                total[c] += 2 * math.pi * r * prof[c] * r_max / n
        for c in range(3):
            self.assertAlmostEqual(total[c], p.albedo[c], delta=0.02)

    def test_burley_integrates_to_one_and_decays(self):
        p = wax_sss()
        total = [0.0] * 3
        n, r_max = 20000, 0.2
        for i in range(n):
            r = (i + 0.5) * r_max / n
            prof = burley_profile(r, p)
            for c in range(3):
                total[c] += 2 * math.pi * r * prof[c] * r_max / n
        for c in range(3):
            self.assertAlmostEqual(total[c], 1.0, delta=0.02)
        self.assertGreater(burley_profile(0.001, p)[0],
                           burley_profile(0.01, p)[0])


class TestRandomWalk(unittest.TestCase):
    def test_thick_slab_reflectance_matches_albedo(self):
        p = skin_sss()
        r = random_walk_slab(p, thickness=0.03, samples=1200, seed=3)
        for c in range(3):
            self.assertAlmostEqual(r.reflectance[c], p.albedo[c], delta=0.06)
        self.assertLess(r.transmittance[1], 0.01)
        self.assertLess(r.unresolved, 0.01)

    def test_energy_conservation(self):
        r = random_walk_slab(wax_sss(), thickness=0.003, samples=800, seed=1)
        for c in range(3):
            self.assertAlmostEqual(
                r.reflectance[c] + r.transmittance[c] + r.absorbed[c], 1.0)
            self.assertGreaterEqual(r.absorbed[c], -0.001)

    def test_thin_slab_transmits_red_most(self):
        # Backlit wax/ear: red glow through, blue blocked.
        r = random_walk_slab(wax_sss(), thickness=0.003, samples=1000, seed=1)
        self.assertGreater(r.transmittance[0], r.transmittance[1])
        self.assertGreater(r.transmittance[1], r.transmittance[2])
        self.assertGreater(r.transmittance[0], 0.5)

    def test_thicker_slab_transmits_less(self):
        thin = random_walk_slab(marble_sss(), thickness=0.002, samples=800, seed=5)
        thick = random_walk_slab(marble_sss(), thickness=0.03, samples=800, seed=5)
        self.assertGreater(thin.transmittance[0], thick.transmittance[0] + 0.2)
        self.assertGreater(thick.reflectance[0], thin.reflectance[0])

    def test_exit_radius_follows_channel_radius(self):
        r = random_walk_slab(skin_sss(), thickness=0.03, samples=1000, seed=2)
        self.assertGreater(r.mean_exit_radius[0], r.mean_exit_radius[1])
        self.assertGreater(r.mean_exit_radius[1], r.mean_exit_radius[2])
        r = random_walk_slab(jade_sss(), thickness=0.03, samples=1000, seed=2)
        self.assertGreater(r.mean_exit_radius[1], r.mean_exit_radius[0])

    def test_deterministic_seed(self):
        a = random_walk_slab(skin_sss(), thickness=0.01, samples=300, seed=9)
        b = random_walk_slab(skin_sss(), thickness=0.01, samples=300, seed=9)
        self.assertEqual(a.reflectance, b.reflectance)

    def test_sphere_marble(self):
        r = random_walk_sphere(marble_sss(), radius=0.02, samples=800, seed=4)
        self.assertGreater(r.reflectance[0], 0.7)
        self.assertGreater(r.transmittance[0], 0.02)  # some through-glow
        self.assertEqual(r.geometry, "sphere")

    def test_walk_validation(self):
        with self.assertRaises(ValueError):
            random_walk_slab(skin_sss(), thickness=0)
        with self.assertRaises(ValueError):
            random_walk_sphere(skin_sss(), radius=-1)


class TestPrincipledVolume(unittest.TestCase):
    def test_validation_and_presets(self):
        for kw in ({"density": -1}, {"anisotropy": 2}, {"color": (2, 0, 0)},
                   {"temperature": 10}):
            with self.assertRaises(ValueError):
                PrincipledVolume(**kw)
        with self.assertRaises(ValueError):
            principled_volume("lava")
        for name in VOLUME_PRESETS:
            v = principled_volume(name)
            self.assertEqual(PrincipledVolume.from_dict(v.to_dict()), v)
        self.assertEqual(principled_volume("cloud", density=2.0).density, 2.0)

    def test_coefficient_mapping(self):
        v = PrincipledVolume(color=(1, 0.5, 0), density=2.0,
                             absorption_color=(1, 0.5, 0))
        sigma_s, sigma_a, sigma_t = v.coefficients()
        self.assertEqual(sigma_s, (2.0, 1.0, 0.0))
        self.assertEqual(sigma_a, (0.0, 1.0, 2.0))  # white absorbs nothing
        self.assertEqual(v.albedo(), (1.0, 0.5, 0.0))

    def test_beer_lambert(self):
        v = PrincipledVolume(density=1.0)
        self.assertAlmostEqual(v.transmittance(1.0)[0], math.exp(-1))
        self.assertEqual(v.transmittance(0.0), (1.0, 1.0, 1.0))
        self.assertLess(v.transmittance(3.0)[0], v.transmittance(1.0)[0])

    def test_zero_density_is_background(self):
        v = PrincipledVolume(density=0.0, emission_strength=5.0,
                             emission_color=(1, 0, 0))
        r = v.march_homogeneous(5.0, background=(0.2, 0.4, 0.8),
                                ambient=(1, 1, 1))
        self.assertEqual(r.color, (0.2, 0.4, 0.8))
        self.assertEqual(r.opacity, 0.0)

    def test_homogeneous_matches_ray_quadrature(self):
        v = principled_volume("smoke")
        kw = dict(background=(0.2, 0.4, 0.8), ambient=(0.4, 0.4, 0.4),
                  light_color=(1.0, 0.9, 0.8), cos_light=0.5)
        exact = v.march_homogeneous(2.0, **kw)
        quad = v.march_ray((0, 0, 0), (0, 0, 1), 2.0, steps=200,
                           light_dir=(0, math.sqrt(0.75), 0.5), **{
                               k: val for k, val in kw.items()
                               if k != "cos_light"})
        for c in range(3):
            self.assertAlmostEqual(exact.color[c], quad.color[c], delta=0.01)
            self.assertAlmostEqual(exact.transmittance[c],
                                   quad.transmittance[c], delta=0.01)

    def test_anisotropy_forward_scatter_brighter_toward_light(self):
        v = principled_volume("cloud")  # g = 0.6
        toward = v.march_homogeneous(1.0, light_color=(1, 1, 1), cos_light=1.0)
        away = v.march_homogeneous(1.0, light_color=(1, 1, 1), cos_light=-1.0)
        self.assertGreater(toward.color[0], 3 * away.color[0])

    def test_emission_and_blackbody_add_light(self):
        dark = PrincipledVolume(density=1.0, color=(0, 0, 0),
                                absorption_color=(0, 0, 0))
        fire = principled_volume("fire")
        self.assertEqual(dark.march_homogeneous(1.0).color, (0.0, 0.0, 0.0))
        lit = fire.march_homogeneous(1.0)
        self.assertGreater(lit.color[0], lit.color[1])
        self.assertGreater(lit.color[1], lit.color[2])
        hotter = principled_volume("fire", temperature=4000.0)
        self.assertGreater(hotter.emission()[2], fire.emission()[2])

    def test_heterogeneous_density_and_shadow(self):
        v = principled_volume("cloud")
        empty = v.march_ray((0, 0, 0), (0, 0, 1), 2.0,
                            density_at=lambda p: 0.0, background=(0.1, 0.2, 0.3))
        self.assertEqual(empty.color, (0.1, 0.2, 0.3))
        kw = dict(ambient=(0, 0, 0), light_dir=(0, 0, 1),
                  light_color=(1, 1, 1), steps=60)
        lit = v.march_ray((0, 0, 0), (0, 0, 1), 2.0, **kw)
        shaded = v.march_ray((0, 0, 0), (0, 0, 1), 2.0,
                             shadow_at=lambda p: 0.0, **kw)
        self.assertGreater(lit.color[0], shaded.color[0] + 0.05)
        self.assertAlmostEqual(lit.transmittance[0],
                               shaded.transmittance[0], places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
