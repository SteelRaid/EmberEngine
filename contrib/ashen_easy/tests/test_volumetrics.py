"""Tests for contrib/ashen_easy/volumetrics.py.

Run: python -m pytest this file, or plain: python this file (unittest).
Imports the module directly (no shared __init__), matching how agents use it.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import volumetrics as V


def phase_integral(func, n=4001):
    """Integrate p(cos) over the sphere: 2 pi * int p(mu) dmu (Simpson)."""
    total = 0.0
    for i in range(n):
        mu = -1.0 + 2.0 * i / (n - 1)
        w = 1.0 if i in (0, n - 1) else (4.0 if i % 2 else 2.0)
        total += w * func(mu)
    return 2.0 * math.pi * total * (2.0 / (n - 1)) / 3.0


class TestPhase(unittest.TestCase):
    def test_isotropic(self):
        self.assertAlmostEqual(V.phase_hg(0.3, 0.0), 1.0 / (4 * math.pi))
        self.assertAlmostEqual(V.phase_isotropic(), 1.0 / (4 * math.pi))

    def test_hg_normalized(self):
        for g in (-0.7, -0.3, 0.0, 0.45, 0.85):
            self.assertAlmostEqual(
                phase_integral(lambda mu, g=g: V.phase_hg(mu, g)), 1.0,
                delta=0.01, msg=f"g={g}")

    def test_dual_normalized_and_two_lobes(self):
        integral = phase_integral(lambda mu: V.phase_dual(mu, 0.8, -0.5, 0.3))
        self.assertAlmostEqual(integral, 1.0, delta=0.01)
        # Forward peak and a real back lobe (above the side value).
        self.assertGreater(V.phase_dual(1.0, 0.8, -0.5, 0.3),
                           V.phase_dual(0.0, 0.8, -0.5, 0.3))
        self.assertGreater(V.phase_dual(-1.0, 0.8, -0.5, 0.3),
                           V.phase_dual(0.0, 0.8, -0.5, 0.3))

    def test_forward_vs_back(self):
        self.assertGreater(V.phase_hg(1.0, 0.6), V.phase_hg(-1.0, 0.6))
        self.assertGreater(V.phase_hg(-1.0, -0.6), V.phase_hg(1.0, -0.6))

    def test_validation(self):
        with self.assertRaises(ValueError):
            V.phase_hg(1.5, 0.0)
        with self.assertRaises(ValueError):
            V.phase_hg(0.0, 1.0)
        with self.assertRaises(ValueError):
            V.phase_dual(0.0, back_weight=1.5)


class TestBlackbodyEmission(unittest.TestCase):
    def test_cold_emits_nothing(self):
        self.assertEqual(V.blackbody_emission(293.15, 3.0), (0.0, 0.0, 0.0))
        self.assertEqual(V.blackbody_emission(699.0, 3.0), (0.0, 0.0, 0.0))

    def test_hotter_is_brighter_and_bluer(self):
        cool = V.blackbody_emission(1000.0, 1.0)
        hot = V.blackbody_emission(2200.0, 1.0)
        self.assertGreater(sum(hot), sum(cool) * 3)
        # Blue/red ratio rises with temperature.
        self.assertGreater(hot[2] / hot[0], cool[2] / max(cool[0], 1e-9))
        self.assertGreater(cool[0], cool[2])          # dull red first

    def test_color_normalized(self):
        color = V.blackbody_color(1800.0)
        self.assertAlmostEqual(max(color), 1.0)
        self.assertTrue(all(0.0 <= c <= 1.0 for c in color))


class TestMaterial(unittest.TestCase):
    def test_coefficients_cycles_mapping(self):
        m = V.VolumeMaterial(color=(0.5, 0.25, 1.0), density=2.0,
                             absorption_color=(0.75, 1.0, 0.5))
        sigma_s, sigma_a, sigma_t = m.coefficients(1.0)
        self.assertEqual(sigma_s, (1.0, 0.5, 2.0))
        self.assertEqual(sigma_a, (0.5, 0.0, 1.0))
        self.assertEqual(sigma_t, (1.5, 0.5, 3.0))
        self.assertAlmostEqual(m.albedo()[1], 1.0)

    def test_density_remap(self):
        m = V.VolumeMaterial(density=2.0, density_power=2.0, density_offset=0.5)
        self.assertEqual(m.remap_density(0.4), 0.0)
        self.assertAlmostEqual(m.remap_density(1.5), 2.0)

    def test_emission_scales_with_density_and_temperature(self):
        m = V.fire_material()
        cold = m.emission(1.0, 300.0)
        hot = m.emission(1.0, 1700.0)
        denser = m.emission(2.0, 1700.0)
        self.assertEqual(cold, (0.0, 0.0, 0.0))
        self.assertGreater(hot[0], 0.5)
        self.assertAlmostEqual(denser[0], 2 * hot[0])

    def test_presets_and_roundtrip(self):
        for name in ("smoke", "fire", "fog", "cloud"):
            m = V.make_material(name)
            self.assertEqual(V.VolumeMaterial.from_dict(m.to_dict()), m)
        self.assertGreater(V.fog_material().anisotropy,
                           V.smoke_material().anisotropy)
        self.assertGreater(V.fire_material().blackbody_intensity, 0)
        with self.assertRaises(ValueError):
            V.make_material("lava")
        with self.assertRaises(ValueError):
            V.VolumeMaterial(anisotropy=2.0)
        with self.assertRaises(ValueError):
            V.VolumeMaterial(color=(2, 0, 0))


class TestFields(unittest.TestCase):
    def test_fog_falls_off_with_height_and_drifts(self):
        fog = V.fog_field(density=1.0, height=1.2, patchiness=0.0, time=0.0)
        low, _ = fog.sample_one((0, 2, 0.2))
        high, _ = fog.sample_one((0, 2, 3.5))
        self.assertGreater(low, high * 5)
        patchy_a = V.fog_field(patchiness=0.8, time=0.0, seed=3)
        patchy_b = V.fog_field(patchiness=0.8, time=4.0, seed=3)
        self.assertNotAlmostEqual(patchy_a.sample_one((1, 3, 0.5))[0],
                                  patchy_b.sample_one((1, 3, 0.5))[0], places=3)

    def test_smoke_plume_shape_and_cooling(self):
        smoke = V.smoke_field(height=5.0, radius=0.5, time=0.4)
        axis_low, temp_low = smoke.sample_one((0, 0, 0.5))
        far, _ = smoke.sample_one((3.5, 0, 0.5))
        _, temp_high = smoke.sample_one((0.6, 0, 4.2))
        self.assertGreater(axis_low, 0.2)
        self.assertEqual(far, 0.0)
        self.assertGreater(temp_low, temp_high)
        stats = smoke.stats()
        self.assertGreater(stats["max_density"], 0.5)
        self.assertGreater(stats["filled_fraction"], 0.01)

    def test_fire_hot_core_cool_soot(self):
        fire = V.fire_field(height=2.0, radius=0.6, time=0.3)
        core_d, core_t = fire.sample_one((0, 0, 0.35))
        tip_d, tip_t = fire.sample_one((0, 0, 1.9))
        soot_d, soot_t = fire.sample_one((0.1, 0, 3.6))
        self.assertGreater(core_d, 0.3)
        self.assertGreater(core_t, 1100.0)
        self.assertLess(tip_t, core_t)
        self.assertGreater(soot_d, 0.0)       # smoke continues above flame
        self.assertLess(soot_t, 700.0)        # ...but no longer glows

    def test_fields_deterministic_in_time(self):
        a = V.fire_field(time=0.7, seed=5)
        b = V.fire_field(time=0.7, seed=5)
        c = V.fire_field(time=0.9, seed=5)
        self.assertEqual(a.sample_one((0.1, 0, 0.8)), b.sample_one((0.1, 0, 0.8)))
        self.assertNotEqual(a.sample_one((0.1, 0, 0.8))[0],
                            c.sample_one((0.1, 0, 0.8))[0])

    def test_grid_bake_and_flat_adapter(self):
        sphere = V.SphereField(center=(0, 0, 1), radius=1.0, density=2.0,
                               temperature=900.0)
        grid = V.bake_field(sphere, resolution=(25, 25, 25))
        center_d, center_t = grid.sample_one((0, 0, 1))
        self.assertAlmostEqual(center_d, 2.0, delta=0.05)
        self.assertAlmostEqual(center_t, 900.0, delta=5.0)
        self.assertEqual(grid.sample_one((5, 5, 5))[0], 0.0)
        flat = V.GridField.from_flat([1.0] * 27, (3, 3, 3), (2, 2, 2),
                                     origin=(-1, -1, 0), temperature=[500.0] * 27)
        self.assertAlmostEqual(flat.sample_one((0, 0, 1))[0], 1.0)
        self.assertAlmostEqual(flat.sample_one((0, 0, 1))[1], 500.0)
        with self.assertRaises(ValueError):
            V.GridField.from_flat([1.0] * 5, (3, 3, 3), (2, 2, 2))

    def test_composite_sums_density_weighted_temperature(self):
        comp = V.CompositeField([
            V.SphereField(center=(0, 0, 1), radius=1, density=1.0,
                          temperature=1000.0),
            V.SphereField(center=(0, 0, 1), radius=1, density=3.0,
                          temperature=400.0)])
        density, temperature = comp.sample_one((0, 0, 1))
        self.assertAlmostEqual(density, 4.0, delta=0.01)
        # Density-weighted, pulled toward ambient by the soft edge falloff=1
        # at centre: (1000 + 3*400)/4 = 550.
        self.assertAlmostEqual(temperature, 550.0, delta=1.0)
        with self.assertRaises(ValueError):
            V.CompositeField([])


class TestMarchRay(unittest.TestCase):
    def setUp(self):
        self.box = V.UniformField(bounds=((-1, -1, 0), (1, 1, 2)), density=1.0)

    def test_beer_lambert_uniform(self):
        m = V.VolumeMaterial(color=(0.6, 0.6, 0.6), density=0.8,
                             absorption_color=(0.5, 0.5, 0.5))
        result = V.march_ray(self.box, m, (0, -3, 1), (0, 1, 0), 5.0,
                             background=(1, 1, 1), steps=200, shadow_steps=0)
        sigma_t = m.coefficients(1.0)[2][0]
        expected = math.exp(-sigma_t * 2.0)     # 2 m of box on the ray
        self.assertAlmostEqual(result.transmittance[0], expected, delta=0.01)
        self.assertAlmostEqual(result.opacity, 1 - expected, delta=0.01)

    def test_emission_only_analytic(self):
        m = V.VolumeMaterial(color=(0, 0, 0), density=1.0,
                             absorption_color=(0.5, 0.5, 0.5),
                             emission_color=(1.0, 0.4, 0.1),
                             emission_strength=2.0)
        result = V.march_ray(self.box, m, (0, -3, 1), (0, 1, 0), 5.0,
                             steps=200, shadow_steps=0)
        sigma_t = 0.5
        expected_r = 2.0 / sigma_t * (1 - math.exp(-sigma_t * 2.0))
        self.assertAlmostEqual(result.emission[0], expected_r, delta=0.02)
        self.assertAlmostEqual(result.color[0], expected_r, delta=0.02)
        self.assertEqual(result.scattering, (0.0, 0.0, 0.0))

    def test_density_scale_monotonic_opacity(self):
        opacities = []
        for density in (0.2, 0.6, 1.8):
            m = V.smoke_material(density=density)
            opacities.append(V.march_ray(
                self.box, m, (0, -3, 1), (0, 1, 0), 5.0,
                ambient=(0.3, 0.3, 0.3), steps=64, shadow_steps=0).opacity)
        self.assertLess(opacities[0], opacities[1])
        self.assertLess(opacities[1], opacities[2])

    def test_forward_scattering_brighter_toward_sun(self):
        # Looking toward the sun (forward) vs away (back) through fog.
        fog_box = V.UniformField(bounds=((-4, -4, 0), (4, 4, 4)), density=0.7)
        m = V.fog_material(density=0.5)
        toward = V.march_ray(fog_box, m, (0, -6, 2), (0, 1, 0), 12.0,
                             sun_dir=(0, 1, 0.15), sun_color=(1, 1, 1),
                             steps=80, shadow_steps=0)
        away = V.march_ray(fog_box, m, (0, -6, 2), (0, 1, 0), 12.0,
                           sun_dir=(0, -1, 0.15), sun_color=(1, 1, 1),
                           steps=80, shadow_steps=0)
        self.assertGreater(sum(toward.scattering), sum(away.scattering) * 1.5)

    def test_self_shadowing_darkens_interior(self):
        dense = V.SphereField(center=(0, 0, 1.5), radius=1.6, density=2.2)
        m = V.smoke_material(density=1.4)
        lit = V.march_ray(dense, m, (0, -5, 1.5), (0, 1, 0), 10.0,
                          sun_dir=(0, 1, 0.2), sun_color=(1, 1, 1),
                          steps=64, shadow_steps=0)
        shadowed = V.march_ray(dense, m, (0, -5, 1.5), (0, 1, 0), 10.0,
                               sun_dir=(0, 1, 0.2), sun_color=(1, 1, 1),
                               steps=64, shadow_steps=16)
        self.assertLess(sum(shadowed.scattering), sum(lit.scattering))

    def test_aovs_sum_to_color_minus_background(self):
        fire = V.fire_field(time=0.2)
        result = V.march_ray(fire, V.fire_material(), (0, -5, 1.2), (0, 1, 0.05),
                             10.0, background=(0.1, 0.12, 0.2),
                             ambient=(0.15, 0.17, 0.22),
                             sun_dir=(-0.4, 0.6, 0.4), sun_color=(0.8, 0.6, 0.4),
                             steps=96, shadow_steps=8)
        for c in range(3):
            rebuilt = (0.1, 0.12, 0.2)[c] * result.transmittance[c] \
                + result.emission[c] + result.scattering[c]
            self.assertAlmostEqual(result.color[c], rebuilt, places=9)
        self.assertGreater(result.emission[0], 0.05)   # flame glows
        self.assertGreater(result.emission[0], result.emission[2])

    def test_empty_ray_untouched(self):
        result = V.march_ray(self.box, V.smoke_material(), (5, -3, 1),
                             (0, 1, 0), 5.0, background=(0.2, 0.3, 0.4))
        self.assertEqual(result.color, (0.2, 0.3, 0.4))
        self.assertEqual(result.opacity, 0.0)


class TestRender(unittest.TestCase):
    def test_render_fire_smoke_fog_small(self):
        cases = [
            (V.fire_field(time=0.3), V.fire_material(),
             V.Camera((0, -6, 2.0), (0, 0, 1.4))),
            (V.smoke_field(time=0.3), V.smoke_material(),
             V.Camera((0, -8, 2.6), (0.4, 0, 2.4))),
            (V.fog_field(time=0.3), V.fog_material(),
             V.Camera((0, -7, 2.2), (0, 4, 1.0))),
        ]
        for field, material, camera in cases:
            result = V.render(field, material, camera, width=64, height=80,
                              steps=32, shadow_steps=6,
                              bake_resolution=(32, 32, 40))
            self.assertEqual(result.image.shape, (80, 64, 3))
            self.assertTrue((result.image >= 0).all())
            self.assertTrue((result.transmittance >= 0).all())
            self.assertTrue((result.transmittance <= 1.0001).all())
            self.assertGreater(result.stats["mean_opacity"], 0.02)
            uint8 = result.to_uint8()
            self.assertEqual(uint8.shape, (80, 64, 3))
            self.assertEqual(uint8.dtype.name, "uint8")

    def test_render_fire_emission_aov_and_determinism(self):
        kwargs = dict(width=48, height=60, steps=32, shadow_steps=6,
                      bake_resolution=(32, 32, 40))
        camera = V.Camera((0, -6, 2.0), (0, 0, 1.4))
        a = V.render(V.fire_field(time=0.3), V.fire_material(), camera, **kwargs)
        b = V.render(V.fire_field(time=0.3), V.fire_material(), camera, **kwargs)
        self.assertGreater(a.stats["max_emission"], 0.2)
        self.assertTrue((a.image == b.image).all())

    def test_occluder_blocks_volume_behind_it(self):
        fog = V.fog_field(bounds=((-8, 0, 0), (8, 14, 6)), density=1.2,
                          height=3.0, patchiness=0.0)
        camera = V.Camera((0, -6, 1.6), (0, 4, 1.2))
        open_result = V.render(fog, V.fog_material(), camera, width=48,
                               height=48, steps=32, shadow_steps=0,
                               bake_resolution=(24, 24, 24))
        blocked = V.render(fog, V.fog_material(), camera, width=48, height=48,
                           steps=32, shadow_steps=0,
                           bake_resolution=(24, 24, 24),
                           occluders=[V.Sphere((0, -2, 1.4), 1.6,
                                               color=(0.05, 0.05, 0.05))])
        # Centre pixel: dark sphere in front of fog -> much less fog light,
        # higher transmittance (less volume marched).
        self.assertLess(blocked.image[24, 24].mean(),
                        open_result.image[24, 24].mean())
        self.assertGreater(blocked.transmittance[24, 24].mean(),
                           open_result.transmittance[24, 24].mean())

    def test_render_validation(self):
        with self.assertRaises(ValueError):
            V.render(V.fog_field(), V.fog_material(), V.Camera(),
                     width=4, height=40)
        with self.assertRaises(ValueError):
            V.Camera(fov_deg=200)
        with self.assertRaises(ValueError):
            V.Sphere((0, 0, 0), -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
