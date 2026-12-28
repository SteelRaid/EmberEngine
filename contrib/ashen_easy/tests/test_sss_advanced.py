"""Tests for contrib/ashen_easy/sss_advanced.py (advanced SSS).

Run: python -m pytest tests/test_sss_advanced.py, or plain python.
"""
import math
import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sss_advanced import (ADVANCED_PRESETS, QUALITY_TIERS, SSS_METHODS,
                          AdvancedSSSParams, advanced_sss, blend_params,
                          bssrdf, gather_irradiance, layered_profile,
                          recommend_method, separable_blur_rgb,
                          separable_kernel_1d, shade_sss, subfeature_count,
                          transmission_shade, walk_advanced)


class TestParams(unittest.TestCase):
    def test_validation(self):
        for kw in ({"albedo": (1.2, 0, 0)}, {"radius": (0, 1, 1)},
                   {"weight": 1.5}, {"ior": 0.5}, {"anisotropy": 1.0},
                   {"method": "path_trace"}, {"scale": 0}):
            with self.assertRaises(ValueError):
                AdvancedSSSParams(**kw)
        with self.assertRaises(ValueError):
            advanced_sss("lava")

    def test_presets_and_subfeatures(self):
        self.assertEqual(len(ADVANCED_PRESETS), 12)
        self.assertGreaterEqual(subfeature_count(), 30)
        for name in ADVANCED_PRESETS:
            p = advanced_sss(name)
            self.assertEqual(AdvancedSSSParams.from_dict(p.to_dict()), p)

    def test_weight_base_blend_and_radius_mm(self):
        p = AdvancedSSSParams(albedo=(1, 0, 0), base_color=(0, 0, 1),
                              weight=0.25)
        self.assertEqual(p.effective_albedo(), (0.25, 0.0, 0.75))
        q = advanced_sss("skin").with_radius_mm((2.0, 1.0, 0.5))
        self.assertEqual(q.radius, (0.002, 0.001, 0.0005))
        self.assertEqual(replace(q, scale=2.0).effective_radius()[0], 0.004)

    def test_json_blender_rust_roundtrips(self):
        p = advanced_sss("jade", anisotropy=0.3, weight=0.8,
                         method="random_walk_fixed_radius")
        self.assertEqual(AdvancedSSSParams.from_json(p.to_json()), p)
        b = p.to_blender_principled()
        self.assertEqual(b["subsurface_method"], "RANDOM_WALK_FIXED_RADIUS")
        self.assertEqual(b["Subsurface Anisotropy"], 0.3)
        back = AdvancedSSSParams.from_blender_principled(b)
        self.assertEqual(back.method, p.method)
        self.assertEqual(back.radius, p.radius)
        with self.assertRaises(ValueError):
            AdvancedSSSParams.from_blender_principled(
                {"subsurface_method": "NOPE"})
        rust = p.to_rust("JADE")
        self.assertIn("AdvancedSss", rust)
        self.assertIn("random_walk_fixed_radius", rust)

    def test_coefficient_report(self):
        rep = advanced_sss("milk").coefficient_report()  # g=0.6
        self.assertEqual(len(rep["channels"]), 3)
        ch = rep["channels"][0]
        # Forward anisotropy: transport mfp longer than raw mfp.
        self.assertGreater(ch["transport_mfp_m"], ch["mean_free_path_m"])
        self.assertGreater(ch["diffusion_length_m"], 0)
        fixed = advanced_sss("wax", method="random_walk_fixed_radius")
        ss, sa, st = fixed.coefficients()
        for c in range(3):  # mean free path is exactly radius
            self.assertAlmostEqual(1.0 / st[c], fixed.effective_radius()[c])
            self.assertAlmostEqual(ss[c] / st[c], fixed.albedo[c])


class TestProfiles(unittest.TestCase):
    def test_all_methods_profile_integrates_to_albedo(self):
        for method in SSS_METHODS:
            p = advanced_sss("wax", method=method)
            integral = p.profile_integral()
            for c in range(3):
                self.assertAlmostEqual(integral[c], p.albedo[c], delta=0.03,
                                       msg=method)
            self.assertTrue(p.energy_check()["energy_ok"])

    def test_profile_decays_and_red_wider(self):
        p = advanced_sss("skin")
        self.assertGreater(p.profile(0.0002)[0], p.profile(0.005)[0])
        mean = p.mean_exit_radius()
        self.assertGreater(mean[0], mean[1])
        self.assertGreater(mean[1], mean[2])

    def test_exit_cdf_quantile_sampling(self):
        p = advanced_sss("skin", method="burley")
        self.assertEqual(p.exit_cdf(0.0), 0.0)
        self.assertGreater(p.exit_cdf(0.05), 0.95)
        q50, q90 = p.exit_quantile(0.5), p.exit_quantile(0.9)
        self.assertLess(q50, q90)
        self.assertAlmostEqual(p.exit_cdf(q50), 0.5, delta=0.05)
        rng = random.Random(4)
        radii = []
        for _ in range(12):
            (x, y), pdf = p.sample_exit_offset(rng, channel=0)
            self.assertGreater(pdf, 0)
            radii.append(math.hypot(x, y))
        self.assertTrue(all(r >= 0 for r in radii))

    def test_layered_and_blend(self):
        a, b = advanced_sss("skin"), advanced_sss("wax")
        prof = layered_profile(0.001, [(a, 0.5), (b, 0.5)])
        expect = tuple(0.5 * a.profile(0.001)[c] + 0.5 * b.profile(0.001)[c]
                       for c in range(3))
        self.assertEqual(prof, expect)
        with self.assertRaises(ValueError):
            layered_profile(0.001, [])
        mid = blend_params(a, b, 0.5)
        self.assertAlmostEqual(mid.radius[0],
                               math.sqrt(a.radius[0] * b.radius[0]))
        self.assertEqual(blend_params(a, b, 0.0).albedo, a.albedo)
        with self.assertRaises(ValueError):
            blend_params(a, replace(b, method="burley"), 0.5)


class TestWalkAndApprox(unittest.TestCase):
    def test_walk_energy_and_thick_albedo(self):
        p = advanced_sss("skin")
        r = walk_advanced(p, thickness=0.03, samples=900, seed=3)
        for c in range(3):
            self.assertAlmostEqual(
                r.reflectance[c] + r.transmittance[c] + r.absorbed[c], 1.0)
            self.assertAlmostEqual(r.reflectance[c], p.albedo[c], delta=0.07)
        self.assertLess(r.unresolved, 0.01)
        self.assertGreater(r.mean_exit_radius[0], r.mean_exit_radius[2])

    def test_fixed_radius_reflects_below_albedo(self):
        # Fixed radius: single-scatter albedo = artist albedo, so Fresnel
        # trapping keeps thick reflectance well below albedo (unlike RW).
        fixed = advanced_sss("wax", method="random_walk_fixed_radius")
        r = walk_advanced(fixed, thickness=0.05, samples=900, seed=1)
        self.assertLess(r.reflectance[0], 0.55)
        approx_r, _ = fixed.approx_reflectance_transmittance(0.05)
        self.assertAlmostEqual(approx_r[0], r.reflectance[0], delta=0.08)

    def test_oblique_entry_reflects_more(self):
        p = advanced_sss("skin")
        normal = walk_advanced(p, thickness=0.01, samples=700, seed=1)
        grazing = walk_advanced(p, thickness=0.01, samples=700, seed=1,
                                incidence_deg=80.0)
        self.assertGreater(grazing.reflectance[0], normal.reflectance[0] + 0.05)
        with self.assertRaises(ValueError):
            walk_advanced(p, incidence_deg=95.0)

    def test_anisotropy_bounces_grow_transport_stable(self):
        base = advanced_sss("marble")
        iso = walk_advanced(base, thickness=0.01, samples=700, seed=2)
        fwd = walk_advanced(replace(base, anisotropy=0.8), thickness=0.01,
                            samples=700, seed=2)
        self.assertGreater(fwd.mean_bounces, 2.0 * iso.mean_bounces)
        # Similarity relation: reflectance roughly g-invariant.
        self.assertAlmostEqual(fwd.reflectance[0], iso.reflectance[0],
                               delta=0.12)

    def test_approx_limits_and_accuracy(self):
        p = advanced_sss("wax")
        r0, t0 = p.approx_reflectance_transmittance(0.0)
        self.assertLess(r0[0], 0.05)          # just entry Fresnel
        self.assertGreater(t0[0], 0.9)
        r_thick, t_thick = p.approx_reflectance_transmittance(0.2)
        self.assertAlmostEqual(r_thick[0], p.albedo[0], delta=0.02)
        self.assertLess(t_thick[0], 0.01)
        # Approx vs walk on a mid slab: honest diffusion-approx error.
        ar, at = p.approx_reflectance_transmittance(0.004)
        w = walk_advanced(p, thickness=0.004, samples=1000, seed=5)
        for c in range(3):
            self.assertAlmostEqual(ar[c], w.reflectance[c], delta=0.15)
            self.assertAlmostEqual(at[c], w.transmittance[c], delta=0.15)
            self.assertLessEqual(ar[c] + at[c], 1.0 + 1e-9)

    def test_radius_sweep_monotonic(self):
        rows = advanced_sss("skin").sweep_radius(thickness=0.004)
        trans = [row["transmittance"][0] for row in rows]
        self.assertEqual(trans, sorted(trans))  # bigger radius, more glow
        exits = [row["mean_exit_radius_m"][0] for row in rows]
        self.assertEqual(exits, sorted(exits))

    def test_anisotropy_sweep(self):
        rows = advanced_sss("milk").sweep_anisotropy(thickness=0.001)
        self.assertGreater(rows[-1]["hg_forward"], rows[0]["hg_forward"])
        self.assertGreater(rows[-1]["relative_bounces"],
                           rows[0]["relative_bounces"])
        self.assertGreater(rows[-1]["transmittance"][0],
                           rows[0]["transmittance"][0])


class TestShading(unittest.TestCase):
    def test_bssrdf_fresnel_and_decay(self):
        p = advanced_sss("skin")
        near = bssrdf(p, 0.0005)
        far = bssrdf(p, 0.01)
        grazing = bssrdf(p, 0.0005, cos_i=0.05, cos_o=0.05)
        self.assertGreater(near[0], far[0])
        self.assertLess(grazing[0], near[0])  # Fresnel blocks entry/exit

    def test_gather_irradiance(self):
        p = advanced_sss("marble")
        one = gather_irradiance(p, [(0.001, (1, 1, 1), 1e-4)])
        two = gather_irradiance(p, [(0.001, (1, 1, 1), 1e-4),
                                    ((0.002, 0.0), (1, 1, 1), 1e-4)])
        self.assertGreater(two[0], one[0])
        self.assertEqual(gather_irradiance(p, []), (0.0, 0.0, 0.0))

    def test_backlit_transmission_anisotropy(self):
        # Light behind (-Z toward light), viewer at +Z: wax glows red.
        wax = advanced_sss("wax")
        glow = transmission_shade((0, 0, 1), (0, 0, 1), (0, 0, -1), wax,
                                  thickness=0.003)
        self.assertGreater(glow[0], glow[1])
        self.assertGreater(glow[1], glow[2])
        front = transmission_shade((0, 0, 1), (0, 0, 1), (0, 0, 1), wax,
                                   thickness=0.003)
        self.assertEqual(front, (0.0, 0.0, 0.0))
        fwd = transmission_shade((0, 0, 1), (0, 0, 1), (0, 0, -1),
                                 replace(wax, anisotropy=0.7), thickness=0.003)
        back = transmission_shade((0, 0, 1), (0, 0, 1), (0, 0, -1),
                                  replace(wax, anisotropy=-0.7), thickness=0.003)
        self.assertGreater(fwd[0], 2.0 * back[0])

    def test_shade_sss_wrap_gain_at_terminator(self):
        p = advanced_sss("skin")
        # Light just past terminator: plain Lambert = 0, SSS still gains.
        term = shade_sss((0, 0, 1), (0, 0, 1), (0.99, 0, -0.14), p,
                         thickness=0.01)
        self.assertGreater(term[0], 0.0)
        self.assertGreater(term[0], term[2])  # red wraps widest
        self.assertEqual(shade_sss((0, 0, 1), (0, 0, 1), (0, 0, 1),
                                   replace(p, weight=0.0)), (0.0, 0.0, 0.0))

    def test_params_at_fields(self):
        p = advanced_sss("skin")
        q = p.params_at((0.1, 0, 0), radius_field=lambda pt: 2.0,
                        albedo_field=lambda pt: (0.5, 1.0, 1.0))
        self.assertEqual(q.radius[0], 2.0 * p.radius[0])
        self.assertAlmostEqual(q.albedo[0], 0.5 * p.albedo[0])
        with self.assertRaises(ValueError):
            p.params_at((0, 0, 0), radius_field=lambda pt: -1.0)


class TestSeparableAndQuality(unittest.TestCase):
    def test_kernel_normalized_red_wider(self):
        kernel = separable_kernel_1d(advanced_sss("skin"),
                                     radius_px=(8.0, 4.0, 2.0), taps=17)
        self.assertEqual(len(kernel), 17)
        for c in range(3):
            self.assertAlmostEqual(sum(row[c] for row in kernel), 1.0)
        # Wider red kernel: less weight at centre, more at the edge.
        self.assertLess(kernel[8][0], kernel[8][2])
        self.assertGreater(kernel[0][0], kernel[0][2])
        with self.assertRaises(ValueError):
            separable_kernel_1d(advanced_sss("skin"), taps=16)

    def test_blur_spreads_and_conserves(self):
        img = [[(0.0, 0.0, 0.0)] * 15 for _ in range(15)]
        img[7][7] = (1.0, 1.0, 1.0)
        blurred = separable_blur_rgb(img, advanced_sss("skin"),
                                     radius_px=(4.0, 2.0, 1.0), taps=9)
        self.assertLess(blurred[7][7][0], 1.0)
        spread = [sum(abs(x - 7) * blurred[7][x][c] for x in range(15))
                  / sum(blurred[7][x][c] for x in range(15)) for c in range(3)]
        self.assertGreater(spread[0], spread[2])  # red spreads wider
        total = sum(px[0] for row in blurred for px in row)
        self.assertAlmostEqual(total, 1.0, delta=0.05)

    def test_quality_and_recommendation(self):
        self.assertEqual(QUALITY_TIERS["draft"]["method"], "separable")
        self.assertGreater(QUALITY_TIERS["hero"]["samples"],
                           QUALITY_TIERS["final"]["samples"])
        self.assertEqual(recommend_method(0.001, 0.004)["method"],
                         "random_walk")
        self.assertEqual(recommend_method(0.05, 0.002)["method"], "burley")
        self.assertEqual(recommend_method(0.01, 0.002, realtime=True)["method"],
                         "separable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
