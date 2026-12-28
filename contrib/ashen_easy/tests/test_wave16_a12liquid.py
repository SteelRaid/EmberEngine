"""Wave16 A12 liquid refraction tests.

Snell/Fresnel/Beer-Lambert against analytic values, thickness /
pressure / viscosity parameter effects (including the honest
negligible-at-ambient pressure->IOR), depth guard, on/off identity,
and the solver mapping.  Run:
    python3 -m unittest tests.test_wave16_a12liquid
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from liquid import dam_break
from pbr_raster import Camera, sphere
from wave16_a12liquid import (
    LiquidRefractionParams, apply_wave16_refraction, beer_lambert,
    fresnel_dielectric, hydrostatic_pressure, make_wave16_liquid,
    particle_pressure, rasterize_wave16_liquid, snell_refract)

CAM = Camera(position=(0, 0.6, 4.2), look_at=(0, 0.45, 0), fov_deg=42)


def stripe_bg(width=320, height=180):
    """HDR background: vertical stripes (bend is measurable) at
    depth 6, plus a foreground block at depth 2 in the left third."""
    hdr = np.zeros((height, width, 3))
    xs = np.arange(width)
    stripe = ((xs // 16) % 2).astype(float)
    hdr[:, :, 0] = 0.15 + 0.85 * stripe[None, :]
    hdr[:, :, 1] = 0.25 + 0.55 * (1 - stripe)[None, :]
    hdr[:, :, 2] = 0.35
    depth = np.full((height, width), 6.0)
    hdr[:, :width // 3] = (0.9, 0.2, 0.1)       # foreground block
    depth[:, :width // 3] = 2.0
    return hdr, depth


def sphere_buffers(width=320, height=180, radius=0.55):
    mesh = sphere(radius, segments=48, rings=32)
    pos = mesh.positions + np.array([0.25, 0.45, 0.0])
    return rasterize_wave16_liquid(pos, mesh.normals, mesh.indices,
                                   CAM, width, height)


class TestPhysics(unittest.TestCase):
    def test_snell_analytic(self):
        # 45 deg incidence air->water: sin_t = sin45/1.333
        incident = np.array([[math.sin(math.radians(45)), 0,
                              -math.cos(math.radians(45))]])
        normal = np.array([[0.0, 0.0, 1.0]])
        direction, tir = snell_refract(incident, normal, 1 / 1.333)
        expected = math.degrees(math.asin(
            math.sin(math.radians(45)) / 1.333))
        got = math.degrees(math.asin(abs(direction[0, 0])))
        self.assertAlmostEqual(got, expected, places=6)
        self.assertFalse(bool(tir[0]))
        self.assertAlmostEqual(float(np.linalg.norm(direction[0])),
                               1.0, places=9)

    def test_snell_tir_returns_reflection(self):
        # water->air beyond critical angle asin(1/1.333)=48.6 deg
        incident = np.array([[math.sin(math.radians(60)), 0,
                              -math.cos(math.radians(60))]])
        direction, tir = snell_refract(
            incident, np.array([[0.0, 0.0, 1.0]]), 1.333)
        self.assertTrue(bool(tir[0]))
        self.assertGreater(direction[0, 2], 0)   # reflected back

    def test_fresnel_water_normal_and_grazing(self):
        f0 = float(fresnel_dielectric(1.0, 1.333))
        self.assertAlmostEqual(f0, ((0.333) / 2.333) ** 2, places=9)
        self.assertAlmostEqual(f0, 0.0204, places=3)
        self.assertGreater(float(fresnel_dielectric(0.05, 1.333)), 0.5)
        self.assertAlmostEqual(float(fresnel_dielectric(1.0, 1.0)),
                               0.0, places=12)

    def test_beer_lambert_and_attenuation_params(self):
        params = LiquidRefractionParams(
            attenuation_color="#7fc4d8", attenuation_distance=1.4)
        coeff = params.attenuation_coeff()
        self.assertTrue(np.all(coeff > 0))
        # red attenuates fastest for a cyan liquid
        self.assertGreater(coeff[0], coeff[2])
        t_short = beer_lambert(np.array([0.1]), coeff)[0]
        t_long = beer_lambert(np.array([2.0]), coeff)[0]
        self.assertTrue(np.all(t_long < t_short))
        clear = LiquidRefractionParams(
            attenuation_distance=float("inf"))
        self.assertTrue(np.all(clear.attenuation_coeff() == 0))

    def test_hydrostatic_pressure(self):
        self.assertAlmostEqual(
            float(hydrostatic_pressure(1.0)), 101325 + 9810, places=6)
        self.assertAlmostEqual(float(hydrostatic_pressure(0.0)),
                               101325.0, places=9)
        self.assertAlmostEqual(float(hydrostatic_pressure(-1.0)),
                               101325.0, places=9)

    def test_pressure_ior_negligible_ambient_measurable_mpa(self):
        params = LiquidRefractionParams()
        # 1 m hydrostatic head: dn ~ 1.6e-6, honestly invisible
        dn_1m = float(params.ior_at_pressure(101325 + 9810)
                      - params.ior)
        self.assertGreater(dn_1m, 0)
        self.assertLess(dn_1m, 1e-5)
        # 10 MPa: dn = 0.0016, measurable in the field
        dn_10mpa = float(params.ior_at_pressure(101325 + 10e6)
                         - params.ior)
        self.assertAlmostEqual(dn_10mpa, 0.0016, places=9)

    def test_param_validation(self):
        for kwargs in ({"ior": 0.5}, {"thickness": -1},
                       {"viscosity": -1}, {"pressure_pa": -1},
                       {"roughness": 2}, {"attenuation_color": "zz"},
                       {"density": 0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                LiquidRefractionParams(**kwargs)


class TestRasterAndPass(unittest.TestCase):
    def test_sphere_thickness_measured(self):
        buffers = sphere_buffers()
        self.assertGreater(buffers["mask"].mean(), 0.05)
        measured = buffers["thickness_measured"]
        finite = measured[np.isfinite(measured)]
        self.assertGreater(len(finite) / buffers["mask"].sum(), 0.9)
        # centre of a r=0.55 sphere: front-to-back ~1.1 m
        self.assertGreater(float(np.nanmax(measured)), 0.95)
        self.assertLess(float(np.nanmax(measured)), 1.2)

    def test_reversed_winding_same_buffers(self):
        # Marching-cubes winding differs from pbr_raster primitives;
        # front/back must come from face normals, not winding sign.
        mesh = sphere(0.55, segments=48, rings=32)
        pos = mesh.positions + np.array([0.25, 0.45, 0.0])
        a = rasterize_wave16_liquid(pos, mesh.normals, mesh.indices,
                                    CAM, 320, 180)
        b = rasterize_wave16_liquid(pos, mesh.normals,
                                    mesh.indices[:, ::-1], CAM, 320, 180)
        self.assertTrue(np.array_equal(a["mask"], b["mask"]))
        finite = np.isfinite(a["thickness_measured"])
        self.assertGreater(finite.sum() / a["mask"].sum(), 0.9)
        self.assertTrue(np.allclose(
            a["thickness_measured"][finite],
            b["thickness_measured"][finite], atol=1e-9))

    def test_off_is_identity_and_outside_mask_untouched(self):
        hdr, depth = stripe_bg()
        buffers = sphere_buffers()
        off, stats, _ = apply_wave16_refraction(
            hdr, depth, buffers, CAM,
            LiquidRefractionParams(enabled=False))
        self.assertTrue(np.array_equal(off, hdr))
        on, stats, passes = apply_wave16_refraction(
            hdr, depth, buffers, CAM, LiquidRefractionParams())
        outside = ~buffers["mask"]
        self.assertTrue(np.array_equal(on[outside], hdr[outside]))
        inside_diff = np.abs(on - hdr)[buffers["mask"]].mean()
        self.assertGreater(inside_diff, 0.02)
        self.assertGreater(stats["mean_offset_px"], 1.0)
        self.assertGreater(stats["mean_thickness_m"], 0.2)

    def test_ior_one_no_bend(self):
        hdr, depth = stripe_bg()
        buffers = sphere_buffers()
        params = LiquidRefractionParams(
            ior=1.0, attenuation_distance=float("inf"), roughness=0.0)
        out, stats, _ = apply_wave16_refraction(
            hdr, depth, buffers, CAM, params)
        self.assertLess(stats["mean_offset_px"], 0.05)
        # sharp stripe edges: sub-pixel offsets can flip a stripe
        # boundary pixel, so identity is a mean, not a max, here
        self.assertLess(np.abs(out - hdr)[buffers["mask"]].mean(), 0.01)

    def test_thickness_scales_offset(self):
        hdr, depth = stripe_bg()
        buffers = sphere_buffers()
        offsets = []
        for thickness in (0.0, 0.3, 0.9):
            _, stats, _ = apply_wave16_refraction(
                hdr, depth, buffers, CAM,
                LiquidRefractionParams(thickness=thickness))
            offsets.append(stats["mean_offset_px"])
        self.assertLess(offsets[0], 0.05)
        self.assertLess(offsets[1], offsets[2])
        self.assertGreater(offsets[2], 3.0)

    def test_ior_scales_offset(self):
        hdr, depth = stripe_bg()
        buffers = sphere_buffers()
        offsets = []
        for ior in (1.1, 1.333, 1.6):
            _, stats, _ = apply_wave16_refraction(
                hdr, depth, buffers, CAM,
                LiquidRefractionParams(ior=ior, thickness=0.6))
            offsets.append(stats["mean_offset_px"])
        self.assertLess(offsets[0], offsets[1])
        self.assertLess(offsets[1], offsets[2])

    def test_depth_guard_blocks_foreground_leak(self):
        hdr, depth = stripe_bg()
        buffers = sphere_buffers()
        # Foreground pillar (depth 2 < liquid front ~3.7) covering
        # the left part of the sphere: it occludes the liquid there
        # (untouched), and refracted samples from the visible part
        # that would land on it must be pulled back by the guard.
        hdr[:, :175] = (0.9, 0.2, 0.1)
        depth[:, :175] = 2.0
        out, stats, _ = apply_wave16_refraction(
            hdr, depth, buffers, CAM,
            LiquidRefractionParams(thickness=3.0, roughness=0.0,
                                   attenuation_distance=float("inf")))
        self.assertGreater(stats["occluded_pixels"], 0)
        self.assertGreater(stats["guarded_pixels"], 0)
        occluded = buffers["mask"].copy()
        occluded[:, 175:] = False
        self.assertTrue(np.array_equal(out[occluded], hdr[occluded]))
        visible = buffers["mask"].copy()
        visible[:, :175] = False
        leak = np.all(np.abs(out - np.array([0.9, 0.2, 0.1])) < 1e-3,
                      axis=-1) & visible
        self.assertEqual(int(leak.sum()), 0)

    def test_pressure_field_and_ior_eff_pass(self):
        hdr, depth = stripe_bg()
        buffers = sphere_buffers()
        _, stats, passes = apply_wave16_refraction(
            hdr, depth, buffers, CAM,
            LiquidRefractionParams(pressure_pa=101325 + 10e6))
        self.assertAlmostEqual(stats["mean_ior_eff"], 1.333 + 0.0016,
                               delta=2e-4)
        mask = buffers["mask"]
        self.assertGreater(float(passes["pressure"][mask].max()),
                           float(passes["pressure"][mask].min()))
        self.assertTrue(np.all(passes["thickness"][~mask] == 0))

    def test_dispersion_and_roughness_change_pixels(self):
        hdr, depth = stripe_bg()
        buffers = sphere_buffers()
        base, _, _ = apply_wave16_refraction(
            hdr, depth, buffers, CAM,
            LiquidRefractionParams(roughness=0.0, dispersion=0.0))
        frosted, _, _ = apply_wave16_refraction(
            hdr, depth, buffers, CAM,
            LiquidRefractionParams(roughness=0.6, dispersion=0.0))
        dispersed, _, _ = apply_wave16_refraction(
            hdr, depth, buffers, CAM,
            LiquidRefractionParams(roughness=0.0, dispersion=0.2))
        mask = buffers["mask"]
        self.assertGreater(np.abs(frosted - base)[mask].mean(), 0.005)
        self.assertGreater(np.abs(dispersed - base)[mask].mean(),
                           0.001)


class TestSolverMapping(unittest.TestCase):
    def test_viscosity_maps_to_flip_and_sph(self):
        params = LiquidRefractionParams(viscosity=0.02, density=900)
        flip = make_wave16_liquid(params, method="flip",
                                  size=(1, 1, 1),
                                  resolution=(10, 10, 10))
        self.assertEqual(flip.flip_viscosity, 0.02)
        self.assertEqual(flip.rest_density, 900)
        sph = make_wave16_liquid(params, method="sph",
                                 size=(1, 1, 1),
                                 resolution=(10, 10, 10))
        self.assertAlmostEqual(sph.viscosity, 18.0)   # rho * nu

    def test_viscosity_slows_dam_break(self):
        fronts, energies = [], []
        for nu in (0.0, 0.08):
            sim = make_wave16_liquid(
                LiquidRefractionParams(viscosity=nu),
                size=(1.2, 0.6, 0.9), resolution=(24, 12, 18),
                transfer="pic")
            sim.fill_box((0.02, 0.02, 0.02), (0.42, 0.58, 0.675))
            for _ in range(8):
                sim.step(1 / 24)
            fronts.append(sim.stats().bbox_max[0])
            energies.append(sim.stats().kinetic_energy)
        self.assertLess(fronts[1], fronts[0] - 0.05)
        self.assertLess(energies[1], energies[0])

    def test_particle_pressure_deeper_is_higher(self):
        sim = dam_break(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
        pressure = particle_pressure(sim, LiquidRefractionParams())
        self.assertEqual(len(pressure), len(sim))
        z = sim._pos[:, 2]
        deep = pressure[z < np.percentile(z, 10)].mean()
        shallow = pressure[z > np.percentile(z, 90)].mean()
        self.assertGreater(deep, shallow + 1000)   # ~rho g dh, Pa
        self.assertGreaterEqual(float(pressure.min()), 101325.0)


if __name__ == "__main__":
    unittest.main()
