"""Advanced hair BSDF: Marschner/Chiang R/TT/TRT lobes, melanin
absorption, cuticle shift, reciprocity, sampling, curve-strand shading
and the CPU curve renderer."""
import math
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ashen_easy.hair_bsdf import (HairBSDFError, HairParams, absorption,
                                  apply_groom_modifiers, cap_strands,
                                  cheat_sheet, clump_strands, curl_strands,
                                  frizz_strands, groom_stats, hair_lobes,
                                  hair_material, kink_strands,
                                  list_hair_materials, render_curves,
                                  sample_hair, shade_hair, shade_strands,
                                  strand_hair_params, varied_hair_params)

T = (0.0, 0.0, -1.0)          # fibre tangent, root -> tip (hanging)
VIEW = (0.0, -1.0, 0.2)       # viewer in front, slightly above
FRONT_LIGHT = (0.15, -1.0, 0.02)   # same side: R highlight geometry
BACK_LIGHT = (0.0, 1.0, -0.3)      # behind fibre: TT glow geometry


def lum(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


class LobeTest(unittest.TestCase):
    def test_r_lobe_is_the_front_highlight(self):
        lobes = hair_lobes(hair_material("brown"), T, VIEW, FRONT_LIGHT)
        self.assertGreater(lum(lobes["R"]), lum(lobes["TT"]) * 3)
        self.assertGreater(lum(lobes["R"]), lum(lobes["TRT"]))
        # R is cuticle reflection: near-untinted even on dark hair
        dark = hair_lobes(hair_material("black"), T, VIEW, FRONT_LIGHT)["R"]
        self.assertAlmostEqual(dark[0], dark[2], places=9)
        self.assertGreater(lum(dark), 0.01)

    def test_tt_lobe_is_the_backlit_glow(self):
        lobes = hair_lobes(hair_material("brown"), T, VIEW, BACK_LIGHT)
        self.assertGreater(lum(lobes["TT"]), lum(lobes["R"]) * 5)
        self.assertGreater(lum(lobes["TT"]), lum(lobes["TRT"]))
        # transmitted light is pigment-coloured: red survives, blue eaten
        self.assertGreater(lobes["TT"][0], lobes["TT"][2] * 2)

    def test_trt_glint_peaks_at_its_own_geometry(self):
        # theta_h = 4*cuticle and phi ~ 2.55 rad: build that light.
        theta_o = math.asin(-0.2 / math.hypot(1.0, 0.2))
        theta_i = 2 * math.radians(12.0) - theta_o
        phi = 2.55
        # view azimuth is -Y; rotate it by phi in the XY plane
        az = (math.sin(phi), -math.cos(phi))
        light = (az[0] * math.cos(theta_i), az[1] * math.cos(theta_i),
                 -math.sin(theta_i))
        lobes = hair_lobes(hair_material("blonde"), T, VIEW, light)
        self.assertGreater(lum(lobes["TRT"]), lum(lobes["R"]))
        self.assertGreater(lum(lobes["TRT"]), 0.005)
        # and TRT is weaker than TT backlit (absorption applied twice)
        back = hair_lobes(hair_material("blonde"), T, VIEW, BACK_LIGHT)
        self.assertLess(lum(lobes["TRT"]), lum(back["TT"]) + 0.05)

    def test_melanin_darkens_and_redness_reddens(self):
        # equal roughness: peak height then isolates pigment absorption
        tt = {name: hair_lobes(hair_material(name, roughness=0.3), T, VIEW,
                               BACK_LIGHT)["TT"]
              for name in ("platinum", "blonde", "brown", "black")}
        self.assertGreater(lum(tt["platinum"]), lum(tt["blonde"]))
        self.assertGreater(lum(tt["blonde"]), lum(tt["brown"]))
        self.assertGreater(lum(tt["brown"]), lum(tt["black"]) * 2)
        red = hair_lobes(hair_material("red"), T, VIEW, BACK_LIGHT)["TT"]
        self.assertGreater(red[0], red[1] * 1.15)
        self.assertGreater(red[1], red[2] * 1.5)
        # absorption coefficients: blue eaten most, melanin scales them
        self.assertGreater(absorption(hair_material("brown"))[2],
                           absorption(hair_material("brown"))[0])
        self.assertGreater(absorption(hair_material("black"))[0],
                           absorption(hair_material("blonde"))[0])

    def test_dyed_colour_mode(self):
        blue = hair_lobes(hair_material("blue_dyed"), T, VIEW,
                          BACK_LIGHT)["TT"]
        self.assertGreater(blue[2], blue[0] * 2)
        pink = hair_lobes(hair_material("pink_dyed"), T, VIEW,
                          BACK_LIGHT)["TT"]
        self.assertGreater(pink[0], pink[1])

    def test_roughness_sharpens_highlight_cone(self):
        smooth = hair_material("blonde", roughness=0.08)
        rough = hair_material("blonde", roughness=0.7)
        peak_smooth = lum(hair_lobes(smooth, T, VIEW, FRONT_LIGHT)["R"])
        peak_rough = lum(hair_lobes(rough, T, VIEW, FRONT_LIGHT)["R"])
        self.assertGreater(peak_smooth, peak_rough * 2)
        # far off-cone the rough fibre still scatters, smooth does not
        off = (0.15, -1.0, -0.85)
        self.assertGreater(lum(hair_lobes(rough, T, VIEW, off)["R"]),
                           lum(hair_lobes(smooth, T, VIEW, off)["R"]) * 3)

    def test_radial_roughness_spreads_azimuth(self):
        side_light = (1.0, -0.35, 0.02)     # phi ~ 70 degrees off R peak
        tight = hair_material("brown", radial_roughness=0.05)
        wide = hair_material("brown", radial_roughness=0.9)
        self.assertGreater(lum(hair_lobes(wide, T, VIEW, side_light)["R"]),
                           lum(hair_lobes(tight, T, VIEW, side_light)["R"])
                           * 1.5)

    def test_cuticle_angle_shifts_r_peak(self):
        def peak_theta_i(cuticle):
            params = hair_material("brown", cuticle_angle_deg=cuticle,
                                   roughness=0.12)
            best, best_v = None, -1.0
            for deg in range(-60, 61):
                theta_i = math.radians(deg)
                light = (0.1 * math.cos(theta_i), -math.cos(theta_i),
                         -math.sin(theta_i))
                v = lum(hair_lobes(params, T, VIEW, light)["R"])
                if v > best_v:
                    best, best_v = deg, v
            return best
        # alpha_R = -2*cuticle: more tilt moves the R cone to lower theta_i
        self.assertLess(peak_theta_i(7.0), peak_theta_i(0.0) - 8)

    def test_reciprocity_and_energy_bounds(self):
        params = hair_material("chestnut")
        for view, light in ((VIEW, FRONT_LIGHT), (VIEW, BACK_LIGHT),
                            ((0.6, -0.8, 0.4), (-0.4, 0.7, -0.2))):
            fwd = shade_hair(params, T, view, light)
            rev = shade_hair(params, T, light, view)
            for a, b in zip(fwd, rev):
                self.assertAlmostEqual(a, b, places=9)
        # bounded, finite, non-negative over a direction grid; mean
        # reflectance well under 1 (no energy creation)
        total, count, peak = 0.0, 0, 0.0
        for i in range(24):
            for j in range(12):
                phi, theta = i * math.pi / 12, -1.3 + j * 0.24
                light = (math.sin(phi) * math.cos(theta),
                         -math.cos(phi) * math.cos(theta),
                         -math.sin(theta))
                rgb = shade_hair(params, T, VIEW, light)
                self.assertTrue(all(math.isfinite(c) and c >= 0
                                    for c in rgb))
                total += lum(rgb)
                peak = max(peak, lum(rgb))
                count += 1
        self.assertLess(total / count, 0.35)
        self.assertLess(peak, 3.0)

    def test_multiple_scattering_is_a_fill_not_the_main_lobe(self):
        # Retuned MS: at the default 0.45 it must not swamp R/TT or
        # wash pigment out (it was 5x R on blonde front-lit).
        front = {name: hair_lobes(hair_material(name), T, VIEW,
                                  FRONT_LIGHT)
                 for name in ("black", "brown", "blonde")}
        self.assertLess(lum(front["blonde"]["multiple_scattering"]),
                        lum(front["blonde"]["R"]) * 1.6)
        self.assertLess(lum(front["brown"]["multiple_scattering"]),
                        lum(front["brown"]["R"]) * 0.4)
        self.assertLess(lum(front["black"]["multiple_scattering"]),
                        lum(front["blonde"]["multiple_scattering"]) * 0.15)
        back = hair_lobes(hair_material("blonde"), T, VIEW, BACK_LIGHT)
        self.assertLess(lum(back["multiple_scattering"]),
                        lum(back["TT"]) * 0.15)
        # still pigment-coloured and forward-leaning
        ms = back["multiple_scattering"]
        self.assertGreater(ms[0], ms[2])
        self.assertGreater(lum(ms),
                           lum(front["blonde"]["multiple_scattering"]))

    def test_multiple_scattering_fill(self):
        plain = hair_material("blonde", multiple_scattering=0.0)
        filled = hair_material("blonde", multiple_scattering=1.0)
        a = hair_lobes(plain, T, VIEW, BACK_LIGHT)
        b = hair_lobes(filled, T, VIEW, BACK_LIGHT)
        self.assertEqual(a["multiple_scattering"], (0.0, 0.0, 0.0))
        self.assertGreater(lum(b["multiple_scattering"]), 0.01)
        self.assertGreater(lum(b["total"]), lum(a["total"]))

    def test_sampling(self):
        params = hair_material("brown")
        rng = random.Random(7)
        values = []
        for _ in range(300):
            wi, pdf, value = sample_hair(params, T, VIEW, rng)
            self.assertAlmostEqual(math.sqrt(sum(c * c for c in wi)), 1.0,
                                   places=6)
            self.assertGreater(pdf, 0.0)
            self.assertTrue(all(math.isfinite(c) and c >= 0 for c in value))
            values.append(lum(value) / pdf)
        # Monte Carlo estimate of integrated reflectance is sane
        self.assertGreater(sum(values) / len(values), 0.01)
        self.assertLess(sum(values) / len(values), 2.5)
        # deterministic for a fixed seed
        a = sample_hair(params, T, VIEW, random.Random(3))
        b = sample_hair(params, T, VIEW, random.Random(3))
        self.assertEqual(a, b)

    def test_presets_validation_roundtrip(self):
        self.assertEqual(len(list_hair_materials()), 10)
        for name in list_hair_materials():
            p = hair_material(name)
            self.assertEqual(HairParams.from_dict(p.as_dict()), p)
        self.assertEqual(hair_material("ginger").name, "red")
        with self.assertRaises(HairBSDFError):
            hair_material("mohawk-green")
        with self.assertRaises(HairBSDFError):
            hair_material("brown", melanin=2.0)
        with self.assertRaises(HairBSDFError):
            hair_material("brown", sparkle=1.0)
        with self.assertRaises(HairBSDFError):
            shade_hair(hair_material("brown"), (0, 0, 0), VIEW, FRONT_LIGHT)
        self.assertIn("hair_material", cheat_sheet())


class CurveRenderTest(unittest.TestCase):
    def test_strand_shading_counts_and_gradient(self):
        strands = curl_strands(count=24, seed=1)
        self.assertEqual(len(strands), 24)
        self.assertTrue(all(len(s) == 15 for s in strands))
        colours = shade_strands(strands, hair_material("brown"),
                                (0, -5.4, 1.75), FRONT_LIGHT)
        self.assertEqual(len(colours), 24)
        self.assertTrue(all(len(c) == 15 for c in colours))
        self.assertTrue(all(all(math.isfinite(v) and v >= 0 for v in rgb)
                            for strand in colours for rgb in strand))
        with self.assertRaises(HairBSDFError):
            shade_strands(strands, [hair_material("brown")],
                          (0, -5, 1), FRONT_LIGHT)

    def test_cap_strands_are_real_groom_curves(self):
        strands = cap_strands(guides=12, children_per_guide=2, steps=6)
        self.assertEqual(len(strands), 12 + 24)
        for strand in strands:
            self.assertEqual(len(strand), 15)
            length = sum(math.dist(strand[k], strand[k - 1])
                         for k in range(1, len(strand)))
            self.assertGreater(length, 0.7)

    def test_render_curves_proof_image(self):
        strands = cap_strands(guides=40, children_per_guide=3, steps=18)
        scalp = ((0, 0, 1.6), 0.55, "#c89878")
        black = render_curves(strands, hair_material("black"),
                              width=192, height=108, scalp=scalp)
        blonde = render_curves(strands, hair_material("blonde"),
                               width=192, height=108, scalp=scalp)
        backlit = render_curves(strands, hair_material("brown"),
                                width=192, height=108, scalp=scalp,
                                light_dir=(0.3, 0.9, 0.35))
        front = render_curves(strands, hair_material("brown"),
                              width=192, height=108, scalp=scalp)
        for img in (black, blonde, backlit, front):
            stats = img.stats()
            self.assertEqual(stats["strands"], 40 + 120)
            self.assertGreater(stats["segments"], 1000)
            self.assertGreater(stats["mean_luminance"], 0.03)
            self.assertLess(stats["mean_luminance"], 0.95)
        # pigment shows in the render, not just the BSDF numbers
        self.assertGreater(blonde.stats()["mean_luminance"],
                           black.stats()["mean_luminance"] + 0.001)
        # backlit TT glow changes the image vs front-lit R shine
        self.assertNotEqual(backlit.pixels, front.pixels)
        self.assertGreater(max(front.pixels), 200)  # R shine band pixels
        # deterministic + real PNG bytes
        again = render_curves(strands, hair_material("blonde"),
                              width=192, height=108, scalp=scalp)
        self.assertEqual(again.pixels, blonde.pixels)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hair.png")
            blonde.save_png(path)
            with open(path, "rb") as fh:
                self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertGreater(os.path.getsize(path), 1000)


if __name__ == "__main__":
    unittest.main()


def parallel_strands(count=36, points=11):
    """Straight hanging strands on a grid: groom-modifier fixture."""
    strands = []
    for i in range(count):
        x, y = (i % 6) * 0.1, (i // 6) * 0.1
        strands.append([(x, y, 1.0 - 0.1 * k) for k in range(points)])
    return strands


def mean_disp(before, after, at=None):
    vals = []
    for a, b in zip(before, after):
        idx = range(len(a)) if at is None else [at]
        vals += [math.dist(a[k], b[k]) for k in idx]
    return sum(vals) / len(vals)


class GroomModifierTest(unittest.TestCase):
    def test_clump_gathers_tips_onto_centres(self):
        strands = parallel_strands()
        clumped = clump_strands(strands, factor=1.0, clumps=6, seed=2)
        # roots planted, input untouched, tips collapse to <= 6 spots
        self.assertEqual([s[0] for s in clumped], [s[0] for s in strands])
        self.assertEqual(strands, parallel_strands())
        tips = {(round(s[-1][0], 6), round(s[-1][1], 6)) for s in clumped}
        self.assertLessEqual(len(tips), 6)
        half = clump_strands(strands, factor=0.5, clumps=6, seed=2)
        self.assertLess(mean_disp(strands, half, at=-1),
                        mean_disp(strands, clumped, at=-1))
        self.assertGreater(mean_disp(strands, clumped, at=-1), 0.03)
        # deterministic, zero factor is identity
        self.assertEqual(clumped,
                         clump_strands(strands, factor=1.0, clumps=6, seed=2))
        self.assertEqual(clump_strands(strands, factor=0.0), strands)

    def test_clump_shape_moves_action_root_to_tip(self):
        strands = parallel_strands()
        early = clump_strands(strands, factor=0.8, clumps=6, shape=-1.0,
                              seed=2)
        late = clump_strands(strands, factor=0.8, clumps=6, shape=1.0,
                             seed=2)
        mid = len(strands[0]) // 2
        self.assertGreater(mean_disp(strands, early, at=mid),
                           mean_disp(strands, late, at=mid) * 3)
        # both reach the same tip weight
        self.assertAlmostEqual(mean_disp(strands, early, at=-1),
                               mean_disp(strands, late, at=-1), places=9)

    def test_frizz_smooth_seeded_root_planted(self):
        strands = parallel_strands()
        frizzy = frizz_strands(strands, amount=0.03, seed=5)
        self.assertEqual([s[0] for s in frizzy], [s[0] for s in strands])
        tip = mean_disp(strands, frizzy, at=-1)
        self.assertGreater(tip, 0.008)
        self.assertLess(tip, 0.06)
        # tips move more than mid-strand; offsets are smooth, not jitter
        self.assertGreater(tip, mean_disp(strands, frizzy, at=5))
        steps = []
        for a, b in zip(strands, frizzy):
            offs = [tuple(b[k][c] - a[k][c] for c in range(3))
                    for k in range(len(a))]
            steps += [math.dist(offs[k], offs[k - 1])
                      for k in range(1, len(a))]
        self.assertLess(sum(steps) / len(steps), 0.015)  # smooth
        self.assertLess(max(steps), 0.05)
        self.assertEqual(frizzy, frizz_strands(strands, amount=0.03, seed=5))
        self.assertNotEqual(frizzy,
                            frizz_strands(strands, amount=0.03, seed=6))
        self.assertEqual(frizz_strands(strands, amount=0.0), strands)

    def test_kink_types_amplitude_and_length(self):
        strands = parallel_strands()
        for kind in ("curl", "wave", "radial", "spiral"):
            kinked = kink_strands(strands, kink_type=kind, amplitude=0.04,
                                  frequency=4.0, seed=1)
            self.assertEqual([s[0] for s in kinked],
                             [s[0] for s in strands])
            self.assertLessEqual(mean_disp(strands, kinked), 0.04)
            self.assertGreater(mean_disp(strands, kinked), 0.005)
            # kinked strand is longer than the straight original
            self.assertGreater(groom_stats(kinked)["mean_length"],
                               groom_stats(strands)["mean_length"] + 0.01)
        # curl wraps around the strand: displacement stays ~amplitude
        # along the whole second half, wave crosses zero
        curl = kink_strands(strands[:1], amplitude=0.04, frequency=2.0,
                            seed=1, phase_variation=0.0)
        late = [math.dist(strands[0][k], curl[0][k]) for k in range(8, 11)]
        self.assertTrue(all(d > 0.03 for d in late))
        # in-phase strands kink identically; zero amplitude is identity
        same = kink_strands(strands, amplitude=0.04, seed=1,
                            phase_variation=0.0)
        off0 = [tuple(same[0][k][c] - strands[0][k][c] for c in range(3))
                for k in range(11)]
        off1 = [tuple(same[1][k][c] - strands[1][k][c] for c in range(3))
                for k in range(11)]
        for a, b in zip(off0, off1):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=9)
        self.assertEqual(kink_strands(strands, amplitude=0.0), strands)
        with self.assertRaises(HairBSDFError):
            kink_strands(strands, kink_type="braid-ish")

    def test_apply_groom_modifiers_and_stats(self):
        strands = curl_strands(count=60, seed=1)
        self.assertEqual(apply_groom_modifiers(strands), strands)
        groomed = apply_groom_modifiers(strands, clump=0.55, frizz=0.02,
                                        kink=0.03, kink_type="curl",
                                        seed=2)
        self.assertEqual([s[0] for s in groomed], [s[0] for s in strands])
        stats, base = groom_stats(groomed), groom_stats(strands)
        self.assertEqual(stats["strands"], 60)
        self.assertEqual(stats["points"], 60 * 15)
        self.assertGreater(mean_disp(strands, groomed), 0.01)
        self.assertLess(stats["tip_spread"], base["tip_spread"])
        self.assertEqual(groom_stats([])["strands"], 0)
        with self.assertRaises(HairBSDFError):
            clump_strands(strands, factor=1.5)
        with self.assertRaises(HairBSDFError):
            frizz_strands([[(0, 0, 0)]], amount=0.02)
        with self.assertRaises(HairBSDFError):
            apply_groom_modifiers(strands, kink=-0.01)


class MelaninVariationTest(unittest.TestCase):
    def test_variation_spreads_melanin_deterministically(self):
        base = hair_material("brown", melanin_variation=0.6,
                             variation_seed=3)
        varied = varied_hair_params(base, 350)
        melanins = [p.melanin for p in varied]
        self.assertLess(min(melanins), 0.35)
        self.assertGreater(max(melanins), 0.75)
        mean = sum(melanins) / len(melanins)
        self.assertAlmostEqual(mean, base.melanin, delta=0.08)
        self.assertTrue(all(0.0 <= m <= 1.0 for m in melanins))
        self.assertTrue(all(p.melanin_variation == 0.0 for p in varied))
        self.assertTrue(all(p.redness == base.redness for p in varied))
        self.assertEqual(varied, varied_hair_params(base, 350))
        self.assertNotEqual(
            melanins,
            [p.melanin for p in varied_hair_params(base, 350, seed=4)])
        # zero variation: identical params; single fibre unchanged
        plain = hair_material("brown")
        self.assertTrue(all(p == plain
                            for p in varied_hair_params(plain, 5)))
        self.assertEqual(strand_hair_params(base, 0),
                         varied[0])
        with self.assertRaises(HairBSDFError):
            hair_material("brown", melanin_variation=1.5)
        with self.assertRaises(HairBSDFError):
            varied_hair_params(base, -1)

    def test_variation_dark_hair_only_lightens_and_dye_varies(self):
        black = varied_hair_params(
            hair_material("black", melanin_variation=0.8, variation_seed=1),
            200)
        self.assertTrue(all(p.melanin <= 1.0 for p in black))
        self.assertLess(min(p.melanin for p in black), 0.6)
        dyed = varied_hair_params(
            hair_material("blue_dyed", melanin_variation=0.8,
                          variation_seed=1), 200)
        self.assertGreater(len({p.color for p in dyed}), 50)
        self.assertTrue(all(p.color.startswith("#") for p in dyed))

    def test_variation_reaches_shading_and_render(self):
        strands = curl_strands(count=30, seed=1)
        plain = shade_strands(strands, hair_material("brown"),
                              (0, -5.4, 1.75), FRONT_LIGHT)
        varied = shade_strands(
            strands,
            hair_material("brown", melanin_variation=0.7, variation_seed=2),
            (0, -5.4, 1.75), FRONT_LIGHT)
        self.assertNotEqual(plain, varied)
        # per-strand list params vary by index too, deterministically
        listed = shade_strands(
            strands,
            [hair_material("brown", melanin_variation=0.7,
                           variation_seed=2)] * 30,
            (0, -5.4, 1.75), FRONT_LIGHT)
        self.assertEqual(varied, listed)
        img_a = render_curves(
            strands,
            hair_material("brown", melanin_variation=0.7, variation_seed=2),
            width=128, height=72)
        img_b = render_curves(strands, hair_material("brown"),
                              width=128, height=72)
        self.assertNotEqual(img_a.pixels, img_b.pixels)
