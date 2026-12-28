"""Wave10 tests: Nishita sky / IES / gobo (sky_lights.py).
Run: python -m pytest this file, or plain: python this file."""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sky_lights import (GOBO_PATTERNS, IES_PRESETS, GoboSpot, IESLight,
                        IESProfile, NishitaSky, cheat_sheet, ies_preset)

IES_TEXT = """IESNA:LM-63-1995
[TEST] wave10 fixture
[LUMINAIRE] Test Downlight
TILT=NONE
1 -1 2.0 5 3 1 2 0.1 0.1 0.05 1.0 1.0 12.0
0 22.5 45 67.5 90
0 45 90
100 80 50 20 0
90 70 40 15 0
60 45 25 10 0
"""


class TestNishita(unittest.TestCase):
    def test_zenith_bluer_than_horizon_noon(self):
        sky = NishitaSky(sun_elevation_deg=60)
        zen, hor = sky.zenith_rgb(), sky.horizon_rgb(sky.sun_azimuth_deg + 180)
        self.assertGreater(zen[2] / zen[0], hor[2] / hor[0])
        self.assertGreater(zen[2], zen[0])          # blue zenith
        self.assertGreater(sum(hor), sum(zen))       # pale bright horizon

    def test_sunset_redder_and_dimmer_than_noon(self):
        noon = NishitaSky(sun_elevation_deg=60)
        dusk = NishitaSky(sun_elevation_deg=3)
        self.assertGreater(dusk.sun_transmittance()[0]
                           / dusk.sun_transmittance()[2],
                           noon.sun_transmittance()[0]
                           / noon.sun_transmittance()[2])
        self.assertLess(sum(dusk.zenith_rgb()), sum(noon.zenith_rgb()))
        disc = dusk.radiance(dusk.sun_direction)
        self.assertGreater(disc[0], disc[2])         # red sun disc

    def test_sun_disc_peak_and_toggle(self):
        sky = NishitaSky(sun_elevation_deg=40)
        on = sky.radiance(sky.sun_direction)
        off = NishitaSky(sun_elevation_deg=40,
                         sun_disc=False).radiance(sky.sun_direction)
        self.assertGreater(on[0], off[0] * 5)
        below = NishitaSky(sun_elevation_deg=-5)
        self.assertLess(max(below.radiance(below.sun_direction)), 1.0)

    def test_dust_whitens_ozone_deepens_blue(self):
        # Single scattering: dust whitens sky + dims direct sun (real haze
        # also brightens the horizon via multiple scattering -- not modelled).
        clear = NishitaSky(sun_elevation_deg=40, dust=0.2)
        dusty = NishitaSky(sun_elevation_deg=40, dust=4.0)
        self.assertGreater(dusty.zenith_rgb()[0] / dusty.zenith_rgb()[2],
                           clear.zenith_rgb()[0] / clear.zenith_rgb()[2])
        self.assertLess(dusty.sun_transmittance()[2],
                        clear.sun_transmittance()[2])
        oz = NishitaSky(sun_elevation_deg=60, ozone=4.0)
        plain = NishitaSky(sun_elevation_deg=60, ozone=0.0)
        self.assertLess(oz.zenith_rgb()[1] / oz.zenith_rgb()[2],
                        plain.zenith_rgb()[1] / plain.zenith_rgb()[2])

    def test_altitude_thins_and_intensity_scales(self):
        low = NishitaSky(sun_elevation_deg=50)
        high = NishitaSky(sun_elevation_deg=50, altitude_m=6000)
        self.assertGreater(high.sun_transmittance()[2],
                           low.sun_transmittance()[2])
        double = NishitaSky(sun_elevation_deg=50, sun_intensity=2.0,
                            sun_disc=False)
        plain = NishitaSky(sun_elevation_deg=50, sun_disc=False)
        self.assertAlmostEqual(double.zenith_rgb()[2],
                               2 * plain.zenith_rgb()[2], places=9)

    def test_at_time_and_validation(self):
        self.assertGreater(NishitaSky.at_time(12).sun_elevation_deg,
                           NishitaSky.at_time(17.5).sun_elevation_deg)
        self.assertLess(NishitaSky.at_time(0).sun_elevation_deg, 0)
        for kw in (dict(air=-1), dict(sun_elevation_deg=120),
                   dict(ground_albedo=(2, 0, 0))):
            with self.assertRaises(ValueError, msg=str(kw)):
                NishitaSky(**kw)
        with self.assertRaises(ValueError):
            NishitaSky().radiance((0, 0, 0))

    def test_environment_and_world_and_dict(self):
        sky = NishitaSky(sun_elevation_deg=45)
        env = sky.to_environment(size=(64, 32))
        self.assertEqual((env.width, env.height), (64, 32))
        self.assertGreater(env.max_radiance, 5)      # sun disc present
        zen = env.sample_direction((0, 0, 1))
        self.assertGreater(zen[2], zen[0])
        world = sky.to_world_spec()
        self.assertGreater(world.zenith[2], world.zenith[0])
        rt = NishitaSky.from_dict(json.loads(json.dumps(sky.to_dict())))
        self.assertEqual(rt, sky)


class TestIESProfile(unittest.TestCase):
    def test_parse_lm63(self):
        p = IESProfile.from_text(IES_TEXT)
        self.assertEqual(p.name, "Test Downlight")
        self.assertEqual(p.watts, 12.0)
        self.assertEqual(p.peak_candela, 200.0)      # 100 x multiplier 2
        self.assertEqual(p.intensity(0, 0), 200.0)
        self.assertEqual(p.intensity(45, 90), 50.0)  # 25 x 2
        self.assertEqual(p.intensity(120, 0), 0.0)   # beyond last angle

    def test_bilinear_and_quadrant_symmetry(self):
        p = IESProfile.from_text(IES_TEXT)
        mid = p.intensity(11.25, 0)                  # halfway 100->80, x2
        self.assertAlmostEqual(mid, 180.0)
        # phi stored 0..90: 135 folds to 45, 270 folds to 90
        self.assertAlmostEqual(p.intensity(0, 135), p.intensity(0, 45))
        self.assertAlmostEqual(p.intensity(0, 270), p.intensity(0, 90))

    def test_parse_rejects_bad_files(self):
        for bad in ("no tilt here", IES_TEXT.replace("TILT=NONE", "TILT=INCLUDE"),
                    IES_TEXT[:120]):
            with self.assertRaises(ValueError):
                IESProfile.from_text(bad)

    def test_flux_analytic(self):
        iso = ies_preset("isotropic")                # 1 cd everywhere
        self.assertAlmostEqual(iso.total_flux_lumens(), 4 * math.pi, delta=0.05)
        cosine = IESProfile.from_function(
            lambda t, p: max(0.0, math.cos(math.radians(t))),
            theta_max=90.0, step=2.5)
        self.assertAlmostEqual(cosine.total_flux_lumens(), math.pi, delta=0.03)

    def test_presets_peak_and_shapes(self):
        for name in IES_PRESETS:
            self.assertAlmostEqual(ies_preset(name).peak_candela, 1.0, places=6)
        self.assertLess(ies_preset("narrow_spot").beam_angle_deg(),
                        ies_preset("wide_flood").beam_angle_deg())
        bat = ies_preset("batwing")
        self.assertGreater(bat.intensity(45), bat.intensity(0))
        wall = ies_preset("wallwasher")              # throws toward phi=0
        self.assertGreater(wall.intensity(45, 0), wall.intensity(45, 180))
        self.assertAlmostEqual(wall.intensity(0, 0), wall.intensity(0, 180))
        with self.assertRaises(ValueError):
            ies_preset("lava_lamp")

    def test_dict_round_trip(self):
        p = IESProfile.from_text(IES_TEXT)
        rt = IESProfile.from_dict(json.loads(json.dumps(p.to_dict())))
        self.assertEqual(rt.intensity(30, 60), p.intensity(30, 60))


class TestIESLight(unittest.TestCase):
    def test_inverse_square_and_power_scale(self):
        lamp = IESLight(profile="downlight", position=(0, 0, 3),
                        target=(0, 0, 0), power=900)
        near = lamp.irradiance_at((0, 0, 0), normal=(0, 0, 1))[0]
        self.assertAlmostEqual(near, 900 / 9, places=6)   # peak cd / d^2
        far = IESLight(profile="downlight", position=(0, 0, 6),
                       target=(0, 0, 0), power=900)
        self.assertAlmostEqual(far.irradiance_at((0, 0, 0))[0], near / 4,
                               places=6)

    def test_off_axis_falloff_and_behind(self):
        lamp = IESLight(profile="narrow_spot", position=(0, 0, 3),
                        target=(0, 0, 0), power=900)
        self.assertGreater(lamp.candela_toward((0, 0, 0)),
                           lamp.candela_toward((1.5, 0, 0)) * 10)
        self.assertEqual(lamp.irradiance_at((0, 0, 6)), (0.0, 0.0, 0.0))

    def test_file_candela_when_power_none(self):
        lamp = IESLight(profile=IESProfile.from_text(IES_TEXT),
                        position=(0, 0, 2), target=(0, 0, 0), power=None)
        self.assertEqual(lamp.candela_toward((0, 0, 0)), 200.0)
        self.assertAlmostEqual(lamp.irradiance_at((0, 0, 0))[0], 50.0)

    def test_kelvin_disabled_and_dict(self):
        lamp = IESLight(profile="downlight", kelvin=2700)
        rgb = lamp.irradiance_at((0, 0, 0))
        self.assertGreater(rgb[0], rgb[2])
        off = IESLight(profile="downlight", enabled=False)
        self.assertEqual(off.irradiance_at((0, 0, 0)), (0.0, 0.0, 0.0))
        rt = IESLight.from_dict(json.loads(json.dumps(lamp.to_dict())))
        self.assertEqual(rt.irradiance_at((0.3, 0, 0)),
                         lamp.irradiance_at((0.3, 0, 0)))


def _gobo(pattern="window", **kw):
    kw.setdefault("position", (0, 0, 4))
    kw.setdefault("target", (0, 0, 0))
    kw.setdefault("cone_deg", 60)
    return GoboSpot(pattern=pattern, **kw)


class TestGobo(unittest.TestCase):
    def test_window_cross_dark_panes_bright(self):
        g = _gobo("window")
        self.assertLess(g.factor((0, 0, 0)), 0.05)       # cross centre
        self.assertGreater(g.factor((0.8, 0.8, 0)), 0.9)  # pane
        self.assertEqual(g.factor((5, 0, 0)), 0.0)         # outside cone
        self.assertEqual(g.factor((0, 0, 8)), 0.0)         # behind light

    def test_blinds_alternate_and_rotation_swaps(self):
        g = _gobo("blinds")
        vals = [g.factor((0, y, 0)) for y in (-1.2, -0.6, 0.0, 0.6, 1.2)]
        self.assertGreater(max(vals) - min(vals), 0.7)
        rot = _gobo("blinds", rotation_deg=90)
        # rotated blinds vary along x like unrotated vary along y
        self.assertAlmostEqual(rot.factor((0.6, 0, 0)),
                               g.factor((0, 0.6, 0)), delta=0.05)

    def test_all_patterns_bounded_and_varied(self):
        for pat in GOBO_PATTERNS:
            g = _gobo(pat)
            vals = [g.factor((x, y, 0)) for x in (-1.4, -0.7, 0, 0.7, 1.4)
                    for y in (-1.4, -0.7, 0, 0.7, 1.4)]
            self.assertTrue(all(0 <= v <= 1 for v in vals), pat)
            self.assertGreater(max(vals) - min(vals), 0.5, pat)

    def test_grid_and_callable_patterns(self):
        grid = _gobo([[1, 0], [0, 1]])
        self.assertGreater(grid.factor((-1.2, 1.2, 0)),
                           grid.factor((1.2, 1.2, 0)))
        fn = _gobo(lambda u, v: 1.0 if u > 0 else 0.0)
        self.assertGreater(fn.factor((0.8, 0, 0)), 0.9)
        self.assertEqual(fn.factor((-0.8, 0, 0)), 0.0)
        with self.assertRaises(ValueError):
            _gobo("stained_glass")
        with self.assertRaises(ValueError):
            _gobo([[1, 0], [1]])

    def test_irradiance_masked_and_dict(self):
        g = _gobo("window", power=160, kelvin=3200)
        pane = g.irradiance_at((0.8, 0.8, 0), normal=(0, 0, 1))
        cross = g.irradiance_at((0, 0, 0), normal=(0, 0, 1))
        self.assertGreater(pane[0], cross[0] * 20)
        self.assertGreater(pane[0], pane[2])             # warm
        rt = GoboSpot.from_dict(json.loads(json.dumps(g.to_dict())))
        self.assertEqual(rt.factor((0.8, 0.8, 0)), g.factor((0.8, 0.8, 0)))
        self.assertIn("NishitaSky", cheat_sheet())


if __name__ == "__main__":
    unittest.main(verbosity=2)
