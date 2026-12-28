"""Wave21 breadth2 camera/lights: 12 unflipped rows (breadth 481 base).

Parents at 5/6 preferred: Depth of field, Area light (5/6 after wave20)
close to 6/6; Lens/Sun/Light color/Shadows close; Point facing-away;
Light rigs all-rigs-build (HDRI spec preset dropped: wave21 breadth3
claims it). No row was PASS in CHECKLIST-FINAL and none is in wave20
breadth1/2 or wave21 breadth1/3 (checked in the proof script).
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashen_easy.camera_projection import (  # noqa: E402
    CameraSpec, focal_from_fov, fov_from_lens, sensor_size)
from ashen_easy.compositor import Defocus  # noqa: E402
from ashen_easy.lights import (  # noqa: E402
    RIGS, ShadowParams, SunLight, area, contact_shadow_factor,
    kelvin_to_hex, light_rig, point, resolve_color)
import numpy as np  # noqa: E402


class TestWave21Breadth2(unittest.TestCase):
    def test_w21_dof_bad_depth_rejected(self):
        img = np.zeros((4, 6, 3))
        for bad in (np.full((4, 6), np.nan), np.zeros((3, 6)),
                    [[1, 2], [3]], "deep"):
            with self.assertRaises(ValueError):
                Defocus(depth=bad, focus=1.0)._apply(img.copy())
        ok = Defocus(depth=np.ones((4, 6)), focus=1.0)._apply(img.copy())
        self.assertEqual(ok.shape, (4, 6, 3))

    def test_w21_area_spread_angle(self):
        narrow = area(position=(0, 0, 4), target=(0, 0, 0), spread_deg=60)
        wide = area(position=(0, 0, 4), target=(0, 0, 0), spread_deg=180)
        centre_n = narrow.irradiance_at((0, 0, 0))[0]
        centre_w = wide.irradiance_at((0, 0, 0))[0]
        self.assertAlmostEqual(centre_n, centre_w, places=9)  # on-axis same
        side = (4, 0, 0)  # 45deg off axis: outside 60deg spread cone
        self.assertEqual(narrow.irradiance_at(side), (0.0, 0.0, 0.0))
        self.assertGreater(wide.irradiance_at(side)[0], 0.0)
        with self.assertRaises(ValueError):
            area(spread_deg=270)

    def test_w21_all_rigs_build(self):
        self.assertEqual(len(RIGS), 8)
        for name in RIGS:
            rig = light_rig(name)
            self.assertGreaterEqual(len(rig.lights), 1, name)
            self.assertTrue(all(l.power > 0 for l in rig.lights), name)
        with self.assertRaises(ValueError):
            light_rig("disco")

    def test_w21_lens_sensor_size(self):
        self.assertEqual(sensor_size("full_frame"), (36.0, 24.0))
        self.assertEqual(sensor_size("aps-c"), (23.6, 15.7))
        self.assertEqual(sensor_size((20, 10)), (20.0, 10.0))
        # smaller sensor, same lens -> narrower vertical FOV (crop)
        self.assertLess(fov_from_lens(50, "aps_c"),
                        fov_from_lens(50, "full_frame"))
        with self.assertRaises(ValueError):
            sensor_size("huge")

    def test_w21_lens_fov_from_lens(self):
        self.assertAlmostEqual(fov_from_lens(50), 26.991, places=3)
        self.assertAlmostEqual(fov_from_lens(50, axis="horizontal"),
                               39.598, places=3)
        self.assertAlmostEqual(focal_from_fov(fov_from_lens(35)), 35.0,
                               places=9)
        spec = CameraSpec.from_focal_length(50, sensor="aps_c")
        self.assertAlmostEqual(spec.fov_deg, fov_from_lens(50, "aps_c"))
        self.assertEqual((spec.focal_length_mm, spec.sensor_height_mm),
                         (50.0, 15.7))

    def test_w21_sun_direction_normalized(self):
        for d in [(3, 0, 4), (-2, -2, 1), (0, 0, 5)]:
            u = SunLight(direction=d).direction
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in u)), 1.0,
                                   places=12)
        self.assertEqual(SunLight(direction=(3, 0, 4)).direction,
                         (0.6, 0.0, 0.8))
        with self.assertRaises(ValueError):
            SunLight(direction=(0, 0, 0))

    def test_w21_sun_color_kelvin(self):
        warm = SunLight(kelvin=2700)
        noon = SunLight(kelvin=6500)
        self.assertGreater(warm.rgb[0] / warm.rgb[2],
                           noon.rgb[0] / noon.rgb[2])  # warm is redder
        self.assertEqual(SunLight(kelvin="tungsten").rgb,
                         SunLight(kelvin=3200).rgb)
        self.assertTrue(kelvin_to_hex(6500).startswith("#"))

    def test_w21_bad_kelvin_explains(self):
        for bad in ("warmish", 500, 99999):
            with self.assertRaises(ValueError) as cm:
                SunLight(kelvin=bad)
            msg = str(cm.exception)
            self.assertTrue("1000" in msg or "Valid" in msg, msg)

    def test_w21_hex_name_tuple_forms(self):
        by_hex = resolve_color("#ff8000")
        by_name = resolve_color("amber")
        by_tuple = resolve_color((1.0, 0.5, 0.0))
        self.assertEqual(by_tuple, (1.0, 0.5, 0.0))
        self.assertGreater(by_hex[0], by_hex[1])  # orange: R > G > B~0
        self.assertGreater(by_hex[1], by_hex[2])
        self.assertEqual(len(by_name), 3)
        with self.assertRaises(ValueError):
            resolve_color("octarine")

    def test_w21_shadow_quality_presets(self):
        sizes = [ShadowParams.quality(q).map_size
                 for q in ("low", "medium", "high", "ultra")]
        self.assertEqual(sizes, sorted(sizes))
        self.assertFalse(ShadowParams.quality("off").enabled)
        self.assertEqual(ShadowParams.quality("high").renderer_kwargs(),
                         {"shadow_size": 4096})
        with self.assertRaises(ValueError):
            ShadowParams.quality("potato")

    def test_w21_contact_shadow(self):
        p = ShadowParams(contact_shadow=True, contact_distance=0.2,
                         contact_thickness=0.05)
        self.assertEqual(contact_shadow_factor(0.0, p), 1.0)
        self.assertEqual(contact_shadow_factor(0.2, p), 0.0)
        self.assertEqual(contact_shadow_factor(1.0, p), 0.0)
        mid = contact_shadow_factor(0.125, p)
        self.assertTrue(0.0 < mid < 1.0)
        self.assertEqual(contact_shadow_factor(0.0, ShadowParams()), 0.0)
        self.assertTrue(p.to_dict()["contact_shadow"])

    def test_w21_point_facing_away_dark(self):
        lamp = point(at=(0, 0, 3), power=30)
        facing = lamp.irradiance_at((0, 0, 0), normal=(0, 0, 1))
        away = lamp.irradiance_at((0, 0, 0), normal=(0, 0, -1))
        side = lamp.irradiance_at((0, 0, 0), normal=(1, 0, 0))
        self.assertGreater(facing[0], 0.0)
        self.assertEqual(away, (0.0, 0.0, 0.0))
        self.assertEqual(side, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
