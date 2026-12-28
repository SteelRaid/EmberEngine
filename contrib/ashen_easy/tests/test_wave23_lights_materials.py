"""Wave23 Lights&World + Materials tests: 12 frozen rows.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL and none
appear in wave20/21/22 proof JSONs. Baseline breadth 608/1038,
advanced 101/120; breadth-only claim 608 -> 620 if adjudicated.
Existing API only. CHECKLIST-FINAL NOT edited. No push.
Run: python3 -m unittest tests.test_wave23_lights_materials (ashen_easy/)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import lights as L, materials as M       # noqa: E402
from ashen_easy.scene_easy import (LIGHTING_PRESETS,     # noqa: E402
                                   EasyError, make_scene,
                                   preset_scene)


class TestWave23LightsMaterials(unittest.TestCase):
    def test_wave23_point_kelvin_color(self):
        warm = L.point(at=(0, 0, 3), power=40, kelvin=2700)
        cool = L.point(at=(0, 0, 3), power=40, kelvin=6500)
        self.assertGreater(warm.srgb[0], warm.srgb[2])
        self.assertGreaterEqual(cool.srgb[2], warm.srgb[2])
        self.assertEqual(warm.hex, L.kelvin_to_hex(2700))

    def test_wave23_world_presets(self):
        self.assertEqual(len(L.WORLD_PRESETS), 6)
        specs = {n: L.world_preset(n) for n in L.WORLD_PRESETS}
        self.assertLess(specs["night"].ambient, specs["noon"].ambient)
        self.assertEqual(specs["studio"].fog, 0.0)
        self.assertEqual(len({s.horizon for s in specs.values()}), 6)

    def test_wave23_rig_scale_target(self):
        a = L.three_point_rig(target=(0, 0, 1), scale=2.0)
        b = L.three_point_rig(target=(10, 0, 1), scale=4.0)
        pa = {l.name: l.position for l in a.lights}
        pb = {l.name: l.position for l in b.lights}
        self.assertEqual(set(pa), {"key", "fill", "rim"})
        for n in pa:
            for i in range(3):
                self.assertAlmostEqual(
                    pb[n][i] - (10, 0, 1)[i],
                    2 * (pa[n][i] - (0, 0, 1)[i]), places=9)

    def test_wave23_sunset_preset(self):
        scene, camera = preset_scene("sunset")
        self.assertGreater(len(scene.objects), 1)
        self.assertIsNotNone(camera.eye)
        made, _ = make_scene([], lighting="sunset")
        self.assertEqual(made.ambient, LIGHTING_PRESETS["sunset"]["ambient"])
        self.assertEqual(made.fog, LIGHTING_PRESETS["sunset"]["fog"])

    def test_wave23_studio_preset(self):
        scene, camera = preset_scene("studio")
        self.assertGreater(len(scene.objects), 1)
        self.assertIsNotNone(camera.eye)
        self.assertEqual(LIGHTING_PRESETS["studio"]["fog"], 0.0)
        made, _ = make_scene([], lighting="studio")
        self.assertEqual(made.ambient, LIGHTING_PRESETS["studio"]["ambient"])

    def test_wave23_lighting_changes_sun(self):
        noon, _ = make_scene([], lighting="noon")
        sunset, _ = make_scene([], lighting="sunset")
        self.assertNotEqual(noon.sun.direction, sunset.sun.direction)
        self.assertLess(sunset.ambient, noon.ambient)

    def test_wave23_unknown_lighting_suggestion(self):
        with self.assertRaises(EasyError) as cm:
            make_scene([], lighting="sunsett")
        self.assertIn("sunset", str(cm.exception))
        self.assertIn("Valid lighting presets", str(cm.exception))

    def test_wave23_fog_color(self):
        self.assertEqual(M.atmosphere("fog").volumetric_color, "#e6eaec")
        for form in ("#e6eaec", "E6EAEC", (230, 234, 236)):
            self.assertEqual(M.parse_color(form), "#e6eaec")

    def test_wave23_atmosphere_presets(self):
        names = M.list_atmospheres()
        self.assertEqual(len(names), 8)
        self.assertGreater(M.atmosphere("dense_fog").fog,
                           M.atmosphere("fog").fog)
        self.assertGreater(M.atmosphere("fog").fog,
                           M.atmosphere("clear").fog)

    def test_wave23_with_fog_keeps_sky(self):
        rig = M.light_rig("noon")
        kept = rig.with_fog("fog")
        self.assertEqual(kept.fog, M.atmosphere("fog").fog)
        self.assertEqual(kept.horizon, rig.horizon)
        self.assertEqual(kept.zenith, rig.zenith)
        adopted = rig.with_fog("fog", sky=True)
        self.assertEqual(adopted.horizon, M.atmosphere("fog").horizon)

    def test_wave23_warm_cool_noir(self):
        warm = M.hex_to_rgb(M.look("warm").apply_to_color("#808080"))
        cool = M.hex_to_rgb(M.look("cool").apply_to_color("#808080"))
        self.assertGreater(warm[0], warm[2])
        self.assertGreater(cool[2], cool[0])
        orig = M.hex_to_rgb("#e03131")
        noir = M.hex_to_rgb(M.look("noir").apply_to_color("#e03131"))
        self.assertLess(max(noir) - min(noir), max(orig) - min(orig))

    def test_wave23_look_validation(self):
        with self.assertRaises(ValueError):
            M.look("warm", temperature=2.0)
        with self.assertRaises(ValueError):
            M.look("sepia_plus")
        with self.assertRaises(ValueError) as cm:
            M.look("warmm")
        self.assertIn("warm", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
