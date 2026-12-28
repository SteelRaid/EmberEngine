"""Wave23 tests: Volumes + Raster (Eevee-like), 12 rows.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL areas
13/14 through the wave19 recount; none in wave20/21/22 breadth JSONs.
Run: python3 -m unittest tests.test_wave23_volumes_raster (ashen_easy/)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import wave23_volumes_raster as w23  # noqa: E402


class TestWave23VolumesRaster(unittest.TestCase):
    def test_wave23_boundary_clamp(self):
        m = w23.boundary_clamp()
        self.assertAlmostEqual(m["closed_far_outside"], 0.7, places=6)
        self.assertEqual(m["open_far_outside"], 0.0)

    def test_wave23_diffusion_conserves(self):
        m = w23.diffusion_conserves()
        self.assertLess(m["max_after"], m["max_before"])
        self.assertAlmostEqual(m["total_after"], m["total_before"],
                               delta=0.02)
        self.assertGreater(m["sample_x1_after"], 0.0)

    def test_wave23_dissipation_decay(self):
        m = w23.dissipation_decay()
        self.assertLess(m["density_after_1s"], m["peak_density"] * 0.6)
        self.assertLess(m["temperature_after_1s_K"],
                        m["peak_temperature_K"])
        self.assertGreater(m["temperature_after_1s_K"], m["ambient_K"])

    def test_wave23_wind_moves(self):
        m = w23.wind_moves()
        self.assertGreater(m["moved"], 0.5)

    def test_wave23_hot_rises_cold_not(self):
        m = w23.hot_rises_cold_not()
        self.assertGreater(m["rise_gap"], 0.3)

    def test_wave23_campfire_chimney_emitters(self):
        m = w23.campfire_chimney_emitters()
        self.assertEqual(len(m["campfire_emitters"]), 2)
        self.assertGreater(m["chimney_centroid_after_2s"][0], 0.3)

    def test_wave23_render_png_path(self):
        m = w23.render_png_path()
        self.assertIn(".png", m["jpg_rejected"])
        self.assertIn("(scene, camera)", m["bad_input_rejected"])

    def test_wave23_renderer_missing_explains(self):
        m = w23.renderer_missing_explains()
        if not m["moderngl_present"]:
            self.assertIn("moderngl", m["error"])
            self.assertIn("Scene building works without it", m["error"])

    def test_wave23_flag_map_construct(self):
        m = w23.flag_map_construct()
        self.assertEqual((m["spec_count"], m["constructed"]), (15, 15))

    def test_wave23_rigs_construct_scene(self):
        m = w23.rigs_construct_scene()
        self.assertEqual(m["rig_count"], 7)
        self.assertEqual([r["name"] for r in m["rigs"]],
                         ["dawn", "map", "night", "noon", "overcast",
                          "studio", "sunset"])

    def test_wave23_preview_counts_plan(self):
        m = w23.preview_counts_plan()
        self.assertEqual((m["items"], m["scene_objects"]), (3, 6))
        self.assertEqual(m["render"], {"output": "out.png",
                                       "width": 800, "height": 600})

    def test_wave23_preview_writes_nothing(self):
        m = w23.preview_writes_nothing()
        self.assertEqual(m["files_before"], m["files_after"])
        self.assertFalse(m["out_png_written"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
