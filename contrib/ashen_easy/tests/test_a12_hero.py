"""Tests for proof_a12_cloth_liquid_hair.py (A12 cloth+liquid+hair hero).

Run: python3 -m unittest tests.test_a12_hero  (from contrib/ashen_easy)
or:  python3 tests/test_a12_hero.py
The hero render itself is exercised at SMALL scale; the 720p budget
numbers are asserted as declared constants, not re-rendered here.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proof_a12_cloth_liquid_hair as a12


class TestBudgetDeclared(unittest.TestCase):
    def test_budget_is_720p_with_time_and_rss(self):
        b = a12.BUDGET
        self.assertGreaterEqual(b["width"], 1280)
        self.assertGreaterEqual(b["height"], 720)
        self.assertGreater(b["max_wall_s"], 0)
        self.assertGreater(b["max_peak_rss_mib"], 0)
        self.assertGreaterEqual(b["min_hair_strands"], 2000)
        self.assertGreaterEqual(b["min_liquid_particles"], 10000)
        self.assertGreaterEqual(b["min_cloth_verts"], 1200)

    def test_hero_config_meets_declared_scale(self):
        self.assertEqual((a12.HERO["width"], a12.HERO["height"]),
                         (a12.BUDGET["width"], a12.BUDGET["height"]))
        self.assertGreaterEqual(
            a12.HERO["cloth_cols"] * a12.HERO["cloth_rows"],
            a12.BUDGET["min_cloth_verts"])
        self.assertGreaterEqual(a12.HERO["cloth_frames"] / 24,
                                a12.BUDGET["min_cloth_hair_sim_s"])
        self.assertGreaterEqual(a12.HERO["liquid_frames"] / 24,
                                a12.BUDGET["min_liquid_sim_s"])


class TestTransforms(unittest.TestCase):
    def test_zup_to_yup_is_proper_rotation(self):
        p = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.25]])
        q = a12.zup_to_yup(p)
        self.assertTrue(np.allclose(q, [[1, 3, -2], [-1, 0.25, -0.5]]))
        self.assertTrue(np.allclose(np.linalg.norm(p, axis=1),
                                    np.linalg.norm(q, axis=1)))


class TestSmallHero(unittest.TestCase):
    """End-to-end composition at small scale: all three sims reach
    pixels in one frame, report carries time + peak RSS."""

    @classmethod
    def setUpClass(cls):
        cls.image, cls.report = a12.render_hero(a12.SMALL)

    def test_image_shape_and_content(self):
        self.assertEqual(self.image.shape,
                         (a12.SMALL["height"], a12.SMALL["width"], 3))
        self.assertGreater(self.report["image"]["unique_colours"], 500)

    def test_all_three_systems_present(self):
        r = self.report
        self.assertGreater(r["cloth"]["verts"], 100)
        self.assertTrue(r["cloth"]["self_collision"])
        self.assertGreater(r["liquid"]["particles"], 1000)
        self.assertTrue(r["liquid"]["surface"]["watertight"])
        self.assertGreater(r["hair"]["strands_rendered"], 100)
        self.assertGreater(r["hair"]["coverage_px"], 200)

    def test_time_and_rss_reported(self):
        r = self.report
        self.assertGreater(r["wall_s"], 0)
        self.assertGreater(r["peak_rss_mib"], 0)
        self.assertLess(r["peak_rss_mib"], a12.BUDGET["max_peak_rss_mib"])
        for key in ("cloth_sim_s", "liquid_sim_surface_s",
                    "hair_sim_groom_s", "pbr_render_s"):
            self.assertIn(key, r["timings"])


if __name__ == "__main__":
    unittest.main()
