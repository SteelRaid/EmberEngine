"""A16: AgX hero compositor chain + predeclared budget (no GL needed)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proof_a16_agx_compositor as a16  # noqa: E402


class TestA16Grade(unittest.TestCase):
    def test_budget_predeclared_and_720p_plus(self):
        self.assertGreaterEqual(a16.WIDTH, 1280)
        self.assertGreaterEqual(a16.HEIGHT, 720)
        self.assertGreater(a16.BUDGET_WALL_S, 0)
        self.assertGreater(a16.BUDGET_RSS_MIB, 0)

    def test_chain_node_order(self):
        self.assertEqual([n.to_dict()["type"] for n in a16.grade_chain()],
                         ["glare", "color_balance", "rgb_curves", "vignette"])

    def test_grade_changes_frame_and_darkens_corners(self):
        img = np.full((180, 320, 3), 160, dtype=np.uint8)
        img[70:110, 140:180] = (255, 240, 220)  # bright source for glare
        out = a16.apply_grade(img)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(float(np.abs(out.astype(float)
                                        - img.astype(float)).mean()), 1)
        self.assertLess(float(out[:20, :20].mean()),
                        float(img[:20, :20].mean()) - 3)

    def test_peak_rss_positive(self):
        self.assertGreater(a16.peak_rss_mib(), 0)


if __name__ == "__main__":
    unittest.main()
