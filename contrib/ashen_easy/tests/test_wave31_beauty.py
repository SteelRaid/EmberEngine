"""Wave31 A14-2 beauty candidate: scene/grade invariants (no GL)."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORK = HERE.parents[2]
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(FORK / "Ashen Core" / "src"))

import numpy as np
from ashen_easy.wave31_beauty import HERO31, VARIANTS31, build_variant31, grade31


class TestWave31Beauty(unittest.TestCase):
    def test_hero_variant_and_no_trees(self):
        self.assertIn(HERO31, VARIANTS31)
        scene, cam, info = build_variant31()
        self.assertEqual(info["dropped_trees"], 4)
        colours = {o.material.color for o in scene.objects}
        self.assertNotIn("#3d6647", colours)       # cypress gone
        self.assertLess(scene.sun.power, 2.9)      # softer than wave28
        self.assertGreater(scene.ambient, 0.28)    # open shadows

    def test_grade_desaturates(self):
        img = np.tile(np.array([[[200, 120, 60]]], np.uint8), (8, 8, 1))
        out = grade31(img)
        sat = lambda a: (a.max(axis=2) - a.min(axis=2)).mean()
        self.assertLess(sat(out.astype(float)), sat(img.astype(float)))


if __name__ == "__main__":
    unittest.main()
