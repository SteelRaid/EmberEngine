"""CPU tests for proof_a06_100k_instances (A06 advanced leg).

No GL: asset detail, atlas maps, exact scatter counts/masks, budget
constants. The rendered 100k hero itself is the proof script.
Run from repo root:
  PYTHONPATH=contrib:"Ashen Core/src" python3 -m unittest \
      contrib.ashen_easy.tests.test_a06_100k_instances
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "contrib"))
sys.path.insert(0, os.path.join(ROOT, "Ashen Core", "src"))

try:
    from ashen_easy import proof_a06_100k_instances as a06
except ImportError as exc:  # moderngl-less env: ashen_core init needs it
    a06 = None
    IMPORT_ERROR = exc


@unittest.skipIf(a06 is None, "ashen_core deps unavailable")
class TestA06Assets(unittest.TestCase):
    def test_counts_sum_to_100k(self):
        self.assertEqual(sum(a06.COUNTS.values()), 100_000)
        self.assertEqual(set(a06.COUNTS),
                         {"pine", "broadleaf", "fern_rock", "firefly"})

    def test_assets_are_detailed_multipart(self):
        tris = {name: len(fn().positions) // 3 for name, fn in (
            ("pine", a06.pine_asset), ("broadleaf", a06.broadleaf_asset),
            ("fern_rock", a06.fern_rock_asset),
            ("firefly", a06.firefly_asset))}
        self.assertGreaterEqual(tris["pine"], 140)
        self.assertGreaterEqual(tris["broadleaf"], 140)
        self.assertGreaterEqual(tris["fern_rock"], 64)
        # not a single primitive: every tree asset spans >4 m tall
        for fn in (a06.pine_asset, a06.broadleaf_asset):
            mesh = fn()
            self.assertGreater(mesh.positions[:, 2].max(), 4.0)
            self.assertIsNotNone(mesh.uvs)

    def test_atlas_has_albedo_normal_ao(self):
        atlas = a06.make_atlas(size=128)
        self.assertEqual(set(atlas), {"albedo", "normal", "ao"})
        for tex in atlas.values():
            self.assertEqual((tex.width, tex.height, tex.channels),
                             (128, 128, 3))
        self.assertEqual(atlas["normal"].color_space, "linear")
        # quadrants actually differ (bark vs needle vs leaf vs stone)
        img = np.frombuffer(atlas["albedo"].data, "uint8").reshape(128, 128, 3)
        means = [img[:64, :64].mean(0), img[:64, 64:].mean(0),
                 img[64:, :64].mean(0), img[64:, 64:].mean(0)]
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertGreater(np.abs(means[i] - means[j]).max(), 8)

    def test_scatter_exact_and_masked(self):
        rng = np.random.default_rng(7)
        for kind in a06.COUNTS:
            pts = a06.scatter_positions(1500, kind, rng)
            self.assertEqual(len(pts), 1500)
            self.assertTrue(a06.accept_mask(pts, kind).all(), kind)
            x0, x1, y0, y1 = a06.DOMAIN
            self.assertTrue((pts[:, 0] >= x0 - 5).all())
            self.assertTrue((pts[:, 0] <= x1 + 5).all())

    def test_scatter_deterministic(self):
        a = a06.scatter_positions(500, "pine", np.random.default_rng(3))
        b = a06.scatter_positions(500, "pine", np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)

    def test_trees_exclude_shrine_path_river(self):
        rng = np.random.default_rng(9)
        pts = a06.scatter_positions(4000, "pine", rng)
        d = ((pts[:, 0] / 30.0) ** 2 +
             ((pts[:, 1] - 55.0) / 24.0) ** 2)
        self.assertTrue((d > 1.0).all())
        self.assertTrue((np.abs(pts[:, 0] - a06.path_x(pts[:, 1]))
                         > 4.5).all())
        self.assertTrue((np.abs(pts[:, 0] - a06.river_x(pts[:, 1]))
                         > 8.0).all())

    def test_budget_predeclared(self):
        self.assertEqual(a06.BUDGET["median_hero_frame_s_max"], 30.0)
        self.assertEqual(a06.BUDGET["peak_rss_mib_max"], 1024.0)
        self.assertGreaterEqual(a06.H, 720)


if __name__ == "__main__":
    unittest.main()
