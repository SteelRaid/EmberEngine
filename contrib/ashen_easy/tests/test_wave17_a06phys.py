"""Wave17 A06 tests: physics placement + external-ish detailed scatter.

Run: python3 -m pytest tests/test_wave17_a06phys.py  (or plain python3)
No rendering here -- hero 720p proof is proof_wave17_a06phys.py.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy.wave17_a06phys import (  # noqa: E402
    ASSETS, PLINTHS, Budget, BudgetExceeded, asset_triangles,
    build_triangles, export_library, library_stats, place_assets,
    support_height_at, verify_library,
)


def signed_volume(name):
    vol = 0.0
    for _k, (a, b, c) in asset_triangles(name):
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
    return vol


class TestLibrary(unittest.TestCase):
    def test_six_detailed_assets_with_external_metadata(self):
        self.assertEqual(sorted(ASSETS), ["barrel", "crate", "lantern",
                                          "oak", "pine", "rock"])
        for name, a in ASSETS.items():
            self.assertGreaterEqual(len(a["parts"]), 4, name)
            self.assertTrue(a["source_uri"].startswith("external://"))
            self.assertEqual(a["license"], "CC0-1.0")
            self.assertGreater(a["height"], 0)
            self.assertGreater(a["footprint_r"], 0)

    def test_triangle_counts_are_detailed_not_primitives(self):
        stats = library_stats()
        for name, s in stats.items():
            self.assertGreaterEqual(s["triangles"], 150, name)
        self.assertGreater(stats["oak"]["triangles"], 400)

    def test_outward_winding_positive_volume(self):
        for name in ASSETS:
            self.assertGreater(signed_volume(name), 0.05, name)

    def test_geometry_base_at_zero_and_reaches_height(self):
        for name, a in ASSETS.items():
            zs = [v[2] for _k, tri in asset_triangles(name) for v in tri]
            self.assertGreaterEqual(min(zs), -0.02, name)
            self.assertGreaterEqual(max(zs), a["height"] - 0.05, name)
            self.assertLessEqual(max(zs), a["height"] + 0.35, name)

    def test_lantern_has_emissive_part(self):
        keys = {k for k, _t in asset_triangles("lantern")}
        self.assertTrue(any(k[4] > 0 for k in keys))

    def test_export_and_verify_obj_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = export_library(tmp)
            self.assertEqual(len(manifest), 6)
            for name in ASSETS:
                self.assertTrue((Path(tmp) / f"{name}.obj").exists())
                side = json.loads(
                    (Path(tmp) / f"{name}.obj.json").read_text())
                self.assertEqual(side["license"], "CC0-1.0")
                self.assertEqual(len(manifest[name]["sha256"]), 64)
            report = verify_library(tmp)
            self.assertTrue(report["_all_ok"], report)


class TestPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = place_assets()          # hero config: 72 + 6 stack
        cls.flat = place_assets(stack_crates=0)

    def test_all_variants_scattered(self):
        self.assertEqual(set(self.result.stats["variants"]), set(ASSETS))
        self.assertEqual(self.result.stats["instances"], 78)

    def test_physics_finds_plinths_ground_and_stacks(self):
        supports = self.result.stats["supports"]
        self.assertGreater(supports["ground"], 30)
        for p in PLINTHS:
            self.assertGreater(supports[p["name"]], 0, p["name"])
        self.assertEqual(supports["stacked"], 6)
        self.assertNotIn("airborne", supports)

    def test_phase1_everything_sleeps(self):
        self.assertEqual(self.flat.stats["sleeping"], 72)
        self.assertEqual(self.flat.stats["max_speed"], 0.0)

    def test_stacked_pairs_bounded_jitter(self):
        # documented solver limit-cycle on 2 host+stack pairs
        self.assertGreaterEqual(self.result.stats["sleeping"], 74)
        self.assertLessEqual(self.result.stats["max_speed"], 0.11)

    def test_no_penetration(self):
        self.assertLessEqual(
            self.result.stats["worst_static_penetration"], 0.01)
        self.assertLessEqual(
            self.result.stats["worst_pair_penetration"], 0.01)
        self.assertGreaterEqual(self.result.stats["base_z_min"], -0.01)

    def test_bases_rest_on_their_support(self):
        for rec in self.result.instances:
            if rec["support"] == "ground":
                self.assertAlmostEqual(rec["base"][2], 0.0, delta=0.03)
            elif rec["support"].startswith("plinth"):
                top = next(p["top"] for p in PLINTHS
                           if p["name"] == rec["support"])
                self.assertAlmostEqual(rec["base"][2], top, delta=0.03)
            elif rec["support"] == "stacked":
                self.assertTrue(rec["stacked_phase"])
                host = self.result.instances[rec["host"]]
                self.assertGreater(rec["base"][2], host["base"][2] + 0.5)

    def test_flat_baseline_would_bury_plinth_copies(self):
        self.assertGreaterEqual(
            self.result.stats["flat_z0_buried_in_plinths"], 15)

    def test_deterministic_per_seed(self):
        again = place_assets(count=24, stack_crates=2, seed=99)
        twice = place_assets(count=24, stack_crates=2, seed=99)
        self.assertEqual(again.instances, twice.instances)
        other = place_assets(count=24, stack_crates=2, seed=100)
        self.assertNotEqual(
            [r["scatter_xy"] for r in again.instances],
            [r["scatter_xy"] for r in other.instances])

    def test_min_distance_and_clearing_respected(self):
        pts = [r["scatter_xy"] for r in self.flat.instances]
        for i, (x, y) in enumerate(pts):
            self.assertGreaterEqual((x * x + y * y) ** 0.5, 1.6 - 1e-6)
            for x2, y2 in pts[i + 1:]:
                self.assertGreaterEqual(
                    ((x - x2) ** 2 + (y - y2) ** 2) ** 0.5, 1.5 - 1e-6)

    def test_collisions_recorded(self):
        self.assertGreater(self.result.stats["collision_events"], 100)
        self.assertTrue(all(r["collisions"] >= 1
                            for r in self.flat.instances))

    def test_support_height_at(self):
        self.assertEqual(support_height_at(0, 7.5), 0.0)
        self.assertEqual(support_height_at(-6.2, -2.6), 0.7)
        self.assertEqual(support_height_at(5.8, 3.1), 1.25)
        self.assertEqual(support_height_at(5.2, -4.4), 0.45)


class TestBudgetAndGeometry(unittest.TestCase):
    def test_budget_caps_raise_with_fix(self):
        with self.assertRaises(BudgetExceeded):
            place_assets(count=200, budget=Budget(max_instances=50))
        with self.assertRaises(BudgetExceeded):
            place_assets(count=72, budget=Budget(max_triangles=1000))
        with self.assertRaises(BudgetExceeded):
            Budget(max_instances=1).check(2, 0)

    def test_hero_within_default_budget(self):
        r = place_assets()
        self.assertLessEqual(r.stats["instances"],
                             r.stats["budget"]["max_instances"])
        self.assertLessEqual(r.stats["triangles"],
                             r.stats["budget"]["max_triangles"])
        self.assertLess(r.stats["physics_s"], 20.0)
        self.assertLess(r.stats["scatter_s"], 5.0)

    def test_build_triangles_physics_vs_flat(self):
        r = place_assets(count=30, stack_crates=2, seed=5)
        phys = build_triangles(r, "physics")
        flat = build_triangles(r, "flat")
        n_phys = sum(len(v) for v in phys.values())
        n_flat = sum(len(v) for v in flat.values())
        self.assertEqual(n_phys, n_flat)
        self.assertEqual(n_phys, r.stats["triangles"])
        lifted = [rec for rec in r.instances if rec["base"][2] > 0.03]
        self.assertGreater(len(lifted), 0)  # plinth/stack lift exists
        self.assertGreater(max(rec["base"][2] for rec in r.instances), 0.4)
        with self.assertRaises(ValueError):
            build_triangles(r, "sideways")


if __name__ == "__main__":
    unittest.main(verbosity=2)
