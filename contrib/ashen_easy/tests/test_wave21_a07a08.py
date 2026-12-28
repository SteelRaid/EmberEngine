"""Wave21 A07 sub4-6 + A08 sub3 tests (new file only)."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/

from ashen_easy.animation import (CyclesModifier, FCurve, FNGModifier,
                                 LimitsModifier, NoiseModifier,
                                 SteppedModifier)
from ashen_easy.wave21_a07a08 import (
    Wave21Error, arc_length_resample, bake_fcurve, catmull_rom_sample,
    curve_length, curve_tube_fast, follow_curve_pose, import_svg_curve,
    parse_svg_path, scatter_along_curve)

CTRL = [(-4, 0, 0.4), (-2, 1.2, 1.4), (0, -0.8, 2.0), (2, 1.0, 1.2),
        (4, 0, 0.5)]


class TestBigCurve(unittest.TestCase):
    def test_10k_segments_endpoints_and_unit_tangents(self):
        pts, tan = catmull_rom_sample(CTRL, segments=10_000)
        self.assertEqual(len(pts), 10_001)
        self.assertEqual(len(tan), 10_001)
        for got, want in ((pts[0], CTRL[0]), (pts[-1], CTRL[-1])):
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=9)
        for v in tan[::997]:
            self.assertAlmostEqual(math.sqrt(sum(c * c for c in v)), 1.0,
                                   places=9)

    def test_passes_through_control_points(self):
        pts, _ = catmull_rom_sample(CTRL, segments=400)
        for c in CTRL:
            self.assertLess(min(math.dist(p, c) for p in pts), 1e-9)

    def test_closed_wraps_without_duplicate_end(self):
        pts, _ = catmull_rom_sample(CTRL, segments=500, closed=True)
        self.assertEqual(len(pts), 500)
        self.assertGreater(math.dist(pts[0], pts[-1]), 0.0)

    def test_tube_10k_counts_and_bounds(self):
        pts, _ = catmull_rom_sample(CTRL, segments=10_000)
        tube = curve_tube_fast(pts, radius=0.06, sides=8)
        self.assertEqual(len(tube.vertices), 10_001 * 8)
        self.assertEqual(len(tube.faces), 10_000 * 8 + 2)
        lo, hi = tube.bounds()
        self.assertLess(lo[0], -4.0)
        self.assertGreater(hi[0], 4.0)

    def test_taper_shrinks_end_ring(self):
        pts, _ = catmull_rom_sample(CTRL, segments=100)
        tube = curve_tube_fast(pts, radius=0.2, sides=8, taper=(1.0, 0.25))
        first = tube.vertices[:8]
        last = tube.vertices[-8:]
        spread = lambda ring: max(math.dist(a, b) for a in ring for b in ring)
        self.assertAlmostEqual(spread(last) / spread(first), 0.25, places=6)

    def test_bad_inputs_explain(self):
        with self.assertRaises(Wave21Error):
            catmull_rom_sample([(0, 0, 0)], segments=10)
        with self.assertRaises(Wave21Error):
            curve_tube_fast(CTRL, radius=0)
        with self.assertRaises(Wave21Error):
            arc_length_resample([(0, 0, 0), (0, 0, 0)], 5)


class TestCurveDrives(unittest.TestCase):
    def test_scatter_deterministic_and_spaced(self):
        pts, _ = catmull_rom_sample(CTRL, segments=2000)
        a = scatter_along_curve(pts, count=25, seed=7, lateral_jitter=0.3)
        b = scatter_along_curve(pts, count=25, seed=7, lateral_jitter=0.3)
        self.assertEqual(a, b)
        c = scatter_along_curve(pts, count=25, seed=8, lateral_jitter=0.3)
        self.assertNotEqual([p["position"] for p in a],
                            [p["position"] for p in c])
        us = [p["u"] for p in a]
        self.assertEqual(us, sorted(us))
        self.assertTrue(all(0.8 <= p["scale"] <= 1.25 for p in a))

    def test_follow_pose_moves_along_curve(self):
        pts, _ = catmull_rom_sample(CTRL, segments=2000)
        p0, p1 = follow_curve_pose(pts, 0.0), follow_curve_pose(pts, 1.0)
        self.assertAlmostEqual(p0["position"][0], -4.0, places=6)
        self.assertAlmostEqual(p1["position"][0], 4.0, places=6)
        mid = follow_curve_pose(pts, 0.5)
        self.assertLess(abs(mid["position"][0]), 1.0)
        self.assertTrue(-90 <= mid["pitch_deg"] <= 90)

    def test_arc_length_even_spacing(self):
        pts, _ = catmull_rom_sample(CTRL, segments=4000)
        even = arc_length_resample(pts, 41)
        gaps = [math.dist(even[i + 1], even[i]) for i in range(40)]
        self.assertLess(max(gaps) / min(gaps), 1.05)
        self.assertAlmostEqual(sum(gaps), curve_length(pts), delta=0.05)


class TestSvgImport(unittest.TestCase):
    def test_parse_all_commands(self):
        pts = parse_svg_path("M 0 0 L 10 0 H 20 V 10 C 20 20 10 20 0 10 "
                             "Q -5 5 0 0 Z")
        self.assertEqual(pts[0], (0.0, 0.0))
        self.assertIn((20.0, 10.0), pts)
        self.assertEqual(pts[-1], pts[0])

    def test_parse_relative(self):
        pts = parse_svg_path("m 5 5 l 5 0 h 5 v 5 z")
        self.assertEqual(pts[0], (5.0, 5.0))
        self.assertIn((15.0, 10.0), pts)
        self.assertEqual(pts[-1], (5.0, 5.0))

    def test_arc_command_rejected_with_fix(self):
        with self.assertRaises(Wave21Error):
            parse_svg_path("M 0 0 A 5 5 0 0 1 10 10")

    def test_import_file_scales_and_flips_y_to_z(self):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50">'
               '<path d="M 0 50 L 50 0 L 100 50" fill="none"/></svg>')
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "peak.svg"
            f.write_text(svg)
            pts, info = import_svg_curve(f, width=8.0, at=(0, 2, 1))
        xs = [p[0] for p in pts]
        zs = [p[2] for p in pts]
        self.assertAlmostEqual(max(xs) - min(xs), 8.0, places=9)
        self.assertTrue(all(p[1] == 2 for p in pts))
        # SVG top (y=0) becomes the highest z
        self.assertEqual(zs.index(max(zs)), 1)
        self.assertEqual(info["paths_in_file"], 1)


class TestBake(unittest.TestCase):
    def _demo_curve(self):
        fc = FCurve("location", 2, [(1, 0.0, "linear"), (60, 1.0, "linear"),
                                    (120, 0.0, "linear")])
        fc.add_modifier(CyclesModifier("repeat", "repeat"))
        fc.add_modifier(NoiseModifier(0.05, 0.08, seed=3, depth=1))
        fc.add_modifier(LimitsModifier(min_y=-0.2, max_y=1.2))
        return fc

    def test_bake_keys_exact_and_modifiers_gone(self):
        fc = self._demo_curve()
        baked, report = bake_fcurve(fc, 1, 250)
        self.assertEqual(report["keys"], 250)
        self.assertEqual(report["modifiers_baked"], 3)
        self.assertEqual(baked.modifiers, [])
        self.assertLess(report["max_error_at_keys"], 1e-9)
        self.assertLess(report["max_error_half_frame"], 0.05)

    def test_cycles_repeat_after_range(self):
        fc = self._demo_curve()
        # frame 121 == frame 2 under repeat (period 119), noise aside
        plain = FCurve("v", 0, [(1, 0.0, "linear"), (60, 1.0, "linear"),
                                (120, 0.0, "linear")])
        plain.add_modifier(CyclesModifier("repeat", "repeat"))
        self.assertAlmostEqual(plain.evaluate(121), plain.evaluate(2),
                               places=9)
        self.assertGreater(fc.evaluate(60), 0.8)

    def test_fng_and_stepped_behave(self):
        sine = FCurve("v", 0, [(1, 0.0), (250, 0.0)])
        sine.add_modifier(FNGModifier("sin", amplitude=2.0))
        vals = [sine.evaluate(f) for f in range(1, 251)]
        self.assertGreater(max(vals), 1.5)
        self.assertLess(min(vals), -1.5)
        stepped = FCurve("v", 0, [(1, 0.0, "linear"), (100, 10.0, "linear")])
        stepped.add_modifier(SteppedModifier(step=10.0))
        self.assertEqual(stepped.evaluate(15), stepped.evaluate(19))
        self.assertNotEqual(stepped.evaluate(15), stepped.evaluate(25))

    def test_bake_bad_range(self):
        with self.assertRaises(Wave21Error):
            bake_fcurve(self._demo_curve(), 250, 1)


if __name__ == "__main__":
    unittest.main()
