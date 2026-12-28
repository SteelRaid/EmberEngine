"""Tests for contrib/ashen_easy/liquid.py (FLIP + SPH).

Run: python -m pytest this file, or plain: python this file.
Small domains so the suite stays seconds-scale.
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import liquid
from liquid import Liquid, dam_break, drop, make_liquid, pour


def small_flip(**kw):
    kw.setdefault("size", (1.2, 0.6, 0.9))
    kw.setdefault("resolution", (24, 12, 18))
    return dam_break(method="flip", **kw)


def small_sph(**kw):
    kw.setdefault("size", (1.2, 0.6, 0.9))
    kw.setdefault("resolution", (24, 12, 18))
    return dam_break(method="sph", **kw)


class TestValidation(unittest.TestCase):
    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            Liquid(method="mantaflow")
        with self.assertRaises(ValueError):
            Liquid(size=(0, 1, 1))
        with self.assertRaises(ValueError):
            Liquid(flip_ratio=1.5)
        with self.assertRaises(ValueError):
            Liquid(resolution=(128, 128, 128))
        sim = Liquid(size=(1, 1, 1), resolution=(10, 10, 10))
        with self.assertRaises(ValueError):
            sim.fill_box((0.5, 0, 0), (0.4, 1, 1))
        with self.assertRaises(ValueError):
            sim.step(-1)
        with self.assertRaises(ValueError):
            make_liquid("tsunami")

    def test_empty_sim_steps_and_stats(self):
        sim = Liquid(size=(1, 1, 1), resolution=(10, 10, 10))
        sim.step(1 / 24)
        stats = sim.stats()
        self.assertEqual(stats.particles, 0)
        self.assertAlmostEqual(stats.time, 1 / 24)


class TestFlip(unittest.TestCase):
    def test_dam_break_advances_and_falls(self):
        sim = small_flip()
        before = sim.stats()
        self.assertGreater(before.particles, 1000)
        for _ in range(18):
            sim.step(1 / 24)
        after = sim.stats()
        # front moved right, column height fell, centroid moved right
        self.assertGreater(after.bbox_max[0], before.bbox_max[0] + 0.2)
        # bulk height fell (bbox top is one run-up splash particle
        # at the far wall by now, which is real dam-break behaviour)
        self.assertLess(after.centroid[2], before.centroid[2])
        self.assertGreater(after.centroid[0], before.centroid[0])
        # stayed inside the domain, finite, moving but not exploding
        self.assertGreaterEqual(after.bbox_min[2], 0.0)
        self.assertLessEqual(after.bbox_max[0], 1.2)
        self.assertTrue(math.isfinite(after.kinetic_energy))
        self.assertGreater(after.max_speed, 0.5)
        self.assertLess(after.max_speed, 8.0)
        self.assertEqual(after.particles, before.particles)

    def test_pressure_projection_is_divergence_free(self):
        sim = small_flip()
        for _ in range(6):
            sim.step(1 / 24)
            # measured on the projected MAC grid, 1/s
            self.assertLess(sim.stats().divergence_rms, 0.01)

    def test_pic_and_flip_both_stable(self):
        for ratio in (0.0, 0.5, 1.0):
            sim = small_flip(flip_ratio=ratio)
            for _ in range(8):
                sim.step(1 / 24)
            stats = sim.stats()
            self.assertLess(stats.max_speed, 8.0, f"flip_ratio={ratio}")
            self.assertGreater(stats.bbox_max[0], 0.45)

    def test_obstacle_blocks_flow(self):
        sim = Liquid(method="flip", size=(1.2, 0.6, 0.9),
                     resolution=(24, 12, 18))
        sim.add_obstacle((0.55, 0.0, 0.0), (0.65, 0.6, 0.9))
        sim.fill_box((0.02, 0.02, 0.02), (0.42, 0.58, 0.65))
        for _ in range(12):
            sim.step(1 / 24)
        # no particle inside the wall slab
        inside = [p for p in sim.positions()
                  if 0.55 < p[0] < 0.65 and p[2] < 0.9]
        self.assertEqual(inside, [])

    def test_drop_splashes(self):
        sim = drop(size=(0.9, 0.9, 0.9), resolution=(18, 18, 18))
        before = sim.stats()
        for _ in range(12):
            sim.step(1 / 24)
        after = sim.stats()
        self.assertLess(after.centroid[2], before.centroid[2])
        self.assertLess(after.max_speed, 8.0)


class TestSph(unittest.TestCase):
    def test_dam_break_settles(self):
        sim = small_sph()
        before = sim.stats()
        self.assertGreater(before.particles, 500)
        for _ in range(24):
            sim.step(1 / 24)
        after = sim.stats()
        self.assertGreater(after.bbox_max[0], 0.9)      # reached far side
        self.assertLess(after.centroid[2], before.centroid[2] - 0.15)
        self.assertGreater(after.centroid[0], before.centroid[0] + 0.2)
        self.assertLess(after.max_speed, 6.0)           # settling
        self.assertTrue(math.isfinite(after.kinetic_energy))
        # weakly compressible: density near rest, honestly reported
        self.assertLess(after.density_error, 0.25)

    def test_resting_pool_stays_put(self):
        sim = Liquid(method="sph", size=(0.8, 0.8, 0.8),
                     resolution=(16, 16, 16))
        sim.fill_box((0.02, 0.02, 0.02), (0.78, 0.78, 0.25), spacing=0.05)
        centroid0 = sim.stats().centroid
        for _ in range(12):
            sim.step(1 / 24)
        stats = sim.stats()
        self.assertLess(stats.max_speed, 1.5)
        self.assertAlmostEqual(stats.centroid[2], centroid0[2], delta=0.05)


class TestEmittersAndOutput(unittest.TestCase):
    def test_pour_emits(self):
        sim = pour(size=(0.9, 0.6, 0.9), resolution=(18, 12, 18),
                   rate=600.0)
        self.assertEqual(len(sim), 0)
        for _ in range(12):
            sim.step(1 / 24)
        self.assertGreater(len(sim), 150)
        self.assertLessEqual(len(sim), 400)

    def test_voxelize_and_exports(self):
        sim = small_flip()
        for _ in range(6):
            sim.step(1 / 24)
        density = sim.voxelize()
        self.assertEqual(density.shape, (18, 12, 24))
        self.assertGreater(float(density.max()), 0.5)
        self.assertGreater(int((density > 0.35).sum()), 50)
        velocity = sim.velocity_grid()
        self.assertEqual(velocity.shape, (18, 12, 24, 3))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            faces = sim.save_surface_obj(tmp / "surface.obj")
            self.assertGreater(faces, 100)
            self.assertIn("\nf ", (tmp / "surface.obj").read_text())
            sim.save_points_ply(tmp / "points.ply")
            lines = (tmp / "points.ply").read_text().splitlines()
            self.assertEqual(lines[0], "ply")
            # VDB export round-trips through vdb_io
            sim.to_vdb(tmp / "liquid.vdb")
            import vdb_io
            grids = vdb_io.read_vdb(tmp / "liquid.vdb")
            self.assertIn("density", grids)
            self.assertIn("velocity", grids)
            self.assertGreater(len(grids["density"]), 50)
            self.assertGreater(len(grids["velocity"]), 10)

    def test_deterministic(self):
        runs = []
        for _ in range(2):
            sim = small_flip(seed=3)
            for _ in range(4):
                sim.step(1 / 24)
            runs.append(sim.positions()[:20])
        self.assertEqual(runs[0], runs[1])

    def test_bake_frames(self):
        sim = small_flip()
        frames = sim.bake(0.25, fps=12)
        self.assertEqual(len(frames), 4)
        self.assertEqual(len(frames[0]["positions"]),
                         frames[0]["stats"].particles)


if __name__ == "__main__":
    unittest.main(verbosity=2)
