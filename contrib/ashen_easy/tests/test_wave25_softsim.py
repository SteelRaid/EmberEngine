"""Wave25 SOFTSIM: cloth thickness/bake cache, liquid emitter/
viscosity/inflow-outflow/bake. Small sims only (BistroClips slot).
Run: python3 tests/test_wave25_softsim.py
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloth import (Cloth, ClothError, load_cloth_cache_frame,
                   restore_cloth_cache, solidify_positions)
from liquid import Liquid, load_cache_frame, read_cache_manifest


def settle(thickness):
    c = Cloth(width=0.8, height=0.8, cols=9, rows=9, at=(0, 0, 0.35),
              orientation="horizontal", thickness=thickness, ripple=0.01)
    for _ in range(24):
        c.step(1 / 24, substeps=10)
    return c


class TestClothThicknessBake(unittest.TestCase):
    def test_cloth_thickness_offsets_ground_rest_height(self):
        thin, thick = settle(0.0), settle(0.08)
        self.assertAlmostEqual(min(p[2] for p in thin.positions), 0.0,
                               delta=1e-6)
        self.assertAlmostEqual(min(p[2] for p in thick.positions), 0.08,
                               delta=1e-6)
        self.assertEqual(thick.stats()["thickness"], 0.08)

    def test_cloth_thickness_solidify_shell_separation(self):
        c = Cloth(cols=5, rows=5)
        front, back = solidify_positions(c, thickness=0.1)
        self.assertAlmostEqual(math.dist(front[12], back[12]), 0.1,
                               delta=1e-9)

    def test_cloth_bake_cache_disk_roundtrip_and_restore(self):
        c = Cloth(width=1.0, height=0.8, cols=9, rows=7, at=(0, 0, 1.6),
                  thickness=0.03, wind=(1.5, 0, 0))
        c.pin(0, 8)
        with tempfile.TemporaryDirectory() as td:
            manifest = c.bake_to_cache(td, duration=0.5, fps=12,
                                       substeps=8)
            self.assertEqual(len(manifest["frames"]), 7)
            self.assertEqual(manifest["thickness"], 0.03)
            self.assertTrue((Path(td) / "manifest.json").exists())
            first = load_cloth_cache_frame(td, 0)
            last = load_cloth_cache_frame(td, 6)
            self.assertEqual(len(last["positions"]), 63)
            self.assertGreater(last["time"], first["time"])
            moved = max(math.dist(a, b) for a, b in
                        zip(first["positions"], last["positions"]))
            self.assertGreater(moved, 0.01)  # real baked motion
            fresh = Cloth(width=1.0, height=0.8, cols=9, rows=7,
                          at=(0, 0, 1.6), thickness=0.03)
            restore_cloth_cache(fresh, last)
            self.assertEqual([list(p) for p in fresh.positions],
                             last["positions"])
            with self.assertRaises(ClothError):
                load_cloth_cache_frame(td, 99)


def dam(flip_viscosity=0.0, steps=12):
    sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16),
                 flip_viscosity=flip_viscosity)
    sim.fill_box((0.05, 0.05, 0.05), (0.4, 0.45, 0.5))
    for _ in range(steps):
        sim.step(1 / 24)
    return sim


class TestLiquidEmitterViscosityInflowBake(unittest.TestCase):
    def test_liquid_emitter_rate_window_and_count(self):
        sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16))
        sim.add_emitter((0.4, 0.15, 0.65), (0.6, 0.35, 0.75),
                        velocity=(0, 0, -1.0), rate=480, start=0.0,
                        stop=0.5)
        for _ in range(12):
            sim.step(1 / 24)
        emitted_at_stop = sim.stats().emitted_particles
        self.assertGreater(emitted_at_stop, 150)
        self.assertLess(emitted_at_stop, 300)  # ~480/s * 0.5s
        self.assertEqual(len(sim), emitted_at_stop)
        for _ in range(6):
            sim.step(1 / 24)
        self.assertEqual(sim.stats().emitted_particles, emitted_at_stop)

    def test_liquid_viscosity_slows_flip_front_and_energy(self):
        thin, thick = dam(0.0), dam(0.08)
        self.assertLess(thick.stats().centroid[0],
                        thin.stats().centroid[0] - 0.02)
        self.assertLess(thick.stats().kinetic_energy,
                        thin.stats().kinetic_energy)

    def test_liquid_inflow_outflow_through_flow_counts(self):
        sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16))
        sim.add_inflow((0.1, 0.15, 0.65), (0.3, 0.35, 0.75),
                       velocity=(0, 0, -1.5), rate=600)
        sim.add_outflow((0, 0, 0), (1.0, 0.5, 0.08))
        for _ in range(24):
            sim.step(1 / 24)
        st = sim.stats()
        self.assertGreater(st.emitted_particles, 400)
        self.assertGreater(st.removed_particles, 100)
        self.assertEqual(len(sim),
                         st.emitted_particles - st.removed_particles)

    def test_liquid_bake_cache_manifest_and_frame_roundtrip(self):
        sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16),
                     flip_viscosity=0.02)
        sim.add_inflow((0.1, 0.15, 0.65), (0.3, 0.35, 0.75),
                       velocity=(0, 0, -1.5), rate=480)
        sim.add_outflow((0, 0, 0), (1.0, 0.5, 0.08))
        with tempfile.TemporaryDirectory() as td:
            manifest = sim.bake_to_cache(td, duration=0.5, fps=12)
            self.assertEqual(len(manifest["frames"]), 7)
            self.assertEqual(manifest["flip_viscosity"], 0.02)
            self.assertEqual(manifest["emitters"], 1)
            self.assertEqual(manifest["outflows"], 1)
            self.assertGreater(manifest["emitted_particles"], 100)
            self.assertEqual(read_cache_manifest(td)["frames"],
                             manifest["frames"])
            frame = load_cache_frame(td, 6)
            self.assertEqual(len(frame["positions"]),
                             manifest["frames"][6]["particles"])
            self.assertAlmostEqual(frame["time"], 0.5, delta=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
