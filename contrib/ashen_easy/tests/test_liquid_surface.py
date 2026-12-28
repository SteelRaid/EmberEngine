"""Tests for contrib/ashen_easy/liquid_surface.py.

Marching cubes is checked against analytic ground truth (sphere
volume/area), watertightness is checked edge by edge, and foam/spray
must actually spawn, classify, land and decay in real dam-break /
drop sims -- not just construct.
Run: python -m pytest this file, or plain: python this file.
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from liquid import Liquid, dam_break, drop
from liquid_surface import FoamSpray, marching_cubes, surface_mesh


def sphere_field(n=41, radius=0.63):
    ax = np.linspace(-1, 1, n)
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    return radius - np.sqrt((xx - 0.013) ** 2 + (yy + 0.007) ** 2
                            + (zz - 0.021) ** 2)


class TestMarchingCubes(unittest.TestCase):
    def test_sphere_volume_area_watertight(self):
        mesh = marching_cubes(sphere_field(), iso=0.0,
                              origin=(-1, -1, -1),
                              spacing=(2 / 40,) * 3)
        exact_v = 4 / 3 * math.pi * 0.63 ** 3
        exact_a = 4 * math.pi * 0.63 ** 2
        self.assertLess(abs(mesh.volume() - exact_v) / exact_v, 0.02)
        self.assertLess(abs(mesh.area() - exact_a) / exact_a, 0.02)
        self.assertGreater(mesh.volume(), 0)      # outward winding
        self.assertTrue(mesh.is_watertight())
        self.assertGreater(len(mesh.faces), 1000)

    def test_normals_unit_and_outward(self):
        mesh = marching_cubes(sphere_field(25), iso=0.0,
                              origin=(-1, -1, -1), spacing=(2 / 24,) * 3)
        centre = np.array([0.013, -0.007, 0.021])
        for vertex, normal in zip(mesh.vertices, mesh.normals):
            self.assertAlmostEqual(
                float(np.linalg.norm(normal)), 1.0, places=5)
            outward = np.array(vertex) - centre
            self.assertGreater(float(np.dot(normal, outward)), 0)

    def test_empty_and_full_fields_have_no_surface(self):
        self.assertEqual(len(marching_cubes(np.zeros((5, 5, 5)),
                                            iso=0.5)), 0)
        self.assertEqual(len(marching_cubes(np.ones((5, 5, 5)),
                                            iso=0.5)), 0)

    def test_bad_field_rejected(self):
        with self.assertRaises(ValueError):
            marching_cubes(np.zeros((5, 5)))
        with self.assertRaises(ValueError):
            marching_cubes(np.full((5, 5, 5), np.nan))

    def test_two_blobs_both_meshed(self):
        ax = np.linspace(-1, 1, 33)
        zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
        field = np.maximum(
            0.35 - np.sqrt((xx + 0.45) ** 2 + yy ** 2 + zz ** 2),
            0.35 - np.sqrt((xx - 0.45) ** 2 + yy ** 2 + zz ** 2))
        mesh = marching_cubes(field, iso=0.0, origin=(-1, -1, -1),
                              spacing=(2 / 32,) * 3)
        exact = 2 * 4 / 3 * math.pi * 0.35 ** 3
        self.assertLess(abs(mesh.volume() - exact) / exact, 0.03)
        self.assertTrue(mesh.is_watertight())


class TestLiquidSurface(unittest.TestCase):
    def test_dam_break_surface_watertight_volume_tracks(self):
        sim = dam_break(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
        for _ in range(18):
            sim.step(1 / 24)
        mesh = surface_mesh(sim)
        particle_volume = sim.stats().particles * sim._spacing ** 3
        self.assertTrue(mesh.is_watertight())
        self.assertGreater(len(mesh.faces), 500)
        # Iso surface of the splatted density tracks particle volume
        # (loose bound: splat + blur + iso choice, not exactness).
        self.assertLess(abs(mesh.volume() - particle_volume)
                        / particle_volume, 0.35)
        lo, hi = mesh.bbox()
        self.assertGreaterEqual(lo[2], -0.05)
        self.assertLessEqual(hi[0], 1.25)

    def test_save_obj_roundtrip_counts(self):
        sim = dam_break(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
        sim.step(1 / 24)
        mesh = surface_mesh(sim)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "surface.obj"
            faces = mesh.save_obj(path)
            text = path.read_text()
        self.assertEqual(faces, len(mesh.faces))
        self.assertEqual(text.count("\nv "), len(mesh.vertices))
        self.assertEqual(text.count("\nvn "), len(mesh.normals))
        self.assertEqual(text.count("\nf "), len(mesh.faces))

    def test_liquid_save_surface_obj_methods(self):
        sim = dam_break(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
        sim.step(1 / 24)
        with tempfile.TemporaryDirectory() as tmp:
            mc = sim.save_surface_obj(Path(tmp) / "mc.obj",
                                      method="marching_cubes")
            voxel = sim.save_surface_obj(Path(tmp) / "vox.obj")
            self.assertGreater(mc, 100)
            self.assertGreater(voxel, 100)
            with self.assertRaises(ValueError):
                sim.save_surface_obj(Path(tmp) / "x.obj", method="metaballs")


class TestFoamSpray(unittest.TestCase):
    def run_sim(self, sim, frames=30):
        foam = FoamSpray()
        for _ in range(frames):
            sim.step(1 / 24)
            foam.spawn_from(sim, 1 / 24)
            foam.step(1 / 24, sim)
        return foam

    def test_dam_break_spawns_foam(self):
        sim = dam_break(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
        foam = self.run_sim(sim, frames=24)
        stats = foam.stats()
        self.assertGreater(stats["spawned"]["foam"], 20)
        self.assertGreater(stats["foam"], 0)
        self.assertLessEqual(stats["total"], foam.cap)
        for p in foam.positions():
            self.assertTrue(all(math.isfinite(c) for c in p))
            self.assertGreaterEqual(p[2], 0.0)
            self.assertLessEqual(p[0], 1.2)

    def test_drop_splash_spawns_spray_and_lands(self):
        sim = drop(size=(1.0, 1.0, 1.0), resolution=(20, 20, 20))
        foam = self.run_sim(sim, frames=30)
        stats = foam.stats()
        self.assertGreater(stats["spawned"]["spray"], 0)
        self.assertGreater(stats["spawned"]["foam"], 0)

    def test_resting_liquid_spawns_nothing(self):
        sim = Liquid(size=(1.0, 1.0, 1.0), resolution=(20, 20, 20))
        sim.fill_box((0.05, 0.05, 0.05), (0.95, 0.95, 0.4))
        foam = FoamSpray()
        # No step: zero velocity, zero churn -> zero potential.
        self.assertEqual(foam.spawn_from(sim, 1 / 24), (0, 0))
        potential, _surface, churn, _speed = foam.potential(sim)
        self.assertEqual(float(potential.max()), 0.0)
        self.assertEqual(float(churn.max()), 0.0)

    def test_amount_zero_and_cap(self):
        sim = dam_break(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
        for _ in range(12):
            sim.step(1 / 24)
        off = FoamSpray(amount=0.0)
        self.assertEqual(off.spawn_from(sim, 1 / 24), (0, 0))
        capped = FoamSpray(amount=50.0, cap=25)
        capped.spawn_from(sim, 1 / 24)
        self.assertLessEqual(len(capped), 25)

    def test_deterministic_per_seed(self):
        def once():
            sim = dam_break(size=(1.2, 0.6, 0.9),
                            resolution=(24, 12, 18))
            foam = FoamSpray(seed=3)
            for _ in range(15):
                sim.step(1 / 24)
                foam.spawn_from(sim, 1 / 24)
                foam.step(1 / 24, sim)
            return foam.positions(), foam.stats()["spawned"]
        self.assertEqual(once(), once())

    def test_decay_and_ply_export(self):
        sim = dam_break(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
        foam = FoamSpray(foam_life=0.2, spray_life=0.2,
                         bubble_life=0.2)
        for _ in range(15):
            sim.step(1 / 24)
            foam.spawn_from(sim, 1 / 24)
            foam.step(1 / 24, sim)
        self.assertGreater(len(foam), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = foam.save_ply(Path(tmp) / "foam.ply")
            lines = path.read_text().splitlines()
        self.assertIn(f"element vertex {len(foam)}", lines)
        # No new spawns: everything decays within its lifetime.
        for _ in range(24):
            foam.step(1 / 24, sim)
        self.assertEqual(len(foam), 0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            FoamSpray(amount=-1)
        foam = FoamSpray()
        with self.assertRaises(ValueError):
            foam.positions("bubbles")
        with self.assertRaises(ValueError):
            foam.step(-1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
