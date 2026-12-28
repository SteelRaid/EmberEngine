"""Depth tests for liquid FLIP/SPH + surface (Blender-shaped).

APIC transfer, FLIP viscosity, surface tension (both solvers),
moving obstacles, outflow, reseeding, exact state resume, disk
bake cache, SDF level-set surface, Taubin smoothing, vertex
velocities/curvature, and foam/spray/bubble secondaries.
Run: python -m unittest tests.test_liquid_depth (or plain file).
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from liquid import (Liquid, dam_break, drop, load_cache_frame,
                    read_cache_manifest)
from liquid_surface import FoamSpray, sdf_field, surface_mesh

DAM = dict(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))


def droplet(method="sph", gamma=0.5, transfer="flip"):
    sim = Liquid(method=method, size=(1.2, 1.2, 1.2),
                 resolution=(24, 24, 24), gravity=(0, 0, 0),
                 surface_tension=gamma, transfer=transfer)
    sim.fill_box((0.25, 0.45, 0.45), (0.95, 0.75, 0.75), spacing=0.04)
    p = sim._pos
    keep = ((p[:, 0] - 0.6) / 0.35) ** 2 \
        + ((p[:, 1] - 0.6) / 0.15) ** 2 \
        + ((p[:, 2] - 0.6) / 0.15) ** 2 <= 1
    sim._pos, sim._vel, sim._affine = p[keep], sim._vel[keep], \
        sim._affine[keep]
    return sim


def aspect(sim):
    ext = sim._pos.max(axis=0) - sim._pos.min(axis=0)
    return float(ext[0] / ext[1])


class TestValidation(unittest.TestCase):
    def test_bad_depth_inputs(self):
        with self.assertRaises(ValueError):
            Liquid(transfer="mpm")
        with self.assertRaises(ValueError):
            Liquid(flip_viscosity=-0.1)
        with self.assertRaises(ValueError):
            Liquid(surface_tension=-1)
        sim = Liquid(size=(1, 1, 1), resolution=(10, 10, 10))
        with self.assertRaises(ValueError):
            sim.add_outflow((0.5, 0, 0), (0.4, 1, 1))
        with self.assertRaises(ValueError):
            surface_mesh(sim, method="metaballs")


class TestApic(unittest.TestCase):
    def test_shear_gradient_reconstructed(self):
        sim = Liquid(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18),
                     gravity=(0, 0, 0), transfer="apic")
        sim.fill_box((0.3, 0.1, 0.2), (0.9, 0.5, 0.7), spacing=0.0275)
        sim._vel = np.stack([2 * sim._pos[:, 2],
                             np.zeros(len(sim)), np.zeros(len(sim))],
                            axis=1)
        sim.step(1 / 240, substeps=1)
        # C[0,2] = dvx/dz = 2 (regularised reconstruction: ~1.5)
        self.assertGreater(float(sim._affine[:, 0, 2].mean()), 1.0)
        self.assertLess(float(sim._affine[:, 0, 2].mean()), 2.5)
        self.assertLess(sim.stats().max_speed, 2.0)

    def test_apic_dam_stable_less_dissipative_than_pic(self):
        results = {}
        for transfer in ("pic", "apic"):
            sim = dam_break(transfer=transfer, **DAM)
            for _ in range(18):
                sim.step(1 / 24)
            results[transfer] = sim.stats()
            self.assertLess(results[transfer].max_speed, 8.0)
            self.assertLess(results[transfer].divergence_rms, 0.01)
            self.assertGreater(results[transfer].bbox_max[0], 1.0)
        self.assertGreater(results["apic"].kinetic_energy,
                           results["pic"].kinetic_energy)


class TestViscosityAndTension(unittest.TestCase):
    def test_flip_viscosity_slows_front(self):
        fronts, energies = [], []
        for nu in (0.0, 0.1):
            sim = dam_break(transfer="pic", flip_viscosity=nu, **DAM)
            for _ in range(8):
                sim.step(1 / 24)
            fronts.append(sim.stats().bbox_max[0])
            energies.append(sim.stats().kinetic_energy)
        self.assertLess(fronts[1], fronts[0] - 0.1)
        self.assertLess(energies[1], energies[0] * 0.6)

    def test_sph_surface_tension_rounds_droplet(self):
        still = droplet("sph", gamma=0.0)
        tense = droplet("sph", gamma=0.5)
        a0 = aspect(tense)
        for _ in range(24):
            still.step(1 / 24)
            tense.step(1 / 24)
        self.assertGreater(a0, 2.2)
        self.assertLess(aspect(tense), a0 - 0.7)
        self.assertLess(aspect(tense), aspect(still) - 0.7)
        # centroid stays put (no net force), speeds stay sane
        self.assertAlmostEqual(tense.stats().centroid[0], 0.6,
                               delta=0.05)
        self.assertLess(tense.stats().max_speed, 2.0)

    def test_flip_surface_tension_rounds_droplet(self):
        sim = droplet("flip", gamma=0.072)   # water
        a0 = aspect(sim)
        for _ in range(24):
            sim.step(1 / 24)
        self.assertLess(aspect(sim), a0 - 0.4)
        self.assertLess(sim.stats().max_speed, 4.0)
        self.assertLess(sim.stats().divergence_rms, 0.01)


class TestObstaclesOutflowReseed(unittest.TestCase):
    def test_moving_obstacle_pushes_pool(self):
        sim = Liquid(size=(1.2, 0.6, 0.6), resolution=(24, 12, 12))
        sim.fill_box((0.05, 0.05, 0.02), (1.15, 0.55, 0.3))
        sim.add_obstacle((0.1, 0.0, 0.0), (0.2, 0.6, 0.6),
                         velocity=(0.5, 0, 0))
        centroid0 = sim.stats().centroid[0]
        for _ in range(24):
            sim.step(1 / 24)
        lo, hi = sim.obstacles[0]
        self.assertAlmostEqual(lo[0], 0.6, delta=0.03)
        self.assertGreater(sim.stats().centroid[0], centroid0 + 0.08)
        inside = [p for p in sim.positions() if lo[0] < p[0] < hi[0]]
        self.assertEqual(inside, [])

    def test_moving_obstacle_bounces_off_wall(self):
        sim = Liquid(size=(1.0, 0.5, 0.5), resolution=(20, 10, 10))
        sim.fill_box((0.05, 0.05, 0.02), (0.4, 0.45, 0.2))
        sim.add_obstacle((0.85, 0.0, 0.0), (0.95, 0.5, 0.5),
                         velocity=(0.5, 0, 0))
        for _ in range(12):
            sim.step(1 / 24)
        self.assertLessEqual(sim.obstacles[0][1][0], 1.0)
        self.assertLess(sim._obstacle_vel[0][0], 0)   # reversed

    def test_outflow_removes_and_counts(self):
        sim = dam_break(**DAM)
        sim.add_outflow((1.0, 0, 0), (1.2, 0.6, 0.9))
        n0 = len(sim)
        for _ in range(24):
            sim.step(1 / 24)
        stats = sim.stats()
        self.assertGreater(stats.removed_particles, 500)
        self.assertEqual(len(sim) + stats.removed_particles, n0)
        self.assertTrue(all(p[0] < 1.0 for p in sim.positions()))

    def test_reseed_fills_holes_without_inflating(self):
        sim = Liquid(size=(1, 1, 1), resolution=(20, 20, 20),
                     gravity=(0, 0, 0))
        sim.fill_box((0.1, 0.1, 0.1), (0.9, 0.9, 0.5))
        n0 = len(sim)
        # clump: collapse every second particle onto its neighbour
        sim._pos[::2] = sim._pos[1::2][:len(sim._pos[::2])]
        added, removed = sim.reseed()
        self.assertGreater(added, 100)
        self.assertLess(abs(len(sim) - n0) / n0, 0.2)
        sim.step(1 / 24)
        self.assertTrue(math.isfinite(sim.stats().kinetic_energy))


class TestStateAndCache(unittest.TestCase):
    def test_state_resume_bit_identical(self):
        def make():
            sim = dam_break(transfer="apic", surface_tension=0.1,
                            **DAM)
            sim.add_obstacle((0.8, 0, 0), (0.9, 0.6, 0.4),
                             velocity=(0.1, 0, 0))
            sim.add_emitter((0.1, 0.2, 0.8), (0.3, 0.4, 0.88),
                            rate=300)
            return sim
        a = make()
        for _ in range(4):
            a.step(1 / 24)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            a.save_state(path)
            b = Liquid.load_state(path)
            self.assertEqual(b.transfer, "apic")
            self.assertEqual(len(b.obstacles), 1)
            self.assertEqual(len(b.emitters), 1)
            for _ in range(4):
                a.step(1 / 24)
                b.step(1 / 24)
            self.assertEqual(len(a), len(b))
            self.assertEqual(float(np.abs(a._pos - b._pos).max()), 0.0)
            self.assertAlmostEqual(a.time, b.time)

    def test_bake_to_cache_roundtrip(self):
        sim = dam_break(**DAM)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            manifest = sim.bake_to_cache(cache, 0.25, fps=12,
                                         surface=True,
                                         surface_method="sdf")
            self.assertEqual(len(manifest["frames"]), 4)
            self.assertTrue(all(e["surface_watertight"]
                                for e in manifest["frames"]))
            self.assertEqual(read_cache_manifest(cache)["fps"], 12)
            frame = load_cache_frame(cache, 3)
            self.assertAlmostEqual(frame["time"], 0.25, delta=1e-6)
            self.assertEqual(len(frame["positions"]),
                             manifest["frames"][3]["particles"])
            self.assertTrue((cache / "surface_0003.obj").is_file())
            with self.assertRaises(ValueError):
                load_cache_frame(cache, 99)


class TestSdfSurface(unittest.TestCase):
    def sphere_sim(self, velocity=(0, 0, 0)):
        sim = Liquid(size=(1.2, 1.2, 1.2), resolution=(24, 24, 24),
                     gravity=(0, 0, 0))
        sim.fill_sphere((0.6, 0.6, 0.6), 0.35, spacing=0.04,
                        velocity=velocity)
        return sim

    def test_sdf_sphere_volume_watertight(self):
        sim = self.sphere_sim()
        mesh = surface_mesh(sim, method="sdf")
        exact = 4 / 3 * math.pi * 0.35 ** 3
        self.assertTrue(mesh.is_watertight())
        self.assertLess(abs(mesh.volume() - exact) / exact, 0.05)
        field, origin, spacing = sdf_field(sim)
        self.assertEqual(field.shape, (26, 26, 26))   # padded
        self.assertGreater(float(field.max()), 0)
        self.assertLess(float(field.min()), 0)

    def test_taubin_preserves_volume_reduces_area(self):
        sim = self.sphere_sim()
        raw = surface_mesh(sim, method="sdf")
        smooth = surface_mesh(sim, method="sdf", taubin=8)
        self.assertTrue(smooth.is_watertight())
        self.assertLess(abs(smooth.volume() - raw.volume())
                        / raw.volume(), 0.03)
        self.assertLess(smooth.area(), raw.area())

    def test_vertex_velocities_and_curvature(self):
        sim = self.sphere_sim(velocity=(1.0, 0.0, 0.0))
        mesh = surface_mesh(sim, method="sdf", velocities=True)
        self.assertEqual(len(mesh.velocities), len(mesh.vertices))
        mean_vx = float(np.mean([v[0] for v in mesh.velocities]))
        self.assertAlmostEqual(mean_vx, 1.0, delta=0.05)
        self.assertAlmostEqual(mesh.stats()["mean_vertex_speed"],
                               1.0, delta=0.05)
        curvature = mesh.curvature()
        self.assertEqual(len(curvature), len(mesh.vertices))
        # convex droplet: mean curvature positive (scalloped SDF
        # surface makes per-vertex values noisy; analytic check
        # below is the quantitative one)
        self.assertGreater(float(np.mean(curvature)), 0.5)
        from liquid_surface import marching_cubes
        n = 41
        ax = np.linspace(-1, 1, n)
        zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
        analytic = marching_cubes(
            0.63 - np.sqrt(xx ** 2 + yy ** 2 + zz ** 2), iso=0.0,
            origin=(-1, -1, -1), spacing=(2 / 40,) * 3)
        mean_h = float(np.mean(analytic.curvature()))
        # sphere H = 1/r = 1.59; cotan on fan triangles: ~15% low
        self.assertAlmostEqual(mean_h, 1 / 0.63, delta=0.45)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.ply"
            mesh.save_ply(path)
            text = path.read_text()
        self.assertIn("property float vx", text)
        self.assertIn(f"element face {len(mesh.faces)}", text)

    def test_liquid_save_surface_obj_sdf(self):
        sim = dam_break(**DAM)
        sim.step(1 / 24)
        with tempfile.TemporaryDirectory() as tmp:
            faces = sim.save_surface_obj(Path(tmp) / "sdf.obj",
                                         method="sdf")
            self.assertGreater(faces, 100)


class TestBubbles(unittest.TestCase):
    def test_drop_spawns_bubbles_that_surface_to_foam(self):
        sim = drop(size=(1.0, 1.0, 1.0), resolution=(20, 20, 20))
        foam = FoamSpray()
        for _ in range(36):
            sim.step(1 / 24)
            foam.spawn_from(sim, 1 / 24)
            foam.step(1 / 24, sim)
        stats = foam.stats()
        self.assertGreater(stats["spawned"]["bubble"], 20)
        self.assertGreater(stats["converted_bubble_to_foam"], 20)
        self.assertEqual(stats["total"], stats["foam"]
                         + stats["spray"] + stats["bubble"])
        for p in foam.positions("bubble"):
            self.assertTrue(all(math.isfinite(c) for c in p))

    def test_bubble_amount_zero_and_kind_validation(self):
        sim = drop(size=(1.0, 1.0, 1.0), resolution=(20, 20, 20))
        for _ in range(18):
            sim.step(1 / 24)
        foam = FoamSpray(bubble_amount=0.0)
        foam.spawn_from(sim, 1 / 24)
        self.assertEqual(foam.stats()["spawned"]["bubble"], 0)
        with self.assertRaises(ValueError):
            foam.positions("bubbles")
        with self.assertRaises(ValueError):
            FoamSpray(bubble_rise=-1)

    def test_secondaries_collide_with_obstacle(self):
        sim = dam_break(**DAM)
        sim.add_obstacle((0.7, 0.0, 0.0), (0.85, 0.6, 0.9))
        foam = FoamSpray(amount=3.0)
        for _ in range(30):
            sim.step(1 / 24)
            foam.spawn_from(sim, 1 / 24)
            foam.step(1 / 24, sim)
        self.assertGreater(len(foam), 0)
        inside = [p for p in foam.positions()
                  if 0.7 < p[0] < 0.85 and 0 < p[2] < 0.9]
        self.assertEqual(inside, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
