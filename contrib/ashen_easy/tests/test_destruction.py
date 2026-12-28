"""Tests for destruction.py. Run: python -m pytest this file, or plain."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from destruction import (Destructible, crate, debris_emitter, explode,
                         fracture_box, wall)
from physics import World


class TestFracture(unittest.TestCase):
    def test_chunks_tile_box_volume_and_mass_exactly(self):
        for pattern in ("shatter", "impact"):
            chunks = fracture_box((0, 0, 1), (2, 3, 2), count=25, seed=7,
                                  pattern=pattern, impact_point=(1, 0, 1),
                                  mass=30)
            self.assertEqual(len(chunks), 25)
            self.assertAlmostEqual(sum(c.volume for c in chunks), 12.0,
                                   places=9)
            self.assertAlmostEqual(sum(c.mass for c in chunks), 30.0, places=9)
            for c in chunks:                    # every chunk inside the box
                self.assertGreaterEqual(c.minimum[0], -1 - 1e-9)
                self.assertLessEqual(c.maximum[2], 2 + 1e-9)

    def test_deterministic_and_seed_matters(self):
        a = fracture_box((0, 0, 0), (2, 2, 2), 16, seed=3)
        b = fracture_box((0, 0, 0), (2, 2, 2), 16, seed=3)
        c = fracture_box((0, 0, 0), (2, 2, 2), 16, seed=4)
        self.assertEqual([x.center for x in a], [x.center for x in b])
        self.assertNotEqual([x.center for x in a], [x.center for x in c])

    def test_grid_pattern_and_impact_concentration(self):
        grid = fracture_box((0, 0, 0), (3, 3, 3), count=27, pattern="grid")
        self.assertEqual(len(grid), 27)
        impact = fracture_box((0, 0, 0), (4, 4, 4), count=32, seed=1,
                              pattern="impact", impact_point=(2, 2, 2))
        near = [c.volume for c in impact
                if c.center[0] > 0 and c.center[1] > 0]
        far = [c.volume for c in impact
               if c.center[0] < 0 and c.center[1] < 0]
        self.assertLess(sum(near) / len(near), sum(far) / len(far))


class TestDamage(unittest.TestCase):
    def test_local_damage_detaches_only_nearby(self):
        w = World()
        obj = Destructible(center=(0, 0, 1), size=(4, 1, 2), health=500,
                           name="beam").fracture(32, seed=2)
        result = obj.damage(400, point=(-2, 0, 1), radius=1.2, world=w)
        self.assertGreater(result.detached_count, 0)
        self.assertFalse(result.destroyed)
        self.assertTrue(all(c.center[0] < -0.5 for c in result.detached))
        self.assertEqual(len(w.bodies), result.detached_count)
        self.assertLess(obj.integrity, 1.0)
        self.assertGreater(obj.integrity, 0.4)

    def test_small_hit_cracks_but_detaches_nothing(self):
        obj = crate(health=100, seed=1)
        result = obj.damage(5, point=(0, 0, 0.5), radius=1.0)
        self.assertEqual(result.detached_count, 0)
        self.assertGreater(obj.crack_level, 0)
        self.assertEqual(obj.integrity, 1.0)

    def test_lethal_damage_destroys_and_chunks_settle(self):
        w = World()
        obj = crate(center=(0, 0, 0.5), health=40, chunks=18, seed=3)
        result = obj.break_apart(world=w, impulse=3.0)
        self.assertTrue(result.destroyed)
        self.assertEqual(result.detached_count, 18)
        self.assertEqual(obj.integrity, 0.0)
        for _ in range(24 * 4):
            w.step(1 / 24, substeps=2)
        for body in w.bodies:                   # rubble rests on ground
            self.assertGreaterEqual(
                body.position[2], body.half_extents[2] - 1e-6)
        speeds = [b.speed for b in w.bodies]
        self.assertLess(sum(speeds) / len(speeds), 0.6)

    def test_detached_chunks_fly_away_from_hit(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        obj = crate(center=(0, 0, 0), health=10, seed=0)
        obj.damage(50, point=(-3, 0, 0), world=w, impulse=4)
        self.assertTrue(all(b.velocity[0] > 0 for b in w.bodies))


class TestExplodeAndPresets(unittest.TestCase):
    def test_explode_pushes_bodies_mass_aware_and_breaks_wall(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        light = w.ball((2, 0, 0), radius=0.3, mass=1)
        heavy = w.ball((-2, 0, 0), radius=0.3, mass=10)
        far = w.ball((50, 0, 0), radius=0.3, mass=1)
        the_wall = wall(center=(0, 3, 1.5), health=60, seed=1)
        out = explode(w, center=(0, 0, 1), power=8, radius=6,
                      destructibles=[the_wall])
        self.assertEqual(out["bodies_pushed"], 2)
        self.assertGreater(light.speed, heavy.speed * 2)
        self.assertEqual(far.velocity, (0.0, 0.0, 0.0))
        self.assertGreater(out["chunks_detached"], 0)

    def test_debris_emitter_bursts(self):
        e = debris_emitter((0, 0, 1), count=80, seed=2)
        self.assertEqual(len(e), 80)
        e.step(1 / 24)
        self.assertGreater(len(e), 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            fracture_box((0, 0, 0), (0, 1, 1))
        with self.assertRaises(ValueError):
            fracture_box((0, 0, 0), (1, 1, 1), pattern="voronoi-ish")
        with self.assertRaises(ValueError):
            Destructible(size=(1, -1, 1))


if __name__ == "__main__":
    unittest.main()
