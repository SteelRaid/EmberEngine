"""Tests for wave16_a12cloth_character (cloth on animated character).

Run: python3 -m unittest tests.test_wave16_a12cloth_character
 or: python3 tests/test_wave16_a12cloth_character.py
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from wave16_a12cloth_character import (
    CharacterCloth, LocomotionCharacter, cape_on_character, rust_status)


class TestCharacter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.char = LocomotionCharacter(speed=1.5)

    def test_capsules_cover_body(self):
        caps = self.char.capsules(0.3)
        self.assertEqual(len(caps), 11)
        names = {c["name"] for c in caps}
        self.assertTrue({"torso_low", "torso_high", "head", "thigh.L",
                         "shin.R", "upper_arm.L"} <= names)
        for cap in caps:
            self.assertGreater(cap["radius"], 0.03)
            self.assertLess(cap["radius"], 0.25)

    def test_joints_actually_move(self):
        feet, hands, hips = [], [], []
        for i in range(25):
            joints = self.char.joints(i * 0.08)
            feet.append(joints["shin.L"][1])
            hands.append(joints["forearm.L"][1])
            hips.append(joints["hips"][0])
        for track, min_range in ((feet, 0.25), (hands, 0.2), (hips, 0.04)):
            arr = np.array(track)
            self.assertGreater(float((arr.max(0) - arr.min(0)).max()),
                               min_range)

    def test_anchors_follow_shoulders(self):
        a0 = self.char.cape_anchors(0.0, 21)
        a1 = self.char.cape_anchors(0.4, 21)
        self.assertEqual(a0.shape, (21, 3))
        self.assertGreater(float(np.abs(a1 - a0).max()), 0.02)
        # Behind the back: anchor centre y is well behind shoulder y.
        shoulder_y = self.char.joints(0.0)["upper_arm.L"][0][1]
        self.assertLess(float(a0[10][1]), shoulder_y - 0.1)


class TestCapeLayout(unittest.TestCase):
    def test_10k_counts(self):
        hero = cape_on_character(cols=101, rows=101)
        self.assertEqual(hero.particle_count, 10201)
        self.assertEqual(hero.constraint_counts(),
                         {"structural": 20200, "shear": 20000,
                          "bend": 19998})
        self.assertEqual(len(hero.faces), 20000)

    def test_starts_clear_of_body(self):
        hero = cape_on_character(cols=41, rows=41)
        pen, _ = hero.penetration()
        self.assertLess(pen, 0.0)

    def test_mesh_and_stripes(self):
        hero = cape_on_character(cols=21, rows=21)
        pos, normals, faces = hero.mesh_data()
        self.assertEqual(pos.shape, (441, 3))
        self.assertEqual(len(faces), 2 * len(hero.faces))
        self.assertTrue(np.allclose(np.linalg.norm(normals, axis=1), 1.0,
                                    atol=1e-6))
        stripes = hero.stripe_faces(bands=5, hem_rows=3)
        self.assertEqual(len(stripes), 6)
        total = sum(len(f) for _, f in stripes)
        self.assertEqual(total, 2 * len(hero.faces))

    def test_validation(self):
        with self.assertRaises(ValueError):
            cape_on_character(cols=2)
        with self.assertRaises(ValueError):
            cape_on_character(backend="gpu")
        hero = cape_on_character(cols=11, rows=11)
        with self.assertRaises(ValueError):
            hero.step(0.0)
        with self.assertRaises(ValueError):
            LocomotionCharacter(speed=99)


@unittest.skipUnless(rust_status()["available"], "Rust cloth core missing")
class TestRustSimulation(unittest.TestCase):
    def test_two_seconds_stable_on_character(self):
        hero = cape_on_character(cols=41, rows=41)
        self.assertEqual(hero.backend, "rust")
        hem_y = []
        for f in range(120):                     # 2.0 s at 60 fps
            hero.step(1 / 60)
            self.assertTrue(hero.last_stats["finite"])
            if f >= 30 and f % 15 == 0:
                d = hero.diagnostics()
                self.assertLess(d["mean_strain"], 0.03)
                self.assertLess(d["max_strain"], 0.6)
                self.assertLess(d["penetration_max"], 0.001)
                self.assertLess(d["pin_anchor_error"], 1e-9)
                hem_y.append(d["hem_centre"][1])
        self.assertAlmostEqual(hero.time, 2.0, places=9)
        # Cape streams behind the character (-Y) and flaps.
        self.assertLess(min(hem_y), -0.7)
        self.assertGreater(max(hem_y) - min(hem_y), 0.05)

    def test_pins_track_moving_anchors_exactly(self):
        hero = cape_on_character(cols=31, rows=31)
        start = hero.character.cape_anchors(0.0, hero.cols)
        moved = 0.0
        for _ in range(45):
            hero.step(1 / 60)
            now = hero.character.cape_anchors(hero.time, hero.cols)
            moved = max(moved, float(np.abs(now - start).max()))
        anchors = hero.character.cape_anchors(hero.time, hero.cols)
        err = np.linalg.norm(hero.positions[:hero.cols] - anchors, axis=1)
        self.assertLess(float(err.max()), 1e-9)
        # Anchors really moved during the run (gait is cyclic, so the
        # end pose alone can resemble the start).
        self.assertGreater(moved, 0.02)

    def test_deterministic(self):
        runs = []
        for _ in range(2):
            hero = cape_on_character(cols=25, rows=25)
            for _ in range(40):
                hero.step(1 / 60)
            runs.append(hero.positions.copy())
        self.assertTrue(np.array_equal(runs[0], runs[1]))

    def test_self_collision_and_contacts_reported(self):
        hero = cape_on_character(cols=31, rows=31, wind=(0.0, -0.4, 0.0),
                                 wind_ramp=0.0)
        contacts = 0
        for _ in range(90):
            hero.step(1 / 60)
            contacts += hero.last_stats["contacts"]
            self.assertIsNotNone(hero.last_stats["self_contacts"])
        # Weak wind: cape hangs against legs/butt -> real body contact.
        self.assertGreater(contacts, 0)
        d = hero.diagnostics()
        self.assertTrue(d["finite"])
        self.assertLess(d["max_strain"], 0.8)

    def test_bake_frames_and_snapshots(self):
        hero = cape_on_character(cols=21, rows=21)
        frames = hero.bake(duration=0.5, fps=30, snapshot_times=[0.0, 0.5])
        self.assertEqual(len(frames), 16)
        self.assertIn("positions", frames[0])
        self.assertIn("positions", frames[-1])
        self.assertNotIn("positions", frames[5])
        self.assertTrue(all(math.isfinite(f["diagnostics"]["mean_strain"])
                            for f in frames))


class TestFallback(unittest.TestCase):
    def test_fallback_steps_and_pins_follow(self):
        hero = cape_on_character(cols=21, rows=21, backend="fallback")
        self.assertEqual(hero.backend, "fallback")
        for _ in range(30):
            hero.step(1 / 60)
        d = hero.diagnostics()
        self.assertTrue(d["finite"])
        self.assertLess(d["pin_anchor_error"], 1e-9)
        self.assertLess(d["mean_strain"], 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
