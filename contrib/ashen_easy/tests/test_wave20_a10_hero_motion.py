"""Wave20 A10: external CC0 rigged glTF hero motion (KayKit Knight)."""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ashen_easy.wave20_a10_hero_motion import (  # noqa: E402
    DURATION, TAKE, Hero, verify_asset)


class ExternalRiggedHeroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = verify_asset()
        cls.hero = Hero()

    def test_licence_hashes_and_inventory(self):
        r = self.report
        self.assertTrue(r["all_ok"])
        self.assertTrue(r["licence_cc0_in_upstream_file"])
        self.assertEqual(r["joints"], 41)
        self.assertEqual(r["clip_count"], 76)
        self.assertEqual(len(r["skinned_parts"]), 6)
        self.assertEqual(set(r["attachments"]),
                         {"1H_Sword", "Badge_Shield", "Knight_Helmet",
                          "Knight_Cape"})
        self.assertEqual(r["texture_px"], [1024, 1024])
        self.assertEqual((r["hero_vertices"], r["hero_triangles"]),
                         (4920, 5274))
        # Ashen loader agrees on clips/skins; its merged Model drops
        # JOINTS/WEIGHTS for this mixed file -- measured, not hidden.
        self.assertEqual(r["formats_crosscheck"]["animations"], 76)
        self.assertFalse(r["formats_crosscheck"]["has_skinning"])

    def test_bind_pose_is_exact_and_clips_deform(self):
        h = self.hero
        tpose = h.evaluate_clip("T-Pose", 0.0)
        # float32 inverse-bind matrices: exact to <1e-5 m, not bit-exact
        self.assertLess(float(np.abs(
            tpose["positions"] - h.bind["positions"]).max()), 1e-5)
        for clip in ("Idle", "Walking_A", "Running_A",
                     "1H_Melee_Attack_Chop", "Cheer", "Death_B"):
            posed = h.evaluate_clip(clip, h.clips[clip]["duration"] / 2)
            disp = np.linalg.norm(
                posed["positions"] - h.bind["positions"], axis=1)
            self.assertTrue(np.isfinite(posed["positions"]).all(), clip)
            self.assertGreater(float(disp.mean()), 0.05, clip)
            self.assertGreater(float(disp.max()), 0.5, clip)

    def test_all_76_clips_evaluate_finite(self):
        for name, clip in self.hero.clips.items():
            posed = self.hero.evaluate_clip(name, clip["duration"] / 2)
            self.assertTrue(np.isfinite(posed["positions"]).all(), name)
            self.assertLess(float(posed["positions"][:, 1].max()), 3.5,
                            name)

    def test_skin_weights_and_attachments_follow_joints(self):
        h = self.hero
        for part in h.parts:
            if part["skinned"]:
                self.assertTrue(np.allclose(
                    part["weights"].sum(1), 1.0, atol=1e-4), part["name"])
        # sword centroid tracks the right hand between idle and chop
        idle = h.evaluate_clip("Idle", 0.0)
        chop = h.evaluate_clip("1H_Melee_Attack_Chop", 0.53)
        for posed in (idle, chop):
            a, b = posed["ranges"]["1H_Sword"]
            centroid = posed["positions"][a:b].mean(0)
            hand = posed["joint_world"]["hand.r"]
            self.assertLess(float(np.linalg.norm(centroid - hand)), 1.2)
        a, b = idle["ranges"]["1H_Sword"]
        moved = float(np.linalg.norm(
            chop["positions"][a:b].mean(0)
            - idle["positions"][a:b].mean(0)))
        self.assertGreater(moved, 0.3)

    def test_take_sequence_travel_and_crossfade(self):
        h = self.hero
        labels = [h.evaluate(t)["clip"]
                  for t in (0.4, 1.35, 2.7, 4.05, 5.2, 6.5)]
        self.assertEqual(labels, [c for c, _, _, _ in TAKE])
        end = h.evaluate(DURATION)
        self.assertAlmostEqual(end["travel_x"], 6.614, places=2)
        self.assertAlmostEqual(DURATION, 6.901, places=3)
        # no pose pop across segment boundaries (crossfade at work)
        acc = 0.0
        for _clip, secs, _speed, _loop in TAKE[:-1]:
            acc += secs
            b = h.evaluate(acc - 1 / 12)
            a = h.evaluate(acc + 1 / 12)
            # pose-only step: remove the travel translation between frames
            step = float(np.linalg.norm(
                (a["positions"] - [a["travel_x"], 0, 0])
                - (b["positions"] - [b["travel_x"], 0, 0]),
                axis=1).mean())
            self.assertLess(step, 0.35, acc)


if __name__ == "__main__":
    unittest.main()
