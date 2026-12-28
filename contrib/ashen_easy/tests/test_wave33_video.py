"""Tests for ashen_easy.wave33_video (object-animation frame loop).

Pure-logic tests only (no GL): the >720p/>900-frame plan, track
sampling, name/index resolution incl. multi-part objects, and the
validation errors.  The rendered 1080p proof is proof_wave33_video.py
-> proof/wave33_video.json.  Run from the repo root:

    python -m unittest contrib.ashen_easy.tests.test_wave33_video
    python contrib/ashen_easy/tests/test_wave33_video.py
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ashen_easy.object_animation import ObjectAnimation
from ashen_easy.scene_easy import EasyScene
from ashen_easy.wave33_video import (Wave33VideoError,
                                     plan_animated_video, sample_track,
                                     _resolve)


def _shot():
    return (EasyScene(lighting="sunset", ground="sand")
            .box(size=(1, 1, 1), at=(-2.5, 0, 0.6), color="red",
                 name="Hero")
            .column(radius=0.28, height=3.2, at=(3.6, 2.0, 0),
                    material="stone", name="Col"))


class PlanTests(unittest.TestCase):
    def test_1080p_and_over_900_frames_accepted(self):
        plan = plan_animated_video(width=1920, height=1080, frames=1800,
                                   fps=24)
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["exceeds_golden_cap"])
        self.assertEqual(plan["pixels_vs_720p"], 2.25)
        self.assertEqual(plan["duration_s"], 75.0)

    def test_portrait_1080x1920_accepted(self):
        # golden.make_video rejects this (720 tall max); here it plans.
        self.assertTrue(plan_animated_video(width=1080, height=1920,
                                            frames=96)["ok"])

    def test_bad_requests_refused_with_fix(self):
        for kw in ({"width": 1919}, {"height": 0}, {"frames": 1},
                   {"fps": 0}, {"fps": 999}, {"samples": 8}):
            with self.assertRaises(Wave33VideoError, msg=str(kw)):
                plan_animated_video(**kw)


class TrackTests(unittest.TestCase):
    def test_object_animation_sampled(self):
        hero = ObjectAnimation("Hero")
        hero.key_location(0, (0, 0, 0)).key_location(2, (5, 0, 1))
        hero.key_rotation_euler(0, (0, 0, 0))
        hero.key_rotation_euler(2, (0, 0, 180))
        mid = sample_track(hero, 1.0)
        self.assertEqual(mid["location"], (2.5, 0.0, 0.5))
        self.assertAlmostEqual(abs(mid["rotation_quaternion"][0]),
                               0.7071, places=3)
        self.assertFalse(mid["hide_render"])

    def test_callable_track_and_hide(self):
        s = sample_track(lambda t: {"location": (t, 0, 0),
                                    "hide_render": t > 1}, 2.0)
        self.assertEqual(s["location"], (2.0, 0.0, 0.0))
        self.assertTrue(s["hide_render"])

    def test_bad_track_refused(self):
        with self.assertRaises(Wave33VideoError):
            sample_track({"location": (0, 0, 0)}, 0.0)


class ResolveTests(unittest.TestCase):
    def test_name_resolves_past_ground_offset(self):
        shot = _shot()
        scene, _ = shot.build()
        [(label, insts, _)] = _resolve(
            scene, shot, {"Hero": ObjectAnimation("Hero")})
        self.assertEqual(label, "Hero")
        self.assertEqual(len(insts), 1)
        self.assertEqual(list(insts[0].position), [-2.5, 0.0, 0.6])

    def test_multi_part_object_moves_together(self):
        shot = _shot()
        scene, _ = shot.build()
        [(label, insts, _)] = _resolve(
            scene, shot, {"Col": ObjectAnimation("Col")})
        self.assertEqual(label, "Col")
        self.assertGreater(len(insts), 1)  # column = several parts

    def test_unknown_name_and_empty_refused(self):
        shot = _shot()
        scene, _ = shot.build()
        with self.assertRaises(Wave33VideoError):
            _resolve(scene, shot, {"Nope": ObjectAnimation("Nope")})
        with self.assertRaises(Wave33VideoError):
            _resolve(scene, shot, {})

    def test_bare_scene_needs_indices_not_names(self):
        shot = _shot()
        scene, _ = shot.build()
        with self.assertRaises(Wave33VideoError):
            _resolve(scene, None, {"Hero": ObjectAnimation("Hero")})
        [(label, insts, _)] = _resolve(
            scene, None, {1: ObjectAnimation("Hero")})
        self.assertEqual(label, "objects[1]")
        self.assertIs(insts[0], scene.objects[1])

    def test_duplicate_instance_refused(self):
        shot = _shot()
        scene, _ = shot.build()
        with self.assertRaises(Wave33VideoError):
            _resolve(scene, shot, {"Hero": ObjectAnimation("Hero"),
                                   0: ObjectAnimation("Hero2")})


if __name__ == "__main__":
    unittest.main()
