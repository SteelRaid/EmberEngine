"""Wave21 breadth1: Units & conventions (6) + check() (5) + ground toggle (1).

Run: python -m unittest contrib.ashen_easy.tests.test_wave21_breadth1_units_check
"""
import importlib.util
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.scene_easy import (  # noqa: E402
    EasyError, EasyScene, conventions, from_metres, height_of,
    plain_english_names, to_degrees, to_metres, to_radians, to_seconds,
    up_vector, y_up_to_z_up,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "cli_easy_wave21", os.path.join(_HERE, "..", "cli_easy.py"))
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


class TestUnitsConventions(unittest.TestCase):
    def test_metres_units(self):
        self.assertEqual(conventions()["length"], "metres")
        self.assertAlmostEqual(to_metres(250, "cm"), 2.5)
        self.assertAlmostEqual(to_metres(1, "ft"), 0.3048)
        self.assertAlmostEqual(from_metres(2.5, "cm"), 250.0)
        # a 250cm box built in metres is 2.5m tall in a real scene
        scene = EasyScene(ground=None).box(size=(1, 1, to_metres(250, "cm")))
        built, _ = scene.build()
        self.assertEqual(len(built.objects), 1)
        with self.assertRaises(EasyError):
            to_metres(1, "furlongs")

    def test_degrees_angles(self):
        self.assertEqual(conventions()["angle"], "degrees")
        self.assertAlmostEqual(to_degrees(math.pi / 2, "rad"), 90.0)
        self.assertAlmostEqual(to_degrees(0.25, "turn"), 90.0)
        self.assertAlmostEqual(to_radians(180), math.pi)
        # rotate is degrees: 90 about z builds without radian conversion
        built, _ = EasyScene(ground=None).box(rotate=(0, 0, 90)).build()
        self.assertEqual(len(built.objects), 1)

    def test_z_up_world(self):
        self.assertEqual(conventions()["up_axis"], "z")
        self.assertEqual(up_vector(), (0.0, 0.0, 1.0))
        self.assertEqual(conventions()["ground_z"], 0.0)
        self.assertAlmostEqual(height_of([5, -3, 1.5]), 1.5)
        self.assertEqual(y_up_to_z_up([1, 2, 3]), (1.0, -3.0, 2.0))

    def test_seconds_time(self):
        self.assertEqual(conventions()["time"], "seconds")
        self.assertAlmostEqual(to_seconds(1500, "ms"), 1.5)
        self.assertAlmostEqual(to_seconds(2, "minutes"), 120.0)
        self.assertAlmostEqual(to_seconds(48, "frames", fps=24), 2.0)
        with self.assertRaises(EasyError):
            to_seconds(48, "frames", fps=0)

    def test_plain_english_names(self):
        names = plain_english_names()
        self.assertEqual(set(names),
                         {"shapes", "colors", "materials", "lighting", "cameras"})
        for category, words in names.items():
            self.assertTrue(words, category)
            for word in words:
                self.assertTrue(word.islower() and word.isalpha(),
                                f"{category}: {word!r} is not a plain word")
        self.assertIn("sphere", names["shapes"])
        self.assertIn("sunset", names["lighting"])

    def test_structured_self_fix_errors(self):
        with self.assertRaises(EasyError) as ctx:
            EasyScene(ground=None).add("sphre")
        err = ctx.exception.to_dict()
        self.assertEqual(err["code"], "E_UNKNOWN_SHAPE")
        self.assertEqual(err["try_this"], "sphere")
        self.assertIn("sphere", err["fix"])
        for key in ("code", "what", "where", "fix", "try_this", "message"):
            self.assertTrue(err[key], key)


class TestCheckAndGround(unittest.TestCase):
    def test_check_unknown_key_suggestion(self):
        result = cli.check_spec({"items": [{"shape": "box", "colour": "red"}]})
        self.assertFalse(result["ok"])
        unknown = [e for e in result["errors"] if e["code"] == "E_UNKNOWN_KEY"]
        self.assertEqual(len(unknown), 1)
        self.assertEqual(unknown[0]["suggestion"], "color")

    def test_check_bad_size_rejected(self):
        for spec in ({"items": [{"shape": "box", "size": [1, -2, 1]}]},
                     {"items": [{"shape": "sphere", "radius": 0}]},
                     {"items": [{"shape": "box", "size": "big"}]}):
            result = cli.check_spec(spec)
            self.assertFalse(result["ok"], spec)
            self.assertIn("E_BAD_SIZE", [e["code"] for e in result["errors"]])

    def test_check_bad_position_rejected(self):
        for at in ([0, 0], [0, "x", 0], "here", [0, 0, float("inf")]):
            result = cli.check_spec({"items": [{"shape": "box", "at": at}]})
            self.assertFalse(result["ok"], at)
            self.assertIn("E_BAD_POSITION",
                          [e["code"] for e in result["errors"]])

    def test_check_below_ground_warning(self):
        result = cli.check_spec({"items": [{"shape": "box", "at": [0, 0, -0.5]}]})
        self.assertTrue(result["ok"])  # warning, not an error
        self.assertEqual([w["code"] for w in result["warnings"]],
                         ["W_BELOW_GROUND"])
        ok = cli.check_spec({"items": [{"shape": "box", "at": [0, 0, 0]}]})
        self.assertEqual(ok["warnings"], [])

    def test_check_empty_scene_warning(self):
        result = cli.check_spec({"items": []})
        self.assertTrue(result["ok"])
        self.assertEqual([w["code"] for w in result["warnings"]],
                         ["W_EMPTY_SCENE"])
        self.assertEqual(cli.check_spec({"preset": "studio"})["warnings"], [])

    def test_ground_plane_toggle(self):
        scene = EasyScene().box()
        self.assertTrue(scene.has_ground)
        self.assertEqual(len(scene.build()[0].objects), 2)  # ground + box
        scene.ground_plane(False)
        self.assertFalse(scene.has_ground)
        self.assertEqual(len(scene.build()[0].objects), 1)
        scene.ground_plane(True, color="sand", size=30)
        self.assertTrue(scene.has_ground)
        self.assertEqual(len(scene.build()[0].objects), 2)
        with self.assertRaises(EasyError):
            scene.ground_plane("off")


if __name__ == "__main__":
    unittest.main()
