"""Wave21 A20: per-axis scale + structured self-fix errors (sub3).

    PYTHONPATH=contrib python3 -m unittest \
        contrib.ashen_easy.tests.test_wave21_a20_errors

Contract:
* ``scale`` is a positive number (uniform) OR ``[x, y, z]`` positive
  numbers (per-axis) everywhere: check(), preview() bounds,
  make_scene() dict/list/JSON forms, EasyScene, CLI validator.
  (Wave20 docs gap: CHEAT_SHEET documented [x,y,z], check() rejected.)
* Every check() error is structured and specific: code, exact-field
  where (items[0].scale, lighting), concrete fix, paste-able try_this.
  No generic "edit the spec as the message says" placeholders.
* Every raised EasyError carries non-empty code/what/where/fix/try_this.
* fix_spec() repairs close did-you-mean typos only; it never guesses
  (midnight lighting stays an error) and never mutates its input.
No GPU/renderer needed.
"""
import copy
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import (  # noqa: E402
    EasyError, EasyScene, check, fix_spec, help, make_scene, preview,
)

FIELDS = ("code", "what", "where", "fix", "try_this", "message")


def assert_structured(test, errors):
    test.assertTrue(errors)
    for err in errors:
        test.assertEqual(set(err), set(FIELDS), err)
        for field in FIELDS:
            test.assertTrue(err[field], (field, err))
        test.assertNotIn("edit the spec as the message says", err["fix"])


class TestPerAxisScale(unittest.TestCase):
    def test_check_accepts_vector_and_scalar(self):
        for scale in (2, 0.5, [1, 0.15, 1], [2, 3, 4], (1, 2, 1)):
            with self.subTest(scale=scale):
                spec = {"items": [{"shape": "sphere", "scale": scale}]}
                self.assertTrue(check(spec)["ok"], check(spec))

    def test_preview_bounds_scale_per_axis(self):
        plan = preview({"items": [{"shape": "box", "size": [2, 2, 1],
                                   "scale": [2, 0.5, 3]}]})
        self.assertEqual(plan["bounds"]["min"], [-2.0, -0.5, 0])
        self.assertEqual(plan["bounds"]["max"], [2.0, 0.5, 3.0])
        flat = preview({"items": [{"shape": "sphere", "radius": 1,
                                   "scale": [1, 0.15, 1]}]})
        self.assertEqual(flat["bounds"]["min"], [-1.0, -0.15, 0])
        self.assertEqual(flat["bounds"]["max"], [1.0, 0.15, 2.0])

    def test_make_scene_all_forms_carry_scale_to_core(self):
        item = {"shape": "sphere", "radius": 1, "scale": [1, 0.15, 2]}
        for spec in ({"items": [item]}, [item],
                     json.dumps({"items": [item]})):
            with self.subTest(spec=type(spec).__name__):
                scene, _ = make_scene(spec)
                diag = scene.objects[-1].transform.diagonal()
                self.assertEqual([round(float(v), 6) for v in diag],
                                 [1.0, 0.15, 2.0])

    def test_easyscene_height_uses_z_scale(self):
        shot = EasyScene(ground=None)
        height = shot.add("box", size=(1, 1, 2), scale=(3, 1, 0.5))
        self.assertEqual(height, 1.0)
        stacked = EasyScene(ground=None).stack([
            {"shape": "box", "size": [1, 1, 1], "scale": [1, 1, 3]},
            {"shape": "sphere", "radius": 0.5}])
        scene, _ = stacked.build()
        self.assertEqual(float(scene.objects[1].position[2]), 3.0)

    def test_bad_scale_forms_structured(self):
        for scale in (0, -1, [1, 0, 1], [1, -0.5, 1], [1, 1],
                      [1, 1, 1, 1], "big", True, [True, 1, 1],
                      [1, "x", 1], None):
            with self.subTest(scale=scale):
                result = check({"items": [{"shape": "box",
                                           "scale": scale}]})
                self.assertFalse(result["ok"])
                assert_structured(self, result["errors"])
                err = result["errors"][0]
                self.assertEqual(err["code"], "E_BAD_SCALE")
                self.assertEqual(err["where"], "items[0].scale")
                self.assertIn("[1, 0.15, 1]", err["try_this"])


class TestStructuredErrors(unittest.TestCase):
    CASES = [  # (spec, code, where, try_this needle)
        ({"items": [{"shape": "sphre"}]},
         "E_UNKNOWN_SHAPE", "items[0].shape", "sphere"),
        ({"items": [{"shape": "box", "colour": "red"}]},
         "E_UNKNOWN_KEY", "items[0].colour", "color"),
        ({"items": [{"shape": "box", "color": "reed"}]},
         "E_UNKNOWN_COLOR", "items[0].color", "red"),
        ({"items": [{"shape": "box", "material": "goldd"}]},
         "E_UNKNOWN_MATERIAL", "items[0].material", "gold"),
        ({"lighting": "sunsett", "items": []},
         "E_UNKNOWN_LIGHTING_PRESET", "lighting", "sunset"),
        ({"camera": "heroo", "items": []},
         "E_UNKNOWN_CAMERA_VIEW", "camera", "hero"),
        ({"preset": "studioo"},
         "E_UNKNOWN_SCENE_PRESET", "preset", "studio"),
        ({"lightng": "sunset", "items": []},
         "E_UNKNOWN_KEY", "lightng", "lighting"),
        ({"items": [{"shape": "sphere", "radius": -1}]},
         "E_BAD_SIZE", "items[0].radius", '"radius": 0.5'),
        ({"items": [{"shape": "box", "at": [0, 0]}]},
         "E_BAD_POSITION", "items[0].at", "[0, 0, 0]"),
        ({"items": [{"shape": "box", "size": [1, -1, 2]}]},
         "E_BAD_SIZE", "items[0].size", '"size": [1, 1, 2]'),
        ({"items": [{"shape": "torus", "radius": 0.5, "tube": 0.9}]},
         "E_BAD_TUBE", "items[0].tube", "tube"),
        ({"items": [{"shape": "cylinder", "sides": 2}]},
         "E_BAD_SIDES", "items[0].sides", '"sides": 24'),
        ({"items": [{"shape": "box",
                     "material": {"roughnes": 0.2}}]},
         "E_UNKNOWN_KEY", "items[0].material.roughnes", "roughness"),
        ({"items": [{"shape": "box",
                     "material": {"roughness": 2}}]},
         "E_BAD_MATERIAL", "items[0].material.roughness", "roughness"),
        ({"preset": "studio", "items": [{"shape": "box"}]},
         "E_PRESET_MIXED", "preset", "studio"),
        ({"fov": 300, "items": []},
         "E_BAD_FOV", "fov", "40"),
        ({"width": 4, "items": []},
         "E_BAD_WIDTH", "width", '"width": 1280'),
        ({"output": "shot.jpg", "items": []},
         "E_BAD_OUTPUT", "output", '"output": "shot.png"'),
        ({"items": "nope"},
         "E_BAD_ITEMS", "items", '"items"'),
        ({"items": ["box"]},
         "E_BAD_ITEM", "items[0]", '"shape": "box"'),
        ({"camera": {"eye": [1, 1, 1], "target": [1, 1, 1]},
          "items": []},
         "E_BAD_CAMERA", "camera.eye", '"eye": [4, -7, 3]'),
    ]

    def test_each_error_specific(self):
        for spec, code, where, needle in self.CASES:
            with self.subTest(spec=spec):
                result = check(spec)
                self.assertFalse(result["ok"], result)
                assert_structured(self, result["errors"])
                err = result["errors"][0]
                self.assertEqual(err["code"], code, err)
                self.assertEqual(err["where"], where, err)
                self.assertIn(needle, err["try_this"], err)

    def test_all_errors_at_once_each_specific(self):
        result = check({"lighting": "midnight", "items": [
            {"shape": "sphre", "colour": "red", "radius": -1,
             "scale": [1, 0, 1]}]})
        self.assertGreaterEqual(len(result["errors"]), 5)
        assert_structured(self, result["errors"])
        wheres = {e["where"] for e in result["errors"]}
        self.assertTrue({"lighting", "items[0].shape", "items[0].colour",
                         "items[0].radius", "items[0].scale"} <= wheres)

    def test_raised_easyerrors_fully_structured(self):
        for fn in (lambda: make_scene([{"shape": "box",
                                        "color": "reed"}]),
                   lambda: make_scene([{"shape": "box",
                                        "scale": [1, 0, 1]}]),
                   lambda: make_scene([{"shape": "box", "at": [0, 0]}]),
                   lambda: make_scene([], lighting="midnight"),
                   lambda: preview({"items": [{"shape": "sphre"}]})):
            with self.subTest(fn=fn):
                with self.assertRaises(EasyError) as ctx:
                    fn()
                err = ctx.exception
                for field in FIELDS:
                    self.assertTrue(getattr(err, field, None)
                                    or err.to_dict()[field], field)
                self.assertEqual(set(err.to_dict()), set(FIELDS))

    def test_help_errors_documents_scale_and_fix_spec(self):
        text = help("errors")
        self.assertIn("fix_spec", text)
        self.assertIn("[x, y, z]", text)


class TestFixSpec(unittest.TestCase):
    def test_repairs_typos_and_builds(self):
        fixed = fix_spec({"items": [{"shape": "sphre",
                                     "colour": "reed",
                                     "scale": [1, 0.15, 1]}]})
        self.assertTrue(fixed["ok"], fixed)
        self.assertEqual(len(fixed["applied"]), 3)
        self.assertEqual(fixed["spec"]["items"][0],
                         {"shape": "sphere", "color": "red",
                          "scale": [1, 0.15, 1]})
        scene, _ = make_scene(fixed["spec"])
        self.assertEqual(len(scene.objects), 2)

    def test_repairs_top_level_and_material_keys(self):
        fixed = fix_spec({"lightng": "sunsett", "items": [
            {"shape": "box", "material": {"roughnes": 0.2}}]})
        self.assertTrue(fixed["ok"], fixed)
        self.assertEqual(fixed["spec"]["lighting"], "sunset")

    def test_never_guesses_or_mutates(self):
        spec = {"lighting": "midnight",
                "items": [{"shape": "box", "radius": -1}]}
        before = copy.deepcopy(spec)
        fixed = fix_spec(spec)
        self.assertFalse(fixed["ok"])
        self.assertEqual(fixed["applied"], [])
        self.assertEqual(spec, before)
        codes = {e["code"] for e in fixed["errors"]}
        self.assertIn("E_UNKNOWN_LIGHTING_PRESET", codes)

    def test_collision_and_garbage_left_alone(self):
        fixed = fix_spec({"lightng": "sunset", "lighting": "noon",
                          "items": []})
        self.assertFalse(fixed["ok"])  # rename would clobber lighting
        self.assertEqual(fixed["applied"], [])
        garbage = fix_spec(42)
        self.assertFalse(garbage["ok"])
        self.assertIsNone(garbage["spec"])
        assert_structured(self, garbage["errors"])

    def test_valid_spec_unchanged(self):
        spec = {"items": [{"shape": "sphere", "scale": [1, 0.15, 1]}]}
        fixed = fix_spec(spec)
        self.assertTrue(fixed["ok"])
        self.assertEqual(fixed["applied"], [])
        self.assertEqual(fixed["spec"], spec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
