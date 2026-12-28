"""Tests for contrib/ashen_easy/cli_easy.py. Run from the repo root:

    python -m unittest contrib.ashen_easy.tests.test_cli_easy -v
    # or: python contrib/ashen_easy/tests/test_cli_easy.py
    # or: python -m unittest discover -s contrib/ashen_easy/tests -v

No GPU/renderer/Ashen Core needed: check/preview/dry-run are pure
validation, and the one real-render test mocks _render_real. cli_easy is
loaded by file path so importing it does not pull in ashen_easy/__init__
(which loads the real core).
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "cli_easy", os.path.join(_HERE, "..", "cli_easy.py"))
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)

GOOD = {
    "name": "shot",
    "lighting": "sunset",
    "ground": "sand",
    "camera": {"view": "hero", "distance": 10},
    "width": 800, "height": 600, "output": "out.png",
    "items": [
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta", "name": "plinth"},
        {"shape": "sphere", "radius": 0.5, "at": [0, 0, 1], "material": "gold"},
        {"shape": "column", "height": 3, "at": [3, 0, 0]},
    ],
}


def run(argv):
    """main(argv) -> (exit_code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def write_spec(self, spec, name="scene.json"):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(spec if isinstance(spec, str) else json.dumps(spec))
        return path


class TestCheck(CliTestCase):
    def test_check_valid(self):
        code, out, err = run(["check", self.write_spec(GOOD)])
        self.assertEqual(code, 0, err)
        self.assertIn("valid (3 item(s))", out)

    def test_check_valid_json_and_bare_list_and_preset(self):
        code, out, _ = run(["check", "--json",
                            self.write_spec([{"shape": "sphere"}])])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), {"ok": True, "spec": mock.ANY,
                                           "items": 1, "preset": None,
                                           "warnings": []})
        code, out, err = run(["check", self.write_spec({"preset": "colonnade"})])
        self.assertEqual(code, 0, err)
        self.assertIn("preset 'colonnade'", out)

    def test_check_reports_all_errors_with_suggestions(self):
        bad = {"lightng": "sunset", "lighting": "midnight", "width": 4,
               "output": "shot.jpg",
               "items": [{"shape": "sphre", "colour": "red", "radius": -1},
                         {"shape": "torus", "radius": 0.5, "tube": 0.9},
                         "box"]}
        code, out, err = run(["check", self.write_spec(bad)])
        self.assertEqual(code, 1)
        for needle in ("unknown key 'lightng'", "Did you mean 'lighting'",
                       "unknown lighting preset 'midnight'",
                       "width must be an integer 16..8192",
                       "output must be a .png path",
                       "unknown shape 'sphre'", "Did you mean 'sphere'",
                       "unknown key 'colour'", "Did you mean 'color'",
                       "radius must be a positive number",
                       "tube (0.9) must be smaller than radius",
                       "each item must be an object"):
            self.assertIn(needle, err)
        self.assertEqual(out, "")

    def test_check_json_errors_go_to_stdout(self):
        code, out, err = run(["check", "--json",
                              self.write_spec({"items": [{"shape": "nope"}]})])
        self.assertEqual(code, 1)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertTrue(any("unknown shape" in e for e in payload["errors"]))

    def test_missing_file_and_bad_json_and_wrong_type(self):
        code, _, err = run(["check", os.path.join(self.dir, "nope.json")])
        self.assertEqual(code, 1)
        self.assertIn("Cannot read scene spec", err)

        code, _, err = run(["check", self.write_spec("{not json")])
        self.assertEqual(code, 1)
        self.assertIn("not valid JSON", err)
        self.assertIn("line 1", err)

        code, _, err = run(["check", self.write_spec("42")])
        self.assertEqual(code, 1)
        self.assertIn("must be a JSON object", err)

    def test_stdin_spec(self):
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(GOOD))):
            code, out, err = run(["check", "-"])
        self.assertEqual(code, 0, err)
        self.assertIn("valid", out)

    def test_empty_scene_warns_but_passes(self):
        code, out, _ = run(["check", self.write_spec({"items": []})])
        self.assertEqual(code, 0)
        self.assertIn("warning: spec: no items", out)


class TestValidationRules(unittest.TestCase):
    def errors(self, spec):
        errors, _ = cli.validate_spec(spec)
        return "\n".join(errors)

    def test_preset_cannot_mix_with_items_or_lighting(self):
        self.assertIn("cannot be combined with items",
                      self.errors({"preset": "studio",
                                   "items": [{"shape": "box"}]}))
        self.assertIn("unknown scene preset 'castle'",
                      self.errors({"preset": "castle"}))

    def test_items_and_objects_alias_conflict(self):
        self.assertIn("not both", self.errors({"items": [], "objects": []}))
        self.assertEqual(cli.validate_spec({"objects": [{"shape": "cube"}]})[0], [])

    def test_camera_forms(self):
        self.assertEqual(cli.validate_spec({"camera": "top",
                                            "items": [{"shape": "box"}]})[0], [])
        self.assertIn("unknown camera view 'drone'",
                      self.errors({"camera": "drone", "items": []}))
        self.assertIn("eye and target are the same point",
                      self.errors({"camera": {"eye": [1, 1, 1],
                                              "target": [1, 1, 1]}, "items": []}))
        self.assertIn("fov must be between 1 and 175",
                      self.errors({"fov": 300, "items": []}))
        self.assertIn("distance must be a positive number",
                      self.errors({"distance": 0, "items": []}))

    def test_item_field_rules(self):
        cases = [
            ({"shape": "box", "size": [1, -1, 2]}, "size values must all be positive"),
            ({"shape": "box", "at": [0, 0]}, "at must be three finite numbers"),
            ({"shape": "box", "color": "reed"}, "unknown color 'reed'"),
            ({"shape": "box", "material": "shiny"}, "unknown material 'shiny'"),
            ({"shape": "box", "material": {"roughness": 2}}, "roughness must be a number 0..1"),
            ({"shape": "box", "material": {"roughnes": 0.2}}, "unknown key 'roughnes'"),
            ({"shape": "cylinder", "sides": 2}, "sides must be an integer >= 3"),
            ({"shape": "cylinder", "sides": True}, "sides must be an integer >= 3"),
            ({"shape": "box", "shadow": "yes"}, "shadow must be true or false"),
            ({"shape": "box", "scale": 0}, "scale must be a positive number"),
            ({"shape": "prism", "profile": [[0, 0], [1, 0]]}, "profile must be at least 3"),
            ({"shape": "box", "radius": True}, "radius must be a positive number"),
        ]
        for item, needle in cases:
            with self.subTest(item=item):
                self.assertIn(needle, self.errors({"items": [item]}))

    def test_hex_and_material_dict_and_ground_null_are_valid(self):
        spec = {"ground": None,
                "items": [{"shape": "sphere", "color": "#123abc",
                           "material": {"color": "red", "roughness": 0.2}}]}
        self.assertEqual(cli.validate_spec(spec)[0], [])

    def test_warnings_below_ground_and_duplicate_names(self):
        _, warnings = cli.validate_spec({"items": [
            {"shape": "box", "at": [0, 0, -1], "name": "a"},
            {"shape": "box", "name": "a"}]})
        self.assertTrue(any("below the ground" in w for w in warnings))
        self.assertTrue(any("duplicate item name" in w for w in warnings))

    def test_normalize_defaults_and_raises(self):
        norm = cli.normalize_spec([{"shape": "SPHERE"}])
        self.assertEqual(norm["lighting"], "noon")
        self.assertEqual(norm["ground"], "sage")
        self.assertEqual(norm["camera"]["view"], "hero")
        self.assertEqual(norm["items"][0]["shape"], "sphere")
        self.assertEqual((norm["width"], norm["height"], norm["output"]),
                         (1280, 720, "ashen.png"))
        with self.assertRaises(cli.SceneSpecError) as ctx:
            cli.normalize_spec({"items": [{"shape": "nope"}]})
        self.assertEqual(len(ctx.exception.errors), 1)


class TestPreview(CliTestCase):
    def test_preview_counts_bounds_and_plan(self):
        preview = cli.preview_spec(GOOD)
        self.assertEqual(preview["items"], 3)
        self.assertEqual(preview["by_shape"],
                         {"box": 1, "sphere": 1, "column": 1})
        # ground + box + sphere + column(3 parts)
        self.assertEqual(preview["scene_objects"], 6)
        self.assertEqual(preview["bounds"]["min"], [-1.0, -1.0, 0.0])
        self.assertEqual(preview["bounds"]["max"][2], 3.0)  # column top
        self.assertEqual(preview["render"],
                         {"output": "out.png", "width": 800, "height": 600})

    def test_preview_cli_json_and_human_write_nothing(self):
        path = self.write_spec(GOOD)
        code, out, err = run(["preview", "--json", path])
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["ok"])
        code, out, _ = run(["preview", path])
        self.assertEqual(code, 0)
        self.assertIn("scene objects: 6", out)
        self.assertIn("render plan: out.png  800x600", out)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "out.png")))

    def test_preview_preset_and_no_ground(self):
        self.assertEqual(cli.preview_spec({"preset": "colonnade"})["scene_objects"], 17)
        preview = cli.preview_spec({"ground": None,
                                    "items": [{"shape": "cube", "size": 2}]})
        self.assertEqual(preview["scene_objects"], 1)
        self.assertEqual(preview["bounds"]["max"], [1.0, 1.0, 2.0])

    def test_preview_invalid_spec_exits_1(self):
        code, _, err = run(["preview", self.write_spec({"items": [{"shape": "x"}]})])
        self.assertEqual(code, 1)
        self.assertIn("unknown shape", err)


class TestRender(CliTestCase):
    def test_dry_run_validates_and_writes_nothing(self):
        out_png = os.path.join(self.dir, "shot.png")
        with mock.patch.object(cli, "_render_real") as render:
            code, out, err = run(["render", "--dry-run", "-o", out_png,
                                  "--width", "640", self.write_spec(GOOD)])
        self.assertEqual(code, 0, err)
        render.assert_not_called()
        self.assertFalse(os.path.exists(out_png))
        self.assertIn("dry-run: valid, nothing rendered or written.", out)
        self.assertIn(f"render plan: {out_png}  640x600", out)

    def test_render_calls_renderer_with_overrides(self):
        out_png = os.path.join(self.dir, "shot.png")
        with mock.patch.object(cli, "_render_real", return_value=out_png) as render:
            code, out, err = run(["render", "-o", out_png, "--height", "480",
                                  self.write_spec(GOOD)])
        self.assertEqual(code, 0, err)
        self.assertIn(f"rendered: {out_png} (800x480)", out)
        norm, output, width, height = render.call_args.args
        self.assertEqual((output, width, height), (out_png, 800, 480))
        self.assertEqual(norm["lighting"], "sunset")
        self.assertEqual(len(norm["items"]), 3)

    def test_render_invalid_spec_or_override_never_renders(self):
        with mock.patch.object(cli, "_render_real") as render:
            code, _, err = run(["render", self.write_spec({"items": [{"shape": "x"}]})])
            self.assertEqual(code, 1)
            self.assertIn("unknown shape", err)
            code, _, err = run(["render", "-o", "shot.jpg", self.write_spec(GOOD)])
            self.assertEqual(code, 1)
            self.assertIn("output must end in .png", err)
            code, _, err = run(["render", "--width", "8", self.write_spec(GOOD)])
            self.assertEqual(code, 1)
            self.assertIn("width must be 16..8192", err)
        render.assert_not_called()

    def test_render_failure_is_one_clear_error(self):
        with mock.patch.object(cli, "_render_real",
                               side_effect=RuntimeError("moderngl missing")):
            code, _, err = run(["render", self.write_spec(GOOD)])
        self.assertEqual(code, 1)
        self.assertIn("render failed: moderngl missing", err)


class TestPresetsAndHelp(CliTestCase):
    def test_presets_all_and_one_kind(self):
        code, out, _ = run(["presets"])
        self.assertEqual(code, 0)
        for needle in ("scenes: studio, sunset, colonnade, product",
                       "lighting: noon, morning, sunset",
                       "shapes: box, cube, cylinder"):
            self.assertIn(needle, out)
        code, out, _ = run(["presets", "cameras", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["presets"],
                         {"cameras": list(cli.CAMERAS)})

    def test_presets_vocab_matches_scene_easy_names(self):
        # The names scene_easy.py documents; guards the mirrored vocabulary.
        self.assertIn("gold", cli.MATERIALS)
        self.assertIn("terracotta", cli.COLORS)
        self.assertEqual(set(cli.PRESETS),
                         {"scenes", "lighting", "cameras", "materials",
                          "colors", "shapes", "shots", "moves",
                          "aspects", "easings"})
        # Film vocab mirrors scene_easy (wave25: aspects/aliases/easings).
        for a in ("2.35:1", "widescreen", "reels", "portrait",
                  "scope", "academy"):
            self.assertIn(a, cli.PRESETS["aspects"])
        self.assertEqual(cli.PRESETS["easings"], list(cli.EASINGS))

    def test_help_and_no_args_and_version(self):
        code, out, _ = run(["help"])
        self.assertEqual(code, 0)
        for word in ("check", "preview", "render", "presets"):
            self.assertIn(word, out)
        code, out, _ = run(["help", "render"])
        self.assertEqual(code, 0)
        self.assertIn("--dry-run", out)
        code, out, _ = run([])
        self.assertEqual(code, 2)
        self.assertIn("usage:", out)
        with self.assertRaises(SystemExit) as ctx:
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_unknown_command_is_usage_error(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["frobnicate"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
