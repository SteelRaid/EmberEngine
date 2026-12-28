"""Tests for the golden one-call API (golden.py + GOLDEN.md).

    python -m unittest contrib.ashen_easy.tests.test_golden -v
    # or from contrib/: python -m unittest discover -s ashen_easy/tests

The docs-only test extracts the first ```python block from GOLDEN.md and
executes it exactly as a fresh agent would (PYTHONPATH=contrib, temp cwd).
It renders for real when the renderer stack is present, and skips with a
stated reason when it is not -- never silently passes.
"""
import json
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import (  # noqa: E402
    EasyError, check, describe, help, load_spec, make_scene, make_video,
    preview,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = {
    "lighting": "sunset", "ground": "sand", "camera": "hero",
    "items": [
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "material": "gold"},
    ],
    "video": {"seconds": 1, "fps": 8, "width": 320, "height": 180,
              "move": "orbit"},
}


def renderer_available():
    try:
        import moderngl  # noqa: F401
        import PIL  # noqa: F401
        return True
    except Exception:
        return False


class TestCheckPreviewDescribeHelp(unittest.TestCase):
    def test_check_ok(self):
        result = check(SPEC)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["items"], 2)
        self.assertEqual(result["video"]["move"], "orbit")

    def test_check_never_raises_and_structures_errors(self):
        for bad in ({"items": [{"shape": "sphre"}]}, {"items": "nope"},
                    {"lighting": "midnight"}, 42, "{not json",
                    "/nonexistent/scene.json",
                    {"items": [], "video": {"width": 3840, "move": "spin"}}):
            with self.subTest(bad=bad):
                result = check(bad)
                self.assertFalse(result["ok"])
                self.assertTrue(result["errors"])
                for err in result["errors"]:
                    for field in ("code", "what", "where", "fix", "try_this"):
                        self.assertIn(field, err)
                        self.assertTrue(err[field], (field, err))

    def test_check_collects_all_errors(self):
        result = check({"lighting": "midnight",
                        "items": [{"shape": "sphre"}, {"shape": "boxx"}]})
        self.assertGreaterEqual(len(result["errors"]), 3)

    def test_preview_dry_run(self):
        summary = preview(SPEC)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["scene_objects"], 3)  # ground + 2
        self.assertEqual(summary["video"]["frames"], 8)
        self.assertIsNotNone(summary["bounds"])

    def test_preview_invalid_raises_structured(self):
        with self.assertRaises(EasyError) as ctx:
            preview({"items": [{"shape": "sphre"}]})
        err = ctx.exception
        self.assertTrue(err.code)
        self.assertTrue(err.fix and err.try_this)
        self.assertEqual(set(err.to_dict()),
                         {"code", "what", "where", "fix", "try_this", "message"})

    def test_describe_all_forms(self):
        self.assertEqual(describe(SPEC)["labels"], ["box", "sphere"])
        scene, camera = make_scene(SPEC)
        built = describe((scene, camera))
        self.assertEqual(built["objects"], 3)
        self.assertEqual(len(built["camera_eye"]), 3)

    def test_help(self):
        self.assertIn("make_video", help())
        self.assertIn("orbit", help("video"))
        self.assertIn("sphere", help("shapes"))
        with self.assertRaises(EasyError) as ctx:
            help("nope")
        self.assertEqual(ctx.exception.code, "E_HELP_TOPIC")


class TestMakeSceneForms(unittest.TestCase):
    def test_dict_list_json_and_path_agree(self):
        counts = [len(make_scene(SPEC)[0].objects),
                  len(make_scene(SPEC["items"], lighting="sunset",
                                 ground="sand")[0].objects),
                  len(make_scene(json.dumps(SPEC))[0].objects)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scene.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(SPEC, fh)
            counts.append(len(make_scene(path)[0].objects))
        self.assertEqual(counts, [3, 3, 3, 3])

    def test_preset_spec(self):
        scene, _ = make_scene({"preset": "studio"})
        self.assertGreater(len(scene.objects), 1)

    def test_unknown_shape_structured(self):
        with self.assertRaises(EasyError) as ctx:
            make_scene([{"shape": "sphre"}])
        err = ctx.exception
        self.assertEqual(err.code, "E_UNKNOWN_SHAPE")
        self.assertEqual(err.try_this, "sphere")
        self.assertIn("sphere", str(err))

    def test_load_spec_rejects_garbage(self):
        with self.assertRaises(EasyError):
            load_spec(42)


class TestMakeVideoPlan(unittest.TestCase):
    def test_dry_run_plan(self):
        plan = make_video(SPEC, "x.mp4", dry_run=True)
        self.assertTrue(plan["ok"] and plan["dry_run"])
        self.assertEqual((plan["frames"], plan["width"], plan["height"]),
                         (8, 320, 180))

    def test_args_override_spec_video(self):
        plan = make_video(SPEC, "x.mp4", seconds=2, fps=10, move="push",
                          dry_run=True)
        self.assertEqual((plan["frames"], plan["move"]), (20, "push"))

    def test_caps_enforced(self):
        for kw in ({"width": 1920}, {"height": 1080}, {"seconds": 60, "fps": 60},
                   {"move": "spin"}, {"width": 321}, {"fps": 0}):
            with self.subTest(kw=kw):
                with self.assertRaises(EasyError):
                    make_video(SPEC, "x.mp4", dry_run=True, **kw)

    @unittest.skipUnless(renderer_available(),
                         "renderer stack (moderngl/Pillow) not in this Python")
    def test_real_video_renders_and_encodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "shot.mp4")
            result = make_video(SPEC, out)
            self.assertTrue(result["ok"])
            self.assertGreater(result["bytes"], 1000)
            with open(out, "rb") as fh:
                self.assertIn(b"ftyp", fh.read(16))


class TestDocsOnly(unittest.TestCase):
    def test_golden_example_within_30_lines(self):
        path = os.path.join(HERE, "..", "golden_example.py")
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        self.assertLessEqual(len(lines), 30)

    @unittest.skipUnless(renderer_available(),
                         "renderer stack (moderngl/Pillow) not in this Python")
    def test_docs_only_block_runs(self):
        """A fresh agent with only GOLDEN.md succeeds: run its first block."""
        with open(os.path.join(HERE, "..", "GOLDEN.md"), encoding="utf-8") as fh:
            doc = fh.read()
        block = re.search(r"```python\n(.*?)```", doc, re.S).group(1)
        self.assertLessEqual(len(block.splitlines()), 30)
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                exec(compile(block, "GOLDEN.md", "exec"), {})
            finally:
                os.chdir(cwd)
            for name in ("golden.png", "golden.mp4"):
                path = os.path.join(tmp, name)
                self.assertTrue(os.path.isfile(path), name)
                self.assertGreater(os.path.getsize(path), 1000, name)


class TestFrictionFixes(unittest.TestCase):
    """Fresh-agent friction found by the unseen-scene docs-only test."""

    def test_texture_name_string_checks_and_builds(self):
        spec = {"items": [{"shape": "box", "texture": "brick"}]}
        self.assertTrue(check(spec)["ok"], check(spec))
        self.assertEqual(len(make_scene(spec)[0].objects), 2)
        self.assertEqual(len(make_scene(spec["items"])[0].objects), 2)

    def test_unknown_texture_caught_by_check_not_build(self):
        result = check({"items": [{"shape": "box", "texture": "nope"}]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"][0]["code"], "E_TEXTURE")
        with self.assertRaises(EasyError):
            make_scene([{"shape": "box", "texture": "nope"}])

    def test_overrides_merge_into_any_spec_form(self):
        spec = {"items": [{"shape": "sphere"}], "lighting": "noon"}
        scene, _ = make_scene(spec, lighting="sunset", camera="top")
        self.assertEqual(len(scene.objects), 2)
        self.assertFalse(check(spec, lighting="midnight")["ok"])
        self.assertTrue(preview(spec, camera="low")["ok"])
        with self.assertRaises(EasyError) as ctx:
            make_scene(spec, lightng="sunset")
        self.assertIn("lighting", ctx.exception.try_this)

    def test_objects_alias_every_form(self):
        self.assertEqual(preview(SPEC)["objects"],
                         preview(SPEC)["scene_objects"])
        built = describe(make_scene(SPEC))
        self.assertEqual(built["objects"], built["scene_objects"])

    def test_help_aliases_and_suggestion(self):
        self.assertIn("hero", help("camera"))
        self.assertIn("render_png", help("render"))
        self.assertIn("brick", help("texture"))
        with self.assertRaises(EasyError) as ctx:
            help("vidoe")
        self.assertEqual(ctx.exception.try_this, "help('video')")

    def test_easyscene_everywhere_a_spec_goes(self):
        from ashen_easy import EasyScene
        shot = EasyScene().sphere(radius=0.6)
        self.assertTrue(check(shot)["ok"])
        self.assertEqual(preview(shot)["objects"],
                         len(make_scene(shot)[0].objects))
        self.assertTrue(make_video(shot, "x.mp4", dry_run=True)["ok"])

    def test_tiny_sphere_caught_by_check(self):
        result = check({"items": [{"shape": "sphere", "radius": 0.05}]})
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"][0]["code"], "E_TINY_SHAPE")
        ok = {"items": [{"shape": "sphere", "radius": 0.05, "sides": 16}]}
        self.assertTrue(check(ok)["ok"], check(ok))
        self.assertEqual(len(make_scene(ok)[0].objects), 2)

    def test_video_bool_and_float_width(self):
        bad = {"items": [{"shape": "sphere"}], "video": {"seconds": True}}
        self.assertFalse(check(bad)["ok"])
        plan = make_video({"items": [{"shape": "sphere"}],
                           "video": {"width": 640.0, "height": 360.0}},
                          dry_run=True)
        self.assertEqual((plan["width"], plan["height"]), (640, 360))

    def test_unseen_example_within_30_lines_and_builds(self):
        path = os.path.join(HERE, "..", "golden_unseen_example.py")
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        self.assertLessEqual(len(src.splitlines()), 30)
        ns = {"__file__": path}
        exec(compile(src.split("assert check")[0], path, "exec"), ns)
        spec = ns["spec"]
        self.assertTrue(check(spec)["ok"], check(spec))
        self.assertEqual(preview(spec)["objects"],
                         len(make_scene(spec)[0].objects))
        self.assertEqual(make_video(spec, dry_run=True)["frames"], 8)


if __name__ == "__main__":
    unittest.main()
