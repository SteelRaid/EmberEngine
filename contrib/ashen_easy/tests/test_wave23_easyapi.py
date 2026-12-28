"""Wave23 Easy API/CLI tests: 12 unflipped Area-20 rows (light).

Easy API surface x5, CLI easy x6, Docs example spec template x1.
No RAM claim, no platform claim (Ubuntu box, no moderngl).
Run: python3 -m unittest tests.test_wave23_easyapi (from ashen_easy/)
"""
import contextlib, io, json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import cli_easy as cli, examples_easy as ex
from ashen_easy.scene_easy import (COLORS, LIGHTING_PRESETS,
    MATERIAL_PRESETS, SHAPES, VIEW_PRESETS, EasyError, cheat_sheet,
    make_scene, preset_scene)

SPEC = {"name": "w23", "lighting": "sunset", "ground": "sand",
        "camera": "hero",
        "items": [{"shape": "box", "size": [3, 2, 0.4],
                   "color": "terracotta"},
                  {"shape": "sphere", "radius": 0.6, "at": [0, 0, 0.4],
                   "material": "gold"}]}


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(argv)
    except SystemExit as e:
        code = int(e.code or 0)
    return code, out.getvalue(), err.getvalue()


class TestWave23EasyApi(unittest.TestCase):
    def spec_file(self, tmp):
        p = Path(tmp) / "scene.json"
        p.write_text(json.dumps(SPEC))
        return str(p)

    def test_wave23_make_scene_one_call(self):
        scene, cam = make_scene(SPEC["items"], lighting="sunset")
        self.assertEqual(len(scene.objects), 3)  # ground + 2 items
        self.assertEqual(cam.fov, 40)

    def test_wave23_cheat_sheet_lists_all(self):
        cs = cheat_sheet()
        for group in (SHAPES, sorted(COLORS), sorted(MATERIAL_PRESETS),
                      sorted(LIGHTING_PRESETS), sorted(VIEW_PRESETS)):
            for name in group:
                self.assertIn(name, cs)

    def test_wave23_json_scene_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = cli.load_spec(self.spec_file(tmp))
            self.assertEqual(spec, SPEC)
            scene, _ = make_scene(spec["items"],
                                  lighting=spec["lighting"])
            self.assertEqual(len(scene.objects), 3)
            bad = Path(tmp) / "bad.json"
            bad.write_text("{nope")
            with self.assertRaises(cli.SceneSpecError):
                cli.load_spec(str(bad))

    def test_wave23_presets_over_params(self):
        for name in ("studio", "sunset", "colonnade", "product"):
            scene, _ = preset_scene(name)
            self.assertGreater(len(scene.objects), 1, name)
        noon, _ = make_scene([], lighting="noon")
        sunset, _ = make_scene([], lighting="sunset")
        self.assertNotEqual((noon.sun.power, noon.ambient),
                            (sunset.sun.power, sunset.ambient))

    def test_wave23_self_fix_error_fix_try_this(self):
        with self.assertRaises(EasyError) as ctx:
            make_scene([{"shape": "sphre"}])
        err = ctx.exception.to_dict()
        self.assertEqual(err["code"], "E_UNKNOWN_SHAPE")
        self.assertEqual(err["try_this"], "sphere")
        for k in ("code", "what", "where", "fix", "try_this"):
            self.assertTrue(err[k], k)
        scene, _ = make_scene([{"shape": err["try_this"]}])
        self.assertEqual(len(scene.objects), 2)

    def test_wave23_check_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = run(["check", self.spec_file(tmp), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["items"], 2)
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(
                {"items": [{"shape": "sphre", "colour": "red"}]}))
            code, out, _ = run(["check", str(bad), "--json"])
            self.assertEqual(code, 1)
            self.assertGreaterEqual(len(json.loads(out)["errors"]), 2)

    def test_wave23_preview_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.spec_file(tmp)
            before = sorted(p.name for p in Path(tmp).iterdir())
            code, out, _ = run(["preview", path, "--json"])
            after = sorted(p.name for p in Path(tmp).iterdir())
        pv = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual((pv["items"], pv["scene_objects"]), (2, 3))
        self.assertEqual(before, after)

    def test_wave23_render_command(self):
        # Dry-run plan + override refusal; real pixels need moderngl
        # (absent here) and are not claimed.
        with tempfile.TemporaryDirectory() as tmp:
            path = self.spec_file(tmp)
            out_png = str(Path(tmp) / "shot.png")
            code, out, _ = run(["render", path, "-o", out_png,
                                "--width", "320", "--height", "180",
                                "--dry-run", "--json"])
            pv = json.loads(out)
            self.assertEqual(code, 0)
            self.assertTrue(pv["dry_run"])
            self.assertEqual(pv["render"], {"output": out_png,
                                            "width": 320,
                                            "height": 180})
            self.assertFalse(Path(out_png).exists())
            code, out, _ = run(["render", path, "-o", out_png,
                                "--width", "8", "--json"])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(out)["ok"])

    def test_wave23_presets_command(self):
        code, out, _ = run(["presets", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(set(json.loads(out)["presets"]),
                         {"scenes", "lighting", "cameras", "materials",
                          "colors", "shapes", "shots", "moves",
                          "aspects", "easings"})
        code, out, _ = run(["presets", "lighting"])
        self.assertEqual(code, 0)
        self.assertIn("sunset", out)

    def test_wave23_help_version(self):
        code, out, _ = run(["help"])
        self.assertEqual(code, 0)
        for w in ("check", "preview", "render", "presets"):
            self.assertIn(w, out)
        code, out, _ = run(["help", "render"])
        self.assertEqual(code, 0)
        self.assertIn("--dry-run", out)
        _, out, _ = run(["--version"])
        self.assertIn(cli.__version__, out)
        code, out, _ = run([])
        self.assertEqual(code, 2)
        self.assertIn("usage:", out)

    def test_wave23_unknown_command_usage(self):
        code, _, err = run(["frobnicate"])
        self.assertEqual(code, 2)
        self.assertIn("invalid choice", err)
        self.assertIn("frobnicate", err)

    def test_wave23_example_spec_template(self):
        names = ex.list_examples()
        self.assertGreaterEqual(len(names), 4)
        for n in names:
            s = ex.example_spec(n)
            json.dumps(s)  # serialisable template
            self.assertTrue(cli.check_spec(
                {"items": s["items"],
                 "lighting": s["scene"]["lighting"]})["ok"], n)
        mut = ex.example_spec(names[0])
        mut["items"] = []
        self.assertNotEqual(ex.example_spec(names[0])["items"], [])


if __name__ == "__main__":
    unittest.main()
