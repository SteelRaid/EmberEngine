"""Wave25 EasyAPI: cheat-sheet completeness + CLI PRESETS vocab sync.
Light: no renderer. Run: PYTHONPATH=contrib python -m unittest \
  contrib.ashen_easy.tests.test_wave25_easyapi"""
import glob, os, re, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))
from ashen_easy import cli_easy as cli
from ashen_easy.golden import check, help as ghelp, plan_video
from ashen_easy.scene_easy import (ASPECT_RATIOS, CAMERA_MOVES, EASINGS,
    SHOT_SIZES, _ASPECT_ALIASES, _SHOT_ALIASES)

class TestWave25EasyApi(unittest.TestCase):
    def test_cheat_sheet_names_wave21_23_modules(self):
        cheat = open(os.path.join(EASY, "CHEAT_SHEET.md")).read()
        for m in ("bench_wave21_rust", "wave22_breadth12",
                  "wave23_rigging", "wave23_volumes_raster"):
            self.assertIn(f"`{m}`", cheat)
        stems = {os.path.splitext(os.path.basename(p))[0]
                 for p in glob.glob(os.path.join(EASY, "*.py"))}
        mods = {s for s in stems if s not in {"__init__", "golden_example"}
                and not s.startswith("proof") and not s.endswith("_proof")}
        self.assertEqual([m for m in sorted(mods) if f"`{m}`" not in cheat], [])

    def test_cli_presets_vocab_matches_scene_easy(self):
        self.assertEqual(set(cli.SHOTS), set(SHOT_SIZES))
        self.assertEqual(set(cli.MOVES), set(CAMERA_MOVES))
        self.assertEqual(set(cli.EASINGS), set(EASINGS))
        self.assertTrue(set(ASPECT_RATIOS) <= set(cli.ASPECTS))
        self.assertTrue(set(_ASPECT_ALIASES) <= set(cli.ASPECTS))
        self.assertTrue(set(_SHOT_ALIASES) <= set(cli._SHOT_ALIASES))
        for alias, target in _SHOT_ALIASES.items():
            self.assertEqual(cli._SHOT_ALIASES[alias], target, alias)

    def test_aspect_aliases_and_easing_validate(self):
        base = {"items": [{"shape": "sphere"}]}
        for a in cli.ASPECTS:
            spec = {**base, "film": {"aspect": a, "easing": "smooth",
                                     "shot": "birds_eye"}}
            self.assertTrue(check(spec)["ok"], (a, check(spec)["errors"]))
            self.assertGreater(cli.film_plan(spec)["width"], 0, a)
        bad = {**base, "film": {"easing": "bouncy"}}
        self.assertFalse(check(bad)["ok"])

    def test_golden_help_aspects_easings(self):
        self.assertIn("2.35:1", ghelp("aspects"))
        self.assertIn("ease_in_out", ghelp("easings"))
        self.assertIn("aspects", ghelp())

    def test_docs_python_blocks_execute(self):
        for name in ("CHEAT_SHEET.md", "EXAMPLES.md"):
            text = open(os.path.join(EASY, name)).read()
            blocks = re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)
            self.assertGreaterEqual(len(blocks), 4, name)
            for i, code in enumerate(blocks):
                with self.subTest(doc=name, block=i):
                    exec(compile(code, f"{name}:{i}", "exec"),
                         {"__name__": "__docs__"})
        golden = open(os.path.join(EASY, "GOLDEN.md")).read()
        for code in re.findall(r"^```python\n(.*?)^```$", golden, re.M | re.S):
            compile(code, "GOLDEN.md", "exec")  # render block: compile only

if __name__ == "__main__":
    unittest.main(verbosity=2)
