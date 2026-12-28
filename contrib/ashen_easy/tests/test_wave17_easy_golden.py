"""Wave17 easy/golden: wave16 documented + docs-only <=30-line film.

    python contrib/ashen_easy/tests/test_wave17_easy_golden.py
No GPU needed except the film-render test, which skips with a stated
reason when moderngl/Pillow/ffmpeg/display are unavailable.
"""
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))

WAVE16 = ["bench_wave16_rust_formats", "wave16_4k", "wave16_a03_hdri_kelvin",
          "wave16_a03_tests", "wave16_a06_geometry_nodes",
          "wave16_a12cloth_character", "wave16_a12liquid",
          "wave16_a15_pathtrace_passes", "wave16_a16_linear_graph",
          "wave16_a18_vse", "wave16_rig_character", "wave16_rust_formats"]


def read(name):
    with open(os.path.join(EASY, name), encoding="utf-8") as fh:
        return fh.read()


class TestWave16Documented(unittest.TestCase):
    def test_cheat_sheet_names_every_wave16_module(self):
        cheat = read("CHEAT_SHEET.md")
        self.assertEqual([m for m in WAVE16 if f"`{m}`" not in cheat], [])

    def test_golden_points_at_wave16_and_film(self):
        golden = read("GOLDEN.md")
        for token in ("wave16_4k", "wave16_a03_hdri_kelvin",
                      "wave16_a06_geometry_nodes", "wave16_rig_character",
                      "wave16_a12cloth_character", "wave16_a12liquid",
                      "wave16_a15_pathtrace_passes", "wave16_a16_linear_graph",
                      "wave16_a18_vse", "wave16_rust_formats",
                      "wave17_easy_film.py", "1280×720"):
            self.assertIn(token, golden)


class TestDocsOnlyFilm(unittest.TestCase):
    def test_film_at_most_30_lines_and_compiles(self):
        src = read("wave17_easy_film.py")
        self.assertLessEqual(len(src.splitlines()), 30)
        compile(src, "wave17_easy_film.py", "exec")
        # Docs-only vocabulary: golden calls, no wave16/deep modules.
        self.assertNotIn("wave16", src)
        for call in ("check(", "preview(", "describe(", "make_scene(",
                     "render_png(", "make_video("):
            self.assertIn(call, src)

    def test_film_renders_png_and_mp4(self):
        try:
            import moderngl  # noqa: F401
            import PIL  # noqa: F401
        except Exception as exc:  # stated skip, never silent pass
            self.skipTest(f"renderer stack unavailable: {exc}")
        # Prepend contrib, keep caller's PYTHONPATH (moderngl may live
        # there); replacing it dropped moderngl in the subprocess.
        pythonpath = os.path.join(EASY, "..")
        if os.environ.get("PYTHONPATH"):
            pythonpath += os.pathsep + os.environ["PYTHONPATH"]
        env = dict(os.environ, PYTHONPATH=pythonpath)
        cmd = [sys.executable, os.path.join(EASY, "wave17_easy_film.py")]
        if not os.environ.get("DISPLAY"):
            cmd = ["xvfb-run", "-a"] + cmd
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=300, env=env)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("16 objects", out.stdout)
        for name, floor in (("wave17_easy_film.png", 10_000),
                            ("wave17_easy_film.mp4", 5_000)):
            path = os.path.join(EASY, "proof", name)
            self.assertGreater(os.path.getsize(path), floor, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
