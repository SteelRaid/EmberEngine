"""Wave30 AREA20 speed/RAM rows rejected in wave29 adjudication.

1. ram_vs_main: was fork-vs-fork mislabelled (ratio 1.012, no test).
   Now fork Ashen Core vs upstream Ashen main (git archive HEAD),
   identical scene + identical child code, ABBA fresh subprocesses.
2. pixel identical check: was self-copy only, contradicting WAVE26
   pixdiff max 52-87 vs upstream.  This test ties the check to real
   upstream-vs-fork renders and asserts the honest result: NOT
   pixel-identical (fork shader approximations differ by design),
   while each side is deterministic against itself.

Run: PYTHONPATH=contrib python3 -m unittest \
  contrib.ashen_easy.tests.test_wave30_speed_ram
Pixel test needs moderngl + a GL display (xvfb-run + the venv /
~/.local site-packages moderngl); it skips, never fakes, without.
Proof: contrib/ashen_easy/proof_wave30_speed_ram.py ->
  proof/wave30_speed_ram.json/.md/_contact.png
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EASY))
sys.path.insert(0, os.path.join(EASY, ".."))
sys.path.insert(0, os.path.join(ROOT, "Ashen Core", "src"))
from ashen_easy.wave27_easyapi import ram_vs_main  # noqa: E402


class TestRamVsMainWave30(unittest.TestCase):
    def test_ram_vs_main_fork_vs_upstream_same_scene(self):
        report = ram_vs_main(runs=2)
        self.assertTrue(report["ok"], report.get("error"))
        # Truly upstream, not the old fork-vs-fork mislabel.
        self.assertTrue(report["upstream_commit"])
        self.assertNotIn("main_core_only", report)
        self.assertNotIn("easy_api", report)
        self.assertIn("git archive HEAD", report["method"])
        # Same scene both sides, verified by the children themselves.
        self.assertTrue(report["scene_identical"])
        self.assertEqual(report["fork"]["objects"],
                         report["upstream_main"]["objects"])
        self.assertEqual(report["fork"]["vertices"],
                         report["upstream_main"]["vertices"])
        self.assertGreater(report["fork"]["objects"], 1)
        for side in ("fork", "upstream_main"):
            self.assertEqual(len(report[side]["samples_peak_mb"]), 2)
            self.assertLessEqual(report[side]["min_peak_mb"],
                                 report[side]["median_peak_mb"])
            self.assertLessEqual(report[side]["median_peak_mb"],
                                 report[side]["max_peak_mb"])
        ratio = (report["fork"]["median_peak_mb"]
                 / report["upstream_main"]["median_peak_mb"])
        self.assertAlmostEqual(report["fork_over_main_median"], ratio,
                               places=3)
        # No below-main claim on a thin margin, whichever way it falls.
        if report["below_main_claimed"]:
            self.assertLessEqual(report["fork_over_main_median"], 0.98)
            self.assertLess(report["fork"]["max_peak_mb"],
                            report["upstream_main"]["min_peak_mb"])
        self.assertEqual(report["fork_below_main_measured"], ratio < 1.0)

    def test_ram_vs_main_rejects_bad_bytecode(self):
        with self.assertRaises(ValueError):
            ram_vs_main(runs=1, bytecode="warm")


def _gl_available():
    try:
        import moderngl  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("DISPLAY"))


@unittest.skipUnless(_gl_available(),
                     "needs moderngl + DISPLAY (xvfb-run)")
class TestPixelIdenticalWave30(unittest.TestCase):
    def test_pixel_check_vs_upstream_not_identical(self):
        import ashen_core as fork
        from ashen_core.examples import SCENES
        from ashen_easy import benchmark as B
        from ashen_easy import benchmark_abba
        upstream = benchmark_abba.load_upstream()
        scene, camera = SCENES["colonnade"](2.5)
        with upstream.Renderer(320, 180, 1024, samples=1) as renderer:
            up = renderer.render(scene, camera)
            up2 = renderer.render(scene, camera)
        with fork.Renderer(320, 180, 1024, samples=1) as renderer:
            fk = renderer.render(scene, camera)
            fk2 = renderer.render(scene, camera)
        # Each side deterministic; the check itself is sound...
        self.assertTrue(B.pixel_identical(up, up2))
        self.assertTrue(B.pixel_identical(fk, fk2))
        # ...and honestly reports fork != upstream (WAVE26 pixdiff).
        self.assertFalse(B.pixel_identical(up, fk))
        diff = B.pixel_diff(up, fk)
        self.assertGreater(diff["pixels_differing"], 0)
        self.assertGreater(diff["max_channel_diff"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
