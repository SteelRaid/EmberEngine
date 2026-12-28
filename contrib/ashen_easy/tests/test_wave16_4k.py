"""Tests for contrib/ashen_easy/wave16_4k.py (4K still + 4K60 sequence).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \
        contrib.ashen_easy.tests.test_wave16_4k -v
Budget/plan/spec tests need no GL.  Real-render tests are opt-in
(WAVE16_4K_GL=1, needs moderngl + a display, e.g. xvfb-run -a) and
render small, so the suite stays light; the full 3840x2160 proof is
proof_wave16_4k.py.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
from ashen_easy import golden  # noqa: E402
from ashen_easy import wave16_4k as w  # noqa: E402


class TestBudget(unittest.TestCase):
    def test_4k_exact_numbers(self):
        b = w.wave16_4k_budget()
        self.assertEqual((b["width"], b["height"]), (3840, 2160))
        self.assertEqual(b["pixels"], 3840 * 2160)
        self.assertEqual(b["pixels_vs_720p"], 9.0)
        self.assertEqual(b["pixels_vs_1080p"], 4.0)
        self.assertEqual(b["raw_rgb_frame_bytes"], 3840 * 2160 * 3)
        self.assertEqual(b["duration_s"], 1.0)          # 60 frames @ 60fps
        self.assertAlmostEqual(b["realtime_frame_budget_ms"], 16.667, 3)
        lo, hi = b["framebuffer_mb_range"]
        self.assertLess(lo, hi)
        self.assertGreater(lo, 250)                     # MSAA4 is not free
        self.assertLess(hi, 400)

    def test_samples1_saves_memory(self):
        b4 = w.wave16_4k_budget(samples=4)
        b1 = w.wave16_4k_budget(samples=1)
        self.assertLess(b1["framebuffer_mb_range"][1],
                        b4["framebuffer_mb_range"][0])
        self.assertEqual(b1["raw_rgb_frame_bytes"],
                         b4["raw_rgb_frame_bytes"])

    def test_bad_inputs_raise_with_fix(self):
        for kw in ({"width": 0}, {"height": "2160"}, {"samples": 8},
                   {"frames": 0}, {"fps": 0}, {"fps": 999}):
            with self.assertRaises(w.Wave16_4kError, msg=str(kw)):
                w.wave16_4k_budget(**kw)


class TestPlan(unittest.TestCase):
    def test_offline_verdict(self):
        p = w.wave16_4k_plan(1.5, frames=60, fps=60)
        self.assertFalse(p["realtime_60fps"])
        self.assertEqual(p["slowdown_vs_realtime"], 90.0)
        self.assertEqual(p["projected_render_s"], 90.0)
        self.assertIn("offline", p["verdict"])

    def test_realtime_only_if_measured_fast(self):
        self.assertTrue(w.wave16_4k_plan(0.01)["realtime_60fps"])
        with self.assertRaises(w.Wave16_4kError):
            w.wave16_4k_plan(0)


class TestSpecAndCaps(unittest.TestCase):
    def test_proof_spec_is_valid_golden(self):
        result = golden.check(w.wave16_4k_scene_spec())
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["items"], 8)

    def test_spec_is_fresh_copy(self):
        a = w.wave16_4k_scene_spec()
        a["items"].clear()
        self.assertEqual(len(w.wave16_4k_scene_spec()["items"]), 8)

    def test_golden_video_cap_is_real(self):
        # The reason the sequence cannot use make_video: pin the cap.
        self.assertEqual((golden.MAX_WIDTH, golden.MAX_HEIGHT), (1280, 720))
        self.assertLess(golden.MAX_WIDTH, w.WAVE16_4K_WIDTH)

    def test_describe(self):
        d = w.wave16_4k_describe()
        self.assertIn("wave16_4k_still", d["functions"])
        self.assertIn("1280x720", d["sequence"])


@unittest.skipUnless(os.environ.get("WAVE16_4K_GL") == "1",
                     "set WAVE16_4K_GL=1 (moderngl + display) for render tests")
class TestRenderSmall(unittest.TestCase):
    def test_still_and_sequence_small(self):
        with tempfile.TemporaryDirectory() as td:
            still = w.wave16_4k_still(out=Path(td) / "s.png",
                                      width=320, height=180)
            self.assertEqual((still["width"], still["height"]), (320, 180))
            self.assertGreater(still["unique_colours_thumb"], 20)
            seq = w.wave16_4k_sequence(out=Path(td) / "s.mp4", frames=6,
                                       fps=60, width=320, height=180,
                                       preset="veryfast", threads=1)
            self.assertEqual(seq["frames"], 6)
            self.assertGreater(seq["steady_frame_s_mean"], 0)
            self.assertTrue(Path(seq["out"]).is_file())


if __name__ == "__main__":
    unittest.main()
