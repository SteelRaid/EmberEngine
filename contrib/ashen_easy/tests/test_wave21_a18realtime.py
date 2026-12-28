"""Wave21 A18 realtime: bottleneck/stated-time math + tune pipe.

No GL: pure math, command construction, and a tiny real encode with
tune=zerolatency through the pipe.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import encoder_pipe as ep  # noqa: E402
from ashen_easy.wave21_a18realtime import (  # noqa: E402
    Wave21Error, wave21_bottleneck, wave21_describe, wave21_profiles,
    wave21_sequence, wave21_stated_time, wave21_verdict)


class TestWave21(unittest.TestCase):
    def test_profiles_tradeoffs_stated(self):
        p = wave21_profiles()
        self.assertEqual(set(p), {"max_lp3", "max_lp2"})
        for cfg in p.values():
            self.assertEqual(cfg["preset"], "ultrafast")
            self.assertEqual(cfg["tune"], "zerolatency")
            self.assertLess(cfg["shadow_size"], 1536)
            self.assertIn("shadow", cfg["tradeoff"])
        p["max_lp3"]["samples"] = 99
        self.assertEqual(wave21_profiles()["max_lp3"]["samples"], 1)

    def test_bottleneck_math(self):
        b = wave21_bottleneck(render_ms=1000.0, encode_ms=50.0)
        self.assertEqual(b["bottleneck_stage"], "render")
        self.assertAlmostEqual(b["max_fps_perfect_overlap"], 1.0)
        self.assertLess(b["fps_serial_sum"], 1.0)
        self.assertFalse(b["realtime_60fps_possible"])
        self.assertAlmostEqual(b["encode_x_budget"], 3.0, places=1)
        # Even encode alone over budget => impossible regardless.
        b2 = wave21_bottleneck(render_ms=1.0, encode_ms=50.0)
        self.assertEqual(b2["bottleneck_stage"], "encode")
        self.assertFalse(b2["realtime_60fps_possible"])
        self.assertTrue(wave21_bottleneck(10.0, 10.0)
                        ["realtime_60fps_possible"])
        with self.assertRaises(Wave21Error):
            wave21_bottleneck(0, 10)

    def test_stated_time(self):
        s = wave21_stated_time(1000.0, video_seconds=10.0,
                               stated_wall_s=60.0)
        self.assertEqual(s["frames"], 600)
        self.assertAlmostEqual(s["projected_wall_s"], 600.0)
        self.assertEqual(s["frames_in_stated_wall"], 60)
        self.assertAlmostEqual(s["video_seconds_in_stated_wall"], 1.0)
        self.assertIn("projection", s["kind"])

    def test_verdict(self):
        self.assertFalse(wave21_verdict(100.0)["realtime_60fps"])
        self.assertTrue(wave21_verdict(16.0)["realtime_60fps"])
        with self.assertRaises(Wave21Error):
            wave21_sequence("turbo", out="/tmp/x.mp4")

    def test_tune_pipe_command_and_encode(self):
        cmd = ep.pipe_command("x.mp4", 3840, 2160, fps=60,
                              preset="ultrafast", tune="zerolatency")
        self.assertIn("zerolatency", cmd)
        with self.assertRaises(ValueError):
            ep.pipe_command("x.mp4", 64, 64, tune="bogus")
        with self.assertRaises(ValueError):
            ep.pipe_command("x.webm", 64, 64, codec="libvpx-vp9",
                            tune="zerolatency")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "tiny.mp4"
            frames = [np.full((48, 64, 3), i * 20, dtype=np.uint8)
                      for i in range(6)]
            r = ep.encode_frames(frames, str(out), 64, 48, fps=60,
                                 preset="ultrafast", tune="zerolatency")
            self.assertEqual(r["frames"], 6)
            probe = ep.probe_video(str(out), count_frames=True)
            self.assertEqual((probe["width"], probe["height"]), (64, 48))
            self.assertEqual(probe["nb_frames"], 6)

    def test_describe_no_fake_claim(self):
        self.assertIn("not claimed", wave21_describe()["realtime"])


if __name__ == "__main__":
    unittest.main()
