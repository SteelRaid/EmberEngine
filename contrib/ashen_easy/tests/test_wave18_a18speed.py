"""Wave18 A18 speed: profiles/verdict math + async writer exactness.

No GL here: the async pipe is exercised with a fake renderer at
64x48 lossless, where serial vs async must be byte-identical.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/

import numpy as np  # noqa: E402

import encoder_pipe as ep  # noqa: E402
from ashen_easy.wave18_a18speed import (  # noqa: E402
    Wave18SpeedError, wave18_describe, wave18_profiles, wave18_sequence,
    wave18_verdict)


class FakeRenderer:
    def render(self, scene, camera):
        t = camera
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, 0] = int(t * 100) % 256
        frame[8:24, 8:40, 1] = 200
        return frame


def frame_scene(t):
    return None, t


class TestWave18Speed(unittest.TestCase):
    def test_profiles(self):
        profiles = wave18_profiles()
        self.assertEqual(set(profiles),
                         {"quality_wave16", "exact_async", "balanced", "fast"})
        q, e, f = (profiles[k] for k in
                   ("quality_wave16", "exact_async", "fast"))
        # exact_async differs from quality only by the writer.
        for key in ("samples", "shadow_size", "preset", "threads"):
            self.assertEqual(q[key], e[key], key)
        self.assertFalse(q["async_writer"])
        self.assertTrue(e["async_writer"])
        self.assertLess(f["samples"], q["samples"])
        self.assertTrue(f["tradeoff"])
        profiles["fast"]["samples"] = 99  # fresh copies
        self.assertEqual(wave18_profiles()["fast"]["samples"], 1)

    def test_verdict_math(self):
        v = wave18_verdict(166.67)
        self.assertFalse(v["realtime_60fps"])
        self.assertAlmostEqual(v["slowdown_vs_realtime"], 10.0, places=1)
        self.assertTrue(wave18_verdict(16.0)["realtime_60fps"])
        with self.assertRaises(Wave18SpeedError):
            wave18_verdict(0)

    def test_bad_profile(self):
        with self.assertRaises(Wave18SpeedError):
            wave18_sequence("turbo", out="/tmp/x.mp4")

    def test_describe(self):
        d = wave18_describe()
        self.assertIn("fast", d["profiles"])
        self.assertIn("not claimed", d["realtime"])

    def test_async_writer_byte_identical_lossless(self):
        with tempfile.TemporaryDirectory() as td:
            serial = Path(td) / "serial.mkv"
            async_ = Path(td) / "async.mkv"
            r1 = ep.render_sequence_pipe(
                FakeRenderer(), frame_scene, str(serial), count=12,
                fps=60, lossless=True)
            r2 = ep.render_sequence_pipe(
                FakeRenderer(), frame_scene, str(async_), count=12,
                fps=60, lossless=True, async_writer=True, queue_frames=2)
            self.assertEqual(r1["frames"], 12)
            self.assertEqual(r2["frames"], 12)
            self.assertTrue(r2["async_writer"])
            # Decoded frames identical (MKV headers carry a random
            # UID/date, so file bytes legitimately differ).
            import subprocess
            def decoded(p):
                return subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error",
                     "-i", str(p), "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-"], capture_output=True, check=True).stdout
            self.assertEqual(decoded(serial), decoded(async_))
            self.assertEqual(len(decoded(serial)), 12 * 64 * 48 * 3)

    def test_async_writer_bad_queue(self):
        with self.assertRaises(ValueError):
            ep.render_sequence_pipe(
                FakeRenderer(), frame_scene, "/tmp/x.mp4", count=2,
                async_writer=True, queue_frames=0)

    def test_async_writer_render_failure_propagates(self):
        class Boom:
            def __init__(self):
                self.n = 0

            def render(self, scene, camera):
                self.n += 1
                if self.n > 3:
                    raise RuntimeError("render boom")
                return np.zeros((48, 64, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError):
                ep.render_sequence_pipe(
                    Boom(), frame_scene, str(Path(td) / "boom.mkv"),
                    count=10, fps=60, lossless=True, async_writer=True,
                    queue_frames=1)


if __name__ == "__main__":
    unittest.main()
