"""Tests for contrib/ashen_easy/video_render.py (VSE render_video execution).

    python -m unittest contrib.ashen_easy.tests.test_video_render -v

Real ffmpeg renders at 320x180@10fps, ultrafast: pixels are measured back
from the encoded file (red -> purple mid-crossfade -> blue, text over
picture), not asserted from the spec. Skipped when ffmpeg is absent.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.timeline import Strip, Timeline  # noqa: E402
from ashen_easy.video_render import (  # noqa: E402
    VideoRenderError, build_video_filter_complex, describe, probe_video,
)

FFMPEG = shutil.which("ffmpeg")


def centre_rgb(path, t):
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(t), "-i", path, "-frames:v", "1",
         "-vf", "crop=40:40:140:20,scale=1:1", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return list(raw[:3])


@unittest.skipUnless(FFMPEG, "ffmpeg not on PATH")
class TestRenderVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="ashen_vse_test_")
        cls.red = os.path.join(cls.dir, "red.mp4")
        cls.blue = os.path.join(cls.dir, "blue.mp4")
        cls.still = os.path.join(cls.dir, "green.png")
        cls.voice = os.path.join(cls.dir, "vo.wav")
        for args in (
                ["-f", "lavfi", "-i", "color=c=red:s=320x180:r=10:d=3",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", cls.red],
                ["-f", "lavfi", "-i", "color=c=blue:s=320x180:r=10:d=3",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", cls.blue],
                ["-f", "lavfi", "-i", "color=c=green:s=160x90",
                 "-frames:v", "1", cls.still],
                ["-f", "lavfi", "-i", "sine=frequency=440:d=5",
                 "-c:a", "pcm_s16le", cls.voice]):
            subprocess.run([FFMPEG, "-v", "error", "-y", *args], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def sample(self):
        return (Timeline(fps=10, width=320, height=180)
                .video(self.red, seconds=2).crossfade(seconds=1)
                .video(self.blue, seconds=2)
                .text("Chapter 1", seconds=1, at_seconds=2)
                .voice(self.voice, seconds=3)
                .marker("Intro", at_seconds=0).marker("Main", at_seconds=2))

    def test_plan_graph(self):
        plan = build_video_filter_complex(self.sample())
        graph = plan["filter_complex"]
        self.assertIn("fade=t=in:st=0:d=1:alpha=1", graph)      # crossfade
        self.assertIn("overlay=0:0", graph)
        self.assertIn("drawtext=", graph)                        # text strip
        self.assertTrue(graph.endswith("format=yuv420p[vout]"))
        # canvas + 2 movies; text draws on the composite, no input of its own
        self.assertEqual(len(plan["inputs"]), 3)
        self.assertEqual(plan["strips"], ["red", "blue", "text"])

    def test_render_crossfade_text_audio_chapters_measured(self):
        out = os.path.join(self.dir, "edit.mp4")
        report = self.sample().render_video(out, preset="ultrafast", crf=28)
        self.assertEqual((report["width"], report["height"]), (320, 180))
        self.assertEqual(report["frames"], 30)                   # 3s @ 10fps
        self.assertAlmostEqual(report["duration_s"], 3.0, delta=0.15)
        self.assertTrue(report["has_audio"])
        self.assertEqual(report["chapters"], ["Intro", "Main"])
        self.assertEqual(report["transitions_executed"],
                         ["crossfade:red->blue"])
        r, g, b = centre_rgb(out, 0.5)
        self.assertGreater(r, 200); self.assertLess(b, 60)       # red strip
        r, g, b = centre_rgb(out, 1.5)
        self.assertTrue(80 < r < 180 and 80 < b < 180)           # mid-xfade
        r, g, b = centre_rgb(out, 2.5)
        self.assertGreater(b, 200); self.assertLess(r, 60)       # blue+text
        raw = subprocess.run(
            [FFMPEG, "-v", "error", "-ss", "2.5", "-i", out,
             "-frames:v", "1", "-vf", "crop=320:50:0:130",
             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True).stdout
        self.assertGreater(sum(px > 200 for px in raw), 50)      # white text

    def test_image_color_opacity_and_silent(self):
        tl = (Timeline(fps=10, width=320, height=180)
              .image(self.still, seconds=1)
              .color("#FF0000", seconds=1, opacity=0.5, channel=3,
                     at_seconds=0))
        out = os.path.join(self.dir, "still.mkv")
        report = tl.render_video(out, preset="ultrafast", crf=28)
        self.assertFalse(report["has_audio"])                    # no sound
        self.assertEqual(report["frames"], 10)
        r, g, b = centre_rgb(out, 0.5)                           # red@50% / green
        self.assertTrue(80 < r < 180 and 60 < g < 180 and b < 80)

    def test_trim_and_speed(self):
        tl = (Timeline(fps=10, width=320, height=180)
              .video(self.red, seconds=1, trim_start_frames=10, speed=2.0))
        plan = build_video_filter_complex(tl)
        self.assertIn("trim=start=1:end=3", plan["filter_complex"])
        self.assertIn("setpts=(PTS-STARTPTS)/2", plan["filter_complex"])

    def test_preflight_errors_carry_the_fix(self):
        cases = [
            Timeline(fps=10).video("/nope/missing.mp4", seconds=1),
            Timeline(fps=10, width=321, height=180).color("#FF0000", seconds=1),
            (Timeline(fps=10).video(self.red, seconds=2)
             .transition("glow", seconds=0.5).video(self.blue, seconds=2)),
            Timeline(fps=10).add(Strip(name="adj", kind="adjustment",
                                       duration_frames=10)),
            Timeline(fps=10).voice(self.voice, seconds=1),       # no picture
        ]
        for tl in cases:
            with self.subTest(strips=[s.name for s in tl.strips]):
                with self.assertRaises(VideoRenderError):
                    build_video_filter_complex(tl)
        with self.assertRaises(VideoRenderError):                # bad ext
            self.sample().render_video(os.path.join(self.dir, "x.gif"))

    def test_probe_and_describe(self):
        info = probe_video(self.red)
        self.assertEqual((info["width"], info["height"]), (320, 180))
        self.assertIn("crossfade", describe()["executed_transitions"])
        with self.assertRaises(VideoRenderError):
            probe_video("/nope/missing.mp4")


if __name__ == "__main__":
    unittest.main()
