"""Depth tests: VSE editing ops, blend modes, wipe/gamma transitions,
strip transform/colour, frame-range + codec renders, still export, and
audio EQ/reverb/pitch/volume-keyframes.

    python -m unittest contrib.ashen_easy.tests.test_vse_depth -v

Pixels and levels are measured back from encoded files (blend arithmetic,
wipe edge position, gamma midpoint, PiP rectangle, EQ gain in dB), not
asserted from the spec. Skipped when ffmpeg is absent (editing-op tests
are pure and always run).
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import audio_render as ar  # noqa: E402
from ashen_easy.timeline import Timeline, TimelineError  # noqa: E402
from ashen_easy.video_render import (  # noqa: E402
    VideoRenderError, build_video_filter_complex, export_frame)

FFMPEG = shutil.which("ffmpeg")


def pixel(path, t, x=80, y=45):
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(t), "-i", path, "-frames:v", "1",
         "-vf", f"crop=2:2:{x}:{y},scale=1:1", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return list(raw[:3])


def tone(path, freq, peak_db, secs=4.0, sr=48000, gate=None):
    amp = 10 ** (peak_db / 20)
    samples = array("h")
    for i in range(int(secs * sr)):
        t = i / sr
        on = gate is None or gate[0] <= t < gate[1]
        v = int(32767 * amp * math.sin(2 * math.pi * freq * t)) if on else 0
        samples.extend([v, v])
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return path


class TestEditingOps(unittest.TestCase):
    def sample(self):
        return (Timeline(fps=30)
                .video("a.mp4", seconds=4).crossfade(seconds=0.5)
                .video("b.mp4", seconds=4)
                .voice("v.wav", seconds=8, fade_in_seconds=0.5,
                       volume_keyframes=((0, 0), (240, -24)))
                .marker("Mid", at_seconds=4))

    def test_split_is_seamless_and_keeps_transition(self):
        tl = self.sample()
        first, second = tl.split("b", at_seconds=6)
        a, b = tl.strip(first), tl.strip(second)
        self.assertEqual((a.frame_start, a.duration_frames), (105, 75))
        self.assertEqual((b.frame_start, b.duration_frames), (180, 45))
        self.assertEqual(b.trim_start_frames, 75)      # source continues
        self.assertEqual(tl.transitions[0].strip_b, "b")  # into first part
        self.assertEqual(tl.validate(), [])
        with self.assertRaises(TimelineError):
            tl.split("b", at_frame=105)                # not interior

    def test_split_audio_fades_and_keyframes_continuous(self):
        tl = self.sample()
        first, second = tl.split("v", at_seconds=4)
        a, b = tl.strip(first), tl.strip(second)
        self.assertGreater(a.audio.fade_in_frames, 0)
        self.assertEqual(b.audio.fade_in_frames, 0)
        self.assertEqual(a.audio.volume_keyframes[-1], (120, -12.0))
        self.assertEqual(b.audio.volume_keyframes[0], (0, -12.0))
        self.assertEqual(b.audio.volume_keyframes[-1], (120, -24.0))
        self.assertEqual(tl.validate(), [])

    def test_ripple_delete_closes_gap_including_crossfade(self):
        tl = self.sample()
        tl.ripple_delete("a")
        self.assertEqual(tl.strip("b").frame_start, 0)   # was 105, overlapped
        self.assertEqual(tl.transitions, [])
        tl2 = (Timeline(fps=10).video("a.mp4", seconds=2)
               .video("b.mp4", seconds=2).video("c.mp4", seconds=2)
               .marker("C", at_seconds=4))
        tl2.ripple_delete("b")
        self.assertEqual(tl2.strip("c").frame_start, 20)
        self.assertEqual(tl2.markers[0].frame, 20)
        self.assertEqual(tl2.duration_frames, 40)

    def test_duplicate_slip_move_remove(self):
        tl = self.sample()
        copy = tl.duplicate("b")
        self.assertEqual(copy, "b_copy")
        self.assertEqual(tl.strip(copy).frame_start, 225)  # appended on ch.2
        self.assertEqual(tl.slip("b", 15).trim_start_frames, 15)
        with self.assertRaises(TimelineError):
            tl.slip("b", -100)
        self.assertEqual(tl.move("b_copy", channel=5).channel, 5)
        tl.remove("b_copy")
        self.assertNotIn("b_copy", [s.name for s in tl.strips])
        with self.assertRaises(TimelineError):
            tl.move("b")                                   # nothing to move

    def test_transform_colour_audio_fields_validate_and_round_trip(self):
        tl = (Timeline(fps=30)
              .video("a.mp4", seconds=2, scale=0.5, offset_x=40,
                     rotation_deg=5, saturation=0, blend="multiply")
              .voice("v.wav", seconds=2, bass_db=3, reverb=0.3,
                     pitch_semitones=2, volume_keyframes=((0, 0), (60, -12))))
        tl2 = Timeline.from_dict(tl.to_dict())
        s = tl2.strip("a")
        self.assertEqual((s.scale, s.offset_x, s.blend), (0.5, 40, "multiply"))
        self.assertEqual(tl2.strip("v").audio.volume_keyframes,
                         ((0, 0.0), (60, -12.0)))
        for kw in ({"scale": 0}, {"saturation": 9}, {"offset_x": 1.5}):
            with self.assertRaises(TimelineError):
                Timeline().video("a.mp4", seconds=1, **kw)
        for kw in ({"reverb": 2}, {"pitch_semitones": 24},
                   {"volume_keyframes": ((0, 0), (0, -3))}):
            with self.assertRaises(TimelineError):
                Timeline().voice("v.wav", seconds=1, **kw)
        bad = Timeline(fps=30).voice(
            "v.wav", seconds=1, volume_keyframes=((0, 0), (90, -12)))
        self.assertTrue(any("keyframe" in i for i in bad.validate()))


@unittest.skipUnless(FFMPEG, "ffmpeg not on PATH")
class TestVideoDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="ashen_vse_depth_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def render(self, tl, name="out.mp4", **kw):
        out = os.path.join(self.dir, name)
        kw.setdefault("preset", "ultrafast")
        kw.setdefault("crf", 20)
        return out, tl.render_video(out, **kw)

    def test_blend_modes_pixel_math(self):
        # base 0xC0=192 or 0x40=64 under strip; expected = blend arithmetic
        cases = [  # (base, strip, mode, expected grey)
            ("#C0C0C0", "#404040", "multiply", 48),
            ("#404040", "#C0C0C0", "add", 255),
            ("#404040", "#C0C0C0", "screen", 208),
            ("#C0C0C0", "#404040", "subtract", 128),
            ("#C0C0C0", "#404040", "darken", 64),
            ("#404040", "#C0C0C0", "lighten", 192),
            ("#404040", "#808080", "overlay", 64),
        ]
        for base, strip, mode, expected in cases:
            with self.subTest(mode=mode):
                tl = (Timeline(fps=10, width=160, height=90)
                      .color(base, seconds=1)
                      .color(strip, seconds=1, channel=3, at_seconds=0,
                             blend=mode))
                out, _ = self.render(tl, f"blend_{mode}.mp4")
                r, g, b = pixel(out, 0.5)
                self.assertAlmostEqual(r, expected, delta=10)
                self.assertAlmostEqual(r, g, delta=6)

    def test_blend_opacity_mixes_result_not_top_colour(self):
        # Regression (2026-12-28): ffmpeg blend all_opacity mixed the top
        # colour in, so 50% multiply #B0 over #40 gave 109 (lighter than
        # base) instead of 64*(0.5*176/255+0.5) = 54.
        tl = (Timeline(fps=10, width=160, height=90)
              .color("#404040", seconds=1)
              .color("#B0B0B0", seconds=1, channel=3, at_seconds=0,
                     blend="multiply", opacity=0.5))
        out, _ = self.render(tl, "blend_opacity.mp4")
        self.assertAlmostEqual(pixel(out, 0.5)[0], 54, delta=8)

    def test_blend_strip_only_inside_its_range_and_pip(self):
        # Multiply PiP strip delayed: outside its time/rect, base unchanged.
        tl = (Timeline(fps=10, width=160, height=90)
              .color("#C0C0C0", seconds=3)
              .color("#404040", seconds=1, channel=3, at_seconds=1,
                     blend="multiply", scale=0.5, offset_x=40))
        out, _ = self.render(tl, "blend_pip.mp4")
        self.assertAlmostEqual(pixel(out, 0.5)[0], 192, delta=10)  # before
        self.assertAlmostEqual(pixel(out, 1.5, x=130)[0], 48, delta=10)
        self.assertAlmostEqual(pixel(out, 1.5, x=20)[0], 192, delta=10)
        self.assertAlmostEqual(pixel(out, 2.5, x=130)[0], 192, delta=10)

    def test_alpha_under_shows_through_semitransparent_above(self):
        tl = (Timeline(fps=10, width=160, height=90)
              .color("#FF0000", seconds=3, opacity=0.5)
              .color("#0000FF", seconds=1, channel=3, at_seconds=1,
                     blend="alpha_under"))
        out, _ = self.render(tl, "under.mp4")
        r, g, b = pixel(out, 0.5)
        self.assertTrue(r > 100 and b < 40, (r, g, b))   # red over black
        r, g, b = pixel(out, 1.5)
        self.assertTrue(r > 100 and b > 100, (r, g, b))  # red over blue
        r, g, b = pixel(out, 2.5)
        self.assertTrue(r > 100 and b < 40, (r, g, b))

    def test_wipe_direction_and_gamma_midpoint(self):
        def edit(kind, **kw):
            tl = (Timeline(fps=10, width=160, height=90)
                  .color("#FF0000", seconds=2, name="red")
                  .transition(kind, seconds=1, **kw)
                  .color("#0000FF", seconds=2, name="blue"))
            return self.render(tl, f"{kind}_{kw.get('direction', 'x')}.mp4")[0]
        out = edit("wipe", direction="right")   # edge travels right
        self.assertGreater(pixel(out, 1.5, x=20)[2], 200)   # left revealed
        self.assertGreater(pixel(out, 1.5, x=140)[0], 200)  # right still red
        out = edit("wipe", direction="left")
        self.assertGreater(pixel(out, 1.5, x=140)[2], 200)
        self.assertGreater(pixel(out, 1.5, x=20)[0], 200)
        gamma = pixel(edit("gamma_cross"), 1.5)
        linear = pixel(edit("crossfade"), 1.5)
        # gamma alpha at midpoint = 0.5^(1/2.2) = 0.73 -> bluer than linear
        self.assertGreater(gamma[2], linear[2] + 30)
        self.assertLess(gamma[0], linear[0] - 30)

    def test_transform_pip_rotation_and_colour_mods(self):
        tl = (Timeline(fps=10, width=160, height=90)
              .color("#0000FF", seconds=1)
              .color("#FF0000", seconds=1, channel=3, at_seconds=0,
                     scale=0.5, offset_x=40))
        out, _ = self.render(tl, "pip.mp4")
        self.assertGreater(pixel(out, 0.5, x=140)[0], 200)  # PiP right side
        self.assertGreater(pixel(out, 0.5, x=20)[2], 200)   # base left
        tl = (Timeline(fps=10, width=160, height=90)
              .color("#0000FF", seconds=1)
              .color("#FF0000", seconds=1, channel=3, at_seconds=0,
                     scale=0.5, rotation_deg=45))
        out, _ = self.render(tl, "rot.mp4")
        self.assertGreater(pixel(out, 0.5)[0], 200)          # centre red
        self.assertGreater(pixel(out, 0.5, x=42, y=24)[2], 150)  # corner cut
        for kw, check in [
                ({"saturation": 0}, lambda p: abs(p[0] - p[1]) < 12),
                ({"hue_deg": 120}, lambda p: p[1] > p[0] + 60),
                ({"brightness": 0.5}, lambda p: p[0] > 150)]:
            tl = Timeline(fps=10, width=160, height=90).color(
                "#FF0000" if "brightness" not in kw else "#404040",
                seconds=1, **kw)
            out, _ = self.render(tl, f"col_{list(kw)[0]}.mp4")
            self.assertTrue(check(pixel(out, 0.5)), (kw, pixel(out, 0.5)))

    def test_frame_range_codecs_and_still(self):
        voice = tone(os.path.join(self.dir, "vo.wav"), 440, -12, secs=3)
        tl = (Timeline(fps=10, width=160, height=90)
              .color("#FF0000", seconds=3)
              .voice(voice, seconds=3)
              .marker("Intro", at_seconds=0).marker("Main", at_seconds=2))
        out, report = self.render(tl, "range.mp4",
                                  start_frame=10, end_frame=30)
        self.assertEqual(report["frames"], 20)
        self.assertEqual(report["frame_range"], [10, 30])
        self.assertEqual(report["chapters"], ["Intro", "Main"])  # shifted
        self.assertTrue(report["has_audio"])
        out, report = self.render(tl, "edit.webm")
        self.assertEqual(report["video_codec"], "vp9")
        self.assertEqual(report["audio_codec"], "opus")
        silent = Timeline(fps=10, width=160, height=90).color(
            "#00FF00", seconds=1)
        out, report = self.render(silent, "master.mov", codec="prores")
        self.assertEqual(report["video_codec"], "prores")
        still = os.path.join(self.dir, "preview.png")
        info = export_frame(tl, still, at_seconds=0.5)
        self.assertEqual((info["width"], info["height"]), (160, 90))
        self.assertGreater(pixel(still, 0)[0], 200)

    def test_depth_preflight_errors(self):
        cases = [
            Timeline(fps=10).color("#FF0000", seconds=2)
            .transition("gamma_cross", seconds=0.5)
            .color("#0000FF", seconds=2, blend="multiply"),
            Timeline(fps=10).color("#FF0000", seconds=2)
            .transition("wipe", seconds=0.5)
            .text("Hi", seconds=2, channel=2),
            Timeline(fps=10).text("Hi", seconds=1, rotation_deg=10),
        ]
        for tl in cases:
            with self.assertRaises(VideoRenderError):
                build_video_filter_complex(tl)
        tl = Timeline(fps=10, width=160, height=90).color("#FF0000",
                                                          seconds=1)
        with self.assertRaises(VideoRenderError):   # prores not in mp4
            tl.render_video(os.path.join(self.dir, "x.mp4"), codec="prores")
        with self.assertRaises(VideoRenderError):   # range past end
            tl.render_video(os.path.join(self.dir, "x.mp4"), end_frame=99)
        with self.assertRaises(VideoRenderError):
            export_frame(tl, os.path.join(self.dir, "x.gif"), frame=0)


@unittest.skipUnless(FFMPEG, "ffmpeg not on PATH")
class TestAudioDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="ashen_audio_depth_")
        cls.t440 = tone(f"{cls.dir}/t440.wav", 440, -12)
        cls.t100 = tone(f"{cls.dir}/t100.wav", 100, -12)
        cls.t8k = tone(f"{cls.dir}/t8k.wav", 8000, -12)
        cls.gated = tone(f"{cls.dir}/gated.wav", 440, -12, gate=(0, 1))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def render(self, tl, name):
        return tl.render_audio(os.path.join(self.dir, name),
                               loudnorm=False)["out"]

    def test_volume_keyframes_ramp_measured(self):
        tl = Timeline(fps=30).voice(
            self.t440, seconds=4,
            volume_keyframes=((0, 0), (60, -24), (120, -24)))
        out = self.render(tl, "kf.wav")
        early = ar.measure_level(out, 0, 0.3)["mean_db"]
        late = ar.measure_level(out, 3, 0.8)["mean_db"]
        self.assertAlmostEqual(early, -15, delta=2.5)   # -12 peak sine RMS
        self.assertAlmostEqual(late, -39, delta=2.5)    # 24 dB down

    def test_eq_bass_boost_treble_cut(self):
        out = self.render(Timeline(fps=30).voice(
            self.t100, seconds=2, bass_db=12), "bass.wav")
        self.assertGreater(ar.measure_level(out, 0.5, 1)["mean_db"], -11)
        out = self.render(Timeline(fps=30).voice(
            self.t8k, seconds=2, treble_db=-20), "treble.wav")
        self.assertLess(ar.measure_level(out, 0.5, 1)["mean_db"], -25)

    def test_reverb_tail_and_pitch_shift(self):
        out = self.render(Timeline(fps=30).voice(
            self.gated, seconds=4, reverb=0.9), "reverb.wav")
        tail = ar.measure_level(out, 1.2, 0.6)["mean_db"]
        dry = ar.measure_level(self.gated, 1.2, 0.6)["mean_db"]
        self.assertGreater(tail, dry + 20)
        out = self.render(Timeline(fps=30).voice(
            self.t440, seconds=2, pitch_semitones=12), "pitch.wav")
        at440 = ar.measure_level(
            out, 0.5, 1, extra_filter="bandpass=f=440:width_type=o:w=0.5")
        at880 = ar.measure_level(
            out, 0.5, 1, extra_filter="bandpass=f=880:width_type=o:w=0.5")
        self.assertGreater(at880["mean_db"], at440["mean_db"] + 6)


if __name__ == "__main__":
    unittest.main()
