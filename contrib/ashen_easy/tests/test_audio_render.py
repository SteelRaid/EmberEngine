"""Tests for contrib/ashen_easy/audio_render.py -- REAL ffmpeg apply.

Unlike test_timeline (spec strings), these render actual audio from
synthetic tones and assert measured levels/LUFS from the written files:
strip volume/pan/fade/delay/trim/speed, sidechain ducking dip in dB,
two-pass loudnorm hitting its LUFS target. Skipped without ffmpeg.

    python -m unittest contrib.ashen_easy.tests.test_audio_render -v
"""
import math
import os
import shutil
import sys
import tempfile
import unittest
import wave
from array import array
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import audio_render as ar  # noqa: E402
from ashen_easy.timeline import Strip, Timeline  # noqa: E402

HAVE_FFMPEG = shutil.which("ffmpeg") is not None
MUSIC_BP = "bandpass=f=150:width_type=o:w=0.5"  # isolate the music tone


def tone(path, freq, peak_db, secs=6.0, sr=48000, gate=None, channels=2):
    amp = 10 ** (peak_db / 20)
    samples = array("h")
    for i in range(int(secs * sr)):
        t = i / sr
        on = gate is None or gate[0] <= t < gate[1]
        v = int(32767 * amp * math.sin(2 * math.pi * freq * t)) if on else 0
        samples.extend([v] * channels)
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return path


class TestGraphAndErrors(unittest.TestCase):
    def test_effective_ratio_calibration(self):
        from ashen_easy.timeline import ducking
        r6 = ar.effective_ducking_ratio(ducking(reduction_db=-6))
        r12 = ar.effective_ducking_ratio(ducking(reduction_db=-12))
        r18 = ar.effective_ducking_ratio(ducking(reduction_db=-18))
        self.assertLess(r6, r12)
        self.assertLess(r12, r18)
        self.assertLessEqual(r18, 20.0)  # ffmpeg ratio cap

    def test_no_strips_and_missing_file_and_bad_ext(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ar.AudioRenderError):
                ar.render_timeline_audio(Timeline(), f"{d}/x.wav")
            tl = Timeline().voice(f"{d}/nope.wav", seconds=2)
            with self.assertRaises(ar.AudioRenderError):
                ar.render_timeline_audio(tl, f"{d}/x.wav")
            with self.assertRaises(ar.AudioRenderError):
                ar.mix_audio(f"{d}/x.xyz", voice="v.wav")
            with self.assertRaises(ar.AudioRenderError):
                ar.mix_audio(f"{d}/x.wav")

    def test_missing_ffmpeg_is_a_fix_it_error(self):
        with mock.patch.object(ar.shutil, "which", return_value=None):
            with self.assertRaises(ar.AudioRenderError) as ctx:
                ar.ffmpeg_path()
        self.assertIn("install", str(ctx.exception))


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not on PATH")
class TestRealApply(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="ashen_audio_test_")
        # Voice present only 2-4s; music constant. Distinct frequencies so
        # the music level under voice can be measured by band-pass.
        cls.voice = tone(f"{cls.dir}/voice.wav", 1000, -6, gate=(2, 4))
        cls.music = tone(f"{cls.dir}/music.wav", 150, -12)
        cls.renders = {}
        for duck in (None, -6, -12):
            cls.renders[duck] = ar.mix_audio(
                f"{cls.dir}/mix_{duck}.wav", voice=cls.voice,
                music=cls.music, music_db=0, duck_db=duck, loudnorm=None)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def music_dip(self, path):
        off = ar.measure_level(path, 0.5, 1, extra_filter=MUSIC_BP)["mean_db"]
        on = ar.measure_level(path, 2.5, 1, extra_filter=MUSIC_BP)["mean_db"]
        return off - on

    def test_ducking_really_dips_music_by_requested_db(self):
        self.assertLess(abs(self.music_dip(self.renders[None]["out"])), 2.0)
        dip6 = self.music_dip(self.renders[-6]["out"])
        dip12 = self.music_dip(self.renders[-12]["out"])
        self.assertTrue(3.5 < dip6 < 9.5, dip6)
        self.assertTrue(9.0 < dip12 < 16.0, dip12)
        self.assertGreater(dip12, dip6 + 3)
        report = self.renders[-12]["ducking"][0]
        self.assertEqual(report["reduction_db"], -12)
        self.assertIn("sidechaincompress", report["ffmpeg_filter"])
        self.assertAlmostEqual(self.renders[-12]["duration_s"], 6.0, delta=0.15)

    def test_strip_volume_delay_pan_fade(self):
        d = self.dir
        tl = Timeline(fps=30).music(self.music, seconds=2, at_seconds=2,
                                     volume_db=-20)
        out = tl.render_audio(f"{d}/delayed.wav", loudnorm=False)["out"]
        self.assertLess(ar.measure_level(out, 0, 1.5)["mean_db"], -60)
        # sine peak -12 -> RMS -15, minus 20 dB strip gain = -35
        self.assertAlmostEqual(ar.measure_level(out, 2.5, 1)["mean_db"],
                               -35, delta=2.5)

        tl = Timeline(fps=30).sound(self.music, role="music", seconds=3,
                                     pan=-1.0, volume_db=0)
        out = tl.render_audio(f"{d}/pan.wav", loudnorm=False)["out"]
        left = ar.measure_level(out, 0.5, 1,
                                extra_filter="pan=mono|c0=c0")["mean_db"]
        right = ar.measure_level(out, 0.5, 1,
                                 extra_filter="pan=mono|c0=c1")["mean_db"]
        self.assertGreater(left - right, 20)

        tl = Timeline(fps=30).music(self.music, seconds=4, volume_db=0,
                                     fade_in_seconds=2)
        out = tl.render_audio(f"{d}/fade.wav", loudnorm=False)["out"]
        early = ar.measure_level(out, 0, 0.4)["mean_db"]
        late = ar.measure_level(out, 3, 0.8)["mean_db"]
        self.assertLess(early, late - 8)

    def test_trim_speed_and_mono_upmix(self):
        d = self.dir
        tl = Timeline(fps=30)
        tl.add(Strip(name="fast", kind="sound", channel=1, frame_start=0,
                     duration_frames=60, source=self.music,
                     trim_start_frames=30, speed=2.0,
                     audio={"role": "music", "volume_db": 0}))
        report = tl.render_audio(f"{d}/fast.wav", loudnorm=False)
        self.assertAlmostEqual(report["duration_s"], 2.0, delta=0.15)
        self.assertGreater(report["mean_db"], -30)

        mono = tone(f"{d}/mono.wav", 440, -9, secs=2, channels=1)
        out = ar.mix_audio(f"{d}/mono_mix.wav", voice=mono,
                           loudnorm=None)["out"]
        left = ar.measure_level(out, 0.5, 1,
                                extra_filter="pan=mono|c0=c0")["mean_db"]
        right = ar.measure_level(out, 0.5, 1,
                                 extra_filter="pan=mono|c0=c1")["mean_db"]
        self.assertAlmostEqual(left, right, delta=1.5)

    def test_loudnorm_two_pass_hits_target(self):
        d = self.dir
        # Gated (LRA > 0) like real audio; a constant tone has LRA 0 and
        # ffmpeg loudnorm then falls back to dynamic even two-pass.
        quiet = tone(f"{d}/quiet.wav", 440, -24, secs=6, gate=(0, 4))
        report = ar.apply_loudnorm(quiet, f"{d}/loud.wav", "youtube")
        self.assertLess(report["measured_before"]["integrated_lufs"], -20)
        self.assertAlmostEqual(report["output_lufs"], -14.0, delta=1.0)
        self.assertLessEqual(report["output_true_peak_dbtp"], -0.7)
        self.assertEqual(report["normalization_type"], "linear")
        self.assertTrue(report["two_pass"])
        # Independent re-measure of the written file agrees.
        again = ar.measure_loudness(f"{d}/loud.wav")
        self.assertAlmostEqual(again["integrated_lufs"],
                               report["output_lufs"], delta=0.3)

    def test_timeline_duck_plus_loudnorm_end_to_end(self):
        tl = (Timeline(fps=30)
              .voice(self.voice, seconds=6)
              .music(self.music, seconds=6, volume_db=-18)
              .duck_music_under_voice(reduction_db=-12)
              .loudnorm("podcast"))
        report = tl.render_audio(f"{self.dir}/final.mp3")
        self.assertAlmostEqual(report["loudnorm"]["output_lufs"], -16.0,
                               delta=1.2)
        self.assertEqual(report["loudnorm"]["preset"], "podcast")
        self.assertEqual(len(report["strips"]), 2)
        self.assertAlmostEqual(report["duration_s"], 6.0, delta=0.3)

    def test_silent_loudnorm_refused(self):
        silent = tone(f"{self.dir}/silent.wav", 440, -120, secs=2)
        with self.assertRaises(ar.AudioRenderError):
            ar.apply_loudnorm(silent, f"{self.dir}/silent_out.wav")


if __name__ == "__main__":
    unittest.main()
