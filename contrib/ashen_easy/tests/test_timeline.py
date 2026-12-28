"""Tests for contrib/ashen_easy/timeline.py. Run from the repo root:

    python -m unittest contrib.ashen_easy.tests.test_timeline -v
    # or: python contrib/ashen_easy/tests/test_timeline.py

Spec-only module: no renderer/ffmpeg needed, filter strings are asserted
as text.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.timeline import (  # noqa: E402
    AudioStripSpec, DuckingSpec, LoudnormSpec, Marker, Strip, Timeline,
    TimelineError, Transition, audio_strip, cheat_sheet, describe, ducking,
    format_timecode, frames_to_seconds, loudnorm_preset, make_timeline,
    parse_timecode, seconds_to_frames,
)


def sample():
    return (Timeline(fps=30, width=1920, height=1080)
            .video("intro.mp4", seconds=4)
            .crossfade(seconds=0.5)
            .video("main.mp4", seconds=20)
            .text("Chapter 1", seconds=3)
            .voice("vo.wav", seconds=23.5)
            .music("bed.mp3", seconds=23.5, volume_db=-18)
            .duck_music_under_voice(reduction_db=-12)
            .loudnorm("youtube")
            .marker("Intro", at_seconds=0)
            .marker("Main", at_seconds=4))


class TestTimeHelpers(unittest.TestCase):
    def test_seconds_frames_round_trip(self):
        self.assertEqual(seconds_to_frames(4, 30), 120)
        self.assertEqual(seconds_to_frames(0.5, 30), 15)
        self.assertEqual(frames_to_seconds(120, 30), 4.0)

    def test_timecode_round_trip(self):
        self.assertEqual(format_timecode(30 * 90 + 12, 30), "00:01:30:12")
        self.assertEqual(parse_timecode("00:01:30:12", 30), 30 * 90 + 12)
        self.assertEqual(parse_timecode("01:30:12", 30), 30 * 90 + 12)

    def test_bad_time_values(self):
        for fn in (lambda: seconds_to_frames(-1, 30),
                   lambda: seconds_to_frames(1, 0),
                   lambda: parse_timecode("soon", 30),
                   lambda: parse_timecode("00:00:00:30", 30),
                   lambda: format_timecode(-1, 30)):
            with self.assertRaises(TimelineError):
                fn()


class TestEasyBuilder(unittest.TestCase):
    def test_sample_is_clean_and_frame_accurate(self):
        tl = sample()
        self.assertEqual(tl.validate(), [])
        intro, main = tl.strip("intro"), tl.strip("main")
        self.assertEqual((intro.frame_start, intro.end_frame), (0, 120))
        # crossfade pulls main back by 15 frames so the strips overlap
        self.assertEqual((main.frame_start, main.end_frame), (105, 705))
        self.assertEqual(main.overlap_frames(intro), 15)
        self.assertEqual(tl.duration_frames, 705)
        self.assertAlmostEqual(tl.duration_seconds, 23.5)
        self.assertEqual(len(tl.transitions), 1)
        self.assertEqual(tl.transitions[0].kind, "crossfade")

    def test_append_and_explicit_placement(self):
        tl = (Timeline(fps=24).video("a.mp4", frames=48)
              .video("b.mp4", frames=24)
              .image("c.png", seconds=1, at_seconds=10, channel=5))
        self.assertEqual(tl.strip("b").frame_start, 48)
        self.assertEqual(tl.strip("c").frame_start, 240)
        self.assertEqual(tl.channels, [2, 5])

    def test_names_auto_deduped_but_explicit_duplicates_rejected(self):
        tl = Timeline().video("a.mp4", seconds=1).video("a.mp4", seconds=1)
        self.assertEqual([s.name for s in tl.strips], ["a", "a_2"])
        with self.assertRaises(TimelineError):
            tl.video("b.mp4", seconds=1, name="a")

    def test_strips_at_bottom_to_top(self):
        tl = sample()
        kinds = [s.kind for s in tl.strips_at(50)]  # intro+title+voice+music
        self.assertIn("movie", kinds)
        self.assertEqual(kinds[-1], "sound")  # music, channel 4, is topmost
        self.assertLess(kinds.index("movie"), kinds.index("text"))

    def test_gaps(self):
        tl = (Timeline(fps=10).video("a.mp4", seconds=1)
              .video("b.mp4", seconds=1, at_seconds=3))
        self.assertEqual(tl.gaps(2), [{"channel": 2, "frame_start": 10,
                                       "end_frame": 30, "duration_frames": 20}])

    def test_duration_needs_exactly_one_unit(self):
        with self.assertRaises(TimelineError):
            Timeline().video("a.mp4")
        with self.assertRaises(TimelineError):
            Timeline().video("a.mp4", seconds=1, frames=30)

    def test_queued_transition_without_previous_strip(self):
        with self.assertRaises(TimelineError):
            Timeline().crossfade(seconds=0.5).video("a.mp4", seconds=2)

    def test_dangling_queued_transition_flagged(self):
        tl = Timeline().video("a.mp4", seconds=2).crossfade(seconds=0.5)
        self.assertTrue(any("no strip followed" in i for i in tl.validate()))
        with self.assertRaises(TimelineError):
            tl.check()


class TestStrips(unittest.TestCase):
    def test_aliases_and_defaults(self):
        s = Strip(name="x", kind="video", duration_frames=10)
        self.assertEqual(s.kind, "movie")
        self.assertEqual(s.end_frame, 10)
        self.assertEqual(s.frame_end_inclusive, 9)
        sound = Strip(name="y", kind="audio", duration_frames=10)
        self.assertEqual(sound.kind, "sound")
        self.assertIsInstance(sound.audio, AudioStripSpec)

    def test_unknown_kind_suggests_fix(self):
        with self.assertRaises(TimelineError) as cm:
            Strip(name="x", kind="moive", duration_frames=10)
        self.assertIn("movie", str(cm.exception))

    def test_invalid_strip_fields(self):
        for kw in (dict(channel=0), dict(frame_start=-1),
                   dict(duration_frames=0), dict(speed=0),
                   dict(opacity=1.5), dict(blend="sparkle")):
            with self.subTest(kw=kw), self.assertRaises(TimelineError):
                Strip(name="x", **kw)

    def test_source_too_short_for_trim_and_speed_flagged(self):
        tl = Timeline().add(Strip(
            name="fast", duration_frames=100, speed=2.0,
            trim_start_frames=10, source_duration_frames=150))
        self.assertTrue(any("source" in i for i in tl.validate()))

    def test_overlap_without_transition_flagged_with_transition_ok(self):
        tl = (Timeline(fps=10).video("a.mp4", seconds=2)
              .video("b.mp4", seconds=2, at_seconds=1))
        self.assertTrue(any("overlap" in i for i in tl.validate()))
        tl.add_transition("a", "b", frames=10)
        self.assertEqual(tl.validate(), [])


class TestTransitions(unittest.TestCase):
    def test_wipe_direction_validated(self):
        t = Transition("a", "b", kind="wipe", duration_frames=10,
                       direction="left")
        self.assertEqual(t.name, "wipe:a->b")
        with self.assertRaises(TimelineError):
            Transition("a", "b", kind="wipe", duration_frames=10,
                       direction="sideways")
        with self.assertRaises(TimelineError):
            Transition("a", "a", duration_frames=10)

    def test_transition_longer_than_overlap_flagged(self):
        tl = (Timeline(fps=10).video("a.mp4", seconds=2)
              .video("b.mp4", seconds=2, at_seconds=1.5))
        tl.add_transition("a", "b", frames=10)  # overlap is only 5
        self.assertTrue(any("overlap by only 5" in i for i in tl.validate()))


class TestAudioSpecs(unittest.TestCase):
    def test_audio_strip_factory_and_filters(self):
        spec = audio_strip("music", volume_db=-18, pan=-0.5,
                           fade_in_frames=30, fade_out_frames=60)
        self.assertAlmostEqual(spec.volume_linear, 10 ** (-18 / 20))
        filters = spec.ffmpeg_filters(fps=30, duration_frames=300)
        self.assertIn("volume=-18dB", filters)
        self.assertTrue(any(f.startswith("pan=stereo") for f in filters))
        self.assertIn("afade=t=in:st=0:d=1", filters)
        self.assertIn("afade=t=out:st=8:d=2", filters)

    def test_mute_and_fade_out_needs_duration(self):
        self.assertEqual(audio_strip(mute=True).ffmpeg_filters(), ["volume=0"])
        with self.assertRaises(TimelineError):
            audio_strip(fade_out_frames=30).ffmpeg_filters()

    def test_invalid_audio_fields(self):
        for kw in (dict(role="kazoo"), dict(volume_db=99), dict(pan=2),
                   dict(channels=3), dict(sample_rate=12345)):
            with self.subTest(kw=kw), self.assertRaises(TimelineError):
                audio_strip(**kw)

    def test_voice_music_roles_and_levels(self):
        tl = sample()
        self.assertEqual([s.name for s in tl.audio_strips("voice")], ["vo"])
        music = tl.audio_strips("music")[0]
        self.assertEqual(music.audio.volume_db, -18)
        # music defaults to channel 4 so it runs parallel to voice on channel 1
        self.assertEqual((music.channel, music.frame_start), (4, 0))

    def test_fades_exceeding_strip_flagged(self):
        tl = Timeline(fps=10).music("m.mp3", seconds=1,
                                    fade_in_seconds=0.8,
                                    fade_out_seconds=0.8)
        self.assertTrue(any("fade" in i for i in tl.validate()))


class TestDucking(unittest.TestCase):
    def test_filter_string_and_threshold(self):
        spec = ducking("voice", "music", reduction_db=-12,
                       threshold_db=-20, ratio=8, attack_ms=20,
                       release_ms=300)
        self.assertAlmostEqual(spec.threshold_linear, 0.1)
        f = spec.ffmpeg_filter()
        self.assertTrue(f.startswith("sidechaincompress=threshold=0.100000"))
        self.assertIn("ratio=8", f)
        self.assertIn("attack=20", f)
        self.assertIn("release=300", f)

    def test_same_role_and_bad_ranges_rejected(self):
        with self.assertRaises(TimelineError):
            ducking("voice", "voice")
        with self.assertRaises(TimelineError):
            ducking(reduction_db=3)
        with self.assertRaises(TimelineError):
            DuckingSpec(ratio=0.5)

    def test_ducking_without_strips_flagged(self):
        tl = Timeline().video("a.mp4", seconds=2).duck_music_under_voice()
        issues = tl.validate()
        self.assertEqual(sum("no " in i and "audio strip" in i
                             for i in issues), 2)


class TestLoudnorm(unittest.TestCase):
    def test_presets(self):
        yt = loudnorm_preset("youtube")
        self.assertEqual((yt.integrated, yt.true_peak, yt.range),
                         (-14.0, -1.0, 11.0))
        self.assertEqual(yt.ffmpeg_filter(), "loudnorm=I=-14:TP=-1:LRA=11")
        self.assertEqual(loudnorm_preset("broadcast").integrated, -23.0)
        self.assertEqual(loudnorm_preset("podcast", integrated=-15).integrated,
                         -15.0)
        with self.assertRaises(TimelineError):
            loudnorm_preset("loudest")

    def test_ranges_are_ffmpegs(self):
        for kw in (dict(integrated=-4), dict(true_peak=1), dict(range=0),
                   dict(range=21)):
            with self.subTest(kw=kw), self.assertRaises(TimelineError):
                LoudnormSpec(**kw)

    def test_two_pass_measured(self):
        spec = loudnorm_preset("youtube").with_measured({
            "input_i": "-20.5", "input_tp": "-3.0", "input_lra": "8.0",
            "input_thresh": "-31.0", "target_offset": "0.5"})
        self.assertTrue(spec.two_pass_ready)
        f = spec.ffmpeg_filter()
        self.assertIn("measured_I=-20.5", f)
        self.assertIn("linear=true", f)
        self.assertIn("print_format=json",
                      loudnorm_preset("youtube").analysis_filter())
        with self.assertRaises(TimelineError):
            loudnorm_preset("youtube").with_measured({"input_i": "-20"})
        with self.assertRaises(TimelineError):
            LoudnormSpec(measured_integrated=-20)  # partial measured set


class TestMarkers(unittest.TestCase):
    def test_sorted_timestamps_and_chapters(self):
        tl = (Timeline(fps=30).video("a.mp4", seconds=120)
              .marker("Later", at_seconds=65)
              .marker("Intro", at_seconds=0))
        self.assertEqual([m.name for m in tl.markers], ["Intro", "Later"])
        self.assertEqual(tl.chapters_youtube(), "00:00 Intro\n01:05 Later")
        meta = tl.chapters_ffmetadata()
        self.assertIn("[CHAPTER]", meta)
        self.assertIn("START=65000", meta)
        self.assertIn("title=Later", meta)

    def test_marker_past_end_and_duplicate_flagged(self):
        tl = (Timeline(fps=10).video("a.mp4", seconds=2)
              .marker("A", at_seconds=1).marker("B", at_seconds=1)
              .marker("C", at_seconds=9))
        issues = " ".join(tl.validate())
        self.assertIn("past the end", issues)
        self.assertIn("share frame", issues)

    def test_marker_validation(self):
        with self.assertRaises(TimelineError):
            Marker(name="", frame=0)
        with self.assertRaises(TimelineError):
            Timeline().marker("X")  # no time given
        self.assertEqual(Marker("X", 0, color="gray").color, "grey")


class TestSerialisationAndOneCall(unittest.TestCase):
    def test_dict_round_trip_is_json(self):
        tl = sample()
        plan = json.loads(json.dumps(tl.to_dict()))
        self.assertEqual(plan["loudnorm"]["ffmpeg_filter"],
                         "loudnorm=I=-14:TP=-1:LRA=11")
        self.assertIn("sidechaincompress", plan["ducking"][0]["ffmpeg_filter"])
        back = Timeline.from_dict(plan)
        self.assertEqual(back.to_dict(), tl.to_dict())
        self.assertEqual(back.validate(), [])

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "edit.json")
            sample().save(path)
            self.assertEqual(Timeline.load(path).duration_frames, 705)

    def test_make_timeline_from_list(self):
        tl = make_timeline([
            {"kind": "video", "source": "a.mp4", "seconds": 4},
            {"transition": "crossfade", "seconds": 0.5},
            {"kind": "video", "source": "b.mp4", "seconds": 6},
            {"kind": "voice", "source": "vo.wav", "seconds": 9.5},
            {"kind": "music", "source": "bed.mp3", "seconds": 9.5},
            {"ducking": {"reduction_db": -12}},
            {"loudnorm": "podcast"},
            {"marker": "Intro", "at_seconds": 0},
        ], fps=30)
        self.assertEqual(tl.validate(), [])
        self.assertEqual(tl.audio_strips("voice")[0].name, "vo")
        self.assertEqual(tl.loudnorm_spec.integrated, -16.0)
        self.assertEqual(tl.duration_frames, 285)

    def test_make_timeline_from_plan_dict(self):
        tl = make_timeline(sample().to_dict())
        self.assertEqual(tl.duration_frames, 705)

    def test_describe_and_cheat_sheet(self):
        cat = describe()
        self.assertIn("crossfade", cat["transition_kinds"])
        self.assertIn("youtube", cat["loudnorm_presets"])
        json.dumps(cat)
        self.assertIn("crossfade", cheat_sheet())
        info = sample().describe()
        self.assertEqual(info["issues"], [])
        self.assertEqual(info["duration_timecode"], "00:00:23:15")


if __name__ == "__main__":
    unittest.main()
