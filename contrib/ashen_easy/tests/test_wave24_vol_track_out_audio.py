"""Wave24 breadth: volumes/tracking/output/audio/encoder, 15 new rows.

Baseline breadth 740/1038, advanced 103/120 (parent checkpoint).
Each test mirrors one proof panel in proof_wave24_vol_track_out_audio.py.
Light: 8^3 grids, 64x64 frames, 2-4 s sine tones. RAM work deferred.
Run: python3 -m unittest tests.test_wave24_vol_track_out_audio
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import audio_render as A
import encoder_pipe as E
import output as O
import tracking as T
import volumes as V

FFMPEG = shutil.which("ffmpeg")


def puff_vol(pos=(0, 0, 2), density=1.2):
    v = V.Volume(size=(4, 4, 4), resolution=(8, 8, 8))
    v.puff(pos, radius=0.8, density=density, temperature=800)
    return v


def track(name, frames, y=0.0, score=0.9):
    return T.MarkerTrack(name, [T.TrackPoint(i, (float(i), y), score,
                                             "tracked") for i in frames])


class Volumes(unittest.TestCase):
    def test_01_content_bounds_and_crop(self):
        v = puff_vol()
        b = v.content_bounds(0.05)
        self.assertEqual(b["cells"], 8)
        self.assertIsNone(V.Volume(resolution=(4, 4, 4)).content_bounds())
        c = v.crop_to_content(0.05, margin_cells=1)
        self.assertEqual(c.resolution, (4, 4, 4))
        self.assertAlmostEqual(c.stats().total_density,
                               v.stats().total_density, places=6)
        self.assertEqual(v.resolution, (8, 8, 8))  # self intact
        with self.assertRaises(ValueError):
            V.Volume(resolution=(4, 4, 4)).crop_to_content()

    def test_02_merge_modes(self):
        a, b = puff_vol(), puff_vol(density=0.6)
        self.assertAlmostEqual(a.merge(b, "max").stats().total_density,
                               a.stats().total_density, places=5)
        self.assertGreater(a.merge(b, "add").stats().total_density,
                           a.stats().total_density)
        self.assertLess(a.merge(b, "subtract").stats().total_density,
                        a.stats().total_density)
        avg = a.merge(b, "average", weight=0.5).stats().total_density
        self.assertAlmostEqual(avg, (a.stats().total_density +
                                     b.stats().total_density) / 2, places=5)
        with self.assertRaises(ValueError):
            a.merge(V.Volume(resolution=(4, 4, 4)), "max")
        with self.assertRaises(ValueError):
            a.merge(b, "xor")

    def test_03_projection_and_slice_axis(self):
        v = puff_vol()
        mip = v.projection("y", "max")
        self.assertEqual((len(mip), len(mip[0])), (8, 8))
        self.assertAlmostEqual(max(max(r) for r in mip),
                               v.stats().max_density, places=6)
        total = sum(sum(r) for r in v.projection("z", "sum"))
        self.assertAlmostEqual(total, sum(v.density), places=5)
        self.assertEqual(len(v.slice_axis("x", 4)), 8)
        with self.assertRaises(IndexError):
            v.slice_axis("x", 99)
        with self.assertRaises(ValueError):
            v.projection("w")


class Tracking(unittest.TestCase):
    def test_04_join_tracks(self):
        a, b = track("m", range(5)), track("m", range(3, 9), y=1.0, score=0.5)
        j = T.join_tracks(a, b)
        self.assertEqual([p.frame for p in j.points], list(range(9)))
        self.assertEqual(j.points[3].position, (3.0, 0.0))  # higher score wins
        self.assertEqual(j.points[8].position, (8.0, 1.0))

    def test_05_cleanup_tracks(self):
        good = track("good", range(20))
        short = track("short", range(3))
        jumpy = T.MarkerTrack("jumpy", [
            T.TrackPoint(i, (float(i * (50 if i == 10 else 1)), 0.0),
                         0.9, "tracked") for i in range(20)])
        out = T.cleanup_tracks([good, short, jumpy], min_tracked=8,
                               max_step_px=20)
        self.assertEqual([t.name for t in out["kept"]], ["good"])
        reasons = {d["name"]: d["reasons"] for d in out["dropped"]}
        self.assertIn("tracked 3 < 8", reasons["short"][0])
        self.assertTrue(any("max_step_px" in r for r in reasons["jumpy"]))
        # same-named tracks must not collide in stats lookup
        dup = T.cleanup_tracks([track("m", range(3)), track("m", range(20))],
                               min_tracked=8)
        self.assertEqual(len(dup["kept"]), 1)
        self.assertEqual(len(dup["dropped"]), 1)

    def test_06_track_stats(self):
        t = T.MarkerTrack("g", [T.TrackPoint(0, (0.0, 0.0), 0.8, "seed"),
                                T.TrackPoint(1, None, 0.0, "lost"),
                                T.TrackPoint(2, None, 0.0, "lost"),
                                T.TrackPoint(3, (3.0, 4.0), 1.0, "tracked")])
        s = T.track_stats([t])
        row = s["tracks"][0]
        self.assertEqual((row["tracked"], row["longest_gap"]), (2, 2))
        self.assertEqual(row["coverage"], 0.5)
        self.assertEqual(s["total_tracked"], 2)
        self.assertEqual(T.track_stats([])["count"], 0)


class Output(unittest.TestCase):
    def test_07_frame_path_and_sequence(self):
        self.assertEqual(O.frame_path("render_####.png", 42), "render_0042.png")
        self.assertEqual(O.frame_path("f_%04d.exr", 7), "f_0007.exr")
        self.assertEqual(O.frame_sequence("r_##.png", 1, 5, 2),
                         ["r_01.png", "r_03.png", "r_05.png"])
        self.assertEqual(O.frame_sequence("r_##.png", 3, 1, -1)[0], "r_03.png")
        with self.assertRaises(ValueError):
            O.frame_path("render.png", 1)
        with self.assertRaises(ValueError):
            O.frame_sequence("r_##.png", 5, 1)

    def test_08_stamp_text_and_filter(self):
        self.assertEqual(O.stamp_text(frame=42, fps=24, scene="hero"),
                         "hero  frame 42  00:00:01:18")
        f = O.stamp_filter("hero: frame 42", position="top_right")
        self.assertIn(r"hero\: frame 42", f)
        self.assertIn("x=w-tw-24", f)
        with self.assertRaises(ValueError):
            O.stamp_filter("x", position="middle")

    def test_09_aspect_fit(self):
        fit = O.aspect_fit(1920, 1080, "shorts", "fit")
        self.assertEqual(fit["scaled"], (1080, 608))
        self.assertEqual(fit["bars"], (0, 656, 0, 656))
        fill = O.aspect_fit(1920, 1080, "shorts", "fill")
        self.assertEqual(fill["crop"][2:], (1080, 1920))
        self.assertIn("crop=1080:1920", fill["filter"])
        self.assertEqual(O.aspect_fit(100, 100, "film", "stretch")["scaled"],
                         (1920, 1080))
        with self.assertRaises(ValueError):
            O.aspect_fit(0, 100)


@unittest.skipUnless(FFMPEG, "ffmpeg required")
class AudioExecuted(unittest.TestCase):
    def _sine(self, td, name="tone.wav", secs=4):
        p = Path(td) / name
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"sine=frequency=440:duration={secs}:sample_rate=44100",
                        str(p)], check=True)
        return p

    def test_10_fade_filters_measured(self):
        self.assertEqual(A.fade_filters(4, fade_in_s=1, fade_out_s=1),
                         ["afade=t=in:st=0.000:d=1.000:curve=qsin",
                          "afade=t=out:st=3.000:d=1.000:curve=qsin"])
        with self.assertRaises(ValueError):
            A.fade_filters(2, fade_in_s=3)
        with tempfile.TemporaryDirectory() as td:
            src = self._sine(td)
            out = Path(td) / "faded.wav"
            subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(src),
                            "-af", ",".join(A.fade_filters(
                                4, fade_in_s=1, fade_out_s=1)), str(out)],
                           check=True)
            head = A.measure_level(out, 0, 0.25)["mean_db"]
            mid = A.measure_level(out, 1.75, 0.5)["mean_db"]
            tail = A.measure_level(out, 3.75, 0.25)["mean_db"]
            self.assertLess(head, mid - 6)
            self.assertLess(tail, mid - 6)

    def test_11_pan_constant_power_measured(self):
        self.assertEqual(A.pan_gains(-1), (1.0, 0.0))
        self.assertEqual(A.pan_gains(0), (0.707107, 0.707107))
        with self.assertRaises(ValueError):
            A.pan_gains(2)
        with tempfile.TemporaryDirectory() as td:
            src = self._sine(td, secs=2)
            out = Path(td) / "panned.wav"
            subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(src),
                            "-af", A.pan_filter(1.0), str(out)], check=True)
            left = A.measure_level(out, 0, 1, extra_filter="pan=mono|c0=c0")
            right = A.measure_level(out, 0, 1, extra_filter="pan=mono|c0=c1")
            self.assertLess(left["mean_db"], right["mean_db"] - 30)

    def test_12_trim_and_reverse_measured(self):
        self.assertIn("areverse", A.trim_filter(0.5, 2.0, reverse=True))
        with self.assertRaises(ValueError):
            A.trim_filter(2.0, 1.0)
        with tempfile.TemporaryDirectory() as td:
            src = self._sine(td)
            out = Path(td) / "cut.wav"
            subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(src),
                            "-af", A.trim_filter(0.5, 2.0), str(out)],
                           check=True)
            self.assertAlmostEqual(A.probe_duration(out), 1.5, delta=0.05)


class Encoder(unittest.TestCase):
    def test_13_size_planning_roundtrip(self):
        est = E.estimate_file_size(60, video_kbps=8000, audio_kbps=128)
        self.assertEqual(est["mb"], 61.57)
        plan = E.bitrate_for_target_size(60, 25)
        back = E.estimate_file_size(60, video_kbps=plan["video_kbps"],
                                    audio_kbps=128)
        self.assertAlmostEqual(back["mb"], 25.0, delta=0.05)
        self.assertIn("-maxrate", plan["ffmpeg_args"])
        with self.assertRaises(ValueError):
            E.bitrate_for_target_size(600, 1)  # audio alone busts it

    @unittest.skipUnless(FFMPEG, "ffmpeg required")
    def _tiny_mp4(self, td):
        p = Path(td) / "tiny.mp4"
        frames = [bytes([i * 16 % 256, 128, 255 - i * 16 % 256]) * (64 * 64)
                  for i in range(16)]
        E.encode_frames(frames, p, 64, 64, fps=8)
        return p

    def test_14_gif_palette_commands_executed(self):
        with tempfile.TemporaryDirectory() as td:
            src = self._tiny_mp4(td)
            gif = Path(td) / "out.gif"
            cmds = E.gif_commands(src, gif, fps=8, width=64)
            self.assertEqual(len(cmds), 2)
            self.assertIn("palettegen", " ".join(cmds[0]))
            for cmd in cmds:
                subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(gif.read_bytes()[:6], b"GIF89a")
            self.assertGreater(gif.stat().st_size, 200)
        with self.assertRaises(ValueError):
            E.gif_commands("in.mp4", "out.png")

    def test_15_thumbnail_command_executed(self):
        with tempfile.TemporaryDirectory() as td:
            src = self._tiny_mp4(td)
            thumb = Path(td) / "thumb.png"
            subprocess.run(E.thumbnail_command(src, thumb, at_s=1.0, width=32),
                           check=True, capture_output=True)
            self.assertEqual(thumb.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            from PIL import Image
            with Image.open(thumb) as im:
                self.assertEqual(im.size, (32, 32))
        with self.assertRaises(ValueError):
            E.thumbnail_command("in.mp4", "out.gif")


if __name__ == "__main__":
    unittest.main()
