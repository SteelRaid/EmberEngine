"""Wave26 AREA 18: remaining Output/VSE rows + EXR sequence + 4K60 pipe.

Rows: batch add persists dedupe / collision refused / failed retry
asked / run_all fake runner / corrupt manifest safe / mux validation /
transition aliases / exr sequence (real encode+decode, ffmpeg cross-
checked).  Plus encoder_pipe yuv420p input + Rust rgb24->yuv420p.
"""
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    from contrib.ashen_easy import output as o
    from contrib.ashen_easy import timeline as tl
    from contrib.ashen_easy import encoder_pipe as ep
    from contrib.ashen_easy import wave26_4k60 as w26
except ImportError:
    try:  # canonical runner: PYTHONPATH=contrib, package ashen_easy
        from ashen_easy import output as o
        from ashen_easy import timeline as tl
        from ashen_easy import encoder_pipe as ep
        from ashen_easy import wave26_4k60 as w26
    except ImportError:  # running inside contrib/ashen_easy
        import output as o  # type: ignore
        import timeline as tl  # type: ignore
        import encoder_pipe as ep  # type: ignore
        import wave26_4k60 as w26  # type: ignore


class TestBatchQueueRows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.manifest = self.dir / "manifest.json"

    def tearDown(self):
        self.tmp.cleanup()

    def _add(self, q, name="a"):
        return q.add(frames=f"{name}/%06d.png",
                     out=str(self.dir / f"{name}.mp4"), preset="shorts")

    def test_batch_add_persists_dedupe(self):
        q = o.BatchQueue(self.manifest)
        job, again = self._add(q), self._add(q)
        self.assertEqual(job.id, again.id)
        self.assertEqual(q.summary()["total"], 1)
        reloaded = o.BatchQueue(self.manifest)
        self.assertEqual(reloaded.get(job.id).status, "pending")
        self.assertEqual(json.loads(self.manifest.read_text())["version"], 1)

    def test_collision_refused(self):
        q = o.BatchQueue(self.manifest)
        self._add(q, "a")
        with self.assertRaises(ValueError):
            q.add(frames="other/%06d.png", out=str(self.dir / "a.mp4"))
        self.assertEqual(q.summary()["total"], 1)   # nothing half-added

    def test_failed_retry_asked(self):
        q = o.BatchQueue(self.manifest)
        job = self._add(q)
        q.mark_failed(job.id, "boom")
        self.assertEqual(q.resume(), [])
        self.assertEqual([j.id for j in q.resume(retry_failed=True)],
                         [job.id])

    def test_run_all_fake_runner(self):
        q = o.BatchQueue(self.manifest)
        ok, bad = self._add(q, "ok"), self._add(q, "bad")

        def runner(job):
            if job.id == bad.id:
                return {"ok": False, "error": "encoder exploded"}
            Path(job.out).write_bytes(b"video")
            return {"ok": True}

        result = q.run_all(runner=runner)
        self.assertEqual(result["rendered"], [ok.id])
        self.assertEqual(result["failed_now"], [bad.id])
        self.assertEqual(q.get(ok.id).output_bytes, 5)
        self.assertEqual(q.run_all(runner=runner)["rendered"], [])

    def test_corrupt_manifest_safe(self):
        self.manifest.write_text("{not json")
        with self.assertRaises(ValueError):
            o.BatchQueue(self.manifest)
        self.assertEqual(self.manifest.read_text(), "{not json")


class TestMuxValidationRow(unittest.TestCase):
    def test_mux_validation(self):
        bad = [
            dict(frames="frames/%06d.png", out="x.gif"),
            dict(frames="notes.txt", out="x.mp4"),
            dict(frames="f/%06d.png", out="x.mp4", duration_s=-1),
            dict(frames="f/%06d.png", out="x.mp4", crf=52),
            dict(frames="f/%06d.png", out="x.mp4", crf=-1),
            dict(frames="f/%06d.png", out="x.mp4", start_number=-1),
            dict(frames="f/%06d.png", out="x.webm", video_codec="libx264"),
            dict(frames="f/%06d.png", out="x.mp4", audio_codec="libopus"),
            dict(frames="", out="x.mp4"),
        ]
        for kw in bad:
            with self.assertRaises(ValueError, msg=str(kw)):
                o.mux_command(**kw)
        cmd = o.mux_command(frames="f/%04d.exr", out="x.mp4", crf=18)
        self.assertIn("f/%04d.exr", cmd)    # EXR pattern is legal input


class TestTransitionAliasesRow(unittest.TestCase):
    def test_transition_aliases(self):
        for alias, kind in tl.TRANSITION_ALIASES.items():
            self.assertEqual(tl.resolve_transition_kind(alias), kind)
            self.assertEqual(
                tl.Transition("a", "b", kind=alias).kind, kind)
        self.assertEqual(tl.resolve_transition_kind("Gamma Cross"),
                         "gamma_cross")
        self.assertEqual(tl.resolve_transition_kind("cross-fade"),
                         "crossfade")
        with self.assertRaises(tl.TimelineError):
            tl.resolve_transition_kind("star_wipe_9000")
        # Aliases work end-to-end in a timeline edit.
        edit = (tl.Timeline(fps=30)
                .video("a.mp4", seconds=2, channel=2)
                .transition("dissolve", seconds=0.5)
                .video("b.mp4", seconds=2, channel=2))
        self.assertEqual(edit.transitions[0].kind, "crossfade")
        self.assertEqual(edit.validate(), [])
        self.assertIn("transition_aliases", tl.describe())


class TestExrSequenceRow(unittest.TestCase):
    W, H = 64, 48

    def _chans(self, scale=1.0):
        return {c: [scale * (math.sin(x / 7 + i) + 1.5) * (1 + y / self.H)
                    for y in range(self.H) for x in range(self.W)]
                for i, c in enumerate("RGBA")}

    def test_exr_roundtrip_hdr_all_compressions(self):
        chans = self._chans()
        chans["R"][0] = 12.5                 # HDR > 1 must survive
        with tempfile.TemporaryDirectory() as t:
            for comp in ("zip", "zips", "none"):
                for pt, tol in (("half", 0.01), ("float", 1e-6)):
                    f = f"{t}/f_{comp}_{pt}.exr"
                    rec = o.write_exr(f, chans, self.W, self.H,
                                      pixel_type=pt, compression=comp)
                    self.assertGreater(rec["bytes"], 100)
                    back = o.read_exr(f)
                    self.assertEqual((back["width"], back["height"]),
                                     (self.W, self.H))
                    self.assertEqual(back["compression"], comp)
                    err = max(abs(a - b) for c in "RGBA"
                              for a, b in zip(chans[c],
                                              back["channels"][c]))
                    self.assertLess(err, tol, f"{comp}/{pt} err {err}")
                    self.assertAlmostEqual(back["channels"]["R"][0], 12.5,
                                           delta=tol)

    def test_exr_sequence_encode_decode_and_video(self):
        with tempfile.TemporaryDirectory() as t:
            frames = [self._chans(0.5 + i / 10) for i in range(6)]
            receipts = o.write_exr_sequence(
                frames, f"{t}/seq_####.exr", self.W, self.H)
            self.assertEqual(len(receipts), 6)
            back = o.read_exr_sequence(f"{t}/seq_####.exr", 1, 6)
            self.assertEqual(len(back), 6)
            means = [sum(b["channels"]["G"]) / len(b["channels"]["G"])
                     for b in back]
            self.assertTrue(all(b > a for a, b in zip(means, means[1:])))
            if shutil.which("ffmpeg"):
                res = o.exr_sequence_to_video(
                    f"{t}/seq_####.exr", f"{t}/v.mp4",
                    preset={"width": 320, "height": 240, "fps": 30})
                self.assertTrue(res["ok"], res.get("error"))
                probe = ep.probe_video(f"{t}/v.mp4", count_frames=True)
                self.assertEqual(int(probe["nb_frames"]), 6)
                self.assertEqual((probe["width"], probe["height"]),
                                 (320, 240))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
    def test_ffmpeg_written_exr_reads_back(self):
        # External truth the other way: ffmpeg encodes, we decode.
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=1",
                 "-frames:v", "1", f"{t}/ff.exr"], check=True)
            back = o.read_exr(f"{t}/ff.exr")
            self.assertEqual((back["width"], back["height"]), (64, 48))
            self.assertTrue({"R", "G", "B"} <= set(back["channels"]))

    def test_exr_refusals(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):
                o.write_exr(f"{t}/x.exr", {"R": [0.0]}, 4, 4)
            with self.assertRaises(ValueError):
                o.write_exr(f"{t}/x.exr", {"R": [0.0] * 16}, 4, 4,
                            compression="piz")
            Path(f"{t}/bad.exr").write_bytes(b"not exr at all")
            with self.assertRaises(ValueError):
                o.read_exr(f"{t}/bad.exr")


class TestYuv420pPipe(unittest.TestCase):
    def test_input_frame_bytes_and_command(self):
        self.assertEqual(ep.input_frame_bytes(3840, 2160, "rgb24"),
                         24883200)
        self.assertEqual(ep.input_frame_bytes(3840, 2160, "yuv420p"),
                         12441600)
        cmd = ep.pipe_command("x.mp4", 3840, 2160, fps=60,
                              preset="ultrafast", tune="zerolatency",
                              input_pix_fmt="yuv420p",
                              x264_params="sliced-threads=1:bframes=0",
                              faststart=False)
        self.assertIn("yuv420p", cmd)
        self.assertNotIn("+faststart", cmd)
        with self.assertRaises(ValueError):
            ep.pipe_command("x.mp4", 320, 240, x264_params="evil=1")
        with self.assertRaises(ValueError):
            ep.pipe_command("x.mp4", 321, 240, input_pix_fmt="yuv420p")

    def test_rgb24_to_yuv420p_known_colours(self):
        import numpy as np
        known = {"red": ((255, 0, 0), (63, 102, 240)),
                 "green": ((0, 255, 0), (173, 42, 26)),
                 "blue": ((0, 0, 255), (32, 240, 118)),
                 "white": ((255, 255, 255), (235, 128, 128)),
                 "black": ((0, 0, 0), (16, 128, 128))}
        for name, (rgb, yuv) in known.items():
            frame = np.tile(np.array(rgb, dtype=np.uint8), (4, 4, 1))
            out = w26.rgb24_to_yuv420p(frame)
            self.assertEqual((out[0], out[16], out[20]), yuv, name)

    def test_rust_matches_python_reference(self):
        import numpy as np
        rng = np.random.default_rng(26)
        frame = rng.integers(0, 256, (216, 384, 3), dtype=np.uint8)
        ref = np.frombuffer(w26._python_convert(frame, 384, 216),
                            dtype=np.uint8).astype(int)
        for threads in (1, 2, 4):
            got = np.frombuffer(
                w26.rgb24_to_yuv420p(frame, threads=threads),
                dtype=np.uint8).astype(int)
            self.assertLessEqual(int(abs(got - ref).max()), 1)

    def test_verdict_honest(self):
        self.assertFalse(w26.verdict(630.3)["realtime_60fps"])
        self.assertTrue(w26.verdict(16.0)["realtime_60fps"])


if __name__ == "__main__":
    unittest.main()
