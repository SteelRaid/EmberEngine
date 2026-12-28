"""Tests for contrib/ashen_easy/encoder_pipe.py.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \
        contrib.ashen_easy.tests.test_encoder_pipe -v
(or discover -s contrib/ashen_easy/tests). Real-ffmpeg tests skip
cleanly when ffmpeg/numpy are absent; command/validation tests don't.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
import encoder_pipe as ep  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


def make_frames(n=6, w=64, h=48):
    """Deterministic moving-rectangle frames, HxWx3 uint8."""
    frames = []
    for i in range(n):
        f = np.zeros((h, w, 3), dtype=np.uint8)
        f[:, :, 0] = np.linspace(0, 200, w, dtype=np.uint8)[None, :]
        f[:, :, 1] = np.linspace(0, 160, h, dtype=np.uint8)[:, None]
        f[8:24, 4 + i * 6:20 + i * 6] = (255, 240, 200)
        frames.append(f)
    return frames


def decode_rgb(path, w, h):
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True)
    raw = proc.stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw[:n * w * h * 3], dtype=np.uint8).reshape(n, h, w, 3)


class TestCommand(unittest.TestCase):
    def test_default_matches_mux_settings(self):
        cmd = ep.pipe_command("out.mp4", 1080, 1920, fps=60)
        for token in ("rawvideo", "rgb24", "1080x1920", "libx264",
                      "medium", "18", "yuv420p", "+faststart", "-"):
            self.assertIn(token, cmd)

    def test_lossless_is_rgb_crf0(self):
        cmd = ep.pipe_command("out.mkv", 64, 48, lossless=True)
        self.assertIn("libx264rgb", cmd)
        self.assertEqual(cmd[cmd.index("-crf") + 1], "0")
        self.assertEqual(cmd[cmd.index("-pix_fmt", 5) + 1], "rgb24")

    def test_validation(self):
        for kw in (dict(width=63, height=48),          # odd + yuv420p
                   dict(width=64, height=48, fps=0),
                   dict(width=64, height=48, crf=99),
                   dict(width=64, height=48, codec="nope"),
                   dict(width=64, height=48, preset="nope"),
                   dict(width=64, height=48, threads=0)):
            with self.assertRaises(ValueError, msg=str(kw)):
                ep.pipe_command("out.mp4", **kw)
        with self.assertRaises(ValueError):
            ep.pipe_command("out.png", 64, 48)
        # odd size is fine in rgb24
        ep.pipe_command("out.mkv", 63, 47, pix_fmt="rgb24",
                        codec="libx264rgb", crf=0)

    def test_describe(self):
        d = ep.describe()
        self.assertIn("render_sequence_pipe", d["functions"])


@unittest.skipUnless(HAVE_FFMPEG and np is not None, "needs ffmpeg+numpy")
class TestRealEncode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_lossless_pixel_exact(self):
        frames = make_frames()
        out = self.dir / "lossless.mkv"
        result = ep.encode_frames(frames, out, 64, 48, fps=24, lossless=True)
        self.assertEqual(result["frames"], len(frames))
        self.assertGreater(result["bytes"], 0)
        decoded = decode_rgb(out, 64, 48)
        self.assertEqual(decoded.shape[0], len(frames))
        self.assertTrue(np.array_equal(decoded, np.stack(frames)),
                        "lossless pipe must be pixel-exact")

    def test_lossy_quality_high_psnr(self):
        frames = make_frames(n=12, w=128, h=96)
        out = self.dir / "lossy.mp4"
        ep.encode_frames(frames, out, 128, 96, fps=30)  # crf18 medium yuv420p
        decoded = decode_rgb(out, 128, 96)
        self.assertEqual(decoded.shape[0], len(frames))
        mse = np.mean((decoded.astype(np.float64)
                       - np.stack(frames).astype(np.float64)) ** 2)
        psnr = 10 * np.log10(255.0 ** 2 / mse) if mse else float("inf")
        self.assertGreater(psnr, 35.0, f"crf18 PSNR {psnr:.1f} dB too low")

    def test_bytes_frames_and_noncontiguous(self):
        frames = make_frames(n=3)
        out = self.dir / "bytes.mkv"
        with ep.FfmpegPipe(out, 64, 48, fps=24, lossless=True) as pipe:
            pipe.write_frame(frames[0].tobytes())
            pipe.write_frame(np.asfortranarray(frames[1]))  # copy path
            pipe.write_frame(frames[2][::-1][::-1])          # view path
        decoded = decode_rgb(out, 64, 48)
        self.assertTrue(np.array_equal(decoded, np.stack(frames)))

    def test_wrong_frame_rejected_stream_intact(self):
        frames = make_frames(n=2)
        out = self.dir / "ok.mkv"
        with ep.FfmpegPipe(out, 64, 48, fps=24, lossless=True) as pipe:
            pipe.write_frame(frames[0])
            with self.assertRaises(ep.EncoderPipeError) as cm:
                pipe.write_frame(np.zeros((48, 32, 3), dtype=np.uint8))
            self.assertEqual(cm.exception.code, "frame_shape")
            with self.assertRaises(ep.EncoderPipeError):
                pipe.write_frame(b"\x00" * 10)
            with self.assertRaises(ep.EncoderPipeError):
                pipe.write_frame(np.zeros((48, 64, 3), dtype=np.float32))
            pipe.write_frame(frames[1])  # still usable after rejections
        decoded = decode_rgb(out, 64, 48)
        self.assertTrue(np.array_equal(decoded, np.stack(frames)))

    def test_no_frames_and_double_close(self):
        pipe = ep.FfmpegPipe(self.dir / "empty.mp4", 64, 48)
        pipe.open()
        with self.assertRaises(ep.EncoderPipeError) as cm:
            pipe.close()
        self.assertEqual(cm.exception.code, "no_frames")

        out = self.dir / "once.mkv"
        with ep.FfmpegPipe(out, 64, 48, lossless=True) as p:
            p.write_frame(make_frames(n=1)[0])
        self.assertIs(p.close(), p.result)  # idempotent

    def test_missing_ffmpeg_structured_error(self):
        pipe = ep.FfmpegPipe(self.dir / "x.mp4", 64, 48,
                             ffmpeg="ashen-no-such-ffmpeg")
        with self.assertRaises(ep.EncoderPipeError) as cm:
            pipe.open()
        self.assertEqual(cm.exception.code, "ffmpeg_missing")
        self.assertTrue(cm.exception.fix)

    def test_render_sequence_pipe_core_contract(self):
        frames = make_frames(n=5)
        calls = []

        class FakeRenderer:
            def render(self, scene, camera):
                calls.append((scene, camera))
                return frames[len(calls) - 1]

        out = self.dir / "seq.mkv"
        result = ep.render_sequence_pipe(
            FakeRenderer(), lambda t: (f"scene@{t:.3f}", "cam"),
            out, count=5, fps=24, lossless=True)
        self.assertEqual((result["frames"], result["width"], result["height"]),
                         (5, 64, 48))
        self.assertEqual(calls[0][0], "scene@0.000")
        decoded = decode_rgb(out, 64, 48)
        self.assertTrue(np.array_equal(decoded, np.stack(frames)))
        with self.assertRaises(ValueError):
            ep.render_sequence_pipe(FakeRenderer(), lambda t: (None, None),
                                    out, count=0)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_FFMPEG and np is not None, "needs ffmpeg+numpy")
class TestResumableBatch(unittest.TestCase):
    """Chunked resumable pipe: crash, corruption, batch rerun, 9:16@60."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gop_command(self):
        cmd = ep.pipe_command("out.mp4", 1080, 1920, fps=60, gop=60)
        self.assertEqual(cmd[cmd.index("-g") + 1], "60")
        self.assertEqual(cmd[cmd.index("-sc_threshold") + 1], "0")
        with self.assertRaises(ValueError):
            ep.pipe_command("out.mp4", 64, 48, gop=0)

    def test_crash_resume_lossless_exact_and_skips_done_chunks(self):
        frames = make_frames(n=10)
        calls = []

        def frame_at(i):
            calls.append(i)
            if i == 7 and calls.count(7) == 1:
                raise RuntimeError("simulated crash")
            return frames[i]

        out = self.dir / "v.mkv"
        kw = dict(count=10, width=64, height=48, fps=24, chunk_frames=3,
                  lossless=True)
        with self.assertRaises(RuntimeError):
            ep.encode_resumable(frame_at, out, **kw)
        status = ep.resume_status(out)
        self.assertEqual((status["status"], status["chunks_done"],
                          status["chunks_total"]), ("interrupted", 2, 4))
        self.assertFalse(out.exists())  # no half file presented as done

        result = ep.encode_resumable(frame_at, out, **kw)
        self.assertEqual((result["chunks_resumed"],
                          result["chunks_rendered"],
                          result["frames_skipped"],
                          result["frames_rendered"]), (2, 2, 6, 4))
        # Done chunks 0-5 never regenerated; only crashed chunk re-ran.
        self.assertEqual(calls, [0, 1, 2, 3, 4, 5, 6, 7, 6, 7, 8, 9])
        decoded = decode_rgb(out, 64, 48)
        self.assertTrue(np.array_equal(decoded, np.stack(frames)),
                        "resumed lossless concat must be pixel-exact")
        probe = ep.probe_video(out, count_frames=True)
        self.assertEqual((probe["width"], probe["height"],
                          probe["nb_frames"], probe["fps"]),
                         (64, 48, 10, 24.0))

        again = ep.encode_resumable(frame_at, out, **kw)
        self.assertTrue(again["already_complete"])
        self.assertEqual(again["frames_rendered"], 0)
        self.assertEqual(len(calls), 12)  # batch rerun renders nothing

    def test_corrupt_chunk_rerendered_only(self):
        frames = make_frames(n=9)
        out = self.dir / "c.mkv"
        kw = dict(count=9, width=64, height=48, fps=24, chunk_frames=3,
                  lossless=True, keep_segments=True)
        ep.encode_resumable(lambda i: frames[i], out, **kw)
        seg = self.dir / "c.ashen_chunks" / "chunk_000001.mkv"
        seg.write_bytes(seg.read_bytes()[:-20] + b"X" * 20)  # corrupt
        out.unlink()  # force reassembly path
        calls = []
        result = ep.encode_resumable(
            lambda i: (calls.append(i), frames[i])[1], out, **kw)
        self.assertEqual((result["chunks_rendered"],
                          result["chunks_resumed"]), (1, 2))
        self.assertEqual(calls, [3, 4, 5])
        self.assertTrue(np.array_equal(decode_rgb(out, 64, 48),
                                       np.stack(frames)))

    def test_spec_mismatch_refused_and_resume_false_restarts(self):
        frames = make_frames(n=4)
        out = self.dir / "s.mkv"
        ep.encode_resumable(lambda i: frames[i], out, count=4, width=64,
                            height=48, chunk_frames=2, lossless=True)
        with self.assertRaises(ep.EncoderPipeError) as cm:
            ep.encode_resumable(lambda i: frames[i], out, count=4, width=64,
                                height=48, chunk_frames=4, lossless=True)
        self.assertEqual(cm.exception.code, "resume_spec_mismatch")
        self.assertTrue(cm.exception.fix)
        result = ep.encode_resumable(lambda i: frames[i], out, count=4,
                                     width=64, height=48, chunk_frames=4,
                                     lossless=True, resume=False)
        self.assertEqual(result["frames_rendered"], 4)

    def test_batch_resume_one_bad_job(self):
        frames = make_frames(n=6)
        state = {"crash": True}
        calls = {"a": 0, "b": 0}

        def make_at(key, crash_at=None):
            def frame_at(i):
                calls[key] += 1
                if crash_at is not None and i == crash_at and state["crash"]:
                    state["crash"] = False
                    raise RuntimeError("boom")
                return frames[i]
            return frame_at

        jobs = [dict(frame_at=make_at("a"), out=self.dir / "a.mkv", count=6,
                     width=64, height=48, fps=24, chunk_frames=3,
                     lossless=True),
                dict(frame_at=make_at("b", crash_at=4),
                     out=self.dir / "b.mkv", count=6, width=64, height=48,
                     fps=24, chunk_frames=3, lossless=True)]
        first = ep.encode_batch_resumable(jobs)
        self.assertEqual((first["done"], len(first["failed"])), (1, 1))
        second = ep.encode_batch_resumable(jobs)  # rerun whole batch
        self.assertTrue(second["ok"])
        # a: already complete (0 rendered); b: only crashed chunk (3).
        self.assertEqual(second["frames_rendered"], 3)
        self.assertEqual(second["frames_skipped"], 9)
        for name in ("a.mkv", "b.mkv"):
            self.assertTrue(np.array_equal(
                decode_rgb(self.dir / name, 64, 48), np.stack(frames)))

    def test_shorts_preset_9x16_60fps(self):
        # Half-size preset dict (540x960@60); full 1080x1920 in proof.
        frames = make_frames(n=12, w=540, h=960)
        out = self.dir / "short.mp4"
        result = ep.encode_preset_resumable(
            lambda i: frames[i], out, 12,
            preset={"name": "shorts_half", "width": 540, "height": 960,
                    "fps": 60},
            chunk_frames=6)
        self.assertEqual(result["preset"]["aspect"], "9:16")
        probe = ep.probe_video(out, count_frames=True)
        self.assertEqual((probe["width"], probe["height"], probe["fps"],
                          probe["nb_frames"], probe["codec"]),
                         (540, 960, 60.0, 12, "h264"))
        self.assertAlmostEqual(probe["duration_s"], 0.2, places=2)


class TestRealtimeWave35(unittest.TestCase):
    def test_realtime_kwargs_command(self):
        kw = ep.realtime_encode_kwargs(threads=2, slices=2)
        cmd = ep.pipe_command("out.mp4", 3840, 2160, fps=60, **kw)
        params = cmd[cmd.index("-x264-params") + 1]
        # deblock=0 would RE-enable deblocking (alpha=0); must be off.
        self.assertIn("no-deblock=1", params)
        self.assertNotIn(":deblock=", params)
        self.assertIn("chroma-me=0", params)
        self.assertIn("slices=2", params)
        self.assertIn("ultrafast", cmd)
        self.assertNotIn("+faststart", cmd)
        with self.assertRaises(ValueError):
            ep.realtime_encode_kwargs(threads=0)
        with self.assertRaises(ValueError):
            ep.realtime_encode_kwargs(slices=0)

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg absent")
    def test_encode_frames_parallel_yuv420p(self):
        w, h, count = 128, 96, 24
        frame_bytes = w * h * 3 // 2

        def frame_at(i):  # pure function of i: thread-safe
            y = bytes([(i * 7) % 256]) * (w * h)
            uv = bytes([128]) * (w * h // 2)
            return y + uv

        self.assertEqual(len(frame_at(0)), frame_bytes)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "par.mp4"
            result = ep.encode_frames_parallel(
                frame_at, out, w, h, count=count, fps=60, workers=2,
                chunk_frames=12, **ep.realtime_encode_kwargs(threads=1))
            self.assertTrue(result["ok"])
            self.assertEqual(result["frames"], count)
            self.assertEqual(result["chunks"], 2)
            probe = ep.probe_video(out, count_frames=True)
            self.assertEqual((probe["width"], probe["height"]), (w, h))
            self.assertEqual(probe["nb_frames"], count)
            with self.assertRaises(ValueError):
                ep.encode_frames_parallel(frame_at, out, w, h, count=0)


class TestRealtimeWave36(unittest.TestCase):
    def test_qp_sliced_kwargs_command(self):
        kw = ep.realtime_encode_kwargs(threads=4, qp=24,
                                       sliced_threads=True, slices=4)
        cmd = ep.pipe_command("out.mp4", 3840, 2160, fps=60, **kw)
        # Constant-QP replaces -crf in argv (one rate-control story).
        self.assertEqual(cmd[cmd.index("-qp") + 1], "24")
        self.assertNotIn("-crf", cmd)
        params = cmd[cmd.index("-x264-params") + 1]
        self.assertIn("sliced-threads=1", params)
        self.assertIn("slices=4", params)
        with self.assertRaises(ValueError):
            ep.realtime_encode_kwargs(qp=52)
        with self.assertRaises(ValueError):
            ep.pipe_command("out.mp4", 64, 64, codec="libx265", qp=24)

    def test_hw_kwargs_commands(self):
        va = ep.pipe_command("out.mp4", 3840, 2160, fps=60,
                             **ep.hw_encode_kwargs("h264_vaapi"))
        self.assertIn("/dev/dri/renderD128", va)
        self.assertIn("format=nv12,hwupload", va)
        self.assertEqual(va[va.index("-c:v") + 1], "h264_vaapi")
        nv = ep.pipe_command("out.mp4", 3840, 2160, fps=60,
                             **ep.hw_encode_kwargs("h264_nvenc", quality=24))
        self.assertEqual(nv[nv.index("-cq") + 1], "24")
        qs = ep.pipe_command("out.mp4", 3840, 2160, fps=60,
                             **ep.hw_encode_kwargs("hevc_qsv"))
        self.assertIn("-global_quality", qs)
        with self.assertRaises(ValueError):
            ep.hw_encode_kwargs("h264_videotoolbox")
        with self.assertRaises(ValueError):
            ep.hw_encode_kwargs("h264_qsv", quality=99)

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg absent")
    def test_probe_hw_encoders_structure(self):
        # Availability is a hardware fact (all False on the GPU-less
        # cell, wave36); the contract is per-encoder bool + reason.
        probe = ep.probe_hw_encoders()
        self.assertEqual(set(probe), set(ep.HW_ENCODERS))
        for entry in probe.values():
            self.assertIsInstance(entry["available"], bool)
            self.assertIsInstance(entry["error"], str)
            if not entry["available"]:
                self.assertTrue(entry["error"])


class TestRealtimeWave38(unittest.TestCase):
    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg absent")
    def test_pipe_stdin_unbuffered_and_large_frame_exact(self):
        # Wave38: bufsize=0 raw stdin + os.write loop.  A frame larger
        # than the 1 MiB pipe forces partial writes; the encode must
        # still land every frame (lossless = pixel-exact check).
        import io
        w, h, count = 640, 480, 5
        frames = [bytes([(i * 40) % 256]) * (w * h * 3)
                  for i in range(count)]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "raw_write.mkv"
            pipe = ep.FfmpegPipe(out, w, h, fps=30, lossless=True)
            pipe.open()
            try:
                self.assertIsInstance(pipe._proc.stdin, io.FileIO)
                for f in frames:
                    pipe.write_frame(f)
            finally:
                result = pipe.close()
            self.assertEqual(result["frames"], count)
            probe = ep.probe_video(out, count_frames=True)
            self.assertEqual(probe["nb_frames"], count)
            decoded = decode_rgb(out, w, h)
            self.assertEqual(decoded.shape, (count, h, w, 3))
            self.assertEqual(decoded[0].tobytes(), frames[0])
            self.assertEqual(decoded[-1].tobytes(), frames[-1])

    def test_slices_threads_argv_documented_contract(self):
        # Wave38 finding (bit-identical outputs): under sliced-threads
        # x264 ignores slices= (threads sets slice count).  The argv
        # still carries both verbatim -- no silent rewriting -- so
        # callers see exactly what was asked for.
        kw = ep.realtime_encode_kwargs(threads=6, qp=24,
                                       sliced_threads=True, slices=12)
        cmd = ep.pipe_command("out.mp4", 3840, 2160, fps=60, **kw)
        params = cmd[cmd.index("-x264-params") + 1]
        self.assertIn("sliced-threads=1", params)
        self.assertIn("slices=12", params)
        self.assertEqual(cmd[cmd.index("-threads") + 1], "6")
