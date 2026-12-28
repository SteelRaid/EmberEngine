"""Wave16 A18 tests: VSE proxies + effect-strip transitions + compose.

    python -m unittest contrib.ashen_easy.tests.test_wave16_a18_vse -v

Pixels/bytes/frames are measured back from encoded files, not asserted
from the spec. Skipped when ffmpeg is absent (pure-math tests always run).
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
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import wave16_a18_vse as w16  # noqa: E402
from ashen_easy.timeline import Timeline, Transition  # noqa: E402
from ashen_easy.video_render import probe_video  # noqa: E402

FFMPEG = shutil.which("ffmpeg")


def make_clip(path, lavfi):
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", lavfi,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", path],
                   check=True)
    return path


def tone(path, freq, peak_db, secs=3.5, sr=48000):
    amp = 10 ** (peak_db / 20)
    samples = array("h")
    for i in range(int(secs * sr)):
        v = int(32767 * amp * math.sin(2 * math.pi * freq * i / sr))
        samples.extend([v, v])
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def frame_at(path, t, w=320, h=180):
    import numpy as np
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(t), "-i", path,
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True).stdout
    return np.frombuffer(raw[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)


class TestPureMath(unittest.TestCase):
    def test_easing_and_warp(self):
        self.assertEqual(w16.easing(0, "smoothstep"), 0)
        self.assertEqual(w16.easing(1, "smoothstep"), 1)
        self.assertAlmostEqual(w16.easing(0.5, "smoothstep"), 0.5)
        # slow start: warped progress lags linear early, endpoints pinned
        self.assertEqual(w16.speed_warp(0, 0.35, 1.8), 0)
        self.assertEqual(w16.speed_warp(1, 0.35, 1.8), 1)
        self.assertLess(w16.speed_warp(0.25, 0.35, 1.8), 0.25)
        self.assertGreater(w16.speed_warp(0.25, 1.8, 0.35), 0.25)
        qs = [w16.speed_warp(p / 20, 0.35, 1.8) for p in range(21)]
        self.assertEqual(qs, sorted(qs))  # monotonic

    def test_effect_validation(self):
        with self.assertRaises(w16.Wave16Error):
            w16.EffectStrip("nope", 0, 10)
        with self.assertRaises(w16.Wave16Error):
            w16.EffectStrip("blur", 0, 10, params={"sigma": 99})
        with self.assertRaises(w16.Wave16Error):
            w16.EffectStrip("blur", 0, 10, params={"bogus": 1})
        with self.assertRaises(w16.Wave16Error):
            w16.ProxySpec(percent=200)
        e = w16.EffectStrip("blur", 10, 11)
        self.assertEqual(e.strength(10), 0.0)      # envelope ends are 0
        self.assertAlmostEqual(e.strength(15), 1.0)  # peak mid-window
        self.assertEqual(e.strength(99), 0.0)

    def test_apply_effect_pixels(self):
        import numpy as np
        rng = np.random.default_rng(7)
        checker = ((np.indices((180, 320)).sum(axis=0) // 8) % 2
                   * 255).astype(np.uint8)
        frame = np.stack([checker] * 3, axis=-1)
        blur = w16.EffectStrip("blur", 0, 11, params={"sigma": 8})
        out = w16.apply_effect(frame, blur, 5)
        self.assertLess(float(out.std()), float(frame.std()) * 0.5)

        dark = np.full((180, 320, 3), 20, np.uint8)
        dark[70:110, 140:180] = 255
        glow = w16.EffectStrip("glow", 0, 11,
                               params={"threshold": 0.5, "strength": 1.5})
        out = w16.apply_effect(dark, glow, 5)
        self.assertGreater(int(out[90, 120, 0]), int(dark[90, 120, 0]) + 10)

        colour = np.zeros((60, 60, 3), np.uint8)
        colour[..., 0] = 200
        grey = w16.EffectStrip("color", 0, 11, params={
            "brightness": 0, "contrast": 1, "saturation": 0, "hue_deg": 0})
        out = w16.apply_effect(colour, grey, 5)
        self.assertLess(int(abs(int(out[30, 30, 0]) - int(out[30, 30, 1]))), 3)

        marker = np.zeros((180, 320, 3), np.uint8)
        marker[85:95, 155:165] = 255
        zoom = w16.EffectStrip("transform", 0, 11,
                               params={"scale_peak": 2.0})
        out = w16.apply_effect(marker, zoom, 5)
        self.assertGreater(int((out > 200).sum()),
                           int((marker > 200).sum()) * 2)

        text = w16.EffectStrip("text", 0, 11,
                               params={"text": "Chapter 1", "size": 40})
        out = w16.apply_effect(np.zeros((180, 320, 3), np.uint8), text, 5)
        self.assertGreater(int((out > 100).sum()), 100)
        del rng


@unittest.skipUnless(FFMPEG, "ffmpeg required")
class TestProxiesAndCompose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="wave16_a18_test_")
        d = cls.dir
        cls.a = make_clip(f"{d}/a.mp4", "testsrc2=s=320x180:r=10:d=2")
        cls.b = make_clip(f"{d}/b.mp4", "smptebars=s=320x180:r=10:d=2")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi",
                        "-i", "gradients=s=320x180:c0=red:c1=blue",
                        "-frames:v", "1", f"{d}/still.png"], check=True)
        cls.still = f"{d}/still.png"
        cls.vo = tone(f"{d}/vo.wav", 440, -12)
        cls.bed = tone(f"{d}/bed.wav", 220, -18)

    def timeline(self, kind="glow", meta=None):
        tl = (Timeline(fps=10, width=320, height=180)
              .video(self.a, seconds=2)
              .transition(kind, seconds=0.5)
              .video(self.b, seconds=2)
              .voice(self.vo, seconds=3.5)
              .music(self.bed, seconds=3.5)
              .duck_music_under_voice().loudnorm("youtube")
              .marker("Start", at_seconds=0))
        if meta:
            t = tl.transitions[0]
            tl.transitions[0] = Transition(t.strip_a, t.strip_b, kind=t.kind,
                                           duration_frames=t.duration_frames,
                                           meta=meta)
        return tl

    def test_proxy_build_cache_stale_budget_cleanup(self):
        d = self.dir
        tl = (Timeline(fps=10, width=320, height=180)
              .video(self.a, seconds=2).image(self.still, seconds=1))
        m = w16.build_proxies(tl, f"{d}/prox", percent=50)
        self.assertEqual(m["totals"]["sources"], 2)
        self.assertEqual(m["totals"]["built"], 2)
        for e in m["entries"]:
            self.assertEqual((e["proxy_width"], e["proxy_height"]), (160, 90))
            self.assertTrue(Path(e["proxy"]).is_file())
        self.assertTrue(Path(d, "prox", w16.MANIFEST_NAME).is_file())
        m2 = w16.build_proxies(tl, f"{d}/prox", percent=50)
        self.assertEqual(m2["totals"]["cached"], 2)
        self.assertEqual([s["state"] for s in w16.proxy_status(m2)],
                         ["fresh", "fresh"])
        # stale: rewrite a source, status flips and rebuild happens
        make_clip(self.a, "testsrc2=s=320x180:r=10:d=2")
        states = {s["strip"]: s["state"] for s in w16.proxy_status(m2)}
        self.assertEqual(states["a"], "stale")
        m3 = w16.build_proxies(tl, f"{d}/prox", percent=50)
        status = {e["strip"]: e["status"] for e in m3["entries"]}
        self.assertEqual(status["a"], "rebuilt_stale")
        self.assertEqual(status["still"], "cached")
        with self.assertRaises(w16.Wave16BudgetError):
            w16.build_proxies(tl, f"{d}/prox", percent=50,
                              max_total_bytes=10, strict_budget=True)
        dry = w16.cleanup_proxies(m3, dry_run=True)
        self.assertGreater(dry["bytes_freed"], 0)
        self.assertTrue(Path(m3["entries"][0]["proxy"]).is_file())
        done = w16.cleanup_proxies(m3)
        self.assertFalse(Path(m3["entries"][0]["proxy"]).exists())
        self.assertEqual(done["bytes_freed"], dry["bytes_freed"])

    def test_proxy_timeline_swaps_without_touching_original(self):
        tl = self.timeline()
        m = w16.build_proxies(tl, f"{self.dir}/prox2", percent=25)
        clone = w16.proxy_timeline(tl, m)
        self.assertEqual(clone.strip("a").source,
                         w16.resolve_proxy(m, self.a))
        self.assertEqual(tl.strip("a").source, self.a)
        self.assertIn("wave16_a18_proxy", clone.strip("a").meta)
        with self.assertRaises(w16.Wave16Error):
            w16.proxy_timeline(tl, {"entries": []}, missing="error")

    def test_compose_glow_compositor_audio_chapters(self):
        tl = self.timeline("glow")
        m = w16.build_proxies(tl, f"{self.dir}/prox3", percent=50)
        out = f"{self.dir}/compose.mp4"
        r = w16.render_compose(
            tl, out, proxy_manifest=m,
            compositor_nodes=[{"type": "vignette", "strength": 0.4}],
            budget_seconds=120, budget_rss_mb=8192)
        self.assertEqual((r["width"], r["height"]), (320, 180))
        self.assertAlmostEqual(r["duration_s"], 3.5, delta=0.15)
        self.assertEqual(r["frames_written"], 35)
        self.assertEqual(r["frames_read"], 35)
        self.assertTrue(r["has_audio"])
        self.assertEqual(r["chapters"], ["Start"])
        self.assertEqual(r["effects"][0]["kind"], "glow")
        self.assertGreater(r["effects"][0]["frames_applied"], 0)
        self.assertEqual(r["compositor"]["frames_applied"], 35)
        self.assertTrue(r["proxy"]["used"])
        self.assertGreater(r["peak_rss_mb"]["self"], 0)
        self.assertTrue(r["budget"]["within"])
        # vignette darkens corners vs centre on the measured file
        f = frame_at(out, 0.5).astype(float)
        self.assertLess(f[:20, :20].mean(), f[80:100, 150:170].mean())

    def test_compose_each_effect_kind_changes_pixels(self):
        # Reference: same edit, effects off (plain crossfade).
        ref = f"{self.dir}/ref.mp4"
        w16.render_compose(self.timeline("crossfade"), ref, effects=[])
        ref_mid = frame_at(ref, 1.7).astype(int)  # mid overlap window
        for kind, meta in (("blur", {"sigma": 16}),
                           ("color", {"saturation": 0, "brightness": 0,
                                      "contrast": 1, "hue_deg": 0}),
                           ("transform", {"scale_peak": 1.5}),
                           ("text", {"text": "WAVE16", "size": 44}),
                           ("glow", {"threshold": 0.3, "strength": 1.8})):
            out = f"{self.dir}/fx_{kind}.mp4"
            r = w16.render_compose(self.timeline(kind, meta), out,
                                   audio=False)
            self.assertEqual(r["frames_written"], 35, kind)
            diff = abs(frame_at(out, 1.7).astype(int) - ref_mid).mean()
            self.assertGreater(diff, 1.0, f"{kind} diff {diff}")

    def test_compose_speed_preserves_frame_count_and_remaps(self):
        ref = f"{self.dir}/ref_speed.mp4"
        w16.render_compose(self.timeline("crossfade"), ref, effects=[],
                           audio=False)
        out = f"{self.dir}/fx_speed.mp4"
        r = w16.render_compose(
            self.timeline("speed", {"speed_from": 0.2, "speed_to": 2.5}),
            out, audio=False)
        self.assertEqual(r["frames_written"], 35)
        self.assertEqual(probe_video(out)["frames"], 35)
        # Early in the window slow playback lags the reference frame.
        diff = abs(frame_at(out, 1.6).astype(int)
                   - frame_at(ref, 1.6).astype(int)).mean()
        self.assertGreater(diff, 0.5)

    def test_preview_renders_at_proxy_resolution(self):
        r = w16.render_preview(self.timeline("blur", {"sigma": 10}),
                               f"{self.dir}/preview.mp4",
                               proxy_dir=f"{self.dir}/prox4", percent=50)
        self.assertEqual((r["width"], r["height"]), (160, 90))
        self.assertTrue(r["has_audio"])
        self.assertEqual(r["proxy_manifest"]["totals"]["sources"], 2)

    def test_budget_enforced_and_partial_removed(self):
        out = Path(self.dir) / "over_budget.mp4"
        with self.assertRaises(w16.Wave16BudgetError):
            w16.render_compose(self.timeline("glow"), out,
                               budget_seconds=0.001)
        self.assertFalse(out.exists())
        with self.assertRaises(w16.Wave16BudgetError):
            w16.render_compose(self.timeline("glow"), out,
                               budget_rss_mb=1)
        self.assertFalse(out.exists())

    def test_direct_mode_and_errors(self):
        tl = (Timeline(fps=10, width=320, height=180)
              .video(self.a, seconds=1).crossfade(seconds=0.3)
              .video(self.b, seconds=1))
        r = w16.render_compose(tl, f"{self.dir}/direct.mp4", audio=False)
        self.assertEqual(r["mode"], "direct")
        self.assertEqual(r["frames_written"], r["frames"])
        with self.assertRaises(w16.Wave16Error):
            w16.render_compose(tl, f"{self.dir}/x.webm")
        with self.assertRaises(w16.Wave16Error):
            w16.render_compose(
                tl, f"{self.dir}/y.mp4",
                effects=[w16.EffectStrip("blur", 0, 9999)])


if __name__ == "__main__":
    unittest.main()
