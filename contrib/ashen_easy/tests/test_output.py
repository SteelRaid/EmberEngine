"""Tests for contrib/ashen_easy/output.py (stdlib unittest, no GUI/deps).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -v
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
import output as o  # noqa: E402


class TestPresets(unittest.TestCase):
    def test_shorts_presets_exact(self):
        s = o.get_preset("shorts")
        self.assertEqual((s.width, s.height, s.fps), (1080, 1920, 60))
        self.assertEqual(s.aspect_label, "9:16")
        self.assertEqual(s.orientation, "portrait")
        k = o.get_preset("shorts_4k")
        self.assertEqual((k.width, k.height, k.fps), (2160, 3840, 60))
        self.assertEqual(k.aspect_label, "9:16")

    def test_film_presets_exact(self):
        f = o.get_preset("film")
        self.assertEqual((f.width, f.height, f.fps), (1920, 1080, 24))
        self.assertEqual(f.aspect_label, "16:9")
        self.assertEqual(f.orientation, "landscape")
        self.assertEqual((o.get_preset("film_4k").width,
                          o.get_preset("film_4k").height), (3840, 2160))
        self.assertEqual(o.get_preset("film_60").fps, 60)

    def test_aliases_and_dict_and_roundtrip(self):
        self.assertEqual(o.get_preset("9:16").name, "shorts")
        self.assertEqual(o.get_preset("16:9").name, "film")
        custom = o.get_preset({"width": 720, "height": 1280, "fps": 30})
        self.assertEqual((custom.width, custom.height), (720, 1280))
        self.assertEqual(o.get_preset(o.get_preset("shorts").to_dict()),
                         o.get_preset("shorts"))

    def test_invalid_preset_rejected(self):
        with self.assertRaises(ValueError):
            o.get_preset("imax_70mm")
        with self.assertRaises(ValueError):      # odd dims, yuv420p
            o.custom_preset(1079, 1920, 60)
        with self.assertRaises(ValueError):
            o.custom_preset(1080, 1920, 0)

    def test_frame_math(self):
        s = o.get_preset("shorts")
        self.assertEqual(s.frames_for(30), 1800)
        self.assertEqual(s.duration_for(1800), 30.0)
        with self.assertRaises(ValueError):
            s.frames_for(0)


class TestSafeAreas(unittest.TestCase):
    def test_shorts_ui_rect_1080(self):
        area = o.safe_area("shorts", "shorts_ui")
        self.assertEqual(area.margins,
                         {"left": 43, "top": 134, "right": 162, "bottom": 384})
        self.assertEqual(area.rect.width, 1080 - 43 - 162)
        self.assertLess(area.rect.bottom, 1920)      # clear of bottom UI
        self.assertLess(area.rect.right, 1080)       # clear of action rail

    def test_safe_area_scales_to_4k(self):
        a, b = o.safe_area("shorts"), o.safe_area("shorts_4k")
        self.assertEqual(b.rect.x, 2 * a.rect.x)
        self.assertEqual(b.rect.width, 2 * a.rect.width)

    def test_broadcast_areas(self):
        title = o.safe_area("film", "title")
        self.assertEqual(title.rect.x, 96)           # 5% of 1920
        self.assertEqual(title.rect.y, 54)           # 5% of 1080
        action = o.safe_area("film", "action")
        self.assertLess(action.margins["left"], title.margins["left"])

    def test_caption_area_clear_of_shorts_ui(self):
        cap = o.caption_area("shorts")
        ui = o.safe_area("shorts", "shorts_ui")
        self.assertLessEqual(cap.rect.bottom, ui.rect.bottom)
        self.assertLessEqual(cap.rect.right, ui.rect.right)
        film_cap = o.caption_area("film")
        self.assertGreater(film_cap.rect.y, 1080 * 0.7)

    def test_contains_and_clamp(self):
        area = o.safe_area("shorts")
        self.assertTrue(area.contains_point(*area.rect.center))
        self.assertFalse(area.contains_point(1079, 1919))
        clamped = o.clamp_rect_to_safe((900, 1800, 400, 200), area)
        self.assertTrue(area.contains_rect(clamped))
        huge = o.clamp_rect_to_safe((0, 0, 5000, 5000), area)
        self.assertEqual((huge.width, huge.height),
                         (area.rect.width, area.rect.height))

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            o.safe_area("shorts", "everywhere")


class TestLooks(unittest.TestCase):
    def test_named_looks_and_overrides(self):
        glow = o.get_look("glow")
        self.assertGreater(glow.glow_strength, 0)
        self.assertGreater(glow.vignette_strength, 0)
        self.assertTrue(o.get_look("clean").is_identity)
        self.assertTrue(o.get_look(None).is_identity)
        tuned = o.get_look("glow", glow_strength=0.1)
        self.assertEqual(tuned.glow_strength, 0.1)
        self.assertEqual(glow.glow_strength, 0.55)   # original untouched

    def test_look_from_dict_and_roundtrip(self):
        look = o.get_look({"glow_strength": 0.5, "vignette_strength": 0.3})
        self.assertEqual(look.name, "custom")
        self.assertEqual(o.get_look(look.to_dict()), look)
        self.assertEqual(o.get_look({"name": "cinematic"}), o.get_look("cinematic"))

    def test_look_validation(self):
        for bad in ({"glow_strength": 2}, {"vignette_strength": -0.1},
                    {"saturation": 9}, {"glow_radius_px": 0}):
            with self.assertRaises(ValueError, msg=str(bad)):
                o.get_look(bad)
        with self.assertRaises(ValueError):
            o.get_look("sparkle_max")

    def test_filter_complex_glow_graph(self):
        graph = o.filter_complex("shorts", "glow")
        for token in ("split=2", "curves=all=", "gblur=sigma=36",
                      "blend=all_mode=screen", "all_opacity=0.55",
                      "vignette=angle=", "scale=1080:1920",
                      "pad=1080:1920", "fps=60", "format=yuv420p", "[vout]"):
            self.assertIn(token, graph)

    def test_glow_radius_scales_with_width(self):
        self.assertIn("gblur=sigma=72", o.filter_complex("shorts_4k", "glow"))
        self.assertIn("gblur=sigma=36", o.filter_complex("shorts", "glow"))

    def test_filter_complex_clean_is_simple(self):
        graph = o.filter_complex("film", "clean")
        self.assertNotIn("split", graph)
        self.assertNotIn("vignette", graph)
        self.assertIn("scale=1920:1080", graph)
        self.assertIn("fps=24", graph)

    def test_filter_complex_fit_modes(self):
        self.assertIn("crop=1080:1920", o.filter_complex("shorts", fit="crop"))
        with self.assertRaises(ValueError):
            o.filter_complex("shorts", fit="squish")


class TestMuxCommand(unittest.TestCase):
    def test_shorts_sequence_with_audio(self):
        cmd = o.mux_command(frames="frames/%06d.png", audio="voice.wav",
                            out="short.mp4", preset="shorts", look="soft_glow")
        self.assertEqual(cmd[0], "ffmpeg")
        self.assertIn("-n", cmd)                     # no silent overwrite
        joined = " ".join(cmd)
        for token in ("-framerate 60", "-start_number 1", "-i frames/%06d.png",
                      "-i voice.wav", "-map [vout]", "-map 1:a:0",
                      "-c:v libx264", "-crf 18", "-pix_fmt yuv420p",
                      "-c:a aac", "-movflags +faststart", "bt709"):
            self.assertIn(token, joined)
        self.assertEqual(cmd[-1], "short.mp4")

    def test_film_video_input_no_audio(self):
        cmd = o.mux_command(frames="render.mov", out="film.mp4", preset="film")
        joined = " ".join(cmd)
        self.assertIn("-i render.mov", joined)
        self.assertNotIn("1:a:0", joined)
        self.assertIn("-r 24", joined)

    def test_still_image_needs_duration(self):
        with self.assertRaises(ValueError):
            o.mux_command(frames="poster.png", out="x.mp4")
        cmd = o.mux_command(frames="poster.png", out="x.mp4", duration_s=5)
        self.assertIn("-loop", cmd)
        self.assertIn("-t", cmd)

    def test_normalize_and_overwrite_flags(self):
        cmd = o.mux_command(frames="f/%04d.png", audio="a.wav", out="x.mp4",
                            overwrite=True, normalize_audio=True)
        self.assertIn("-y", cmd)
        self.assertTrue(any("loudnorm=I=-14" in part for part in cmd))

    def test_mux_validation(self):
        with self.assertRaises(ValueError):
            o.mux_command(frames="frames/%06d.png", out="x.gif")
        with self.assertRaises(ValueError):
            o.mux_command(frames="notes.txt", out="x.mp4")
        with self.assertRaises(ValueError):
            o.mux_command(frames="f/%06d.png", out="x.mp4", duration_s=-1)

    def test_command_str_is_quoted(self):
        text = o.mux_command_str(frames="my frames/%06d.png", out="my short.mp4")
        self.assertIn("'my frames/%06d.png'", text)
        self.assertIn("'my short.mp4'", text)


class TestPlanAndDescribe(unittest.TestCase):
    def test_plan_is_json_serialisable(self):
        p = o.plan(frames="frames/%06d.png", audio="voice.wav",
                   out="short.mp4", preset="shorts_4k", look="glow",
                   duration_s=30)
        json.dumps(p)                                # must not raise
        self.assertEqual(p["preset"]["width"], 2160)
        self.assertEqual(p["frame_count"], 1800)     # 30s @ 60fps
        self.assertEqual(p["command"][0], "ffmpeg")
        self.assertIn("rect", p["safe_area"])
        self.assertIn("rect", p["caption_area"])

    def test_describe_catalogue(self):
        d = o.describe()
        names = {p["name"] for p in d["presets"]}
        self.assertTrue({"shorts", "shorts_4k", "film", "film_4k"} <= names)
        self.assertIn("glow", {look["name"] for look in d["looks"]})
        json.dumps(d)


class TestBatchQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.manifest = self.dir / "manifest.json"

    def tearDown(self):
        self.tmp.cleanup()

    def _add(self, queue, name="a", **kw):
        return queue.add(frames=f"{name}/%06d.png",
                         out=str(self.dir / f"{name}.mp4"),
                         preset="shorts", **kw)

    def test_add_persists_and_dedupes(self):
        q = o.BatchQueue(self.manifest)
        job = self._add(q)
        again = self._add(q)
        self.assertEqual(job.id, again.id)           # idempotent re-add
        self.assertEqual(q.summary()["total"], 1)
        reloaded = o.BatchQueue(self.manifest)       # survives restart
        self.assertEqual(reloaded.get(job.id).status, "pending")
        data = json.loads(self.manifest.read_text())
        self.assertEqual(data["version"], 1)

    def test_output_collision_refused(self):
        q = o.BatchQueue(self.manifest)
        self._add(q, "a")
        with self.assertRaises(ValueError):
            q.add(frames="other/%06d.png", out=str(self.dir / "a.mp4"))

    def test_custom_preset_job_survives_reload(self):
        q = o.BatchQueue(self.manifest)
        job = q.add(frames="f/%06d.png", out=str(self.dir / "c.mp4"),
                    preset={"width": 720, "height": 1280, "fps": 30})
        cmd = o.BatchQueue(self.manifest).get(job.id).command()
        self.assertTrue(any("scale=720:1280" in part for part in cmd))

    def test_resume_recovers_running_and_missing_done(self):
        q = o.BatchQueue(self.manifest)
        running, done_gone, done_ok = (self._add(q, n) for n in "abc")
        q.mark_running(running.id)                   # crash mid-render
        Path(done_ok.out).write_bytes(b"x")
        q.mark_done(done_gone.id)                    # done, but file deleted
        q.mark_done(done_ok.id)
        pending = o.BatchQueue(self.manifest).resume()
        self.assertEqual({j.id for j in pending}, {running.id, done_gone.id})

    def test_failed_only_retries_when_asked(self):
        q = o.BatchQueue(self.manifest)
        job = self._add(q)
        q.mark_failed(job.id, "boom")
        self.assertEqual(q.resume(), [])
        self.assertEqual([j.id for j in q.resume(retry_failed=True)], [job.id])

    def test_run_all_with_fake_runner(self):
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
        self.assertEqual(q.get(ok.id).status, "done")
        self.assertEqual(q.get(ok.id).output_bytes, 5)
        self.assertEqual(q.get(ok.id).attempts, 1)
        self.assertIn("encoder exploded", q.get(bad.id).error)
        # Second run renders nothing: done/failed are not retried silently.
        self.assertEqual(q.run_all(runner=runner)["rendered"], [])

    def test_run_all_limit_and_stop_on_error(self):
        q = o.BatchQueue(self.manifest)
        for n in "abc":
            self._add(q, n)
        calls = []

        def runner(job):
            calls.append(job.id)
            raise RuntimeError("nope")

        q.run_all(runner=runner, stop_on_error=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(q.summary()["pending"], 2)

    def test_corrupt_manifest_raises_without_clobbering(self):
        self.manifest.write_text("{not json")
        with self.assertRaises(ValueError):
            o.BatchQueue(self.manifest)
        self.assertEqual(self.manifest.read_text(), "{not json")


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
class TestFfmpegIntegration(unittest.TestCase):
    """Real mux: generated frames + tone -> mp4 with glow/vignette applied."""

    def test_real_mux_glow_vignette(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi",
                 "-i", "testsrc2=size=320x568:rate=30:duration=0.5",
                 str(tmp / "f%04d.png")],
                check=True, capture_output=True)
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi",
                 "-i", "sine=frequency=440:duration=0.5", str(tmp / "a.wav")],
                check=True, capture_output=True)
            out = tmp / "short.mp4"
            result = o.run_mux(
                frames=str(tmp / "f%04d.png"), audio=str(tmp / "a.wav"),
                out=str(out),
                preset={"width": 320, "height": 568, "fps": 30, "name": "tiny"},
                look="glow", overwrite=True)
            self.assertTrue(result["ok"], result.get("error"))
            self.assertGreater(result["output_bytes"], 1000)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "stream=codec_type,width,height", "-of", "csv", str(out)],
                check=True, capture_output=True, text=True).stdout
            self.assertIn("video,320,568", probe)
            self.assertIn("audio", probe)


if __name__ == "__main__":
    unittest.main()
