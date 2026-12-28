"""Wave26 EXTRA recovery: structured error detection, auto-retry /
fallback (render/sim/format), checkpoint-resume after crash, recovery
log.  Beyond the frozen 1038 count (separate).  Light: no GPU, small
images/sims.  Run: PYTHONPATH=contrib python3 -m unittest \
  ashen_easy.tests.test_wave26_recovery"""
import errno
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))

from ashen_easy import formats, output, physics          # noqa: E402
from ashen_easy import recovery as R                     # noqa: E402

SPEC = {"lighting": "sunset", "items": [
    {"shape": "box", "size": [2.4, 2.4, 0.5], "color": "stone"},
    {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1.1], "color": "gold"},
    {"shape": "cylinder", "radius": 0.35, "height": 1.4,
     "at": [1.6, 0.4, 0.5], "color": "teal"}]}


def world_factory():
    w = physics.World()
    w.ball((0, 0, 2.0), radius=0.4, name="ball")
    w.box((1.5, 0, 1.0), size=(0.8, 0.8, 0.8), name="crate")
    return w


def tet_model():
    return formats.Model(
        vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
        faces=[(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)], name="tet")


class TestClassification(unittest.TestCase):
    def test_categories_and_retryable(self):
        cases = [
            (FileNotFoundError("gone"), "io_missing", False),
            (PermissionError("no"), "io_permission", False),
            (MemoryError(), "memory", True),
            (TimeoutError("slow"), "timeout", True),
            (OverflowError("big"), "numeric", True),
            (json.JSONDecodeError("bad", "{", 0), "format_corrupt", False),
            (formats.FormatUnavailable("STEP export is not supported"),
             "format_unavailable", False),
            (OSError(errno.ENOSPC, "No space left"), "io_disk_full", False),
            (OSError(errno.EAGAIN, "try again"), "io_transient", True),
        ]
        for exc, category, retryable in cases:
            report = R.classify_error(exc, where="job")
            self.assertEqual(report.category, category, exc)
            self.assertEqual(report.retryable, retryable, exc)
            self.assertTrue(report.code and report.fix)

    def test_message_and_easy_error(self):
        self.assertEqual(
            R.classify_message("No module named 'moderngl'").category,
            "render_backend")
        from ashen_easy.scene_easy import EasyError
        err = EasyError("unknown shape 'sphre'", code="E_UNKNOWN_SHAPE",
                        what="unknown shape", where="items[0].shape",
                        fix="use 'sphere'", try_this="sphere")
        report = R.classify_error(err)
        self.assertEqual((report.code, report.category, report.where),
                         ("E_UNKNOWN_SHAPE", "spec", "items[0].shape"))

    def test_detect_errors_aggregate(self):
        found = R.detect_errors(
            spec={"items": [{"shape": "sphere", "radius": -1}]},
            files=["/definitely/not/here.obj"],
            values={"a": [1.0, float("inf")]})
        self.assertFalse(found["ok"])
        cats = {r["category"] for r in found["reports"]}
        self.assertEqual(cats, {"spec", "io_missing", "numeric"})
        self.assertTrue(R.detect_errors(spec=SPEC)["ok"])


class TestRetryEngine(unittest.TestCase):
    def test_transient_retries_then_succeeds(self):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise OSError(errno.EAGAIN, "temporarily unavailable")
            return "done"

        result = R.run_with_recovery(
            flaky, policy=R.RetryPolicy(max_attempts=3, backoff_s=0),
            sleep=lambda s: None)
        self.assertTrue(result.ok)
        self.assertEqual(result.value, "done")
        self.assertEqual(len(result.attempts), 3)
        self.assertEqual(result.used_fallback, "")

    def test_non_retryable_skips_to_fallback(self):
        calls = {"n": 0}

        def broken():
            calls["n"] += 1
            raise FileNotFoundError("gone")

        result = R.run_with_recovery(
            broken, fallbacks=[("backup", lambda: "from backup")])
        self.assertTrue(result.ok)
        self.assertEqual(calls["n"], 1)          # no wasted retries
        self.assertEqual(result.used_fallback, "backup")

    def test_invalid_output_detected_and_total_failure(self):
        result = R.run_with_recovery(lambda: "blank",
                                     validate=lambda v: False,
                                     policy=R.RetryPolicy(max_attempts=2,
                                                          backoff_s=0),
                                     sleep=lambda s: None)
        self.assertFalse(result.ok)
        self.assertEqual(result.reports[0].category, "output_invalid")
        with self.assertRaises(R.RecoveryError) as ctx:
            R.run_with_recovery(lambda: 1 / 0, raise_on_failure=True)
        self.assertEqual(ctx.exception.reports[0].category, "numeric")

    def test_keyboard_interrupt_never_swallowed(self):
        def interrupt():
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            R.run_with_recovery(interrupt,
                                fallbacks=[("x", lambda: 1)])


class TestLogAndCheckpoint(unittest.TestCase):
    def test_log_torn_line_tolerated(self):
        with tempfile.TemporaryDirectory() as d:
            log = R.RecoveryLog(f"{d}/log.jsonl")
            log.log("detected", report=R.classify_message("timed out"))
            log.log("fallback_used", fallback="preview")
            with open(log.path, "a") as fh:      # crash mid-write
                fh.write('{"seq": 2, "event": "tor')
            entries, torn = log.entries()
            self.assertEqual((len(entries), torn), (2, 1))
            summary = log.summary()
            self.assertEqual(summary["by_event"]["fallback_used"], 1)
            self.assertEqual(summary["by_category"], {"io_transient": 1})

    def test_checkpoint_backup_generation_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            log = R.RecoveryLog(f"{d}/log.jsonl")
            store = R.CheckpointStore(f"{d}/ck", log=log)
            store.save("sim", {"frame": 8})
            store.save("sim", {"frame": 16})
            state, info = store.load("sim")
            self.assertEqual((state, info["source"], info["seq"]),
                             ({"frame": 16}, "primary", 2))
            Path(d, "ck", "sim.json").write_text("{torn write")
            state, info = store.load("sim")
            self.assertEqual(state, {"frame": 8})
            self.assertTrue(info["recovered"])
            self.assertEqual(info["source"], "backup")
            # Tampered state (checksum mismatch) also rejected.
            store.save("sim", {"frame": 24})
            raw = json.loads(Path(d, "ck", "sim.json").read_text())
            raw["state"]["frame"] = 999
            Path(d, "ck", "sim.json").write_text(json.dumps(raw))
            state, info = store.load("sim")
            self.assertEqual(state, {"frame": 8})
            with self.assertRaises(R.RecoveryError):
                store.load("missing")
            with self.assertRaises(R.RecoveryError):
                store.save("../escape", {})

    def test_spec_checkpoint_roundtrip_and_corrupt_primary(self):
        with tempfile.TemporaryDirectory() as d:
            store = R.CheckpointStore(f"{d}/ck")
            typo = {"lighting": "sunsett",
                    "items": [{"shape": "sphre", "colour": "red"}]}
            saved = R.checkpoint_spec(typo, store)
            self.assertEqual(len(saved["repairs"]), 3)
            store.save("scene_spec",
                       {"spec": {"items": [{"shape": "box"}]}})
            Path(d, "ck", "scene_spec.json").write_text("garbage")
            resumed = R.resume_spec(store)
            self.assertTrue(resumed["ok"])
            self.assertEqual(resumed["checkpoint"]["source"], "backup")
            self.assertEqual(resumed["spec"]["lighting"], "sunset")


class TestSpecAndRender(unittest.TestCase):
    def test_check_and_repair_never_guesses(self):
        fixed = R.check_and_repair_spec(
            {"items": [{"shape": "sphre", "colour": "gold"}]})
        self.assertTrue(fixed["ok"])
        self.assertEqual(len(fixed["applied"]), 2)
        bad = R.check_and_repair_spec(
            {"items": [{"shape": "sphere", "radius": -2}]})
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["remaining"])

    def test_render_fallback_ladder_and_verification(self):
        with tempfile.TemporaryDirectory() as d:
            log = R.RecoveryLog(f"{d}/log.jsonl")

            def dead_backend(spec, path, w, h):
                raise RuntimeError("No module named 'moderngl'")

            info = R.render_with_recovery(
                SPEC, f"{d}/shot.png", width=640, height=360,
                log=log, renderer=dead_backend)
            self.assertTrue(info["ok"])
            self.assertEqual(info["used_fallback"], "software_preview")
            self.assertEqual((info["width"], info["height"]), (640, 360))
            self.assertIsNone(R.inspect_output_image(
                info["path"], expect_size=(640, 360)))
            names = [a["name"] for a in info["attempts"]]
            self.assertEqual(names, ["primary", "half_resolution",
                                     "software_preview"])
            self.assertTrue(all(r["category"] == "render_backend"
                                for r in info["reports"]))

    def test_blank_render_detected_then_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            from PIL import Image

            def blank(spec, path, w, h):
                Image.new("RGB", (w, h), (0, 0, 0)).save(path)

            info = R.render_with_recovery(
                SPEC, f"{d}/shot.png", width=320, height=180,
                renderer=blank)
            self.assertEqual(info["used_fallback"], "software_preview")
            self.assertEqual(info["reports"][0]["code"], "E_OUTPUT_BLANK")

    def test_inspect_output_image(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(
                R.inspect_output_image(f"{d}/none.png").code,
                "E_OUTPUT_MISSING")
            Path(d, "empty.png").write_bytes(b"")
            self.assertEqual(
                R.inspect_output_image(f"{d}/empty.png").code,
                "E_OUTPUT_EMPTY")


class TestSimRecovery(unittest.TestCase):
    def test_checkpoint_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as d:
            reference = R.bake_sim_checkpointed(world_factory, 25)
            # Crash after frame 17 via exception in on_frame: frames up
            # to the frame-16 checkpoint are on disk.
            with self.assertRaises(RuntimeError):
                def crash(i, w):
                    if i == 17:
                        raise RuntimeError("simulated crash")
                R.bake_sim_checkpointed(world_factory, 25,
                                        checkpoint_dir=f"{d}/ck",
                                        checkpoint_every=8,
                                        on_frame=crash)
            resumed = R.bake_sim_checkpointed(
                world_factory, 25, checkpoint_dir=f"{d}/ck",
                checkpoint_every=8)
            self.assertEqual(resumed["resumed_from_frame"], 16)
            self.assertEqual(len(resumed["frames"]), 25)
            self.assertEqual(resumed["frames"][-1],
                             reference["frames"][-1])
            again = R.bake_sim_checkpointed(
                world_factory, 25, checkpoint_dir=f"{d}/ck")
            self.assertEqual(again["resumed_from_frame"], 25)

    def test_nonfinite_step_rolls_back_and_halves_dt(self):
        def fast_factory():
            # One 2 s step under 8e307 m/s^2 overflows position to
            # inf; halving dt twice (16 substeps) lands finite.
            w = physics.World(gravity=(8e307, 0, 0), ground_z=None)
            w.ball((0, 0, 0), radius=0.4, name="fast")
            return w

        with tempfile.TemporaryDirectory() as d:
            log = R.RecoveryLog(f"{d}/log.jsonl")
            out = R.bake_sim_checkpointed(fast_factory, 2, dt=2.0,
                                          log=log)
            self.assertTrue(out["complete"])
            self.assertTrue(out["recoveries"])
            self.assertEqual(out["recoveries"][0]["category"], "numeric")
            final = out["frames"][-1]["bodies"]["fast"]
            self.assertTrue(all(abs(v) < float("inf") for v in final))
            events = [e["event"] for e in log.entries()[0]]
            self.assertIn("sim_step_recovered", events)

    def test_kill9_crash_resume(self):
        """Real crash: worker subprocess is SIGKILLed mid-bake."""
        with tempfile.TemporaryDirectory() as d:
            worker = Path(d, "worker.py")
            worker.write_text(
                "import sys, time\n"
                f"sys.path.insert(0, {os.path.join(EASY, '..')!r})\n"
                "from ashen_easy import physics, recovery as R\n"
                "def factory():\n"
                "    w = physics.World()\n"
                "    w.ball((0,0,2.0), radius=0.4, name='ball')\n"
                "    w.box((1.5,0,1.0), size=(0.8,0.8,0.8), name='crate')\n"
                "    return w\n"
                f"R.bake_sim_checkpointed(factory, 49, "
                f"checkpoint_dir={d + '/ck'!r}, checkpoint_every=4, "
                "on_frame=lambda i, w: time.sleep(0.05))\n")
            proc = subprocess.Popen([sys.executable, str(worker)])
            deadline = time.time() + 20
            ckpt = Path(d, "ck", "sim.json")
            while time.time() < deadline:
                if ckpt.exists():
                    try:
                        state = json.loads(ckpt.read_text())["state"]
                        if state["next_frame"] >= 12:
                            break
                    except (ValueError, KeyError):
                        pass
                time.sleep(0.02)
            proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=10)
            self.assertEqual(proc.returncode, -signal.SIGKILL)
            reference = R.bake_sim_checkpointed(world_factory, 49)
            resumed = R.bake_sim_checkpointed(
                world_factory, 49, checkpoint_dir=f"{d}/ck",
                checkpoint_every=4)
            self.assertGreaterEqual(resumed["resumed_from_frame"], 12)
            self.assertLess(resumed["resumed_from_frame"], 49)
            self.assertEqual(len(resumed["frames"]), 49)
            self.assertEqual(resumed["frames"][-1],
                             reference["frames"][-1])


class TestFormatRecovery(unittest.TestCase):
    def test_save_unavailable_format_falls_back_verified(self):
        with tempfile.TemporaryDirectory() as d:
            info = R.save_model_recovery(tet_model(), f"{d}/tet.step")
            self.assertEqual(info["used_fallback"], "format:glb")
            self.assertTrue(info["written"].endswith("tet.fallback.glb"))
            self.assertTrue(info["verified_by_reload"])
            self.assertEqual(info["reports"][0]["category"],
                             "format_unavailable")
            ok = R.save_model_recovery(tet_model(), f"{d}/tet.obj")
            self.assertEqual(ok["used_fallback"], "")

    def test_load_corrupt_primary_uses_sibling(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "hero.obj").write_text("garbage\nv x y z\n")
            formats.save_model(tet_model(), f"{d}/hero.stl")
            model, info = R.load_model_recovery(f"{d}/hero.obj")
            self.assertEqual(info["used_fallback"], "sibling:stl")
            self.assertEqual(model.face_count, 4)
            self.assertEqual(info["reports"][0]["category"],
                             "format_corrupt")
            with self.assertRaises(R.RecoveryError):
                R.load_model_recovery(f"{d}/missing.obj")


class TestBatchQueueRecovery(unittest.TestCase):
    def test_running_and_done_missing_requeued(self):
        with tempfile.TemporaryDirectory() as d:
            queue = output.BatchQueue(f"{d}/manifest.json")
            j1 = queue.add(frames="f/%06d.png", out=f"{d}/a.mp4",
                           preset="shorts")
            j2 = queue.add(frames="f/%06d.png", out=f"{d}/b.mp4",
                           preset="shorts")
            j3 = queue.add(frames="f/%06d.png", out=f"{d}/c.mp4",
                           preset="shorts")
            queue.mark_running(j1.id)            # crashed mid-render
            queue.mark_done(j2.id)               # output never landed
            queue.mark_failed(j3.id, "ffmpeg timed out")
            log = R.RecoveryLog(f"{d}/log.jsonl")
            queue2, info = R.recover_batch_queue(f"{d}/manifest.json",
                                                 log=log)
            self.assertEqual(info["after"]["pending"], 3)
            self.assertEqual(info["failed_reports"][0]["category"],
                             "io_transient")
            self.assertEqual(len(queue2.pending()), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
