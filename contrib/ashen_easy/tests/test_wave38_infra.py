"""Wave38 INFRA regression tests for WAVE37 candidate bugs 1-10."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import plugins  # noqa: E402
from ashen_easy.infra import (  # noqa: E402
    AssetManager, CacheManager, DeterministicMode, Infra, InfraError,
    JobQueue, PluginEventBus, Sandbox, Scheduler, StructuredLogger,
    VirtualClock, fingerprint, self_test)


class BadManager:
    def emit(self, event, record):
        raise RuntimeError("plugin boom")


class TestBug1PluginIsolation(unittest.TestCase):
    def test_raising_manager_isolated_and_job_completes(self):
        bus = PluginEventBus(manager=BadManager())
        out = bus.emit("job_started")
        self.assertFalse(out["plugins"][0]["ok"])
        self.assertEqual(bus.stats()["plugin_errors"], 1)
        q = JobQueue(workers=1, events=bus)
        try:
            job = q.submit(lambda: 42, name="x")   # submit must not raise
            self.assertEqual(job.wait(timeout=5), 42)
            job2 = q.submit(lambda: 7, name="y")   # worker survived
            self.assertEqual(job2.wait(timeout=5), 7)
        finally:
            q.shutdown()

    def test_real_plugin_manager_receives_events(self):
        heard = []
        mgr = plugins.PluginManager()
        mgr.register_hook("job_finished", lambda rec: heard.append(rec["name"]))
        bus = PluginEventBus(manager=mgr)
        q = JobQueue(deterministic=True, events=bus)
        q.submit(lambda: 1, name="frame1")
        q.drain()
        self.assertEqual(heard, ["frame1"])


class TestBug2CacheDisk(unittest.TestCase):
    def test_cold_tag_prefix_invalidate_hits_disk(self):
        with tempfile.TemporaryDirectory() as td:
            c = CacheManager(disk_dir=td)
            c.put("a:1", 1, tags=["t"]); c.put("a:2", 2, tags=["t"])
            c.put("b:1", 3, tags=["u"])
            cold = CacheManager(disk_dir=td)
            self.assertEqual(sorted(cold.invalidate(tag="t")), ["a:1", "a:2"])
            self.assertIsNone(cold.get("a:1"))
            self.assertEqual(cold.invalidate(prefix="b:"), ["b:1"])
            self.assertIsNone(CacheManager(disk_dir=td).get("b:1"))

    def test_disk_ttl_expires_and_load_does_not_extend(self):
        with tempfile.TemporaryDirectory() as td:
            vc = VirtualClock()
            CacheManager(disk_dir=td, clock=vc).put("k", 9, ttl=10)
            vc.advance(5)
            self.assertEqual(CacheManager(disk_dir=td, clock=vc).get("k"), 9)
            vc.advance(6)  # past original expiry despite the reload at t=5
            self.assertIsNone(CacheManager(disk_dir=td, clock=vc).get("k"))

    def test_concurrent_same_key_puts_and_lock_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            c = CacheManager(disk_dir=td)
            ts = [threading.Thread(target=c.put, args=("k", i))
                  for i in range(16)]
            [t.start() for t in ts]; [t.join() for t in ts]
            self.assertIn(CacheManager(disk_dir=td).get("k"), range(16))
            c.get_or_compute("once", lambda: 1)
            self.assertEqual(c._key_locks, {})


class TestBug3Scheduler(unittest.TestCase):
    def test_failed_dep_blocks_child_via_deterministic_queue(self):
        q = JobQueue(deterministic=True)
        s = Scheduler(clock=VirtualClock(), jobs=q)
        ran = []
        s.add("dep", lambda: 1 / 0)
        s.add("child", lambda: ran.append(1), depends_on=("dep",))
        s.add("child2", lambda: ran.append(2), depends_on=("dep",))
        recs = {r["name"]: r for r in s.run_due()}
        self.assertEqual(ran, [])
        self.assertFalse(recs["dep"]["ok"])
        self.assertTrue(recs["child"]["skipped"])
        self.assertTrue(recs["child2"]["skipped"])

    def test_failed_dep_blocks_child_via_threaded_queue(self):
        q = JobQueue(workers=2)
        try:
            s = Scheduler(clock=VirtualClock(), jobs=q)
            ran = []
            s.add("dep", lambda: 1 / 0)
            s.add("child", lambda: ran.append(1), depends_on=("dep",))
            recs = {r["name"]: r for r in s.run_due()}
            self.assertEqual(ran, [])
            self.assertTrue(recs["child"]["skipped"])
        finally:
            q.shutdown()

    def test_ok_dep_lets_child_run_and_interval_from_slot(self):
        vc = VirtualClock()
        q = JobQueue(deterministic=True)
        s = Scheduler(clock=vc, jobs=q)
        ran = []
        s.add("dep", lambda: ran.append("dep"))
        s.add("child", lambda: ran.append("child"), depends_on=("dep",))
        s.run_due(); q.drain()
        self.assertEqual(ran, ["dep", "child"])
        s2 = Scheduler(clock=vc)
        s2.add("tick", lambda: 1, every=10, delay=10)
        vc.advance(25)
        self.assertEqual(len(s2.run_due()), 1)      # one firing, no burst
        self.assertEqual(s2._tasks["tick"].next_run, 30.0)


class TestBug4Shutdown(unittest.TestCase):
    def test_deterministic_shutdown_wait_drains(self):
        q = JobQueue(deterministic=True)
        job = q.submit(lambda: 7)
        q.shutdown(wait=True)
        self.assertEqual(job.wait(timeout=1), 7)

    def test_deterministic_shutdown_no_wait_cancels(self):
        q = JobQueue(deterministic=True)
        job = q.submit(lambda: 7)
        q.shutdown(wait=False)
        self.assertEqual(job.status, "cancelled")
        with self.assertRaises(InfraError):
            job.wait(timeout=1)


class TestBugs5To9(unittest.TestCase):
    def test_sandbox_non_json_inputs_and_result(self):
        sb = Sandbox(timeout=3)
        self.assertFalse(sb.run("result=object()")["ok"])
        out = sb.run("result=1", {"x": object()})
        self.assertFalse(out["ok"]); self.assertIn("not JSON", out["error"])
        os.environ["WAVE38_SECRET"] = "nope"
        try:
            env = sb.run("import os; result=sorted(os.environ)")["result"]
        finally:
            del os.environ["WAVE38_SECRET"]
        self.assertNotIn("WAVE38_SECRET", env)

    def test_logger_level_and_reserved_fields(self):
        lg = StructuredLogger()
        with self.assertRaises(InfraError):
            lg.log("bogus", "e")
        from ashen_easy.infra import log_context
        with log_context(level="hacked", event="hacked"):
            rec = lg.log("info", "real", ts=0, logger="hacked")
        self.assertEqual((rec["level"], rec["event"]), ("info", "real"))
        self.assertNotEqual(rec["ts"], 0)

    def test_drain_returns_only_snapshot_and_fingerprint_sets(self):
        q = JobQueue(workers=1)
        try:
            q.submit(lambda: 1).wait(timeout=5)
            j = q.submit(lambda: 2)
            self.assertEqual(q.drain(timeout=5), [j.id])
        finally:
            q.shutdown()
        self.assertEqual(fingerprint({"s": {3, 1, 2}}),
                         fingerprint({"s": {2, 3, 1}}))
        self.assertNotEqual(fingerprint(1), fingerprint("1"))

    def test_placeholder_reloads_when_file_appears(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "late.obj"
            mgr = AssetManager(missing="placeholder")
            mgr.register("late", path)
            rec = mgr.acquire_ref("late")
            self.assertTrue(rec["placeholder"])
            path.write_text("v 0 0 0\n")
            self.assertEqual(mgr.check_reload(), ["late"])
            mgr.release("late")


class TestE2E(unittest.TestCase):
    def test_self_test_and_deterministic_repeat_hash(self):
        self.assertTrue(self_test()["ok"])
        det = DeterministicMode(seed=7).verify(
            lambda: fingerprint({"b": [3, 1], "a": {2, 1}}), runs=3)
        self.assertTrue(det["ok"])
        with tempfile.TemporaryDirectory() as td:
            infra = Infra(workers=2, cache_dir=td,
                          plugin_manager=plugins.PluginManager())
            try:
                self.assertEqual(infra.jobs.map(lambda i: i * i, range(5)),
                                 [0, 1, 4, 9, 16])
                self.assertEqual(
                    infra.sandbox.run("result=sum(range(n))", {"n": 100})
                    ["result"], 4950)
            finally:
                infra.shutdown()


if __name__ == "__main__":
    unittest.main()
