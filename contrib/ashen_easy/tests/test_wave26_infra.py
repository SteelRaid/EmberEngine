"""Wave26 INFRA tests: scheduler, job queue, resources, cache, assets,
plugin events, structured logging, sandbox, deterministic mode (light).

    PYTHONPATH=contrib python -m unittest ashen_easy.tests.test_wave26_infra -v
"""
import json
import os
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import plugins  # noqa: E402
from ashen_easy.infra import (  # noqa: E402
    AssetManager, CacheManager, DeterministicMode, Infra, InfraError, JobQueue,
    PluginEventBus, QueueFull, ResourceExhausted, ResourceManager, Sandbox,
    Scheduler, StructuredLogger, VirtualClock, deterministic_id, fingerprint,
    log_context, self_test)


class TestScheduler(unittest.TestCase):
    def test_interval_one_shot_and_virtual_clock(self):
        clock = VirtualClock()
        sched = Scheduler(clock=clock)
        hits = []
        sched.add("tick", lambda: hits.append(clock.now()) or "t", every=10)
        sched.add("once", lambda: "o", delay=5)
        self.assertEqual([r["name"] for r in sched.run_due()], ["tick"])
        clock.advance(5)
        self.assertEqual([r["name"] for r in sched.run_due()], ["once"])
        clock.advance(100)  # late: one catch-up firing, not a burst of 10
        self.assertEqual([r["name"] for r in sched.run_due()], ["tick"])
        self.assertEqual(sched.stats()["detail"]["tick"]["runs"], 2)
        self.assertFalse(sched.stats()["detail"]["once"]["enabled"])

    def test_dependencies_first_and_failure_blocks_dependents(self):
        sched = Scheduler(clock=VirtualClock())
        order = []
        sched.add("render", lambda: order.append("render"),
                  depends_on=("bake",))
        sched.add("bake", lambda: order.append("bake"))
        sched.add("bad", lambda: (_ for _ in ()).throw(ValueError("no")))
        sched.add("child", lambda: order.append("child"), depends_on=("bad",))
        records = {r["name"]: r for r in sched.run_due()}
        self.assertEqual(order, ["bake", "render"])
        self.assertFalse(records["bad"]["ok"])
        self.assertTrue(records["child"]["skipped"])
        self.assertEqual(records["child"]["blocked_by"], ["bad"])

    def test_cycle_and_self_dependency_refused_at_add(self):
        sched = Scheduler(clock=VirtualClock())
        sched.add("a", lambda: 1, depends_on=("b",))
        with self.assertRaises(InfraError):
            sched.add("b", lambda: 2, depends_on=("a",))
        self.assertNotIn("b", sched.stats()["detail"])  # rolled back
        with self.assertRaises(InfraError):
            sched.add("c", lambda: 3, depends_on=("c",))

    def test_retries_pause_resume_cancel(self):
        clock = VirtualClock()
        sched = Scheduler(clock=clock)
        attempts = []
        def flaky():
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("again")
            return "ok"
        sched.add("flaky", flaky, retries=2)
        sched.add("paused", lambda: "p")
        sched.pause("paused")
        records = sched.run_due()
        self.assertEqual([(r["name"], r["ok"], r["attempts"]) for r in records],
                         [("flaky", True, 3)])
        sched.resume("paused")
        self.assertEqual([r["name"] for r in sched.run_due()], ["paused"])
        sched.cancel("flaky")
        with self.assertRaises(InfraError):
            sched.cancel("flaky")


class TestJobQueue(unittest.TestCase):
    def test_threaded_priority_results_and_stats(self):
        queue = JobQueue(workers=2)
        jobs = [queue.submit(lambda i=i: i * i, name=f"j{i}") for i in range(8)]
        self.assertEqual([j.wait(timeout=10) for j in jobs],
                         [i * i for i in range(8)])
        queue.shutdown()
        self.assertEqual(queue.stats()["completed"], 8)

    def test_deterministic_order_priority_then_fifo(self):
        queue = JobQueue(deterministic=True)
        order = []
        for name, prio in (("a", 1), ("b", 9), ("c", 9), ("d", 1)):
            queue.submit(lambda n=name: order.append(n), name=name,
                         priority=prio)
        queue.drain()
        self.assertEqual(order, ["b", "c", "a", "d"])

    def test_failure_retries_cancel_and_backpressure(self):
        queue = JobQueue(deterministic=True, max_pending=2)
        attempts = []
        def flaky():
            attempts.append(1)
            if len(attempts) < 2:
                raise ValueError("x")
            return 7
        job = queue.submit(flaky, retries=1)
        bad = queue.submit(lambda: (_ for _ in ()).throw(KeyError("k")))
        with self.assertRaises(QueueFull):
            queue.submit(lambda: 1)
        self.assertTrue(queue.cancel(bad.id))
        self.assertFalse(queue.cancel(bad.id))
        queue.drain()
        self.assertEqual(job.wait(), 7)
        self.assertEqual(job.attempts, 2)
        with self.assertRaises(InfraError):
            bad.wait()
        stats = queue.stats()
        self.assertEqual((stats["completed"], stats["cancelled"]), (1, 1))

    def test_failed_job_records_error(self):
        queue = JobQueue(deterministic=True)
        job = queue.submit(lambda: 1 / 0, name="div")
        queue.drain()
        self.assertEqual(job.status, "failed")
        self.assertIn("ZeroDivisionError", job.error)
        with self.assertRaises(InfraError):
            job.wait()

    def test_map(self):
        queue = JobQueue(deterministic=True)
        self.assertEqual(queue.map(lambda x: x + 1, [1, 2, 3]), [2, 3, 4])


class TestResources(unittest.TestCase):
    def test_capacity_never_overcommitted(self):
        mgr = ResourceManager({"cpu": 2, "memory_mb": 100})
        a = mgr.acquire({"cpu": 2, "memory_mb": 60})
        with self.assertRaises(ResourceExhausted):
            mgr.acquire({"cpu": 1}, timeout=0)
        with self.assertRaises(ResourceExhausted):  # never fits at all
            mgr.acquire({"memory_mb": 101})
        with self.assertRaises(InfraError):
            mgr.acquire({"gpu": 1})
        a.release()
        with mgr.hold({"cpu": 1, "memory_mb": 100}):
            self.assertEqual(mgr.stats()["used"], {"cpu": 1, "memory_mb": 100})
        self.assertEqual(mgr.stats()["used"], {"cpu": 0, "memory_mb": 0})
        self.assertEqual(mgr.stats()["peak"]["cpu"], 2)
        with self.assertRaises(InfraError):
            mgr.release(9999)

    def test_waiting_acquire_granted_on_release_fifo(self):
        mgr = ResourceManager({"cpu": 1})
        lease = mgr.acquire({"cpu": 1})
        granted = []
        def waiter(tag):
            with mgr.hold({"cpu": 1}, timeout=5):
                granted.append(tag)
        threads = [threading.Thread(target=waiter, args=(t,))
                   for t in ("first", "second")]
        for t in threads:
            t.start()
            time.sleep(0.05)  # establish queue order
        lease.release()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(granted, ["first", "second"])

    def test_timeout(self):
        mgr = ResourceManager({"cpu": 1})
        mgr.acquire({"cpu": 1})
        t0 = time.monotonic()
        with self.assertRaises(ResourceExhausted):
            mgr.acquire({"cpu": 1}, timeout=0.1)
        self.assertGreaterEqual(time.monotonic() - t0, 0.1)


class TestCache(unittest.TestCase):
    def test_lru_eviction_by_bytes(self):
        cache = CacheManager(max_bytes=60)
        cache.put("a", "x" * 20)
        cache.put("b", "y" * 20)
        self.assertEqual(cache.get("a"), "x" * 20)   # a now most-recent
        cache.put("c", "z" * 20)                     # evicts b (LRU)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), "x" * 20)
        self.assertEqual(cache.stats()["evictions"], 1)
        with self.assertRaises(InfraError):
            cache.put("huge", "q" * 100)

    def test_ttl_expiry_with_virtual_clock(self):
        clock = VirtualClock()
        cache = CacheManager(clock=clock.now)
        cache.put("k", 1, ttl=10)
        clock.advance(9)
        self.assertEqual(cache.get("k"), 1)
        clock.advance(1)
        self.assertIsNone(cache.get("k"))
        self.assertEqual(cache.stats()["expirations"], 1)

    def test_disk_tier_survives_new_manager_and_corruption_is_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            CacheManager(disk_dir=tmp).put("spec", {"seed": 7}, tags=["s"])
            fresh = CacheManager(disk_dir=tmp)
            self.assertEqual(fresh.get("spec"), {"seed": 7})
            self.assertEqual(fresh.stats()["disk_hits"], 1)
            for p in Path(tmp).glob("*.json"):
                p.write_text("{corrupt")
            fresh.clear()
            self.assertIsNone(fresh.get("spec"))

    def test_get_or_compute_stampede_runs_producer_once(self):
        cache = CacheManager()
        calls = []
        def produce():
            time.sleep(0.05)
            calls.append(1)
            return 42
        results = []
        threads = [threading.Thread(
            target=lambda: results.append(cache.get_or_compute("k", produce)))
            for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(results, [42] * 8)
        self.assertEqual(len(calls), 1)

    def test_invalidate_by_tag_prefix_key(self):
        cache = CacheManager()
        cache.put("hdri:a", 1, tags=["hdri"])
        cache.put("hdri:b", 2, tags=["hdri"])
        cache.put("mesh:c", 3, tags=["mesh"])
        self.assertEqual(sorted(cache.invalidate(tag="hdri")),
                         ["hdri:a", "hdri:b"])
        self.assertEqual(cache.invalidate(prefix="mesh:"), ["mesh:c"])
        self.assertEqual(cache.stats()["entries"], 0)


class TestAssets(unittest.TestCase):
    def test_refcount_load_unload_and_library_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "cube.obj").write_text("v 0 0 0\n")
            Path(tmp, "tex.png").write_bytes(b"\x89PNG")
            mgr = AssetManager(root=tmp, cache=CacheManager())
            self.assertGreaterEqual(mgr.stats()["library_assets"], 1)
            with mgr.acquire("cube.obj") as a:
                self.assertFalse(a["placeholder"])
                self.assertEqual(len(a["sha256"]), 64)
                with mgr.acquire("cube.obj") as b:
                    self.assertIs(a, b)              # shared, loaded once
                    self.assertEqual(mgr.stats()["refs"], {"cube.obj": 2})
            stats = mgr.stats()
            self.assertEqual((stats["loads"], stats["unloads"],
                              stats["loaded"]), (1, 1, 0))
            with self.assertRaises(InfraError):
                mgr.release("cube.obj")

    def test_missing_error_vs_placeholder_and_hot_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.txt")
            path.write_text("one")
            mgr = AssetManager(missing="placeholder")
            mgr.register("a", path)
            mgr.register("ghost", Path(tmp, "nope.txt"))
            rec = mgr.acquire_ref("a")
            ghost = mgr.acquire_ref("ghost")
            self.assertTrue(ghost["placeholder"])
            self.assertEqual(mgr.check_reload(), [])
            time.sleep(0.02)
            path.write_text("two-two")
            os.utime(path, (time.time() + 2, time.time() + 2))
            self.assertEqual(mgr.check_reload(), ["a"])
            self.assertEqual(mgr.acquire_ref("a")["data"], b"two-two")
            mgr.release("a"); mgr.release("a"); mgr.release("ghost")
            strict = AssetManager(missing="error")
            strict.register("ghost", Path(tmp, "nope.txt"))
            with self.assertRaises(InfraError):
                strict.acquire_ref("ghost")


class TestPluginEvents(unittest.TestCase):
    def test_priority_once_wildcard_error_isolation_history(self):
        bus = PluginEventBus()
        order = []
        bus.on("job_finished", lambda e: order.append("low"), priority=1)
        bus.on("job_finished", lambda e: order.append("high"), priority=9)
        bus.once("job_finished", lambda e: order.append("once"))
        bus.on("*", lambda e: order.append("wild:" + e["event"]))
        bus.on("job_finished",
               lambda e: (_ for _ in ()).throw(ValueError("boom")))
        out = bus.emit("job_finished", name="f1")
        self.assertEqual(order, ["high", "low", "once", "wild:job_finished"])
        self.assertEqual(sum(1 for r in out["listeners"] if not r["ok"]), 1)
        order.clear()
        bus.emit("job_finished", name="f2")
        self.assertNotIn("once", order)
        self.assertEqual(len(bus.history("job_finished")), 2)
        replayed = []
        self.assertEqual(bus.replay(replayed.append), 2)
        self.assertEqual(bus.stats()["listener_errors"], 2)

    def test_bridges_into_real_plugin_manager(self):
        manager = plugins.PluginManager()
        heard = []
        manager.register_hook("job_finished", lambda rec: heard.append(rec),
                              owner="test-plugin")
        bus = PluginEventBus(manager=manager)
        out = bus.emit("job_finished", name="frame1")
        self.assertEqual(heard[0]["name"], "frame1")
        self.assertEqual(out["plugins"][0]["plugin"], "test-plugin")
        self.assertTrue(out["plugins"][0]["ok"])


class TestLogging(unittest.TestCase):
    def test_json_lines_context_levels_query_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "log.jsonl")
            log = StructuredLogger(level="info", file=path, max_bytes=400)
            self.assertIsNone(log.debug("hidden"))
            with log_context(job=3):
                log.info("job_finished", name="f1", blob=object())
            log.error("job_failed", name="f2")
            lines = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(lines[0]["event"], "job_finished")
            self.assertEqual(lines[0]["job"], 3)          # context merged
            self.assertIn("object", lines[0]["blob"])     # repr'd, no crash
            self.assertEqual(len(log.query(level="error")), 1)
            self.assertEqual(log.stats()["dropped_below_level"], 1)
            for i in range(10):
                log.info("spam", i=i, pad="x" * 50)
            self.assertTrue(path.with_suffix(".jsonl.1").exists())  # rotated

    def test_timer_records_ok_and_failure(self):
        log = StructuredLogger()
        with log.timer("bake"):
            pass
        with self.assertRaises(ValueError):
            with log.timer("bake"):
                raise ValueError("no")
        recs = log.query(event="bake")
        self.assertEqual([r["ok"] for r in recs], [True, False])
        self.assertIn("ms", recs[0])


class TestSandbox(unittest.TestCase):
    def test_compute_inputs_and_error(self):
        box = Sandbox(timeout=5)
        out = box.run("result = a + b", {"a": 2, "b": 3})
        self.assertEqual((out["ok"], out["result"]), (True, 5))
        out = box.run("raise ValueError('bad')")
        self.assertFalse(out["ok"])
        self.assertIn("ValueError: bad", out["error"])

    def test_timeout_kills_and_env_secrets_do_not_leak(self):
        os.environ["ASHEN_TEST_SECRET"] = "s3cret"
        try:
            box = Sandbox(timeout=0.5)
            out = box.run("import time; time.sleep(30)")
            self.assertTrue(out["timeout"])
            self.assertLess(out["seconds"], 5)
            out = box.run("import os; result = os.environ.get("
                          "'ASHEN_TEST_SECRET')", timeout=5)
            self.assertEqual((out["ok"], out["result"]), (True, None))
            out = box.run("import os; result = os.environ.get('PATH')",
                          timeout=5)
            self.assertTrue(out["result"])
        finally:
            del os.environ["ASHEN_TEST_SECRET"]

    def test_memory_limit_enforced(self):
        box = Sandbox(timeout=10, memory_mb=128)
        out = box.run("x = bytearray(512 * 1024 * 1024); result = len(x)")
        self.assertFalse(out["ok"])   # MemoryError / killed, never succeeds


class TestDeterministic(unittest.TestCase):
    def test_verify_and_rng_streams_and_restore(self):
        before = random.random()
        det = DeterministicMode(seed=7)
        verdict = det.verify(lambda: [random.random() for _ in range(3)])
        self.assertTrue(verdict["ok"])
        self.assertEqual(verdict["fingerprints"][0], verdict["fingerprints"][1])
        a = [det.rng("scatter").random() for _ in range(2)]
        b = [DeterministicMode(7).rng("scatter").random() for _ in range(2)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, [det.rng("other").random() for _ in range(2)])
        with DeterministicMode(1):
            inside = random.random()
        with DeterministicMode(1):
            self.assertEqual(random.random(), inside)
        self.assertIsInstance(before, float)

    def test_fingerprint_order_independent(self):
        self.assertEqual(fingerprint({"a": 1, "b": [2]}),
                         fingerprint({"b": [2], "a": 1}))
        self.assertNotEqual(deterministic_id("a", 1), deterministic_id("a", 2))
        self.assertEqual(len(deterministic_id("x")), 16)


class TestFacade(unittest.TestCase):
    def test_wired_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "cube.obj").write_text("v 0 0 0\n")
            infra = Infra(workers=2, pools={"cpu": 1, "memory_mb": 256},
                          cache_dir=str(Path(tmp, "c")), asset_root=tmp,
                          deterministic=True, seed=7,
                          plugin_manager=plugins.PluginManager())
            heard = []
            infra.events.on("job_finished", lambda e: heard.append(e["name"]))
            job = infra.jobs.submit(lambda: 11, name="frame",
                                    needs={"cpu": 1})
            infra.jobs.drain()
            self.assertEqual(job.wait(), 11)
            self.assertEqual(heard, ["frame"])
            self.assertEqual(infra.resources.stats()["used"]["cpu"], 0)
            logs = infra.logger.query(event="job_finished")
            self.assertEqual(logs[0]["job"], job.id)
            stats = infra.stats()
            self.assertEqual(set(stats), {"jobs", "scheduler", "resources",
                                          "cache", "assets", "events",
                                          "logging", "sandbox"})
            infra.shutdown()

    def test_self_test(self):
        result = self_test()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["job_order"], ["high", "mid", "low"])


if __name__ == "__main__":
    unittest.main()
