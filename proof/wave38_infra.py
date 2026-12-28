"""Wave38 INFRA proof: WAVE37 bugs 1-4 reproduced-then-fixed + E2E
queue/scheduler/plugin/cache/sandbox/deterministic-hash. Writes
proof/wave38_infra.json, exits nonzero on failure.
    PYTHONPATH=contrib python -m ashen_easy.proof.wave38_infra
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import plugins  # noqa: E402
from ashen_easy.infra import (  # noqa: E402
    CacheManager, DeterministicMode, Infra, JobQueue, PluginEventBus,
    Sandbox, Scheduler, VirtualClock, fingerprint, self_test)

HERE = Path(__file__).resolve().parent


def main():
    m, checks = {}, {}

    class Bad:
        def emit(self, e, r):
            raise RuntimeError("plugin boom")
    bus = PluginEventBus(manager=Bad())
    q = JobQueue(workers=1, events=bus)
    checks["bug1_job_survives_raising_plugin"] = (
        q.submit(lambda: 42).wait(timeout=5) == 42
        and q.submit(lambda: 7).wait(timeout=5) == 7)
    q.shutdown()
    m["plugin_errors"] = bus.stats()["plugin_errors"]

    with tempfile.TemporaryDirectory() as td:
        vc = VirtualClock()
        CacheManager(disk_dir=td, clock=vc).put("a:1", 1, tags=["t"], ttl=10)
        cold = CacheManager(disk_dir=td, clock=vc)
        removed = cold.invalidate(tag="t")
        checks["bug2_cold_tag_invalidate_disk"] = (
            removed == ["a:1"] and cold.get("a:1") is None)
        CacheManager(disk_dir=td, clock=vc).put("b:1", 3, ttl=10)
        vc.advance(11)
        checks["bug2_disk_ttl_expires"] = (
            CacheManager(disk_dir=td, clock=vc).get("b:1") is None)

    for mode in ("deterministic", "threaded"):
        q = JobQueue(deterministic=(mode == "deterministic"), workers=2)
        s, ran = Scheduler(clock=VirtualClock(), jobs=q), []
        s.add("dep", lambda: 1 / 0)
        s.add("child", lambda: ran.append(1), depends_on=("dep",))
        recs = {r["name"]: r for r in s.run_due()}
        q.shutdown()
        checks[f"bug3_dep_blocks_child_{mode}"] = (
            ran == [] and recs["child"].get("skipped") is True)
    vc = VirtualClock(); s = Scheduler(clock=vc)
    s.add("tick", lambda: 1, every=10, delay=10); vc.advance(25); s.run_due()
    checks["bug3_interval_from_slot"] = s._tasks["tick"].next_run == 30.0
    m["interval_next_run"] = s._tasks["tick"].next_run

    q = JobQueue(deterministic=True); job = q.submit(lambda: 7)
    q.shutdown(wait=True)
    checks["bug4_det_shutdown_drains"] = job.wait(timeout=1) == 7
    q = JobQueue(deterministic=True); job = q.submit(lambda: 7)
    q.shutdown(wait=False)
    checks["bug4_det_shutdown_nowait_cancels"] = job.status == "cancelled"

    # E2E: facade + real plugin manager + cache stampede + sandbox + hash
    heard = []
    mgr = plugins.PluginManager()
    mgr.register_hook("job_finished", lambda r: heard.append(r["name"]))
    with tempfile.TemporaryDirectory() as td:
        infra = Infra(workers=2, cache_dir=td, plugin_manager=mgr)
        order = []
        for name, prio in (("low", 1), ("high", 9), ("mid", 5)):
            infra.jobs.submit(lambda n=name: order.append(n) or n,
                              name=name, priority=prio)
        infra.jobs.drain()
        computes = []
        for _ in range(3):
            infra.cache.get_or_compute(
                "k", lambda: computes.append(1) or {"v": 42}, tags=["t"])
        sb = infra.sandbox.run("result=sum(range(n))", {"n": 100})
        infra.shutdown()
    checks["e2e_plugin_heard_jobs"] = sorted(heard) == ["high", "low", "mid"]
    checks["e2e_cache_compute_once"] = len(computes) == 1
    checks["e2e_sandbox"] = sb["ok"] and sb["result"] == 4950
    m["job_order_threaded"] = order

    det = DeterministicMode(seed=7).verify(
        lambda: fingerprint({"b": [3, 1], "a": {2, 1}}), runs=3)
    # cross-process hash via sandbox (PYTHONHASHSEED=0 pinned there)
    code = ("import hashlib,json;"
            "result=hashlib.sha256(json.dumps({'b':[3,1],'a':[1,2]},"
            "sort_keys=True,separators=(',',':')).encode()).hexdigest()")
    sb_hash = Sandbox(timeout=5).run(code)["result"]
    local = fingerprint({"b": [3, 1], "a": [1, 2]})
    checks["deterministic_repeat_hash"] = det["ok"]
    checks["deterministic_cross_process_hash"] = sb_hash == local
    m["fingerprint"] = local
    checks["self_test"] = self_test()["ok"]

    t0 = time.perf_counter()
    q = JobQueue(deterministic=True, max_pending=5000)
    for i in range(2000):
        q.submit(lambda i=i: i + 1, priority=i % 5)
    q.drain(); q.shutdown()
    m["det_2000_jobs_s"] = round(time.perf_counter() - t0, 4)

    m["checks"] = checks
    m["ok"] = all(checks.values())
    (HERE / "wave38_infra.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m, indent=2))
    return 0 if m["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
