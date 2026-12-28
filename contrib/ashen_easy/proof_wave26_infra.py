"""Wave26 INFRA proof: scheduler, job queue, resource manager, cache
manager, asset manager, plugin events, structured logging, sandbox,
deterministic mode -- wired end-to-end + light exact metrics.

    PYTHONPATH=contrib python -m ashen_easy.proof_wave26_infra
Writes proof/wave26_infra.json, exits nonzero on any failure.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ashen_easy.infra import (  # noqa: E402
    CacheManager, Infra, JobQueue, Scheduler, StructuredLogger,
    VirtualClock, self_test)

HERE = Path(__file__).resolve().parent


def bench(fn, label):
    t0 = time.perf_counter()
    result = fn()
    return label, round(time.perf_counter() - t0, 4), result


def main():
    metrics = {}
    wired = self_test()
    metrics["wired_self_test"] = {k: v for k, v in wired.items()
                                  if k != "stats"}
    metrics["wired_stats"] = wired["stats"]

    def jobs_bench():
        q = JobQueue(deterministic=True, max_pending=5000)
        for i in range(2000):
            q.submit(lambda i=i: i + 1, name=f"j{i}", priority=i % 5)
        return len(q.drain())
    label, secs, n = bench(jobs_bench, "jobs")
    metrics["jobs_2000_deterministic"] = {
        "seconds": secs, "jobs": n, "jobs_per_sec": round(n / secs)}

    def threaded_bench():
        q = JobQueue(workers=4)
        jobs = [q.submit(lambda i=i: i * 2) for i in range(400)]
        out = [j.wait(timeout=30) for j in jobs]
        q.shutdown()
        return out == [i * 2 for i in range(400)]
    label, secs, ok = bench(threaded_bench, "threaded")
    metrics["jobs_400_threaded_4w"] = {"seconds": secs, "all_correct": ok}

    def cache_bench():
        c = CacheManager(max_bytes=8 * 1024 * 1024)
        for i in range(5000):
            c.put(f"k{i}", {"i": i})
        hits = sum(1 for i in range(5000) if c.get(f"k{i}") is not None)
        return hits, c.stats()
    label, secs, (hits, cstats) = bench(cache_bench, "cache")
    metrics["cache_5000_put_get"] = {"seconds": secs, "hits": hits,
                                     "stats": cstats}

    def sched_bench():
        clock = VirtualClock()
        s = Scheduler(clock=clock)
        for i in range(1000):
            s.add(f"t{i}", lambda: 1, every=10,
                  depends_on=(f"t{i-1}",) if i else ())
        clock.advance(10)
        return len(s.run_due())
    label, secs, fired = bench(sched_bench, "sched")
    metrics["scheduler_1000_chained"] = {"seconds": secs, "fired": fired}

    def log_bench():
        log = StructuredLogger(max_records=10000)
        for i in range(5000):
            log.info("bench", i=i)
        return log.stats()
    label, secs, lstats = bench(log_bench, "log")
    metrics["logging_5000_records"] = {"seconds": secs, "stats": lstats}

    with tempfile.TemporaryDirectory() as tmp:
        infra = Infra(deterministic=True, cache_dir=tmp)
        metrics["sandbox"] = infra.sandbox.run(
            "result = sum(range(n))", {"n": 1000})
        metrics["sandbox_timeout"] = infra.sandbox.run(
            "import time; time.sleep(30)", timeout=0.5)
        metrics["sandbox_env_scrubbed"] = infra.sandbox.run(
            "import os; result = sorted(os.environ)")
        infra.shutdown()

    checks = {
        "wired_self_test_ok": wired["ok"],
        "jobs_2000_all_drained": metrics["jobs_2000_deterministic"]["jobs"] == 2000,
        "threaded_all_correct": ok,
        "cache_5000_hits": hits == 5000,
        "scheduler_1000_fired": fired == 1000,
        "sandbox_result_499500": metrics["sandbox"]["result"] == 499500,
        "sandbox_timeout_killed": metrics["sandbox_timeout"]["timeout"] is True,
        "sandbox_env_allowlist_only":
            metrics["sandbox_env_scrubbed"]["result"] ==
            ["LC_ALL", "PATH", "PYTHONHASHSEED"],
        "deterministic_fingerprints_match":
            wired["deterministic"]["ok"],
        "cache_compute_once": wired["cache_computes"] == 1,
        "job_priority_order": wired["job_order"] == ["high", "mid", "low"],
    }
    report = {"wave": "26-infra", "checks": checks,
              "ok": all(checks.values()), "metrics": metrics,
              "module_lines": len((HERE / "infra.py").read_text().splitlines())}
    proof_dir = HERE / "proof"
    proof_dir.mkdir(exist_ok=True)
    (proof_dir / "wave26_infra.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n")
    print(f"wave26_infra ok={report['ok']} checks="
          f"{sum(checks.values())}/{len(checks)} "
          f"module_lines={report['module_lines']}")
    print(f"jobs2000 det {metrics['jobs_2000_deterministic']['seconds']}s "
          f"({metrics['jobs_2000_deterministic']['jobs_per_sec']}/s); "
          f"jobs400 threaded {metrics['jobs_400_threaded_4w']['seconds']}s; "
          f"cache5000 {metrics['cache_5000_put_get']['seconds']}s; "
          f"sched1000 {metrics['scheduler_1000_chained']['seconds']}s; "
          f"log5000 {metrics['logging_5000_records']['seconds']}s; "
          f"sandbox {metrics['sandbox']['seconds']}s "
          f"timeout_kill {metrics['sandbox_timeout']['seconds']}s")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
