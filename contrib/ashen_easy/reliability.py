"""Phase-5 reliability: regression runner, benchmark harness, crash
recovery and fuzz/edge inputs for EmberEngine (ashen_easy).

CI-ready, stdlib-only (numpy only via the code under test):

    # isolated regression: one subprocess per test file, so a segfault /
    # abort / hang in one file is recorded and the suite continues
    python -m ashen_easy.reliability regression --json out.json \
        --junit out.xml --timeout 120            # all tests/test_*.py
    python -m ashen_easy.reliability regression --only golden,scene_graph
    python -m ashen_easy.reliability regression --shard 1/4   # CI matrix

    # memory/perf benchmark report (JSON) + optional baseline gate
    python -m ashen_easy.reliability bench --json bench.json
    python -m ashen_easy.reliability bench --baseline bench.json \
        --max-regression-pct 25                  # exit 1 if median regresses

    # deterministic seeded fuzz (subprocess-isolated) + crash recovery
    python -m ashen_easy.reliability fuzz --seed 26 --cases 300
    python -m ashen_easy.reliability crash
    python -m ashen_easy.reliability all --json proof.json   # light subset

Exit code is 0 only when everything requested passed. Counts in every
report are measured (parsed from unittest output / actually executed
cases), never assumed. Honest limits: per-file isolation cannot tell
which test inside a crashed file died (unittest -v output tail is kept);
RSS is ru_maxrss (peak, platform units normalised to KiB on Linux);
tracemalloc sees Python allocations only, not Rust/native buffers.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

HERE = Path(__file__).resolve().parent          # contrib/ashen_easy
CONTRIB = HERE.parent                            # contrib/
TESTS_DIR = HERE / "tests"
__all__ = ["discover_tests", "run_regression", "write_junit",
           "bench_call", "benchmark_report", "compare_baseline",
           "fuzz_report", "crash_recovery_report", "main"]


def _env():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("LP_NUM_THREADS", "2")  # llvmpipe oversubscription guard
    pp = [str(CONTRIB), str(CONTRIB.parent / "Ashen Core" / "src")]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    return env


def _rss_kib():
    # ru_maxrss: KiB on Linux, bytes on macOS.
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(v / 1024) if sys.platform == "darwin" else int(v)


# --------------------------------------------------------------------------
# Regression runner (isolated subprocess per file)
# --------------------------------------------------------------------------
def discover_tests(only=None, exclude=None, shard=None, tests_dir=None):
    """Sorted test files, optionally filtered / sharded for CI matrices.

    only/exclude: substrings matched against the file stem.
    shard: (index, total) 1-based; deterministic round-robin by sorted name.
    """
    files = sorted((tests_dir or TESTS_DIR).glob("test_*.py"))
    if only:
        files = [f for f in files if any(s in f.stem for s in only)]
    if exclude:
        files = [f for f in files if not any(s in f.stem for s in exclude)]
    if shard:
        idx, total = shard
        if not (1 <= idx <= total):
            raise ValueError(f"shard {idx}/{total}: index must be 1..{total}")
        files = [f for i, f in enumerate(files) if i % total == idx - 1]
    return files


_RAN = re.compile(r"Ran (\d+) tests? in ([\d.]+)s")
_SKIP = re.compile(r"skipped=(\d+)")
_FAIL = re.compile(r"failures=(\d+)")
_ERR = re.compile(r"errors=(\d+)")


def _run_one(path, timeout):
    path = Path(path)
    if path.parent == TESTS_DIR:
        cmd = [sys.executable, "-m", "unittest", "-v",
               f"ashen_easy.tests.{path.stem}"]
    else:  # arbitrary file (synthetic crash fixtures etc.)
        cmd = [sys.executable, str(path)]
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(CONTRIB), env=_env(),
                              capture_output=True, text=True, timeout=timeout)
        rc, out = proc.returncode, (proc.stdout or "") + (proc.stderr or "")
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        rc, timed_out = None, True
        out = ((exc.stdout or b"").decode(errors="replace")
               if isinstance(exc.stdout, bytes) else (exc.stdout or "")) + \
              ((exc.stderr or b"").decode(errors="replace")
               if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
    seconds = time.perf_counter() - started
    ran = _RAN.search(out)
    tests = int(ran.group(1)) if ran else 0
    skipped = int(_SKIP.search(out).group(1)) if _SKIP.search(out) else 0
    failures = int(_FAIL.search(out).group(1)) if _FAIL.search(out) else 0
    errors = int(_ERR.search(out).group(1)) if _ERR.search(out) else 0
    if timed_out:
        status = "timeout"
    elif rc is not None and rc < 0:
        status = "crash"           # killed by signal (segfault/abort/...)
    elif tests == 0 and ran:
        status = "empty"           # ran nothing (rc=5): never a silent pass
    elif rc == 0 and tests > 0:
        status = "pass"
    else:
        status = "fail"
    return {"file": path.name, "status": status, "returncode": rc,
            "signal": (-rc if rc is not None and rc < 0 else None),
            "tests": tests, "skipped": skipped, "failures": failures,
            "errors": errors, "seconds": round(seconds, 3),
            "tail": out.strip().splitlines()[-15:] if status != "pass" else []}


def run_regression(files, timeout=120, retries=0, fail_fast=False):
    """Run each file isolated; a crash/timeout never stops the suite
    (unless fail_fast). retries re-runs non-pass files (flaky triage);
    a file that passes on retry is reported pass with attempts>1."""
    results = []
    for path in files:
        result = _run_one(path, timeout)
        attempts = 1
        while result["status"] != "pass" and attempts <= retries:
            attempts += 1
            result = _run_one(path, timeout)
        result["attempts"] = attempts
        results.append(result)
        if fail_fast and result["status"] != "pass":
            break
    totals = {"files": len(results),
              "files_passed": sum(r["status"] == "pass" for r in results),
              "tests": sum(r["tests"] for r in results),
              "skipped": sum(r["skipped"] for r in results),
              "failures": sum(r["failures"] for r in results),
              "errors": sum(r["errors"] for r in results),
              "crashes": sum(r["status"] == "crash" for r in results),
              "timeouts": sum(r["status"] == "timeout" for r in results),
              "empty": sum(r["status"] == "empty" for r in results),
              "seconds": round(sum(r["seconds"] for r in results), 3)}
    return {"kind": "regression", "ok": totals["files"] > 0
            and totals["files_passed"] == totals["files"],
            "timeout_per_file_s": timeout, "totals": totals,
            "results": results}


def write_junit(report, path):
    t = report["totals"]
    bad = t["files"] - t["files_passed"]
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<testsuite name="ember-regression" tests="{t["tests"]}" '
             f'failures="{bad}" errors="{t["crashes"] + t["timeouts"]}" '
             f'skipped="{t["skipped"]}" time="{t["seconds"]}">']
    for r in report["results"]:
        lines.append(f'  <testcase classname="{_xml_escape(r["file"])}" '
                     f'name="{_xml_escape(r["file"])}" '
                     f'time="{r["seconds"]}">')
        if r["status"] != "pass":
            tail = _xml_escape("\n".join(r["tail"]))
            tag = "error" if r["status"] in ("crash", "timeout") else "failure"
            lines.append(f'    <{tag} message="{r["status"]} '
                         f'rc={r["returncode"]}">{tail}</{tag}>')
        lines.append("  </testcase>")
    lines.append("</testsuite>")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Memory / perf benchmark harness
# --------------------------------------------------------------------------
def bench_call(fn, repeats=15, warmup=3):
    """Median/p95/min ms + tracemalloc peak + RSS peak delta for fn()."""
    for _ in range(warmup):
        fn()
    gc.collect()
    rss_before = _rss_kib()
    tracemalloc.start()
    samples = []
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    samples.sort()
    return {"repeats": repeats, "median_ms": round(statistics.median(samples), 4),
            "p95_ms": round(samples[min(len(samples) - 1,
                                        int(0.95 * len(samples)))], 4),
            "min_ms": round(samples[0], 4),
            "tracemalloc_peak_kib": round(peak / 1024, 1),
            "rss_peak_kib": _rss_kib(),
            "rss_peak_delta_kib": max(0, _rss_kib() - rss_before)}


def _cube_model():
    from .formats import Model
    v = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    return Model(list(v), list(f), name="cube")


def benchmark_report(repeats=15):
    """Light, deterministic workloads on the real public API. Sizes are
    recorded so a future size change cannot silently fake a speedup."""
    from .golden import check, preview
    from .formats import load_model_bytes, save_model_bytes
    from .mesh_ops import manifold_report, mesh_volume
    from .scene_graph import box_mesh, sphere_mesh
    spec = {"lighting": "sunset", "ground": "sand", "camera": "hero",
            "items": [{"shape": "box", "size": [2, 2, 1],
                       "color": "terracotta"},
                      {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1],
                       "material": "gold"}] * 10}
    sphere = sphere_mesh(radius=1.0, segments=48, rings=32)
    cube = _cube_model()
    obj = save_model_bytes(cube, "obj")
    glb = save_model_bytes(cube, "glb")
    workloads = {
        "golden_check_20items": lambda: check(spec),
        "golden_preview_20items": lambda: preview(spec),
        "sphere_mesh_48x32": lambda: sphere_mesh(radius=1.0, segments=48,
                                                 rings=32),
        "mesh_volume_sphere48x32": lambda: mesh_volume(sphere),
        "manifold_report_sphere48x32": lambda: manifold_report(sphere),
        "box_mesh": lambda: box_mesh(size=(2, 3, 4)),
        "formats_obj_roundtrip_cube": lambda: load_model_bytes(
            save_model_bytes(cube, "obj"), "obj"),
        "formats_glb_roundtrip_cube": lambda: load_model_bytes(
            save_model_bytes(cube, "glb"), "glb"),
    }
    # Fresh-interpreter import cost (what an agent pays per cold start).
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", "import ashen_easy; "
         "assert ashen_easy.check({'items':[{'shape':'box'}]})['ok']"],
        cwd=str(CONTRIB), env=_env(), capture_output=True, text=True,
        timeout=60)
    import_s = time.perf_counter() - t0
    return {"kind": "benchmark", "ok": proc.returncode == 0,
            "platform": platform.platform(), "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            # Load context: medians under a busy swarm/CI neighbour are
            # not comparable to an idle baseline; gate accordingly.
            "loadavg_1_5_15": [round(x, 2) for x in os.getloadavg()]
            if hasattr(os, "getloadavg") else None,
            "sizes": {"spec_items": len(spec["items"]),
                      "sphere_vertices": len(sphere.vertices),
                      "sphere_faces": len(sphere.faces),
                      "obj_bytes": len(obj), "glb_bytes": len(glb)},
            "cold_import_and_check_s": round(import_s, 3),
            "rss_peak_kib": _rss_kib(),
            "workloads": {name: bench_call(fn, repeats=repeats)
                          for name, fn in workloads.items()}}


def compare_baseline(report, baseline, max_regression_pct=25.0):
    """Median-ms gate vs a previous benchmark_report JSON."""
    rows, regressions = {}, []
    for name, cur in report["workloads"].items():
        base = baseline.get("workloads", {}).get(name)
        if not base or not base.get("median_ms"):
            rows[name] = {"status": "no-baseline"}
            continue
        pct = (cur["median_ms"] - base["median_ms"]) / base["median_ms"] * 100
        rows[name] = {"baseline_median_ms": base["median_ms"],
                      "median_ms": cur["median_ms"],
                      "change_pct": round(pct, 1)}
        if pct > max_regression_pct:
            regressions.append(name)
    return {"max_regression_pct": max_regression_pct, "rows": rows,
            "regressions": regressions, "ok": not regressions}


# --------------------------------------------------------------------------
# Fuzz / edge inputs (seeded, subprocess-isolated)
# --------------------------------------------------------------------------
def _fuzz_cases(seed, cases):
    """Yield (kind, payload) deterministic mutations. Kinds: spec dicts
    for golden.check (must never raise), mutated model bytes for
    formats.load_model_bytes (must raise cleanly or return a Model)."""
    rng = random.Random(seed)
    from .formats import save_model_bytes
    seeds = {"obj": save_model_bytes(_cube_model(), "obj"),
             "glb": save_model_bytes(_cube_model(), "glb"),
             "stl": save_model_bytes(_cube_model(), "stl")}
    junk = [None, 42, 3.5, True, "", "{not json", [], {}, [None],
            {"items": None}, {"items": [None]}, {"items": [{"shape": None}]},
            {"items": [{"shape": "sphere", "radius": -1}]},
            {"items": [{"shape": "sphere", "radius": float("nan")}]},
            {"items": [{"shape": "box", "size": [0, 0, 0]}]},
            {"items": [{"shape": "box", "size": "huge"}]},
            {"items": [{"shape": "box", "at": [1e308, 0, 0]}]},
            {"lighting": "midnight", "items": [{"shape": "sphre"}]},
            {"video": {"width": -5, "fps": 0, "move": "spin"}},
            {"items": [{"shape": "box"}] * 500}]
    for i in range(cases):
        mode = i % 3
        if mode == 0:
            yield "spec", junk[rng.randrange(len(junk))]
        elif mode == 1:
            ext = rng.choice(sorted(seeds))
            data = bytearray(seeds[ext])
            for _ in range(rng.randrange(1, 24)):
                if data:
                    data[rng.randrange(len(data))] = rng.randrange(256)
            yield f"bytes:{ext}", bytes(data)
        else:
            ext = rng.choice(sorted(seeds))
            data = seeds[ext]
            yield f"trunc:{ext}", data[:rng.randrange(len(data) + 1)]


def _fuzz_worker(seed, cases):
    """Runs in a subprocess: a native crash here is reported, not fatal."""
    from .golden import check
    from .formats import load_model_bytes
    counts = {"spec_ok": 0, "spec_rejected_clean": 0, "spec_raised": 0,
              "bytes_model": 0, "bytes_empty_model": 0,
              "bytes_raised_clean": 0, "unexpected": 0}
    examples = []
    for kind, payload in _fuzz_cases(seed, cases):
        try:
            if kind == "spec":
                result = check(payload)
                if not isinstance(result, dict) or "ok" not in result:
                    counts["unexpected"] += 1
                    examples.append(f"spec->{type(result).__name__}")
                elif result["ok"]:
                    counts["spec_ok"] += 1
                else:
                    counts["spec_rejected_clean"] += 1
            else:
                model = load_model_bytes(payload, kind.split(":")[1])
                if getattr(model, "vertex_count", 0) > 0:
                    counts["bytes_model"] += 1
                else:
                    counts["bytes_empty_model"] += 1
        except Exception as exc:  # clean rejection is the contract
            key = "spec_raised" if kind == "spec" else "bytes_raised_clean"
            counts[key] += 1
            if kind == "spec" and len(examples) < 5:
                examples.append(f"spec raised {type(exc).__name__}: {exc}")
    print(json.dumps({"counts": counts, "examples": examples}))


def fuzz_report(seed=26, cases=300, timeout=120):
    cmd = [sys.executable, "-m", "ashen_easy.reliability", "_fuzz_worker",
           "--seed", str(seed), "--cases", str(cases)]
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(CONTRIB), env=_env(),
                              capture_output=True, text=True, timeout=timeout)
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return {"kind": "fuzz", "ok": False, "seed": seed, "cases": cases,
                "status": "timeout", "seconds": round(
                    time.perf_counter() - started, 3)}
    seconds = round(time.perf_counter() - started, 3)
    if rc != 0:
        return {"kind": "fuzz", "ok": False, "seed": seed, "cases": cases,
                "status": "crash" if rc < 0 else "error", "returncode": rc,
                "seconds": seconds, "tail": (out + err).strip()
                .splitlines()[-10:]}
    data = json.loads(out.strip().splitlines()[-1])
    counts = data["counts"]
    executed = sum(counts.values())
    # check() must never raise; loaders must never return non-Model junk.
    ok = (executed == cases and counts["spec_raised"] == 0
          and counts["unexpected"] == 0)
    return {"kind": "fuzz", "ok": ok, "seed": seed, "cases": cases,
            "executed": executed, "counts": counts,
            "examples": data["examples"], "seconds": seconds}


def edge_report():
    """Hand-picked numeric/degenerate edges on mesh constructors/ops."""
    from .mesh_ops import mesh_volume
    from .scene_graph import box_mesh, sphere_mesh
    checks = []

    def expect_raise(name, fn):
        try:
            fn()
            checks.append({"name": name, "ok": False, "detail": "no raise"})
        except Exception as exc:
            checks.append({"name": name, "ok": True,
                           "detail": type(exc).__name__})

    expect_raise("box_zero_size", lambda: box_mesh(size=(0, 1, 1)))
    expect_raise("box_negative_size", lambda: box_mesh(size=(-1, 1, 1)))
    expect_raise("sphere_zero_radius", lambda: sphere_mesh(radius=0))
    expect_raise("sphere_too_few_segments",
                 lambda: sphere_mesh(radius=1, segments=2))
    vol = mesh_volume(box_mesh(size=(2, 3, 4)))
    checks.append({"name": "box_volume_2x3x4_eq_24",
                   "ok": abs(vol - 24.0) < 1e-9, "detail": vol})
    return {"kind": "edge", "ok": all(c["ok"] for c in checks),
            "checks": checks}


# --------------------------------------------------------------------------
# Crash recovery (BakeCache resume + runner isolation)
# --------------------------------------------------------------------------
def crash_recovery_report():
    from .disk_cache import BakeCache
    checks = []

    def record(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    with tempfile.TemporaryDirectory(prefix="ember-crash-") as tmp:
        total = 6
        producer = lambda i: {"frame": i, "v": i * i}  # noqa: E731

        # 1. producer dies mid-bake -> resume computes only the rest
        cache = BakeCache(tmp, spec={"seed": 26}, name="die")
        def dying(i):
            if i == 3:
                raise RuntimeError("simulated crash at frame 3")
            return producer(i)
        try:
            cache.resume_bake(total, dying)
            record("producer_crash_raises", False, "no raise")
        except RuntimeError:
            record("producer_crash_raises", True, "RuntimeError at frame 3")
        stats = BakeCache(tmp, spec={"seed": 26}, name="die") \
            .resume_bake(total, producer)
        record("resume_after_crash", stats["computed"] == 3
               and stats["reused"] == 3, stats)

        # 2. corrupted frame bytes -> only that frame recomputed
        cache = BakeCache(tmp, spec={"seed": 26}, name="die")
        cache.frame_path(2).write_bytes(b'{"frame": 2, "v": 999}')
        stats = BakeCache(tmp, spec={"seed": 26}, name="die") \
            .resume_bake(total, producer)
        record("corrupt_frame_recomputed", stats["computed"] == 1
               and stats["reused"] == 5, stats)

        # 3. truncated (half-written) frame -> checksum catches it
        cache = BakeCache(tmp, spec={"seed": 26}, name="die")
        raw = cache.frame_path(4).read_bytes()
        cache.frame_path(4).write_bytes(raw[:len(raw) // 2])
        stats = BakeCache(tmp, spec={"seed": 26}, name="die") \
            .resume_bake(total, producer)
        record("truncated_frame_recomputed", stats["computed"] == 1
               and stats["reused"] == 5, stats)

        # 4. corrupt manifest -> frames adopted, nothing recomputed
        cache = BakeCache(tmp, spec={"seed": 26}, name="die")
        (cache.dir / "manifest.json").write_text("{corrupt")
        stats = BakeCache(tmp, spec={"seed": 26}, name="die") \
            .resume_bake(total, producer)
        record("corrupt_manifest_adopted", stats["computed"] == 0
               and stats["reused"] == total, stats)
        frames = BakeCache(tmp, spec={"seed": 26}, name="die") \
            .load_frames(total)
        record("frames_correct_after_recovery",
               frames == [producer(i) for i in range(total)], frames)

        # 5. real SIGKILL mid-bake in a child process -> parent resumes
        child = (
            "import sys, time; sys.path.insert(0, %r)\n"
            "from ashen_easy.disk_cache import BakeCache\n"
            "c = BakeCache(%r, spec={'seed': 7}, name='kill')\n"
            "def prod(i):\n"
            "    if i == 2: time.sleep(30)\n"
            "    return {'frame': i}\n"
            "c.resume_bake(5, prod)\n" % (str(CONTRIB), tmp))
        proc = subprocess.Popen([sys.executable, "-c", child], env=_env(),
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        deadline = time.time() + 20
        cache = BakeCache(tmp, spec={"seed": 7}, name="kill")
        while time.time() < deadline and len(cache.cached_indices()) < 2:
            time.sleep(0.05)
            cache = BakeCache(tmp, spec={"seed": 7}, name="kill")
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)
        stats = BakeCache(tmp, spec={"seed": 7}, name="kill") \
            .resume_bake(5, lambda i: {"frame": i})
        record("sigkill_mid_bake_resume", stats["reused"] == 2
               and stats["computed"] == 3, stats)

        # 6. regression runner isolates a hard crash (os.abort) and
        #    still runs the next file
        crash_file = Path(tmp) / "test_zz_crash_fixture.py"
        crash_file.write_text(
            "import os, unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_abort(self): os.abort()\n"
            "if __name__ == '__main__': unittest.main()\n")
        pass_file = Path(tmp) / "test_zz_pass_fixture.py"
        pass_file.write_text(
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_ok(self): self.assertEqual(1, 1)\n"
            "if __name__ == '__main__': unittest.main()\n")
        report = run_regression([crash_file, pass_file], timeout=30)
        by_name = {r["file"]: r["status"] for r in report["results"]}
        record("runner_isolates_crash",
               by_name.get(crash_file.name) == "crash"
               and by_name.get(pass_file.name) == "pass"
               and report["totals"]["crashes"] == 1, by_name)
    return {"kind": "crash_recovery", "ok": all(c["ok"] for c in checks),
            "checks": checks}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _split(value):
    return [s.strip() for s in value.split(",") if s.strip()] if value else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    reg = sub.add_parser("regression")
    reg.add_argument("--only", default=None, help="comma substrings")
    reg.add_argument("--exclude", default=None)
    reg.add_argument("--shard", default=None, help="e.g. 1/4")
    reg.add_argument("--timeout", type=float, default=120)
    reg.add_argument("--retries", type=int, default=0)
    reg.add_argument("--fail-fast", action="store_true")
    reg.add_argument("--json", default=None)
    reg.add_argument("--junit", default=None)
    bench = sub.add_parser("bench")
    bench.add_argument("--repeats", type=int, default=15)
    bench.add_argument("--baseline", default=None)
    bench.add_argument("--max-regression-pct", type=float, default=25.0)
    bench.add_argument("--json", default=None)
    fuzz = sub.add_parser("fuzz")
    fuzz.add_argument("--seed", type=int, default=26)
    fuzz.add_argument("--cases", type=int, default=300)
    fuzz.add_argument("--json", default=None)
    crash = sub.add_parser("crash")
    crash.add_argument("--json", default=None)
    allp = sub.add_parser("all", help="light subset: regression+bench+"
                                      "fuzz+crash+edge")
    allp.add_argument("--only", default="golden,scene_graph,disk_cache,"
                                         "wave26_reliability")
    allp.add_argument("--timeout", type=float, default=120)
    allp.add_argument("--seed", type=int, default=26)
    allp.add_argument("--cases", type=int, default=300)
    allp.add_argument("--json", default=None)
    allp.add_argument("--junit", default=None)
    worker = sub.add_parser("_fuzz_worker")
    worker.add_argument("--seed", type=int, default=26)
    worker.add_argument("--cases", type=int, default=300)
    args = parser.parse_args(argv)

    if args.cmd == "_fuzz_worker":
        _fuzz_worker(args.seed, args.cases)
        return 0
    if args.cmd == "regression":
        shard = None
        if args.shard:
            a, b = args.shard.split("/")
            shard = (int(a), int(b))
        files = discover_tests(_split(args.only), _split(args.exclude), shard)
        report = run_regression(files, timeout=args.timeout,
                                retries=args.retries,
                                fail_fast=args.fail_fast)
        if args.junit:
            write_junit(report, args.junit)
        print(f"regression: {report['totals']['files_passed']}/"
              f"{report['totals']['files']} files, "
              f"{report['totals']['tests']} tests, "
              f"{report['totals']['skipped']} skipped, "
              f"{report['totals']['crashes']} crashes, "
              f"{report['totals']['timeouts']} timeouts "
              f"in {report['totals']['seconds']}s")
        for r in report["results"]:
            if r["status"] != "pass":
                print(f"  {r['status'].upper()} {r['file']} "
                      f"rc={r['returncode']}")
    elif args.cmd == "bench":
        report = benchmark_report(repeats=args.repeats)
        if args.baseline:
            baseline = json.loads(Path(args.baseline).read_text())
            report["baseline_gate"] = compare_baseline(
                report, baseline, args.max_regression_pct)
            report["ok"] = report["ok"] and report["baseline_gate"]["ok"]
        for name, w in report["workloads"].items():
            print(f"bench {name}: median {w['median_ms']}ms "
                  f"p95 {w['p95_ms']}ms peak {w['tracemalloc_peak_kib']}KiB")
        print(f"cold import+check {report['cold_import_and_check_s']}s "
              f"rss_peak {report['rss_peak_kib']}KiB")
    elif args.cmd == "fuzz":
        report = fuzz_report(args.seed, args.cases)
        print(f"fuzz seed={args.seed}: {report.get('executed', 0)}/"
              f"{args.cases} executed {report.get('counts', report)}")
    elif args.cmd == "crash":
        report = crash_recovery_report()
        for c in report["checks"]:
            print(f"crash {'PASS' if c['ok'] else 'FAIL'} {c['name']}")
    else:  # all
        files = discover_tests(_split(args.only))
        regression = run_regression(files, timeout=args.timeout)
        if args.junit:
            write_junit(regression, args.junit)
        report = {"kind": "reliability_all",
                  "regression": regression,
                  "benchmark": benchmark_report(),
                  "fuzz": fuzz_report(args.seed, args.cases),
                  "crash_recovery": crash_recovery_report(),
                  "edge": edge_report()}
        report["ok"] = all(report[k]["ok"] for k in
                           ("regression", "benchmark", "fuzz",
                            "crash_recovery", "edge"))
        print(f"all: regression {regression['totals']['files_passed']}/"
              f"{regression['totals']['files']} files "
              f"({regression['totals']['tests']} tests), "
              f"fuzz {report['fuzz'].get('executed')}/{args.cases}, "
              f"crash {sum(c['ok'] for c in report['crash_recovery']['checks'])}"
              f"/{len(report['crash_recovery']['checks'])}, "
              f"edge {sum(c['ok'] for c in report['edge']['checks'])}"
              f"/{len(report['edge']['checks'])} -> ok={report['ok']}")
    if getattr(args, "json", None):
        Path(args.json).write_text(json.dumps(report, indent=2,
                                              default=str) + "\n")
        print(f"JSON: {args.json}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
