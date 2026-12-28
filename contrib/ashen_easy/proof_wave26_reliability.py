"""Wave26 EXTRA Phase-5 reliability proof (light subset, no rendering).

Runs the CI-ready runner on a real subset + benchmark + seeded fuzz +
crash recovery + edge inputs, writes proof/wave26_reliability.json and
proof/wave26_benchmark.json, exits nonzero on any failure.

    PYTHONPATH=contrib python -m ashen_easy.proof_wave26_reliability
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ashen_easy.reliability import (  # noqa: E402
    benchmark_report, crash_recovery_report, discover_tests, edge_report,
    fuzz_report, run_regression, write_junit)

HERE = Path(__file__).resolve().parent
SUBSET = ["golden", "scene_graph", "disk_cache", "wave26_reliability"]


def main():
    files = discover_tests(only=SUBSET)
    regression = run_regression(files, timeout=120)
    benchmark = benchmark_report()
    fuzz = fuzz_report(seed=26, cases=300)
    crash = crash_recovery_report()
    edge = edge_report()
    report = {"wave": "26-extra-phase5-reliability",
              "subset": [f.name for f in files],
              "discovered_total_test_files": len(discover_tests()),
              "regression": regression, "benchmark": benchmark,
              "fuzz": fuzz, "crash_recovery": crash, "edge": edge}
    report["ok"] = all(x["ok"] for x in
                       (regression, benchmark, fuzz, crash, edge))
    proof_dir = HERE / "proof"
    proof_dir.mkdir(exist_ok=True)
    (proof_dir / "wave26_reliability.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n")
    (proof_dir / "wave26_benchmark.json").write_text(
        json.dumps(benchmark, indent=2, default=str) + "\n")
    write_junit(regression, proof_dir / "wave26_reliability_junit.xml")
    t = regression["totals"]
    print(f"regression subset: {t['files_passed']}/{t['files']} files, "
          f"{t['tests']} tests, {t['skipped']} skipped, "
          f"{t['crashes']} crashes, {t['timeouts']} timeouts, "
          f"{t['seconds']}s (suite total "
          f"{report['discovered_total_test_files']} files discovered)")
    for name, w in benchmark["workloads"].items():
        print(f"bench {name}: median {w['median_ms']}ms "
              f"p95 {w['p95_ms']}ms peak {w['tracemalloc_peak_kib']}KiB")
    print(f"cold import+check {benchmark['cold_import_and_check_s']}s, "
          f"rss_peak {benchmark['rss_peak_kib']}KiB, "
          f"sizes {benchmark['sizes']}")
    print(f"fuzz seed=26: {fuzz.get('executed')}/{fuzz['cases']} "
          f"{fuzz.get('counts')}")
    print(f"crash recovery: "
          f"{sum(c['ok'] for c in crash['checks'])}/{len(crash['checks'])} "
          f"{[c['name'] for c in crash['checks']]}")
    print(f"edge: {sum(c['ok'] for c in edge['checks'])}/"
          f"{len(edge['checks'])}")
    print(f"proof: {proof_dir / 'wave26_reliability.json'} ok={report['ok']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
