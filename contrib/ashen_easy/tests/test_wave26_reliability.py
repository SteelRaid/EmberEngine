"""Wave26 Phase-5 reliability tests (light: no rendering).

    PYTHONPATH=contrib python -m unittest \
        ashen_easy.tests.test_wave26_reliability -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.reliability import (  # noqa: E402
    bench_call, benchmark_report, compare_baseline, crash_recovery_report,
    discover_tests, edge_report, fuzz_report, run_regression, write_junit)


class TestDiscovery(unittest.TestCase):
    def test_discovers_real_suite_and_filters(self):
        all_files = discover_tests()
        self.assertGreater(len(all_files), 100)  # measured suite, not a stub
        golden = discover_tests(only=["golden"])
        self.assertTrue(golden)
        self.assertTrue(all("golden" in f.stem for f in golden))
        excluded = discover_tests(exclude=["golden"])
        self.assertEqual(len(excluded), len(all_files) - len(golden))

    def test_shards_partition_without_overlap(self):
        total = discover_tests()
        shards = [discover_tests(shard=(i, 4)) for i in range(1, 5)]
        flat = [f.name for s in shards for f in s]
        self.assertEqual(sorted(flat), sorted(f.name for f in total))
        self.assertEqual(len(flat), len(set(flat)))
        with self.assertRaises(ValueError):
            discover_tests(shard=(5, 4))


class TestRunnerIsolation(unittest.TestCase):
    def test_pass_fail_crash_timeout_empty_all_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fixture(name, body):
                p = Path(tmp) / name
                p.write_text(body)
                return p
            files = [
                fixture("test_a_pass.py",
                        "import unittest\nclass T(unittest.TestCase):\n"
                        " def test_ok(self): self.assertTrue(True)\n"
                        "if __name__=='__main__': unittest.main()\n"),
                fixture("test_b_fail.py",
                        "import unittest\nclass T(unittest.TestCase):\n"
                        " def test_bad(self): self.assertEqual(1,2)\n"
                        "if __name__=='__main__': unittest.main()\n"),
                fixture("test_c_crash.py",
                        "import os,unittest\nclass T(unittest.TestCase):\n"
                        " def test_abort(self): os.abort()\n"
                        "if __name__=='__main__': unittest.main()\n"),
                fixture("test_d_hang.py",
                        "import time,unittest\nclass T(unittest.TestCase):\n"
                        " def test_hang(self): time.sleep(30)\n"
                        "if __name__=='__main__': unittest.main()\n"),
                fixture("test_e_empty.py",
                        "import unittest\n"
                        "if __name__=='__main__': unittest.main()\n"),
            ]
            report = run_regression(files, timeout=3)
            status = {r["file"]: r["status"] for r in report["results"]}
            self.assertEqual(status["test_a_pass.py"], "pass")
            self.assertEqual(status["test_b_fail.py"], "fail")
            self.assertEqual(status["test_c_crash.py"], "crash")
            self.assertEqual(status["test_d_hang.py"], "timeout")
            self.assertEqual(status["test_e_empty.py"], "empty")
            self.assertFalse(report["ok"])
            self.assertEqual(report["totals"]["crashes"], 1)
            self.assertEqual(report["totals"]["timeouts"], 1)
            junit = Path(tmp) / "out.xml"
            write_junit(report, junit)
            self.assertIn("<testsuite", junit.read_text())
            json.dumps(report)  # report must stay JSON-serialisable


class TestBenchmark(unittest.TestCase):
    def test_bench_call_measures_time_and_memory(self):
        result = bench_call(lambda: [i * i for i in range(1000)],
                            repeats=5, warmup=1)
        self.assertGreater(result["median_ms"], 0)
        self.assertGreaterEqual(result["p95_ms"], result["min_ms"])
        self.assertGreater(result["rss_peak_kib"], 0)

    def test_benchmark_report_and_baseline_gate(self):
        report = benchmark_report(repeats=3)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["sizes"]["spec_items"], 20)
        self.assertGreater(report["sizes"]["obj_bytes"], 0)
        self.assertGreater(report["sizes"]["glb_bytes"], 0)
        same = compare_baseline(report, report, max_regression_pct=25)
        self.assertTrue(same["ok"])
        slower = json.loads(json.dumps(report))
        for w in slower["workloads"].values():
            w["median_ms"] *= 4
        gate = compare_baseline(slower, report, max_regression_pct=25)
        self.assertFalse(gate["ok"])
        self.assertEqual(len(gate["regressions"]), len(report["workloads"]))


class TestFuzzCrashEdge(unittest.TestCase):
    def test_fuzz_seeded_deterministic_and_clean(self):
        first = fuzz_report(seed=26, cases=90)
        second = fuzz_report(seed=26, cases=90)
        self.assertTrue(first["ok"], first)
        self.assertEqual(first["executed"], 90)
        self.assertEqual(first["counts"], second["counts"])  # seeded
        self.assertEqual(first["counts"]["spec_raised"], 0)
        self.assertGreater(first["counts"]["bytes_raised_clean"], 0)

    def test_crash_recovery_all_paths(self):
        report = crash_recovery_report()
        self.assertTrue(report["ok"], report)
        names = {c["name"] for c in report["checks"]}
        self.assertEqual(names, {
            "producer_crash_raises", "resume_after_crash",
            "corrupt_frame_recomputed", "truncated_frame_recomputed",
            "corrupt_manifest_adopted", "frames_correct_after_recovery",
            "sigkill_mid_bake_resume", "runner_isolates_crash"})

    def test_edge_inputs(self):
        report = edge_report()
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(report["checks"]), 5)


if __name__ == "__main__":
    unittest.main()
