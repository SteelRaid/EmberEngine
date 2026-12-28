"""Wave27 AREA20 EasyAPI: plain-English builder, speed rows, RAM
measurement, platform probes, install script, one-call film (tiny),
real-footage tracking API (synthetic shift unit; real clip in proof).
Run: PYTHONPATH=contrib python -m unittest \
  contrib.ashen_easy.tests.test_wave27_easyapi_a20"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))
from ashen_easy import benchmark as B
from ashen_easy import golden
from ashen_easy.wave27_easyapi import (
    build_from_english, cg_lock_overlay, clear_memory_caches,
    english_vocabulary, film_one_call, headless_render, idle_ram_report,
    install_script, is_debian13, measure_ram, parse_plain_english,
    peak_ram_mb, platform_report, ram_median_max, scene_ram_budget,
    track_real_footage, write_install_script)


class TestPlainEnglish(unittest.TestCase):
    def test_stack_count_lighting_move(self):
        spec = parse_plain_english(
            "a big gold sphere on a terracotta box at sunset, "
            "two stone columns, camera orbits for 3 seconds")
        self.assertEqual(spec["lighting"], "sunset")
        self.assertEqual(spec["film"], {"move": "orbit", "seconds": 3.0})
        shapes = [i["shape"] for i in spec["items"]]
        self.assertEqual(shapes, ["sphere", "box", "column", "column"])
        sphere, box = spec["items"][0], spec["items"][1]
        self.assertEqual(sphere["material"], "gold")
        self.assertEqual(sphere["at"][2], box["size"][2])  # sits on box
        self.assertEqual(sphere["at"][:2], box["at"][:2])
        clean = {k: v for k, v in spec.items() if not k.startswith("_")}
        self.assertTrue(golden.check(clean)["ok"])

    def test_positions_shot_ground_aliases(self):
        spec = parse_plain_english(
            "small red cone left and blue cylinder right in the morning, "
            "close up, push in")
        self.assertEqual(spec["items"][0]["at"][0], -2.4)
        self.assertEqual(spec["items"][1]["at"][0], 2.4)
        self.assertEqual(spec["film"]["shot"], "close_up")
        spec2 = parse_plain_english("a wooden vase on sand ground, overcast")
        self.assertEqual(spec2["items"][0]["material"], "wood")
        self.assertEqual(spec2["ground"], "sand")

    def test_build_and_errors(self):
        scene, camera, spec = build_from_english(
            "a gold sphere on a box at sunset, two stone columns")
        self.assertGreaterEqual(len(scene.objects), 5)  # +ground
        with self.assertRaises(ValueError):
            parse_plain_english("make something nice")
        with self.assertRaises(ValueError):
            parse_plain_english("")
        self.assertIn("sphere", english_vocabulary()["shapes"])


class TestSpeedRows(unittest.TestCase):
    def test_fast_matches_naive_and_packing_shape(self):
        scene, _ = golden.make_scene({"items": [
            {"shape": "sphere", "radius": 0.7},
            {"shape": "box", "at": [2, 0, 0]}]})
        result = B.benchmark_packing(scene, repeats=3)
        self.assertEqual(result["max_abs_diff_vs_naive"]["vertices"], 0.0)
        for key in ("scene", "naive", "fast_nocache", "fast_cached",
                    "cache"):
            self.assertIn(key, result)
        self.assertIn("speedup_vs_naive_median", result["fast_cached"])

    def test_time_call_stats_and_pixel_identical(self):
        stats = B.time_call(lambda: sum(range(1000)), repeats=4, warmup=1)
        self.assertEqual(len(stats["samples_ms"]), 4)
        self.assertLessEqual(stats["min_ms"], stats["median_ms"])
        import numpy as np
        a = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        self.assertTrue(B.pixel_identical(a, a.copy()))
        self.assertFalse(B.pixel_identical(a, a + 1))
        self.assertEqual(B.pixel_diff(a, a + 1)["pixels_differing"], 16)
        with self.assertRaises(ValueError):
            B.pixel_identical(a, np.zeros((2, 2, 3), dtype=np.uint8))


class TestRamRows(unittest.TestCase):
    def test_peak_and_measure(self):
        self.assertGreater(peak_ram_mb(), 0)
        result, report = measure_ram(lambda: [0] * 100000)
        self.assertEqual(len(result), 100000)
        self.assertGreaterEqual(report["peak_mb"], report["rss_after_mb"]
                                - 1.0)

    def test_median_max_fresh_processes(self):
        report = ram_median_max("pass", runs=3)
        self.assertEqual(len(report["samples_peak_mb"]), 3)
        self.assertLessEqual(report["min_peak_mb"],
                             report["median_peak_mb"])
        self.assertLessEqual(report["median_peak_mb"],
                             report["max_peak_mb"])

    def test_idle_target_and_scene_budget_and_clear(self):
        idle = idle_ram_report(runs=2)
        self.assertIn("meets_target", idle)
        self.assertGreater(idle["bare_python"]["median_peak_mb"], 0)
        budget = scene_ram_budget({"items": [{"shape": "sphere"}]},
                                  budget_mb=4096)
        self.assertTrue(budget["within_budget"])
        self.assertGreaterEqual(budget["objects"], 1)
        cleared = clear_memory_caches()
        self.assertIn("freed_mb", cleared)
        self.assertGreaterEqual(cleared["gc_collected"], 0)


class TestPlatformRows(unittest.TestCase):
    def test_platform_report_honest(self):
        report = platform_report()
        self.assertEqual(report["is_debian13"],
                         is_debian13(report["os_release"]))
        self.assertFalse(is_debian13({"ID": "ubuntu",
                                      "VERSION_ID": "24.04"}))
        self.assertTrue(is_debian13({"ID": "debian",
                                     "VERSION_ID": "13"}))

    def test_headless_render_no_display(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "headless.png")
            old = os.environ.pop("DISPLAY", None)
            try:
                report = headless_render(out, 160, 90)
            finally:
                if old is not None:
                    os.environ["DISPLAY"] = old
            self.assertTrue(os.path.getsize(out) > 0)
            self.assertGreater(report["nonblack_pct"], 50)

    def test_install_script_check_mode(self):
        self.assertIn("--check", install_script())
        with tempfile.TemporaryDirectory() as td:
            path = write_install_script(os.path.join(td, "install.sh"))
            proc = subprocess.run(["sh", path, "--check"],
                                  capture_output=True, text=True,
                                  timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("check only", proc.stdout)


class TestOneCallAndTracking(unittest.TestCase):
    def test_film_one_call_tiny_all_systems(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "film.mp4")
            report = film_one_call(
                "a gold sphere at sunset, camera orbits", out,
                seconds=0.5, fps=8, width=160, height=90)
            self.assertTrue(report["ok"])
            self.assertEqual(report["frames"], 4)
            self.assertGreater(os.path.getsize(out), 0)
            self.assertGreater(report["systems"]["scatter_instances"], 0)
            self.assertTrue(report["systems"]["cloth_flag"])
            self.assertGreater(report["systems"]["particles_motes"], 0)
            self.assertTrue(os.path.exists(
                report["systems"]["audio_wav"]))
            with self.assertRaises(ValueError):
                film_one_call("gold sphere", out, systems={"nope": True})

    def test_track_and_cg_lock_shifted_texture(self):
        import numpy as np
        rng = np.random.default_rng(3)
        base = rng.integers(0, 255, size=(90, 160, 3), dtype=np.uint8)
        frames = [np.roll(base, shift, axis=1) for shift in (0, 2, 4, 6)]
        quad = [(30, 20), (110, 20), (110, 70), (30, 70)]
        report = track_real_footage(frames, quad, max_features=40)
        self.assertGreaterEqual(report["tracked"], 3)
        last = report["corners"][-1]
        self.assertAlmostEqual(last[0][0] - quad[0][0], 6, delta=2.5)
        overlay = cg_lock_overlay(frames, report["corners"])
        self.assertEqual(len(overlay), 4)
        self.assertFalse(np.array_equal(overlay[-1], frames[-1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
