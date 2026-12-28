"""Wave26 AI-native tests: agent memory, frame metrics, self-correction.

Classical CV only -- no vision model is claimed or used. Synthetic
frames have hand-computable exact metrics; the auto-fix renderer is a
labelled test double mapping lighting preset -> frame brightness.

    PYTHONPATH=contrib python -m unittest \
        ashen_easy.tests.test_wave26_ai_memory -v
"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.ai_native import (  # noqa: E402
    AgentMemory, MemoryError_, analyze_frame, auto_fix_loop,
    compare_frames, compare_to_target, diagnose, repair_spec)


def frame(w=40, h=30, bg=(255, 255, 255), rect=None, color=(192, 57, 43)):
    rows = [[bg] * w for _ in range(h)]
    if rect:
        x0, y0, x1, y1 = rect
        for y in range(y0, y1):
            for x in range(x0, x1):
                rows[y][x] = color
    return rows


class TestMemory(unittest.TestCase):
    def test_persistence_roundtrip_and_supersede(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mem.json"
            ticks = [1000.0]
            def clock():
                ticks[0] += 1.0
                return ticks[0]
            mem = AgentMemory(path, project="hero", clock=clock)
            mem.remember_fact("hero_color", "red", source="user")
            mem.remember_fact("hero_color", "gold", source="user")
            mem.record_episode("render", "gold sphere too dark",
                               tags=["hero"], outcome="retry")
            mem.remember_decision("lighting", "sunset", "warm look")
            mem.record_lesson("too_dark", {"action": "lighting", "to": "noon"})
            again = AgentMemory(path)  # fresh object, same file
            self.assertEqual(again.project, "hero")
            self.assertEqual(again.recall_fact("hero_color"), "gold")
            self.assertEqual(again.data["fact_history"][0]["value"], "red")
            self.assertEqual(again.stats()["episodes"], 1)
            self.assertEqual(again.lessons_for("too_dark")[0]["fix"]["to"],
                             "noon")
            self.assertFalse(Path(str(path) + ".tmp").exists())  # atomic

    def test_recall_ranking_and_context_budget(self):
        mem = AgentMemory(project="p")
        mem.record_episode("render", "gold sphere sunset hero shot")
        mem.record_episode("render", "blue box noon")
        mem.remember_fact("hero", "gold sphere")
        hits = mem.recall("gold sphere hero")
        self.assertGreaterEqual(hits[0]["score"], hits[-1]["score"])
        self.assertTrue(any(h["kind"] == "fact" for h in hits))
        self.assertEqual(mem.recall("zzzqqq"), [])
        pack = mem.context_pack("gold", budget_chars=120)
        self.assertLessEqual(len(pack), 120)
        self.assertIn("project memory: p", pack)

    def test_prune_keeps_pinned_and_corrupt_raises(self):
        mem = AgentMemory()
        first = mem.record_episode("a", "keep me", pinned=True)
        for i in range(5):
            mem.record_episode("a", f"drop {i}")
        self.assertEqual(mem.prune(2), 4)
        self.assertEqual([e["id"] for e in mem.episodes()][0], first["id"])
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json")
            with self.assertRaises(MemoryError_):
                AgentMemory(bad)
            bad.write_text(json.dumps({"schema": 99}))
            with self.assertRaises(MemoryError_):
                AgentMemory(bad)


class TestFrameMetrics(unittest.TestCase):
    def test_exact_metrics_red_square(self):
        a = analyze_frame(frame(rect=(5, 10, 15, 20)))  # 100/1200 px
        self.assertEqual(a["method"], "classical-cv (no vision model)")
        self.assertEqual(a["object_count"], 1)
        obj = a["objects"][0]
        self.assertAlmostEqual(obj["area_fraction"], 100 / 1200, places=4)
        self.assertEqual(obj["centroid"], [0.25, 0.5])
        self.assertEqual(obj["bbox"], [0.125, 0.3333, 0.375, 0.6667])
        self.assertEqual(obj["color_name"], "red")
        self.assertEqual(a["background"]["name"], "white")
        self.assertAlmostEqual(a["white_fraction"], 1100 / 1200, places=4)
        self.assertEqual(a["dominant_colors"][0]["name"], "white")
        self.assertEqual(a["salience_centroid"], [0.25, 0.5])
        self.assertAlmostEqual(sum(sum(r) for r in a["thirds_mass"]), 1.0,
                               places=3)

    def test_uniform_black_and_two_objects(self):
        a = analyze_frame(frame(bg=(0, 0, 0)))
        self.assertEqual((a["brightness"], a["black_fraction"],
                          a["object_count"], a["contrast"]), (0.0, 1.0, 0, 0.0))
        rows = frame()
        for y in range(2, 8):
            for x in list(range(2, 8)) + list(range(30, 36)):
                rows[y][x] = (46, 95, 138)
        self.assertEqual(analyze_frame(rows)["object_count"], 2)

    def test_compare_target_and_frames(self):
        a = analyze_frame(frame(rect=(5, 10, 15, 20)))
        ok = compare_to_target(a, {"brightness": (0.5, 0.99),
                                   "min_objects": 1,
                                   "dominant_color": "white",
                                   "centroid_near": ((0.25, 0.5), 0.01)})
        self.assertTrue(ok["ok"] and ok["score"] == 1.0)
        bad = compare_to_target(a, {"brightness": (0.0, 0.2),
                                    "min_objects": 3})
        self.assertEqual((bad["ok"], bad["passed"]), (False, 0))
        same = compare_frames(frame(), frame())
        self.assertTrue(same["identical"] and math.isinf(same["psnr_db"]))
        diff = compare_frames(frame(bg=(0, 0, 0)), frame())
        self.assertAlmostEqual(diff["mean_abs_diff"], 1.0, places=4)
        self.assertAlmostEqual(diff["brightness_delta"], 1.0, places=4)

    def test_png_path_and_sampling_flag(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.png"
            Image.new("RGB", (800, 600), (128, 128, 128)).save(p)
            a = analyze_frame(str(p))
            self.assertEqual((a["width"], a["height"]), (800, 600))
            self.assertTrue(a["sampled"])  # downsample disclosed
            self.assertAlmostEqual(a["brightness"], 128 / 255, places=3)


class TestSelfCorrection(unittest.TestCase):
    def test_diagnose_dark_empty_and_bad_spec(self):
        d = diagnose(frame=frame(bg=(5, 5, 5)))
        codes = {i["code"] for i in d["issues"]}
        self.assertIn("too_dark", codes)
        self.assertIn("empty_or_flat", codes)
        self.assertFalse(d["ok"])
        d2 = diagnose(spec={"items": [{"shape": "sphre"}]})
        self.assertTrue(d2["issues"] and not d2["ok"])

    def test_repair_learns_typo_into_memory(self):
        mem = AgentMemory()
        spec = {"lighting": "sunsett",
                "items": [{"shape": "sphre", "color": "gold"}]}
        r1 = repair_spec(spec, memory=mem)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["spec"]["lighting"], "sunset")
        r2 = repair_spec(spec, memory=mem)  # learned mapping fires first
        self.assertTrue(r2["ok"])
        self.assertTrue(any(a["source"] == "memory" for a in r2["applied"]))
        self.assertGreaterEqual(mem.stats()["lessons"], 2)

    def test_auto_fix_loop_converges_and_remembers(self):
        # Test double: lighting preset -> known frame brightness.
        level = {"dramatic": 12, "sunset": 60, "morning": 120,
                 "noon": 150, "studio": 175, "overcast": 200}

        def render(spec, _it):
            v = level[spec.get("lighting", "morning")]
            return frame(bg=(v, v, v), rect=(15, 10, 25, 20),
                         color=(240, 240, 240))

        mem = AgentMemory()
        spec = {"lighting": "dramatic",
                "items": [{"shape": "sphere", "color": "gold"}]}
        report = auto_fix_loop(spec, render,
                               target={"brightness": (0.35, 0.8),
                                       "min_objects": 1},
                               max_iters=6, memory=mem)
        self.assertTrue(report["ok"], report["history"][-1]["verdict"])
        self.assertGreaterEqual(report["iterations"], 2)  # had to fix
        scores = [h["score"] for h in report["history"]]
        self.assertEqual(scores[-1], 1.0)
        self.assertIn(report["final_spec"]["lighting"],
                      ("morning", "noon", "studio", "overcast"))
        self.assertEqual(mem.stats()["episodes"], report["iterations"])
        self.assertGreaterEqual(mem.stats()["lessons"], 1)
        # exact measured brightness of the dark first attempt
        first = report["history"][0]["analysis"]["brightness"]
        self.assertLess(first, 0.15)

    def test_auto_fix_distance_and_render_error(self):
        def render(spec, _it):  # subject grows as distance shrinks
            size = max(2, int(60 / spec.get("distance", 10)))
            return frame(rect=(20 - size // 2, 15 - size // 2,
                               20 + size // 2, 15 + size // 2))

        report = auto_fix_loop(
            {"distance": 30, "items": [{"shape": "box"}]}, render,
            target={"subject_fraction": (0.05, 0.9), "min_objects": 1},
            max_iters=6)
        self.assertTrue(report["ok"], report["history"][-1])
        self.assertLess(report["final_spec"]["distance"], 30)

        def boom(spec, _it):
            raise RuntimeError("gpu gone")

        failed = auto_fix_loop({"items": [{"shape": "box"}]}, boom)
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["history"][0]["stage"], "render")
        self.assertIn("gpu gone", failed["history"][0]["error"])


if __name__ == "__main__":
    unittest.main()
