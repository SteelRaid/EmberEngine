"""Wave37 N3060 kit tests (no GL): wave36 audit gap fixes 1-7.

Gap map: 1 provenance tree hashes + dirty state; 2 Celeron/4GB
hardware-shape gate; 3 hero-PNG gate; 4 idle RSS / startup phases in
summarise aggregates; 5 GL/non-blank agreement across all rounds;
6 parent/Xvfb footprint in system_at_end; 7 glcontext core +
Pillow reported, upstream extraction timeout parameter.
Synthetic inputs test logic only -- breadth-n3060 / A20-4 stay NO
without a real Celeron N3060/4GB/HD400 run.
"""
import tempfile
import unittest
from pathlib import Path

from ashen_easy import n3060_kit as kit

FORK_OK = {"ok": True, "all_runs_ok": True, "median_frame_ms": 5000.0,
           "peak_rss_mib_max": 400.0, "non_blank": True,
           "gl_device": "Mesa Intel(R) HD Graphics 400 (BSW)",
           "gl_is_hd400": True, "gl_is_software": False}
SYS_N3060 = {"cpu_model": "Intel(R) Celeron(R) CPU N3060 @ 1.60GHz",
             "is_n3060": True, "cpu_is_celeron": True,
             "ram_total_mib": 3900.0, "ram_approx_4gb": True}


def run(gl="Mesa Intel(R) HD Graphics 400 (BSW)", std=(9, 9, 9),
        **extra):
    base = {"ok": True, "frame_ms": [10.0, 11.0],
            "peak_rss_mib": 200.0, "gl_device": gl,
            "std_rgb": list(std)}
    base.update(extra)
    return base


class TestGap1Provenance(unittest.TestCase):
    def test_tree_hash_changes_with_content(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "mod.py"
            f.write_text("x = 1\n")
            h1, n1, b1 = kit._tree_hash([("mod.py", f)])
            f.write_text("x = 2\n")
            h2, n2, b2 = kit._tree_hash([("mod.py", f)])
        self.assertNotEqual(h1, h2)
        self.assertEqual((n1, n2), (1, 1))
        self.assertEqual(b1, b2)

    def test_provenance_pins_source_trees(self):
        prov = kit.provenance(kit.ROOT)
        trees = prov["source_trees"]
        for name in ("ashen_easy_top_level_py_so", "ashen_core_tree"):
            self.assertEqual(len(trees[name]["sha256"]), 64, name)
            self.assertGreater(trees[name]["n_files"], 0, name)
            self.assertGreater(trees[name]["total_bytes"], 0, name)
        self.assertIn("git_dirty", prov)


class TestGap2HardwareShape(unittest.TestCase):
    def test_16gb_n3060_string_stays_no(self):
        sys16 = dict(SYS_N3060, ram_total_mib=16000.0,
                     ram_approx_4gb=False)
        v = kit.verdict(sys16, FORK_OK, None, hero_png_ok=True)
        self.assertEqual(v["A20-4"], "NO")
        self.assertFalse(v["checks"]["hardware_shape_n3060_4gb"])
        self.assertIn("4GB", v["reason"])

    def test_non_celeron_stays_no(self):
        v = kit.verdict(dict(SYS_N3060, cpu_is_celeron=False),
                        FORK_OK, None, hero_png_ok=True)
        self.assertEqual(v["A20-4"], "NO")

    def test_missing_keys_derived_not_assumed(self):
        bare = {"cpu_model": SYS_N3060["cpu_model"], "is_n3060": True,
                "ram_total_mib": 3900.0}
        v = kit.verdict(bare, FORK_OK, None, hero_png_ok=True)
        self.assertEqual(v["A20-4"],
                         "CANDIDATE_PASS_PENDING_ADJUDICATION")
        bare_big = dict(bare, ram_total_mib=16000.0)
        self.assertEqual(
            kit.verdict(bare_big, FORK_OK, None,
                        hero_png_ok=True)["A20-4"], "NO")


class TestGap3PngGate(unittest.TestCase):
    def test_png_missing_stays_no(self):
        v = kit.verdict(SYS_N3060, FORK_OK, None, hero_png_ok=False)
        self.assertEqual(v["A20-4"], "NO")
        self.assertIs(v["checks"]["hero_png_written"], False)
        self.assertIn("PNG", v["reason"])

    def test_png_written_candidate(self):
        v = kit.verdict(SYS_N3060, FORK_OK, None, hero_png_ok=True)
        self.assertEqual(v["A20-4"],
                         "CANDIDATE_PASS_PENDING_ADJUDICATION")
        self.assertIs(v["checks"]["hero_png_written"], True)

    def test_png_unsupplied_recorded_null(self):
        v = kit.verdict(SYS_N3060, FORK_OK, None)
        self.assertIsNone(v["checks"]["hero_png_written"])


class TestGap4IdleStartup(unittest.TestCase):
    def test_aggregates(self):
        s = kit.summarise([
            run(idle_rss_mib_after_imports=40.0, import_s=0.5,
                renderer_create_s=0.2, first_frame_warmup_s=1.0,
                startup_to_first_frame_s=1.7,
                rss_mib_after_renderer_create=90.0),
            run(idle_rss_mib_after_imports=44.0, import_s=0.7,
                renderer_create_s=0.4, first_frame_warmup_s=1.4,
                startup_to_first_frame_s=2.5,
                rss_mib_after_renderer_create=95.0)])
        self.assertEqual(s["idle_rss_mib_max"], 44.0)
        self.assertEqual(s["rss_after_renderer_create_mib_max"], 95.0)
        self.assertEqual(s["import_s_median"], 0.6)
        self.assertEqual(s["startup_to_first_frame_s_median"], 2.1)

    def test_missing_phases_are_none_not_invented(self):
        s = kit.summarise([run(), run()])
        self.assertIsNone(s["idle_rss_mib_max"])
        self.assertIsNone(s["startup_to_first_frame_s_median"])


class TestGap5AllRoundsAgreement(unittest.TestCase):
    def test_mixed_gl_not_hd400_and_software_flagged(self):
        s = kit.summarise([run(), run(gl="llvmpipe (LLVM 20.1.2)")])
        self.assertFalse(s["gl_is_hd400"])
        self.assertTrue(s["gl_is_hd400_any_round"])
        self.assertTrue(s["gl_is_software"])
        self.assertFalse(s["gl_is_software_all_rounds"])
        self.assertFalse(s["gl_device_agreement_all_rounds"])

    def test_one_blank_round_not_non_blank(self):
        s = kit.summarise([run(), run(std=(0, 0, 0))])
        self.assertFalse(s["non_blank"])
        self.assertTrue(s["non_blank_any_round"])

    def test_agreeing_rounds_still_hd400(self):
        s = kit.summarise([run(), run()])
        self.assertTrue(s["gl_is_hd400"])
        self.assertTrue(s["non_blank"])
        self.assertTrue(s["gl_device_agreement_all_rounds"])


class TestGap6ParentFootprint(unittest.TestCase):
    def test_system_at_end_shape(self):
        end = kit.system_at_end(fork_peak_rss_mib=200.0)
        self.assertGreater(end["kit_parent_peak_rss_mib"], 0)
        self.assertIsInstance(end["xvfb_servers"], list)
        self.assertGreaterEqual(
            end["combined_peak_footprint_mib_upper_bound"], 200.0)

    def test_combined_none_without_fork_peak(self):
        end = kit.system_at_end()
        self.assertIsNone(
            end["combined_peak_footprint_mib_upper_bound"])


class TestGap7DepsAndExtraction(unittest.TestCase):
    def test_glcontext_core_pillow_reported(self):
        deps = kit.deps_report()
        self.assertIn("glcontext", deps["core"])
        self.assertIn("PIL", deps["also_checked_not_core"])
        self.assertFalse(deps["network_used"])
        self.assertFalse(deps["pip_attempted"])

    def test_extract_upstream_bad_src_reason(self):
        pkg, how = kit.extract_upstream(kit.ROOT, "/nonexistent-xyz",
                                        timeout_s=5)
        self.assertIsNone(pkg)
        self.assertIn("renderer.py", how)


if __name__ == "__main__":
    unittest.main()
