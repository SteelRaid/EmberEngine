"""Wave17 A15: reference-PSNR metric correctness + proof-artifact checks.

Fast/synthetic metric tests always run; artifact tests validate the
frozen proof/wave17_a15psnr.json produced by proof_wave17_a15psnr.py.
"""
import json
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import proof_wave17_a15psnr as proof  # noqa: E402
from denoiser import psnr  # noqa: E402

PROOF_JSON = os.path.join(os.path.dirname(__file__), "..", "proof",
                          "wave17_a15psnr.json")


class MetricTests(unittest.TestCase):
    def test_psnr_identity_is_inf_and_known_mse(self):
        a = np.full((4, 5, 3), 0.5)
        self.assertEqual(proof.mse(a, a), 0.0)
        self.assertEqual(proof.psnr_from_mse(0.0, 1.0), float("inf"))
        # Constant 0.1 offset, peak 1 -> MSE 0.01 -> exactly 20 dB.
        self.assertAlmostEqual(proof.mse(a + 0.1, a), 0.01, places=12)
        self.assertAlmostEqual(proof.psnr_from_mse(0.01, 1.0), 20.0,
                               places=9)

    def test_score_agrees_with_denoiser_psnr(self):
        rng = np.random.default_rng(17)
        ref = rng.random((24, 32, 3))
        cand = np.maximum(ref + rng.normal(0, 0.05, ref.shape), 0)
        peak = float(np.percentile(ref.mean(axis=2), 99.9))
        scored = proof.score(cand, ref, peak)
        self.assertAlmostEqual(scored["psnr_linear_db"],
                               round(psnr(cand, ref), 3), places=2)
        self.assertAlmostEqual(scored["psnr_clipped01_db"],
                               round(psnr(np.clip(cand, 0, 1),
                                          np.clip(ref, 0, 1), peak=1.0), 3),
                               places=2)
        self.assertTrue(scored["finite"])
        self.assertLessEqual(scored["ssim_clipped01"], 1.0)

    def test_split_half_estimator_recovers_reference_variance(self):
        # Independent halves, known per-channel variance v: the averaged
        # reference has variance v/2, and E[mse(a,b)] = 2v, so the
        # estimator mse(a,b)/4 must land near v/2 (seeded, loose band).
        rng = np.random.default_rng(3)
        truth = np.full((200, 200, 3), 0.4)
        sigma = 0.2
        half_a = truth + rng.normal(0, sigma, truth.shape)
        half_b = truth + rng.normal(0, sigma, truth.shape)
        est = proof.split_half_reference_mse(half_a, half_b)
        self.assertAlmostEqual(est, sigma ** 2 / 2,
                               delta=0.15 * sigma ** 2 / 2)
        # And the actual averaged-reference MSE is the same order.
        actual = proof.mse((half_a + half_b) / 2, truth)
        self.assertAlmostEqual(actual, est, delta=0.3 * est)

    def test_budget_and_seeds_are_disjoint_and_predeclared(self):
        b = proof.BUDGET
        self.assertTrue(b["declared_before_render"])
        self.assertEqual(b["reference_half_spp"] * 2,
                         b["reference_spp_total"])
        self.assertNotIn(b["candidate_seed"], b["reference_seeds"])
        self.assertEqual(len(set(b["reference_seeds"])), 2)
        names = [c[0] for c in proof.CANDIDATES]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(any(c[2] for c in proof.CANDIDATES))  # adaptive
        self.assertTrue(any(not c[2] for c in proof.CANDIDATES))  # fixed

    def test_tiny_adaptive_render_spends_below_cap(self):
        # Real Rust path, tiny frame: adaptive must report per-pixel
        # counts bounded by [min_spp, cap] and mean below cap.
        scene = proof.unseen_scene()
        arr, info = proof.render_arr(scene, 48, 27, 16, 4242,
                                     adaptive=True, threshold=0.05,
                                     min_spp=4)
        self.assertEqual(arr.shape, (27, 48, 3))
        self.assertTrue(np.all(np.isfinite(arr)))
        self.assertGreaterEqual(info["spp_min_p50_p95_max"][0], 4)
        self.assertLessEqual(info["spp_min_p50_p95_max"][-1], 16)
        self.assertLess(info["mean_spp"], 16)


class ProofArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(PROOF_JSON) as fh:
            cls.report = json.load(fh)

    def test_all_checks_pass(self):
        failed = [k for k, v in self.report["checks"].items() if not v]
        self.assertEqual(failed, [])

    def test_reference_is_512spp_with_ceiling(self):
        ref = self.report["reference"]
        self.assertEqual(ref["spp_total"], 512)
        self.assertEqual(ref["size"], [640, 360])
        self.assertTrue(math.isfinite(
            ref["estimated_reference_psnr_ceiling_db"]))
        best = max(e["denoised"]["psnr_linear_db"]
                   for e in self.report["ladder"].values())
        self.assertGreater(ref["estimated_reference_psnr_ceiling_db"],
                           best)

    def test_ladder_shape_and_denoise_gain(self):
        ladder = self.report["ladder"]
        self.assertEqual(set(ladder),
                         {c[0] for c in proof.CANDIDATES})
        for entry in ladder.values():
            self.assertTrue(entry["raw"]["finite"])
            self.assertTrue(entry["denoised"]["finite"])
        # Measured bias plateau: gain at low spp, loss at 64spp-class.
        self.assertGreater(ladder["fixed8"]["denoise_psnr_gain_db"], 0)
        self.assertGreater(ladder["fixed16"]["denoise_psnr_gain_db"], 0)
        self.assertLess(ladder["fixed64"]["denoise_psnr_gain_db"], 0)
        self.assertLess(
            ladder["adaptive_cap64_thr0.02"]["render"]["mean_spp"], 64)

    def test_hero720p_no_psnr_claim_and_files_exist(self):
        hero = self.report["hero720p"]
        self.assertEqual(hero["size"], [1280, 720])
        self.assertIsNone(hero["psnr"])
        proof_dir = os.path.dirname(PROOF_JSON)
        for fname in self.report["files"].values():
            if fname:
                self.assertTrue(
                    os.path.getsize(os.path.join(proof_dir, fname)) > 0,
                    fname)

    def test_within_predeclared_budget(self):
        b = self.report["budget_predeclared"]
        self.assertLessEqual(self.report["ladder_wall_s"],
                             b["ladder_wall_s_max"])
        self.assertLessEqual(self.report["hero720p"]["wall_s_total"],
                             b["hero_wall_s_max"])
        self.assertLessEqual(self.report["script_wall_s"],
                             b["script_wall_s_max"])
        self.assertLessEqual(self.report["peak_rss_mib"],
                             b["peak_rss_mib_max"])


if __name__ == "__main__":
    unittest.main()
