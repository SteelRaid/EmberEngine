"""Wave32 N3060 kit tests (no GL): HD 400 detection, proof-grade gate.

A quick/small/short run must stay NO even on a (synthetic) real N3060;
only the predeclared 1280x720 / >=5 frames / >=2 rounds shape can
become CANDIDATE_PASS_PENDING_ADJUDICATION. Synthetic inputs test the
logic only -- they are not hardware proof.
"""
import unittest

from ashen_easy import n3060_kit as kit

FORK_OK = {"ok": True, "median_frame_ms": 5000.0,
           "peak_rss_mib_max": 400.0, "non_blank": True,
           "gl_device": "Mesa Intel(R) HD Graphics 400 (BSW)",
           "gl_is_hd400": True, "gl_is_software": False}
SYS_N3060 = {"cpu_model": "Intel(R) Celeron(R) CPU N3060 @ 1.60GHz",
             "is_n3060": True, "cpu_is_celeron": True,
             "ram_approx_4gb": True}


class TestHd400(unittest.TestCase):
    def test_mesa_string(self):
        self.assertTrue(kit.is_hd400(
            "Mesa Intel(R) HD Graphics 400 (BSW)"))

    def test_not_hd400(self):
        for s in ("Intel HD Graphics 440", "llvmpipe (LLVM 20.1.2)",
                  "", None):
            self.assertFalse(kit.is_hd400(s), s)


class TestProofGradeGate(unittest.TestCase):
    def test_shapes(self):
        self.assertTrue(kit.proof_grade(1280, 720, 5, 2, False))
        self.assertFalse(kit.proof_grade(640, 360, 3, 1, True))
        self.assertFalse(kit.proof_grade(1280, 720, 5, 2, True))
        self.assertFalse(kit.proof_grade(1280, 720, 3, 2, False))
        self.assertFalse(kit.proof_grade(1280, 720, 5, 1, False))

    def test_quick_on_n3060_stays_no(self):
        v = kit.verdict(SYS_N3060, FORK_OK, None, is_proof_grade=False)
        self.assertEqual(v["A20-4"], "NO")
        self.assertEqual(v["breadth_n3060"], "NO")
        self.assertFalse(v["checks"]["proof_grade_shape"])

    def test_proof_on_n3060_is_candidate_only(self):
        v = kit.verdict(SYS_N3060, FORK_OK, None, is_proof_grade=True)
        self.assertEqual(v["A20-4"],
                         "CANDIDATE_PASS_PENDING_ADJUDICATION")
        self.assertTrue(v["checks"]["gl_is_hd400"])

    def test_software_gl_flagged_in_reason(self):
        fork = dict(FORK_OK, gl_device="llvmpipe (LLVM 20.1.2)",
                    gl_is_hd400=False, gl_is_software=True)
        v = kit.verdict(SYS_N3060, fork, None, is_proof_grade=True)
        self.assertIn("HD 400 not", v["reason"])


if __name__ == "__main__":
    unittest.main()
