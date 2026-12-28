"""Wave24 advanced remaining: proof JSON checks (light, no re-render)."""
import json
import unittest
from pathlib import Path


def _proof_dir(marker):
    """Locate proof/ in either tree layout, cwd-independently.

    Local tree: contrib/ashen_easy/proof/.  Published tree: proof/
    at the repo root (audit HIGH-2 -- the old single hardcoded
    location aborted pytest collection with FileNotFoundError
    there).  Missing assets skip collection cleanly instead of
    aborting the whole suite."""
    here = Path(__file__).resolve().parent
    candidates = [here.parent / "proof",
                  *(p / "proof" for p in here.parents[1:3]),
                  here / "proof"]
    for cand in dict.fromkeys(candidates):
        if (cand / marker).is_file():
            return cand
    raise unittest.SkipTest(
        f"proof asset {marker!r} not found under any of "
        f"{[str(c) for c in dict.fromkeys(candidates)]}")

PROOF = _proof_dir("wave24_advanced_remaining.json")
D = json.loads((PROOF / "wave24_advanced_remaining.json").read_text())


class Wave24AdvancedRemaining(unittest.TestCase):
    def test_all_legs_pass_and_budget(self):
        self.assertTrue(D["all_checks_pass"])
        self.assertLessEqual(D["wall_s"], 300)
        self.assertLessEqual(D["peak_rss_mib"], 1600)

    def test_a17_a14_knight(self):
        leg = D["a17_a14_knight"]
        self.assertTrue(leg["all_checks_pass"])
        self.assertEqual(leg["hero"]["size"], [1280, 720])
        self.assertEqual((leg["joints"], leg["clips"]), (41, 76))
        self.assertGreater(
            leg["ablations_640"]["idle_t04"]["changed_frac_gt8"], 0.02)
        self.assertGreater(
            leg["ablations_640"]["texture_off"]["changed_frac_gt8"], 0.02)

    def test_a19_catalog(self):
        leg = D["a19_catalog"]
        self.assertTrue(leg["all_checks_pass"])
        self.assertEqual(leg["assets"], 2000)
        self.assertEqual(leg["unpacked_assets"], 2000)
        self.assertEqual(leg["validate"]["errors"], 0)
        self.assertEqual(leg["validate"]["warnings"], 0)

    def test_a20_budget_and_beauty_eye_only(self):
        self.assertTrue(D["a20_budget"]["all_checks_pass"])
        self.assertTrue(D["a14_beauty"]["all_checks_pass"])
        self.assertIn("EYE ONLY", D["a14_beauty"]["candidate"][0])
        self.assertLess(D["a14_beauty"]["hero"]["saturation"],
                        D["a14_beauty"]["wave21_saturation"])

    def test_audit_no_complete(self):
        self.assertEqual(len(D["audit_no"]), 12)


if __name__ == "__main__":
    unittest.main()
