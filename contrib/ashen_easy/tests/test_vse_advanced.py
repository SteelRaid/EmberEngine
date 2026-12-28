"""A18 advanced VSE tests: the predeclared 720p budget/edit spec, and
(when the proof has been run) its measured JSON staying inside budget.

    python -m unittest contrib.ashen_easy.tests.test_vse_advanced -v

The heavy 720p render itself is proof_vse_advanced.py; these tests pin
the budget constants and timeline shape so the proof cannot silently
shrink below 720p, and validate the recorded proof measurements.
"""
import importlib.util
import json
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PROOF_PY = os.path.join(HERE, "..", "proof_vse_advanced.py")
PROOF_JSON = os.path.join(HERE, "..", "proof", "vse_advanced_proof.json")


def load_proof():
    spec = importlib.util.spec_from_file_location("proof_vse_advanced",
                                                  PROOF_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestVseAdvancedSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_proof()

    def test_budget_is_at_least_720p_with_time_and_rss_caps(self):
        b = self.mod.BUDGET
        self.assertGreaterEqual(b["height"], 720)
        self.assertGreaterEqual(b["width"], 1280)
        self.assertEqual(b["frames"], int(b["fps"] * b["duration_s"]))
        for key in ("render_wall_s_max", "total_wall_s_max",
                    "peak_rss_self_mib_max", "peak_rss_child_mib_max",
                    "peak_rss_self_plus_child_mib_max", "output_bytes_max"):
            self.assertGreater(b[key], 0, key)

    def test_timeline_shape_transitions_audio_strips(self):
        paths = {k: f"{k}.mp4" for k in
                 ("clip_a", "clip_b", "clip_c", "clip_d")}
        paths.update(voice="voice.wav", music="music.wav", sfx="sfx.wav")
        tl = self.mod.build_timeline(paths)
        self.assertEqual((tl.width, tl.height, tl.fps), (1280, 720, 30))
        self.assertEqual(tl.duration_frames, 360)
        self.assertEqual(tl.validate(), [])
        self.assertEqual([t.kind for t in tl.transitions],
                         ["wipe", "gamma_cross", "wipe"])
        kinds = [s.kind for s in tl.strips]
        self.assertEqual(kinds.count("movie"), 4)
        self.assertEqual(kinds.count("sound"), 4)   # voice/music/2x sfx
        self.assertEqual(kinds.count("text"), 2)
        self.assertEqual(kinds.count("image"), 1)   # PiP
        self.assertEqual(kinds.count("color"), 1)   # multiply plate
        self.assertEqual(len(tl.markers), 4)
        self.assertTrue(tl.ducking_specs)
        self.assertIsNotNone(tl.loudnorm_spec)
        speed = tl.strip("c_observatory")  # noqa: B005 -- Timeline.strip(name) lookup, not str.strip
        self.assertEqual((speed.speed, speed.trim_start_frames), (1.5, 30))

    @unittest.skipUnless(os.path.exists(PROOF_JSON),
                         "run proof_vse_advanced.py first")
    def test_recorded_proof_inside_budget(self):
        with open(PROOF_JSON) as f:
            proof = json.load(f)
        self.assertEqual(proof["passed"], proof["total"])
        self.assertTrue(all(c["ok"] for c in proof["checks"]))
        b, m = proof["budget_predeclared"], proof["measured"]
        self.assertEqual(b, self.mod.BUDGET)
        self.assertLessEqual(m["render_wall_s"], b["render_wall_s_max"])
        self.assertLessEqual(m["total_wall_s"], b["total_wall_s_max"])
        rss = m["peak_rss_mib"]
        self.assertLessEqual(rss["self"], b["peak_rss_self_mib_max"])
        self.assertLessEqual(rss["child_max"], b["peak_rss_child_mib_max"])
        self.assertLessEqual(rss["self_plus_child"],
                             b["peak_rss_self_plus_child_mib_max"])
        report = proof["report"]
        self.assertGreaterEqual(report["height"], 720)
        self.assertEqual(report["frames"], 360)
        self.assertEqual(len(report["transitions_executed"]), 3)
        self.assertEqual(report["audio_codec"], "aac")


if __name__ == "__main__":
    unittest.main()
