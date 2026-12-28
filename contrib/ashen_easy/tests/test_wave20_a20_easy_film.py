"""Wave20 A20: docs-only 720p hero spec stays valid (no GPU/render)."""
import json
import unittest
from pathlib import Path

from ashen_easy import check, describe, make_scene, preview

SPEC = Path(__file__).resolve().parent.parent / "proof" / "wave20_a20_scene.json"


class TestWave20A20(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(SPEC.read_text())

    def test_spec_valid_and_720p(self):
        self.assertTrue(check(self.spec)["ok"], check(self.spec))
        self.assertEqual((self.spec["width"], self.spec["height"]), (1280, 720))
        video = self.spec["video"]
        self.assertEqual((video["width"], video["height"]), (1280, 720))
        self.assertLessEqual(video["seconds"] * video["fps"], 900)
        self.assertEqual(len(self.spec["items"]), 22)
        names = {i["name"] for i in self.spec["items"]}
        self.assertTrue({"hero_orb", "hero_ring", "sun_disc"} <= names)

    def test_preview_and_build(self):
        plan = preview(self.spec)
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["scene_objects"], 31)
        scene, camera = make_scene(self.spec)
        self.assertEqual(describe((scene, camera))["kind"], "built")

    def test_docs_gap_scale_list_accepted_wave21(self):
        # Wave20 gap: CHEAT_SHEET §3 documented scale [x,y,z] but the
        # validator rejected it. Wave21 A20: check() accepts per-axis
        # scale (and the scene builds with it).
        spec = {"items": [{"shape": "sphere", "scale": [1, 0.15, 1]}]}
        self.assertTrue(check(spec)["ok"], check(spec))
        scene, _camera = make_scene(spec)
        self.assertEqual(len(scene.objects), 2)


if __name__ == "__main__":
    unittest.main()
