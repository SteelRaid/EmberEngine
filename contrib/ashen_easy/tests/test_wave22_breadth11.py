"""Wave22 breadth11 tests: 12 frozen rows, parents at 5/6 first.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL (457/1038)
and none appear in any wave21 (or earlier breadth) proof JSON on disk;
no wave22 file was on disk when these were frozen. Baseline if wave21
breadth1-8 (96 rows) flips: 577/1038. Four parents close 5/6 -> 6/6
(Object placement, Timeline strips, Audio strips / ducking, Timeline
plan export); Rocks preset, Scene save/load, Safe areas / captions
and Output presets close 4/6 -> 6/6 (Rocks tally counts wave21
breadth7 rock color variation). Curves rows first picked here were
swapped out when wave22 breadth10 (curves) landed on disk claiming
them, so no wave22 row is double-counted.
Existing API only, no shared file edited. CHECKLIST-FINAL NOT edited.
Run: python3 -m unittest tests.test_wave22_breadth11  (from ashen_easy/)
"""
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import cli_easy, output as o          # noqa: E402
from ashen_easy.scene_easy import EasyScene            # noqa: E402
from ashen_easy.scatter import add_rocks, rocks        # noqa: E402
from ashen_easy.timeline import (Strip, Timeline,      # noqa: E402
                                 TimelineError, audio_strip,
                                 cheat_sheet, describe)


class TestWave22Breadth11(unittest.TestCase):
    def test_wave22_size_radius_height_params(self):
        # Object placement: size radius height params (closes 5/6 -> 6/6)
        shot = EasyScene()
        self.assertEqual(shot.add("box", size=(1, 1, 2.5)), 2.5)
        self.assertEqual(shot.add("sphere", radius=0.75), 1.5)
        self.assertEqual(shot.add("cylinder", radius=0.5, height=3), 3.0)
        # height param alone drives cylinder height, radius alone sphere
        self.assertEqual(EasyScene().add("cylinder", height=1.25), 1.25)
        self.assertEqual(EasyScene().add("sphere", radius=2), 4.0)

    def test_wave22_bare_list_spec(self):
        # Scene save/load: bare list spec (4/6 -> 5/6)
        spec = cli_easy.normalize_spec([{"shape": "sphere"}])
        self.assertEqual(spec["items"], [{"shape": "sphere"}])
        self.assertIsNone(spec["preset"])
        self.assertEqual(cli_easy.check_spec([{"shape": "sphere"}]),
                         {"ok": True, "errors": [], "warnings": []})

    def test_wave22_stdin_spec(self):
        # Scene save/load: stdin spec (5/6 -> 6/6)
        payload = json.dumps({"items": [{"shape": "box"},
                                         {"shape": "sphere"}]})
        old = sys.stdin
        sys.stdin = io.StringIO(payload)
        try:
            spec = cli_easy.load_spec("-")
        finally:
            sys.stdin = old
        self.assertEqual([i["shape"] for i in spec["items"]],
                         ["box", "sphere"])

    def test_wave22_source_too_short_flagged(self):
        # Timeline strips: source too short flagged (closes 5/6 -> 6/6)
        # needs trim 10 + 100 frames x speed 2 = 210 source frames
        bad = Timeline().add(Strip(
            name="fast", duration_frames=100, speed=2.0,
            trim_start_frames=10, source_duration_frames=150))
        issues = bad.validate()
        self.assertEqual(len(issues), 1)
        self.assertIn("210", issues[0])
        self.assertIn("150", issues[0])
        ok = Timeline().add(Strip(
            name="ok", duration_frames=100, speed=2.0,
            trim_start_frames=10, source_duration_frames=210))
        self.assertEqual(ok.validate(), [])

    def test_wave22_mute_fade_duration(self):
        # Audio strips / ducking: mute fade duration (closes 5/6 -> 6/6)
        self.assertEqual(audio_strip(mute=True).ffmpeg_filters(),
                         ["volume=0"])
        with self.assertRaises(TimelineError):
            audio_strip(fade_out_frames=30).ffmpeg_filters()
        # with duration: 30-frame fade at 30fps on a 300-frame strip
        self.assertEqual(
            audio_strip(fade_out_frames=30).ffmpeg_filters(
                fps=30, duration_frames=300),
            ["afade=t=out:st=9:d=1"])

    def test_wave22_describe_cheat_sheet(self):
        # Timeline plan export: describe cheat_sheet (closes 5/6 -> 6/6)
        cat = describe()
        self.assertIn("crossfade", cat["transition_kinds"])
        self.assertIn("youtube", cat["loudnorm_presets"])
        json.dumps(cat)  # catalogue is JSON-serialisable
        sheet = cheat_sheet()
        self.assertIn("crossfade", sheet)
        self.assertIn("duck_music_under_voice", sheet)

    def test_wave22_add_rocks(self):
        # Rocks preset: add_rocks (4/6 -> 5/6)
        easy = EasyScene()
        added = add_rocks(easy, count=10, seed=2)
        self.assertEqual(len(added), 10)
        scene, _camera = easy.build()
        self.assertEqual(len(scene.objects), 11)  # ground + 10 rocks
        items = rocks(count=40, seed=11).to_items()
        self.assertTrue(all(it["material"] == "stone" for it in items))
        self.assertTrue(all(it["at"][2] < 0 for it in items))  # sunk in

    def test_wave22_rock_scale_range(self):
        # Rocks preset: rock scale range (5/6 -> 6/6)
        items = rocks(count=40, seed=11).to_items()
        sx = [it["scale"][0] for it in items]
        sz = [it["scale"][2] for it in items]
        self.assertEqual(len(set(round(v, 6) for v in sx)), 40)
        self.assertGreater(min(sx), 0.4)
        self.assertLess(max(sx), 1.9)
        self.assertGreater(max(sx) / min(sx), 3.0)   # real variation
        self.assertTrue(all(z < x for x, z in zip(sx, sz)))  # flattened
        again = rocks(count=40, seed=11).to_items()
        self.assertEqual([it["scale"] for it in again],
                         [it["scale"] for it in items])  # seeded

    def test_wave22_shorts_ui_rect(self):
        # Safe areas / captions: shorts ui rect (4/6 -> 5/6)
        area = o.safe_area("shorts", "shorts_ui")
        self.assertEqual(area.margins, {"left": 43, "top": 134,
                                        "right": 162, "bottom": 384})
        self.assertEqual((area.rect.x, area.rect.y), (43, 134))
        self.assertEqual((area.rect.width, area.rect.height),
                         (875, 1402))
        self.assertLess(area.rect.bottom, 1920)  # clear of bottom UI
        self.assertLess(area.rect.right, 1080)   # clear of action rail

    def test_wave22_unknown_kind_rejected(self):
        # Safe areas / captions: unknown kind rejected (5/6 -> 6/6)
        with self.assertRaises(ValueError) as cm:
            o.safe_area("shorts", "everywhere")
        self.assertIn("unknown safe-area kind", str(cm.exception))
        for kind in o.SAFE_AREA_KINDS:
            self.assertIn(kind, str(cm.exception))

    def test_wave22_aliases_dict_roundtrip(self):
        # Output presets: aliases dict roundtrip (4/6 -> 5/6)
        self.assertEqual(o.get_preset("9:16").name, "shorts")
        self.assertEqual(o.get_preset("16:9").name, "film")
        for alias, canonical in o._PRESET_ALIASES.items():
            self.assertEqual(o.get_preset(alias).name, canonical)
        custom = o.get_preset({"width": 720, "height": 1280, "fps": 30})
        self.assertEqual((custom.width, custom.height), (720, 1280))
        self.assertEqual(o.get_preset(o.get_preset("shorts").to_dict()),
                         o.get_preset("shorts"))

    def test_wave22_invalid_preset_rejected(self):
        # Output presets: invalid preset rejected (5/6 -> 6/6)
        with self.assertRaises(ValueError) as cm:
            o.get_preset("imax_70mm")
        self.assertIn("unknown preset", str(cm.exception))
        self.assertIn("shorts", str(cm.exception))  # lists choices
        with self.assertRaises(ValueError):      # odd dims, yuv420p
            o.custom_preset(1079, 1920, 60)
        with self.assertRaises(ValueError):      # fps out of range
            o.custom_preset(1080, 1920, 0)


if __name__ == "__main__":
    unittest.main()
