"""Wave21 breadth6 tests: formats/output/timeline, 12 frozen rows.

Excluded: wave21 breadth1 (units/check), breadth2 (camera/lights),
breadth3 (materials/textures/color) and every earlier breadth flip.
Run: python3 -m unittest tests.test_wave21_breadth6  (from ashen_easy/)
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import wave21_breadth6 as b6          # noqa: E402
from ashen_easy import formats as F                   # noqa: E402
from ashen_easy import output as O                    # noqa: E402
from ashen_easy import timeline as T                  # noqa: E402


class TestWave21Breadth6(unittest.TestCase):
    def test_wave21_format_registry_native_counts(self):
        # Format registry: native counts 39 import 38 export 18 external
        m = b6.format_registry()
        self.assertEqual((m["native_import"], m["native_export"],
                          m["external"]), (39, 38, 18))
        self.assertEqual(len(m["native_extensions"]), 39)
        for info in F.supported_formats():
            if info.status == "external":
                self.assertTrue(info.install_hint, info)

    def test_wave21_magic_sniff_overrides_extension(self):
        # Format detection: magic sniff overrides wrong extension
        with tempfile.TemporaryDirectory() as d:
            m = b6.magic_sniff(d)
        self.assertEqual(m["detected"], "glb")
        self.assertEqual((m["vertices"], m["faces"]), (8, 12))
        self.assertEqual(m["bounds"], [[0, 0, 0], [1, 1, 1]])

    def test_wave21_obj_quad_negative_indices_groups(self):
        # OBJ import: quad negative indices groups
        with tempfile.TemporaryDirectory() as d:
            m = b6.obj_quad(d)
        self.assertEqual((m["vertices"], m["faces"], m["normals"]), (4, 2, 4))
        self.assertEqual(m["groups"], ["Quad"])

    def test_wave21_bvh_skeleton_and_motion(self):
        # BVH motion capture: skeleton and motion
        with tempfile.TemporaryDirectory() as d:
            m = b6.bvh_skeleton(d)
        self.assertEqual(m["kind"], "skeleton")
        self.assertEqual((m["joints"], m["channels"],
                          m["motion_frames"]), (3, 9, 2))
        self.assertEqual(m["tip"], [0.0, 120.0, 0.0])

    def test_wave21_batch_resume_recovers(self):
        # Batch queue: resume recovers running and missing done
        with tempfile.TemporaryDirectory() as d:
            m = b6.batch_resume(d)
        self.assertEqual(m["pending_after_resume"], ["a", "b"])
        self.assertEqual(m["done_kept"], ["c"])
        self.assertEqual(m["total"], 3)

    def test_wave21_batch_output_collision_refused(self):
        # Batch queue: output collision refused (identical re-add dedupes)
        with tempfile.TemporaryDirectory() as d:
            m = b6.batch_collision(d)
        self.assertTrue(m["deduped_id_same"])
        self.assertEqual(m["total_after_dedupe"], 1)
        # collision_error is the message truncated to 90 chars, so with a
        # long tmp path "already queued" falls past the cut; the helper
        # already asserts the full message. Check the stable prefix.
        self.assertTrue(m["collision_error"].startswith("output "),
                        m["collision_error"])

    def test_wave21_mux_still_duration_loudnorm_flags(self):
        # ffmpeg mux builder: still image duration and loudnorm flags
        m = b6.mux_still_normalize()
        self.assertIn("duration_s", m["still_error"])
        self.assertTrue(m["loop"] and m["overwrite"])
        self.assertEqual(m["duration_flag"], "5")
        self.assertIn("loudnorm=I=-14", m["loudnorm"])
        with self.assertRaises(ValueError):
            O.mux_command(frames="poster.png", out="x.mp4")

    def test_wave21_output_plan_json_describe_catalogue(self):
        # Output plan / catalogue: plan json and describe catalogue
        m = b6.output_plan_catalogue()
        self.assertEqual((m["plan_width"], m["plan_frames"]), (2160, 1800))
        self.assertTrue({"shorts", "shorts_4k", "film", "film_4k"}
                        <= set(m["presets"]))
        self.assertIn("glow", m["looks"])
        json.dumps(O.plan(frames="f/%06d.png", out="s.mp4",
                          duration_s=10))

    def test_wave21_timeline_timecode_round_trip(self):
        # Timeline timecode: timecode round trip
        m = b6.timecode_roundtrip()
        self.assertEqual(m["timecode"], "00:01:30:12")
        self.assertEqual(T.parse_timecode(m["timecode"], 30), m["frame"])
        self.assertEqual(T.format_timecode(0, 24), "00:00:00:00")

    def test_wave21_timeline_gaps_detection(self):
        # Timeline strips: gaps detection
        m = b6.timeline_gaps()
        self.assertEqual(m["gaps"], [{"channel": 2, "frame_start": 10,
                                      "end_frame": 30,
                                      "duration_frames": 20}])
        self.assertEqual(m["duration_frames"], 40)

    def test_wave21_audio_ducking_sidechain_filter(self):
        # Audio ducking: ducking sidechain filter
        m = b6.ducking_filter()
        self.assertAlmostEqual(m["threshold_linear"], 0.1)
        self.assertTrue(m["filter"].startswith(
            "sidechaincompress=threshold=0.100000"))
        self.assertIn("ratio=8", m["filter"])

    def test_wave21_marker_youtube_chapters_sorted(self):
        # Markers / chapters: youtube chapters sorted
        m = b6.marker_chapters()
        self.assertEqual(m["markers"], ["Intro", "Later"])
        self.assertEqual(m["youtube"], ["00:00 Intro", "01:05 Later"])
        self.assertEqual(m["ffmetadata_start_ms"], 65000)

    def test_wave21_breadth6_run_all_twelve_rows(self):
        report = b6.run_all()
        self.assertEqual(report["row_count"], 12)
        self.assertTrue(report["checks_all_true"])
        self.assertEqual([(r["parent"], r["row"]) for r in report["rows"]],
                         list(b6.ROWS))
        json.dumps(report)


if __name__ == "__main__":
    unittest.main()
