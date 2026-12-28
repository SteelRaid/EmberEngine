"""Wave21 A01/A02: hero_motion glue (import, normals, tracked camera)."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # contrib/
from ashen_easy import SceneGraph  # noqa: E402
from ashen_easy.animation import Track  # noqa: E402
from ashen_easy.hero_motion import (grade_frame, import_asset,  # noqa: E402
                                   normal_report, pose_smoothness,
                                   tracked_poses)

LIB = HERE.parent / "proof" / "wave19_a19_library" / "models"
STOOL = LIB / "wooden_stool_02" / "wooden_stool_02_1k.gltf"
STOOL_TEX = (LIB / "wooden_stool_02" / "textures"
             / "wooden_stool_02_diff_1k.jpg")


class TestImportAsset(unittest.TestCase):
    def test_external_gltf_into_graph_grounded_textured(self):
        g = SceneGraph("t")
        g.add_camera()
        obj, info = import_asset(g, STOOL, "Stool", scale=3.0,
                                 texture_path=STOOL_TEX)
        self.assertGreater(info["faces"], 5000)      # detailed, not a prim
        self.assertGreater(info["vertices"], 3000)
        self.assertTrue(info["textured"])
        self.assertEqual(info["uv_corners"], info["faces"] * 3)
        lo, hi = g.get_mesh(obj.mesh).bounds()
        self.assertAlmostEqual(lo[2], 0.0, places=6)  # grounded
        self.assertGreater(hi[2], 0.1)
        self.assertTrue(g.check()["ok"], g.check()["issues"])

    def test_imported_asset_save_load_roundtrip(self):
        g = SceneGraph("t")
        g.add_camera()
        import_asset(g, STOOL, "Stool", at=(1, 2, 0), scale=2.5,
                     rotate=(0, 0, 30), texture_path=STOOL_TEX)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "s.scene.json")
            g.save(path)
            g2 = SceneGraph.load(path)
        self.assertEqual(g.describe()["faces"], g2.describe()["faces"])
        self.assertEqual(g.describe()["vertices"],
                         g2.describe()["vertices"])
        self.assertEqual(g2.get("Stool").transform.location, (1.0, 2.0, 0.0))


class TestNormalsOriginApply(unittest.TestCase):
    def _egg(self):
        g = SceneGraph("t")
        g.add_camera()
        g.add_sphere("Egg", radius=1.0, segments=32, rings=20,
                     at=(2, 0, 1), scale=(2.2, 0.7, 1.3),
                     rotate=(10, 0, 30), color="#c96f4a")
        return g

    def test_nonuniform_scale_naive_normals_wrong(self):
        rep = normal_report(self._egg(), "Egg")
        self.assertGreater(rep["max_naive_error_deg"], 20.0)
        self.assertGreater(rep["mean_naive_error_deg"], 5.0)

    def test_uniform_scale_naive_normals_exact(self):
        g = SceneGraph("t")
        g.add_camera()
        g.add_sphere("Ball", radius=1.0, segments=16, rings=10,
                     scale=2.0, rotate=(20, 10, 40))
        self.assertLess(normal_report(g, "Ball")["max_naive_error_deg"],
                        0.01)

    def test_apply_and_origin_keep_world_bounds(self):
        g = self._egg()
        before = g.object_bounds("Egg")
        g.apply_transform("Egg")
        self.assertEqual(g.get("Egg").transform.scale, (1.0, 1.0, 1.0))
        after = g.object_bounds("Egg")
        for a, b in zip(before[0] + before[1], after[0] + after[1]):
            self.assertAlmostEqual(a, b, places=5)
        g.origin_set("Egg", "origin_to_geometry")
        after2 = g.object_bounds("Egg")
        for a, b in zip(before[0] + before[1], after2[0] + after2[1]):
            self.assertAlmostEqual(a, b, places=5)
        # origin (transform location, pivot = geometry centre) now sits
        # at the world geometry centre; world_location() is the matrix
        # translation loc - R@S@pivot, a different quantity
        centre = tuple((after2[0][i] + after2[1][i]) / 2 for i in range(3))
        loc = g.get("Egg").transform.location
        for a, b in zip(centre, loc):
            self.assertAlmostEqual(a, b, places=4)


class TestTrackedCamera(unittest.TestCase):
    def test_tracked_poses_aim_at_moving_target(self):
        track = Track("cart")
        track.add(0.0, (-2.0, 0.0, 1.0))
        track.add(2.4, (2.0, 0.5, 1.2))
        poses, times = tracked_poses(
            [(6, -7, 3), (7, -2, 3.4), (4, 4, 3.6), (-1, 7, 3.0)],
            track, duration=2.4, fps=30)
        self.assertEqual(len(poses), 73)
        self.assertAlmostEqual(times[-1], 2.4)
        for pose, t in zip(poses, times):
            want = track.sample(t)
            for a, b in zip(pose.target, want):
                self.assertAlmostEqual(a, b, places=6)

    def test_smoothness_no_jitter_spikes(self):
        poses, _ = tracked_poses(
            [(7, -5, 3.0), (7.5, -1, 3.3), (5.5, 3, 3.6), (2, 6, 3.2)],
            lambda t: (-1.5 + 1.0 * t, 0.15 * t, 1.1),
            duration=3.0, fps=30)
        s = pose_smoothness(poses, fps=30)
        self.assertGreaterEqual(s["duration_s"], 2.0)
        self.assertLess(s["max_view_step_deg"], 3.0)
        self.assertLess(s["max_jerk_m_s3"], 400.0)
        self.assertGreater(s["eye_travel_m"], 4.0)


class TestGrade(unittest.TestCase):
    def test_grade_changes_frame_and_keeps_shape(self):
        import numpy as np
        img = np.full((36, 64, 3), 0.5)
        img[:, :32] = (0.8, 0.3, 0.2)
        out = np.asarray(grade_frame(img), dtype=float)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(float(np.abs(out - img).max()), 0.02)
        # vignette darkens corners vs centre on the flat half
        self.assertLess(out[0, 63].mean(), out[18, 48].mean())


if __name__ == "__main__":
    unittest.main()
