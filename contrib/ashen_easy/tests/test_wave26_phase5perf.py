"""Wave26 Phase5 performance tests: tiled thread/process shading is
identical to serial to float rounding and matches pbr_raster.render in-scope,
dirty-tile incremental re-shades only changed tiles, progressive
pathtrace stops on delta, GPU probe never calls llvmpipe hardware.

Run: PYTHONPATH=contrib python3 -m pytest \
  contrib/ashen_easy/tests/test_wave26_phase5perf.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import perf_render as perf  # noqa: E402
from ashen_easy import pbr_raster as pr  # noqa: E402

W, H = 320, 180


class TestTiles(unittest.TestCase):
    def test_tiles_cover_frame_exactly_once(self):
        tiles = perf.make_tiles(333, 201, 64)
        cover = np.zeros((201, 333), int)
        for t in tiles:
            cover[t.y0:t.y1, t.x0:t.x1] += 1
        self.assertTrue((cover == 1).all())

    def test_bad_tile_rejected(self):
        with self.assertRaises(ValueError):
            perf.make_tiles(100, 100, 4)


class TestTiledShading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene, cls.camera = perf.demo_pbr_scene()
        cls.serial = perf.render_pbr_tiled(
            cls.scene, cls.camera, W, H, workers=1, mode="serial",
            tile=64)

    def test_thread_and_process_match_serial(self):
        for mode in ("thread", "process"):
            out = perf.render_pbr_tiled(
                self.scene, self.camera, W, H, workers=4, mode=mode,
                tile=64)
            self.assertLess(float(np.abs(out["hdr"]
                                         - self.serial["hdr"]).max()),
                            1e-12, mode)
            self.assertTrue(np.array_equal(out["image"],
                                           self.serial["image"]), mode)
            self.assertEqual(out["stats"]["mode"], mode)

    def test_process_uses_real_worker_processes_and_shm(self):
        out = perf.render_pbr_tiled(
            self.scene, self.camera, W, H, workers=4, mode="process",
            tile=64)
        self.assertGreaterEqual(len(out["stats"]["worker_pids"]), 2)
        self.assertGreater(out["stats"]["shared_memory_bytes"], 0)

    def test_matches_monolithic_render_same_scope(self):
        mono = pr.render(self.scene, self.camera, width=W, height=H,
                         ssao=False, ssr=False, bloom=False,
                         transmission=False, contact_shadows=False)
        diff = np.abs(mono["passes"]["hdr_pre_bloom"]
                      - self.serial["hdr"]).max()
        self.assertLess(float(diff), 1e-9)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            perf.render_pbr_tiled(self.scene, self.camera, 64, 64,
                                  mode="magic")


class TestIncremental(unittest.TestCase):
    def test_dirty_tiles_only_and_match_full(self):
        scene, camera = perf.demo_pbr_scene()
        inc = perf.DirtyTileRenderer(W, H, tile=64, workers=2,
                                     mode="thread")
        f1 = inc.update(scene, camera)
        self.assertEqual(f1["stats"]["dirty_frac"], 1.0)
        scene2, _ = perf.demo_pbr_scene(moved=0.18)
        scene2.env = scene.env
        f2 = inc.update(scene2, camera)
        self.assertGreater(f2["stats"]["dirty_tiles"], 0)
        self.assertLess(f2["stats"]["dirty_frac"], 0.6)
        full = perf.render_pbr_tiled(scene2, camera, W, H, workers=2,
                                     mode="thread", tile=64)
        self.assertLess(float(np.abs(f2["hdr"] - full["hdr"]).max()), 1e-12)
        self.assertTrue(np.array_equal(f2["image"], full["image"]))
        f3 = inc.update(scene2, camera)  # no change -> no work
        self.assertEqual(f3["stats"]["dirty_tiles"], 0)
        self.assertTrue(np.array_equal(f3["hdr"], f2["hdr"]))

    def test_lighting_change_dirties_everything(self):
        scene, camera = perf.demo_pbr_scene()
        inc = perf.DirtyTileRenderer(W, H, tile=64, workers=2)
        inc.update(scene, camera)
        scene.light = pr.DirectionalLight(
            direction=scene.light.direction, intensity=5.0)
        f = inc.update(scene, camera)
        self.assertEqual(f["stats"]["dirty_frac"], 1.0)


class TestGpuHonesty(unittest.TestCase):
    def test_probe_shape_and_no_fake_gpu(self):
        probe = perf.probe_gpu()
        self.assertIn("hardware_gpu", probe)
        self.assertIn("verdict", probe)
        names = " ".join(d.get("deviceName", "")
                         for d in probe["devices"]).lower()
        if "llvmpipe" in names and len(probe["devices"]) == 1:
            self.assertFalse(probe["hardware_gpu"])
            choice = perf.select_backend("gpu")
            self.assertEqual(choice["backend"], "cpu-process")
            sw = perf.select_backend("gpu", allow_software_gl=True)
            self.assertEqual(sw["backend"], "software-gl")

    def test_bad_prefer_rejected(self):
        with self.assertRaises(ValueError):
            perf.select_backend("quantum")


class TestProgressive(unittest.TestCase):
    def test_progressive_accumulates_and_reports(self):
        from ashen_easy import pathtrace as pt
        px, stats = perf.progressive_pathtrace(
            pt.default_scene(), pt.Camera(), width=64, height=36,
            batch_spp=2, max_spp=8, delta_threshold=1e9, seed=1)
        self.assertEqual(px.shape, (36, 64, 3))
        self.assertTrue(stats["stopped_early"])  # huge threshold
        self.assertEqual(stats["spp_used"], 4)    # stops after batch 2
        self.assertTrue(np.isfinite(px).all())


if __name__ == "__main__":
    unittest.main()
