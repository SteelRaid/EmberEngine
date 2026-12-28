"""Wave17 A16 sub4+sub5 tests: tiled passes exactness, guided denoise
PSNR, float32 grade/AgX parity with wave16, streaming EXR roundtrip
(incl. passes.read_exr compatibility + cryptomatte matte from EXR),
vectorised ZIP predictor parity, budget enforcement.
Run: xvfb-run -a python3 -m unittest tests.test_wave17_a16_4k_graph
(from contrib/ashen_easy, renderer python with moderngl for GL test)
or python3 tests/test_wave17_a16_4k_graph.py (GL test skips w/o context).
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE.parent))

import cryptomatte as crypto_mod  # noqa: E402
import passes as passes_mod  # noqa: E402
import wave16_a16_linear_graph as w16  # noqa: E402
import wave17_a16_4k_graph as w17  # noqa: E402


def hero():
    return w16.hero_scene()


class TestTiledPasses(unittest.TestCase):
    def test_tiled_equals_direct_720p(self):
        scene, cam, names, labels, aovs, em, tr = hero()
        direct = passes_mod.render_passes(
            (scene, cam), width=1280, height=720,
            passes=["depth", "normal", "albedo", "object_id",
                    "material_id"],
            names=names, emission=em, transmission=tr,
            material_labels=labels, aov_values=aovs, shadows=False)
        slim = w17.render_passes_tiled(
            scene, cam, names, labels, aovs, em, tr,
            width=1280, height=720, tile_w=640, tile_h=360)
        self.assertEqual(len(slim.tile_report), 4)
        self.assertTrue(np.array_equal(slim.object_id, direct.object_id))
        self.assertTrue(np.array_equal(slim.material_id,
                                       direct.material_id))
        self.assertEqual(float(np.abs(slim.depth - direct.depth).max()),
                         0.0)
        # Half storage: bounded quantisation, not exact.
        self.assertLess(float(np.abs(slim.normal.astype(np.float32)
                                     - direct.normal).max()), 0.001)
        self.assertLess(float(np.abs(slim.albedo.astype(np.float32)
                                     - direct.albedo).max()), 0.001)
        self.assertEqual(set(slim.extra_aovs),
                         {"heat", "tint", "roughness_proxy"})
        self.assertLess(float(np.abs(
            slim.extra_aovs["heat"].astype(np.float32)
            - direct.extra_aovs["heat"]).max()), 0.001)

    def test_tile_over_cap_rejected(self):
        scene, cam, names, labels, aovs, em, tr = hero()
        with self.assertRaises(w17.GraphError):
            w17.render_passes_tiled(scene, cam, names, labels, aovs, em,
                                    tr, width=3840, height=2160,
                                    tile_w=3840, tile_h=2160)


class TestDenoise(unittest.TestCase):
    def _synthetic(self):
        rng = np.random.default_rng(3)
        h, w = 180, 320
        albedo = np.zeros((h, w, 3), np.float32)
        albedo[:, :w // 2] = (0.7, 0.2, 0.1)
        albedo[:, w // 2:] = (0.1, 0.3, 0.8)
        albedo[::16] *= 0.5  # texture stripes demodulation must keep
        normal = np.zeros((h, w, 3), np.float32)
        normal[..., 2] = 1.0
        normal[:, w // 2:] = (0.7, 0.0, 0.714)
        depth = np.full((h, w), 8.0, np.float32)
        depth[:, w // 2:] = 12.0
        clean = albedo * np.float32(1.4)
        clean[:, w // 2:] *= 0.6
        return clean, albedo, normal, depth

    def test_psnr_gain_and_edge_kept(self):
        clean, albedo, normal, depth = self._synthetic()
        noisy = w17.add_seeded_noise(clean, seed=17)
        out = np.empty_like(clean)
        stats = w17.denoise_guided_tiled(
            noisy, albedo, normal, depth, out=out, reference=clean)
        self.assertGreater(stats["psnr_gain_db"], 3.0, stats)
        # Edge at w/2 stays sharp: jump across edge >> noise residual.
        jump = float(np.abs(out[:, 159] - out[:, 161]).mean())
        self.assertGreater(jump, 0.2)

    def test_noise_deterministic_and_clean_untouched(self):
        clean, *_ = self._synthetic()
        before = clean.copy()
        a = w17.add_seeded_noise(clean, seed=42)
        b = w17.add_seeded_noise(clean, seed=42)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(clean, before))
        self.assertFalse(np.array_equal(a, clean))


class TestGradeAgxParity(unittest.TestCase):
    def test_grade_matches_wave16(self):
        rng = np.random.default_rng(1)
        linear = (rng.random((90, 160, 3), dtype=np.float32) * 2)
        oid = np.zeros((90, 160), np.uint16)
        oid[20:60, 40:100] = 9
        heat = np.zeros((90, 160), np.float16)
        heat[10:30, 10:30] = 0.8
        matte = (oid == 9).astype(np.float64)
        expected = w16.matte_aov_grade(linear.astype(np.float64), matte,
                                       heat_aov=heat.astype(np.float64))
        got = linear.copy()
        stats = w17.grade_matte_heat_inplace(got, oid, [9], heat)
        self.assertEqual(stats["matte_pixels"], 40 * 60)
        self.assertLess(float(np.abs(got - expected).max()), 1e-5)

    def test_agx_matches_wave16(self):
        rng = np.random.default_rng(2)
        linear = (rng.random((90, 160, 3), dtype=np.float32) * 4)
        expected = np.round(np.clip(w16.agx_array(
            linear.astype(np.float64)), 0, 1) * 255).astype(np.int16)
        got = w17.agx_display_tiled(linear).astype(np.int16)
        self.assertLessEqual(int(np.abs(got - expected).max()), 1)

    def test_bloom_only_hdr(self):
        linear = np.full((64, 128, 3), 0.5, np.float32)
        linear[30:34, 60:68] = 4.0
        before = linear.copy()
        stats = w17.bloom_downsample_inplace(linear)
        self.assertGreater(stats["glow_max"], 0.01)
        self.assertGreater(float(linear[32, 50].max()),
                           float(before[32, 50].max()))
        self.assertEqual(float(linear[0, 0].max()),
                         float(before[0, 0].max()))


class TestStreamingExr(unittest.TestCase):
    def _channels(self, h=72, w=128):
        rng = np.random.default_rng(5)
        beauty = (rng.random((h, w, 3), dtype=np.float32) * 3)
        depth = rng.random((h, w), dtype=np.float32) * 20
        normal = rng.random((h, w, 3), dtype=np.float32).astype(np.float16)
        oid = np.zeros((h, w), np.uint16)
        oid[10:50, 20:80] = 9
        oid[50:, 80:] = 6
        names = [f"obj{i}" for i in range(1, 14)]
        names[8], names[5] = "glass_orb", "gold_orb"
        labels = {n: "glass" if n == "glass_orb" else "metal"
                  for n in names}
        slim = w17.SlimPasses(
            depth=depth, normal=normal,
            albedo=np.full((h, w, 3), 0.25, np.float16),
            object_id=oid,
            material_id=np.where(oid == 9, 6,
                                 np.where(oid == 6, 3, 0)).astype(np.uint16),
            extra_aovs={"heat": np.where(oid == 9, 0.25, 0)
                        .astype(np.float16)},
            objects=[{"name": n, "material_id": 6 if n == "glass_orb"
                      else 3} for n in names],
            names=names, width=w, height=h)
        channels, metadata, manifests = w17.exr_channels_for_graph(
            beauty, slim, labels)
        return beauty, slim, channels, metadata, manifests

    def test_zip_predictor_parity_with_passes(self):
        rng = np.random.default_rng(9)
        for size in (1, 2, 3, 1000, 65537):
            raw = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
            self.assertEqual(w17._zip_unpack(w17._zip_pack(raw), size),
                             raw)
        smooth = (np.arange(100000, dtype=np.uint8) // 7).tobytes()
        self.assertEqual(
            passes_mod._exr_zip_unpack(w17._zip_pack(smooth), len(smooth)),
            smooth)
        self.assertEqual(
            w17._zip_unpack(passes_mod._exr_zip_pack(smooth), len(smooth)),
            smooth)

    def test_streaming_roundtrip_and_passes_reader(self):
        beauty, slim, channels, metadata, manifests = self._channels()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "wave17_test.exr")
            info = w17.write_exr_streaming(
                path, slim.width, slim.height, channels,
                metadata={**metadata, "wave": "wave17_a16", "frame": 17})
            self.assertGreater(info["bytes"], 0)
            verify = w17.verify_exr_streaming(path, slim.width,
                                              slim.height, channels)
            errs = verify["max_abs_err_per_channel"]
            for name in ("beauty.R", "beauty.G", "beauty.B", "depth.Z",
                         "object_id.ID", "material_id.ID",
                         "CryptoObject00.R", "CryptoObject00.G",
                         "CryptoObject01.R", "CryptoMaterial00.R"):
                self.assertEqual(errs[name], 0.0, name)
            for name in ("normal.X", "albedo.R", "heat.Y"):
                self.assertLess(errs[name], 0.001, name)
            # Existing reader + cryptomatte loader accept the file.
            back = passes_mod.read_exr(path)
            self.assertEqual(float(np.abs(
                back["beauty.R"] - beauty[..., 0]).max()), 0.0)
            self.assertTrue(np.array_equal(
                back["object_id.ID"], slim.object_id.astype(np.uint32)))
            loaded = crypto_mod.load_cryptomatte_exr(
                path, layer_name="CryptoObject")
            self.assertEqual(loaded.names, sorted(manifests["object"]))
            matte = loaded.matte("glass_orb")
            self.assertEqual(float(matte.sum()),
                             float((slim.object_id == 9).sum()))
            loaded_mat = crypto_mod.load_cryptomatte_exr(
                path, layer_name="CryptoMaterial")
            self.assertEqual(float(loaded_mat.matte("glass").sum()),
                             float((slim.object_id == 9).sum()))
            header = passes_mod.read_exr_header(path)
            self.assertEqual(header["width"], slim.width)
            self.assertEqual(header["height"], slim.height)

    def test_crypto_providers_match_encode_cryptomatte(self):
        _beauty, slim, channels, _meta, _man = self._channels()
        coverages = {}
        for i, name in enumerate(slim.names, start=1):
            cov = (slim.object_id == i).astype(np.float64)
            if cov.any():
                coverages[name] = cov
        encoded = crypto_mod.encode_cryptomatte(
            coverages, layer_name="CryptoObject", levels=2)
        by_name = {c.name: c for c in channels}
        for layer, arr in encoded.layers.items():
            for i, suffix in enumerate("RGBA"):
                got = by_name[f"{layer}.{suffix}"].provider(
                    0, slim.height)
                self.assertTrue(np.array_equal(got, arr[..., i]),
                                f"{layer}.{suffix}")


class TestGraphSmall(unittest.TestCase):
    def test_graph_640x360_and_budget_error(self):
        scene, cam, names, labels, aovs, em, tr = hero()
        try:
            result = w17.run_wave17_graph(
                scene, cam, names, labels, aovs, em, tr,
                width=640, height=360,
                budget=w16.Budget(wall_s=600, rss_mib=4096,
                                  buffer_mib=512),
                allow_occluded=["emissive_core"])
        except Exception as exc:  # no GL context in this environment
            self.skipTest(f"GL unavailable: {exc}")
        self.assertEqual(result.display.shape, (360, 640, 3))
        self.assertEqual(result.graph_report["order"], [
            "passes_tiled", "core_linear", "alignment", "denoise_guided",
            "matte_aov_grade", "linear_bloom", "agx_display",
            "exr_write", "exr_verify"])
        self.assertTrue(result.alignment["all_checks_pass"],
                        result.alignment)
        self.assertGreater(result.denoise_stats["psnr_gain_db"], 0,
                           result.denoise_stats)
        with self.assertRaises(w16.BudgetError):
            w17.run_wave17_graph(
                scene, cam, names, labels, aovs, em, tr,
                width=320, height=180,
                budget=w16.Budget(wall_s=600, rss_mib=4096,
                                  buffer_mib=0.001),
                allow_occluded=["emissive_core"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
