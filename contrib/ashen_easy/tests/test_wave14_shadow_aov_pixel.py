"""Wave-14 tests: shadow catcher pass, direct/indirect AOV split,
pixel-identical check vs upstream.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_wave14_shadow_aov_pixel.py -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
import numpy as np  # noqa: E402

from ashen_easy.scene_easy import EasyScene, make_scene  # noqa: E402
import benchmark as bench  # noqa: E402
import passes as p  # noqa: E402

W, H = 200, 112
NAMES = ["ground", "ball", "box", "glass"]


def demo_scene():
    return make_scene([
        {"shape": "sphere", "radius": 0.8, "at": [-1.2, 0, 0],
         "color": "terracotta", "sides": 24},
        {"shape": "box", "size": [1.2, 1.2, 1.6], "at": [1.3, 0, 0],
         "color": "teal"},
        {"shape": "sphere", "radius": 0.6, "at": [0.2, 1.6, 0],
         "color": "#cfe8ff", "material": "glossy", "sides": 20},
    ], lighting="noon", camera="hero", distance=9)


def render(**kw):
    kw.setdefault("names", NAMES)
    kw.setdefault("transmission", {"glass": 0.9})
    return p.render_passes(demo_scene(), width=W, height=H, **kw)


class TestShadowCatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = render(passes=["color", "object_id", "shadow",
                               "shadow_catcher"])

    def test_shape_dtype_and_alpha_semantics(self):
        r = self.r
        self.assertEqual(r.shadow_catcher.shape, (H, W, 4))
        self.assertEqual(r.shadow_catcher.dtype, np.float32)
        alpha = r.shadow_catcher[..., 3]
        ground = r.object_id == 1
        # transparent everywhere except shadowed ground
        self.assertEqual(float(alpha[~ground].max()), 0.0)
        self.assertGreater(int((alpha[ground] > 0.99).sum()), 20)
        self.assertGreater(int((alpha[ground] == 0).sum()), 1000)
        # alpha is exactly 1 - sun visibility on the catcher
        np.testing.assert_allclose(
            alpha[ground], 1.0 - r.shadow[ground], atol=1e-6)
        # default catcher colour is black
        self.assertEqual(float(np.abs(r.shadow_catcher[..., :3]).max()), 0.0)
        self.assertEqual(r.metadata["shadow_catcher"]["objects"], ["ground"])
        self.assertEqual(r.metadata["shadow_catcher"]["lights"], ["sun"])
        self.assertGreater(r.metadata["shadow_catcher"]["rays"], 0)

    def test_named_catcher_implies_pass_and_strength_color(self):
        r = render(passes=["color"], shadow_catcher="ground",
                   shadow_catcher_strength=0.5,
                   shadow_catcher_color=(0.2, 0.0, 0.0))
        self.assertIn("shadow_catcher", r.names())
        alpha = r.shadow_catcher[..., 3]
        self.assertAlmostEqual(float(alpha.max()), 0.5, places=6)
        shadowed = alpha > 0.49
        np.testing.assert_allclose(
            r.shadow_catcher[shadowed, 0], 0.2, atol=1e-6)

    def test_index_and_list_catchers(self):
        r = render(passes=["object_id"], shadow_catcher=[0, "box"])
        alpha = r.shadow_catcher[..., 3]
        allowed = np.isin(r.object_id, [1, 3])
        self.assertEqual(float(alpha[~allowed].max()), 0.0)
        self.assertEqual(r.metadata["shadow_catcher"]["objects"],
                         ["ground", "box"])

    def test_errors_explain_themselves(self):
        with self.assertRaises(p.PassError):
            render(shadow_catcher="nope")
        with self.assertRaises(p.PassError):
            render(shadow_catcher="ground", shadow_catcher_strength=2)
        with self.assertRaises(p.PassError):
            render(shadow_catcher="ground", shadow_catcher_color=(1, 0))
        with self.assertRaises(p.PassError):
            render(passes=["shadow_catcher"], names=["a", "b", "c", "d"])

    def test_composite_over_background(self):
        bg = np.zeros((H, W, 3), dtype=np.float32)
        bg[:] = (0.8, 0.7, 0.6)
        out = p.composite_shadow_catcher(bg, self.r.shadow_catcher)
        self.assertEqual(out.shape, (H, W, 4))
        alpha = self.r.shadow_catcher[..., 3]
        lit = alpha == 0
        # lit/transparent pixels: background bit-identical
        np.testing.assert_array_equal(
            out[lit, :3], np.broadcast_to(bg[0, 0], (int(lit.sum()), 3)))
        full = alpha > 0.99
        self.assertGreater(int(full.sum()), 20)
        self.assertEqual(float(out[full, :3].max()), 0.0)  # black shadow
        self.assertTrue((out[..., 3] == 1).all())
        with self.assertRaises(p.PassError):
            p.composite_shadow_catcher(bg[:10], self.r.shadow_catcher)

    def test_from_passes_derivation_matches(self):
        derived = p.shadow_catcher_from_passes(self.r, "ground")
        np.testing.assert_allclose(derived, self.r.shadow_catcher,
                                   atol=1e-6)
        with self.assertRaises(p.PassError):
            p.shadow_catcher_from_passes(render(passes=["color"]))

    def test_shadow_catcher_ground_scene_toggle(self):
        scene = (EasyScene(lighting="noon", ground="shadow_catcher")
                 .sphere(radius=0.8, at=(0, 0, 0), color="red"))
        self.assertTrue(scene.describe()["shadow_catcher_ground"])
        r = p.render_passes(scene, width=120, height=68,
                            passes=["shadow_catcher", "object_id"])
        self.assertEqual(r.metadata["shadow_catcher"]["objects"],
                         ["object_0"])
        self.assertGreater(int((r.shadow_catcher[..., 3] > 0.99).sum()), 5)
        plain = EasyScene(ground="sage")
        self.assertFalse(plain.describe()["shadow_catcher_ground"])
        plain.ground(None)
        self.assertFalse(plain.describe()["shadow_catcher_ground"])

    def test_rig_lights_weight_catcher(self):
        from ashen_easy.lights import light_rig
        from ashen_easy.light_linking import LinkedRig
        rig = LinkedRig(light_rig("three_point"))
        r = render(passes=["color", "object_id"], linked_rig=rig,
                   shadow_catcher="ground")
        alpha = r.shadow_catcher[..., 3]
        self.assertEqual(float(alpha[r.object_id != 1].max()), 0.0)
        self.assertGreaterEqual(len(r.metadata["shadow_catcher"]["lights"]),
                                2)
        self.assertTrue(np.isfinite(alpha).all())
        self.assertGreaterEqual(float(alpha.max()), 0.0)
        self.assertLessEqual(float(alpha.max()), 1.0)


class TestDirectIndirectAOVs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = render(passes=["color", "object_id", "diffuse", "glossy",
                               "transmission", "volume",
                               "direct_indirect", "shadow_catcher"])

    def test_pairs_sum_to_combined_lobes(self):
        r = self.r
        for lobe in ("diffuse", "glossy", "transmission", "volume"):
            err = np.abs(getattr(r, lobe + "_direct")
                         + getattr(r, lobe + "_indirect")
                         - getattr(r, lobe)).max()
            self.assertLess(float(err), 1e-6, lobe)

    def test_direct_indirect_content(self):
        r = self.r
        hit = r.object_id > 0
        # sun-facing ground: direct diffuse present; ambient indirect too
        self.assertGreater(float(r.diffuse_direct[hit].max()), 0.1)
        self.assertGreater(float(r.diffuse_indirect[hit].max()), 0.01)
        # no direct volume in this renderer; indirect = fog inscatter
        self.assertEqual(float(np.abs(r.volume_direct).max()), 0.0)
        # sky is zero in every split pass
        for name in p.DIRECT_INDIRECT_PASS_NAMES:
            self.assertEqual(float(np.abs(getattr(r, name)[~hit]).max()),
                             0.0, name)
            self.assertEqual(getattr(r, name).shape, (H, W, 3))
            self.assertEqual(getattr(r, name).dtype, np.float32)

    def test_groups_stable_and_aliases(self):
        self.assertEqual(len(p.ALL_PASS_NAMES), 13)
        self.assertEqual(len(p.EVERY_PASS_NAMES), 20)
        self.assertEqual(len(p.KNOWN_PASS_NAMES), 29)
        r = render(passes=["diffdir", "glossind", "catcher"])
        self.assertEqual(r.names(), ["diffuse_direct", "glossy_indirect",
                                     "shadow_catcher"])

    def test_exr_roundtrip_new_passes(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "wave14.exr")
            self.r.save_exr(path, compression="zip")
            channels = p.read_exr(path)
            for ch in ("shadow_catcher.R", "shadow_catcher.A",
                       "diffuse_direct.R", "volume_indirect.B"):
                self.assertIn(ch, channels)
            back = p.load_exr(path)
            np.testing.assert_array_equal(back.shadow_catcher,
                                          self.r.shadow_catcher)
            np.testing.assert_array_equal(back.diffuse_direct,
                                          self.r.diffuse_direct)
            self.assertIn("shadow_catcher", back.names())

    def test_stats_preview_describe(self):
        stats = self.r.stats()["shadow_catcher"]
        self.assertGreater(stats["shadow_pixels"], 20)
        self.assertEqual(self.r.preview("shadow_catcher").shape, (H, W, 3))
        self.assertEqual(self.r.preview("diffuse_direct").shape, (H, W, 3))
        d = p.describe()
        self.assertIn("shadow_catcher", d["passes"])
        self.assertEqual(len(d["direct_indirect_passes"]), 8)
        self.assertIn("composite_shadow_catcher", d["functions"])


class TestPixelIdentical(unittest.TestCase):
    def test_identical_and_differing(self):
        a = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        self.assertTrue(bench.pixel_identical(a, a.copy()))
        report = bench.pixel_diff(a, a.copy())
        self.assertTrue(report["identical"])
        self.assertEqual(report["pixels_differing"], 0)
        self.assertEqual(report["sha256_a"], report["sha256_b"])
        b = a.copy()
        b[0, 0, 0] = 255
        self.assertFalse(bench.pixel_identical(a, b))
        report = bench.pixel_diff(a, b)
        self.assertEqual(report["pixels_differing"], 1)
        self.assertEqual(report["pixels_total"], 4)
        self.assertEqual(report["max_channel_diff"], 255.0)
        self.assertNotEqual(report["sha256_a"], report["sha256_b"])

    def test_float_buffers_and_mismatches(self):
        a = np.zeros((3, 4, 4), dtype=np.float32)
        self.assertTrue(bench.pixel_identical(a, a.copy()))
        with self.assertRaises(ValueError):
            bench.pixel_identical(a, np.zeros((3, 5, 4), np.float32))
        report = bench.pixel_diff(a, np.zeros((3, 5, 4), np.float32))
        self.assertFalse(report["identical"])
        self.assertIn("shape mismatch", report["error"])
        with self.assertRaises(ValueError):
            bench.pixel_identical(a, a.astype(np.float64))


if __name__ == "__main__":
    unittest.main()
