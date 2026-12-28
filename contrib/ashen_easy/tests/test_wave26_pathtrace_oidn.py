"""Wave26 AREA15 verify + AREA16 'oidn external' (real OIDN binary).

Real-binary tests skip (named) when no oidnDenoise is installed --
they never pass on the internal fallback or a stand-in executable.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import compositor as c  # noqa: E402
import denoiser as dn  # noqa: E402
import pathtrace as pt  # noqa: E402

OIDN = dn.find_oidn_binary()


def _truth_noisy():
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:64, 0:64]
    truth = np.stack([xx / 64, yy / 64, (xx > 32) * 0.8], axis=2)
    noisy = np.clip(truth + rng.normal(0, 0.15, truth.shape), 0, None)
    normal = np.zeros_like(truth)
    normal[..., 2] = 1.0
    return truth, noisy, normal


class TestOidnDiscovery(unittest.TestCase):
    def test_info_shape_and_missing_fix(self):
        info = dn.oidn_info(binary="/nonexistent/oidnDenoise")
        # explicit missing path -> unavailable + named fix, no fake
        self.assertFalse(info["available"])
        self.assertIn("OIDN_DENOISE_BIN", info["fix"])

    def test_quality_validation(self):
        with self.assertRaises(ValueError):
            dn.oidn_external(np.zeros((4, 4, 3)), quality="ultra")

    def test_fallback_labelled(self):
        node = c.oidn_external(binary="/nonexistent/oidnDenoise",
                               fallback=True)
        c.comp(np.full((8, 8, 3), 0.5), [node])
        self.assertEqual(node.last_backend, "internal-fallback")


@unittest.skipUnless(OIDN, "no real oidnDenoise installed "
                           "(~/workspace/tools/oidn-*/bin or PATH)")
class TestOidnRealBinary(unittest.TestCase):
    def test_info_real(self):
        info = dn.oidn_info()
        self.assertTrue(info["available"])
        self.assertTrue(os.path.isfile(info["library"]))
        self.assertTrue(any("CPU" in d for d in info["devices"]),
                        info["devices"])

    def test_oidn_psnr_gain_with_guides(self):
        truth, noisy, normal = _truth_noisy()
        out = dn.oidn_external(noisy, albedo=truth, normal=normal,
                               quality="balanced", clean_aux=True)
        self.assertEqual(out.shape, truth.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(dn.psnr(out, truth, peak=1.0),
                           dn.psnr(noisy, truth, peak=1.0) + 5)

    def test_compositor_node_backend_and_alpha(self):
        truth, noisy, normal = _truth_noisy()
        rgba = np.dstack([noisy, np.full(noisy.shape[:2], 0.7)])
        node = c.oidn_external(albedo=truth, normal=normal,
                               quality="fast")
        out = c.comp(rgba, [node])
        self.assertEqual(node.last_backend, "oidn-external")
        self.assertTrue(np.allclose(out[..., 3], 0.7))
        self.assertEqual(node.to_dict()["quality"], "fast")
        spec = c.parse_node({"type": "oidn_external", "quality": "fast",
                             "clean_aux": True})
        self.assertEqual(spec.quality, "fast")
        self.assertTrue(spec.clean_aux)


class TestPathtraceVerify(unittest.TestCase):
    """AREA15 has 0 remaining rows; this is verify-only, no new flip."""

    def test_small_render_finite_and_denoiser_hook(self):
        img = pt.render(pt.default_scene(), pt.Camera(), width=48,
                        height=27, spp=2, seed=3, denoiser="balanced")
        px = np.asarray(img.pixels, float)
        self.assertTrue(np.isfinite(px).all())
        self.assertGreater(img.rays, 0)
        self.assertEqual(img.denoiser, "balanced")


if __name__ == "__main__":
    unittest.main()
