"""Wave25 RENDER: BSDF library wired into render loop + frozen gaps.

Frozen candidate rows: Sky/ambient occlusion bounce, Caustics/light
portals, Color balance/color balance params, Denoise/temporal denoise,
Denoise/oidn external. BSDF wiring itself maps to no new row (BSDF
shading already 6/6) -- it makes the library real in _trace.
Light only: <=64x36, spp<=8, python backend.
Run: python3 -m unittest discover -s contrib/ashen_easy/tests \
    -p test_wave25_render.py -v
"""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compositor as c  # noqa: E402
import denoiser as dn  # noqa: E402
import pathtrace as pt  # noqa: E402


def mean_rgb(img):
    n = len(img.pixels)
    return tuple(sum(px[i] for px in img.pixels) / n for i in range(3))


def sphere_scene(mat, **scene_kw):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1, mat)],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material(albedo=(0.7, 0.7, 0.7),
                                     diffuse_model=mat.diffuse_model))],
        **scene_kw)


class TestBsdfWiring(unittest.TestCase):
    def render(self, mat):
        return pt.render(sphere_scene(mat), pt.Camera(), 48, 27, spp=4,
                         seed=2, backend="python")

    def test_burley_vndf_differs_and_finite(self):
        legacy = self.render(pt.Material(albedo=(0.8, 0.2, 0.2),
                                         roughness=0.4))
        wired = self.render(pt.Material(
            albedo=(0.8, 0.2, 0.2), roughness=0.4,
            diffuse_model="burley", specular_model="ggx_vndf"))
        self.assertTrue(all(np.isfinite(px).all() for px in wired.pixels))
        self.assertGreater(abs(mean_rgb(wired)[0] - mean_rgb(legacy)[0]),
                           0.01)

    def test_oren_conductor_gold(self):
        gold = self.render(pt.Material(
            albedo=(1.0, 0.7, 0.3), roughness=0.35, metallic=1.0,
            diffuse_model="oren_nayar", specular_model="ggx_vndf",
            conductor_eta=(0.17, 0.35, 1.5),
            conductor_k=(3.1, 2.4, 1.9)))
        m = mean_rgb(gold)
        self.assertTrue(all(np.isfinite(m)))
        centre = gold.pixel(24, 13)  # sphere centre (sky fills frame)
        self.assertGreater(centre[0], centre[2])  # gold R > B

    def test_coat_sheen_film_aniso_library_lobes(self):
        img = self.render(pt.Material(
            albedo=(0.3, 0.3, 0.8), roughness=0.5, coat=1.0, sheen=1.0,
            thin_film=1.0, anisotropy=0.8, specular_model="ggx_vndf"))
        self.assertTrue(all(np.isfinite(px).all() for px in img.pixels))
        self.assertGreater(mean_rgb(img)[2], 0.1)

    def test_bad_models_rejected_and_rust_blocker(self):
        with self.assertRaises(ValueError):
            pt.Material(diffuse_model="phong")
        with self.assertRaises(ValueError):
            pt.Material(conductor_eta=(0.2, 0.3, 1.0))  # k missing
        scene = sphere_scene(pt.Material(specular_model="ggx_vndf"))
        self.assertIn("BSDF-library", pt._rust_render_blocker(scene))
        with self.assertRaises(ValueError):
            pt.render(scene, pt.Camera(), 16, 9, spp=1, backend="rust")


class TestAoBounceAndPortals(unittest.TestCase):
    def corner(self, **kw):
        # Floor + back wall + sphere in the corner: bounce occlusion.
        return pt.Scene(
            spheres=[pt.Sphere((0, 0.4, 0.5), 0.5,
                               pt.Material(albedo=(0.8, 0.3, 0.3)))],
            planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                             pt.Material(albedo=(0.85, 0.85, 0.85))),
                    pt.Plane((0, 1.2, 0), (0, -1, 0),
                             pt.Material(albedo=(0.85, 0.85, 0.85)))],
            sun_power=0.0, **kw)

    def test_ambient_occlusion_bounce_darkens_corner(self):
        base = pt.render(self.corner(), pt.Camera(), 48, 27, spp=8,
                         seed=3, backend="python")
        ao = pt.render(self.corner(ao_bounce=1.0, ao_distance=3.0),
                       pt.Camera(), 48, 27, spp=8, seed=3,
                       backend="python")
        self.assertLess(sum(mean_rgb(ao)), sum(mean_rgb(base)))
        self.assertGreater(ao.rays, base.rays)  # AO rays really cast
        with self.assertRaises(ValueError):
            self.corner(ao_bounce=2.0)

    def test_light_portals_mis_unbiased(self):
        base = pt.render(self.corner(), pt.Camera(), 48, 27, spp=8,
                         seed=3, backend="python")
        portal = pt.render(
            self.corner(light_portals=[pt.LightPortal(
                center=(0, -3, 2), normal=(0, 1, -0.3), width=3,
                height=2, strength=1.0)]),
            pt.Camera(), 48, 27, spp=8, seed=3, backend="python")
        # MIS portal technique estimates the same sky integral:
        # mean stays close (not doubled, not suppressed), rays rise.
        ratio = sum(mean_rgb(portal)) / sum(mean_rgb(base))
        self.assertTrue(0.85 < ratio < 1.15, ratio)
        self.assertGreater(portal.rays, base.rays)
        with self.assertRaises(ValueError):
            pt.LightPortal(width=0)
        with self.assertRaises(ValueError):
            self.corner(light_portals=[object()])


class TestCompositorGaps(unittest.TestCase):
    def test_color_balance_params_roundtrip(self):
        params = c.color_balance_params(lift=(0.01, 0.0, 0.0),
                                        gain=1.2, temperature=0.3)
        json.dumps(params)
        node = c.ColorBalance.from_params(params)
        self.assertEqual(node.params(), params)
        img = [[[0.5, 0.5, 0.5]]]
        self.assertNotEqual(c.comp(img, [node]), img)
        with self.assertRaises(ValueError):
            c.ColorBalance.from_params({"bogus": 1})
        with self.assertRaises(ValueError):
            c.color_balance_params(temperature=5)

    def test_temporal_denoise_node(self):
        rng = np.random.default_rng(1)
        truth = np.full((16, 16, 3), 0.5)
        noisy = truth + rng.normal(0, 0.1, truth.shape)
        hist = truth + rng.normal(0, 0.1, truth.shape)
        out = c.comp(noisy, [c.temporal_denoise(history=hist,
                                                alpha=0.25)])
        self.assertLess(float(((out - truth) ** 2).mean()),
                        float(((noisy - truth) ** 2).mean()))
        ident = c.comp(noisy, [c.temporal_denoise()])
        self.assertTrue(np.allclose(ident, noisy))  # first frame
        spec = c.parse_node({"type": "temporal_denoise", "alpha": 0.5})
        self.assertEqual(spec.alpha, 0.5)

    def test_oidn_external_missing_and_fallback(self):
        img = np.full((8, 8, 3), 0.5)
        if dn.find_oidn_binary() is None:
            with self.assertRaises(RuntimeError):
                dn.oidn_external(img)
            node = c.oidn_external(fallback=True)
            c.comp(img, [node])
            self.assertEqual(node.last_backend, "internal-fallback")

    def test_oidn_external_subprocess_pfm(self):
        # Stand-in executable speaking the real oidnDenoise CLI/PFM
        # contract (box has no OIDN binary): reads --hdr color.pfm,
        # writes a 3x3-blurred PFM to -o. Verifies subprocess, PFM IO,
        # guide passing -- not OIDN's net itself.
        script = (
            "#!/usr/bin/env python3\n"
            "import sys, numpy as np\n"
            "args = sys.argv[1:]\n"
            "assert '--hdr' in args and '--alb' in args, args\n"
            "inp = args[args.index('--hdr') + 1]\n"
            "out = args[args.index('-o') + 1]\n"
            "raw = open(inp, 'rb').read().split(b'\\n', 3)\n"
            "w, h = (int(v) for v in raw[1].split())\n"
            "a = np.frombuffer(raw[3], dtype='<f4').reshape(h, w, 3)\n"
            "p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode='edge')\n"
            "b = sum(p[dy:dy+h, dx:dx+w] for dy in range(3)\n"
            "        for dx in range(3)) / 9.0\n"
            "open(out, 'wb').write(b'PF\\n%d %d\\n-1.0\\n' % (w, h)\n"
            "                      + b.astype('<f4').tobytes())\n")
        with tempfile.TemporaryDirectory() as td:
            exe = os.path.join(td, "oidnDenoise")
            Path(exe).write_text(script)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC)
            rng = np.random.default_rng(2)
            truth = np.full((16, 16, 3), 0.5)
            noisy = truth + rng.normal(0, 0.1, truth.shape)
            out = dn.oidn_external(noisy, albedo=truth, binary=exe)
            self.assertEqual(out.shape, noisy.shape)
            self.assertLess(float(((out - truth) ** 2).mean()),
                            float(((noisy - truth) ** 2).mean()))
            node = c.oidn_external(binary=exe, albedo=truth)
            c.comp(noisy, [node])
            self.assertEqual(node.last_backend, "oidn-external")

    def test_pfm_roundtrip(self):
        arr = np.random.default_rng(3).random((5, 7, 3)) * 4
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "x.pfm")
            dn.write_pfm(path, arr)
            self.assertTrue(np.allclose(dn.read_pfm(path), arr,
                                        atol=1e-6))


if __name__ == "__main__":
    unittest.main()
