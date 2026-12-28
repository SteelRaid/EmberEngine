"""Wave-11 tests: light-pass decomposition (diffuse/glossy/transmission/volume).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_wave11_light_passes.py -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
import numpy as np  # noqa: E402

from ashen_easy.scene_easy import make_scene  # noqa: E402
import passes as p  # noqa: E402

W, H = 200, 112
NAMES = ["ground", "matte", "gold", "glass", "lamp"]
ID = {n: i + 1 for i, n in enumerate(NAMES)}


def demo_scene():
    return make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "material": "matte", "at": [-2.2, 0, 0]},
        {"shape": "sphere", "radius": 0.75, "at": [-0.6, 0, 0],
         "material": "gold", "sides": 24},
        {"shape": "sphere", "radius": 0.75, "at": [1.1, 0, 0],
         "color": "#cfe8ff", "material": "glossy", "sides": 24},
        {"shape": "cylinder", "radius": 0.3, "height": 1.6,
         "at": [2.5, 0, 0], "color": "#ffb347", "sides": 20},
    ], lighting="noon", camera="hero", distance=9)


def render(fog=None, **kw):
    src = demo_scene()
    if fog is not None:
        src[0].fog = fog
    kw.setdefault("passes", "all")
    kw.setdefault("names", NAMES)
    kw.setdefault("emission", {"lamp": ("#ffb347", 3.0)})
    kw.setdefault("transmission", {"glass": 0.9})
    return p.render_passes(src, width=W, height=H, **kw)


def mask(r, name):
    return r.object_id == ID[name]


class TestSelection(unittest.TestCase):
    def test_light_group_all_and_default(self):
        r = render(passes="light")
        self.assertEqual(r.names(), list(p.LIGHT_PASS_NAMES))
        self.assertIsNone(r.color)
        r = render()
        self.assertEqual(r.names(), list(p.ALL_PASS_NAMES))
        self.assertEqual(len(r.names()), 13)
        r = p.render_passes(demo_scene(), width=64, height=36)
        self.assertEqual(r.names(), list(p.PASS_NAMES))  # default unchanged
        self.assertIsNone(r.diffuse)
        with self.assertRaises(p.PassError):
            r["diffuse"]

    def test_aliases_and_unknown(self):
        r = render(passes=["specular", "scatter", "diffuse", "transmission"])
        self.assertEqual(r.names(), list(p.LIGHT_PASS_NAMES))
        with self.assertRaises(p.PassError):
            render(passes=["indirect"])

    def test_shapes_dtypes_nonnegative_sky_zero(self):
        r = render()
        sky = r.object_id == 0
        self.assertTrue(sky.any())
        for name in p.LIGHT_PASS_NAMES:
            arr = getattr(r, name)
            self.assertEqual(arr.shape, (H, W, 3), name)
            self.assertEqual(arr.dtype, np.float32, name)
            self.assertTrue(np.isfinite(arr).all(), name)
            self.assertGreaterEqual(float(arr.min()), 0.0, name)
            self.assertEqual(float(arr[sky].max()), 0.0, name)  # sky = 0
            self.assertGreater(r.stats()[name]["lit_pixels"], 0, name)


class TestReconstruction(unittest.TestCase):
    def _check(self, r):
        hit = r.color[..., 3] > 0
        recon = (r.diffuse + r.glossy + r.transmission + r.volume
                 + r.emission
                 * np.exp(-r.metadata["fog"] * r.depth)[..., None])
        err = float(np.abs(recon - r.color[..., :3])[hit].max())
        self.assertLess(err, 2e-6)
        return err

    def test_reconstruction_default_fog(self):
        self._check(render())  # noon fog + emission + transmission

    def test_reconstruction_no_fog_plain_sum(self):
        r = render(fog=0.0)
        hit = r.color[..., 3] > 0
        plain = (r.diffuse + r.glossy + r.transmission + r.volume
                 + r.emission)
        self.assertLess(float(np.abs(plain - r.color[..., :3])[hit].max()),
                        2e-6)
        self.assertEqual(float(r.volume.max()), 0.0)  # no fog, no volume

    def test_reconstruction_heavy_fog(self):
        r = render(fog=0.08)
        self._check(r)
        self.assertGreater(float(r.volume[r.color[..., 3] > 0].mean()), 0.3)


class TestLobes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = render(fog=0.0)

    def test_matte_is_diffuse_dominant(self):
        r, m = self.r, mask(self.r, "matte")
        self.assertGreater(float(r.diffuse[m].mean()), 0.15)
        self.assertLess(float(r.glossy[m].mean()),
                        0.02 * float(r.diffuse[m].mean()))
        self.assertEqual(float(r.transmission[m].max()), 0.0)

    def test_gold_glossy_highlight(self):
        r = self.r
        gold, matte = mask(r, "gold"), mask(r, "matte")
        self.assertGreater(float(r.glossy[gold].max()), 0.8)  # real highlight
        self.assertGreater(float(r.glossy[gold].mean()),
                           20 * max(float(r.glossy[matte].mean()), 1e-6))

    def test_glass_transmission_dominant(self):
        r, m = self.r, mask(self.r, "glass")
        self.assertGreater(float(r.transmission[m].mean()), 0.5)
        self.assertGreater(float(r.transmission[m].mean()),
                           5 * float(r.diffuse[m].mean()))
        for name in ("ground", "matte", "gold", "lamp"):
            self.assertEqual(float(r.transmission[mask(r, name)].max()), 0.0)

    def test_transmission_split_conserves_beauty(self):
        plain = render(fog=0.0, transmission=None)
        glass = mask(plain, "glass")
        # Beauty identical; diffuse scaled by exactly 1-t, rest transmitted.
        self.assertEqual(float(np.abs(plain.color - self.r.color).max()), 0.0)
        ratio = float(self.r.diffuse[glass].mean()
                      / plain.diffuse[glass].mean())
        self.assertAlmostEqual(ratio, 0.1, places=5)
        self.assertAlmostEqual(
            float(self.r.transmission[glass].mean()),
            0.9 * float(plain.diffuse[glass].mean()), places=5)

    def test_transmission_full_and_material_attribute(self):
        r = render(fog=0.0, transmission={"glass": 1.0})
        self.assertEqual(float(r.diffuse[mask(r, "glass")].max()), 0.0)
        src = demo_scene()
        from dataclasses import replace
        inst = src[0].objects[3]  # core Material is frozen; replace it
        inst.material = replace(inst.material, transmission=0.5)
        r = p.render_passes(src, width=W, height=H, passes="light object_id",
                            names=NAMES)
        self.assertGreater(float(r.transmission[mask(r, "glass")].mean()), 0.2)
        self.assertEqual(r.objects[3]["transmission"], 0.5)

    def test_transmission_validation(self):
        for bad in ({"glass": 1.5}, {"glass": -0.1}, {"glass": "yes"},
                    {"nope": 0.5}, [0.1, 0.2]):
            with self.assertRaises(p.PassError, msg=repr(bad)):
                render(transmission=bad)

    def test_volume_grows_with_depth(self):
        r = render(fog=0.08)
        hit = r.color[..., 3] > 0
        depth, vol = r.depth[hit], r.volume[hit].mean(axis=1)
        near = vol[depth < np.percentile(depth, 25)].mean()
        far = vol[depth > np.percentile(depth, 75)].mean()
        self.assertGreater(float(far), float(near) + 0.05)
        # Volume is exactly horizon*(1-exp(-fog*depth)) on hits.
        expect = (np.asarray(r.metadata["horizon"])
                  * (1 - np.exp(-0.08 * r.depth))[..., None])
        self.assertLess(float(np.abs(r.volume - expect)[hit].max()), 2e-6)

    def test_holdout_light_zero_but_occludes(self):
        r = render(passes="all", holdout_objects=["gold"])
        m = mask(r, "gold")
        self.assertTrue(m.any())
        for name in p.LIGHT_PASS_NAMES:
            self.assertEqual(float(getattr(r, name)[m].max()), 0.0, name)
        self.assertEqual(float(r.color[..., 3][m].max()), 0.0)


class TestExrAndDescribe(unittest.TestCase):
    def test_exr_roundtrip_light_channels(self):
        r = render()
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "light.exr")
            r.save_exr(path)
            header = p.read_exr_header(path)
            for name in p.LIGHT_PASS_NAMES:
                for suffix in "RGB":
                    self.assertIn(f"{name}.{suffix}", header["channels"])
            loaded = p.load_exr(path)
            self.assertEqual(loaded.names(), list(p.ALL_PASS_NAMES))
            for name in p.LIGHT_PASS_NAMES:
                np.testing.assert_array_equal(getattr(loaded, name),
                                              getattr(r, name))

    def test_preview_contact_sheet_describe(self):
        r = render(passes="color light")
        for name in p.LIGHT_PASS_NAMES:
            self.assertEqual(r.preview(name).shape, (H, W, 3))
            self.assertEqual(r.preview(name).dtype, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            sheet = str(Path(td) / "sheet.png")
            r.contact_sheet(sheet)
            self.assertGreater(Path(sheet).stat().st_size, 1000)
        d = p.describe()
        json.dumps(d)
        self.assertEqual(d["light_passes"], list(p.LIGHT_PASS_NAMES))
        for name in p.LIGHT_PASS_NAMES:
            self.assertIn(name, d["passes"])
        self.assertIn("diffuse", d["light_reconstruction"])


if __name__ == "__main__":
    unittest.main()
