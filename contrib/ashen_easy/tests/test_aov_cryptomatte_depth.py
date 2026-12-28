"""Depth tests: Cycles passes (ao/shadow/environment/material_id/
albedo/colour passes), per-object custom AOVs, EXR zip/zips + typed
metadata + windows, supersampled cryptomatte + EXR loader.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_aov_cryptomatte_depth.py -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
import numpy as np  # noqa: E402

from ashen_easy.scene_easy import make_scene  # noqa: E402
import cryptomatte as cm  # noqa: E402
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


def render(**kw):
    kw.setdefault("passes", "full")
    kw.setdefault("names", NAMES)
    kw.setdefault("emission", {"lamp": ("#ffb347", 3.0)})
    kw.setdefault("transmission", {"glass": 0.9})
    return p.render_passes(demo_scene(), width=W, height=H, **kw)


class TestCyclesSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = render(aov_values={
            "heat": {"gold": 0.9, "glass": 0.2},
            "tint": {"gold": (1.0, 0.0, 0.0), "matte": (0.0, 0.5, 0.0)}})

    def test_groups_and_backcompat(self):
        self.assertEqual(len(self.r.names()), 20)
        self.assertEqual(self.r.names(), list(p.EVERY_PASS_NAMES))
        r = render(passes="all")
        self.assertEqual(r.names(), list(p.ALL_PASS_NAMES))
        self.assertEqual(len(r.names()), 13)  # historical, unchanged
        self.assertIsNone(r.ao)
        r = render(passes="cycles")
        self.assertEqual(r.names(), list(p.CYCLES_PASS_NAMES))
        self.assertIsNone(r.color)
        r = p.render_passes(demo_scene(), width=64, height=36)
        self.assertEqual(r.names(), list(p.PASS_NAMES))

    def test_aliases(self):
        r = render(passes=["ambient_occlusion", "env", "material_index",
                           "denoising_albedo", "sun_visibility"])
        self.assertEqual(r.names(), ["ao", "shadow", "environment",
                                     "material_id", "albedo"])

    def test_shapes_dtypes_ranges_sky(self):
        r = self.r
        sky, hit = r.object_id == 0, r.object_id > 0
        self.assertTrue(sky.any() and hit.any())
        for name in ("ao", "shadow"):
            arr = getattr(r, name)
            self.assertEqual(arr.shape, (H, W), name)
            self.assertEqual(arr.dtype, np.float32, name)
            self.assertTrue(((arr >= 0) & (arr <= 1)).all(), name)
            self.assertTrue((arr[sky] == 1).all(), name)  # sky open/lit
        self.assertEqual(r.material_id.dtype, np.int32)
        self.assertTrue((r.material_id[sky] == 0).all())
        self.assertTrue((r.material_id[hit] >= 1).all())
        for name in ("environment", "albedo", "diffuse_color",
                     "glossy_color"):
            arr = getattr(r, name)
            self.assertEqual(arr.shape, (H, W, 3), name)
            self.assertEqual(arr.dtype, np.float32, name)
            self.assertTrue(np.isfinite(arr).all(), name)

    def test_ao_contact_darkening(self):
        ground = self.r.object_id == ID["ground"]
        self.assertLess(float(self.r.ao[ground].min()), 0.9)
        self.assertGreater(float(self.r.ao[ground].mean()), 0.9)
        r = render(passes=["ao", "object_id"], ao_strength=0.0)
        self.assertTrue((r.ao == 1).all())
        with self.assertRaises(p.PassError):
            render(passes=["ao"], ao_radius=0)
        with self.assertRaises(p.PassError):
            render(passes=["ao"], ao_strength=3)

    def test_shadow_exact_visibility(self):
        r = self.r
        self.assertTrue(set(np.unique(r.shadow)) <= {0.0, 1.0})
        ground = r.object_id == ID["ground"]
        lit = float((r.shadow[ground] > 0.5).mean())
        self.assertGreater(lit, 0.8)
        self.assertLess(lit, 1.0)  # objects cast real shadows
        self.assertGreater(int(((r.shadow < 0.5) & (r.object_id > 0)).sum()),
                           50)
        self.assertGreater(r.metadata["shadow_rays"], 0)

    def test_environment_reconstructs_sky(self):
        r = self.r
        sky, hit = r.object_id == 0, r.object_id > 0
        np.testing.assert_array_equal(r.environment[sky],
                                      r.color[sky, :3])
        self.assertEqual(float(r.environment[hit].max()), 0.0)
        # background=False: beauty sky transparent, env still the sky
        r2 = render(passes=["color", "environment", "object_id"],
                    background=False)
        sky2 = r2.object_id == 0
        self.assertEqual(float(r2.color[sky2, :3].max()), 0.0)
        self.assertGreater(float(r2.environment[sky2].max()), 0.1)

    def test_colour_passes_gold_vs_matte(self):
        r = self.r
        gold = r.object_id == ID["gold"]
        matte = r.object_id == ID["matte"]
        # gold: metallic -> diffuse colour crushed, glossy F0 = albedo
        self.assertLess(float(r.diffuse_color[gold].mean()),
                        0.25 * float(r.albedo[gold].mean()))
        np.testing.assert_allclose(r.glossy_color[gold].mean(0),
                                   r.albedo[gold].mean(0) * 0.9
                                   + 0.055 * 0.1, atol=1e-5)
        # matte dielectric: diffuse colour ~ albedo, glossy F0 ~ 0.055
        np.testing.assert_allclose(r.diffuse_color[matte].mean(0),
                                   r.albedo[matte].mean(0), atol=1e-5)
        np.testing.assert_allclose(r.glossy_color[matte].mean(0),
                                   [0.055] * 3, atol=1e-5)
        self.assertTrue((r.albedo[r.object_id == 0] == 0).all())

    def test_material_id_signature_and_overrides(self):
        r = self.r
        per_obj = {n: set(r.material_id[r.object_id == ID[n]].tolist())
                   for n in NAMES}
        self.assertTrue(all(len(v) == 1 for v in per_obj.values()))
        self.assertEqual(len({next(iter(v)) for v in per_obj.values()}), 5)
        # labels: shared label = shared id; ids: duplicates share too
        r2 = render(passes=["material_id", "object_id"],
                    material_labels={"gold": "metal", "lamp": "metal",
                                     "ground": "stone", "matte": "clay",
                                     "glass": "glass"})
        self.assertEqual(
            set(r2.material_id[r2.object_id == ID["gold"]].tolist()),
            set(r2.material_id[r2.object_id == ID["lamp"]].tolist()))
        self.assertEqual([o["material"] for o in r2.objects],
                         ["stone", "clay", "metal", "glass", "metal"])
        r3 = render(passes=["material_id", "object_id"],
                    material_ids={"gold": 7, "glass": 7})
        self.assertEqual(set(r3.material_id[r3.object_id == ID["gold"]]
                             .tolist()), {7})
        self.assertEqual(set(r3.material_id[r3.object_id == ID["glass"]]
                             .tolist()), {7})
        with self.assertRaises(p.PassError):
            render(passes=["material_id"], material_ids={"gold": 0})
        with self.assertRaises(p.PassError):
            render(passes=["material_id"], material_labels=["only"])

    def test_same_material_objects_share_id(self):
        src = make_scene([
            {"shape": "sphere", "radius": 0.6, "at": [-1, 0, 0],
             "material": "gold", "sides": 16},
            {"shape": "sphere", "radius": 0.6, "at": [1, 0, 0],
             "material": "gold", "sides": 16},
        ], lighting="noon", camera="hero", distance=8)
        r = p.render_passes(src, width=160, height=90,
                            passes=["material_id", "object_id"],
                            names=["ground", "a", "b"])
        self.assertEqual(set(r.material_id[r.object_id == 2].tolist()),
                         set(r.material_id[r.object_id == 3].tolist()))

    def test_holdout_cycles(self):
        r = render(passes=["color", "object_id", "albedo", "environment",
                           "material_id"],
                   holdout_objects=["gold"])
        gold = r.object_id == ID["gold"]
        self.assertTrue(gold.any())
        self.assertTrue((r.color[gold, 3] == 0).all())
        self.assertTrue((r.albedo[gold] == 0).all())
        self.assertTrue((r.environment[gold] == 0).all())
        self.assertTrue((r.material_id[gold] >= 1).all())  # data kept

    def test_stats_preview_describe(self):
        stats = self.r.stats()
        for name in p.CYCLES_PASS_NAMES:
            self.assertIn(name, stats)
            self.assertTrue(stats[name]["finite"], name)
        self.assertIn("unique_ids", stats["material_id"])
        for name in p.CYCLES_PASS_NAMES:
            img = self.r.preview(name)
            self.assertEqual(img.shape, (H, W, 3), name)
            self.assertEqual(img.dtype, np.uint8, name)
        d = p.describe()
        self.assertEqual(d["cycles_passes"], list(p.CYCLES_PASS_NAMES))
        self.assertEqual(len(d["full_passes"]), 20)
        json.dumps(d)


class TestCustomAOVs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = render(passes=["object_id"], aov_values={
            "heat": {"gold": 0.9, "glass": 0.2},
            "tint": {"gold": (1.0, 0.0, 0.0)},
            "glow": {"type": "color", "default": (0.1, 0.1, 0.1, 1.0),
                     "values": {"lamp": (2.0, 1.0, 0.0, 1.0)}},
            "base": {"type": "value", "default": 0.25, "values": {}}})

    def test_value_and_colour_aovs(self):
        r = self.r
        self.assertEqual(r.metadata["aov_types"],
                         {"heat": "value", "tint": "color",
                          "glow": "color", "base": "value"})
        heat, tint = r.extra_aovs["heat"], r.extra_aovs["tint"]
        self.assertEqual(heat.shape, (H, W))
        self.assertEqual(tint.shape, (H, W, 3))
        gold, glass, sky = (r.object_id == ID["gold"],
                            r.object_id == ID["glass"], r.object_id == 0)
        np.testing.assert_allclose(heat[gold], 0.9, atol=1e-5)
        np.testing.assert_allclose(heat[glass], 0.2, atol=1e-5)
        self.assertTrue((heat[sky] == 0).all())       # sky = default
        self.assertTrue((heat[r.object_id == ID["ground"]] == 0).all())
        np.testing.assert_allclose(tint[gold].mean(0), [1, 0, 0],
                                   atol=1e-5)
        # occlusion: gold in front of ground keeps its own AOV value
        self.assertTrue((heat[gold] > 0.89).all())
        glow = r.extra_aovs["glow"]
        self.assertEqual(glow.shape, (H, W, 4))
        np.testing.assert_allclose(glow[sky].mean(0),
                                   [0.1, 0.1, 0.1, 1.0],
                                   atol=1e-5)
        np.testing.assert_allclose(
            glow[r.object_id == ID["lamp"]].mean(0), [2, 1, 0, 1],
            atol=1e-5)
        self.assertTrue((r.extra_aovs["base"] == 0.25).all())

    def test_aov_errors(self):
        bad = [
            {"heat": {"gold": 0.9, "glass": (1, 0, 0)}},      # mixed
            {"color": {"gold": 1.0}},                          # clash
            {"heat": {"nope": 1.0}},                           # object
            {"heat": {"gold": float("nan")}},
            {"heat": {"type": "vector", "values": {"gold": 1}}},
            {"heat": 0.9},                                     # not dict
        ]
        for spec in bad:
            with self.assertRaises(p.PassError, msg=str(spec)):
                render(passes=["object_id"], aov_values=spec)
        with self.assertRaises(p.PassError):  # clash with extra_aovs
            render(passes=["object_id"],
                   extra_aovs={"heat": np.zeros((H, W), np.float32)},
                   aov_values={"heat": {"gold": 1.0}})

    def test_aov_exr_channels(self):
        chans = self.r.channels()
        for name in ("heat.Y", "tint.R", "tint.G", "tint.B",
                     "glow.R", "glow.A", "base.Y"):
            self.assertIn(name, chans)


class TestExrDepth(unittest.TestCase):
    def channels(self):
        rng = np.random.default_rng(7)
        return {
            "color.R": np.tile(np.linspace(0, 2, 64, dtype=np.float32),
                               (37, 1)),
            "depth.Z": np.full((37, 64), 3.5, np.float32),
            "object_id.ID": (np.arange(37 * 64, dtype=np.uint32)
                             .reshape(37, 64) % 5),
            "noise.Y": rng.random((37, 64), dtype=np.float32),
        }

    def test_compression_roundtrips_exact(self):
        ch = self.channels()  # 37 rows: zip chunk remainder exercised
        with tempfile.TemporaryDirectory() as d:
            sizes = {}
            for comp in ("none", "zips", "zip"):
                path = os.path.join(d, f"{comp}.exr")
                p.write_exr(path, ch, compression=comp)
                sizes[comp] = os.path.getsize(path)
                back = p.read_exr(path)
                header = p.read_exr_header(path)
                self.assertEqual(header["compression_name"], comp)
                for name, arr in ch.items():
                    np.testing.assert_array_equal(back[name], arr, name)
            self.assertLess(sizes["zip"], sizes["zips"])
            self.assertLess(sizes["zips"], sizes["none"])

    def test_zip_half_and_incompressible(self):
        rng = np.random.default_rng(3)
        ch = {"noise.Y": rng.random((33, 65), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "n.exr")
            p.write_exr(path, ch, compression="zip")  # stored-raw chunks
            np.testing.assert_array_equal(p.read_exr(path)["noise.Y"],
                                          ch["noise.Y"])
            p.write_exr(path, ch, compression="zip", half=True)
            back = p.read_exr(path)["noise.Y"]
            self.assertLess(float(np.abs(back - ch["noise.Y"]).max()),
                            1e-3)

    def test_typed_metadata_and_windows(self):
        ch = self.channels()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.exr")
            p.write_exr(path, ch, compression="zip",
                        metadata={"shot": "010", "frame": 12, "fps": 24.0,
                                  "res": (1920, 1080),
                                  "centre": (0.5, -0.25)},
                        data_window_offset=(10, 20),
                        display_window=(0, 0, 127, 71))
            header = p.read_exr_header(path)
            self.assertEqual(header["data_window"], [10, 20, 73, 56])
            self.assertEqual(header["display_window"], [0, 0, 127, 71])
            self.assertEqual(header["metadata"]["shot"], "010")
            self.assertEqual(header["metadata"]["frame"], 12)
            self.assertEqual(header["metadata"]["fps"], 24.0)
            self.assertEqual(header["metadata"]["res"], [1920, 1080])
            self.assertEqual(header["metadata"]["centre"], [0.5, -0.25])
            np.testing.assert_array_equal(p.read_exr(path)["depth.Z"],
                                          ch["depth.Z"])
            for bad in ({"metadata": {"x": True}},
                        {"metadata": {"x": [1, 2, 3]}},
                        {"compression": "dwaa"},
                        {"display_window": (0, 0, -1, 5)},
                        {"data_window_offset": (1.5, 0)}):
                with self.assertRaises(p.PassError, msg=str(bad)):
                    p.write_exr(path, ch, **bad)

    def test_full_render_zip_exr_roundtrip(self):
        r = render(aov_values={"heat": {"gold": 0.9}})
        with tempfile.TemporaryDirectory() as d:
            zipped, plain = (os.path.join(d, n)
                             for n in ("z.exr", "p.exr"))
            r.save_exr(zipped, compression="zip",
                       metadata={"shot": "010", "frame": 12})
            r.save_exr(plain)
            self.assertLess(os.path.getsize(zipped),
                            os.path.getsize(plain))
            back = p.load_exr(zipped)
            self.assertEqual(back.names(), list(p.EVERY_PASS_NAMES))
            self.assertIn("heat", back.extra_aovs)
            np.testing.assert_array_equal(back.ao, r.ao)
            np.testing.assert_array_equal(back.shadow, r.shadow)
            np.testing.assert_array_equal(back.material_id, r.material_id)
            np.testing.assert_array_equal(back.extra_aovs["heat"],
                                          r.extra_aovs["heat"])
            self.assertEqual(back.metadata["compression"], "zip")
            self.assertEqual(back.metadata["exr_metadata"]["frame"], 12)

    def test_view_layers_zip(self):
        layers = p.render_view_layers(
            demo_scene(),
            {"bg": {"objects": ["ground", "matte"]},
             "fg": {"objects": ["gold"], "background": False}},
            width=96, height=54, names=NAMES, passes=["color", "ao"])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "layers.exr")
            p.save_view_layers_exr(layers, path, compression="zip")
            ch = p.read_exr(path)
            self.assertIn("bg.ao.Y", ch)
            self.assertIn("fg.color.R", ch)
            np.testing.assert_array_equal(ch["bg.ao.Y"], layers["bg"].ao)


class TestCryptomatteDepth(unittest.TestCase):
    def test_supersampled_fractional_edges(self):
        ss = cm.cryptomatte_supersampled(demo_scene(), width=160,
                                         height=90, samples=4,
                                         names=NAMES)
        self.assertEqual(sorted(ss.names), sorted(NAMES))
        total = 0.0
        for name in NAMES:
            matte = ss.matte(name)
            self.assertEqual(matte.shape, (90, 160))
            total += float(matte.sum())
        gold = ss.matte("gold")
        partial = int(((gold > 0) & (gold < 1)).sum())
        self.assertGreater(partial, 20)          # AA edges exist
        self.assertTrue(set(np.unique(gold[gold > 0])) <=
                        {0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375,
                         0.4375, 0.5, 0.5625, 0.625, 0.6875, 0.75,
                         0.8125, 0.875, 0.9375, 1.0})
        self.assertLessEqual(total, 160 * 90)    # coverage conserved
        # hard-edged pass has no partial pixels by contrast
        hard = cm.cryptomatte_from_passes(
            p.render_passes(demo_scene(), width=160, height=90,
                            names=NAMES))
        self.assertEqual(int(((hard.matte("gold") > 0)
                              & (hard.matte("gold") < 1)).sum()), 0)
        # coverage agrees with the hard matte area within edge error
        self.assertAlmostEqual(float(gold.sum()),
                               float(hard.matte("gold").sum()), delta=12)

    def test_supersampled_material_union_and_invert(self):
        ss = cm.cryptomatte_supersampled(
            demo_scene(), width=160, height=90, samples=2, names=NAMES,
            kind="material",
            labels={"ground": "stone", "matte": "clay", "gold": "metal",
                    "glass": "glass", "lamp": "metal"})
        self.assertEqual(ss.layer_name, "CryptoMaterial")
        self.assertIn("metal", ss.names)
        metal = ss.matte("metal")
        self.assertGreater(int(((metal > 0) & (metal < 1)).sum()), 10)
        np.testing.assert_allclose(ss.matte("metal", invert=True),
                                   1.0 - metal, atol=1e-5)

    def test_supersampled_errors(self):
        for kw in ({"samples": 0}, {"samples": 5},
                   {"width": 640, "height": 360, "samples": 4},
                   {"passes": ["color"]}):
            with self.assertRaises(cm.CryptomatteError, msg=str(kw)):
                cm.cryptomatte_supersampled(demo_scene(), names=NAMES,
                                            **kw)

    def test_material_kind_without_labels(self):
        r = render(passes=["color", "object_id"],
                   material_labels={"gold": "metal", "lamp": "metal"})
        crypto = r.cryptomatte(kind="material")  # labels ride the result
        self.assertIn("metal", crypto.names)
        gold = r.object_id == ID["gold"]
        lamp = r.object_id == ID["lamp"]
        np.testing.assert_array_equal(crypto.matte("metal") > 0,
                                      gold | lamp)

    def test_exr_loader_roundtrip_zip(self):
        ss = cm.cryptomatte_supersampled(demo_scene(), width=160,
                                         height=90, samples=2,
                                         names=NAMES)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "crypto.exr")
            ss.save_exr(path, compression="zip")
            loaded = cm.load_cryptomatte_exr(path)
            self.assertEqual(loaded.names, ss.names)
            self.assertEqual(loaded.manifest, ss.manifest)
            self.assertEqual((loaded.width, loaded.height), (160, 90))
            np.testing.assert_array_equal(loaded.matte("gold"),
                                          ss.matte("gold"))

    def test_exr_loader_multi_kind_and_corrupt_manifest(self):
        r = render(passes=["color", "object_id"])
        obj = r.cryptomatte()
        mat = r.cryptomatte(kind="material",
                            labels={n: f"m_{n}" for n in NAMES})
        channels = {**obj.channels(), **mat.channels()}
        meta = {**obj.metadata(), **mat.metadata()}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "both.exr")
            p.write_exr(path, channels, metadata=meta, compression="zip")
            with self.assertRaises(cm.CryptomatteError):
                cm.load_cryptomatte_exr(path)  # ambiguous: pick a kind
            loaded = cm.load_cryptomatte_exr(path,
                                             layer_name="CryptoMaterial")
            self.assertEqual(loaded.names, mat.names)
            # corrupt one manifest id -> loud failure, not a wrong matte
            bad = dict(meta)
            manifest = json.loads(bad["cryptomatte/CryptoObject/manifest"])
            manifest["gold"] = "deadbeef"
            bad["cryptomatte/CryptoObject/manifest"] = json.dumps(manifest)
            p.write_exr(path, channels, metadata=bad)
            with self.assertRaises(cm.CryptomatteError):
                cm.load_cryptomatte_exr(path, layer_name="CryptoObject")

    def test_exr_loader_no_manifest(self):
        r = render(passes=["color", "object_id"])
        crypto = r.cryptomatte()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bare.exr")
            p.write_exr(path, crypto.channels())  # no manifest metadata
            loaded = cm.load_cryptomatte_exr(path)
            self.assertEqual(loaded.layer_name, "CryptoObject")
            self.assertEqual(loaded.manifest, {})
            np.testing.assert_array_equal(loaded.matte("gold"),
                                          crypto.matte("gold"))


if __name__ == "__main__":
    unittest.main()
