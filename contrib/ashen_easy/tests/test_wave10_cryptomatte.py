"""Wave-10 tests: cryptomatte depth / material / asset / rank.

Rank is coverage (never depth or insertion luck), material/asset kinds
union objects sharing a label, and mattes agree with the depth pass on
a real scene. Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_wave10_cryptomatte.py -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
import cryptomatte as cm  # noqa: E402
import numpy as np  # noqa: E402
import passes as p  # noqa: E402
from scene_easy import make_scene  # noqa: E402

NAMES = ["ground", "box", "sphere", "lamp"]
MATERIALS = {"ground": "stone", "box": "gold", "sphere": "gold",
             "lamp": "glass"}


def demo_result():
    scene, camera = make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "at": [-1.7, 0, 0]},
        {"shape": "sphere", "radius": 0.7, "at": [0.3, 0, 0],
         "color": "teal", "sides": 20},
        {"shape": "cylinder", "radius": 0.32, "height": 1.7,
         "at": [2.0, 0, 0], "color": "gold", "sides": 20},
    ], lighting="studio", camera="hero", distance=9)
    return p.render_passes((scene, camera), width=160, height=90,
                           names=NAMES,
                           passes=["color", "depth", "object_id",
                                   "position"])


class TestRank(unittest.TestCase):
    def test_rank_is_coverage_not_depth_or_input_order(self):
        # "near" is listed first and would win on depth, but at pixel 0
        # it covers less, so it must rank second there -- and first at
        # pixel 1 where its coverage is higher.
        cov = {"near": np.array([[0.25, 0.75]]),
               "far": np.array([[0.75, 0.25]])}
        layer = cm.encode_cryptomatte(cov, levels=1).layers["CryptoObject00"]
        self.assertEqual(float(layer[0, 0, 0]), cm.id_float("far"))
        self.assertEqual(float(layer[0, 0, 2]), cm.id_float("near"))
        self.assertEqual(float(layer[0, 1, 0]), cm.id_float("near"))
        self.assertEqual(float(layer[0, 1, 2]), cm.id_float("far"))

    def test_slots_descending_and_topk_sum_preserved(self):
        rng = np.random.default_rng(10)
        raw = rng.random((5, 12, 16))
        raw /= raw.sum(axis=0, keepdims=True)  # coverage partitions 1
        names = [f"obj_{i}" for i in range(5)]
        crypto = cm.encode_cryptomatte(
            {n: raw[i] for i, n in enumerate(names)}, levels=2)  # 4 slots
        slots = np.stack([crypto.layers[k][..., [1, 3]]
                          for k in sorted(crypto.layers)], axis=2)
        ranked = slots.reshape(12, 16, 4)
        self.assertTrue((np.diff(ranked, axis=2) <= 1e-6).all())
        extracted = sum(crypto.matte(n) for n in names)
        top4 = np.sort(raw, axis=0)[::-1][:4].sum(axis=0)
        np.testing.assert_allclose(extracted, top4, atol=1e-6)
        self.assertLess(float(extracted.mean()), 0.99)  # 5th rank dropped

    def test_tie_rank_is_stable_input_order(self):
        cov = {n: np.full((2, 2), 0.3) for n in ("a", "b", "c")}
        one = cm.encode_cryptomatte(cov, levels=1)
        self.assertAlmostEqual(float(one.matte("a")[0, 0]), 0.3, places=6)
        self.assertAlmostEqual(float(one.matte("b")[0, 0]), 0.3, places=6)
        self.assertEqual(float(one.matte("c").max()), 0.0)
        flipped = cm.encode_cryptomatte(
            {n: cov[n] for n in ("c", "b", "a")}, levels=1)
        self.assertEqual(float(flipped.matte("a").max()), 0.0)
        self.assertAlmostEqual(float(flipped.matte("c")[0, 0]), 0.3,
                               places=6)

    def test_seven_names_levels3_drops_only_lowest(self):
        values = [0.30, 0.25, 0.20, 0.10, 0.07, 0.05, 0.03]
        cov = {f"n{i}": np.full((3, 3), v) for i, v in enumerate(values)}
        crypto = cm.encode_cryptomatte(cov, levels=3)  # 6 slots
        self.assertEqual(sorted(crypto.layers),
                         [f"CryptoObject0{i}" for i in range(3)])
        for i, v in enumerate(values[:-1]):
            self.assertAlmostEqual(float(crypto.matte(f"n{i}")[0, 0]), v,
                                   places=6)
        self.assertEqual(float(crypto.matte("n6").max()), 0.0)
        total = sum(crypto.matte(f"n{i}") for i in range(7))
        np.testing.assert_allclose(total, 0.97, atol=1e-6)

    def test_zero_coverage_slot_has_id_zero(self):
        crypto = cm.encode_cryptomatte(
            {"empty": np.zeros((2, 2)), "half": np.full((2, 2), 0.5)},
            levels=1)
        layer = crypto.layers["CryptoObject00"]
        self.assertEqual(float(layer[0, 0, 0]), cm.id_float("half"))
        self.assertEqual(float(layer[0, 0, 2]), 0.0)   # no object
        self.assertEqual(float(layer[0, 0, 3]), 0.0)
        self.assertEqual(float(crypto.matte("empty").max()), 0.0)


class TestSharedMaterialAssetLabels(unittest.TestCase):
    OID = np.array([[0, 1, 2, 3], [1, 1, 2, 3]], dtype=np.int32)

    def test_shared_label_unions_instead_of_overwriting(self):
        alpha = np.array([[0, 1, 0.5, 1], [1, 0.25, 1, 0.5]],
                         dtype=np.float32)
        crypto = cm.cryptomatte_from_object_id(
            self.OID, {1: "gold", 2: "gold", 3: "stone"}, coverage=alpha,
            layer_name="CryptoMaterial")
        self.assertEqual(crypto.names, ["gold", "stone"])
        self.assertEqual(sorted(crypto.layers), ["CryptoMaterial00"])
        np.testing.assert_allclose(
            crypto.matte("gold"),
            [[0, 1, 0.5, 0], [1, 0.25, 1, 0]], atol=1e-6)
        np.testing.assert_allclose(
            crypto.matte("stone"), [[0, 0, 0, 1], [0, 0, 0, 0.5]],
            atol=1e-6)
        total = crypto.matte("gold") + crypto.matte("stone")
        np.testing.assert_allclose(
            total, np.where(self.OID > 0, alpha, 0), atol=1e-6)

    def test_shared_label_list_form_and_unseen_object(self):
        crypto = cm.cryptomatte_from_object_id(
            self.OID, [None, "set_a", "set_a", "set_a"],
            layer_name="CryptoAsset")
        self.assertEqual(crypto.names, ["set_a"])
        np.testing.assert_allclose(crypto.matte("set_a"),
                                   (self.OID > 0).astype(np.float32),
                                   atol=1e-6)
        # A label whose objects are all off-screen is not in the manifest.
        partial = cm.cryptomatte_from_object_id(
            np.array([[0, 1]], dtype=np.int32),
            {1: "gold", 2: "gold", 3: "stone"})
        self.assertEqual(partial.names, ["gold"])
        with self.assertRaises(cm.CryptomatteError):
            partial.matte("stone")


class TestPassesKindsAndDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_result()

    def test_object_kind_unchanged_by_default(self):
        crypto = self.r.cryptomatte()
        self.assertEqual(crypto.layer_name, "CryptoObject")
        self.assertEqual(crypto.names, sorted(NAMES))
        self.assertEqual(sorted(crypto.layers),
                         [f"CryptoObject0{i}" for i in range(3)])

    def test_material_kind_unions_shared_material(self):
        crypto = self.r.cryptomatte(kind="material", labels=MATERIALS)
        self.assertEqual(crypto.layer_name, "CryptoMaterial")
        self.assertEqual(crypto.names, ["glass", "gold", "stone"])
        gold = np.isin(self.r.object_id, [2, 3]).astype(np.float32)
        np.testing.assert_allclose(crypto.matte("gold"), gold, atol=1e-6)
        self.assertGreater(float(gold.sum()), 100)
        total = sum(crypto.matte(n) for n in crypto.names)
        np.testing.assert_allclose(
            total, (self.r.object_id > 0).astype(np.float32), atol=1e-6)
        self.assertEqual(sorted(crypto.channels()),
                         [f"CryptoMaterial0{i}.{s}" for i in range(3)
                          for s in "ABGR"])
        meta = crypto.metadata()
        self.assertEqual(
            json.loads(meta["cryptomatte/CryptoMaterial/manifest"]),
            crypto.manifest)

    def test_asset_kind_by_id_and_by_list(self):
        by_id = self.r.cryptomatte(
            kind="asset",
            labels={1: "set_b", 2: "set_a", 3: "set_a", 4: "set_a"})
        self.assertEqual(by_id.layer_name, "CryptoAsset")
        np.testing.assert_allclose(
            by_id.matte("set_a"),
            (self.r.object_id >= 2).astype(np.float32), atol=1e-6)
        by_list = cm.cryptomatte_from_passes(
            self.r, kind="asset",
            labels=["set_b", "set_a", "set_a", "set_a"])
        np.testing.assert_allclose(by_list.matte("set_a"),
                                   by_id.matte("set_a"), atol=1e-6)
        self.assertEqual(by_list.manifest, by_id.manifest)

    def test_kind_and_label_errors(self):
        with self.assertRaises(cm.CryptomatteError):
            self.r.cryptomatte(kind="layer")
        # material labels now ride the PassResult (signature-derived
        # material_N, or render_passes(material_labels=...)), so
        # kind="material" works with no labels argument; asset does not
        auto = self.r.cryptomatte(kind="material")
        self.assertTrue(auto.names)
        self.assertTrue(all(n.startswith("material_")
                            for n in auto.names))
        with self.assertRaisesRegex(cm.CryptomatteError, "labels="):
            self.r.cryptomatte(kind="asset")  # no labels carried
        with self.assertRaisesRegex(cm.CryptomatteError, "lamp"):
            self.r.cryptomatte(kind="material",
                               labels={"ground": "stone", "box": "gold",
                                       "sphere": "gold"})
        with self.assertRaises(cm.CryptomatteError):
            self.r.cryptomatte(kind="asset", labels=["only_one"])
        with self.assertRaises(cm.CryptomatteError):
            self.r.cryptomatte(kind="asset", labels="set_a")

    def test_matte_agrees_with_depth_pass(self):
        r = self.r
        far = float(r.metadata["far"])
        sky = r.object_id == 0
        self.assertTrue(sky.any())
        self.assertTrue((r.depth[sky] == far).all())
        crypto = r.cryptomatte(kind="material", labels=MATERIALS)
        for name in crypto.names:
            hit = crypto.matte(name) > 0
            self.assertTrue(hit.any(), name)
            self.assertTrue(np.isfinite(r.depth[hit]).all(), name)
            self.assertTrue((r.depth[hit] < far).all(), name)
        # Depth ordering ground truth: lamp median nearer than ground.
        self.assertLess(float(np.median(r.depth[r.object_id == 4])),
                        float(np.median(r.depth[r.object_id == 1])))
        # |position - eye| == depth on the shared-material matte too.
        gold = crypto.matte("gold") > 0
        eye = np.asarray(r.metadata["eye"])
        dist = np.linalg.norm(r.position[gold] - eye, axis=-1)
        self.assertLess(float(np.abs(dist - r.depth[gold]).max()), 1e-4)

    def test_material_and_depth_in_one_exr(self):
        crypto = self.r.cryptomatte(kind="material", labels=MATERIALS)
        channels = dict(crypto.channels())
        channels["depth.Z"] = self.r.depth
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "crypto_depth.exr")
            p.write_exr(path, channels, metadata=crypto.metadata())
            header = p.read_exr_header(path)
            back = p.read_exr(path)
        manifest = json.loads(
            header["metadata"]["cryptomatte/CryptoMaterial/manifest"])
        self.assertEqual(manifest, crypto.manifest)
        self.assertTrue(np.array_equal(back["depth.Z"], self.r.depth))
        matte = cm.extract_matte(back, "gold", manifest=manifest,
                                 layer_name="CryptoMaterial")
        np.testing.assert_allclose(matte, crypto.matte("gold"), atol=1e-6)
        with self.assertRaises(cm.CryptomatteError):
            cm.extract_matte(back, "gold", manifest=manifest,
                             layer_name="CryptoObject")

    def test_describe_lists_kinds(self):
        self.assertEqual(cm.describe()["kinds"], cm.CRYPTOMATTE_KINDS)
        json.dumps(cm.describe())


if __name__ == "__main__":
    unittest.main()
