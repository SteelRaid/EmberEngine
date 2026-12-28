"""Tests for contrib/ashen_easy/cryptomatte.py + EXR metadata.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_cryptomatte.py -v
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


def overlap():
    hero = np.zeros((4, 4)); hero[:, :2] = 1; hero[:, 2] = 0.6
    tree = np.zeros((4, 4)); tree[:, 2] = 0.4; tree[:, 3] = 1
    return {"hero": hero, "tree": tree}


class TestHash(unittest.TestCase):
    def test_murmur3_known_values(self):
        self.assertEqual(cm.murmur3_32(""), 0)
        self.assertEqual(cm.murmur3_32("hello"), 0x248BFA47)
        self.assertEqual(cm.murmur3_32(b"hello"), cm.murmur3_32("hello"))

    def test_id_float_range_and_manifest_hex(self):
        for name in ("hero", "tree", "object_2", "Cube.001"):
            value = cm.id_float(name)
            self.assertTrue(1.0 <= value < 2.0, name)
            bits = int(cm.id_hex(name), 16)
            self.assertEqual(float(np.array([bits], np.uint32)
                                   .view(np.float32)[0]), value)
        self.assertNotEqual(cm.id_float("hero"), cm.id_float("tree"))


class TestEncodeExtract(unittest.TestCase):
    def test_ranked_pairs_and_mattes(self):
        crypto = cm.encode_cryptomatte(overlap(), levels=1)
        layer = crypto.layers["CryptoObject00"]
        self.assertEqual(layer.shape, (4, 4, 4))
        self.assertEqual(layer.dtype, np.float32)
        # shared pixel: hero 0.6 ranked first, tree 0.4 second
        self.assertEqual(float(layer[0, 2, 0]), cm.id_float("hero"))
        self.assertAlmostEqual(float(layer[0, 2, 1]), 0.6, places=6)
        self.assertEqual(float(layer[0, 2, 2]), cm.id_float("tree"))
        self.assertAlmostEqual(float(layer[0, 2, 3]), 0.4, places=6)
        np.testing.assert_allclose(crypto.matte("hero")[0],
                                   [1, 1, 0.6, 0], atol=1e-6)
        np.testing.assert_allclose(crypto.matte("tree")[0],
                                   [0, 0, 0.4, 1], atol=1e-6)
        np.testing.assert_allclose(crypto.matte(["hero", "tree"]),
                                   np.ones((4, 4)), atol=1e-6)

    def test_levels_drop_lowest_ranked(self):
        cov = {name: np.full((2, 2), v) for name, v in
               (("a", 0.5), ("b", 0.3), ("c", 0.2))}
        one = cm.encode_cryptomatte(cov, levels=1)   # 2 slots: c dropped
        self.assertEqual(float(one.matte("c").max()), 0.0)
        two = cm.encode_cryptomatte(cov, levels=2)   # 4 slots: c kept
        self.assertAlmostEqual(float(two.matte("c")[0, 0]), 0.2, places=6)
        self.assertEqual(sorted(two.layers),
                         ["CryptoObject00", "CryptoObject01"])

    def test_stats_preview_describe(self):
        crypto = cm.encode_cryptomatte(overlap())
        stats = crypto.stats()
        self.assertAlmostEqual(stats["objects"]["hero"]["coverage_pixels"],
                               10.4, places=5)
        self.assertEqual(stats["objects"]["tree"]["full_pixels"], 4)
        preview = crypto.preview()
        self.assertEqual(preview.shape, (4, 4, 3))
        self.assertFalse(np.array_equal(preview[0, 0], preview[0, 3]))
        json.dumps(crypto.describe())
        json.dumps(cm.describe())

    def test_errors(self):
        with self.assertRaises(cm.CryptomatteError):
            cm.encode_cryptomatte({})
        with self.assertRaises(cm.CryptomatteError):
            cm.encode_cryptomatte({"a": np.zeros((2, 2)),
                                   "b": np.zeros((3, 3))})
        with self.assertRaises(cm.CryptomatteError):
            cm.encode_cryptomatte({"a": np.full((2, 2), 1.5)})
        with self.assertRaises(cm.CryptomatteError):
            cm.encode_cryptomatte(overlap(), levels=0)
        crypto = cm.encode_cryptomatte(overlap())
        with self.assertRaisesRegex(cm.CryptomatteError, "hero"):
            crypto.matte("villain")


class TestObjectIdAndExr(unittest.TestCase):
    def test_from_object_id_with_coverage(self):
        oid = np.array([[0, 1, 2], [1, 1, 2]], dtype=np.int32)
        alpha = np.array([[0, 1, 0.5], [1, 0.25, 1]], dtype=np.float32)
        crypto = cm.cryptomatte_from_object_id(
            oid, {1: "box", 2: "ball"}, coverage=alpha)
        np.testing.assert_allclose(crypto.matte("box"),
                                   [[0, 1, 0], [1, 0.25, 0]], atol=1e-6)
        np.testing.assert_allclose(crypto.matte("ball"),
                                   [[0, 0, 0.5], [0, 0, 1]], atol=1e-6)
        # list form indexed by id
        crypto2 = cm.cryptomatte_from_object_id(oid, [None, "box", "ball"])
        self.assertEqual(crypto2.names, ["ball", "box"])
        with self.assertRaises(cm.CryptomatteError):
            cm.cryptomatte_from_object_id(oid, {1: "box"})  # id 2 unnamed
        with self.assertRaises(cm.CryptomatteError):
            cm.cryptomatte_from_object_id(np.zeros((2, 2), np.int32), {})

    def test_exr_roundtrip_with_manifest_metadata(self):
        crypto = cm.encode_cryptomatte(overlap(), levels=2)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "crypto.exr")
            crypto.save_exr(path)
            header = p.read_exr_header(path)
            channels = p.read_exr(path)
        self.assertEqual(sorted(channels),
                         [f"CryptoObject0{i}.{s}" for i in (0, 1)
                          for s in "ABGR"])
        manifest = json.loads(
            header["metadata"]["cryptomatte/CryptoObject/manifest"])
        self.assertEqual(manifest, crypto.manifest)
        self.assertEqual(
            header["metadata"]["cryptomatte/CryptoObject/conversion"],
            "uint32_to_float32")
        matte = cm.extract_matte(channels, "tree", manifest=manifest)
        np.testing.assert_allclose(matte, crypto.matte("tree"), atol=1e-6)

    def test_write_exr_metadata_validation(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "m.exr")
            p.write_exr(path, {"a.R": np.zeros((2, 2), np.float32)},
                        metadata={"shot": "010", "cryptomatte/X/name": "X"})
            header = p.read_exr_header(path)
            self.assertEqual(header["metadata"]["shot"], "010")
            with self.assertRaises(p.PassError):
                p.write_exr(path, {"a.R": np.zeros((2, 2), np.float32)},
                            metadata={"channels": "nope"})


class TestPassesIntegration(unittest.TestCase):
    def test_real_scene_matte_matches_object_id(self):
        from scene_easy import make_scene
        scene, camera = make_scene([
            {"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
            {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1],
             "color": "teal"},
        ])
        result = p.render_passes((scene, camera), width=160, height=90,
                                 names=["ground", "box", "ball"])
        crypto = result.cryptomatte()
        self.assertEqual(crypto.names, ["ball", "box", "ground"])
        for obj in result.objects:
            matte = crypto.matte(obj["name"])
            expected = (result.object_id == obj["id"]).astype(np.float32)
            np.testing.assert_allclose(matte, expected, atol=1e-6)
            self.assertGreater(float(matte.sum()), 0, obj["name"])
        # mattes partition the covered pixels; sky is in none of them
        total = sum(crypto.matte(n) for n in crypto.names)
        np.testing.assert_allclose(
            total, (result.object_id > 0).astype(np.float32), atol=1e-6)
        # and the matte drives a compositor branch (grade only the ball)
        import compositor as c
        img = np.clip(result.color[..., :3], 0, 1)
        graded = c.comp(img, c.masked(c.color_balance(gain=(2, 1, 1)),
                                      crypto.matte("ball")))
        ball = result.object_id == 3
        self.assertGreater(float(graded[..., 0][ball].mean()),
                           float(img[..., 0][ball].mean()))
        self.assertTrue(np.allclose(graded[~ball], img[~ball]))


if __name__ == "__main__":
    unittest.main()
