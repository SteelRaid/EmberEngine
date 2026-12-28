"""Tests for contrib/ashen_easy/extlib.py (A17-3 unified runtime
external-library registry).  Run from the repo root:

    python -m unittest contrib.ashen_easy.tests.test_extlib_registry -v
    # or: python contrib/ashen_easy/tests/test_extlib_registry.py

No library is required: missing-library behaviour is forced with
EMBER_EXTLIB_DISABLE, and functional tests skipUnless the real
library is installed on this machine (never faked).
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "extlib", os.path.join(_HERE, "..", "extlib.py"))
extlib = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = extlib  # dataclasses need the module registered
_spec.loader.exec_module(extlib)

ALL = ("assimp", "pxr", "oidn", "openvdb", "embree", "alembic",
       "openexr", "blender")


class DetectTests(unittest.TestCase):
    def test_all_eight_registered(self):
        self.assertEqual(sorted(extlib.SPECS), sorted(ALL))
        d = extlib.detect(refresh=True)
        self.assertEqual(sorted(d), sorted(ALL))
        for name, entry in d.items():
            self.assertEqual(entry["name"], name)
            self.assertIsInstance(entry["available"], bool)
            self.assertFalse(entry["vendored"])
            self.assertTrue(entry["install_hint"])
            self.assertTrue(entry["capabilities"])
            if entry["available"]:
                self.assertTrue(entry["route"])
                self.assertTrue(entry["path"])
            else:
                self.assertTrue(entry["missing_reason"])

    def test_aliases_and_unknown(self):
        self.assertEqual(extlib.detect("usd")["name"], "pxr")
        self.assertEqual(extlib.detect("EXR")["name"], "openexr")
        self.assertEqual(extlib.detect("vdb")["name"], "openvdb")
        with self.assertRaises(KeyError):
            extlib.detect("not-a-library")

    def test_describe(self):
        d = extlib.describe()
        self.assertEqual(sorted(d["libraries"]), sorted(ALL))
        self.assertFalse(d["vendored"])


class GracefulMissingTests(unittest.TestCase):
    def test_disabled_library_refuses_with_hint(self):
        with mock.patch.dict(os.environ,
                             {"EMBER_EXTLIB_DISABLE": "embree,pxr"}):
            for name in ("embree", "pxr"):
                entry = extlib.detect(name, refresh=True)
                self.assertFalse(entry["available"])
                self.assertIn("EMBER_EXTLIB_DISABLE",
                              entry["missing_reason"])
                with self.assertRaises(extlib.ExtLibUnavailable) as cm:
                    extlib.load(name)
                self.assertIn("install:", str(cm.exception))
        extlib.detect(refresh=True)  # clear cache for other tests

    def test_detect_never_raises_when_all_disabled(self):
        with mock.patch.dict(
                os.environ,
                {"EMBER_EXTLIB_DISABLE": ",".join(ALL)}):
            d = extlib.detect(refresh=True)
            self.assertTrue(all(not e["available"]
                                for e in d.values()))
        extlib.detect(refresh=True)


class _FakeAPI:
    def __init__(self):
        self.extensions = {}
        self.logs = []

    def register_extension(self, kind, name, obj, replace=False):
        self.extensions[(kind, name)] = obj
        return obj

    def log(self, message):
        self.logs.append(message)


class PluginRegisterTests(unittest.TestCase):
    def test_register_only_available(self):
        api = _FakeAPI()
        result = extlib.register(api)
        d = extlib.detect()
        self.assertEqual(sorted(result["registered"]),
                         sorted(n for n in ALL if d[n]["available"]))
        self.assertEqual(sorted(result["missing"]),
                         sorted(n for n in ALL
                                if not d[n]["available"]))
        for (kind, name), handle in api.extensions.items():
            self.assertTrue(name.startswith("extlib:"))
            self.assertIsInstance(handle, extlib.ExtLib)
            self.assertTrue(d[handle.name]["available"])

    def test_register_all_disabled_registers_nothing(self):
        api = _FakeAPI()
        with mock.patch.dict(
                os.environ,
                {"EMBER_EXTLIB_DISABLE": ",".join(ALL)}):
            extlib.detect(refresh=True)
            result = extlib.register(api)
        extlib.detect(refresh=True)
        self.assertEqual(result["registered"], [])
        self.assertEqual(api.extensions, {})
        self.assertEqual(len(result["missing"]), len(ALL))


@unittest.skipUnless(extlib.available("embree"),
                     "embree not installed")
class EmbreeTests(unittest.TestCase):
    def test_triangle_hit_and_miss(self):
        emb = extlib.load("embree")
        self.assertRegex(emb.version_str(), r"^\d+\.\d+\.\d+$")
        verts = [(-1, -1, 0), (1, -1, 0), (0, 1, 0)]
        hit = emb.intersect_triangles(verts, [(0, 1, 2)],
                                      (0, 0, 1), (0, 0, -1))
        self.assertTrue(hit["hit"])
        self.assertAlmostEqual(hit["t"], 1.0, places=5)
        self.assertAlmostEqual(hit["u"], 0.25, places=5)
        self.assertAlmostEqual(hit["v"], 0.5, places=5)
        miss = emb.intersect_triangles(verts, [(0, 1, 2)],
                                       (5, 5, 1), (0, 0, -1))
        self.assertFalse(miss["hit"])
        self.assertIsNone(miss["t"])


@unittest.skipUnless(extlib.available("oidn"), "oidn not installed")
class OidnTests(unittest.TestCase):
    def test_denoise_reduces_noise(self):
        import random
        rng = random.Random(7)
        clean = [[(0.5, 0.25, 0.75)] * 32 for _ in range(32)]
        noisy = [[tuple(max(0.0, c + rng.gauss(0, 0.2)) for c in px)
                  for px in row] for row in clean]
        out = extlib.load("oidn").denoise(noisy)
        self.assertEqual((len(out), len(out[0])), (32, 32))

        def mse(a):
            return sum((a[y][x][c] - clean[y][x][c]) ** 2
                       for y in range(32) for x in range(32)
                       for c in range(3)) / (32 * 32 * 3)
        self.assertLess(mse(out), mse(noisy))


@unittest.skipUnless(extlib.available("openexr"),
                     "openexr not installed")
class OpenExrTests(unittest.TestCase):
    def test_write_read_roundtrip(self):
        exr = extlib.load("openexr")
        rows = [[(x / 3, y / 2, 0.5) for x in range(4)]
                for y in range(3)]
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "t.exr")
            exr.write_rgb(path, rows)
            header = exr.read_header(path)
            self.assertEqual((header["width"], header["height"]),
                             (4, 3))
            back = exr.read_rgb(path)
            self.assertEqual((back["width"], back["height"]), (4, 3))
            self.assertAlmostEqual(back["rows"][2][3][0], 1.0,
                                   places=5)
            self.assertAlmostEqual(back["rows"][2][3][1], 1.0,
                                   places=5)


@unittest.skipUnless(extlib.available("openvdb"),
                     "openvdb not installed")
class OpenVdbTests(unittest.TestCase):
    def test_initialize_and_sphere(self):
        vdb = extlib.load("openvdb")
        self.assertTrue(vdb.initialize()["initialized"])
        result = vdb.create_level_set_sphere(10.0, (0, 0, 0), 1.0,
                                             3.0)
        self.assertGreater(result["active_voxel_count"], 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
