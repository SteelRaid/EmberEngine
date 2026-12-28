"""Tests for contrib/ashen_easy/passes.py (stdlib unittest).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_passes.py -v
"""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ashen_easy/
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # contrib/
import numpy as np  # noqa: E402

from ashen_easy.scene_easy import EasyScene, make_scene  # noqa: E402
import passes as p  # noqa: E402

W, H = 160, 90


def demo_scene():
    return make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "at": [-1.7, 0, 0]},
        {"shape": "sphere", "radius": 0.7, "at": [0.3, 0, 0],
         "color": "teal", "sides": 20},
        {"shape": "cylinder", "radius": 0.32, "height": 1.7,
         "at": [2.0, 0, 0], "color": "gold", "sides": 20},
    ], lighting="studio", camera="hero", distance=9)


def demo_result(**kw):
    kw.setdefault("emission", {3: ("#ffb347", 3.0)})
    kw.setdefault("names", ["ground", "box", "sphere", "lamp"])
    return p.render_passes(demo_scene(), width=W, height=H, **kw)


class TestRenderPasses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_result()

    def test_all_five_passes_shapes_and_dtypes(self):
        r = self.r
        self.assertEqual(r.names(),
                         ["color", "depth", "normal", "object_id", "emission"])
        self.assertEqual(r.color.shape, (H, W, 4))
        self.assertEqual(r.depth.shape, (H, W))
        self.assertEqual(r.normal.shape, (H, W, 3))
        self.assertEqual(r.object_id.shape, (H, W))
        self.assertEqual(r.emission.shape, (H, W, 3))
        for arr in (r.color, r.depth, r.normal, r.emission):
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.isfinite(arr).all())
        self.assertEqual(r.object_id.dtype, np.int32)

    def test_object_ids_cover_every_object_plus_background(self):
        ids, counts = np.unique(self.r.object_id, return_counts=True)
        self.assertEqual(ids.tolist(), [0, 1, 2, 3, 4])  # sky, ground, 3 objs
        self.assertTrue((counts > 50).all(), counts)
        self.assertEqual([o["name"] for o in self.r.objects],
                         ["ground", "box", "sphere", "lamp"])
        self.assertEqual([o["id"] for o in self.r.objects], [1, 2, 3, 4])

    def test_alpha_and_depth_agree_with_background(self):
        r = self.r
        sky = r.object_id == 0
        self.assertTrue(sky.any() and (~sky).any())
        self.assertTrue((r.color[..., 3][sky] == 0).all())
        self.assertTrue((r.color[..., 3][~sky] == 1).all())
        self.assertTrue((r.depth[sky] == r.metadata["far"]).all())
        self.assertTrue((r.depth[~sky] < 30).all())       # metres, not 0..1
        self.assertGreater(float(r.depth[~sky].min()), 3.0)
        self.assertTrue((r.normal[sky] == 0).all())

    def test_normals_are_unit_length_on_hits(self):
        lengths = np.linalg.norm(self.r.normal, axis=-1)
        hit = self.r.object_id > 0
        self.assertLess(float(np.abs(lengths[hit] - 1).max()), 1e-5)
        # ground top faces +Z in world space
        ground = self.r.object_id == 1
        self.assertGreater(float(self.r.normal[..., 2][ground].mean()), 0.9)

    def test_emission_only_on_lamp_and_hdr_in_color(self):
        r = self.r
        lit = (r.emission > 0).any(-1)
        self.assertTrue(lit.any())
        self.assertTrue((r.object_id[lit] == 4).all())
        self.assertAlmostEqual(float(r.emission.max()), 3.0, places=5)
        self.assertGreater(float(r.color[..., 0][lit].max()), 3.0)  # HDR > 1
        self.assertTrue((r.emission[r.object_id == 2] == 0).all())

    def test_nearer_object_wins_depth_and_id(self):
        scene, cam = make_scene([
            {"shape": "box", "size": [3, 1, 3], "color": "blue",
             "at": [0, 2.5, 0]},
            {"shape": "box", "size": [1.5, 1, 1.5], "color": "red",
             "at": [0, -1.0, 0]},
        ], ground=None, camera="front", target=(0, 0, 1.2), distance=9)
        r = p.render_passes((scene, cam), width=96, height=54)
        centre = r.object_id[27, 48]
        self.assertEqual(int(centre), 2)  # red box in front (no ground)
        red = r.depth[r.object_id == 2]
        blue = r.depth[r.object_id == 1]
        self.assertLess(float(red.mean()), float(blue.mean()))

    def test_subset_and_aliases(self):
        r = demo_result(passes=["combined", "z", "object_index"])
        self.assertEqual(r.names(), ["color", "depth", "object_id"])
        self.assertIsNone(r.normal)
        with self.assertRaises(p.PassError):
            r["normal"]
        with self.assertRaises(p.PassError):
            demo_result(passes=["velocity"])
        with self.assertRaises(p.PassError):
            demo_result(passes=[])

    def test_deterministic(self):
        again = demo_result()
        for name in p.PASS_NAMES:
            self.assertTrue(np.array_equal(getattr(self.r, name),
                                           getattr(again, name)), name)

    def test_easy_scene_input_and_no_background(self):
        builder = (EasyScene(lighting="studio", ground="cream")
                   .sphere(radius=0.8, at=(0, 0, 0), color="red", sides=20)
                   .camera("hero", distance=8))
        r = p.render_passes(builder, width=96, height=54, background=False)
        sky = r.object_id == 0
        self.assertTrue((r.color[sky] == 0).all())

    def test_camera_space_normals(self):
        r = demo_result(normal_space="camera")
        lengths = np.linalg.norm(r.normal, axis=-1)
        hit = r.object_id > 0
        self.assertLess(float(np.abs(lengths[hit] - 1).max()), 1e-5)
        # camera-space +Z points back toward the viewer: hits face it
        self.assertGreater(float(r.normal[..., 2][hit].mean()), 0.3)
        with self.assertRaises(p.PassError):
            demo_result(normal_space="tangent")

    def test_stats_and_describe_are_json_ready(self):
        stats = self.r.stats()
        json.dumps(stats)
        json.dumps(p.describe())
        self.assertEqual(stats["object_id"]["unique_ids"], [0, 1, 2, 3, 4])
        self.assertEqual(sum(stats["object_id"]["pixels_per_id"].values()),
                         W * H)
        self.assertGreater(stats["color"]["hdr_pixels_over_1"], 0)
        self.assertGreater(stats["emission"]["lit_pixels"], 0)


class TestEmissionAndIds(unittest.TestCase):
    def test_emission_spec_forms(self):
        by_name = demo_result(emission={"lamp": (1.0, 0.5, 0.0, 2.0)})
        self.assertAlmostEqual(float(by_name.emission.max()), 2.0, places=5)
        by_dict = demo_result(emission={2: {"color": "#00ff00",
                                            "strength": 1.5}})
        self.assertAlmostEqual(float(by_dict.emission[..., 1].max()), 1.5,
                               places=5)
        by_list = demo_result(emission=[None, None, None, "#ffffff"])
        self.assertAlmostEqual(float(by_list.emission.max()), 1.0, places=5)
        none = demo_result(emission=None)
        self.assertEqual(float(none.emission.max()), 0.0)

    def test_emission_errors_explain_themselves(self):
        for bad in ({99: "#ffffff"}, {"nope": "#ffffff"},
                    {3: ("#fff", 1.0)}, {3: ("#ffffff", -1)},
                    {3: (1.0, -0.5, 0.0)}, {3: 42}, ["#ffffff"]):
            with self.assertRaises(p.PassError, msg=repr(bad)):
                demo_result(emission=bad)

    def test_material_emission_attribute_honoured(self):
        scene, cam = demo_scene()
        scene.objects[2].material = SimpleNamespace(
            color="#448380", roughness=0.5, metallic=0.0,
            emission="#ff0000", emission_strength=2.5)
        r = p.render_passes((scene, cam), width=W, height=H)
        self.assertAlmostEqual(float(r.emission[..., 0].max()), 2.5, places=5)
        lit = (r.emission > 0).any(-1)
        self.assertTrue((r.object_id[lit] == 3).all())  # the sphere

    def test_custom_object_ids(self):
        r = demo_result(object_ids={"ground": 10, "lamp": 99})
        self.assertEqual(sorted(np.unique(r.object_id).tolist()),
                         [0, 2, 3, 10, 99])
        r2 = demo_result(object_ids=[5, 6, 7, 8])
        self.assertEqual(sorted(np.unique(r2.object_id).tolist()),
                         [0, 5, 6, 7, 8])
        for bad in ([1, 1, 2, 3], [0, 2, 3, 4], [1, 2, 3], {"ghost": 7}):
            with self.assertRaises(p.PassError, msg=repr(bad)):
                demo_result(object_ids=bad)

    def test_names_validation(self):
        with self.assertRaises(p.PassError):
            demo_result(names=["only"])
        with self.assertRaises(p.PassError):
            demo_result(names=["a", "a", "b", "c"])


class TestGuards(unittest.TestCase):
    def test_resolution_cap(self):
        for w, h in ((1281, 10), (1280, 721), (0, 90), (160.5, 90)):
            with self.assertRaises(p.PassError, msg=f"{w}x{h}"):
                p.render_passes(demo_scene(), width=w, height=h)

    def test_bad_source(self):
        for bad in (None, [{"shape": "box"}], (object(), object())):
            with self.assertRaises(p.PassError, msg=repr(bad)):
                p.render_passes(bad, width=32, height=18)

    def test_extra_aov_validation(self):
        ok = demo_result(extra_aovs={"mask": np.ones((H, W), np.float32)})
        self.assertEqual(ok["mask"].shape, (H, W))
        for bad in ({"mask": np.ones((4, 4))}, {"color": np.ones((H, W))},
                    {"mask": np.full((H, W), np.nan)}):
            with self.assertRaises(p.PassError, msg=str(list(bad))):
                demo_result(extra_aovs=bad)


class TestExr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_result(extra_aovs={
            "mask": (np.arange(H * W).reshape(H, W) / (H * W)).astype("float32")})

    def test_float_exr_roundtrip_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "passes.exr")
            self.r.save_exr(path)
            header = p.read_exr_header(path)
            self.assertEqual((header["width"], header["height"]), (W, H))
            self.assertEqual(len(header["channels"]), 13)  # 12 passes + mask
            self.assertEqual(header["channels"]["object_id.ID"], "uint")
            self.assertEqual(header["channels"]["color.R"], "float")
            ch = p.read_exr(path)
            self.assertTrue(np.array_equal(ch["color.R"], self.r.color[..., 0]))
            self.assertTrue(np.array_equal(ch["depth.Z"], self.r.depth))
            self.assertTrue(np.array_equal(ch["normal.Y"],
                                           self.r.normal[..., 1]))
            self.assertTrue(np.array_equal(
                ch["object_id.ID"], self.r.object_id.astype(np.uint32)))
            self.assertTrue(np.array_equal(ch["mask.Y"], self.r.extra_aovs["mask"]))
            self.assertGreater(float(ch["emission.R"].max()), 1.0)  # HDR kept

    def test_load_exr_rebuilds_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "passes.exr")
            p.save_exr(self.r, path)
            loaded = p.load_exr(path)
            self.assertEqual(loaded.names(), list(p.PASS_NAMES))
            self.assertTrue(np.array_equal(loaded.color, self.r.color))
            self.assertTrue(np.array_equal(loaded.object_id,
                                           self.r.object_id))
            self.assertIn("mask", loaded.extra_aovs)

    def test_half_exr_roundtrip_approx(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "half.exr")
            self.r.save_exr(path, half=True)
            header = p.read_exr_header(path)
            self.assertEqual(header["channels"]["color.R"], "half")
            self.assertEqual(header["channels"]["object_id.ID"], "uint")
            ch = p.read_exr(path)
            self.assertTrue(np.allclose(ch["emission.R"],
                                        self.r.emission[..., 0], atol=2e-3))
            self.assertTrue(np.array_equal(
                ch["object_id.ID"], self.r.object_id.astype(np.uint32)))

    def test_standalone_channels_hdr_and_negative(self):
        channels = {"a.R": np.array([[0.0, 4.5], [-1.25, 1e4]], np.float32),
                    "a.ID": np.array([[0, 7], [42, 2**31]], np.uint32)}
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "x.exr")
            p.write_exr(path, channels)
            back = p.read_exr(path)
            self.assertTrue(np.array_equal(back["a.R"], channels["a.R"]))
            self.assertTrue(np.array_equal(back["a.ID"], channels["a.ID"]))

    def test_exr_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.exr"
            bad.write_bytes(b"not an exr at all........")
            with self.assertRaises(p.PassError):
                p.read_exr(str(bad))
            good = str(Path(tmp) / "good.exr")
            p.write_exr(good, {"a.R": np.zeros((4, 4), np.float32)})
            truncated = Path(tmp) / "trunc.exr"
            truncated.write_bytes(Path(good).read_bytes()[:40])
            with self.assertRaises(p.PassError):
                p.read_exr(str(truncated))
        with self.assertRaises(p.PassError):  # mismatched shapes
            p.write_exr("/tmp/never.exr", {"a.R": np.zeros((2, 2)),
                                           "b.R": np.zeros((3, 3))})
        with self.assertRaises(p.PassError):  # negative uint channel
            p.write_exr("/tmp/never.exr",
                        {"a.ID": np.array([[-1]], dtype=np.int32)})
        with self.assertRaises(p.PassError):  # no channels
            p.write_exr("/tmp/never.exr", {})


class TestPreviews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_result()

    def test_preview_each_pass(self):
        for name in p.PASS_NAMES:
            img = self.r.preview(name)
            self.assertEqual(img.shape, (H, W, 3), name)
            self.assertEqual(img.dtype, np.uint8, name)
            # emission is flat by design (black + lamp); others are graded
            self.assertGreater(len(np.unique(img.reshape(-1, 3), axis=0)),
                               1 if name == "emission" else 3, name)
        # object-id preview: sky black, each object one flat colour
        ids_img = self.r.preview("object_id")
        self.assertTrue((ids_img[self.r.object_id == 0] == 0).all())
        lamp_colours = np.unique(ids_img[self.r.object_id == 4].reshape(-1, 3),
                                 axis=0)
        self.assertEqual(len(lamp_colours), 1)

    def test_contact_sheet_and_previews_are_real_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = self.r.contact_sheet(str(Path(tmp) / "sheet.png"))
            data = Path(sheet).read_bytes()
            self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
            width, height = struct.unpack(">II", data[16:24])
            self.assertGreater(width, W)
            self.assertGreater(height, H)
            paths = self.r.save_previews(str(Path(tmp) / "previews"))
            self.assertEqual(len(paths), 5)
            for path in paths:
                self.assertTrue(Path(path).read_bytes()
                                .startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
