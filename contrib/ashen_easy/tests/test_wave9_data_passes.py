"""Wave-9 tests: view layers + data passes (mist/uv/vector/position).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_wave9_data_passes.py -v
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

W, H = 160, 90
NAMES = ["ground", "box", "sphere", "lamp"]


def demo_scene(sphere_x=0.3, distance=9):
    return make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "at": [-1.7, 0, 0]},
        {"shape": "sphere", "radius": 0.7, "at": [sphere_x, 0, 0],
         "color": "teal", "sides": 20},
        {"shape": "cylinder", "radius": 0.32, "height": 1.7,
         "at": [2.0, 0, 0], "color": "gold", "sides": 20},
    ], lighting="studio", camera="hero", distance=distance)


def demo_all(**kw):
    kw.setdefault("passes", "all")
    kw.setdefault("names", NAMES)
    kw.setdefault("emission", {3: ("#ffb347", 3.0)})
    kw.setdefault("velocities", {"sphere": (0.25, 0.0, 0.0)})
    kw.setdefault("mist_start", 5.0)
    kw.setdefault("mist_end", 20.0)
    return p.render_passes(demo_scene(), width=W, height=H, **kw)


class TestDataPassSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_all()

    def test_all_nine_shapes_and_dtypes(self):
        r = self.r
        self.assertEqual(r.names(), list(p.ALL_PASS_NAMES))
        self.assertEqual(r.mist.shape, (H, W))
        self.assertEqual(r.uv.shape, (H, W, 2))
        self.assertEqual(r.vector.shape, (H, W, 4))
        self.assertEqual(r.position.shape, (H, W, 3))
        for name in p.DATA_PASS_NAMES:
            arr = getattr(r, name)
            self.assertEqual(arr.dtype, np.float32, name)
            self.assertTrue(np.isfinite(arr).all(), name)

    def test_default_is_still_original_five(self):
        r = p.render_passes(demo_scene(), width=64, height=36)
        self.assertEqual(r.names(), list(p.PASS_NAMES))
        self.assertIsNone(r.mist)
        with self.assertRaises(p.PassError):
            r["mist"]

    def test_data_and_alias_selection(self):
        r = demo_all(passes="data")
        self.assertEqual(r.names(), list(p.DATA_PASS_NAMES))
        r = demo_all(passes=["motion", "pos", "uvs", "mist"])
        self.assertEqual(r.names(), ["mist", "uv", "vector", "position"])
        with self.assertRaises(p.PassError):
            demo_all(passes=["velocity"])  # not an alias, by design

    def test_sky_values(self):
        r, sky = self.r, self.r.object_id == 0
        self.assertTrue(sky.any())
        self.assertTrue((r.mist[sky] == 1).all())
        for name in ("uv", "vector", "position"):
            self.assertTrue((getattr(r, name)[sky] == 0).all(), name)


class TestMistUvPosition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_all()

    def test_mist_is_exact_function_of_depth(self):
        r, hit = self.r, self.r.object_id > 0
        expect = np.clip((r.depth[hit] - 5.0) / 15.0, 0, 1)
        self.assertLess(float(np.abs(r.mist[hit] - expect).max()), 1e-6)
        # nearer lamp is less misty than the far ground median
        self.assertLess(float(np.median(r.mist[r.object_id == 4])),
                        float(np.median(r.mist[r.object_id == 1])))

    def test_mist_clamps_and_validates(self):
        near = demo_all(passes=["mist", "object_id"],
                        mist_start=0.0, mist_end=1.0)
        self.assertTrue((near.mist[near.object_id > 0] == 1).all())
        far = demo_all(passes=["mist", "object_id"],
                       mist_start=100.0, mist_end=200.0)
        self.assertTrue((far.mist[far.object_id > 0] == 0).all())
        for kw in ({"mist_start": 10, "mist_end": 10},
                   {"mist_start": -1, "mist_end": 5},
                   {"mist_start": 5, "mist_end": float("inf")}):
            with self.assertRaises(p.PassError, msg=str(kw)):
                demo_all(**kw)

    def test_uv_in_range_and_varying(self):
        r = self.r
        for oid in (2, 3, 4):  # box, sphere, lamp carry real mesh UVs
            uv = r.uv[r.object_id == oid]
            self.assertGreater(len(uv), 50)
            self.assertGreaterEqual(float(uv.min()), 0.0)
            self.assertLessEqual(float(uv.max()), 1.0)
            self.assertGreater(float(uv.std()), 0.05)  # not a flat fill
        self.assertEqual(r.metadata["uv_missing_objects"], 0)

    def test_position_reconstructs_depth(self):
        r, hit = self.r, self.r.object_id > 0
        eye = np.asarray(r.metadata["eye"])
        dist = np.linalg.norm(r.position[hit] - eye, axis=-1)
        self.assertLess(float(np.abs(dist - r.depth[hit]).max()), 1e-4)
        sphere = r.position[r.object_id == 3]
        self.assertAlmostEqual(float(sphere[:, 0].mean()), 0.3, delta=0.35)
        self.assertGreater(float(sphere[:, 2].max()), 1.0)  # top of sphere
        ground = r.position[r.object_id == 1]
        self.assertLess(abs(float(np.median(ground[:, 2]))), 0.05)


class TestVectorPass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_all()

    def test_velocity_moves_only_the_sphere(self):
        r = self.r
        sphere = np.median(r.vector[r.object_id == 3], axis=0)
        self.assertGreater(float(sphere[0]), 2.0)   # prev_dx, +x right
        self.assertGreater(float(sphere[2]), 2.0)   # next_dx
        for oid in (1, 2, 4):  # static ground/box/lamp: exactly still
            self.assertLess(float(np.abs(r.vector[r.object_id == oid]).max()),
                            1e-4)
        self.assertEqual(r.metadata["vector_source"], "velocities")

    def test_static_scene_vector_is_zero(self):
        r = demo_all(velocities=None)
        self.assertEqual(float(np.abs(r.vector).max()), 0.0)
        self.assertEqual(r.metadata["vector_source"], "static")

    def test_previous_next_source_matches_velocity(self):
        r = p.render_passes(
            demo_scene(), width=W, height=H, names=NAMES,
            passes=["vector", "object_id"],
            previous_source=demo_scene(sphere_x=0.05),
            next_source=demo_scene(sphere_x=0.55))
        sphere = np.median(r.vector[r.object_id == 3], axis=0)
        expect = np.median(self.r.vector[self.r.object_id == 3], axis=0)
        self.assertLess(float(np.abs(sphere - expect).max()), 0.25)
        self.assertLess(float(np.abs(r.vector[r.object_id == 2]).max()), 1e-4)
        self.assertEqual(r.metadata["vector_source"], "previous/next_source")

    def test_camera_motion_moves_static_objects(self):
        r = p.render_passes(
            demo_scene(distance=9), width=96, height=54, names=NAMES,
            passes=["vector", "object_id"],
            previous_source=demo_scene(distance=10))
        box = np.median(r.vector[r.object_id == 2], axis=0)
        self.assertGreater(float(np.hypot(box[0], box[1])), 0.5)
        self.assertEqual(float(np.abs(r.vector[..., 2:]).max()), 0.0)

    def test_vector_input_errors(self):
        with self.assertRaises(p.PassError):  # both motion sources
            demo_all(previous_source=demo_scene())
        with self.assertRaises(p.PassError):  # bad velocity shape
            demo_all(velocities={"sphere": (1.0, 0.0)})
        with self.assertRaises(p.PassError):  # unknown velocity object
            demo_all(velocities={"ghost": (1.0, 0.0, 0.0)})
        smaller = make_scene([{"shape": "box", "color": "red"}])
        with self.assertRaises(p.PassError):  # object count mismatch
            p.render_passes(demo_scene(), width=64, height=36,
                            passes=["vector"], previous_source=smaller)


class TestIncludeExcludeHoldout(unittest.TestCase):
    def test_exclude_and_include(self):
        r = demo_all(exclude_objects=["sphere"])
        self.assertNotIn(3, np.unique(r.object_id).tolist())
        r = demo_all(include_objects=["ground", "lamp"])
        self.assertEqual(sorted(np.unique(r.object_id).tolist()), [0, 1, 4])
        self.assertEqual(r.metadata["rendered_objects"], [0, 3])

    def test_holdout_occludes_transparently(self):
        r = demo_all(holdout_objects=["lamp"])
        lamp = r.object_id == 4
        self.assertTrue(lamp.any())                    # still in id/depth
        self.assertTrue((r.color[lamp] == 0).all())    # transparent hole
        self.assertTrue((r.emission[lamp] == 0).all())
        self.assertTrue((r.depth[lamp] < 30).all())
        self.assertTrue((r.color[r.object_id == 3][:, 3] == 1).all())

    def test_selection_errors(self):
        for kw in ({"include_objects": []},
                   {"include_objects": ["box"], "exclude_objects": ["box"]},
                   {"exclude_objects": ["box"], "holdout_objects": ["box"]},
                   {"include_objects": ["box"], "holdout_objects": ["lamp"]},
                   {"exclude_objects": ["ghost"]}):
            with self.assertRaises(p.PassError, msg=str(kw)):
                demo_all(**kw)


class TestViewLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers = p.render_view_layers(
            demo_scene(),
            {"bg": {"objects": ["ground", "box"]},
             "fg": {"objects": ["sphere", "lamp"], "background": False}},
            width=W, height=H, names=NAMES, passes="all",
            emission={3: ("#ffb347", 3.0)},
            velocities={"sphere": (0.25, 0.0, 0.0)},
            mist_start=5.0, mist_end=20.0)
        cls.full = demo_all()

    def test_layers_render_their_objects_only(self):
        self.assertEqual(list(self.layers), ["bg", "fg"])
        self.assertEqual(sorted(np.unique(
            self.layers["bg"].object_id).tolist()), [0, 1, 2])
        self.assertEqual(sorted(np.unique(
            self.layers["fg"].object_id).tolist()), [0, 3, 4])
        self.assertEqual(self.layers["fg"].metadata["view_layer"], "fg")
        # fg sky is transparent; bg sky keeps the gradient at alpha 0
        fg_sky = self.layers["fg"].object_id == 0
        self.assertTrue((self.layers["fg"].color[fg_sky] == 0).all())
        # data passes ride along per layer (sphere vector only in fg)
        self.assertGreater(float(self.layers["fg"].vector[..., 2].max()), 2.0)
        self.assertEqual(float(np.abs(self.layers["bg"].vector).max()), 0.0)

    def test_composite_rebuilds_full_render_exactly(self):
        comp = p.composite_view_layers(self.layers)
        self.assertEqual(comp.shape, (H, W, 4))
        self.assertLess(float(np.abs(comp - self.full.color).max()), 1e-6)

    def test_list_and_dataclass_forms_and_per_layer_passes(self):
        layers = p.render_view_layers(
            demo_scene(),
            [p.ViewLayer("only_sphere", objects=["sphere"],
                         passes=["color", "mist"], background=False),
             {"name": "rest", "exclude": ["sphere"],
              "passes": ["color", "object_id"]}],
            width=96, height=54, names=NAMES)
        self.assertEqual(layers["only_sphere"].names(), ["color", "mist"])
        self.assertEqual(layers["rest"].names(), ["color", "object_id"])
        self.assertNotIn(3, np.unique(layers["rest"].object_id).tolist())

    def test_view_layer_errors(self):
        src = demo_scene()
        for layers in ({}, {"a": {"objects": ["box"]}, "a.b": {}},
                       {"a": {"bogus_key": 1}}, {"a": 42},
                       [{"objects": ["box"]}]):
            with self.assertRaises(p.PassError, msg=repr(layers)):
                p.render_view_layers(src, layers, width=64, height=36,
                                     names=NAMES)
        with self.assertRaises(p.PassError):  # shared include is per-layer
            p.render_view_layers(src, {"a": {}}, width=64, height=36,
                                 names=NAMES, include_objects=["box"])
        with self.assertRaises(p.PassError):  # composite unknown layer
            p.composite_view_layers(self.layers, order=["bg", "nope"])
        no_color = p.render_view_layers(
            src, {"a": {"passes": ["depth"]}}, width=64, height=36,
            names=NAMES)
        with self.assertRaises(p.PassError):  # composite needs color
            p.composite_view_layers(no_color)

    def test_multilayer_exr_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "layers.exr")
            p.save_view_layers_exr(self.layers, path)
            header = p.read_exr_header(path)
            self.assertEqual(header["metadata"]["view_layers"], "bg,fg")
            self.assertEqual(len(header["channels"]), 68)  # 2 x 34 (wave11 light)
            ch = p.read_exr(path)
            self.assertTrue(np.array_equal(
                ch["fg.vector.X"], self.layers["fg"].vector[..., 0]))
            self.assertTrue(np.array_equal(
                ch["bg.mist.Y"], self.layers["bg"].mist))
            self.assertTrue(np.array_equal(
                ch["fg.object_id.ID"],
                self.layers["fg"].object_id.astype(np.uint32)))


class TestDataExrPreviewsStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = demo_all()

    def test_exr_roundtrip_all_passes_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "all.exr")
            self.r.save_exr(path)
            header = p.read_exr_header(path)
            self.assertEqual(len(header["channels"]), 34)  # incl. wave11 light RGB x4
            for chan in ("mist.Y", "uv.U", "uv.V", "vector.X", "vector.W",
                         "position.X", "position.Z"):
                self.assertEqual(header["channels"][chan], "float", chan)
            ch = p.read_exr(path)
            self.assertTrue(np.array_equal(ch["uv.V"], self.r.uv[..., 1]))
            self.assertTrue(np.array_equal(ch["vector.Y"],
                                           self.r.vector[..., 1]))
            loaded = p.load_exr(path)
            self.assertEqual(loaded.names(), list(p.ALL_PASS_NAMES))
            self.assertTrue(np.array_equal(loaded.position, self.r.position))
            self.assertTrue(np.array_equal(loaded.mist, self.r.mist))

    def test_previews_contact_sheet_and_stats(self):
        for name in p.DATA_PASS_NAMES:
            img = self.r.preview(name)
            self.assertEqual(img.shape, (H, W, 3), name)
            self.assertGreater(len(np.unique(img.reshape(-1, 3), axis=0)),
                               3, name)
        with tempfile.TemporaryDirectory() as tmp:
            sheet = self.r.contact_sheet(str(Path(tmp) / "sheet.png"))
            self.assertTrue(Path(sheet).read_bytes()
                            .startswith(b"\x89PNG\r\n\x1a\n"))
        stats = self.r.stats()
        json.dumps(stats)
        self.assertEqual(stats["vector"]["moving_pixels"],
                         int((self.r.object_id == 3).sum()))
        self.assertGreater(stats["mist"]["partial_pixels"], 0)
        self.assertIn("bbox_min", stats["position"])
        json.dumps(p.describe())
        self.assertEqual(p.describe()["data_passes"],
                         list(p.DATA_PASS_NAMES))


if __name__ == "__main__":
    unittest.main()
