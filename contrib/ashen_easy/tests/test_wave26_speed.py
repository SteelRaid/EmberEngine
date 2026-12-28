"""Wave26 SPEED tests: Material canonical-default fast path keeps
every validation, and the Rust image blur/resize kernels (rust_core
v4, wired into compositor) are bit-identical to the fallback.

    python3 -m unittest discover -s contrib/ashen_easy/tests \
        -p test_wave26_speed.py
"""
import dataclasses
import importlib.util
import pathlib
import pickle
import sys
import unittest

HERE = pathlib.Path(__file__).resolve()
EASY = HERE.parent.parent
REPO = HERE.parents[3]
sys.path.insert(0, str(EASY))


def _load_scene():
    path = REPO / "Ashen Core" / "src" / "ashen_core" / "scene.py"
    spec = importlib.util.spec_from_file_location("ashen_scene_wave26", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scene = _load_scene()
Material = scene.Material

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


class TestMaterialFastPath(unittest.TestCase):
    def test_canonical_default_construct(self):
        m = Material("#cb7545", roughness=0.6)
        self.assertEqual(m.color, "#cb7545")
        self.assertEqual(m.roughness, 0.6)
        # Every extra field reads through to its class default.
        self.assertIsNone(m.texture)
        self.assertEqual(m.emissive, "#000000")
        self.assertEqual(m.alpha, 1.0)
        self.assertEqual(m.alpha_mode, "opaque")
        self.assertEqual(m.ior, 1.5)
        self.assertEqual(m.mapping, "uv")
        self.assertFalse(m.double_sided)
        self.assertIsNone(m.procedural)
        self.assertEqual(m, Material("#cb7545", roughness=0.6))
        self.assertEqual(hash(m), hash(Material("#cb7545", roughness=0.6)))

    def test_core_validation_still_raises(self):
        for kwargs in ({"roughness": 2}, {"metallic": -0.1},
                       {"grain": float("nan")}, {"reflection": 1.5}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                Material("#cb7545", **kwargs)
        for color in ("bad", "#12345", "#gggggg", 123, None):
            with self.assertRaises((ValueError, TypeError), msg=repr(color)):
                Material(color)

    def test_every_extra_field_validation_still_raises(self):
        # Explicitly passed (even default-equal) values take the full
        # validation path: nothing was removed for speed.
        bad = [
            {"texture": 1}, {"emissive": "bad"}, {"emissive_strength": 101},
            {"emissive_map": 1}, {"alpha": 2}, {"alpha": float("nan")},
            {"alpha_mode": "x"}, {"alpha_cutoff": -1}, {"alpha_map": 1},
            {"transmission": 2}, {"ior": 9}, {"thickness": 11},
            {"attenuation_color": "bad"}, {"normal_map": 1},
            {"normal_strength": 5}, {"ao_map": 1}, {"ao_strength": 2},
            {"occlusion": -1}, {"double_sided": 0}, {"roughness_map": 1},
            {"metallic_map": 1}, {"mapping": "x"},
            {"triplanar_scale": 0}, {"triplanar_blend": 0},
            {"procedural": 1},
        ]
        for kwargs in bad:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                Material("#cb7545", **kwargs)

    def test_explicit_default_equal_values_accepted_and_stored(self):
        m = Material("#cb7545", alpha=1.0, ior=1.5, mapping="UV",
                      alpha_mode="OPAQUE")
        self.assertEqual(m.alpha, 1.0)
        self.assertEqual(m.mapping, "uv")       # normalised as before
        self.assertEqual(m.alpha_mode, "opaque")
        self.assertEqual(m, Material("#cb7545"))

    def test_replace_asdict_pickle_roundtrip(self):
        m = Material("#cb7545", roughness=0.6)
        self.assertEqual(dataclasses.replace(m, roughness=0.5).roughness, 0.5)
        self.assertEqual(dataclasses.asdict(m)["alpha_mode"], "opaque")
        self.assertEqual(pickle.loads(pickle.dumps(m)), m)


@unittest.skipIf(np is None, "numpy required")
class TestRustImageKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import compositor
        import rust_accel
        cls.c = compositor
        cls.ra = rust_accel
        if not rust_accel.image_available():
            raise unittest.SkipTest("rust image kernel not built (v4)")
        cls.img = np.random.default_rng(7).random((64, 48, 4))

    def _both(self, fn):
        self.c._RUST_IMAGE = False
        try:
            py = fn()
        finally:
            self.c._RUST_IMAGE = None
        return py, fn()

    def test_status_reports_image_kernel(self):
        status = self.ra.status()
        self.assertTrue(status["image"])
        self.assertGreaterEqual(status["version"], 4)

    def test_blur_bit_identical(self):
        for sigma in (0.5, 2.0, 5.0):
            py, rs = self._both(lambda s=sigma: self.c._blur(self.img, s))
            self.assertEqual(float(np.abs(py - rs).max()), 0.0)
        for axis in (0, 1):
            py, rs = self._both(
                lambda a=axis: self.c._blur_axis(self.img, 1.5, a))
            self.assertEqual(float(np.abs(py - rs).max()), 0.0)
        py, rs = self._both(lambda: self.c._blur_xy(self.img, 1.0, 3.0))
        self.assertEqual(float(np.abs(py - rs).max()), 0.0)

    def test_resize_bit_identical_all_methods_sizes(self):
        img_list = self.img.tolist()
        for method in ("bilinear", "nearest"):
            for width, height in ((128, 128), (24, 32), (48, 64),
                                  (100, 37), (16, 16)):
                py, rs = self._both(
                    lambda w=width, h=height, m=method: np.asarray(
                        self.c.resize(img_list, w, h, m)))
                self.assertEqual(py.shape, rs.shape)
                self.assertEqual(float(np.abs(py - rs).max()), 0.0,
                                 f"{method} {width}x{height}")

    def test_resize_kind_preserved(self):
        rgb = self.img[:, :, :3]
        self.assertIsInstance(self.c.resize(rgb.tolist(), 32, 32), list)
        out = self.c.resize(rgb, 32, 32)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.dtype, np.float64)
        uint8 = (rgb * 255).astype(np.uint8)
        self.assertEqual(self.c.resize(uint8, 32, 32).dtype, np.uint8)

    def test_direct_kernel_api_and_invalid(self):
        out = self.ra.image_blur(self.img, self.c._kernel(2.0), mode=0)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, self.img.shape)
        self.assertIsNone(self.ra.image_resize(self.img, 0, 10))
        self.assertIsNone(self.ra.image_blur(self.img, [0.5, 0.5]))

    def test_small_images_gated_but_correct(self):
        small = self.img[:4, :4, :3].tolist()
        py, rs = self._both(lambda: np.asarray(self.c.resize(small, 2, 2)))
        self.assertEqual(float(np.abs(py - rs).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
