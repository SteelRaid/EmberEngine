"""Wave34 SPEED tests: Rust expand/transform_uvs wiring is identical
to the NumPy paths (incl. degenerate/finite rejection), cold-colour
linear_rgb values are unchanged, and fast save_png pixels are
identical to PIL.

    TMPDIR=<workspace tmp> python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_wave34_speed.py
Rust tests skip when the cdylib is not built / predates wave34.
"""
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve()
EASY = HERE.parent.parent
REPO = HERE.parents[3]
sys.path.insert(0, str(EASY))
sys.path.insert(0, str(REPO / "Ashen Core" / "src"))

from ashen_core import Material, save_png  # noqa: E402
from ashen_core import geometry as fg  # noqa: E402
from ashen_core.scene import Texture  # noqa: E402


def grid(n):
    verts = np.array([(i, j, 0.1 * ((i * j) % 5))
                      for j in range(n) for i in range(n)], dtype='f4')
    faces = np.array(
        [(j * n + i, j * n + i + 1, (j + 1) * n + i)
         for j in range(n - 1) for i in range(n - 1)]
        + [(j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
           for j in range(n - 1) for i in range(n - 1)])
    return verts, faces


def rust_available():
    from ashen_core import _rustpack
    return _rustpack.lib() is not None


class TestRustExpand(unittest.TestCase):
    def setUp(self):
        if not rust_available():
            self.skipTest("rust_pack cdylib not built / pre-wave34")
        self.verts, self.faces = grid(64)  # 7938 faces >= gate
        self.uv = np.random.default_rng(1).random(
            (len(self.verts), 2), dtype=np.float32)

    def test_large_triangles_identical_to_numpy(self):
        mesh = fg.triangles(self.verts, self.faces, self.uv)
        # NumPy reference via the small-path formula on the same data
        poly = self.verts[self.faces]
        e1, e2 = poly[:, 1] - poly[:, 0], poly[:, 2] - poly[:, 0]
        normals = np.cross(e1, e2)
        normals /= np.sqrt((normals * normals).sum(axis=1))[:, None]
        self.assertTrue(np.array_equal(mesh.positions,
                                       poly.reshape(-1, 3)))
        self.assertTrue(np.array_equal(
            mesh.normals, np.repeat(normals, 3, axis=0).astype('f4')))
        self.assertTrue(np.array_equal(
            mesh.uvs, self.uv[self.faces].reshape(-1, 2)))

    def test_large_degenerate_and_nan_rejected(self):
        faces = self.faces.copy()
        faces[0] = [0, 0, 1]
        with self.assertRaisesRegex(ValueError, "degenerate triangle"):
            fg.triangles(self.verts, faces)
        verts = self.verts.copy()
        verts[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            fg.triangles(verts, self.faces)
        uv = self.uv.copy()
        uv[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "uvs must be finite"):
            fg.triangles(self.verts, self.faces, uv)

    def test_large_lathe_corner_uvs(self):
        mesh = fg.lathe([(0.5, 0), (0.4, 1)], 4096)
        self.assertEqual(mesh.positions.shape, (49140, 3))
        self.assertEqual(mesh.uvs.shape, (49140, 2))
        self.assertTrue(np.isfinite(mesh.positions).all())


class TestRustTransformUvs(unittest.TestCase):
    def setUp(self):
        if not rust_available():
            self.skipTest("rust_pack cdylib not built / pre-wave34")
        self.tex = Texture(64, 64, bytes(64 * 64 * 3), uv_scale=(2, 3),
                           uv_offset=(0.1, -0.2), uv_rotation=30)
        self.uvs = np.random.default_rng(2).random(
            (10000, 2), dtype=np.float32)

    def reference(self, uvs):
        xy = (uvs.astype(float) - self.tex.uv_center) * self.tex.uv_scale
        r = np.radians(self.tex.uv_rotation)
        xy = xy @ np.array([[np.cos(r), np.sin(r)],
                            [-np.sin(r), np.cos(r)]])
        return (xy + self.tex.uv_center + self.tex.uv_offset).astype('f4')

    def test_f32_and_f64_identical_to_numpy(self):
        self.assertTrue(np.array_equal(
            self.tex.transform_uvs(self.uvs), self.reference(self.uvs)))
        self.assertTrue(np.array_equal(
            self.tex.transform_uvs(self.uvs.astype(float)),
            self.reference(self.uvs)))


class TestColdColour(unittest.TestCase):
    def test_values_match_numpy_formula(self):
        for hex_colour in ("#000000", "#ffffff", "#cb7545", "#123abc",
                           "#0a0b0c", "#fefdfc"):
            rgb = np.array([int(hex_colour[i:i + 2], 16) / 255
                            for i in (1, 3, 5)])
            expected = np.where(rgb <= 0.04045, rgb / 12.92,
                                ((rgb + 0.055) / 1.055) ** 2.4)
            self.assertTrue(np.array_equal(
                Material(hex_colour).linear_rgb(), expected), hex_colour)


class TestFastSavePng(unittest.TestCase):
    def test_pixels_identical_and_opt_out(self):
        from PIL import Image
        img = (np.random.default_rng(3).random((37, 53, 3))
               * 255).astype('u1')
        with tempfile.TemporaryDirectory() as tmp:
            for fast in ("1", "0"):
                os.environ["ASHEN_PNG_FAST"] = fast
                path = pathlib.Path(tmp) / f"img{fast}.png"
                save_png(path, img)
                self.assertTrue(np.array_equal(
                    np.asarray(Image.open(path)), img))
            os.environ.pop("ASHEN_PNG_FAST", None)
            save_png(pathlib.Path(tmp) / "one.png", img[:1])
            self.assertTrue(np.array_equal(
                np.asarray(Image.open(pathlib.Path(tmp) / "one.png")),
                img[:1]))


if __name__ == "__main__":
    unittest.main()
