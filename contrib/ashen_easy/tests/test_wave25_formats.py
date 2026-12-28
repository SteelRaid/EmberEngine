"""Wave25 named tests: formats detect/materials/USD/errors/assets/timing.

One test per frozen candidate row in proof_wave25_formats.py plus
re-verified rows. Run: python3 this file, or pytest.
"""
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assets as A  # noqa: E402
import formats as F  # noqa: E402
import usd_abc  # noqa: E402

V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
     (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FC = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
      (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]


def cube():
    m = F.Model(list(V), list(FC), name="cube")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    m.materials = [
        {"name": "RedMetal", "base_color": [1, 0, 0, 1], "metallic": 0.9,
         "roughness": 0.25, "base_color_texture": "textures/red.png",
         "normal_texture": "textures/red_n.png"},
        {"name": "BlueMatte", "base_color": [0, 0, 1, 1], "metallic": 0.0,
         "roughness": 0.8}]
    m.face_materials = [0] * 6 + [1] * 5 + [None]
    return m


class TestWave25Formats(unittest.TestCase):
    def test_detect_magic_binary_and_text(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            F.save_model(cube(), d / "c.glb")
            F.save_model(cube(), d / "c.gltf")
            F.save_model(cube(), d / "c.usda")
            (d / "a.obj").write_bytes((d / "c.glb").read_bytes())
            (d / "b.obj").write_bytes((d / "c.gltf").read_bytes())
            (d / "c.txt").write_bytes((d / "c.usda").read_bytes())
            self.assertEqual(F.detect_format(d / "a.obj"), "glb")
            self.assertEqual(F.detect_format(d / "b.obj"), "gltf")
            self.assertEqual(F.detect_format(d / "c.txt"), "usda")
            self.assertEqual(F.load_model(d / "a.obj").face_count, 12)

    def test_unknown_and_missing_and_bad_export_errors(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "mystery.qqzz").write_bytes(b"hello, not a model")
            with self.assertRaises(F.FormatUnavailable):
                F.load_model(d / "mystery.qqzz")
            with self.assertRaises(F.FormatUnavailable):
                F.detect_format(d / "mystery.qqzz")
            with self.assertRaises(FileNotFoundError):
                F.load_model(d / "nope.obj")
            with self.assertRaises(F.FormatUnavailable):
                F.save_model(cube(), d / "x.qqzz")
            (d / "bad.glb").write_bytes(b"glTFjunkjunk")
            with self.assertRaises(ValueError):
                F.load_model(d / "bad.glb")

    def test_gltf_glb_materials_textures_slots(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for ext in ("gltf", "glb"):
                F.save_model(cube(), d / f"c.{ext}")
                r = F.load_model(d / f"c.{ext}")
                self.assertEqual([x["name"] for x in r.materials],
                                 ["RedMetal", "BlueMatte"])
                self.assertEqual(r.materials[0]["base_color_texture"],
                                 "textures/red.png")
                self.assertEqual(r.materials[0]["normal_texture"],
                                 "textures/red_n.png")
                self.assertTrue(r.materials[0]["has_base_color_texture"])
                self.assertEqual(r.materials[0]["metallic"], 0.9)
                self.assertEqual(r.face_materials, [0] * 6 + [1] * 5 + [None])
            doc = json.loads((d / "c.gltf").read_text())
            self.assertEqual(doc["images"][0]["uri"], "textures/red.png")
            self.assertTrue(doc["textures"] and doc["samplers"])

    def test_usd_materials_textures_slots_and_anim(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for ext in ("usda", "usdz"):
                F.save_model(cube(), d / f"c.{ext}")
                r = F.load_model(d / f"c.{ext}")
                self.assertEqual(r.materials[0]["base_color_texture"],
                                 "textures/red.png")
                self.assertEqual(r.materials[0]["shader"],
                                 "UsdPreviewSurface")
                self.assertEqual(r.face_materials, [0] * 6 + [1] * 5 + [None])
            self.assertIn("UsdUVTexture", (d / "c.usda").read_text())
            spec = {"name": "Hero", "type": "Mesh",
                    "points": [(0, 0, 0), (1, 0, 0), (1, 1, 0)],
                    "counts": [3], "indices": [0, 1, 2],
                    "time_samples": {"xformOp:translate":
                                     {1: (0, 0, 0), 13: (12, 0, 0)}}}
            (d / "anim.usda").write_text(usd_abc.build_usda(spec))
            xs = {t: F.load_model(d / "anim.usda", time=t).bounds()[0][0]
                  for t in (1, 7, 13, 99)}
            self.assertEqual(xs, {1: 0.0, 7: 6.0, 13: 12.0, 99: 12.0})

    def test_obj_quad_negative_groups_and_mtl_texture(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "quad.obj").write_text(
                "o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\n"
                "g top\nf -4//1 -3//1 -2//1 -1//1\n")
            q = F.load_model(d / "quad.obj")
            self.assertEqual((q.face_count, q.vertex_count), (2, 4))
            self.assertEqual(q.metadata["groups"], ["Quad", "top"])
            F.save_model(cube(), d / "c.obj")
            r = F.load_model(d / "c.obj")
            self.assertEqual(r.materials[0]["base_color_texture"],
                             "textures/red.png")
            self.assertEqual(r.face_materials, [0] * 6 + [1] * 5 + [None])

    def test_asset_search_folders_relink_find_assets(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            lib_dir, bak1, bak2 = d / "lib", d / "bak1", d / "bak2"
            (lib_dir / "furniture").mkdir(parents=True)
            (bak1 / "deep").mkdir(parents=True); bak2.mkdir()
            (lib_dir / "furniture" / "red_chair.obj").write_text("chair v1")
            (lib_dir / "furniture" / "blue_table.glb").write_bytes(b"glTF t")
            lib = A.catalog(lib_dir)
            self.assertEqual([a.name for a in
                              A.find_assets(lib_dir, "red chiar")],
                             ["red_chair"])
            shutil.move(str(lib_dir / "furniture" / "red_chair.obj"),
                        str(bak1 / "deep" / "red_chair.obj"))
            shutil.move(str(lib_dir / "furniture" / "blue_table.glb"),
                        str(bak1 / "blue_table.glb"))
            (bak2 / "blue_table.glb").write_bytes(b"XXXXXX")  # same size: ambiguous
            report = lib.auto_relink(search_in=[bak1, bak2])
            self.assertEqual(len(report["relinked"]), 1)
            self.assertEqual(len(report["ambiguous"]), 1)
            self.assertTrue(lib.get("red_chair").exists(lib_dir))
            self.assertFalse(lib.get("blue_table").exists(lib_dir))

    def test_io_timing_smoke_20k(self):
        n = 100
        verts = [(x / n, y / n, 0.0) for y in range(n + 1)
                 for x in range(n + 1)]
        faces = []
        for y in range(n):
            for x in range(n):
                a = y * (n + 1) + x; b = a + 1; c = a + n + 1; e = c + 1
                faces += [(a, b, e), (a, e, c)]
        grid = F.Model(verts, faces, name="grid20k")
        grid.normals = grid.computed_normals()
        grid.uvs = [(v[0], v[1]) for v in verts]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for ext in ("obj", "glb", "usda", "fbx"):
                t = time.perf_counter()
                F.save_model(grid, d / f"g.{ext}")
                r = F.load_model(d / f"g.{ext}")
                self.assertEqual(r.face_count, 20000, ext)
                self.assertLess(time.perf_counter() - t, 10.0, ext)


if __name__ == "__main__":
    unittest.main(verbosity=2)
