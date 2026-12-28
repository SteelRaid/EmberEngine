"""Wave23 named tests: Formats import/export remaining rows.

One test per frozen CHECKLIST-FINAL area-17 row flipped by
proof_wave23_formats_isolated.py (11 API+TEST NO PROOF + 1 TEST ONLY;
none in wave19-22 breadth JSONs). Run: python3 this file, or pytest.
"""
import io
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import formats as F  # noqa: E402
from textures import load_texture_bytes  # noqa: E402

CUBE_V = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]
CUBE_F = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
          (2,3,7),(2,7,6),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]


def cube():
    m = F.Model(list(CUBE_V), list(CUBE_F), name="cube")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    return m


def png_bytes(w, h, rows, ctype=2, depth=8, palette=None, trns=None):
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + r for r in rows)
    out = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
    if palette:
        out += chunk(b"PLTE", b"".join(bytes(p) for p in palette))
    if trns:
        out += chunk(b"tRNS", trns)
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class TestWave23Formats(unittest.TestCase):
    def test_wave23_detect_magic_sniff(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            F.save_model(cube(), d / "x.glb")
            wrong = d / "actually_glb.obj"
            wrong.write_bytes((d / "x.glb").read_bytes())
            self.assertEqual(F.detect_format(wrong), "glb")
            m = F.load_model(wrong)
            self.assertEqual((m.format, m.face_count), ("glb", 12))

    def test_wave23_gltf_node_translation(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            F.save_model(cube(), d / "cube.gltf")
            doc = json.loads((d / "cube.gltf").read_text())
            doc["nodes"][0]["translation"] = [10, 0, 0]
            (d / "moved.gltf").write_text(json.dumps(doc))
            lo, hi = F.load_model(d / "moved.gltf").bounds()
            self.assertAlmostEqual(lo[0], 10, places=5)
            self.assertAlmostEqual(hi[0], 11, places=5)

    def _quad(self, d):
        p = Path(d) / "quad.obj"
        p.write_text("o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                     "vn 0 0 1\nf -4//1 -3//1 -2//1 -1//1\n")
        return F.load_model(p)

    def test_wave23_obj_quad_negative_indices(self):
        with tempfile.TemporaryDirectory() as td:
            m = self._quad(td)
            self.assertEqual((m.face_count, m.vertex_count), (2, 4))
            self.assertTrue(all(n == (0.0, 0.0, 1.0) for n in m.normals))

    def test_wave23_obj_groups(self):
        with tempfile.TemporaryDirectory() as td:
            m = self._quad(td)
            self.assertEqual(m.metadata["groups"], ["Quad"])

    def test_wave23_stl_ascii_binary(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            F.save_model(cube(), d / "a.stl", binary=False)
            F.save_model(cube(), d / "b.stl", binary=True)
            ma, mb = F.load_model(d / "a.stl"), F.load_model(d / "b.stl")
            self.assertIs(ma.metadata["binary"], False)
            self.assertIs(mb.metadata["binary"], True)
            self.assertEqual(ma.face_count, mb.face_count)

    def test_wave23_ply_binary_variants(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            F.save_model(cube(), d / "b.ply", binary=True)
            m = F.load_model(d / "b.ply")
            self.assertEqual(m.metadata["ply_format"],
                             "binary_little_endian")
            self.assertEqual((len(m.normals), len(m.uvs)), (8, 8))

    def test_wave23_bad_export_error(self):
        with tempfile.TemporaryDirectory() as td:
            # Unknown extension: always refused, no file written.
            with self.assertRaises(F.FormatUnavailable):
                F.save_model(cube(), Path(td) / "cube.xyz123")
            self.assertFalse((Path(td) / "cube.xyz123").exists())
            # Wave34: .blend export is real via Blender when present
            # (verified by loading it back: 12 faces, unit extent up
            # to axis conversion); absent -> FormatUnavailable.
            try:
                F.save_model(cube(), Path(td) / "cube.blend")
            except F.FormatUnavailable:
                self.assertFalse((Path(td) / "cube.blend").exists())
            else:
                self.assertGreater(
                    (Path(td) / "cube.blend").stat().st_size, 0)
                back = F.load_model(Path(td) / "cube.blend")
                self.assertEqual((back.format, back.face_count),
                                 ("blend", 12))
                lo, hi = back.bounds()
                for i in range(3):
                    self.assertAlmostEqual(hi[i] - lo[i], 1.0, places=5)

    def test_wave23_to_ashen_mesh_expanded(self):
        mesh = cube().to_ashen_mesh()
        self.assertEqual(mesh.positions.shape, (36, 3))
        self.assertEqual(mesh.normals.shape, (36, 3))
        self.assertEqual(mesh.uvs.shape, (36, 2))

    def test_wave23_gltf_animation_clips(self):
        m = cube()
        ident = (1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1)
        m.joint_indices = [(0, 1, 0, 0)] * 8
        m.joint_weights = [(0.75, 0.25, 0.0, 0.0)] * 8
        m.skins = [{"joints": ["root", "tip"],
                    "joint_nodes": [
                        {"name": "root", "parent": None,
                         "translation": [0, 0, 0], "rotation": [0, 0, 0, 1],
                         "scale": [1, 1, 1]},
                        {"name": "tip", "parent": 0,
                         "translation": [0, 1, 0], "rotation": [0, 0, 0, 1],
                         "scale": [1, 1, 1]}],
                    "skeleton": 0, "inverse_bind_matrices": [ident, ident]}]
        m.animations = [{"name": "wave", "channels": [
            {"target_joint": 1, "target_name": "tip", "path": "translation",
             "times": [0.0, 1.0], "values": [(0, 1, 0), (0, 2, 0)],
             "interpolation": "LINEAR"}]}]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.glb"
            F.save_model(m, p)
            back = F.load_model(p)
        self.assertTrue(back.metadata["has_animation"])
        ch = back.animations[0]["channels"][0]
        self.assertEqual(back.animations[0]["name"], "wave")
        self.assertEqual(ch["times"], [0.0, 1.0])
        self.assertEqual(ch["values"][1], (0.0, 2.0, 0.0))

    def test_wave23_png_jpeg_bmp_tga(self):
        from PIL import Image
        tex_png = load_texture_bytes(png_bytes(
            2, 1, [bytes([255, 0, 0, 0, 0, 255])]))
        self.assertEqual(tex_png.pixel(0, 0), (255, 0, 0))
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, "JPEG")
        tex_jpg = load_texture_bytes(buf.getvalue())
        self.assertEqual(tex_jpg.size, (8, 8))
        self.assertGreater(tex_jpg.pixel(4, 4)[0], 150)
        pix = bytes([255,0,0,255,255,255,0,0]) + bytes([0,0,255,0,255,0,0,0])
        bmp = (b"BM" + struct.pack("<IHHI", 54 + len(pix), 0, 0, 54)
               + struct.pack("<IiiHHIIiiII", 40, 2, 2, 1, 24, 0,
                             len(pix), 2835, 2835, 0, 0)) + pix
        self.assertEqual(load_texture_bytes(bmp).pixel(0, 0), (255, 0, 0))
        tga = (bytes([0, 0, 10]) + b"\x00" * 9 + struct.pack("<HH", 2, 1)
               + bytes([24, 0]) + bytes([0x81, 0, 0, 255]))
        self.assertEqual(load_texture_bytes(tga, format="tga").pixel(0, 0),
                         (255, 0, 0))

    def test_wave23_16bit_png(self):
        deep = load_texture_bytes(png_bytes(
            1, 1, [struct.pack(">HHH", 0xFF00, 0x8000, 0x0000)], depth=16))
        self.assertEqual(deep.pixel(0, 0), (255, 128, 0))

    def test_wave23_palette_png(self):
        pal = load_texture_bytes(png_bytes(
            2, 1, [bytes([0, 1])], ctype=3,
            palette=[(255, 0, 0), (0, 0, 255)], trns=bytes([128])))
        self.assertEqual(pal.pixel(0, 0), (255, 0, 0, 128))
        self.assertEqual(pal.pixel(1, 0), (0, 0, 255, 255))


if __name__ == "__main__":
    unittest.main(verbosity=2)
