"""Wave21: PyO3 hot paths wired into formats.py / instancing.py.

Run: python3 -m pytest contrib/ashen_easy/tests/test_wave21_rust_hot.py -q
 or: python3 contrib/ashen_easy/tests/test_wave21_rust_hot.py

Skipped (not failed) when the Rust extension is unbuilt: build with
    cd contrib/ashen_easy/wave21_rust_hot && ./build.sh
Claims: load_model/save_model (unchanged easy API) produce
value-identical Models and byte-identical OBJ/PLY/OFF/ascii-STL with
the Rust path on or off; computed_normals / expanded packing /
Morton order / frustum masks are exactly equal; inputs Rust does
not handle fall back to Python (result or exception reproduced);
bridge call counters prove wiring engages above thresholds and
stays off below them.
"""
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import formats as F  # noqa: E402
import instancing as I  # noqa: E402
import wave21_rust_hot as W  # noqa: E402

PAD = "# " + "x" * 40000 + "\n"  # pushes inputs over MIN_BYTES


def grid_model(n=80):
    verts = [(i / n, j / n, math.sin(i * .1) * math.cos(j * .1))
             for j in range(n) for i in range(n)]
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [(a, a + 1, a + n), (a + 1, a + n + 1, a + n)]
    m = F.Model(verts, faces, name="grid")
    m.normals = m.computed_normals()
    m.uvs = [(x, y) for x, y, _ in verts]
    m.materials = [{"name": "red", "base_color": [1, 0, 0, 1]},
                   {"name": "blue", "base_color": [0, 0, 1, 1]}]
    m.face_materials = [i % 2 for i in range(len(faces))]
    return m


class _PyOnly:
    """Force formats.py / instancing.py onto their Python paths."""

    def __enter__(self):
        self.prev = (F._WAVE21_RUST, I._WAVE21_RUST, I._RUST_SCATTER)
        F._WAVE21_RUST = I._WAVE21_RUST = I._RUST_SCATTER = False
        return self

    def __exit__(self, *exc):
        F._WAVE21_RUST, I._WAVE21_RUST, I._RUST_SCATTER = self.prev


@unittest.skipUnless(W.available(), "wave21_rust_hot not built")
class TestWave21RustHot(unittest.TestCase):
    def test_status_and_env_disable(self):
        st = W.status()
        self.assertTrue(st["available"])
        self.assertEqual(st["version"], 1)
        self.assertTrue(Path(st["path"]).is_file())
        env = dict(os.environ, ASHEN_WAVE21_RUST="0")
        out = subprocess.run(
            [sys.executable, "-c",
             "import wave21_rust_hot as w; print(w.available())"],
            cwd=HERE, env=env, capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), "False")

    def test_fmt_g9_matches_python(self):
        rng = random.Random(1)
        xs = [0.0, -0.0, 1e9, 1e-4, 123456789.0, 0.000123456789,
              1e100, 5e-324, float("inf"), float("-inf"), float("nan")]
        for _ in range(20000):
            k = rng.randrange(3)
            if k == 0:
                x = rng.uniform(-1e6, 1e6)
            elif k == 1:
                x = rng.uniform(-1, 1) * 10 ** rng.randint(-30, 30)
            else:
                x = struct.unpack(
                    "<d", struct.pack("<Q", rng.getrandbits(64)))[0]
            if math.isfinite(x):
                xs.append(x)
        self.assertEqual(W.fmt_g9_list(xs),
                         [format(x, ".9g") for x in xs])

    def test_save_load_byte_and_value_identical(self):
        m = grid_model()
        self.assertGreaterEqual(len(m.faces), W.MIN_FACES)
        cases = [("obj", {}), ("ply", {}), ("ply", {"binary": True}),
                 ("off", {}), ("stl", {"binary": False})]
        with tempfile.TemporaryDirectory() as td:
            rd, pd = Path(td) / "r", Path(td) / "p"
            rd.mkdir(); pd.mkdir()
            for ext, kw in cases:
                with self.subTest(ext=ext, kw=kw):
                    F.save_model(m, rd / f"g.{ext}", **kw)
                    with _PyOnly():
                        F.save_model(m, pd / f"g.{ext}", **kw)
                    self.assertEqual((rd / f"g.{ext}").read_bytes(),
                                     (pd / f"g.{ext}").read_bytes())
                    if ext == "obj":
                        self.assertEqual((rd / "g.mtl").read_bytes(),
                                         (pd / "g.mtl").read_bytes())
                    before = dict(W.status()["calls"])
                    rm = F.load_model(rd / f"g.{ext}")
                    after = W.status()["calls"]
                    self.assertGreater(sum(after.values()),
                                       sum(before.values()))
                    with _PyOnly():
                        pm = F.load_model(rd / f"g.{ext}")
                    for attr in ("vertices", "faces", "normals", "uvs",
                                 "colors", "metadata", "face_materials"):
                        self.assertEqual(getattr(rm, attr),
                                         getattr(pm, attr), attr)
                    self.assertEqual(
                        [x.get("name") for x in rm.materials],
                        [x.get("name") for x in pm.materials])

    def test_obj_features(self):
        obj = PAD + (
            "mtllib feat.mtl\n"
            "o thing\n"
            "v 0 0 0 1 0 0\nv 2 0 0 2\nv 1 1 0\nv 0 1 0\n"
            "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
            "vn 0 0 1\n"
            "g quad\nusemtl red\n"
            "f 1/1/1 2/2/1 3/3/1 4/4/1\n"
            "usemtl\nf -4 -2 -1\n"
            "f 1 \\\n 2 3\n")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "feat.obj"
            p.write_text(obj)
            (Path(td) / "feat.mtl").write_text(
                "newmtl red\nKd 1 0 0\n")
            rm = F.load_model(p)
            with _PyOnly():
                pm = F.load_model(p)
            for attr in ("vertices", "faces", "normals", "uvs",
                         "colors", "metadata", "face_materials",
                         "materials"):
                self.assertEqual(getattr(rm, attr), getattr(pm, attr),
                                 attr)

    def test_ply_variants(self):
        # Binary big-endian, extra element, s/t uvs, uchar colours.
        header = (b"ply\nformat binary_big_endian 1.0\n"
                  b"element vertex 3\nproperty double x\n"
                  b"property double y\nproperty double z\n"
                  b"property float s\nproperty float t\n"
                  b"property uchar red\nproperty uchar green\n"
                  b"property uchar blue\n"
                  b"element edge 1\nproperty int vertex1\n"
                  b"property int vertex2\n"
                  b"element face 1\n"
                  b"property list uchar int vertex_indices\n"
                  b"end_header\n")
        body = b""
        for (x, y, z, s, t, r, g, b) in [
                (0, 0, 0, 0, 0, 255, 0, 0), (1, 0, 0, 1, 0, 0, 255, 0),
                (0, 1, 0, 0, 1, 0, 0, 255)]:
            body += struct.pack(">3d2f3B", x, y, z, s, t, r, g, b)
        body += struct.pack(">2i", 0, 1)
        body += struct.pack(">B3i", 3, 0, 1, 2)
        data = header + body
        # Bridge directly (below MIN_BYTES) vs Python loader.
        verts, faces, norms, uvs, colors, fmt = W.parse_ply(data)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.ply"
            p.write_bytes(data)
            with _PyOnly():
                pm = F.load_model(p)
        self.assertEqual((verts, faces, uvs, colors),
                         (pm.vertices, pm.faces, pm.uvs, pm.colors))
        self.assertEqual(fmt, "binary_big_endian")

    def test_off_variants(self):
        for kind, rows in [
                ("OFF", ["0 0 0", "1 0 0", "0 1 0"]),
                ("NOFF", ["0 0 0 0 0 1", "1 0 0 0 0 1", "0 1 0 0 0 1"]),
                ("STOFF", ["0 0 0 0 0", "1 0 0 1 0", "0 1 0 0 1"]),
                ("COFF", ["0 0 0 1 0 0", "1 0 0 0 1 0", "0 1 0 0 0 1"])]:
            text = f"{kind}\n3 1 0\n" + "\n".join(rows) + "\n3 0 1 2\n"
            verts, faces, norms, uvs, got = W.parse_off(text.encode())
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "x.off"
                p.write_text(text)
                with _PyOnly():
                    pm = F.load_model(p)
            self.assertEqual((verts, faces, norms, uvs, got),
                             (pm.vertices, pm.faces, pm.normals,
                              pm.uvs, kind))

    def test_fallback_reproduces_python(self):
        # Python-only float spelling (underscore) in a large OBJ:
        # Rust raises, Python parser must still succeed identically.
        obj = PAD + "v 0 0 0\nv 1_0 0 0\nv 0 1 0\nf 1 2 3\n"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "u.obj"
            p.write_text(obj)
            self.assertEqual(F.load_model(p).vertices[1], (10.0, 0, 0))
            # Malformed large OBJ: same exception type as Python.
            p.write_text(PAD + "v 0 0\nf 1 2 3\n")
            with self.assertRaises(Exception) as rust_ctx:
                F.load_model(p)
            with _PyOnly(), self.assertRaises(Exception) as py_ctx:
                F.load_model(p)
            self.assertEqual(type(rust_ctx.exception),
                             type(py_ctx.exception))

    def test_small_inputs_stay_python(self):
        m = F.Model([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)],
                    name="tiny")
        before = dict(W.status()["calls"])
        with tempfile.TemporaryDirectory() as td:
            for ext in ("obj", "ply", "off"):
                F.save_model(m, Path(td) / f"t.{ext}")
                F.load_model(Path(td) / f"t.{ext}")
        m.computed_normals()
        self.assertEqual(W.status()["calls"], before)

    def test_computed_normals_and_expanded_exact(self):
        rng = random.Random(3)
        verts = [(rng.uniform(-2, 2), rng.uniform(-2, 2),
                  rng.uniform(-2, 2)) for _ in range(3000)]
        faces = [(i, i + 1, i + 2) for i in range(0, 2997, 3)]
        m = F.Model(verts, faces)
        rn = m.computed_normals()
        with _PyOnly():
            pn = m.computed_normals()
        self.assertEqual(rn, pn)  # exact, incl. compensated sum()
        m.normals = rn
        m.uvs = [(x, y) for x, y, _ in verts]
        import numpy as np
        pos, nor, uv = W.pack_expanded(verts, rn, m.uvs, faces)
        exp_pos = np.asarray(
            [verts[i] for f in faces for i in f], dtype="f4")
        self.assertEqual(np.frombuffer(pos, dtype="f4").reshape(-1, 3)
                         .tobytes(), exp_pos.tobytes())
        self.assertIsNotNone(uv)
        mesh = m.to_ashen_mesh()
        self.assertEqual(mesh.positions.tobytes(), exp_pos.tobytes())

    def test_instancing_masks_and_morton_exact(self):
        import numpy as np
        rng = np.random.default_rng(1)
        centres = rng.normal(size=(50000, 3)) * 10
        centres[::7] = centres[0]  # duplicates: stable-sort check
        radii = np.abs(rng.normal(size=50000))
        planes = I.frustum_planes(np.eye(4))
        with _PyOnly():
            pm = I.visible_mask(centres, radii, planes)
            ps = I.shadow_relevant_mask(centres, radii, planes,
                                        (0.3, 0.5, 0.8))
            po = I._morton_order(centres)
        self.assertTrue(np.array_equal(
            pm, I.visible_mask(centres, radii, planes)))
        self.assertTrue(np.array_equal(
            ps, I.shadow_relevant_mask(centres, radii, planes,
                                       (0.3, 0.5, 0.8))))
        self.assertTrue(np.array_equal(po, I._morton_order(centres)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
