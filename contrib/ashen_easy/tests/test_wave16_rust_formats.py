"""Wave16: PyO3 binary-STL bridge wired into formats.py.

Run: python3 -m pytest contrib/ashen_easy/tests/test_wave16_rust_formats.py -q
 or: python3 contrib/ashen_easy/tests/test_wave16_rust_formats.py

Skipped (not failed) when the Rust extension is unbuilt: build with
    cd contrib/ashen_easy/wave16_rust_formats && ./build.sh
Core claims: load_model/save_model (unchanged easy API) produce
value-identical Models and byte-identical binary STL with the Rust
path on or off; inputs Rust does not handle fall back to Python,
which reproduces its own result/exception; the bridge call counter
proves the wiring actually engages above MIN_FACES.
"""
import gc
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
import wave16_rust_formats as W  # noqa: E402


def make_model(nfaces, seed=7):
    rng = random.Random(seed)
    verts = [(rng.uniform(-10, 10), rng.uniform(-10, 10),
              rng.uniform(-10, 10)) for _ in range(nfaces * 3)]
    faces = [(i, i + 1, i + 2) for i in range(0, nfaces * 3, 3)]
    return F.Model(verts, faces, name="wave16")


def python_only():
    """Context: force formats.py onto its pure-Python STL loops."""
    class _Ctx:
        def __enter__(self):
            self.prev = F._WAVE16_RUST
            F._WAVE16_RUST = False
        def __exit__(self, *exc):
            F._WAVE16_RUST = self.prev
    return _Ctx()


@unittest.skipUnless(W.available(), "wave16_rust_formats not built")
class TestWave16RustFormats(unittest.TestCase):
    def test_status(self):
        st = W.status()
        self.assertTrue(st["available"])
        self.assertEqual(st["version"], 1)
        self.assertTrue(Path(st["path"]).is_file())

    def test_pack_byte_identical(self):
        for nfaces in (1, 12, 255, 256, 1000, 5000):
            m = make_model(nfaces)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "x.stl"
                with python_only():
                    F.save_model(m, p)
                self.assertEqual(W.pack_binary_stl(m.vertices, m.faces),
                                 p.read_bytes(), nfaces)

    def test_pack_edge_cases_byte_identical(self):
        cases = [
            ([(0, 0, 0), (0, 0, 0), (0, 0, 0)], [(0, 1, 2)]),      # degenerate
            ([(-0.0, 0.0, -0.0), (1.0, -0.0, 0.0),
              (0.0, 1.0, -0.0)], [(0, 1, 2)]),                     # -0.0
            ([(0, 0, 0), (math.inf, 0, 0), (0, 1, 0)], [(0, 1, 2)]),
            ([(0, 0, 0), (math.nan, 0, 0), (0, 1, 0)], [(0, 1, 2)]),
            ([(0, 0, 0), (1e-300, 0, 0), (0, 1e-300, 0)], [(0, 1, 2)]),
            ([(0, 0, 0), (2, 0, 0), (0, 3, 0)], [(0, 1, 2)]),      # int verts
            ([[0, 0, 0], [2, 0, 0], [0, 3, 0]], [[0, 1, 2]]),      # list verts
            ([(0, 0, 0), (2, 0, 0), (0, 3, 0)], [(False, True, 2)]),
            # shared/indexed vertices, not just expanded triangles
            ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
             [(0, 1, 2), (0, 2, 3)]),
        ]
        for verts, faces in cases:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "x.stl"
                with python_only():
                    F._save_stl(F.Model(verts, faces), p, binary=True)
                self.assertEqual(W.pack_binary_stl(verts, faces),
                                 p.read_bytes(), (verts, faces))

    def test_pack_overflow_matches_python(self):
        # struct.pack("<f", 1e300) raises OverflowError; Rust must not
        # silently saturate to inf.
        verts = [(0, 0, 0), (1e300, 0, 0), (0, 1, 0)]
        with self.assertRaises(OverflowError):
            W.pack_binary_stl(verts, [(0, 1, 2)])
        # ...and through the wired API at/above MIN_FACES, Python's
        # own OverflowError surfaces (fallback), not inf bytes.
        m = make_model(W.MIN_FACES)
        m.vertices[0] = (1e300, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(OverflowError):
                F.save_model(m, Path(d) / "x.stl")

    def test_parse_value_identical(self):
        for nfaces in (1, 12, 256, 1000, 5000):
            m = make_model(nfaces)
            data = W.pack_binary_stl(m.vertices, m.faces)
            verts, faces = W.parse_binary_stl(data)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "x.stl"
                p.write_bytes(data)
                with python_only():
                    pm = F.load_model(p)
            self.assertEqual(verts, pm.vertices, nfaces)
            self.assertEqual(faces, pm.faces, nfaces)
            self.assertTrue(all(type(v) is tuple for v in verts[:3]))

    def test_parse_rejects_bad_data(self):
        with self.assertRaises(ValueError):
            W.parse_binary_stl(b"short")
        with self.assertRaises(ValueError):  # count/length mismatch
            W.parse_binary_stl(b"\0" * 80 + struct.pack("<I", 5))
        with self.assertRaises(ValueError):  # zero triangles
            W.parse_binary_stl(b"\0" * 80 + struct.pack("<I", 0))

    def test_wiring_engages_and_api_unchanged(self):
        m = make_model(1000)
        before = W.status()["calls"]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "big.stl"
            F.save_model(m, p)                      # unchanged easy API
            loaded = F.load_model(p)
            with python_only():
                p2 = Path(d) / "big_py.stl"
                F.save_model(m, p2)
                loaded_py = F.load_model(p2)
            self.assertEqual(p.read_bytes(), p2.read_bytes())
        after = W.status()["calls"]
        self.assertEqual(after["pack_binary_stl"],
                         before["pack_binary_stl"] + 1)
        self.assertEqual(after["parse_binary_stl"],
                         before["parse_binary_stl"] + 1)
        self.assertEqual(loaded.vertices, loaded_py.vertices)
        self.assertEqual(loaded.faces, loaded_py.faces)
        self.assertEqual(loaded.format, "stl")
        self.assertEqual(loaded.metadata, {"binary": True})
        self.assertEqual(loaded.name, "big")

    def test_small_model_stays_python(self):
        m = make_model(12)
        before = W.status()["calls"]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "small.stl"
            F.save_model(m, p)
            F.load_model(p)
        self.assertEqual(W.status()["calls"], before)

    def test_fallback_preserves_python_semantics(self):
        # Negative face indices: legal Python, Rust refuses, fallback
        # must produce the Python result at/above MIN_FACES.
        m = make_model(W.MIN_FACES)
        m.faces[0] = (-3, -2, -1)
        with tempfile.TemporaryDirectory() as d:
            p, p2 = Path(d) / "a.stl", Path(d) / "b.stl"
            F.save_model(m, p)
            with python_only():
                F.save_model(m, p2)
            self.assertEqual(p.read_bytes(), p2.read_bytes())
        # Out-of-range index: Python IndexError, not a Rust ValueError.
        m.faces[0] = (0, 1, 10 ** 9)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(IndexError):
                F.save_model(m, Path(d) / "a.stl")
        # String component: Python struct error, not silent parse.
        m = make_model(W.MIN_FACES)
        m.vertices[0] = ("1.5", 0.0, 0.0)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises((struct.error, TypeError)):
                F.save_model(m, Path(d) / "a.stl")

    def test_gc_state_restored(self):
        data = W.pack_binary_stl(*[make_model(5000).vertices,
                                   make_model(5000).faces])
        self.assertTrue(gc.isenabled())
        W.parse_binary_stl(data)
        self.assertTrue(gc.isenabled())
        gc.disable()
        try:
            W.parse_binary_stl(data)
            self.assertFalse(gc.isenabled())
        finally:
            gc.enable()

    def test_env_kill_switch(self):
        env = dict(os.environ, ASHEN_WAVE16_RUST="0")
        out = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, %r);"
             "import wave16_rust_formats as W;"
             "print(W.available(), W.status()['disabled_by_env'])"
             % str(HERE)],
            capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "False True")


if __name__ == "__main__":
    unittest.main(verbosity=2)
