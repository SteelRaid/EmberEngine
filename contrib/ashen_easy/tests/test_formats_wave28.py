"""Wave28 formats roundtrip counts + channel-loss regressions.

Run: python3 -m pytest contrib/ashen_easy/tests/test_formats_wave28.py -q
 or: python3 contrib/ashen_easy/tests/test_formats_wave28.py
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ashen_formats_w28", Path(__file__).resolve().parent.parent / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)

CUBE_V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
          (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
CUBE_F = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
          (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]


def cube():
    m = F.Model(list(CUBE_V), list(CUBE_F), name="cube")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    # near-black first colour: catches 0-255 vs 0-1 scale guessing
    m.colors = [(1 / 255, 0, 0, 1.0)] + [(i / 7, 0.5, 1 - i / 7, 1.0)
                                          for i in range(1, 8)]
    m.materials = [{"name": "red", "base_color": [1, 0, 0, 1],
                    "metallic": 0.0, "roughness": 0.5},
                   {"name": "blue", "base_color": [0, 0, 1, 1],
                    "metallic": 0.0, "roughness": 0.5}]
    m.face_materials = [i % 2 for i in range(12)]
    return m


def test_glb_obj_fbx_roundtrip_counts():
    m = cube()
    with tempfile.TemporaryDirectory() as d:
        for fn, kw in [("c.glb", {}), ("c.gltf", {}), ("c.obj", {}),
                       ("c.fbx", {}), ("c_ascii.fbx", {"ascii": True})]:
            p = Path(d) / fn
            F.save_model(m, p, **kw)
            back = F.load_model(p)
            assert (back.vertex_count, back.face_count) == (8, 12), fn
            assert len(back.normals) == 8 and len(back.uvs) == 8, fn
            assert len(back.materials) == 2, fn
            assert len(back.face_materials) == 12, fn
            # second roundtrip is count-stable
            p2 = Path(d) / ("r2_" + fn)
            F.save_model(back, p2, **kw)
            back2 = F.load_model(p2)
            assert (back2.vertex_count, back2.face_count) == (8, 12), fn


def test_native_registry_counts_honest():
    fmts = F.supported_formats()
    native = [f for f in fmts if f.status != "external"]
    external = [f for f in fmts if f.status == "external"]
    assert len(fmts) == 57 and len(native) == 39 and len(external) == 18
    assert sum(f.can_import for f in native) == 39
    assert sum(f.can_export for f in native) == 38  # lws import-only
    assert [f.extensions[0] for f in native
            if f.can_import and not f.can_export] == ["lws"]
    assert len(F.format_matrix()) == 67


def test_pcd_ascii_rgb_and_normals_roundtrip():
    pts = F.Model([(0, 0, 0), (1, 2, 3), (-1, 0.5, 2)], [],
                  name="cloud", kind="points",
                  colors=[(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)],
                  normals=[(0, 0, 1), (0, 1, 0), (1, 0, 0)])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cloud.pcd"
        F.save_model(pts, p)
        back = F.load_model(p)
        assert back.vertex_count == 3 and back.face_count == 0
        assert len(back.colors) == 3, back.colors
        for got, want in zip(back.colors, pts.colors):
            assert all(abs(a - b) < 1e-6 for a, b in zip(got, want)), got
        assert len(back.normals) == 3, back.normals


def test_off_extension_selects_channel():
    m = cube()  # has normals AND uvs AND colors
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.stoff"
        F.save_model(m, p)
        assert p.read_text().splitlines()[0] == "STOFF"
        back = F.load_model(p)
        assert (back.vertex_count, back.face_count) == (8, 12)
        assert len(back.uvs) == 8 and not back.normals

        p = Path(d) / "c.coff"
        F.save_model(m, p)
        assert p.read_text().splitlines()[0] in ("COFF", "CNOFF")
        back = F.load_model(p)
        assert (back.vertex_count, back.face_count) == (8, 12)
        assert len(back.colors) == 8, back.colors
        for got, want in zip(back.colors, m.colors):
            assert all(abs(a - b) < 1e-6 for a, b in zip(got, want[:3])), got

        # foreign COFF / CNOFF fixtures parse colours too
        p = Path(d) / "f.coff"
        p.write_text("COFF\n3 1 0\n0 0 0 1 0 0\n1 0 0 0 1 0\n"
                     "0 1 0 0 0 1\n3 0 1 2\n")
        back = F.load_model(p)
        assert back.face_count == 1 and len(back.colors) == 3
        assert back.colors[0][:3] == (1.0, 0.0, 0.0)


def test_ply_colors_roundtrip():
    m = cube()
    with tempfile.TemporaryDirectory() as d:
        for fn, kw in [("c.ply", {}), ("c_bin.ply", {"binary": True})]:
            p = Path(d) / fn
            F.save_model(m, p, **kw)
            back = F.load_model(p)
            assert (back.vertex_count, back.face_count) == (8, 12), fn
            assert len(back.colors) == 8, (fn, back.colors)
            for got, want in zip(back.colors, m.colors):
                assert all(abs(a - b) <= 1 / 255 for a, b in zip(got, want)), \
                    (fn, got, want)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
