"""Wave33 FBX interoperability with the real assimp CLI.

Before wave33 Ember FBX was native-roundtrip-only in practice:
assimp rejected our binary FBX ("failed to parse ID, expected
L(ong)" -- object/connection IDs were written int32) and silently
dropped the whole mesh from our ASCII FBX (LayerElement* nodes had
no index property). Vertex colours were not written at all.
Fixes in fbx_io.py: int64 ('L') IDs + KeyTime, LayerElement index
props, LayerElementColor, GlobalSettings axes/unit.

Run: python3 contrib/ashen_easy/tests/test_wave33_formats.py
assimp legs are skipped (reported, not faked) if the CLI is absent;
structural legs always run. This is assimp interop, NOT Autodesk
SDK / Blender verification (neither is installed here).
"""
import importlib.util
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("ashen_formats_w33",
                                               HERE / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)
import fbx_io as X  # noqa: E402

VERTS = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0), (0.5, 0.5, 3)]
FACES = [(0, 1, 2), (0, 2, 3), (0, 4, 1), (1, 4, 2)]
COLORS = [(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1),
          (1, 1, 0, 1), (0, 1, 1, 0.5)]


def hero():
    return F.Model(
        vertices=list(VERTS), faces=list(FACES),
        normals=[(0, 0, 1)] * 4 + [(0, 1, 0)],
        uvs=[(0, 0), (1, 0), (1, 0.5), (0, 0.5), (0.25, 0.75)],
        name="w33hero",
        materials=[{"name": "Red", "base_color": [1, 0, 0, 1]},
                   {"name": "Blue", "base_color": [0, 0, 1, 1]}],
        face_materials=[0, 0, 1, 1], colors=list(COLORS))


def close_seq(a, b, tol=1e-6):
    return len(a) == len(b) and all(
        len(x) == len(y) and all(abs(p - q) <= tol for p, q in zip(x, y))
        for x, y in zip(a, b))


def test_glb_obj_fbx_native_roundtrip():
    m = hero()
    with tempfile.TemporaryDirectory() as d:
        for fn, kw in [("h.glb", {}), ("h.obj", {}), ("h.fbx", {}),
                       ("h_ascii.fbx", {"ascii": True})]:
            p = Path(d) / fn
            F.save_model(m, p, **kw)
            b = F.load_model(p)
            assert (b.vertex_count, b.face_count) == (5, 4), fn
            assert b.bounds() == ((0.0, 0.0, 0.0), (2.0, 1.0, 3.0)), fn
            assert [x["name"] for x in b.materials] == ["Red", "Blue"], fn
            assert b.face_materials == [0, 0, 1, 1], fn
            # OBJ vertex colours are RGB-only (alpha inherent loss)
            want = [(r, g, bl, 1.0) if fn.endswith(".obj") else c
                    for c in COLORS for r, g, bl, _a in [c]]
            assert close_seq(b.colors, want, 1 / 255), (fn, b.colors)
            assert len(b.normals) == 5 and len(b.uvs) == 5, fn


def test_fbx_binary_ids_are_int64_and_layers_indexed():
    data = X.write_fbx({"name": "w33hero", "vertices": VERTS,
                        "faces": FACES, "colors": COLORS,
                        "materials": hero().materials,
                        "face_materials": [0, 0, 1, 1]})
    _roots, version, flavour = X.parse_fbx_tree(data)
    assert (version, flavour) == (7400, "binary")
    # writer-side tree: ids are _Long so binary emits 'L' tags
    roots = X._scene_tree({"name": "w33hero", "vertices": VERTS,
                           "faces": FACES, "colors": COLORS,
                           "materials": hero().materials,
                           "face_materials": [0, 0, 1, 1]})
    top = {r.name: r for r in roots}
    # every object id + connection id serialises as _Long ('L')
    for obj in top["Objects"].children:
        assert isinstance(obj.props[0], X._Long), obj.name
    for c in top["Connections"].find_all("C"):
        assert isinstance(c.props[1], X._Long), c.props
        assert isinstance(c.props[2], X._Long), c.props
    geom = top["Objects"].find_all("Geometry")[0]
    for layer in ("LayerElementColor", "LayerElementMaterial"):
        node = geom.child(layer)
        assert node is not None and node.props == [0], layer
    # raw bytes: first object id really carries the 'L' type tag
    assert b"L" + struct.pack("<q", 1001) in data
    ascii_text = X.write_fbx({"name": "w33hero", "vertices": VERTS,
                              "faces": FACES, "colors": COLORS},
                             ascii=True).decode()
    assert "LayerElementColor: 0 {" in ascii_text


def _assimp_info(path):
    r = subprocess.run(["assimp", "info", str(path)],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert "Unable to load" not in out and "ERROR" not in out, out[-400:]
    return {k: int(v) for k, v in re.findall(
        r"(Meshes|Materials|Vertices|Faces|Bones|Animations):\s+(\d+)",
        out)}


def test_assimp_reads_ember_fbx_binary_and_ascii():
    if not shutil.which("assimp"):
        print("SKIP assimp CLI absent")
        return
    with tempfile.TemporaryDirectory() as d:
        for fn, kw in [("h.fbx", {}), ("h_ascii.fbx", {"ascii": True})]:
            p = Path(d) / fn
            F.save_model(hero(), p, **kw)
            info = _assimp_info(p)
            # assimp splits by material: 2 meshes, 9 split verts
            assert info["Faces"] == 4 and info["Materials"] == 2, (fn, info)
            assert info["Meshes"] == 2 and info["Vertices"] == 9, (fn, info)
            # and converts it to GLB that Ember reads back exactly
            glb = Path(d) / (fn + ".glb")
            r = subprocess.run(["assimp", "export", str(p), str(glb),
                                "-fglb2"], capture_output=True, text=True)
            assert glb.exists(), r.stdout + r.stderr
            b = F.load_model(glb)
            assert b.face_count == 4 and b.bounds()[1] == (2.0, 1.0, 3.0)
            assert [x["name"] for x in b.materials] == ["Red", "Blue"]
            assert b.face_materials == [0, 0, 1, 1]
            assert len(b.colors) == b.vertex_count
            assert {tuple(round(c, 3) for c in col) for col in b.colors} \
                <= {tuple(float(c) for c in col) for col in COLORS}


def test_ember_reads_assimp_fbx_binary7500_and_ascii():
    if not shutil.which("assimp"):
        print("SKIP assimp CLI absent")
        return
    with tempfile.TemporaryDirectory() as d:
        glb = Path(d) / "h.glb"
        F.save_model(hero(), glb)
        for fn, fmt in [("a_bin.fbx", "-ffbx"), ("a_ascii.fbx", "-ffbxa")]:
            p = Path(d) / fn
            r = subprocess.run(["assimp", "export", str(glb), str(p), fmt],
                               capture_output=True, text=True)
            assert p.exists(), r.stdout + r.stderr
            b = F.load_model(p)  # native reader, not via assimp
            assert b.face_count == 4, (fn, b.face_count)
            assert b.bounds() == ((0.0, 0.0, 0.0), (2.0, 1.0, 3.0)), fn
            assert [x["name"] for x in b.materials][:2] == ["Red", "Blue"]
            assert b.face_materials == [0, 0, 1, 1], fn
            assert len(b.normals) == b.vertex_count
            assert len(b.uvs) == b.vertex_count
            assert len(b.colors) == b.vertex_count, fn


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
