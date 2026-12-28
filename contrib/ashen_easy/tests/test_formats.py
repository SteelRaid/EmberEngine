"""Synthetic-fixture tests for contrib/ashen_easy/formats.py.

Run: python3 -m pytest contrib/ashen_easy/tests/test_formats.py -q
 or: python3 contrib/ashen_easy/tests/test_formats.py   (plain runner)
"""
import importlib.util
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ashen_formats", Path(__file__).resolve().parent.parent / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)

# Unit cube: 8 verts, 12 triangles.
CUBE_V = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]
CUBE_F = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
          (2,3,7),(2,7,6),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]


def cube():
    m = F.Model(list(CUBE_V), list(CUBE_F), name="cube")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]  # distinct: all-zero masked UV loss
    return m


def check_cube(m, fmt):
    assert m.format == fmt, (m.format, fmt)
    assert m.face_count == 12, m.face_count
    assert m.vertex_count >= 8, m.vertex_count
    lo, hi = m.bounds()
    assert all(abs(a - 0) < 1e-5 for a in lo) and all(abs(a - 1) < 1e-5 for a in hi), (lo, hi)
    for a, b, c in m.faces:
        assert 0 <= a < m.vertex_count and 0 <= b < m.vertex_count and 0 <= c < m.vertex_count


def check_external_cube_roundtrip(p, fmt):
    """Blend/USDC via real Blender/pxr: axis conversion (GLB Y-up ->
    Blender Z-up) shifts bounds, so assert face count + unit extent
    per axis, not absolute lo/hi."""
    m = F.load_model(p)
    assert m.format == fmt, (m.format, fmt)
    assert m.face_count == 12, m.face_count
    assert m.vertex_count >= 8, m.vertex_count
    lo, hi = m.bounds()
    assert all(abs((hi[i] - lo[i]) - 1) < 1e-5 for i in range(3)), (lo, hi)
    return m


def test_registry_covers_required_formats():
    exts = {e for f in F.supported_formats() for e in f.extensions}
    required = {"gltf", "glb", "obj", "fbx", "stl", "ply", "dae", "3ds",
                "x3d", "usd", "usdz", "abc", "bvh"}
    assert required <= exts, required - exts
    for ext in required:
        info = F.format_info(ext)
        assert info and info.status in ("native", "native-basic", "external")
        if info.status == "external":
            assert info.install_hint, ext
    # Honest split: only USDC/Blend stay external; FBX (binary+ASCII
    # subset) and Alembic Ogawa are native-basic, HDF5/USDC are not.
    for ext in ("usdc", "blend"):
        assert F.format_info(ext).status == "external", ext
    for ext in ("fbx", "abc"):
        assert F.format_info(ext).status == "native-basic", ext


def test_roundtrips_native_exports():
    with tempfile.TemporaryDirectory() as d:
        for ext in ("obj", "stl", "ply", "gltf", "glb", "dae", "x3d", "usda", "off", "3ds", "usdz", "fbx", "abc"):
            p = Path(d) / f"cube.{ext}"
            F.save_model(cube(), p)
            assert p.stat().st_size > 0
            check_cube(F.load_model(p), ext)


def test_stl_ascii_and_ply_binary_variants():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cube_ascii.stl"
        F.save_model(cube(), p, binary=False)
        m = F.load_model(p); check_cube(m, "stl"); assert m.metadata["binary"] is False
        p2 = Path(d) / "cube_bin.ply"
        F.save_model(cube(), p2, binary=True)
        m2 = F.load_model(p2); check_cube(m2, "ply")
        assert m2.metadata["ply_format"] == "binary_little_endian"
        assert len(m2.normals) == 8 and len(m2.uvs) == 8


def test_obj_quad_negative_indices_and_groups():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "quad.obj"
        p.write_text("o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                     "vn 0 0 1\nf -4//1 -3//1 -2//1 -1//1\n")
        m = F.load_model(p)
        assert m.face_count == 2 and m.vertex_count == 4
        assert m.metadata["groups"] == ["Quad"] and len(m.normals) == 4


def test_magic_sniff_overrides_wrong_extension():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "actually_glb.obj"
        F.save_model(cube(), Path(d) / "x.glb")
        p.write_bytes((Path(d) / "x.glb").read_bytes())
        assert F.detect_format(p) == "glb"
        check_cube(F.load_model(p), "glb")


def test_gltf_node_translation_applied():
    import base64, json
    with tempfile.TemporaryDirectory() as d:
        F.save_model(cube(), Path(d) / "cube.gltf")
        doc = json.loads((Path(d) / "cube.gltf").read_text())
        doc["nodes"][0]["translation"] = [10, 0, 0]
        (Path(d) / "moved.gltf").write_text(json.dumps(doc))
        m = F.load_model(Path(d) / "moved.gltf")
        lo, hi = m.bounds()
        assert abs(lo[0] - 10) < 1e-5 and abs(hi[0] - 11) < 1e-5, (lo, hi)


def test_bvh_skeleton_and_motion():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "walk.bvh"
        p.write_text(
            "HIERARCHY\nROOT Hips\n{\n OFFSET 0 100 0\n"
            " CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            " JOINT Spine\n {\n  OFFSET 0 10 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "  End Site\n  {\n   OFFSET 0 10 0\n  }\n }\n}\n"
            "MOTION\nFrames: 2\nFrame Time: 0.033333\n"
            "0 100 0 0 0 0 0 0 0\n1 100 0 0 0 0 0 0 0\n")
        m = F.load_model(p)
        assert m.kind == "skeleton" and m.face_count == 0
        assert m.metadata["joint_count"] == 3 and m.metadata["channel_count"] == 9
        assert m.motion["frames"] == 2 and len(m.motion["data"]) == 2
        assert m.vertices[0] == (0.0, 100.0, 0.0)
        assert m.vertices[2] == (0.0, 120.0, 0.0)
        try:
            m.to_ashen_mesh(); assert False, "skeleton must not become Mesh"
        except ValueError:
            pass


def _chunk(cid, body):
    return struct.pack("<HI", cid, 6 + len(body)) + body


def test_3ds_synthetic():
    verts = b"".join(struct.pack("<3f", *v) for v in CUBE_V)
    faces = b"".join(struct.pack("<4H", *f, 0) for f in CUBE_F)
    mesh = _chunk(0x4100, _chunk(0x4110, struct.pack("<H", 8) + verts)
                  + _chunk(0x4120, struct.pack("<H", 12) + faces))
    obj = _chunk(0x4000, b"Cube\0" + mesh)
    data = _chunk(0x4D4D, _chunk(0x3D3D, obj))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cube.3ds"; p.write_bytes(data)
        check_cube(F.load_model(p), "3ds")


def test_usdz_containing_usda():
    with tempfile.TemporaryDirectory() as d:
        F.save_model(cube(), Path(d) / "cube.usda")
        p = Path(d) / "cube.usdz"
        with zipfile.ZipFile(p, "w") as zf:
            zf.write(Path(d) / "cube.usda", "cube.usda")
        check_cube(F.load_model(p), "usdz")


def test_external_formats_raise_with_hint_when_lib_missing():
    # Honest errors either way: library absent -> FormatUnavailable
    # with hint; library present + corrupt file -> ValueError.
    with tempfile.TemporaryDirectory() as d:
        # Garbage FBX: native parser refuses plainly (no fake mesh).
        p = Path(d) / "hero.fbx"
        p.write_bytes(b"Kaydara FBX Binary  \x00\x1a\x00" + b"\0" * 64)
        try:
            F.load_model(p); assert False
        except ValueError as e:
            assert "native subset" in str(e)
        # Corrupt USDC: pxr present (incl. extlib pylibs route, where
        # find_spec may still be None) -> ValueError naming pxr, not a
        # raw pxr ErrorException; pxr absent -> FormatUnavailable.
        p = Path(d) / "hero.usdc"; p.write_bytes(b"PXR-USDC" + b"\0" * 64)
        try:
            F.load_model(p); assert False
        except (ValueError, F.FormatUnavailable) as e:
            assert "usd-core" in str(e), e
        # Corrupt .blend: Blender present -> ValueError naming
        # Blender (not raw RuntimeError); absent -> FormatUnavailable
        # via the assimp fallback route.
        p = Path(d) / "hero.blend"
        p.write_bytes(b"BLENDER-v405" + b"\0" * 512)
        try:
            F.load_model(p); assert False
        except ValueError as e:
            assert "blender" in str(e).lower() \
                or "assimp" in str(e).lower(), e
        except F.FormatUnavailable:
            pass
        # HDF5-flavour Alembic stays external/refused; Ogawa is native.
        p = Path(d) / "cache.abc"; p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)
        try:
            F.load_model(p); assert False
        except F.FormatUnavailable as e:
            assert "alembic" in str(e).lower() and "HDF5" in str(e)


def test_unknown_and_missing_and_bad_export():
    with tempfile.TemporaryDirectory() as d:
        try:
            F.load_model(Path(d) / "nope.obj"); assert False
        except FileNotFoundError:
            pass
        p = Path(d) / "thing.xyz123"; p.write_text("hi")
        try:
            F.load_model(p); assert False
        except F.FormatUnavailable:
            pass
        # Wave34: .blend export works via real Blender when present
        # (verify by loading it back); without it the refusal must
        # carry a hint (never fake).
        try:
            F.save_model(cube(), Path(d) / "cube.blend")
            assert (Path(d) / "cube.blend").stat().st_size > 0
            check_external_cube_roundtrip(Path(d) / "cube.blend", "blend")
        except F.FormatUnavailable as e:
            assert "hint" in str(e)


def test_to_ashen_mesh_expanded():
    m = cube().to_ashen_mesh()  # numpy present in this env; ashen_core optional
    assert m.positions.shape == (36, 3) and m.normals.shape == (36, 3)
    assert m.uvs is not None and m.uvs.shape == (36, 2)  # UVs carried over


def test_to_ashen_mesh_identity_is_core_mesh():
    # Regression: fallback used to re-execute scene.py as "ashen_core_scene"
    # (or a fresh duck class per call), so type identity differed across
    # calls and core's isinstance(mesh, Mesh) rejected the result.
    a, b = cube().to_ashen_mesh(), cube().to_ashen_mesh()
    assert type(a) is type(b), (type(a), type(b))
    core_scene = (Path(__file__).resolve().parents[3]
                  / "Ashen Core" / "src" / "ashen_core" / "scene.py")
    if core_scene.exists():  # in-repo core copy must be the class used
        mod = sys.modules.get("ashen_core.scene")
        assert mod is not None, "core scene.py not registered as ashen_core.scene"
        assert type(a) is mod.Mesh
        assert isinstance(a, mod.Mesh)  # what core Scene.add checks
        assert Path(mod.__file__).resolve() == core_scene


def test_native_counts_39_import_38_export_18_external():
    native = [f for f in F.supported_formats() if f.status != "external"]
    external = [f for f in F.supported_formats() if f.status == "external"]
    assert sum(f.can_import for f in native) == 39, native
    assert sum(f.can_export for f in native) == 38, native
    assert len(external) == 18 and all(f.install_hint for f in external)


def test_roundtrip_fidelity_matrix():
    # (normals preserved, uvs preserved) per format; STL/3DS geometry
    # only and OFF/NOFF normals-only are inherent format limits.
    expect = {"obj": (8, 8), "ply": (8, 8), "gltf": (8, 8), "glb": (8, 8),
              "dae": (8, 8), "x3d": (8, 8), "usda": (8, 8), "usdz": (8, 8),
              "off": (8, 0), "stl": (0, 0), "3ds": (0, 0)}
    src = cube()
    with tempfile.TemporaryDirectory() as d:
        for ext, (nn, nu) in expect.items():
            p = Path(d) / f"m.{ext}"
            F.save_model(src, p)
            m = F.load_model(p)
            check_cube(m, ext)
            assert len(m.normals) == nn, (ext, len(m.normals))
            assert len(m.uvs) == nu, (ext, len(m.uvs))
            if nu:
                for (u, v), (su, sv) in zip(sorted(m.uvs), sorted(src.uvs)):
                    assert abs(u - su) < 1e-6 and abs(v - sv) < 1e-6, ext
                assert max(u for u, _ in m.uvs) > 0.99, (ext, m.uvs)
            # second round-trip must be stable too
            p2 = Path(d) / f"m2.{ext}"
            F.save_model(m, p2)
            check_cube(F.load_model(p2), ext)


def _skinned():
    m = cube()
    m.joint_indices = [(0, 1, 0, 0)] * 8
    m.joint_weights = [(0.75, 0.25, 0.0, 0.0)] * 8
    ident = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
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
    return m


def test_gltf_glb_skin_animation_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        for ext in ("gltf", "glb"):
            p = Path(d) / f"s.{ext}"
            F.save_model(_skinned(), p)
            m = F.load_model(p)
            assert m.metadata["has_skinning"] and m.metadata["has_animation"]
            assert m.joint_indices == [(0, 1, 0, 0)] * 8, m.joint_indices
            assert all(abs(w[0] - 0.75) < 1e-6 for w in m.joint_weights)
            assert m.skins[0]["joints"] == ["root", "tip"]
            assert m.skins[0]["joint_nodes"][1]["parent"] == 0
            assert len(m.skins[0]["inverse_bind_matrices"]) == 2
            ch = m.animations[0]["channels"][0]
            assert m.animations[0]["name"] == "wave"
            assert ch["target_joint"] == 1 and ch["path"] == "translation"
            assert ch["times"] == [0.0, 1.0]
            assert ch["values"][1] == (0.0, 2.0, 0.0)
            assert len(m.uvs) == 8  # UVs survive alongside skinning


def test_dae_skin_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "s.dae"
        F.save_model(_skinned(), p)
        m = F.load_model(p)
        check_cube(m, "dae")
        assert m.metadata["has_skinning"], m.metadata
        assert m.skins[0]["joints"] == ["root", "tip"]
        assert all(abs(w[0] - 0.75) < 1e-6 for w in m.joint_weights)
        assert len(m.normals) == 8 and len(m.uvs) == 8


def test_bvh_roundtrip():
    text = ("HIERARCHY\nROOT Hips\n{\n OFFSET 0 100 0\n"
            " CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            " JOINT Spine\n {\n  OFFSET 0 10 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n"
            "  End Site\n  {\n   OFFSET 0 10 0\n  }\n }\n}\n"
            "MOTION\nFrames: 2\nFrame Time: 0.0333333\n"
            "0 100 0 0 0 0 1 2 3\n1 100 0 0 0 0 4 5 6\n")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "walk.bvh"; p.write_text(text)
        m = F.load_model(p)
        p2 = Path(d) / "walk2.bvh"
        F.save_model(m, p2)
        m2 = F.load_model(p2)
        assert m2.kind == "skeleton" and m2.metadata["joint_count"] == 3
        assert m2.metadata["channel_count"] == 9
        assert m2.motion["frames"] == 2
        assert m2.motion["data"][1] == [1.0, 100.0, 0, 0, 0, 0, 4.0, 5.0, 6.0]
        assert [j["name"] for j in m2.skeleton] == \
            [j["name"] for j in m.skeleton]
        assert m2.vertices == m.vertices
        # mesh model without skeleton: honest error, not empty file
        try:
            F.save_model(cube(), Path(d) / "x.bvh"); assert False
        except ValueError:
            pass


def test_variant_imports_dae_x3d_usda_off():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "a.x3d").write_text(
            '<X3D><Scene><Shape><IndexedFaceSet coordIndex="0 1 2 -1">'
            '<Coordinate point="0 0 0 1 0 0 0 1 0"/>'
            '<Normal vector="0 0 1 0 0 1 0 0 1"/>'
            '<TextureCoordinate point="0 0 1 0 0 1"/>'
            '</IndexedFaceSet></Shape></Scene></X3D>')
        m = F.load_model(d / "a.x3d")
        assert len(m.normals) == 3 and len(m.uvs) == 3
        (d / "a.usda").write_text(
            '#usda 1.0\ndef Mesh "m" {\n'
            ' point3f[] points=[(0,0,0),(1,0,0),(0,1,0)]\n'
            ' normal3f[] normals=[(0,0,1),(0,0,1),(0,0,1)]\n'
            ' float2[] primvars:st=[(0,0),(1,0),(0,1)]\n'
            ' int[] faceVertexCounts=[3]\n int[] faceVertexIndices=[0,1,2]\n}')
        m = F.load_model(d / "a.usda")
        assert len(m.normals) == 3 and len(m.uvs) == 3
        (d / "n.off").write_text(
            "NOFF\n3 1 0\n0 0 0 0 0 1\n1 0 0 0 0 1\n0 1 0 0 0 1\n3 0 1 2\n")
        m = F.load_model(d / "n.off")
        assert len(m.normals) == 3 and m.metadata["off_variant"] == "NOFF"
        (d / "s.off").write_text(
            "STOFF\n3 1 0\n0 0 0 0 0\n1 0 0 1 0\n0 1 0 0 1\n3 0 1 2\n")
        assert len(F.load_model(d / "s.off").uvs) == 3


def test_weird_name_and_precision():
    m = cube(); m.name = 'my "hero" <&>\nline'
    m.vertices[0] = (0.123456789, 0, 0)
    with tempfile.TemporaryDirectory() as d:
        for ext in ("dae", "usda", "obj", "stl", "gltf"):
            p = Path(d) / f"w.{ext}"
            F.save_model(m, p)
            loaded = F.load_model(p)  # must not break XML/USD/text parse
            assert loaded.face_count == 12, ext
        p = Path(d) / "precise.obj"
        F.save_model(m, p)
        assert any(abs(v[0] - 0.123456789) < 1e-9
                   for v in F.load_model(p).vertices)


def test_external_export_hints_honest():
    with tempfile.TemporaryDirectory() as d:
        # Wave34: usdc (pxr) / blend (Blender) export for real when
        # the library is present -- verified by loading the file
        # back (12 faces, unit extent); otherwise honest refusal.
        for ext in ("usdc", "blend"):
            try:
                F.save_model(cube(), Path(d) / f"x.{ext}")
                assert (Path(d) / f"x.{ext}").stat().st_size > 0, ext
                check_external_cube_roundtrip(Path(d) / f"x.{ext}", ext)
            except F.FormatUnavailable as e:
                assert "hint" in str(e), (ext, e)
        # FBX/Alembic export natively now (binary FBX + Ogawa).
        for ext in ("fbx", "abc"):
            p = Path(d) / f"x.{ext}"
            F.save_model(cube(), p)
            check_cube(F.load_model(p), ext)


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
