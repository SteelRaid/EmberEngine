"""Wave16 formats: glTF/USD/OBJ permissive import, spec-conformant
export, round-trip fidelity.  Fixtures are hand-authored to the
specs / exporter layouts, ground truth is analytic.  FBX/.blend/USDC
are never faked (wave34): .blend/USDC import+export go through real
Blender/pxr when present (roundtrip verified), corrupt files raise
ValueError naming Blender/pxr (never raw RuntimeError/
ErrorException), and with the library absent they refuse with
FormatUnavailable + hint.

Run: python3 -m pytest contrib/ashen_easy/tests/test_formats_wave16.py -q
 or: python3 contrib/ashen_easy/tests/test_formats_wave16.py
"""
import importlib.util
import json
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


def hero():
    """5 verts / 4 faces, 2 interleaved materials, colours+UV+normals."""
    return F.Model(
        vertices=[(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0),
                  (1, 0.5, 1.5)],
        faces=[(0, 1, 2), (0, 2, 3), (0, 4, 1), (1, 4, 2)],
        normals=[(0, 0, 1)] * 4 + [(0, 1, 0)],
        uvs=[(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)],
        name="Hero Cube",
        materials=[
            {"name": "Red Paint", "base_color": [0.8, 0.1, 0.1, 0.75],
             "metallic": 0.25, "roughness": 0.4, "emissive": [0.1, 0, 0],
             "emissive_strength": 2.5, "alpha_mode": "MASK",
             "alpha_cutoff": 0.33, "double_sided": True},
            {"name": "Blue", "base_color": [0, 0, 1, 1],
             "metallic": 0.0, "roughness": 0.9}],
        face_materials=[0, 1, 0, 1],          # interleaved on purpose
        colors=[(1, 0, 0, 1), (0, 1, 0, 0.5), (0, 0, 1, 1),
                (1, 1, 0, 1), (0.5, 0.5, 0.5, 1)])


def close(a, b, tol=1e-6):
    return all(abs(float(x) - float(y)) < tol for x, y in zip(a, b))


# ------------------------------------------------------------------ OBJ
def test_obj_roundtrip_materials_colors_mtl():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        F.save_model(hero(), d / "hero.obj")
        assert (d / "hero.mtl").exists()          # sibling library
        text = (d / "hero.obj").read_text()
        assert "mtllib hero.mtl" in text and text.count("usemtl") == 4
        m = F.load_model(d / "hero.obj")
        assert m.face_materials == [0, 1, 0, 1]   # face order kept
        assert close(m.materials[0]["base_color"], [0.8, 0.1, 0.1, 0.75])
        assert m.materials[0]["metallic"] == 0.25
        assert m.materials[0]["roughness"] == 0.4  # exact via Pr
        assert close(m.colors[1][:3], (0, 1, 0))
        rep = F.fidelity_report(hero(), m)
        assert rep["positions"]["max_error"] < 1e-9
        assert rep["face_material_agreement"] == 1.0
        # OBJ vertex-colour extension is RGB: alpha 0.5 -> 1, reported
        assert rep["colors"]["max_error"] == 0.5


def test_obj_permissive_import():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "a.mtl").write_text(
            "newmtl Red\nKd 1 0 0\nnewmtl Green\nKd 0 1 0\n")
        (d / "x.obj").write_bytes(
            b"\xef\xbb\xbf# comment\r\nmtllib a.mtl missing.mtl\r\n"
            b"v 0 0 0 1\r\nv 2 0 \\\r\n 0 2\r\nv 0 1 0\r\nv 1 1 0\r\n"
            b"vt 0 0 0\nvt 1 0\nvt 0 1\nvt 1 1\n"
            b"usemtl Red\nf 1/1 2/2 3/3\nusemtl\nf 2/2 4/4 3/3\n"
            b"usemtl Green\nf -4/-4 -2/-2 -1/-1\n")
        m = F.load_model(d / "x.obj")
        assert close(m.vertices[1], (1, 0, 0))    # w=2 divided out
        assert m.face_materials[0] == 0
        assert m.face_materials[1] is None        # bare usemtl clears
        assert m.materials[m.face_materials[2]]["name"] == "Green"
        assert close(m.materials[0]["base_color"][:3], [1, 0, 0])


# ----------------------------------------------------------------- glTF
def test_gltf_roundtrip_alpha_cutoff_emissive_strength():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for ext in ("gltf", "glb"):
            F.save_model(hero(), d / f"hero.{ext}")
            m = F.load_model(d / f"hero.{ext}")
            mat = m.materials[0]
            assert mat["alpha_mode"] == "MASK"
            assert mat["alpha_cutoff"] == 0.33
            assert mat["emissive_strength"] == 2.5
            assert mat["double_sided"] is True
            rep = F.fidelity_report(hero(), m)
            assert rep["positions"]["max_error"] < 1e-6
            assert rep["colors"]["max_error"] < 1e-6
            assert rep["face_material_agreement"] == 1.0
        doc = json.loads((d / "hero.gltf").read_text())
        assert doc["extensionsUsed"] == ["KHR_materials_emissive_strength"]
        assert all(v["byteOffset"] % 4 == 0 for v in doc["bufferViews"])


def test_gltf_buffer_alignment_odd_joints():
    m = hero()
    m.joint_indices = [(0, 0, 0, 0)] * 5      # 20 ubytes: odd view size
    m.joint_weights = [(1, 0, 0, 0)] * 5
    m.skins = [{"joints": ["root"],
                "joint_nodes": [{"name": "root", "parent": None}],
                "skeleton": 0,
                "inverse_bind_matrices": [(1, 0, 0, 0, 0, 1, 0, 0,
                                           0, 0, 1, 0, 0, 0, 0, 1)]}]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "skin.gltf"
        F.save_model(m, p)
        doc = json.loads(p.read_text())
        assert all(v["byteOffset"] % 4 == 0 for v in doc["bufferViews"])
        back = F.load_model(p)
        assert back.joint_indices == m.joint_indices
        assert back.skins[0]["joints"] == ["root"]


def _gltf_doc(prims, nodes, scenes, blob):
    return {"asset": {"version": "2.0"}, "scene": 0, "scenes": scenes,
            "nodes": nodes, "meshes": [{"primitives": prims}],
            "buffers": [{"byteLength": len(blob), "uri": "buf%20data.bin"}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0,
                             "byteLength": 48},
                            {"buffer": 0, "byteOffset": 48,
                             "byteLength": len(blob) - 48}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4,
                 "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5123, "count": 4,
                 "type": "SCALAR"}]}


def test_gltf_strip_fan_percent_uri_unreferenced_node():
    pos = struct.pack("<12f", 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for mode, idx, expect in ((5, (0, 1, 2, 3), [(0, 1, 2), (2, 1, 3)]),
                                  (6, (0, 1, 3, 2), [(0, 1, 3), (0, 3, 2)])):
            blob = pos + struct.pack("<4H", *idx)
            (d / "buf data.bin").write_bytes(blob)   # space in filename
            doc = _gltf_doc(
                [{"attributes": {"POSITION": 0}, "indices": 1,
                  "mode": mode}],
                [{"mesh": 0, "name": "shown"},
                 {"mesh": 0, "name": "library-only",
                  "translation": [100, 0, 0]}],
                [{"nodes": [0]}], blob)
            (d / "x.gltf").write_text(json.dumps(doc))
            m = F.load_model(d / "x.gltf")
            assert m.faces == expect, (mode, m.faces)
            assert m.vertex_count == 4      # unreferenced node excluded
            assert m.bounds()[1][0] == 1    # not translated by 100


# ------------------------------------------------------------------ USD
def test_usda_roundtrip_materials_subsets_colors():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        F.save_model(hero(), d / "hero.usda")
        text = (d / "hero.usda").read_text()
        for needle in ('defaultPrim = "Hero_Cube"', 'upAxis = "Y"',
                       "metersPerUnit = 1", "float3[] extent",
                       'subdivisionScheme = "none"', "GeomSubset",
                       "UsdPreviewSurface", "primvars:displayColor",
                       "primvars:displayOpacity"):
            assert needle in text, needle
        m = F.load_model(d / "hero.usda")
        assert m.face_materials == [0, 1, 0, 1]
        # USD identifiers cannot hold spaces: name is normalised,
        # values are exact.
        assert m.materials[0]["name"] == "Red_Paint"
        assert close(m.materials[0]["base_color"], [0.8, 0.1, 0.1, 0.75])
        assert m.materials[0]["metallic"] == 0.25
        assert close(m.colors[1], (0, 1, 0, 0.5))   # opacity kept
        rep = F.fidelity_report(hero(), m)
        assert rep["positions"]["max_error"] < 1e-9
        assert rep["area_error"] < 1e-9 and rep["volume_error"] < 1e-9


def test_usda_single_material_binding_and_subset_polygon():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        one = hero()
        one.materials, one.face_materials = one.materials[:1], [0] * 4
        F.save_model(one, d / "one.usda")
        assert "GeomSubset" not in (d / "one.usda").read_text()
        assert F.load_model(d / "one.usda").face_materials == [0] * 4
        # Hand fixture: quad polygons, subset index = polygon index.
        (d / "hand.usda").write_text("""#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
)
def Xform "World"
{
    def Mesh "Quad"
    {
        point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),
                            (2,0,0),(3,0,0),(3,1,0),(2,1,0)]
        int[] faceVertexCounts = [4, 4]
        int[] faceVertexIndices = [0,1,2,3, 4,5,6,7]
        uniform token subdivisionScheme = "none"
        def GeomSubset "left"
        {
            uniform token elementType = "face"
            int[] indices = [0]
            rel material:binding = </World/Red>
        }
        def GeomSubset "right"
        {
            uniform token elementType = "face"
            int[] indices = [1]
            rel material:binding = </World/Blue>
        }
    }
    def Material "Red"
    {
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (1, 0, 0)
        }
    }
    def Material "Blue"
    {
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0, 0, 1)
        }
    }
}
""")
        m = F.load_model(d / "hand.usda")
        assert m.face_count == 4                  # 2 quads fan -> 4 tris
        assert m.face_materials == [0, 0, 1, 1], m.face_materials
        assert close(m.materials[1]["base_color"][:3], [0, 0, 1])


def test_usdz_aligned_stored_root_first():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hero.usdz"
        F.save_model(hero(), p)
        data = p.read_bytes()
        assert data[:4] == b"PK\x03\x04"
        nlen, elen = struct.unpack_from("<HH", data, 26)
        data_offset = 30 + nlen + elen
        assert data_offset % 64 == 0, data_offset   # USDZ alignment
        with zipfile.ZipFile(p) as zf:
            infos = zf.infolist()
            assert infos[0].filename.endswith(".usda")
            assert infos[0].compress_type == zipfile.ZIP_STORED
            assert zf.testzip() is None
        m = F.load_model(p)
        assert m.face_materials == [0, 1, 0, 1]
        assert F.fidelity_report(hero(), m)["area_error"] < 1e-9


# -------------------------------------------------------------- honesty
def test_fidelity_report_names_dropped_channel():
    bare = F.Model(list(hero().vertices), list(hero().faces))
    rep = F.fidelity_report(hero(), bare)
    assert rep["normals"]["preserved"] is False
    assert rep["normals"]["max_error"] is None      # not a fake zero
    assert rep["materials"][0]["preserved"] is False
    assert rep["face_material_agreement"] == 0.0


def test_never_fake_blend_usdc():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # Corrupt USDC: ValueError naming pxr when present (incl.
        # extlib pylibs route), FormatUnavailable when absent.
        (d / "x.usdc").write_bytes(b"PXR-USDC" + b"\0" * 64)
        try:
            F.load_model(d / "x.usdc"); assert False
        except (ValueError, F.FormatUnavailable) as e:
            assert "usd-core" in str(e), e
        # Corrupt .blend: ValueError naming Blender/assimp when a
        # real importer is present, FormatUnavailable when neither
        # is -- never a raw RuntimeError.
        (d / "x.blend").write_bytes(b"BLENDER-v405" + b"\0" * 256)
        try:
            F.load_model(d / "x.blend"); assert False
        except F.FormatUnavailable:
            pass
        except ValueError as e:
            assert "assimp" in str(e) or "blender" in str(e).lower(), e
        # Wave34: export is real via Blender when present -- verify
        # by loading back (hero: 4 faces, extent 2x1x1.5 up to axis
        # conversion); absent -> FormatUnavailable, never faked.
        for ext in ("blend", "usdc"):
            try:
                F.save_model(hero(), d / f"x.{ext}")
                assert (d / f"x.{ext}").stat().st_size > 0, ext
                back = F.load_model(d / f"x.{ext}")
                assert back.format == ext and back.face_count == 4, \
                    (ext, back.format, back.face_count)
                lo, hi = back.bounds()
                extent = sorted(hi[i] - lo[i] for i in range(3))
                assert all(abs(a - b) < 1e-5 for a, b in
                           zip(extent, (1.0, 1.5, 2.0))), (ext, extent)
            except F.FormatUnavailable:
                pass


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_")]
    for name, fn in tests:
        fn(); print(f"ok {name}")
    print(f"{len(tests)} tests passed")
