"""Depth tests: USD/Alembic/glTF/FBX native-vs-external + round-trips.

Run: python3 contrib/ashen_easy/tests/test_formats_depth.py
Fixtures are hand-written where practical (ASCII FBX text, sparse glTF
JSON, faceVarying USDA) so the reader is not only tested against our
own writer.
"""
import base64
import importlib.util
import json
import struct
import sys
import tempfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("ashen_formats_depth",
                                               HERE / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)
import fbx_io as X          # noqa: E402
import usd_abc as U         # noqa: E402

CUBE_V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
          (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
CUBE_F = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
          (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]


def rich_cube():
    m = F.Model(list(CUBE_V), list(CUBE_F), name="hero")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    m.materials = [{"name": "red", "base_color": [1, 0, 0, 1],
                    "metallic": 0.25, "roughness": 0.5},
                   {"name": "blue", "base_color": [0, 0, 1, 1],
                    "metallic": 0.0, "roughness": 1.0}]
    m.face_materials = [0] * 6 + [1] * 6
    m.colors = [(i / 7, 0.5, 1 - i / 7, 1.0) for i in range(8)]
    m.joint_indices = [(0, 1, 0, 0)] * 8
    m.joint_weights = [(0.75, 0.25, 0.0, 0.0)] * 8
    m.skins = [{"joints": ["root", "tip"],
                "joint_nodes": [{"name": "root", "parent": None,
                                 "translation": [0, 0, 0]},
                                {"name": "tip", "parent": 0,
                                 "translation": [0, 1, 0]}],
                "skeleton": 0,
                "inverse_bind_matrices": [(1, 0, 0, 0, 0, 1, 0, 0,
                                           0, 0, 1, 0, 0, 0, 0, 1)] * 2}]
    m.animations = [{"name": "move", "channels": [{
        "target_joint": 0, "target_name": "root", "path": "translation",
        "times": [0.0, 1.0], "values": [(0, 0, 0), (2, 0, 0)],
        "interpolation": "LINEAR"}]}]
    m.morph_targets = [{"name": "grow",
                        "positions": [(0.1 * i, 0, 0) for i in range(8)],
                        "normals": [(0, 0, 0.1)] * 8}]
    m.morph_weights = [0.5]
    return m


def close(a, b, tol=1e-5):
    return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b))


# ------------------------------------------------------------------ FBX
def test_fbx_binary_and_ascii_roundtrip_rich():
    with tempfile.TemporaryDirectory() as d:
        for ascii_ in (False, True):
            p = Path(d) / ("hero_ascii.fbx" if ascii_ else "hero.fbx")
            F.save_model(rich_cube(), p, ascii=ascii_)
            m = F.load_model(p)
            assert m.format == "fbx" and m.face_count == 12, m.face_count
            assert m.vertex_count == 8
            assert close(m.bounds()[1], (1, 1, 1))
            assert len(m.normals) == 8 and len(m.uvs) == 8
            assert [x["name"] for x in m.materials] == ["red", "blue"]
            assert close(m.materials[0]["base_color"], [1, 0, 0, 1])
            assert m.face_materials == [0] * 6 + [1] * 6, m.face_materials
            assert m.skins and m.skins[0]["joints"] == ["root", "tip"]
            assert close(m.joint_weights[0], (0.75, 0.25, 0, 0))
            ch = m.animations[0]["channels"][0]
            assert ch["path"] == "translation" and ch["times"] == [0.0, 1.0]
            assert close(ch["values"][1], (2, 0, 0))
            assert m.metadata["fbx_flavour"] == ("ascii" if ascii_
                                                 else "binary")


HAND_ASCII_FBX = """; FBX 7.4.0 project file
FBXHeaderExtension:  {
\tFBXHeaderVersion: 1003
\tFBXVersion: 7400
}
Objects:  {
\tGeometry: 100, "Geometry::Quad", "Mesh" {
\t\tVertices: *12 {
\t\t\ta: 0,0,0,2,0,0,2,2,0,0,2,0
\t\t}
\t\tPolygonVertexIndex: *4 {
\t\t\ta: 0,1,2,-4
\t\t}
\t\tLayerElementNormal: 0 {
\t\t\tMappingInformationType: "ByVertice"
\t\t\tReferenceInformationType: "Direct"
\t\t\tNormals: *12 {
\t\t\t\ta: 0,0,1,0,0,1,0,0,1,0,0,1
\t\t\t}
\t\t}
\t}
\tModel: 200, "Model::Quad", "Mesh" {
\t\tVersion: 232
\t\tProperties70:  {
\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",10,0,0
\t\t\tP: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,90
\t\t}
\t}
}
Connections:  {
\tC: "OO",100,200
\tC: "OO",200,0
}
"""


def test_fbx_handwritten_ascii_transform_and_quad():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "hand.fbx"
        p.write_text(HAND_ASCII_FBX)
        m = F.load_model(p)
        # quad fan -> 2 tris; rotateZ90 then +10x: (2,0,0)->(10,2,0)
        assert m.face_count == 2 and m.vertex_count == 4
        assert close(m.vertices[0], (10, 0, 0)), m.vertices
        assert close(m.vertices[1], (10, 2, 0)), m.vertices
        assert close(m.vertices[2], (8, 2, 0)), m.vertices
        assert len(m.normals) == 4


def test_fbx_zlib_array_and_7500_wide_offsets():
    # Hand-build a 7500 binary FBX (64-bit node offsets) whose Vertices
    # array is zlib-compressed -- neither produced by our writer.
    def prop_s(s):
        raw = s.encode()
        return b"S" + struct.pack("<I", len(raw)) + raw

    def prop_i(v):
        return b"I" + struct.pack("<i", v)

    def prop_l(v):
        return b"L" + struct.pack("<q", v)

    def arr_d(vals):
        raw = struct.pack(f"<{len(vals)}d", *vals)
        comp = zlib.compress(raw)
        return b"d" + struct.pack("<III", len(vals), 1, len(comp)) + comp

    def arr_i(vals):
        raw = struct.pack(f"<{len(vals)}i", *vals)
        return b"i" + struct.pack("<III", len(vals), 0, len(raw)) + raw

    def node(name, props, children, start):
        blob_props = b"".join(props)
        head_len = 25 + len(name)
        body, at = b"", start + head_len + len(blob_props)
        for c in children:
            b_ = c(at)
            body += b_; at += len(b_)
        if children:
            body += b"\0" * 25
        end = start + head_len + len(blob_props) + len(body)
        return (struct.pack("<QQQ", end, len(props), len(blob_props))
                + bytes([len(name)]) + name.encode() + blob_props + body)

    geo = lambda at: node("Geometry",  # noqa: E731
                          [prop_l(100), prop_s("Quad\x00\x01Geometry"),
                           prop_s("Mesh")],
                          [lambda a: node("Vertices",
                                          [arr_d([0, 0, 0, 1, 0, 0,
                                                  0, 1, 0])], [], a),
                           lambda a: node("PolygonVertexIndex",
                                          [arr_i([0, 1, -3])], [], a)], at)
    objects = lambda at: node("Objects", [], [geo], at)  # noqa: E731
    data = b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", 7500)
    data += objects(len(data)) + b"\0" * 25
    scene = X.read_fbx(data)
    assert scene["faces"] == [(0, 1, 2)], scene["faces"]
    assert scene["metadata"]["fbx_version"] == 7500


# ------------------------------------------------------------------ USD
FACE_VARYING_USDA = """#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
)
def Xform "World" {
    double3 xformOp:translate = (5, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "Quad" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    ) {
        rel material:binding = </World/Mat>
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        normal3f[] normals = [(0,0,1), (0,0,1), (0,0,1),
                              (0,0,1), (0,0,1), (0,0,1)]
        float2[] primvars:st = [(0,0), (1,0), (1,1), (0,1)]
        int[] primvars:st:indices = [0, 1, 2, 0, 2, 3]
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
        uniform token subdivisionScheme = "none"
    }
    def Sphere "Ball" {
        double radius = 2
        double3 xformOp:translate = (0, 3, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Cube "Box" {
        double size = 2
        quatf xformOp:orient = (0.7071068, 0, 0, 0.7071068)
        uniform token[] xformOpOrder = ["xformOp:orient"]
    }
}
"""


def test_usd_facevarying_indices_geometric_material():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "shot.usda"
        p.write_text(FACE_VARYING_USDA)
        m = F.load_model(p)
        # Quad expands to 6 corners (faceVarying st/normals), Ball+Box
        # tessellate; World +5x applies to all.
        assert m.metadata["prims"] == ["/World/Quad", "/World/Ball",
                                       "/World/Box"], m.metadata["prims"]
        assert close(m.vertices[0], (5, 0, 0)), m.vertices[:2]
        assert close(m.vertices[1], (6, 0, 0))
        assert len(m.uvs) == m.vertex_count, (len(m.uvs), m.vertex_count)
        assert m.uvs[3] == (0.0, 0.0) and m.uvs[4] == (1.0, 1.0), m.uvs[:6]
        assert m.materials and m.materials[0]["name"] == "Mat"
        assert m.face_materials[:2] == [0, 0]
        lo, hi = m.bounds()
        assert hi[1] > 4.9, (lo, hi)  # sphere centre y=3 radius 2
        stage = U.parse_usda(FACE_VARYING_USDA)
        entries = stage.evaluate()
        assert entries[0]["face_varying"] is True
        assert entries[0]["subdivision_scheme"] == "none"
        assert entries[1]["type"] == "Sphere" and entries[1]["faces"]
        assert entries[2]["type"] == "Cube" and len(entries[2]["faces"]) == 12


def test_usd_load_model_time_and_variants():
    text = U.build_usda(
        {"name": "World", "type": "Xform", "children": [
            {"name": "M", "type": "Mesh",
             "points": [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
             "counts": [3], "indices": [0, 1, 2],
             "time_samples": {"xformOp:translate": {1: (0, 0, 0),
                                                    11: (10, 0, 0)}},
             "variant_sets": {"look": {"big": {
                 "points": [(0, 0, 0), (9, 0, 0), (0, 1, 0)]}}},
             "variants": {"look": "big"}}]})
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "anim.usda"
        p.write_text(text)
        assert close(F.load_model(p, time=6).vertices[1], (14, 0, 0))
        assert close(F.load_model(p, time=1).vertices[1], (9, 0, 0))


# -------------------------------------------------------------- Alembic
def test_abc_formats_roundtrip_and_time_uv_xform():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cache.abc"
        F.save_model(rich_cube(), p)
        assert p.read_bytes()[:5] == b"Ogawa"
        m = F.load_model(p)
        assert m.format == "abc" and m.face_count == 12
        assert len(m.normals) == 8 and len(m.uvs) == 8, (m.normals, m.uvs)
        assert close(m.bounds()[1], (1, 1, 1))
        # hand spec: xform translate + uv compound + 2 time samples
        spec = [{"name": "Hero", "properties": [
            {"name": ".xform", "kind": "compound", "children": [
                {"name": "translate", "kind": "array", "pod": "float64",
                 "extent": 3, "samples": [[(10.0, 0.0, 0.0)]]}]},
            {"name": ".geom", "kind": "compound", "children": [
                {"name": "P", "kind": "array", "pod": "float32", "extent": 3,
                 "time_sampling_index": 0,
                 "samples": [[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                             [(0, 0, 0), (3, 0, 0), (0, 1, 0)]]},
                {"name": "faceIndices", "kind": "array", "pod": "int32",
                 "samples": [[0, 1, 2]]},
                {"name": "faceCounts", "kind": "array", "pod": "int32",
                 "samples": [[3]]},
                {"name": "uv", "kind": "compound", "children": [
                    {"name": "vals", "kind": "array", "pod": "float32",
                     "extent": 2, "samples": [[(0, 0), (1, 0), (0, 1)]]},
                    {"name": "indices", "kind": "array", "pod": "int32",
                     "samples": [[0, 1, 2]]}]}]}]}]
        data = U.write_abc(None, spec, time_samplings=[
            {"samples": [0.0, 1.0], "time_per_cycle": 1.0}])
        q = Path(d) / "hand.abc"
        q.write_bytes(data)
        early = F.load_model(q, time=0.0)
        late = F.load_model(q, time=1.0)
        assert close(early.vertices[1], (11, 0, 0)), early.vertices
        assert close(late.vertices[1], (13, 0, 0)), late.vertices
        assert early.uvs[1] == (1.0, 0.0)


# ---------------------------------------------------------------- glTF
def test_gltf_materials_colors_morph_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        for ext in ("gltf", "glb"):
            p = Path(d) / f"hero.{ext}"
            F.save_model(rich_cube(), p)
            m = F.load_model(p)
            assert [x["name"] for x in m.materials] == ["red", "blue"], ext
            assert close(m.materials[0]["base_color"], [1, 0, 0, 1])
            assert abs(m.materials[0]["metallic"] - 0.25) < 1e-6
            assert sorted(m.face_materials) == [0] * 6 + [1] * 6, ext
            assert len(m.colors) == 8 and close(m.colors[7], (1, 0.5, 0, 1))
            assert len(m.morph_targets) == 1, ext
            assert m.morph_targets[0]["name"] == "grow"
            assert close(m.morph_targets[0]["positions"][7], (0.7, 0, 0))
            assert m.morph_weights == [0.5]
            assert m.skins[0]["joints"] == ["root", "tip"]


def test_gltf_sparse_accessor_hand_fixture():
    # POSITION base = 3 zero verts; sparse overrides vertex 1 and 2.
    sparse_idx = struct.pack("<2H", 1, 2)
    sparse_val = struct.pack("<6f", 1, 0, 0, 0, 1, 0)
    indices = struct.pack("<3H", 0, 1, 2)
    blob = sparse_idx + sparse_val + indices
    doc = {
        "asset": {"version": "2.0"}, "scene": 0,
        "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0},
                                    "indices": 1}]}],
        "accessors": [
            {"componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 0],
             "sparse": {"count": 2,
                        "indices": {"bufferView": 0, "componentType": 5123},
                        "values": {"bufferView": 1}}},
            {"bufferView": 2, "componentType": 5123, "count": 3,
             "type": "SCALAR"}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(sparse_idx)},
            {"buffer": 0, "byteOffset": len(sparse_idx),
             "byteLength": len(sparse_val)},
            {"buffer": 0, "byteOffset": len(sparse_idx) + len(sparse_val),
             "byteLength": len(indices)}],
        "buffers": [{"byteLength": len(blob),
                     "uri": "data:application/octet-stream;base64,"
                            + base64.b64encode(blob).decode()}],
    }
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sparse.gltf"
        p.write_text(json.dumps(doc))
        m = F.load_model(p)
        assert m.vertices == [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                              (0.0, 1.0, 0.0)], m.vertices


def test_cross_format_matrix_39_native():
    # wave34: registry grew 14/2 -> 39 native / 18 external (wave28/33);
    # matrix now covers every native mesh format. Point clouds
    # (xyz/pts/pcd/las/trc) round-trip vertices with 0 faces, lws is
    # import-only (can_export False), bvh skeleton-only.
    native = [f for f in F.supported_formats() if f.status != "external"]
    external = [f for f in F.supported_formats() if f.status == "external"]
    assert len(native) == 39 and len(external) == 18
    assert {"usdc", "blend"} <= {f.extensions[0] for f in external}
    point_cloud = {"xyz", "pts", "pcd", "las", "trc"}
    with tempfile.TemporaryDirectory() as d:
        for info in native:
            ext = info.extensions[0]
            if ext == "bvh" or not info.can_export:
                continue  # skeleton-only / import-only, covered elsewhere
            p = Path(d) / f"cube.{ext}"
            F.save_model(rich_cube(), p)
            m = F.load_model(p)
            assert m.face_count == (0 if ext in point_cloud else 12), \
                (ext, m.face_count)
            lo, hi = m.bounds()
            assert close(lo, (0, 0, 0), 1e-4) and close(hi, (1, 1, 1), 1e-4), \
                (ext, lo, hi)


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
