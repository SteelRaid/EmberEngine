"""Wave26 AREA17 formats tests: cameras/lights/hierarchy, skin/morph/
material animation evaluation, BVH root translation, partial vertex
colours, real-Ogawa Alembic layout, assimp/pxr honest refusal.

Run: python3 tests/test_wave26_formats.py  (plain runner)
External-file legs (CesiumMan/Fox/Blender .abc/assimp/pxr) live in
proof_wave26_formats.py with named licences + sha256.
"""
import math
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import formats as F  # noqa: E402
import usd_abc as U  # noqa: E402

QUAD_V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
QUAD_F = [(0, 1, 2), (0, 2, 3)]


def test_wave26_camera_light_hierarchy_roundtrip():
    m = F.Model(list(QUAD_V), list(QUAD_F), name="quad")
    m.materials = [{"name": "M", "base_color": [1, 0, 0, 1]}]
    m.face_materials = [0, 0]
    m.cameras = [{"name": "Cam", "type": "perspective", "yfov": 0.9,
                  "aspect": 1.78, "znear": 0.1, "zfar": 50,
                  "position": (0, 0, 5)}]
    m.lights = [{"name": "Key", "type": "spot", "color": [1, 0.5, 0.25],
                 "intensity": 3, "position": (2, 3, 4),
                 "inner_cone": 0.2, "outer_cone": 0.6}]
    with tempfile.TemporaryDirectory() as d:
        F.save_model(m, f"{d}/x.glb")
        m2 = F.load_model(f"{d}/x.glb")
    assert m2.cameras[0]["name"] == "Cam"
    assert abs(m2.cameras[0]["yfov"] - 0.9) < 1e-6
    assert m2.cameras[0]["position"] == (0, 0, 5)
    assert m2.lights[0]["type"] == "spot"
    assert m2.lights[0]["color"] == [1, 0.5, 0.25]
    assert m2.lights[0]["position"] == (2, 3, 4)
    names = [n["name"] for n in m2.nodes]
    assert names == ["quad", "Cam", "Key"], names
    assert m2.nodes[1]["camera"] == 0 and m2.nodes[2]["light"] == 0


def test_wave26_material_animation_pointer():
    m = F.Model(list(QUAD_V), list(QUAD_F), name="quad")
    m.materials = [{"name": "M", "base_color": [1, 0, 0, 1]}]
    m.face_materials = [0, 0]
    m.material_animations = [{"name": "fade", "channels": [{
        "pointer": "/materials/0/pbrMetallicRoughness/baseColorFactor",
        "material": 0, "property": "baseColorFactor",
        "times": [0, 2], "values": [(1, 0, 0, 1), (0, 0, 1, 1)],
        "interpolation": "LINEAR"}]}]
    with tempfile.TemporaryDirectory() as d:
        F.save_model(m, f"{d}/x.glb")
        m2 = F.load_model(f"{d}/x.glb")
    assert F.materials_at(m2, 0)[0]["base_color"] == [1.0, 0.0, 0.0, 1.0]
    assert F.materials_at(m2, 1)[0]["base_color"] == [0.5, 0.0, 0.5, 1.0]
    assert F.materials_at(m2, 2)[0]["base_color"] == [0.0, 0.0, 1.0, 1.0]


def test_wave26_bvh_root_translation_fk():
    bvh = """HIERARCHY
ROOT hip
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT knee
  {
    OFFSET 0 -10 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -10 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 100 0 0 0 0 0 0 0
50 100 -20 0 0 0 90 0 0
"""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "walk.bvh"
        p.write_text(bvh)
        m = F.load_model(p)
    f0 = F.bvh_frame_positions(m, 0)
    f1 = F.bvh_frame_positions(m, 1)
    assert f0["hip"] == (0.0, 100.0, 0.0), f0
    assert f1["hip"] == (50.0, 100.0, -20.0), f1  # root translation
    # bone length preserved under knee rotation
    for f in (f0, f1):
        d = math.dist(f["hip"], f["knee"])
        assert abs(d - 10.0) < 1e-6, (f, d)
    assert abs(f1["knee_end"][0] - 60.0) < 1e-6  # knee Z-rotated


def test_wave26_morph_and_skin_evaluate():
    m = F.Model(list(QUAD_V), list(QUAD_F), name="quad")
    m.morph_targets = [{"name": "lift",
                        "positions": [(0, 0, 1)] * 4, "normals": []}]
    m.morph_weights = [0.5]
    assert F.morph_vertices(m)[0] == (0, 0, 0.5)
    assert F.evaluate_pose(m, 0)[0] == (0, 0, 0.5)
    # one joint, identity IBM, animated translation +2x at t=1
    m.joint_indices = [(0, 0, 0, 0)] * 4
    m.joint_weights = [(1, 0, 0, 0)] * 4
    m.skins = [{"joints": ["root"], "joint_nodes": [
        {"name": "root", "parent": None, "translation": [0, 0, 0],
         "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}],
        "skeleton": 0,
        "inverse_bind_matrices": [(1, 0, 0, 0, 0, 1, 0, 0,
                                   0, 0, 1, 0, 0, 0, 0, 1)]}]
    m.animations = [{"name": "slide", "channels": [{
        "target_joint": 0, "target_name": "root",
        "path": "translation", "times": [0, 1],
        "values": [(0, 0, 0), (2, 0, 0)], "interpolation": "LINEAR"}]}]
    assert F.evaluate_pose(m, 0)[0] == (0, 0, 0.5)
    assert F.evaluate_pose(m, 1)[0] == (2, 0, 0.5)


def test_wave26_partial_vertex_colors_kept():
    # two prims sharing nothing: prim A no COLOR_0, prim B coloured.
    # Old loader dropped the whole channel (VertexColorTest bug).
    import json as _json
    verts = QUAD_V + [(2, 0, 0), (3, 0, 0), (3, 1, 0), (2, 1, 0)]
    cols = [(1, 0, 0, 1)] * 4
    blob = b"".join(struct.pack("<3f", *v) for v in verts)
    blob += b"".join(struct.pack("<4f", *c) for c in cols)
    blob += struct.pack("<6I", 0, 1, 2, 0, 2, 3)
    blob += struct.pack("<6I", 4, 5, 6, 4, 6, 7)
    doc = {"asset": {"version": "2.0"}, "scene": 0,
           "scenes": [{"nodes": [0, 1]}],
           "nodes": [{"mesh": 0, "name": "plain"},
                     {"mesh": 1, "name": "coloured"}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0},
                                       "indices": 2}]},
                      {"primitives": [{"attributes": {"POSITION": 4,
                                                      "COLOR_0": 1},
                                       "indices": 3}]}],
           "accessors": [
               {"bufferView": 0, "componentType": 5126, "count": 8,
                "type": "VEC3", "min": [0, 0, 0], "max": [3, 1, 0]},
               {"bufferView": 1, "componentType": 5126, "count": 4,
                "type": "VEC4"},
               {"bufferView": 2, "componentType": 5125, "count": 6,
                "type": "SCALAR"},
               {"bufferView": 3, "componentType": 5125, "count": 6,
                "type": "SCALAR"},
               {"bufferView": 0, "byteOffset": 48, "componentType": 5126,
                "count": 4, "type": "VEC3",
                "min": [2, 0, 0], "max": [3, 1, 0]}],
           "bufferViews": [
               {"buffer": 0, "byteOffset": 0, "byteLength": 96},
               {"buffer": 0, "byteOffset": 96, "byteLength": 64},
               {"buffer": 0, "byteOffset": 160, "byteLength": 24},
               {"buffer": 0, "byteOffset": 184, "byteLength": 24}],
           "buffers": [{"byteLength": len(blob)}]}
    # POSITION accessor shared by both meshes (8 verts); coloured prim
    # colours only its 4 -- loader must pad, not drop.
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.glb"
        js = _json.dumps(doc).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        data = struct.pack("<4sII", b"glTF", 2,
                           12 + 8 + len(js) + 8 + len(blob))
        data += struct.pack("<I4s", len(js), b"JSON") + js
        data += struct.pack("<I4s", len(blob), b"BIN\0") + blob
        p.write_bytes(data)
        m = F.load_model(p)
    assert len(m.colors) == m.vertex_count, (len(m.colors),
                                              m.vertex_count)
    assert (1.0, 0.0, 0.0, 1.0) in m.colors


def test_wave26_real_ogawa_layout_roundtrip():
    # Writer now emits the real 32-byte object-header hash trailer;
    # reader parses it (and legacy no-trailer files via fallback).
    data = U.write_abc(None, [{
        "name": "Cube", "metadata": {"schema": "AbcGeom_PolyMesh_v1"},
        "properties": [{"name": ".geom", "kind": "compound",
                        "children": [
                            {"name": "P", "kind": "array",
                             "pod": "float32", "extent": 3,
                             "samples": [[(0, 0, 0), (1, 0, 0),
                                          (0, 1, 0)]]},
                            {"name": ".faceIndices", "kind": "array",
                             "pod": "int32", "extent": 1,
                             "samples": [[0, 1, 2]]},
                            {"name": ".faceCounts", "kind": "array",
                             "pod": "int32", "extent": 1,
                             "samples": [[3]]}]}]}],
        metadata={"creator": "test"})
    arc = U.read_abc(data)
    assert arc.objects() == ["/", "/Cube"], arc.objects()
    mesh = arc.mesh_at()
    assert mesh["faces"] == [(0, 1, 2)], mesh


def test_wave26_external_refusal_honest():
    # Corrupt external files must refuse, not fake.  Wave34 error
    # contract: library present (Blender/pxr) -> ValueError naming
    # it, never raw RuntimeError/ErrorException; library absent ->
    # FormatUnavailable.  HDF5 Alembic -> FormatUnavailable.
    with tempfile.TemporaryDirectory() as d:
        for name, blob in (("x.blend", b"BLENDER-v405" + b"\0" * 512),
                           ("x.usdc", b"PXR-USDC" + b"\0" * 64),
                           ("x.abc", b"\x89HDF\r\n\x1a\n" + b"\0" * 64)):
            p = Path(d) / name
            p.write_bytes(blob)
            try:
                F.load_model(p)
                raise AssertionError(f"{name} loaded (faked)")
            except (ValueError, F.FormatUnavailable) as e:
                if name == "x.abc":
                    # HDF5 hint must not send users to the SQLAlchemy
                    # 'alembic' PyPI package as if it were the 3D lib
                    assert "SQLAlchemy" in str(e), e


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
