"""External-truth import tests: Blender-exporter-style fixtures.

Run: python3 contrib/ashen_easy/tests/test_formats_blender_style.py

These fixtures are hand-authored to the documented Blender
exporter layouts (glTF
Blender I/O generator/Y-up/primitives-per-material, OBJ mtllib+usemtl,
USD PreviewSurface + faceVarying primvars, Alembic indexed N/uv
compounds, FBX LayerElements, Collada visual_scene/effects, PLY
colour properties) with analytically known ground-truth values --
never produced by our own writers (except the Alembic Ogawa container
encoding, whose object spec/values here are hand-defined; SDK interop
remains unverified).  FBX/Blend/USDC are never faked (wave34):
.blend import/export goes through real Blender when present
(roundtrip verified), corrupt .blend/USDC raise ValueError naming
Blender/pxr (never raw RuntimeError/ErrorException), and with the
library absent they refuse with FormatUnavailable + hint; HDF5
refuses honestly, corrupt FBX raises.
"""
import importlib.util
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("ashen_formats_ext",
                                               HERE / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)
import usd_abc as U          # noqa: E402

ROUGH_NS18 = math.sqrt(2.0 / 20.0)     # 0.31622776601683794 (OBJ Ns / DAE)
# Blender FBX writes Shininess = (1 - roughness)^2 * 100, so the FBX
# importer inverts that exactly instead of the Phong Ns formula above.
ROUGH_FBX_SHININESS18 = 1.0 - math.sqrt(18.0 / 100.0)  # 0.5757359312880714


def close(a, b, tol=1e-5):
    return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b))


# ------------------------------------------------------------------ glTF
def write_blender_gltf(d):
    """Blender glTF: external .bin, node TRS (scale2, rotZ90, t=(10,0,0)),
    two material primitives sharing attributes, ubyte COLOR_0/JOINTS_0,
    morph targetNames, skin, rotation animation."""
    arrays = []   # (bytes, componentType, type, normalized, minmax)

    def add(vals, fmt, comp, typ, normalized=False):
        flat = [c for v in vals for c in (v if isinstance(v, tuple) else (v,))]
        arrays.append((struct.pack(f"<{len(flat)}{fmt}", *flat),
                       comp, typ, normalized, len(vals)))
        return len(arrays) - 1

    pos = add([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], "f", 5126, "VEC3")
    nor = add([(1, 0, 0)] * 4, "f", 5126, "VEC3")
    uv = add([(0, 0), (1, 0), (1, 1), (0, 1)], "f", 5126, "VEC2")
    col = add([(255, 128, 0, 255)] * 4, "B", 5121, "VEC4", True)
    jnt = add([(0, 1, 0, 0)] * 4, "B", 5121, "VEC4")
    wgt = add([(0.75, 0.25, 0, 0)] * 4, "f", 5126, "VEC4")
    morph = add([(0, 0, 0.5)] * 4, "f", 5126, "VEC3")
    idx0 = add([0, 1, 2], "H", 5123, "SCALAR")
    idx1 = add([0, 2, 3], "H", 5123, "SCALAR")
    ibm = add([(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)] * 2,
              "f", 5126, "MAT4")
    times = add([0.0, 0.5], "f", 5126, "SCALAR")
    quats = add([(0, 0, 0, 1), (0, 0, math.sqrt(0.5), math.sqrt(0.5))],
                "f", 5126, "VEC4")
    blob, views, accessors = b"", [], []
    for raw, comp, typ, normalized, count in arrays:
        while len(blob) % 4:
            blob += b"\0"
        views.append({"buffer": 0, "byteOffset": len(blob),
                      "byteLength": len(raw)})
        acc = {"bufferView": len(views) - 1, "componentType": comp,
               "count": count, "type": typ}
        if normalized:
            acc["normalized"] = True
        accessors.append(acc)
        blob += raw
    attrs = {"POSITION": pos, "NORMAL": nor, "TEXCOORD_0": uv,
             "COLOR_0": col, "JOINTS_0": jnt, "WEIGHTS_0": wgt}
    doc = {
        "asset": {"generator": "Khronos glTF Blender I/O v4.2.0",
                  "version": "2.0"},
        "scene": 0, "scenes": [{"name": "Scene", "nodes": [0, 1]}],
        "nodes": [
            {"name": "Cube", "mesh": 0, "skin": 0, "weights": [0.25],
             "translation": [10, 0, 0], "scale": [2, 2, 2],
             "rotation": [0, 0, math.sqrt(0.5), math.sqrt(0.5)]},
            {"name": "Root", "children": [2]},
            {"name": "Tip", "translation": [0, 1, 0]}],
        "meshes": [{"name": "Cube", "extras": {"targetNames": ["Key1"]},
                    "primitives": [
                        {"attributes": attrs, "indices": idx0, "material": 0,
                         "targets": [{"POSITION": morph}]},
                        {"attributes": attrs, "indices": idx1,
                         "material": 1}]}],
        "materials": [
            {"name": "Red", "doubleSided": True, "alphaMode": "MASK",
             "alphaCutoff": 0.33, "emissiveFactor": [0.1, 0, 0],
             "extensions": {"KHR_materials_emissive_strength":
                            {"emissiveStrength": 3.0}},
             "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.1, 0.1, 1],
                                      "metallicFactor": 0.9,
                                      "roughnessFactor": 0.35}},
            {"name": "Blue",
             "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 0.5],
                                      "metallicFactor": 0.0,
                                      "roughnessFactor": 1.0}}],
        "skins": [{"joints": [1, 2], "skeleton": 1,
                   "inverseBindMatrices": ibm}],
        "animations": [{"name": "RootAction", "channels": [
            {"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
            "samplers": [{"input": times, "output": quats,
                          "interpolation": "LINEAR"}]}],
        "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(blob), "uri": "hero.bin"}],
    }
    (d / "hero.bin").write_bytes(blob)
    (d / "hero.gltf").write_text(json.dumps(doc))
    return d / "hero.gltf"


def test_gltf_blender_style_known_values():
    with tempfile.TemporaryDirectory() as td:
        m = F.load_model(write_blender_gltf(Path(td)))
        assert m.metadata["generator"].startswith("Khronos glTF Blender")
        assert m.vertex_count == 4 and m.face_count == 2
        # (1,0,0) scale2 -> (2,0,0) rotZ90 -> (0,2,0) + (10,0,0)
        assert close(m.vertices[1], (10, 2, 0)), m.vertices
        assert close(m.vertices[2], (8, 2, 0)), m.vertices
        assert close(m.normals[0], (0, 1, 0)), m.normals
        assert close(m.colors[0], (1, 128 / 255, 0, 1)), m.colors
        assert m.face_materials == [0, 1]
        assert close(m.materials[0]["base_color"], [0.8, 0.1, 0.1, 1])
        assert m.materials[0]["metallic"] == 0.9
        assert m.materials[0]["alpha_cutoff"] == 0.33
        assert m.materials[0]["emissive_strength"] == 3.0
        assert m.skins[0]["joints"] == ["Root", "Tip"]
        assert m.joint_indices[0] == (0, 1, 0, 0)
        assert close(m.joint_weights[0], (0.75, 0.25, 0, 0))
        assert m.morph_targets[0]["name"] == "Key1"
        assert close(m.morph_targets[0]["positions"][0], (0, 0, 0.5))
        assert m.morph_weights == [0.25]
        ch = m.animations[0]["channels"][0]
        assert ch["target_name"] == "Root" and ch["times"] == [0.0, 0.5]
        assert close(ch["values"][1], (0, 0, math.sqrt(0.5), math.sqrt(0.5)))


# ------------------------------------------------------------------- OBJ
BLENDER_OBJ = """# Blender v4.2.0 OBJ File: 'hero.blend'
# www.blender.org
mtllib hero.mtl
o Cube
v 0 0 0 1 0 0
v 2 0 0 0 1 0
v 2 1 0 0 0 1
v 0 1 0 1 1 0
v 3 0 0 0.5 0.5 0.5
v 4 0 0 0.5 0.5 0.5
v 4 1 0 0.5 0.5 0.5
v 3 1 0 0.5 0.5 0.5
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
s off
usemtl Red
f 1/1/1 2/2/1 3/3/1 4/4/1
usemtl Blue
f 5/1/1 6/2/1 7/3/1 8/4/1
"""
BLENDER_MTL = """# Blender MTL File: 'hero.blend'
newmtl Red
Ns 18.000000
Ka 1.000000 1.000000 1.000000
Kd 0.800000 0.100000 0.100000
Ks 0.500000 0.500000 0.500000
Ke 0.000000 0.200000 0.000000
Ni 1.450000
d 1.000000
illum 2
map_Kd red.png
newmtl Blue
Ns 0.000000
Kd 0.000000 0.000000 1.000000
d 0.500000
illum 2
"""


def test_obj_mtl_blender_style_known_values():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "hero.obj").write_text(BLENDER_OBJ)
        (d / "hero.mtl").write_text(BLENDER_MTL)
        m = F.load_model(d / "hero.obj")
        assert m.face_count == 4 and m.vertex_count == 8
        assert [x["name"] for x in m.materials] == ["Red", "Blue"]
        assert close(m.materials[0]["base_color"], [0.8, 0.1, 0.1, 1])
        assert abs(m.materials[0]["roughness"] - ROUGH_NS18) < 1e-9
        assert close(m.materials[0]["emissive"], [0, 0.2, 0])
        assert m.materials[0]["base_color_texture"] == "red.png"
        assert close(m.materials[1]["base_color"], [0, 0, 1, 0.5])
        assert m.face_materials == [0, 0, 1, 1], m.face_materials
        assert close(m.colors[0], (1, 0, 0, 1))     # v x y z r g b
        assert close(m.colors[2], (0, 0, 1, 1))
        assert close(m.bounds()[1], (4, 1, 0))
        assert m.metadata["mtllib"] == "hero.mtl"


# ------------------------------------------------------------------ USDA
BLENDER_USDA = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "World"
{
    def Xform "Cube"
    {
        double3 xformOp:translate = (5, 0, 0)
        float3 xformOp:rotateXYZ = (0, 0, 90)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
        def Mesh "Cube" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {
            rel material:binding = </World/Red>
            point3f[] points = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)]
            normal3f[] normals = [(1, 0, 0), (1, 0, 0), (1, 0, 0),
                                  (1, 0, 0), (1, 0, 0), (1, 0, 0)] (
                interpolation = "faceVarying"
            )
            float2[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
                interpolation = "faceVarying"
            )
            int[] primvars:st:indices = [0, 1, 2, 0, 2, 3]
            color3f[] primvars:displayColor = [(1, 0, 0), (0, 1, 0),
                                               (0, 0, 1), (1, 1, 0)] (
                interpolation = "vertex"
            )
            int[] faceVertexCounts = [3, 3]
            int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
            uniform token subdivisionScheme = "none"
        }
    }
    def Material "Red"
    {
        token outputs:surface.connect = </World/Red/Principled_BSDF.outputs:surface>
        def Shader "Principled_BSDF"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.8, 0.1, 0.1)
            color3f inputs:emissiveColor = (0, 0.2, 0)
            float inputs:metallic = 0.9
            float inputs:roughness = 0.35
            float inputs:opacity = 0.75
            token outputs:surface
        }
    }
}
"""


def test_usda_blender_preview_surface_known_values():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hero.usda"
        p.write_text(BLENDER_USDA)
        m = F.load_model(p)
        # (2,0,0) rotZ90 -> (0,2,0) + translate (5,0,0); normal (1,0,0)->(0,1,0)
        assert close(m.vertices[1], (5, 2, 0)), m.vertices
        assert all(close(n, (0, 1, 0)) for n in m.normals), m.normals
        assert m.uvs[4] == (1.0, 1.0)
        assert close(m.colors[1], (0, 1, 0, 1)), m.colors
        mat = m.materials[0]
        assert mat["name"] == "Red" and mat["shader"] == "UsdPreviewSurface"
        assert close(mat["base_color"], [0.8, 0.1, 0.1, 0.75])
        assert mat["metallic"] == 0.9 and mat["roughness"] == 0.35
        assert close(mat["emissive"], [0, 0.2, 0])
        assert m.face_materials == [0, 0]


# --------------------------------------------------------------- Alembic
def test_abc_indexed_normals_xform_time_known_values():
    # Hand spec (Blender Alembic layout): .xform matrix rotZ90+t(0,0,3),
    # .geom P quad (2 samples), indexed N/{vals,indices}, uv compound.
    spec = [{"name": "Cube", "metadata": {"schema": "AbcGeom_Xform_v3"},
             "properties": [
                 {"name": ".xform", "kind": "compound", "children": [
                     {"name": "matrix", "kind": "array", "pod": "float64",
                      "extent": 16,
                      "samples": [[(0, 1, 0, 0, -1, 0, 0, 0,
                                     0, 0, 1, 0, 0, 0, 3, 1)]]}]},
                 {"name": ".geom", "kind": "compound", "children": [
                     {"name": "P", "kind": "array", "pod": "float32",
                      "extent": 3, "time_sampling_index": 0,
                      "samples": [[(0, 0, 0), (2, 0, 0), (2, 1, 0),
                                   (0, 1, 0)],
                                  [(0, 0, 0), (4, 0, 0), (4, 1, 0),
                                   (0, 1, 0)]]},
                     {"name": "faceIndices", "kind": "array", "pod": "int32",
                      "samples": [[0, 1, 2, 3]]},
                     {"name": "faceCounts", "kind": "array", "pod": "int32",
                      "samples": [[4]]},
                     {"name": "N", "kind": "compound", "children": [
                         {"name": "vals", "kind": "array", "pod": "float32",
                          "extent": 3, "samples": [[(1, 0, 0), (0, 1, 0)]]},
                         {"name": "indices", "kind": "array",
                          "pod": "int32", "samples": [[0, 0, 1, 1]]}]},
                     {"name": "uv", "kind": "compound", "children": [
                         {"name": "vals", "kind": "array", "pod": "float32",
                          "extent": 2,
                          "samples": [[(0, 0), (1, 0), (1, 1), (0, 1)]]},
                         {"name": "indices", "kind": "array",
                          "pod": "int32", "samples": [[0, 1, 2, 3]]}]}]}]}]
    data = U.write_abc(None, spec, time_samplings=[
        {"samples": [0.0, 1.0], "time_per_cycle": 1.0}])
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hero.abc"
        p.write_bytes(data)
        m = F.load_model(p, time=0.0)
        assert m.face_count == 2
        assert close(m.vertices[1], (0, 2, 3)), m.vertices   # rotZ90 + z3
        assert close(m.normals[0], (0, 1, 0)), m.normals    # (1,0,0) rot
        assert close(m.normals[2], (-1, 0, 0)), m.normals   # (0,1,0) rot
        assert m.uvs[2] == (1.0, 1.0)
        late = F.load_model(p, time=1.0)
        assert close(late.vertices[1], (0, 4, 3)), late.vertices


# ------------------------------------------------------------------- FBX
BLENDER_FBX_ASCII = """; FBX 7.4.0 project file
FBXHeaderExtension:  {
\tFBXHeaderVersion: 1003
\tFBXVersion: 7400
\tCreator: "Blender (stable FBX IO) - 4.2.0 - 5.8.0"
}
GlobalSettings:  {
\tVersion: 1000
\tProperties70:  {
\t\tP: "UpAxis", "int", "Integer", "",1
\t\tP: "UnitScaleFactor", "double", "Number", "",100
\t}
}
Objects:  {
\tGeometry: 100, "Geometry::Cube", "Mesh" {
\t\tVertices: *12 {
\t\t\ta: 0,0,0,2,0,0,2,1,0,0,1,0
\t\t}
\t\tPolygonVertexIndex: *4 {
\t\t\ta: 0,1,2,-4
\t\t}
\t\tLayerElementNormal: 0 {
\t\t\tVersion: 101
\t\t\tMappingInformationType: "ByPolygonVertex"
\t\t\tReferenceInformationType: "Direct"
\t\t\tNormals: *12 {
\t\t\t\ta: 1,0,0,1,0,0,1,0,0,1,0,0
\t\t\t}
\t\t}
\t\tLayerElementUV: 0 {
\t\t\tVersion: 101
\t\t\tMappingInformationType: "ByPolygonVertex"
\t\t\tReferenceInformationType: "IndexToDirect"
\t\t\tUV: *8 {
\t\t\t\ta: 0,0,1,0,1,1,0,1
\t\t\t}
\t\t\tUVIndex: *4 {
\t\t\t\ta: 0,1,2,3
\t\t\t}
\t\t}
\t\tLayerElementColor: 0 {
\t\t\tVersion: 101
\t\t\tMappingInformationType: "ByPolygonVertex"
\t\t\tReferenceInformationType: "Direct"
\t\t\tColors: *16 {
\t\t\t\ta: 1,0,0,1,0,1,0,1,0,0,1,1,1,1,0,1
\t\t\t}
\t\t}
\t\tLayerElementMaterial: 0 {
\t\t\tVersion: 101
\t\t\tMappingInformationType: "ByPolygon"
\t\t\tReferenceInformationType: "IndexToDirect"
\t\t\tMaterials: *1 {
\t\t\t\ta: 0
\t\t\t}
\t\t}
\t}
\tModel: 200, "Model::Cube", "Mesh" {
\t\tVersion: 232
\t\tProperties70:  {
\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",1,2,3
\t\t\tP: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,90
\t\t}
\t}
\tMaterial: 300, "Material::Red", "" {
\t\tVersion: 102
\t\tShadingModel: "phong"
\t\tProperties70:  {
\t\t\tP: "DiffuseColor", "Color", "", "A",0.8,0.1,0.1
\t\t\tP: "EmissiveColor", "Color", "", "A",0,0.2,0
\t\t\tP: "Shininess", "double", "Number", "",18
\t\t\tP: "TransparencyFactor", "double", "Number", "",0.25
\t\t}
\t}
}
Connections:  {
\tC: "OO",100,200
\tC: "OO",300,200
\tC: "OO",200,0
}
"""


def test_fbx_blender_ascii_known_values():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hero.fbx"
        p.write_text(BLENDER_FBX_ASCII)
        m = F.load_model(p)
        assert m.face_count == 2 and m.vertex_count == 4
        # (2,0,0) rotZ90 -> (0,2,0) + (1,2,3); normal (1,0,0)->(0,1,0)
        assert close(m.vertices[1], (1, 4, 3)), m.vertices
        assert all(close(n, (0, 1, 0)) for n in m.normals), m.normals
        assert close(m.colors[2], (0, 0, 1, 1)), m.colors
        assert m.uvs[2] == (1.0, 1.0)
        mat = m.materials[0]
        assert mat["name"] == "Red"
        assert close(mat["base_color"], [0.8, 0.1, 0.1, 0.75])
        assert abs(mat["roughness"] - ROUGH_FBX_SHININESS18) < 1e-9
        assert close(mat["emissive"], [0, 0.2, 0])
        assert m.face_materials == [0, 0]
        assert m.metadata["global_settings"]["UnitScaleFactor"] == [100]


# ------------------------------------------------------------------- PLY
def test_ply_blender_binary_colors_known_values():
    header = (b"ply\nformat binary_little_endian 1.0\n"
              b"comment Created in Blender (style fixture)\n"
              b"element vertex 4\n"
              b"property float x\nproperty float y\nproperty float z\n"
              b"property float nx\nproperty float ny\nproperty float nz\n"
              b"property float s\nproperty float t\n"
              b"property uchar red\nproperty uchar green\n"
              b"property uchar blue\nproperty uchar alpha\n"
              b"element face 1\n"
              b"property list uchar uint vertex_indices\nend_header\n")
    verts = [((0, 0, 0), (0, 0), (255, 128, 0, 128)),
             ((2, 0, 0), (1, 0), (0, 255, 0, 255)),
             ((2, 1, 0), (1, 1), (0, 0, 255, 255)),
             ((0, 1, 0), (0, 1), (255, 255, 0, 255))]
    body = b"".join(struct.pack("<8f4B", *v, 0, 0, 1, *uv, *c)
                    for v, uv, c in verts)
    body += struct.pack("<B4I", 4, 0, 1, 2, 3)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hero.ply"
        p.write_bytes(header + body)
        m = F.load_model(p)
        assert m.face_count == 2 and m.vertex_count == 4
        assert close(m.vertices[2], (2, 1, 0))
        assert close(m.colors[0], (1, 128 / 255, 0, 128 / 255)), m.colors
        assert m.uvs[2] == (1.0, 1.0)
        assert close(m.normals[0], (0, 0, 1))


# ------------------------------------------------------------------- DAE
BLENDER_DAE = """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><contributor><authoring_tool>Blender 4.2.0</authoring_tool>
  </contributor><up_axis>Z_UP</up_axis></asset>
  <library_effects>
    <effect id="Red-effect"><profile_COMMON><technique sid="common">
      <phong>
        <emission><color>0 0.2 0 1</color></emission>
        <diffuse><color>0.8 0.1 0.1 1</color></diffuse>
        <shininess><float>18</float></shininess>
        <transparency><float>0.75</float></transparency>
      </phong>
    </technique></profile_COMMON></effect>
  </library_effects>
  <library_materials>
    <material id="Red-material" name="Red">
      <instance_effect url="#Red-effect"/>
    </material>
  </library_materials>
  <library_geometries>
    <geometry id="Cube-mesh" name="Cube"><mesh>
      <source id="Cube-mesh-positions">
        <float_array id="Cube-mesh-positions-array" count="12">
          0 0 0 2 0 0 2 1 0 0 1 0</float_array>
        <technique_common><accessor source="#Cube-mesh-positions-array"
          count="4" stride="3">
          <param name="X" type="float"/><param name="Y" type="float"/>
          <param name="Z" type="float"/></accessor></technique_common>
      </source>
      <source id="Cube-mesh-normals">
        <float_array id="Cube-mesh-normals-array" count="3">1 0 0</float_array>
        <technique_common><accessor source="#Cube-mesh-normals-array"
          count="1" stride="3">
          <param name="X" type="float"/><param name="Y" type="float"/>
          <param name="Z" type="float"/></accessor></technique_common>
      </source>
      <source id="Cube-mesh-map-0">
        <float_array id="Cube-mesh-map-0-array" count="8">
          0 0 1 0 1 1 0 1</float_array>
        <technique_common><accessor source="#Cube-mesh-map-0-array"
          count="4" stride="2">
          <param name="S" type="float"/><param name="T" type="float"/>
          </accessor></technique_common>
      </source>
      <vertices id="Cube-mesh-vertices">
        <input semantic="POSITION" source="#Cube-mesh-positions"/>
      </vertices>
      <polylist material="Red-material" count="1">
        <input semantic="VERTEX" source="#Cube-mesh-vertices" offset="0"/>
        <input semantic="NORMAL" source="#Cube-mesh-normals" offset="1"/>
        <input semantic="TEXCOORD" source="#Cube-mesh-map-0" offset="2" set="0"/>
        <vcount>4</vcount>
        <p>0 0 0 1 0 1 2 0 2 3 0 3</p>
      </polylist>
    </mesh></geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="Cube" name="Cube" type="NODE">
        <matrix sid="transform">0 -1 0 5 1 0 0 0 0 0 1 0 0 0 0 1</matrix>
        <instance_geometry url="#Cube-mesh" name="Cube">
          <bind_material><technique_common>
            <instance_material symbol="Red-material" target="#Red-material"/>
          </technique_common></bind_material>
        </instance_geometry>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""


def test_dae_blender_scene_material_known_values():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hero.dae"
        p.write_text(BLENDER_DAE)
        m = F.load_model(p)
        assert m.face_count == 2 and m.vertex_count == 4
        # node matrix rotZ90 + t(5,0,0): (2,0,0)->(5,2,0), normal ->(0,1,0)
        assert close(m.vertices[1], (5, 2, 0)), m.vertices
        assert all(close(n, (0, 1, 0)) for n in m.normals), m.normals
        assert m.uvs[2] == (1.0, 1.0)
        mat = m.materials[0]
        assert mat["name"] == "Red", mat
        assert close(mat["base_color"], [0.8, 0.1, 0.1, 0.75]), mat
        assert abs(mat["roughness"] - ROUGH_NS18) < 1e-9
        assert close(mat["emissive"], [0, 0.2, 0])
        assert m.face_materials == [0, 0]


# ------------------------------------------------------- STL + refusals
BLENDER_STL = """solid Cube
 facet normal 0 0 1
  outer loop
   vertex 0 0 0
   vertex 2 0 0
   vertex 2 1 0
  endloop
 endfacet
 facet normal 0 0 1
  outer loop
   vertex 0 0 0
   vertex 2 1 0
   vertex 0 1 0
  endloop
 endfacet
endsolid Cube
"""


def test_stl_blender_ascii_known_values():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hero.stl"
        p.write_text(BLENDER_STL)
        m = F.load_model(p)
        assert m.face_count == 2
        assert close(m.bounds()[1], (2, 1, 0))
        area = 0.0
        for a, b, c in m.faces:
            pa, pb, pc = m.vertices[a], m.vertices[b], m.vertices[c]
            u = [pb[i] - pa[i] for i in range(3)]
            v = [pc[i] - pa[i] for i in range(3)]
            area += 0.5 * math.sqrt(
                (u[1]*v[2]-u[2]*v[1])**2 + (u[2]*v[0]-u[0]*v[2])**2
                + (u[0]*v[1]-u[1]*v[0])**2)
        assert abs(area - 2.0) < 1e-9, area


def test_never_faked_blend_usdc_hdf5_corrupt_fbx():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        blend = d / "hero.blend"
        blend.write_bytes(b"BLENDER-v405" + b"\0" * 512)
        try:
            F.load_model(blend)
            raise AssertionError("corrupt blend loaded (faked)")
        except F.FormatUnavailable:
            pass  # neither Blender nor assimp installed
        except ValueError as e:
            # Real Blender (or assimp fallback) rejects the corrupt
            # file -- ValueError, never a raw RuntimeError.
            assert "assimp" in str(e) or "blender" in str(e).lower(), e
        # Wave34: .blend export is real via Blender when present --
        # verify by loading it back; absent -> FormatUnavailable.
        try:
            F.save_model(F.Model([(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                                 [(0, 1, 2)]), d / "out.blend")
            assert (d / "out.blend").stat().st_size > 0
            back = F.load_model(d / "out.blend")
            assert back.format == "blend" and back.face_count == 1, back
        except F.FormatUnavailable:
            pass
        # Corrupt USDC: ValueError naming pxr when pxr is present,
        # FormatUnavailable when absent -- never raw ErrorException.
        p = d / "x.usdc"
        p.write_bytes(b"PXR-USDC" + b"\0" * 64)
        try:
            F.load_model(p)
            raise AssertionError("x.usdc loaded (faked)")
        except ValueError as e:
            assert "pxr" in str(e) or "usd-core" in str(e), e
        except F.FormatUnavailable:
            pass
        p = d / "x.abc"
        p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)
        try:
            F.load_model(p)
            raise AssertionError("x.abc loaded (faked)")
        except F.FormatUnavailable:
            pass
        bad = d / "bad.fbx"
        bad.write_bytes(b"Kaydara FBX Binary  \x00\x1a\x00"
                        + struct.pack("<I", 7400) + b"\xff" * 32)
        try:
            F.load_model(bad)
            raise AssertionError("corrupt FBX returned a model")
        except (ValueError, Exception) as e:   # noqa: BLE001
            assert not isinstance(e, AssertionError)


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
