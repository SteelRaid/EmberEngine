"""Wave37 formats: GLB/OBJ/FBX round-trip with external-style files.

Sources are NOT Ember-written: a hand-built spec GLB (interleaved
POSITION+NORMAL, normalized COLOR_0, 2 materials/prims, embedded PNG,
2-joint skin, rotation/translation/STEP-scale animation), a
Blender-style OBJ+MTL+PNG, and assimp 5.3 conversions of both
(animated+textured+skinned FBX binary, textured OBJ/GLB).

Bugs fixed (measured before -> after):
- GLB embedded texture dropped on export (assimp Textures(embed.) 1->0,
  dangling extensionless uri) -> re-embedded as bufferView image.
- OBJ map_Kd filename only; export to a new dir lost the texture ->
  sibling bytes loaded into model.images, written back beside the OBJ.
- FBX writer wrote no Texture/Video at all -> Texture+Video with
  embedded Content (binary; ASCII keeps the relative filename).
  Cropping needs 4 values or assimp drops the texture.
- FBX reader returned assimp's embedded ref "*0" as a filename and
  lost the bytes -> Video Content extracted to model.images.
- FBX reader ignored Opacity (alpha read 0.0) and Reflectivity
  (metallic read 1.0); Shininess >100 (assimp x1000 scale) mapped to
  roughness 0.069 instead of 0.35.
- FBX reader: assimp KeyTime is 1000x its own stack span (keys at
  0/500/1000s for a 1s take) -> rescaled only on ~1000x overshoot.
- CUBICSPLINE sampling treated the in-tangent as the value.

Run: python3 contrib/ashen_easy/tests/test_wave37_formats.py
"""
import importlib.util
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("ashen_formats_w37",
                                               HERE / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)

ASSIMP = shutil.which("assimp")


def _png():
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + \
            struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\x00" + bytes((200, 30, 60)) * 4 for _ in range(4))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


PNG = _png()
VERTS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def _hand_glb(path):
    """External-style GLB built from the glTF spec, not via Ember."""
    norms = [(0, 0, 1)] * 4 + [(0, 0, -1)] * 4
    uvs = [(0, 0), (1, 0), (1, 1), (0, 1)] * 2
    cols = [(255, 0, 0, 255), (0, 255, 0, 128),
            (0, 0, 255, 255), (255, 255, 0, 255)] * 2
    joints = [(0, 1, 0, 0)] * 4 + [(1, 0, 0, 0)] * 4
    weights = [(0.75, 0.25, 0, 0)] * 4 + [(1, 0, 0, 0)] * 4
    blob, views, accs = bytearray(), [], []

    def add(data, comp, count, typ, norm=False, minmax=None):
        blob.extend(b"\0" * ((-len(blob)) % 4))
        off = len(blob); blob.extend(data)
        views.append({"buffer": 0, "byteOffset": off,
                      "byteLength": len(data)})
        a = {"bufferView": len(views) - 1, "componentType": comp,
             "count": count, "type": typ}
        if norm:
            a["normalized"] = True
        if minmax:
            a["min"], a["max"] = minmax
        accs.append(a)
        return len(accs) - 1

    inter = b"".join(struct.pack("<6f", *v, *n)
                     for v, n in zip(VERTS, norms))
    views.append({"buffer": 0, "byteOffset": 0,
                  "byteLength": len(inter), "byteStride": 24})
    blob.extend(inter)
    accs.append({"bufferView": 0, "byteOffset": 0, "componentType": 5126,
                 "count": 8, "type": "VEC3", "min": [0, 0, 0],
                 "max": [1, 1, 1]})
    accs.append({"bufferView": 0, "byteOffset": 12, "componentType": 5126,
                 "count": 8, "type": "VEC3"})
    attrs = {"POSITION": 0, "NORMAL": 1,
             "TEXCOORD_0": add(b"".join(struct.pack("<2f", *u)
                                        for u in uvs), 5126, 8, "VEC2"),
             "COLOR_0": add(b"".join(struct.pack("<4B", *c) for c in cols),
                            5121, 8, "VEC4", norm=True),
             "JOINTS_0": add(b"".join(struct.pack("<4B", *j)
                                      for j in joints), 5121, 8, "VEC4"),
             "WEIGHTS_0": add(b"".join(struct.pack("<4f", *w)
                                       for w in weights), 5126, 8, "VEC4")}
    idx1 = add(struct.pack("<6I", 0, 1, 2, 0, 2, 3), 5125, 6, "SCALAR")
    idx2 = add(struct.pack("<6H", 4, 6, 5, 4, 7, 6), 5123, 6, "SCALAR")
    ibm = add(struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
                          0, 0, 0, 1)
              + struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
                            0, -1, 0, 1), 5126, 2, "MAT4")
    img_acc = add(PNG, 5121, len(PNG), "SCALAR")
    img_view = accs[img_acc]["bufferView"]; accs.pop()
    t1 = add(struct.pack("<3f", 0, 0.5, 1), 5126, 3, "SCALAR",
             minmax=([0], [1]))
    s = math.sin(math.pi / 4)
    rot = add(struct.pack("<12f", 0, 0, 0, 1, 0, 0, s, s, 0, 0, 1, 0),
              5126, 3, "VEC4")
    tra = add(struct.pack("<9f", 0, 0, 0, 0.2, 0, 0, 0.4, 0, 0),
              5126, 3, "VEC3")
    sca = add(struct.pack("<9f", 1, 1, 1, 1.5, 1.5, 1.5, 1, 1, 1),
              5126, 3, "VEC3")
    doc = {"asset": {"version": "2.0", "generator": "hand-external"},
           "scene": 0, "scenes": [{"nodes": [0, 1]}],
           "nodes": [{"name": "Hero", "mesh": 0, "skin": 0},
                     {"name": "root", "children": [2]},
                     {"name": "tip", "translation": [0, 1, 0]}],
           "meshes": [{"primitives": [
               {"attributes": attrs, "indices": idx1, "material": 0},
               {"attributes": attrs, "indices": idx2, "material": 1}]}],
           "materials": [
               {"name": "Painted",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.2, 0.2, 1],
                    "metallicFactor": 0.1, "roughnessFactor": 0.35,
                    "baseColorTexture": {"index": 0}},
                "emissiveFactor": [0.1, 0, 0], "doubleSided": True},
               {"name": "Plain",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.2, 0.4, 0.9, 0.5],
                    "metallicFactor": 0.8, "roughnessFactor": 0.2},
                "alphaMode": "BLEND"}],
           "textures": [{"source": 0, "sampler": 0}],
           "images": [{"name": "checker", "mimeType": "image/png",
                       "bufferView": img_view}],
           "samplers": [{"wrapS": 10497, "wrapT": 10497}],
           "skins": [{"joints": [1, 2], "skeleton": 1,
                      "inverseBindMatrices": ibm}],
           "animations": [{"name": "wave", "channels": [
               {"sampler": 0, "target": {"node": 2, "path": "rotation"}},
               {"sampler": 1, "target": {"node": 1, "path": "translation"}},
               {"sampler": 2, "target": {"node": 1, "path": "scale"}}],
               "samplers": [
                   {"input": t1, "output": rot, "interpolation": "LINEAR"},
                   {"input": t1, "output": tra, "interpolation": "LINEAR"},
                   {"input": t1, "output": sca, "interpolation": "STEP"}]}],
           "accessors": accs, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc).encode(); js += b" " * ((-len(js)) % 4)
    b = bytes(blob); b += b"\0" * ((-len(b)) % 4)
    Path(path).write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(b))
        + struct.pack("<I4s", len(js), b"JSON") + js
        + struct.pack("<I4s", len(b), b"BIN\0") + b)


def _hand_obj(d):
    d = Path(d)
    (d / "checker.png").write_bytes(PNG)
    (d / "ext.mtl").write_text(
        "newmtl Painted\nNs 250.0\nKd 0.9 0.2 0.2\nKe 0.1 0 0\nd 1.0\n"
        "illum 2\nmap_Kd -s 1 1 1 checker.png\n"
        "newmtl Plain\nNs 900.0\nKd 0.2 0.4 0.9\nd 0.5\nillum 2\n")
    lines = ["# Blender-style", "mtllib ext.mtl", "o Hero"]
    lines += [f"v {x} {y} {z} 1 0 0" for x, y, z in VERTS]
    lines += [f"vt {u} {v}" for u, v in
              [(0, 0), (1, 0), (1, 1), (0, 1)] * 2]
    lines += ["vn 0 0 1"] * 4 + ["vn 0 0 -1"] * 4
    lines += ["s off", "usemtl Painted", "f 1/1/1 2/2/2 3/3/3 4/4/4",
              "usemtl Plain", "f 5/5/5 7/7/7 6/6/6",
              "f 5/5/5 8/8/8 7/7/7"]
    (d / "ext.obj").write_text("\n".join(lines) + "\n")
    return d / "ext.obj"


def _assimp_info(path):
    out = subprocess.run([ASSIMP, "info", str(path)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    info = {}
    for ln in out.stdout.splitlines():
        for k in ("Vertices", "Faces", "Materials", "Bones",
                  "Animations", "Textures (embed.)"):
            if ln.strip().startswith(k + ":"):
                info[k] = int(ln.rsplit(":", 1)[1])
    return info


def test_glb_embedded_texture_skin_anim_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); _hand_glb(td / "ext.glb")
        m = F.load_model(td / "ext.glb")
        assert (m.vertex_count, m.face_count) == (8, 4)
        assert m.images[0]["data"] == PNG
        assert m.skins[0]["joints"] == ["root", "tip"]
        assert len(m.animations[0]["channels"]) == 3
        for ext in ("glb", "obj", "fbx"):
            out = td / f"rt.{ext}"
            F.save_model(m, out)
            m2 = F.load_model(out)
            assert (m2.vertex_count, m2.face_count) == (8, 4), ext
            assert m2.images and m2.images[0]["data"] == PNG, ext
            assert m2.materials[0]["base_color_texture"] in (
                "checker", "checker.png"), ext
            if ext != "obj":  # OBJ has no skin/animation (format limit)
                assert m2.skins and m2.animations, ext
                times = m2.animations[0]["channels"][0]["times"]
                assert times == [0.0, 0.5, 1.0], (ext, times)
        assert (td / "checker.png").read_bytes() == PNG  # OBJ sibling
        if ASSIMP:
            info = _assimp_info(td / "rt.glb")
            assert info["Textures (embed.)"] == 1 and info["Bones"] == 4
            assert info["Animations"] == 1
            info = _assimp_info(td / "rt.fbx")
            assert info["Textures (embed.)"] == 1, info
            assert info["Bones"] == 4 and info["Animations"] == 1


def test_obj_texture_travels_to_new_dir_and_glb_fbx():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = _hand_obj(td)
        m = F.load_model(src)
        assert m.images and m.images[0]["data"] == PNG
        assert m.materials[1]["base_color"][3] == 0.5
        out_dir = td / "elsewhere"; out_dir.mkdir()
        F.save_model(m, out_dir / "copy.obj")
        assert (out_dir / "checker.png").read_bytes() == PNG
        assert "map_Kd checker.png" in (out_dir / "copy.mtl").read_text()
        for ext in ("glb", "fbx"):
            out = out_dir / f"copy.{ext}"
            F.save_model(m, out)
            m2 = F.load_model(out)
            assert m2.images and m2.images[0]["data"] == PNG, ext
            if ASSIMP:
                assert _assimp_info(out)["Textures (embed.)"] == 1, ext


def test_assimp_fbx_import_texture_alpha_roughness_times():
    if not ASSIMP:
        return
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); _hand_glb(td / "ext.glb")
        subprocess.run([ASSIMP, "export", str(td / "ext.glb"),
                        str(td / "assimp.fbx")], check=True,
                       capture_output=True)
        m = F.load_model(td / "assimp.fbx")
        # embedded "*0" ref resolved to real bytes, not a filename
        assert m.materials[0]["base_color_texture"] == "checker.png"
        assert m.images[0]["data"] == PNG
        # Opacity, not assimp's unconditional TransparencyFactor=1
        assert abs(m.materials[1]["base_color"][3] - 0.5) < 1e-6
        # Shininess 422.5 (assimp x1000) -> roughness 0.35
        assert abs(m.materials[0]["roughness"] - 0.35) < 1e-4
        assert abs(m.materials[1]["roughness"] - 0.2) < 1e-4
        # Reflectivity=0 -> metallic 0, not the FBX default 1
        assert m.materials[0]["metallic"] == 0.0
        # assimp KeyTime 1000x stack span -> rescaled to seconds
        for ch in m.animations[0]["channels"]:
            assert max(ch["times"]) <= 1.0, ch
        pose = F.evaluate_pose(m, 0.5)
        assert max(abs(p[0]) for p in pose) > 1.2  # actually animated


def test_ember_fbx_in_assimp_alpha_roughness_texture():
    if not ASSIMP:
        return
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); _hand_glb(td / "ext.glb")
        m = F.load_model(td / "ext.glb")
        F.save_model(m, td / "ember.fbx")
        subprocess.run([ASSIMP, "export", str(td / "ember.fbx"),
                        str(td / "back.glb")], check=True,
                       capture_output=True)
        m2 = F.load_model(td / "back.glb")
        by_name = {x["name"]: x for x in m2.materials}
        assert abs(by_name["Painted"]["roughness"] - 0.35) < 1e-4
        assert abs(by_name["Plain"]["roughness"] - 0.2) < 1e-4
        assert abs(by_name["Plain"]["base_color"][3] - 0.5) < 1e-6
        assert m2.images and m2.images[0]["data"] == PNG


def test_cubicspline_sampling_and_fbx_export():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); _hand_glb(td / "ext.glb")
        m = F.load_model(td / "ext.glb")
        m.animations = [{"name": "cubic", "channels": [{
            "target_joint": 1, "target_name": "tip", "path": "rotation",
            "times": [0.0, 1.0], "interpolation": "CUBICSPLINE",
            "values": [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0),
                       (0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0)]}]}]
        F.save_model(m, td / "cubic.glb")
        m2 = F.load_model(td / "cubic.glb")
        ch = m2.animations[0]["channels"][0]
        mid = F._sample_channel(ch["times"], ch["values"], 0.5,
                                "CUBICSPLINE", quat=True)
        # zero tangents: Hermite midpoint of identity -> 180deg z is 90deg
        assert abs(mid[2] - math.sin(math.pi / 4)) < 1e-6, mid
        assert abs(mid[3] - math.cos(math.pi / 4)) < 1e-6, mid
        F.save_model(m2, td / "cubic.fbx")  # key values only, no crash
        m3 = F.load_model(td / "cubic.fbx")
        rot = m3.animations[0]["channels"][0]
        assert rot["times"] == [0.0, 1.0] and len(rot["values"]) == 2


def test_registry_unchanged():
    st = F.self_test()
    assert st["ok"] and st["native_import"] == 39
    assert st["native_export"] == 38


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
