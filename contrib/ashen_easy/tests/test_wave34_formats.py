"""Wave34 formats: FBX skin/animation in real assimp + blend/usdc probes.

Before: assimp reported Bones=0 Animations=0 for Ember skinned/
animated FBX (flattened joints, bare clusters without Transform/
TransformLink, no Pose BindPose, no NodeAttribute Skeleton, no stack
LocalStart/LocalStop or curve KeyAttr*, animation channel targeted
at the mesh model instead of the joint).
After (fbx_io.py): full structure mirroring assimp's own FBX
exporter; assimp Bones>0 Animations>0 binary+ASCII, and assimp->GLB
keeps joints + rotation/translation channels. Native reader now
returns joint hierarchy/TRS, inverse bind matrices, target_joint
and quaternion rotation values.

.blend/.usdc: native container probes (blend_usdc_probe.py) --
classic .blend BHead/SDNA/ID inventory, modern Blender 5.x zstd
header recognition with exact blocker, USDC bootstrap/TOC. Geometry
for both remains external (Blender bpy / pxr); registry stays
39 native import / 38 native export.

Run: python3 contrib/ashen_easy/tests/test_wave34_formats.py
"""
import gzip
import importlib.util
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("ashen_formats_w34",
                                               HERE / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)
import fbx_io as X  # noqa: E402
from blend_usdc_probe import blend_probe, usdc_probe  # noqa: E402


def rich2():
    v = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    m = F.Model(list(v), list(f), name="hero")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    m.materials = [{"name": "red", "base_color": [1, 0, 0, 1]},
                   {"name": "blue", "base_color": [0, 0, 1, 1]}]
    m.face_materials = [0] * 6 + [1] * 6
    m.colors = [(i / 7, 0.5, 1 - i / 7, 1.0) for i in range(8)]
    m.joint_indices = [(0, 1, 0, 0)] * 8
    m.joint_weights = [(0.75, 0.25, 0.0, 0.0)] * 8
    m.skins = [{"joints": ["root", "tip"],
                "joint_nodes": [
                    {"name": "root", "parent": None,
                     "translation": [0, 0, 0], "rotation": [0, 0, 0, 1],
                     "scale": [1, 1, 1]},
                    {"name": "tip", "parent": 0,
                     "translation": [0, 1, 0], "rotation": [0, 0, 0, 1],
                     "scale": [1, 1, 1]}],
                "skeleton": 0,
                "inverse_bind_matrices": [
                    tuple(float(x) for x in
                          [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
                           0, 0, 0, 1]),
                    tuple(float(x) for x in
                          [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
                           0, -1, 0, 1])]}]
    s = math.sin(math.radians(45))
    c = math.cos(math.radians(45))
    m.animations = [{"name": "wave", "channels": [
        {"target_joint": 1, "target_name": "tip", "path": "rotation",
         "times": [0.0, 0.5, 1.0],
         "values": [(0, 0, 0, 1), (0, 0, s, c), (0, 0, 0, 1)],
         "interpolation": "LINEAR"},
        {"target_joint": 0, "target_name": "root",
         "path": "translation", "times": [0.0, 1.0],
         "values": [(0, 0, 0), (0, 2, 0)], "interpolation": "LINEAR"}]}]
    return m


def _assimp_info(path):
    r = subprocess.run(["assimp", "info", str(path)],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert "Unable to load" not in out and "ERROR" not in out, out[-400:]
    return {k: int(v) for k, v in re.findall(
        r"(Meshes|Materials|Vertices|Faces|Bones|Animations|"
        r"Animation Channels):\s+(\d+)", out)}


def test_registry_39_38_blend_usdc_external():
    native = [f for f in F.supported_formats() if f.status != "external"]
    assert sum(f.can_import for f in native) == 39
    assert sum(f.can_export for f in native) == 38
    for ext in ("blend", "usdc"):
        assert F.format_info(ext).status == "external", ext


def test_fbx_skin_anim_structure():
    roots = X._scene_tree({
        "name": "hero", "vertices": rich2().vertices,
        "faces": rich2().faces, "joint_indices": rich2().joint_indices,
        "joint_weights": rich2().joint_weights, "skins": rich2().skins,
        "animations": rich2().animations})
    top = {r.name: r for r in roots}
    objs = top["Objects"].children
    by_name = {}
    for o in objs:
        by_name.setdefault(o.name, []).append(o)
    # NodeAttribute Skeleton per joint
    attrs = by_name["NodeAttribute"]
    assert len(attrs) == 2
    assert all(a.child("TypeFlags").props == ["Skeleton"] for a in attrs)
    # clusters carry Transform (IBM) + TransformLink (bind world)
    clusters = [o for o in by_name["Deformer"]
                if o.props[2] == "Cluster"]
    assert len(clusters) == 2
    tip_link = clusters[1].child("TransformLink").props[0]
    assert tip_link[13] == 1.0  # tip bind translation y=1, FBX layout
    assert clusters[1].child("Transform").props[0][13] == -1.0
    # Pose BindPose with mesh + 2 joints
    pose = by_name["Pose"][0]
    assert pose.props[2] == "BindPose"
    assert pose.child("NbPoseNodes").props == [3]
    # joint hierarchy: tip -> root, root -> 0
    models = {X._obj_name(o.props[1]): o for o in by_name["Model"]}
    conns = [(c.props[0], c.props[1], c.props[2])
             for c in top["Connections"].find_all("C")]
    assert ("OO", models["tip"].props[0], models["root"].props[0]) in conns
    assert ("OO", models["root"].props[0], 0) in conns
    # animation stack times + channel targeted at joint, KeyAttr*
    stack = by_name["AnimationStack"][0]
    p70 = {p.props[0]: p.props[4:] for p in
           stack.child("Properties70").find_all("P")}
    assert p70["LocalStart"] == [0]
    assert p70["LocalStop"] == [X.FBX_TIME_PER_SECOND]
    curves = by_name["AnimationCurve"]
    assert curves and all(c.child("KeyAttrFlags") is not None
                          and c.child("KeyAttrRefCount") is not None
                          for c in curves)
    assert "Takes" in top
    # Definitions ObjectType counts present
    assert top["Definitions"].find_all("ObjectType")


def test_fbx_skin_anim_native_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        for fn, kw in [("r.fbx", {}), ("r_ascii.fbx", {"ascii": True})]:
            p = Path(d) / fn
            F.save_model(rich2(), p, **kw)
            b = F.load_model(p)
            assert b.skins[0]["joints"] == ["root", "tip"], fn
            tip = b.skins[0]["joint_nodes"][1]
            assert tip["parent"] == 0 and tip["translation"] == [0, 1, 0]
            assert b.skins[0]["inverse_bind_matrices"][1][12:15] == \
                (0.0, -1.0, 0.0)
            anim = b.animations[0]
            assert anim["name"] == "wave"
            rot = [c for c in anim["channels"]
                   if c["path"] == "rotation"][0]
            assert rot["target_joint"] == 1
            assert abs(rot["values"][1][2] - math.sin(math.radians(45))) \
                < 1e-6
            assert abs(rot["values"][1][3] - math.cos(math.radians(45))) \
                < 1e-6
            tr = [c for c in anim["channels"]
                  if c["path"] == "translation"][0]
            assert tr["target_joint"] == 0
            assert tr["values"][1] == (0.0, 2.0, 0.0)


def test_assimp_bones_animations_binary_and_ascii():
    if not shutil.which("assimp"):
        print("SKIP assimp CLI absent")
        return
    with tempfile.TemporaryDirectory() as d:
        for fn, kw in [("r.fbx", {}), ("r_ascii.fbx", {"ascii": True})]:
            p = Path(d) / fn
            F.save_model(rich2(), p, **kw)
            info = _assimp_info(p)
            assert info["Bones"] > 0, (fn, info)       # was 0 wave33
            assert info["Animations"] == 1, (fn, info)  # was 0 wave33
            assert info["Animation Channels"] == 2, (fn, info)
            assert info["Faces"] == 12 and info["Materials"] == 2
            # assimp -> GLB -> Ember keeps skin + channels
            glb = Path(d) / (fn + ".glb")
            r = subprocess.run(["assimp", "export", str(p), str(glb),
                                "-fglb2"], capture_output=True, text=True)
            assert glb.exists(), r.stdout + r.stderr
            b = F.load_model(glb)
            assert b.skins and b.skins[0]["joints"] == ["root", "tip"]
            chans = {(c["target_name"], c["path"])
                     for a in b.animations for c in a["channels"]}
            assert ("tip", "rotation") in chans
            assert ("root", "translation") in chans
            rot = [c for a in b.animations for c in a["channels"]
                   if c["target_name"] == "tip"
                   and c["path"] == "rotation"][0]
            assert rot["times"] == [0.0, 0.5, 1.0]
            assert abs(rot["values"][1][2]
                       - math.sin(math.radians(45))) < 1e-3


def _classic_blend():
    """Minimal classic .blend: header + OB/ME blocks + DNA1 + ENDB."""
    def block(code, payload, sdna=0, count=1):
        return (code.encode().ljust(4, b"\0")
                + struct.pack("<I", len(payload))
                + struct.pack("<Q", 0x1000)
                + struct.pack("<II", sdna, count) + payload)

    def id_block(kind, name):
        payload = b"\0" * 32 + (kind + name).encode().ljust(66, b"\0")
        return block(kind, payload.ljust(128, b"\0"))

    # SDNA: names/types/tlens/structs (Mesh + Object, no fields needed
    # for the inventory counts)
    def cstrs(tag, items):
        body = b"".join(i.encode() + b"\0" for i in items)
        body += b"\0" * ((4 - len(body) % 4) % 4)
        return tag + struct.pack("<I", len(items)) + body
    dna = b"SDNA" + cstrs(b"NAME", ["id", "name"]) \
        + cstrs(b"TYPE", ["Mesh", "Object"]) \
        + b"TLEN" + struct.pack("<HH", 64, 64) \
        + b"STRC" + struct.pack("<I", 2) \
        + struct.pack("<HH", 0, 0) + struct.pack("<HH", 1, 0)
    return (b"BLENDER-v279" + id_block("OB", "Cube")
            + id_block("ME", "Cube") + block("DNA1", dna)
            + block("ENDB", b""))


def test_blend_probe_classic_and_gzip():
    data = _classic_blend()
    for blob, comp in [(data, "none"), (gzip.compress(data), "gzip")]:
        p = blend_probe(blob)
        assert p["compression"] == comp, p
        assert p["blender_version"] == "2.79", p
        assert p["pointer_bits"] == 64 and p["modern_header"] is False
        assert p["block_counts"]["OB"] == 1
        assert p["block_counts"]["ME"] == 1
        assert p["sdna"]["structs"] == 2 and p["has_mesh_dna"]
        assert p["id_names"] == {"OB": ["Cube"], "ME": ["Cube"]}, p
        assert p["native_geometry"] is False and p["blocker"]


def test_blend_probe_modern_zstd_sample():
    sample = HERE / "proof" / "wave30_a17_1_source.blend"
    if not sample.exists():
        print("SKIP sample absent")
        return
    p = blend_probe(sample)
    assert p["compression"] == "zstd", p
    if "modern_header" in p:  # libzstd present
        assert p["modern_header"] is True
        assert p["header"].startswith("BLENDER17-01v050")
        assert p["blender_version"] == "5.0"
        assert p["decompressed_bytes"] > p["bytes"]
    assert "assimp" in p["blocker"] and p["native_geometry"] is False


def test_usdc_probe_toc():
    toc = struct.pack("<Q", 2)
    for name, start, size in [("TOKENS", 128, 64), ("SPECS", 192, 32)]:
        toc += name.encode().ljust(16, b"\0") \
            + struct.pack("<qq", start, size)
    blob = b"PXR-USDC" + bytes([0, 8, 0, 0, 0, 0, 0, 0]) \
        + struct.pack("<q", 24) + toc
    p = usdc_probe(blob)
    assert p["version"] == "0.8.0" and p["toc_offset"] == 24
    assert [s["name"] for s in p["sections"]] == ["TOKENS", "SPECS"]
    assert p["sections"][1] == {"name": "SPECS", "start": 192,
                                "size": 32}
    assert p["native_geometry"] is False and "pxr" in p["blocker"]
    assert "not a USDC" in usdc_probe(b"nope")["blocker"]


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
