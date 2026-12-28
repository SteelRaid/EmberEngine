"""Wave33 formats proof: FBX roundtrip interoperability vs real assimp.

Gap chosen: FBX basic-subset interoperability (not .blend / USDC).
Before: assimp 5.3 rejected Ember binary FBX (int32 IDs, expected
'L') and silently dropped the mesh from Ember ASCII FBX
(LayerElement* without index props); vertex colours unwritten.
After fbx_io fixes (int64 IDs/KeyTime, LayerElement index props,
LayerElementColor, GlobalSettings axes): bidirectional interop
verified below. Autodesk SDK / Blender are NOT installed and are
NOT claimed. Skin/animation: native roundtrip works, assimp sees
0 bones / 0 animations -- stated as a limit, not hidden.

Run: python3 proof_wave33_formats.py
Writes proof/wave33_formats.json + .md + .png (1280x720).
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from PIL import Image, ImageDraw  # noqa: E402
import formats as F  # noqa: E402

VERTS = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0), (0.5, 0.5, 3)]
FACES = [(0, 1, 2), (0, 2, 3), (0, 4, 1), (1, 4, 2)]
COLORS = [(1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1),
          (1, 1, 0, 1), (0, 1, 1, 0.5)]


def hero():
    return F.Model(vertices=list(VERTS), faces=list(FACES),
                   normals=[(0, 0, 1)] * 4 + [(0, 1, 0)],
                   uvs=[(0, 0), (1, 0), (1, 0.5), (0, 0.5), (0.25, 0.75)],
                   name="w33hero",
                   materials=[{"name": "Red", "base_color": [1, 0, 0, 1]},
                              {"name": "Blue", "base_color": [0, 0, 1, 1]}],
                   face_materials=[0, 0, 1, 1], colors=list(COLORS))


def rich():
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
                "joint_nodes": [{"name": "root", "parent": None},
                                {"name": "tip", "parent": 0}],
                "skeleton": 0, "inverse_bind_matrices": []}]
    m.animations = [{"name": "move", "channels": [{
        "target_joint": 0, "target_name": "root", "path": "translation",
        "times": [0.0, 1.0], "values": [(0, 0, 0), (2, 0, 0)],
        "interpolation": "LINEAR"}]}]
    return m


def assimp_info(path):
    r = subprocess.run(["assimp", "info", str(path)],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    info = {k: int(v) for k, v in re.findall(
        r"(Meshes|Materials|Vertices|Faces|Bones|Animations):\s+(\d+)",
        out)}
    info["load_ok"] = "Unable to load" not in out and "ERROR" not in out
    return info


def summary(m):
    return {"verts": m.vertex_count, "faces": m.face_count,
            "bounds": [list(m.bounds()[0]), list(m.bounds()[1])],
            "materials": [x["name"] for x in m.materials],
            "face_materials": list(m.face_materials),
            "normals": len(m.normals), "uvs": len(m.uvs),
            "colors": len(m.colors)}


def main():
    assert shutil.which("assimp"), "assimp CLI required for this proof"
    ver = subprocess.run(["assimp", "version"], capture_output=True,
                         text=True).stdout
    ver = re.search(r"Version ([\d.]+)", ver).group(1)
    native = [f for f in F.supported_formats() if f.status != "external"]
    result = {"wave": 33, "area": "formats FBX interoperability",
              "external_tool": f"assimp CLI {ver} (Open Asset Import "
                               "Library, BSD-3); Autodesk SDK and Blender "
                               "NOT installed, not claimed",
              "registry": {"native_import": sum(f.can_import for f in native),
                           "native_export": sum(f.can_export for f in native)},
              "before": {
                  "ember_binary_fbx_in_assimp":
                      "REJECTED: FBX-DOM failed to parse ID, expected "
                      "L(ong) (IDs written int32 'I')",
                  "ember_ascii_fbx_in_assimp":
                      "loaded but Meshes=0 Materials=0 Vertices=0 "
                      "(LayerElement* nodes had no index property)",
                  "vertex_colours": "not written to FBX at all"},
              "fixes": ["fbx_io: object/connection IDs + KeyTime as "
                        "int64 'L'/'l' (_Long)",
                        "fbx_io: LayerElementNormal/UV/Color/Material "
                        "index property 0",
                        "fbx_io: LayerElementColor writer + formats "
                        "_save_fbx passes Model.colors",
                        "fbx_io: GlobalSettings Properties70 axes/unit"],
              "legs": {}, "limits": []}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # native GLB/OBJ/FBX must work
        for fn, kw in [("h.glb", {}), ("h.obj", {}), ("h.fbx", {}),
                       ("h_ascii.fbx", {"ascii": True})]:
            F.save_model(hero(), d / fn, **kw)
            result["legs"][f"native_{fn}"] = summary(F.load_model(d / fn))
        # Ember FBX -> assimp -> GLB -> Ember
        for fn in ("h.fbx", "h_ascii.fbx"):
            result["legs"][f"assimp_info_{fn}"] = assimp_info(d / fn)
            glb = d / (fn + ".glb")
            subprocess.run(["assimp", "export", str(d / fn), str(glb),
                            "-fglb2"], capture_output=True, text=True)
            result["legs"][f"ember_fbx_assimp_glb_ember_{fn}"] = \
                summary(F.load_model(glb))
        # assimp FBX (binary 7500 + ASCII) -> Ember native
        for fn, fmt in [("a_bin.fbx", "-ffbx"), ("a_ascii.fbx", "-ffbxa")]:
            subprocess.run(["assimp", "export", str(d / "h.glb"),
                            str(d / fn), fmt],
                           capture_output=True, text=True)
            m = F.load_model(d / fn)
            s = summary(m)
            s["fbx_version"] = m.metadata.get("fbx_version")
            s["fbx_flavour"] = m.metadata.get("fbx_flavour")
            result["legs"][f"assimp_fbx_ember_native_{fn}"] = s
        # skin/animation honest limit
        F.save_model(rich(), d / "rich.fbx")
        back = F.load_model(d / "rich.fbx")
        result["legs"]["skin_anim_native_roundtrip"] = {
            "joints": back.skins[0]["joints"] if back.skins else [],
            "joint_weights0": list(back.joint_weights[0]),
            "anim_times": back.animations[0]["channels"][0]["times"],
            "anim_values": [list(v) for v in
                            back.animations[0]["channels"][0]["values"]]}
        result["legs"]["skin_anim_assimp_info"] = assimp_info(d / "rich.fbx")

    legs = result["legs"]
    checks = {
        "glb_obj_fbx_native_5v_4f": all(
            legs[f"native_{fn}"]["verts"] == 5
            and legs[f"native_{fn}"]["faces"] == 4
            for fn in ("h.glb", "h.obj", "h.fbx", "h_ascii.fbx")),
        "assimp_reads_ember_binary_fbx":
            legs["assimp_info_h.fbx"] == {"Meshes": 2, "Animations": 0,
                                          "Materials": 2, "Vertices": 9,
                                          "Faces": 4, "Bones": 0,
                                          "load_ok": True},
        "assimp_reads_ember_ascii_fbx":
            legs["assimp_info_h_ascii.fbx"]["Faces"] == 4
            and legs["assimp_info_h_ascii.fbx"]["load_ok"],
        "ember_fbx_assimp_glb_ember_exact": all(
            legs[f"ember_fbx_assimp_glb_ember_{fn}"]["face_materials"]
            == [0, 0, 1, 1]
            and legs[f"ember_fbx_assimp_glb_ember_{fn}"]["materials"]
            == ["Red", "Blue"]
            and legs[f"ember_fbx_assimp_glb_ember_{fn}"]["colors"] == 8
            for fn in ("h.fbx", "h_ascii.fbx")),
        "ember_reads_assimp_binary_and_ascii_fbx": all(
            legs[f"assimp_fbx_ember_native_{fn}"]["faces"] == 4
            and legs[f"assimp_fbx_ember_native_{fn}"]["face_materials"]
            == [0, 0, 1, 1]
            for fn in ("a_bin.fbx", "a_ascii.fbx")),
        "skin_anim_native_roundtrip":
            legs["skin_anim_native_roundtrip"]["joints"] == ["root", "tip"]
            and legs["skin_anim_native_roundtrip"]["anim_times"] == [0.0, 1.0],
    }
    result["checks"] = checks
    result["all_checks_pass"] = all(checks.values())
    result["limits"] = [
        "assimp interop only: Autodesk FBX SDK and Blender not "
        "installed here, so their import is still unverified.",
        "Skin/animation FBX: native roundtrip exact, but assimp "
        f"reports Bones={legs['skin_anim_assimp_info'].get('Bones')} "
        f"Animations={legs['skin_anim_assimp_info'].get('Animations')} "
        "for our file (geometry/materials import fine) -- cluster/"
        "bind-pose/take structure still below assimp's bar.",
        ".blend native and USDC native remain gaps (external "
        "assimp/pxr routes only); not touched this wave.",
        "OBJ vertex colours are RGB-only (alpha lost) -- format limit.",
    ]
    proof = HERE / "proof"
    proof.mkdir(exist_ok=True)
    (proof / "wave33_formats.json").write_text(json.dumps(result, indent=1))
    md = ["# Wave33 formats — FBX interoperability vs assimp " + ver, "",
          f"Registry: {result['registry']['native_import']} native import / "
          f"{result['registry']['native_export']} native export.", "",
          "## Before (measured)", ""]
    md += [f"- {k}: {v}" for k, v in result["before"].items()]
    md += ["", "## Fixes", ""] + [f"- {x}" for x in result["fixes"]]
    md += ["", "## Checks", ""]
    md += [f"- {'PASS' if v else 'FAIL'} {k}" for k, v in checks.items()]
    md += ["", "## Limits", ""] + [f"- {x}" for x in result["limits"]]
    (proof / "wave33_formats.md").write_text("\n".join(md) + "\n")

    # contact sheet: hero projections coloured by face material + checks
    img = Image.new("RGB", (1280, 720), (16, 18, 24))
    dr = ImageDraw.Draw(img)
    dr.text((32, 24), "Wave33 FBX interop vs assimp " + ver
            + "  (Ember binary+ASCII out, assimp 7500+ASCII in)",
            fill=(235, 240, 255))
    mat_col = [(220, 60, 50), (60, 90, 230)]
    for panel, (ai, bi, label) in enumerate(
            [(0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ")]):
        ox, oy, sc = 60 + panel * 300, 430, 95
        dr.text((ox, 90), "hero " + label, fill=(180, 190, 210))
        for fi, face in enumerate(FACES):
            pts = [(ox + VERTS[i][ai] * sc, oy - VERTS[i][bi] * sc)
                   for i in face]
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(overlay).polygon(
                pts, fill=mat_col[hero().face_materials[fi]] + (150,),
                outline=(240, 240, 240, 255))
            img.paste(Image.alpha_composite(img.convert("RGBA"),
                                            overlay).convert("RGB"),
                      (0, 0))
            dr = ImageDraw.Draw(img)
        for i, v in enumerate(VERTS):
            x, y = ox + v[ai] * sc, oy - v[bi] * sc
            c = tuple(int(255 * q) for q in COLORS[i][:3])
            dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=c,
                       outline=(255, 255, 255))
    y = 500
    for k, v in checks.items():
        dr.text((60, y), ("PASS " if v else "FAIL ") + k,
                fill=(120, 230, 140) if v else (255, 110, 110))
        y += 26
    dr.text((60, y + 6),
            "Limit: assimp Bones=0 Animations=0 on our skin/anim FBX; "
            "Autodesk/Blender unverified.",
            fill=(255, 200, 120))
    img.save(proof / "wave33_formats.png")
    print(json.dumps({"checks": checks,
                      "all_checks_pass": result["all_checks_pass"],
                      "registry": result["registry"]}, indent=1))
    return 0 if result["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
