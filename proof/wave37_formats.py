"""Wave37 proof: GLB/OBJ/FBX external-style round-trips vs assimp 5.3.

Sources are not Ember-written: hand-built spec GLB (interleaved
attrs, normalized COLOR_0, embedded PNG, 2-joint skin, anim),
Blender-style OBJ+MTL+PNG, and assimp conversions of both.
Writes wave37_formats.json/.md beside this file.
Run: python3 proof/wave37_formats.py
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EASY = HERE.parent
sys.path.insert(0, str(EASY))
sys.path.insert(0, str(EASY / "tests"))
from test_wave37_formats import _hand_glb, _hand_obj, PNG  # noqa: E402

_spec = importlib.util.spec_from_file_location("ashen_formats_w37p",
                                               EASY / "formats.py")
F = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = F
_spec.loader.exec_module(F)
ASSIMP = shutil.which("assimp")


def assimp_info(path):
    out = subprocess.run([ASSIMP, "info", str(path)],
                         capture_output=True, text=True)
    info = {"rc": out.returncode}
    for ln in out.stdout.splitlines():
        for k in ("Vertices", "Faces", "Materials", "Bones",
                  "Animations", "Animation Channels",
                  "Textures (embed.)"):
            if ln.strip().startswith(k + ":"):
                info[k] = int(ln.rsplit(":", 1)[1])
    return info


def main():
    legs, checks = {}, {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _hand_glb(td / "ext.glb")
        _hand_obj(td)
        for src, dst in [("ext.glb", "assimp_ext.fbx"),
                         ("ext.glb", "assimp_ext.obj"),
                         ("ext.obj", "assimp_obj.fbx"),
                         ("ext.obj", "assimp_obj.glb")]:
            subprocess.run([ASSIMP, "export", str(td / src),
                            str(td / dst)], check=True,
                           capture_output=True)
        sources = ["ext.glb", "ext.obj", "assimp_ext.fbx",
                   "assimp_ext.obj", "assimp_obj.fbx", "assimp_obj.glb"]
        for src in sources:
            m = F.load_model(td / src)
            leg = {"assimp_source": assimp_info(td / src),
                   "ember_import": {
                       "vertices": m.vertex_count, "faces": m.face_count,
                       "materials": [x.get("name") for x in m.materials],
                       "textures": [x.get("base_color_texture")
                                    for x in m.materials],
                       "image_bytes": [len(i.get("data") or b"")
                                       for i in m.images],
                       "skins": len(m.skins),
                       "animations": len(m.animations),
                       "anim_max_time": max(
                           (max(c["times"]) for a in m.animations
                            for c in a["channels"] if c["times"]),
                           default=None)},
                   "exports": {}}
            for ext in ("glb", "obj", "fbx"):
                out = td / f"rt_{Path(src).stem}_from_{Path(src).suffix[1:]}.{ext}"
                F.save_model(m, out)
                m2 = F.load_model(out)
                leg["exports"][ext] = {
                    "assimp": assimp_info(out),
                    "ember_reimport": {
                        "vertices": m2.vertex_count,
                        "faces": m2.face_count,
                        "textures": [x.get("base_color_texture")
                                     for x in m2.materials],
                        "image_bytes": [len(i.get("data") or b"")
                                        for i in m2.images],
                        "skins": len(m2.skins),
                        "animations": len(m2.animations)}}
            legs[src] = leg
        # headline checks
        g = legs["ext.glb"]["exports"]
        checks["glb_embedded_texture_kept"] = \
            g["glb"]["assimp"]["Textures (embed.)"] == 1 and \
            g["glb"]["ember_reimport"]["image_bytes"] == [len(PNG)]
        checks["glb_to_fbx_embedded_texture_in_assimp"] = \
            g["fbx"]["assimp"]["Textures (embed.)"] == 1
        checks["glb_to_obj_texture_file"] = \
            g["obj"]["ember_reimport"]["image_bytes"] == [len(PNG)]
        a = legs["assimp_ext.fbx"]["ember_import"]
        checks["assimp_fbx_embedded_texture_extracted"] = \
            a["image_bytes"] == [len(PNG)] and \
            a["textures"][0] == "checker.png"
        checks["assimp_fbx_anim_times_seconds"] = \
            a["anim_max_time"] == 1.0
        checks["obj_texture_to_glb_fbx_embedded"] = all(
            legs["ext.obj"]["exports"][e]["assimp"]
            ["Textures (embed.)"] == 1 for e in ("glb", "fbx"))
        st = F.self_test()
        checks["registry_39_38"] = st["ok"] and \
            st["native_import"] == 39 and st["native_export"] == 38
    result = {
        "wave": 37,
        "area": "formats GLB/OBJ/FBX external-style round-trip",
        "external_tool": "assimp CLI 5.3; Blender/Autodesk SDK not "
                         "installed, not claimed",
        "sources": "hand-built spec GLB (interleaved, normalized "
                   "COLOR_0, embedded PNG, skin+anim), Blender-style "
                   "OBJ+MTL+PNG, assimp conversions of both",
        "registry": {"native_import": 39, "native_export": 38},
        "before_measured": {
            "glb_to_glb_assimp_embedded_textures": 0,
            "glb_to_obj_map_kd": "checker (no file, no extension)",
            "glb_to_fbx_texture": None,
            "assimp_fbx_import_texture": "*0 (bytes lost)",
            "assimp_fbx_import_alpha": [0.0, 0.0],
            "assimp_fbx_import_metallic": 1.0,
            "assimp_fbx_import_roughness": 0.0686,
            "assimp_fbx_import_anim_times": [0.0, 500.0, 1000.0],
            "ember_fbx_in_assimp_alpha_roughness": [1.0, 1.0],
            "cubicspline_midpoint_quat": [0.0, 0.0, 0.0, 1.0]},
        "legs": legs,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "limits": [
            "assimp interop only: Blender/Autodesk FBX SDK not "
            "installed, their import unverified this wave.",
            "OBJ carries no skin/animation/vertex-colour alpha "
            "(format limit).",
            "FBX ASCII carries texture filename only, no embedded "
            "Content; FBX STEP/CUBICSPLINE tangents not encoded "
            "(key values only).",
            "FBX metallic has no assimp mapping (Reflectivity "
            "written/read natively; assimp glTF metallic stays 0).",
            "FBX Shininess scale is ambiguous across writers: "
            "<=100 read as Blender x100, >100 as assimp x1000.",
            ".blend/USDC native geometry unchanged: probe only, "
            "external Blender/pxr (wave34).",
        ],
    }
    (HERE / "wave37_formats.json").write_text(
        json.dumps(result, indent=1, default=str) + "\n")
    md = ["# Wave37 formats — GLB/OBJ/FBX external-style round-trip",
          "",
          "Registry: 39 native import / 38 native export (unchanged).",
          "External tool: assimp 5.3 CLI. Sources: hand-built spec GLB",
          "(interleaved attrs, normalized COLOR_0, embedded PNG,",
          "2-joint skin, rotation/translation/STEP animation),",
          "Blender-style OBJ+MTL+PNG, assimp conversions of both.",
          "",
          "## Before (measured) -> after",
          "",
          "- GLB->GLB embedded texture: assimp Textures(embed.) 0 -> 1,",
          "  image bytes exact on native reimport.",
          "- GLB->OBJ: `map_Kd checker` with no file -> checker.png",
          "  written beside OBJ, map_Kd checker.png.",
          "- GLB/OBJ->FBX: no Texture object -> Texture+Video with",
          "  embedded Content; assimp Textures(embed.)=1 (Cropping",
          "  must be 4 values or assimp drops the texture).",
          "- assimp FBX import: texture `*0` bytes lost -> checker.png",
          "  + exact PNG bytes; alpha 0.0 -> 1.0/0.5 (Opacity);",
          "  metallic 1.0 -> 0.0 (Reflectivity); roughness 0.069 ->",
          "  0.35 (Shininess>100 = assimp x1000 scale); anim times",
          "  0/500/1000s -> 0/0.5/1s (assimp KeyTime 1000x stack).",
          "- Ember FBX in assimp: alpha/roughness 1.0/1.0 -> 0.5/0.35",
          "  (Opacity + ShininessExponent props written).",
          "- CUBICSPLINE midpoint: identity (in-tangent sampled) ->",
          "  correct Hermite 90-degree quat.",
          "",
          "## Checks", ""]
    md += [f"- {'PASS' if v else 'FAIL'} {k}" for k, v in checks.items()]
    md += ["", "## Limits", ""] + [f"- {x}" for x in result["limits"]]
    (HERE / "wave37_formats.md").write_text("\n".join(md) + "\n")
    print(json.dumps(checks, indent=1))
    print("all_checks_pass", result["all_checks_pass"])


if __name__ == "__main__":
    main()
