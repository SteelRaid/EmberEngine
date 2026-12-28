"""Wave34 formats proof: FBX skin/animation in real assimp.

Before (wave33 measured): assimp Bones=0 Animations=0 on Ember
skinned/animated FBX. After fbx_io fixes (joint hierarchy +
NodeAttribute Skeleton, cluster Transform/TransformLink, Pose
BindPose, stack LocalStart/LocalStop, curve KeyAttr*, Takes,
Definitions ObjectType counts, channels targeted at joints):
assimp Bones>0 Animations=1 binary+ASCII, assimp->GLB keeps
joints/channels, native roundtrip keeps hierarchy/IBM/quat anim.

.blend/.usdc: native container probes (blend_usdc_probe.py) with
exact blockers; geometry remains external (Blender bpy / pxr),
registry unchanged 39 native import / 38 native export.
Autodesk FBX SDK / Blender geometry import NOT claimed here.

Run: python3 proof_wave34_formats.py
Writes proof/wave34_formats.json + .md + .png (1280x720).
"""
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
from PIL import Image, ImageDraw  # noqa: E402
import formats as F  # noqa: E402
from blend_usdc_probe import blend_probe, usdc_probe  # noqa: E402
from test_wave34_formats import rich2  # noqa: E402


def assimp_info(path):
    r = subprocess.run(["assimp", "info", str(path)],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    info = {k: int(v) for k, v in re.findall(
        r"(Meshes|Materials|Vertices|Faces|Bones|Animations|"
        r"Animation Channels):\s+(\d+)", out)}
    info["load_ok"] = "Unable to load" not in out and "ERROR" not in out
    return info


def main():
    assert shutil.which("assimp"), "assimp CLI required for this proof"
    ver = subprocess.run(["assimp", "version"], capture_output=True,
                         text=True).stdout
    ver = re.search(r"Version ([\d.]+)", ver).group(1)
    native = [f for f in F.supported_formats() if f.status != "external"]
    result = {
        "wave": 34, "area": "formats FBX skin/animation + blend/usdc probe",
        "external_tool": f"assimp CLI {ver}; Autodesk SDK not installed, "
                         "not claimed",
        "registry": {"native_import": sum(f.can_import for f in native),
                     "native_export": sum(f.can_export for f in native)},
        "before_wave33": {"assimp_bones": 0, "assimp_animations": 0,
                          "source": "proof/wave33_formats.json "
                                    "skin_anim_assimp_info"},
        "fixes": [
            "fbx_io writer: joint hierarchy from joint_nodes.parent "
            "(was flattened to root)",
            "fbx_io writer: NodeAttribute LimbNode TypeFlags=Skeleton "
            "per joint",
            "fbx_io writer: cluster Transform (inverse bind) + "
            "TransformLink (bind world), SkinningType, UserData",
            "fbx_io writer: Pose BindPose (mesh + joints)",
            "fbx_io writer: AnimationStack LocalStart/LocalStop/"
            "ReferenceStart/ReferenceStop, layer Weight, Takes, "
            "Definitions ObjectType counts, GlobalSettings timespan",
            "fbx_io writer: animation channels targeted at joint "
            "models (was mesh model), rotation quat->euler degrees, "
            "curve KeyAttrFlags/KeyAttrDataFloat/KeyAttrRefCount",
            "fbx_io reader: joint hierarchy/TRS, inverse bind "
            "matrices, target_joint, stack names, euler->quat",
            "blend_usdc_probe: native .blend container/SDNA/ID + "
            "modern zstd header probe, USDC bootstrap/TOC probe "
            "with exact blockers (geometry still external)",
        ],
        "legs": {}, "limits": []}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for fn, kw in [("r.fbx", {}), ("r_ascii.fbx", {"ascii": True})]:
            F.save_model(rich2(), d / fn, **kw)
            result["legs"][f"assimp_info_{fn}"] = assimp_info(d / fn)
            glb = d / (fn + ".glb")
            subprocess.run(["assimp", "export", str(d / fn), str(glb),
                            "-fglb2"], capture_output=True, text=True)
            b = F.load_model(glb)
            result["legs"][f"assimp_glb_{fn}"] = {
                "joints": b.skins[0]["joints"] if b.skins else [],
                "channels": sorted(
                    f"{c['target_name']}:{c['path']}"
                    for a in b.animations for c in a["channels"])}
            n = F.load_model(d / fn)
            rot = [c for c in n.animations[0]["channels"]
                   if c["path"] == "rotation"][0]
            result["legs"][f"native_{fn}"] = {
                "joints": n.skins[0]["joints"],
                "tip_parent": n.skins[0]["joint_nodes"][1]["parent"],
                "tip_translation":
                    n.skins[0]["joint_nodes"][1]["translation"],
                "ibm_tip_translation":
                    list(n.skins[0]["inverse_bind_matrices"][1][12:15]),
                "anim_name": n.animations[0]["name"],
                "rot_target_joint": rot["target_joint"],
                "rot_mid_quat": [round(x, 6) for x in rot["values"][1]]}
    sample = HERE / "proof" / "wave30_a17_1_source.blend"
    result["legs"]["blend_probe_modern_sample"] = \
        blend_probe(sample) if sample.exists() else {"skipped": True}
    result["legs"]["usdc_probe_synthetic_toc"] = usdc_probe(
        b"PXR-USDC" + bytes([0, 8, 0, 0, 0, 0, 0, 0])
        + (24).to_bytes(8, "little", signed=True)
        + (2).to_bytes(8, "little")
        + b"TOKENS".ljust(16, b"\0")
        + (128).to_bytes(8, "little", signed=True)
        + (64).to_bytes(8, "little", signed=True)
        + b"SPECS".ljust(16, b"\0")
        + (192).to_bytes(8, "little", signed=True)
        + (32).to_bytes(8, "little", signed=True))
    st = F.self_test()
    result["legs"]["formats_self_test"] = {
        "ok": st["ok"], "native_import": st["native_import"],
        "native_export": st["native_export"],
        "roundtrip_formats": len(st["roundtrips"])}
    legs = result["legs"]
    checks = {
        "registry_39_38": result["registry"] ==
            {"native_import": 39, "native_export": 38},
        "assimp_bones_gt0_binary_ascii": all(
            legs[f"assimp_info_{fn}"]["Bones"] > 0
            for fn in ("r.fbx", "r_ascii.fbx")),
        "assimp_animations_1_channels_2": all(
            legs[f"assimp_info_{fn}"]["Animations"] == 1
            and legs[f"assimp_info_{fn}"]["Animation Channels"] == 2
            for fn in ("r.fbx", "r_ascii.fbx")),
        "assimp_glb_keeps_skin_channels": all(
            legs[f"assimp_glb_{fn}"]["joints"] == ["root", "tip"]
            and "tip:rotation" in legs[f"assimp_glb_{fn}"]["channels"]
            and "root:translation" in legs[f"assimp_glb_{fn}"]["channels"]
            for fn in ("r.fbx", "r_ascii.fbx")),
        "native_hierarchy_ibm_quat": all(
            legs[f"native_{fn}"]["tip_parent"] == 0
            and legs[f"native_{fn}"]["ibm_tip_translation"]
                == [0.0, -1.0, 0.0]
            and legs[f"native_{fn}"]["rot_target_joint"] == 1
            and abs(legs[f"native_{fn}"]["rot_mid_quat"][2]
                    - math.sin(math.radians(45))) < 1e-5
            for fn in ("r.fbx", "r_ascii.fbx")),
        "blend_probe_modern_zstd_blocker":
            legs["blend_probe_modern_sample"].get("compression")
            == "zstd"
            and legs["blend_probe_modern_sample"].get(
                "native_geometry") is False,
        "usdc_probe_toc_blocker":
            [s["name"] for s in
             legs["usdc_probe_synthetic_toc"]["sections"]]
            == ["TOKENS", "SPECS"],
        "formats_self_test_ok": legs["formats_self_test"]["ok"],
    }
    result["checks"] = checks
    result["all_checks_pass"] = all(checks.values())
    result["limits"] = [
        "assimp interop only: Autodesk FBX SDK not installed, its "
        "import is still unverified.",
        ".blend geometry: native probe only (classic BHead/SDNA/ID "
        "inventory; modern Blender 5.x zstd header recognised) -- "
        "geometry needs Blender bpy (assimp pre-2.8 DNA only, "
        "rejects modern compressed files, measured).",
        ".usdc geometry: native bootstrap/TOC probe only -- spec "
        "decoding needs pxr/Blender; export USDA/USDZ natively.",
        "FBX writer: single skin, Lcl T/R/S channels only; blend "
        "shapes/constraints/NURBS not written.",
    ]
    proof = HERE / "proof"
    proof.mkdir(exist_ok=True)
    (proof / "wave34_formats.json").write_text(json.dumps(result,
                                                          indent=1))
    md = ["# Wave34 formats — FBX skin/animation vs assimp " + ver, "",
          f"Registry: {result['registry']['native_import']} native "
          f"import / {result['registry']['native_export']} native "
          "export.", "",
          "Before (wave33): assimp Bones=0 Animations=0. After: "
          f"Bones={legs['assimp_info_r.fbx'].get('Bones')} "
          f"Animations={legs['assimp_info_r.fbx'].get('Animations')} "
          "(binary and ASCII).", "", "## Fixes", ""]
    md += [f"- {x}" for x in result["fixes"]]
    md += ["", "## Checks", ""]
    md += [f"- {'PASS' if v else 'FAIL'} {k}" for k, v in checks.items()]
    md += ["", "## Limits", ""] + [f"- {x}" for x in result["limits"]]
    (proof / "wave34_formats.md").write_text("\n".join(md) + "\n")

    img = Image.new("RGB", (1280, 720), (16, 18, 24))
    dr = ImageDraw.Draw(img)
    dr.text((32, 24), "Wave34 FBX skin/animation in assimp " + ver
            + "  (Bones/Animations were 0 in wave33)",
            fill=(235, 240, 255))
    # cube wireframe + skeleton root->tip, tip rotation arc
    v = rich2().vertices
    proj = lambda p: (180 + (p[0] + 0.4 * p[2]) * 220, 470 - (p[1] + 0.3 * p[2]) * 220)  # noqa: E731
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
                 (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        dr.line([proj(v[a]), proj(v[b])], fill=(120, 160, 220), width=2)
    root, tip = proj((0.5, 0, 0.5)), proj((0.5, 1, 0.5))
    dr.line([root, tip], fill=(255, 200, 80), width=5)
    for pt, label in [(root, "root"), (tip, "tip (rot anim)")]:
        dr.ellipse([pt[0] - 8, pt[1] - 8, pt[0] + 8, pt[1] + 8],
                   fill=(255, 200, 80))
        dr.text((pt[0] + 14, pt[1] - 6), label, fill=(255, 220, 150))
    dr.arc([tip[0] - 60, tip[1] - 60, tip[0] + 60, tip[1] + 60],
           start=200, end=340, fill=(140, 255, 170), width=3)
    y = 110
    for fn in ("r.fbx", "r_ascii.fbx"):
        info = legs[f"assimp_info_{fn}"]
        dr.text((640, y), f"{fn}: Bones={info.get('Bones')} "
                f"Animations={info.get('Animations')} "
                f"Channels={info.get('Animation Channels')} "
                f"Faces={info.get('Faces')}",
                fill=(200, 220, 255))
        y += 28
    y += 16
    for k, val in checks.items():
        dr.text((640, y), ("PASS " if val else "FAIL ") + k,
                fill=(120, 230, 140) if val else (255, 110, 110))
        y += 26
    dr.text((32, 680), "Limit: .blend/.usdc geometry external "
            "(Blender/pxr); native probes + exact blockers only.",
            fill=(255, 200, 120))
    img.save(proof / "wave34_formats.png")
    print(json.dumps({"checks": checks,
                      "all_checks_pass": result["all_checks_pass"],
                      "registry": result["registry"],
                      "assimp_binary": legs["assimp_info_r.fbx"],
                      "assimp_ascii": legs["assimp_info_r_ascii.fbx"]},
                     indent=1))
    return 0 if result["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
