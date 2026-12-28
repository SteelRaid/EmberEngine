"""Formats depth proof: USD/Alembic/glTF/FBX rich round-trips + refusals.

Run: python3 contrib/ashen_easy/proof_formats_depth.py
Writes proof/formats_depth.json.  Every number is measured from a real
save->load (or hand-fixture load) in this run; external formats are
checked for the honest FormatUnavailable, never faked.  FBX/Alembic SDK
interop is unverified here (no Autodesk/Alembic/pxr/trimesh installed).
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import formats as F                       # noqa: E402
from test_formats_depth import (          # noqa: E402
    FACE_VARYING_USDA, HAND_ASCII_FBX, rich_cube)


def row(ext, m, **extra):
    info = F.format_info(ext.split("-")[0])
    return {"format": ext, "status": info.status if info else "fixture",
            "vertices": m.vertex_count, "faces": m.face_count,
            "normals": len(m.normals), "uvs": len(m.uvs),
            "materials": [x["name"] for x in m.materials],
            "face_materials": m.face_materials[:4],
            "skins": [s["joints"] for s in m.skins],
            "animations": len(m.animations), **extra}


def main():
    src = rich_cube()
    out = {"source": {"vertices": src.vertex_count, "faces": src.face_count},
           "registry": {"native": sum(
               1 for f in F.supported_formats() if f.status != "external"),
               "external": [f.extensions[0] for f in F.supported_formats()
                            if f.status == "external"]},
           "roundtrips": [], "hand_fixtures": [], "refusals": []}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for ext, kw in (("fbx", {}), ("fbx", {"ascii": True}),
                        ("abc", {}), ("gltf", {}), ("glb", {}),
                        ("usda", {}), ("usdz", {})):
            p = d / f"hero{'_ascii' if kw else ''}.{ext}"
            F.save_model(src, p, **kw)
            m = F.load_model(p)
            out["roundtrips"].append(row(
                ext + ("-ascii" if kw else ""), m,
                file_bytes=p.stat().st_size,
                colors=len(m.colors),
                morph_targets=[t["name"] for t in m.morph_targets],
                morph_weights=m.morph_weights))
        (d / "hand.fbx").write_text(HAND_ASCII_FBX)
        out["hand_fixtures"].append(row(
            "fbx-hand-ascii", F.load_model(d / "hand.fbx"),
            note="quad fan + rotateZ90 + translate, ByVertice normals"))
        (d / "shot.usda").write_text(FACE_VARYING_USDA)
        m = F.load_model(d / "shot.usda")
        out["hand_fixtures"].append(row(
            "usda-facevarying", m, prims=m.metadata["prims"],
            padded=m.metadata["padded_attributes"],
            note="faceVarying st:indices, Sphere/Cube prims, "
                 "material:binding, orient quat"))
        for ext, blob in (("usdc", b"PXR-USDC" + b"\0" * 64),
                          ("abc", b"\x89HDF\r\n\x1a\n" + b"\0" * 64)):
            p = d / f"x.{ext}"
            p.write_bytes(blob)
            try:
                F.load_model(p)
                out["refusals"].append({"format": ext, "result": "LOADED?!"})
            except F.FormatUnavailable as e:
                out["refusals"].append({"format": ext,
                                        "result": "FormatUnavailable",
                                        "message": str(e)})
        try:
            F.save_model(src, d / "x.blend")
            out["refusals"].append({"format": "blend", "result": "SAVED?!"})
        except F.FormatUnavailable as e:
            out["refusals"].append({"format": "blend",
                                    "result": "FormatUnavailable",
                                    "message": str(e)})
    out["limits"] = [
        "FBX: binary 7.x + ASCII subset; no blend shapes/constraints; "
        "Autodesk SDK interop unverified (not installed).",
        "Alembic: Ogawa only; HDF5 refused; C++ SDK interop unverified.",
        "USD: USDA text only; USDC needs pxr; composition arcs/UsdShade/"
        "skel reported not evaluated.",
        "glTF: Draco and texture-image decoding not native.",
    ]
    path = HERE / "proof" / "formats_depth.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps(out, indent=2, default=str))
    print("wrote", path)


if __name__ == "__main__":
    main()
