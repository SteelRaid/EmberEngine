"""Wave38 formats proof: animated+skinned+multi-material stress.

Builds the rich 2-material/2-texture/2-joint model, runs native
GLB/FBX/OBJ/USD/DAE round-trips + cross legs, assimp 5.3 external
conversions (when present), texture-path variants and corrupt-file
cases; writes wave38_formats.json + .md beside this file.

Run: python3 contrib/ashen_easy/proof/wave38_formats.py
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location(
    "w38test", HERE / "tests/test_wave38_formats.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
F = T.F
ASSIMP = shutil.which("assimp")


def leg(m):
    return {"vertices": len(m.vertices), "faces": len(m.faces),
            "normals": len(m.normals), "uvs": len(m.uvs),
            "colors": len(m.colors), "materials": len(m.materials),
            "face_materials": m.face_materials,
            "images_with_bytes": sum(1 for i in m.images
                                     if i.get("data")),
            "joints": m.skins[0]["joints"] if m.skins else [],
            "animations": len(m.animations),
            "pose_moves": bool(m.animations and m.skins and
                               F.evaluate_pose(m, 0.0) !=
                               F.evaluate_pose(m, 1.0))}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="w38proof_"))
    m = T.rich()
    result = {"assimp": ASSIMP, "legs": {}, "checks": {}}
    for ext in ("glb", "gltf", "fbx", "obj", "usda", "usdz", "dae"):
        d = tmp / ext
        d.mkdir()
        F.save_model(m, d / f"rich.{ext}")
        result["legs"][f"native_{ext}"] = leg(
            F.load_model(d / f"rich.{ext}"))
        if ASSIMP and ext in ("glb", "fbx", "dae", "obj"):
            r = subprocess.run([ASSIMP, "info", str(d / f"rich.{ext}")],
                               capture_output=True, text=True)
            keep = [ln.strip() for ln in r.stdout.splitlines()
                    if any(k in ln for k in
                           ("Meshes:", "Materials:", "Textures",
                            "Animations:", "Bones:"))]
            result["legs"][f"assimp_info_{ext}"] = {
                "rc": r.returncode, "lines": keep[:6]}
    g = F.load_model(tmp / "glb/rich.glb")
    for ext in ("dae", "usda", "usdz", "fbx", "obj"):
        d = tmp / f"cross_{ext}"
        d.mkdir()
        F.save_model(g, d / f"x.{ext}")
        result["legs"][f"glb_to_{ext}"] = leg(F.load_model(d / f"x.{ext}"))
    if ASSIMP:
        for fmt, out in [("collada", "ext.dae"), ("fbxa", "ext_a.fbx"),
                         ("obj", "ext.obj"), ("gltf2", "ext.gltf")]:
            d = tmp / f"assimp_{fmt}"
            d.mkdir()
            if fmt == "fbxa":
                (d / "checker.png").write_bytes(T.PNG)
                (d / "other.png").write_bytes(T.PNG2)
            subprocess.run([ASSIMP, "export", str(tmp / "glb/rich.glb"),
                            str(d / out), f"-f{fmt}"],
                           capture_output=True)
            result["legs"][f"assimp_{fmt}_import"] = leg(
                F.load_model(d / out))
    # corrupt summary (full matrix in the test)
    glb = (tmp / "glb/rich.glb").read_bytes()
    cases = {"empty.usda": b"", "trunc.glb": glb[:len(glb) // 2],
             "oob.obj": b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n",
             "trunc.usda": b'#usda 1.0\ndef Mesh "X" { points = [(0,0,0),',
             "garbage.dae": b"<COLLADA><geometry",
             "garbage.usdz": b"PK\x03\x04 garbage"}
    for name, data in cases.items():
        p = tmp / name
        p.write_bytes(data)
        try:
            F.load_model(p)
            result["checks"][name] = "LOADED (bad)"
        except Exception as e:
            result["checks"][name] = f"{type(e).__name__}: {e}"[:160]
    st = F.self_test()
    result["registry"] = {"native_import": st["native_import"],
                          "native_export": st["native_export"],
                          "ok": st["ok"]}
    out_dir = Path(__file__).resolve().parent
    (out_dir / "wave38_formats.json").write_text(
        json.dumps(result, indent=1, default=str))
    lines = ["# Wave38 formats proof", "",
             f"assimp: {ASSIMP or 'absent (legs skipped)'}",
             f"registry: {result['registry']}", "",
             "| leg | v | f | mats | fm | img bytes | joints | "
             "anims | pose moves |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, v in result["legs"].items():
        if "vertices" not in v:
            lines.append(f"| {name} | assimp rc={v['rc']} | "
                         f"{'; '.join(v['lines'])} |")
            continue
        lines.append(
            f"| {name} | {v['vertices']} | {v['faces']} | "
            f"{v['materials']} | {v['face_materials']} | "
            f"{v['images_with_bytes']} | {v['joints']} | "
            f"{v['animations']} | {v['pose_moves']} |")
    lines += ["", "## Corrupt files", ""]
    lines += [f"- {k}: {v}" for k, v in result["checks"].items()]
    (out_dir / "wave38_formats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
