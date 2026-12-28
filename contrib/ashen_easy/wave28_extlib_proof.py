"""Wave28 A17-3 proof: optional external-lib detection + roundtrip.

Run: python3 contrib/ashen_easy/wave28_extlib_proof.py
Writes proof/wave28_extlib.json.  Every number measured in this run.
Libraries that are absent must refuse (ExtLibUnavailable), never fake;
libraries that are present must do a real load/export/reload cycle.
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wave28_extlib as X  # noqa: E402

# Asymmetric box 2 x 3 x 4 (catches axis swaps / unit scaling).
CUBE_OBJ = """o Box
v 0 0 0
v 2 0 0
v 2 3 0
v 0 3 0
v 0 0 4
v 2 0 4
v 2 3 4
v 0 3 4
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
f 1/1/1 2/2/1 3/3/1 4/4/1
f 5/1/1 8/4/1 7/3/1 6/2/1
f 1/1/1 5/2/1 6/3/1 2/4/1
f 2/1/1 6/2/1 7/3/1 3/4/1
f 3/1/1 7/2/1 8/3/1 4/4/1
f 4/1/1 8/2/1 5/3/1 1/4/1
"""


def dims(mesh):
    lo, hi = mesh.bbox()
    return [round(hi[i] - lo[i], 4) for i in range(3)]


def main():
    t0 = time.time()
    checks, report = {}, {"detect": X.detect()}
    det = report["detect"]
    print("available:", {k: v["available"] for k, v in det.items()
                         if isinstance(v, dict) and "available" in v})
    print("routes:", {k: v.get("route") for k, v in det.items()
                      if isinstance(v, dict) and "route" in v})

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        src = d / "box.obj"
        src.write_text(CUBE_OBJ)

        # ---- assimp: the library installed on this machine ----
        if det["assimp"]["available"] and det["assimp"]["libassimp"]:
            exts = X.assimp_extensions()
            fmts = X.assimp_export_formats()
            report["assimp"] = {
                "version": det["assimp"]["version"],
                "import_ext_count": len(exts),
                "supports": {e: e in exts for e in
                             ("blend", "fbx", "obj", "glb", "gltf",
                              "dae", "stl", "ply", "abc", "usdc", "usd")},
                "export_formats": [f["id"] for f in fmts]}
            m = X.assimp_load(src)
            report["assimp"]["load_obj"] = {
                "verts": m.vertex_count, "faces": m.face_count,
                "meshes": m.mesh_count, "uvs": len(m.uvs),
                "normals": len(m.normals), "dims": dims(m), "via": m.via}
            checks["assimp_load_box"] = (
                m.face_count == 12 and dims(m) == [2.0, 3.0, 4.0]
                and 8 <= m.vertex_count <= 24)

            rt = {}
            for ext in ("stl", "ply", "glb", "gltf", "fbx", "dae",
                        "obj", "3ds", "x3d"):
                dst = d / f"box_rt.{ext}"
                try:
                    X.assimp_export(src, dst)
                    back = X.assimp_load(dst)
                    rt[ext] = {"bytes": dst.stat().st_size,
                               "verts": back.vertex_count,
                               "faces": back.face_count,
                               "dims": dims(back),
                               "dims_sorted": sorted(dims(back))}
                except Exception as e:
                    rt[ext] = {"error": f"{type(e).__name__}: {e}"}
            report["assimp"]["roundtrip"] = rt
            good = [e for e, r in rt.items()
                    if r.get("faces") == 12
                    and r.get("dims_sorted") == [2.0, 3.0, 4.0]]
            report["assimp"]["roundtrip_good"] = good
            checks["assimp_roundtrip_6plus"] = len(good) >= 6

            if det["assimp"]["cli"]:
                cli_dst = d / "box_cli.stl"
                X.assimp_cli_convert(src, cli_dst)
                back = X.assimp_load(cli_dst)
                report["assimp"]["cli_convert"] = {
                    "bytes": cli_dst.stat().st_size,
                    "faces": back.face_count, "dims": dims(back)}
                checks["assimp_cli"] = back.face_count == 12

            # native parser cross-check on assimp-written files
            # (labelled native; proves interop, not library identity)
            try:
                import formats as F
                cross = {}
                for ext in ("glb", "fbx", "obj"):
                    p = d / f"box_rt.{ext}"
                    if p.is_file():
                        nm = F.load_model(p)
                        cross[ext] = {"verts": nm.vertex_count,
                                      "faces": nm.face_count}
                report["native_crosscheck_on_assimp_files"] = cross
                checks["native_reads_assimp_glb"] = \
                    cross.get("glb", {}).get("faces") == 12
            except Exception as e:
                report["native_crosscheck_on_assimp_files"] = \
                    {"error": f"{type(e).__name__}: {e}"}
        else:
            checks["assimp_absent_refuses"] = _refuses(
                lambda: X.assimp_load(src))

        # ---- Alembic C++: real tool if present, honest refusal if not
        if det["alembic_cpp"]["available"]:
            abc = X.alembic_write_cube(d / "cube.abc")
            dump = X.alembic_dump(abc)
            report["alembic_cpp"] = {k: dump[k] for k in
                                     ("via", "ogawa", "meshes",
                                      "total_verts", "total_faces")}
            checks["alembic_write_dump_cube"] = (
                dump["total_verts"] == 8 and dump["total_faces"] == 6)
        else:
            report["alembic_cpp"] = {"available": False,
                                     "refusal": _refusal_text(
                                         lambda: X.alembic_dump(src))}
            checks["alembic_absent_refuses"] = bool(
                report["alembic_cpp"]["refusal"])

        # ---- pxr: real USDC cycle if present, honest refusal if not
        if det["pxr_usd_core"]["available"]:
            mesh = X.ExtMesh(
                vertices=[(0, 0, 0), (2, 0, 0), (2, 3, 0), (0, 3, 0),
                          (0, 0, 4), (2, 0, 4), (2, 3, 4), (0, 3, 4)],
                faces=[(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)])
            usdc = X.pxr_export(mesh, d / "box.usdc")
            back = X.pxr_load(usdc)
            report["pxr"] = {"bytes": usdc.stat().st_size,
                             "magic": usdc.read_bytes()[:8]
                             .decode("latin1"),
                             "verts": back.vertex_count,
                             "faces": back.face_count}
            checks["pxr_usdc_cycle"] = back.vertex_count == 8
        else:
            report["pxr"] = {"available": False,
                             "refusal": _refusal_text(
                                 lambda: X.pxr_load(src))}
            checks["pxr_absent_refuses"] = bool(report["pxr"]["refusal"])

    report["checks"] = checks
    report["all_checks_pass"] = all(checks.values())
    report["leg_s"] = round(time.time() - t0, 2)
    report["shim_bytes"] = (HERE / "wave28_extlib.py").stat().st_size
    out = HERE / "proof" / "wave28_extlib.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in
                      ("checks", "all_checks_pass", "leg_s",
                       "shim_bytes")}, indent=1))
    if "assimp" in report and isinstance(report["assimp"], dict):
        print("assimp supports:", report["assimp"].get("supports"))
        print("roundtrip:", json.dumps(
            report["assimp"].get("roundtrip", {}), indent=1))
    print("wrote", out)
    return 0 if report["all_checks_pass"] else 1


def _refusal_text(fn):
    try:
        fn()
    except X.ExtLibUnavailable as e:
        return str(e)
    return None


def _refuses(fn):
    return _refusal_text(fn) is not None


if __name__ == "__main__":
    sys.exit(main())
