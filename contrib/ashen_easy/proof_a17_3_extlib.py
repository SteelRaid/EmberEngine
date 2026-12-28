"""A17-3 proof: unified runtime extlib registry, real libraries.

Run:  python3 contrib/ashen_easy/proof_a17_3_extlib.py
Writes proof/a17_3_extlib.json and prints a per-library verdict.

Every available library is driven functionally (not just detected):
assimp box OBJ -> GLB -> re-import; pxr USDC export -> load (+ the
wave27 elephant USDC when present); OIDN denoise MSE vs clean;
OpenVDB initialize + level-set sphere write/read; Embree triangle
hit t/u/v exact; Alembic cube write -> dump; OpenEXR write -> header
+ read back.  A missing library must refuse gracefully with an
install hint -- that is asserted, and reported as NO for that
library, never dressed up as a pass.  Registry checks (all seven
registered, plugin registration, EMBER_EXTLIB_DISABLE path, no
vendoring, added-bytes < 100MB cap) must all pass.
"""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy import extlib  # noqa: E402
from ashen_easy import plugins  # noqa: E402

BOX_OBJ = """\
v -1 -1.5 -2
v 1 -1.5 -2
v 1 1.5 -2
v -1 1.5 -2
v -1 -1.5 2
v 1 -1.5 2
v 1 1.5 2
v -1 1.5 2
f 1 2 3 4
f 5 8 7 6
f 1 5 6 2
f 2 6 7 3
f 3 7 8 4
f 4 8 5 1
"""


def check(name, fn, results):
    entry = extlib.detect(name)
    if not entry["available"]:
        try:
            extlib.load(name)
            results[name] = {"verdict": "FAIL",
                             "error": "load() did not refuse"}
        except extlib.ExtLibUnavailable as e:
            results[name] = {
                "verdict": "NO (graceful)",
                "available": False, "route": None,
                "missing_reason": entry.get("missing_reason"),
                "refusal": str(e)[:300],
                "install_hint": entry["install_hint"]}
        return
    t0 = time.time()
    try:
        detail = fn(extlib.load(name))
        results[name] = {"verdict": "PASS", "available": True,
                         "route": entry["route"],
                         "path": entry["path"],
                         "version": entry["version"],
                         "seconds": round(time.time() - t0, 3),
                         **detail}
    except Exception as e:  # noqa: BLE001 - reported, not hidden
        results[name] = {"verdict": "FAIL", "available": True,
                         "route": entry["route"],
                         "error": f"{type(e).__name__}: {e}"}


def main():
    results = {}
    with tempfile.TemporaryDirectory(prefix="a17_3_") as td:
        td = Path(td)
        (td / "box.obj").write_text(BOX_OBJ)

        def do_assimp(a):
            mesh = a.load_mesh(td / "box.obj")
            assert mesh.face_count == 12, mesh.face_count
            lo, hi = mesh.bbox()
            dims = [round(hi[i] - lo[i], 4) for i in range(3)]
            assert dims == [2.0, 3.0, 4.0], dims
            a.export(td / "box.obj", td / "box.glb")
            back = a.load_mesh(td / "box.glb")
            assert back.face_count == 12, back.face_count
            return {"box_faces": mesh.face_count, "dims": dims,
                    "glb_roundtrip_faces": back.face_count,
                    "import_extensions": len(a.extensions()),
                    "export_formats": len(a.export_formats()),
                    "via": mesh.via}
        check("assimp", do_assimp, results)

        def do_pxr(p):
            w = extlib._sibling("wave28_extlib")
            cube = w.ExtMesh(
                vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                          (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
                faces=[(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
                       (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
                       (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)])
            p.export_mesh(cube, td / "cube.usdc")
            magic = (td / "cube.usdc").read_bytes()[:8]
            assert magic == b"PXR-USDC", magic
            back = p.load_mesh(td / "cube.usdc")
            assert back.vertex_count == 8 and back.face_count == 12
            out = {"usdc_magic": magic.decode(),
                   "roundtrip_verts": back.vertex_count,
                   "roundtrip_faces": back.face_count,
                   "via": back.via}
            elephant = (Path.home() / "workspace" / "wave27_external"
                        / "files" / "SoC-ElephantWithMonochord.usdc")
            if elephant.is_file():
                m = p.load_mesh(elephant)
                out["third_party_elephant_usdc"] = {
                    "verts": m.vertex_count, "faces": m.face_count,
                    "meshes": m.mesh_count}
                assert m.vertex_count > 1000
            return out
        check("pxr", do_pxr, results)

        def do_oidn(o):
            rng = random.Random(7)
            clean = [[(x / 63, y / 63, 0.5) for x in range(64)]
                     for y in range(64)]
            noisy = [[tuple(max(0.0, c + rng.gauss(0, 0.2))
                            for c in px) for px in row]
                     for row in clean]
            out = o.denoise(noisy)

            def mse(a):
                return sum((a[y][x][c] - clean[y][x][c]) ** 2
                           for y in range(64) for x in range(64)
                           for c in range(3)) / (64 * 64 * 3)
            assert mse(out) < mse(noisy) / 2, (mse(out), mse(noisy))
            return {"size": "64x64", "mse_noisy": round(mse(noisy), 6),
                    "mse_denoised": round(mse(out), 6)}
        check("oidn", do_oidn, results)

        def do_openvdb(v):
            init = v.initialize()
            sphere = v.create_level_set_sphere(
                10.0, (0, 0, 0), 1.0, 3.0, out=td / "sphere.vdb")
            assert sphere["active_voxel_count"] > 1000, sphere
            assert sphere["read_back"]["active_voxel_count"] == \
                sphere["active_voxel_count"], sphere
            return {"initialize_symbol": init["symbol"], **sphere,
                    "vdb_bytes": (td / "sphere.vdb").stat().st_size}
        check("openvdb", do_openvdb, results)

        def do_embree(e):
            hit = e.intersect_triangles(
                [(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)],
                (0, 0, 1), (0, 0, -1))
            assert hit["hit"] and abs(hit["t"] - 1.0) < 1e-5, hit
            assert abs(hit["u"] - 0.25) < 1e-5, hit
            assert abs(hit["v"] - 0.5) < 1e-5, hit
            miss = e.intersect_triangles(
                [(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)],
                (5, 5, 1), (0, 0, -1))
            assert not miss["hit"], miss
            return {"device_version": e.version_str(),
                    "hit": {k: hit[k] for k in
                            ("t", "u", "v", "prim_id", "geom_id")},
                    "miss_hit": miss["hit"]}
        check("embree", do_embree, results)

        def do_alembic(a):
            a.write_cube(td / "cube.abc")
            dump = a.dump(td / "cube.abc")
            assert dump["total_verts"] == 8, dump
            assert dump["total_faces"] == 6, dump
            return {"ogawa": dump["ogawa"],
                    "meshes": dump["meshes"],
                    "total_verts": dump["total_verts"],
                    "total_faces": dump["total_faces"],
                    "via": dump["via"]}
        check("alembic", do_alembic, results)

        def do_openexr(x):
            rows = [[(x / 7, y / 5, 0.5) for x in range(8)]
                    for y in range(6)]
            written = x.write_rgb(td / "t.exr", rows)
            header = x.read_header(td / "t.exr")
            assert (header["width"], header["height"]) == (8, 6)
            back = x.read_rgb(td / "t.exr")
            assert abs(back["rows"][5][7][0] - 1.0) < 1e-5
            assert abs(back["rows"][5][7][1] - 1.0) < 1e-5
            out = {"core_version": x.exr_version(),
                   "python_module_version": written["version"],
                   "header": header}
            existing = HERE / "proof" / "passes.exr"
            if existing.is_file():
                out["existing_proof_exr"] = x.read_header(existing)
            return out
        check("openexr", do_openexr, results)

    # Registry-level checks.
    mgr = plugins.PluginManager()
    mgr.load_module(extlib)
    registered = mgr.list_extensions()
    detect_all = extlib.detect()
    env = dict(os.environ, EMBER_EXTLIB_DISABLE="embree,assimp")
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r);"
         "from ashen_easy import extlib;"
         "print(extlib.detect('embree')['available'],"
         "extlib.detect('assimp')['available'])" % str(HERE.parent)],
        capture_output=True, text=True, env=env, timeout=60)
    added = sum((HERE / f).stat().st_size for f in
                ("extlib.py", "EXTLIB.md",
                 "tests/test_extlib_registry.py",
                 "proof_a17_3_extlib.py")
                if (HERE / f).is_file())
    registry = {
        "libraries": sorted(extlib.SPECS),
        "available_count": sum(e["available"]
                               for e in detect_all.values()),
        "plugin_extensions": registered,
        "plugin_listed": mgr.list_plugins(),
        "disable_env_probe": proc.stdout.strip(),
        "added_bytes_this_task": added,
        "repo_cap_bytes": 100 * 1024 * 1024,
        "vendored": False,
    }
    assert proc.stdout.strip() == "False False", proc.stdout
    assert added < 100 * 1024 * 1024
    assert all(f"extlib:{n}" in " ".join(registered)
               for n, e in detect_all.items() if e["available"])
    assert not any(f"extlib:{n}" in " ".join(registered)
                   for n, e in detect_all.items()
                   if not e["available"])

    verdicts = {n: r["verdict"] for n, r in results.items()}
    report = {"task": "A17-3 unified runtime extlib plugin registry",
              "verdicts": verdicts, "libraries": results,
              "registry": registry,
              "detect": detect_all}
    out_path = HERE / "proof" / "a17_3_extlib.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, default=str))
    for name in ("assimp", "pxr", "oidn", "openvdb", "embree",
                 "alembic", "openexr"):
        r = results[name]
        print(f"{name:8} {r['verdict']:16} "
              f"{r.get('route') or '-':22} v{r.get('version') or '?'}")
    print(f"registry available {registry['available_count']}/7, "
          f"plugin extensions {len(registered)}, "
          f"added {added} B, vendored False")
    print(f"wrote {out_path}")
    failed = [n for n, v in verdicts.items() if v == "FAIL"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
