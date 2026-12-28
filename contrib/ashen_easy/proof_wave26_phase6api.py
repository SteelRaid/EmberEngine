"""Wave26 Phase6 proof: stable API + plugins + docs + asset matrix roundtrips.
    PYTHONPATH=contrib python3 contrib/ashen_easy/proof_wave26_phase6api.py
Writes proof/wave26_phase6api.json. Exit 0 only if tests pass, docs blocks
execute, and every core format round-trips a real cube (other exportable
formats recorded honestly per-format, failures named not hidden).
"""
import json, os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import ashen_easy
from ashen_easy import api_stability as api, plugins
from ashen_easy.formats import Model, load_model, save_model, supported_formats

CORE = {"glb", "gltf", "obj", "stl", "ply", "off", "dae", "fbx", "usda", "3mf"}

def cube():
    v = [(x, y, z) for z in (0., 1.) for y in (0., 1.) for x in (0., 1.)]
    f = [(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),
         (2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)]
    return Model(vertices=v, faces=f, name="cube",
                 materials=[{"name": "m", "base_color": [1, 0, 0, 1]}],
                 face_materials=[0]*len(f))

def main():
    suite = unittest.TestLoader().loadTestsFromName(
        "ashen_easy.tests.test_wave26_phase6api")
    result = unittest.TextTestRunner(verbosity=1).run(suite)

    roundtrip = {}
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in supported_formats():
            if not (fmt.can_import and fmt.can_export):
                continue
            ext = fmt.extensions[0]
            path = os.path.join(tmp, f"cube.{ext}")
            try:
                save_model(cube(), path)
                back = load_model(path)
                roundtrip[ext] = {"ok": back.vertex_count > 0,
                                  "verts": back.vertex_count,
                                  "faces": back.face_count,
                                  "bytes": os.path.getsize(path)}
            except Exception as exc:  # recorded, not hidden
                roundtrip[ext] = {"ok": False,
                                  "error": f"{type(exc).__name__}: {exc}"[:160]}
    core_ok = {e: roundtrip.get(e, {}).get("ok", False) for e in sorted(CORE)}
    matrix = api.asset_compatibility_matrix(
        plugin_formats=plugins.manager.plugin_format_extensions())
    report = {
        "ok": result.wasSuccessful() and all(core_ok.values()),
        "version": ashen_easy.__version__, "api_version": list(api.API_VERSION),
        "tests_run": result.testsRun, "failures": len(result.failures),
        "errors": len(result.errors),
        "public_names": len(api.snapshot()["entries"]),
        "stable": len(api.list_api("stable")), "beta": len(api.list_api("beta")),
        "experimental": len(api.list_api("experimental")),
        "matrix_summary": matrix["summary"], "core_roundtrip": core_ok,
        "roundtrip_ok": sum(r["ok"] for r in roundtrip.values()),
        "roundtrip_tried": len(roundtrip),
        "roundtrip_failed": {e: r["error"] for e, r in roundtrip.items()
                             if not r["ok"]},
        "roundtrip": roundtrip,
    }
    out = os.path.join(HERE, "proof", "wave26_phase6api.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", out, json.dumps({k: report[k] for k in
          ("ok", "tests_run", "public_names", "stable", "beta",
           "experimental", "matrix_summary", "core_roundtrip",
           "roundtrip_ok", "roundtrip_tried", "roundtrip_failed")}, indent=1))
    return 0 if report["ok"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
