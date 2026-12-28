"""Wave8 proof: USD hierarchy/time-samples/variants + Alembic Ogawa subset.

Ground truth is hand-computed (nested translate/rotate/scale, linear
time-sample interpolation, variant override, Ogawa changed-index mapping)
and the same animated quad is checked in both formats.  Writes
proof/wave8_usd_abc.json + .usda + .abc.  Run: python proof_wave8_usd_abc.py
"""
import json
from pathlib import Path

from usd_abc import build_usda, parse_usda, read_abc, write_abc

HERE = Path(__file__).parent
PROOF = HERE / "proof"


def close(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def main():
    PROOF.mkdir(exist_ok=True)
    checks = {}
    spec = {"name": "World", "type": "Xform", "translate": (10, 0, 0),
            "children": [{"name": "Rig", "type": "Xform",
                          "rotateXYZ": (0, 0, 90),
                          "children": [{
                              "name": "Hero", "type": "Mesh",
                              "points": [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                              "counts": [3], "indices": [0, 1, 2],
                              "time_samples": {"points": {
                                  1: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                                  25: [(0, 0, 0), (3, 0, 0), (0, 1, 0)]}},
                              "variants": {"look": "small"},
                              "variant_sets": {"look": {
                                  "small": {},
                                  "big": {"time_samples": {"points": {
                                      1: [(0, 0, 0), (9, 0, 0),
                                          (0, 1, 0)]}}},
                                  "hidden": {"visibility": "invisible"}}}}]}]}
    usda = build_usda(spec, {"defaultPrim": "/World", "startTimeCode": 1,
                             "endTimeCode": 25, "upAxis": "Y"})
    (PROOF / "wave8_usd_abc.usda").write_text(usda)
    stage = parse_usda(usda)
    v1 = stage.evaluate(time=1)[0]["vertices"]
    v13 = stage.evaluate(time=13)[0]["vertices"]
    vbig = stage.evaluate(time=1, variants={"Hero": {"look": "big"}})[0]
    vhid = stage.evaluate(time=1, variants={"Hero": {"look": "hidden"}})[0]
    checks["usd_hierarchy_rotate_translate"] = \
        close(v1[1], (10, 1, 0)) and close(v1[2], (9, 0, 0))
    checks["usd_time_sample_midpoint"] = close(v13[1], (10, 2, 0))
    checks["usd_time_sample_clamp"] = \
        close(stage.evaluate(time=999)[0]["vertices"][1], (10, 3, 0))
    checks["usd_variant_big"] = close(vbig["vertices"][1], (10, 9, 0))
    checks["usd_variant_hidden_reported"] = vhid["visible"] is False

    def quad(w):
        return [(0, 0, 0), (w, 0, 0), (0, 1, 0), (w, 1, 0)]

    objects = [{"name": "Hero",
                "metadata": {"schema": "AbcGeom_PolyMesh_v1"},
                "properties": [{"name": ".geom", "kind": "compound",
                                "children": [
                                    {"name": "P", "kind": "array",
                                     "pod": "float32", "extent": 3,
                                     "time_sampling_index": 0,
                                     "samples": [quad(1), quad(2)]},
                                    {"name": "faceIndices", "kind": "array",
                                     "pod": "int32",
                                     "samples": [[0, 1, 3, 2]]},
                                    {"name": "faceCounts", "kind": "array",
                                     "pod": "int32", "samples": [[4]]},
                                    {"name": "gain", "kind": "scalar",
                                     "pod": "float64",
                                     "next_sample_index": 3,
                                     "samples": [2.5]}]}],
                "children": [{"name": "Child", "properties": []}]}]
    data = write_abc(PROOF / "wave8_usd_abc.abc", objects,
                     metadata={"_ai_Application": "ashen-wave8"},
                     time_samplings=[{"samples": [0.0, 1.0],
                                      "time_per_cycle": 1.0}])
    arc = read_abc(PROOF / "wave8_usd_abc.abc")
    m0, m1 = arc.mesh_at(0.0), arc.mesh_at(1.0)
    geom = arc.get("/Hero").properties.child(".geom")
    checks["abc_ogawa_header"] = data[:5] == b"Ogawa" and data[5] == 0xFF
    checks["abc_hierarchy"] = arc.objects() == ["/", "/Hero", "/Hero/Child"]
    checks["abc_mesh_samples"] = m0["vertices"][1] == (1.0, 0.0, 0.0) \
        and m1["vertices"][1] == (2.0, 0.0, 0.0) \
        and m0["faces"] == [(0, 1, 3), (0, 3, 2)]
    checks["abc_constant_scalar"] = \
        [geom.child("gain").sample(i) for i in range(3)] == [2.5] * 3
    checks["abc_time_samplings"] = \
        arc.time_samplings[0]["samples"] == [0.0, 1.0]

    assert all(checks.values()), checks
    report = {"wave": 8, "checks": checks, "passed": sum(checks.values()),
              "total": len(checks),
              "usd_prims": [p.path for p in stage.prims()],
              "usd_vertices_t1": v1, "usd_vertices_t13": v13,
              "abc_objects": arc.objects(), "abc_bytes": len(data),
              "abc_vertices_t0": m0["vertices"],
              "abc_vertices_t1": m1["vertices"],
              "limits": ["USDA text only; USDC needs pxr",
                         "Ogawa subset; HDF5 .abc refused",
                         "sample hash prefixes zeroed; C++ SDK interop "
                         "unverified (no alembic/pxr installed)"]}
    (PROOF / "wave8_usd_abc.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("checks", "passed", "total", "abc_bytes")}, indent=1))


if __name__ == "__main__":
    main()
