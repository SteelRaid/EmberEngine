"""Benchmark: displacement / microdisplacement (displacement.py).

Median-of-3 wall times on this machine for: adaptive displacement at
three world tolerances, microdisplacement at three dicing rates
(near + far camera), uniform Simple subdivision displaced to the
same tolerance (the face-count baseline adaptive must beat),
tangent-space vector displacement, and independent error measuring.
Also reports peak Python allocation (tracemalloc) for one
microdisplace run.  Writes proof/microdisplacement_benchmark.json.
Run from contrib/ashen_easy/: python benchmark_microdisplacement.py
"""
import json
import math
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from ashen_easy.displacement import (  # noqa: E402
    adaptive_displace_report, displace, measure_heightfield_error,
    microdisplace_report, vector_displace,
)
from ashen_easy.mesh_ops import subdivide  # noqa: E402
from ashen_easy.scene_graph import plane_mesh, sphere_mesh  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BUMP = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))  # noqa: E731
EXACT = lambda x, y: 0.8 * math.exp(-8 * (x * x + y * y))  # noqa: E731
PLANE = plane_mesh("Ground", size=(4, 4))
REPEATS = 3


def timed(fn):
    """Median seconds over REPEATS runs + the last result."""
    times, result = [], None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def main():
    PROOF.mkdir(exist_ok=True)
    rows = []

    for tol in (0.02, 0.005, 0.001):
        secs, (out, rep) = timed(lambda tol=tol: adaptive_displace_report(
            PLANE, BUMP, scale=0.8, tolerance=tol))
        err = measure_heightfield_error(out, EXACT, samples=8)
        rows.append({"case": f"adaptive tol={tol}", "seconds": secs,
                     "faces": rep["output_faces"],
                     "true_max_error": err["max"],
                     "capped": rep["capped"]})

    for label, cam in (("near", (0, -3, 2.5)), ("far", (0, -20, 12))):
        for rate in (4.0, 1.0, 0.5):
            secs, (out, rep) = timed(
                lambda cam=cam, rate=rate: microdisplace_report(
                    PLANE, BUMP, camera=cam, scale=0.8, dicing_rate=rate))
            err = measure_heightfield_error(out, EXACT, samples=8)
            rows.append({"case": f"micro {label} dicing={rate}px",
                         "seconds": secs, "faces": rep["output_faces"],
                         "true_max_error": err["max"],
                         "tol_at_look_at": rep["tolerance_at_look_at"],
                         "edge_px_median": rep["edge_px"]["median"],
                         "capped": rep["capped"]})

    def uniform():
        base, level = PLANE, 0
        while level < 7:
            level += 1
            base = subdivide(base, levels=1, mode="simple")
            dense = displace(base, BUMP, scale=0.8)
            if measure_heightfield_error(
                    dense, EXACT, samples=2)["max"] <= 0.005:
                return dense, level
        return dense, level

    secs, (dense, level) = timed(uniform)
    rows.append({"case": f"uniform simple L{level} to tol=0.005",
                 "seconds": secs, "faces": len(dense.faces),
                 "true_max_error": measure_heightfield_error(
                     dense, EXACT, samples=8)["max"]})

    ball = sphere_mesh("Ball", radius=1.0, segments=48, rings=32)
    secs, out = timed(lambda: vector_displace(
        ball, lambda x, y, z, u, v: (0.05 * math.sin(6 * v * math.pi),
                                     0.0, 0.05 * math.sin(4 * x)),
        space="tangent"))
    rows.append({"case": "vector_displace tangent sphere 48x32",
                 "seconds": secs, "faces": len(out.faces)})

    tracemalloc.start()
    _out, rep = microdisplace_report(
        PLANE, BUMP, camera=(0, -3, 2.5), scale=0.8, dicing_rate=1.0)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    adaptive_faces = next(r["faces"] for r in rows
                          if r["case"] == "adaptive tol=0.005")
    report = {
        "repeats_median_of": REPEATS,
        "rows": rows,
        "adaptive_vs_uniform_face_saving_x":
            round(len(dense.faces) / adaptive_faces, 2),
        "micro_near_peak_python_bytes": peak,
        "micro_near_faces": rep["output_faces"],
    }
    (PROOF / "microdisplacement_benchmark.json").write_text(
        json.dumps(report, indent=2))
    for r in rows:
        print(f"{r['case']:42s} {r['seconds'] * 1000:8.1f} ms  "
              f"faces={r['faces']:6d}"
              + (f"  true_err={r['true_max_error']:.5f}"
                 if "true_max_error" in r else ""))
    print(f"adaptive vs uniform face saving: "
          f"{report['adaptive_vs_uniform_face_saving_x']}x")
    print(f"micro near peak python alloc: {peak / 1e6:.2f} MB "
          f"({rep['output_faces']} faces)")


if __name__ == "__main__":
    main()
