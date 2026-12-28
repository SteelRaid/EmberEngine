"""Light-probe benchmark: bake cost vs query cost (the Eevee payoff).

Scalar per-point queries vs vectorised batch, reflection sampling,
GGX prefilter cost, grid-size scaling. Prints JSON; no files written.
Run: python benchmark_lightprobes.py
"""
import json
import time

import numpy as np

from lightprobes import ProbeGrid, ReflectionProbe, bake_scene_grid
from pathtrace import Material, Plane, Scene, Sphere


def bench(fn, repeats=3):
    best = min(_time(fn) for _ in range(repeats))
    return best


def _time(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def cornell():
    return Scene(
        spheres=[Sphere((0, 0, 2.6), 0.5,
                        Material("#ffffff", emission=(6.0, 6.0, 6.0))),
                 Sphere((0, 0, 0.6), 0.6, Material("#cccccc"))],
        planes=[Plane((0, 0, 0), (0, 0, 1), Material("#dddddd")),
                Plane((-2, 0, 0), (1, 0, 0), Material("#cc2222")),
                Plane((2, 0, 0), (-1, 0, 0), Material("#22cc44"))],
        sun_power=0)


def main():
    out = {}
    scene = cornell()
    for label, kwargs in (("bake_5x5x3_plain", {}),
                          ("bake_5x5x3_visibility", {"visibility": True})):
        t0 = time.perf_counter()
        grid = bake_scene_grid(scene, ((-1.8, -1.8, 0.2), (1.8, 1.8, 2.2)),
                               resolution=(5, 5, 3), samples=128,
                               bounces=2, seed=7, **kwargs)
        out[label] = {"seconds": round(time.perf_counter() - t0, 3),
                      "stats": grid.stats()}
    grid.fill_invalid()

    rng = np.random.default_rng(0)
    for n in (1_000, 20_000, 200_000):
        pts = rng.uniform([-1.8, -1.8, 0.2], [1.8, 1.8, 2.2], (n, 3))
        nrm = np.tile([0.0, 0, 1], (n, 1))
        batch_s = bench(lambda: grid.irradiance_batch(pts, nrm))
        entry = {"batch_us_per_point": round(batch_s / n * 1e6, 3),
                 "batch_points_per_second": int(n / batch_s)}
        if n <= 20_000:
            scalar_s = bench(
                lambda: [grid.irradiance(p, (0, 0, 1)) for p in pts[:2000]],
                repeats=1)
            entry["scalar_us_per_point"] = round(scalar_s / 2000 * 1e6, 1)
            entry["batch_speedup_vs_scalar"] = round(
                (scalar_s / 2000) / (batch_s / n), 1)
        out[f"irradiance_query_{n}"] = entry

    # Grid-size scaling: query cost should be ~flat (8 corners always).
    for res in ((3, 3, 3), (9, 9, 7), (17, 17, 13)):
        g = ProbeGrid.from_function(lambda p, d: (0.5, 0.4, 0.3),
                                    ((-2, -2, 0), (2, 2, 3)), res,
                                    samples=32,
                                    distance_fn=lambda p, d: 3.0)
        pts = rng.uniform([-2, -2, 0], [2, 2, 3], (20_000, 3))
        nrm = np.tile([0.0, 0, 1], (20_000, 1))
        s = bench(lambda: g.irradiance_batch(pts, nrm))
        out[f"grid_{'x'.join(map(str, res))}"] = {
            "probes": g.stats()["probes"],
            "memory_kb": round(g.stats()["memory_bytes"] / 1024, 1),
            "batch_us_per_point": round(s / 20_000 * 1e6, 3)}

    t0 = time.perf_counter()
    refl = ReflectionProbe.capture(scene, center=(0, 0, 1.2), size=32,
                                   bounces=1, seed=3)
    out["reflection_capture_32"] = {
        "seconds": round(time.perf_counter() - t0, 3)}
    t0 = time.perf_counter()
    ggx = refl.prefilter_ggx(samples=128)
    out["ggx_prefilter_32_128samples"] = {
        "seconds": round(time.perf_counter() - t0, 3)}
    dirs = rng.normal(size=(20_000, 3))
    batch_s = bench(lambda: ggx.sample_batch(dirs, 0.4))
    scalar_s = bench(lambda: [ggx.sample(d, 0.4) for d in dirs[:2000]],
                     repeats=1)
    out["reflection_query_20000"] = {
        "batch_us_per_point": round(batch_s / 20_000 * 1e6, 3),
        "scalar_us_per_point": round(scalar_s / 2000 * 1e6, 1),
        "batch_speedup_vs_scalar": round((scalar_s / 2000)
                                         / (batch_s / 20_000), 1)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
