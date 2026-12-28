"""Benchmark: liquid FLIP/SPH depth features vs baselines.

Times solver configurations (Rust plain FLIP/SPH vs Python depth
features), surface reconstruction (density vs SDF, resolutions),
secondaries, reseed and state save/load.  Writes
proof/liquid_depth_benchmark.json.  Run: python benchmark_liquid_depth.py
"""
import json
import os
import resource
import tempfile
import time
from pathlib import Path

from liquid import Liquid, dam_break
from liquid_surface import FoamSpray, surface_mesh

HERE = Path(__file__).parent
DAM = dict(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))
FRAMES = 12


def timed(label, fn, results):
    start = time.perf_counter()
    detail = fn()
    seconds = time.perf_counter() - start
    results[label] = {"seconds": seconds, **(detail or {})}
    print(f"{label:44s} {seconds:7.2f}s  {detail or ''}")
    return seconds


def run_dam(**kw):
    def go():
        sim = dam_break(**{**DAM, **kw})
        for _ in range(FRAMES):
            sim.step(1 / 24)
        s = sim.stats()
        return {"particles": len(sim),
                "ms_per_frame": None,  # filled by caller timing
                "max_speed": round(s.max_speed, 2),
                "kinetic_energy": round(s.kinetic_energy, 1)}
    return go


def main():
    results = {"frames_per_run": FRAMES, "dam": DAM}
    for label, kw in [
            ("flip_rust_default", {}),
            ("flip_pic_python", {"transfer": "pic"}),
            ("flip_apic_python", {"transfer": "apic"}),
            ("flip_viscosity_0.02_python",
             {"transfer": "pic", "flip_viscosity": 0.02}),
            ("flip_tension_0.1_python", {"surface_tension": 0.1}),
            ("sph_rust_default", {"method": "sph"}),
            ("sph_tension_0.5_python",
             {"method": "sph", "surface_tension": 0.5})]:
        seconds = timed(label, run_dam(**kw), results)
        results[label]["ms_per_frame"] = round(
            1000 * seconds / FRAMES, 1)

    # larger FLIP grid, Rust vs APIC
    big = dict(size=(2.0, 1.0, 1.2), resolution=(40, 20, 24))
    for label, kw in [("flip_rust_big", {}),
                      ("flip_apic_big_python", {"transfer": "apic"})]:
        def go(kw=kw):
            sim = dam_break(**{**big, **kw})
            for _ in range(6):
                sim.step(1 / 24)
            return {"particles": len(sim)}
        seconds = timed(label, go, results)
        results[label]["ms_per_frame"] = round(1000 * seconds / 6, 1)

    # surface reconstruction
    sim = dam_break(**DAM)
    for _ in range(12):
        sim.step(1 / 24)
    for method in ("density", "sdf"):
        for res in ((24, 12, 18), (48, 24, 36), (72, 36, 54)):
            def go(method=method, res=res):
                mesh = surface_mesh(sim, method=method, resolution=res,
                                    velocities=True)
                return {"faces": len(mesh.faces),
                        "volume": round(mesh.volume(), 4),
                        "watertight": mesh.is_watertight()}
            timed(f"surface_{method}_{res[0]}x{res[1]}x{res[2]}",
                  go, results)
    timed("surface_sdf_taubin8", lambda: {
        "faces": len(surface_mesh(sim, method="sdf",
                                  taubin=8).faces)}, results)

    # secondaries spawn+step
    def secondaries():
        s = dam_break(**DAM)
        foam = FoamSpray()
        for _ in range(FRAMES):
            s.step(1 / 24)
            foam.spawn_from(s, 1 / 24)
            foam.step(1 / 24, s)
        return foam.stats()
    timed("foam_spray_bubble_spawn_step_12f", secondaries, results)

    def reseed():
        s = dam_break(**DAM)
        for _ in range(12):
            s.step(1 / 24)
        added, removed = s.reseed()
        return {"added": added, "removed": removed,
                "particles": len(s)}
    timed("reseed_after_12f (incl sim)", reseed, results)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.npz"
        timed("state_save", lambda: {
            "bytes": os.path.getsize(sim.save_state(path))}, results)
        timed("state_load", lambda: {
            "particles": len(Liquid.load_state(path))}, results)
        cache = Path(tmp) / "cache"
        timed("bake_cache_4f_with_sdf_surface", lambda: {
            "frames": len(sim.bake_to_cache(
                cache, 0.25, fps=12, surface=True,
                surface_method="sdf")["frames"])}, results)

    results["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    out = HERE / "proof" / "liquid_depth_benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"peak RSS {results['peak_rss_mb']} MB; wrote {out}")


if __name__ == "__main__":
    main()
