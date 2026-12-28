"""Wave26 Phase5 performance proof: multithreaded CPU shading,
distributed multi-process tiles, dirty-tile + progressive
incremental rendering, honest GPU probe (llvmpipe is not a GPU),
memory/performance benchmarks with exact numbers.

Staged: each stage runs in its own subprocess and writes a partial
JSON, so peak memory is one stage, not the whole proof (the first
monolithic run was OOM-killed under swarm load -- recorded, fixed
by staging, not by shrinking the measurements: shade/incremental
stay 1280x720).

  python3 contrib/ashen_easy/proof_wave26_phase5perf.py
Writes proof/wave26_phase5perf.json + proof/wave26_phase5perf.png
(serial | process-tiled | dirty-tile mask contact sheet).
Exit 1 if parallel shading is not identical to serial to float
rounding, incremental does not match full re-shade, or process4
720p shading is not faster than serial (median, interleaved).
Thread mode is reported exactly as measured, even if <1x (numpy
GIL/bandwidth); process mode is the recommended CPU path.
"""
import argparse
import gc
import json
import math
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import perf_render as perf  # noqa: E402
import pbr_raster as pr  # noqa: E402

OUT = HERE / "proof"
W, H, TILE = 1280, 720, 128


def _save(stage, data):
    OUT.mkdir(exist_ok=True)
    (OUT / f".wave26_phase5perf_{stage}.json").write_text(
        json.dumps(data, indent=2, default=str))


def stage_shade():
    scene, camera = perf.demo_pbr_scene()
    t0 = time.perf_counter()
    g = pr._rasterize(scene._items, camera, W, H)
    raster_ms = (time.perf_counter() - t0) * 1000.0
    ctx = perf._shade_ctx(scene, camera, g, W, H, 1.0, True, 0.0)
    tiles = perf.make_tiles(W, H, TILE)
    configs = [("serial", 1), ("thread", 2), ("thread", 4),
               ("process", 2), ("process", 4)]
    times = {f"{m}{w}": [] for m, w in configs}
    diffs, last, ref = {}, {}, None
    for rep in range(3):
        for mode, workers in (configs if rep % 2 == 0 else configs[::-1]):
            hdr, stats = perf.shade_gbuffer(
                g, ctx, tiles=tiles, workers=workers, mode=mode)
            times[f"{mode}{workers}"].append(stats["wall_ms"])
            last[f"{mode}{workers}"] = stats
            if ref is None:
                ref = hdr
            else:
                diffs[f"{mode}{workers}"] = max(
                    diffs.get(f"{mode}{workers}", 0.0),
                    float(np.abs(hdr - ref).max()))
                del hdr
            gc.collect()
    serial_ms = float(np.median(times["serial1"]))
    shade = {}
    for name, xs in times.items():
        med = float(np.median(xs))
        shade[name] = {"median_ms": round(med, 3),
                       "runs_ms": [round(x, 3) for x in xs],
                       "speedup_vs_serial": round(serial_ms / med, 3),
                       "stats": last[name]}
    # GL tonemap on the reference HDR (labelled software if llvmpipe)
    try:
        _i, first = perf.gl_tonemap(ref)
        _i, gl = perf.gl_tonemap(ref)
        gl["gl_ms_first_call_incl_compile"] = first["gl_ms"]
        t0 = time.perf_counter()
        pr._finish_image(ref, 1.0, "aces", False, 0.55, 1.0)
        gl["cpu_tonemap_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    except Exception as exc:
        gl = {"available": False, "error": repr(exc)}
    _save("shade", {
        "machine": {"cpus": __import__("os").cpu_count(), "width": W,
                    "height": H, "tile": TILE, "repeats": 3},
        "gpu_probe": perf.probe_gpu(),
        "backend_choice": {k: v for k, v in
                           perf.select_backend("gpu").items()
                           if k != "probe"},
        "raster_ms_serial": round(raster_ms, 3),
        "shade": shade,
        "shade_max_abs_diff_vs_serial": diffs,
        "shade_identical_to_float_rounding":
            all(v < 1e-12 for v in diffs.values()),
        "gl_tonemap": gl,
        "memory": {
            "rss_peak_mb": round(perf.rss_mb(), 1),
            "gbuffer_bytes": int(sum(g[k].nbytes
                                     for k in perf._GBUFFER_KEYS)),
            "shadow_bytes": int(ctx["shadow"].nbytes),
            "hdr_bytes": int(ref.nbytes),
            "shared_memory_bytes_process_mode":
                last["process4"]["shared_memory_bytes"],
            "pickle_bytes_gbuffer_naive_pool": len(pickle.dumps(
                {k: g[k] for k in perf._GBUFFER_KEYS})),
            "note": "process tiles read/write shared memory; pickle "
                    "figure is shipping the G-buffer per worker task",
        },
        "scope": perf._TILE_SCOPE,
    })


def stage_mono():
    scene, camera = perf.demo_pbr_scene()
    tiled = perf.render_pbr_tiled(scene, camera, 640, 360, workers=1,
                                  mode="serial", tile=80)
    mono = pr.render(scene, camera, width=640, height=360, ssao=False,
                     ssr=False, bloom=False, transmission=False,
                     contact_shadows=False)
    _save("mono", {
        "size": [640, 360],
        "max_abs_diff_vs_pbr_raster_render_same_scope":
            float(np.abs(mono["passes"]["hdr_pre_bloom"]
                         - tiled["hdr"]).max()),
        "rss_peak_mb": round(perf.rss_mb(), 1)})


def stage_incremental():
    scene, camera = perf.demo_pbr_scene()
    inc = perf.DirtyTileRenderer(W, H, tile=TILE, workers=4,
                                 mode="thread")
    f1 = inc.update(scene, camera)
    scene2, _ = perf.demo_pbr_scene(moved=0.18)
    scene2.env = scene.env
    f2 = inc.update(scene2, camera)
    f3 = inc.update(scene2, camera)
    full = perf.render_pbr_tiled(scene2, camera, W, H, workers=4,
                                 mode="thread", tile=TILE)
    diff = float(np.abs(f2["hdr"] - full["hdr"]).max())
    _save("incremental", {
        "first_frame": f1["stats"], "moved_frame": f2["stats"],
        "no_change_frame": f3["stats"],
        "identical_to_full_reshade_float_rounding": diff < 1e-12,
        "max_abs_diff_vs_full_reshade": diff,
        "full_reshade_shade_ms": full["stats"]["wall_ms"],
        "rss_peak_mb": round(perf.rss_mb(), 1)})
    # contact sheet at 640x360
    s640 = perf.render_pbr_tiled(scene, camera, 640, 360, workers=1,
                                 mode="serial", tile=80)
    p640 = perf.render_pbr_tiled(scene, camera, 640, 360, workers=4,
                                 mode="process", tile=80)
    inc640 = perf.DirtyTileRenderer(640, 360, tile=80, workers=4)
    inc640.update(scene, camera)
    moved = inc640.update(scene2, camera)
    mask = moved["image"].astype(float)
    for t in moved["dirty"]:
        mask[t.y0:t.y1, t.x0] = (255, 40, 40)
        mask[t.y0:t.y1, t.x1 - 1] = (255, 40, 40)
        mask[t.y0, t.x0:t.x1] = (255, 40, 40)
        mask[t.y1 - 1, t.x0:t.x1] = (255, 40, 40)
    from PIL import Image
    Image.fromarray(np.hstack(
        [s640["image"], p640["image"], mask.astype(np.uint8)])
    ).save(OUT / "wave26_phase5perf.png")
    _save("contact", {
        "panels": ["serial 640x360",
                   "process4 640x360 (identical to float rounding)",
                   "moved frame, dirty tiles outlined red"],
        "dirty_tiles_640x360": moved["stats"]["dirty_tiles"],
        "tiles_total_640x360": moved["stats"]["tiles_total"],
        "serial_vs_process_image_identical": bool(
            np.array_equal(s640["image"], p640["image"]))})


def stage_pathtrace():
    import pathtrace as pt
    pw, ph, spp = 192, 108, 8
    scaling, ref = {}, None
    for name, kw in (("rust_threads1", dict(backend="rust", threads=1)),
                     ("rust_threads2", dict(backend="rust", threads=2)),
                     ("rust_threads4", dict(backend="rust", threads=4)),
                     ("python_workers1",
                      dict(backend="python", workers=1)),
                     ("python_workers4",
                      dict(backend="python", workers=4))):
        runs, img = [], None
        for _ in range(1 if name.startswith("python") else 2):
            t0 = time.perf_counter()
            img = pt.render(pt.default_scene(), pt.Camera(), width=pw,
                            height=ph, spp=spp, seed=3, **kw)
            runs.append((time.perf_counter() - t0) * 1000.0)
        px = np.asarray(img.pixels, dtype=np.float64)
        if ref is None:
            ref = px
        scaling[name] = {
            "median_ms": round(float(np.median(runs)), 3),
            "runs_ms": [round(x, 3) for x in runs],
            "backend": img.backend, "threads": img.threads,
            "rays": img.rays,
            "max_abs_diff_vs_rust_threads1":
                float(np.abs(px - ref).max())}
        del img, px
        gc.collect()
    base = scaling["rust_threads1"]["median_ms"]
    for v in scaling.values():
        v["speedup_vs_rust_threads1"] = round(base / v["median_ms"], 3)
    prog_px, prog = perf.progressive_pathtrace(
        pt.default_scene(), pt.Camera(), width=pw, height=ph,
        batch_spp=4, max_spp=64, delta_threshold=0.004, seed=5)
    ref64 = pt.render(pt.default_scene(), pt.Camera(), width=pw,
                      height=ph, spp=64, seed=99, backend="auto")
    ref64_px = np.asarray(ref64.pixels, dtype=np.float64).reshape(
        ph, pw, 3)
    mse = float(((prog_px - ref64_px) ** 2).mean())
    prog["psnr_vs_spp64_reference_db"] = (
        round(10 * math.log10(1.0 / mse), 3) if mse > 0 else None)
    _save("pathtrace", {"size": [pw, ph], "spp": spp,
                        "scaling": scaling, "progressive": prog,
                        "rss_peak_mb": round(perf.rss_mb(), 1)})


STAGES = {"shade": stage_shade, "mono": stage_mono,
          "incremental": stage_incremental,
          "pathtrace": stage_pathtrace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=sorted(STAGES))
    args = ap.parse_args()
    if args.stage:
        STAGES[args.stage]()
        print(f"stage {args.stage} ok rss_peak={perf.rss_mb():.0f}MB")
        return 0
    t0 = time.perf_counter()
    for stage in STAGES:
        print(f"== stage {stage}", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()),
                        "--stage", stage], check=True)
    result, stage_rss = {}, {}
    for stage in STAGES:
        part = json.loads(
            (OUT / f".wave26_phase5perf_{stage}.json").read_text())
        stage_rss[stage] = part.pop(
            "rss_peak_mb", part.get("memory", {}).get("rss_peak_mb"))
        result.update(part)
    result["stage_rss_peak_mb"] = stage_rss
    result["incremental"] = {k: result.pop(k) for k in
                             ("first_frame", "moved_frame",
                              "no_change_frame",
                              "identical_to_full_reshade_float_rounding",
                              "max_abs_diff_vs_full_reshade",
                              "full_reshade_shade_ms")}
    result["contact_sheet"] = json.loads(
        (OUT / ".wave26_phase5perf_contact.json").read_text())
    result["pathtrace"] = {k: result.pop(k)
                           for k in ("size", "spp", "scaling",
                                     "progressive")}
    result["proof_wall_s"] = round(time.perf_counter() - t0, 2)
    result["staged_subprocesses"] = sorted(STAGES)
    for f in OUT.glob(".wave26_phase5perf_*.json"):
        f.unlink()
    (OUT / "wave26_phase5perf.json").write_text(
        json.dumps(result, indent=2, default=str))

    shade = result["shade"]
    print("GPU:", result["gpu_probe"]["verdict"])
    print("backend for prefer=gpu:", result["backend_choice"])
    print(f"raster serial {result['raster_ms_serial']} ms @1280x720")
    for name, v in shade.items():
        print(f"shade {name}: {v['median_ms']} ms "
              f"({v['speedup_vs_serial']}x vs serial) runs={v['runs_ms']}")
    inc = result["incremental"]
    print("incremental moved:", inc["moved_frame"]["dirty_tiles"], "/",
          inc["moved_frame"]["tiles_total"], "tiles,",
          inc["moved_frame"]["total_ms"], "ms total, identical:",
          inc["identical_to_full_reshade_float_rounding"])
    print("gl:", result.get("gl_tonemap"))
    for name, v in result["pathtrace"]["scaling"].items():
        print(f"pathtrace {name}: {v['median_ms']} ms "
              f"({v['speedup_vs_rust_threads1']}x vs rust1)")
    print("progressive:", result["pathtrace"]["progressive"])
    print("memory:", result["memory"])
    ok = (result["shade_identical_to_float_rounding"]
          and inc["identical_to_full_reshade_float_rounding"]
          and shade["process4"]["speedup_vs_serial"] > 1.0
          and result["contact_sheet"]
          ["serial_vs_process_image_identical"])
    print("PROOF", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
