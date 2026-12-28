"""Wave28 A18-4 proof: fused dirty-tile incremental vs wave27, same
scene (wave16 4K scene, static camera, sphere+torus move), same
24 frames, same shadow/crf/x264 params unless a profile says so.

Legs:
  micro            interleaved old composite+convert vs new update
  e2e <profile> <out.mp4>   one run (subprocess sets LP_NUM_THREADS)
  all              ABBA e2e (3+3) + micro -> proof/wave28_incr.json

Profiles: wave27_incr (baseline, LP3), wave28_incr (LP3, fused,
queue2), wave28_lp2_x264t3, wave28_shadow64, wave28_queue1.
Realtime 4K60 NOT claimed unless wall <=16.667 ms/frame.
"""
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORK = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(FORK / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE))
PROOF = HERE / "proof"
FAST_X264 = ("sliced-threads=1:rc-lookahead=0:bframes=0:subme=0:ref=1:"
             "me=dia:trellis=0:aq-mode=0:mbtree=0")
FRAMES = 24

PROFILES = {
    # wave27 baseline exactly as proof_wave27_final_gaps wave27_incr
    "wave27_incr": dict(kind="wave27", lp="3", shadow=128, crf=28,
                        x264_threads=2, queue=1),
    "wave28_incr": dict(kind="wave28", lp="3", shadow=128, crf=28,
                        x264_threads=2, queue=2),
    "wave28_queue1": dict(kind="wave28", lp="3", shadow=128, crf=28,
                          x264_threads=2, queue=1),
    "wave28_lp2_x264t3": dict(kind="wave28", lp="2", shadow=128, crf=28,
                              x264_threads=3, queue=2),
    "wave28_shadow64": dict(kind="wave28", lp="3", shadow=64, crf=28,
                            x264_threads=2, queue=2),
}


def _scene_cam():
    from proof_wave27_final_gaps import _scene_cam as sc
    return sc()


def e2e_run(profile, out, frames=FRAMES):
    import queue
    import threading

    import numpy as np
    from ashen_easy import encoder_pipe as ep
    from ashen_easy import wave26_4k60 as w26
    from ashen_easy.wave16_4k import _core_renderer
    from ashen_easy.wave27_final_gaps import upscale_tile_composite
    from ashen_easy.wave28_incr import IncrementalFrame
    cfg = PROFILES[profile]
    scene, cam_at = _scene_cam()
    os.environ["ASHEN_FRAME_CACHE"] = "0"
    render_ms, update_ms, writer_ms, tile_stats = [], [], [], []
    q = queue.Queue(maxsize=cfg["queue"])
    errors = []

    def writer():
        try:
            with ep.FfmpegPipe(
                    out, 3840, 2160, fps=60, crf=cfg["crf"],
                    preset="ultrafast", tune="zerolatency",
                    threads=cfg["x264_threads"], input_pix_fmt="yuv420p",
                    x264_params=FAST_X264, faststart=False) as pipe:
                while True:
                    f = q.get()
                    if f is None:
                        break
                    t0 = time.perf_counter()
                    if cfg["kind"] == "wave27":
                        f = w26.rgb24_to_yuv420p(f, threads=1,
                                                 as_array=True)
                    pipe.write_frame(f)
                    writer_ms.append((time.perf_counter() - t0) * 1000)
        except Exception as exc:
            errors.append(repr(exc))

    th = threading.Thread(target=writer, daemon=True)
    with _core_renderer(1920, 1080, 1, cfg["shadow"]) as r2k, \
            _core_renderer(3840, 2160, 1, cfg["shadow"]) as r4k:
        device = {k: str(v) for k, v in r4k.device.items()}
        r4k.render(scene, cam_at(0, frames))
        r2k.render(scene, cam_at(0, frames))
        th.start()
        t_wall = time.perf_counter()
        t0 = time.perf_counter()
        prev = r4k.render(scene, cam_at(0, frames))
        keyframe_ms = (time.perf_counter() - t0) * 1000
        if cfg["kind"] == "wave28":
            inc = IncrementalFrame(3840, 2160, threshold=6, threads=1)
            q.put(inc.keyframe(prev))
        else:
            q.put(prev)
        last_rgb = prev
        for i in range(1, frames):
            t0 = time.perf_counter()
            half = r2k.render(scene, cam_at(i, frames))
            render_ms.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            if cfg["kind"] == "wave28":
                yuv, st = inc.update(half)
                last_rgb = inc.rgb
                q.put(yuv)
            else:
                cur, st = upscale_tile_composite(prev, half,
                                                 threshold=6, threads=1)
                last_rgb = cur
                q.put(cur)
                prev = cur
            update_ms.append((time.perf_counter() - t0) * 1000)
            tile_stats.append(st)
        q.put(None)
        th.join()
        wall = time.perf_counter() - t_wall
        if errors:
            raise RuntimeError(f"writer failed: {errors}")
        native_last = r4k.render(scene, cam_at(frames - 1, frames))
        mse = float(((last_rgb.astype(float)
                      - native_last.astype(float)) ** 2).mean())
    probe = ep.probe_video(out, count_frames=True)
    wall_ms = wall * 1000 / frames
    return {
        "profile": profile, "config": cfg, "frames": frames,
        "out": Path(out).name, "device": device,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "keyframe_render_ms": round(keyframe_ms, 1),
        "half_render_ms_median": round(statistics.median(render_ms), 1),
        "update_ms_median": round(statistics.median(update_ms), 2),
        "writer_ms_median": round(statistics.median(writer_ms), 1),
        "tile_changed_frac_mean": round(
            statistics.mean(s["changed_frac"] for s in tile_stats), 4),
        "psnr_vs_native_last_db": round(
            10 * math.log10(255 ** 2 / mse), 2) if mse else None,
        "wall_s": round(wall, 3),
        "wall_ms_per_frame": round(wall_ms, 1),
        "wall_fps": round(1000 / wall_ms, 3),
        "probe": {k: probe.get(k) for k in
                  ("width", "height", "nb_frames", "fps", "codec")},
        "file_bytes": Path(out).stat().st_size,
        "verdict": w26.verdict(wall_ms),
    }


def micro_leg(repeats=9):
    """Interleaved ABBA: wave27 composite+convert vs wave28 update,
    same synthetic 4K frame pair (~12% dirty tiles), 1 thread each."""
    import numpy as np
    from ashen_easy import wave26_4k60 as w26
    from ashen_easy.wave27_final_gaps import upscale_tile_composite
    from ashen_easy.wave28_incr import IncrementalFrame, rust_available
    W, H = 3840, 2160
    yy, xx = np.mgrid[0:H, 0:W]
    prev = np.stack([xx * 255 // W, yy * 255 // H,
                     (xx + yy) * 255 // (W + H)], -1).astype(np.uint8)
    prev[400:1200, 800:2000] = [200, 60, 40]
    half = np.ascontiguousarray(
        prev.reshape(H // 2, 2, W // 2, 2, 3).mean(axis=(1, 3))
        .astype(np.uint8))
    half2 = half.copy()
    half2[200:600, 400:1000] = [40, 60, 220]
    half2[210:590, 410:990] = [220, 180, 40]
    inc = IncrementalFrame(W, H, threshold=6, threads=1)
    yuv0 = inc.keyframe(prev)
    yuv, st = inc.update(half2)
    ref = w26.rgb24_to_yuv420p(inc.rgb, threads=1, as_array=True)
    checks = {
        "rust": rust_available(),
        "keyframe_yuv_maxdiff_vs_wave26": int(np.abs(
            np.frombuffer(yuv0, np.uint8).astype(int)
            - w26.rgb24_to_yuv420p(prev, threads=1, as_array=True)
            .astype(int)).max()),
        "update_yuv_maxdiff_vs_wave26_full": int(np.abs(
            np.frombuffer(yuv, np.uint8).astype(int)
            - ref.astype(int)).max()),
        "unchanged_corner_identical": bool(
            (inc.rgb[:300, :600] == prev[:300, :600]).all()),
        "changed_frac": st["changed_frac"],
    }
    toggle = [half, half2]
    state = {"k": 0}

    def old():
        out, _ = upscale_tile_composite(prev, half2, threshold=6,
                                        threads=1)
        return w26.rgb24_to_yuv420p(out, threads=1, as_array=True)

    def new():
        state["k"] ^= 1
        return inc.update(toggle[state["k"]])

    old(); new()  # warm
    times = {"old": [], "new": []}
    for rep in range(repeats):
        order = [("old", old), ("new", new)] if rep % 2 == 0 \
            else [("new", new), ("old", old)]
        for name, fn in order:
            t0 = time.perf_counter()
            fn()
            times[name].append((time.perf_counter() - t0) * 1000)
    out = {"checks": checks, "repeats": repeats,
           "note": "old = composite (alloc+memcpy+avg decision) + "
                   "full rgb->yuv; new = fused in-place update incl. "
                   "12.4MB YUV bytes copy for writer handoff"}
    for name, xs in times.items():
        out[name] = {"median_ms": round(statistics.median(xs), 2),
                     "min_ms": round(min(xs), 2),
                     "runs_ms": [round(x, 1) for x in xs]}
    out["speedup_median"] = round(
        out["old"]["median_ms"] / out["new"]["median_ms"], 2)
    return out


def _run_sub(profile):
    dest = PROOF / f"wave28_incr_e2e_{profile}.mp4"
    env = dict(os.environ, LP_NUM_THREADS=PROFILES[profile]["lp"],
               PYTHONPATH=os.pathsep.join([
                   str(Path.home() / ".local/lib/python3.12"
                       "/site-packages"), str(HERE.parent),
                   str(FORK / "Ashen Core" / "src")]),
               PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run(
        ["xvfb-run", "-a", sys.executable, str(Path(__file__)),
         "e2e", profile, str(dest)],
        env=env, capture_output=True, text=True, cwd=str(FORK),
        timeout=900)
    line = [ln for ln in out.stdout.splitlines()
            if ln.startswith("E2E_JSON ")]
    if not line:
        return {"profile": profile,
                "error": out.stdout[-500:] + out.stderr[-1500:]}
    return json.loads(line[-1][9:])


def all_leg():
    micro = micro_leg()
    print("micro", micro["old"]["median_ms"], "->",
          micro["new"]["median_ms"], "ms", flush=True)
    order = ["wave27_incr", "wave28_incr", "wave28_incr",
             "wave27_incr", "wave27_incr", "wave28_incr"]
    runs = []
    for profile in order:
        r = _run_sub(profile)
        runs.append(r)
        print(profile, r.get("wall_fps"), r.get("wall_ms_per_frame"),
              "ms", flush=True)
    by = {}
    for r in runs:
        if "wall_fps" in r:
            by.setdefault(r["profile"], []).append(r)
    summary = {}
    for p, rs in by.items():
        summary[p] = {
            "wall_fps_median": round(statistics.median(
                [r["wall_fps"] for r in rs]), 3),
            "wall_ms_median": round(statistics.median(
                [r["wall_ms_per_frame"] for r in rs]), 1),
            "half_render_ms_median": round(statistics.median(
                [r["half_render_ms_median"] for r in rs]), 1),
            "update_ms_median": round(statistics.median(
                [r["update_ms_median"] for r in rs]), 2),
            "writer_ms_median": round(statistics.median(
                [r["writer_ms_median"] for r in rs]), 1),
            "psnr_vs_native_last_db": rs[0]["psnr_vs_native_last_db"],
            "tile_changed_frac_mean": rs[0]["tile_changed_frac_mean"],
        }
    best = summary.get("wave28_incr", {})
    result = {
        "wave": 28, "area": "A18-4 realtime/incremental render",
        "scene": "wave16 4K scene, static camera, sphere+torus move, "
                 f"{FRAMES} frames (wave27 proof used 12; both "
                 "profiles rerun here at 24, same session ABBA)",
        "wave27_recorded_12f": {"wall_fps_median": 4.419,
                                "wall_ms_median": 226.4},
        "micro": micro, "runs": runs, "summary_median": summary,
        "speedup_wall_median": round(
            summary["wave27_incr"]["wall_ms_median"]
            / summary["wave28_incr"]["wall_ms_median"], 3)
        if len(summary) == 2 else None,
        "realtime_60fps": bool(best and best["wall_ms_median"] <= 16.667),
        "loadavg": list(os.getloadavg()),
        "honest": "llvmpipe CPU raster + CPU x264, no GPU (/dev/dri "
                  "absent); moving regions half-res-soft, static "
                  "camera only; 60fps container only unless "
                  "wall_ms_median <= 16.667",
        "all_checks_pass": bool(
            len(by) == 2
            and all(r["probe"]["nb_frames"] == FRAMES
                    and r["probe"]["width"] == 3840
                    for rs in by.values() for r in rs)
            and micro["checks"]["update_yuv_maxdiff_vs_wave26_full"] == 0
            and micro["checks"]["unchanged_corner_identical"]),
    }
    (PROOF / "wave28_incr.json").write_text(
        json.dumps(result, indent=1, default=str))
    print("all", result["all_checks_pass"], summary)
    return result


if __name__ == "__main__":
    leg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if leg == "e2e":
        print("E2E_JSON " + json.dumps(e2e_run(sys.argv[2], sys.argv[3])))
    elif leg == "micro":
        print(json.dumps(micro_leg(), indent=1))
    elif leg == "one":
        r = _run_sub(sys.argv[2])
        print(json.dumps(r, indent=1, default=str))
    else:
        all_leg()
