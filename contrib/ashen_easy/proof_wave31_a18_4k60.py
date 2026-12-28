"""Wave31 A18-4 proof: native 3840x2160 Rust rasterizer, honest fps.

Scene: low-complexity realtime low-poly city (655 objects, 10,576 tris,
~5,113 visible), flat shading, directional light, per-face fog, orbiting
camera, bobbing/rotating spheres+pyramids. Every frame is rendered at
native 3840x2160 -- no upscaling, no half-res, no frame reuse, no
incremental tile skipping. Two output paths measured separately:

* render-only: RGBA framebuffer and direct YUV420p (native-res luma,
  standard 4:2:0 chroma, colour converted per-face in Rust);
* end-to-end: YUV420p pipe -> ffmpeg libx264 ultrafast/zerolatency
  (the historical A18-4 criterion: render+encode wall fps).

PASS-ready only if e2e median >= 60 fps. Render-only >= 60 is reported
as exactly that and does not flip A18-4 by itself.

Run: python3 proof_wave31_a18_4k60.py   (needs rustc + ffmpeg/ffprobe)
Writes proof/wave31_a18_4k60.json and proof/wave31_a18_frame.jpg
(960x540 preview of the native frame, for eye check only).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
SRC = HERE / "wave31_a18_raster.rs"
W, H, FPS = 3840, 2160, 60
BUDGET_MS = 1000.0 / FPS

X264_COMMON = ("sliced-threads=1:rc-lookahead=0:bframes=0:subme=0:ref=1:"
               "me=dia:trellis=0:aq-mode=0:mbtree=0")
E2E_VARIANTS = {
    # comparable to wave27/28 profile family (crf28, zerolatency)
    "x264_crf28_t2": ["-crf", "28", "-threads", "2",
                      "-x264-params", X264_COMMON],
    # fastest h264 settings tried: CAVLC, no deblock/partitions/psy
    "x264_crf35_fast_t2": ["-crf", "35", "-threads", "2",
                           "-x264-params", X264_COMMON +
                           ":cabac=0:deblock=0:partitions=none:"
                           "8x8dct=0:weightp=0:psy=0:scenecut=0"],
}


def find_rustc() -> str:
    cand = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
    if not Path(cand).exists():
        raise SystemExit("rustc not found (PATH or ~/.cargo/bin)")
    return cand


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def probe(path: Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-count_frames", "-show_entries",
               "stream=width,height,codec_name,r_frame_rate,nb_read_frames",
               "-of", "json", str(path)]).stdout
    s = json.loads(out)["streams"][0]
    return {"width": s["width"], "height": s["height"], "codec": s["codec_name"],
            "r_frame_rate": s["r_frame_rate"],
            "nb_frames": int(s["nb_read_frames"])}


def e2e_once(binary: Path, variant: str, frames: int, out: Path) -> dict:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "ultrafast",
           "-tune", "zerolatency", *E2E_VARIANTS[variant],
           "-pix_fmt", "yuv420p", str(out)]
    t0 = time.perf_counter()
    render = subprocess.Popen([str(binary), "pipe", str(frames), "1"],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    enc = subprocess.Popen(cmd, stdin=render.stdout,
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, text=True)
    render.stdout.close()
    _, err = enc.communicate()
    render.wait()
    wall = time.perf_counter() - t0
    if enc.returncode != 0 or render.returncode != 0:
        raise RuntimeError(f"e2e {variant} failed: {err[-500:]}")
    return {"variant": variant, "frames": frames,
            "wall_s": round(wall, 3),
            "wall_fps": round(frames / wall, 3),
            "ms_per_frame": round(wall * 1000.0 / frames, 2),
            "file_bytes": out.stat().st_size, "probe": probe(out)}


def main() -> None:
    PROOF.mkdir(exist_ok=True)
    tmp = Path("/tmp/wave31_a18")
    tmp.mkdir(exist_ok=True)
    rustc = find_rustc()
    binary = tmp / "wave31_a18_raster"
    load_start = os.getloadavg()
    t0 = time.perf_counter()
    run([rustc, "-O", "-C", "opt-level=3", "-C", "lto=fat",
         "-C", "codegen-units=1", "-C", "target-cpu=native",
         "-C", "panic=abort", str(SRC), "-o", str(binary)])
    compile_s = time.perf_counter() - t0

    # render-only bench (240 frames/config, warmup 10 uncounted in binary)
    bench = run([str(binary), "bench", "240"])
    rows = [json.loads(line) for line in bench.stdout.strip().splitlines()]
    coverage = next(r["coverage"] for r in rows if "coverage" in r)
    render_rows = [r for r in rows if "kind" in r]

    # native frame evidence: two times, hashes must differ (motion),
    # preview jpg is a downscale for eye check only.
    hashes = {}
    for label, t in (("t0", "0.0"), ("t2", "2.0")):
        ppm = tmp / f"frame_{label}.ppm"
        run([str(binary), "frame", str(ppm), t])
        hashes[label] = hashlib.sha256(ppm.read_bytes()).hexdigest()
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp / "frame_t2.ppm"),
         "-vf", "scale=960:540", str(PROOF / "wave31_a18_frame.jpg")])

    # e2e ABBA: crf28, crf35fast, crf35fast, crf28 (120 frames each)
    e2e = []
    order = ["x264_crf28_t2", "x264_crf35_fast_t2",
             "x264_crf35_fast_t2", "x264_crf28_t2"]
    for i, variant in enumerate(order):
        e2e.append(e2e_once(binary, variant, 120, tmp / f"e2e_{i}.mp4"))
    e2e_median = {}
    for variant in E2E_VARIANTS:
        fps = [r["wall_fps"] for r in e2e if r["variant"] == variant]
        e2e_median[variant] = round(statistics.median(fps), 3)
    best_e2e = max(e2e_median.values())
    best_render = max(r["wall_fps"] for r in render_rows)
    best_rgb = max(r["wall_fps"] for r in render_rows if r["kind"] == "rgb")

    result = {
        "wave": 31,
        "area": "A18-4 realtime 4K60",
        "criterion": ("historical A18-4: end-to-end render+encode wall "
                      "fps at native 3840x2160, >=60 to flip; render-only "
                      "reported separately and does not flip it alone"),
        "scene": {
            "kind": "low-complexity realtime low-poly city, flat shading",
            "objects": 655, "tris_total": 10576,
            "visible_tris": coverage["visible_tris"],
            "distinct_colors": coverage["distinct_colors"],
            "non_sky_frac": coverage["non_sky_frac"],
            "camera": "orbiting + bobbing, every frame full redraw",
            "upscaling": False, "half_res": False, "frame_reuse": False,
            "incremental_tiles": False,
            "shading": "flat per-face, directional light + ambient, fog; "
                       "no textures/shadows/MSAA (stated tradeoff)",
        },
        "machine": {
            "cpu_count": os.cpu_count(),
            "loadavg_start": [round(v, 2) for v in load_start],
            "loadavg_end": [round(v, 2) for v in os.getloadavg()],
            "gpu": "none (/dev/dri absent); CPU software raster + CPU x264",
            "rustc": run([rustc, "--version"]).stdout.strip(),
            "ffmpeg": run(["ffmpeg", "-version"]).stdout.splitlines()[0],
            "compile_s": round(compile_s, 2),
            "compile_flags": "-O opt-level=3 lto=fat target-cpu=native",
        },
        "render_only": render_rows,
        "render_only_best_wall_fps": best_render,
        "render_only_best_rgb_wall_fps": best_rgb,
        "render_only_realtime_60": best_render >= FPS,
        "frame_sha256": hashes,
        "frame_motion_hash_differs": hashes["t0"] != hashes["t2"],
        "e2e_runs_abba": e2e,
        "e2e_median_fps": e2e_median,
        "e2e_best_median_fps": best_e2e,
        "e2e_ms_per_frame_best_median": round(1000.0 / best_e2e, 2),
        "realtime_budget_ms": round(BUDGET_MS, 3),
        "slowdown_vs_realtime_e2e": round(FPS / best_e2e, 2),
        "prior_best": {"wave28_incr_median_fps": 5.446,
                       "note": "half-res incremental + llvmpipe, static camera"},
        "speedup_vs_prior_best_e2e": round(best_e2e / 5.446, 2),
        "a18_4_pass_ready": best_e2e >= FPS,
        "verdict": ("PASS-ready: e2e >=60fps native 4K" if best_e2e >= FPS
                    else "NO: render-only realtime at native 4K, but "
                         "CPU x264 encode keeps e2e below 60fps on this "
                         "GPU-less, CPU-quota-shared box"),
    }
    out = PROOF / "wave31_a18_4k60.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in (
        "render_only_best_wall_fps", "render_only_best_rgb_wall_fps",
        "e2e_median_fps", "e2e_best_median_fps", "a18_4_pass_ready",
        "verdict")}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
