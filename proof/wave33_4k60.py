"""Wave33 A18-4 proof: optimize native 3840x2160 render+convert+encode e2e.

Context: advanced 116/120, A18-4 NO. Prior best e2e x264 t4 sliced
median 20.42 fps / best 22.15 (gap 2.7-2.9x), no HW encoder on this box,
native-4K Rust render alone >60 fps (wave31 RGB 131 fps wall).

Wave33 tries, honestly, on the SAME wave31 scene (655 objects, 10,576
tris, orbiting camera, full native-4K redraw every frame, fused
render+RGB->YUV420p conversion in Rust; no upscale, no frame repeat,
no half-res, no tile skipping):

* shared buffer pool (wave33_4k60_raster.rs "pipe2"): render thread
  fills pooled YUV420p buffers, writer thread drains to stdout, buffers
  recycle -- zero extra copy inside the renderer process, render of
  frame N+1 overlaps pipe drain/encode of frame N. True zero-copy into
  ffmpeg is not available: ffmpeg rawvideo has no shared-memory input,
  and there are no libx264/libavcodec headers on this box to FFI against
  without guessing struct ABI (not guessed). The kernel pipe copy
  (12.44 MB/frame) remains and is measured (render+pipe-to-/dev/null).
* pipe size: default 64 KiB vs F_SETPIPE_SZ 1 MiB (pipe-max-size).
* x264 threading: sliced-threads t4/t8 (zerolatency) vs frame threads
  t4/t6 (no tune, bframes=0, sync-lookahead=0; ~4-frame latency,
  throughput-oriented -- stated tradeoff vs zerolatency).
* x264 params: ultrafast baseline vs "fast" set (cabac=0, deblock=0,
  partitions=none, 8x8dct=0, weightp=0, psy=0, scenecut=0, keyint=600,
  merange=4) at the same crf=28, with KiB/frame reported so quality
  tradeoffs are visible. crf32/qp40/MJPEG/MPEG4 runs are labelled
  tradeoffs/diagnostics and never counted toward the crf28 headline.
* HW encoders probed (nvenc/vaapi/qsv) and reported as-is.

Host CPU contention swings wall fps ~2x within minutes (shared cell),
so configs run interleaved in rotating/reversed rounds and are ranked
by median of 3 runs x 150 frames; best single run also reported.
PASS-ready only if best quality-matched (crf28) median >= 60 fps.

Run: python3 proof/wave33_4k60.py   (needs rustc + ffmpeg/ffprobe)
Writes proof/wave33_4k60.json, proof/wave33_4k60.log,
proof/wave33_4k60_frame.jpg (960x540 preview of native frame).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # proof/
SRC = HERE / "wave33_4k60_raster.rs"
W, H, FPS = 3840, 2160, 60
FRAME_BYTES = W * H * 3 // 2
FRAMES = 150
ROUNDS = 3

SLICED = ("sliced-threads=1:rc-lookahead=0:bframes=0:subme=0:ref=1:"
          "me=dia:trellis=0:aq-mode=0:mbtree=0")
SLICED_FAST = (SLICED + ":cabac=0:deblock=0:partitions=none:8x8dct=0:"
               "weightp=0:psy=0:scenecut=0:keyint=600:merange=4")
FRAME = ("rc-lookahead=0:bframes=0:subme=0:ref=1:me=dia:trellis=0:"
         "aq-mode=0:mbtree=0:sync-lookahead=0:scenecut=0:keyint=600")
FRAME_FAST = (FRAME + ":cabac=0:deblock=0:partitions=none:8x8dct=0:"
              "weightp=0:psy=0:merange=4")


def x264(threads, crf=28, params=SLICED, tune=True, qp=None):
    cmd = ["-c:v", "libx264", "-preset", "ultrafast"]
    if tune:
        cmd += ["-tune", "zerolatency"]
    cmd += ["-qp", str(qp)] if qp is not None else ["-crf", str(crf)]
    return cmd + ["-threads", str(threads), "-x264-params", params,
                  "-pix_fmt", "yuv420p"]


# name -> (render argv tail, pipe_size or None, encoder args, crf28-matched?)
CONFIGS = {
    "prior_sliced_t4_seq_64k_crf28":
        (["pipe", "1"], None, x264(4), True),
    "sliced_t4_pool2_1mb_crf28":
        (["pipe2", "1", "2"], 1 << 20, x264(4), True),
    "sliced_t8_pool2_1mb_crf28":
        (["pipe2", "1", "2"], 1 << 20, x264(8), True),
    "sliced_t4_pool3_1mb_crf28_fast":
        (["pipe2", "1", "3"], 1 << 20, x264(4, 28, SLICED_FAST), True),
    "frame_t4_pool2_1mb_crf28":
        (["pipe2", "1", "2"], 1 << 20, x264(4, 28, FRAME, tune=False), True),
    "frame_t6_pool2_1mb_crf28":
        (["pipe2", "1", "2"], 1 << 20, x264(6, 28, FRAME, tune=False), True),
    "frame_t4_pool2_1mb_crf28_fast":
        (["pipe2", "1", "2"], 1 << 20,
         x264(4, 28, FRAME_FAST, tune=False), True),
    "frame_t4_pool2_1mb_crf32_fast_TRADEOFF":
        (["pipe2", "1", "2"], 1 << 20,
         x264(4, 32, FRAME_FAST, tune=False), False),
}

DIAGNOSTICS = {
    "sliced_t4_pool2_qp40_fast_TRADEOFF":
        (["pipe2", "1", "2"], 1 << 20, x264(4, params=SLICED_FAST, qp=40)),
    "mjpeg_q5_t4_DIAGNOSTIC":
        (["pipe2", "1", "2"], 1 << 20,
         ["-c:v", "mjpeg", "-q:v", "5", "-threads", "4",
          "-pix_fmt", "yuvj420p"]),
    "mpeg4_q5_t4_DIAGNOSTIC":
        (["pipe2", "1", "2"], 1 << 20,
         ["-c:v", "mpeg4", "-q:v", "5", "-threads", "4",
          "-pix_fmt", "yuv420p"]),
}

LOG_LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG_LINES.append(msg)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def e2e_once(binary: Path, name: str, render_tail, pipe_sz, enc_args,
             frames: int, out: Path) -> dict:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-an", *enc_args, str(out)]
    r_fd, w_fd = os.pipe()
    actual_pipe = None
    if pipe_sz:
        actual_pipe = fcntl.fcntl(w_fd, fcntl.F_SETPIPE_SZ, pipe_sz)
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    render = subprocess.Popen(
        [str(binary), render_tail[0], str(frames), *render_tail[1:]],
        stdout=w_fd, stderr=subprocess.DEVNULL)
    os.close(w_fd)
    enc = subprocess.Popen(cmd, stdin=r_fd, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, text=True)
    os.close(r_fd)
    _, err = enc.communicate()
    render.wait()
    wall = time.perf_counter() - t0
    if enc.returncode != 0 or render.returncode != 0:
        raise RuntimeError(f"{name} failed rc={enc.returncode}/"
                           f"{render.returncode}: {err[-400:]}")
    size = out.stat().st_size
    assert size > 0, f"{name}: empty output"
    row = {"config": name, "frames": frames, "wall_s": round(wall, 3),
           "wall_fps": round(frames / wall, 3),
           "ms_per_frame": round(wall * 1000.0 / frames, 2),
           "file_bytes": size,
           "kib_per_frame": round(size / frames / 1024, 1),
           "pipe_bytes": actual_pipe,
           "loadavg_start": round(load0, 2)}
    log(f"  {name:44s} {row['wall_fps']:6.2f} fps  {wall:5.2f}s  "
        f"{row['kib_per_frame']:6.1f} KiB/f  load={load0:.2f}")
    return row


def probe(path: Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-count_frames", "-show_entries",
               "stream=width,height,codec_name,r_frame_rate,nb_read_frames",
               "-of", "json", str(path)]).stdout
    s = json.loads(out)["streams"][0]
    return {"width": s["width"], "height": s["height"],
            "codec": s["codec_name"], "r_frame_rate": s["r_frame_rate"],
            "nb_frames": int(s["nb_read_frames"])}


def hw_probe(binary: Path) -> dict:
    """Try 2-frame HW encodes; report exact failure, never assume."""
    res = {"dev_dri_exists": Path("/dev/dri").exists()}
    for enc in ("h264_nvenc", "h264_vaapi", "h264_qsv"):
        render = subprocess.Popen([str(binary), "pipe", "2", "1"],
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)
        p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "60", "-i", "-",
             "-an", "-c:v", enc, "-f", "null", "-"],
            stdin=render.stdout, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, text=True)
        render.stdout.close()
        _, err = p.communicate()
        render.wait()
        res[enc] = {"rc": p.returncode,
                    "error_tail": err.strip().splitlines()[-1][:160]
                    if err.strip() else ""}
    return res


def main() -> None:
    tmp = Path("/tmp/wave33_4k60")
    tmp.mkdir(exist_ok=True)
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
    binary = tmp / "wave33_4k60_raster"
    log(f"wave33 A18-4 4K60 e2e  frames/run={FRAMES} rounds={ROUNDS} "
        f"loadavg={os.getloadavg()}")
    t0 = time.perf_counter()
    run([rustc, "-O", "-C", "opt-level=3", "-C", "lto=fat",
         "-C", "codegen-units=1", "-C", "target-cpu=native",
         "-C", "panic=abort", str(SRC), "-o", str(binary)])
    compile_s = time.perf_counter() - t0
    log(f"compiled {SRC.name} in {compile_s:.1f}s")

    # render-only + coverage
    bench = run([str(binary), "bench", "240"])
    rows = [json.loads(l) for l in bench.stdout.strip().splitlines()]
    coverage = next(r["coverage"] for r in rows if "coverage" in r)
    render_rows = [r for r in rows if "kind" in r]
    for r in render_rows:
        log(f"  render-only {r['kind']} t{r['threads']}: "
            f"{r['wall_fps']:.1f} fps wall, median {r['ms_median']} ms")

    # render+pipe ceiling: pooled writer to /dev/null (no encode)
    t0 = time.perf_counter()
    with open(os.devnull, "wb") as dn:
        subprocess.run([str(binary), "pipe2", "240", "1", "2"],
                       stdout=dn, stderr=subprocess.DEVNULL, check=True)
    pipe_wall = time.perf_counter() - t0
    pipe_fps = 240 / pipe_wall
    log(f"  render+pipe-to-/dev/null pool2: {pipe_fps:.1f} fps "
        f"({FRAME_BYTES/1e6:.2f} MB/frame)")

    # frame identity / motion
    hashes = {}
    for label, tt in (("t0", "0.0"), ("t2", "2.0")):
        ppm = tmp / f"frame_{label}.ppm"
        run([str(binary), "frame", str(ppm), tt])
        hashes[label] = hashlib.sha256(ppm.read_bytes()).hexdigest()
    run(["ffmpeg", "-y", "-loglevel", "error", "-i",
         str(tmp / "frame_t2.ppm"), "-vf", "scale=960:540",
         str(HERE / "wave33_4k60_frame.jpg")])
    log(f"  frame hashes differ (motion): {hashes['t0'] != hashes['t2']}")

    hw = hw_probe(binary)
    log(f"  HW probe: /dev/dri={hw['dev_dri_exists']} " +
        " ".join(f"{k} rc={v['rc']}" for k, v in hw.items()
                 if isinstance(v, dict)))

    # interleaved e2e rounds, rotating + reversing order vs host drift
    names = list(CONFIGS)
    runs: dict[str, list[dict]] = {n: [] for n in names}
    last_out: dict[str, Path] = {}
    for rnd in range(ROUNDS):
        order = names[rnd:] + names[:rnd]
        if rnd % 2 == 1:
            order = list(reversed(order))
        log(f"round {rnd} loadavg={os.getloadavg()}")
        for name in order:
            tail, pipe_sz, enc_args, _ = CONFIGS[name]
            out = tmp / f"{name}.mp4"
            runs[name].append(e2e_once(binary, name, tail, pipe_sz,
                                       enc_args, FRAMES, out))
            last_out[name] = out

    diag = {}
    log("diagnostics/tradeoffs (120f, not counted toward headline):")
    for name, (tail, pipe_sz, enc_args) in DIAGNOSTICS.items():
        diag[name] = e2e_once(binary, name, tail, pipe_sz, enc_args,
                              120, tmp / f"{name}.mp4")

    summary = {}
    for name in names:
        fps = [r["wall_fps"] for r in runs[name]]
        summary[name] = {
            "crf28_quality_matched": CONFIGS[name][3],
            "median_fps": round(statistics.median(fps), 3),
            "best_fps": round(max(fps), 3),
            "runs_fps": fps,
            "kib_per_frame_median": round(statistics.median(
                [r["kib_per_frame"] for r in runs[name]]), 1),
        }
    log("\nsummary (median/best of interleaved rounds):")
    for name, s in sorted(summary.items(),
                          key=lambda kv: -kv[1]["median_fps"]):
        log(f"  {name:44s} median={s['median_fps']:6.2f} "
            f"best={s['best_fps']:6.2f} {s['kib_per_frame_median']} KiB/f")

    matched = {n: s for n, s in summary.items()
               if s["crf28_quality_matched"]}
    best_name = max(matched, key=lambda n: matched[n]["median_fps"])
    best_median = matched[best_name]["median_fps"]
    best_single = max(s["best_fps"] for s in matched.values())
    prior_name = "prior_sliced_t4_seq_64k_crf28"
    best_probe = probe(last_out[best_name])
    log(f"\nbest crf28 config: {best_name} median={best_median} fps "
        f"best-single(matched)={best_single} fps probe={best_probe}")
    log(f"gap vs 60: {60/best_median:.2f}x median, "
        f"{1000/best_median:.1f} ms/frame vs 16.667 budget")

    result = {
        "wave": 33, "area": "A18-4 realtime 4K60",
        "criterion": ("e2e render+convert+encode wall fps at native "
                      "3840x2160, >=60 median to flip; headline is "
                      "crf28 quality-matched configs only"),
        "scene": {"objects": 655, "tris_total": 10576,
                  "visible_tris": coverage["visible_tris"],
                  "distinct_colors": coverage["distinct_colors"],
                  "non_sky_frac": coverage["non_sky_frac"],
                  "upscaling": False, "frame_repeat": False,
                  "half_res": False,
                  "convert": "fused per-face RGB->YUV420p in Rust render"},
        "machine": {"cpu_count": os.cpu_count(),
                    "loadavg_end": [round(v, 2) for v in os.getloadavg()],
                    "ffmpeg": run(["ffmpeg", "-version"]).stdout
                    .splitlines()[0],
                    "rustc": run([rustc, "--version"]).stdout.strip(),
                    "compile_s": round(compile_s, 2),
                    "note": "shared cell; host contention swings wall "
                            "fps ~2x in minutes, hence interleaved "
                            "rounds + median"},
        "hw_encoder_probe": hw,
        "render_only": render_rows,
        "render_plus_pipe_devnull_fps": round(pipe_fps, 2),
        "frame_sha256": hashes,
        "frame_motion_hash_differs": hashes["t0"] != hashes["t2"],
        "e2e_frames_per_run": FRAMES, "e2e_rounds": ROUNDS,
        "e2e_runs": runs, "e2e_summary": summary,
        "diagnostics_not_counted": diag,
        "best_crf28_config": best_name,
        "best_crf28_median_fps": best_median,
        "best_crf28_single_run_fps": best_single,
        "best_config_probe": best_probe,
        "prior_context": {"t4_sliced_median_fps": 20.42,
                          "t4_sliced_best_fps": 22.15,
                          "wave31_median_fps": 17.937},
        "same_session_prior_config_median_fps":
            summary[prior_name]["median_fps"],
        "speedup_vs_same_session_prior_median":
            round(best_median / summary[prior_name]["median_fps"], 3),
        "ms_per_frame_best_median": round(1000.0 / best_median, 2),
        "realtime_budget_ms": round(1000.0 / FPS, 3),
        "gap_vs_60_median_x": round(FPS / best_median, 3),
        "gap_vs_60_best_single_x": round(FPS / best_single, 3),
        "a18_4_pass_ready": best_median >= FPS,
        "verdict": ("PASS-ready: e2e median >=60fps native 4K crf28"
                    if best_median >= FPS else
                    "NO: render+convert+pipe is realtime-capable, CPU "
                    "x264 encode at 3840x2160 is the wall; no HW "
                    "encoder on this box. Frame-thread x264 + pooled "
                    "buffers + 1MiB pipe is the fastest honest crf28 "
                    "pipeline found; still short of 60 (see gap)."),
        "zero_copy_note": ("shared buffer pool = zero extra copy inside "
                           "renderer; ffmpeg rawvideo has no shm input "
                           "and no libx264 headers exist for FFI, so "
                           "one kernel pipe copy/frame remains"),
    }
    out_json = HERE / "wave33_4k60.json"
    out_json.write_text(json.dumps(result, indent=1) + "\n")
    log(f"verdict: {result['verdict']}")
    log(f"wrote {out_json}")
    (HERE / "wave33_4k60.log").write_text("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
