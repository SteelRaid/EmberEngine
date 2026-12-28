"""Wave34 A18-4 proof: parallel/tile encode + x264 params + pipe, native 4K.

Context: wave33 e2e median 27.615 / best 31.09 fps (frame-thread x264
t4, crf28 "fast" params, pooled buffers, 1 MiB pipe), gap 2.17x to 60,
encode bottleneck, no HW encoder. Wave33 already tried sliced vs frame
threads, pool/pipe size, cabac/deblock/partitions/psy/weightp off,
crf32/qp40/MJPEG/MPEG4 diagnostics. Wave32 tried codec swaps
(x265/SVT-AV1/ProRes/mpeg4/mjpeg, all slower/non-equivalent).

Wave34 tries what was NOT tried, same wave31/33 scene (655 objects,
10,576 tris, orbiting camera, full native 3840x2160 redraw, fused
RGB->YUV420p in Rust; no upscale/repeat/half-res):

* Segment-parallel encode (headline): frame range split into contiguous
  chunks, N worker threads each render their chunk and feed their own
  ffmpeg/libx264 (crf28, same fast params), segments stream-copy
  concatenated into ONE playable mp4. Concat time is INCLUDED in e2e
  wall. Tradeoff stated: latency = chunk length (throughput, not
  low-latency streaming); IDR per chunk raises KiB/frame (reported).
  Variants: 4 workers x chunk30/15, 2x chunk30 t2, 3x chunk20.
* Strip/tile-parallel (diagnostic only): horizontal strips to parallel
  encoders. Strips cannot merge into one standard h264 stream without
  re-encode, so strip fps is an upper bound, never counted.
* Extra x264 params on wave33 best: thread-input/lookahead-threads/
  fast-pskip/mixed-refs/aud/ssim toggles; -profile:v baseline.
  Phase 2 isolates thread-input vs lookahead-threads and stacks
  winners (t6, baseline+extra, pool3, merange=1, seg+extra).
  Tradeoff diagnostics: chroma-qp-offset=+8, qpmax=34 (PSNR reported).
* Pipe/affinity: write chunk 256 KiB + pool4; taskset render cpu0 /
  encoder cpu1-3.
* Quality: PSNR (ffmpeg psnr filter, first 60 frames vs raw source)
  for control, best segment config, chroma tradeoff. Headline =
  crf28 configs only; PASS-ready only if best headline median >= 60.

Shared-cell CPU contention swings absolute fps ~2-3x between sessions
(wave33 session vs now), so the wave33-best control runs interleaved
in the same rounds and same-session ratios are the honest comparison;
absolute gap vs 60 is reported for this session as measured.

Run: python3 proof/wave34_4k60.py  (needs rustc + ffmpeg/ffprobe)
Writes proof/wave34_4k60.json/.log, proof/wave34_4k60_frame.jpg
Scratch under repo .wave34-tmp/a18-proof (NOT /tmp: tmpfs is full).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = HERE / "wave34_4k60_raster.rs"
TMP = REPO / ".wave34-tmp" / "a18-proof"
W, H, FPS = 3840, 2160, 60
FRAME_BYTES = W * H * 3 // 2
FRAMES = 120
ROUNDS = 3

FRAME_FAST = ("rc-lookahead=0:bframes=0:subme=0:ref=1:me=dia:trellis=0:"
              "aq-mode=0:mbtree=0:sync-lookahead=0:scenecut=0:keyint=600:"
              "cabac=0:deblock=0:partitions=none:8x8dct=0:weightp=0:"
              "psy=0:merange=4")
FRAME_EXTRA = (FRAME_FAST + ":thread-input=1:lookahead-threads=1:"
               "fast-pskip=1:mixed-refs=0:aud=0:ssim=0:direct=spatial")
SLICED_FAST = ("sliced-threads=1:rc-lookahead=0:bframes=0:subme=0:ref=1:"
               "me=dia:trellis=0:aq-mode=0:mbtree=0:cabac=0:deblock=0:"
               "partitions=none:8x8dct=0:weightp=0:psy=0:scenecut=0:"
               "keyint=600:merange=4")
CHROMA_TRADEOFF = FRAME_FAST + ":chroma-qp-offset=8"
QPMAX_TRADEOFF = FRAME_FAST + ":qpmax=34"


def x264(threads, params=FRAME_FAST, profile=None):
    cmd = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
           "-threads", str(threads), "-x264-params", params,
           "-pix_fmt", "yuv420p"]
    if profile:
        cmd += ["-profile:v", profile]
    return cmd


# headline: name -> spec dict. kind: pipe2 (single ffmpeg) | seg
HEADLINE = {
    "control_frame_t4_fast_wave33best":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"], "enc": x264(4)},
    "seg4_chunk30_t1_fast":
        {"kind": "seg", "workers": 4, "chunk": 30, "threads": 1,
         "params": FRAME_FAST},
    "seg4_chunk15_t1_fast":
        {"kind": "seg", "workers": 4, "chunk": 15, "threads": 1,
         "params": FRAME_FAST},
    "seg2_chunk30_t2_fast":
        {"kind": "seg", "workers": 2, "chunk": 30, "threads": 2,
         "params": FRAME_FAST},
    "seg3_chunk20_t1_fast":
        {"kind": "seg", "workers": 3, "chunk": 20, "threads": 1,
         "params": FRAME_FAST},
    "frame_t4_fast_extraparams":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, FRAME_EXTRA)},
    "frame_t4_fast_profile_baseline":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, FRAME_FAST, profile="baseline")},
    # phase 2: isolate which extra param wins + combine/stack winners
    "frame_t4_fast_threadinput_only":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, FRAME_FAST + ":thread-input=1")},
    "frame_t4_fast_lookaheadthreads1_only":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, FRAME_FAST + ":lookahead-threads=1")},
    "frame_t6_fast_extraparams":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(6, FRAME_EXTRA)},
    "frame_t4_fast_extraparams_profile_baseline":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, FRAME_EXTRA, profile="baseline")},
    "frame_t4_fast_extraparams_pool3":
        {"kind": "pipe2", "tail": ["pipe2", "1", "3"],
         "enc": x264(4, FRAME_EXTRA)},
    "frame_t4_fast_extraparams_merange1":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, FRAME_EXTRA.replace("merange=4", "merange=1"))},
    "seg2_chunk30_t2_extraparams":
        {"kind": "seg", "workers": 2, "chunk": 30, "threads": 2,
         "params": FRAME_EXTRA},
}

DIAGNOSTICS = {
    "strip2_t2_fast_DIAGNOSTIC_no_merge":
        {"kind": "strip", "workers": 2, "threads": 2, "params": FRAME_FAST},
    "strip4_t1_fast_DIAGNOSTIC_no_merge":
        {"kind": "strip", "workers": 4, "threads": 1, "params": FRAME_FAST},
    "sliced_t4_fast_pool2":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": ["-c:v", "libx264", "-preset", "ultrafast",
                 "-tune", "zerolatency", "-crf", "28", "-threads", "4",
                 "-x264-params", SLICED_FAST, "-pix_fmt", "yuv420p"]},
    "frame_t4_fast_chroma_qp8_TRADEOFF":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, CHROMA_TRADEOFF)},
    "frame_t4_fast_qpmax34_TRADEOFF":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"],
         "enc": x264(4, QPMAX_TRADEOFF)},
    "frame_t4_fast_pipe_chunk256k_pool4":
        {"kind": "pipe2", "tail": ["pipe2", "1", "4", "256"],
         "enc": x264(4)},
    "frame_t4_fast_affinity_r0_e123":
        {"kind": "pipe2", "tail": ["pipe2", "1", "2"], "enc": x264(4),
         "affinity": True},
    "seg4_chunk15_t1_fast_h264elem_concat":
        {"kind": "seg", "workers": 4, "chunk": 15, "threads": 1,
         "params": FRAME_FAST, "ext": ".h264"},
}

LOG: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG.append(msg)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def probe(path: Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-count_frames", "-show_entries",
               "stream=width,height,codec_name,r_frame_rate,nb_read_frames",
               "-of", "json", str(path)]).stdout
    s = json.loads(out)["streams"][0]
    return {"width": s["width"], "height": s["height"],
            "codec": s["codec_name"], "r_frame_rate": s["r_frame_rate"],
            "nb_frames": int(s["nb_read_frames"])}


def pipe2_once(binary, name, spec, frames, out):
    enc_cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS),
               "-i", "-", "-an", *spec["enc"], str(out)]
    render_cmd = [str(binary), spec["tail"][0], str(frames), *spec["tail"][1:]]
    if spec.get("affinity") and shutil.which("taskset"):
        render_cmd = ["taskset", "-c", "0", *render_cmd]
        enc_cmd = ["taskset", "-c", "1-3", *enc_cmd]
    r_fd, w_fd = os.pipe()
    fcntl.fcntl(w_fd, fcntl.F_SETPIPE_SZ, 1 << 20)
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    render = subprocess.Popen(render_cmd, stdout=w_fd,
                              stderr=subprocess.DEVNULL)
    os.close(w_fd)
    enc = subprocess.Popen(enc_cmd, stdin=r_fd, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, text=True)
    os.close(r_fd)
    _, err = enc.communicate()
    render.wait()
    wall = time.perf_counter() - t0
    if enc.returncode != 0 or render.returncode != 0:
        raise RuntimeError(f"{name} rc={enc.returncode}/{render.returncode}: "
                           f"{err[-400:]}")
    return wall, load0, out.stat().st_size, None


def seg_once(binary, name, spec, frames, out):
    ext = spec.get("ext", ".mp4")
    prefix = TMP / f"{name}_chunk"
    n_chunks = math.ceil(frames / spec["chunk"])
    for i in range(n_chunks):
        Path(f"{prefix}{i}{ext}").unlink(missing_ok=True)
    env = dict(os.environ, SEG_EXT=ext)
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    r = subprocess.run([str(binary), "seg", str(frames), str(spec["workers"]),
                        str(spec["chunk"]), str(spec["threads"]), str(prefix),
                        spec["params"], "28"], env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"seg rc={r.returncode}: {r.stderr[-500:]}")
    seg_wall = time.perf_counter() - t0
    # stream-copy concat into one mp4 (included in e2e wall)
    list_file = TMP / f"{name}_concat.txt"
    list_file.write_text("".join(
        f"file '{prefix}{i}{ext}'\n" for i in range(n_chunks)))
    tc = time.perf_counter()
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
           "-safe", "0"]
    if ext == ".h264":
        cmd += ["-r", str(FPS)]
    cmd += ["-i", str(list_file), "-c", "copy", str(out)]
    run(cmd)
    concat_wall = time.perf_counter() - tc
    wall = time.perf_counter() - t0
    detail = {"seg_wall_s": round(seg_wall, 3),
              "concat_wall_s": round(concat_wall, 3),
              "n_chunks": n_chunks, "chunk_frames": spec["chunk"],
              "workers": spec["workers"], "ext": ext,
              "latency_tradeoff": f"first chunk ready after ~{spec['chunk']} "
                                  f"frames of encode; throughput config"}
    return wall, load0, out.stat().st_size, detail


def strip_once(binary, name, spec, frames, out):
    prefix = TMP / f"{name}_strip"
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    r = subprocess.run([str(binary), "strip", str(frames), str(spec["workers"]),
                        str(spec["threads"]), str(prefix), spec["params"], "28"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"strip rc={r.returncode}: {r.stderr[-500:]}")
    wall = time.perf_counter() - t0
    size = sum(Path(f"{prefix}{i}.mp4").stat().st_size
               for i in range(spec["workers"]))
    detail = {"strips": spec["workers"],
              "mergeable_single_stream": False,
              "note": "diagnostic upper bound only; strips cannot merge "
                      "into one standard h264 stream without re-encode"}
    return wall, load0, size, detail


def e2e_once(binary, name, spec, frames):
    out = TMP / f"{name}.mp4"
    fn = {"pipe2": pipe2_once, "seg": seg_once, "strip": strip_once}[spec["kind"]]
    try:
        wall, load0, size, detail = fn(binary, name, spec, frames, out)
    except Exception as e:  # swarm memory/CPU pressure can kill a worker
        log(f"  {name}: attempt failed ({e}); retrying once after 5s")
        time.sleep(5)
        wall, load0, size, detail = fn(binary, name, spec, frames, out)
        detail = dict(detail or {}, retried_after_failure=True)
    row = {"config": name, "frames": frames, "wall_s": round(wall, 3),
           "wall_fps": round(frames / wall, 3),
           "ms_per_frame": round(wall * 1000.0 / frames, 2),
           "file_bytes": size,
           "kib_per_frame": round(size / frames / 1024, 1),
           "loadavg_start": round(load0, 2)}
    if detail:
        row["detail"] = detail
    log(f"  {name:44s} {row['wall_fps']:6.2f} fps  {wall:5.2f}s  "
        f"{row['kib_per_frame']:6.1f} KiB/f  load={load0:.2f}")
    return row, out


def psnr_60(binary, mp4: Path) -> dict:
    """PSNR of mp4 first 60 frames vs raw source frames (deterministic)."""
    render = subprocess.Popen([str(binary), "pipe2", "60", "1", "2"],
                              stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
    p = subprocess.Popen(
        ["ffmpeg", "-loglevel", "info", "-f", "rawvideo",
         "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "60", "-i", "-",
         "-i", str(mp4), "-lavfi", "[0:v][1:v]psnr",
         "-frames:v", "60", "-f", "null", "-"],
        stdin=render.stdout, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, text=True)
    render.stdout.close()
    _, err = p.communicate()
    render.wait()
    m = re.findall(r"PSNR y:([\d.]+|inf) u:([\d.]+|inf) v:([\d.]+|inf) "
                   r"average:([\d.]+|inf)", err)
    if not m:
        return {"error": err.strip().splitlines()[-1][:200] if err.strip() else "no psnr"}
    y, u, v, avg = m[-1]
    f = lambda s: None if s == "inf" else float(s)
    return {"psnr_y": f(y), "psnr_u": f(u), "psnr_v": f(v),
            "psnr_average": f(avg), "frames_compared": 60}


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
    binary = TMP / "wave34_4k60_raster"
    log(f"wave34 A18-4 4K60 e2e frames/run={FRAMES} rounds={ROUNDS} "
        f"loadavg={os.getloadavg()} cpus={os.cpu_count()}")
    t0 = time.perf_counter()
    run([rustc, "-O", "-C", "opt-level=3", "-C", "lto=fat",
         "-C", "codegen-units=1", "-C", "target-cpu=native",
         "-C", "panic=abort", str(SRC), "-o", str(binary)])
    compile_s = time.perf_counter() - t0
    log(f"compiled {SRC.name} in {compile_s:.1f}s")

    # render+pipe ceiling + frame identity
    t0 = time.perf_counter()
    with open(os.devnull, "wb") as dn:
        subprocess.run([str(binary), "pipe2", "240", "1", "2"], stdout=dn,
                       stderr=subprocess.DEVNULL, check=True)
    pipe_fps = 240 / (time.perf_counter() - t0)
    log(f"  render+pipe-to-/dev/null pool2: {pipe_fps:.1f} fps")
    hashes = {}
    for label, tt in (("t0", "0.0"), ("t2", "2.0")):
        ppm = TMP / f"frame_{label}.ppm"
        run([str(binary), "frame", str(ppm), tt])
        hashes[label] = hashlib.sha256(ppm.read_bytes()).hexdigest()
    run(["ffmpeg", "-y", "-loglevel", "error", "-i",
         str(TMP / "frame_t2.ppm"), "-vf", "scale=960:540",
         str(HERE / "wave34_4k60_frame.jpg")])
    log(f"  frame hashes differ (motion): {hashes['t0'] != hashes['t2']}")
    hw = {"dev_dri_exists": Path("/dev/dri").exists()}
    log(f"  HW: /dev/dri exists={hw['dev_dri_exists']} (wave33 probe: "
        f"nvenc/vaapi/qsv all failed, no HW encoder)")

    names = list(HEADLINE)
    runs: dict[str, list[dict]] = {n: [] for n in names}
    last_out: dict[str, Path] = {}
    for rnd in range(ROUNDS):
        order = names[rnd:] + names[:rnd]
        if rnd % 2 == 1:
            order = list(reversed(order))
        log(f"round {rnd} loadavg={os.getloadavg()}")
        for name in order:
            row, out = e2e_once(binary, name, HEADLINE[name], FRAMES)
            runs[name].append(row)
            last_out[name] = out

    diag = {}
    log("diagnostics/tradeoffs (120f, not counted toward headline):")
    for name, spec in DIAGNOSTICS.items():
        row, out = e2e_once(binary, name, spec, FRAMES)
        diag[name] = row
        last_out[name] = out

    summary = {}
    for name in names:
        fps = [r["wall_fps"] for r in runs[name]]
        summary[name] = {
            "crf28_quality_matched": True,
            "median_fps": round(statistics.median(fps), 3),
            "best_fps": round(max(fps), 3),
            "runs_fps": fps,
            "kib_per_frame_median": round(statistics.median(
                [r["kib_per_frame"] for r in runs[name]]), 1),
        }
    control = "control_frame_t4_fast_wave33best"
    for name in names:
        ratios = [runs[name][i]["wall_fps"] / runs[control][i]["wall_fps"]
                  for i in range(ROUNDS)]
        summary[name]["per_round_ratio_vs_control"] = [round(r, 3) for r in ratios]
        summary[name]["median_per_round_ratio_vs_control"] = round(
            statistics.median(ratios), 3)
    log("\nsummary headline crf28 (median/best, interleaved):")
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["median_fps"]):
        log(f"  {name:44s} median={s['median_fps']:6.2f} "
            f"best={s['best_fps']:6.2f} {s['kib_per_frame_median']} KiB/f")

    best_name = max(summary, key=lambda n: summary[n]["median_fps"])
    best_median = summary[best_name]["median_fps"]
    best_single = max(s["best_fps"] for s in summary.values())
    best_probe = probe(last_out[best_name])
    control_probe = probe(last_out[control])
    assert best_probe["width"] == W and best_probe["height"] == H
    assert best_probe["nb_frames"] == FRAMES, best_probe
    assert control_probe["nb_frames"] == FRAMES, control_probe
    log(f"\nbest headline: {best_name} median={best_median} fps "
        f"probe={best_probe}")
    log(f"control (wave33 best, same session) median="
        f"{summary[control]['median_fps']} fps; ratio best/control="
        f"{best_median / summary[control]['median_fps']:.3f}x")
    log(f"gap vs 60: {FPS / best_median:.2f}x median, "
        f"{1000 / best_median:.1f} ms/frame vs 16.667 budget")

    # Paired ABBA: top configs vs control, short alternating runs, to
    # separate real gain from host speed phases (absolute fps phases
    # swing ~2x within a session; per-cycle ratios cancel that).
    abba_names = [control, "frame_t4_fast_extraparams",
                  "frame_t4_fast_lookaheadthreads1_only",
                  "frame_t6_fast_extraparams"]
    abba_runs = {n: [] for n in abba_names}
    log("paired ABBA (4 cycles x 60f, rotating/reversed order):")
    for cyc in range(4):
        order = abba_names[cyc % len(abba_names):] + abba_names[:cyc % len(abba_names)]
        if cyc % 2 == 1:
            order = list(reversed(order))
        for name in order:
            row, out = e2e_once(binary, name, HEADLINE[name], 60)
            abba_runs[name].append(row["wall_fps"])
            last_out[name] = out
    abba = {}
    for name in abba_names:
        ratios = [abba_runs[name][i] / abba_runs[control][i] for i in range(4)]
        abba[name] = {"runs_fps_60f": abba_runs[name],
                      "median_fps": round(statistics.median(abba_runs[name]), 3),
                      "per_cycle_ratio_vs_control": [round(r, 3) for r in ratios],
                      "median_ratio_vs_control": round(statistics.median(ratios), 3)}
        log(f"  ABBA {name:44s} median={abba[name]['median_fps']:6.2f} "
            f"ratio_vs_control_median={abba[name]['median_ratio_vs_control']:.3f}x "
            f"runs={abba_runs[name]}")

    log("PSNR vs raw source (60f):")
    psnr = {}
    for name in [control, best_name, "frame_t4_fast_chroma_qp8_TRADEOFF"]:
        if name not in psnr:
            psnr[name] = psnr_60(binary, last_out[name])
            log(f"  {name:44s} {psnr[name]}")

    result = {
        "wave": 34, "area": "A18-4 realtime 4K60",
        "criterion": ("e2e render+convert+encode wall fps at native "
                      "3840x2160, >=60 median to flip; headline crf28 "
                      "configs only; segment concat time included; "
                      "strip/tile diagnostic never counted"),
        "scene": {"objects": 655, "tris_total": 10576,
                  "upscaling": False, "frame_repeat": False,
                  "half_res": False,
                  "convert": "fused per-face RGB->YUV420p in Rust render",
                  "same_scene_as_wave33": True},
        "machine": {"cpu_count": os.cpu_count(),
                    "loadavg_end": [round(v, 2) for v in os.getloadavg()],
                    "ffmpeg": run(["ffmpeg", "-version"]).stdout.splitlines()[0],
                    "rustc": run([rustc, "--version"]).stdout.strip(),
                    "compile_s": round(compile_s, 2),
                    "note": "shared cell; absolute fps swings 2-3x between "
                            "sessions, hence interleaved control + median; "
                            "same-session ratio is the honest gain figure"},
        "hw_encoder": {"dev_dri_exists": hw["dev_dri_exists"],
                       "wave33_probe": "h264_nvenc rc255, h264_vaapi rc218, "
                                       "h264_qsv rc171; no HW encoder"},
        "render_plus_pipe_devnull_fps": round(pipe_fps, 2),
        "frame_sha256": hashes,
        "frame_motion_hash_differs": hashes["t0"] != hashes["t2"],
        "e2e_frames_per_run": FRAMES, "e2e_rounds": ROUNDS,
        "e2e_runs": runs, "e2e_summary": summary,
        "diagnostics_not_counted": diag,
        "paired_abba_top_configs": abba,
        "psnr_vs_raw_60f": psnr,
        "best_crf28_config": best_name,
        "best_crf28_median_fps": best_median,
        "best_crf28_single_run_fps": best_single,
        "best_config_probe": best_probe,
        "control_config": control,
        "control_median_fps_same_session": summary[control]["median_fps"],
        "speedup_best_vs_control_median_ratio":
            round(best_median / summary[control]["median_fps"], 3),
        "speedup_best_vs_control_per_round_median":
            summary[best_name]["median_per_round_ratio_vs_control"],
        "speedup_note": "host speed phases swing absolute fps ~2x within "
                        "a session; per-round/per-cycle paired ratios vs "
                        "control are the honest gain, median-of-medians "
                        "ratio can be phase-inflated",
        "wave33_context": {"median_fps": 27.615, "best_fps": 31.09,
                           "config": "frame_t4_pool2_1mb_crf28_fast",
                           "note": "different session/load; not directly "
                                   "comparable to absolute fps here"},
        "ms_per_frame_best_median": round(1000.0 / best_median, 2),
        "realtime_budget_ms": round(1000.0 / FPS, 3),
        "gap_vs_60_median_x": round(FPS / best_median, 3),
        "gap_vs_60_best_single_x": round(FPS / best_single, 3),
        "a18_4_pass_ready": best_median >= FPS,
        "verdict": ("PASS-ready: e2e median >=60fps native 4K crf28"
                    if best_median >= FPS else
                    "NO: segment-parallel/tile/x264-param/pipe variants "
                    "measured same-session vs wave33-best control; CPU "
                    "x264 at 3840x2160 remains the wall, no HW encoder. "
                    "See gap_vs_60 and speedup vs control."),
    }
    out_json = HERE / "wave34_4k60.json"
    out_json.write_text(json.dumps(result, indent=1) + "\n")
    log(f"verdict: {result['verdict']}")
    log(f"wrote {out_json}")
    (HERE / "wave34_4k60.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
