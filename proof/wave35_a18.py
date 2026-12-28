"""Wave35 A18-4 proof: deblock bug fix + chroma-me=0 + segment API.

Wave33/34 "fast" x264 params contained ``deblock=0``, which x264
parses as alpha=0 and RE-ENABLES the deblock filter the ultrafast
preset had off (verbose options line: ``deblock=1:0:0``).  Wave35
fixes that (``no-deblock=1``), adds ``chroma-me=0``, productises the
params + segment-parallel encode in encoder_pipe.py
(``realtime_encode_kwargs`` / ``encode_frames_parallel``; the realtime
params previously could not even pass the easy-API allowlist), and
measures same-session interleaved vs the wave34-best control on the
same scene (655 objects, 10,576 tris, orbiting camera, native
3840x2160 full redraw, fused RGB->YUV420p in Rust; no upscale /
repeat / half-res).  Headline = crf28 configs; deadzone/all-intra are
labelled tradeoff diagnostics.  PASS-ready only if best headline
median >= 60fps e2e.  Host wall fps swings ~2x within a session
(shared CPU quota), so per-round paired ratios vs control and
encode-only CPU-seconds are reported alongside absolute fps.

Run: python3 proof/wave35_a18.py  (needs rustc + ffmpeg/ffprobe)
Writes proof/wave35_a18.json/.md/.log, proof/wave35_a18_frame.jpg
Scratch under repo .wave35-tmp/a18-proof (deleted raw/mp4 at end).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))  # ashen_easy/
import encoder_pipe as ep  # noqa: E402

SRC = HERE / "wave34_4k60_raster.rs"  # same scene/renderer as wave33/34
TMP = REPO / ".wave35-tmp" / "a18-proof"
W, H, FPS, FRAMES, ROUNDS = 3840, 2160, 60, 120, 3

WAVE34_EXTRA = ("rc-lookahead=0:bframes=0:subme=0:ref=1:me=dia:trellis=0:"
                "aq-mode=0:mbtree=0:sync-lookahead=0:scenecut=0:keyint=600:"
                "cabac=0:deblock=0:partitions=none:8x8dct=0:weightp=0:"
                "psy=0:merange=4:thread-input=1:lookahead-threads=1:"
                "fast-pskip=1:mixed-refs=0:aud=0:ssim=0:direct=spatial")
REALTIME = ep.REALTIME_X264_PARAMS


def x264(threads, params):
    return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-threads", str(threads), "-x264-params", params,
            "-pix_fmt", "yuv420p"]


HEADLINE = {
    "control_wave34extra_t4": {"kind": "pipe", "enc": x264(4, WAVE34_EXTRA)},
    "realtime_nodeblock_chroma0_t4": {"kind": "pipe", "enc": x264(4, REALTIME)},
    "realtime_slices2_t4": {"kind": "pipe",
                            "enc": x264(4, REALTIME + ":slices=2")},
    "seg2_chunk30_t2_realtime": {"kind": "seg", "workers": 2, "chunk": 30,
                                 "threads": 2, "params": REALTIME},
}
DIAGNOSTICS = {
    "realtime_deadzone32_TRADEOFF_t4":
        {"kind": "pipe", "enc": x264(4, REALTIME +
                                     ":deadzone-intra=32:deadzone-inter=32")},
    "realtime_allintra_keyint1_DIAG_t4":
        {"kind": "pipe", "enc": x264(4, REALTIME.replace("keyint=600",
                                                          "keyint=1"))},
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


def pipe_once(binary, name, spec, frames):
    out = TMP / f"{name}.mp4"
    enc_cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS),
               "-i", "-", "-an", *spec["enc"], str(out)]
    r_fd, w_fd = os.pipe()
    fcntl.fcntl(w_fd, fcntl.F_SETPIPE_SZ, 1 << 20)
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    render = subprocess.Popen([str(binary), "pipe2", str(frames), "1", "2"],
                              stdout=w_fd, stderr=subprocess.DEVNULL)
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
    return wall, load0, out.stat().st_size, None, out


def seg_once(binary, name, spec, frames):
    prefix = TMP / f"{name}_chunk"
    n_chunks = math.ceil(frames / spec["chunk"])
    for i in range(n_chunks):
        Path(f"{prefix}{i}.mp4").unlink(missing_ok=True)
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    r = subprocess.run([str(binary), "seg", str(frames), str(spec["workers"]),
                        str(spec["chunk"]), str(spec["threads"]), str(prefix),
                        spec["params"], "28"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"seg rc={r.returncode}: {r.stderr[-500:]}")
    seg_wall = time.perf_counter() - t0
    list_file = TMP / f"{name}_concat.txt"
    list_file.write_text("".join(f"file '{prefix}{i}.mp4'\n"
                                 for i in range(n_chunks)))
    out = TMP / f"{name}.mp4"
    tc = time.perf_counter()
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(list_file), "-c", "copy", str(out)])
    wall = time.perf_counter() - t0
    detail = {"seg_wall_s": round(seg_wall, 3),
              "concat_wall_s": round(time.perf_counter() - tc, 3),
              "n_chunks": n_chunks, "chunk_frames": spec["chunk"],
              "workers": spec["workers"],
              "latency_tradeoff": "first chunk ready after ~30 frames of "
                                  "encode; throughput config"}
    return wall, load0, out.stat().st_size, detail, out


def e2e_once(binary, name, spec, frames):
    fn = pipe_once if spec["kind"] == "pipe" else seg_once
    wall, load0, size, detail, out = fn(binary, name, spec, frames)
    row = {"config": name, "frames": frames, "wall_s": round(wall, 3),
           "wall_fps": round(frames / wall, 3),
           "ms_per_frame": round(wall * 1000.0 / frames, 2),
           "file_bytes": size, "kib_per_frame": round(size / frames / 1024, 1),
           "loadavg_start": round(load0, 2)}
    if detail:
        row["detail"] = detail
    log(f"  {name:40s} {row['wall_fps']:6.2f} fps  {wall:5.2f}s  "
        f"{row['kib_per_frame']:6.1f} KiB/f  load={load0:.2f}")
    return row, out


def psnr_60(binary, mp4: Path) -> dict:
    render = subprocess.Popen([str(binary), "pipe2", "60", "1", "2"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p = subprocess.Popen(
        ["ffmpeg", "-loglevel", "info", "-f", "rawvideo", "-pix_fmt",
         "yuv420p", "-s", f"{W}x{H}", "-r", "60", "-i", "-", "-i", str(mp4),
         "-lavfi", "[0:v][1:v]psnr", "-frames:v", "60", "-f", "null", "-"],
        stdin=render.stdout, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, text=True)
    render.stdout.close()
    _, err = p.communicate()
    render.wait()
    m = re.findall(r"PSNR y:([\d.]+|inf) u:([\d.]+|inf) v:([\d.]+|inf) "
                   r"average:([\d.]+|inf)", err)
    if not m:
        return {"error": "no psnr line"}
    y, u, v, avg = m[-1]
    f = lambda s: None if s == "inf" else float(s)  # noqa: E731
    return {"psnr_y": f(y), "psnr_u": f(u), "psnr_v": f(v),
            "psnr_average": f(avg), "frames_compared": 60}


def encode_only_profile(binary) -> dict:
    """60f raw file -> x264: wall + child CPU seconds, control vs realtime."""
    raw = TMP / "raw60.yuv"
    with open(raw, "wb") as fh:
        subprocess.run([str(binary), "pipe2", "60", "1", "2"], stdout=fh,
                       stderr=subprocess.DEVNULL, check=True)
    out = {}
    for label, params in (("control_wave34extra_t4", WAVE34_EXTRA),
                          ("realtime_nodeblock_chroma0_t4", REALTIME)):
        rows = []
        for _ in range(2):
            r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            t0 = time.perf_counter()
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "verbose", "-f", "rawvideo",
                 "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "60",
                 "-i", str(raw), "-an", *x264(4, params),
                 str(TMP / f"enc_only_{label}.mp4")],
                capture_output=True, text=True)
            wall = time.perf_counter() - t0
            r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
            opts = ""
            for line in r.stderr.splitlines():
                if "options:" in line:
                    opts = line.split("options:")[1].strip()
            deblock = re.search(r"deblock=([\d:]+)", opts)
            chroma = re.search(r"chroma_me=(\d)", opts)
            rows.append({"wall_fps": round(60 / wall, 2),
                         "cpu_s": round(cpu, 3),
                         "cpu_ms_per_frame": round(cpu * 1000 / 60, 1)})
        out[label] = {"runs": rows,
                      "cpu_s_median": round(statistics.median(
                          [r["cpu_s"] for r in rows]), 3),
                      "x264_deblock_option": deblock.group(1) if deblock else None,
                      "x264_chroma_me_option": chroma.group(1) if chroma else None}
        log(f"  encode-only {label:36s} cpu_median="
            f"{out[label]['cpu_s_median']}s/60f deblock="
            f"{out[label]['x264_deblock_option']} chroma_me="
            f"{out[label]['x264_chroma_me_option']}")
    raw.unlink(missing_ok=True)
    return out


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
    binary = TMP / "wave35_a18_raster"
    log(f"wave35 A18-4 4K60 e2e frames/run={FRAMES} rounds={ROUNDS} "
        f"loadavg={os.getloadavg()} cpus={os.cpu_count()}")
    t0 = time.perf_counter()
    run([rustc, "-O", "-C", "opt-level=3", "-C", "lto=fat",
         "-C", "codegen-units=1", "-C", "target-cpu=native",
         "-C", "panic=abort", str(SRC), "-o", str(binary)])
    compile_s = time.perf_counter() - t0
    log(f"compiled {SRC.name} in {compile_s:.1f}s")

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
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(TMP / "frame_t2.ppm"),
         "-vf", "scale=960:540", str(HERE / "wave35_a18_frame.jpg")])
    log(f"  frame hashes differ (motion): {hashes['t0'] != hashes['t2']}")

    profile = encode_only_profile(binary)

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
    log("diagnostics/tradeoffs (120f, not counted):")
    for name, spec in DIAGNOSTICS.items():
        row, out = e2e_once(binary, name, spec, FRAMES)
        diag[name] = row
        last_out[name] = out

    summary = {}
    control = "control_wave34extra_t4"
    for name in names:
        fps = [r["wall_fps"] for r in runs[name]]
        ratios = [runs[name][i]["wall_fps"] / runs[control][i]["wall_fps"]
                  for i in range(ROUNDS)]
        summary[name] = {
            "crf28_quality_matched": True,
            "median_fps": round(statistics.median(fps), 3),
            "best_fps": round(max(fps), 3), "runs_fps": fps,
            "kib_per_frame_median": round(statistics.median(
                [r["kib_per_frame"] for r in runs[name]]), 1),
            "per_round_ratio_vs_control": [round(r, 3) for r in ratios],
            "median_per_round_ratio_vs_control": round(
                statistics.median(ratios), 3)}
    log("\nsummary headline crf28:")
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["median_fps"]):
        log(f"  {name:40s} median={s['median_fps']:6.2f} best={s['best_fps']:6.2f} "
            f"paired_ratio={s['median_per_round_ratio_vs_control']:.3f} "
            f"{s['kib_per_frame_median']} KiB/f")

    best_name = max(summary, key=lambda n: summary[n]["median_fps"])
    best_median = summary[best_name]["median_fps"]
    best_single = max(s["best_fps"] for s in summary.values())
    best_probe = probe(last_out[best_name])
    assert best_probe["width"] == W and best_probe["height"] == H
    assert best_probe["nb_frames"] == FRAMES, best_probe
    log(f"\nbest headline: {best_name} median={best_median} fps probe={best_probe}")
    log(f"gap vs 60: {FPS / best_median:.2f}x median")

    log("PSNR vs raw source (60f):")
    psnr = {}
    for name in [control, "realtime_nodeblock_chroma0_t4",
                 "realtime_deadzone32_TRADEOFF_t4"]:
        psnr[name] = psnr_60(binary, last_out[name])
        log(f"  {name:40s} {psnr[name]}")

    result = {
        "wave": 35, "area": "A18-4 realtime 4K60",
        "criterion": ("e2e render+convert+encode wall fps at native "
                      "3840x2160, >=60 median to flip; headline crf28 "
                      "configs only; segment concat included; "
                      "tradeoff diagnostics never counted"),
        "scene": {"objects": 655, "tris_total": 10576, "upscaling": False,
                  "frame_repeat": False, "half_res": False,
                  "convert": "fused per-face RGB->YUV420p in Rust render",
                  "same_scene_as_wave33_34": True},
        "machine": {"cpu_count": os.cpu_count(),
                    "loadavg_end": [round(v, 2) for v in os.getloadavg()],
                    "ffmpeg": run(["ffmpeg", "-version"]).stdout.splitlines()[0],
                    "rustc": run([rustc, "--version"]).stdout.strip(),
                    "compile_s": round(compile_s, 2),
                    "note": "shared CPU-quota cell, no /dev/dri, no HW "
                            "encoder (nvenc/vaapi/qsv probed wave33); "
                            "absolute wall fps swings ~2x within a "
                            "session, paired ratios + CPU-seconds are "
                            "the honest gain figures"},
        "hw_encoder": {"dev_dri_exists": Path("/dev/dri").exists()},
        "optimization": {
            "bug_fixed": "wave33/34 params had deblock=0, which x264 "
                         "parses as alpha=0 and re-enables deblocking "
                         "(deblock=1:0:0) that ultrafast had off; "
                         "wave35 uses no-deblock=1 (deblock=0:0:0)",
            "added": "chroma-me=0 (skip chroma motion search)",
            "productised": "encoder_pipe.REALTIME_X264_PARAMS + "
                           "realtime_encode_kwargs() + "
                           "encode_frames_parallel() segment-parallel; "
                           "x264-params allowlist extended (realtime "
                           "params previously rejected by easy API)",
            "realtime_x264_params": REALTIME,
            "control_x264_params": WAVE34_EXTRA},
        "render_plus_pipe_devnull_fps": round(pipe_fps, 2),
        "encode_only_profile_60f": profile,
        "frame_sha256": hashes,
        "frame_motion_hash_differs": hashes["t0"] != hashes["t2"],
        "e2e_frames_per_run": FRAMES, "e2e_rounds": ROUNDS,
        "e2e_runs": runs, "e2e_summary": summary,
        "diagnostics_not_counted": diag,
        "psnr_vs_raw_60f": psnr,
        "best_crf28_config": best_name,
        "best_crf28_median_fps": best_median,
        "best_crf28_single_run_fps": best_single,
        "best_config_probe": best_probe,
        "control_config": control,
        "control_median_fps_same_session": summary[control]["median_fps"],
        "wave34_context": {"best_median_fps": 26.633,
                           "config": "seg2_chunk30_t2_extraparams",
                           "note": "different session/load; absolute fps "
                                   "not directly comparable"},
        "ms_per_frame_best_median": round(1000.0 / best_median, 2),
        "realtime_budget_ms": round(1000.0 / FPS, 3),
        "gap_vs_60_median_x": round(FPS / best_median, 3),
        "gap_vs_60_best_single_x": round(FPS / best_single, 3),
        "a18_4_pass_ready": best_median >= FPS,
        "verdict": ("PASS-ready: e2e median >=60fps native 4K crf28"
                    if best_median >= FPS else
                    "NO: deblock bug fixed + chroma-me=0 + slices + "
                    "segment-parallel measured same-session vs wave34 "
                    "control; CPU x264 at 3840x2160 on this quota-shared "
                    "GPU-less cell remains below 60fps e2e. See "
                    "gap_vs_60 and paired ratios."),
    }
    (HERE / "wave35_a18.json").write_text(json.dumps(result, indent=1) + "\n")
    md = [f"# Wave35 A18-4 4K60 — {result['verdict']}", "",
          f"- Best headline: `{best_name}` median **{best_median} fps** "
          f"(best single {best_single}), gap vs 60 = "
          f"{result['gap_vs_60_median_x']}x, "
          f"{result['ms_per_frame_best_median']} ms/frame vs 16.667 budget.",
          f"- Control (wave34 extra params) same-session median: "
          f"{summary[control]['median_fps']} fps.",
          f"- Render+pipe ceiling: {round(pipe_fps, 2)} fps (encode-bound).",
          "- Bug fixed: `deblock=0` re-enabled deblocking "
          "(`deblock=1:0:0`); wave35 `no-deblock=1` + `chroma-me=0`, "
          "productised as `encoder_pipe.realtime_encode_kwargs()` / "
          "`encode_frames_parallel()`.",
          "", "| config | median fps | best | paired ratio vs control | KiB/f |",
          "|---|---|---|---|---|"]
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["median_fps"]):
        md.append(f"| {name} | {s['median_fps']} | {s['best_fps']} | "
                  f"{s['median_per_round_ratio_vs_control']} | "
                  f"{s['kib_per_frame_median']} |")
    md += ["", "Diagnostics (not counted): " +
           ", ".join(f"{k} {v['wall_fps']} fps {v['kib_per_frame']} KiB/f"
                     for k, v in diag.items()),
           "", f"PSNR 60f: {json.dumps(psnr)}",
           f"Encode-only profile: {json.dumps(profile)}",
           f"Probe best: {json.dumps(best_probe)}"]
    (HERE / "wave35_a18.md").write_text("\n".join(md) + "\n")
    log(f"verdict: {result['verdict']}")
    (HERE / "wave35_a18.log").write_text("\n".join(LOG) + "\n")
    for f in TMP.glob("*.mp4"):
        f.unlink(missing_ok=True)
    for f in TMP.glob("*.ppm"):
        f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
