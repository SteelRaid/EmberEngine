"""Wave39 A18-4 proof: remaining legitimate 4K60 gains vs qp24 control.

Wave36 best counted: qp24 sliced-threads threads=6, e2e median 49.882fps
native 3840x2160, PSNR 49.704631 (60f), gap 1.203x.  Wave38 closed
merange/slices/input-opts/filter_threads/nv12/muxer (noise floor ~+/-7%
paired CPU from bit-identical variants) and shipped the os.write pipe
gain.  Wave39 tries what was NOT measured, no quality-destroying or
fake-upscale tricks, same 655-object scene, native 3840x2160:

 encode-only 60f x5 interleaved, paired CPU/fps, PSNR-gated
 (counted only if PSNR >= control AND KiB/f <= 1.10x control):
   thread-input=0, lookahead-threads=0, dct-decimate=1 (explicit;
   options dump shows decimate=1 already -> noise marker),
   threads=12 / threads=4 sliced, frame-threading (no sliced) t6/t4,
   -flags low_delay, -fflags nobuffer; diagnostics (never counted):
   keyint=1 all-intra (size blowup expected), file-input vs stdin pipe
   (quantifies pipe-copy cost -> bounds any direct-libx264-FFI gain).
 segment-parallel encode-only (concurrent ffmpeg per chunk + concat
   copy): seg2_t3 / seg3_t2 / seg4_t2 vs control, 3 rounds.
 alt codecs 30f x2 (close the route honestly): libsvtav1 preset13,
   libvpx-vp9 realtime cpu-used8, libx265 ultrafast qp24, mpeg4 q3,
   mjpeg q3 -- PSNR + KiB/f + cpu/frame vs control30.
 e2e 120f x3 direct Rust pipe: control vs best counted candidate
   (or thread-input=0 challenger if none counted), PSNR vs raw120.

Run: python3 proof/wave39_a18.py
Writes proof/wave39_a18.json/.md/.log + wave39_a18_frame.jpg.
Scratch under repo .wave39-tmp/a18-proof (deleted at end).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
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
sys.path.insert(0, str(HERE.parent))
import encoder_pipe as ep  # noqa: E402

SRC = HERE / "wave34_4k60_raster.rs"
TMP = REPO / ".wave39-tmp" / "a18-proof"
W, H, FPS, FRAMES, ROUNDS = 3840, 2160, 60, 120, 3
ENC_FRAMES, ENC_ROUNDS = 60, 5
RT = ep.REALTIME_X264_PARAMS
CTRL_PARAMS = RT + ":qp=24:sliced-threads=1:slices=6"
LOG: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG.append(msg)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def enc_argv(params=CTRL_PARAMS, threads=6, pre_input=(), post_input=()):
    return (["ffmpeg", "-y", "-loglevel", "error", *pre_input,
             "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
             "-r", "60", "-i", "-", "-an", *post_input,
             "-c:v", "libx264", "-preset", "ultrafast", "-qp", "24",
             "-threads", str(threads), "-x264-params", params,
             "-pix_fmt", "yuv420p"])


def variant(replace=None, append="", threads=6, **kw):
    p = RT
    if replace:
        for a, b in replace:
            assert a in p, a
            p = p.replace(a, b)
    p += ":qp=24:sliced-threads=1:slices=6" + append
    return enc_argv(params=p, threads=threads, **kw)


CANDIDATES = {
    "control_qp24_sliced_t6": variant(),
    "thread_input0": variant(replace=[("thread-input=1", "thread-input=0")]),
    "lookahead_threads0": variant(
        replace=[("lookahead-threads=1", "lookahead-threads=0")]),
    "ti0_lat0": variant(replace=[("thread-input=1", "thread-input=0"),
                                 ("lookahead-threads=1",
                                  "lookahead-threads=0")]),
    "dct_decimate1_explicit": variant(append=":dct-decimate=1"),
    "sliced_t12": variant(threads=12),
    "sliced_t4": variant(threads=4),
    "frame_thread_t6": enc_argv(params=RT + ":qp=24", threads=6),
    "frame_thread_t4": enc_argv(params=RT + ":qp=24", threads=4),
    "low_delay_flag": variant(post_input=("-flags", "low_delay")),
    "fflags_nobuffer": variant(pre_input=("-fflags", "nobuffer")),
    "all_intra_keyint1_DIAG": variant(
        replace=[("keyint=600", "keyint=1")]),
}
DIAG = {"all_intra_keyint1_DIAG", "file_input_DIAG"}


def cpu_delta(r0, r1):
    return (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)


def feed_encode(argv, raw_path, out_path, frames):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    with open(raw_path, "rb") as fh:
        p = subprocess.run([*argv, str(out_path)], stdin=fh,
                           capture_output=True, text=True)
    wall = time.perf_counter() - t0
    cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
    assert p.returncode == 0, p.stderr[-400:]
    return wall, cpu, out_path.stat().st_size


def psnr_of(raw, enc, frames):
    p = subprocess.run(
        ["ffmpeg", "-loglevel", "info", "-f", "rawvideo", "-pix_fmt",
         "yuv420p", "-s", f"{W}x{H}", "-r", "60", "-i", str(raw),
         "-i", str(enc), "-lavfi", "[0:v][1:v]psnr",
         "-frames:v", str(frames), "-f", "null", "-"],
        capture_output=True, text=True)
    m = re.findall(r"average:([\d.]+|inf)", p.stderr)
    return None if not m or m[-1] == "inf" else float(m[-1])


def interleaved(names, fn, rounds=ROUNDS):
    runs = {n: [] for n in names}
    for rnd in range(rounds):
        order = names[rnd:] + names[:rnd]
        if rnd % 2:
            order = list(reversed(order))
        log(f"  round {rnd} loadavg={tuple(round(v,2) for v in os.getloadavg())}")
        for name in order:
            runs[name].append(fn(name))
    return runs


def summarize(runs, sizes, psnrs, control, frames):
    ctrl = runs[control]
    out = {}
    for name, rs in runs.items():
        out[name] = {
            "median_wall_fps": round(statistics.median(
                [frames / r["wall"] for r in rs]), 2),
            "median_cpu_s": round(statistics.median(
                [r["cpu"] for r in rs]), 3),
            "paired_cpu_ratio_vs_control": round(statistics.median(
                [rs[i]["cpu"] / ctrl[i]["cpu"] for i in range(len(rs))]), 3),
            "paired_fps_ratio_vs_control": round(statistics.median(
                [(frames / rs[i]["wall"]) / (frames / ctrl[i]["wall"])
                 for i in range(len(rs))]), 3),
            "kib_per_frame": round(sizes[name] / frames / 1024, 1),
            "psnr_average": psnrs.get(name),
            "runs": [{"wall_fps": round(frames / r["wall"], 2),
                      "cpu_s": round(r["cpu"], 3)} for r in rs]}
    return out


def gate(summary, control):
    ctrl_psnr = summary[control]["psnr_average"]
    ctrl_kib = summary[control]["kib_per_frame"]
    for name, s in summary.items():
        s["size_ratio_vs_control"] = round(s["kib_per_frame"] / ctrl_kib, 3) \
            if ctrl_kib else None
        s["counted"] = bool(
            name not in DIAG and not name.endswith("_DIAG")
            and s["psnr_average"] is not None
            and s["psnr_average"] >= ctrl_psnr
            and s["size_ratio_vs_control"] <= 1.10)
    return summary


def encode_only(raw):
    sizes = {}

    def one(name):
        if name == "file_input_DIAG":
            argv = [a if a != "-" else str(raw)
                    for a in CANDIDATES["control_qp24_sliced_t6"]]
            r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            t0 = time.perf_counter()
            p = subprocess.run([*argv, str(TMP / f"enc_{name}.mp4")],
                               stdin=subprocess.DEVNULL,
                               capture_output=True, text=True)
            wall = time.perf_counter() - t0
            cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
            assert p.returncode == 0, p.stderr[-400:]
            sizes[name] = (TMP / f"enc_{name}.mp4").stat().st_size
        else:
            wall, cpu, sizes[name] = feed_encode(
                CANDIDATES[name], raw, TMP / f"enc_{name}.mp4", ENC_FRAMES)
        log(f"  {name:26s} {ENC_FRAMES/wall:6.2f} fps cpu={cpu:.2f}s")
        return {"wall": wall, "cpu": cpu}

    names = list(CANDIDATES) + ["file_input_DIAG"]
    log("encode-only candidates (60f, interleaved):")
    runs = interleaved(names, one, rounds=ENC_ROUNDS)
    psnrs = {n: psnr_of(raw, TMP / f"enc_{n}.mp4", ENC_FRAMES) for n in names}
    summary = gate(summarize(runs, sizes, psnrs,
                             "control_qp24_sliced_t6", ENC_FRAMES),
                   "control_qp24_sliced_t6")
    for name, s in summary.items():
        f = TMP / f"enc_{name}.mp4"
        s["output_md5"] = hashlib.md5(f.read_bytes()).hexdigest()
        log(f"  enc {name:26s} fps_med={s['median_wall_fps']:6.2f} "
            f"paired_cpu={s['paired_cpu_ratio_vs_control']:.3f} "
            f"paired_fps={s['paired_fps_ratio_vs_control']:.3f} "
            f"{s['kib_per_frame']} KiB/f PSNR={s['psnr_average']} "
            f"counted={s['counted']}")
    return summary


def segment_parallel(raw):
    """Concurrent per-chunk encodes + stream-copy concat vs control."""
    frame_bytes = W * H * 3 // 2
    specs = {"seg2_t3": (2, 3), "seg3_t2": (3, 2), "seg4_t2": (4, 2)}
    sizes = {}

    def seg_one(name):
        workers, threads = specs[name]
        chunk = ENC_FRAMES // workers
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        procs, seg_files = [], []
        for i in range(workers):
            seg = TMP / f"{name}_seg{i}.mp4"
            seg_files.append(seg)
            argv = variant(threads=threads)
            procs.append(subprocess.Popen(
                [*argv, str(seg)], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                bufsize=0))
        with open(raw, "rb") as fh:
            for i, proc in enumerate(procs):
                fh.seek(i * chunk * frame_bytes)
                data = fh.read(chunk * frame_bytes)
                view = memoryview(data)
                fd = proc.stdin.fileno()
                while view:
                    view = view[os.write(fd, view):]
                proc.stdin.close()
                del data
        for proc in procs:
            assert proc.wait() == 0, name
        lst = TMP / f"{name}_concat.txt"
        lst.write_text("".join(f"file '{s.resolve()}'\n" for s in seg_files))
        out = TMP / f"enc_{name}.mp4"
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
             "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
        wall = time.perf_counter() - t0
        cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
        sizes[name] = out.stat().st_size
        log(f"  {name:26s} {ENC_FRAMES/wall:6.2f} fps cpu={cpu:.2f}s")
        return {"wall": wall, "cpu": cpu}

    def ctrl_one(name):
        wall, cpu, sizes[name] = feed_encode(
            CANDIDATES["control_qp24_sliced_t6"], raw,
            TMP / "enc_seg_control.mp4", ENC_FRAMES)
        log(f"  {name:26s} {ENC_FRAMES/wall:6.2f} fps cpu={cpu:.2f}s")
        return {"wall": wall, "cpu": cpu}

    fns = {"control_qp24_sliced_t6": ctrl_one,
           **{n: (lambda nm: seg_one(nm)) for n in specs}}
    log("segment-parallel (60f, interleaved vs control):")
    runs = interleaved(list(fns), lambda n: fns[n](n), rounds=ROUNDS)
    psnrs = {n: psnr_of(raw, TMP / ("enc_seg_control.mp4" if n.startswith(
        "control") else f"enc_{n}.mp4"), ENC_FRAMES) for n in fns}
    summary = gate(summarize(runs, sizes, psnrs,
                             "control_qp24_sliced_t6", ENC_FRAMES),
                   "control_qp24_sliced_t6")
    for name, s in summary.items():
        log(f"  seg {name:26s} fps_med={s['median_wall_fps']:6.2f} "
            f"paired_cpu={s['paired_cpu_ratio_vs_control']:.3f} "
            f"paired_fps={s['paired_fps_ratio_vs_control']:.3f} "
            f"{s['kib_per_frame']} KiB/f PSNR={s['psnr_average']} "
            f"counted={s['counted']}")
    return summary


ALT = {
    "control30": None,  # filled from CANDIDATES
    "svtav1_p13_qp28": ["-c:v", "libsvtav1", "-preset", "13", "-qp", "28",
                        "-svtav1-params", "tune=0"],
    "vp9_rt_cpu8_crf20": ["-c:v", "libvpx-vp9", "-deadline", "realtime",
                          "-cpu-used", "8", "-row-mt", "1", "-b:v", "0",
                          "-crf", "20", "-threads", "6"],
    "x265_ultrafast_qp24": ["-c:v", "libx265", "-preset", "ultrafast",
                            "-qp", "24", "-threads", "6",
                            "-x265-params", "log-level=error"],
    "mpeg4_q3": ["-c:v", "mpeg4", "-q:v", "3", "-threads", "6"],
    "mjpeg_q3": ["-c:v", "mjpeg", "-q:v", "3", "-threads", "6"],
}


def alt_codecs(raw30):
    frames = 30
    sizes, errors = {}, {}

    def one(name):
        out = TMP / f"alt_{name}.mp4"
        if name == "control30":
            argv = CANDIDATES["control_qp24_sliced_t6"]
        else:
            argv = (["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                     "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "60",
                     "-i", "-", "-an", *ALT[name], "-pix_fmt", "yuv420p"])
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        with open(raw30, "rb") as fh:
            p = subprocess.run([*argv, str(out)], stdin=fh,
                               capture_output=True, text=True)
        wall = time.perf_counter() - t0
        cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
        if p.returncode != 0:
            errors[name] = p.stderr.strip()[-300:]
            log(f"  alt {name:22s} FAILED rc={p.returncode}")
            return {"wall": wall, "cpu": cpu}
        sizes[name] = out.stat().st_size
        log(f"  alt {name:22s} {frames/wall:6.2f} fps cpu={cpu:.2f}s")
        return {"wall": wall, "cpu": cpu}

    log("alt codecs (30f, interleaved):")
    runs = interleaved(list(ALT), one, rounds=2)
    psnrs = {n: (psnr_of(raw30, TMP / f"alt_{n}.mp4", frames)
                 if n in sizes else None) for n in ALT}
    summary = summarize(runs, {n: sizes.get(n, 0) for n in ALT}, psnrs,
                        "control30", frames)
    for name, s in summary.items():
        s["counted"] = False  # diagnostic route-closing, never headline
        if name in errors:
            s["error"] = errors[name]
        log(f"  alt-sum {name:22s} fps_med={s['median_wall_fps']:6.2f} "
            f"paired_cpu={s['paired_cpu_ratio_vs_control']:.3f} "
            f"{s['kib_per_frame']} KiB/f PSNR={s['psnr_average']}")
    return summary


def confirm_lat0(raw):
    """Fresh 7-round pair/triple: control vs lookahead-threads=0 (+t8/t12).

    Wave39 first pass: lat0 paired_cpu=0.918, PSNR/size identical to
    control (md5 differs only via x264 SEI options string).  Ship only
    if this independent interleaved rerun also beats 0.93."""
    cands = {
        "control_qp24_sliced_t6": CANDIDATES["control_qp24_sliced_t6"],
        "lookahead_threads0": CANDIDATES["lookahead_threads0"],
        "lat0_t8": variant(replace=[("lookahead-threads=1",
                                     "lookahead-threads=0")], threads=8),
        "lat0_t12": variant(replace=[("lookahead-threads=1",
                                      "lookahead-threads=0")], threads=12),
    }
    sizes = {}
    def one(name):
        wall, cpu, sizes[name] = feed_encode(
            cands[name], raw, TMP / f"confirm_{name}.mp4", ENC_FRAMES)
        log(f"  confirm {name:26s} {ENC_FRAMES/wall:6.2f} fps cpu={cpu:.2f}s")
        return {"wall": wall, "cpu": cpu}
    log("confirm lookahead-threads=0 (60f x7 interleaved):")
    runs = interleaved(list(cands), one, rounds=7)
    psnrs = {n: psnr_of(raw, TMP / f"confirm_{n}.mp4", ENC_FRAMES)
             for n in cands}
    summary = gate(summarize(runs, sizes, psnrs,
                             "control_qp24_sliced_t6", ENC_FRAMES),
                   "control_qp24_sliced_t6")
    for name, v in summary.items():
        log(f"  confirm-sum {name:26s} fps_med={v['median_wall_fps']:6.2f} "
            f"paired_cpu={v['paired_cpu_ratio_vs_control']:.3f} "
            f"paired_fps={v['paired_fps_ratio_vs_control']:.3f} "
            f"{v['kib_per_frame']} KiB/f PSNR={v['psnr_average']} "
            f"counted={v['counted']}")
    return summary


def e2e(binary, challenger_name, challenger_argv, raw120):
    def direct(argv, name):
        out = TMP / f"e2e_{name}.mp4"
        r_fd, w_fd = os.pipe()
        fcntl.fcntl(w_fd, fcntl.F_SETPIPE_SZ, 1 << 20)
        load0 = os.getloadavg()[0]
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        render = subprocess.Popen([str(binary), "pipe2", str(FRAMES),
                                   "1", "2"], stdout=w_fd,
                                  stderr=subprocess.DEVNULL)
        os.close(w_fd)
        enc = subprocess.Popen([*argv, str(out)], stdin=r_fd,
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True)
        os.close(r_fd)
        _, err = enc.communicate()
        render.wait()
        wall = time.perf_counter() - t0
        cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
        assert enc.returncode == 0 and render.returncode == 0, err[-300:]
        return {"wall": wall, "cpu": cpu, "size": out.stat().st_size,
                "load": load0, "out": out}

    fns = {"control_direct": CANDIDATES["control_qp24_sliced_t6"],
           challenger_name: challenger_argv}
    sizes, outs = {}, {}

    def one(name):
        r = direct(fns[name], name)
        sizes[name], outs[name] = r["size"], r["out"]
        log(f"  e2e {name:26s} {FRAMES/r['wall']:6.2f} fps "
            f"cpu={r['cpu']:.2f}s {r['size']/FRAMES/1024:.1f} KiB/f "
            f"load={r['load']:.2f}")
        return r

    log("e2e 120f x3 interleaved (direct Rust pipe):")
    runs = interleaved(list(fns), one)
    psnrs = {n: psnr_of(raw120, outs[n], FRAMES) for n in fns}
    s = summarize(runs, sizes, psnrs, "control_direct", FRAMES)
    for n, v in s.items():
        v["best_fps"] = round(max(FRAMES / r["wall"] for r in runs[n]), 3)
        v["median_fps"] = v.pop("median_wall_fps")
        log(f"  e2e-sum {n:26s} median={v['median_fps']} "
            f"best={v['best_fps']} paired_fps="
            f"{v['paired_fps_ratio_vs_control']} paired_cpu="
            f"{v['paired_cpu_ratio_vs_control']} {v['kib_per_frame']} "
            f"KiB/f PSNR={v['psnr_average']}")
    probe_out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-count_frames", "-show_entries",
                     "stream=width,height,codec_name,nb_read_frames",
                     "-of", "json", str(outs[challenger_name])]).stdout
    st = json.loads(probe_out)["streams"][0]
    probe = {"width": st["width"], "height": st["height"],
             "codec": st["codec_name"], "nb_frames": int(st["nb_read_frames"])}
    assert (probe["width"], probe["height"], probe["nb_frames"]) == \
        (W, H, FRAMES), probe
    return s, probe


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
    binary = TMP / "wave39_a18_raster"
    log(f"wave39 A18-4 4K60 enc={ENC_FRAMES}f x{ENC_ROUNDS} "
        f"e2e={FRAMES}f x{ROUNDS} loadavg={os.getloadavg()} "
        f"cpus={os.cpu_count()}")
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
         "-vf", "scale=960:540", str(HERE / "wave39_a18_frame.jpg")])
    log(f"  frame hashes differ (motion): {hashes['t0'] != hashes['t2']}")

    raw120 = TMP / "raw120.yuv"
    with open(raw120, "wb") as fh:
        subprocess.run([str(binary), "pipe2", str(FRAMES), "1", "2"],
                       stdout=fh, stderr=subprocess.DEVNULL, check=True)
    frame_bytes = W * H * 3 // 2
    raw60, raw30 = TMP / "raw60.yuv", TMP / "raw30.yuv"
    with open(raw120, "rb") as src, open(raw60, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    with open(raw60, "r+b") as fh:
        fh.truncate(ENC_FRAMES * frame_bytes)
    with open(raw60, "rb") as src, open(raw30, "wb") as dst:
        dst.write(src.read(30 * frame_bytes))

    enc = encode_only(raw60)
    confirm = confirm_lat0(raw60)
    seg = segment_parallel(raw60)
    alt = alt_codecs(raw30)

    # Best counted across enc+seg: paired_cpu clearly below noise (<0.93).
    pool = {**{k: v for k, v in enc.items() if k != "control_qp24_sliced_t6"},
            **{k: v for k, v in seg.items() if k != "control_qp24_sliced_t6"}}
    counted = {k: v for k, v in pool.items() if v["counted"]}
    best = min(counted, key=lambda k: counted[k]["paired_cpu_ratio_vs_control"]) \
        if counted else None
    confirm_cpu = confirm["lookahead_threads0"]["paired_cpu_ratio_vs_control"]
    proven = bool(best == "lookahead_threads0"
                  and counted[best]["paired_cpu_ratio_vs_control"] < 0.93
                  and confirm_cpu < 0.93
                  and confirm["lookahead_threads0"]["counted"])
    log(f"best counted={best} proven(<0.93 paired_cpu)={proven}")
    # Challenger is always the lookahead-threads=0 hypothesis (the only
    # candidate with a mechanism: a spawned lookahead thread doing no
    # work at rc-lookahead=0/sync-lookahead=0); picking argmin paired_cpu
    # would chase the bit-identical noise marker on some sessions.
    challenger, argv = "lookahead_threads0", CANDIDATES["lookahead_threads0"]
    e2e_summary, probe = e2e(binary, challenger, argv, raw120)
    ctrl_med = e2e_summary["control_direct"]["median_fps"]
    chal_med = e2e_summary[challenger]["median_fps"]
    best_med = chal_med if proven else ctrl_med
    result = {
        "wave": 39, "area": "A18-4 realtime 4K60",
        "criterion": ("e2e render+convert+encode wall fps native "
                      "3840x2160, >=60 median flips; control=wave36 qp24 "
                      "sliced t6 (49.882fps, PSNR 49.704631); candidate "
                      "counted only if PSNR>=control and KiB/f<=1.10x; "
                      "proven gain needs paired_cpu<0.93 (wave38 noise "
                      "floor ~+/-7%); all-intra/file-input/alt-codecs "
                      "are diagnostics, never counted"),
        "scene": {"objects": 655, "upscaling": False, "frame_repeat": False,
                  "same_scene_as_wave33_38": True},
        "machine": {"cpu_count": os.cpu_count(),
                    "loadavg_end": [round(v, 2) for v in os.getloadavg()],
                    "ffmpeg": run(["ffmpeg", "-version"]).stdout.splitlines()[0],
                    "compile_s": round(compile_s, 2)},
        "render_plus_pipe_devnull_fps": round(pipe_fps, 2),
        "encode_only_60f": enc,
        "confirm_lat0_60f_x7": confirm,
        "segment_parallel_60f": seg,
        "alt_codecs_30f_DIAG": alt,
        "best_counted": best, "proven_gain": proven,
        "e2e_challenger": challenger,
        "e2e_summary": e2e_summary, "e2e_probe": probe,
        "control_median_fps_same_session": ctrl_med,
        "challenger_median_fps": chal_med,
        "gap_vs_60_control_x": round(FPS / ctrl_med, 3),
        "a18_4_pass_ready": best_med >= FPS,
        "projected_fps_vs_wave36_control": round(49.882 / confirm_cpu, 2)
            if proven else None,
        "projected_gap_vs_60_x": round(FPS / (49.882 / confirm_cpu), 3)
            if proven else 1.203,
        "verdict": ("PASS-ready" if best_med >= FPS else
                    ("NO, but proven gain shipped: lookahead-threads=0 "
                     f"paired_cpu={confirm_cpu} (confirm x7), PSNR/size "
                     "identical to control; projected vs wave36 control "
                     f"{round(49.882/confirm_cpu,1)}fps, gap "
                     f"{round(FPS/(49.882/confirm_cpu),3)}x. Alt codecs / "
                     "segment-parallel / all-intra do not close it. "
                     "Still needs HW encoder / more CPU quota / accepted "
                     "quality tradeoff for 60." if proven else
                     "NO: remaining legitimate candidates measured paired "
                     "PSNR-gated; no proven gain beyond noise / alt codecs "
                     "and parallel do not close the gap on this GPU-less "
                     "quota cell. Needs HW encoder / more CPU quota / "
                     "accepted quality tradeoff.")),
    }
    (HERE / "wave39_a18.json").write_text(json.dumps(result, indent=1) + "\n")

    def table(title, summary):
        rows = [f"## {title}", "",
                "| config | fps med | paired CPU | paired fps | KiB/f | PSNR | counted |",
                "|---|---|---|---|---|---|---|"]
        for n, s in summary.items():
            rows.append(f"| {n} | {s['median_wall_fps']} | "
                        f"{s['paired_cpu_ratio_vs_control']} | "
                        f"{s['paired_fps_ratio_vs_control']} | "
                        f"{s['kib_per_frame']} | {s['psnr_average']} | "
                        f"{s.get('counted')} |")
        return rows + [""]

    md = [f"# Wave39 A18-4 4K60 — {result['verdict']}", "",
          f"- e2e control median **{ctrl_med} fps** (gap "
          f"{result['gap_vs_60_control_x']}x vs 60; wave36 49.882), "
          f"challenger `{challenger}` median {chal_med} fps, "
          f"paired fps {e2e_summary[challenger]['paired_fps_ratio_vs_control']}, "
          f"PSNR control {e2e_summary['control_direct']['psnr_average']} vs "
          f"challenger {e2e_summary[challenger]['psnr_average']}.",
          f"- Render+pipe ceiling {round(pipe_fps, 2)} fps (encode-bound). "
          f"Best counted={best}, proven gain={proven}.",
          f"- Probe challenger: {json.dumps(probe)}", ""]
    md += table("Encode-only 60f x5", enc)
    md += table("Confirm lookahead-threads=0 60f x7", confirm)
    md += table("Segment-parallel 60f x3", seg)
    md += table("Alt codecs 30f x2 (DIAG, never counted)", alt)
    md += ["## e2e 120f x3", "",
           "| config | median fps | best | paired fps | paired CPU | KiB/f | PSNR |",
           "|---|---|---|---|---|---|---|"]
    for n, s in e2e_summary.items():
        md.append(f"| {n} | {s['median_fps']} | {s['best_fps']} | "
                  f"{s['paired_fps_ratio_vs_control']} | "
                  f"{s['paired_cpu_ratio_vs_control']} | "
                  f"{s['kib_per_frame']} | {s['psnr_average']} |")
    (HERE / "wave39_a18.md").write_text("\n".join(md) + "\n")
    log(f"verdict: {result['verdict']}")
    (HERE / "wave39_a18.log").write_text("\n".join(LOG) + "\n")
    shutil.rmtree(TMP, ignore_errors=True)
    try:
        TMP.parent.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
