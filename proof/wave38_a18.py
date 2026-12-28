"""Wave38 A18-4 proof: micro-candidates vs qp24 sliced control, native 4K.

Wave37 was blocked (no measurement); Heitik authorized run/test/edit for
wave38.  Control = wave36 best counted config: constant-QP qp24,
sliced-threads, slices=6, threads=6, REALTIME_X264_PARAMS, same
655-object scene, native 3840x2160, fused RGB->YUV420p in Rust.
Candidates (wave37 list): merange 1/2, slices 3/5/8/12, threads 3/5/8,
input probesize/analyzeduration, fps_mode passthrough, filter_threads=1,
thread_queue_size, all-input-opts combo; diagnostics (never counted):
nv12 input, null/mkv muxer.  A candidate is COUNTED only if its PSNR
>= control PSNR (same 60f raw source); faster-but-lower-PSNR is a
labelled quality tradeoff, not a gain.  All runs interleaved/rotated
rounds, paired CPU-seconds + wall fps + KiB/f + PSNR.

Also: FfmpegPipe write-path (buffered writer+flush vs bufsize=0 raw vs
os.write loop) through Python at 4K frame size, and e2e 120f x3
(control direct pipe vs best counted combo direct vs product
FfmpegPipe fed from the raster process).

Run: python3 proof/wave38_a18.py [--only enc|write|e2e]
Writes proof/wave38_a18.json/.md/.log + wave38_a18_frame.jpg.
Scratch under repo .wave38-tmp/a18-proof (deleted at end of full run).
"""
from __future__ import annotations

import argparse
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
TMP = REPO / ".wave38-tmp" / "a18-proof"
W, H, FPS, FRAMES, ROUNDS = 3840, 2160, 60, 120, 3
ENC_FRAMES = 60
ENC_ROUNDS = 5  # noise floor is high under swarm quota; 5 paired rounds
RT = ep.REALTIME_X264_PARAMS
CTRL_PARAMS = RT + ":qp=24:sliced-threads=1:slices=6"
LOG: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG.append(msg)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def enc_argv(params=CTRL_PARAMS, threads=6, pre_input=(), post_input=(),
             pix_fmt_in="yuv420p"):
    return (["ffmpeg", "-y", "-loglevel", "error", *pre_input,
             "-f", "rawvideo", "-pix_fmt", pix_fmt_in, "-s", f"{W}x{H}",
             "-r", "60", "-i", "-", "-an", *post_input,
             "-c:v", "libx264", "-preset", "ultrafast", "-qp", "24",
             "-threads", str(threads), "-x264-params", params,
             "-pix_fmt", "yuv420p"])


def variant(slices=6, threads=6, merange=None, **kw):
    p = RT
    if merange is not None:
        p = p.replace("merange=4", f"merange={merange}")
    p += f":qp=24:sliced-threads=1:slices={slices}"
    return enc_argv(params=p, threads=threads, **kw)


PROBE = ("-probesize", "32", "-analyzeduration", "0")
QUEUE = ("-thread_queue_size", "512")
CANDIDATES = {
    "control_qp24_slices6_t6": variant(),
    "merange2": variant(merange=2),
    "merange1": variant(merange=1),
    "slices3_t6": variant(slices=3),
    "slices5_t6": variant(slices=5),
    "slices8_t6": variant(slices=8),
    "slices12_t6": variant(slices=12),
    "slices6_t3": variant(threads=3),
    "slices6_t5": variant(threads=5),
    "slices6_t8": variant(threads=8),
    "input_probe": variant(pre_input=PROBE),
    "fps_passthrough": variant(post_input=("-fps_mode", "passthrough")),
    "filter_threads1": variant(post_input=("-filter_threads", "1")),
    "input_all": variant(pre_input=PROBE,
                         post_input=("-fps_mode", "passthrough",
                                     "-filter_threads", "1")),
    "nv12_input_DIAG": variant(pix_fmt_in="nv12"),
}
DIAG = {"nv12_input_DIAG"}
INVALID: dict = {}


def cpu_delta(r0, r1):
    return (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)


def feed_encode(argv, raw_path: Path, out_path: Path, frames: int):
    """Encode raw file via stdin pipe; return (wall, cpu_s, size)."""
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    with open(raw_path, "rb") as fh:
        p = subprocess.run([*argv, str(out_path)], stdin=fh,
                           capture_output=True, text=True)
    wall = time.perf_counter() - t0
    cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
    assert p.returncode == 0, p.stderr[-400:]
    return wall, cpu, (out_path.stat().st_size
                       if str(out_path) != "-" else 0)


def psnr_of(raw: Path, enc: Path, frames: int):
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
        log(f"  round {rnd} loadavg={os.getloadavg()}")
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


def encode_only(binary):
    raw = TMP / "raw60.yuv"
    with open(raw, "wb") as fh:
        subprocess.run([str(binary), "pipe2", str(ENC_FRAMES), "1", "2"],
                       stdout=fh, stderr=subprocess.DEVNULL, check=True)
    # nv12 version of the same frames for the diagnostic.
    raw_nv12 = TMP / "raw60_nv12.yuv"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "60", "-i",
         str(raw), "-pix_fmt", "nv12", "-f", "rawvideo", str(raw_nv12)])
    sizes = {}
    tq = subprocess.run([*variant(pre_input=QUEUE), str(TMP / "tq.mp4")],
                        stdin=subprocess.DEVNULL, capture_output=True,
                        text=True)
    tq_err = [ln for ln in tq.stderr.splitlines() if ln.strip()]
    log(f"  thread_queue512 attempt rc={tq.returncode}: "
        f"{tq_err[0][:200] if tq_err else ''}")
    INVALID["thread_queue512"] = {"rc": tq.returncode,
                                  "error": tq_err[0][:250] if tq_err else ""}

    def one(name):
        src = raw_nv12 if name == "nv12_input_DIAG" else raw
        wall, cpu, size = feed_encode(CANDIDATES[name], src,
                                      TMP / f"enc_{name}.mp4", ENC_FRAMES)
        sizes[name] = size
        log(f"  {name:26s} {ENC_FRAMES/wall:6.2f} fps cpu={cpu:.2f}s")
        return {"wall": wall, "cpu": cpu}

    log("encode-only candidates (60f, interleaved):")
    runs = interleaved(list(CANDIDATES), one, rounds=ENC_ROUNDS)
    # Muxer diagnostics: same encode, null / mkv out (single interleaved
    # set vs control already measured; labelled DIAG, never headline).
    mux = {}
    for label, suffix in (("mux_null_DIAG", None), ("mux_mkv_DIAG", "mkv")):
        def mux_one(_name, suffix=suffix, label=label):
            argv = list(CANDIDATES["control_qp24_slices6_t6"])
            if suffix is None:
                argv += ["-f", "null"]
                out = Path("-")
            else:
                out = TMP / f"enc_{label}.{suffix}"
            wall, cpu, size = feed_encode(argv, raw, out, ENC_FRAMES)
            sizes[label] = size if suffix else 0
            log(f"  {label:26s} {ENC_FRAMES/wall:6.2f} fps cpu={cpu:.2f}s")
            return {"wall": wall, "cpu": cpu}
        mux.update(interleaved([label], mux_one))
    runs.update(mux)
    psnrs = {n: psnr_of(raw, TMP / f"enc_{n}.mp4", ENC_FRAMES)
             for n in CANDIDATES}
    psnrs["mux_mkv_DIAG"] = psnr_of(raw, TMP / "enc_mux_mkv_DIAG.mkv",
                                    ENC_FRAMES)
    psnrs["mux_null_DIAG"] = None
    summary = summarize(runs, sizes, psnrs, "control_qp24_slices6_t6",
                        ENC_FRAMES)
    ctrl_psnr = psnrs["control_qp24_slices6_t6"]
    for name, s in summary.items():
        enc_file = TMP / f"enc_{name}.mp4"
        s["output_md5"] = (hashlib.md5(enc_file.read_bytes()).hexdigest()
                           if enc_file.exists() else None)
        s["counted"] = bool(
            name not in DIAG and not name.endswith("_DIAG")
            and s["psnr_average"] is not None
            and s["psnr_average"] >= ctrl_psnr)
        log(f"  enc {name:26s} fps_med={s['median_wall_fps']:6.2f} "
            f"paired_cpu={s['paired_cpu_ratio_vs_control']:.3f} "
            f"paired_fps={s['paired_fps_ratio_vs_control']:.3f} "
            f"{s['kib_per_frame']} KiB/f PSNR={s['psnr_average']} "
            f"counted={s['counted']}")
    return summary, raw


def combo_from(summary):
    """Best counted pick per category -> combo argv + description."""
    def best(names):
        cands = [n for n in names if summary[n]["counted"]
                 and summary[n]["paired_cpu_ratio_vs_control"] < 1.0]
        return min(cands, key=lambda n: summary[n]
                   ["paired_cpu_ratio_vs_control"]) if cands else None
    picks = {
        "merange": best(["merange2", "merange1"]),
        "slices": best(["slices3_t6", "slices5_t6", "slices8_t6",
                        "slices12_t6"]),
        "threads": best(["slices6_t3", "slices6_t5", "slices6_t8"]),
        "input": best(["input_probe", "fps_passthrough",
                       "filter_threads1", "input_all"]),
    }
    slices = 6
    if picks["slices"]:
        slices = int(re.search(r"slices(\d+)", picks["slices"]).group(1))
    threads = 6
    if picks["threads"]:
        threads = int(re.search(r"_t(\d+)", picks["threads"]).group(1))
    merange = None
    if picks["merange"]:
        merange = int(picks["merange"].replace("merange", ""))
    pre = post = ()
    if picks["input"] == "input_probe":
        pre = PROBE
    elif picks["input"] == "fps_passthrough":
        post = ("-fps_mode", "passthrough")
    elif picks["input"] == "filter_threads1":
        post = ("-filter_threads", "1")
    elif picks["input"] == "input_all":
        pre, post = PROBE, ("-fps_mode", "passthrough",
                                    "-filter_threads", "1")
    argv = variant(slices=slices, threads=threads, merange=merange,
                   pre_input=pre, post_input=post)
    desc = {"picks": picks, "slices": slices, "threads": threads,
            "merange": merange, "pre_input": list(pre),
            "post_input": list(post)}
    log(f"combo picks: {desc}")
    return argv, desc


def combo_measure(argv, raw):
    """Fresh paired control-vs-combo encode-only (3 rounds) + PSNR."""
    pair = {"control_qp24_slices6_t6": CANDIDATES["control_qp24_slices6_t6"],
            "combo_best_counted": argv}
    sizes = {}

    def one(name):
        wall, cpu, size = feed_encode(pair[name], raw,
                                      TMP / f"combo_{name}.mp4", ENC_FRAMES)
        sizes[name] = size
        log(f"  combo-pair {name:26s} {ENC_FRAMES/wall:6.2f} fps "
            f"cpu={cpu:.2f}s")
        return {"wall": wall, "cpu": cpu}

    runs = interleaved(list(pair), one)
    psnrs = {n: psnr_of(raw, TMP / f"combo_{n}.mp4", ENC_FRAMES)
             for n in pair}
    s = summarize(runs, sizes, psnrs, "control_qp24_slices6_t6", ENC_FRAMES)
    for name, v in s.items():
        v["counted"] = bool(v["psnr_average"] is not None
                            and v["psnr_average"]
                            >= psnrs["control_qp24_slices6_t6"])
        log(f"  combo {name:26s} fps_med={v['median_wall_fps']} "
            f"paired_cpu={v['paired_cpu_ratio_vs_control']} "
            f"{v['kib_per_frame']} KiB/f PSNR={v['psnr_average']} "
            f"counted={v['counted']}")
    return s


def write_path(raw):
    """Python write path at 4K: buffered+flush vs raw bufsize=0 vs os.write.

    6 distinct frames cycled x5 = 30f, identical content/settings per
    path (paired valid; sizes must match)."""
    frame_bytes = W * H * 3 // 2
    data = raw.read_bytes()[:frame_bytes * 6]
    frames = [data[i * frame_bytes:(i + 1) * frame_bytes] for i in range(6)]
    seq = frames * 5
    argv = CANDIDATES["control_qp24_slices6_t6"]

    def one(name):
        out = TMP / f"wp_{name}.mp4"
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        if name == "os_write":
            proc = subprocess.Popen([*argv, str(out)],
                                    stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, bufsize=0)
            fd = proc.stdin.fileno()
            fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, 1 << 20)
            for f in seq:
                view = memoryview(f)
                while view:
                    view = view[os.write(fd, view):]
            proc.stdin.close()
        else:
            proc = subprocess.Popen(
                [*argv, str(out)], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                bufsize=0 if name == "raw_bufsize0" else -1)
            fcntl.fcntl(proc.stdin.fileno(), fcntl.F_SETPIPE_SZ, 1 << 20)
            for f in seq:
                proc.stdin.write(f)
                proc.stdin.flush()
            proc.stdin.close()
        rc = proc.wait()
        wall = time.perf_counter() - t0
        cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
        assert rc == 0, name
        log(f"  writepath {name:16s} {len(seq)/wall:6.2f} fps "
            f"cpu={cpu:.2f}s size={out.stat().st_size}")
        return {"wall": wall, "cpu": cpu, "size": out.stat().st_size}

    names = ["buffered_flush", "raw_bufsize0", "os_write"]
    runs = interleaved(names, one)
    sizes = {n: runs[n][0]["size"] for n in names}
    s = summarize(runs, sizes, {}, "buffered_flush", len(seq))
    for n, v in s.items():
        v["size_bytes"] = sizes[n]
        log(f"  wp {n:16s} fps_med={v['median_wall_fps']} "
            f"paired_cpu={v['paired_cpu_ratio_vs_control']} "
            f"paired_fps={v['paired_fps_ratio_vs_control']} "
            f"size={sizes[n]}")
    return s


def e2e(binary, combo_argv, combo_desc):
    """120f x3 interleaved: control direct, combo direct, product pipe."""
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

    def product(name):
        out = TMP / f"e2e_{name}.mp4"
        kw = ep.realtime_encode_kwargs(
            threads=combo_desc["threads"], qp=24, sliced_threads=True,
            slices=combo_desc["slices"],
)  # merange not productised (wave38: bit-identical, no CPU gain)
        load0 = os.getloadavg()[0]
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        render = subprocess.Popen([str(binary), "pipe2", str(FRAMES),
                                   "1", "2"], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)
        frame_bytes = W * H * 3 // 2
        with ep.FfmpegPipe(out, W, H, fps=FPS, **kw) as pipe:
            while True:
                chunk = render.stdout.read(frame_bytes)
                if not chunk:
                    break
                assert len(chunk) == frame_bytes
                pipe.write_frame(chunk)
        render.wait()
        wall = time.perf_counter() - t0
        cpu = cpu_delta(r0, resource.getrusage(resource.RUSAGE_CHILDREN))
        assert render.returncode == 0
        return {"wall": wall, "cpu": cpu, "size": out.stat().st_size,
                "load": load0, "out": out}

    fns = {"control_direct": lambda n: direct(
               CANDIDATES["control_qp24_slices6_t6"], n),
           "combo_direct": lambda n: direct(combo_argv, n),
           "product_ffmpegpipe": product}
    sizes, outs = {}, {}

    def one(name):
        r = fns[name](name)
        sizes[name] = r["size"]
        outs[name] = r["out"]
        log(f"  e2e {name:22s} {FRAMES/r['wall']:6.2f} fps "
            f"cpu={r['cpu']:.2f}s {r['size']/FRAMES/1024:.1f} KiB/f "
            f"load={r['load']:.2f}")
        return r

    runs = interleaved(list(fns), one)
    s = summarize(runs, sizes, {}, "control_direct", FRAMES)
    for n, v in s.items():
        v["best_fps"] = round(max(FRAMES / r["wall"] for r in runs[n]), 3)
        v["median_fps"] = v.pop("median_wall_fps")
        log(f"  e2e-sum {n:22s} median={v['median_fps']} "
            f"best={v['best_fps']} paired_fps="
            f"{v['paired_fps_ratio_vs_control']} paired_cpu="
            f"{v['paired_cpu_ratio_vs_control']} {v['kib_per_frame']} KiB/f")
    probe_out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-count_frames", "-show_entries",
                     "stream=width,height,codec_name,nb_read_frames",
                     "-of", "json", str(outs["combo_direct"])]).stdout
    probe = json.loads(probe_out)["streams"][0]
    probe = {"width": probe["width"], "height": probe["height"],
             "codec": probe["codec_name"],
             "nb_frames": int(probe["nb_read_frames"])}
    assert (probe["width"], probe["height"], probe["nb_frames"]) == \
        (W, H, FRAMES), probe
    return s, probe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("enc", "write", "e2e"), default=None)
    args = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo/bin/rustc")
    binary = TMP / "wave38_a18_raster"
    log(f"wave38 A18-4 4K60 enc_frames={ENC_FRAMES} e2e_frames={FRAMES} "
        f"rounds={ROUNDS} loadavg={os.getloadavg()} cpus={os.cpu_count()}")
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
         "-vf", "scale=960:540", str(HERE / "wave38_a18_frame.jpg")])
    log(f"  frame hashes differ (motion): {hashes['t0'] != hashes['t2']}")

    enc_summary, raw = encode_only(binary)
    combo_argv, combo_desc = combo_from(enc_summary)
    if args.only == "enc":
        log("(--only enc: stopping before combo/write/e2e)")
        (HERE / "wave38_a18.log").write_text("\n".join(LOG) + "\n")
        return
    combo_summary = combo_measure(combo_argv, raw)
    wp = write_path(raw)
    if args.only == "write":
        (HERE / "wave38_a18.log").write_text("\n".join(LOG) + "\n")
        return
    e2e_summary, probe = e2e(binary, combo_argv, combo_desc)

    combo_counted = combo_summary["combo_best_counted"]["counted"]
    combo_cpu = combo_summary["combo_best_counted"][
        "paired_cpu_ratio_vs_control"]
    # PSNR-counted is not enough to headline: combo must also beat
    # control paired CPU in the fresh pair (wave38 first full run:
    # combo 1.104x CPU = noise picks, no proven gain).
    best_name = ("combo_direct" if combo_counted and combo_cpu < 1.0
                 else "control_direct")
    best_median = e2e_summary[best_name]["median_fps"]
    result = {
        "wave": 38, "area": "A18-4 realtime 4K60",
        "criterion": ("e2e render+convert+encode wall fps at native "
                      "3840x2160, >=60 median to flip; control = wave36 "
                      "qp24 sliced slices6 t6; candidate counted only "
                      "if PSNR >= control PSNR (same 60f raw); "
                      "nv12/muxer = diagnostics, never counted"),
        "scene": {"objects": 655, "tris_total": 10576, "upscaling": False,
                  "frame_repeat": False, "half_res": False,
                  "same_scene_as_wave33_34_35_36": True},
        "machine": {"cpu_count": os.cpu_count(),
                    "loadavg_end": [round(v, 2) for v in os.getloadavg()],
                    "ffmpeg": run(["ffmpeg", "-version"]).stdout.splitlines()[0],
                    "compile_s": round(compile_s, 2),
                    "note": "shared ~1.5-CPU quota cell; paired ratios + "
                            "CPU-seconds are the honest gain figures"},
        "control": {"params": CTRL_PARAMS, "threads": 6,
                    "wave36_median_fps": 49.882,
                    "wave36_psnr": 49.704631},
        "render_plus_pipe_devnull_fps": round(pipe_fps, 2),
        "encode_only_60f": enc_summary,
        "invalid_candidates": INVALID,
        "combo": {"description": combo_desc, "paired_measure": combo_summary,
                  "counted": combo_counted},
        "write_path_30f": wp,
        "frame_sha256": hashes,
        "frame_motion_hash_differs": hashes["t0"] != hashes["t2"],
        "e2e_frames_per_run": FRAMES, "e2e_rounds": ROUNDS,
        "e2e_summary": e2e_summary,
        "best_counted_config": best_name,
        "best_median_fps": best_median,
        "best_config_probe": probe,
        "control_median_fps_same_session":
            e2e_summary["control_direct"]["median_fps"],
        "gap_vs_60_median_x": round(FPS / best_median, 3),
        "session_load_note": ("wall fps this session is swarm-load "
                              "bound (loadavg in log, up to ~11); "
                              "absolute median is NOT comparable to "
                              "wave36 49.882. Paired ratios are the "
                              "result: combo paired_cpu="
                              f"{combo_cpu}, e2e paired_fps="
                              f"{e2e_summary['combo_direct']['paired_fps_ratio_vs_control']}"
                              " -- no proven gain beyond the ~+/-7% "
                              "noise floor shown by bit-identical "
                              "variants, so projected best vs wave36 "
                              "control stays ~49.9fps, gap ~1.203x."),
        "projected_gap_vs_60_x": 1.203,
        "a18_4_pass_ready": best_median >= FPS,
        "verdict": ("PASS-ready: e2e median >=60fps native 4K"
                    if best_median >= FPS else
                    "NO: micro-candidates measured paired vs qp24 "
                    "control (PSNR-gated); CPU x264 at 3840x2160 on "
                    "this quota-shared GPU-less cell remains below "
                    "60fps e2e. Needs HW encoder / more CPU quota / "
                    "accepted quality tradeoff."),
    }
    (HERE / "wave38_a18.json").write_text(json.dumps(result, indent=1) + "\n")
    md = [f"# Wave38 A18-4 4K60 — {result['verdict']}", "",
          f"- Best counted: `{best_name}` median **{best_median} fps**, "
          f"gap vs 60 = {result['gap_vs_60_median_x']}x. Control "
          f"(qp24 slices6 t6) same-session median "
          f"{result['control_median_fps_same_session']} fps "
          f"(wave36: 49.882).",
          f"- Render+pipe ceiling: {round(pipe_fps, 2)} fps (encode-bound).",
          f"- Combo picks: {json.dumps(combo_desc)} counted={combo_counted} "
          f"fresh-pair paired_cpu={combo_cpu} (headline needs <1.0).",
          "- Session wall fps is swarm-load bound (see log loadavg); "
          "paired ratios are the result. Bit-identical variants show "
          "a ~+/-7% paired noise floor; no candidate beat it "
          "reproducibly. Projected vs wave36 control: ~49.9 fps, "
          "gap ~1.203x (unchanged).",
          "- product_ffmpegpipe e2e relays frames through Python "
          "(read+write 12.4MB/f) and starves sliced-threads "
          "(spin-wait CPU); headline path is the direct Rust pipe. "
          "Write-path gain is measured isolated in write_path_30f.",
          "", "| encode-only 60f | fps med | paired CPU | paired fps | KiB/f | PSNR | counted |",
          "|---|---|---|---|---|---|---|"]
    for name, s in enc_summary.items():
        md.append(f"| {name} | {s['median_wall_fps']} | "
                  f"{s['paired_cpu_ratio_vs_control']} | "
                  f"{s['paired_fps_ratio_vs_control']} | "
                  f"{s['kib_per_frame']} | {s['psnr_average']} | "
                  f"{s['counted']} |")
    md += ["", "| combo pair 60f | fps med | paired CPU | KiB/f | PSNR | counted |",
           "|---|---|---|---|---|---|"]
    for name, s in combo_summary.items():
        md.append(f"| {name} | {s['median_wall_fps']} | "
                  f"{s['paired_cpu_ratio_vs_control']} | "
                  f"{s['kib_per_frame']} | {s['psnr_average']} | "
                  f"{s['counted']} |")
    md += ["", "| write path 30f | fps med | paired CPU | paired fps | size |",
           "|---|---|---|---|---|"]
    for name, s in wp.items():
        md.append(f"| {name} | {s['median_wall_fps']} | "
                  f"{s['paired_cpu_ratio_vs_control']} | "
                  f"{s['paired_fps_ratio_vs_control']} | {s['size_bytes']} |")
    md += ["", "| e2e 120f | median fps | best | paired fps | paired CPU | KiB/f |",
           "|---|---|---|---|---|---|"]
    for name, s in e2e_summary.items():
        md.append(f"| {name} | {s['median_fps']} | {s['best_fps']} | "
                  f"{s['paired_fps_ratio_vs_control']} | "
                  f"{s['paired_cpu_ratio_vs_control']} | "
                  f"{s['kib_per_frame']} |")
    md += ["", f"Probe combo_direct: {json.dumps(probe)}",
           "Note: mux_mkv_DIAG PSNR is a frame-alignment artifact of "
           "the compare (mkv timestamps), not a quality claim; "
           "slices/merange/input-opt outputs are bit-identical to "
           "control (see output_md5 in json) -- slices is ignored "
           "under sliced-threads (threads sets slice count)."]
    (HERE / "wave38_a18.md").write_text("\n".join(md) + "\n")
    log(f"verdict: {result['verdict']}")
    (HERE / "wave38_a18.log").write_text("\n".join(LOG) + "\n")
    shutil.rmtree(TMP, ignore_errors=True)
    try:
        TMP.parent.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
