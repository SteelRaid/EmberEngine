"""Benchmark: PNG-sequence output vs direct ffmpeg encoder pipe.

Same frames, same resolution, same encode settings (libx264, crf 18,
yuv420p) for the head-to-head; ``pipe_veryfast`` is reported separately
because it changes the x264 preset. Order rotates/reverses each round
(ABC / CBA / ABC ...) to cancel machine-load drift; medians reported.

    python3 contrib/ashen_easy/benchmark_encoder_pipe.py \
        --frames 18 --rounds 3 --json-out proof/encoder_pipe_benchmark.json

Frames are a deterministic synthetic "scene" (smooth photo-like base +
moving subject) generated on the fly, one at a time -- generation cost
is identical in every path and measured/reported separately. This
benchmarks the *output* path only; renderer time is common to both and
excluded. Quality: PSNR of each decoded mp4 vs the source frames, plus
lossless-pipe pixel-exactness (small, separate check).
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoder_pipe as ep  # noqa: E402
import output as easy_output  # noqa: E402


def make_base(width, height):
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(7)
    small = (rng.random((max(8, height // 8), max(8, width // 8), 3)) * 40)
    base = np.asarray(Image.fromarray(small.astype(np.uint8)).resize(
        (width, height), Image.BICUBIC)).astype(np.int16)
    grad = np.linspace(40, 180, height, dtype=np.int16)[:, None, None]
    sky = np.linspace(0, 60, width, dtype=np.int16)[None, :, None]
    return np.clip(base + grad + sky, 0, 255).astype(np.uint8)


FRAME_FILES = None  # optional real rendered .npy frames (--frames-dir)


def frames(base, count):
    """Yield frames: real .npy files if set, else synthetic scene."""
    if FRAME_FILES is not None:
        import numpy as np
        for path in FRAME_FILES[:count]:
            yield np.load(path)
        return
    h, w = base.shape[:2]
    for i in range(count):
        frame = base.copy()
        x = (i * 37) % max(1, w - 220)
        y = (i * 13) % max(1, h - 180)
        frame[y:y + 160, x:x + 200] = (245, 220, 180)
        frame[y + 20:y + 60, x + 20:x + 180] = (30, 60, 120)
        yield frame


def run_png_sequence(base, count, work: Path, width, height, fps):
    """Current path: core-style PIL PNG per frame, then output.mux."""
    from PIL import Image
    seq = work / "frames"
    if seq.exists():
        shutil.rmtree(seq)
    seq.mkdir(parents=True)
    out = work / "png_seq.mp4"
    out.unlink(missing_ok=True)
    t0 = time.perf_counter()
    png_bytes = 0
    for i, frame in enumerate(frames(base, count)):
        path = seq / f"frame_{i:06d}.png"
        Image.fromarray(frame).save(path, format="PNG")  # core save_png
        png_bytes += path.stat().st_size
    t_save = time.perf_counter()
    preset = easy_output.custom_preset(width, height, fps)
    cmd = easy_output.mux_command(frames=str(seq / "frame_%06d.png"),
                                  out=str(out), preset=preset,
                                  start_number=0, overwrite=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    t_end = time.perf_counter()
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:])
    return {"total_ms": (t_end - t0) * 1000,
            "save_ms": (t_save - t0) * 1000,
            "mux_ms": (t_end - t_save) * 1000,
            "png_bytes_per_frame": png_bytes // count,
            "out_bytes": out.stat().st_size, "out": str(out)}


def run_pipe(base, count, work: Path, width, height, fps, preset):
    out = work / f"pipe_{preset}.mp4"
    t0 = time.perf_counter()
    result = ep.encode_frames(frames(base, count), out, width, height,
                              fps=fps, preset=preset)
    total = (time.perf_counter() - t0) * 1000
    return {"total_ms": total, "out_bytes": result["bytes"], "out": str(out)}


def run_pipe_resumable(base, count, work: Path, width, height, fps, preset):
    """Chunked resumable pipe (chunk=10) -- resume overhead vs direct."""
    import shutil as _sh
    out = work / f"pipe_resumable_{preset}.mp4"
    _sh.rmtree(work / (out.stem + ".ashen_chunks"), ignore_errors=True)
    out.unlink(missing_ok=True)
    state = {"it": frames(base, count), "next": 0, "frame": None}

    def frame_at(i):  # resumable calls in order; advance iterator once
        while state["next"] <= i:
            state["frame"] = next(state["it"])
            state["next"] += 1
        return state["frame"]

    t0 = time.perf_counter()
    result = ep.encode_resumable(frame_at, out, count=count, width=width,
                                 height=height, fps=fps, chunk_frames=10,
                                 preset=preset)
    total = (time.perf_counter() - t0) * 1000
    return {"total_ms": total, "out_bytes": result["bytes"], "out": str(out)}


def psnr_vs_source(mp4: Path, base, count, width, height):
    """Stream-decode mp4, PSNR vs regenerated source frames (low RAM)."""
    import numpy as np
    proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(mp4),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    frame_bytes = width * height * 3
    sse, seen = 0.0, 0
    assert proc.stdout is not None
    for source in frames(base, count):
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        decoded = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        diff = decoded.astype(np.float64) - source.astype(np.float64)
        sse += float(np.sum(diff * diff))
        seen += 1
    proc.stdout.close()
    proc.wait()
    if seen != count:
        return {"frames_decoded": seen, "psnr_db": None}
    mse = sse / (count * frame_bytes)
    psnr = 10 * np.log10(255.0 ** 2 / mse) if mse else float("inf")
    return {"frames_decoded": seen, "psnr_db": round(float(psnr), 2),
            "rmse": round(float(mse ** 0.5), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frames", type=int, default=18)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--frames-dir", default=None,
                    help="dir of frame_%%06d.npy real rendered frames")
    args = ap.parse_args(argv)
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found"); return 2

    global FRAME_FILES
    if args.frames_dir:
        FRAME_FILES = sorted(Path(args.frames_dir).glob("frame_*.npy"))
        if len(FRAME_FILES) < args.frames:
            print(f"only {len(FRAME_FILES)} frames in {args.frames_dir}")
            return 2
    base = make_base(args.width, args.height)
    # Frame-generation cost alone (common to all paths).
    t0 = time.perf_counter()
    for _ in frames(base, args.frames):
        pass
    gen_ms = (time.perf_counter() - t0) * 1000 / args.frames

    runners = {
        "png_sequence_medium": lambda work: run_png_sequence(
            base, args.frames, work, args.width, args.height, args.fps),
        "pipe_medium": lambda work: run_pipe(
            base, args.frames, work, args.width, args.height, args.fps,
            "medium"),
        "pipe_veryfast": lambda work: run_pipe(
            base, args.frames, work, args.width, args.height, args.fps,
            "veryfast"),
        "pipe_resumable_medium": lambda work: run_pipe_resumable(
            base, args.frames, work, args.width, args.height, args.fps,
            "medium"),
    }
    runs = {name: [] for name in runners}
    breakdown = {"save_ms": [], "mux_ms": []}
    last = {}
    with tempfile.TemporaryDirectory(prefix="ashen-pipe-bench-") as tmp:
        work = Path(tmp)
        names = list(runners)
        for rnd in range(args.rounds):
            order = names if rnd % 2 == 0 else names[::-1]  # ABC/CBA drift guard
            for name in order:
                result = runners[name](work)
                runs[name].append(result["total_ms"] / args.frames)
                if name == "png_sequence_medium":
                    breakdown["save_ms"].append(
                        result["save_ms"] / args.frames)
                    breakdown["mux_ms"].append(
                        result["mux_ms"] / args.frames)
                last[name] = result
                print(f"round {rnd + 1} {name}: "
                      f"{result['total_ms'] / args.frames:.1f} ms/frame "
                      f"({result['total_ms']:.0f} ms total)", flush=True)
        quality = {name: psnr_vs_source(Path(last[name]["out"]), base,
                                        args.frames, args.width, args.height)
                   for name in names}

    summary = {}
    for name, per_frame in runs.items():
        summary[name] = {
            "ms_per_frame_runs": [round(v, 2) for v in per_frame],
            "ms_per_frame_median": round(statistics.median(per_frame), 2),
            "ms_per_frame_max": round(max(per_frame), 2),
            "out_bytes": last[name]["out_bytes"],
            "quality": quality[name],
        }
    png = summary["png_sequence_medium"]["ms_per_frame_median"]
    summary["png_sequence_medium"].update(
        save_ms_per_frame_runs=[round(v, 2) for v in breakdown["save_ms"]],
        save_ms_per_frame_median=round(
            statistics.median(breakdown["save_ms"]), 2),
        mux_ms_per_frame_runs=[round(v, 2) for v in breakdown["mux_ms"]],
        mux_ms_per_frame_median=round(
            statistics.median(breakdown["mux_ms"]), 2),
        png_bytes_per_frame=last["png_sequence_medium"]["png_bytes_per_frame"])
    for name in ("pipe_medium", "pipe_veryfast", "pipe_resumable_medium"):
        med = summary[name]["ms_per_frame_median"]
        summary[name]["speedup_vs_png_median"] = round(png / med, 2)
        summary[name]["saved_ms_per_frame_median"] = round(png - med, 2)

    if "pipe_resumable_medium" in summary:
        med = summary["pipe_resumable_medium"]["ms_per_frame_median"]
        direct = summary["pipe_medium"]["ms_per_frame_median"]
        summary["pipe_resumable_medium"]["overhead_vs_direct_pipe_pct"] = \
            round((med / direct - 1) * 100, 2)
    report = {"source": (f"real frames {args.frames_dir}" if args.frames_dir
                         else "synthetic deterministic scene"),
              "width": args.width, "height": args.height,
              "frames_per_run": args.frames, "rounds": args.rounds,
              "fps": args.fps, "encode": "libx264 crf18 yuv420p",
              "frame_gen_ms_per_frame": round(gen_ms, 3),
              "paths": summary}
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
