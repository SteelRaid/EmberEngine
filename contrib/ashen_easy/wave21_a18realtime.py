"""ashen_easy.wave21_a18realtime -- honest 4K60 realtime ceiling (A18).

Wave16 proved a native 3840x2160@60-container sequence offline;
wave18 measured pipeline profiles (best ``fast``: 1923 ms/frame wall
median under load, 0.52 fps).  Wave21 asks the remaining A18 question
directly: can *any* honest configuration on this machine hit realtime
4K60 (16.667 ms/frame render+encode), and if not, what is the max
achievable and which stage is the bottleneck, in numbers?

New levers beyond wave18, each with its tradeoff stated:

* encoder ``preset=ultrafast`` + ``tune=zerolatency`` (wave18 stopped
  at veryfast; tune support added to ``encoder_pipe.pipe_command``);
* ``shadow_size`` 1536 -> 256 (shadow map 36x fewer texels; shadows
  get blockier -- a real quality loss, stated, not hidden);
* thread split across all 4 cores (llvmpipe ``LP_NUM_THREADS`` 3 +
  x264 threads 1, vs 2 + 2), async writer queue 1 frame (less RAM);
* stage decomposition: render-only, encode-only (decoded real 4K
  frames re-encoded, so motion is real), and hardware-encoder probe
  (nvenc/vaapi/qsv are listed by ffmpeg but need a GPU device).

``wave21_bottleneck`` turns measured stage times into the ceiling:
even with perfect overlap the pipeline cannot beat its slowest stage,
so ``max_fps_perfect_overlap = 1000 / max(render_ms, encode_ms)``.
``wave21_stated_time`` answers "how long for X seconds of video /
how much video in a stated wall time" from a measured ms/frame --
projection arithmetic only, labelled as such.

Honest limit (measured in proof/wave21_a18.json): realtime 4K60 is
not achievable on llvmpipe + CPU x264 here; encode alone at ultrafast
already exceeds the 16.667 ms budget, and rendering exceeds it by far
more.  "4K60" remains the container rate.  No fake claim.

    from ashen_easy.wave21_a18realtime import wave21_sequence
    r = wave21_sequence("max_lp3", out="clip_4k60.mp4", frames=12)
    # headless Linux: xvfb-run -a python ...
"""
from __future__ import annotations

import hashlib
import math
import os
import resource
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Optional, Union

__all__ = ["Wave21Error", "wave21_profiles", "wave21_verdict",
           "wave21_bottleneck", "wave21_stated_time",
           "wave21_hw_encoder_probe", "wave21_encode_only",
           "wave21_render_only", "wave21_sequence", "wave21_describe"]

PathLike = Union[str, os.PathLike]
WIDTH, HEIGHT, FPS = 3840, 2160, 60
BUDGET_MS = 1000.0 / FPS


class Wave21Error(ValueError):
    """Bad profile/request, with the fix in the message."""


_PROFILES: dict[str, dict[str, Any]] = {
    "max_lp3": {
        "samples": 1, "shadow_size": 256, "preset": "ultrafast",
        "tune": "zerolatency", "threads": 1, "lp_threads": 3,
        "async_writer": True, "queue_frames": 1, "frame_cache": False,
        "tradeoff": "no MSAA, shadow 1536->256 (blocky shadows), "
                    "x264 ultrafast+zerolatency at crf=18 (least "
                    "encoder search, larger file), LP 3 cores + x264 1",
    },
    "max_lp2": {
        "samples": 1, "shadow_size": 256, "preset": "ultrafast",
        "tune": "zerolatency", "threads": 2, "lp_threads": 2,
        "async_writer": True, "queue_frames": 1, "frame_cache": False,
        "tradeoff": "no MSAA, shadow 1536->256 (blocky shadows), "
                    "x264 ultrafast+zerolatency at crf=18; LP 2 cores "
                    "+ x264 2 threads instead of 3+1",
    },
}


def wave21_profiles() -> dict[str, dict[str, Any]]:
    """The measured max-speed profiles (fresh copies)."""
    return {name: dict(cfg) for name, cfg in _PROFILES.items()}


def _positive(name: str, value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise Wave21Error(f"{name} must be > 0, got {value!r}. "
                          "Measure a real sequence first; do not guess.")
    return float(value)


def wave21_verdict(wall_ms_per_frame: float) -> dict[str, Any]:
    """Measured wall ms/frame -> honest realtime-gap verdict."""
    _positive("wall_ms_per_frame", wall_ms_per_frame)
    return {
        "wall_ms_per_frame": round(wall_ms_per_frame, 1),
        "wall_fps": round(1000.0 / wall_ms_per_frame, 3),
        "realtime_budget_ms": round(BUDGET_MS, 3),
        "realtime_60fps": wall_ms_per_frame <= BUDGET_MS,
        "slowdown_vs_realtime": round(wall_ms_per_frame / BUDGET_MS, 1),
        "verdict": ("realtime" if wall_ms_per_frame <= BUDGET_MS else
                    "offline only: 60 fps container, rendering+encoding "
                    "is not realtime on this machine"),
    }


def wave21_bottleneck(render_ms: float, encode_ms: float) -> dict[str, Any]:
    """Stage times -> ceiling even under perfect overlap.

    A pipelined render+encode cannot beat its slowest stage, and a
    serial one pays the sum.  Both bounds are reported so neither the
    optimistic nor the pessimistic number can be cherry-picked.
    """
    _positive("render_ms", render_ms)
    _positive("encode_ms", encode_ms)
    slowest = max(render_ms, encode_ms)
    return {
        "render_ms_per_frame": round(render_ms, 1),
        "encode_ms_per_frame": round(encode_ms, 1),
        "render_fps_alone": round(1000.0 / render_ms, 3),
        "encode_fps_alone": round(1000.0 / encode_ms, 2),
        "render_x_budget": round(render_ms / BUDGET_MS, 1),
        "encode_x_budget": round(encode_ms / BUDGET_MS, 2),
        "bottleneck_stage": "render" if render_ms >= encode_ms else "encode",
        "max_fps_perfect_overlap": round(1000.0 / slowest, 3),
        "fps_serial_sum": round(1000.0 / (render_ms + encode_ms), 3),
        "speedup_needed_render": round(render_ms / BUDGET_MS, 1),
        "speedup_needed_encode": round(encode_ms / BUDGET_MS, 2),
        "raw_rgb_gb_per_s_at_60fps": round(WIDTH * HEIGHT * 3 * FPS / 1e9, 3),
        "realtime_60fps_possible": slowest <= BUDGET_MS,
        "note": "perfect-overlap fps is an upper bound; shared CPU "
                "cores make the real pipeline slower",
    }


def wave21_stated_time(wall_ms_per_frame: float, *,
                       video_seconds: float = 10.0,
                       stated_wall_s: float = 60.0) -> dict[str, Any]:
    """Stated-time projection from a measured ms/frame (arithmetic).

    Answers both directions: wall time to produce ``video_seconds``
    of 4K60, and how many frames / video-seconds fit inside a stated
    wall-clock budget.  Projection, not a measurement of that length.
    """
    _positive("wall_ms_per_frame", wall_ms_per_frame)
    _positive("video_seconds", video_seconds)
    _positive("stated_wall_s", stated_wall_s)
    frames = video_seconds * FPS
    fit = int(stated_wall_s * 1000.0 / wall_ms_per_frame)
    return {
        "wall_ms_per_frame_measured": round(wall_ms_per_frame, 1),
        "video_seconds": video_seconds,
        "frames": int(frames),
        "projected_wall_s": round(frames * wall_ms_per_frame / 1000.0, 1),
        "projected_wall_min": round(frames * wall_ms_per_frame / 60000.0, 2),
        "stated_wall_s": stated_wall_s,
        "frames_in_stated_wall": fit,
        "video_seconds_in_stated_wall": round(fit / FPS, 3),
        "kind": "projection from measured ms/frame, not a timed run "
                "of this length",
    }


def wave21_hw_encoder_probe(encoders=("h264_nvenc", "h264_vaapi",
                                      "h264_qsv")) -> dict[str, Any]:
    """Try each hardware encoder on 2 tiny frames; record real result.

    ffmpeg listing an encoder is not proof it works -- it needs the
    device.  Each attempt's exit code + stderr tail is kept verbatim.
    """
    results = {}
    for enc in encoders:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=red:s=320x180:r=30",
             "-frames:v", "2", "-c:v", enc, "-f", "null", "-"],
            capture_output=True, text=True, timeout=60)
        tail = (proc.stderr or "").strip().splitlines()
        results[enc] = {
            "usable": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stderr_tail": tail[-1][:300] if tail else "",
        }
    return {
        "encoders": results,
        "any_usable": any(r["usable"] for r in results.values()),
        "dev_dri_present": Path("/dev/dri").exists(),
        "note": "listed by ffmpeg != usable; needs GPU device/driver",
    }


def wave21_encode_only(source_mp4: PathLike, *, preset: str = "ultrafast",
                       tune: Optional[str] = "zerolatency", crf: int = 18,
                       threads: int = 2, loops: int = 3,
                       out: Optional[PathLike] = None) -> dict[str, Any]:
    """Encode-only ceiling: decode real 4K frames, re-encode them.

    Source frames are a real moving-camera 4K sequence (looped), so
    inter-frame motion is real -- not a static frame x264 can skip.
    Includes h264 decode + rgb/yuv conversion inside ffmpeg, excludes
    the raw pipe copy, so it is a lower bound on encode-stage cost.
    """
    src = Path(source_mp4)
    if not src.is_file():
        raise Wave21Error(f"source_mp4 not found: {src}")
    if loops < 1 or threads < 1:
        raise Wave21Error("loops/threads must be >= 1")
    dest = str(out) if out else "/tmp/wave21_encode_only.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-stream_loop", str(loops - 1), "-i", str(src), "-an",
           "-c:v", "libx264", "-preset", preset]
    if tune:
        cmd += ["-tune", tune]
    cmd += ["-crf", str(crf), "-threads", str(threads),
            "-pix_fmt", "yuv420p", "-r", str(FPS), dest]
    # frames = source frames * loops, counted by ffprobe on the output
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    return _encode_only_result(cmd, dest, wall, preset, tune, crf, threads)


def _encode_only_result(cmd, dest, wall, preset, tune, crf, threads):
    try:
        from . import encoder_pipe
    except ImportError:
        import encoder_pipe  # type: ignore
    probe = encoder_pipe.probe_video(dest, count_frames=True)
    frames = int(probe["nb_frames"])
    ms = wall * 1000.0 / frames
    return {
        "preset": preset, "tune": tune, "crf": crf, "threads": threads,
        "frames": frames, "wall_s": round(wall, 3),
        "ms_per_frame": round(ms, 1), "fps": round(1000.0 / ms, 2),
        "x_realtime_budget": round(ms / BUDGET_MS, 2),
        "realtime_60fps_encode_alone": ms <= BUDGET_MS,
        "child_peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 1),
        "probe": probe, "command": cmd,
        "note": "decode+convert+encode inside ffmpeg, no raw pipe copy: "
                "lower bound on encode stage",
    }


def _imports():
    try:
        from .golden import make_scene
        from .scene_easy import make_camera
        from .wave16_4k import wave16_4k_scene_spec, _core_renderer
        from . import encoder_pipe
    except ImportError:
        from golden import make_scene  # type: ignore
        from scene_easy import make_camera  # type: ignore
        from wave16_4k import wave16_4k_scene_spec, _core_renderer  # type: ignore
        import encoder_pipe  # type: ignore
    return make_scene, make_camera, wave16_4k_scene_spec, _core_renderer, encoder_pipe


def _sweep(frame_scene_parts, frames: int, sweep_deg: float = 14.0):
    make_camera, scene, camera0 = frame_scene_parts
    eye0 = tuple(float(v) for v in camera0.eye)
    target = tuple(float(v) for v in camera0.target)
    radius_xy = math.hypot(eye0[0] - target[0], eye0[1] - target[1])
    angle0 = math.atan2(eye0[1] - target[1], eye0[0] - target[0])
    duration = frames / FPS

    def frame_scene(t: float):
        frac = min(1.0, t / duration) if duration > 0 else 0.0
        ang = angle0 + math.radians(sweep_deg) * frac
        eye = (target[0] + radius_xy * math.cos(ang),
               target[1] + radius_xy * math.sin(ang), eye0[2])
        return scene, make_camera(target=target, eye=eye, fov=camera0.fov)

    return frame_scene


def wave21_render_only(width: int = WIDTH, height: int = HEIGHT, *,
                       frames: int = 6, samples: int = 1,
                       shadow_size: int = 256) -> dict[str, Any]:
    """Render-only ceiling at a size (no encode), moving camera."""
    if frames < 2:
        raise Wave21Error(f"frames must be >= 2, got {frames!r}")
    make_scene, make_camera, spec, core_renderer, _ep = _imports()
    scene, camera0 = make_scene(spec())
    frame_scene = _sweep((make_camera, scene, camera0), frames)
    prior = os.environ.get("ASHEN_FRAME_CACHE")
    os.environ["ASHEN_FRAME_CACHE"] = "0"
    try:
        with core_renderer(width, height, samples, shadow_size) as renderer:
            device = {k: str(v) for k, v in renderer.device.items()}
            t0 = time.perf_counter()
            renderer.render(*frame_scene(-1.0 / FPS))  # warmup, uncounted
            warmup_ms = (time.perf_counter() - t0) * 1000.0
            ms = []
            checksum = 0
            for i in range(frames):
                t0 = time.perf_counter()
                frame = renderer.render(*frame_scene(i / FPS))
                ms.append((time.perf_counter() - t0) * 1000.0)
                checksum += int(frame[height // 2, width // 2, 0])
                del frame
            stats = dict(renderer.stats)
    finally:
        if prior is None:
            os.environ.pop("ASHEN_FRAME_CACHE", None)
        else:
            os.environ["ASHEN_FRAME_CACHE"] = prior
    med = statistics.median(ms)
    return {
        "width": width, "height": height, "frames": frames,
        "samples": samples, "shadow_size": shadow_size,
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "device": device, "warmup_ms": round(warmup_ms, 1),
        "render_ms_median": round(med, 1),
        "render_ms_min": round(min(ms), 1),
        "render_ms_mean": round(statistics.fmean(ms), 1),
        "render_ms_all": [round(v, 1) for v in ms],
        "render_fps_median": round(1000.0 / med, 3),
        "x_realtime_budget": round(med / BUDGET_MS, 1),
        "realtime_60fps_render_alone": med <= BUDGET_MS,
        "peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "renderer_stats": stats, "centre_pixel_checksum": checksum,
    }


def wave21_sequence(profile: str = "max_lp3", *,
                    out: PathLike = "wave21_a18_max_3840x2160_60.mp4",
                    frames: int = 12, crf: int = 18) -> dict[str, Any]:
    """End-to-end max-speed 4K60-container sequence (wave16 scene)."""
    if profile not in _PROFILES:
        raise Wave21Error(f"profile must be one of {sorted(_PROFILES)}, "
                          f"got {profile!r}. Example: profile='max_lp3'.")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 2:
        raise Wave21Error(f"frames must be an int >= 2, got {frames!r}.")
    cfg = _PROFILES[profile]
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    make_scene, make_camera, spec, core_renderer, encoder_pipe = _imports()
    scene, camera0 = make_scene(spec())
    frame_scene = _sweep((make_camera, scene, camera0), frames)
    render_ms: list[float] = []

    class _Timed:
        def __init__(self, renderer):
            self._renderer = renderer

        def render(self, sc, cam):
            t0 = time.perf_counter()
            frame = self._renderer.render(sc, cam)
            render_ms.append((time.perf_counter() - t0) * 1000.0)
            return frame

        def __getattr__(self, name):
            return getattr(self._renderer, name)

    prior = os.environ.get("ASHEN_FRAME_CACHE")
    os.environ["ASHEN_FRAME_CACHE"] = "0"
    try:
        with core_renderer(WIDTH, HEIGHT, cfg["samples"],
                           cfg["shadow_size"]) as renderer:
            device = {k: str(v) for k, v in renderer.device.items()}
            t0 = time.perf_counter()
            renderer.render(*frame_scene(-1.0 / FPS))
            warmup_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            result = encoder_pipe.render_sequence_pipe(
                _Timed(renderer), frame_scene, str(out_path),
                count=frames, fps=FPS, crf=crf, preset=cfg["preset"],
                tune=cfg["tune"], threads=cfg["threads"],
                async_writer=cfg["async_writer"],
                queue_frames=cfg["queue_frames"])
            wall_s = time.perf_counter() - t0
            stats = dict(renderer.stats)
    finally:
        if prior is None:
            os.environ.pop("ASHEN_FRAME_CACHE", None)
        else:
            os.environ["ASHEN_FRAME_CACHE"] = prior
    probe = encoder_pipe.probe_video(str(out_path), count_frames=True)
    wall_ms = wall_s * 1000.0 / frames
    return {
        "ok": True, "profile": profile, "config": dict(cfg),
        "lp_num_threads_env": os.environ.get("LP_NUM_THREADS"),
        "out": str(out_path), "width": WIDTH, "height": HEIGHT,
        "frames": frames, "fps": FPS, "crf": crf, "device": device,
        "renderer_stats": stats, "warmup_ms": round(warmup_ms, 1),
        "render_ms_median": round(statistics.median(render_ms), 1),
        "render_ms_min": round(min(render_ms), 1),
        "render_ms_mean": round(statistics.fmean(render_ms), 1),
        "wall_s": round(wall_s, 3),
        "wall_ms_per_frame": round(wall_ms, 1),
        "encoder": result, "probe": probe,
        "file_bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "peak_rss_mb_self": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "peak_rss_mb_child_ffmpeg": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 1),
        "verdict": wave21_verdict(wall_ms),
    }


def wave21_describe() -> dict[str, Any]:
    """Catalogue for AI/human discovery."""
    return {
        "functions": ["wave21_profiles", "wave21_sequence",
                      "wave21_render_only", "wave21_encode_only",
                      "wave21_hw_encoder_probe", "wave21_bottleneck",
                      "wave21_stated_time", "wave21_verdict"],
        "profiles": wave21_profiles(),
        "realtime": "not claimed on llvmpipe + CPU x264; measured "
                    "ceiling + bottleneck in proof/wave21_a18.json, "
                    "see wave21_bottleneck(render_ms, encode_ms)",
    }
