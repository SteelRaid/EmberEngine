"""ashen_easy.wave18_a18speed -- 4K60 render-pipeline speed profiles.

Wave16 proved a native 3840x2160@60-container sequence offline
(steady 791 ms/frame render, 47.5x slower than realtime, llvmpipe).
Wave18 attacks the *pipeline* wall time, measured end to end
(render + pipe + encode drain), with three named profiles on the
exact wave16 scene/camera sweep:

* ``quality_wave16`` -- the wave16 path unchanged: MSAA samples=4,
  shadow 1536, libx264 preset=medium threads=2, serial pipe write
  (renderer blocks while ffmpeg consumes each 24.9 MB frame).
* ``exact_async`` -- identical render + encode settings, only the
  wave18 async writer (``encoder_pipe.render_sequence_pipe(
  async_writer=True)``): rendering frame N+1 overlaps ffmpeg
  encoding frame N. Same frames, same encode settings, so this is
  the exact-output arm; any wall win is overlap, not quality loss.
* ``balanced`` -- MSAA samples=4 kept; only the encoder gets
  cheaper (veryfast, same crf) + async writer + frame-cache off.
* ``fast`` -- the speed profile, quality tradeoffs stated plainly:
  samples=1 (no MSAA; edges alias -- measured PSNR vs quality in the
  proof), preset=veryfast (same crf=18, less encoder search),
  threads=1, async writer, and ``ASHEN_FRAME_CACHE=0`` (the camera
  moves every frame so the whole-frame memo can never hit; leaving
  it on still pays a 24.9 MB frame copy + scene-key hash per frame).

Honest limit: none of this is realtime 4K60 on software GL. The
realtime budget is 16.667 ms/frame for render+encode combined;
``wave18_verdict`` reports the measured multiple of that budget.
"4K60" remains the container rate. A real GPU would change the
render side entirely and is not measured here.

    from ashen_easy.wave18_a18speed import wave18_sequence
    r = wave18_sequence("fast", out="clip_4k60.mp4", frames=60)
    print(r["wall_ms_per_frame"], r["verdict"])
    # headless Linux: xvfb-run -a python ...
"""
from __future__ import annotations

import hashlib
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Union

__all__ = ["Wave18SpeedError", "wave18_profiles", "wave18_sequence",
           "wave18_psnr", "wave18_verdict", "wave18_describe"]

PathLike = Union[str, os.PathLike]
WIDTH, HEIGHT, FPS = 3840, 2160, 60


class Wave18SpeedError(ValueError):
    """Bad profile/request, with the fix in the message."""


_PROFILES: dict[str, dict[str, Any]] = {
    "quality_wave16": {
        "samples": 4, "shadow_size": 1536, "preset": "medium",
        "threads": 2, "async_writer": False, "frame_cache": True,
        "tradeoff": "none: wave16 settings, serial pipe",
    },
    "exact_async": {
        "samples": 4, "shadow_size": 1536, "preset": "medium",
        "threads": 2, "async_writer": True, "frame_cache": True,
        "tradeoff": "none in output: async writer overlap only "
                    "(+49.8 MB queue RAM at 4K, 2 frames)",
    },
    "balanced": {
        "samples": 4, "shadow_size": 1536, "preset": "veryfast",
        "threads": 1, "async_writer": True, "frame_cache": False,
        "tradeoff": "render identical (MSAA4 kept); x264 "
                    "medium->veryfast at same crf=18, frame-cache off",
    },
    "fast": {
        "samples": 1, "shadow_size": 1536, "preset": "veryfast",
        "threads": 1, "async_writer": True, "frame_cache": False,
        "tradeoff": "samples 4->1 (no MSAA, aliased edges), "
                    "x264 medium->veryfast at same crf=18, "
                    "frame-cache off (moving camera: memo never hits)",
    },
}


def wave18_profiles() -> dict[str, dict[str, Any]]:
    """The three measured profiles (fresh copies)."""
    return {name: dict(cfg) for name, cfg in _PROFILES.items()}


def wave18_verdict(wall_ms_per_frame: float) -> dict[str, Any]:
    """Measured wall ms/frame -> honest realtime-gap verdict."""
    if not math.isfinite(wall_ms_per_frame) or wall_ms_per_frame <= 0:
        raise Wave18SpeedError(
            f"wall_ms_per_frame must be > 0, got {wall_ms_per_frame!r}. "
            "Measure a real sequence first; do not guess.")
    budget_ms = 1000.0 / FPS
    return {
        "wall_ms_per_frame": round(wall_ms_per_frame, 1),
        "wall_fps": round(1000.0 / wall_ms_per_frame, 2),
        "realtime_budget_ms": round(budget_ms, 3),
        "realtime_60fps": wall_ms_per_frame <= budget_ms,
        "slowdown_vs_realtime": round(wall_ms_per_frame / budget_ms, 1),
        "verdict": ("realtime" if wall_ms_per_frame <= budget_ms else
                    "offline only: 60 fps container, rendering+encoding "
                    "is not realtime on this machine"),
    }


def _imports():
    try:
        from .golden import make_scene
        from .scene_easy import make_camera
        from .wave16_4k import wave16_4k_scene_spec, _core_renderer
        from . import encoder_pipe
    except ImportError:  # flat sys.path import (tests, scripts)
        from golden import make_scene  # type: ignore
        from scene_easy import make_camera  # type: ignore
        from wave16_4k import wave16_4k_scene_spec, _core_renderer  # type: ignore
        import encoder_pipe  # type: ignore
    return make_scene, make_camera, wave16_4k_scene_spec, _core_renderer, encoder_pipe


def wave18_sequence(profile: str = "fast", *,
                    out: PathLike = "wave18_a18speed_3840x2160_60.mp4",
                    frames: int = 60, crf: int = 18,
                    sweep_deg: float = 14.0) -> dict[str, Any]:
    """Render the wave16 4K scene sweep under one speed profile.

    One warmup frame (distinct camera, not encoded) absorbs shader
    compile / shadow draw / geometry upload, so the reported numbers
    are steady-state; ``first_encoded_frame_ms`` is still reported.
    Wall time includes encoder drain (async queue empty + ffmpeg
    exit), i.e. the true end-to-end pipeline cost per frame.
    """
    if profile not in _PROFILES:
        raise Wave18SpeedError(
            f"profile must be one of {sorted(_PROFILES)}, got {profile!r}. "
            "Example: profile='fast'.")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 2:
        raise Wave18SpeedError(f"frames must be an int >= 2, got {frames!r}.")
    cfg = _PROFILES[profile]
    out_path = Path(out)
    if out_path.suffix.lower() not in (".mp4", ".mov", ".m4v", ".mkv"):
        raise Wave18SpeedError(f"out must end in .mp4/.mkv, got {str(out)!r}.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    make_scene, make_camera, scene_spec, core_renderer, encoder_pipe = _imports()
    scene, camera0 = make_scene(scene_spec())
    eye0 = tuple(float(v) for v in camera0.eye)
    target = tuple(float(v) for v in camera0.target)
    radius_xy = math.hypot(eye0[0] - target[0], eye0[1] - target[1])
    angle0 = math.atan2(eye0[1] - target[1], eye0[0] - target[0])
    duration = frames / FPS

    def frame_scene(t: float):
        # negative t (warmup) stays a distinct camera, so the
        # frame memo cannot hit on encoded frame 0
        frac = min(1.0, t / duration) if duration > 0 else 0.0
        ang = angle0 + math.radians(sweep_deg) * frac
        eye = (target[0] + radius_xy * math.cos(ang),
               target[1] + radius_xy * math.sin(ang), eye0[2])
        return scene, make_camera(target=target, eye=eye, fov=camera0.fov)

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

    prior_cache = os.environ.get("ASHEN_FRAME_CACHE")
    os.environ["ASHEN_FRAME_CACHE"] = "1" if cfg["frame_cache"] else "0"
    try:
        with core_renderer(WIDTH, HEIGHT, cfg["samples"],
                           cfg["shadow_size"]) as renderer:
            device = {k: str(v) for k, v in renderer.device.items()}
            t_warm = time.perf_counter()
            renderer.render(*frame_scene(-1.0 / FPS))
            warmup_ms = (time.perf_counter() - t_warm) * 1000.0
            timed = _Timed(renderer)
            t0 = time.perf_counter()
            result = encoder_pipe.render_sequence_pipe(
                timed, frame_scene, str(out_path), count=frames, fps=FPS,
                crf=crf, preset=cfg["preset"], threads=cfg["threads"],
                async_writer=cfg["async_writer"])
            wall_s = time.perf_counter() - t0
            stats = dict(renderer.stats)
    finally:
        if prior_cache is None:
            os.environ.pop("ASHEN_FRAME_CACHE", None)
        else:
            os.environ["ASHEN_FRAME_CACHE"] = prior_cache

    probe = encoder_pipe.probe_video(str(out_path), count_frames=True)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    wall_ms = wall_s * 1000.0 / frames
    return {
        "ok": True, "profile": profile, "config": dict(cfg),
        "out": str(out_path), "width": WIDTH, "height": HEIGHT,
        "frames": frames, "fps": FPS, "crf": crf,
        "device": device, "renderer_stats": stats,
        "warmup_ms": round(warmup_ms, 1),
        "render_ms_median": round(statistics.median(render_ms), 1),
        "render_ms_min": round(min(render_ms), 1),
        "render_ms_mean": round(statistics.fmean(render_ms), 1),
        "first_encoded_frame_ms": round(render_ms[0], 1),
        "wall_s": round(wall_s, 3),
        "wall_ms_per_frame": round(wall_ms, 1),
        "encoder": result, "probe": probe,
        "file_bytes": out_path.stat().st_size, "sha256": digest,
        "verdict": wave18_verdict(wall_ms),
    }


def wave18_psnr(reference: PathLike, candidate: PathLike) -> dict[str, Any]:
    """PSNR of candidate vs reference, decoded frame by frame.

    Streams raw rgb24 from ffmpeg for both files (one 4K frame pair
    in RAM at a time). Identical decoded frames -> psnr_db=None with
    ``identical=True`` instead of a fake infinity in JSON.
    """
    import subprocess

    import numpy as np

    def stream(path):
        proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE)
        assert proc.stdout is not None
        size = WIDTH * HEIGHT * 3
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8)
        proc.stdout.close()
        proc.wait()

    sse, count, max_diff, frames = 0.0, 0, 0, 0
    for ref, cand in zip(stream(reference), stream(candidate)):
        diff = ref.astype(np.int16) - cand.astype(np.int16)
        sse += float((diff.astype(np.float64) ** 2).sum())
        count += ref.size
        max_diff = max(max_diff, int(np.abs(diff).max()))
        frames += 1
    if frames == 0 or count == 0:
        raise Wave18SpeedError(
            f"no decoded frames comparing {reference} vs {candidate}; "
            "check both are readable 3840x2160 videos.")
    mse = sse / count
    return {
        "reference": str(reference), "candidate": str(candidate),
        "frames_compared": frames, "identical": mse == 0.0,
        "mse": round(mse, 4),
        "psnr_db": None if mse == 0.0 else round(
            10.0 * math.log10(255.0 ** 2 / mse), 2),
        "max_channel_diff": max_diff,
    }


def wave18_describe() -> dict[str, Any]:
    """Catalogue for AI/human discovery."""
    return {
        "functions": ["wave18_profiles", "wave18_sequence",
                      "wave18_psnr", "wave18_verdict"],
        "profiles": wave18_profiles(),
        "realtime": "not claimed on software GL; see wave18_verdict("
                    "measured wall_ms_per_frame)",
    }
