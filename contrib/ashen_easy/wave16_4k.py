"""ashen_easy.wave16_4k -- 3840x2160 still + 4K60 sequence, main path only.

What is real here (wave16 proof, local only):

* Still: ``wave16_4k_still`` -> golden ``make_scene`` + ``render_png``
  (Ashen Core ``Renderer`` defaults: samples=4, shadow_size=1536).
  ``render_png`` has no size cap, so 3840x2160 goes through unchanged.
* Sequence: golden ``make_video`` is capped at 1280x720 / 900 frames
  (``golden.MAX_WIDTH/MAX_HEIGHT``), so a 4K60 clip cannot use it.
  ``wave16_4k_sequence`` instead uses the other existing main path:
  Ashen Core ``Renderer`` at 3840x2160 + ``encoder_pipe.
  render_sequence_pipe`` (raw rgb24 -> ffmpeg libx264, no size cap in
  ``encoder_pipe._validate``).  Nothing is upscaled; every frame is
  rendered at 3840x2160 and piped, one frame in flight.
* ``wave16_4k_budget`` is pure arithmetic (no allocation, no GL): the
  framebuffer/readback byte model behind the RSS numbers, so an agent
  can check the cost before committing to a render.

Honest limit: "4K60" here is the container rate (60 fps timestamps),
rendered offline.  On software GL (llvmpipe) one 4K frame takes far
longer than the 16.7 ms realtime budget; ``wave16_4k_plan`` turns a
measured per-frame time into that verdict instead of claiming realtime.

    from ashen_easy.wave16_4k import wave16_4k_budget, wave16_4k_still
    print(wave16_4k_budget()["framebuffer_mb_range"])
    wave16_4k_still(out="shot_4k.png")          # needs moderngl + display
    # headless Linux: xvfb-run -a python ...
"""
from __future__ import annotations

import hashlib
import math
import os
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

__all__ = [
    "WAVE16_4K_WIDTH", "WAVE16_4K_HEIGHT", "WAVE16_4K_FPS",
    "Wave16_4kError", "wave16_4k_scene_spec", "wave16_4k_budget",
    "wave16_4k_plan", "wave16_4k_still", "wave16_4k_sequence",
    "wave16_4k_describe",
]

WAVE16_4K_WIDTH = 3840
WAVE16_4K_HEIGHT = 2160
WAVE16_4K_FPS = 60

PathLike = Union[str, os.PathLike]


class Wave16_4kError(ValueError):
    """Bad 4K request, with the fix in the message (easy-path style)."""


def wave16_4k_scene_spec() -> dict[str, Any]:
    """The proof scene: a plain golden spec dict (fresh copy each call)."""
    return {
        "lighting": "sunset",
        "ground": "sand",
        "camera": "hero",
        "distance": 10.5,
        "items": [
            {"shape": "box", "size": [7.2, 3.4, 0.45], "at": [0, 0.3, 0],
             "material": "stone"},
            {"shape": "sphere", "radius": 0.95, "at": [0, 0, 0.95],
             "material": "gold"},
            {"shape": "torus", "radius": 1.45, "tube": 0.16,
             "at": [0, 0, 1.15], "material": "copper",
             "rotate": [72, 0, 18]},
            {"shape": "cylinder", "radius": 0.55, "height": 1.9,
             "at": [-2.7, 0.5, 0.45], "color": "teal", "material": "glossy"},
            {"shape": "vase", "radius": 0.55, "height": 1.7,
             "at": [2.7, 0.5, 0.45], "color": "lapis"},
            {"shape": "column", "radius": 0.3, "height": 3.6,
             "at": [-3.6, 2.0, 0], "material": "stone"},
            {"shape": "column", "radius": 0.3, "height": 3.6,
             "at": [3.6, 2.0, 0], "material": "stone"},
            {"shape": "box", "size": [8.4, 0.8, 0.4], "at": [0, 2.0, 3.6],
             "material": "stone"},
        ],
    }


def _check_dims(width: int, height: int, samples: int,
                shadow_size: int) -> None:
    for name, value in (("width", width), ("height", height),
                        ("shadow_size", shadow_size)):
        if not isinstance(value, int) or isinstance(value, bool) \
                or value < 16:
            raise Wave16_4kError(
                f"{name} must be an int >= 16, got {value!r}. "
                f"Example: width=3840, height=2160, shadow_size=1536.")
    if samples not in (1, 2, 4):
        raise Wave16_4kError(
            f"samples must be 1, 2 or 4 (Renderer limit), got {samples!r}. "
            "Fix: samples=4 (main-path default) or 1 to save memory.")


def wave16_4k_budget(width: int = WAVE16_4K_WIDTH,
                     height: int = WAVE16_4K_HEIGHT, *,
                     samples: int = 4, shadow_size: int = 1536,
                     frames: int = 60, fps: float = WAVE16_4K_FPS
                     ) -> dict[str, Any]:
    """Byte/time budget for a render, computed without allocating.

    Framebuffer model follows ``ashen_core.renderer.Renderer.__init__``:
    multisample colour texture (3 components; drivers may pad to 4
    bytes/texel, hence a range), multisample depth renderbuffer
    (4 bytes/sample), resolved 3-component framebuffer, one uint8 RGB
    readback frame, and the shadow set (depth texture + R32F caster
    depth + RG16F caster slope = 12 bytes/texel at ``shadow_size``^2).
    Geometry/texture/shader memory is scene-dependent and excluded.
    """
    _check_dims(width, height, samples, shadow_size)
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
        raise Wave16_4kError(f"frames must be a positive int, got {frames!r}.")
    if not math.isfinite(fps) or not 1 <= fps <= 240:
        raise Wave16_4kError(f"fps must be 1..240, got {fps!r}. Example: fps=60.")
    px = width * height
    mb = 1024 * 1024
    msaa_colour = (px * samples * 3, px * samples * 4)
    msaa_depth = px * samples * 4
    resolved = (px * 3, px * 4)
    readback = px * 3
    shadow = shadow_size * shadow_size * 12
    total = (msaa_colour[0] + msaa_depth + resolved[0] + readback + shadow,
             msaa_colour[1] + msaa_depth + resolved[1] + readback + shadow)
    return {
        "width": width, "height": height, "pixels": px,
        "megapixels": round(px / 1e6, 3),
        "pixels_vs_720p": round(px / (1280 * 720), 3),
        "pixels_vs_1080p": round(px / (1920 * 1080), 3),
        "samples": samples, "shadow_size": shadow_size,
        "raw_rgb_frame_bytes": readback,
        "raw_rgb_frame_mb": round(readback / mb, 2),
        "msaa_colour_mb_range": [round(v / mb, 1) for v in msaa_colour],
        "msaa_depth_mb": round(msaa_depth / mb, 1),
        "resolved_mb_range": [round(v / mb, 1) for v in resolved],
        "readback_mb": round(readback / mb, 1),
        "shadow_mb": round(shadow / mb, 1),
        "framebuffer_mb_range": [round(v / mb, 1) for v in total],
        "frames": frames, "fps": fps,
        "duration_s": round(frames / fps, 4),
        "raw_sequence_mb": round(readback * frames / mb, 1),
        "realtime_frame_budget_ms": round(1000.0 / fps, 3),
        "golden_make_video_cap": "1280x720, 900 frames (golden.py) -- "
                                 "4K sequence must use Renderer+encoder_pipe",
        "note": "estimate: GL driver padding/geometry/textures excluded; "
                "measure RSS for the real number",
    }


def wave16_4k_plan(measured_frame_s: float, *, frames: int = 60,
                   fps: float = WAVE16_4K_FPS) -> dict[str, Any]:
    """Turn a measured seconds/frame into an honest 4K60 verdict."""
    if not math.isfinite(measured_frame_s) or measured_frame_s <= 0:
        raise Wave16_4kError(
            f"measured_frame_s must be > 0, got {measured_frame_s!r}. "
            "Measure one real frame first; do not guess.")
    budget_s = 1.0 / fps
    return {
        "measured_frame_s": round(measured_frame_s, 4),
        "render_fps": round(1.0 / measured_frame_s, 3),
        "realtime_frame_budget_ms": round(budget_s * 1000, 3),
        "realtime_60fps": measured_frame_s <= budget_s,
        "slowdown_vs_realtime": round(measured_frame_s / budget_s, 1),
        "frames": frames, "fps": fps,
        "video_seconds": round(frames / fps, 4),
        "projected_render_s": round(measured_frame_s * frames, 2),
        "verdict": ("realtime" if measured_frame_s <= budget_s else
                    "offline render only: container is 60 fps, "
                    "rendering is not realtime"),
    }


def _rss_mb() -> float:
    # ru_maxrss is KiB on Linux: peak RSS of this process so far.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _imports():
    """Sibling imports that work as package and as top-level modules."""
    try:
        from .golden import make_scene
        from .scene_easy import make_camera, render_png
        from . import encoder_pipe
    except ImportError:  # tests insert ashen_easy/ itself on sys.path
        from golden import make_scene  # type: ignore
        from scene_easy import make_camera, render_png  # type: ignore
        import encoder_pipe  # type: ignore
    return make_scene, make_camera, render_png, encoder_pipe


def _core_renderer(width: int, height: int, samples: int, shadow_size: int):
    """Ashen Core Renderer, located the same way render_png locates it."""
    import sys
    if "ashen_core" not in sys.modules:
        here = Path(__file__).resolve().parent
        for cand in (os.environ.get("ASHEN_CORE_SRC"),
                     here / ".." / ".." / "Ashen Core" / "src",
                     here / ".." / ".." / "src"):
            if cand and (Path(cand) / "ashen_core" / "renderer.py").is_file():
                sys.path.insert(0, str(Path(cand).resolve()))
                break
    from ashen_core.renderer import Renderer
    return Renderer(width=width, height=height,
                    shadow_size=shadow_size, samples=samples)


def wave16_4k_still(spec: Optional[Mapping[str, Any]] = None, *,
                    out: PathLike = "wave16_4k_still_3840x2160.png",
                    width: int = WAVE16_4K_WIDTH,
                    height: int = WAVE16_4K_HEIGHT) -> dict[str, Any]:
    """Render one still via golden make_scene + render_png (main path).

    Returns measured wall time, peak RSS, file size/sha256 and pixel
    stats read back from the saved PNG (size is verified, not assumed).
    """
    _check_dims(width, height, 4, 1536)
    out_path = Path(out)
    if out_path.suffix.lower() != ".png":
        raise Wave16_4kError(f"out must end in .png, got {str(out)!r}.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    make_scene, _make_camera, render_png, _ep = _imports()
    spec = dict(spec) if spec is not None else wave16_4k_scene_spec()
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    scene_camera = make_scene(spec)
    t_build = time.perf_counter()
    render_png(scene_camera, str(out_path), width=width, height=height)
    t_done = time.perf_counter()

    from PIL import Image, ImageStat
    with Image.open(out_path) as img:
        img.load()
        size, mode = img.size, img.mode
        extrema = img.getextrema()
        thumb = img.convert("RGB").resize((480, max(1, 480 * height // width)))
        colours = thumb.getcolors(maxcolors=480 * height) or []
    if size != (width, height):
        raise Wave16_4kError(
            f"saved PNG is {size}, expected {(width, height)}; not a 4K still.")
    mean = [round(v, 1) for v in ImageStat.Stat(thumb).mean]
    return {
        "ok": True, "path": "golden make_scene + render_png "
                              "(Renderer defaults samples=4 shadow=1536)",
        "out": str(out_path), "width": size[0], "height": size[1],
        "mode": mode, "extrema": [list(e) for e in extrema],
        "mean_rgb_thumb": mean,
        "unique_colours_thumb": len(colours),
        "build_s": round(t_build - t0, 3),
        "render_save_s": round(t_done - t_build, 3),
        "total_s": round(t_done - t0, 3),
        "rss_peak_mb": round(_rss_mb(), 1),
        "rss_peak_delta_mb": round(_rss_mb() - rss_before, 1),
        "file_bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
        "budget": wave16_4k_budget(width, height, frames=1),
    }


class _TimedRenderer:
    """Renderer proxy recording per-frame render seconds (encode excluded)."""

    def __init__(self, renderer: Any) -> None:
        self._renderer = renderer
        self.frame_s: list[float] = []

    def render(self, scene: Any, camera: Any) -> Any:
        t0 = time.perf_counter()
        frame = self._renderer.render(scene, camera)
        self.frame_s.append(time.perf_counter() - t0)
        return frame

    def __getattr__(self, name: str) -> Any:
        return getattr(self._renderer, name)


def wave16_4k_sequence(spec: Optional[Mapping[str, Any]] = None, *,
                       out: PathLike = "wave16_4k_seq_3840x2160_60.mp4",
                       frames: int = 60, fps: float = WAVE16_4K_FPS,
                       width: int = WAVE16_4K_WIDTH,
                       height: int = WAVE16_4K_HEIGHT,
                       samples: int = 4, shadow_size: int = 1536,
                       sweep_deg: float = 14.0, crf: int = 18,
                       preset: Optional[str] = "medium",
                       threads: Optional[int] = 2) -> dict[str, Any]:
    """Render a short 4K60 sequence offline, frame by frame, no upscale.

    Path: golden ``make_scene`` once -> Ashen Core ``Renderer`` ->
    ``encoder_pipe.render_sequence_pipe`` -> ffmpeg libx264.  The camera
    orbits ``sweep_deg`` around the scene target over the clip, so
    consecutive frames genuinely differ.  Per-frame render times are
    measured inside the pipe (ffmpeg write/encode waits excluded) and
    the finished file is ffprobed by ``encoder_pipe.probe_video``.
    """
    _check_dims(width, height, samples, shadow_size)
    if width % 2 or height % 2:
        raise Wave16_4kError(
            f"width/height must be even for yuv420p H.264, got {width}x{height}.")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 2:
        raise Wave16_4kError(f"frames must be an int >= 2, got {frames!r}.")
    out_path = Path(out)
    if out_path.suffix.lower() not in (".mp4", ".mov", ".m4v", ".mkv"):
        raise Wave16_4kError(f"out must end in .mp4/.mkv, got {str(out)!r}.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    make_scene, make_camera, _render_png, encoder_pipe = _imports()
    spec = dict(spec) if spec is not None else wave16_4k_scene_spec()
    scene, camera0 = make_scene(spec)
    eye0 = tuple(float(v) for v in camera0.eye)
    target = tuple(float(v) for v in camera0.target)
    radius_xy = math.hypot(eye0[0] - target[0], eye0[1] - target[1])
    angle0 = math.atan2(eye0[1] - target[1], eye0[0] - target[0])
    duration = frames / fps

    def frame_scene(t: float):
        frac = 0.0 if duration <= 0 else min(1.0, t / duration)
        ang = angle0 + math.radians(sweep_deg) * frac
        eye = (target[0] + radius_xy * math.cos(ang),
               target[1] + radius_xy * math.sin(ang), eye0[2])
        return scene, make_camera(target=target, eye=eye, fov=camera0.fov)

    rss_before = _rss_mb()
    t0 = time.perf_counter()
    with _core_renderer(width, height, samples, shadow_size) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        timed = _TimedRenderer(renderer)
        result = encoder_pipe.render_sequence_pipe(
            timed, frame_scene, str(out_path), count=frames, fps=fps,
            crf=crf, preset=preset, threads=threads)
    total_s = time.perf_counter() - t0
    probe = encoder_pipe.probe_video(str(out_path), count_frames=True)
    frame_s = timed.frame_s
    steady = frame_s[1:] or frame_s
    mean_steady = sum(steady) / len(steady)
    return {
        "ok": True,
        "path": "golden make_scene + Ashen Core Renderer + "
                "encoder_pipe.render_sequence_pipe (ffmpeg libx264)",
        "golden_make_video_note": "not used: capped at 1280x720",
        "out": str(out_path), "width": width, "height": height,
        "frames": frames, "fps": fps, "duration_s": round(duration, 4),
        "samples": samples, "shadow_size": shadow_size,
        "sweep_deg": sweep_deg, "crf": crf, "preset": preset,
        "ffmpeg_threads": threads, "device": device,
        "first_frame_s": round(frame_s[0], 3),
        "steady_frame_s_mean": round(mean_steady, 3),
        "steady_frame_s_min": round(min(steady), 3),
        "steady_frame_s_max": round(max(steady), 3),
        "render_total_s": round(sum(frame_s), 2),
        "total_wall_s": round(total_s, 2),
        "rss_peak_mb": round(_rss_mb(), 1),
        "rss_peak_delta_mb": round(_rss_mb() - rss_before, 1),
        "file_bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
        "encoder": result, "probe": probe,
        "plan": wave16_4k_plan(mean_steady, frames=frames, fps=fps),
        "budget": wave16_4k_budget(width, height, samples=samples,
                                   shadow_size=shadow_size,
                                   frames=frames, fps=fps),
    }


def wave16_4k_describe() -> dict[str, Any]:
    """Catalogue for AI/human discovery."""
    return {
        "functions": ["wave16_4k_scene_spec", "wave16_4k_budget",
                      "wave16_4k_plan", "wave16_4k_still",
                      "wave16_4k_sequence"],
        "still": "3840x2160 PNG via golden make_scene + render_png "
                 "(samples=4, shadow=1536 defaults)",
        "sequence": "3840x2160 @60fps container, offline frame-by-frame "
                    "via Renderer + encoder_pipe; golden make_video "
                    "cannot do this (1280x720 cap)",
        "budget_4k60": wave16_4k_budget(),
        "realtime": "not claimed; see wave16_4k_plan(measured_frame_s)",
    }
