"""ashen_easy.wave26_4k60 -- fastest honest 4K60 pipeline (A18-4).

Wave21 ceiling: e2e 1.586 fps best (630 ms/frame), render-bound
(635 ms render vs 223 ms encode-only, llvmpipe + CPU x264, no GPU).
Wave26 removes every removable encode-stage cost so the pipeline sits
as close to the render bound as this hardware allows:

* Rust rgb24->yuv420p (BT.709 limited, multithreaded, crate
  ``wave26_rust_yuv/``) on the async writer thread, so conversion
  overlaps the next render; ffmpeg then receives yuv420p -- half the
  pipe bytes (12.4 vs 24.9 MB/frame at 3840x2160) and no rgb->yuv
  conversion inside ffmpeg.
* x264 ``ultrafast`` + ``tune=zerolatency`` + explicit
  ``sliced-threads=1:rc-lookahead=0:bframes=0`` params, thread split
  stated per profile, ``faststart=False`` (no moov rewrite pass).
* Async writer queue 1 frame (RAM-capped), frame cache off.

Honest limit, stated before any number: realtime 4K60 (16.667
ms/frame) needs a GPU encoder + GPU raster here; neither exists on
this box (``/dev/dri`` absent, nvenc/vaapi/qsv probed unusable in
wave21).  This module measures the real e2e fps and reports the gap;
it never relabels a 60 fps container as realtime.

    from contrib.ashen_easy.wave26_4k60 import rgb24_to_yuv420p, PROFILES
    yuv = rgb24_to_yuv420p(frame)          # HxWx3 uint8 -> bytes
"""
from __future__ import annotations

import ctypes
import os
import statistics
import time
from pathlib import Path
from typing import Any, Optional

__all__ = ["PROFILES", "rgb24_to_yuv420p", "rust_available", "status",
           "convert_bench", "verdict", "describe"]

WIDTH, HEIGHT, FPS = 3840, 2160, 60
BUDGET_MS = 1000.0 / FPS

PROFILES: dict[str, dict[str, Any]] = {
    # Render-bound split: llvmpipe gets 3 cores, x264 1 (wave21 best),
    # plus yuv420p pipe + sliced threads + no faststart.
    "wave26_lp3_yuv": {
        "samples": 1, "shadow_size": 256, "preset": "ultrafast",
        "tune": "zerolatency", "threads": 1, "lp_threads": 3,
        "input_pix_fmt": "yuv420p", "convert_threads": 1,
        "x264_params": "sliced-threads=1:rc-lookahead=0:bframes=0",
        "async_writer": True, "queue_frames": 1, "faststart": False,
        "tradeoff": "no MSAA, shadow 256, x264 ultrafast crf=18, "
                    "bt709 yuv420p pipe, no faststart moov",
    },
    # Encode-bound split for when frames already exist (encode-only):
    # all 4 cores to x264 + 2-thread conversion.
    "wave26_encode4_yuv": {
        "samples": 1, "shadow_size": 256, "preset": "ultrafast",
        "tune": "zerolatency", "threads": 4, "lp_threads": 0,
        "input_pix_fmt": "yuv420p", "convert_threads": 2,
        "x264_params": "sliced-threads=1:rc-lookahead=0:bframes=0",
        "async_writer": True, "queue_frames": 1, "faststart": False,
        "tradeoff": "encode-only profile: x264 gets all 4 cores",
    },
    # Wave21 best, unchanged, for same-session A/B.
    "wave21_max_lp3_rgb": {
        "samples": 1, "shadow_size": 256, "preset": "ultrafast",
        "tune": "zerolatency", "threads": 1, "lp_threads": 3,
        "input_pix_fmt": "rgb24", "convert_threads": 0,
        "x264_params": None,
        "async_writer": True, "queue_frames": 1, "faststart": True,
        "tradeoff": "wave21 baseline: rgb24 pipe, ffmpeg converts",
    },
}

_LIB = None
_TRIED = False
_CALLS = {"rust": 0, "python": 0}


def _load():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("ASHEN_WAVE26_YUV", "1").lower() in (
            "0", "off", "no", "false"):
        return None
    here = Path(__file__).resolve().parent
    for cand in (os.environ.get("ASHEN_WAVE26_YUV_LIB"),
                 str(here / "libwave26_rust_yuv.so"),
                 str(here / "wave26_rust_yuv" / "target" / "release"
                     / "libwave26_rust_yuv.so")):
        if cand and Path(cand).is_file():
            try:
                lib = ctypes.CDLL(cand)
                lib.ember_rgb24_to_yuv420p.restype = ctypes.c_int
                lib.ember_rgb24_to_yuv420p.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_int]
                _LIB = lib
                return lib
            except OSError:
                continue
    return None


def rust_available() -> bool:
    return _load() is not None


def status() -> dict[str, Any]:
    return {"rust_available": rust_available(), "calls": dict(_CALLS),
            "profiles": list(PROFILES)}


def _python_convert(frame, width: int, height: int) -> bytes:
    """numpy BT.709 limited fallback (same equations, <=1 LSB)."""
    import numpy as np
    a = np.asarray(frame, dtype=np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = 16 + (219 / 255) * (0.2126 * r + 0.7152 * g + 0.0722 * b)
    avg = a.reshape(height // 2, 2, width // 2, 2, 3).mean(axis=(1, 3))
    ar, ag, ab = avg[..., 0], avg[..., 1], avg[..., 2]
    u = 128 + (224 / 255) * (-0.114572 * ar - 0.385428 * ag + 0.5 * ab)
    v = 128 + (224 / 255) * (0.5 * ar - 0.454153 * ag - 0.045847 * ab)
    return b"".join(np.clip(np.rint(p), 0, 255).astype(np.uint8).tobytes()
                    for p in (y, u, v))


def rgb24_to_yuv420p(frame, *, threads: int = 1,
                     as_array: bool = False):
    """HxWx3 uint8 rgb24 frame -> yuv420p bytes (BT.709 limited).

    Rust kernel when built, numpy fallback otherwise; both verified
    against the float equations in tests.  Width/height must be even.
    ``as_array=True`` returns the uint8 ndarray (no 12 MB bytes copy
    at 4K; FfmpegPipe accepts it via the buffer protocol).
    """
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"frame must be HxWx3, got shape {shape}")
    height, width = int(shape[0]), int(shape[1])
    if width % 2 or height % 2:
        raise ValueError(f"yuv420p needs even dimensions, got {width}x{height}")
    lib = _load()
    if lib is None:
        _CALLS["python"] += 1
        out = _python_convert(frame, width, height)
        if as_array:
            import numpy as np
            return np.frombuffer(out, dtype=np.uint8).copy()
        return out
    import numpy as np
    src = np.ascontiguousarray(frame, dtype=np.uint8)
    dst = np.empty(width * height * 3 // 2, dtype=np.uint8)
    rc = lib.ember_rgb24_to_yuv420p(
        src.ctypes.data, width, height, dst.ctypes.data, max(1, threads))
    if rc != 0:
        raise ValueError(f"rust yuv convert failed rc={rc} "
                         f"({width}x{height})")
    _CALLS["rust"] += 1
    return dst if as_array else dst.tobytes()


def convert_bench(frame, *, threads: int = 1, repeats: int = 5) -> dict[str, Any]:
    """Median ms for one rgb24->yuv420p conversion of ``frame``."""
    ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        rgb24_to_yuv420p(frame, threads=threads)
        ms.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(ms)
    return {"width": int(frame.shape[1]), "height": int(frame.shape[0]),
            "threads": threads, "repeats": repeats,
            "ms_median": round(med, 2), "ms_all": [round(v, 2) for v in ms],
            "rust": rust_available(),
            "gb_per_s_in": round(frame.nbytes / (med / 1000.0) / 1e9, 2)}


def verdict(wall_ms_per_frame: float) -> dict[str, Any]:
    if wall_ms_per_frame <= 0:
        raise ValueError("wall_ms_per_frame must be > 0 (measured, not guessed)")
    return {"wall_ms_per_frame": round(wall_ms_per_frame, 1),
            "wall_fps": round(1000.0 / wall_ms_per_frame, 3),
            "realtime_budget_ms": round(BUDGET_MS, 3),
            "realtime_60fps": wall_ms_per_frame <= BUDGET_MS,
            "slowdown_vs_realtime": round(wall_ms_per_frame / BUDGET_MS, 1),
            "verdict": ("realtime" if wall_ms_per_frame <= BUDGET_MS else
                        "offline only: 60 fps container, render+encode "
                        "is not realtime on this GPU-less machine")}


def describe() -> dict[str, Any]:
    return {"profiles": {k: dict(v) for k, v in PROFILES.items()},
            "functions": ["rgb24_to_yuv420p", "convert_bench", "verdict"],
            "rust_available": rust_available(),
            "realtime": "not claimed without measured <=16.667 ms/frame; "
                        "see proof/wave26_a18.json"}
