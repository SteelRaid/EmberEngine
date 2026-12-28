"""ashen_easy.wave28_incr -- fused dirty-tile incremental 4K (A18-4).

Wave27 incremental (4.42 fps e2e measured, 226 ms/frame): native 4K
keyframe, then half-res renders composited over the previous frame
in 32x32 dirty tiles (Rust), plus a separate full-frame
rgb24->yuv420p conversion on the writer thread. Per frame it
allocated a fresh 24.9 MB output, memcpy'd the whole previous frame,
recomputed a 2x2 average of the native frame for every tile
decision, and converted all 8.3 Mpx to YUV even though ~85% of
tiles were unchanged.

Wave28 keeps persistent native-RGB + prev-half + native-YUV buffers
and updates them in place in one Rust pass (``wave28_incr_rust/``,
built to ``wave28_incr_lib.so``):
  * tile decision = |src_half - prev_half| (the exact half frame the
    current pixels came from), early-exit, no native-frame averaging;
  * unchanged tiles touch neither native RGB nor YUV (no copy, no
    allocation, no conversion);
  * changed tiles: bilinear 2x upscale (wave27 weights) into RGB,
    copy into prev-half, convert that tile to YUV420p (wave26
    BT.709 limited coefficients) -- encoder gets YUV directly.

Honest scope, unchanged from wave27: static camera / small movers
only (moving-camera stale tiles are invalid), moving regions are
half-res-soft, encode is still CPU x264 on llvmpipe-rendered frames,
realtime 4K60 is NOT claimed without measured <=16.667 ms/frame e2e.

    inc = IncrementalFrame(3840, 2160, threshold=6, threads=1)
    yuv = inc.keyframe(native_rgb)      # bytes, yuv420p
    yuv, stats = inc.update(half_rgb)   # bytes copy (12.4 MB at 4K)
    inc.rgb                             # current native RGB view
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

__all__ = ["IncrementalFrame", "rust_available", "status", "describe"]

HERE = Path(__file__).resolve().parent
_LIB = None
_TRIED = False
_CALLS = {"rust": 0, "python": 0}


def _load():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("ASHEN_WAVE28_INCR", "1").lower() in (
            "0", "off", "no", "false"):
        return None
    for cand in (os.environ.get("ASHEN_WAVE28_INCR_LIB"),
                 str(HERE / "wave28_incr_lib.so"),
                 str(HERE / "wave28_incr_rust" / "target" / "release"
                     / "libwave28_incr_rust.so")):
        if cand and Path(cand).is_file():
            try:
                lib = ctypes.CDLL(cand)
                lib.ember28_init.restype = ctypes.c_int
                lib.ember28_init.argtypes = [ctypes.c_void_p] * 3 + \
                    [ctypes.c_int] * 3
                lib.ember28_update.restype = ctypes.c_int
                lib.ember28_update.argtypes = [ctypes.c_void_p] * 4 + \
                    [ctypes.c_int] * 4
                _LIB = lib
                return lib
            except (OSError, AttributeError):
                continue
    return None


def rust_available() -> bool:
    return _load() is not None


def status() -> dict[str, Any]:
    return {"rust_available": rust_available(), "calls": dict(_CALLS)}


class IncrementalFrame:
    """Persistent dirty-tile frame state. Not thread-safe: one
    producer thread calls keyframe()/update(); the returned YUV bytes
    are a copy safe to hand to a writer thread while the next frame
    is composited."""

    def __init__(self, width: int, height: int, *, threshold: int = 6,
                 threads: int = 1, force_python: bool = False):
        if width % 32 or height % 2 or width < 32 or height < 2:
            raise ValueError(
                f"width multiple of 32 and height even required, "
                f"got {width}x{height}")
        import numpy as np
        self.width, self.height = int(width), int(height)
        self.threshold, self.threads = int(threshold), max(1, int(threads))
        self._lib = None if force_python else _load()
        self.rgb = np.zeros((height, width, 3), dtype=np.uint8)
        self._half = np.zeros((height // 2, width // 2, 3), dtype=np.uint8)
        self._yuv = np.zeros(width * height * 3 // 2, dtype=np.uint8)
        self.tiles_total = (width // 32) * ((height + 31) // 32)
        self.frames = 0
        self._ready = False

    # -- internals ---------------------------------------------------
    def _check(self, frame, shape, name):
        import numpy as np
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        if arr.shape != shape:
            raise ValueError(f"{name} must be {shape}, got {arr.shape}")
        return arr

    def _python_init(self):
        import numpy as np
        h, w = self.height, self.width
        f = self.rgb.reshape(h // 2, 2, w // 2, 2, 3).astype(np.uint16)
        self._half[:] = ((f.sum(axis=(1, 3)) + 2) >> 2).astype(np.uint8)
        self._python_yuv_full()

    def _python_yuv_full(self):
        # BT.709 limited float reference (fallback only, labelled).
        import numpy as np
        h, w = self.height, self.width
        a = self.rgb.astype(np.float32)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        y = 16 + (219 / 255) * (0.2126 * r + 0.7152 * g + 0.0722 * b)
        avg = a.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
        ar, ag, ab = avg[..., 0], avg[..., 1], avg[..., 2]
        u = 128 + (224 / 255) * (-0.114572 * ar - 0.385428 * ag + 0.5 * ab)
        v = 128 + (224 / 255) * (0.5 * ar - 0.454153 * ag - 0.045847 * ab)
        self._yuv[:] = np.concatenate(
            [np.clip(np.rint(p), 0, 255).astype(np.uint8).ravel()
             for p in (y, u, v)])

    # -- public --------------------------------------------------------
    def keyframe(self, native_rgb) -> bytes:
        """Install a native-res keyframe; returns its YUV420p bytes."""
        arr = self._check(native_rgb, (self.height, self.width, 3),
                          "keyframe")
        self.rgb[:] = arr
        if self._lib is not None:
            rc = self._lib.ember28_init(
                self.rgb.ctypes.data, self._half.ctypes.data,
                self._yuv.ctypes.data, self.width, self.height,
                self.threads)
            if rc != 0:
                raise ValueError("rust ember28_init failed")
            _CALLS["rust"] += 1
        else:
            self._python_init()
            _CALLS["python"] += 1
        self._ready = True
        self.frames = 1
        return self._yuv.tobytes()

    def update(self, src_half):
        """Composite one half-res frame; returns (yuv_bytes, stats).

        Only tiles whose half-res pixels moved by more than
        ``threshold`` (max channel diff vs the previous half frame)
        are upscaled/converted; the rest keep native keyframe detail.
        """
        if not self._ready:
            raise ValueError("call keyframe() before update()")
        import numpy as np
        src = self._check(src_half,
                          (self.height // 2, self.width // 2, 3),
                          "src_half")
        if self._lib is not None:
            changed = self._lib.ember28_update(
                self.rgb.ctypes.data, self._half.ctypes.data,
                src.ctypes.data, self._yuv.ctypes.data,
                self.width, self.height, self.threshold, self.threads)
            if changed < 0:
                raise ValueError("rust ember28_update failed")
            _CALLS["rust"] += 1
        else:
            changed = self._python_update(src)
            _CALLS["python"] += 1
        self.frames += 1
        stats = {"changed_tiles": int(changed),
                 "tiles_total": self.tiles_total,
                 "changed_frac": round(changed / self.tiles_total, 4),
                 "threshold": self.threshold,
                 "threads": self.threads,
                 "rust": self._lib is not None}
        return self._yuv.tobytes(), stats

    def _python_update(self, src) -> int:
        # Fallback: same decision, nearest upscale (softer edges than
        # Rust bilinear -- stated, not hidden), full YUV reconvert.
        import numpy as np
        h, w = self.height, self.width
        d = np.abs(src.astype(np.int16)
                   - self._half.astype(np.int16)).max(axis=2)
        ph = ((h // 2 + 15) // 16) * 16
        dp = np.pad(d, ((0, ph - h // 2), (0, 0)))
        td = dp.reshape(ph // 16, 16, w // 32, 16).max(axis=(1, 3))
        dirty = td > self.threshold
        if dirty.any():
            up = np.repeat(np.repeat(src, 2, axis=0), 2, axis=1)
            mask = np.repeat(np.repeat(dirty, 32, axis=0),
                             32, axis=1)[:h]
            self.rgb[:] = np.where(mask[..., None], up, self.rgb)
            hmask = np.repeat(np.repeat(dirty, 16, axis=0),
                              16, axis=1)[:h // 2]
            self._half[:] = np.where(hmask[..., None], src, self._half)
            self._python_yuv_full()
        return int(dirty.sum())


def describe() -> dict[str, Any]:
    return {"incr_4k": "persistent RGB+prev-half+YUV, fused Rust "
                       "dirty-tile update in place (no full-frame "
                       "copy/convert); wave27 was alloc+memcpy+"
                       "avg-decision+separate convert",
            "rust_available": rust_available(), "calls": dict(_CALLS),
            "realtime": "not claimed without measured "
                        "<=16.667 ms/frame e2e; see proof/wave28_incr.json"}
