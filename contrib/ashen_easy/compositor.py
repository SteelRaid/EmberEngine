"""ashen_easy.compositor -- compositing nodes as code (Blender-style, easy).

Glare (bloom/fog-glow/ghosts/streaks/star), denoise (AOV guides,
prefilter, HDR), keying (keying/color-spill/dilate-erode/mattes),
colour (balance/curves/LUT/HSV/bright-contrast/gamma/invert/colour
correction/tonemap/normalize/posterize/channel separate-combine),
vignette, defocus, blur, transform, blend/mix, file output and
alpha-over as plain Python objects/functions over float images --
no GUI, no node editor.
Images are ``H x W x 3`` (RGB) or ``H x W x 4`` (RGBA), nominally 0..1
(values outside are allowed, e.g. HDR highlights feeding bloom).

Input/output kinds are preserved:

* numpy array in -> numpy array out (``uint8`` is scaled 0..255 <-> 0..1
  and returned as ``uint8``; other dtypes come back ``float64``)
* nested list in -> nested list out

numpy is used when available; without it the same math runs in pure
Python on lists (slower, identical results within float rounding).

Easy API::

    from contrib.ashen_easy.compositor import comp, glare, vignette

    out = comp(img, "cinematic")                       # preset by name
    out = comp(img, [glare(strength=0.6, radius=8),    # node chain
                     vignette(strength=0.4)])
    out = comp(img, [{"type": "glare", "strength": 0.6}])   # dict specs
    out = alpha_over(fg_rgba, bg_rgb)                  # fg over bg
    out = Pipeline().glare().color_balance(temperature=0.3).vignette()(img)

Call :func:`describe` for a JSON-serialisable catalogue of nodes/presets.
Nodes never mutate their input. Output is not clamped unless
``comp(..., clamp=True)`` (or a node's own ``clamp=True``) is passed.
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

try:  # numpy is an accelerator, not a requirement
    import numpy as np
except Exception:  # pragma: no cover - exercised by monkeypatching np=None
    np = None  # type: ignore[assignment]

__all__ = [
    "HAS_NUMPY", "Node", "Glare", "Bloom", "ColorBalance", "Vignette",
    "Defocus", "AlphaOver", "RGBCurves", "HueCurves", "LUT", "ChromaKey",
    "Branch", "Masked", "Parallel", "Switch", "Blur", "Denoise",
    "Transform", "Blend", "Mix", "FileOutput", "Pipeline", "PRESETS",
    "Keying", "ColorSpill", "DilateErode", "LuminanceKey", "ColorMatte",
    "DifferenceKey", "ChannelKey", "DistanceKey", "SetAlpha",
    "Premultiply", "HueSaturationValue", "BrightContrast", "GammaNode",
    "Invert", "ColorCorrection", "ToneMap", "Normalize", "MapValue",
    "Posterize", "ConvertColorSpace", "FilmGrain", "Sharpen", "TemporalDenoise",
    "OidnExternal",
    "glare", "bloom", "color_balance", "vignette", "defocus", "alpha_over",
    "rgb_curves", "hue_curves", "lut", "load_cube", "chroma_key", "branch",
    "masked", "parallel", "switch", "blur", "denoise", "transform",
    "blend", "mix", "file_output", "keying", "color_spill",
    "dilate_erode", "luminance_key", "color_matte", "difference_key",
    "channel_key", "distance_key", "set_alpha", "premultiply",
    "hue_saturation_value", "bright_contrast", "gamma_node", "invert",
    "color_correction", "tone_map", "normalize", "map_value",
    "posterize", "convert_color_space", "film_grain", "sharpen", "temporal_denoise", "oidn_external",
    "color_balance_params", "separate_channels",
    "combine_channels",
    "comp", "apply_preset", "parse_node", "list_presets", "describe",
]

HAS_NUMPY = np is not None
_LUMA = (0.2126, 0.7152, 0.0722)  # Rec.709


# --------------------------------------------------------------------------
# Image plumbing: validate, convert to internal float form, convert back
# --------------------------------------------------------------------------

def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(float(v))


def _validate_list(img: Any) -> tuple[int, int, int]:
    if not isinstance(img, (list, tuple)) or not img:
        raise ValueError("image must be a non-empty HxWx3 or HxWx4 array/list")
    width = channels = None
    for row in img:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("image rows must be non-empty sequences of pixels")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("image is ragged: rows have different widths")
        for px in row:
            if not isinstance(px, (list, tuple)) or len(px) not in (3, 4):
                raise ValueError("each pixel must have 3 (RGB) or 4 (RGBA) channels")
            if channels is None:
                channels = len(px)
            elif len(px) != channels:
                raise ValueError("image mixes RGB and RGBA pixels")
            if not all(_is_number(v) for v in px):
                raise ValueError(f"pixel values must be finite numbers, got {px!r}")
    return len(img), int(width), int(channels)


def _to_internal(img: Any) -> tuple[Any, dict[str, Any]]:
    """Return (data, meta); data is a float64 ndarray or nested float lists."""
    if np is not None and isinstance(img, np.ndarray):
        if img.ndim != 3 or img.shape[2] not in (3, 4) or 0 in img.shape[:2]:
            raise ValueError(f"image array must be HxWx3 or HxWx4, got shape {img.shape}")
        if not np.issubdtype(img.dtype, np.number) or \
                np.issubdtype(img.dtype, np.complexfloating):
            raise ValueError(f"image dtype must be real numeric, got {img.dtype}")
        data = img.astype("float64", copy=True)
        if img.dtype == np.uint8:
            data /= 255.0
        if not np.isfinite(data).all():
            raise ValueError("image contains NaN or infinity")
        return data, {"kind": "numpy", "uint8": img.dtype == np.uint8,
                      "shape": img.shape}
    h, w, c = _validate_list(img)
    if np is not None:
        return np.array(img, dtype="float64"), {"kind": "list", "uint8": False,
                                                "shape": (h, w, c)}
    data = [[[float(v) for v in px] for px in row] for row in img]
    return data, {"kind": "list", "uint8": False, "shape": (h, w, c)}


def _from_internal(data: Any, meta: dict[str, Any], clamp: bool) -> Any:
    if clamp:
        if np is not None and isinstance(data, np.ndarray):
            data = np.clip(data, 0.0, 1.0)
        else:
            data = [[[min(1.0, max(0.0, v)) for v in px] for px in row]
                     for row in data]
    if meta["kind"] == "numpy":
        if meta["uint8"]:
            arr = data if isinstance(data, np.ndarray) else np.array(data)
            return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        return data if isinstance(data, np.ndarray) else np.array(data, dtype="float64")
    if np is not None and isinstance(data, np.ndarray):
        return data.tolist()
    return data


def _shape(data: Any) -> tuple[int, int, int]:
    if np is not None and isinstance(data, np.ndarray):
        return tuple(int(s) for s in data.shape)  # type: ignore[return-value]
    return len(data), len(data[0]), len(data[0][0])


def _check_range(name: str, v: float, lo: float, hi: float) -> float:
    if not _is_number(v) or not lo <= float(v) <= hi:
        raise ValueError(f"{name} must be {lo}..{hi}, got {v!r}")
    return float(v)


def _triple(name: str, v: Any, lo: float, hi: float) -> tuple[float, float, float]:
    if _is_number(v):
        v = (v, v, v)
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError(f"{name} must be a number or (r, g, b) triple, got {v!r}")
    return tuple(_check_range(name, x, lo, hi) for x in v)  # type: ignore[return-value]


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------
# Gaussian blur (separable, edge-replicate) -- shared by glare and defocus
# --------------------------------------------------------------------------

def _kernel(sigma: float) -> list[float]:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    k = [math.exp(-(i * i) / (2.0 * sigma * sigma))
         for i in range(-radius, radius + 1)]
    total = sum(k)
    return [v / total for v in k]


# Wave26 Rust image kernels (rust_core v4 via rust_accel): blur/resize
# run in Rust when available; the numpy/Python paths below are the
# identical fallback. _RUST_IMAGE=False forces the fallback (tests /
# benchmarks); None = auto. Tiny images stay on the fallback: ctypes
# marshalling would cost more than the kernel saves there.
_RUST_IMAGE = None
_RUST_IMAGE_MOD = None
_RUST_IMAGE_MIN_ELEMENTS = 1024


def _rust_image():
    global _RUST_IMAGE_MOD
    if _RUST_IMAGE is False:
        return None
    if _RUST_IMAGE_MOD is None:
        try:
            try:
                from . import rust_accel as _ra
            except Exception:
                import rust_accel as _ra  # type: ignore[no-redef]
            _RUST_IMAGE_MOD = _ra if _ra.image_available() else False
        except Exception:
            _RUST_IMAGE_MOD = False
    return _RUST_IMAGE_MOD or None


def _blur(data: Any, sigma: float) -> Any:
    """Blur RGB(A); alpha is blurred too (callers restore it if needed).

    List input stays list output, but routes through numpy when it is
    available (identical math; the pure-Python kernel is O(sigma) per
    pixel and far too slow for fog-glow-scale sigmas)."""
    if np is not None and not isinstance(data, np.ndarray):
        return _blur(np.array(data, dtype="float64"), sigma).tolist()
    if sigma <= 0:
        return data.copy() if np is not None and isinstance(data, np.ndarray) \
            else [[list(px) for px in row] for row in data]
    k = _kernel(sigma)
    r = len(k) // 2
    if np is not None and isinstance(data, np.ndarray):
        if data.dtype == np.float64 and data.size >= _RUST_IMAGE_MIN_ELEMENTS:
            ra = _rust_image()
            if ra is not None:
                out = ra.image_blur(data, k, mode=0)
                if out is not None:
                    return out
        out = data
        for axis in (1, 0):  # horizontal, then vertical
            pad = [(0, 0)] * 3
            pad[axis] = (r, r)
            padded = np.pad(out, pad, mode="edge")
            acc = np.zeros_like(out)
            for i, weight in enumerate(k):
                sl = [slice(None)] * 3
                sl[axis] = slice(i, i + out.shape[axis])
                acc += weight * padded[tuple(sl)]
            out = acc
        return out
    h, w, c = _shape(data)
    tmp = [[[sum(k[i] * data[y][min(w - 1, max(0, x + i - r))][ch]
                  for i in range(len(k))) for ch in range(c)]
            for x in range(w)] for y in range(h)]
    return [[[sum(k[i] * tmp[min(h - 1, max(0, y + i - r))][x][ch]
                   for i in range(len(k))) for ch in range(c)]
             for x in range(w)] for y in range(h)]


def _blur_axis(data: Any, sigma: float, axis: int) -> Any:
    """Separable gaussian pass along axis 0 (y) or 1 (x), edge-replicate."""
    if np is not None and not isinstance(data, np.ndarray):
        return _blur_axis(np.array(data, dtype="float64"), sigma,
                          axis).tolist()
    if sigma <= 0:
        return data
    k = _kernel(sigma)
    r = len(k) // 2
    if np is not None and isinstance(data, np.ndarray):
        if data.dtype == np.float64 and data.size >= _RUST_IMAGE_MIN_ELEMENTS:
            ra = _rust_image()
            if ra is not None:
                out = ra.image_blur(data, k, mode=1 if axis == 1 else 2)
                if out is not None:
                    return out
        pad = [(0, 0)] * 3
        pad[axis] = (r, r)
        padded = np.pad(data, pad, mode="edge")
        acc = np.zeros_like(data)
        for i, weight in enumerate(k):
            sl = [slice(None)] * 3
            sl[axis] = slice(i, i + data.shape[axis])
            acc += weight * padded[tuple(sl)]
        return acc
    h, w, c = _shape(data)
    if axis == 1:
        return [[[sum(k[i] * data[y][min(w - 1, max(0, x + i - r))][ch]
                      for i in range(len(k))) for ch in range(c)]
                 for x in range(w)] for y in range(h)]
    return [[[sum(k[i] * data[min(h - 1, max(0, y + i - r))][x][ch]
                   for i in range(len(k))) for ch in range(c)]
             for x in range(w)] for y in range(h)]


def _blur_xy(data: Any, sigma_x: float, sigma_y: float) -> Any:
    if sigma_x <= 0 and sigma_y <= 0:
        return data.copy() if np is not None and isinstance(data, np.ndarray) \
            else [[list(px) for px in row] for row in data]
    return _blur_axis(_blur_axis(data, sigma_x, 1), sigma_y, 0)


def _restore_alpha(out: Any, src: Any) -> Any:
    """Effects grade RGB; the alpha channel passes through untouched."""
    if _shape(src)[2] == 4:
        if np is not None and isinstance(out, np.ndarray):
            out = out.copy()
            out[..., 3] = src[..., 3]
            return out
        for y, row in enumerate(out):
            for x, px in enumerate(row):
                px[3] = src[y][x][3]
    return out


def _pixel_map(data: Any, fn) -> Any:
    """Pure-Python per-pixel map: fn(r, g, b, a|None) -> (r, g, b[, a])."""
    return [[list(fn(px[0], px[1], px[2], px[3] if len(px) == 4 else None))
             for px in row] for row in data]


def _rows(data: Any) -> list:
    """Internal data -> nested float lists (a copy)."""
    if np is not None and isinstance(data, np.ndarray):
        return data.tolist()
    return [[list(px) for px in row] for row in data]


def _unrows(rows: list, like: Any) -> Any:
    """Nested lists back to the internal kind of ``like``."""
    if np is not None and isinstance(like, np.ndarray):
        return np.array(rows, dtype="float64")
    return rows


def _shift_rows(rows: list, dx: int, dy: int) -> list:
    """Shift RGB(A) rows by (dx, dy) px; vacated area is transparent 0."""
    h, w, c = _shape(rows)
    out = [[[0.0] * c for _ in range(w)] for _ in range(h)]
    for y in range(h):
        sy = y - dy
        if not 0 <= sy < h:
            continue
        for x in range(w):
            sx = x - dx
            if 0 <= sx < w:
                out[y][x] = list(rows[sy][sx])
    return out


def _add_scaled(acc: list, rows: list, scale: float,
                tint: tuple = (1.0, 1.0, 1.0)) -> list:
    for y, row in enumerate(rows):
        for x, px in enumerate(row):
            for i in range(3):
                acc[y][x][i] += scale * tint[i] * px[i]
    return acc


def _zero_rows(h: int, w: int, c: int) -> list:
    return [[[0.0] * c for _ in range(w)] for _ in range(h)]


def _matte_rows(data: Any) -> list:
    """Alpha matte HxW from internal data (luma when RGB)."""
    rows = _rows(data)
    if _shape(rows)[2] == 4:
        return [[px[3] for px in row] for row in rows]
    return [[sum(_LUMA[i] * px[i] for i in range(3)) for px in row]
            for row in rows]


def _with_alpha(data: Any, matte: list, rgb_rows: Any = None) -> Any:
    """Internal data (or rgb_rows) with alpha replaced by ``matte`` -> RGBA."""
    rows = _rows(rgb_rows if rgb_rows is not None else data)
    out = [[list(px[:3]) + [matte[y][x]] for x, px in enumerate(row)]
           for y, row in enumerate(rows)]
    return _unrows(out, data)


def _blur_matte(matte: list, sigma: float) -> list:
    if sigma <= 0:
        return [list(row) for row in matte]
    img = [[[v, v, v] for v in row] for row in matte]
    blurred = _blur(img, sigma)
    if np is not None and isinstance(blurred, np.ndarray):
        blurred = blurred.tolist()
    return [[px[0] for px in row] for row in blurred]


def _morph_matte(matte: list, distance: int) -> list:
    """Dilate (distance>0, max filter) / erode (<0, min filter) a matte.

    Square (Chebyshev) kernel of radius |distance|, edge-clamped --
    Blender Dilate/Erode 'Distance' semantics on a mask.
    """
    if distance == 0:
        return [list(row) for row in matte]
    h, w = len(matte), len(matte[0])
    r = abs(distance)
    pick = max if distance > 0 else min
    # Separable: horizontal then vertical pass (exact for square kernel).
    tmp = [[pick(matte[y][min(w - 1, max(0, x + d))]
                 for d in range(-r, r + 1)) for x in range(w)]
           for y in range(h)]
    return [[pick(tmp[min(h - 1, max(0, y + d))][x]
                  for d in range(-r, r + 1)) for x in range(w)]
            for y in range(h)]


def _clip_matte(matte: list, clip_black: float, clip_white: float) -> list:
    span = max(clip_white - clip_black, 1e-9)
    return [[min(1.0, max(0.0, (v - clip_black) / span)) for v in row]
            for row in matte]


def _key_color(value: Any, name: str = "key") -> tuple:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _KEY_COLORS:
            return _KEY_COLORS[text]
        if text.startswith("#") and len(text) == 7:
            try:
                return tuple(int(text[i:i + 2], 16) / 255.0
                             for i in (1, 3, 5))  # type: ignore[return-value]
            except ValueError:
                pass
        raise ValueError(f"{name} colour must be 'green'/'blue'/'red', "
                         f"'#rrggbb' or (r, g, b), got {value!r}")
    return _triple(name, value, 0, 4)


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------

class Node:
    """Base class: a node is callable on an image and serialisable."""

    type_name = "node"

    def _apply(self, data: Any) -> Any:  # internal float form in/out
        raise NotImplementedError

    def __call__(self, img: Any) -> Any:
        return comp(img, [self])

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


_GLARE_TYPES = {"bloom": "bloom", "fog_glow": "fog_glow",
                "fog glow": "fog_glow", "ghosts": "ghosts",
                "ghost": "ghosts", "streaks": "streaks",
                "streak": "streaks", "star": "star",
                "simple_star": "star", "simple star": "star"}


@dataclass
class Glare(Node):
    """Blender Glare node: bright parts (above ``threshold``) glow back.

    ``glare_type``: ``"bloom"`` (default), ``"fog_glow"`` (multi-scale
    soft halo), ``"ghosts"`` (lens reflections flipped through the
    frame centre, ``iterations`` copies shrinking toward centre),
    ``"streaks"`` (``streaks`` anamorphic lines at ``angle`` degrees),
    ``"star"`` (simple-star spikes + small bloom). ``radius`` is the
    gaussian sigma / streak length in pixels, ``strength`` the blend
    amount, ``mode`` ``"screen"`` (soft, stays <= 1 for 0..1 input) or
    ``"add"`` (HDR-ish, can exceed 1), ``tint`` colours the glow,
    ``fade`` is per-step streak/ghost falloff (0..1), ``color_modulation``
    rotates ghost/streak tint per copy (Blender's colour modulation),
    ``mix`` -1..1 is Blender's Mix (-1 = glare only, 0 = normal,
    1 = no glare).
    """

    strength: float = 0.5
    radius: float = 8.0
    threshold: float = 0.6
    soft_knee: float = 0.2
    tint: tuple = (1.0, 1.0, 1.0)
    mode: str = "screen"
    clamp: bool = False
    glare_type: str = "bloom"
    iterations: int = 3
    angle: float = 0.0
    streaks: int = 4
    fade: float = 0.9
    color_modulation: float = 0.25
    mix: float = 0.0
    type_name = "glare"

    def __post_init__(self) -> None:
        self.strength = _check_range("glare strength", self.strength, 0, 4)
        self.radius = _check_range("glare radius", self.radius, 0, 64)
        self.threshold = _check_range("glare threshold", self.threshold, 0, 4)
        self.soft_knee = _check_range("glare soft_knee", self.soft_knee, 0, 2)
        self.tint = _triple("glare tint", self.tint, 0, 4)
        if self.mode not in ("screen", "add"):
            raise ValueError(f"glare mode must be 'screen' or 'add', got {self.mode!r}")
        kind = _GLARE_TYPES.get(str(self.glare_type).strip().lower())
        if kind is None:
            raise ValueError(f"glare_type must be bloom/fog_glow/ghosts/"
                             f"streaks/star, got {self.glare_type!r}")
        self.glare_type = kind
        for name, hi in (("iterations", 16), ("streaks", 16)):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) \
                    or not 1 <= v <= hi:
                raise ValueError(f"glare {name} must be an int 1..{hi}, "
                                 f"got {v!r}")
        self.angle = _check_range("glare angle", self.angle, -3600, 3600)
        self.fade = _check_range("glare fade", self.fade, 0, 1)
        self.color_modulation = _check_range(
            "glare color_modulation", self.color_modulation, 0, 1)
        self.mix = _check_range("glare mix", self.mix, -1, 1)

    def _bright_rows(self, data: Any) -> list:
        lo, hi = self.threshold - self.soft_knee, \
            self.threshold + self.soft_knee
        return _pixel_map(_rows(data), lambda r, g, b, a: tuple(
            v * _smoothstep(lo, hi, _LUMA[0] * r + _LUMA[1] * g
                            + _LUMA[2] * b)
            for v in (r, g, b)) + ((a,) if a is not None else ()))

    def _modulated_tint(self, copy_index: int) -> tuple:
        """Tint rotated toward the next channel per ghost/streak copy."""
        m = self.color_modulation
        rot = tuple(self.tint[(i + copy_index) % 3] for i in range(3)) \
            if copy_index else self.tint
        # A white tint must still modulate: rotate toward a hue cycle.
        if self.tint == (1.0, 1.0, 1.0) and copy_index:
            cycle = [(1.0, 0.75, 0.75), (0.75, 1.0, 0.75),
                     (0.75, 0.75, 1.0)]
            rot = cycle[(copy_index - 1) % 3]
        return tuple(self.tint[i] * (1 - m) + rot[i] * m
                     for i in range(3))  # type: ignore[return-value]

    def _glow_rows(self, data: Any) -> list:
        """Glow plate (rows, tint applied, strength NOT yet applied)."""
        bright = self._bright_rows(data)
        h, w, c = _shape(bright)
        kind = self.glare_type
        if kind == "fog_glow":
            acc, total = _zero_rows(h, w, c), 0.0
            for i in range(max(1, self.iterations)):
                weight = self.fade ** i
                blurred = _rows(_blur(bright, self.radius * (2 ** i)))
                _add_scaled(acc, blurred, weight, self.tint)
                total += weight
            return [[[v / math.sqrt(total) if i < 3 else px[i]
                      for i, v in enumerate(px)] for px in row]
                    for row in acc]
        if kind == "ghosts":
            acc = _zero_rows(h, w, c)
            flipped = [[list(px) for px in reversed(row)]
                       for row in reversed(bright)]
            for i in range(self.iterations):
                scale = 0.82 ** i
                if i == 0:
                    ghost = flipped
                else:  # shrink the reflection toward the centre
                    ghost = _zero_rows(h, w, c)
                    for y in range(h):
                        sy = int(round((h - 1) / 2
                                       + (y - (h - 1) / 2) / scale))
                        if not 0 <= sy < h:
                            continue
                        for x in range(w):
                            sx = int(round((w - 1) / 2
                                           + (x - (w - 1) / 2) / scale))
                            if 0 <= sx < w:
                                ghost[y][x] = list(flipped[sy][sx])
                ghost = _rows(_blur(ghost, max(0.5, self.radius / 4)))
                _add_scaled(acc, ghost, self.fade ** i,
                            self._modulated_tint(i))
            return acc
        if kind in ("streaks", "star"):
            acc = _zero_rows(h, w, c)
            count = self.streaks if kind == "streaks" else 4
            steps = max(2, int(round(self.radius)))
            base = self.angle + (45.0 if kind == "star" else 0.0)
            for s in range(count):
                theta = math.radians(base + s * 180.0 / count)
                ux, uy = math.cos(theta), math.sin(theta)
                tint = self._modulated_tint(s)
                for k in range(-steps, steps + 1):
                    if k == 0:
                        continue
                    shifted = _shift_rows(bright, int(round(ux * k)),
                                          int(round(uy * k)))
                    _add_scaled(acc, shifted,
                                (self.fade ** abs(k)) / count, tint)
            if kind == "star":  # spikes sit on a small bloom
                _add_scaled(acc, _rows(_blur(bright, self.radius / 3)),
                            0.5, self.tint)
            return acc
        acc = _zero_rows(h, w, c)  # bloom (rows path, e.g. mix != 0)
        _add_scaled(acc, _rows(_blur(bright, self.radius)), 1.0, self.tint)
        return acc

    def _glow_array(self, data: Any) -> Any:
        """Numpy twin of _glow_rows (same math, real-resolution speed)."""
        lo, hi = self.threshold - self.soft_knee, \
            self.threshold + self.soft_knee
        lum = data[..., :3] @ np.array(_LUMA)
        t = np.clip((lum - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        weight = t * t * (3.0 - 2.0 * t)
        bright = data.copy()
        bright[..., :3] = data[..., :3] * weight[..., None]
        h, w, _ = data.shape
        kind = self.glare_type
        acc = np.zeros_like(data)
        if kind == "fog_glow":
            total = 0.0
            for i in range(max(1, self.iterations)):
                wgt = self.fade ** i
                acc[..., :3] += wgt * _blur(
                    bright, self.radius * (2 ** i))[..., :3] \
                    * np.array(self.tint)
                total += wgt
            acc[..., :3] /= math.sqrt(total)
            return acc
        if kind == "ghosts":
            flipped = bright[::-1, ::-1]
            for i in range(self.iterations):
                scale = 0.82 ** i
                if i == 0:
                    ghost = flipped
                else:
                    ys = np.rint((h - 1) / 2
                                 + (np.arange(h) - (h - 1) / 2) / scale)
                    xs = np.rint((w - 1) / 2
                                 + (np.arange(w) - (w - 1) / 2) / scale)
                    valid_y = (0 <= ys) & (ys < h)
                    valid_x = (0 <= xs) & (xs < w)
                    ghost = flipped[np.ix_(np.clip(ys, 0, h - 1).astype(int),
                                           np.clip(xs, 0, w - 1).astype(int))]
                    ghost = ghost * valid_y[:, None, None] \
                        * valid_x[None, :, None]
                ghost = _blur(np.ascontiguousarray(ghost),
                              max(0.5, self.radius / 4))
                acc[..., :3] += (self.fade ** i) * ghost[..., :3] \
                    * np.array(self._modulated_tint(i))
            return acc
        if kind in ("streaks", "star"):
            count = self.streaks if kind == "streaks" else 4
            steps = max(2, int(round(self.radius)))
            base = self.angle + (45.0 if kind == "star" else 0.0)
            for s in range(count):
                theta = math.radians(base + s * 180.0 / count)
                ux, uy = math.cos(theta), math.sin(theta)
                tint = np.array(self._modulated_tint(s))
                for k in range(-steps, steps + 1):
                    if k == 0:
                        continue
                    dx, dy = int(round(ux * k)), int(round(uy * k))
                    scale = (self.fade ** abs(k)) / count
                    y0, y1 = max(0, dy), min(h, h + dy)
                    x0, x1 = max(0, dx), min(w, w + dx)
                    if y1 <= y0 or x1 <= x0:
                        continue
                    acc[y0:y1, x0:x1, :3] += scale * tint \
                        * bright[y0 - dy:y1 - dy, x0 - dx:x1 - dx, :3]
            if kind == "star":
                acc[..., :3] += 0.5 * _blur(
                    bright, self.radius / 3)[..., :3] * np.array(self.tint)
            return acc
        acc[..., :3] = _blur(bright, self.radius)[..., :3] \
            * np.array(self.tint)
        return acc

    def _apply_typed(self, data: Any) -> Any:
        if np is not None and isinstance(data, np.ndarray):
            glow = self._glow_array(data)[..., :3]
            s = self.strength * (1.0 - max(self.mix, 0.0))
            g = glow * s
            out = data.copy()
            if self.mode == "add":
                rgb = data[..., :3] + g
            else:
                rgb = 1.0 - (1.0 - data[..., :3]) \
                    * (1.0 - np.clip(g, 0.0, 1.0))
            if self.mix < 0:
                rgb = rgb * (1.0 + self.mix) \
                    + glow * self.strength * (-self.mix)
            out[..., :3] = rgb
            return out
        glow = self._glow_rows(data)
        rows = _rows(data)
        s = self.strength * (1.0 - max(self.mix, 0.0))
        out = []
        for y, row in enumerate(rows):
            out_row = []
            for x, px in enumerate(row):
                rgb = []
                for i in range(3):
                    g = glow[y][x][i] * s
                    v = px[i] + g if self.mode == "add" else \
                        1.0 - (1.0 - px[i]) * (1.0 - min(1.0, max(0.0, g)))
                    if self.mix < 0:  # toward glare-only plate
                        v = v * (1.0 + self.mix) \
                            + glow[y][x][i] * self.strength * (-self.mix)
                    rgb.append(v)
                out_row.append(rgb + ([px[3]] if len(px) == 4 else []))
            out.append(out_row)
        return _unrows(out, data)

    def _apply(self, data: Any) -> Any:
        if self.strength == 0 or self.radius == 0 or self.mix >= 1:
            return data
        if self.glare_type != "bloom" or self.mix != 0:
            return self._apply_typed(data)
        lo, hi = self.threshold - self.soft_knee, self.threshold + self.soft_knee
        if np is not None and isinstance(data, np.ndarray):
            lum = data[..., :3] @ np.array(_LUMA)
            t = np.clip((lum - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
            weight = t * t * (3.0 - 2.0 * t)
            bright = data.copy()
            bright[..., :3] = data[..., :3] * weight[..., None] * np.array(self.tint)
            glow = _blur(bright, self.radius)[..., :3] * self.strength
            out = data.copy()
            if self.mode == "add":
                out[..., :3] = data[..., :3] + glow
            else:
                out[..., :3] = 1.0 - (1.0 - data[..., :3]) * (1.0 - np.clip(glow, 0, 1))
            return out
        bright = _pixel_map(data, lambda r, g, b, a: (
            r * _smoothstep(lo, hi, _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b) * self.tint[0],
            g * _smoothstep(lo, hi, _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b) * self.tint[1],
            b * _smoothstep(lo, hi, _LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b) * self.tint[2],
        ) + ((a,) if a is not None else ()))
        glow = _blur(bright, self.radius)
        s, mode = self.strength, self.mode

        def blend(px, gp):
            rgb = tuple(px[i] + gp[i] * s if mode == "add" else
                        1.0 - (1.0 - px[i]) * (1.0 - min(1.0, max(0.0, gp[i] * s)))
                        for i in range(3))
            return list(rgb) + ([px[3]] if len(px) == 4 else [])

        return [[blend(px, glow[y][x]) for x, px in enumerate(row)]
                for y, row in enumerate(data)]

    def to_dict(self) -> dict[str, Any]:
        return {"type": "glare", "strength": self.strength, "radius": self.radius,
                "threshold": self.threshold, "soft_knee": self.soft_knee,
                "tint": list(self.tint), "mode": self.mode, "clamp": self.clamp,
                "glare_type": self.glare_type, "iterations": self.iterations,
                "angle": self.angle, "streaks": self.streaks,
                "fade": self.fade, "color_modulation": self.color_modulation,
                "mix": self.mix}


Bloom = Glare  # Blender calls it Glare; everyone else calls it bloom


@dataclass
class ColorBalance(Node):
    """Lift/gamma/gain colour balance (ASC-CDL style) plus easy controls.

    ``lift`` lifts shadows (offset), ``gamma`` > 1 brightens midtones,
    ``gain`` scales highlights; each is a number or (r, g, b) triple.
    ``temperature`` -1 (cool) .. 1 (warm), ``tint`` -1 (green) .. 1
    (magenta), plus ``saturation`` / ``contrast`` / ``brightness``.
    """

    lift: tuple = (0.0, 0.0, 0.0)
    gamma: tuple = (1.0, 1.0, 1.0)
    gain: tuple = (1.0, 1.0, 1.0)
    temperature: float = 0.0
    tint: float = 0.0
    saturation: float = 1.0
    contrast: float = 1.0
    brightness: float = 0.0
    clamp: bool = False
    type_name = "color_balance"

    def __post_init__(self) -> None:
        self.lift = _triple("lift", self.lift, -1, 1)
        self.gamma = _triple("gamma", self.gamma, 0.05, 8)
        self.gain = _triple("gain", self.gain, 0, 8)
        self.temperature = _check_range("temperature", self.temperature, -1, 1)
        self.tint = _check_range("tint", self.tint, -1, 1)
        self.saturation = _check_range("saturation", self.saturation, 0, 4)
        self.contrast = _check_range("contrast", self.contrast, 0, 4)
        self.brightness = _check_range("brightness", self.brightness, -1, 1)

    def _channel_params(self):
        temp = (1 + 0.18 * self.temperature, 1.0, 1 - 0.18 * self.temperature)
        tint = (1 + 0.08 * self.tint, 1 - 0.12 * self.tint, 1 + 0.08 * self.tint)
        gain = tuple(self.gain[i] * temp[i] * tint[i] for i in range(3))
        return self.lift, tuple(1.0 / g for g in self.gamma), gain

    def _apply(self, data: Any) -> Any:
        lift, power, gain = self._channel_params()
        sat, con, bri = self.saturation, self.contrast, self.brightness
        if np is not None and isinstance(data, np.ndarray):
            rgb = data[..., :3] * np.array(gain) + np.array(lift)
            rgb = np.sign(rgb) * np.abs(rgb) ** np.array(power)
            rgb = (rgb - 0.5) * con + 0.5 + bri
            if sat != 1.0:
                lum = (rgb @ np.array(_LUMA))[..., None]
                rgb = lum + (rgb - lum) * sat
            out = data.copy()
            out[..., :3] = rgb
            return out

        def grade(r, g, b, a):
            rgb = []
            for i, v in enumerate((r, g, b)):
                x = v * gain[i] + lift[i]
                x = math.copysign(abs(x) ** power[i], x)
                rgb.append((x - 0.5) * con + 0.5 + bri)
            if sat != 1.0:
                lum = sum(_LUMA[i] * rgb[i] for i in range(3))
                rgb = [lum + (v - lum) * sat for v in rgb]
            return tuple(rgb) + ((a,) if a is not None else ())

        return _pixel_map(data, grade)

    def params(self) -> dict[str, Any]:
        """Validated colour-balance parameters as a plain dict
        (JSON-able; ColorBalance.from_params / color_balance_params
        round-trip it)."""
        return {"lift": list(self.lift), "gamma": list(self.gamma),
                "gain": list(self.gain),
                "temperature": self.temperature, "tint": self.tint,
                "saturation": self.saturation,
                "contrast": self.contrast,
                "brightness": self.brightness, "clamp": self.clamp}

    @classmethod
    def from_params(cls, params: Any) -> "ColorBalance":
        """Node from a params dict (unknown keys rejected by name)."""
        if not isinstance(params, dict):
            raise ValueError(f"color balance params must be a dict, "
                             f"got {params!r}")
        data = {k: v for k, v in params.items() if k != "type"}
        known = {"lift", "gamma", "gain", "temperature", "tint",
                 "saturation", "contrast", "brightness", "clamp"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown color balance params {unknown}; "
                             f"choose from {sorted(known)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "color_balance", "lift": list(self.lift),
                "gamma": list(self.gamma), "gain": list(self.gain),
                "temperature": self.temperature, "tint": self.tint,
                "saturation": self.saturation, "contrast": self.contrast,
                "brightness": self.brightness, "clamp": self.clamp}


@dataclass
class Vignette(Node):
    """Darken (or tint) the corners. ``radius``/``softness`` are in units
    where the frame corner is 1.0 and the centre is 0; ``center`` is
    (x, y) in 0..1 frame coordinates."""

    strength: float = 0.5
    radius: float = 0.55
    softness: float = 0.45
    center: tuple = (0.5, 0.5)
    color: tuple = (0.0, 0.0, 0.0)
    clamp: bool = False
    type_name = "vignette"

    def __post_init__(self) -> None:
        self.strength = _check_range("vignette strength", self.strength, 0, 1)
        self.radius = _check_range("vignette radius", self.radius, 0, 2)
        self.softness = _check_range("vignette softness", self.softness, 0.001, 2)
        if not isinstance(self.center, (list, tuple)) or len(self.center) != 2:
            raise ValueError(f"vignette center must be (x, y), got {self.center!r}")
        self.center = (_check_range("vignette center x", self.center[0], -1, 2),
                       _check_range("vignette center y", self.center[1], -1, 2))
        self.color = _triple("vignette color", self.color, -1, 4)

    def _falloff(self, u: float, v: float) -> float:
        dx, dy = (u - self.center[0]) * 2.0, (v - self.center[1]) * 2.0
        d = math.hypot(dx, dy) / math.sqrt(2.0)
        return self.strength * _smoothstep(self.radius, self.radius + self.softness, d)

    def _apply(self, data: Any) -> Any:
        if self.strength == 0:
            return data
        h, w, _ = _shape(data)
        us = [(x + 0.5) / w for x in range(w)]
        vs = [(y + 0.5) / h for y in range(h)]
        if np is not None and isinstance(data, np.ndarray):
            dx = (np.array(us) - self.center[0]) * 2.0
            dy = (np.array(vs) - self.center[1]) * 2.0
            d = np.hypot(dx[None, :], dy[:, None]) / math.sqrt(2.0)
            t = np.clip((d - self.radius) / self.softness, 0.0, 1.0)
            fall = (self.strength * t * t * (3.0 - 2.0 * t))[..., None]
            out = data.copy()
            out[..., :3] = data[..., :3] * (1.0 - fall) + np.array(self.color) * fall
            return out
        return [[[(px[i] * (1.0 - f) + self.color[i] * f) if i < 3 else px[i]
                  for i in range(len(px))]
                 for x, px in enumerate(row) for f in (self._falloff(us[x], vs[y]),)]
                for y, row in enumerate(data)]

    def to_dict(self) -> dict[str, Any]:
        return {"type": "vignette", "strength": self.strength,
                "radius": self.radius, "softness": self.softness,
                "center": list(self.center), "color": list(self.color),
                "clamp": self.clamp}


@dataclass
class Defocus(Node):
    """Depth-of-field approximation: one gaussian blur mixed per pixel.

    Without ``depth`` the whole frame mixes toward the blur by ``amount``
    (a soft-focus look). With a ``depth`` map (HxW numbers, list or array)
    pixels at ``focus`` stay sharp and pixels ``focus_range`` or more away
    are fully blurred. This is a single-radius mix, not true variable
    bokeh -- edges between sharp and blurred areas can halo slightly.
    """

    radius: float = 6.0            # gaussian sigma in pixels
    max_blur: Any = None           # cap on effective sigma (pixels)
    amount: float = 1.0
    depth: Any = field(default=None, repr=False)
    focus: float = 0.0
    focus_range: float = 1.0
    clamp: bool = False
    type_name = "defocus"

    def __post_init__(self) -> None:
        self.radius = _check_range("defocus radius", self.radius, 0, 64)
        if self.max_blur is not None:
            self.max_blur = _check_range("defocus max_blur",
                                         self.max_blur, 0, 64)
            self.radius = min(self.radius, self.max_blur)
        self.amount = _check_range("defocus amount", self.amount, 0, 1)
        self.focus = _check_range("defocus focus", self.focus, -1e6, 1e6)
        if not _is_number(self.focus_range) or float(self.focus_range) <= 0:
            raise ValueError(f"defocus focus_range must be > 0, got {self.focus_range!r}")
        self.focus_range = float(self.focus_range)

    def _coc(self, h: int, w: int) -> Any:
        """Circle-of-confusion mix factor per pixel (array or nested list)."""
        if self.depth is None:
            return None  # uniform amount
        if _is_number(self.depth):
            coc = min(1.0, abs(float(self.depth) - self.focus) / self.focus_range)
            return coc * self.amount
        if np is not None and isinstance(self.depth, np.ndarray):
            if self.depth.shape != (h, w):
                raise ValueError(f"depth map must be {h}x{w}, got {self.depth.shape}")
            depth = self.depth.astype("float64")
            if not np.isfinite(depth).all():
                raise ValueError("depth map contains NaN or infinity")
            coc = np.clip(np.abs(depth - self.focus) / self.focus_range, 0, 1)
            return coc * self.amount if np is not None else coc
        depth = self.depth
        if not isinstance(depth, (list, tuple)) or len(depth) != h or \
                any(not isinstance(r, (list, tuple)) or len(r) != w for r in depth):
            raise ValueError(f"depth map must be a {h}x{w} list/array of numbers")
        if not all(_is_number(v) for row in depth for v in row):
            raise ValueError("depth map values must be finite numbers")
        coc = [[min(1.0, abs(float(v) - self.focus) / self.focus_range) * self.amount
                for v in row] for row in depth]
        return np.array(coc) if np is not None else coc

    def _apply(self, data: Any) -> Any:
        if self.amount == 0 or self.radius == 0:
            return data
        h, w, _ = _shape(data)
        coc = self._coc(h, w)
        blurred = _restore_alpha(_blur(data, self.radius), data)
        if np is not None and isinstance(data, np.ndarray):
            mix = self.amount if coc is None else \
                np.asarray(coc, dtype="float64")[..., None]
            return data * (1.0 - mix) + blurred * mix
        if coc is None:
            mix_rows = [[self.amount] * w for _ in range(h)]
        elif _is_number(coc):
            mix_rows = [[float(coc)] * w for _ in range(h)]
        elif np is not None and isinstance(coc, np.ndarray):
            mix_rows = coc.tolist()
        else:
            mix_rows = coc
        return [[[px[i] * (1.0 - mix_rows[y][x]) + blurred[y][x][i] * mix_rows[y][x]
                  for i in range(len(px))]
                 for x, px in enumerate(row)] for y, row in enumerate(data)]

    def to_dict(self) -> dict[str, Any]:
        return {"type": "defocus", "radius": self.radius,
                "max_blur": self.max_blur, "amount": self.amount,
                "focus": self.focus, "focus_range": self.focus_range,
                "has_depth": self.depth is not None, "clamp": self.clamp}


@dataclass
class AlphaOver(Node):
    """Composite ``fg`` over the incoming image (the background).

    ``offset`` is (x, y) pixels of fg's top-left corner on the background
    (may be negative; fg is clipped). ``premultiplied=True`` treats fg RGB
    as already multiplied by its alpha.
    """

    fg: Any = field(repr=False)
    opacity: float = 1.0
    offset: tuple = (0, 0)
    premultiplied: bool = False
    clamp: bool = False
    type_name = "alpha_over"

    def __post_init__(self) -> None:
        self.opacity = _check_range("alpha_over opacity", self.opacity, 0, 1)
        if not isinstance(self.offset, (list, tuple)) or len(self.offset) != 2 or \
                not all(isinstance(v, int) and not isinstance(v, bool)
                        for v in self.offset):
            raise ValueError(f"alpha_over offset must be (x, y) ints, got {self.offset!r}")
        self.offset = (int(self.offset[0]), int(self.offset[1]))
        _to_internal(self.fg)  # validate fg now, not mid-chain

    def _apply(self, bg: Any) -> Any:
        fg, _ = _to_internal(self.fg)
        bh, bw, bc = _shape(bg)
        fh, fw, fc = _shape(fg)
        ox, oy = self.offset
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(bw, ox + fw), min(bh, oy + fh)
        out_channels = 4 if 4 in (bc, fc) else 3
        if np is not None and isinstance(bg, np.ndarray):
            fg = fg if isinstance(fg, np.ndarray) else np.array(fg, dtype="float64")
            out = np.ones((bh, bw, out_channels))
            out[..., :3] = bg[..., :3]
            if out_channels == 4:
                out[..., 3] = bg[..., 3] if bc == 4 else 1.0
            if x1 <= x0 or y1 <= y0 or self.opacity == 0:
                return out
            patch = fg[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            a = (patch[..., 3] if fc == 4 else np.ones(patch.shape[:2])) * self.opacity
            fg_rgb = patch[..., :3] if self.premultiplied and fc == 4 \
                else patch[..., :3] * a[..., None]
            region = out[y0:y1, x0:x1]
            bg_a = region[..., 3] if out_channels == 4 else np.ones(a.shape)
            out_a = a + bg_a * (1.0 - a)
            # Straight-alpha "over": premultiply bg, add, un-premultiply.
            rgb = fg_rgb + region[..., :3] * (bg_a * (1.0 - a))[..., None]
            safe = np.where(out_a > 0, out_a, 1.0)
            region[..., :3] = np.where(out_a[..., None] > 0, rgb / safe[..., None], 0.0)
            if out_channels == 4:
                region[..., 3] = out_a
            return out
        fg_rows = fg.tolist() if np is not None and isinstance(fg, np.ndarray) else fg
        out = [[list(px[:3]) + ([px[3] if bc == 4 else 1.0] if out_channels == 4 else [])
                for px in row] for row in bg]
        for y in range(y0, y1):
            for x in range(x0, x1):
                fp = fg_rows[y - oy][x - ox]
                a = (fp[3] if fc == 4 else 1.0) * self.opacity
                if a == 0:
                    continue
                bp = out[y][x]
                bg_a = bp[3] if out_channels == 4 else 1.0
                out_a = a + bg_a * (1.0 - a)
                for i in range(3):
                    fg_c = fp[i] if self.premultiplied and fc == 4 else fp[i] * a
                    premult = fg_c + bp[i] * bg_a * (1.0 - a)
                    bp[i] = premult / out_a if out_a > 0 else 0.0
                if out_channels == 4:
                    bp[3] = out_a
        return out

    def to_dict(self) -> dict[str, Any]:
        _, meta = _to_internal(self.fg)
        return {"type": "alpha_over", "fg_shape": list(meta["shape"]),
                "opacity": self.opacity, "offset": list(self.offset),
                "premultiplied": self.premultiplied, "clamp": self.clamp}


# --------------------------------------------------------------------------
# Wave-3 nodes: curves, LUT, chroma key, branching (split / mask / merge)
# --------------------------------------------------------------------------

def _curve_points(name: str, pts: Any, y_lo: float, y_hi: float,
                  default: tuple) -> tuple:
    if pts is None:
        return default
    if not isinstance(pts, (list, tuple)) or len(pts) < 2:
        raise ValueError(f"{name} curve needs >=2 (x, y) points, got {pts!r}")
    out = []
    for p in pts:
        if not isinstance(p, (list, tuple)) or len(p) != 2 \
                or not all(_is_number(v) for v in p):
            raise ValueError(f"{name} curve points must be (x, y) numbers, got {p!r}")
        out.append((_check_range(f"{name} curve x", p[0], 0, 1),
                    _check_range(f"{name} curve y", p[1], y_lo, y_hi)))
    if any(out[i][0] >= out[i + 1][0] for i in range(len(out) - 1)):
        raise ValueError(f"{name} curve x values must strictly increase, got {pts!r}")
    return tuple(out)


def _curve_eval(pts: tuple, x: float) -> float:
    """Piecewise-linear, flat extrapolation outside the end points."""
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]  # pragma: no cover


def _wrap_points(pts: tuple) -> tuple:
    """Periodic extension of a hue curve by +-1 in x. On duplicate x
    (points at both 0 and 1) the original point wins, so a ramp like
    [(0, 1.5), (1, 0.5)] reads 1.5 at hue 0 and approaches 0.5 at hue 1."""
    by_x: dict[float, float] = {}
    for px, py in pts:
        by_x[px - 1] = py
    for px, py in pts:
        by_x[px] = py
    for px, py in pts:
        by_x.setdefault(px + 1, py)
    return tuple(sorted(by_x.items()))


def _curve_eval_wrap(pts: tuple, x: float) -> float:
    return _curve_eval(_wrap_points(pts), x % 1.0)


_IDENTITY = ((0.0, 0.0), (1.0, 1.0))


@dataclass
class RGBCurves(Node):
    """Blender RGB Curves: ``master`` applied first, then per-channel
    ``red``/``green``/``blue``. Points are (x, y) in 0..1, piecewise
    linear, flat outside the end points. Alpha untouched."""

    master: Any = None
    red: Any = None
    green: Any = None
    blue: Any = None
    clamp: bool = False
    type_name = "rgb_curves"

    def __post_init__(self) -> None:
        self.master = _curve_points("master", self.master, -1, 2, _IDENTITY)
        self.red = _curve_points("red", self.red, -1, 2, _IDENTITY)
        self.green = _curve_points("green", self.green, -1, 2, _IDENTITY)
        self.blue = _curve_points("blue", self.blue, -1, 2, _IDENTITY)

    def _apply(self, data: Any) -> Any:
        curves = (self.red, self.green, self.blue)
        if np is not None and isinstance(data, np.ndarray):
            out = data.copy()
            for ch in range(3):
                xs = np.array([p[0] for p in self.master])
                ys = np.array([p[1] for p in self.master])
                v = np.interp(data[..., ch], xs, ys)
                xs = np.array([p[0] for p in curves[ch]])
                ys = np.array([p[1] for p in curves[ch]])
                out[..., ch] = np.interp(v, xs, ys)
            return out
        return _pixel_map(data, lambda r, g, b, a: tuple(
            _curve_eval(curves[i], _curve_eval(self.master, v))
            for i, v in enumerate((r, g, b))) + ((a,) if a is not None else ()))

    def to_dict(self) -> dict[str, Any]:
        return {"type": "rgb_curves",
                "master": [list(p) for p in self.master],
                "red": [list(p) for p in self.red],
                "green": [list(p) for p in self.green],
                "blue": [list(p) for p in self.blue], "clamp": self.clamp}


@dataclass
class HueCurves(Node):
    """Hue-vs-X curves (Blender Hue Correct): as a function of hue 0..1,
    ``hue`` shifts hue (-0.5..0.5), ``saturation``/``value`` multiply.
    Curves wrap around the hue circle. Grey pixels (no hue) unchanged."""

    hue: Any = None
    saturation: Any = None
    value: Any = None
    clamp: bool = False
    type_name = "hue_curves"

    def __post_init__(self) -> None:
        self.hue = _curve_points("hue", self.hue, -0.5, 0.5,
                                 ((0.0, 0.0), (1.0, 0.0)))
        self.saturation = _curve_points("saturation", self.saturation, 0, 4,
                                        ((0.0, 1.0), (1.0, 1.0)))
        self.value = _curve_points("value", self.value, 0, 4,
                                   ((0.0, 1.0), (1.0, 1.0)))

    def _apply(self, data: Any) -> Any:
        import colorsys
        if np is not None and isinstance(data, np.ndarray):
            rgb = np.clip(data[..., :3], 0.0, None)
            mx, mn = rgb.max(-1), rgb.min(-1)
            diff = mx - mn
            safe = np.where(diff > 0, diff, 1.0)
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            hue = np.where(mx == r, ((g - b) / safe) % 6,
                           np.where(mx == g, (b - r) / safe + 2,
                                    (r - g) / safe + 4)) / 6.0
            hue = np.where(diff > 0, hue, 0.0)
            sat = np.where(mx > 0, diff / np.where(mx > 0, mx, 1.0), 0.0)

            def wrap_eval(pts):
                ext = _wrap_points(pts)
                return np.interp(hue, [p[0] for p in ext], [p[1] for p in ext])

            h2 = (hue + wrap_eval(self.hue)) % 1.0
            s2 = np.clip(sat * wrap_eval(self.saturation), 0.0, 1.0)
            v2 = mx * wrap_eval(self.value)
            i = np.floor(h2 * 6).astype(int) % 6
            f = h2 * 6 - np.floor(h2 * 6)
            p, q, t = v2 * (1 - s2), v2 * (1 - f * s2), v2 * (1 - (1 - f) * s2)
            sectors = np.stack([np.stack([v2, t, p], -1),
                                np.stack([q, v2, p], -1),
                                np.stack([p, v2, t], -1),
                                np.stack([p, q, v2], -1),
                                np.stack([t, p, v2], -1),
                                np.stack([v2, p, q], -1)])
            out = data.copy()
            out[..., :3] = np.take_along_axis(
                sectors, i[None, ..., None], axis=0)[0]
            return out

        def grade(r, g, b, a):
            h, s, v = colorsys.rgb_to_hsv(max(r, 0.0), max(g, 0.0), max(b, 0.0))
            s2 = min(1.0, s * _curve_eval_wrap(self.saturation, h))
            v2 = v * _curve_eval_wrap(self.value, h)
            h2 = (h + _curve_eval_wrap(self.hue, h)) % 1.0
            return colorsys.hsv_to_rgb(h2, s2, v2) \
                + ((a,) if a is not None else ())

        return _pixel_map(data, grade)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "hue_curves", "hue": [list(p) for p in self.hue],
                "saturation": [list(p) for p in self.saturation],
                "value": [list(p) for p in self.value], "clamp": self.clamp}


def _parse_cube(text: str) -> dict[str, Any]:
    """Parse .cube LUT text (1D or 3D, DOMAIN_MIN/MAX, TITLE)."""
    size1 = size3 = None
    domain_min, domain_max, title = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ""
    rows: list[tuple[float, float, float]] = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0].upper()
        if key == "TITLE":
            title = line[len(parts[0]):].strip().strip('"')
        elif key in ("LUT_1D_SIZE", "LUT_3D_SIZE"):
            if len(parts) != 2 or not parts[1].isdigit() or int(parts[1]) < 2:
                raise ValueError(f"{key} must be an integer >= 2, got {line!r}")
            if key == "LUT_1D_SIZE":
                size1 = int(parts[1])
            else:
                size3 = int(parts[1])
        elif key in ("DOMAIN_MIN", "DOMAIN_MAX"):
            if len(parts) != 4 or not all(_is_number(float(p)) for p in parts[1:]):
                raise ValueError(f"{key} needs 3 numbers, got {line!r}")
            vals = tuple(float(p) for p in parts[1:])
            if key == "DOMAIN_MIN":
                domain_min = vals  # type: ignore[assignment]
            else:
                domain_max = vals  # type: ignore[assignment]
        elif key in ("LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"):
            continue  # legacy alias of domain; domain keys win if present
        else:
            try:
                vals = tuple(float(p) for p in parts)
            except ValueError:
                raise ValueError(f"bad .cube line {line!r}") from None
            if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
                raise ValueError(f".cube data rows need 3 finite numbers, "
                                 f"got {line!r}")
            rows.append(vals)  # type: ignore[arg-type]
    if (size1 is None) == (size3 is None):
        raise ValueError(".cube needs exactly one of LUT_1D_SIZE / LUT_3D_SIZE")
    size = size1 or size3
    assert size is not None
    expected = size if size1 else size ** 3
    if len(rows) != expected:
        raise ValueError(f".cube declares size {size} ({expected} rows) but "
                         f"has {len(rows)} data rows")
    if any(domain_max[i] <= domain_min[i] for i in range(3)):
        raise ValueError("DOMAIN_MAX must exceed DOMAIN_MIN per channel")
    return {"table": rows, "size": size, "dimension": 1 if size1 else 3,
            "domain_min": domain_min, "domain_max": domain_max,
            "title": title}


@dataclass
class LUT(Node):
    """1D/3D colour LUT (.cube). Build via ``lut("look.cube")``,
    ``lut(cube_text)``, ``LUT.from_cube_text(...)`` or directly with
    ``table=[(r, g, b), ...], size=N, dimension=3`` (red fastest, the
    .cube order). ``strength`` mixes graded with original. Trilinear
    (3D) / linear (1D) interpolation; inputs outside the domain clamp
    to the domain edge. Alpha untouched."""

    table: Any = field(repr=False)
    size: int = 0
    dimension: int = 3
    domain_min: tuple = (0.0, 0.0, 0.0)
    domain_max: tuple = (1.0, 1.0, 1.0)
    strength: float = 1.0
    title: str = ""
    clamp: bool = False
    type_name = "lut"

    def __post_init__(self) -> None:
        if not isinstance(self.table, (list, tuple)) or not self.table:
            raise ValueError("LUT table must be a non-empty list of (r, g, b)")
        rows = []
        for row in self.table:
            if not isinstance(row, (list, tuple)) or len(row) != 3 \
                    or not all(_is_number(v) for v in row):
                raise ValueError(f"LUT rows must be (r, g, b) numbers, got {row!r}")
            rows.append(tuple(float(v) for v in row))
        self.table = tuple(rows)
        if self.dimension not in (1, 3):
            raise ValueError(f"LUT dimension must be 1 or 3, got {self.dimension!r}")
        if not self.size:  # infer
            self.size = len(rows) if self.dimension == 1 \
                else round(len(rows) ** (1 / 3))
        expected = self.size if self.dimension == 1 else self.size ** 3
        if self.size < 2 or expected != len(rows):
            raise ValueError(f"LUT size {self.size} dimension {self.dimension} "
                             f"needs {expected} rows, got {len(rows)}")
        self.domain_min = _triple("domain_min", self.domain_min, -1e6, 1e6)
        self.domain_max = _triple("domain_max", self.domain_max, -1e6, 1e6)
        if any(self.domain_max[i] <= self.domain_min[i] for i in range(3)):
            raise ValueError("domain_max must exceed domain_min per channel")
        self.strength = _check_range("lut strength", self.strength, 0, 1)

    @classmethod
    def from_cube_text(cls, text: str, **kw: Any) -> "LUT":
        return cls(**{**_parse_cube(text), **kw})

    @classmethod
    def from_cube_file(cls, path: Any, **kw: Any) -> "LUT":
        with open(path, encoding="utf-8", errors="replace") as fh:
            return cls.from_cube_text(fh.read(), **kw)

    @classmethod
    def identity(cls, size: int = 2, dimension: int = 3, **kw: Any) -> "LUT":
        if dimension == 1:
            table = [(i / (size - 1),) * 3 for i in range(size)]
        else:
            table = [(r / (size - 1), g / (size - 1), b / (size - 1))
                     for b in range(size) for g in range(size)
                     for r in range(size)]
        return cls(table=table, size=size, dimension=dimension, **kw)

    def _norm(self, rgb) -> tuple[float, float, float]:
        return tuple(min(1.0, max(0.0, (rgb[i] - self.domain_min[i])
                                  / (self.domain_max[i] - self.domain_min[i])))
                     for i in range(3))  # type: ignore[return-value]

    def _lookup(self, rgb) -> tuple[float, float, float]:
        u = self._norm(rgb)
        n = self.size
        if self.dimension == 1:
            out = []
            for ch in range(3):
                pos = u[ch] * (n - 1)
                lo = min(int(pos), n - 2)
                frac = pos - lo
                out.append(self.table[lo][ch] * (1 - frac)
                           + self.table[lo + 1][ch] * frac)
            return tuple(out)  # type: ignore[return-value]
        pos = [u[i] * (n - 1) for i in range(3)]
        lo = [min(int(p), n - 2) for p in pos]
        frac = [pos[i] - lo[i] for i in range(3)]
        acc = [0.0, 0.0, 0.0]
        for db in (0, 1):
            for dg in (0, 1):
                for dr in (0, 1):
                    w = ((frac[0] if dr else 1 - frac[0])
                         * (frac[1] if dg else 1 - frac[1])
                         * (frac[2] if db else 1 - frac[2]))
                    row = self.table[((lo[2] + db) * n + lo[1] + dg) * n
                                     + lo[0] + dr]
                    for ch in range(3):
                        acc[ch] += w * row[ch]
        return tuple(acc)  # type: ignore[return-value]

    def _apply(self, data: Any) -> Any:
        if self.strength == 0:
            return data
        s = self.strength
        if np is not None and isinstance(data, np.ndarray) \
                and self.dimension == 3:
            n = self.size
            table = np.array(self.table).reshape(n, n, n, 3)  # [b, g, r]
            u = np.clip((data[..., :3] - np.array(self.domain_min))
                        / (np.array(self.domain_max)
                           - np.array(self.domain_min)), 0.0, 1.0)
            pos = u * (n - 1)
            lo = np.minimum(pos.astype(int), n - 2)
            frac = pos - lo
            graded = np.zeros_like(data[..., :3])
            for db in (0, 1):
                for dg in (0, 1):
                    for dr in (0, 1):
                        w = ((frac[..., 0] if dr else 1 - frac[..., 0])
                             * (frac[..., 1] if dg else 1 - frac[..., 1])
                             * (frac[..., 2] if db else 1 - frac[..., 2]))
                        graded += w[..., None] * table[lo[..., 2] + db,
                                                       lo[..., 1] + dg,
                                                       lo[..., 0] + dr]
            out = data.copy()
            out[..., :3] = data[..., :3] * (1 - s) + graded * s
            return out
        return _pixel_map(data, lambda r, g, b, a: tuple(
            v * (1 - s) + gv * s
            for v, gv in zip((r, g, b), self._lookup((r, g, b))))
            + ((a,) if a is not None else ()))

    def to_dict(self) -> dict[str, Any]:
        return {"type": "lut", "table": [list(r) for r in self.table],
                "size": self.size, "dimension": self.dimension,
                "domain_min": list(self.domain_min),
                "domain_max": list(self.domain_max),
                "strength": self.strength, "title": self.title,
                "clamp": self.clamp}


_KEY_COLORS = {"green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0),
               "red": (1.0, 0.0, 0.0)}


@dataclass
class ChromaKey(Node):
    """Green/blue-screen keyer. Alpha = smoothstep of chroma distance
    from ``key`` (``"green"``/``"blue"``/``"#00ff00"``/(r, g, b)):
    pixels within ``tolerance`` of the key chroma go transparent,
    ``softness`` feathers the edge. ``despill`` pulls the key's dominant
    channel down toward the other channels (spill removal). Output is
    always RGBA; existing alpha multiplies the key alpha."""

    key: Any = "green"
    tolerance: float = 0.25
    softness: float = 0.35
    despill: float = 1.0
    clamp: bool = False
    type_name = "chroma_key"

    def __post_init__(self) -> None:
        if isinstance(self.key, str):
            text = self.key.strip().lower()
            if text in _KEY_COLORS:
                self.key = _KEY_COLORS[text]
            elif text.startswith("#") and len(text) == 7:
                try:
                    self.key = tuple(int(text[i:i + 2], 16) / 255.0
                                     for i in (1, 3, 5))
                except ValueError:
                    raise ValueError(f"bad chroma key colour {self.key!r}") from None
            else:
                raise ValueError(f"chroma key must be 'green', 'blue', 'red', "
                                 f"'#rrggbb' or (r, g, b), got {self.key!r}")
        self.key = _triple("chroma key", self.key, 0, 4)
        if sum(self.key) <= 0:
            raise ValueError("chroma key colour must not be black")
        self.tolerance = _check_range("chroma tolerance", self.tolerance, 0, 2)
        self.softness = _check_range("chroma softness", self.softness, 0.001, 2)
        self.despill = _check_range("despill", self.despill, 0, 1)

    def _apply(self, data: Any) -> Any:
        key_chroma = tuple(v / sum(self.key) for v in self.key)
        dom = max(range(3), key=lambda i: self.key[i])
        tol, soft, despill = self.tolerance, self.softness, self.despill
        if np is not None and isinstance(data, np.ndarray):
            rgb = np.clip(data[..., :3], 0.0, None)
            total = rgb.sum(-1, keepdims=True)
            chroma = np.where(total > 0, rgb / np.where(total > 0, total, 1),
                              1.0 / 3.0)
            dist = np.linalg.norm(chroma - np.array(key_chroma), axis=-1)
            t = np.clip((dist - tol) / soft, 0.0, 1.0)
            alpha = t * t * (3.0 - 2.0 * t)
            if data.shape[2] == 4:
                alpha = alpha * data[..., 3]
            out_rgb = data[..., :3].copy()
            if despill:
                others = np.delete(out_rgb, dom, axis=-1).max(-1)
                excess = np.maximum(out_rgb[..., dom] - others, 0.0)
                out_rgb[..., dom] -= despill * excess
            return np.concatenate([out_rgb, alpha[..., None]], axis=-1)

        def key_px(r, g, b, a):
            rgb = [max(r, 0.0), max(g, 0.0), max(b, 0.0)]
            total = sum(rgb)
            chroma = [v / total for v in rgb] if total > 0 else [1 / 3] * 3
            dist = math.sqrt(sum((chroma[i] - key_chroma[i]) ** 2
                                 for i in range(3)))
            alpha = _smoothstep(tol, tol + soft, dist) * (a if a is not None else 1.0)
            out = [r, g, b]
            if despill:
                others = max(out[i] for i in range(3) if i != dom)
                out[dom] -= despill * max(out[dom] - others, 0.0)
            return tuple(out) + (alpha,)

        return _pixel_map(data, key_px)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "chroma_key", "key": list(self.key),
                "tolerance": self.tolerance, "softness": self.softness,
                "despill": self.despill, "clamp": self.clamp}


def _mask_values(mask: Any, h: int, w: int) -> Any:
    """Mask -> HxW floats 0..1 (ndarray if numpy on, else nested lists).

    Accepts a scalar, HxW numbers, or an HxWx1/3/4 image (alpha if RGBA,
    else luma) -- so a cryptomatte/chroma alpha can drive a branch.
    """
    if _is_number(mask):
        v = min(1.0, max(0.0, float(mask)))
        return np.full((h, w), v) if np is not None else [[v] * w for _ in range(h)]
    if np is not None and isinstance(mask, np.ndarray):
        arr = mask.astype("float64")
        if arr.ndim == 3 and arr.shape[:2] == (h, w) and arr.shape[2] in (1, 3, 4):
            arr = arr[..., 3] if arr.shape[2] == 4 else \
                arr[..., 0] if arr.shape[2] == 1 else arr @ np.array(_LUMA)
        if arr.shape != (h, w) or not np.isfinite(arr).all():
            raise ValueError(f"mask must be {h}x{w} (or HxWx3/4 image), "
                             f"got shape {mask.shape}")
        return np.clip(arr, 0.0, 1.0)
    if isinstance(mask, (list, tuple)) and len(mask) == h and mask \
            and isinstance(mask[0], (list, tuple)) and len(mask[0]) == w \
            and mask[0] and isinstance(mask[0][0], (list, tuple)):
        data, _ = _to_internal(mask)  # image mask
        if np is not None and isinstance(data, np.ndarray):
            return _mask_values(data, h, w)
        rows = [[px[3] if len(px) == 4 else sum(_LUMA[i] * px[i] for i in range(3))
                 for px in row] for row in data]
        return [[min(1.0, max(0.0, v)) for v in row] for row in rows]
    if not isinstance(mask, (list, tuple)) or len(mask) != h or \
            any(not isinstance(r, (list, tuple)) or len(r) != w for r in mask) or \
            not all(_is_number(v) for row in mask for v in row):
        raise ValueError(f"mask must be a scalar or {h}x{w} numbers/image")
    rows = [[min(1.0, max(0.0, float(v))) for v in row] for row in mask]
    return np.array(rows) if np is not None else rows


def _promote(data: Any, channels: int) -> Any:
    """Pad RGB -> RGBA (alpha 1) in internal form."""
    if _shape(data)[2] >= channels:
        return data
    if np is not None and isinstance(data, np.ndarray):
        out = np.ones(data.shape[:2] + (channels,))
        out[..., :3] = data[..., :3]
        return out
    return [[list(px[:3]) + [1.0] for px in row] for row in data]


def _blend(base: Any, top: Any, mask: Any) -> Any:
    """base*(1-mask) + top*mask per pixel, promoting RGB->RGBA as needed."""
    channels = max(_shape(base)[2], _shape(top)[2])
    base, top = _promote(base, channels), _promote(top, channels)
    if np is not None and isinstance(base, np.ndarray):
        m = np.asarray(mask, dtype="float64")[..., None]
        top = top if isinstance(top, np.ndarray) else np.array(top)
        return base * (1.0 - m) + top * m
    if np is not None and isinstance(mask, np.ndarray):
        mask = mask.tolist()
    top_rows = top.tolist() if np is not None and isinstance(top, np.ndarray) else top
    return [[[px[i] * (1.0 - mask[y][x]) + top_rows[y][x][i] * mask[y][x]
              for i in range(channels)]
             for x, px in enumerate(row)] for y, row in enumerate(base)]


def _apply_spec(data: Any, spec: Any) -> Any:
    for node in _resolve_nodes(spec):
        data = node._apply(data)
    return data


@dataclass
class Branch(Node):
    """Compositor branching: run ``then`` nodes where ``mask`` is 1 and
    ``otherwise`` nodes where it is 0, feather-blending in between.
    Each side is any node spec (node/dict/preset/list). This is the
    split -> grade-each-side -> merge pattern as one node."""

    mask: Any = field(repr=False)
    then: Any = None
    otherwise: Any = None
    clamp: bool = False
    type_name = "branch"

    def __post_init__(self) -> None:
        _resolve_nodes(self.then)       # validate specs now
        _resolve_nodes(self.otherwise)

    def _apply(self, data: Any) -> Any:
        h, w, _ = _shape(data)
        mask = _mask_values(self.mask, h, w)
        return _blend(_apply_spec(data, self.otherwise),
                      _apply_spec(data, self.then), mask)

    def to_dict(self) -> dict[str, Any]:
        mask = self.mask.tolist() if np is not None \
            and isinstance(self.mask, np.ndarray) else self.mask
        return {"type": "branch", "mask": mask,
                "then": [n.to_dict() for n in _resolve_nodes(self.then)],
                "otherwise": [n.to_dict()
                              for n in _resolve_nodes(self.otherwise)],
                "clamp": self.clamp}


@dataclass
class Masked(Node):
    """Apply ``nodes`` only inside ``mask`` (feather = blur sigma in px,
    ``invert`` flips the mask) -- e.g. grade one cryptomatte object."""

    nodes: Any = None
    mask: Any = field(default=None, repr=False)
    invert: bool = False
    feather: float = 0.0
    clamp: bool = False
    type_name = "masked"

    def __post_init__(self) -> None:
        if self.mask is None:
            raise ValueError("masked needs a mask (scalar, HxW, or image)")
        self.feather = _check_range("masked feather", self.feather, 0, 64)
        _resolve_nodes(self.nodes)

    def _apply(self, data: Any) -> Any:
        h, w, _ = _shape(data)
        mask = _mask_values(self.mask, h, w)
        if self.feather:
            img = [[[float(mask[y][x])] * 3 for x in range(w)]
                   for y in range(h)] if not (np is not None
                                              and isinstance(mask, np.ndarray)) \
                else np.repeat(mask[..., None], 3, axis=-1)
            blurred = _blur(img, self.feather)
            mask = blurred[..., 0] if np is not None \
                and isinstance(blurred, np.ndarray) else \
                [[px[0] for px in row] for row in blurred]
        if self.invert:
            mask = 1.0 - mask if np is not None \
                and isinstance(mask, np.ndarray) else \
                [[1.0 - v for v in row] for row in mask]
        return _blend(data, _apply_spec(data, self.nodes), mask)

    def to_dict(self) -> dict[str, Any]:
        mask = self.mask.tolist() if np is not None \
            and isinstance(self.mask, np.ndarray) else self.mask
        return {"type": "masked",
                "nodes": [n.to_dict() for n in _resolve_nodes(self.nodes)],
                "mask": mask, "invert": self.invert,
                "feather": self.feather, "clamp": self.clamp}


@dataclass
class Parallel(Node):
    """Split/merge: apply every branch spec to the same input, merge with
    ``mode`` average (``weights`` honoured) / add / screen / multiply /
    max / min. Alpha comes from the first branch."""

    branches: Any = None
    mode: str = "average"
    weights: Any = None
    clamp: bool = False
    type_name = "parallel"

    def __post_init__(self) -> None:
        if not isinstance(self.branches, (list, tuple)) or not self.branches:
            raise ValueError("parallel needs a non-empty list of branch specs")
        if self.mode not in ("average", "add", "screen", "multiply",
                             "max", "min"):
            raise ValueError(f"parallel mode must be average/add/screen/"
                             f"multiply/max/min, got {self.mode!r}")
        for spec in self.branches:
            _resolve_nodes(spec)
        if self.weights is not None:
            if len(self.weights) != len(self.branches) or \
                    not all(_is_number(v) and float(v) >= 0 for v in self.weights) \
                    or sum(self.weights) <= 0:
                raise ValueError("parallel weights must be >=0 numbers, one "
                                 "per branch, not all zero")
            self.weights = tuple(float(v) for v in self.weights)

    def _apply(self, data: Any) -> Any:
        outs = [_apply_spec(data, spec) for spec in self.branches]
        channels = max(_shape(o)[2] for o in outs)
        outs = [_promote(o, channels) for o in outs]
        weights = self.weights or tuple(1.0 for _ in outs)
        if np is not None and isinstance(data, np.ndarray):
            stack = np.stack([o if isinstance(o, np.ndarray) else np.array(o)
                              for o in outs])
            if self.mode == "average":
                w = np.array(weights) / sum(weights)
                merged = np.tensordot(w, stack, axes=1)
            elif self.mode == "add":
                merged = stack.sum(0)
            elif self.mode == "screen":
                merged = 1.0 - np.prod(1.0 - np.clip(stack, 0, 1), axis=0)
            elif self.mode == "multiply":
                merged = np.prod(stack, axis=0)
            elif self.mode == "max":
                merged = stack.max(0)
            else:
                merged = stack.min(0)
            if channels == 4:
                merged = merged.copy()
                merged[..., 3] = stack[0][..., 3]
            return merged
        rows = [o.tolist() if np is not None and isinstance(o, np.ndarray)
                else o for o in outs]
        h, w, _ = _shape(data)
        total = sum(weights)
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                px = []
                for ch in range(channels):
                    vals = [rows[i][y][x][ch] for i in range(len(rows))]
                    if ch == 3:
                        px.append(vals[0])
                    elif self.mode == "average":
                        px.append(sum(weights[i] * vals[i]
                                      for i in range(len(vals))) / total)
                    elif self.mode == "add":
                        px.append(sum(vals))
                    elif self.mode == "screen":
                        prod = 1.0
                        for v in vals:
                            prod *= 1.0 - min(1.0, max(0.0, v))
                        px.append(1.0 - prod)
                    elif self.mode == "multiply":
                        prod = 1.0
                        for v in vals:
                            prod *= v
                        px.append(prod)
                    elif self.mode == "max":
                        px.append(max(vals))
                    else:
                        px.append(min(vals))
                row.append(px)
            out.append(row)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"type": "parallel",
                "branches": [[n.to_dict() for n in _resolve_nodes(s)]
                             for s in self.branches],
                "mode": self.mode,
                "weights": list(self.weights) if self.weights else None,
                "clamp": self.clamp}


@dataclass
class Switch(Node):
    """Branching by selection: apply only ``branches[index]``."""

    branches: Any = None
    index: int = 0
    clamp: bool = False
    type_name = "switch"

    def __post_init__(self) -> None:
        if not isinstance(self.branches, (list, tuple)) or not self.branches:
            raise ValueError("switch needs a non-empty list of branch specs")
        if not isinstance(self.index, int) or isinstance(self.index, bool) \
                or not 0 <= self.index < len(self.branches):
            raise ValueError(f"switch index must be 0..{len(self.branches) - 1}, "
                             f"got {self.index!r}")
        for spec in self.branches:
            _resolve_nodes(spec)

    def _apply(self, data: Any) -> Any:
        return _apply_spec(data, self.branches[self.index])

    def to_dict(self) -> dict[str, Any]:
        return {"type": "switch",
                "branches": [[n.to_dict() for n in _resolve_nodes(s)]
                             for s in self.branches],
                "index": self.index, "clamp": self.clamp}




# --------------------------------------------------------------------------
# Wave-8 nodes: blur, denoise, transform, blend/mix, file output
# --------------------------------------------------------------------------

@dataclass
class Blur(Node):
    """Blender Blur node: separable gaussian, sigma in pixels.

    ``sigma`` sets both axes; ``sigma_x``/``sigma_y`` override per axis
    (motion/aniso blur). Alpha is blurred too (as in Blender, so a glow
    plate softens correctly); ``blur_alpha=False`` keeps alpha sharp.
    Edge handling is replicate, so a solid frame stays exactly solid.
    """

    sigma: float = 2.0
    sigma_x: Any = None
    sigma_y: Any = None
    blur_alpha: bool = True
    clamp: bool = False
    type_name = "blur"

    def __post_init__(self) -> None:
        self.sigma = _check_range("blur sigma", self.sigma, 0, 64)
        self.sigma_x = self.sigma if self.sigma_x is None else \
            _check_range("blur sigma_x", self.sigma_x, 0, 64)
        self.sigma_y = self.sigma if self.sigma_y is None else \
            _check_range("blur sigma_y", self.sigma_y, 0, 64)

    def _apply(self, data: Any) -> Any:
        out = _blur_xy(data, self.sigma_x, self.sigma_y)
        return out if self.blur_alpha else _restore_alpha(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "blur", "sigma": self.sigma,
                "sigma_x": self.sigma_x, "sigma_y": self.sigma_y,
                "blur_alpha": self.blur_alpha, "clamp": self.clamp}


@dataclass
class FilmGrain(Node):
    """Deterministic film grain: per-pixel monochrome (or per-channel
    with ``color=True``) gaussian-ish noise added in display space,
    scaled by ``amount`` and optionally stronger in shadows
    (``shadow_weight`` 0..1, like real film). Same ``seed`` + same
    frame size = identical grain, so animation can hold or re-roll it
    per frame by changing the seed. Alpha is preserved."""

    amount: float = 0.08
    seed: int = 1
    color: bool = False
    shadow_weight: float = 0.5
    clamp: bool = False
    type_name = "film_grain"

    def __post_init__(self) -> None:
        self.amount = _check_range("film grain amount", self.amount, 0, 1)
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError(f"film grain seed must be an int, got "
                             f"{self.seed!r}. Example: seed=7.")
        self.shadow_weight = _check_range(
            "film grain shadow_weight", self.shadow_weight, 0, 1)

    def _apply(self, data: Any) -> Any:
        if self.amount == 0:
            return data
        import random as _random
        rng = _random.Random(self.seed)
        rows = _rows(data)
        out = []
        for row in rows:
            orow = []
            for px in row:
                lum = sum(_LUMA[i] * px[i] for i in range(3))
                scale = self.amount * (1.0 - self.shadow_weight
                                       * min(1.0, max(0.0, lum)))
                if self.color:
                    noise = [(rng.random() + rng.random() - 1.0) * scale
                             for _ in range(3)]
                else:
                    n = (rng.random() + rng.random() - 1.0) * scale
                    noise = [n, n, n]
                orow.append([px[i] + noise[i] if i < 3 else px[i]
                             for i in range(len(px))])
            out.append(orow)
        return _unrows(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "film_grain", "amount": self.amount,
                "seed": self.seed, "color": self.color,
                "shadow_weight": self.shadow_weight, "clamp": self.clamp}


@dataclass
class Sharpen(Node):
    """Unsharp-mask sharpen filter: out = in + amount*(in - blur(in)).
    ``radius`` is the blur sigma in pixels, ``threshold`` (0..1) keeps
    flat areas untouched (only detail stronger than the threshold is
    boosted, Blender Sharpen-style). Alpha is preserved."""

    amount: float = 1.0
    radius: float = 1.5
    threshold: float = 0.0
    clamp: bool = False
    type_name = "sharpen"

    def __post_init__(self) -> None:
        self.amount = _check_range("sharpen amount", self.amount, 0, 8)
        self.radius = _check_range("sharpen radius", self.radius, 0, 64)
        self.threshold = _check_range("sharpen threshold",
                                      self.threshold, 0, 1)

    def _apply(self, data: Any) -> Any:
        if self.amount == 0 or self.radius == 0:
            return data
        blurred = _blur(data, self.radius)
        amt, thr = self.amount, self.threshold
        if np is not None and isinstance(data, np.ndarray):
            detail = data - blurred
            if thr:
                detail = np.sign(detail) * np.maximum(
                    np.abs(detail) - thr, 0.0)
            out = data + amt * detail
            if data.shape[-1] == 4:
                out[..., 3] = data[..., 3]
            return out
        brows = _rows(blurred)
        out = []
        for y, row in enumerate(_rows(data)):
            orow = []
            for x, px in enumerate(row):
                opx = []
                for i in range(len(px)):
                    if i >= 3:
                        opx.append(px[i])
                        continue
                    d = px[i] - brows[y][x][i]
                    if thr:
                        d = math.copysign(max(abs(d) - thr, 0.0), d)
                    opx.append(px[i] + amt * d)
                orow.append(opx)
            out.append(orow)
        return _unrows(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "sharpen", "amount": self.amount,
                "radius": self.radius, "threshold": self.threshold,
                "clamp": self.clamp}


def _guide_image(guide: Any, h: int, w: int, name: str) -> Any:
    data, _ = _to_internal(guide)
    if _shape(data)[:2] != (h, w):
        raise ValueError(f"denoise {name} must be {h}x{w}, "
                         f"got {_shape(data)[:2]}")
    if np is not None and not isinstance(data, np.ndarray):
        data = np.array(data, dtype="float64")
    return data[..., :3] if np is not None and isinstance(data, np.ndarray) \
        else [[px[:3] for px in row] for row in data]


@dataclass
class Denoise(Node):
    """Blender Denoise node: edge-aware cleanup of a noisy render.

    Uses ashen_easy.denoiser (SVGF a-trous, OIDN-style inputs) when numpy
    is available: optional ``albedo``/``normal`` HxWx3 AOVs and ``depth``
    HxW sharpen edge stopping exactly as in Blender/OIDN. Without numpy
    a pure-Python bilateral fallback runs (same API, slower, noisier).
    ``strength`` mixes denoised (1) with the original (0). Alpha passes
    through untouched. Honest limit: classical filter, not OIDN's net.

    Blender-depth controls: ``prefilter`` ``"none"|"fast"|"accurate"``
    (OIDN prefiltering of the guide AOVs: fast = light guide blur,
    accurate = stronger guide blur + renormalised normals, so noisy
    guides stop leaking noise-shaped edges), ``hdr`` (True keeps HDR
    values >1 through the filter, as Blender's HDR toggle; False
    clamps to LDR first), ``use_albedo``/``use_normal`` toggles to
    ignore a supplied guide without dropping it from the graph.
    """

    quality: str = "balanced"      # fast | balanced | high
    strength: float = 1.0
    albedo: Any = field(default=None, repr=False)
    normal: Any = field(default=None, repr=False)
    depth: Any = field(default=None, repr=False)
    clamp: bool = False
    prefilter: str = "accurate"    # none | fast | accurate (Blender/OIDN)
    hdr: bool = True
    use_albedo: bool = True
    use_normal: bool = True
    type_name = "denoise"

    def __post_init__(self) -> None:
        if self.quality not in ("fast", "balanced", "high"):
            raise ValueError(f"denoise quality must be fast/balanced/high, "
                             f"got {self.quality!r}")
        self.strength = _check_range("denoise strength", self.strength, 0, 1)
        if str(self.prefilter).lower() not in ("none", "fast", "accurate"):
            raise ValueError(f"denoise prefilter must be none/fast/accurate, "
                             f"got {self.prefilter!r}")
        self.prefilter = str(self.prefilter).lower()
        for name in ("albedo", "normal"):
            if getattr(self, name) is not None:
                _to_internal(getattr(self, name))  # validate now

    def _bilateral(self, data: Any) -> Any:
        """Pure-Python fallback: iterated 3x3 edge-stopping filter."""
        iters = {"fast": 1, "balanced": 2, "high": 3}[self.quality]
        sigma_c = {"fast": 0.35, "balanced": 0.30, "high": 0.22}[self.quality]
        rows = data.tolist() if np is not None \
            and isinstance(data, np.ndarray) else data
        if not self.hdr:
            rows = [[[min(1.0, max(0.0, v)) if i < 3 else v
                      for i, v in enumerate(px)] for px in row]
                    for row in rows]
        h, w, c = _shape(rows)
        for _ in range(iters):
            out = []
            for y in range(h):
                row = []
                for x in range(w):
                    centre = rows[y][x]
                    acc, wsum = [0.0, 0.0, 0.0], 0.0
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            px = rows[min(h - 1, max(0, y + dy))][
                                min(w - 1, max(0, x + dx))]
                            d = sum((centre[i] - px[i]) ** 2 for i in range(3))
                            weight = math.exp(-d / (2 * sigma_c ** 2)) / \
                                (1 + abs(dx) + abs(dy))
                            wsum += weight
                            for i in range(3):
                                acc[i] += weight * px[i]
                    px_out = [v / wsum for v in acc]
                    if c == 4:
                        px_out.append(centre[3])
                    row.append(px_out)
                out.append(row)
            rows = out
        return rows

    def _apply(self, data: Any) -> Any:
        if self.strength == 0:
            return data
        h, w, c = _shape(data)
        clean = None
        if np is not None and isinstance(data, np.ndarray):
            try:
                try:
                    from . import denoiser as _dn  # package import
                except Exception:
                    import denoiser as _dn  # type: ignore[no-redef]
                kw: dict[str, Any] = {}
                if self.albedo is not None and self.use_albedo:
                    kw["albedo"] = _guide_image(self.albedo, h, w, "albedo")
                if self.normal is not None and self.use_normal:
                    kw["normal"] = _guide_image(self.normal, h, w, "normal")
                if self.prefilter != "none":
                    sigma = 0.7 if self.prefilter == "fast" else 1.4
                    for guide in ("albedo", "normal"):
                        if guide in kw:
                            kw[guide] = _blur(kw[guide], sigma)
                    if "normal" in kw:  # renormalise blurred normals
                        nrm = kw["normal"]
                        length = np.linalg.norm(nrm, axis=-1, keepdims=True)
                        kw["normal"] = np.where(length > 1e-9,
                                                nrm / np.maximum(length, 1e-9),
                                                nrm)
                if self.depth is not None:
                    dep = np.asarray(self.depth, dtype="float64")
                    if dep.ndim == 3:
                        dep = dep[..., 0]
                    if dep.shape != (h, w):
                        raise ValueError(f"denoise depth must be {h}x{w}, "
                                         f"got {dep.shape}")
                    kw["depth"] = dep
                rgb = np.maximum(data[..., :3], 0.0)
                if not self.hdr:
                    rgb = np.clip(rgb, 0.0, 1.0)
                clean_rgb = _dn.denoise(rgb, quality=self.quality, **kw)
                if not self.hdr:
                    clean_rgb = np.clip(clean_rgb, 0.0, 1.0)
                clean = data.copy()
                clean[..., :3] = clean_rgb
            except ImportError:
                clean = None  # fall through to bilateral
        if clean is None:
            if self.depth is not None and np is None:
                dep = self.depth
                if not (isinstance(dep, (list, tuple)) and len(dep) == h
                        and all(isinstance(r, (list, tuple)) and len(r) == w
                                for r in dep)):
                    raise ValueError(f"denoise depth must be {h}x{w}")
            clean = self._bilateral(data)
            if np is not None and isinstance(data, np.ndarray):
                clean = np.array(clean, dtype="float64")
        clean = _restore_alpha(clean, data)
        if self.strength == 1.0:
            return clean
        if np is not None and isinstance(data, np.ndarray):
            return data * (1.0 - self.strength) + clean * self.strength
        return [[[px[i] * (1.0 - self.strength)
                  + clean[y][x][i] * self.strength for i in range(c)]
                 for x, px in enumerate(row)] for y, row in enumerate(data)]

    def to_dict(self) -> dict[str, Any]:
        return {"type": "denoise", "quality": self.quality,
                "strength": self.strength,
                "has_albedo": self.albedo is not None,
                "has_normal": self.normal is not None,
                "has_depth": self.depth is not None, "clamp": self.clamp,
                "prefilter": self.prefilter, "hdr": self.hdr,
                "use_albedo": self.use_albedo,
                "use_normal": self.use_normal}


@dataclass
class TemporalDenoise(Node):
    """Temporal denoise node: TAA accumulation of ``history`` (previous
    denoised frame) into the current frame, reprojected by ``motion``
    (HxWx2 pixel offsets, optional) and clamped to the current local
    colour box (anti-ghosting) via denoiser.temporal_denoise.
    ``alpha`` = current-frame weight (0..1]; history=None = identity
    (first frame). Alpha channel passes through untouched."""

    history: Any = field(default=None, repr=False)
    motion: Any = field(default=None, repr=False)
    alpha: float = 0.25
    clamp_k: float = 2.0
    clamp: bool = False
    type_name = "temporal_denoise"

    def __post_init__(self) -> None:
        self.alpha = _check_range("temporal alpha", self.alpha, 0.001, 1)
        self.clamp_k = _check_range("temporal clamp_k", self.clamp_k,
                                    0, 16)
        if self.history is not None:
            _to_internal(self.history)  # validate now

    def _apply(self, data: Any) -> Any:
        if self.history is None or self.alpha >= 1.0:
            return data
        if np is None:
            raise RuntimeError("temporal_denoise node needs numpy")
        try:
            from . import denoiser as _dn
        except Exception:
            import denoiser as _dn  # type: ignore[no-redef]
        arr = data if isinstance(data, np.ndarray) else np.array(
            data, dtype="float64")
        hist, _ = _to_internal(self.history)
        hist = hist if isinstance(hist, np.ndarray) else np.array(
            hist, dtype="float64")
        motion = None
        if self.motion is not None:
            motion = np.asarray(self.motion, dtype="float64")
        out = arr.copy()
        out[..., :3] = _dn.temporal_denoise(
            arr[..., :3], hist[..., :3], motion, alpha=self.alpha,
            clamp_k=self.clamp_k)
        return _restore_alpha(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "temporal_denoise", "alpha": self.alpha,
                "clamp_k": self.clamp_k,
                "has_history": self.history is not None,
                "has_motion": self.motion is not None,
                "clamp": self.clamp}


@dataclass
class OidnExternal(Node):
    """External Intel OIDN node: runs the real oidnDenoise binary via
    denoiser.oidn_external (PFM IO, optional albedo/normal guides).
    ``binary=None`` searches $OIDN_DENOISE_BIN, PATH, $OIDN_HOME and
    ~/workspace/tools/oidn-*/bin (denoiser.find_oidn_binary); missing
    binary raises unless ``fallback=True`` (then the internal Denoise
    node runs and ``last_backend`` records 'internal-fallback' --
    never silently claimed as OIDN)."""

    albedo: Any = field(default=None, repr=False)
    normal: Any = field(default=None, repr=False)
    binary: Any = None
    hdr: bool = True
    device: str = "cpu"
    fallback: bool = False
    clamp: bool = False
    quality: Any = None        # None|default|high|balanced|fast
    clean_aux: bool = False    # guides already clean (Blender/OIDN)
    type_name = "oidn_external"
    last_backend: str = field(default="", repr=False)

    def _apply(self, data: Any) -> Any:
        if np is None:
            raise RuntimeError("oidn_external node needs numpy")
        try:
            from . import denoiser as _dn
        except Exception:
            import denoiser as _dn  # type: ignore[no-redef]
        arr = data if isinstance(data, np.ndarray) else np.array(
            data, dtype="float64")
        h, w, _c = _shape(data)
        kw: dict[str, Any] = {}
        if self.albedo is not None:
            kw["albedo"] = _guide_image(self.albedo, h, w, "albedo")
        if self.normal is not None:
            kw["normal"] = _guide_image(self.normal, h, w, "normal")
        try:
            clean_rgb = _dn.oidn_external(
                arr[..., :3], binary=self.binary, hdr=self.hdr,
                device=self.device, quality=self.quality,
                clean_aux=self.clean_aux, **kw)
            self.last_backend = "oidn-external"
        except RuntimeError:
            if not self.fallback:
                raise
            clean_rgb = _dn.denoise(arr[..., :3], **kw)
            self.last_backend = "internal-fallback"
        out = arr.copy()
        out[..., :3] = clean_rgb
        return _restore_alpha(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "oidn_external", "hdr": self.hdr,
                "device": self.device, "fallback": self.fallback,
                "has_albedo": self.albedo is not None,
                "has_normal": self.normal is not None,
                "clamp": self.clamp, "quality": self.quality,
                "clean_aux": self.clean_aux}


@dataclass
class Transform(Node):
    """Blender Transform node: translate / scale / rotate in one node.

    ``translate`` is (x, y) pixels, ``scale`` a number or (sx, sy),
    ``rotate`` degrees (positive = clockwise on screen, y-down),
    ``center`` the pivot pixel (default frame centre). Sampling is
    inverse-mapped ``bilinear`` (or ``nearest``); outside the source,
    ``wrap='transparent'`` (black / alpha 0), ``'clamp'`` (edge) or
    ``'repeat'`` (tile). Frame size never changes, as in Blender.
    """

    translate: tuple = (0.0, 0.0)
    scale: Any = 1.0
    rotate: float = 0.0
    center: Any = None
    interpolation: str = "bilinear"
    wrap: str = "transparent"
    clamp: bool = False
    type_name = "transform"

    def __post_init__(self) -> None:
        if not isinstance(self.translate, (list, tuple)) \
                or len(self.translate) != 2 \
                or not all(_is_number(v) for v in self.translate):
            raise ValueError(f"transform translate must be (x, y) numbers, "
                             f"got {self.translate!r}")
        self.translate = (float(self.translate[0]), float(self.translate[1]))
        sc = (self.scale, self.scale) if _is_number(self.scale) else self.scale
        if not isinstance(sc, (list, tuple)) or len(sc) != 2:
            raise ValueError(f"transform scale must be a number or (sx, sy), "
                             f"got {self.scale!r}")
        self.scale = tuple(_check_range("transform scale", v, 0.01, 100)
                           for v in sc)
        self.rotate = _check_range("transform rotate", self.rotate, -3600, 3600)
        if self.center is not None:
            if not isinstance(self.center, (list, tuple)) \
                    or len(self.center) != 2 \
                    or not all(_is_number(v) for v in self.center):
                raise ValueError(f"transform center must be (x, y) or None, "
                                 f"got {self.center!r}")
            self.center = (float(self.center[0]), float(self.center[1]))
        if self.interpolation not in ("bilinear", "nearest"):
            raise ValueError("transform interpolation must be "
                             "bilinear/nearest")
        if self.wrap not in ("transparent", "clamp", "repeat"):
            raise ValueError("transform wrap must be transparent/clamp/repeat")

    def _source_xy(self, h: int, w: int):
        """Inverse map: source (sx, sy) for every output pixel."""
        cx, cy = self.center if self.center is not None \
            else ((w - 1) / 2.0, (h - 1) / 2.0)
        theta = math.radians(self.rotate)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        pts = []
        for y in range(h):
            row = []
            for x in range(w):
                dx = x - cx - self.translate[0]
                dy = y - cy - self.translate[1]
                # inverse rotation (forward is clockwise in y-down space)
                rx = dx * cos_t + dy * sin_t
                ry = -dx * sin_t + dy * cos_t
                row.append((cx + rx / self.scale[0],
                            cy + ry / self.scale[1]))
            pts.append(row)
        return pts

    def _apply(self, data: Any) -> Any:
        if self.translate == (0.0, 0.0) and self.scale == (1.0, 1.0) \
                and self.rotate % 360 == 0:
            return data.copy() if np is not None \
                and isinstance(data, np.ndarray) \
                else [[list(px) for px in row] for row in data]
        h, w, c = _shape(data)
        pts = self._source_xy(h, w)
        rows = data.tolist() if np is not None \
            and isinstance(data, np.ndarray) else data

        def sample(sx: float, sy: float):
            if self.interpolation == "nearest":
                ix, iy = int(math.floor(sx + 0.5)), int(math.floor(sy + 0.5))
                coords = [(ix, iy, 1.0)]
            else:
                x0, y0 = math.floor(sx), math.floor(sy)
                fx, fy = sx - x0, sy - y0
                coords = [(x0, y0, (1 - fx) * (1 - fy)),
                          (x0 + 1, y0, fx * (1 - fy)),
                          (x0, y0 + 1, (1 - fx) * fy),
                          (x0 + 1, y0 + 1, fx * fy)]
            acc = [0.0] * c
            for ix, iy, weight in coords:
                if weight == 0:
                    continue
                if self.wrap == "clamp":
                    ix, iy = min(w - 1, max(0, ix)), min(h - 1, max(0, iy))
                elif self.wrap == "repeat":
                    ix, iy = ix % w, iy % h
                elif not (0 <= ix < w and 0 <= iy < h):
                    continue  # transparent: contributes 0
                px = rows[iy][ix]
                for i in range(c):
                    acc[i] += weight * px[i]
            return acc

        out = [[sample(sx, sy) for sx, sy in row] for row in pts]
        return np.array(out, dtype="float64") if np is not None \
            and isinstance(data, np.ndarray) else out

    def to_dict(self) -> dict[str, Any]:
        return {"type": "transform", "translate": list(self.translate),
                "scale": list(self.scale), "rotate": self.rotate,
                "center": list(self.center) if self.center else None,
                "interpolation": self.interpolation, "wrap": self.wrap,
                "clamp": self.clamp}


_BLEND_MODES = ("mix", "add", "subtract", "multiply", "screen", "overlay",
                "soft_light", "difference", "darken", "lighten", "divide")


def _blend_px(mode: str, a: float, b: float) -> float:
    if mode == "mix":
        return b
    if mode == "add":
        return a + b
    if mode == "subtract":
        return a - b
    if mode == "multiply":
        return a * b
    if mode == "screen":
        return 1.0 - (1.0 - a) * (1.0 - b)
    if mode == "overlay":
        return 2 * a * b if a < 0.5 else 1.0 - 2 * (1 - a) * (1 - b)
    if mode == "soft_light":
        return (1 - 2 * b) * a * a + 2 * b * a
    if mode == "difference":
        return abs(a - b)
    if mode == "darken":
        return min(a, b)
    if mode == "lighten":
        return max(a, b)
    return a / b if b != 0 else 0.0  # divide


@dataclass
class Blend(Node):
    """Blender Mix node: blend ``other`` (same size) over the input.

    ``mode`` is mix/add/subtract/multiply/screen/overlay/soft_light/
    difference/darken/lighten/divide; ``factor`` 0..1 mixes the blended
    result back toward the base, and an optional ``mask`` (scalar/HxW/
    image, as in branch) scales the factor per pixel. Alpha comes from
    the base image. ``blend(top, base)`` composites immediately;
    ``blend(top)`` is a chain node (incoming image = base).
    """

    other: Any = field(repr=False)
    mode: str = "mix"
    factor: float = 0.5
    mask: Any = field(default=None, repr=False)
    clamp: bool = False
    type_name = "blend"

    def __post_init__(self) -> None:
        if self.mode not in _BLEND_MODES:
            raise ValueError(f"blend mode must be {'/'.join(_BLEND_MODES)}, "
                             f"got {self.mode!r}")
        self.factor = _check_range("blend factor", self.factor, 0, 1)
        _to_internal(self.other)  # validate now

    def _apply(self, data: Any) -> Any:
        h, w, _ = _shape(data)
        top, _ = _to_internal(self.other)
        if _shape(top)[:2] != (h, w):
            raise ValueError(f"blend other must be {h}x{w} (same as base), "
                             f"got {_shape(top)[:2]}; transform it first")
        channels = max(_shape(data)[2], _shape(top)[2])
        base, top = _promote(data, channels), _promote(top, channels)
        mask = None if self.mask is None else _mask_values(self.mask, h, w)
        if np is not None and isinstance(base, np.ndarray):
            top_arr = top if isinstance(top, np.ndarray) \
                else np.array(top, dtype="float64")
            a, b = base[..., :3], top_arr[..., :3]
            if self.mode == "mix":
                blended = b
            elif self.mode == "add":
                blended = a + b
            elif self.mode == "subtract":
                blended = a - b
            elif self.mode == "multiply":
                blended = a * b
            elif self.mode == "screen":
                blended = 1.0 - (1.0 - a) * (1.0 - b)
            elif self.mode == "overlay":
                blended = np.where(a < 0.5, 2 * a * b,
                                   1.0 - 2 * (1 - a) * (1 - b))
            elif self.mode == "soft_light":
                blended = (1 - 2 * b) * a * a + 2 * b * a
            elif self.mode == "difference":
                blended = np.abs(a - b)
            elif self.mode == "darken":
                blended = np.minimum(a, b)
            elif self.mode == "lighten":
                blended = np.maximum(a, b)
            else:
                blended = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
            f = self.factor if mask is None else \
                self.factor * np.asarray(mask, dtype="float64")[..., None]
            out = base.copy()
            out[..., :3] = a * (1.0 - f) + blended * f
            return out
        top_rows = top.tolist() if np is not None \
            and isinstance(top, np.ndarray) else top
        mask_rows = mask.tolist() if np is not None \
            and isinstance(mask, np.ndarray) else mask
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                f = self.factor * (1.0 if mask_rows is None
                                   else mask_rows[y][x])
                px = [base[y][x][i] * (1.0 - f)
                      + _blend_px(self.mode, base[y][x][i],
                                  top_rows[y][x][i]) * f for i in range(3)]
                if channels == 4:
                    px.append(base[y][x][3])
                row.append(px)
            out.append(row)
        return out

    def to_dict(self) -> dict[str, Any]:
        _, meta = _to_internal(self.other)
        return {"type": "blend", "other_shape": list(meta["shape"]),
                "mode": self.mode, "factor": self.factor,
                "has_mask": self.mask is not None, "clamp": self.clamp}


Mix = Blend  # Blender's current name for the same node


def _write_png(path: str, rows: list, channels: int) -> None:
    """Stdlib 8-bit PNG (RGB/RGBA) -- no PIL dependency for file output."""
    h, w = len(rows), len(rows[0])
    raw = b"".join(b"\x00" + bytes(
        int(round(min(1.0, max(0.0, v)) * 255)) for px in row for v in px)
        for row in rows)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + \
            struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6 if channels == 4 else 2,
                       0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                 + chunk(b"IDAT", zlib.compress(raw, 6))
                 + chunk(b"IEND", b""))


@dataclass
class FileOutput(Node):
    """Blender File Output node: write the frame, pass it through unchanged.

    ``path`` may contain ``{frame}`` or a run of ``#`` (Blender style,
    zero-padded to the run length) filled from ``frame``. Format from the
    extension or ``format=``: png (stdlib encoder, RGB/RGBA), ppm (P6),
    jpg/jpeg (needs PIL). Values are clamped to 0..1 for the 8-bit file;
    the image flowing onward is NOT clamped. Parent folders are created.
    ``enabled=False`` mutes the node. ``last_written`` records the path
    actually written (None until first run / when muted).
    """

    path: str = "output.png"
    format: Any = None
    quality: int = 90
    frame: int = 1
    enabled: bool = True
    clamp: bool = False
    last_written: Any = field(default=None, repr=False)
    type_name = "file_output"

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("file_output path must be a non-empty string")
        fmt = self.format
        if fmt is None:
            ext = os.path.splitext(self.path.replace("{frame}", "0")
                                    .replace("#", "0"))[1].lower().lstrip(".")
            fmt = ext or "png"
        fmt = str(fmt).lower().lstrip(".")
        if fmt not in ("png", "ppm", "jpg", "jpeg"):
            raise ValueError(f"file_output format must be png/ppm/jpg, "
                             f"got {fmt!r} (from path {self.path!r})")
        self.format = "jpg" if fmt == "jpeg" else fmt
        if not isinstance(self.quality, int) or isinstance(self.quality, bool) \
                or not 1 <= self.quality <= 100:
            raise ValueError(f"file_output quality must be 1..100, "
                             f"got {self.quality!r}")
        if not isinstance(self.frame, int) or isinstance(self.frame, bool) \
                or self.frame < 0:
            raise ValueError(f"file_output frame must be an int >= 0, "
                             f"got {self.frame!r}")

    def resolved_path(self) -> str:
        path = self.path.replace("{frame}", str(self.frame))
        while "#" in path:  # Blender #### -> zero-padded frame
            start = path.index("#")
            end = start
            while end < len(path) and path[end] == "#":
                end += 1
            path = path[:start] + str(self.frame).zfill(end - start) \
                + path[end:]
        return path

    def _apply(self, data: Any) -> Any:
        if not self.enabled:
            return data
        h, w, c = _shape(data)
        rows = data.tolist() if np is not None \
            and isinstance(data, np.ndarray) else data
        path = self.resolved_path()
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        if self.format == "png":
            _write_png(path, rows, c)
        elif self.format == "ppm":
            body = bytes(int(round(min(1.0, max(0.0, v)) * 255))
                         for row in rows for px in row for v in px[:3])
            with open(path, "wb") as fh:
                fh.write(f"P6\n{w} {h}\n255\n".encode() + body)
        else:  # jpg via PIL
            try:
                from PIL import Image
            except Exception as exc:
                raise ValueError("file_output jpg needs PIL installed; "
                                 "use png/ppm instead") from exc
            arr = [[[min(1.0, max(0.0, v)) for v in px[:3]]
                    for px in row] for row in rows]
            if np is not None:
                img = Image.fromarray(
                    (np.array(arr) * 255).round().astype("uint8"))
            else:
                img = Image.new("RGB", (w, h))
                img.putdata([tuple(int(round(v * 255)) for v in px)
                             for row in arr for px in row])
            img.save(path, quality=self.quality)
        self.last_written = path
        return data

    def to_dict(self) -> dict[str, Any]:
        return {"type": "file_output", "path": self.path,
                "format": self.format, "quality": self.quality,
                "frame": self.frame, "enabled": self.enabled,
                "clamp": self.clamp}


# --------------------------------------------------------------------------
# Depth wave: keying suite (Blender Keying / Color Spill / Dilate-Erode /
# matte keys) and colour suite (HSV / Bright-Contrast / Gamma / Invert /
# Color Correction / Tone Map / Normalize / Map Value / Posterize /
# channel separate-combine / colour-space convert)
# --------------------------------------------------------------------------

def _despill_rows(rows: list, dom: int, factor: float,
                  balance: float = 0.5) -> list:
    """Pull dominant channel toward the others (spill removal).

    ``balance`` 0 limits against the *average* of the other channels,
    1 against their *maximum* (Blender Despill Balance)."""
    out = []
    for row in rows:
        out_row = []
        for px in row:
            rgb = list(px[:3])
            others = [rgb[i] for i in range(3) if i != dom]
            limit = (1 - balance) * (sum(others) / 2) \
                + balance * max(others)
            if rgb[dom] > limit:
                rgb[dom] -= factor * (rgb[dom] - limit)
            out_row.append(rgb + list(px[3:]))
        out.append(out_row)
    return out


def _chroma_matte(rows: list, key: tuple, tolerance: float,
                  softness: float) -> list:
    key_chroma = tuple(v / sum(key) for v in key)
    matte = []
    for row in rows:
        mrow = []
        for px in row:
            rgb = [max(px[i], 0.0) for i in range(3)]
            total = sum(rgb)
            chroma = [v / total for v in rgb] if total > 0 else [1 / 3] * 3
            dist = math.sqrt(sum((chroma[i] - key_chroma[i]) ** 2
                                 for i in range(3)))
            mrow.append(_smoothstep(tolerance, tolerance + softness, dist))
        matte.append(mrow)
    return matte


@dataclass
class Keying(Node):
    """Blender Keying node: full green/blue-screen key in one node.

    Order (as Blender): ``preblur`` the plate for matte extraction ->
    chroma-distance matte from ``screen`` colour -> ``clip_black``/
    ``clip_white`` matte levels -> ``dilate_erode`` matte distance ->
    ``blur``/``feather`` matte softening -> despill (``despill_factor``
    / ``despill_balance``) -> edge-kernel cleanup (extra despill in a
    band of ``edge_kernel_radius`` px around the matte edge, for
    ``edge_kernel_tolerance``-partial pixels). Output RGBA; existing
    alpha multiplies the key matte. ``tolerance``/``softness`` shape
    the chroma matte ramp.
    """

    screen: Any = "green"
    tolerance: float = 0.25
    softness: float = 0.35
    preblur: float = 0.0
    blur: float = 0.0
    feather: float = 0.0
    despill_factor: float = 1.0
    despill_balance: float = 0.5
    edge_kernel_radius: int = 0
    edge_kernel_tolerance: float = 0.1
    clip_black: float = 0.0
    clip_white: float = 1.0
    dilate_erode: int = 0
    clamp: bool = False
    type_name = "keying"

    def __post_init__(self) -> None:
        self.screen = _key_color(self.screen, "screen")
        if sum(self.screen) <= 0:
            raise ValueError("keying screen colour must not be black")
        self.tolerance = _check_range("keying tolerance", self.tolerance, 0, 2)
        self.softness = _check_range("keying softness", self.softness, 0.001, 2)
        self.preblur = _check_range("keying preblur", self.preblur, 0, 64)
        self.blur = _check_range("keying blur", self.blur, 0, 64)
        self.feather = _check_range("keying feather", self.feather, 0, 64)
        self.despill_factor = _check_range(
            "despill_factor", self.despill_factor, 0, 1)
        self.despill_balance = _check_range(
            "despill_balance", self.despill_balance, 0, 1)
        if not isinstance(self.edge_kernel_radius, int) \
                or isinstance(self.edge_kernel_radius, bool) \
                or not 0 <= self.edge_kernel_radius <= 32:
            raise ValueError("edge_kernel_radius must be an int 0..32, "
                             f"got {self.edge_kernel_radius!r}")
        self.edge_kernel_tolerance = _check_range(
            "edge_kernel_tolerance", self.edge_kernel_tolerance, 0, 1)
        self.clip_black = _check_range("clip_black", self.clip_black, 0, 1)
        self.clip_white = _check_range("clip_white", self.clip_white, 0, 1)
        if self.clip_white <= self.clip_black:
            raise ValueError("clip_white must exceed clip_black")
        if not isinstance(self.dilate_erode, int) \
                or isinstance(self.dilate_erode, bool) \
                or not -64 <= self.dilate_erode <= 64:
            raise ValueError(f"dilate_erode must be an int -64..64, "
                             f"got {self.dilate_erode!r}")

    def _apply(self, data: Any) -> Any:
        rows = _rows(data)
        source = _rows(_blur(data, self.preblur)) if self.preblur else rows
        matte = _chroma_matte(source, self.screen, self.tolerance,
                              self.softness)
        matte = _clip_matte(matte, self.clip_black, self.clip_white)
        matte = _morph_matte(matte, self.dilate_erode)
        matte = _blur_matte(matte, self.blur + self.feather)
        dom = max(range(3), key=lambda i: self.screen[i])
        out = _despill_rows(rows, dom, self.despill_factor,
                            self.despill_balance)
        if self.edge_kernel_radius:
            binary = [[1.0 if v > self.edge_kernel_tolerance else 0.0
                       for v in row] for row in matte]
            band_hi = _morph_matte(binary, self.edge_kernel_radius)
            band_lo = _morph_matte(binary, -self.edge_kernel_radius)
            cleaned = _despill_rows(out, dom, 1.0, 0.0)
            for y, row in enumerate(out):
                for x, px in enumerate(row):
                    if band_hi[y][x] > band_lo[y][x] \
                            and matte[y][x] < 1.0:
                        out[y][x] = cleaned[y][x]
        if _shape(rows)[2] == 4:
            matte = [[matte[y][x] * rows[y][x][3]
                      for x in range(len(rows[0]))]
                     for y in range(len(rows))]
        return _with_alpha(data, matte, out)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "keying", "screen": list(self.screen),
                "tolerance": self.tolerance, "softness": self.softness,
                "preblur": self.preblur, "blur": self.blur,
                "feather": self.feather,
                "despill_factor": self.despill_factor,
                "despill_balance": self.despill_balance,
                "edge_kernel_radius": self.edge_kernel_radius,
                "edge_kernel_tolerance": self.edge_kernel_tolerance,
                "clip_black": self.clip_black,
                "clip_white": self.clip_white,
                "dilate_erode": self.dilate_erode, "clamp": self.clamp}


@dataclass
class ColorSpill(Node):
    """Blender Color Spill node: limit one channel's spill.

    ``channel`` r/g/b (or 0/1/2); ``limit_method`` ``"simple"`` limits
    against the max of the other channels, ``"average"`` against their
    mean; ``ratio`` is how much of the excess is removed; ``unspill``
    colour is added back proportional to the removed excess (Blender's
    Unspill, e.g. a skin tone). Alpha untouched.
    """

    channel: Any = "g"
    limit_method: str = "simple"
    ratio: float = 1.0
    unspill: tuple = (0.0, 0.0, 0.0)
    clamp: bool = False
    type_name = "color_spill"

    def __post_init__(self) -> None:
        ch = {"r": 0, "red": 0, "g": 1, "green": 1, "b": 2, "blue": 2}.get(
            str(self.channel).strip().lower()) \
            if isinstance(self.channel, str) else self.channel
        if ch not in (0, 1, 2):
            raise ValueError(f"color_spill channel must be r/g/b or 0/1/2, "
                             f"got {self.channel!r}")
        self.channel = int(ch)
        if self.limit_method not in ("simple", "average"):
            raise ValueError("limit_method must be 'simple' or 'average', "
                             f"got {self.limit_method!r}")
        self.ratio = _check_range("color_spill ratio", self.ratio, 0, 1)
        self.unspill = _triple("unspill", self.unspill, -1, 4)

    def _apply(self, data: Any) -> Any:
        dom, balance = self.channel, \
            1.0 if self.limit_method == "simple" else 0.0
        rows = _rows(data)
        out = []
        for row in rows:
            out_row = []
            for px in row:
                rgb = list(px[:3])
                others = [rgb[i] for i in range(3) if i != dom]
                limit = max(others) if balance else sum(others) / 2
                excess = max(rgb[dom] - limit, 0.0)
                removed = self.ratio * excess
                rgb[dom] -= removed
                for i in range(3):
                    rgb[i] += removed * self.unspill[i]
                out_row.append(rgb + list(px[3:]))
            out.append(out_row)
        return _unrows(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "color_spill", "channel": self.channel,
                "limit_method": self.limit_method, "ratio": self.ratio,
                "unspill": list(self.unspill), "clamp": self.clamp}


@dataclass
class DilateErode(Node):
    """Blender Dilate/Erode node on the alpha matte.

    ``distance`` > 0 dilates (grows) the matte, < 0 erodes (shrinks)
    it, by that many pixels (square kernel); ``feather`` blurs the
    result, ``invert`` flips it. RGB untouched; an RGB input's luma
    becomes the matte and the output is RGBA (mask-node behaviour).
    """

    distance: int = 1
    feather: float = 0.0
    invert: bool = False
    clamp: bool = False
    type_name = "dilate_erode"

    def __post_init__(self) -> None:
        if not isinstance(self.distance, int) \
                or isinstance(self.distance, bool) \
                or not -64 <= self.distance <= 64:
            raise ValueError(f"dilate_erode distance must be an int "
                             f"-64..64, got {self.distance!r}")
        self.feather = _check_range("dilate_erode feather", self.feather, 0, 64)

    def _apply(self, data: Any) -> Any:
        matte = _morph_matte(_matte_rows(data), self.distance)
        matte = _blur_matte(matte, self.feather)
        if self.invert:
            matte = [[1.0 - v for v in row] for row in matte]
        return _with_alpha(data, matte)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "dilate_erode", "distance": self.distance,
                "feather": self.feather, "invert": self.invert,
                "clamp": self.clamp}


def _matte_result(data: Any, matte: list) -> Any:
    rows = _rows(data)
    if _shape(rows)[2] == 4:
        matte = [[matte[y][x] * rows[y][x][3] for x in range(len(rows[0]))]
                 for y in range(len(rows))]
    return _with_alpha(data, matte)


@dataclass
class LuminanceKey(Node):
    """Blender Luminance Key: alpha ramps 0->1 as luma goes low->high
    (``invert`` for keying dark subjects out of bright plates)."""

    low: float = 0.2
    high: float = 0.8
    invert: bool = False
    clamp: bool = False
    type_name = "luminance_key"

    def __post_init__(self) -> None:
        self.low = _check_range("luminance_key low", self.low, -1, 4)
        self.high = _check_range("luminance_key high", self.high, -1, 4)
        if self.high <= self.low:
            raise ValueError("luminance_key high must exceed low")

    def _apply(self, data: Any) -> Any:
        matte = [[_smoothstep(self.low, self.high,
                              sum(_LUMA[i] * px[i] for i in range(3)))
                  for px in row] for row in _rows(data)]
        if self.invert:
            matte = [[1.0 - v for v in row] for row in matte]
        return _matte_result(data, matte)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "luminance_key", "low": self.low, "high": self.high,
                "invert": self.invert, "clamp": self.clamp}


@dataclass
class ChannelKey(Node):
    """Blender Channel Key: alpha ramps on one channel's low->high."""

    channel: Any = "g"
    low: float = 0.2
    high: float = 0.8
    invert: bool = False
    clamp: bool = False
    type_name = "channel_key"

    def __post_init__(self) -> None:
        ch = {"r": 0, "red": 0, "g": 1, "green": 1, "b": 2, "blue": 2,
              "a": 3, "alpha": 3}.get(str(self.channel).strip().lower()) \
            if isinstance(self.channel, str) else self.channel
        if ch not in (0, 1, 2, 3):
            raise ValueError(f"channel_key channel must be r/g/b/a or 0..3, "
                             f"got {self.channel!r}")
        self.channel = int(ch)
        self.low = _check_range("channel_key low", self.low, -1, 4)
        self.high = _check_range("channel_key high", self.high, -1, 4)
        if self.high <= self.low:
            raise ValueError("channel_key high must exceed low")

    def _apply(self, data: Any) -> Any:
        matte = [[_smoothstep(self.low, self.high,
                              px[self.channel] if len(px) > self.channel
                              else 1.0)
                  for px in row] for row in _rows(data)]
        if self.invert:
            matte = [[1.0 - v for v in row] for row in matte]
        return _matte_result(data, matte)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "channel_key", "channel": self.channel,
                "low": self.low, "high": self.high, "invert": self.invert,
                "clamp": self.clamp}


@dataclass
class DistanceKey(Node):
    """Blender Distance Key: pixels within ``tolerance`` (RGB euclidean
    distance) of ``key`` colour go transparent, ``falloff`` feathers."""

    key: Any = "green"
    tolerance: float = 0.3
    falloff: float = 0.3
    clamp: bool = False
    type_name = "distance_key"

    def __post_init__(self) -> None:
        self.key = _key_color(self.key)
        self.tolerance = _check_range("distance_key tolerance",
                                      self.tolerance, 0, 4)
        self.falloff = _check_range("distance_key falloff", self.falloff,
                                    0.001, 4)

    def _apply(self, data: Any) -> Any:
        matte = [[_smoothstep(
            self.tolerance, self.tolerance + self.falloff,
            math.sqrt(sum((px[i] - self.key[i]) ** 2 for i in range(3))))
            for px in row] for row in _rows(data)]
        return _matte_result(data, matte)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "distance_key", "key": list(self.key),
                "tolerance": self.tolerance, "falloff": self.falloff,
                "clamp": self.clamp}


@dataclass
class ColorMatte(Node):
    """Blender Color Matte: key by HSV distance from ``color`` with
    per-component tolerances (hue tolerance wraps the hue circle)."""

    color: Any = "green"
    tolerance_hue: float = 0.1
    tolerance_saturation: float = 0.3
    tolerance_value: float = 0.5
    softness: float = 0.2
    clamp: bool = False
    type_name = "color_matte"

    def __post_init__(self) -> None:
        self.color = _key_color(self.color, "color_matte color")
        self.tolerance_hue = _check_range("tolerance_hue",
                                          self.tolerance_hue, 0, 1)
        self.tolerance_saturation = _check_range(
            "tolerance_saturation", self.tolerance_saturation, 0, 1)
        self.tolerance_value = _check_range("tolerance_value",
                                            self.tolerance_value, 0, 4)
        self.softness = _check_range("color_matte softness",
                                     self.softness, 0.001, 2)

    def _apply(self, data: Any) -> Any:
        import colorsys
        kh, ks, kv = colorsys.rgb_to_hsv(*[min(1.0, max(0.0, v))
                                           for v in self.color])
        matte = []
        for row in _rows(data):
            mrow = []
            for px in row:
                h, s, v = colorsys.rgb_to_hsv(
                    *[min(1.0, max(0.0, px[i])) for i in range(3)])
                dh = min(abs(h - kh), 1.0 - abs(h - kh))
                dist = max(dh / max(self.tolerance_hue, 1e-9),
                           abs(s - ks) / max(self.tolerance_saturation, 1e-9),
                           abs(v - kv) / max(self.tolerance_value, 1e-9))
                mrow.append(_smoothstep(1.0, 1.0 + self.softness * 4, dist))
            matte.append(mrow)
        return _matte_result(data, matte)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "color_matte", "color": list(self.color),
                "tolerance_hue": self.tolerance_hue,
                "tolerance_saturation": self.tolerance_saturation,
                "tolerance_value": self.tolerance_value,
                "softness": self.softness, "clamp": self.clamp}


@dataclass
class DifferenceKey(Node):
    """Blender Difference Key: pixels matching the ``reference`` plate
    (clean background) go transparent; what changed stays opaque."""

    reference: Any = field(repr=False)
    tolerance: float = 0.1
    softness: float = 0.2
    clamp: bool = False
    type_name = "difference_key"

    def __post_init__(self) -> None:
        _to_internal(self.reference)  # validate now
        self.tolerance = _check_range("difference_key tolerance",
                                      self.tolerance, 0, 4)
        self.softness = _check_range("difference_key softness",
                                     self.softness, 0.001, 4)

    def _apply(self, data: Any) -> Any:
        rows = _rows(data)
        ref, _ = _to_internal(self.reference)
        if _shape(ref)[:2] != _shape(rows)[:2]:
            raise ValueError(f"difference_key reference must be "
                             f"{_shape(rows)[:2]}, got {_shape(ref)[:2]}")
        ref_rows = _rows(ref)
        matte = [[_smoothstep(
            self.tolerance, self.tolerance + self.softness,
            math.sqrt(sum((px[i] - ref_rows[y][x][i]) ** 2
                          for i in range(3))))
            for x, px in enumerate(row)] for y, row in enumerate(rows)]
        return _matte_result(data, matte)

    def to_dict(self) -> dict[str, Any]:
        _, meta = _to_internal(self.reference)
        return {"type": "difference_key",
                "reference_shape": list(meta["shape"]),
                "tolerance": self.tolerance, "softness": self.softness,
                "clamp": self.clamp}


@dataclass
class SetAlpha(Node):
    """Blender Set Alpha: replace (or multiply) alpha with a scalar,
    HxW mask, or image (alpha/luma) -- e.g. a key matte onto a plate."""

    alpha: Any = 1.0
    mode: str = "replace"          # replace | multiply
    clamp: bool = False
    type_name = "set_alpha"

    def __post_init__(self) -> None:
        if self.mode not in ("replace", "multiply"):
            raise ValueError(f"set_alpha mode must be replace/multiply, "
                             f"got {self.mode!r}")

    def _apply(self, data: Any) -> Any:
        h, w, _ = _shape(data)
        mask = _mask_values(self.alpha, h, w)
        matte = mask.tolist() if np is not None \
            and isinstance(mask, np.ndarray) else mask
        if self.mode == "multiply":
            base = _matte_rows(data)
            matte = [[matte[y][x] * base[y][x] for x in range(w)]
                     for y in range(h)]
        return _with_alpha(data, matte)

    def to_dict(self) -> dict[str, Any]:
        alpha = self.alpha if _is_number(self.alpha) else "mask/image"
        return {"type": "set_alpha", "alpha": alpha, "mode": self.mode,
                "clamp": self.clamp}


@dataclass
class Premultiply(Node):
    """Blender Premultiply / Unpremultiply (Convert Premul) node.

    ``mode="premultiply"``: RGB *= alpha. ``"unpremultiply"``: RGB /=
    alpha (alpha 0 -> RGB 0). RGB input gains alpha 1 first."""

    mode: str = "premultiply"
    clamp: bool = False
    type_name = "premultiply"

    def __post_init__(self) -> None:
        if self.mode not in ("premultiply", "unpremultiply"):
            raise ValueError(f"premultiply mode must be premultiply/"
                             f"unpremultiply, got {self.mode!r}")

    def _apply(self, data: Any) -> Any:
        out = []
        for row in _rows(data):
            out_row = []
            for px in row:
                a = px[3] if len(px) == 4 else 1.0
                if self.mode == "premultiply":
                    rgb = [px[i] * a for i in range(3)]
                else:
                    rgb = [px[i] / a if a > 0 else 0.0 for i in range(3)]
                out_row.append(rgb + [a])
            out.append(out_row)
        return _unrows(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "premultiply", "mode": self.mode,
                "clamp": self.clamp}


@dataclass
class HueSaturationValue(Node):
    """Blender Hue Saturation Value node. ``hue`` 0.5 = neutral (shift
    is hue-0.5 turns), ``saturation``/``value`` multipliers, ``factor``
    mixes the result with the input. Grey pixels keep their value."""

    hue: float = 0.5
    saturation: float = 1.0
    value: float = 1.0
    factor: float = 1.0
    clamp: bool = False
    type_name = "hue_saturation_value"

    def __post_init__(self) -> None:
        self.hue = _check_range("hsv hue", self.hue, 0, 1)
        self.saturation = _check_range("hsv saturation", self.saturation, 0, 4)
        self.value = _check_range("hsv value", self.value, 0, 4)
        self.factor = _check_range("hsv factor", self.factor, 0, 1)

    def _apply(self, data: Any) -> Any:
        import colorsys
        shift, f = self.hue - 0.5, self.factor

        def grade(r, g, b, a):
            h, s, v = colorsys.rgb_to_hsv(max(r, 0.0), max(g, 0.0),
                                          max(b, 0.0))
            rgb = colorsys.hsv_to_rgb((h + shift) % 1.0,
                                      min(1.0, s * self.saturation),
                                      v * self.value)
            rgb = tuple((r, g, b)[i] * (1 - f) + rgb[i] * f
                        for i in range(3))
            return rgb + ((a,) if a is not None else ())

        return _unrows(_pixel_map(_rows(data), grade), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "hue_saturation_value", "hue": self.hue,
                "saturation": self.saturation, "value": self.value,
                "factor": self.factor, "clamp": self.clamp}


@dataclass
class BrightContrast(Node):
    """Blender Bright/Contrast node, Blender units -100..100 each.

    ``out = ((in - 0.5) * (1 + contrast/100) + 0.5) + bright/100``
    per channel (contrast -100 flattens to mid grey + bright)."""

    bright: float = 0.0
    contrast: float = 0.0
    clamp: bool = False
    type_name = "bright_contrast"

    def __post_init__(self) -> None:
        self.bright = _check_range("bright", self.bright, -100, 100)
        self.contrast = _check_range("contrast", self.contrast, -100, 100)

    def _apply(self, data: Any) -> Any:
        k, b = 1.0 + self.contrast / 100.0, self.bright / 100.0
        return _unrows(_pixel_map(_rows(data), lambda r, g, bl, a:
                                  tuple((v - 0.5) * k + 0.5 + b
                                        for v in (r, g, bl))
                                  + ((a,) if a is not None else ())), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "bright_contrast", "bright": self.bright,
                "contrast": self.contrast, "clamp": self.clamp}


@dataclass
class GammaNode(Node):
    """Blender Gamma node: ``out = in ** gamma`` per channel (sign
    preserved for negative HDR values, alpha untouched)."""

    gamma: float = 1.0
    clamp: bool = False
    type_name = "gamma"

    def __post_init__(self) -> None:
        self.gamma = _check_range("gamma", self.gamma, 0.01, 10)

    def _apply(self, data: Any) -> Any:
        g = self.gamma
        return _unrows(_pixel_map(_rows(data), lambda r, gr, b, a:
                                  tuple(math.copysign(abs(v) ** g, v)
                                        for v in (r, gr, b))
                                  + ((a,) if a is not None else ())), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "gamma", "gamma": self.gamma, "clamp": self.clamp}


@dataclass
class Invert(Node):
    """Blender Invert node: invert RGB and/or alpha, ``factor`` mixes."""

    invert_rgb: bool = True
    invert_alpha: bool = False
    factor: float = 1.0
    clamp: bool = False
    type_name = "invert"

    def __post_init__(self) -> None:
        self.factor = _check_range("invert factor", self.factor, 0, 1)

    def _apply(self, data: Any) -> Any:
        f = self.factor
        out = []
        for row in _rows(data):
            out_row = []
            for px in row:
                rgb = [px[i] * (1 - f) + (1.0 - px[i]) * f
                       if self.invert_rgb else px[i] for i in range(3)]
                if len(px) == 4:
                    a = px[3] * (1 - f) + (1.0 - px[3]) * f \
                        if self.invert_alpha else px[3]
                    rgb.append(a)
                out_row.append(rgb)
            out.append(out_row)
        return _unrows(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "invert", "invert_rgb": self.invert_rgb,
                "invert_alpha": self.invert_alpha, "factor": self.factor,
                "clamp": self.clamp}


_CC_KEYS = ("saturation", "contrast", "gamma", "gain", "lift")
_CC_DEFAULT = {"saturation": 1.0, "contrast": 1.0, "gamma": 1.0,
               "gain": 1.0, "lift": 0.0}


def _cc_zone(name: str, zone: Any) -> dict:
    out = dict(_CC_DEFAULT)
    if zone is None:
        return out
    if isinstance(zone, Mapping):
        items = zone.items()
    elif isinstance(zone, (list, tuple)) and len(zone) == 5:
        items = zip(_CC_KEYS, zone)
    else:
        raise ValueError(f"color_correction {name} must be a dict with "
                         f"keys {_CC_KEYS} or a 5-tuple, got {zone!r}")
    for key, value in items:
        if key not in _CC_KEYS:
            raise ValueError(f"color_correction {name} key {key!r} not "
                             f"in {_CC_KEYS}")
        lo = -1 if key == "lift" else 0.01 if key == "gamma" else 0.0
        out[key] = _check_range(f"color_correction {name}.{key}", value,
                                lo, 8)
    return out


@dataclass
class ColorCorrection(Node):
    """Blender Color Correction node: master + shadows/midtones/
    highlights zones, each ``{saturation, contrast, gamma, gain, lift}``
    (dict or 5-tuple in that order). Zones weight by luma (shadows
    fade out by mid grey, highlights fade in from mid grey); the
    master zone applies first, then the luma-weighted zone blend."""

    master: Any = None
    shadows: Any = None
    midtones: Any = None
    highlights: Any = None
    clamp: bool = False
    type_name = "color_correction"

    def __post_init__(self) -> None:
        self.master = _cc_zone("master", self.master)
        self.shadows = _cc_zone("shadows", self.shadows)
        self.midtones = _cc_zone("midtones", self.midtones)
        self.highlights = _cc_zone("highlights", self.highlights)

    @staticmethod
    def _grade(rgb, zone):
        out = [v * zone["gain"] + zone["lift"] for v in rgb]
        out = [math.copysign(abs(v) ** (1.0 / zone["gamma"]), v)
               for v in out]
        out = [(v - 0.5) * zone["contrast"] + 0.5 for v in out]
        if zone["saturation"] != 1.0:
            lum = sum(_LUMA[i] * out[i] for i in range(3))
            out = [lum + (v - lum) * zone["saturation"] for v in out]
        return out

    def _apply(self, data: Any) -> Any:
        def grade(r, g, b, a):
            rgb = self._grade([r, g, b], self.master)
            lum = min(1.0, max(0.0, sum(_LUMA[i] * rgb[i]
                                        for i in range(3))))
            w_shadow = (1.0 - lum) ** 2
            w_high = lum ** 2
            w_mid = max(0.0, 1.0 - w_shadow - w_high)
            total = w_shadow + w_mid + w_high
            zones = [(self.shadows, w_shadow), (self.midtones, w_mid),
                     (self.highlights, w_high)]
            out = [sum(self._grade(rgb, zone)[i] * w
                       for zone, w in zones) / total for i in range(3)]
            return tuple(out) + ((a,) if a is not None else ())

        return _unrows(_pixel_map(_rows(data), grade), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "color_correction", "master": dict(self.master),
                "shadows": dict(self.shadows),
                "midtones": dict(self.midtones),
                "highlights": dict(self.highlights), "clamp": self.clamp}


@dataclass
class ToneMap(Node):
    """Blender Tone Map node (HDR -> display range).

    ``tone_type="reinhard"``: ``out = in / (in + key)`` scaled by
    ``intensity``/``contrast``. ``"photoreceptor"`` (RD): adaptive
    ``out = in / (in + adaptation)`` with ``correction`` colour
    preservation (0 = per-channel, 1 = luma-ratio, hue preserved).
    Alpha untouched; output is not clamped unless ``clamp=True``.
    For AgX/Filmic view transforms see color_management / the
    ``convert_color_space`` node."""

    tone_type: str = "reinhard"
    key: float = 0.18
    intensity: float = 1.0
    contrast: float = 1.0
    adaptation: float = 1.0
    correction: float = 0.5
    clamp: bool = False
    type_name = "tone_map"

    def __post_init__(self) -> None:
        kind = str(self.tone_type).strip().lower().replace(" ", "_")
        if kind in ("rd_photoreceptor", "photoreceptor", "rd"):
            kind = "photoreceptor"
        if kind not in ("reinhard", "photoreceptor"):
            raise ValueError(f"tone_type must be reinhard/photoreceptor, "
                             f"got {self.tone_type!r}")
        self.tone_type = kind
        self.key = _check_range("tone_map key", self.key, 0.001, 10)
        self.intensity = _check_range("tone_map intensity",
                                      self.intensity, 0, 10)
        self.contrast = _check_range("tone_map contrast",
                                     self.contrast, 0.01, 10)
        self.adaptation = _check_range("tone_map adaptation",
                                       self.adaptation, 0.001, 100)
        self.correction = _check_range("tone_map correction",
                                       self.correction, 0, 1)

    def _apply(self, data: Any) -> Any:
        def grade(r, g, b, a):
            rgb = [max(v, 0.0) for v in (r, g, b)]
            if self.tone_type == "reinhard":
                out = [(v / (v + self.key)) ** (1.0 / self.contrast)
                       * self.intensity for v in rgb]
            else:
                per_channel = [v / (v + self.adaptation) for v in rgb]
                lum = sum(_LUMA[i] * rgb[i] for i in range(3))
                ratio = (lum / (lum + self.adaptation)) / lum \
                    if lum > 0 else 0.0
                luma_mapped = [v * ratio for v in rgb]
                c = self.correction
                out = [per_channel[i] * (1 - c) + luma_mapped[i] * c
                       for i in range(3)]
            return tuple(out) + ((a,) if a is not None else ())

        return _unrows(_pixel_map(_rows(data), grade), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "tone_map", "tone_type": self.tone_type,
                "key": self.key, "intensity": self.intensity,
                "contrast": self.contrast, "adaptation": self.adaptation,
                "correction": self.correction, "clamp": self.clamp}


@dataclass
class Normalize(Node):
    """Blender Normalize node: stretch the frame's value range to
    0..1 (one shared scale/offset across RGB channels, so hue ratios
    are preserved and the brightest channel lands exactly on 1). A
    flat frame passes through unchanged."""

    clamp: bool = False
    type_name = "normalize"

    def _apply(self, data: Any) -> Any:
        rows = _rows(data)
        values = [px[i] for row in rows for px in row for i in range(3)]
        lo, hi = min(values), max(values)
        if hi - lo < 1e-12:
            return data
        scale = 1.0 / (hi - lo)
        out = [[[ (px[i] - lo) * scale if i < 3 else px[i]
                  for i in range(len(px))] for px in row] for row in rows]
        return _unrows(out, data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "normalize", "clamp": self.clamp}


@dataclass
class MapValue(Node):
    """Blender Map Value node: ``out = in * scale + offset`` per
    channel, optionally clamped to ``[min_value, max_value]``."""

    offset: float = 0.0
    scale: float = 1.0
    use_min: bool = False
    min_value: float = 0.0
    use_max: bool = False
    max_value: float = 1.0
    clamp: bool = False
    type_name = "map_value"

    def __post_init__(self) -> None:
        self.offset = _check_range("map_value offset", self.offset, -100, 100)
        self.scale = _check_range("map_value scale", self.scale, -100, 100)
        self.min_value = _check_range("map_value min", self.min_value,
                                      -100, 100)
        self.max_value = _check_range("map_value max", self.max_value,
                                      -100, 100)
        if self.use_min and self.use_max \
                and self.max_value < self.min_value:
            raise ValueError("map_value max_value must be >= min_value")

    def _apply(self, data: Any) -> Any:
        def grade(r, g, b, a):
            out = []
            for v in (r, g, b):
                x = v * self.scale + self.offset
                if self.use_min:
                    x = max(x, self.min_value)
                if self.use_max:
                    x = min(x, self.max_value)
                out.append(x)
            return tuple(out) + ((a,) if a is not None else ())

        return _unrows(_pixel_map(_rows(data), grade), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "map_value", "offset": self.offset,
                "scale": self.scale, "use_min": self.use_min,
                "min_value": self.min_value, "use_max": self.use_max,
                "max_value": self.max_value, "clamp": self.clamp}


@dataclass
class Posterize(Node):
    """Blender Posterize node: quantise RGB to ``steps`` levels."""

    steps: int = 8
    clamp: bool = False
    type_name = "posterize"

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) \
                or isinstance(self.steps, bool) \
                or not 2 <= self.steps <= 256:
            raise ValueError(f"posterize steps must be an int 2..256, "
                             f"got {self.steps!r}")

    def _apply(self, data: Any) -> Any:
        n = self.steps - 1
        return _unrows(_pixel_map(_rows(data), lambda r, g, b, a:
                                  tuple(round(min(1.0, max(0.0, v)) * n) / n
                                        for v in (r, g, b))
                                  + ((a,) if a is not None else ())), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "posterize", "steps": self.steps,
                "clamp": self.clamp}


@dataclass
class ConvertColorSpace(Node):
    """Blender Convert Color Space node, via ashen_easy.color_management
    (primaries + transfer + Bradford adaptation; AgX/Filmic are view
    transforms there, not colour spaces). Alpha untouched."""

    from_space: str = "Linear Rec.709"
    to_space: str = "sRGB"
    clamp: bool = False
    type_name = "convert_color_space"

    def _converter(self):
        try:
            from . import color_management as cm
        except Exception:
            import color_management as cm  # type: ignore[no-redef]
        cm.get_color_space(self.from_space)  # validate names now
        cm.get_color_space(self.to_space)
        return cm

    def __post_init__(self) -> None:
        self._converter()

    def _apply(self, data: Any) -> Any:
        cm = self._converter()
        return _unrows(_pixel_map(_rows(data), lambda r, g, b, a:
                                  cm.convert((r, g, b), self.from_space,
                                             self.to_space)
                                  + ((a,) if a is not None else ())), data)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "convert_color_space",
                "from_space": self.from_space, "to_space": self.to_space,
                "clamp": self.clamp}


_CHANNEL_MODES = {
    "rgba": ("r", "g", "b", "a"), "rgb": ("r", "g", "b"),
    "hsv": ("h", "s", "v"), "hsl": ("h", "s", "l"),
    "yuv": ("y", "u", "v"), "yiq": ("y", "i", "q"),
    "ycbcr": ("y", "cb", "cr"),
}


def _to_channels(px, mode: str) -> tuple:
    import colorsys
    r, g, b = (min(1.0, max(0.0, px[i])) for i in range(3)) \
        if mode not in ("rgba", "rgb") else px[:3]
    a = px[3] if len(px) == 4 else 1.0
    if mode == "rgba":
        return (r, g, b, a)
    if mode == "rgb":
        return (r, g, b)
    if mode == "hsv":
        return colorsys.rgb_to_hsv(r, g, b)
    if mode == "hsl":
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        return (h, s, l)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    if mode == "yuv":
        return (y, 0.492 * (b - y), 0.877 * (r - y))
    if mode == "yiq":
        return (y, 0.596 * r - 0.274 * g - 0.322 * b,
                0.211 * r - 0.523 * g + 0.312 * b)
    return (y, 0.5 + 0.564 * (b - y), 0.5 + 0.713 * (r - y))  # ycbcr


def _from_channels(vals, mode: str) -> tuple:
    import colorsys
    if mode in ("rgba", "rgb"):
        return tuple(vals[:3]) + ((vals[3],) if mode == "rgba" else ())
    if mode == "hsv":
        return colorsys.hsv_to_rgb(vals[0] % 1.0,
                                   min(1.0, max(0.0, vals[1])),
                                   max(0.0, vals[2]))
    if mode == "hsl":
        return colorsys.hls_to_rgb(vals[0] % 1.0,
                                   min(1.0, max(0.0, vals[2])),
                                   min(1.0, max(0.0, vals[1])))
    y = vals[0]
    if mode == "yuv":
        b, r = y + vals[1] / 0.492, y + vals[2] / 0.877
    elif mode == "yiq":
        r = y + 0.95617069 * vals[1] + 0.62143257 * vals[2]
        b = y - 1.10374458 * vals[1] + 1.70062308 * vals[2]
        g = y - 0.27268860 * vals[1] - 0.64681324 * vals[2]
        return (r, g, b)
    else:  # ycbcr
        b, r = y + (vals[1] - 0.5) / 0.564, y + (vals[2] - 0.5) / 0.713
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return (r, g, b)


def separate_channels(img: Any, mode: str = "rgba") -> dict:
    """Blender Separate Color node as a function: ``{channel: image}``
    where each image is HxWx3 greyscale (same kind as input), for
    modes rgba/rgb/hsv/hsl/yuv/yiq/ycbcr. Feed back with
    :func:`combine_channels` (exact round-trip for rgba/rgb/yuv/yiq/
    ycbcr within float error; hsv/hsl clamp to 0..1 first)."""
    mode = str(mode).strip().lower()
    if mode not in _CHANNEL_MODES:
        raise ValueError(f"separate mode must be {sorted(_CHANNEL_MODES)}, "
                         f"got {mode!r}")
    data, meta = _to_internal(img)
    rows = _rows(data)
    planes = [[_to_channels(px, mode) for px in row] for row in rows]
    out = {}
    for idx, name in enumerate(_CHANNEL_MODES[mode]):
        grey = [[[planes[y][x][idx]] * 3 for x in range(len(row))]
                for y, row in enumerate(rows)]
        out[name] = _from_internal(_unrows(grey, data), meta, clamp=False)
    return out


def combine_channels(channels: Mapping[str, Any], mode: str = "rgba",
                     alpha: Any = None) -> Any:
    """Blender Combine Color node: ``{channel: image-or-scalar}`` ->
    image. Missing channels default to 0 (alpha 1). Channel images
    may be greyscale HxWx3 (their red channel is read) or HxW masks.
    Output kind follows the first image channel given."""
    mode = str(mode).strip().lower()
    if mode not in _CHANNEL_MODES:
        raise ValueError(f"combine mode must be {sorted(_CHANNEL_MODES)}, "
                         f"got {mode!r}")
    names = _CHANNEL_MODES[mode]
    unknown = set(channels) - set(names)
    if unknown:
        raise ValueError(f"combine {mode} channels are {names}, "
                         f"got extra {sorted(unknown)}")
    # Frame size from the first image channel (or alpha image).
    size = meta = like = None
    for source in list(channels.values()) + ([alpha] if alpha is not None
                                             else []):
        if _is_number(source):
            continue
        data, meta = _to_internal(source) \
            if not (isinstance(source, (list, tuple)) and source
                    and isinstance(source[0], (list, tuple)) and source[0]
                    and _is_number(source[0][0])) else (None, None)
        if data is not None:
            size, like = _shape(data)[:2], data
            break
        size = (len(source), len(source[0]))  # HxW mask
        break
    if size is None:
        raise ValueError("combine_channels needs at least one image "
                         "channel to set the frame size")
    h, w = size
    planes = {}
    for name in names:
        source = channels.get(name, 1.0 if name == "a" else 0.0)
        if _is_number(source):
            planes[name] = [[float(source)] * w for _ in range(h)]
        else:
            mask = _mask_values(source, h, w) \
                if not (np is not None and isinstance(source, np.ndarray)
                        and source.ndim == 3) else None
            if mask is not None and _is_number(source) is False \
                    and isinstance(source, (list, tuple)) and source \
                    and isinstance(source[0], (list, tuple)) and source[0] \
                    and _is_number(source[0][0]):
                planes[name] = [[float(v) for v in row] for row in source]
            elif mask is not None and not (
                    isinstance(source, (list, tuple)) and source
                    and isinstance(source[0], (list, tuple)) and source[0]
                    and isinstance(source[0][0], (list, tuple))):
                planes[name] = mask.tolist() if np is not None \
                    and isinstance(mask, np.ndarray) else mask
            else:
                data, _ = _to_internal(source)
                if _shape(data)[:2] != (h, w):
                    raise ValueError(f"channel {name} must be {h}x{w}, "
                                     f"got {_shape(data)[:2]}")
                planes[name] = [[px[0] for px in row]
                                for row in _rows(data)]
    alpha_plane = None
    if alpha is not None and mode != "rgba":
        if _is_number(alpha):
            alpha_plane = [[float(alpha)] * w for _ in range(h)]
        else:
            mask = _mask_values(alpha, h, w)
            alpha_plane = mask.tolist() if np is not None \
                and isinstance(mask, np.ndarray) else mask
    rows = []
    for y in range(h):
        row = []
        for x in range(w):
            vals = tuple(planes[name][y][x] for name in names)
            rgb = _from_channels(vals, mode)
            if mode == "rgba":
                row.append(list(rgb))
            elif alpha_plane is not None:
                row.append(list(rgb[:3]) + [alpha_plane[y][x]])
            else:
                row.append(list(rgb[:3]))
        rows.append(row)
    if meta is not None:
        return _from_internal(_unrows(rows, like), meta, clamp=False)
    return rows


# --------------------------------------------------------------------------
# Factories (the easy surface) + alpha_over as a plain function
# --------------------------------------------------------------------------

def glare(**kw: Any) -> Glare:
    return Glare(**kw)


def bloom(**kw: Any) -> Glare:
    return Glare(**kw)


def color_balance(**kw: Any) -> ColorBalance:
    return ColorBalance(**kw)


def color_balance_params(**kw: Any) -> dict[str, Any]:
    """Validated colour-balance parameter dict (lift/gamma/gain/
    temperature/tint/saturation/contrast/brightness/clamp), ready for
    JSON, ColorBalance.from_params, or a dict node spec."""
    return ColorBalance(**kw).params()


def vignette(**kw: Any) -> Vignette:
    return Vignette(**kw)


def defocus(**kw: Any) -> Defocus:
    return Defocus(**kw)


def alpha_over(fg: Any, bg: Any = None, **kw: Any) -> Any:
    """``alpha_over(fg, bg)`` composites now; ``alpha_over(fg)`` is a node
    for use in a chain (incoming image = background)."""
    node = AlphaOver(fg=fg, **kw)
    return node if bg is None else comp(bg, [node])


def rgb_curves(**kw: Any) -> RGBCurves:
    return RGBCurves(**kw)


def hue_curves(**kw: Any) -> HueCurves:
    return HueCurves(**kw)


def load_cube(source: Any, **kw: Any) -> LUT:
    """LUT from a .cube file path or .cube text."""
    if isinstance(source, str) and "\n" not in source \
            and source.strip().lower().endswith(".cube"):
        return LUT.from_cube_file(source.strip(), **kw)
    return LUT.from_cube_text(str(source), **kw)


def lut(source: Any = None, **kw: Any) -> LUT:
    """``lut("look.cube")`` / ``lut(cube_text)`` / ``lut(table=[...])`` /
    ``lut()`` = identity. Extra kw (strength=...) apply either way."""
    if source is None:
        return LUT(**kw) if "table" in kw else LUT.identity(**kw)
    if isinstance(source, LUT):
        if kw:
            raise ValueError("lut(LUT) takes no extra parameters")
        return source
    if isinstance(source, (list, tuple)):
        return LUT(table=source, **kw)
    return load_cube(source, **kw)


def chroma_key(**kw: Any) -> ChromaKey:
    return ChromaKey(**kw)


def branch(mask: Any, then: Any = None, otherwise: Any = None,
           **kw: Any) -> Branch:
    return Branch(mask=mask, then=then, otherwise=otherwise, **kw)


def masked(nodes: Any, mask: Any, **kw: Any) -> Masked:
    return Masked(nodes=nodes, mask=mask, **kw)


def parallel(branches: Any, **kw: Any) -> Parallel:
    return Parallel(branches=branches, **kw)


def switch(branches: Any, index: int = 0, **kw: Any) -> Switch:
    return Switch(branches=branches, index=index, **kw)


def blur(**kw: Any) -> Blur:
    return Blur(**kw)


def film_grain(**kw: Any) -> FilmGrain:
    return FilmGrain(**kw)


def sharpen(**kw: Any) -> Sharpen:
    return Sharpen(**kw)


def temporal_denoise(**kw: Any) -> TemporalDenoise:
    return TemporalDenoise(**kw)


def oidn_external(**kw: Any) -> OidnExternal:
    return OidnExternal(**kw)


def denoise(**kw: Any) -> Denoise:
    """Denoise node (not denoiser.denoise): comp(img, denoise(quality='high'))."""
    return Denoise(**kw)


def transform(**kw: Any) -> Transform:
    return Transform(**kw)


def blend(other: Any, base: Any = None, **kw: Any) -> Any:
    """``blend(top, base, mode='screen')`` composites now; ``blend(top)``
    is a node for a chain (incoming image = base)."""
    node = Blend(other=other, **kw)
    return node if base is None else comp(base, [node])


def mix(other: Any, base: Any = None, **kw: Any) -> Any:
    return blend(other, base, **kw)


def file_output(path: str = "output.png", **kw: Any) -> FileOutput:
    return FileOutput(path=path, **kw)


def keying(**kw: Any) -> Keying:
    return Keying(**kw)


def color_spill(**kw: Any) -> ColorSpill:
    return ColorSpill(**kw)


def dilate_erode(distance: int = 1, **kw: Any) -> DilateErode:
    return DilateErode(distance=distance, **kw)


def luminance_key(**kw: Any) -> LuminanceKey:
    return LuminanceKey(**kw)


def color_matte(**kw: Any) -> ColorMatte:
    return ColorMatte(**kw)


def difference_key(reference: Any, **kw: Any) -> DifferenceKey:
    return DifferenceKey(reference=reference, **kw)


def channel_key(**kw: Any) -> ChannelKey:
    return ChannelKey(**kw)


def distance_key(**kw: Any) -> DistanceKey:
    return DistanceKey(**kw)


def set_alpha(alpha: Any = 1.0, **kw: Any) -> SetAlpha:
    return SetAlpha(alpha=alpha, **kw)


def premultiply(mode: str = "premultiply", **kw: Any) -> Premultiply:
    return Premultiply(mode=mode, **kw)


def hue_saturation_value(**kw: Any) -> HueSaturationValue:
    return HueSaturationValue(**kw)


def bright_contrast(**kw: Any) -> BrightContrast:
    return BrightContrast(**kw)


def gamma_node(gamma: float = 1.0, **kw: Any) -> GammaNode:
    return GammaNode(gamma=gamma, **kw)


def invert(**kw: Any) -> Invert:
    return Invert(**kw)


def color_correction(**kw: Any) -> ColorCorrection:
    return ColorCorrection(**kw)


def tone_map(**kw: Any) -> ToneMap:
    return ToneMap(**kw)


def normalize(**kw: Any) -> Normalize:
    return Normalize(**kw)


def map_value(**kw: Any) -> MapValue:
    return MapValue(**kw)


def posterize(steps: int = 8, **kw: Any) -> Posterize:
    return Posterize(steps=steps, **kw)


def convert_color_space(from_space: str = "Linear Rec.709",
                        to_space: str = "sRGB", **kw: Any) \
        -> ConvertColorSpace:
    return ConvertColorSpace(from_space=from_space, to_space=to_space, **kw)


# --------------------------------------------------------------------------
# Presets, dict specs, pipeline, one-call comp()
# --------------------------------------------------------------------------

def _preset_nodes() -> dict[str, list[Node]]:
    return {
        "clean": [],
        "soft_glow": [Glare(strength=0.35, radius=10, threshold=0.55),
                      Vignette(strength=0.25)],
        "neon_glow": [Glare(strength=0.85, radius=14, threshold=0.25),
                      ColorBalance(saturation=1.25, contrast=1.08),
                      Vignette(strength=0.45)],
        "cinematic": [ColorBalance(temperature=0.15, saturation=0.92, contrast=1.1,
                                   lift=(0.01, 0.015, 0.03), gain=(1.02, 1.0, 0.96)),
                      Glare(strength=0.2, radius=8, threshold=0.7),
                      Vignette(strength=0.55)],
        "warm_film": [ColorBalance(temperature=0.55, saturation=1.1, contrast=1.05,
                                   lift=(0.03, 0.015, 0.0)),
                      Glare(strength=0.3, radius=10, threshold=0.6,
                            tint=(1.0, 0.85, 0.65)),
                      Vignette(strength=0.4)],
        "cool_night": [ColorBalance(temperature=-0.6, saturation=0.9, contrast=1.08,
                                    lift=(0.0, 0.01, 0.04)),
                       Glare(strength=0.5, radius=12, threshold=0.45,
                             tint=(0.7, 0.85, 1.0)),
                       Vignette(strength=0.6)],
        "dreamy": [Defocus(radius=5, amount=0.45),
                   Glare(strength=0.55, radius=16, threshold=0.4),
                   ColorBalance(brightness=0.03, saturation=1.05)],
        "vignette": [Vignette(strength=0.65)],
    }


PRESETS: dict[str, list[Node]] = _preset_nodes()
_PRESET_ALIASES = {"glow": "soft_glow", "film": "cinematic", "warm": "warm_film",
                   "cool": "cool_night", "neon": "neon_glow", "none": "clean"}

_NODE_TYPES: dict[str, type] = {
    "glare": Glare, "bloom": Glare, "color_balance": ColorBalance,
    "colour_balance": ColorBalance, "grade": ColorBalance,
    "vignette": Vignette, "defocus": Defocus, "alpha_over": AlphaOver,
    "over": AlphaOver, "rgb_curves": RGBCurves, "curves": RGBCurves,
    "hue_curves": HueCurves, "hue_correct": HueCurves, "lut": LUT,
    "chroma_key": ChromaKey, "chromakey": ChromaKey, "key": ChromaKey,
    "branch": Branch, "masked": Masked, "parallel": Parallel,
    "switch": Switch, "blur": Blur, "denoise": Denoise,
    "transform": Transform, "blend": Blend, "mix": Blend,
    "file_output": FileOutput, "fileoutput": FileOutput,
    "keying": Keying, "color_spill": ColorSpill,
    "dilate_erode": DilateErode, "luminance_key": LuminanceKey,
    "color_matte": ColorMatte, "difference_key": DifferenceKey,
    "channel_key": ChannelKey, "distance_key": DistanceKey,
    "set_alpha": SetAlpha, "premultiply": Premultiply,
    "unpremultiply": Premultiply,
    "hue_saturation_value": HueSaturationValue, "hsv": HueSaturationValue,
    "bright_contrast": BrightContrast, "gamma": GammaNode,
    "invert": Invert, "color_correction": ColorCorrection,
    "tone_map": ToneMap, "tonemap": ToneMap, "normalize": Normalize,
    "map_value": MapValue, "posterize": Posterize,
    "convert_color_space": ConvertColorSpace,
    "film_grain": FilmGrain, "grain": FilmGrain, "sharpen": Sharpen,
    "temporal_denoise": TemporalDenoise,
    "oidn_external": OidnExternal, "oidn": OidnExternal,
}


def list_presets() -> list[str]:
    return sorted(PRESETS)


def _preset(name: str) -> list[Node]:
    key = _PRESET_ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    if key not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {list_presets()} "
                         f"or aliases {sorted(_PRESET_ALIASES)}")
    return _preset_nodes()[key]  # fresh nodes: callers may mutate safely


def parse_node(spec: Union[Node, Mapping[str, Any], str]) -> Node:
    """Node from a node, a preset name is *not* a node -- see comp() -- or a
    dict: ``{"type": "glare", "strength": 0.6}`` / ``{"glare": {...}}``."""
    if isinstance(spec, Node):
        return spec
    if isinstance(spec, Mapping):
        data = dict(spec)
        if "type" in data:
            kind = str(data.pop("type")).strip().lower()
        elif len(data) == 1:
            kind, params = next(iter(data.items()))
            kind, data = str(kind).strip().lower(), dict(params or {})
        else:
            raise ValueError(f"node dict needs a 'type' key, got {sorted(data)}")
        if kind not in _NODE_TYPES:
            raise ValueError(f"unknown node type {kind!r}; choose from "
                             f"{sorted(set(_NODE_TYPES))}")
        for info_key in ("has_depth", "has_albedo", "has_normal",
                         "has_mask", "fg_shape", "other_shape",
                         "reference_shape"):  # to_dict() annotations
            data.pop(info_key, None)
        try:
            return _NODE_TYPES[kind](**data)
        except TypeError as exc:
            raise ValueError(f"bad parameters for node {kind!r}: {exc}") from exc
    raise ValueError(f"node spec must be a Node or dict, got {spec!r}")


def _resolve_nodes(spec: Any) -> list[Node]:
    if spec is None:
        return []
    if isinstance(spec, str):
        return _preset(spec)
    if isinstance(spec, (Node, Mapping)):
        return [parse_node(spec)]
    if isinstance(spec, Iterable):
        nodes: list[Node] = []
        for item in spec:
            nodes.extend(_preset(item) if isinstance(item, str)
                         else [parse_node(item)])
        return nodes
    raise ValueError(f"nodes must be a preset name, node, dict, or list of "
                     f"those; got {spec!r}")


class Pipeline:
    """Fluent chain: ``Pipeline().glare().vignette(0.4)(img)``."""

    def __init__(self, nodes: Any = None):
        self.nodes: list[Node] = _resolve_nodes(nodes)

    def add(self, spec: Any) -> "Pipeline":
        self.nodes.extend(_resolve_nodes(spec))
        return self

    def glare(self, **kw: Any) -> "Pipeline":
        return self.add(Glare(**kw))

    bloom = glare

    def color_balance(self, **kw: Any) -> "Pipeline":
        return self.add(ColorBalance(**kw))

    def vignette(self, strength: float = 0.5, **kw: Any) -> "Pipeline":
        return self.add(Vignette(strength=strength, **kw))

    def defocus(self, **kw: Any) -> "Pipeline":
        return self.add(Defocus(**kw))

    def over(self, fg: Any, **kw: Any) -> "Pipeline":
        return self.add(AlphaOver(fg=fg, **kw))

    def rgb_curves(self, **kw: Any) -> "Pipeline":
        return self.add(RGBCurves(**kw))

    def hue_curves(self, **kw: Any) -> "Pipeline":
        return self.add(HueCurves(**kw))

    def lut(self, source: Any = None, **kw: Any) -> "Pipeline":
        return self.add(lut(source, **kw))

    def chroma_key(self, **kw: Any) -> "Pipeline":
        return self.add(ChromaKey(**kw))

    def branch(self, mask: Any, then: Any = None,
               otherwise: Any = None, **kw: Any) -> "Pipeline":
        return self.add(Branch(mask=mask, then=then, otherwise=otherwise, **kw))

    def masked(self, nodes: Any, mask: Any, **kw: Any) -> "Pipeline":
        return self.add(Masked(nodes=nodes, mask=mask, **kw))

    def parallel(self, branches: Any, **kw: Any) -> "Pipeline":
        return self.add(Parallel(branches=branches, **kw))

    def blur(self, **kw: Any) -> "Pipeline":
        return self.add(Blur(**kw))

    def film_grain(self, **kw: Any) -> "Pipeline":
        return self.add(FilmGrain(**kw))

    def sharpen(self, **kw: Any) -> "Pipeline":
        return self.add(Sharpen(**kw))

    def denoise(self, **kw: Any) -> "Pipeline":
        return self.add(Denoise(**kw))
    def temporal_denoise(self, **kw: Any) -> "Pipeline":
        return self.add(TemporalDenoise(**kw))

    def oidn_external(self, **kw: Any) -> "Pipeline":
        return self.add(OidnExternal(**kw))

    def transform(self, **kw: Any) -> "Pipeline":
        return self.add(Transform(**kw))

    def blend(self, other: Any, **kw: Any) -> "Pipeline":
        return self.add(Blend(other=other, **kw))

    mix = blend

    def file_output(self, path: str = "output.png", **kw: Any) -> "Pipeline":
        return self.add(FileOutput(path=path, **kw))

    def keying(self, **kw: Any) -> "Pipeline":
        return self.add(Keying(**kw))

    def color_spill(self, **kw: Any) -> "Pipeline":
        return self.add(ColorSpill(**kw))

    def dilate_erode(self, distance: int = 1, **kw: Any) -> "Pipeline":
        return self.add(DilateErode(distance=distance, **kw))

    def set_alpha(self, alpha: Any = 1.0, **kw: Any) -> "Pipeline":
        return self.add(SetAlpha(alpha=alpha, **kw))

    def hue_saturation_value(self, **kw: Any) -> "Pipeline":
        return self.add(HueSaturationValue(**kw))

    def bright_contrast(self, **kw: Any) -> "Pipeline":
        return self.add(BrightContrast(**kw))

    def gamma(self, gamma: float = 1.0, **kw: Any) -> "Pipeline":
        return self.add(GammaNode(gamma=gamma, **kw))

    def invert(self, **kw: Any) -> "Pipeline":
        return self.add(Invert(**kw))

    def color_correction(self, **kw: Any) -> "Pipeline":
        return self.add(ColorCorrection(**kw))

    def tone_map(self, **kw: Any) -> "Pipeline":
        return self.add(ToneMap(**kw))

    def normalize(self, **kw: Any) -> "Pipeline":
        return self.add(Normalize(**kw))

    def posterize(self, steps: int = 8, **kw: Any) -> "Pipeline":
        return self.add(Posterize(steps=steps, **kw))

    def preset(self, name: str) -> "Pipeline":
        return self.add(name)

    def __call__(self, img: Any, *, clamp: bool = False) -> Any:
        return comp(img, self.nodes, clamp=clamp)

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self):
        return iter(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [n.to_dict() for n in self.nodes]}


def comp(img: Any, nodes: Any = None, *, clamp: bool = False) -> Any:
    """Apply a preset name / node / dict spec / list of those to ``img``.

    >>> out = comp(img, "cinematic")
    >>> out = comp(img, [glare(strength=0.6), {"type": "vignette"}])
    """
    data, meta = _to_internal(img)
    for node in _resolve_nodes(nodes):
        data = node._apply(data)
        if getattr(node, "clamp", False):
            if np is not None and isinstance(data, np.ndarray):
                data = np.clip(data, 0.0, 1.0)
            else:
                data = [[[min(1.0, max(0.0, v)) for v in px] for px in row]
                        for row in data]
    return _from_internal(data, meta, clamp=clamp)


def apply_preset(img: Any, preset: str = "soft_glow", *, clamp: bool = False) -> Any:
    return comp(img, _preset(preset), clamp=clamp)


def describe() -> dict[str, Any]:
    """Catalogue of nodes and presets, for AI/human discovery."""
    return {
        "numpy": HAS_NUMPY,
        "image": "HxWx3 (RGB) or HxWx4 (RGBA) float 0..1; numpy array or "
                 "nested list in, same kind out; uint8 arrays round-trip",
        "nodes": {
            "glare/bloom": Glare().to_dict(),
            "color_balance": ColorBalance().to_dict(),
            "vignette": Vignette().to_dict(),
            "defocus": Defocus().to_dict(),
            "alpha_over": "alpha_over(fg, bg, opacity=1, offset=(x, y), "
                          "premultiplied=False)",
            "rgb_curves": RGBCurves().to_dict(),
            "hue_curves": HueCurves().to_dict(),
            "lut": "lut('look.cube' | cube_text | table=[(r,g,b),...], "
                   "strength=1) 1D/3D .cube, trilinear",
            "chroma_key": ChromaKey().to_dict(),
            "branch": "branch(mask, then=[nodes], otherwise=[nodes]) "
                      "mask scalar/HxW/image (alpha or luma)",
            "masked": "masked([nodes], mask, invert=False, feather=0)",
            "parallel": "parallel([[nodes], [nodes]], mode='average|add|"
                        "screen|multiply|max|min', weights=None)",
            "switch": "switch([[nodes], [nodes]], index=0)",
            "blur": Blur().to_dict(),
            "denoise": "denoise(quality='fast|balanced|high', strength=1, "
                       "albedo=, normal=, depth=) OIDN-style AOV guides",
            "transform": Transform().to_dict(),
            "blend/mix": "blend(other, base=None, mode='mix|add|subtract|"
                         "multiply|screen|overlay|soft_light|difference|"
                         "darken|lighten|divide', factor=0.5, mask=None)",
            "file_output": "file_output('out_####.png', frame=1) writes "
                           "png/ppm/jpg, passes image through",
            "glare_types": "glare(glare_type='bloom|fog_glow|ghosts|"
                           "streaks|star', iterations=3, angle=0, "
                           "streaks=4, fade=0.9, color_modulation=0.25, "
                           "mix=0) Blender Glare types + Mix -1..1",
            "temporal_denoise": TemporalDenoise().to_dict(),
            "oidn_external": OidnExternal().to_dict(),
            "color_balance_params": color_balance_params(),
            "denoise_depth": "denoise(prefilter='none|fast|accurate', "
                             "hdr=True, use_albedo=True, use_normal=True)",
            "keying": Keying().to_dict(),
            "color_spill": ColorSpill().to_dict(),
            "dilate_erode": DilateErode().to_dict(),
            "luminance_key": LuminanceKey().to_dict(),
            "channel_key": ChannelKey().to_dict(),
            "distance_key": DistanceKey().to_dict(),
            "color_matte": ColorMatte().to_dict(),
            "difference_key": "difference_key(reference_plate, "
                              "tolerance=0.1, softness=0.2)",
            "set_alpha": "set_alpha(alpha|mask|image, mode='replace|multiply')",
            "premultiply": "premultiply('premultiply|unpremultiply')",
            "hue_saturation_value": HueSaturationValue().to_dict(),
            "bright_contrast": BrightContrast().to_dict(),
            "gamma": GammaNode().to_dict(),
            "invert": Invert().to_dict(),
            "color_correction": "color_correction(master={...}, "
                                "shadows={saturation,contrast,gamma,"
                                "gain,lift}, midtones=, highlights=)",
            "tone_map": ToneMap().to_dict(),
            "normalize": Normalize().to_dict(),
            "map_value": MapValue().to_dict(),
            "posterize": Posterize().to_dict(),
            "convert_color_space": ConvertColorSpace().to_dict(),
            "film_grain": FilmGrain().to_dict(),
            "sharpen": Sharpen().to_dict(),
            "separate_combine": "separate_channels(img, 'rgba|hsv|hsl|"
                                "yuv|yiq|ycbcr') -> {ch: grey image}; "
                                "combine_channels({ch: img}, mode)",
        },
        "presets": {name: [n.to_dict() for n in nodes]
                    for name, nodes in _preset_nodes().items()},
        "preset_aliases": dict(_PRESET_ALIASES),
        "functions": ["comp", "apply_preset", "Pipeline", "glare", "bloom",
                      "color_balance", "vignette", "defocus", "alpha_over",
                      "rgb_curves", "hue_curves", "lut", "load_cube",
                      "chroma_key", "branch", "masked", "parallel", "switch",
                      "blur", "denoise", "transform", "blend", "mix",
                      "file_output", "keying", "color_spill",
                      "dilate_erode", "luminance_key", "color_matte",
                      "difference_key", "channel_key", "distance_key",
                      "set_alpha", "premultiply", "hue_saturation_value",
                      "bright_contrast", "gamma_node", "invert",
                      "color_correction", "tone_map", "normalize",
                      "map_value", "posterize", "convert_color_space",
                      "film_grain", "sharpen", "temporal_denoise", "oidn_external",
                      "color_balance_params",
                      "separate_channels", "combine_channels"],
    }


# ---------------------------------------------------------------------------
# Breadth wave: Blender compositor nodes that were missing (lens distortion,
# corner pin, bilateral/directional blur, pixelate, kuwahara, edge/emboss,
# median/despeckle, colour ramp, math, flip) + two-image ops (z-combine,
# ID mask, UV warp, displace, vector blur) + crop/resize + mask generators.
# Node classes plug into comp()/Pipeline/dict specs via _NODE_TYPES below.
# ---------------------------------------------------------------------------

def _sample_rows(rows, x, y):
    """Bilinear sample of nested rows at float (x, y), edge-clamped."""
    h, w = len(rows), len(rows[0])
    x = min(max(x, 0.0), w - 1.0); y = min(max(y, 0.0), h - 1.0)
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return [rows[y0][x0][c] * (1 - fx) * (1 - fy)
            + rows[y0][x1][c] * fx * (1 - fy)
            + rows[y1][x0][c] * (1 - fx) * fy
            + rows[y1][x1][c] * fx * fy
            for c in range(len(rows[0][0]))]


@dataclass
class LensDistortion(Node):
    """Blender Lens Distortion: radial barrel/pincushion + dispersion
    (chromatic aberration). distortion>0 barrel, <0 pincushion."""
    distortion: float = 0.0
    dispersion: float = 0.0
    clamp: bool = False
    type_name = "lens_distortion"

    def __post_init__(self):
        self.distortion = _check_range("distortion", self.distortion, -1, 1)
        self.dispersion = _check_range("dispersion", self.dispersion, 0, 1)

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        norm = max(cx, cy, 1.0)
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                dx, dy = (x - cx) / norm, (y - cy) / norm
                r2 = dx * dx + dy * dy
                px = []
                for ch in range(c):
                    disp = self.dispersion * 0.02 * (ch - 1) if ch < 3 else 0
                    scale = 1.0 + self.distortion * r2 + disp * r2
                    px.append(_sample_rows(rows, cx + dx * norm * scale,
                                           cy + dy * norm * scale)[ch])
                row.append(px)
            out.append(row)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "lens_distortion", "distortion": self.distortion,
                "dispersion": self.dispersion, "clamp": self.clamp}


@dataclass
class Flip(Node):
    """Mirror horizontally and/or vertically."""
    horizontal: bool = True
    vertical: bool = False
    clamp: bool = False
    type_name = "flip"

    def _apply(self, data):
        rows = _rows(data)
        if self.vertical:
            rows = rows[::-1]
        if self.horizontal:
            rows = [row[::-1] for row in rows]
        return _unrows([[list(px) for px in row] for row in rows], data)

    def to_dict(self):
        return {"type": "flip", "horizontal": self.horizontal,
                "vertical": self.vertical, "clamp": self.clamp}


def _homography(src, dst):
    """3x3 homography mapping src points -> dst points (4 pairs), solved
    by Gaussian elimination. Returns nested list."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    n = 8
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            raise ValueError("corner_pin corners are degenerate")
        a[col], a[piv] = a[piv], a[col]; b[col], b[piv] = b[piv], b[col]
        for r in range(n):
            if r != col:
                f = a[r][col] / a[col][col]
                for cc in range(col, n):
                    a[r][cc] -= f * a[col][cc]
                b[r] -= f * b[col]
    h = [b[i] / a[i][i] for i in range(n)]
    return [h[0:3], h[3:6], [h[6], h[7], 1.0]]


@dataclass
class CornerPin(Node):
    """Blender Corner Pin: warp the frame so its corners land at the given
    normalised (x, y) positions (0..1, order TL, TR, BR, BL)."""
    corners: tuple = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    clamp: bool = False
    type_name = "corner_pin"

    def __post_init__(self):
        cs = tuple(tuple(float(v) for v in c) for c in self.corners)
        if len(cs) != 4 or any(len(c) != 2 for c in cs):
            raise ValueError("corner_pin needs 4 (x, y) corners TL,TR,BR,BL")
        self.corners = cs

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data)
        dst = [(x * (w - 1), y * (h - 1)) for x, y in self.corners]
        src = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
        inv = _homography(dst, src)  # output px -> input px
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                den = inv[2][0] * x + inv[2][1] * y + 1.0
                if abs(den) < 1e-12:
                    row.append([0.0] * c); continue
                sx = (inv[0][0] * x + inv[0][1] * y + inv[0][2]) / den
                sy = (inv[1][0] * x + inv[1][1] * y + inv[1][2]) / den
                if 0 <= sx <= w - 1 and 0 <= sy <= h - 1:
                    row.append(_sample_rows(rows, sx, sy))
                else:
                    row.append([0.0] * c)
            out.append(row)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "corner_pin",
                "corners": [list(c) for c in self.corners],
                "clamp": self.clamp}


@dataclass
class BilateralBlur(Node):
    """Edge-preserving bilateral blur (Blender Bilateral Blur node)."""
    sigma_space: float = 2.0
    sigma_color: float = 0.2
    iterations: int = 1
    clamp: bool = False
    type_name = "bilateral_blur"

    def __post_init__(self):
        if self.sigma_space <= 0 or self.sigma_color <= 0 \
                or self.iterations < 1:
            raise ValueError("bilateral sigmas > 0, iterations >= 1")

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data)
        r = max(1, int(math.ceil(2 * self.sigma_space)))
        for _ in range(int(self.iterations)):
            out = []
            for y in range(h):
                row = []
                for x in range(w):
                    centre = rows[y][x]
                    acc = [0.0] * c; wsum = 0.0
                    for dy in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            px = rows[min(max(y + dy, 0), h - 1)][
                                min(max(x + dx, 0), w - 1)]
                            dc = sum((px[i] - centre[i]) ** 2
                                     for i in range(min(c, 3)))
                            wt = math.exp(
                                -(dx * dx + dy * dy)
                                / (2 * self.sigma_space ** 2)
                                - dc / (2 * self.sigma_color ** 2))
                            wsum += wt
                            for i in range(c):
                                acc[i] += px[i] * wt
                    row.append([v / wsum for v in acc])
                out.append(row)
            rows = out
        return _unrows(rows, data)

    def to_dict(self):
        return {"type": "bilateral_blur", "sigma_space": self.sigma_space,
                "sigma_color": self.sigma_color,
                "iterations": self.iterations, "clamp": self.clamp}


@dataclass
class DirectionalBlur(Node):
    """Motion-style blur along an angle (degrees, 0 = horizontal)."""
    angle: float = 0.0
    length: float = 8.0
    clamp: bool = False
    type_name = "directional_blur"

    def __post_init__(self):
        if self.length < 0:
            raise ValueError("directional_blur length must be >= 0")

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data)
        steps = max(1, int(self.length))
        dx = math.cos(math.radians(self.angle)) * self.length / steps
        dy = math.sin(math.radians(self.angle)) * self.length / steps
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                acc = [0.0] * c
                for s in range(-steps, steps + 1):
                    px = _sample_rows(rows, x + dx * s / 2, y + dy * s / 2)
                    for i in range(c):
                        acc[i] += px[i]
                row.append([v / (2 * steps + 1) for v in acc])
            out.append(row)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "directional_blur", "angle": self.angle,
                "length": self.length, "clamp": self.clamp}


@dataclass
class Pixelate(Node):
    """Mosaic: block-average into size x size blocks."""
    size: int = 8
    clamp: bool = False
    type_name = "pixelate"

    def __post_init__(self):
        if int(self.size) < 1:
            raise ValueError("pixelate size must be >= 1")
        self.size = int(self.size)

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data); s = self.size
        out = [[None] * w for _ in range(h)]
        for by in range(0, h, s):
            for bx in range(0, w, s):
                acc = [0.0] * c; n = 0
                for y in range(by, min(by + s, h)):
                    for x in range(bx, min(bx + s, w)):
                        for i in range(c):
                            acc[i] += rows[y][x][i]
                        n += 1
                avg = [v / n for v in acc]
                for y in range(by, min(by + s, h)):
                    for x in range(bx, min(bx + s, w)):
                        out[y][x] = list(avg)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "pixelate", "size": self.size, "clamp": self.clamp}


@dataclass
class Kuwahara(Node):
    """Painterly Kuwahara filter: mean of the lowest-variance quadrant."""
    radius: int = 2
    clamp: bool = False
    type_name = "kuwahara"

    def __post_init__(self):
        if int(self.radius) < 1:
            raise ValueError("kuwahara radius must be >= 1")
        self.radius = int(self.radius)

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data); r = self.radius
        quads = [(-r, 0, -r, 0), (0, r, -r, 0), (-r, 0, 0, r), (0, r, 0, r)]
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                best, best_var = None, None
                for x0, x1, y0, y1 in quads:
                    acc = [0.0] * c; acc2 = 0.0; n = 0
                    for yy in range(y + y0, y + y1 + 1):
                        for xx in range(x + x0, x + x1 + 1):
                            px = rows[min(max(yy, 0), h - 1)][
                                min(max(xx, 0), w - 1)]
                            lum = sum(px[:3]) / 3
                            acc2 += lum * lum; n += 1
                            for i in range(c):
                                acc[i] += px[i]
                    mean = [v / n for v in acc]
                    var = acc2 / n - (sum(mean[:3]) / 3) ** 2
                    if best_var is None or var < best_var:
                        best, best_var = mean, var
                row.append(best)
            out.append(row)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "kuwahara", "radius": self.radius,
                "clamp": self.clamp}


def _luma(px):
    return 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]


@dataclass
class EdgeDetect(Node):
    """Sobel edge magnitude; mode 'edges' (white on black) or 'overlay'
    (add edges * strength onto the image)."""
    strength: float = 1.0
    mode: str = "edges"
    clamp: bool = False
    type_name = "edge_detect"

    def __post_init__(self):
        if self.mode not in ("edges", "overlay"):
            raise ValueError("edge_detect mode: edges|overlay")

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data)
        lum = [[_luma(rows[y][x]) for x in range(w)] for y in range(h)]
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                def L(dx, dy):
                    return lum[min(max(y + dy, 0), h - 1)][
                        min(max(x + dx, 0), w - 1)]
                gx = (L(1, -1) + 2 * L(1, 0) + L(1, 1)
                      - L(-1, -1) - 2 * L(-1, 0) - L(-1, 1)) / 4
                gy = (L(-1, 1) + 2 * L(0, 1) + L(1, 1)
                      - L(-1, -1) - 2 * L(0, -1) - L(1, -1)) / 4
                mag = math.hypot(gx, gy) * self.strength
                if self.mode == "edges":
                    px = [mag, mag, mag]
                else:
                    px = [rows[y][x][i] + mag for i in range(3)]
                if c == 4:
                    px.append(rows[y][x][3])
                row.append(px)
            out.append(row)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "edge_detect", "strength": self.strength,
                "mode": self.mode, "clamp": self.clamp}


@dataclass
class MedianBlur(Node):
    """Per-channel median (despeckle/firefly). radius 1 = 3x3."""
    radius: int = 1
    clamp: bool = False
    type_name = "median_blur"

    def __post_init__(self):
        if int(self.radius) < 1:
            raise ValueError("median_blur radius must be >= 1")
        self.radius = int(self.radius)

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data); r = self.radius
        out = []
        for y in range(h):
            row = []
            for x in range(w):
                cols = [[] for _ in range(c)]
                for yy in range(y - r, y + r + 1):
                    for xx in range(x - r, x + r + 1):
                        px = rows[min(max(yy, 0), h - 1)][
                            min(max(xx, 0), w - 1)]
                        for i in range(c):
                            cols[i].append(px[i])
                row.append([sorted(col)[len(col) // 2] for col in cols])
            out.append(row)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "median_blur", "radius": self.radius,
                "clamp": self.clamp}


@dataclass
class ColorRamp(Node):
    """Blender ColorRamp: map luminance through gradient stops
    [(pos, (r, g, b)), ...]; alpha preserved."""
    stops: tuple = ((0.0, (0.0, 0.0, 0.0)), (1.0, (1.0, 1.0, 1.0)))
    clamp: bool = False
    type_name = "color_ramp"

    def __post_init__(self):
        stops = sorted((float(p), tuple(float(v) for v in col))
                       for p, col in self.stops)
        if len(stops) < 2 or any(len(col) != 3 for _, col in stops):
            raise ValueError("color_ramp needs >=2 (pos, (r,g,b)) stops")
        self.stops = tuple(stops)

    def _apply(self, data):
        rows = _rows(data); h, w, c = _shape(data)
        out = []
        for row in rows:
            out_row = []
            for px in row:
                t = _luma(px)
                stops = self.stops
                if t <= stops[0][0]:
                    rgb = list(stops[0][1])
                elif t >= stops[-1][0]:
                    rgb = list(stops[-1][1])
                else:
                    rgb = list(stops[-1][1])
                    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
                        if p0 <= t <= p1:
                            f = (t - p0) / max(p1 - p0, 1e-12)
                            rgb = [c0[i] * (1 - f) + c1[i] * f
                                   for i in range(3)]
                            break
                if c == 4:
                    rgb.append(px[3])
                out_row.append(rgb)
            out.append(out_row)
        return _unrows(out, data)

    def to_dict(self):
        return {"type": "color_ramp",
                "stops": [[p, list(col)] for p, col in self.stops],
                "clamp": self.clamp}


_MATH_OPS = {
    "add": lambda v, k: v + k, "subtract": lambda v, k: v - k,
    "multiply": lambda v, k: v * k,
    "divide": lambda v, k: v / k if k else 0.0,
    "power": lambda v, k: math.copysign(abs(v) ** k, v),
    "sqrt": lambda v, k: math.sqrt(abs(v)),
    "log": lambda v, k: math.log(max(v, 1e-12)),
    "sin": lambda v, k: math.sin(v * k), "cos": lambda v, k: math.cos(v * k),
    "abs": lambda v, k: abs(v), "floor": lambda v, k: math.floor(v),
    "ceil": lambda v, k: math.ceil(v),
    "fraction": lambda v, k: v - math.floor(v),
    "min": lambda v, k: min(v, k), "max": lambda v, k: max(v, k),
    "modulo": lambda v, k: v % k if k else 0.0,
    "snap": lambda v, k: round(v / k) * k if k else v,
}


@dataclass
class MathNode(Node):
    """Blender Math node per RGB channel: op(value, operand)."""
    op: str = "multiply"
    value: float = 1.0
    clamp: bool = False
    type_name = "math"

    def __post_init__(self):
        if self.op not in _MATH_OPS:
            raise ValueError(f"math op must be one of {sorted(_MATH_OPS)}")

    def _apply(self, data):
        fn = _MATH_OPS[self.op]; k = float(self.value)
        rows = _rows(data)
        return _unrows([[ [fn(px[i], k) if i < 3 else px[i]
                           for i in range(len(px))] for px in row]
                        for row in rows], data)

    def to_dict(self):
        return {"type": "math", "op": self.op, "value": self.value,
                "clamp": self.clamp}


# -- factories (same style as glare()/blur()/...) ---------------------------
def lens_distortion(**kw): return LensDistortion(**kw)
def flip(**kw): return Flip(**kw)
def corner_pin(**kw): return CornerPin(**kw)
def bilateral_blur(**kw): return BilateralBlur(**kw)
def directional_blur(**kw): return DirectionalBlur(**kw)
def pixelate(**kw): return Pixelate(**kw)
def kuwahara(**kw): return Kuwahara(**kw)
def edge_detect(**kw): return EdgeDetect(**kw)
def median_blur(**kw): return MedianBlur(**kw)
def color_ramp(**kw): return ColorRamp(**kw)
def math_node(**kw): return MathNode(**kw)


# -- two-image / shape-changing ops (standalone, kind-preserving) -----------
def _two_rows(a, b):
    da, meta = _to_internal(a); db, _ = _to_internal(b)
    if _shape(da)[:2] != _shape(db)[:2]:
        raise ValueError(f"image shapes differ {_shape(da)} vs {_shape(db)}")
    return _rows(da), _rows(db), da, meta


def crop(img, x0=0, y0=0, x1=None, y1=None):
    """Crop to [x0, x1) x [y0, y1) px (Blender Crop node, standalone
    because it changes shape)."""
    data, meta = _to_internal(img); rows = _rows(data)
    h, w, c = _shape(data)
    x1 = w if x1 is None else int(x1); y1 = h if y1 is None else int(y1)
    x0, y0 = int(x0), int(y0)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"crop ({x0},{y0})-({x1},{y1}) outside {w}x{h}")
    return _from_internal(_unrows(
        [[list(px) for px in row[x0:x1]] for row in rows[y0:y1]], data),
        meta, clamp=False)


def resize(img, width, height, method="bilinear"):
    """Resize to width x height (bilinear | nearest), kind-preserving."""
    if int(width) < 1 or int(height) < 1 or method not in ("bilinear",
                                                           "nearest"):
        raise ValueError("resize needs width/height >= 1, bilinear|nearest")
    data, meta = _to_internal(img)
    h, w, c = _shape(data); width, height = int(width), int(height)
    if np is not None and isinstance(data, np.ndarray) \
            and width * height * c >= _RUST_IMAGE_MIN_ELEMENTS:
        ra = _rust_image()
        if ra is not None:
            out = ra.image_resize(data, width, height, method)
            if out is not None:
                return _from_internal(out, meta, clamp=False)
    rows = _rows(data)
    out = []
    for y in range(height):
        sy = (y + 0.5) * h / height - 0.5
        row = []
        for x in range(width):
            sx = (x + 0.5) * w / width - 0.5
            if method == "nearest":
                row.append(list(rows[min(max(round(sy), 0), h - 1)][
                    min(max(round(sx), 0), w - 1)]))
            else:
                row.append(_sample_rows(rows, sx, sy))
        out.append(row)
    return _from_internal(_unrows(out, data), meta, clamp=False)


def z_combine(img_a, depth_a, img_b, depth_b):
    """Blender Z Combine: per-pixel nearer-depth image wins.
    depth: HxW nested lists or numpy arrays (smaller = nearer)."""
    ra, rb, da, meta = _two_rows(img_a, img_b)
    h, w, c = _shape(da)

    def depth_rows(d):
        if np is not None and isinstance(d, np.ndarray):
            return d.astype("float64").tolist()
        return [[float(v) for v in row] for row in d]
    za, zb = depth_rows(depth_a), depth_rows(depth_b)
    if len(za) != h or len(za[0]) != w or len(zb) != h or len(zb[0]) != w:
        raise ValueError("z_combine depths must match image HxW")
    out = [[list(ra[y][x]) if za[y][x] <= zb[y][x] else list(rb[y][x])
            for x in range(w)] for y in range(h)]
    return _from_internal(_unrows(out, da), meta, clamp=False)


def id_mask(object_id, ids):
    """Blender ID Mask: HxWx4 white RGBA, alpha 1 where id in ``ids``.
    Returns nested lists (feed to masked()/alpha_over())."""
    wanted = {int(i) for i in (ids if isinstance(ids, (list, tuple, set))
                               else [ids])}
    if np is not None and isinstance(object_id, np.ndarray):
        rows = object_id.tolist()
    else:
        rows = object_id
    return [[[1.0, 1.0, 1.0, 1.0 if int(v) in wanted else 0.0]
             for v in row] for row in rows]


def box_mask(width, height, x=0.5, y=0.5, w=0.5, h=0.5, feather=0.0):
    """Blender Box Mask generator: HxWx4 white, alpha = box (normalised
    centre/size), optional feather in normalised units."""
    return _mask_gen(width, height, x, y, w, h, feather, ellipse=False)


def ellipse_mask(width, height, x=0.5, y=0.5, w=0.5, h=0.5, feather=0.0):
    """Blender Ellipse Mask generator (see box_mask)."""
    return _mask_gen(width, height, x, y, w, h, feather, ellipse=True)


def _mask_gen(width, height, x, y, w, h, feather, ellipse):
    if int(width) < 1 or int(height) < 1 or w <= 0 or h <= 0:
        raise ValueError("mask width/height >= 1 and w/h > 0")
    out = []
    for yy in range(int(height)):
        row = []
        for xx in range(int(width)):
            u = (xx + 0.5) / width; v = (yy + 0.5) / height
            du, dv = abs(u - x) / (w / 2), abs(v - y) / (h / 2)
            d = math.hypot(du, dv) if ellipse else max(du, dv)
            if feather > 0:
                a = min(max((1.0 - d) / feather + 0.5, 0.0), 1.0)
            else:
                a = 1.0 if d <= 1.0 else 0.0
            row.append([1.0, 1.0, 1.0, a])
        out.append(row)
    return out


def uv_warp(img, uv):
    """Blender Map UV: resample img at uv image coords (HxWx2+ 0..1,
    v=0 at bottom as in render passes). uv: lists or numpy array."""
    data, meta = _to_internal(img); rows = _rows(data)
    h, w, c = _shape(data)
    if np is not None and isinstance(uv, np.ndarray):
        uv_rows = uv.astype("float64").tolist()
    else:
        uv_rows = uv
    if len(uv_rows) != h or len(uv_rows[0]) != w:
        raise ValueError("uv_warp uv must match image HxW")
    out = [[_sample_rows(rows, uv_rows[y][x][0] * w - 0.5,
                         (1.0 - uv_rows[y][x][1]) * h - 0.5)
            for x in range(w)] for y in range(h)]
    return _from_internal(_unrows(out, data), meta, clamp=False)


def displace(img, vector, scale=10.0):
    """Blender Displace: offset sampling by vector image XY * scale px.
    vector: HxWx2+ lists/array, values around 0 (0.5 = no offset if
    ``scale`` applied to (v-0.5)*2 -- pass centred data with scale px)."""
    data, meta = _to_internal(img); rows = _rows(data)
    h, w, c = _shape(data)
    if np is not None and isinstance(vector, np.ndarray):
        vrows = vector.astype("float64").tolist()
    else:
        vrows = vector
    if len(vrows) != h or len(vrows[0]) != w:
        raise ValueError("displace vector must match image HxW")
    out = [[_sample_rows(rows, x + vrows[y][x][0] * scale,
                         y - vrows[y][x][1] * scale)
            for x in range(w)] for y in range(h)]
    return _from_internal(_unrows(out, data), meta, clamp=False)


def vector_blur(img, vector, samples=8, scale=1.0):
    """Blender Vector Blur: smear along motion vector pass
    (HxWx4 prev_dx,prev_dy,next_dx,next_dy px, or HxWx2 dx,dy)."""
    if int(samples) < 2:
        raise ValueError("vector_blur samples must be >= 2")
    data, meta = _to_internal(img); rows = _rows(data)
    h, w, c = _shape(data)
    if np is not None and isinstance(vector, np.ndarray):
        vrows = vector.astype("float64").tolist()
    else:
        vrows = vector
    if len(vrows) != h or len(vrows[0]) != w:
        raise ValueError("vector_blur vector must match image HxW")
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            v = vrows[y][x]
            if len(v) >= 4:
                dx0, dy0, dx1, dy1 = v[0], v[1], v[2], v[3]
            else:
                dx0, dy0, dx1, dy1 = -v[0] / 2, -v[1] / 2, v[0] / 2, v[1] / 2
            acc = [0.0] * c
            for s in range(int(samples)):
                t = s / (int(samples) - 1)  # 0=prev pos, 1=next pos
                # prev pos = cur - prev_delta? passes: prev = cur - prev_px
                # so prev_px = cur - prev; next_px = cur + next.
                ox = (-dx0) * (1 - t) + dx1 * t
                oy = (-dy0) * (1 - t) + dy1 * t
                px = _sample_rows(rows, x + ox * scale, y + oy * scale)
                for i in range(c):
                    acc[i] += px[i]
            row.append([v2 / int(samples) for v2 in acc])
        out.append(row)
    return _from_internal(_unrows(out, data), meta, clamp=False)


_NODE_TYPES.update({
    "lens_distortion": LensDistortion, "flip": Flip,
    "corner_pin": CornerPin, "bilateral_blur": BilateralBlur,
    "directional_blur": DirectionalBlur, "pixelate": Pixelate,
    "kuwahara": Kuwahara, "edge_detect": EdgeDetect,
    "median_blur": MedianBlur, "color_ramp": ColorRamp, "math": MathNode,
})
for _name, _cls in [("lens_distortion", LensDistortion), ("flip", Flip),
                    ("corner_pin", CornerPin),
                    ("bilateral_blur", BilateralBlur),
                    ("directional_blur", DirectionalBlur),
                    ("pixelate", Pixelate), ("kuwahara", Kuwahara),
                    ("edge_detect", EdgeDetect),
                    ("median_blur", MedianBlur),
                    ("color_ramp", ColorRamp), ("math_node", MathNode)]:
    setattr(Pipeline, _name,
            (lambda cls: lambda self, **kw: self.add(cls(**kw)))(_cls))
del _name, _cls


def breadth_selftest():
    """Deterministic proof: every breadth node/op on a synthetic frame."""
    img = [[[x / 31, y / 23, 0.5] for x in range(32)] for y in range(24)]
    img[12][16] = [5.0, 5.0, 5.0]  # firefly
    checks = {}
    checks["dict_specs"] = all(
        comp(img, [{"type": t}]) is not None for t in
        ("lens_distortion", "flip", "corner_pin", "bilateral_blur",
         "directional_blur", "pixelate", "kuwahara", "edge_detect",
         "median_blur", "color_ramp", "math"))
    checks["flip"] = comp(img, [flip()])[0][0] == img[0][-1]
    checks["identity_warps"] = bool(
        abs(comp(img, [lens_distortion()])[5][5][0] - img[5][5][0]) < 1e-9
        and abs(comp(img, [corner_pin()])[5][5][1] - img[5][5][1]) < 1e-6)
    checks["median_kills_firefly"] = \
        comp(img, [median_blur()])[12][16][0] < 1.0
    checks["pixelate"] = comp(img, [pixelate(size=8)])[0][0] == \
        comp(img, [pixelate(size=8)])[7][7]
    checks["edge"] = comp(img, [edge_detect()])[12][15][0] > 0.5
    ramp = comp(img, [color_ramp(stops=((0, (0, 0, 0)), (1, (1, 0, 0))))])
    checks["ramp_math"] = bool(ramp[0][31][1] == 0 and ramp[0][31][0] > 0
                               and comp(img, [math_node(op="multiply",
                                                        value=2)])[0][31][0]
                               == 2.0)
    checks["crop_resize"] = bool(len(crop(img, 4, 4, 20, 12)) == 8
                                 and len(resize(img, 16, 12)) == 12
                                 and len(resize(img, 16, 12)[0]) == 16)
    red = [[[1.0, 0, 0]] * 32 for _ in range(24)]
    zc = z_combine(img, [[1.0] * 32] * 24, red, [[2.0] * 32] * 24)
    checks["z_id_masks"] = bool(zc[0][0] == img[0][0]
                                and id_mask([[0, 3]], 3)[0][1][3] == 1.0
                                and box_mask(32, 24)[12][16][3] == 1.0
                                and ellipse_mask(32, 24)[0][0][3] == 0.0)
    uv = [[[(x + 0.5) / 32, 1 - (y + 0.5) / 24] for x in range(32)]
          for y in range(24)]
    zero_vec = [[[0.0, 0.0, 0.0, 0.0]] * 32 for _ in range(24)]
    checks["uv_displace_vector"] = bool(
        abs(uv_warp(img, uv)[5][5][0] - img[5][5][0]) < 0.05
        and displace(img, zero_vec)[5][5] == img[5][5]
        and abs(vector_blur(img, zero_vec)[5][5][0] - img[5][5][0]) < 1e-12)
    checks["pipeline"] = Pipeline().flip().pixelate(size=4)(img) is not None
    assert all(checks.values()), checks
    return {"module": "compositor", "checks": checks,
            "node_types": sorted(_NODE_TYPES)}


__all__ += ["LensDistortion", "Flip", "CornerPin", "BilateralBlur",
            "DirectionalBlur", "Pixelate", "Kuwahara", "EdgeDetect",
            "MedianBlur", "ColorRamp", "MathNode", "lens_distortion",
            "flip", "corner_pin", "bilateral_blur", "directional_blur",
            "pixelate", "kuwahara", "edge_detect", "median_blur",
            "color_ramp", "math_node", "crop", "resize", "z_combine",
            "id_mask", "box_mask", "ellipse_mask", "uv_warp", "displace",
            "vector_blur", "breadth_selftest"]
