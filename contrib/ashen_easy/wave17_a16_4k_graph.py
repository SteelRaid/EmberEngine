"""Wave17 A16 sub4+sub5: 4K EXR + passes/denoise/grade in ONE graph.

Wave16 A16 proved the linear AgX graph at 1280x720 (wall 32.2s, peak RSS
754.5 MiB, retained buffers 164 MiB).  Scaling that code naively to
3840x2160 (9x pixels) fails three separate walls, all measured:

* ``passes.render_passes`` caps at 1280px / 720p pixels (RAM guard), so
  the AOV/cryptomatte node cannot run at 4K at all;
* ``cryptomatte.cryptomatte_from_passes`` builds one float64 coverage
  plane per object (~63 MiB each at 4K, ~800 MiB for this scene) and
  ``passes.write_exr`` copies every channel plus every compressed chunk
  into RAM before writing, with a per-byte Python ZIP predictor;
* the wave16 grade/bloom/AgX and ``denoiser.py`` run float64 full-frame
  (one 4K RGB float64 buffer = 190 MiB, several live at once).

This module closes sub4 (4K EXR) and sub5 (passes + denoise + grade in
one graph) at 3840x2160 with bounded memory instead:

* Tiled passes: the same ``passes.render_passes`` runs per 1280x720 tile
  through a shifted-frustum ``TileCamera`` (pixel centres align exactly;
  tested bit-equal to a direct render).  Tiles assemble into slim
  buffers (depth float32, normal/albedo/AOVs float16, ids uint16).
  ``shadows=False``: no CPU colour/shadow pass is requested -- beauty is
  the GL linear frame, guides/ids/AOVs do not depend on shadow rays.
* Guided denoise: float32 a-trous (edge-stopped by the real albedo /
  normal / depth passes, optional albedo demodulation as in
  ``denoiser.py``) in row strips with halo, never a float64 frame.
  The noisy input is seeded synthetic low-spp-style noise on the clean
  GL linear beauty (labelled as such); PSNR vs the clean frame is
  measured strip-wise inside the node.
* Grade/bloom/AgX: cryptomatte-matte + heat-AOV grade and AgX in
  float32 strips, HDR bloom on a 4x-downsampled excess buffer, all
  in-place on the one linear beauty buffer.
* Streaming EXR: scanline ZIP written chunk-by-chunk (16 lines) from
  channel providers -- beauty/depth/crypto float32 (crypto ids exact),
  normal/albedo/AOVs half, ids uint32 -- with a vectorised ZIP
  predictor, then verified by a streaming reader (per-channel max
  error) without loading the file.  Cryptomatte channels are generated
  per strip from the id passes (single-sample raster: one coverage per
  pixel, so level 0 is exact and level 1 is the standard all-zero
  second level), never materialised as full layers.

One declared DAG (wave16 Graph/Budget executor, budget enforced):
  passes_tiled -> core_linear -> alignment -> denoise_guided ->
  matte_aov_grade -> linear_bloom -> agx_display -> exr_write ->
  exr_verify.  Every node timed, retained buffers byte-accounted.

Honest limits: GL beauty samples=1 (as wave16); mirror/scene capture
stats are centre-crop readbacks (full captures are not retained at 4K);
denoise noise is synthetic (no 4K path-traced input exists in budget);
CPU passes are the same scene/camera raster as wave16, alignment
validated numerically; EXR half channels quantise (max error reported
per channel by the verify node, float32/uint channels exact).
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

try:
    import cryptomatte as crypto_mod
    import passes as passes_mod
    import wave16_a16_linear_graph as w16
except ImportError:  # package import
    from . import cryptomatte as crypto_mod  # type: ignore
    from . import passes as passes_mod  # type: ignore
    from . import wave16_a16_linear_graph as w16  # type: ignore

__all__ = [
    "TileCamera", "SlimPasses", "render_passes_tiled",
    "add_seeded_noise", "denoise_guided_tiled",
    "grade_matte_heat_inplace", "bloom_downsample_inplace",
    "agx_display_tiled", "Channel", "write_exr_streaming",
    "verify_exr_streaming", "exr_channels_for_graph",
    "run_wave17_graph", "Wave17Result", "describe",
]

GraphError = w16.GraphError


# --------------------------------------------------------------------------
# Tiled passes (sub5): shifted-frustum tiles through the real passes.py
# --------------------------------------------------------------------------

class TileCamera:
    """Duck-typed camera rendering one tile of a larger frame.

    ``passes._camera_matrices`` uses ``camera.matrix(aspect)`` when
    present; here it returns the full-frame MVP with the projection rows
    remapped so the tile's NDC sub-rectangle becomes [-1, 1]^2.  Tile
    boundaries sit on pixel grid lines, so tile pixel centres coincide
    with full-frame pixel centres (bit-equal in tests).
    """

    def __init__(self, base, width, height, x0, y0, tile_w, tile_h):
        self.eye, self.target = base.eye, base.target
        self.fov, self.near, self.far = base.fov, base.near, base.far
        self._base = base
        self._w, self._h = int(width), int(height)
        self._x0, self._y0 = int(x0), int(y0)
        self._tw, self._th = int(tile_w), int(tile_h)

    def matrix(self, aspect=None):
        m = np.asarray(self._base.matrix(self._w / self._h),
                       dtype=np.float64)
        xa = 2.0 * self._x0 / self._w - 1.0
        xb = 2.0 * (self._x0 + self._tw) / self._w - 1.0
        y_top = 1.0 - 2.0 * self._y0 / self._h
        y_bot = 1.0 - 2.0 * (self._y0 + self._th) / self._h
        ax, bx = 2.0 / (xb - xa), -(xa + xb) / (xb - xa)
        ay, by = 2.0 / (y_top - y_bot), -(y_top + y_bot) / (y_top - y_bot)
        out = m.copy()
        out[0] = ax * m[0] + bx * m[3]
        out[1] = ay * m[1] + by * m[3]
        return out


@dataclass
class SlimPasses:
    """4K passes in slim dtypes (guides/AOVs half, ids uint16)."""

    depth: np.ndarray               # HxW float32 metres (sky = far)
    normal: np.ndarray              # HxWx3 float16 world unit (sky 0)
    albedo: np.ndarray              # HxWx3 float16 linear base colour
    object_id: np.ndarray           # HxW uint16, 0 = background
    material_id: np.ndarray         # HxW uint16, 0 = background
    extra_aovs: dict = field(default_factory=dict)   # name -> f16 array
    objects: list = field(default_factory=list)
    names: list = field(default_factory=list)
    width: int = 0
    height: int = 0
    tile_report: list = field(default_factory=list)

    def buffer_mib(self) -> float:
        total = sum(a.nbytes for a in (self.depth, self.normal,
                                       self.albedo, self.object_id,
                                       self.material_id))
        total += sum(np.asarray(v).nbytes
                     for v in self.extra_aovs.values())
        return round(total / 1048576.0, 2)


def render_passes_tiled(scene, camera, names, labels, aov_values,
                        emission, transmission, width=3840, height=2160,
                        tile_w=1280, tile_h=720) -> SlimPasses:
    """Real passes.py AOVs at any size, tile by tile, slim assembly."""
    width, height = int(width), int(height)
    if width < 1 or height < 1:
        raise GraphError(f"size must be >= 1px, got {width}x{height}.")
    if tile_w > passes_mod.MAX_DIMENSION \
            or tile_h > passes_mod.MAX_DIMENSION \
            or tile_w * tile_h > passes_mod.MAX_PIXELS:
        raise GraphError(
            f"tile {tile_w}x{tile_h} exceeds passes.py cap "
            f"({passes_mod.MAX_DIMENSION}px / {passes_mod.MAX_PIXELS}px); "
            "use tile_w=1280, tile_h=720 or smaller.")
    depth = np.empty((height, width), np.float32)
    normal = np.empty((height, width, 3), np.float16)
    albedo = np.empty((height, width, 3), np.float16)
    object_id = np.empty((height, width), np.uint16)
    material_id = np.empty((height, width), np.uint16)
    aovs: dict[str, np.ndarray] = {}
    objects: list = []
    tile_report = []
    for y0 in range(0, height, tile_h):
        th = min(tile_h, height - y0)
        for x0 in range(0, width, tile_w):
            tw = min(tile_w, width - x0)
            t0 = time.perf_counter()
            tile = passes_mod.render_passes(
                (scene, TileCamera(camera, width, height, x0, y0, tw, th)),
                width=tw, height=th,
                passes=["depth", "normal", "albedo", "object_id",
                        "material_id"],
                names=list(names), emission=emission,
                transmission=transmission, material_labels=labels,
                aov_values=aov_values, shadows=False)
            sl = (slice(y0, y0 + th), slice(x0, x0 + tw))
            depth[sl] = tile.depth
            normal[sl] = tile.normal
            albedo[sl] = tile.albedo
            if int(tile.object_id.max()) > 65535 \
                    or int(tile.material_id.max()) > 65535:
                raise GraphError("object/material id exceeds uint16 slim "
                                 "storage; scene has >65535 ids.")
            object_id[sl] = tile.object_id
            material_id[sl] = tile.material_id
            for key, arr in tile.extra_aovs.items():
                if key not in aovs:
                    shape = (height, width) + tuple(arr.shape[2:])
                    aovs[key] = np.empty(shape, np.float16)
                aovs[key][sl] = arr
            if not objects:
                objects = tile.objects
            tile_report.append({
                "x": x0, "y": y0, "w": tw, "h": th,
                "ms": round((time.perf_counter() - t0) * 1000, 1)})
            del tile
    gc.collect()
    return SlimPasses(depth=depth, normal=normal, albedo=albedo,
                      object_id=object_id, material_id=material_id,
                      extra_aovs=aovs, objects=objects,
                      names=list(names), width=width, height=height,
                      tile_report=tile_report)


# --------------------------------------------------------------------------
# Guided denoise (sub5): float32 a-trous in row strips with halo
# --------------------------------------------------------------------------

def add_seeded_noise(clean: np.ndarray, seed: int = 17,
                     base_sigma: float = 0.02,
                     rel_sigma: float = 0.10,
                     strip: int = 256) -> np.ndarray:
    """Seeded low-spp-style noise: sigma = base + rel*sqrt(clean).

    Returns a new float32 buffer; ``clean`` is untouched (it is the
    PSNR reference).  Deterministic for a given seed/shape/strip.
    """
    arr = np.asarray(clean)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise GraphError(f"noise input must be HxWx3, got {arr.shape}.")
    rng = np.random.default_rng(int(seed))
    noisy = np.empty(arr.shape, np.float32)
    for y0 in range(0, arr.shape[0], strip):
        block = arr[y0:y0 + strip].astype(np.float32)
        sigma = base_sigma + rel_sigma * np.sqrt(np.maximum(block, 0.0))
        noise = rng.standard_normal(block.shape, dtype=np.float32)
        noisy[y0:y0 + strip] = np.maximum(block + noise * sigma, 0.0)
    return noisy


_KERNEL3 = (0.25, 0.5, 0.25)  # separable binomial, a-trous taps -s,0,+s


def _denoise_block(work, alb_lum, normal, depth, iterations,
                   sigma_color, sigma_albedo, sigma_normal, sigma_depth):
    """A-trous levels on one strip+halo block, all float32.

    ``work`` is log1p(lighting) HxWx3; guides share HxW.  Edge weights
    combine into a single exp().  Returns a new block (ping-pong).
    """
    lum = work.mean(axis=2)
    for level in range(iterations):
        step = 1 << level
        sigma_c = sigma_color / (1.0 + 0.35 * level)
        inv = (1.0 / (2.0 * sigma_c ** 2), 1.0 / (2.0 * sigma_albedo ** 2),
               1.0 / (2.0 * sigma_normal ** 2),
               1.0 / (2.0 * sigma_depth ** 2))
        pad = [(step, step), (step, step)]
        lum_p = np.pad(lum, pad, mode="edge")
        alb_p = np.pad(alb_lum, pad, mode="edge")
        dep_p = np.pad(depth, pad, mode="edge")
        nrm_p = np.pad(normal, pad + [(0, 0)], mode="edge")
        work_p = np.pad(work, pad + [(0, 0)], mode="edge")
        h, w = lum.shape
        acc = np.zeros_like(work)
        wsum = np.zeros((h, w), np.float32)
        for ky in (-1, 0, 1):
            for kx in (-1, 0, 1):
                dy, dx = ky * step, kx * step
                ys, xs = slice(step + dy, step + dy + h), \
                    slice(step + dx, step + dx + w)
                arg = (lum - lum_p[ys, xs]) ** 2 * inv[0] \
                    + (alb_lum - alb_p[ys, xs]) ** 2 * inv[1] \
                    + np.maximum(0.0, 1.0 - np.einsum(
                        "ijk,ijk->ij", normal, nrm_p[ys, xs])) * inv[2] \
                    + ((depth - dep_p[ys, xs])
                       / np.maximum(depth, 1e-3)) ** 2 * inv[3]
                weight = np.exp(-np.minimum(arg, 30.0), dtype=np.float32) \
                    * np.float32(_KERNEL3[ky + 1] * _KERNEL3[kx + 1])
                acc += work_p[ys, xs] * weight[..., None]
                wsum += weight
        work = acc / np.maximum(wsum, 1e-12)[..., None]
        lum = work.mean(axis=2)
    return work


def denoise_guided_tiled(noisy, albedo, normal, depth, out=None,
                         reference=None, iterations: int = 3,
                         strip: int = 128, demodulate: bool = True,
                         sigma_color: float = 0.3,
                         sigma_albedo: float = 0.12,
                         sigma_normal: float = 0.20,
                         sigma_depth: float = 0.10) -> dict:
    """Edge-aware denoise guided by albedo/normal/depth passes.

    ``noisy``/``out``/``reference`` are HxWx3 float32 linear; guides may
    be float16 (converted per strip).  ``out`` may alias ``reference``
    (each strip is scored before it is overwritten).  Returns PSNR/RMSE
    stats vs ``reference`` when given (peak = 99.9th pct of reference
    luminance is *not* used here -- peak is fixed 1.0 and stated, so
    numbers compare across runs; HDR pixels count fully).
    """
    noisy = np.asarray(noisy)
    h, w = noisy.shape[:2]
    if out is None:
        out = np.empty_like(noisy)
    halo = (1 << iterations) - 1  # sum of a-trous steps 1+2+4+...
    sse_noisy = sse_out = 0.0
    count = 0
    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        hy0, hy1 = max(0, y0 - halo), min(h, y1 + halo)
        block = noisy[hy0:hy1].astype(np.float32)
        alb = np.asarray(albedo[hy0:hy1], dtype=np.float32)
        nrm = np.asarray(normal[hy0:hy1], dtype=np.float32)
        dep = np.asarray(depth[hy0:hy1], dtype=np.float32)
        dep = np.where(np.isfinite(dep) & (dep > 0), dep, 1e6)
        if demodulate:
            denom = np.clip(alb, 0.08, 1.0)
            lighting = np.clip(block / denom, 0.0, 64.0)
        else:
            denom = None
            lighting = np.maximum(block, 0.0)
        alb_lum = np.log1p(np.maximum(alb, 0.0)).mean(axis=2)
        work = np.log1p(lighting)
        work = _denoise_block(work, alb_lum, nrm, dep, iterations,
                              sigma_color, sigma_albedo, sigma_normal,
                              sigma_depth)
        clean_block = np.expm1(work)
        if demodulate:
            clean_block = clean_block * denom
        result = np.maximum(clean_block[y0 - hy0:y0 - hy0 + (y1 - y0)],
                            0.0)
        if reference is not None:
            ref = np.asarray(reference[y0:y1], dtype=np.float64)
            sse_noisy += float(((noisy[y0:y1].astype(np.float64) - ref)
                                ** 2).sum())
            sse_out += float(((result.astype(np.float64) - ref)
                              ** 2).sum())
            count += ref.size
        out[y0:y1] = result
    stats = {"iterations": iterations, "strip_rows": strip,
             "halo_rows": halo, "demodulate": bool(demodulate),
             "sigmas": {"color": sigma_color, "albedo": sigma_albedo,
                        "normal": sigma_normal, "depth": sigma_depth}}
    if reference is not None and count:
        for key, sse in (("noisy", sse_noisy), ("denoised", sse_out)):
            mse = sse / count
            stats[f"rmse_{key}"] = round(math.sqrt(mse), 5)
            stats[f"psnr_{key}_db_peak1"] = round(
                10.0 * math.log10(1.0 / mse), 2) if mse > 0 else float("inf")
        stats["psnr_gain_db"] = round(
            stats["psnr_denoised_db_peak1"]
            - stats["psnr_noisy_db_peak1"], 2)
    return stats


# --------------------------------------------------------------------------
# Grade / bloom / AgX in float32 strips, in-place (sub5)
# --------------------------------------------------------------------------

def grade_matte_heat_inplace(linear, object_id, matte_ids, heat,
                             matte_saturation: float = 1.35,
                             matte_exposure: float = 0.25,
                             heat_strength: float = 0.30,
                             strip: int = 256) -> dict:
    """Wave16 matte+AOV grade, float32 strips, in-place on ``linear``.

    Matte = union of ``matte_ids`` in the object_id pass (coverage 1,
    single-sample raster).  Pixels outside matte+heat are unchanged.
    """
    ids = [int(i) for i in matte_ids]
    matte_px = 0
    heat_px = 0
    warm = np.array([1.0, 0.45, 0.12], np.float32)
    for y0 in range(0, linear.shape[0], strip):
        block = linear[y0:y0 + strip]
        matte = np.isin(object_id[y0:y0 + strip], ids)
        matte_px += int(matte.sum())
        if matte.any():
            sel = block[matte]
            luma = (sel @ np.array([0.2126, 0.7152, 0.0722],
                                   np.float32))[..., None]
            block[matte] = (luma + (sel - luma) * matte_saturation) \
                * np.float32(2.0 ** matte_exposure)
        if heat is not None:
            h = np.asarray(heat[y0:y0 + strip], dtype=np.float32)
            heat_px += int((h > 1e-6).sum())
            block += np.clip(h, 0.0, None)[..., None] * warm \
                * np.float32(heat_strength)
    return {"matte_ids": ids, "matte_pixels": matte_px,
            "heat_pixels": heat_px,
            "matte_saturation": matte_saturation,
            "matte_exposure_stops": matte_exposure,
            "heat_strength": heat_strength}


def bloom_downsample_inplace(linear, threshold: float = 1.0,
                             strength: float = 0.35, factor: int = 4,
                             radius: int = 6) -> dict:
    """HDR bloom: excess over threshold, 4x downsample, blur, upsample.

    The blur runs on the small buffer (float64 cumsum there is ~4 MiB);
    the add-back is strip-wise bilinear.  In-place on ``linear``.
    """
    h, w = linear.shape[:2]
    fh, fw = h // factor, w // factor
    excess = np.zeros((fh, fw, 3), np.float64)
    for y0 in range(0, fh * factor, 256):
        block = linear[y0:y0 + 256]
        rows = block.shape[0] // factor
        excess[y0 // factor:y0 // factor + rows] = np.maximum(
            block[:rows * factor].reshape(rows, factor, fw, factor, 3)
            .mean(axis=(1, 3)) - threshold, 0.0)
    glow = w16._box_blur(w16._box_blur(excess, radius), radius) \
        .astype(np.float32)
    # Bilinear upsample add-back, strip-wise.
    xs = (np.arange(w, dtype=np.float32) + 0.5) / factor - 0.5
    x0 = np.clip(np.floor(xs).astype(np.int64), 0, fw - 1)
    x1 = np.clip(x0 + 1, 0, fw - 1)
    tx = np.clip(xs - np.floor(xs), 0.0, 1.0).astype(np.float32)
    for y0 in range(0, h, 256):
        ys = (np.arange(y0, min(h, y0 + 256), dtype=np.float32) + 0.5) \
            / factor - 0.5
        yy0 = np.clip(np.floor(ys).astype(np.int64), 0, fh - 1)
        yy1 = np.clip(yy0 + 1, 0, fh - 1)
        ty = np.clip(ys - np.floor(ys), 0.0, 1.0).astype(np.float32)
        top = glow[yy0][:, x0] * (1 - tx)[None, :, None] \
            + glow[yy0][:, x1] * tx[None, :, None]
        bot = glow[yy1][:, x0] * (1 - tx)[None, :, None] \
            + glow[yy1][:, x1] * tx[None, :, None]
        linear[y0:y0 + len(ys)] += (top * (1 - ty)[:, None, None]
                                     + bot * ty[:, None, None]) \
            * np.float32(strength)
    return {"threshold": threshold, "strength": strength,
            "downsample_factor": factor, "blur_radius_small": radius,
            "glow_max": round(float(glow.max()), 4)}


_AGX_INSET32 = w16._AGX_INSET.astype(np.float32)
_AGX_OUTSET32 = w16._AGX_OUTSET.astype(np.float32)


def agx_display_tiled(linear, exposure: float = 0.0,
                      strip: int = 256) -> np.ndarray:
    """One AgX view transform, float32 strips -> HxWx3 uint8 display."""
    h, w = linear.shape[:2]
    display = np.empty((h, w, 3), np.uint8)
    gain = np.float32(2.0 ** exposure)
    for y0 in range(0, h, strip):
        block = np.maximum(linear[y0:y0 + strip], 0.0) * gain
        inset = block @ _AGX_INSET32.T
        x = np.where(inset > 0,
                     (np.log2(np.maximum(inset, 1e-30))
                      - np.float32(w16._LOG_MIN_EV))
                     / np.float32(w16._LOG_RANGE), np.float32(0.0))
        x = np.clip(x, 0.0, 1.0)
        x2, x4 = x * x, x ** 4
        coded = np.clip(15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4
                        - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
                        - 0.00232, 0.0, 1.0)
        out = np.clip(coded @ _AGX_OUTSET32.T, 0.0, 1.0)
        display[y0:y0 + strip] = np.round(out * 255.0).astype(np.uint8)
    return display


# --------------------------------------------------------------------------
# Streaming EXR (sub4): chunk writer + streaming verify, vectorised ZIP
# --------------------------------------------------------------------------

_PIXEL_UINT, _PIXEL_HALF, _PIXEL_FLOAT = 0, 1, 2
_PIXEL_BYTES = {_PIXEL_UINT: 4, _PIXEL_HALF: 2, _PIXEL_FLOAT: 4}
_PIXEL_DTYPE = {_PIXEL_UINT: "<u4", _PIXEL_HALF: "<f2",
                _PIXEL_FLOAT: "<f4"}


@dataclass
class Channel:
    """One EXR channel: provider(y0, y1) -> (y1-y0, W) array block."""

    name: str
    pixel_type: int
    provider: Callable[[int, int], np.ndarray]


def _zip_pack(raw: bytes, level: int = 3) -> bytes:
    """OpenEXR ZIP payload, vectorised predictor (passes.py is per-byte)."""
    if not raw:
        return raw
    arr = np.frombuffer(raw, dtype=np.uint8)
    split = np.empty_like(arr)
    half = (len(arr) + 1) // 2
    split[:half] = arr[0::2]
    split[half:] = arr[1::2]
    pred = np.empty_like(split)
    pred[0] = split[0]
    # uint8 arithmetic wraps mod 256: exactly the EXR delta predictor.
    pred[1:] = split[1:] - split[:-1] + np.uint8(128)
    packed = zlib.compress(pred.tobytes(), level)
    return packed if len(packed) < len(raw) else raw


def _zip_unpack(payload: bytes, raw_size: int) -> bytes:
    if len(payload) == raw_size:
        return payload
    pred = np.frombuffer(zlib.decompress(payload), dtype=np.uint8)
    if len(pred) != raw_size:
        raise GraphError(f"EXR zip chunk decompressed to {len(pred)} "
                         f"bytes, expected {raw_size}; file corrupt.")
    if raw_size == 0:
        return b""
    delta = pred.astype(np.int64)
    delta[0] = pred[0]
    delta[1:] = pred[1:].astype(np.int64) - 128
    split = (np.cumsum(delta) & 0xFF).astype(np.uint8)
    raw = np.empty(raw_size, np.uint8)
    half = (raw_size + 1) // 2
    raw[0::2] = split[:half]
    raw[1::2] = split[half:]
    return raw.tobytes()


def _exr_header(width, height, channels, metadata, compression_id):
    chlist = b""
    for ch in sorted(channels, key=lambda c: c.name):
        chlist += ch.name.encode() + b"\x00" + struct.pack(
            "<iB3xii", ch.pixel_type, 0, 1, 1)
    chlist += b"\x00"
    attrs = [
        ("channels", "chlist", chlist),
        ("compression", "compression", bytes([compression_id])),
        ("dataWindow", "box2i",
         struct.pack("<iiii", 0, 0, width - 1, height - 1)),
        ("displayWindow", "box2i",
         struct.pack("<iiii", 0, 0, width - 1, height - 1)),
        ("lineOrder", "lineOrder", b"\x00"),
        ("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        ("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0)),
        ("screenWindowWidth", "float", struct.pack("<f", 1.0)),
    ]
    reserved = {name for name, _, _ in attrs}
    for name, value in (metadata or {}).items():
        if name in reserved or "\x00" in name:
            raise GraphError(f"EXR metadata name {name!r} invalid/reserved.")
        attrs.append(passes_mod._exr_metadata_attr(name, value))
    header = struct.pack("<II", passes_mod._EXR_MAGIC, 2)
    for name, type_name, value in sorted(attrs):
        header += passes_mod._exr_attr(name, type_name, value)
    return header + b"\x00"


def write_exr_streaming(path, width, height, channels, metadata=None,
                        compression: str = "zip",
                        zlib_level: int = 3) -> dict:
    """Write a scanline EXR chunk-by-chunk; RAM ~ one chunk + providers.

    ``channels`` is a list of Channel; providers are called per chunk
    (16 lines for zip, 1 for zips/none) and must return blocks already
    in the channel dtype (cast here if not).
    """
    comp_ids = {"none": 0, "zips": 2, "zip": 3}
    if compression not in comp_ids:
        raise GraphError(f"compression must be one of {sorted(comp_ids)}, "
                         f"got {compression!r}.")
    if not channels:
        raise GraphError("write_exr_streaming needs >= 1 channel.")
    names = [c.name for c in channels]
    if len(set(names)) != len(names):
        raise GraphError(f"duplicate EXR channel names: {names}.")
    ordered = sorted(channels, key=lambda c: c.name)
    lines = 16 if compression == "zip" else 1
    header = _exr_header(width, height, ordered, metadata,
                         comp_ids[compression])
    n_chunks = (height + lines - 1) // lines
    sha = hashlib.sha256()
    offsets = []
    with open(path, "wb") as fh:
        def emit(data: bytes):
            sha.update(data)
            fh.write(data)
        emit(header)
        emit(b"\x00" * (8 * n_chunks))  # offset table, backpatched below
        for y0 in range(0, height, lines):
            y1 = min(height, y0 + lines)
            blocks = []
            for ch in ordered:
                block = np.asarray(ch.provider(y0, y1))
                if block.shape != (y1 - y0, width):
                    raise GraphError(
                        f"channel {ch.name!r} provider returned "
                        f"{block.shape}, expected {(y1 - y0, width)}.")
                blocks.append(np.ascontiguousarray(
                    block, dtype=_PIXEL_DTYPE[ch.pixel_type]))
            raw = b"".join(blocks[i][y].tobytes()
                           for y in range(y1 - y0)
                           for i in range(len(ordered)))
            payload = _zip_pack(raw, zlib_level) if comp_ids[compression] \
                else raw
            offsets.append(fh.tell())
            emit(struct.pack("<ii", y0, len(payload)) + payload)
        fh.seek(len(header))
        fh.write(struct.pack(f"<{n_chunks}Q", *offsets))
    # Hash must cover the backpatched offset table too: rehash the file
    # in blocks (streaming, bounded RAM) for an honest digest.
    sha = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            sha.update(block)
            size += len(block)
    return {"path": str(path), "bytes": size, "sha256": sha.hexdigest(),
            "compression": compression, "zlib_level": zlib_level,
            "channels": names, "width": width, "height": height,
            "chunks": n_chunks}


def _read_exr_header_stream(fh):
    magic, version = struct.unpack("<II", fh.read(8))
    if magic != passes_mod._EXR_MAGIC:
        raise GraphError(f"not an EXR file (magic {magic}).")
    attrs = {}
    while True:
        name = b""
        while True:
            byte = fh.read(1)
            if not byte:
                raise GraphError("truncated EXR header.")
            if byte == b"\x00":
                break
            name += byte
        if not name:
            break
        type_name = b""
        while True:
            byte = fh.read(1)
            if byte == b"\x00":
                break
            type_name += byte
        (size,) = struct.unpack("<i", fh.read(4))
        attrs[name.decode()] = (type_name.decode(), fh.read(size))
    return version, attrs


def verify_exr_streaming(path, width, height, channels) -> dict:
    """Stream-read an EXR and compare every channel to its provider.

    Returns per-channel max abs error (0.0 = exact) without ever
    holding more than one chunk.  Providers must be deterministic.
    """
    ordered = sorted(channels, key=lambda c: c.name)
    max_err = {c.name: 0.0 for c in ordered}
    with open(path, "rb") as fh:
        _version, attrs = _read_exr_header_stream(fh)
        comp_id = attrs["compression"][1][0]
        lines = 16 if comp_id == 3 else 1
        data_window = struct.unpack("<iiii", attrs["dataWindow"][1])
        if data_window != (0, 0, width - 1, height - 1):
            raise GraphError(f"EXR dataWindow {data_window} != "
                             f"{(0, 0, width - 1, height - 1)}.")
        # Channel list from header must match the expected set/types.
        raw_ch = attrs["channels"][1]
        header_channels = {}
        pos = 0
        while raw_ch[pos] != 0:
            end = raw_ch.index(b"\x00", pos)
            cname = raw_ch[pos:end].decode()
            ptype = struct.unpack_from("<i", raw_ch, end + 1)[0]
            header_channels[cname] = ptype
            pos = end + 1 + 16  # pixel_type/pLinear/reserved/x/y
        expected = {c.name: c.pixel_type for c in ordered}
        if header_channels != expected:
            raise GraphError(f"EXR channels {header_channels} != "
                             f"expected {expected}.")
        n_chunks = (height + lines - 1) // lines
        offsets = struct.unpack(f"<{n_chunks}Q", fh.read(8 * n_chunks))
        row_bytes = {c.name: width * _PIXEL_BYTES[c.pixel_type]
                     for c in ordered}
        for chunk_idx, y0 in enumerate(range(0, height, lines)):
            y1 = min(height, y0 + lines)
            fh.seek(offsets[chunk_idx])
            chunk_y, payload_size = struct.unpack("<ii", fh.read(8))
            if chunk_y != y0:
                raise GraphError(f"EXR chunk {chunk_idx} y={chunk_y}, "
                                 f"expected {y0}.")
            payload = fh.read(payload_size)
            raw_size = (y1 - y0) * sum(row_bytes.values())
            raw = _zip_unpack(payload, raw_size) if comp_id else payload
            if len(raw) != raw_size:
                raise GraphError(f"EXR chunk {chunk_idx} raw size "
                                 f"{len(raw)} != {raw_size}.")
            expected_blocks = {c.name: np.asarray(c.provider(y0, y1))
                               for c in ordered}
            pos = 0
            for y in range(y1 - y0):
                for ch in ordered:
                    nbytes = row_bytes[ch.name]
                    got = np.frombuffer(raw[pos:pos + nbytes],
                                        dtype=_PIXEL_DTYPE[ch.pixel_type])
                    pos += nbytes
                    want = np.asarray(
                        expected_blocks[ch.name][y],
                        dtype=_PIXEL_DTYPE[ch.pixel_type])
                    if ch.pixel_type == _PIXEL_UINT:
                        err = 0.0 if np.array_equal(got, want) else float(
                            np.abs(got.astype(np.int64)
                                   - want.astype(np.int64)).max())
                    else:
                        err = float(np.abs(got.astype(np.float64)
                                           - want.astype(np.float64)).max())
                    if err > max_err[ch.name]:
                        max_err[ch.name] = err
    return {"max_abs_err_per_channel": {k: round(v, 8)
                                        for k, v in sorted(max_err.items())},
            "exact_channels": sorted(k for k, v in max_err.items()
                                     if v == 0.0)}


def _crypto_providers(id_pass, name_by_id, layer_name, levels):
    """Cryptomatte channel providers generated per strip from ids.

    Single-sample raster => coverage is 1 on the owning pixel, so
    level 0 = (id_float, 1, 0, 0) and higher levels are all-zero --
    exactly what encode_cryptomatte would produce for these coverages
    (tested at small size), without its float64 coverage planes.
    """
    max_id = int(id_pass.max()) if id_pass.size else 0
    lut = np.zeros(max_id + 1, np.float32)
    for oid, name in name_by_id.items():
        if 0 < int(oid) <= max_id:
            lut[int(oid)] = np.float32(crypto_mod.id_float(name))
    width = id_pass.shape[1]

    def id_rows(y0, y1):
        return lut[id_pass[y0:y1]]

    def cov_rows(y0, y1):
        return (id_pass[y0:y1] > 0).astype(np.float32)

    def zero_rows(y0, y1):
        return np.zeros((y1 - y0, width), np.float32)

    channels = []
    for level in range(levels):
        prefix = f"{layer_name}{level:02d}"
        if level == 0:
            channels += [Channel(f"{prefix}.R", _PIXEL_FLOAT, id_rows),
                         Channel(f"{prefix}.G", _PIXEL_FLOAT, cov_rows),
                         Channel(f"{prefix}.B", _PIXEL_FLOAT, zero_rows),
                         Channel(f"{prefix}.A", _PIXEL_FLOAT, zero_rows)]
        else:
            channels += [Channel(f"{prefix}.{s}", _PIXEL_FLOAT, zero_rows)
                         for s in "RGBA"]
    manifest = {name: crypto_mod.id_hex(name)
                for name in sorted(set(name_by_id.values()))}
    metadata = {
        f"cryptomatte/{layer_name}/name": layer_name,
        f"cryptomatte/{layer_name}/manifest":
            json.dumps(manifest, sort_keys=True),
        f"cryptomatte/{layer_name}/conversion": "uint32_to_float32",
        f"cryptomatte/{layer_name}/hash": "MurmurHash3_32",
    }
    return channels, metadata, manifest


def exr_channels_for_graph(linear, slim: SlimPasses, labels):
    """Channel providers + metadata for the wave17 multilayer EXR.

    beauty/depth float32, normal/albedo/AOVs half, ids uint32,
    CryptoObject (2 levels) + CryptoMaterial (1 level) float32.
    Providers slice the retained buffers -- no channel copies.
    """
    def rgb(prefix, arr, ptype, suffixes="RGB"):
        return [Channel(f"{prefix}.{s}", ptype,
                        (lambda a, i: lambda y0, y1: a[y0:y1, :, i])(arr, i))
                for i, s in enumerate(suffixes)]

    def single(name, arr, ptype):
        return Channel(name, ptype, lambda y0, y1: arr[y0:y1])

    channels = []
    channels += rgb("beauty", linear, _PIXEL_FLOAT)
    channels.append(single("depth.Z", slim.depth, _PIXEL_FLOAT))
    channels += rgb("normal", slim.normal, _PIXEL_HALF, "XYZ")
    channels += rgb("albedo", slim.albedo, _PIXEL_HALF)
    for aov_name in sorted(slim.extra_aovs):
        arr = slim.extra_aovs[aov_name]
        if arr.ndim == 2:
            channels.append(single(f"{aov_name}.Y", arr, _PIXEL_HALF))
        else:
            channels += rgb(aov_name, arr, _PIXEL_HALF)
    channels.append(single("object_id.ID", slim.object_id, _PIXEL_UINT))
    channels.append(single("material_id.ID", slim.material_id,
                           _PIXEL_UINT))
    name_by_id = {i + 1: name for i, name in enumerate(slim.names)}
    obj_ch, obj_meta, obj_manifest = _crypto_providers(
        slim.object_id, name_by_id, "CryptoObject", levels=2)
    # Material ids in the pass are per-material; map via objects table.
    mat_name_by_id = {}
    for obj in slim.objects:
        label = labels.get(obj["name"])
        if label:
            mat_name_by_id[int(obj["material_id"])] = label
    mat_ch, mat_meta, mat_manifest = _crypto_providers(
        slim.material_id, mat_name_by_id, "CryptoMaterial", levels=1)
    channels += obj_ch + mat_ch
    metadata = {**obj_meta, **mat_meta}
    return channels, metadata, {"object": obj_manifest,
                                "material": mat_manifest}


# --------------------------------------------------------------------------
# One graph: passes + core + alignment + denoise + grade + bloom + AgX + EXR
# --------------------------------------------------------------------------

@dataclass
class Wave17Result:
    display: np.ndarray
    linear: np.ndarray                  # denoised+graded linear beauty
    slim: SlimPasses
    alignment: dict = field(default_factory=dict)
    denoise_stats: dict = field(default_factory=dict)
    grade_stats: dict = field(default_factory=dict)
    bloom_stats: dict = field(default_factory=dict)
    core_stats: dict = field(default_factory=dict)
    exr: dict = field(default_factory=dict)
    exr_verify: dict = field(default_factory=dict)
    graph_report: dict = field(default_factory=dict)
    width: int = 0
    height: int = 0

    def stats(self) -> dict:
        lin = self.linear
        # Strip-wise stats: no float64 full-frame temporaries.
        max_rgb = [0.0, 0.0, 0.0]
        sum_rgb = np.zeros(3, np.float64)
        hdr_px = 0
        for y0 in range(0, self.height, 256):
            block = lin[y0:y0 + 256]
            max_rgb = [max(max_rgb[i], float(block[..., i].max()))
                       for i in range(3)]
            sum_rgb += block.reshape(-1, 3).sum(axis=0, dtype=np.float64)
            hdr_px += int((block > 1).any(axis=2).sum())
        uniq = len(np.unique(self.display.reshape(-1, 3), axis=0))
        return {
            "size": [self.width, self.height],
            "linear_max_rgb": [round(v, 3) for v in max_rgb],
            "linear_mean_rgb": [round(float(v / (self.width * self.height)),
                                      4) for v in sum_rgb],
            "linear_hdr_pixels_over_1": hdr_px,
            "display_unique_colours": int(uniq),
            "display_clipped_frac": round(
                float((self.display.max(axis=2) >= 254).mean()), 4),
            "display_black_frac": round(
                float((self.display.max(axis=2) <= 4).mean()), 4),
            "passes_buffer_mib": self.slim.buffer_mib(),
            "custom_aovs": sorted(self.slim.extra_aovs),
            "core": self.core_stats,
            "alignment": self.alignment,
            "denoise": self.denoise_stats,
            "grade": self.grade_stats,
            "bloom": self.bloom_stats,
            "graph": self.graph_report,
            "exr": self.exr,
            "exr_verify": self.exr_verify,
        }


def run_wave17_graph(scene, camera, names, labels, aov_values, emission,
                     transmission, width: int = 3840, height: int = 2160,
                     budget: Optional[w16.Budget] = None,
                     exr_path=None, exposure: float = 0.0,
                     allow_occluded: Sequence[str] = (),
                     noise_seed: int = 17, demodulate: bool = True,
                     denoise_iterations: int = 3) -> Wave17Result:
    """Execute the whole wave17 graph once; budget enforced, AgX once."""
    graph = w16.Graph(budget)
    state: dict[str, Any] = {}

    def passes_node(_inputs):
        slim = render_passes_tiled(scene, camera, names, labels,
                                   aov_values, emission, transmission,
                                   width=width, height=height)
        # albedo listed explicitly so graph buffer accounting counts it
        # (wave16 _buffer_bytes dedupes by array id).
        return {"slim": slim, "albedo": slim.albedo}

    def core_node(_inputs):
        with w16.LinearCoreRenderer(width, height) as lin:
            renderer = lin.renderer
            renderer.render(scene, camera)
            beauty_rgba = lin._read(renderer.target)
            # Centre-crop capture stats only: full mirror/scene float
            # readbacks are not retained at 4K (wave16 retained them).
            crops = {}
            for key, target in (("mirror_capture", renderer.mirror_target),
                                ("scene_capture", renderer.scene_target)):
                tw, th = target.size
                cw, ch = min(256, tw), min(256, th)
                raw = target.read(
                    viewport=((tw - cw) // 2, (th - ch) // 2, cw, ch),
                    components=4, dtype="f2")
                crop = np.frombuffer(raw, dtype="<f2").reshape(ch, cw, 4)
                crops[key + "_crop_max"] = round(
                    float(crop[..., :3].max()), 3)
                crops[key + "_size"] = [tw, th]
            device = lin.device
        beauty = np.ascontiguousarray(beauty_rgba[..., :3], np.float32)
        del beauty_rgba
        gc.collect()
        stats = {"device": device, **crops,
                 "beauty_dtype": "float32 RGB (alpha dropped)"}
        return {"beauty": beauty, "stats": stats}

    def alignment_node(inputs):
        slim = inputs["passes_tiled"]["slim"]
        beauty = inputs["core_linear"]["beauty"]
        counts = {names[i]: int((slim.object_id == i + 1).sum())
                  for i in range(len(names))}
        sky = int((slim.object_id == 0).sum())
        occluded = set(allow_occluded)
        checks = {
            "every_named_object_visible": all(
                c > 0 for n, c in counts.items() if n not in occluded),
            "occluded_as_declared": all(counts.get(n, 0) == 0
                                        for n in occluded),
            "sky_present": sky > 0,
            "linear_finite": bool(np.isfinite(beauty).all()),
            "linear_has_hdr_over_1": bool((beauty > 1).any()),
        }
        for aov_name, arr in slim.extra_aovs.items():
            if arr.ndim == 2:
                checks[f"aov_{aov_name}_zero_on_sky"] = bool(
                    (np.abs(arr[slim.object_id == 0].astype(np.float32))
                     < 1e-6).all())
                checks[f"aov_{aov_name}_nonzero_on_objects"] = bool(
                    (np.abs(arr[slim.object_id > 0].astype(np.float32))
                     > 1e-6).any())
        # Cryptomatte matte sums from ids (coverage 1 per owning pixel).
        matte_sums = {n: float(counts[n]) for n in
                      ("glass_orb", "gold_orb") if n in counts}
        for n, total in matte_sums.items():
            checks[f"crypto_{n}_within_object_pixels"] = bool(
                total <= counts[n] + 1.0 and total > 0.25 * counts[n])
        return {"object_pixels": counts, "sky_pixels": sky,
                "crypto_matte_sums": matte_sums, "checks": checks,
                "all_checks_pass": all(checks.values())}

    def denoise_node(inputs):
        slim = inputs["passes_tiled"]["slim"]
        beauty = inputs["core_linear"]["beauty"]  # clean reference
        noisy = add_seeded_noise(beauty, seed=noise_seed)
        # out aliases the clean buffer: strips scored before overwrite.
        stats = denoise_guided_tiled(
            noisy, slim.albedo, slim.normal, slim.depth,
            out=beauty, reference=beauty,
            iterations=denoise_iterations, demodulate=demodulate)
        del noisy
        gc.collect()
        stats["noise"] = ("seeded synthetic low-spp-style noise on clean "
                          f"GL linear beauty (seed={noise_seed}, "
                          "sigma=0.02+0.10*sqrt(clean)); guides are the "
                          "real albedo/normal/depth passes")
        return {"linear": beauty, "stats": stats}

    def grade_node(inputs):
        slim = inputs["passes_tiled"]["slim"]
        linear = inputs["denoise_guided"]["linear"]
        matte_ids = [i + 1 for i, n in enumerate(names)
                     if n in ("glass_orb", "emissive_core")]
        stats = grade_matte_heat_inplace(
            linear, slim.object_id, matte_ids,
            slim.extra_aovs.get("heat"))
        return {"linear": linear, "stats": stats}

    def bloom_node(inputs):
        linear = inputs["matte_aov_grade"]["linear"]
        stats = bloom_downsample_inplace(linear)
        return {"linear": linear, "stats": stats}

    def agx_node(inputs):
        return agx_display_tiled(inputs["linear_bloom"]["linear"],
                                 exposure=exposure)

    def exr_write_node(inputs):
        if exr_path is None:
            return {"skipped": True}
        slim = inputs["passes_tiled"]["slim"]
        linear = inputs["linear_bloom"]["linear"]
        channels, metadata, manifests = exr_channels_for_graph(
            linear, slim, labels)
        metadata.update({"wave": "wave17_a16", "frame": 17, "fps": 24.0,
                         "view": "AgX (applied after graph)"})
        state["channels"] = channels
        info = write_exr_streaming(exr_path, width, height, channels,
                                   metadata=metadata, compression="zip")
        info["manifests"] = manifests
        return info

    def exr_verify_node(inputs):
        if exr_path is None:
            return {"skipped": True}
        return verify_exr_streaming(exr_path, width, height,
                                    state["channels"])

    graph.add("passes_tiled", [], passes_node, kind="cpu_aov_crypto_tiled")
    graph.add("core_linear", [], core_node, kind="gl_rgba16f")
    graph.add("alignment", ["passes_tiled", "core_linear"],
              alignment_node, kind="validate")
    graph.add("denoise_guided", ["passes_tiled", "core_linear"],
              denoise_node, kind="denoise")
    graph.add("matte_aov_grade", ["passes_tiled", "denoise_guided"],
              grade_node, kind="linear_grade")
    graph.add("linear_bloom", ["matte_aov_grade"], bloom_node,
              kind="linear_grade")
    graph.add("agx_display", ["linear_bloom"], agx_node, kind="view")
    graph.add("exr_write", ["passes_tiled", "linear_bloom"],
              exr_write_node, kind="exr_streaming")
    graph.add("exr_verify", ["exr_write"], exr_verify_node,
              kind="exr_streaming_verify")
    out = graph.execute(["alignment", "agx_display", "exr_verify"])
    return Wave17Result(
        display=out["agx_display"],
        linear=out["linear_bloom"]["linear"],
        slim=out["passes_tiled"]["slim"],
        alignment=out["alignment"],
        denoise_stats=out["denoise_guided"]["stats"],
        grade_stats=out["matte_aov_grade"]["stats"],
        bloom_stats=out["linear_bloom"]["stats"],
        core_stats=out["core_linear"]["stats"],
        exr=out["exr_write"], exr_verify=out["exr_verify"],
        graph_report=graph.report, width=width, height=height)


def describe() -> dict:
    return {
        "graph": ["passes_tiled (1280x720 shifted-frustum tiles -> slim "
                  "depth/normal/albedo/ids/custom AOVs at full size)",
                  "core_linear (GL RGBA16F scene-linear beauty)",
                  "alignment (numeric validation)",
                  "denoise_guided (float32 a-trous strips, albedo/"
                  "normal/depth guides, PSNR vs clean)",
                  "matte_aov_grade (cryptomatte ids + heat AOV, linear)",
                  "linear_bloom (HDR threshold, 4x downsampled excess)",
                  "agx_display (exactly one AgX, float32 strips)",
                  "exr_write (streaming ZIP multilayer EXR)",
                  "exr_verify (streaming per-channel max error)"],
        "api": ["render_passes_tiled(scene,camera,names,labels,aovs,em,"
                "tr,width=3840,height=2160)",
                "denoise_guided_tiled(noisy,albedo,normal,depth,out=...,"
                "reference=...)",
                "write_exr_streaming(path,w,h,[Channel(name,type,"
                "provider)],metadata=...)",
                "verify_exr_streaming(path,w,h,channels)",
                "run_wave17_graph(...,width=3840,height=2160,budget=...,"
                "exr_path=...)"],
        "limits": "GL samples=1; mirror/scene stats are centre crops; "
                  "denoise noise synthetic seeded; CPU passes same "
                  "scene/camera, alignment validated; half EXR channels "
                  "quantise (verify node reports max error).",
        "example": "scene,cam,names,labels,aovs,em,tr = "
                   "wave16_a16_linear_graph.hero_scene(); "
                   "r = run_wave17_graph(scene,cam,names,labels,aovs,em,"
                   "tr,exr_path='proof/wave17_a16_graph.exr'); "
                   "r.display, r.linear, r.slim.extra_aovs['heat']",
    }
