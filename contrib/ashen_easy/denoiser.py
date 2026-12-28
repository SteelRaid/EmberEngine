"""denoiser: OIDN-style edge-aware denoising for path-traced frames.

Intel Open Image Denoise takes beauty + albedo + normal AOVs and runs a
neural net. This is the classical equivalent with the same inputs/outputs
(no neural net, no external binary): an SVGF-style a-trous wavelet filter
whose weights stop at albedo, normal, depth and luminance edges, so a
4-spp render cleans up without smearing silhouettes or texture detail.

    from denoiser import denoise, render_aovs, psnr
    noisy = render(scene, cam, width=128, height=72, spp=4)      # pathtrace
    aovs = render_aovs(scene, cam, 128, 72)   # albedo/normal/depth, 1 ray/px
    clean = denoise(noisy, albedo=aovs["albedo"], normal=aovs["normal"],
                    depth=aovs["depth"])
    print(psnr(clean, reference), "dB")

Inputs may be pathtrace.Image, (H,W,3) numpy arrays, or flat pixel lists
(with width=/height=). Output matches the input kind. Colours are linear
HDR; filtering happens in a variance-stabilised log domain so fireflies
do not bleed. numpy only.

Honest limits: classical filter, not OIDN's trained net -- it cannot
invent detail the samples never saw, and very low spp (1-2) with strong
indirect light still shows blotching. It beats pathtrace.denoise's 3x3
bilateral by a wide PSNR margin (see proof/denoiser_proof.py).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["denoise", "Denoiser", "render_aovs", "psnr", "rmse", "ssim",
           "QUALITY_PRESETS"]

QUALITY_PRESETS = {
    # iterations: a-trous levels (radius 1,2,4,...); sigmas: edge stops.
    "fast":     dict(iterations=2, sigma_color=0.35, sigma_albedo=0.15,
                     sigma_normal=0.25, sigma_depth=0.15),
    "balanced": dict(iterations=3, sigma_color=0.30, sigma_albedo=0.12,
                     sigma_normal=0.20, sigma_depth=0.10),
    "high":     dict(iterations=4, sigma_color=0.22, sigma_albedo=0.10,
                     sigma_normal=0.15, sigma_depth=0.08),
}

_KERNEL = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0  # B3 spline, a-trous


def _as_array(image, width, height, what="image"):
    """Return (HxWx3 float64 array, kind) for Image/array/flat-list input."""
    if hasattr(image, "pixels") and hasattr(image, "width"):
        arr = np.asarray(image.pixels, dtype=np.float64)
        return arr.reshape(image.height, image.width, 3), "image"
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr, "array"
    if arr.ndim == 2 and arr.shape[1] == 3 and width and height:
        return arr.reshape(height, width, 3), "flat"
    raise ValueError(
        f"{what} must be a pathtrace.Image, an (H,W,3) array, or a flat "
        f"pixel list with width=/height=; got shape {arr.shape}. "
        "Example: denoise(img, albedo=aovs['albedo']).")


def _guide(value, shape, what):
    if value is None:
        return None
    arr, _ = _as_array(value, shape[1], shape[0], what)
    if arr.shape != shape:
        raise ValueError(f"{what} shape {arr.shape} != image shape {shape}; "
                         "render AOVs at the same resolution.")
    return arr


def _shift_impl(arr, dy, dx):
    """Shift with edge replication (no wrap-around bleed)."""
    h, w = arr.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return arr[np.ix_(ys, xs)] if arr.ndim == 2 else arr[ys][:, xs]


def _atrous(color, albedo, normal, depth, cfg):
    """Edge-stopping a-trous wavelet filter in log-luminance domain."""
    # Variance-stabilising transform: log(1+x) tames HDR fireflies.
    work = np.log1p(np.maximum(color, 0.0))
    lum = work.mean(axis=2)
    alb_lum = None if albedo is None else np.log1p(
        np.maximum(albedo, 0.0)).mean(axis=2)
    for level in range(cfg["iterations"]):
        step = 1 << level
        # Colour sigma relaxes as noise falls with each level (SVGF-style).
        sigma_c = cfg["sigma_color"] / (1.0 + 0.35 * level)
        acc = np.zeros_like(work)
        wsum = np.zeros(work.shape[:2])
        for ky in range(-2, 3):
            for kx in range(-2, 3):
                dy, dx = ky * step, kx * step
                w = _KERNEL[ky + 2] * _KERNEL[kx + 2]
                weight = np.full(work.shape[:2], w)
                d_lum = lum - _shift_impl(lum, dy, dx)
                weight *= np.exp(-(d_lum ** 2) / (2 * sigma_c ** 2))
                if alb_lum is not None:
                    d = alb_lum - _shift_impl(alb_lum, dy, dx)
                    weight *= np.exp(-(d ** 2) /
                                     (2 * cfg["sigma_albedo"] ** 2))
                if normal is not None:
                    dot = np.sum(normal * _shift_impl(normal, dy, dx),
                                 axis=2)
                    weight *= np.exp(-np.maximum(0.0, 1.0 - dot) /
                                     (2 * cfg["sigma_normal"] ** 2))
                if depth is not None:
                    rel = np.abs(depth - _shift_impl(depth, dy, dx)) / \
                        np.maximum(depth, 1e-3)
                    weight *= np.exp(-(rel ** 2) /
                                     (2 * cfg["sigma_depth"] ** 2))
                acc += _shift_impl(work, dy, dx) * weight[..., None]
                wsum += weight
        work = acc / np.maximum(wsum, 1e-12)[..., None]
        lum = work.mean(axis=2)
    return np.expm1(work)


def denoise(image, albedo=None, normal=None, depth=None, quality="balanced",
            width=None, height=None, **overrides):
    """Denoise a noisy linear-HDR frame. Same input/output kind.

    albedo/normal: (H,W,3) AOVs (normal = world unit vectors, sky = 0).
    depth: (H,W) or (H,W,3) distance AOV. All optional; each one present
    sharpens edge stopping. quality: 'fast'|'balanced'|'high', or pass
    iterations=/sigma_color=/... overrides directly.
    """
    if quality not in QUALITY_PRESETS:
        raise ValueError(f"quality must be one of {sorted(QUALITY_PRESETS)}, "
                         f"got {quality!r}. Example: quality='high'.")
    cfg = dict(QUALITY_PRESETS[quality])
    if albedo is not None and normal is not None and \
            "sigma_color" not in overrides:
        # AOVs carry the edges, so the colour stop can relax 4x: at low
        # spp the noise itself is bigger than real luminance edges.
        cfg["sigma_color"] *= 4.0
    for key, value in overrides.items():
        if key not in cfg:
            raise ValueError(f"unknown denoise option {key!r}; valid: "
                             f"{sorted(cfg)}.")
        cfg[key] = value
    color, kind = _as_array(image, width, height)
    if not np.all(np.isfinite(color)):
        color = np.nan_to_num(color, nan=0.0, posinf=0.0, neginf=0.0)
    alb = _guide(albedo, color.shape, "albedo")
    nrm = _guide(normal, color.shape, "normal")
    dep = None
    if depth is not None:
        dep = np.asarray(depth, dtype=np.float64)
        if dep.ndim == 3:
            dep = dep[..., 0]
        if dep.shape != color.shape[:2]:
            raise ValueError(f"depth shape {dep.shape} != image "
                             f"{color.shape[:2]}.")
        dep = np.where(np.isfinite(dep) & (dep > 0), dep, 1e6)
    if alb is not None:
        # Albedo demodulation (as OIDN does internally): filter the
        # lighting only, so texture/checker detail is never blurred,
        # then remodulate. Floor avoids blow-up on near-black albedo.
        denom = np.clip(alb, 0.08, 1.0)
        lighting = np.clip(color / denom, 0.0, 64.0)
        out = np.maximum(_atrous(lighting, alb, nrm, dep, cfg), 0.0) * denom
    else:
        out = np.maximum(_atrous(color, alb, nrm, dep, cfg), 0.0)
    if kind == "image":
        from pathtrace import Image
        return Image(image.width, image.height,
                     [tuple(p) for p in out.reshape(-1, 3)],
                     image.elapsed_ms, image.rays)
    if kind == "flat":
        return [tuple(p) for p in out.reshape(-1, 3)]
    return out


class Denoiser:
    """Reusable OIDN-style filter object: Denoiser('high')(img, **aovs)."""

    def __init__(self, quality="balanced", **overrides):
        if quality not in QUALITY_PRESETS:
            raise ValueError(f"quality must be one of "
                             f"{sorted(QUALITY_PRESETS)}, got {quality!r}.")
        self.quality = quality
        self.overrides = overrides

    def __call__(self, image, **kwargs):
        return denoise(image, quality=self.quality,
                       **{**self.overrides, **kwargs})


def render_aovs(scene, camera, width, height):
    """Albedo/normal/depth AOVs for a pathtrace Scene, 1 primary ray/px.

    Sky pixels: albedo = sky colour proxy (0.5 grey), normal = 0,
    depth = inf -- the filter treats them as their own region.
    Returns dict of float64 numpy arrays.
    """
    albedo = np.full((height, width, 3), 0.5)
    normal = np.zeros((height, width, 3))
    depth = np.full((height, width), np.inf)
    fwd = np.array(camera.target, float) - np.array(camera.eye, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array(camera.up, float))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tan_half = math.tan(math.radians(camera.fov_deg) / 2.0)
    aspect = width / height
    for y in range(height):
        for x in range(width):
            u = (2.0 * ((x + 0.5) / width) - 1.0) * aspect * tan_half
            v = (1.0 - 2.0 * ((y + 0.5) / height)) * tan_half
            d = fwd + right * u + up * v
            d = tuple(d / np.linalg.norm(d))
            hit = scene.intersect(tuple(camera.eye), d)
            if hit is not None:
                albedo[y, x] = hit.albedo
                normal[y, x] = hit.normal
                depth[y, x] = hit.t
    return {"albedo": albedo, "normal": normal, "depth": depth}


def _pair(a, b):
    x, _ = _as_array(a, None, None, "a")
    y, _ = _as_array(b, None, None, "b")
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}.")
    return x, y


def rmse(a, b):
    x, y = _pair(a, b)
    return float(np.sqrt(np.mean((x - y) ** 2)))


def psnr(a, b, peak=None):
    """Peak signal-to-noise ratio in dB (higher = closer).

    peak defaults to the reference's 99.9th-percentile luminance so HDR
    fireflies do not inflate the score; pass peak=1.0 for LDR compares.
    """
    x, y = _pair(a, b)
    mse = float(np.mean((x - y) ** 2))
    if mse == 0.0:
        return float("inf")
    if peak is None:
        peak = float(np.percentile(y.mean(axis=2), 99.9)) or 1.0
    return 10.0 * math.log10(peak * peak / mse)


def ssim(a, b):
    """Mean SSIM over channels (11x11 uniform window, LDR-clipped)."""
    x, y = _pair(a, b)
    x = np.clip(x, 0, 1)
    y = np.clip(y, 0, 1)
    k = 11

    def box(v):
        pad = np.pad(v, ((k // 2, k // 2), (k // 2, k // 2), (0, 0)),
                     mode="edge")
        c = np.cumsum(np.cumsum(pad, 0), 1)
        c = np.pad(c, ((1, 0), (1, 0), (0, 0)))
        return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

    mx, my = box(x), box(y)
    vx = np.maximum(box(x * x) - mx * mx, 0)
    vy = np.maximum(box(y * y) - my * my, 0)
    cxy = box(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / \
        ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(np.mean(s))
