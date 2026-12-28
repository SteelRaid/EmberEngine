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


# ---------------------------------------------------------------------------
# Breadth wave: temporal / guided / classical filters + noise analytics.
# All RAM-light: float64 HxWx3 working copies only, no frame history kept
# beyond what the caller passes in.
# ---------------------------------------------------------------------------

def _arr3(image, width=None, height=None, what="image"):
    arr, _ = _as_array(image, width, height, what)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _shift_edge(arr, dy, dx):
    """Shift HxWxC (or HxW) by integer px, edge-replicated (no wrap)."""
    pad = ((abs(dy), abs(dy)), (abs(dx), abs(dx))) + \
        (((0, 0),) if arr.ndim == 3 else ())
    p = np.pad(arr, pad, mode="edge")
    h, w = arr.shape[:2]
    y0, x0 = abs(dy) + dy, abs(dx) + dx
    return p[y0:y0 + h, x0:x0 + w]


def luminance(image, width=None, height=None):
    """Rec.709 linear luminance HxW of an HxWx3 image."""
    return _arr3(image, width, height) @ np.array([0.2126, 0.7152, 0.0722])


def estimate_noise(image, width=None, height=None):
    """Robust per-channel noise sigma from Laplacian MAD (Immerkaer).

    Returns dict(sigma_rgb, sigma_luma, snr_db). Flat/clean frames -> ~0;
    white noise of sigma s recovers ~s. Edges inflate it slightly, which
    is the safe direction for choosing denoise strength.
    """
    a = _arr3(image, width, height)
    if min(a.shape[:2]) < 3:
        raise ValueError("estimate_noise needs at least 3x3 pixels")
    lap = (a[:-2, :-2] - 2 * a[:-2, 1:-1] + a[:-2, 2:]
           - 2 * a[1:-1, :-2] + 4 * a[1:-1, 1:-1] - 2 * a[1:-1, 2:]
           + a[2:, :-2] - 2 * a[2:, 1:-1] + a[2:, 2:])
    # Var of this kernel on white noise = 36 sigma^2; MAD->sigma factor.
    sigma = np.median(np.abs(lap), axis=(0, 1)) / (0.6745 * 6.0)
    luma = float(sigma @ np.array([0.2126, 0.7152, 0.0722]))
    signal = float(np.sqrt(np.mean(a ** 2)))
    return {"sigma_rgb": tuple(float(s) for s in sigma),
            "sigma_luma": luma,
            "snr_db": float(20 * math.log10(signal / luma))
            if luma > 0 else float("inf")}


def variance_map(image, radius=1, width=None, height=None):
    """Local luminance variance HxW (SVGF-style guide for adaptive work)."""
    if radius < 0:
        raise ValueError("radius must be >= 0")
    lum = luminance(image, width, height)
    if radius == 0:
        return np.zeros_like(lum)
    acc = np.zeros_like(lum); acc2 = np.zeros_like(lum); n = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            s = _shift_edge(lum, dy, dx)
            acc += s; acc2 += s * s; n += 1
    mean = acc / n
    return np.maximum(acc2 / n - mean * mean, 0.0)


def firefly_clamp(image, k=8.0, radius=1, width=None, height=None):
    """Clamp pixels > median + k*local-spread (despike, keeps real edges
    that have neighbours of similar brightness). Returns same-shape array."""
    a = _arr3(image, width, height)
    if k <= 0:
        raise ValueError("k must be > 0")
    neigh = np.stack([_shift_edge(a, dy, dx)
                      for dy in (-radius, 0, radius)
                      for dx in (-radius, 0, radius)
                      if (dy, dx) != (0, 0)])
    med = np.median(neigh, axis=0)
    spread = np.median(np.abs(neigh - med), axis=0) * 1.4826 + 1e-6
    return np.minimum(a, med + k * spread)


def median_filter(image, radius=1, width=None, height=None):
    """Per-channel median filter (salt-and-pepper / firefly removal)."""
    if radius < 1:
        raise ValueError("radius must be >= 1")
    a = _arr3(image, width, height)
    stack = np.stack([_shift_edge(a, dy, dx)
                      for dy in range(-radius, radius + 1)
                      for dx in range(-radius, radius + 1)])
    return np.median(stack, axis=0)


def bilateral_filter(image, sigma_space=2.0, sigma_color=0.2, radius=None,
                     width=None, height=None):
    """Classic bilateral filter; radius defaults to ceil(2*sigma_space)."""
    a = _arr3(image, width, height)
    if sigma_space <= 0 or sigma_color <= 0:
        raise ValueError("sigmas must be > 0")
    r = int(radius) if radius else max(1, math.ceil(2 * sigma_space))
    acc = np.zeros_like(a); wsum = np.zeros(a.shape[:2])
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            s = _shift_edge(a, dy, dx)
            ws = math.exp(-(dx * dx + dy * dy) / (2 * sigma_space ** 2))
            dc = np.sum((s - a) ** 2, axis=2)
            w = ws * np.exp(-dc / (2 * sigma_color ** 2))
            acc += s * w[..., None]; wsum += w
    return acc / wsum[..., None]


def guided_filter(image, guide=None, radius=4, eps=1e-3,
                  width=None, height=None):
    """Joint/guided filter (He et al.): structure from ``guide`` (default
    the image luminance), values from image. O(HW) box means, edge-true."""
    a = _arr3(image, width, height)
    g = luminance(a) if guide is None else np.asarray(guide, float)
    if g.ndim == 3:
        g = g @ np.array([0.2126, 0.7152, 0.0722])
    if g.shape != a.shape[:2]:
        raise ValueError(f"guide shape {g.shape} != image {a.shape[:2]}")
    if radius < 1 or eps <= 0:
        raise ValueError("radius >= 1 and eps > 0 required")

    def box(v):
        # separable moving average via cumulative sums, edge padded
        p = np.pad(v, ((radius, radius), (radius, radius)) +
                   (((0, 0),) if v.ndim == 3 else ()), mode="edge")
        for axis in (0, 1):
            c = np.cumsum(p, axis=axis)
            pad_shape = list(c.shape); pad_shape[axis] = 1
            c = np.concatenate([np.zeros(pad_shape), c], axis=axis)
            k = 2 * radius + 1
            hi = [slice(None)] * c.ndim; lo = [slice(None)] * c.ndim
            hi[axis] = slice(k, None); lo[axis] = slice(None, -k)
            p = (c[tuple(hi)] - c[tuple(lo)]) / k
        return p

    mean_g, mean_a = box(g), box(a)
    var_g = box(g * g) - mean_g ** 2
    cov = box(g[..., None] * a) - mean_g[..., None] * mean_a
    coeff = cov / (var_g[..., None] + eps)
    intercept = mean_a - coeff * mean_g[..., None]
    return box(coeff) * g[..., None] + box(intercept)


def non_local_means(image, h=0.1, patch_radius=1, search_radius=3,
                    width=None, height=None):
    """NLM: weight by patch similarity. Small radii by design (RAM/time);
    excellent on repeating texture, slow on big frames -- use tiles."""
    a = _arr3(image, width, height)
    if h <= 0 or patch_radius < 0 or search_radius < 1:
        raise ValueError("h > 0, patch_radius >= 0, search_radius >= 1")
    # patch distance via box-filtered squared diff per shift
    acc = np.zeros_like(a); wsum = np.zeros(a.shape[:2])
    pr = patch_radius
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            s = _shift_edge(a, dy, dx)
            d2 = np.mean((s - a) ** 2, axis=2)
            if pr:
                tot = np.zeros_like(d2); n = 0
                for py in range(-pr, pr + 1):
                    for px in range(-pr, pr + 1):
                        tot += _shift_edge(d2, py, px); n += 1
                d2 = tot / n
            w = np.exp(-np.maximum(d2 - 2 * h * h, 0.0) / (h * h))
            if dy == 0 and dx == 0:
                w = np.maximum(w, 1.0)  # self weight = max neighbour-ish
            acc += s * w[..., None]; wsum += w
    return acc / wsum[..., None]


def reproject(history, motion, width=None, height=None):
    """Warp previous frame into current: motion HxWx2 = (dx, dy) pixels
    pointing from current pixel back into history (prev = cur + motion).
    Bilinear, edge-clamped. Returns (warped HxWx3, valid HxW bool)."""
    hist = _arr3(history, width, height, "history")
    m = np.asarray(motion, dtype=np.float64)
    h, w = hist.shape[:2]
    if m.shape != (h, w, 2):
        raise ValueError(f"motion must be {(h, w, 2)}, got {m.shape}")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    sx, sy = xx + m[..., 0], yy + m[..., 1]
    valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    x0 = np.clip(np.floor(sx).astype(int), 0, w - 2 if w > 1 else 0)
    y0 = np.clip(np.floor(sy).astype(int), 0, h - 2 if h > 1 else 0)
    fx = np.clip(sx - x0, 0, 1)[..., None]; fy = np.clip(sy - y0, 0, 1)[..., None]
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    top = hist[y0, x0] * (1 - fx) + hist[y0, x1] * fx
    bot = hist[y1, x0] * (1 - fx) + hist[y1, x1] * fx
    return top * (1 - fy) + bot * fy, valid


def temporal_denoise(current, history=None, motion=None, alpha=0.2,
                     clamp_k=2.0, width=None, height=None):
    """TAA-style accumulation: reproject history, clamp it to the current
    frame's local colour box (anti-ghosting), blend ``alpha`` current.
    history=None returns current (first frame). alpha in (0, 1]."""
    cur = _arr3(current, width, height, "current")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if history is None:
        return cur.copy()
    hist = _arr3(history, width, height, "history")
    if hist.shape != cur.shape:
        raise ValueError("history shape must match current")
    if motion is not None:
        hist, valid = reproject(hist, motion)
    else:
        valid = np.ones(cur.shape[:2], bool)
    neigh = np.stack([_shift_edge(cur, dy, dx)
                      for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    centre = np.median(neigh, axis=0)
    spread = np.std(neigh, axis=0) * clamp_k + 1e-5
    hist = np.clip(hist, centre - spread, centre + spread)
    blend = np.where(valid[..., None], alpha, 1.0)
    return cur * blend + hist * (1.0 - blend)


def denoise_sequence(frames, motions=None, alpha=0.25, quality="balanced",
                     **aovs):
    """Spatial denoise + temporal accumulation over a frame list.
    motions[i] warps frame i-1 into frame i (None = static camera)."""
    out, history = [], None
    for i, frame in enumerate(frames):
        clean = denoise(frame, quality=quality, **aovs)
        clean = _arr3(clean)
        motion = motions[i] if motions and i < len(motions) else None
        history = temporal_denoise(clean, history, motion, alpha=alpha)
        out.append(history.copy())
    return out


def auto_quality(image, width=None, height=None):
    """Pick a QUALITY_PRESETS name from measured noise sigma."""
    s = estimate_noise(image, width, height)["sigma_luma"]
    return "fast" if s < 0.01 else "balanced" if s < 0.05 else "high"


def blend_images(a, b, factor=0.5):
    """Linear blend a*(1-factor) + b*factor (denoise strength control)."""
    if not 0.0 <= factor <= 1.0:
        raise ValueError("factor must be 0..1")
    x, y = _arr3(a), _arr3(b)
    if x.shape != y.shape:
        raise ValueError("blend shapes must match")
    return x * (1.0 - factor) + y * factor


def denoise_report(noisy, clean, reference=None):
    """JSON-able report: noise before/after + PSNR/SSIM vs reference."""
    rep = {"noise_before": estimate_noise(noisy)["sigma_luma"],
           "noise_after": estimate_noise(clean)["sigma_luma"]}
    if reference is not None:
        rep.update(psnr_noisy=psnr(noisy, reference),
                   psnr_clean=psnr(clean, reference),
                   ssim_clean=ssim(clean, reference))
    return rep


# ---------------------------------------------------------------------------
# External OIDN bridge (wave25 API, wave26 real binary verified):
# real Intel oidnDenoise subprocess over PFM (the CLI's native format:
# PF, little-endian float32, bottom-up). Wave26 installed OIDN 2.5.1
# (official RenderKit linux tarball) under ~/workspace/tools/ -- NOT
# vendored into the repo (107MB extracted would break the 100MB cap);
# find_oidn_binary() discovers that install. Without any binary it
# returns None and oidn_external() raises with the fix, never fakes.
# ---------------------------------------------------------------------------

def find_oidn_binary(binary=None):
    """Locate oidnDenoise: explicit path, $OIDN_DENOISE_BIN, PATH,
    $OIDN_HOME/bin, then well-known install roots (newest first):
    ~/workspace/tools/oidn-*/bin, ~/.local/opt/oidn*/bin,
    /opt/oidn*/bin, /usr/local/oidn*/bin. Returns path or None."""
    import glob
    import os
    import shutil
    cand = binary or os.environ.get("OIDN_DENOISE_BIN")
    if cand:
        return cand if (os.path.isfile(cand)
                        and os.access(cand, os.X_OK)) else None
    found = shutil.which("oidnDenoise") or shutil.which("oidn-denoise")
    if found:
        return found
    roots = []
    if os.environ.get("OIDN_HOME"):
        roots.append(os.path.join(os.environ["OIDN_HOME"], "bin",
                                  "oidnDenoise"))
    home = os.path.expanduser("~")
    for pat in (os.path.join(home, "workspace", "tools", "oidn-*",
                             "bin", "oidnDenoise"),
                os.path.join(home, ".local", "opt", "oidn*", "bin",
                             "oidnDenoise"),
                "/opt/oidn*/bin/oidnDenoise",
                "/usr/local/oidn*/bin/oidnDenoise"):
        roots.extend(sorted(glob.glob(pat), reverse=True))
    for cand in roots:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def oidn_info(binary=None):
    """JSON-able OIDN status: {available, binary, version, devices}.

    version is parsed from the install dir name (oidn-X.Y.Z...) when
    present, else None -- the CLI prints no version. devices comes
    from `oidnDenoise --list_devices` (real probe, 15s cap)."""
    import os
    import re
    import subprocess
    exe = find_oidn_binary(binary)
    if exe is None:
        return {"available": False, "binary": None, "version": None,
                "devices": [],
                "fix": "install Intel Open Image Denoise (RenderKit "
                       "oidn releases) to ~/workspace/tools/ or PATH, "
                       "or set OIDN_DENOISE_BIN / OIDN_HOME"}
    m = re.search(r"oidn-(\d+\.\d+\.\d+)", exe)
    devices = []
    try:
        proc = subprocess.run([exe, "--list_devices"],
                              capture_output=True, text=True, timeout=15)
        devices = [ln.strip() for ln in
                   (proc.stdout + proc.stderr).splitlines() if ln.strip()]
    except Exception as exc:  # probe failure is reported, not hidden
        devices = [f"list_devices failed: {exc}"]
    return {"available": True, "binary": exe,
            "version": m.group(1) if m else None, "devices": devices,
            "library": os.path.join(os.path.dirname(
                os.path.dirname(exe)), "lib",
                "libOpenImageDenoise.so")}


def write_pfm(path, image, width=None, height=None):
    """Write HxWx3 float image as little-endian PFM (bottom-up rows)."""
    arr, _ = _as_array(image, width, height, "pfm image")
    h, w = arr.shape[:2]
    with open(path, "wb") as fh:
        fh.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))
        fh.write(np.ascontiguousarray(
            arr[::-1], dtype="<f4").tobytes())
    return path


def read_pfm(path):
    """Read PFM -> HxWx3 float64 array (top row first)."""
    with open(path, "rb") as fh:
        magic = fh.readline().strip()
        if magic not in (b"PF", b"Pf"):
            raise ValueError(f"not a PFM file: {path!r} magic={magic!r}")
        line = fh.readline()
        while line.startswith(b"#"):
            line = fh.readline()
        w, h = (int(v) for v in line.split())
        scale = float(fh.readline())
        dtype = "<f4" if scale < 0 else ">f4"
        chans = 3 if magic == b"PF" else 1
        data = np.frombuffer(fh.read(), dtype=dtype)
    if data.size != w * h * chans:
        raise ValueError(f"PFM {path!r}: expected {w*h*chans} floats, "
                         f"got {data.size}")
    arr = data.reshape(h, w, chans)[::-1].astype(np.float64)
    return np.repeat(arr, 3, axis=2) if chans == 1 else arr


def oidn_external(image, albedo=None, normal=None, *, binary=None,
                  hdr=True, device="cpu", timeout=180, quality=None,
                  clean_aux=False, width=None, height=None):
    """Denoise via external Intel OIDN (oidnDenoise subprocess, PFM IO).

    Same input kinds as denoise(). Raises RuntimeError with the fix if
    no binary is found (install OIDN or set OIDN_DENOISE_BIN / pass
    binary=); subprocess failures raise with stderr. Never falls back
    silently -- callers wanting fallback catch and call denoise()."""
    import os
    import subprocess
    import tempfile
    if quality is not None and quality not in (
            "default", "high", "balanced", "fast"):
        raise ValueError("oidn quality must be default/high/balanced/"
                         f"fast, got {quality!r}")
    exe = find_oidn_binary(binary)
    if exe is None:
        raise RuntimeError(
            "oidn_external: no oidnDenoise binary found. Fix: install "
            "Intel Open Image Denoise and put oidnDenoise on PATH, or "
            "pass binary='/path/to/oidnDenoise' / set OIDN_DENOISE_BIN. "
            "Internal alternative: denoiser.denoise() (classical, "
            "not OIDN's net).")
    arr, kind = _as_array(image, width, height, "oidn image")
    with tempfile.TemporaryDirectory(prefix="ashen_oidn_") as td:
        color_p = os.path.join(td, "color.pfm")
        out_p = os.path.join(td, "output.pfm")
        write_pfm(color_p, arr)
        cmd = [exe, "-d", str(device),
               "--hdr" if hdr else "--ldr", color_p]
        if quality:
            cmd += ["-q", quality]
        if clean_aux:
            cmd += ["--clean_aux"]
        for guide, flag, name in ((albedo, "--alb", "albedo"),
                                  (normal, "--nrm", "normal")):
            if guide is not None:
                garr, _ = _as_array(guide, width, height, name)
                if garr.shape != arr.shape:
                    raise ValueError(f"{name} guide shape {garr.shape} "
                                     f"!= image {arr.shape}")
                gp = os.path.join(td, f"{name}.pfm")
                write_pfm(gp, garr)
                cmd += [flag, gp]
        cmd += ["-o", out_p]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
        if proc.returncode != 0 or not os.path.isfile(out_p):
            raise RuntimeError(
                f"oidnDenoise failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[:500]}")
        out = read_pfm(out_p)
    if out.shape != arr.shape:
        raise RuntimeError(f"oidnDenoise output shape {out.shape} "
                           f"!= input {arr.shape}")
    if kind == "image":
        from pathtrace import Image
        return Image(image.width, image.height,
                     [tuple(px) for px in out.reshape(-1, 3)],
                     image.elapsed_ms, image.rays)
    if kind == "flat":
        return [tuple(px) for px in out.reshape(-1, 3)]
    return out


def breadth_selftest():
    """Deterministic proof: every breadth API on synthetic frames."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:48, 0:64]
    truth = np.stack([xx / 64, yy / 48, (xx > 32) * 0.8], axis=2)
    noisy = truth + rng.normal(0, 0.08, truth.shape)
    checks = {}
    est = estimate_noise(noisy)
    checks["noise_sigma"] = 0.04 < est["sigma_luma"] < 0.16
    checks["auto_quality"] = auto_quality(noisy) in QUALITY_PRESETS
    for name, fn in [("median", lambda: median_filter(noisy)),
                     ("bilateral", lambda: bilateral_filter(noisy)),
                     ("guided", lambda: guided_filter(noisy)),
                     ("nlm", lambda: non_local_means(noisy, h=0.12))]:
        out = fn()
        checks[name] = bool(np.isfinite(out).all()
                            and psnr(out, truth, peak=1.0)
                            > psnr(noisy, truth, peak=1.0))
    spiked = noisy.copy(); spiked[::7, ::7] += 5.0
    checks["firefly"] = bool(psnr(firefly_clamp(spiked), truth, peak=1.0)
                             > psnr(spiked, truth, peak=1.0) + 6)
    checks["variance"] = bool((variance_map(noisy) >= 0).all()
                              and variance_map(truth, 0).max() == 0)
    motion = np.zeros((48, 64, 2)); motion[..., 0] = 2.0
    warped, valid = reproject(truth, motion)
    checks["reproject"] = bool(valid[:, :-2].all()
                               and not valid[:, -1].any()
                               and np.allclose(warped[:, :-2],
                                               truth[:, 2:], atol=1e-9))
    seq = denoise_sequence([noisy, truth + rng.normal(0, .08, truth.shape)],
                           motions=[None, np.zeros((48, 64, 2))])
    checks["temporal"] = bool(len(seq) == 2 and psnr(
        seq[1], truth, peak=1.0) > psnr(noisy, truth, peak=1.0))
    checks["blend_report"] = bool(
        np.allclose(blend_images(truth, truth), truth)
        and denoise_report(noisy, seq[1], truth)["psnr_clean"] > 0)
    assert all(checks.values()), checks
    return {"module": "denoiser", "checks": checks,
            "noise_sigma": est["sigma_luma"],
            "psnr_noisy": psnr(noisy, truth, peak=1.0),
            "psnr_temporal": psnr(seq[1], truth, peak=1.0)}


__all__ += ["luminance", "estimate_noise", "variance_map", "firefly_clamp",
            "median_filter", "bilateral_filter", "guided_filter",
            "non_local_means", "reproject", "temporal_denoise",
            "denoise_sequence", "auto_quality", "blend_images",
            "denoise_report", "breadth_selftest", "find_oidn_binary",
            "oidn_info",
            "write_pfm", "read_pfm", "oidn_external"]
