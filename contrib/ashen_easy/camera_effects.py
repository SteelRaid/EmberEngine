"""ashen_easy.camera_effects -- DOF/bokeh, motion blur, lens distortion,
rolling shutter.

Physical camera effects as plain functions over float images (HxWx3/4,
linear HDR welcome), built for AI agents: one call, real units, no GUI.

    from contrib.ashen_easy.camera_effects import (
        depth_of_field, motion_blur, motion_blur_frames,
        circle_of_confusion, dof_limits, bokeh_kernel)

    # depth = HxW metres from camera (e.g. passes.render_passes().depth)
    img = depth_of_field(color, depth, focus_distance=6.0, f_stop=1.8,
                         focal_length_mm=85, blades=6)   # hex bokeh
    # velocity = HxWx2 pixels/frame (or one (vx, vy) for the whole frame)
    img = motion_blur(img, velocity, shutter=0.5)        # 180-degree shutter
    img = motion_blur_frames([f0, f1, f2, f3])           # temporal ground truth
    img = lens_distortion(img, k1=-0.25, dispersion=0.01)  # barrel + CA
    img = rolling_shutter(img, (30, 0), readout=0.8)    # row-time skew
    img = rolling_shutter_frames(subframes, readout=1.0)  # exact jello

How it works (and its honest limits):

* CoC is the exact thin-lens blur-circle diameter: aperture A = f/N,
  image distance v = f*d/(d-f), sensor at the focus image distance;
  blur = A*|v - v_focus|/v, converted mm -> pixels via sensor width.
* DOF is a *scatter* (splat), not a gather mix: pixels are grouped into
  quantised CoC-radius levels and each level is convolved (FFT, reflect
  padded) with a normalised bokeh kernel (disc, or an N-blade polygon).
  Numerator and coverage are convolved together and divided, so a
  constant image is reproduced exactly, foreground bokeh spreads over
  the background, and HDR highlights form real aperture-shaped discs.
  Limit: one depth layer -- background hidden behind a blurred
  foreground object cannot be reconstructed (no disocclusion data), so
  edges there are coverage-normalised, not physically re-rendered.
* Motion blur scatters each moving pixel along its velocity over the
  shutter interval (centred on the frame) with coverage normalisation,
  so streaks extend over the background; nearer depth weighs more.
  ``motion_blur_frames`` is the reference: weighted temporal accumulation
  of already-rendered sub-frames, which needs no velocity buffer at all.

Inputs are never mutated; alpha is preserved untouched.  numpy required
(same as passes.py); resolution is whatever you pass, cost is a handful
of FFTs (DOF) or ~2 samples per pixel of streak (motion).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "CameraEffectError", "circle_of_confusion", "dof_limits",
    "bokeh_kernel", "depth_of_field", "motion_blur",
    "motion_blur_frames", "distort_points", "undistort_points",
    "lens_distortion", "rolling_shutter", "rolling_shutter_frames",
    "describe",
]

MAX_RADIUS_PX = 64.0


class CameraEffectError(ValueError):
    """A mistake with the fix written into the message."""


# ---------------------------------------------------------------- helpers
def _num(name: str, v: Any, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(float(v)) or not lo <= float(v) <= hi:
        raise CameraEffectError(
            f"{name} must be a finite number in [{lo}, {hi}], got {v!r}")
    return float(v)


def _image(img: Any, name: str = "image") -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or 0 in a.shape[:2]:
        raise CameraEffectError(
            f"{name} must be HxWx3 or HxWx4, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise CameraEffectError(f"{name} contains NaN or infinity")
    return a.copy()


def _depth_map(depth: Any, shape: tuple[int, int]) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float64)
    if d.shape != shape:
        raise CameraEffectError(
            f"depth must be {shape[0]}x{shape[1]} metres, got {d.shape}")
    if not np.isfinite(d).all() or (d <= 0).any():
        raise CameraEffectError(
            "depth values must be finite and > 0 metres "
            "(clamp sky/background to your far distance)")
    return d


def _convolve(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D convolution of HxW or HxWxC with a small odd kernel.

    Reflect-padded FFT: no wrap-around bleed from the opposite edge.
    """
    ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
    if ry == 0 and rx == 0:
        return img * float(kernel[0, 0])
    padded = np.pad(img, ((ry, ry), (rx, rx)) + ((0, 0),) * (img.ndim - 2),
                    mode="reflect")
    fh, fw = padded.shape[:2]
    kfull = np.zeros((fh, fw))
    kfull[:kernel.shape[0], :kernel.shape[1]] = kernel
    kfull = np.roll(kfull, (-ry, -rx), axis=(0, 1))
    kf = np.fft.rfft2(kfull)
    if img.ndim == 2:
        out = np.fft.irfft2(np.fft.rfft2(padded) * kf, s=(fh, fw))
    else:
        out = np.fft.irfft2(
            np.fft.rfft2(padded, axes=(0, 1)) * kf[..., None],
            s=(fh, fw), axes=(0, 1))
    return out[ry:ry + img.shape[0], rx:rx + img.shape[1]]


# ------------------------------------------------------------- thin lens
def circle_of_confusion(depth, *, focus_distance: float,
                        f_stop: float = 2.8, focal_length_mm: float = 50.0,
                        sensor_width_mm: float = 36.0,
                        image_width_px: Optional[int] = None):
    """Blur-circle diameter per depth: pixels if image_width_px given,
    else millimetres on the sensor.  ``depth`` scalar or array, metres.

    Exact thin lens: v = f*d/(d-f); blur = (f/N) * |v - v_focus| / v.
    Zero at the focus distance, growing on both sides, saturating for
    very far background (unlike a linear |depth-focus| approximation).
    """
    focus = _num("focus_distance", focus_distance, 0.01, 1e6)
    n = _num("f_stop", f_stop, 0.5, 64.0)
    f_mm = _num("focal_length_mm", focal_length_mm, 4.0, 2000.0)
    sensor = _num("sensor_width_mm", sensor_width_mm, 1.0, 200.0)
    if focus * 1000.0 <= f_mm:
        raise CameraEffectError(
            "focus_distance must exceed the focal length "
            f"({f_mm} mm); got {focus} m")
    d_mm = np.asarray(depth, dtype=np.float64) * 1000.0
    if not np.isfinite(d_mm).all() or (d_mm <= f_mm).any():
        raise CameraEffectError(
            "depth values must be finite metres beyond the focal length "
            f"({f_mm / 1000:.3f} m); clamp near/sky values first")
    v = f_mm * d_mm / (d_mm - f_mm)
    v_focus = f_mm * focus * 1000.0 / (focus * 1000.0 - f_mm)
    blur_mm = (f_mm / n) * np.abs(v - v_focus) / v
    if image_width_px is None:
        return float(blur_mm) if blur_mm.ndim == 0 else blur_mm
    w = _num("image_width_px", image_width_px, 1, 100000)
    px = blur_mm / sensor * w
    return float(px) if px.ndim == 0 else px


def dof_limits(*, focus_distance: float, f_stop: float = 2.8,
               focal_length_mm: float = 50.0, coc_mm: float = 0.029) -> dict:
    """Near/far acceptable-focus distances (metres) + hyperfocal.

    Standard thin-lens DOF equations for an acceptable circle of
    confusion ``coc_mm`` (0.029 mm = full-frame convention).  ``far`` is
    ``inf`` when focused at or beyond the hyperfocal distance.
    """
    s = _num("focus_distance", focus_distance, 0.01, 1e6) * 1000.0
    n = _num("f_stop", f_stop, 0.5, 64.0)
    f = _num("focal_length_mm", focal_length_mm, 4.0, 2000.0)
    c = _num("coc_mm", coc_mm, 0.001, 1.0)
    if s <= f:
        raise CameraEffectError("focus_distance must exceed focal length")
    hyper = f + f * f / (n * c)                    # mm
    near = s * (hyper - f) / (hyper + s - 2 * f)
    far = math.inf if s >= hyper else s * (hyper - f) / (hyper - s)
    return {"near_m": near / 1000.0, "far_m": far / 1000.0,
            "hyperfocal_m": hyper / 1000.0, "focus_m": s / 1000.0,
            "f_stop": n, "focal_length_mm": f, "coc_mm": c}


# ----------------------------------------------------------------- bokeh
def bokeh_kernel(radius_px: float, *, blades: int = 0,
                 rotation_deg: float = 0.0,
                 edge_brightness: float = 0.0,
                 ratio: float = 1.0) -> np.ndarray:
    """Normalised (sums to 1) aperture kernel of the given radius.

    ``blades=0`` is a round disc; 5/6/7/8... is that polygon aperture.
    ``edge_brightness`` in [0, 1] adds the bright rim of real bokeh
    (spherical-aberration ring) while keeping total energy at 1.
    ``ratio`` is the aperture width/height (Blender aperture ratio):
    1 = circular, 0.5 = tall anamorphic oval, 2 = wide oval; area is
    preserved (rx = r*sqrt(ratio), ry = r/sqrt(ratio)).
    Radius < 0.5 px returns the identity kernel [[1]].
    """
    r = _num("radius_px", radius_px, 0.0, MAX_RADIUS_PX)
    if isinstance(blades, bool) or not isinstance(blades, int) \
            or not (blades == 0 or 3 <= blades <= 16):
        raise CameraEffectError(
            f"blades must be 0 (disc) or 3..16, got {blades!r}")
    rot = math.radians(_num("rotation_deg", rotation_deg, -360, 360))
    edge = _num("edge_brightness", edge_brightness, 0.0, 1.0)
    ratio = _num("ratio", ratio, 0.1, 10.0)
    if r < 0.5:
        return np.ones((1, 1))
    rx, ry = r * math.sqrt(ratio), r / math.sqrt(ratio)
    half_x, half_y = int(math.ceil(rx)), int(math.ceil(ry))
    yy, xx = np.mgrid[-half_y:half_y + 1,
                      -half_x:half_x + 1].astype(np.float64)
    # work in unit-aperture space so blades/rim follow the oval
    xx, yy = xx / rx * r, yy / ry * r
    # supersample 3x3 per pixel for a clean aperture edge at small radii
    acc = np.zeros_like(xx)
    for dy in (-1 / 3, 0.0, 1 / 3):
        for dx in (-1 / 3, 0.0, 1 / 3):
            px, py = xx + dx, yy + dy
            dist = np.hypot(px, py)
            if blades == 0:
                inside = dist <= r
            else:
                # polygon: radius limit varies with angle (apothem = r*cos)
                ang = np.arctan2(py, px) - rot
                sector = 2 * math.pi / blades
                local = np.mod(ang, sector) - sector / 2
                inside = dist * np.cos(local) <= r * math.cos(sector / 2)
            rim = edge * np.clip((dist / r - 0.75) / 0.25, 0, 1) ** 2
            acc += inside * (1.0 + 2.0 * rim)
    acc /= 9.0
    total = acc.sum()
    if total <= 0:                                  # pragma: no cover
        return np.ones((1, 1))
    return acc / total


def _radius_levels(max_radius: float) -> list[float]:
    levels = [0.0]
    r = 0.75
    while r < max_radius:
        levels.append(r)
        r *= 1.45
    if max_radius > 0.5:
        levels.append(float(max_radius))
    return levels


def depth_of_field(image, depth, *, focus_distance: float,
                   f_stop: float = 2.8, focal_length_mm: float = 50.0,
                   sensor_width_mm: float = 36.0,
                   max_radius_px: float = 24.0, blades: int = 0,
                   rotation_deg: float = 0.0,
                   edge_brightness: float = 0.0,
                   ratio: float = 1.0) -> np.ndarray:
    """Depth of field with aperture-shaped bokeh, from a depth map.

    ``depth`` is HxW metres (passes.render_passes().depth plugs straight
    in).  Per-pixel blur radius = half the thin-lens CoC diameter,
    capped at ``max_radius_px``.  Scatter + coverage normalisation (see
    module docstring for the single-layer limit).
    """
    img = _image(image)
    h, w, _ = img.shape
    d = _depth_map(depth, (h, w))
    cap = _num("max_radius_px", max_radius_px, 0.0, MAX_RADIUS_PX)
    coc_px = circle_of_confusion(
        d, focus_distance=focus_distance, f_stop=f_stop,
        focal_length_mm=focal_length_mm, sensor_width_mm=sensor_width_mm,
        image_width_px=w)
    radius = np.minimum(coc_px / 2.0, cap)
    if cap < 0.5 or radius.max() < 0.5:
        return img
    levels = _radius_levels(float(radius.max()))
    # nearest level per pixel (geometric spacing: compare in log space)
    idx = np.zeros((h, w), dtype=int)
    for i in range(1, len(levels)):
        lo, hi = levels[i - 1], levels[i]
        thresh = math.sqrt(max(lo, 0.25) * hi) if lo > 0 else 0.5
        idx[radius >= thresh] = i
    rgb = img[..., :3]
    numer = np.zeros_like(rgb)
    cover = np.zeros((h, w))
    for i, level_r in enumerate(levels):
        mask = (idx == i).astype(np.float64)
        if not mask.any():
            continue
        kernel = bokeh_kernel(level_r, blades=blades,
                              rotation_deg=rotation_deg,
                              edge_brightness=edge_brightness,
                              ratio=ratio)
        numer += _convolve(rgb * mask[..., None], kernel)
        cover += _convolve(mask, kernel)
    out = img.copy()
    out[..., :3] = numer / np.maximum(cover, 1e-9)[..., None]
    return out


# ------------------------------------------------------------ motion blur
def _bilinear(img: np.ndarray, xs: np.ndarray,
              ys: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = np.clip(xs - np.floor(xs), 0, 1)[..., None]
    fy = np.clip(ys - np.floor(ys), 0, 1)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
            + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def _shutter_samples(n, shutter, position, curve):
    """(times in frame units, normalised weights) for a shutter interval.

    position: 'center' (default, symmetric), 'start' (frame -> next,
    Blender shutter position), 'end' (previous -> frame), or a float
    in [-1, 1] interpolating end..start.  curve: None/'uniform',
    'triangle', 'gaussian', a callable f(u in [0,1]) -> weight, or a
    sequence of n weights (Blender shutter curve)."""
    if isinstance(position, str):
        pos = {"center": 0.0, "centre": 0.0, "start": 1.0,
               "end": -1.0}.get(position.lower())
        if pos is None:
            raise CameraEffectError(
                f"shutter_position must be center/start/end or a float "
                f"in [-1, 1], got {position!r}")
    else:
        pos = _num("shutter_position", position, -1.0, 1.0)
    u = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.5])
    times = (u - 0.5 + pos / 2.0) * shutter
    if curve is None or curve == "uniform":
        w = np.ones(n)
    elif curve == "triangle":
        w = 1.0 - np.abs(2.0 * u - 1.0) + 1e-6
    elif curve == "gaussian":
        w = np.exp(-((u - 0.5) / 0.25) ** 2)
    elif callable(curve):
        w = np.asarray([float(curve(float(x))) for x in u])
    else:
        try:
            w = np.asarray(list(curve), dtype=np.float64)
        except TypeError:
            raise CameraEffectError(
                f"shutter_curve must be uniform/triangle/gaussian, a "
                f"callable, or {n} weights, got {curve!r}")
        if w.shape != (n,):
            raise CameraEffectError(
                f"shutter_curve sequence must have {n} weights "
                f"(one per sample), got shape {w.shape}")
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise CameraEffectError(
            "shutter_curve weights must be finite, >= 0, sum > 0")
    return times, w / w.sum()


def _field2(value, h, w, name):
    """(vx, vy) pair or HxWx2 array -> (HxWx2 array, was_uniform)."""
    a = np.asarray(value, dtype=np.float64)
    uniform = a.shape == (2,)
    if uniform:
        a = np.broadcast_to(a, (h, w, 2)).copy()
    if a.shape != (h, w, 2) or not np.isfinite(a).all():
        raise CameraEffectError(
            f"{name} must be (vx, vy) or {h}x{w}x2, got shape {a.shape}")
    return a, uniform


def motion_blur(image, velocity, *, shutter: float = 0.5,
                samples: Optional[int] = None, depth=None,
                depth_scale_m: float = 0.5,
                shutter_position="center", shutter_curve=None,
                acceleration=None) -> np.ndarray:
    """Velocity-buffer motion blur over a shutter interval.

    ``velocity`` is HxWx2 pixels/frame or one ``(vx, vy)`` pair for the
    whole frame (camera pan).  ``shutter`` is the open fraction of the
    frame interval (0.5 = 180-degree shutter); streak length per pixel
    is |velocity| * shutter.

    Moving pixels *scatter* (splat) along their shutter segment with
    coverage normalisation, so a moving object streaks out over the
    background instead of only softening inside its silhouette, and a
    constant image is reproduced exactly.  With ``depth`` (HxW metres)
    nearer sources weigh more (1/depth), so foreground streaks stay
    solid over background.  A uniform velocity (camera pan) takes a
    fast gather path, identical for constant velocity.
    ``depth_scale_m`` is retained for API compatibility; depth weighting
    is now the scale-free 1/depth.  ``shutter_position`` is
    center/start/end (or float -1..1) and ``shutter_curve`` shapes the
    exposure over the interval (see ``_shutter_samples``), as in
    Blender.  ``acceleration`` (px/frame^2, pair or HxWx2) bends the
    streak: offset(t) = v*t + a*t^2/2, t in frame units from the frame.
    """
    img = _image(image)
    h, w, _ = img.shape
    open_frac = _num("shutter", shutter, 0.0, 1.0)
    _num("depth_scale_m", depth_scale_m, 0.001, 1e4)
    vel, uniform = _field2(velocity, h, w, "velocity")
    if acceleration is None:
        acc = np.zeros_like(vel)
    else:
        acc, acc_uniform = _field2(acceleration, h, w, "acceleration")
        uniform = uniform and acc_uniform
    streak = (np.hypot(vel[..., 0], vel[..., 1]) * open_frac
              + 0.5 * np.hypot(acc[..., 0], acc[..., 1]) * open_frac ** 2)
    if open_frac == 0 or streak.max() < 0.5:
        return img
    if samples is None:
        n = int(np.clip(math.ceil(streak.max() * 2) + 1, 3, 129))
    elif isinstance(samples, int) and not isinstance(samples, bool) \
            and 1 <= samples <= 513:
        n = samples
    else:
        raise CameraEffectError(
            f"samples must be an int in [1, 513], got {samples!r}")
    dmap = _depth_map(depth, (h, w)) if depth is not None else None
    times, tweights = _shutter_samples(n, open_frac, shutter_position,
                                       shutter_curve)
    rgb = img[..., :3]
    out = img.copy()
    if uniform or (np.all(vel == vel[0, 0]) and np.all(acc == acc[0, 0])):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        accum = np.zeros_like(rgb)
        weight = np.zeros((h, w))
        for t, tw in zip(times, tweights):
            # gather: at time t the surface now at px sat at px - offset
            xs_ = np.clip(xx - vel[..., 0] * t - 0.5 * acc[..., 0] * t * t,
                          0, w - 1)
            ys_ = np.clip(yy - vel[..., 1] * t - 0.5 * acc[..., 1] * t * t,
                          0, h - 1)
            if dmap is None:
                wgt = np.ones((h, w))
            else:  # nearer sampled surface dominates the streak
                sd = _bilinear(dmap[..., None], xs_, ys_)[..., 0]
                wgt = 1.0 / np.maximum(sd, 1e-6)
            accum += _bilinear(rgb, xs_, ys_) * (wgt * tw)[..., None]
            weight += wgt * tw
        out[..., :3] = accum / np.maximum(weight, 1e-12)[..., None]
        return out
    # scatter: static pixels splat once, moving pixels along the segment
    src_w = 1.0 / dmap if dmap is not None else np.ones((h, w))
    numer = np.zeros((h * w, 3))
    cover = np.zeros(h * w)
    moving = streak >= 0.5
    static = ~moving
    if static.any():
        idx = np.nonzero(static.ravel())[0]
        numer[idx] += rgb.reshape(-1, 3)[idx] * src_w.ravel()[idx, None]
        cover[idx] += src_w.ravel()[idx]
    ys, xs = np.nonzero(moving)
    cols = rgb[moving] * src_w[moving][:, None]
    wts = src_w[moving]
    vx, vy = vel[moving, 0], vel[moving, 1]
    ax, ay = acc[moving, 0], acc[moving, 1]
    for t, tw in zip(times, tweights):
        px = xs + vx * t + 0.5 * ax * t * t
        py = ys + vy * t + 0.5 * ay * t * t
        x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
        fx, fy = (px - x0)[:, None], (py - y0)[:, None]
        for dx, dy, frac in ((0, 0, (1 - fx) * (1 - fy)),
                             (1, 0, fx * (1 - fy)),
                             (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xx_, yy_ = x0 + dx, y0 + dy
            ok = (0 <= xx_) & (xx_ < w) & (0 <= yy_) & (yy_ < h)
            if not ok.any():
                continue
            flat = yy_[ok] * w + xx_[ok]
            np.add.at(numer, flat, cols[ok] * (frac[ok] * tw))
            np.add.at(cover, flat, wts[ok] * frac[ok, 0] * tw)
    out[..., :3] = (numer / np.maximum(cover, 1e-12)[:, None]).reshape(h, w, 3)
    return out


def motion_blur_frames(frames: Sequence, *,
                       weights: Optional[Sequence[float]] = None
                       ) -> np.ndarray:
    """Temporal accumulation of sub-frames -- the motion-blur reference.

    Render the scene at N times inside the shutter interval and average:
    correct occlusion, rotation and deformation blur with no velocity
    buffer.  ``weights`` shapes the shutter curve (default uniform).
    """
    frames = list(frames)
    if not frames:
        raise CameraEffectError("motion_blur_frames needs at least 1 frame")
    imgs = [_image(f, f"frames[{i}]") for i, f in enumerate(frames)]
    shape = imgs[0].shape
    if any(im.shape != shape for im in imgs):
        raise CameraEffectError(
            f"all frames must share shape {shape}, got "
            f"{[im.shape for im in imgs]}")
    if weights is None:
        w = np.ones(len(imgs))
    else:
        w = np.asarray(list(weights), dtype=np.float64)
        if w.shape != (len(imgs),) or not np.isfinite(w).all() \
                or (w < 0).any() or w.sum() <= 0:
            raise CameraEffectError(
                "weights must be non-negative, one per frame, sum > 0")
    out = imgs[0].copy()
    out[..., :3] = sum(im[..., :3] * wi for im, wi in zip(imgs, w)) / w.sum()
    return out


# ---------------------------------------------------------- lens distortion
def _distort_norm(x, y, k1, k2, k3, p1, p2):
    """Brown-Conrady forward distortion in normalised coordinates."""
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def _undistort_norm(xd, yd, k1, k2, k3, p1, p2, iterations=80,
                    return_valid=False):
    """Invert Brown-Conrady by fixed-point iteration (exact to ~1e-12
    for photographic coefficients; raises if it cannot converge)."""
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        if (np.abs(radial) < 1e-9).any() and not return_valid:
            raise CameraEffectError(
                "distortion coefficients fold the image (radial factor "
                "crosses zero); reduce |k1/k2/k3|")
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x_new, y_new = (xd - dx) / radial, (yd - dy) / radial
        if np.max(np.abs(x_new - x)) < 1e-15 and \
                np.max(np.abs(y_new - y)) < 1e-15:
            x, y = x_new, y_new
            break
        x, y = x_new, y_new
    cx, cy = _distort_norm(x, y, k1, k2, k3, p1, p2)
    resid = np.hypot(cx - xd, cy - yd)
    if return_valid:
        # barrel corners beyond the fold have no source pixel: caller
        # masks them black instead of failing the whole warp
        return x, y, resid <= 1e-6
    if np.max(resid) > 1e-6:
        raise CameraEffectError(
            "undistortion did not converge for these coefficients; "
            "reduce |k1/k2/k3/p1/p2|")
    return x, y


def _lens_params(image_shape, center, focal_px, coeffs):
    try:
        h, w = int(image_shape[0]), int(image_shape[1])
    except (TypeError, IndexError, ValueError):
        raise CameraEffectError(
            f"image_shape must be (height, width), got {image_shape!r}")
    if h < 1 or w < 1:
        raise CameraEffectError(f"image_shape must be positive, got {(h, w)}")
    if center is None:
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    else:
        c = np.asarray(center, dtype=np.float64)
        if c.shape != (2,) or not np.isfinite(c).all():
            raise CameraEffectError(
                f"center must be (cx, cy) pixels, got {center!r}")
        cx, cy = float(c[0]), float(c[1])
    focal = max(w, h) / 2.0 if focal_px is None else _num(
        "focal_px", focal_px, 1.0, 1e7)
    ks = tuple(_num(name, v, -5.0, 5.0)
               for name, v in zip(("k1", "k2", "k3", "p1", "p2"), coeffs))
    return h, w, cx, cy, focal, ks


def distort_points(points, *, image_shape, k1=0.0, k2=0.0, k3=0.0,
                   p1=0.0, p2=0.0, center=None, focal_px=None):
    """Undistorted pixel points (N,2) -> distorted pixel points.

    Brown-Conrady: x_d = x*(1+k1 r^2+k2 r^4+k3 r^6) + tangential(p1,p2),
    r in normalised units (pixels from centre / focal_px, default
    focal_px = max(W,H)/2 so frame edge r~1).  k1<0 = barrel (points
    pulled toward centre), k1>0 = pincushion.  Same model tracking.py
    calibrates, so calibrated k1/k2 plug straight in."""
    h, w, cx, cy, focal, ks = _lens_params(
        image_shape, center, focal_px, (k1, k2, k3, p1, p2))
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        raise CameraEffectError(
            f"points must be (N, 2) finite pixels, got shape {pts.shape}")
    xd, yd = _distort_norm((pts[:, 0] - cx) / focal,
                           (pts[:, 1] - cy) / focal, *ks)
    return np.stack([xd * focal + cx, yd * focal + cy], axis=1)


def undistort_points(points, *, image_shape, k1=0.0, k2=0.0, k3=0.0,
                     p1=0.0, p2=0.0, center=None, focal_px=None):
    """Distorted pixel points (N,2) -> undistorted; exact inverse of
    distort_points (fixed-point, round-trip error ~1e-9 px)."""
    h, w, cx, cy, focal, ks = _lens_params(
        image_shape, center, focal_px, (k1, k2, k3, p1, p2))
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        raise CameraEffectError(
            f"points must be (N, 2) finite pixels, got shape {pts.shape}")
    x, y = _undistort_norm((pts[:, 0] - cx) / focal,
                           (pts[:, 1] - cy) / focal, *ks)
    return np.stack([x * focal + cx, y * focal + cy], axis=1)


def _sample(img, xs, ys, border):
    """Bilinear sample HxWxC at float coords; border black|edge."""
    h, w = img.shape[:2]
    if border == "edge":
        return _bilinear(img, np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1))
    valid = (0 <= xs) & (xs <= w - 1) & (0 <= ys) & (ys <= h - 1)
    out = _bilinear(img, np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1))
    return out * valid[..., None]


def lens_distortion(image, *, k1=0.0, k2=0.0, k3=0.0, p1=0.0, p2=0.0,
                    mode="distort", center=None, focal_px=None,
                    dispersion=0.0, fit=False, border="black"):
    """Warp an image through a Brown-Conrady lens (Blender Lens
    Distortion node + real camera model in one).

    mode='distort' renders the lens image (barrel k1<0: straight lines
    bow out, corners pulled in, black wedges at edges);
    mode='undistort' removes it (straightens lines, corners stretch).
    Inverse-mapped bilinear, so no holes.  ``dispersion`` adds lateral
    chromatic aberration: red/blue sample at (1+/-dispersion) the
    radial source offset (Blender dispersion; try 0.005-0.02).
    ``fit=True`` scales the warp so the whole source frame fits inside
    the output (no black wedges, Blender Fit).  ``border='edge'``
    clamps instead of black.  Alpha is warped with the green channel.
    """
    img = _image(image)
    h, w, cx, cy, focal, ks = _lens_params(
        img.shape[:2], center, focal_px, (k1, k2, k3, p1, p2))
    if mode not in ("distort", "undistort"):
        raise CameraEffectError(
            f"mode must be 'distort' or 'undistort', got {mode!r}")
    if border not in ("black", "edge"):
        raise CameraEffectError(
            f"border must be 'black' or 'edge', got {border!r}")
    disp = _num("dispersion", dispersion, -0.5, 0.5)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xn, yn = (xx - cx) / focal, (yy - cy) / focal
    if fit:
        # scale output coords down until the source border fits the frame
        bx = np.concatenate([xn[0], xn[-1], xn[:, 0], xn[:, -1]])
        by = np.concatenate([yn[0], yn[-1], yn[:, 0], yn[:, -1]])
        for _ in range(60):
            if mode == "distort":
                sx, sy, ok = _undistort_norm(bx, by, *ks,
                                             return_valid=True)
                if not ok.all():
                    over = 1.25
                    bx, by = bx / over, by / over
                    xn, yn = xn / over, yn / over
                    continue
            else:
                sx, sy = _distort_norm(bx, by, *ks)
            over = max(np.max(np.abs(sx)) / max(abs(xn).max(), 1e-9),
                       np.max(np.abs(sy)) / max(abs(yn).max(), 1e-9))
            if over <= 1.0:
                break
            bx, by = bx / over, by / over
            xn, yn = xn / over, yn / over
    if mode == "distort":
        sx, sy, valid = _undistort_norm(xn, yn, *ks, return_valid=True)
    else:
        sx, sy = _distort_norm(xn, yn, *ks)
        valid = np.ones_like(sx, dtype=bool)
    out = np.zeros_like(img)
    scales = (1.0 + disp, 1.0, 1.0 - disp)
    for c in range(3):
        src = img[..., c:c + 1]
        out[..., c:c + 1] = _sample(
            src, sx * scales[c] * focal + cx,
            sy * scales[c] * focal + cy, border)
    if img.shape[2] == 4:
        out[..., 3:4] = _sample(img[..., 3:4], sx * focal + cx,
                                sy * focal + cy, border)
    if border == "black":
        out *= valid[..., None]
    return out


# ----------------------------------------------------------- rolling shutter
_DIRECTIONS = ("top_to_bottom", "bottom_to_top",
               "left_to_right", "right_to_left")


def _readout_frac(shape, direction):
    """Per-pixel readout position 0..1 along the scan direction."""
    h, w = shape
    if direction not in _DIRECTIONS:
        raise CameraEffectError(
            f"direction must be one of {_DIRECTIONS}, got {direction!r}")
    if direction in ("top_to_bottom", "bottom_to_top"):
        frac = np.linspace(0.0, 1.0, h)[:, None] * np.ones((1, w))
    else:
        frac = np.ones((h, 1)) * np.linspace(0.0, 1.0, w)[None, :]
    if direction in ("bottom_to_top", "right_to_left"):
        frac = 1.0 - frac
    return frac


def rolling_shutter(image, velocity, *, readout=1.0,
                    direction="top_to_bottom", shutter=0.0,
                    samples: Optional[int] = None):
    """Rolling-shutter skew from a velocity field (Blender rolling
    shutter, in post): each scanline is exposed at its own time
    tau = (frac - 0.5) * readout frame intervals (middle line at the
    frame instant), so a moving vertical edge slants by
    vx*readout across the frame and pans shear.  ``velocity`` is
    (vx, vy) or HxWx2 px/frame.  ``shutter`` > 0 also integrates each
    line over that exposure fraction (rolling + motion blur).
    Gather approximation: occlusions use motion_blur_frames /
    rolling_shutter_frames for ground truth."""
    img = _image(image)
    h, w, _ = img.shape
    readout = _num("readout", readout, 0.0, 4.0)
    open_frac = _num("shutter", shutter, 0.0, 1.0)
    vel, _uniform = _field2(velocity, h, w, "velocity")
    if readout == 0 and open_frac == 0:
        return img
    if samples is None:
        span = np.hypot(vel[..., 0], vel[..., 1]).max() * open_frac
        n = int(np.clip(math.ceil(span * 2) + 1, 1, 65)) \
            if open_frac > 0 else 1
    elif isinstance(samples, int) and not isinstance(samples, bool) \
            and 1 <= samples <= 513:
        n = samples
    else:
        raise CameraEffectError(
            f"samples must be an int in [1, 513], got {samples!r}")
    tau = (_readout_frac((h, w), direction) - 0.5) * readout
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    accum = np.zeros_like(img[..., :3])
    offsets = np.linspace(-0.5, 0.5, n) * open_frac if n > 1 \
        else np.array([0.0])
    for dt in offsets:
        t = tau + dt
        accum += _bilinear(img[..., :3],
                           np.clip(xx - vel[..., 0] * t, 0, w - 1),
                           np.clip(yy - vel[..., 1] * t, 0, h - 1)) / n
    out = img.copy()
    out[..., :3] = accum
    return out


def rolling_shutter_frames(frames: Sequence, *, readout=1.0,
                           direction="top_to_bottom", exposure=0.0,
                           exposure_samples: int = 5):
    """Exact rolling shutter from sub-frames: frames span one frame
    interval in order; scanline at readout fraction f samples the
    sequence at time f*readout (interpolated between sub-frames), so
    rotation/deformation jello and wobble are real, not a velocity
    approximation.  ``exposure`` > 0 averages each line over that
    fraction of the interval after its readout instant (per-line
    motion blur).  readout=1: first line = frames[0], last = frames[-1].
    """
    frames = list(frames)
    if len(frames) < 2:
        raise CameraEffectError(
            "rolling_shutter_frames needs at least 2 sub-frames")
    imgs = [_image(f, f"frames[{i}]") for i, f in enumerate(frames)]
    shape = imgs[0].shape
    if any(im.shape != shape for im in imgs):
        raise CameraEffectError(
            f"all frames must share shape {shape}, got "
            f"{[im.shape for im in imgs]}")
    readout = _num("readout", readout, 0.0, 4.0)
    exposure = _num("exposure", exposure, 0.0, 1.0)
    if isinstance(exposure_samples, bool) \
            or not isinstance(exposure_samples, int) \
            or not 1 <= exposure_samples <= 65:
        raise CameraEffectError(
            f"exposure_samples must be an int in [1, 65], "
            f"got {exposure_samples!r}")
    h, w = shape[:2]
    frac = _readout_frac((h, w), direction)
    stack = np.stack([im[..., :3] for im in imgs])     # N,H,W,3
    n = len(imgs)

    def at_time(t):
        pos = np.clip(t, 0.0, 1.0) * (n - 1)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, n - 1)
        f = (pos - i0)[..., None]
        yy, xx = np.mgrid[0:h, 0:w]
        return stack[i0, yy, xx] * (1 - f) + stack[i1, yy, xx] * f

    t0 = frac * readout
    if exposure == 0:
        rgb = at_time(t0)
    else:
        rgb = np.zeros((h, w, 3))
        for dt in np.linspace(0.0, exposure, exposure_samples):
            rgb += at_time(t0 + dt) / exposure_samples
    out = imgs[0].copy()
    out[..., :3] = rgb
    return out


def describe() -> dict:
    return {
        "module": "camera_effects",
        "functions": {
            "circle_of_confusion": "thin-lens blur diameter (px or mm)",
            "dof_limits": "near/far/hyperfocal focus distances",
            "bokeh_kernel": "normalised disc / N-blade aperture kernel",
            "depth_of_field": "scatter DOF + bokeh from HxW depth metres",
            "motion_blur": "velocity-buffer blur, centred shutter",
            "motion_blur_frames": "temporal accumulation (reference)",
            "distort_points/undistort_points":
                "Brown-Conrady k1/k2/k3/p1/p2 point mapping",
            "lens_distortion":
                "barrel/pincushion warp + dispersion (CA) + fit",
            "rolling_shutter": "velocity-field scanline skew",
            "rolling_shutter_frames": "exact sub-frame jello/wobble",
        },
        "limits": [
            "DOF is single-depth-layer scatter: no disocclusion "
            "reconstruction behind blurred foreground",
            "velocity motion blur assumes linear motion over the shutter; "
            "use motion_blur_frames for rotation/deformation",
            "rolling_shutter velocity path is a gather (no occlusion); "
            "rolling_shutter_frames is the exact path",
            "alpha passes through untouched",
        ],
    }
