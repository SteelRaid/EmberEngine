"""Rust scatter / instancing fast paths (100k instances), ctypes bridge.

Build once::

    cd rust_scatter && cargo build --release

Kernels mirror the Python references exactly (see rust_scatter/src/lib.rs):
``scatter.scatter_points`` (CPython-compatible MT19937, identical draw
order, spatial-hash min-distance instead of the O(n^2) scan),
``scatter.instance_on_points`` draws, ``ashen_core.Scene.add`` transforms
(Rz@Ry@Rx@diag(scale)), ``instancing._pack_instances`` 36-float rows, and
``instancing.visible_mask``. Same seed -> same points as pure Python.

``scatter_points`` / ``instancing._pack_instances`` use this automatically
for large inputs when built; everything falls back to Python when not.
Set ``ASHEN_RUST_SCATTER=0`` to force Python, or
``ASHEN_RUST_SCATTER_LIB=/path/to/lib`` for a specific build.

Agent-easy end to end (scatter -> instance rows, no per-instance Python)::

    from ashen_easy import rust_scatter
    out = rust_scatter.scatter_to_rows(
        100_000, size=(400, 400), seed=7, min_distance=1.0,
        weights=[3, 1], variant_attrs=[pine_attrs24, oak_attrs24],
        local_centre=(0, 0, 1.2), local_radius=1.6)
    out["rows"]      # (100000, 36) float32, instancing row layout
    out["centres"]   # (100000, 3) float64 bounding-sphere centres
    out["radii"]     # (100000,) float64
    out["variant"]   # (100000,) uint32 variant index per instance
    out["positions"] # (100000, 3) float64 scatter points
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

__all__ = ["available", "status", "scatter_arrays", "instance_draws",
           "transforms_trs", "pack36", "visible_mask", "scatter_to_rows",
           "SHAPES"]

SHAPES = {"rect": 0, "disc": 1, "ring": 2, "line": 3}
_LIB = None
_LIB_PATH = None
_TRIED = False


def _candidates():
    env = os.environ.get("ASHEN_RUST_SCATTER_LIB")
    if env:
        yield Path(env)
        return
    here = Path(__file__).resolve().parent
    for name in ("libashen_rust_scatter.so", "libashen_rust_scatter.dylib",
                 "ashen_rust_scatter.dll"):
        yield here / name
        yield here / "rust_scatter" / "target" / "release" / name


def _load():
    global _LIB, _LIB_PATH, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("ASHEN_RUST_SCATTER", "1").lower() in (
            "0", "off", "no", "false"):
        return None
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    vp, sz, i64, i32, f64s = (ctypes.c_void_p, ctypes.c_size_t,
                               ctypes.c_longlong, ctypes.c_int,
                               ctypes.c_double)
    for path in _candidates():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.ashen_scatter_version.restype = i32
            if lib.ashen_scatter_version() != 1:
                continue
            lib.ashen_scatter_points.restype = i64
            lib.ashen_scatter_points.argtypes = [
                i32, sz, sz, f64s, f64s, f64s, f64s, f64s, f64s, f64s,
                f64s, f64s, vp, sz, i64, f64, f64, f64]
            lib.ashen_instance_draws.restype = i32
            lib.ashen_instance_draws.argtypes = [
                sz, i64, vp, sz, i32, f64, f64s, f64s, f64s, f64s,
                u32, f64, f64]
            lib.ashen_transforms_trs.restype = i32
            lib.ashen_transforms_trs.argtypes = [f64, f64, sz, f64]
            lib.ashen_pack36.restype = i32
            lib.ashen_pack36.argtypes = [
                f64, f64, f64, sz, f64, f64s, sz, f32, f64, f64]
            if hasattr(lib, "ashen_pack36_indexed"):
                lib.ashen_pack36_indexed.restype = i32
                lib.ashen_pack36_indexed.argtypes = [
                    f64, f64, f64, u32, f64, f64s, sz, f32, f64, f64]
            lib.ashen_visible_mask.restype = i32
            lib.ashen_visible_mask.argtypes = [f64, f64, f64, sz, u8]
            _LIB, _LIB_PATH = lib, str(path)
            return lib
        except (OSError, AttributeError):
            continue
    return None


def available() -> bool:
    """True when the Rust scatter/instancing kernels are loaded."""
    return _load() is not None


def status() -> dict:
    lib = _load()
    return {"available": lib is not None, "path": _LIB_PATH,
            "version": lib.ashen_scatter_version() if lib else None,
            "disabled_by_env": os.environ.get(
                "ASHEN_RUST_SCATTER", "1").lower()
            in ("0", "off", "no", "false")}


def _lib():
    lib = _load()
    if lib is None:
        raise RuntimeError(
            "rust_scatter not built: cd rust_scatter && "
            "cargo build --release (or unset ASHEN_RUST_SCATTER=0)")
    return lib


def _check_seed(seed):
    if not isinstance(seed, int) or isinstance(seed, bool) \
            or not -(2 ** 63) <= seed < 2 ** 63:
        raise ValueError(
            f"Rust scatter needs an int seed in int64 range, got {seed!r}. "
            "String/huge seeds stay on the Python path.")
    return seed


def scatter_arrays(count, *, shape="rect", size=(20.0, 20.0),
                   center=(0, 0, 0), seed=0, min_distance=0.0, avoid=(),
                   height=0.0, radius=None, inner_radius=0.0,
                   attempts=None):
    """``scatter.scatter_points`` as NumPy arrays (identical results).

    Returns ``(positions (n,3) f64, random (n,) f64, uv (n,2) f64)``
    trimmed to the accepted count (``n <= count`` when spacing/avoid
    make ``count`` unreachable within ``attempts``; caller decides
    whether that is an error, like ``on_shortfall``).
    """
    lib = _lib()
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {sorted(SHAPES)}, got {shape!r}")
    count = int(count)
    if attempts is None:
        attempts = max(1000, count * 300)
    width, depth = float(size[0]), float(size[1])
    outer_r = float(radius) if radius is not None else width / 2
    zones = np.array([[float(z[0]), float(z[1]), float(z[-1])]
                      for z in avoid], dtype="f8").reshape(-1, 3)
    pos = np.empty((count, 3), dtype="f8")
    rnd = np.empty(count, dtype="f8")
    uv = np.empty((count, 2), dtype="f8")
    got = lib.ashen_scatter_points(
        SHAPES[shape], count, int(attempts),
        float(center[0]), float(center[1]),
        float(center[2]) if len(center) > 2 else 0.0,
        width, depth, outer_r, float(inner_radius), float(min_distance),
        float(height),
        zones.ctypes.data if len(zones) else None, len(zones),
        _check_seed(seed), pos, rnd, uv)
    if got < 0:
        raise RuntimeError("ashen_scatter_points rejected its arguments")
    return pos[:got], rnd[:got], uv[:got]


def _scale_spec(scale):
    """Classify a scatter scale spec -> (mode, params[6]); mirrors
    scatter._scale_draw's draw counts. Validation is the caller's."""
    if isinstance(scale, (int, float)):
        return 0, [float(scale)] + [0.0] * 5
    items = list(scale)
    if len(items) == 2 and all(isinstance(v, (int, float)) for v in items):
        return 1, [float(items[0]), float(items[1])] + [0.0] * 4
    if len(items) == 3 and all(isinstance(v, (int, float)) for v in items):
        return 2, [float(v) for v in items] + [0.0] * 3
    if len(items) == 3:
        params = []
        for axis in items:
            params += [float(axis[0]), float(axis[1])]
        return 3, params
    raise ValueError(f"bad scale spec {scale!r}: use a number, (low, high), "
                     "(sx, sy, sz) or per-axis ranges")


def instance_draws(n, *, seed=0, weights=None, scale=(0.8, 1.2),
                   rotation_z=(0.0, 360.0), tilt=0.0):
    """Per-point draws of ``scatter.instance_on_points`` as arrays.

    Returns ``(variant (n,) u32, scales (n,3) f64, rotations (n,3) f64
    degrees)``. ``weights=None`` means one variant (index 0, no draw),
    matching a non-mapping ``variants`` argument.
    """
    lib = _lib()
    n = int(n)
    w = (np.empty(0, dtype="f8") if weights is None
         else np.asarray(weights, dtype="f8"))
    mode, params = _scale_spec(scale)
    if isinstance(rotation_z, (int, float)):
        rot_lo = rot_hi = float(rotation_z)
    else:
        rot_lo, rot_hi = float(rotation_z[0]), float(rotation_z[1])
    if isinstance(tilt, (int, float)):
        tilt_lo = tilt_hi = float(tilt)
    else:
        tilt_lo, tilt_hi = float(tilt[0]), float(tilt[1])
    variant = np.empty(n, dtype="u4")
    scales = np.empty((n, 3), dtype="f8")
    rotations = np.empty((n, 3), dtype="f8")
    rc = lib.ashen_instance_draws(
        n, _check_seed(seed), w.ctypes.data if len(w) else None, len(w),
        mode, np.array(params, dtype="f8"), rot_lo, rot_hi, tilt_lo, tilt_hi,
        variant, scales, rotations)
    if rc != 0:
        raise RuntimeError("ashen_instance_draws rejected its arguments")
    return variant, scales, rotations


def transforms_trs(rotations, scales):
    """(n,3) degrees + (n,3) scales -> (n,3,3) f64 Rz@Ry@Rx@diag(scale),
    exactly ``ashen_core.Scene.add``'s transform."""
    lib = _lib()
    rot = np.ascontiguousarray(rotations, dtype="f8").reshape(-1, 3)
    scl = np.ascontiguousarray(scales, dtype="f8").reshape(-1, 3)
    out = np.empty((len(rot), 9), dtype="f8")
    rc = lib.ashen_transforms_trs(rot, scl, len(rot), out)
    if rc != 0:
        raise RuntimeError("ashen_transforms_trs rejected its arguments")
    return out.reshape(-1, 3, 3)


def pack36(transforms, positions, attrs, local_centre, local_radius,
           variant=None):
    """``instancing._pack_instances`` core: -> (rows (n,36) f32,
    centres (n,3) f64, radii (n,) f64).

    ``attrs`` is the 24 material/PBR floats for row[12:36] (see
    ``instancing._material_attrs``): one row broadcast to all
    instances, an ``(n, 24)`` array, or -- with ``variant`` an (n,)
    index array -- a ``(k, 24)`` per-variant table (no expanded copy).
    Raises ``ValueError`` on a singular transform, like NumPy.
    """
    lib = _lib()
    t = np.ascontiguousarray(transforms, dtype="f8").reshape(-1, 9)
    p = np.ascontiguousarray(positions, dtype="f8").reshape(-1, 3)
    a = np.ascontiguousarray(attrs, dtype="f8")
    rows = np.empty((len(p), 36), dtype="f4")
    centres = np.empty((len(p), 3), dtype="f8")
    radii = np.empty(len(p), dtype="f8")
    centre = np.asarray(local_centre, dtype="f8").reshape(3)
    if variant is not None:
        if a.ndim != 2 or a.shape[1] != 24:
            raise ValueError(f"variant attrs must be (k, 24), got {a.shape}")
        idx = np.ascontiguousarray(variant, dtype="u4").reshape(-1)
        if hasattr(lib, "ashen_pack36_indexed"):
            rc = lib.ashen_pack36_indexed(
                t, p, a, idx, centre, float(local_radius), len(p),
                rows, centres, radii)
        else:  # older .so: expand in NumPy, same result
            rc = lib.ashen_pack36(
                t, p, np.ascontiguousarray(a[idx]), 24, centre,
                float(local_radius), len(p), rows, centres, radii)
    else:
        if a.shape == (24,):
            stride = 0
        elif a.shape == (len(p), 24):
            stride = 24
        else:
            raise ValueError(f"attrs must be (24,) or ({len(p)}, 24), "
                             f"got {a.shape}")
        rc = lib.ashen_pack36(
            t, p, a, stride, centre,
            float(local_radius), len(p), rows, centres, radii)
    if rc == 1:
        raise ValueError("singular instance transform")
    if rc != 0:
        raise RuntimeError("ashen_pack36 rejected its arguments")
    return rows, centres, radii


def visible_mask(centres, radii, planes):
    """``instancing.visible_mask``: (n,) bool, True = may be visible."""
    lib = _lib()
    c = np.ascontiguousarray(centres, dtype="f8").reshape(-1, 3)
    r = np.ascontiguousarray(radii, dtype="f8").reshape(-1)
    pl = np.ascontiguousarray(planes, dtype="f8").reshape(24)
    out = np.empty(len(r), dtype="u1")
    rc = lib.ashen_visible_mask(c, r, pl, len(r), out)
    if rc != 0:
        raise RuntimeError("ashen_visible_mask rejected its arguments")
    return out.astype(bool)


def scatter_to_rows(count, *, variant_attrs, local_centre=(0, 0, 0),
                    local_radius=1.0, weights=None, scale=(0.8, 1.2),
                    rotation_z=(0.0, 360.0), tilt=0.0, instance_seed=None,
                    **scatter_kwargs):
    """Scatter + instance + pack in Rust: points straight to 36-float
    instance rows, no per-instance Python objects.

    ``variant_attrs`` is a list of 24-float material rows (one per
    variant; see ``instancing._material_attrs``) or a single 24-float
    row. ``weights`` picks variants like ``instance_on_points``.
    ``instance_seed`` defaults to the scatter ``seed``, mirroring
    ``scatter.scatter_instances`` (both RNGs seeded alike).
    Extra kwargs go to :func:`scatter_arrays`. Raises ``ValueError``
    if fewer than ``count`` points fit (raise size / lower
    min_distance, or call the pieces yourself for partial results).
    """
    pos, _rnd, _uv = scatter_arrays(count, **scatter_kwargs)
    if len(pos) < count:
        raise ValueError(
            f"Only {len(pos)} of {count} points fit. Fix one: raise size, "
            "lower count/min_distance, shrink avoid zones, or raise "
            "attempts=.")
    attrs = np.asarray(variant_attrs, dtype="f8")
    if attrs.shape == (24,):
        attrs = attrs.reshape(1, 24)
    if attrs.ndim != 2 or attrs.shape[1] != 24:
        raise ValueError(f"variant_attrs must be (24,) or (k, 24), "
                         f"got {attrs.shape}")
    if weights is None and len(attrs) > 1:
        weights = [1.0] * len(attrs)
    seed = scatter_kwargs.get("seed", 0)
    variant, scales, rotations = instance_draws(
        count, seed=seed if instance_seed is None else instance_seed,
        weights=weights, scale=scale, rotation_z=rotation_z, tilt=tilt)
    transforms = transforms_trs(rotations, scales)
    rows, centres, radii = pack36(
        transforms, pos, attrs, local_centre, local_radius,
        variant=variant)
    return {"rows": rows, "centres": centres, "radii": radii,
            "variant": variant, "positions": pos, "scales": scales,
            "rotations": rotations}
