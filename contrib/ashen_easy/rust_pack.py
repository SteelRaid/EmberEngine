"""ctypes bridge to the Rust packing crate in ./rust_pack (optional).

Build once:  cd rust_pack && cargo build --release
Then pack15 / pack15_transformed / pack30_transformed / expand_indexed /
pack_instances /
visible_mask / pack_glb_blob / pack_binary_stl / parse_binary_stl mirror
renderer._geometry, geometry._expanded, instancing._pack_instances and
formats.py binary writers, on NumPy buffers with no copy in.
`available()` is False (and callers keep the NumPy path) if unbuilt.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_LIB = None
_TRIED = False


def _load():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    here = Path(__file__).resolve().parent / "rust_pack"
    names = ["libashen_rust_pack.so", "libashen_rust_pack.dylib",
             "ashen_rust_pack.dll"]
    cands = [os.environ.get("ASHEN_RUST_PACK_LIB", "")]
    cands += [str(here / "target" / "release" / n) for n in names]
    for cand in cands:
        if cand and Path(cand).is_file():
            lib = ctypes.CDLL(cand)
            f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
            f64p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
            u32p = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
            u8p = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
            lib.ashen_pack15.restype = ctypes.c_int
            lib.ashen_pack15.argtypes = [f32p, f32p, ctypes.c_void_p, f32p,
                                         ctypes.c_size_t, f32p]
            lib.ashen_pack15_transformed.restype = ctypes.c_int
            lib.ashen_pack15_transformed.argtypes = [
                f32p, f32p, ctypes.c_void_p, f32p, f64p, f64p,
                ctypes.c_size_t, f32p]
            if hasattr(lib, "ashen_pack30_transformed"):  # older .so: skip
                lib.ashen_pack30_transformed.restype = ctypes.c_int
                lib.ashen_pack30_transformed.argtypes = [
                    f32p, f32p, ctypes.c_void_p, f32p, f64p, f64p,
                    ctypes.c_size_t, f32p, ctypes.c_void_p, ctypes.c_void_p]
            lib.ashen_expand_indexed.restype = ctypes.c_int
            lib.ashen_expand_indexed.argtypes = [
                f32p, ctypes.c_size_t, u32p, ctypes.c_size_t, ctypes.c_void_p,
                f32p, f32p, ctypes.c_void_p]
            if hasattr(lib, "ashen_transform_uvs"):  # wave34
                lib.ashen_transform_uvs.restype = ctypes.c_int
                lib.ashen_transform_uvs.argtypes = [
                    f64p, ctypes.c_size_t, f64p, ctypes.c_int, f32p]
                lib.ashen_transform_uvs_f32.restype = ctypes.c_int
                lib.ashen_transform_uvs_f32.argtypes = [
                    f32p, ctypes.c_size_t, f64p, ctypes.c_int, f32p]
            lib.ashen_pack_instances.restype = ctypes.c_int
            lib.ashen_pack_instances.argtypes = [
                f64p, f64p, f64p, f64p, ctypes.c_double, ctypes.c_size_t,
                f32p, f64p, f64p]
            lib.ashen_visible_mask.restype = ctypes.c_int
            lib.ashen_visible_mask.argtypes = [f64p, f64p, f64p,
                                               ctypes.c_size_t, u8p]
            lib.ashen_pack_glb_blob.restype = ctypes.c_int
            lib.ashen_pack_glb_blob.argtypes = [
                f32p, f32p, ctypes.c_void_p, ctypes.c_size_t,
                u32p, ctypes.c_size_t, u8p]
            lib.ashen_pack_binary_stl.restype = ctypes.c_int
            lib.ashen_pack_binary_stl.argtypes = [
                f32p, ctypes.c_size_t, u32p, ctypes.c_size_t, u8p]
            lib.ashen_parse_binary_stl.restype = ctypes.c_int64
            lib.ashen_parse_binary_stl.argtypes = [
                u8p, ctypes.c_size_t, f32p, ctypes.c_size_t]
            _LIB = lib
            return lib
    return None


def available() -> bool:
    return _load() is not None


def _lib():
    lib = _load()
    if lib is None:
        raise RuntimeError("rust_pack not built: cd rust_pack && cargo build --release")
    return lib


def _check(rc):
    if rc != 0:
        raise ValueError(f"rust_pack error {rc} "
                         "(-1 length, -2 degenerate, -3 singular, -4 index, -5 data)")


def _f32(a, cols):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != cols:
        raise ValueError(f"expected (N,{cols})")
    return a


def pack15(pos, normals, uvs, attrs):
    """(N,15) f32 upload chunk, same layout as renderer._geometry."""
    pos, normals = _f32(pos, 3), _f32(normals, 3)
    attrs = np.ascontiguousarray(attrs, dtype=np.float32).ravel()
    out = np.empty((len(pos), 15), dtype=np.float32)
    uvp = None
    if uvs is not None:
        uvs = _f32(uvs, 2)
        uvp = uvs.ctypes.data
    _check(_lib().ashen_pack15(pos, normals, uvp, attrs, len(pos), out))
    return out


def pack15_transformed(pos, normals, uvs, attrs, transform, position):
    """pack15 with world transform applied (renderer._geometry per object)."""
    pos, normals = _f32(pos, 3), _f32(normals, 3)
    attrs = np.ascontiguousarray(attrs, dtype=np.float32).ravel()
    t = np.ascontiguousarray(transform, dtype=np.float64).reshape(3, 3)
    p = np.ascontiguousarray(position, dtype=np.float64).ravel()
    out = np.empty((len(pos), 15), dtype=np.float32)
    uvp = None
    if uvs is not None:
        uvs = _f32(uvs, 2)
        uvp = uvs.ctypes.data
    _check(_lib().ashen_pack15_transformed(pos, normals, uvp, attrs, t, p,
                                           len(pos), out))
    return out


def pack30_transformed(pos, normals, uvs, consts, transform, position,
                       casters=False, centroid=False):
    """Current core chunk (N,30) f32: pos3 normal3 attrs7 uv2 pbr15.

    consts is the 22 broadcast material floats (attrs7 + pbr15).
    Returns (chunk, casters Nx3|None, centroid (3,) f64|None); this is
    the exact call ashen_core.renderer makes per instance (it writes
    into preallocated group slices instead of fresh arrays).
    """
    lib = _lib()
    if not hasattr(lib, "ashen_pack30_transformed"):
        raise RuntimeError("rust_pack .so predates pack30: cargo build --release")
    pos, normals = _f32(pos, 3), _f32(normals, 3)
    consts = np.ascontiguousarray(consts, dtype=np.float32).ravel()
    if len(consts) != 22:
        raise ValueError("consts must be 22 floats (attrs7 + pbr15)")
    t = np.ascontiguousarray(transform, dtype=np.float64).reshape(3, 3)
    p = np.ascontiguousarray(position, dtype=np.float64).ravel()
    out = np.empty((len(pos), 30), dtype=np.float32)
    cast = np.empty((len(pos), 3), dtype=np.float32) if casters else None
    cent = np.empty(3, dtype=np.float64) if centroid else None
    uvp = None
    if uvs is not None:
        uvp = _f32(uvs, 2).ctypes.data
    _check(lib.ashen_pack30_transformed(
        pos, normals, uvp, consts, t, p, len(pos), out,
        cast.ctypes.data if cast is not None else None,
        cent.ctypes.data if cent is not None else None))
    return out, cast, cent


def expand_indexed(verts, faces, uvs=None):
    """-> (pos, normals, uvs|None) expanded corners, geometry._expanded."""
    verts = _f32(verts, 3)
    faces = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
    nf = len(faces)
    pos = np.empty((nf * 3, 3), dtype=np.float32)
    nrm = np.empty((nf * 3, 3), dtype=np.float32)
    uvp = ouvp = None
    out_uv = None
    if uvs is not None:
        uvs = _f32(uvs, 2)
        out_uv = np.empty((nf * 3, 2), dtype=np.float32)
        uvp, ouvp = uvs.ctypes.data, out_uv.ctypes.data
    _check(_lib().ashen_expand_indexed(verts, len(verts), faces, nf, uvp,
                                       pos, nrm, ouvp))
    return pos, nrm, out_uv


def transform_uvs(uvs, scale=(1.0, 1.0), center=(0.5, 0.5),
                  offset=(0.0, 0.0), rotation_deg=0.0):
    """Texture.transform_uvs kernel: f64 math, f32 out (wave34)."""
    import math
    lib = _lib()
    if not hasattr(lib, "ashen_transform_uvs"):
        raise RuntimeError("rust_pack .so predates transform_uvs: "
                           "cargo build --release")
    arr = np.ascontiguousarray(uvs)
    if arr.ndim != 2 or arr.shape[1] != 2 \
            or arr.dtype not in (np.float32, np.float64):
        raise ValueError("expected (N,2) float32/float64")
    r = np.radians(rotation_deg)
    params = np.array([scale[0], scale[1], center[0], center[1],
                       offset[0], offset[1], np.cos(r), np.sin(r)])
    out = np.empty(arr.shape, dtype=np.float32)
    fn = lib.ashen_transform_uvs_f32 if arr.dtype == np.float32 \
        else lib.ashen_transform_uvs
    _check(fn(arr, len(arr), params, 1 if rotation_deg else 0, out))
    return out


def pack_instances(transforms, positions, attrs, local_centre, local_radius):
    """-> (rows (N,20) f32, centres (N,3) f64, radii (N,) f64)."""
    t = np.ascontiguousarray(transforms, dtype=np.float64).reshape(-1, 3, 3)
    p = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 3)
    a = np.ascontiguousarray(attrs, dtype=np.float64).reshape(-1, 7)
    c = np.ascontiguousarray(local_centre, dtype=np.float64).ravel()
    n = len(t)
    rows = np.empty((n, 20), dtype=np.float32)
    centres = np.empty((n, 3), dtype=np.float64)
    radii = np.empty(n, dtype=np.float64)
    _check(_lib().ashen_pack_instances(t, p, a, c, float(local_radius), n,
                                       rows, centres, radii))
    return rows, centres, radii


def visible_mask(centres, radii, planes):
    centres = np.ascontiguousarray(centres, dtype=np.float64).reshape(-1, 3)
    radii = np.ascontiguousarray(radii, dtype=np.float64).ravel()
    planes = np.ascontiguousarray(planes, dtype=np.float64).reshape(6, 4)
    out = np.empty(len(radii), dtype=np.uint8)
    _check(_lib().ashen_visible_mask(centres, radii, planes, len(radii), out))
    return out.astype(bool)


def pack_glb_blob(pos, normals, uvs, faces):
    """glTF binary blob bytes in formats.py chunk order."""
    pos, normals = _f32(pos, 3), _f32(normals, 3)
    faces = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
    nv, nf = len(pos), len(faces)
    size = nv * 24 + (nv * 8 if uvs is not None else 0) + nf * 12
    out = np.empty(size, dtype=np.uint8)
    uvp = None
    if uvs is not None:
        uvs = _f32(uvs, 2)
        uvp = uvs.ctypes.data
    _check(_lib().ashen_pack_glb_blob(pos, normals, uvp, nv, faces, nf, out))
    return out.tobytes()


def pack_binary_stl(verts, faces):
    verts = _f32(verts, 3)
    faces = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
    out = np.empty(84 + len(faces) * 50, dtype=np.uint8)
    _check(_lib().ashen_pack_binary_stl(verts, len(verts), faces,
                                        len(faces), out))
    return out.tobytes()


def parse_binary_stl(data: bytes):
    """-> expanded verts (3F,3) f32."""
    arr = np.frombuffer(data, dtype=np.uint8).copy()
    if len(arr) < 84:
        raise ValueError("bad binary STL")
    nf = int.from_bytes(data[80:84], "little")
    out = np.empty((nf * 3, 3), dtype=np.float32)
    rc = _lib().ashen_parse_binary_stl(arr, len(arr), out, nf)
    if rc < 0:
        _check(int(rc))
    return out
