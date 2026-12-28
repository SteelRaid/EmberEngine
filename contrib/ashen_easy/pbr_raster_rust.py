"""pbr_raster_rust: Rust tile-parallel f32 backend for pbr_raster.

Same scene/camera/options in, same dict out as ``pbr_raster.render``,
but the whole per-render pipeline (shadow map, G-buffer raster, SSAO,
GGX direct + split-sum IBL, SSR, fog, bloom, ACES/sRGB) runs in the
Rust crate ``rust/ashen_pbr_raster`` -- f32, cut into 64x64 tiles,
work-stealing across std threads, deterministic for any thread count.

    from pbr_raster import Scene, Camera, PBRMaterial, sphere, plane
    from pbr_raster_rust import render_rust, available
    out = render_rust(scene, camera, width=960, height=540)
    out["image"]   # uint8 sRGB beauty, same passes dict as render()

Build the shared library once (needs cargo, no network -- std only):

    sh rust/ashen_pbr_raster/build.sh     # -> ./_ashen_pbr_raster.so

Honest limits: arithmetic is f32 where the Python reference is f64, so
pixels match to within a couple of sRGB code values, not bit-for-bit
(measured in proof/pbr_raster_rust.json). The environment split-sum
data (prefiltered mips, irradiance, BRDF LUT) is still built by the
Python side and cached on the Environment across renders -- exactly as
in the pure-Python path, where that cost is also paid once; everything
per-render is Rust. If the .so is missing, render_rust raises with the
build command instead of silently falling back.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import numpy as np

try:  # package import (ashen_easy.pbr_raster_rust)
    from . import pbr_raster as _py
except ImportError:  # flat import (proofs put this dir on sys.path)
    import pbr_raster as _py

__all__ = ["render_rust", "available", "build_hint"]

_HERE = Path(__file__).resolve().parent
_LIB = None
_TRI_STRIDE = 26


def _load():
    global _LIB
    if _LIB is not None:
        return _LIB
    candidates = [
        os.environ.get("ASHEN_PBR_RASTER_LIB"),
        str(_HERE / "_ashen_pbr_raster.so"),
        str(_HERE / "rust" / "ashen_pbr_raster" / "target" / "release"
            / "libashen_pbr_raster.so"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            lib = ctypes.CDLL(path)
            lib.ashen_pbr_tri_stride.restype = ctypes.c_int
            if lib.ashen_pbr_tri_stride() != _TRI_STRIDE:
                raise RuntimeError(
                    f"{path}: tri stride {lib.ashen_pbr_tri_stride()} "
                    f"!= {_TRI_STRIDE}; rebuild with build.sh")
            lib.ashen_pbr_render.restype = ctypes.c_int
            lib.ashen_pbr_render.argtypes = (
                [ctypes.c_void_p] * 9
                + [ctypes.c_void_p] * 13)
            _LIB = lib
            return lib
    return None


def available():
    """True if the Rust shared library is built and loadable."""
    try:
        return _load() is not None
    except OSError:
        return False


def build_hint():
    return ("Rust pbr_raster backend not built; run: "
            f"sh {_HERE / 'rust' / 'ashen_pbr_raster' / 'build.sh'}")


def _pack_tris(items):
    """Scene items -> flat f32 triangles, stride 26 (see Rust header)."""
    chunks = []
    for mesh, mat in items:
        idx = np.asarray(mesh.indices)
        pos = np.asarray(mesh.positions, dtype=np.float64)[idx]   # (m,3,3)
        nor = np.asarray(mesh.normals, dtype=np.float64)[idx]
        m = len(idx)
        verts = np.concatenate([pos, nor], axis=2).reshape(m, 18)
        mat_row = np.concatenate([mat.albedo, [mat.roughness, mat.metallic],
                                  mat.emissive_rgb])
        chunks.append(np.concatenate(
            [verts, np.broadcast_to(mat_row, (m, 8))], axis=1))
    if not chunks:
        return np.zeros((0, _TRI_STRIDE), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def _ssao_kernel(samples=32, seed=7):
    """Identical kernel construction to pbr_raster.ssao_pass."""
    rng = np.random.default_rng(seed)
    kernel = rng.normal(size=(samples, 3))
    kernel[:, 2] = np.abs(kernel[:, 2])
    kernel /= np.linalg.norm(kernel, axis=1, keepdims=True)
    scale = np.linspace(0.1, 1.0, samples) ** 2
    kernel *= (0.1 + 0.9 * scale)[:, None]
    return np.ascontiguousarray(kernel, dtype=np.float32)


def render_rust(scene, camera, width=960, height=540, exposure=1.0,
                tonemap="aces", bloom=True, bloom_strength=0.55,
                bloom_threshold=1.0, ssao=True, ssao_strength=1.0,
                ssao_radius=0.35, ssr=True, background=True,
                fog_density=0.0, threads=0, tile=64):
    """Drop-in Rust equivalent of pbr_raster.render (same return dict).

    Extra kwargs: ``threads`` (0 = all cores) and ``tile`` (tile edge in
    pixels). Passes are float32 where the Python path returns float64.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(build_hint())
    tonemap_id = {"aces": 0, "reinhard": 1, "none": 2}.get(tonemap)
    if tonemap_id is None:
        raise ValueError(f"tonemap must be aces/reinhard/none, got {tonemap!r}")
    if scene.env is None:
        scene.env = _py.Environment.procedural_sky(
            sun_dir=scene.light.direction)
    env = scene.env
    # Split-sum data: built/cached by the Python Environment, as in the
    # pure-Python path (paid once per Environment, not per render).
    mips = env.prefiltered()
    irradiance = env.irradiance()
    lut = _py.brdf_lut()

    eye, right, up, fwd = camera.basis()
    tan_half = math.tan(math.radians(camera.fov_deg) / 2)
    fog_colour = env.background(np.array([[1.0, 0.02, 0.0]]))[0]
    light_radiance = np.array(scene.light.color) * scene.light.intensity

    params = np.zeros(40, dtype=np.float32)
    params[0:3], params[3:6] = eye, right
    params[6:9], params[9:12] = up, fwd
    params[12:21] = [tan_half, width / height, exposure, fog_density,
                     scene.ibl_intensity, bloom_strength, bloom_threshold,
                     ssao_strength, ssao_radius]
    params[21:24] = scene.light.direction
    params[24:27] = light_radiance
    params[27:30] = fog_colour

    tris = _pack_tris(scene._items)
    points = np.zeros((len(scene.point_lights), 8), dtype=np.float32)
    for i, pl in enumerate(scene.point_lights):
        points[i, 0:3] = pl.position
        points[i, 3:6] = pl.color
        points[i, 6] = pl.intensity
    points = np.ascontiguousarray(points)

    iparams = np.zeros(40, dtype=np.int32)
    iparams[0:13] = [width, height, len(tris), len(points),
                     bool(scene.light.shadows), bool(bloom), bool(ssao),
                     bool(ssr), bool(background), tonemap_id, 0,
                     int(threads), int(tile)]
    iparams[13:19] = [env.img.shape[1], env.img.shape[0],
                      irradiance.shape[1], irradiance.shape[0],
                      lut.shape[0], len(mips)]
    for i, mip in enumerate(mips):
        iparams[19 + 2 * i] = mip.shape[1]
        iparams[20 + 2 * i] = mip.shape[0]

    env32 = np.ascontiguousarray(env.img, dtype=np.float32)
    mips32 = np.ascontiguousarray(
        np.concatenate([m.reshape(-1) for m in mips]), dtype=np.float32)
    irr32 = np.ascontiguousarray(irradiance, dtype=np.float32)
    lut32 = np.ascontiguousarray(lut, dtype=np.float32)
    kernel = _ssao_kernel()

    def buf3():
        return np.zeros((height, width, 3), dtype=np.float32)

    def buf1():
        return np.zeros((height, width), dtype=np.float32)

    image = np.zeros((height, width, 3), dtype=np.uint8)
    hdr, albedo, normal = buf3(), buf3(), buf3()
    depth, rough, metal = buf1(), buf1(), buf1()
    ssao_buf, ssr_buf, ssr_w = buf1(), buf3(), buf1()
    bloom_buf, shadow, hdr_pre = buf3(), buf1(), buf3()

    def ptr(a):
        return a.ctypes.data_as(ctypes.c_void_p)

    rc = lib.ashen_pbr_render(
        ptr(tris), ptr(points), ptr(kernel), ptr(env32), ptr(mips32),
        ptr(irr32), ptr(lut32), ptr(params), ptr(iparams),
        ptr(image), ptr(hdr), ptr(albedo), ptr(normal), ptr(depth),
        ptr(rough), ptr(metal), ptr(ssao_buf), ptr(ssr_buf), ptr(ssr_w),
        ptr(bloom_buf), ptr(shadow), ptr(hdr_pre))
    if rc != 0:
        raise RuntimeError(f"ashen_pbr_render failed with code {rc}")

    return {
        "image": image, "hdr": hdr,
        "passes": {
            "albedo": albedo, "normal": normal, "depth": depth,
            "roughness": rough, "metallic": metal, "ssao": ssao_buf,
            "ssr": ssr_buf, "ssr_weight": ssr_w, "bloom": bloom_buf,
            "shadow": shadow, "hdr_pre_bloom": hdr_pre,
        },
    }
