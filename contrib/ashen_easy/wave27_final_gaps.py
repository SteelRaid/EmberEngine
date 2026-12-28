"""ashen_easy.wave27_final_gaps -- final attempt: A14-2 beauty,
A18-4 4K60, A17-3 libraries.

Beauty (A14-2, eye only, NO self-flip): wave21 temple geometry
recoloured muted (desaturated teal/bronze-gold, warm stone), banners/
olive blobs/urns/braziers/stair gold balls removed (clutter), jagged
layered mountain ridges, rippled reflective water foreground, warm
low sun + full architecture shadows, blue-grey zenith -> warm horizon,
split-tone grade (cool shadows / warm highlights). Composition keeps
water + mountains + atmosphere in frame like upstream original.jpg
(wave26 cropped them out and kept saturated teal/gold).

4K60 (A18-4): incremental render path. Native 4K keyframe, then
half-res (1920x1080) renders upscaled 2x in Rust
(``wave27_rust_incr``, multithreaded) and composited over the
previous native frame in 32x32 dirty tiles: unchanged tiles keep
native detail, changed tiles take upscaled pixels. Honest tradeoffs
stated in proof: moving regions are half-res-soft, encode is still
CPU x264, realtime 60 fps is NOT claimed without measured
<=16.667 ms/frame end to end.

Libraries (A17-3): real external libraries, none vendored (100MB
cap): Alembic C++ 1.8.8 built from source (Ogawa; HDF5 off) with a
small C++ dump/write tool (``wave27_abc_tool.cpp``), assimp 5.3.1
(system libassimp + pyassimp) for Blend/FBX, pxr usd-core for USDC
read+write. ``library_status()`` reports what is actually present;
installs live outside the repo (see proof_wave27_final_gaps.py).
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

__all__ = ["build_beauty_scene", "grade_beauty", "BEAUTY_CAMERA",
           "upscale_tile_composite", "rust_incr_available",
           "library_status", "describe"]

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- beauty
_REMAP = {
    "#d99a35": ("#a8843f", 0.42, 0.75), "#b57e24": ("#7d6234", 0.62, 0.45),
    "#177e8a": ("#4a666c", 0.5, 0.3), "#0d4a55": ("#33565e", 0.4, 0.3),
    "#3d8b96": ("#466a76", 0.05, 0.05), "#6e4a26": ("#5f4630", 0.45, 0.8),
    "#e6d3ac": ("#cdbb98", 1.0, 0.0), "#f2e2c2": ("#d8c8a8", 1.0, 0.0),
    "#ffffff": ("#e2d8c2", 1.0, 0.0), "#dcc7a0": ("#c4ae88", 0.92, 0.0),
    "#e2cfa8": ("#cbb691", 0.9, 0.0), "#eadfc6": ("#d5c6a6", 0.88, 0.0),
    "#b39a72": ("#9c8663", 0.95, 0.0),
    "#3a6e4a": ("#4a5f4c", 0.95, 0.0), "#4a7f58": ("#55684f", 0.95, 0.0),
    "#2f5f42": ("#40543f", 0.95, 0.0), "#5c8f66": ("#5f7057", 0.95, 0.0),
}
_LEAF = ("#3a6e4a", "#4a7f58", "#2f5f42", "#5c8f66")
_RIDGES = ((0, 72, 17, 5, "#8b7a68"), (-18, 56, 12, 9, "#7c6a58"),
           (20, 48, 9, 14, "#6d5c4e"), (-38, 36, 6, 21, "#63544a"),
           (42, 38, 7, 33, "#6a5a4e"))
BEAUTY_CAMERA = {"eye": (-7.0, -24.0, 5.8), "target": (0.4, 4.4, 4.8),
                 "fov": 41}


def _jagged_ridge(width, depth, seed, peak):
    import numpy as np
    from ashen_core.geometry import triangles
    rng = np.random.default_rng(seed)
    n = 220
    xs = np.linspace(-width / 2, width / 2, n)
    hs = np.zeros(n)
    for _ in range(14):
        c = rng.uniform(-.5, .5) * width
        hs += rng.uniform(.3, 1) * np.exp(
            -((xs - c) / rng.uniform(6, 30)) ** 2)
    hs = peak * hs / hs.max() * (0.3 + 0.7 * np.abs(xs) / (width / 2))
    hs *= 1 + 0.18 * np.sin(xs * 0.55 + seed) + 0.10 * np.sin(xs * 1.7
                                                              + seed * 2)
    verts, faces, rows = [], [], 5
    for i, x in enumerate(xs):
        for r in range(rows):
            t = r / (rows - 1)
            verts.append((x, depth * t,
                          -1.5 + (hs[i] + 1.5)
                          * np.sin(np.pi * (0.15 + 0.7 * t)) ** 1.2
                          + rng.normal(0, 0.12)))
    for i in range(n - 1):
        for r in range(rows - 1):
            a, b = i * rows + r, (i + 1) * rows + r
            faces += [(a, b, b + 1), (a, b + 1, a + 1)]
    return triangles(verts, faces)


def build_beauty_scene(external: bool = True):
    """Muted temple-over-water scene. Returns (scene, camera, info)."""
    import numpy as np
    from ashen_core.scene import Camera, Material
    from ashen_easy import proof_wave21_a14_beauty as w21
    scene, _cam, info = w21.build_scene(detail=True, external=external)
    kept, dropped = [], 0
    for o in scene.objects:
        c = getattr(o.material, "color", None)
        p = np.asarray(o.position, float)
        drop = (
            c == "#146b78"                                   # banners
            or (c in _LEAF and p[2] > 4.5)                   # olive blobs
            or (c == "#5a4632" and abs(abs(p[0]) - 5.5) < 1.2
                and p[1] < 0)                                # olive trunks
            or getattr(o.material, "emissive_strength", 0) > 1.0  # braziers
            or (abs(abs(p[0]) - 5.9) < 0.1 and abs(p[1] + 2.15) < 0.1)
            or (c == "#d99a35" and p[1] < -2.6)              # stair balls
            or (p[1] >= 40 and c in ("#8a7358", "#7a644c", "#6b563f")))
        if drop:
            dropped += 1
            continue
        if c in _REMAP:
            nc, rough, metal = _REMAP[c]
            o.material = replace(o.material, color=nc, roughness=rough,
                                 metallic=metal)
            if c == "#3d8b96":                               # water ripple
                o.material = replace(o.material, normal_strength=0.38)
        try:
            pos = np.asarray(o.mesh.positions)
            if (pos.max(0) - pos.min(0)).max() < 40:
                o.casts_shadow = True
        except Exception:
            pass
        kept.append(o)
    scene.objects = kept
    for x, y, peak, seed, col in _RIDGES:
        scene.add(_jagged_ridge(280, 20, seed, peak),
                  Material(col, roughness=0.97, grain=0.25),
                  position=(x, y, 0), casts_shadow=False)
    scene.fog = 0.0024
    scene.ambient = 0.36
    scene.horizon = (0.70, 0.70, 0.64)
    scene.zenith = (0.16, 0.28, 0.42)
    d = np.array([-0.55, -0.38, 0.62])
    d = d / np.linalg.norm(d)
    scene.sun = replace(scene.sun, direction=tuple(d), power=2.6,
                        color=(1.0, 0.86, 0.68))
    camera = Camera.look_at(BEAUTY_CAMERA["eye"], BEAUTY_CAMERA["target"],
                            fov=BEAUTY_CAMERA["fov"])
    info = dict(info)
    info.update({"objects": len(scene.objects), "dropped_clutter": dropped,
                 "ridge_layers": len(_RIDGES), "palette": "muted",
                 "camera": BEAUTY_CAMERA})
    return scene, camera, info


def grade_beauty(img):
    """Muted split-tone grade: desat 0.94, soft contrast, cool
    shadows / warm highlights, gentle vignette."""
    import numpy as np
    f = np.asarray(img, float) / 255.0
    grey = f.mean(axis=2, keepdims=True)
    f = grey + (f - grey) * 0.94
    f = np.clip((f - 0.5) * 1.08 + 0.5, 0, 1)
    lum = f.mean(axis=2, keepdims=True)
    f = np.clip(f + (1 - lum) * np.array([-0.006, 0.0, 0.010])
                + lum * np.array([0.012, 0.004, -0.008]), 0, 1)
    h, w = f.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    dd = (x / w - 0.5) ** 2 + (y / h - 0.5) ** 2
    f = f * (1 - 0.20 * np.clip(dd - 0.12, 0, None))[..., None]
    return (np.clip(f, 0, 1) * 255).astype("uint8")


# ------------------------------------------------------- incremental 4K
_LIB = None
_TRIED = False
_CALLS = {"rust": 0, "python": 0}


def _load():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("ASHEN_WAVE27_INCR", "1").lower() in (
            "0", "off", "no", "false"):
        return None
    for cand in (os.environ.get("ASHEN_WAVE27_INCR_LIB"),
                 str(HERE / "libwave27_rust_incr.so"),
                 str(HERE / "wave27_rust_incr" / "target" / "release"
                     / "libwave27_rust_incr.so")):
        if cand and Path(cand).is_file():
            try:
                lib = ctypes.CDLL(cand)
                lib.ember_upscale_tile.restype = ctypes.c_int
                lib.ember_upscale_tile.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
                _LIB = lib
                return lib
            except OSError:
                continue
    return None


def rust_incr_available() -> bool:
    return _load() is not None


def upscale_tile_composite(prev, src_half, *, threshold: int = 6,
                           threads: int = 4):
    """prev HxWx3 native + src_half (H/2)x(W/2)x3 -> (out, stats).

    32x32 tiles: max-diff <= threshold keeps prev pixels (native
    detail), else upscaled pixels. W,H multiples of 32."""
    import numpy as np
    prev = np.ascontiguousarray(prev, dtype=np.uint8)
    src = np.ascontiguousarray(src_half, dtype=np.uint8)
    h, w = prev.shape[:2]
    if prev.ndim != 3 or prev.shape[2] != 3 or src.shape != (h // 2, w // 2, 3):
        raise ValueError(f"prev {prev.shape} vs src_half {src.shape}: "
                         "need HxWx3 and (H/2)x(W/2)x3")
    if w % 32 or h % 2:
        raise ValueError(f"W multiple of 32, H even required, got {w}x{h}")
    out = np.empty_like(prev)
    lib = _load()
    tiles_total = (w // 32) * ((h + 31) // 32)
    if lib is not None:
        changed = lib.ember_upscale_tile(
            prev.ctypes.data, src.ctypes.data, out.ctypes.data,
            w, h, int(threshold), max(1, threads))
        if changed < 0:
            raise ValueError("rust upscale_tile failed")
        _CALLS["rust"] += 1
    else:
        from PIL import Image
        up = np.asarray(Image.fromarray(src).resize((w, h),
                                                     Image.BILINEAR))
        d = np.abs(up.astype(int) - prev.astype(int)).max(axis=2)
        ph = ((h + 31) // 32) * 32
        dp = np.pad(d, ((0, ph - h), (0, 0)))
        td = dp.reshape(ph // 32, 32, w // 32, 32).max(axis=(1, 3))
        mask = np.repeat(np.repeat(td > threshold, 32, axis=0),
                         32, axis=1)[:h]
        out = np.where(mask[..., None], up, prev).astype(np.uint8)
        changed = int((td > threshold).sum())
        _CALLS["python"] += 1
    return out, {"changed_tiles": int(changed), "tiles_total": tiles_total,
                 "changed_frac": round(changed / tiles_total, 4),
                 "threshold": int(threshold), "rust": lib is not None}


# ------------------------------------------------------------- libraries
def library_status() -> dict[str, Any]:
    """What real external format libraries are importable/present."""
    import importlib.util
    import shutil
    ext = Path(os.environ.get(
        "ASHEN_WAVE27_EXTERNAL",
        str(Path.home() / "workspace" / "wave27_external")))
    abc_lib = ext / "install-abc" / "lib"
    status: dict[str, Any] = {"external_dir": str(ext)}
    status["alembic_cpp"] = {
        "installed": bool(list(abc_lib.glob("libAlembic*.so*")))
        if abc_lib.is_dir() else False,
        "lib_dir": str(abc_lib),
        "tool": str(ext / "abc_tool")}
    status["assimp"] = {
        "pyassimp": importlib.util.find_spec("pyassimp") is not None,
        "libassimp": bool(shutil.which("assimp")
                          or list(Path("/lib/x86_64-linux-gnu").glob(
                              "libassimp.so*")))}
    status["pxr_usd_core"] = {
        "pxr": importlib.util.find_spec("pxr") is not None}
    return status


def describe() -> dict[str, Any]:
    return {"beauty": "muted temple/water/mountains, eye only",
            "incr_4k": "native keyframe + half-res Rust upscale "
                       "dirty-tile composite",
            "rust_incr_available": rust_incr_available(),
            "calls": dict(_CALLS), "libraries": library_status()}
