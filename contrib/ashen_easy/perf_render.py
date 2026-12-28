"""perf_render: Phase-5 performance paths -- multithreaded CPU shading,
distributed multi-process tile rendering, dirty-tile incremental
re-render, progressive (incremental-spp) path tracing, an honest GPU
probe, and memory/performance benchmarks with exact numbers.

    from perf_render import (probe_gpu, select_backend,
                             render_pbr_tiled, DirtyTileRenderer,
                             progressive_pathtrace, benchmark_perf)
    print(probe_gpu())          # hardware GPU? llvmpipe? none?
    out = render_pbr_tiled(scene, camera, 1280, 720,
                           workers=4, mode="process")   # or "thread"
    inc = DirtyTileRenderer(1280, 720, tile=128)
    frame1 = inc.update(scene, camera)        # full shade
    frame2 = inc.update(moved_scene, camera)  # only dirty tiles reshade

What is real here, and what is not:

* The PBR G-buffer (pbr_raster._rasterize) is built once, serially --
  stated, not hidden. The per-pixel shading stage (GGX direct + IBL
  split-sum + background + fog, the numpy bulk of pbr_raster.render)
  is then split into tiles and run serially, on a thread pool (numpy
  ufuncs release the GIL on large arrays), or distributed over worker
  *processes* that read the G-buffer and write the HDR output through
  shared memory (no per-tile pickle of pixel data; fork start method,
  so the environment/LUT are inherited, not copied per tile). Tiled
  output is identical to float rounding
  (measured max diff ~1e-16, uint8 image identical) vs serial and matches
  pbr_raster.render(ssao=False, ssr=False, bloom=False,
  transmission=False, contact_shadows=False) to float rounding --
  screen-space neighbourhood passes (SSAO/SSR/bloom/transmission)
  are NOT in the tiled path because they need halo pixels; that is
  the honest scope, named in every result dict.
* Incremental: DirtyTileRenderer hashes each tile's G-buffer inputs;
  a scene edit that moves one object re-shades only the tiles whose
  inputs changed (identical to a full re-shade to float rounding). A lighting /
  environment / exposure change dirties every tile, correctly.
  progressive_pathtrace accumulates spp batches with a running mean
  and stops on a measured per-batch delta, so time-to-quality is
  paid for the noise actually present, not a fixed spp guess.
* GPU: probe_gpu() inspects /dev/dri, the Vulkan ICDs and
  moderngl. On a machine whose only device is Mesa llvmpipe (a CPU
  software rasteriser) it reports hardware_gpu=False and
  select_backend() refuses to call that a GPU path unless the caller
  explicitly passes allow_software_gl=True. gl_tonemap() runs a real
  GLSL ACES+sRGB pass through moderngl when a context can be made,
  and labels the renderer string it actually got -- llvmpipe
  numbers are software-GL numbers, never "GPU speedup".
* benchmark_perf() measures serial vs thread vs process shading,
  pathtrace Rust threads and Python workers, incremental dirty
  fraction, progressive stop, and memory (peak RSS delta, G-buffer
  bytes, shared-memory bytes vs the pickle bytes a naive pool would
  ship). Medians of repeats, exact numbers, no ratios without the
  raw milliseconds beside them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

try:
    from . import pbr_raster as _pr
except ImportError:  # direct-module use (proof scripts insert HERE)
    import pbr_raster as _pr

__all__ = [
    "probe_gpu", "select_backend", "gl_tonemap", "make_tiles", "Tile",
    "render_pbr_tiled", "shade_gbuffer", "DirtyTileRenderer",
    "progressive_pathtrace", "benchmark_perf", "rss_mb",
    "demo_pbr_scene",
]

_GBUFFER_KEYS = ("depth", "albedo", "normal", "roughness", "metallic",
                 "emissive", "world_pos")
_TILE_SCOPE = ("direct GGX + IBL split-sum + background + fog; "
               "SSAO/SSR/bloom/transmission/contact excluded (halo passes)")


def rss_mb():
    """Peak RSS of this process in MiB (ru_maxrss is KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------- GPU probe
_GPU_CACHE = None


def probe_gpu(refresh=False):
    """What graphics hardware is actually here? Never guesses.

    Returns dict(hardware_gpu, software_gl, devices, dri, vulkan,
    moderngl, verdict). llvmpipe / softpipe / SwiftShader count as
    software, not hardware, however fast they benchmark."""
    global _GPU_CACHE
    if _GPU_CACHE is not None and not refresh:
        return dict(_GPU_CACHE)
    dri = sorted(os.listdir("/dev/dri")) if os.path.isdir("/dev/dri") else []
    devices, vulkan = [], None
    exe = shutil.which("vulkaninfo")
    if exe:
        try:
            out = subprocess.run([exe, "--summary"], capture_output=True,
                                 text=True, timeout=25).stdout
            cur = {}
            for line in out.splitlines():
                line = line.strip()
                for key in ("deviceName", "deviceType", "driverName"):
                    if line.startswith(key):
                        cur[key] = line.split("=", 1)[1].strip()
                if "deviceUUID" in line and cur:
                    devices.append(cur)
                    cur = {}
            vulkan = {"devices": devices}
        except Exception as exc:  # probe failure is data, not a crash
            vulkan = {"error": repr(exc)}
    software_names = ("llvmpipe", "softpipe", "swiftshader", "cpu")
    hardware = [d for d in devices
                if "CPU" not in d.get("deviceType", "")
                and not any(s in d.get("deviceName", "").lower()
                            for s in software_names)]
    software = [d for d in devices if d not in hardware]
    try:
        import moderngl  # noqa: F401
        mgl = True
    except Exception:
        # moderngl often lives in ~/.local site-packages off sys.path
        import sys
        extra = os.path.expanduser(
            "~/.local/lib/python%d.%d/site-packages" % sys.version_info[:2])
        mgl = os.path.isdir(os.path.join(extra, "moderngl"))
    result = {
        "hardware_gpu": bool(hardware),
        "software_gl": bool(software),
        "devices": devices,
        "dri": dri,
        "vulkan": vulkan,
        "moderngl_importable_or_installed": bool(mgl),
        "verdict": (
            "hardware GPU present: " + ", ".join(
                d.get("deviceName", "?") for d in hardware)
            if hardware else
            "no hardware GPU; only software rasteriser(s): " + ", ".join(
                d.get("deviceName", "?") for d in software)
            if software else
            "no GPU device found (no /dev/dri, no Vulkan device)"),
    }
    _GPU_CACHE = result
    return dict(result)


def select_backend(prefer="auto", allow_software_gl=False, workers=None):
    """Pick a render backend honestly.

    prefer='gpu' with only llvmpipe present returns the CPU tile path
    and says why, unless allow_software_gl=True (then 'software-gl',
    labelled as such -- it is still CPU silicon)."""
    if prefer not in ("auto", "gpu", "cpu-thread", "cpu-process", "serial"):
        raise ValueError(
            f"prefer must be auto/gpu/cpu-thread/cpu-process/serial, "
            f"got {prefer!r}. Example: prefer='cpu-process'.")
    probe = probe_gpu()
    n = workers or min(8, os.cpu_count() or 1)
    if prefer == "serial":
        return {"backend": "serial", "workers": 1, "probe": probe,
                "reason": "caller asked for serial"}
    if prefer in ("cpu-thread", "cpu-process"):
        return {"backend": prefer, "workers": n, "probe": probe,
                "reason": "caller asked for " + prefer}
    if probe["hardware_gpu"]:
        return {"backend": "gpu", "workers": n, "probe": probe,
                "reason": probe["verdict"]}
    if allow_software_gl and probe["software_gl"]:
        return {"backend": "software-gl", "workers": n, "probe": probe,
                "reason": "software GL explicitly allowed; this is "
                          "llvmpipe on CPU, not GPU acceleration"}
    return {"backend": "cpu-process", "workers": n, "probe": probe,
            "reason": probe["verdict"] + "; falling back to distributed "
                      "CPU tiles instead of faking a GPU path"}


def gl_tonemap(hdr, exposure=1.0):
    """Real GLSL ACES+sRGB tonemap via moderngl, renderer labelled.

    Returns (uint8 image, info). Raises RuntimeError with the actual
    failure if no GL context can be created -- callers must not
    silently substitute and still call it GL."""
    import sys
    extra = os.path.expanduser(
        "~/.local/lib/python%d.%d/site-packages" % sys.version_info[:2])
    if extra not in sys.path and os.path.isdir(extra):
        sys.path.insert(0, extra)
    try:
        import moderngl
    except Exception as exc:
        raise RuntimeError(f"moderngl unavailable: {exc!r}") from exc
    hdr = np.ascontiguousarray(hdr, dtype=np.float32)
    h, w = hdr.shape[:2]
    ctx = None
    errors = []
    for kwargs in ({"standalone": True, "backend": "egl"},
                   {"standalone": True}):
        try:
            ctx = moderngl.create_context(**kwargs)
            break
        except Exception as exc:
            errors.append(f"{kwargs}: {exc!r}")
    if ctx is None:
        raise RuntimeError("no GL context: " + "; ".join(errors))
    try:
        renderer = ctx.info.get("GL_RENDERER", "?")
        prog = ctx.program(
            vertex_shader="""
                #version 330
                in vec2 in_pos; out vec2 uv;
                void main(){ uv = in_pos*0.5+0.5;
                             gl_Position = vec4(in_pos,0.0,1.0); }""",
            fragment_shader="""
                #version 330
                uniform sampler2D hdr; uniform float exposure;
                in vec2 uv; out vec4 frag;
                vec3 aces(vec3 x){ return clamp(
                    x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14), 0.0, 1.0); }
                void main(){
                    vec3 c = aces(texture(hdr, uv).rgb * exposure);
                    c = pow(c, vec3(1.0/2.2));
                    frag = vec4(c, 1.0); }""")
        tex = ctx.texture((w, h), 3, hdr.tobytes(), dtype="f4")
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        fbo = ctx.framebuffer(color_attachments=[ctx.texture((w, h), 4)])
        vbo = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3],
                                  dtype=np.float32).tobytes())
        vao = ctx.vertex_array(prog, [(vbo, "2f", "in_pos")])
        prog["exposure"].value = float(exposure)
        tex.use(0)
        fbo.use()
        t0 = time.perf_counter()
        vao.render(moderngl.TRIANGLES)
        ctx.finish()
        raw = fbo.read(components=3)
        ms = (time.perf_counter() - t0) * 1000.0
        img = np.frombuffer(raw, np.uint8).reshape(h, w, 3)[::-1].copy()
        software = any(s in renderer.lower()
                       for s in ("llvmpipe", "softpipe", "swiftshader"))
        return img, {"renderer": renderer, "software_gl": software,
                     "hardware_gpu": not software, "gl_ms": round(ms, 3),
                     "note": "software GL on CPU -- not GPU acceleration"
                     if software else "hardware GL"}
    finally:
        ctx.release()


# ---------------------------------------------------------------- tiles
@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def pixels(self):
        return (self.x1 - self.x0) * (self.y1 - self.y0)


def make_tiles(width, height, tile=128):
    """Deterministic tile grid covering the frame exactly once."""
    if width < 1 or height < 1 or tile < 8:
        raise ValueError(
            f"need width,height>=1 and tile>=8, got {width}x{height} "
            f"tile={tile}. Example: make_tiles(1280, 720, 128).")
    return [Tile(x, y, min(x + tile, width), min(y + tile, height))
            for y in range(0, height, tile)
            for x in range(0, width, tile)]


def _shade_ctx(scene, camera, g, width, height, exposure, background,
               fog_density):
    if scene.env is None:
        scene.env = _pr.Environment.procedural_sky(
            sun_dir=scene.light.direction)
    env = scene.env
    env.prefiltered()          # build IBL once, before any fork/threads
    env.irradiance()
    _pr.brdf_lut()
    L = np.asarray(scene.light.direction, float)
    L = L / np.linalg.norm(L)
    smap = (_pr._shadow_map(scene._items, L)
            if scene.light.shadows and scene._items else None)
    # Full-frame shadow factor: a moved occluder changes shading in
    # tiles its own G-buffer never touched, so the factor itself is
    # a tile input (hashed by DirtyTileRenderer), not just the map.
    shadow = (_pr._shadow_factor(smap, g["world_pos"], g["normal"], L)
              if smap is not None else np.ones_like(g["depth"]))
    return {
        "env": env, "light_dir": L,
        "light_radiance": np.array(scene.light.color) * scene.light.intensity,
        "point_lights": [(np.asarray(p.position, float),
                          np.array(p.color) * p.intensity)
                         for p in scene.point_lights],
        "ibl_intensity": scene.ibl_intensity, "exposure": exposure,
        "background": background, "fog_density": fog_density,
        "smap": smap, "shadow": shadow, "eye": g["eye"], "right": g["right"],
        "up": g["up"], "fwd": g["fwd"], "tan_half": g["tan_half"],
        "width": width, "height": height,
    }


def _shade_tile(g, ctx, tile):
    """Shade one tile of a G-buffer. Pure per-pixel math: any tile
    size / worker count gives pixels identical to float rounding. Mirrors
    pbr_raster.render with ao=contact=1 and no halo passes."""
    ys, xs = slice(tile.y0, tile.y1), slice(tile.x0, tile.x1)
    depth, N, albedo = g["depth"][ys, xs], g["normal"][ys, xs], \
        g["albedo"][ys, xs]
    rough = np.clip(g["roughness"][ys, xs], 0.03, 1.0)
    metal = g["metallic"][ys, xs]
    wpos = g["world_pos"][ys, xs]
    hit = np.isfinite(depth)
    V = ctx["eye"] - wpos
    V = V / np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-9)
    ndotv = np.clip((N * V).sum(-1), 0, 1)
    f0 = 0.04 * (1 - metal[..., None]) + albedo * metal[..., None]
    hdr = np.zeros(depth.shape + (3,))
    shadow = ctx["shadow"][ys, xs] if "shadow" in ctx else (
        _pr._shadow_factor(ctx["smap"], wpos, N, ctx["light_dir"])
        if ctx["smap"] is not None else np.ones_like(depth))
    lights = [(np.broadcast_to(ctx["light_dir"], N.shape),
               ctx["light_radiance"], shadow)]
    for pos, radiance in ctx["point_lights"]:
        to_l = pos - wpos
        dist = np.linalg.norm(to_l, axis=-1, keepdims=True)
        lights.append((to_l / np.maximum(dist, 1e-6),
                       radiance / np.maximum(dist[..., 0] ** 2, 0.01)[..., None],
                       np.ones_like(depth)))
    for Ldir, radiance, atten in lights:
        H = Ldir + V
        H = H / np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-9)
        ndotl = np.clip((N * Ldir).sum(-1), 0, 1)
        ndoth = np.clip((N * H).sum(-1), 0, 1)
        vdoth = np.clip((V * H).sum(-1), 0, 1)
        D = _pr.ggx_d(ndoth, rough)
        G = _pr.smith_g(ndotv, ndotl, rough)
        F = _pr.fresnel_schlick(vdoth[..., None], f0)
        spec = np.minimum(D[..., None] * G[..., None] * F
                          / np.maximum(4 * ndotv * ndotl, 1e-3)[..., None],
                          40.0)
        kd = (1 - F) * (1 - metal[..., None])
        hdr += (kd * albedo / math.pi + spec) * radiance \
            * ndotl[..., None] * atten[..., None]
    env = ctx["env"]
    refl = 2 * (N * V).sum(-1, keepdims=True) * N - V
    prefiltered = env.sample_prefiltered(refl, rough)
    lut = _pr._sample_lut(ndotv, rough)
    F_ibl = _pr._fresnel_roughness(ndotv[..., None], f0, rough[..., None])
    spec_ibl = prefiltered * (F_ibl * lut[..., 0:1] + lut[..., 1:2])
    irradiance = env.sample_irradiance(N)
    kd_ibl = (1 - F_ibl) * (1 - metal[..., None])
    hdr += (kd_ibl * albedo * irradiance / math.pi + spec_ibl) \
        * ctx["ibl_intensity"]
    hdr += g["emissive"][ys, xs]
    hdr = np.where(hit[..., None], hdr, 0.0)
    if ctx["background"]:
        yy, xx = np.mgrid[tile.y0:tile.y1, tile.x0:tile.x1]
        w, h = ctx["width"], ctx["height"]
        ndc_x = (xx + 0.5) / w * 2 - 1
        ndc_y = 1 - (yy + 0.5) / h * 2
        dirs = (ctx["right"] * (ndc_x * ctx["tan_half"] * w / h)[..., None]
                + ctx["up"] * (ndc_y * ctx["tan_half"])[..., None]
                + ctx["fwd"])
        dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
        hdr = np.where(hit[..., None], hdr, env.background(dirs))
    if ctx["fog_density"] > 0:
        fog_col = env.background(np.array([[1.0, 0.02, 0.0]]))[0]
        f = 1 - np.exp(-ctx["fog_density"] * np.where(hit, depth, 60.0))
        hdr = hdr * (1 - f[..., None]) + fog_col * f[..., None]
    return hdr


# ------------------------------------------------- distributed tile workers
# Fork-inherited globals: set in the parent before ProcessPoolExecutor
# starts, so workers inherit env/LUT/G-buffer views without pickling
# pixel data. G-buffer + output themselves live in shared memory.
_PROC = {}


def _proc_shade_tile(tile):
    t0 = time.perf_counter()
    hdr = _shade_tile(_PROC["g"], _PROC["ctx"], tile)
    _PROC["out"][tile.y0:tile.y1, tile.x0:tile.x1] = hdr
    return (tile, (time.perf_counter() - t0) * 1000.0, os.getpid())


def _shm_array(arr):
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
    view = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
    view[:] = arr
    return shm, view


def shade_gbuffer(g, ctx, tiles=None, workers=1, mode="serial",
                  tile=128, only_tiles=None):
    """Shade a G-buffer into HDR. mode: serial | thread | process.

    Returns (hdr, stats). Process mode is distributed rendering on
    this machine: worker processes, shared-memory G-buffer + output,
    dynamic tile dispatch (executor map over cost-sorted tiles).
    only_tiles restricts shading to a subset (incremental path);
    untouched pixels stay zero here -- the caller composites."""
    h, w = g["depth"].shape
    all_tiles = tiles if tiles is not None else make_tiles(w, h, tile)
    todo = list(only_tiles) if only_tiles is not None else list(all_tiles)
    if mode not in ("serial", "thread", "process"):
        raise ValueError(f"mode must be serial/thread/process, got "
                         f"{mode!r}. Example: mode='process'.")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    # Largest tiles first: better load balance under dynamic dispatch.
    todo.sort(key=lambda t: -t.pixels)
    hdr = np.zeros((h, w, 3))
    per_tile, pids, shm_bytes = [], set(), 0
    t0 = time.perf_counter()
    if mode == "serial" or workers == 1 or len(todo) <= 1:
        for t in todo:
            ts = time.perf_counter()
            hdr[t.y0:t.y1, t.x0:t.x1] = _shade_tile(g, ctx, t)
            per_tile.append((time.perf_counter() - ts) * 1000.0)
        mode_used = "serial"
    elif mode == "thread":
        def job(t):
            ts = time.perf_counter()
            out = _shade_tile(g, ctx, t)
            return t, out, (time.perf_counter() - ts) * 1000.0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for t, out, ms in pool.map(job, todo):
                hdr[t.y0:t.y1, t.x0:t.x1] = out
                per_tile.append(ms)
        mode_used = "thread"
    else:
        import multiprocessing as mp
        shms, g_shm = [], {}
        for key in _GBUFFER_KEYS:
            shm, view = _shm_array(np.ascontiguousarray(g[key]))
            shms.append(shm)
            g_shm[key] = view
            shm_bytes += g[key].nbytes
        out_shm, out_view = _shm_array(hdr)
        shms.append(out_shm)
        shm_bytes += hdr.nbytes
        _PROC.update(g=g_shm, ctx=ctx, out=out_view)
        try:
            with ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=mp.get_context("fork")) as pool:
                for _t, ms, pid in pool.map(_proc_shade_tile, todo):
                    per_tile.append(ms)
                    pids.add(pid)
            hdr = np.array(out_view)
        finally:
            _PROC.clear()
            for shm in shms:
                shm.close()
                shm.unlink()
        mode_used = "process"
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = {
        "mode": mode_used, "workers": workers if mode_used != "serial" else 1,
        "tiles_shaded": len(todo), "tiles_total": len(all_tiles),
        "wall_ms": round(wall_ms, 3),
        "tile_ms_median": round(float(np.median(per_tile)), 3) if per_tile else 0.0,
        "tile_ms_max": round(max(per_tile), 3) if per_tile else 0.0,
        "tile_ms_sum": round(sum(per_tile), 3),
        "parallel_efficiency": round(
            sum(per_tile) / (wall_ms * max(1, workers)), 3)
        if mode_used != "serial" and wall_ms else None,
        "worker_pids": sorted(pids),
        "shared_memory_bytes": shm_bytes,
        "scope": _TILE_SCOPE,
    }
    return hdr, stats


def render_pbr_tiled(scene, camera, width=1280, height=720, workers=4,
                     mode="process", tile=128, exposure=1.0,
                     background=True, fog_density=0.0):
    """Full tiled PBR render: serial G-buffer + parallel shading.

    Returns dict(image uint8, hdr, stats) where stats split raster_ms
    (serial, honest) from shade wall_ms, so the parallel speedup is
    never credited with the serial part (Amdahl, in the open)."""
    t0 = time.perf_counter()
    if scene.env is None:
        scene.env = _pr.Environment.procedural_sky(
            sun_dir=scene.light.direction)
    g = _pr._rasterize(scene._items, camera, width, height)
    raster_ms = (time.perf_counter() - t0) * 1000.0
    tc = time.perf_counter()
    ctx = _shade_ctx(scene, camera, g, width, height, exposure,
                     background, fog_density)
    ctx_ms = (time.perf_counter() - tc) * 1000.0
    hdr, stats = shade_gbuffer(g, ctx, workers=workers, mode=mode,
                               tile=tile)
    image, _final, _bloom = _pr._finish_image(
        hdr, exposure, "aces", False, 0.55, 1.0)
    stats.update({
        "raster_ms_serial": round(raster_ms, 3),
        "ctx_ms_serial_shadow_env": round(ctx_ms, 3),
        "total_ms": round(raster_ms + ctx_ms + stats["wall_ms"], 3),
        "width": width, "height": height, "tile": tile,
        "gbuffer_bytes": int(sum(g[k].nbytes for k in _GBUFFER_KEYS)),
    })
    return {"image": image, "hdr": hdr, "stats": stats, "gbuffer": g}


# ------------------------------------------------------------- incremental
def _tile_hash(g, tile, shadow=None):
    h = hashlib.blake2b(digest_size=16)
    if shadow is not None:  # occluder moves dirty shadowed tiles too
        h.update(np.ascontiguousarray(
            shadow[tile.y0:tile.y1, tile.x0:tile.x1]).tobytes())
    for key in _GBUFFER_KEYS:
        arr = np.ascontiguousarray(
            g[key][tile.y0:tile.y1, tile.x0:tile.x1])
        # inf depth hashes fine as bytes; NaN would too (bit pattern).
        h.update(arr.tobytes())
    return h.digest()


def _ctx_fingerprint(scene, camera, exposure, background, fog_density):
    parts = [repr(scene.light), repr(scene.point_lights),
             repr(scene.ibl_intensity), repr(camera), repr(exposure),
             repr(background), repr(fog_density),
             str(id(scene.env)),
             None if scene.env is None else
             hashlib.blake2b(scene.env.img.tobytes(),
                             digest_size=8).hexdigest(),
             len(scene._items)]
    return hashlib.blake2b(repr(parts).encode(), digest_size=16).digest()


class DirtyTileRenderer:
    """Incremental re-render: re-shade only tiles whose G-buffer
    inputs changed since the last frame (object moved/edited).
    Lighting/env/camera/exposure changes dirty everything -- the
    fingerprint says so instead of silently reusing stale pixels.
    Output is identical to a full re-shade to float rounding of the same frame."""

    def __init__(self, width, height, tile=128, workers=4, mode="thread"):
        self.width, self.height, self.tile = width, height, tile
        self.workers, self.mode = workers, mode
        self.tiles = make_tiles(width, height, tile)
        self._hashes = None
        self._fingerprint = None
        self._hdr = None
        self.frames = 0

    def update(self, scene, camera, exposure=1.0, background=True,
               fog_density=0.0):
        t0 = time.perf_counter()
        if scene.env is None:
            scene.env = _pr.Environment.procedural_sky(
                sun_dir=scene.light.direction)
        g = _pr._rasterize(scene._items, camera, self.width, self.height)
        raster_ms = (time.perf_counter() - t0) * 1000.0
        fp = _ctx_fingerprint(scene, camera, exposure, background,
                              fog_density)
        tc = time.perf_counter()
        ctx = _shade_ctx(scene, camera, g, self.width, self.height,
                         exposure, background, fog_density)
        ctx_ms = (time.perf_counter() - tc) * 1000.0
        th = time.perf_counter()
        hashes = [_tile_hash(g, t, ctx["shadow"]) for t in self.tiles]
        hash_ms = (time.perf_counter() - th) * 1000.0
        if self._hdr is None or fp != self._fingerprint:
            dirty = list(self.tiles)
            reason = "first frame" if self._hdr is None else \
                "lighting/env/camera/exposure changed"
        else:
            dirty = [t for t, hh, old in zip(self.tiles, hashes,
                                              self._hashes) if hh != old]
            reason = "gbuffer tiles changed"
        if dirty:
            fresh, stats = shade_gbuffer(
                g, ctx, tiles=self.tiles, workers=self.workers,
                mode=self.mode, only_tiles=dirty)
            if self._hdr is None:
                self._hdr = fresh
            else:
                for t in dirty:
                    self._hdr[t.y0:t.y1, t.x0:t.x1] = \
                        fresh[t.y0:t.y1, t.x0:t.x1]
        else:
            stats = {"mode": self.mode, "wall_ms": 0.0,
                     "tiles_shaded": 0, "tiles_total": len(self.tiles)}
        self._hashes, self._fingerprint = hashes, fp
        self.frames += 1
        image, _f, _b = _pr._finish_image(self._hdr, exposure, "aces",
                                          False, 0.55, 1.0)
        stats.update({
            "dirty_tiles": len(dirty), "dirty_reason": reason,
            "dirty_frac": round(len(dirty) / len(self.tiles), 4),
            "raster_ms_serial": round(raster_ms, 3),
            "hash_ms": round(hash_ms, 3),
            "ctx_ms_serial_shadow_env": round(ctx_ms, 3),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "frame": self.frames, "scope": _TILE_SCOPE,
        })
        return {"image": image, "hdr": self._hdr.copy(), "stats": stats,
                "dirty": dirty}


def progressive_pathtrace(scene, camera, width=192, height=108,
                          batch_spp=4, max_spp=64, delta_threshold=0.004,
                          seed=1, threads=None, backend="auto"):
    """Incremental path tracing: accumulate spp batches (independent
    seeds) into a running mean; stop when the batch-to-batch mean
    absolute delta of the accumulated image falls below threshold.
    Returns (pixels (H,W,3) float64, stats with per-batch deltas)."""
    try:
        from . import pathtrace as _pt
    except ImportError:
        import pathtrace as _pt
    if batch_spp < 1 or max_spp < batch_spp:
        raise ValueError(f"need 1<=batch_spp<=max_spp, got "
                         f"{batch_spp}/{max_spp}")
    acc, taken, batches, t0 = None, 0, [], time.perf_counter()
    while taken < max_spp:
        spp = min(batch_spp, max_spp - taken)
        img = _pt.render(scene, camera, width=width, height=height,
                         spp=spp, seed=seed + 7919 * len(batches),
                         threads=threads, backend=backend)
        px = np.asarray(img.pixels, dtype=np.float64).reshape(
            height, width, 3)
        prev = None if acc is None else acc / taken
        acc = px * spp if acc is None else acc + px * spp
        taken += spp
        cur = acc / taken
        delta = None if prev is None else float(np.abs(cur - prev).mean())
        batches.append({"spp_total": taken, "batch_spp": spp,
                        "mean_abs_delta": None if delta is None
                        else round(delta, 6),
                        "backend": img.backend, "threads": img.threads})
        if delta is not None and delta < delta_threshold:
            break
    stats = {"spp_used": taken, "max_spp": max_spp,
             "stopped_early": taken < max_spp,
             "delta_threshold": delta_threshold, "batches": batches,
             "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
    return acc / taken, stats


# ------------------------------------------------------------------ scenes
def demo_pbr_scene(moved=0.0):
    """Deterministic PBR scene for benchmarks/proof. `moved` shifts
    one sphere, for the dirty-tile incremental measurement."""
    sun = (0.55, 0.75, 0.35)
    scene = _pr.Scene(
        env=_pr.Environment.procedural_sky(sun_dir=sun, width=256),
        ibl_intensity=0.85)
    scene.light = _pr.DirectionalLight(direction=sun, intensity=3.2)
    scene.point_lights = [_pr.PointLight(
        position=(-2.6, 1.8, 1.6), color=(0.45, 0.6, 1.0), intensity=7.0)]
    scene.add(_pr.plane(30), _pr.PBRMaterial("#3a3f46", roughness=0.25,
                                             metallic=0.1))
    for i, r in enumerate([0.08, 0.25, 0.45, 0.7, 0.95]):
        scene.add(_pr.sphere(0.45, 36, 24),
                  _pr.PBRMaterial("#d4a24a", roughness=r, metallic=1.0),
                  position=(-2.2 + i * 1.1, 0.45, -1.2))
    scene.add(_pr.sphere(0.55, 40, 28),
              _pr.PBRMaterial("#b81f24", roughness=0.15),
              position=(-1.4 + moved, 0.55, 0.6))
    scene.add(_pr.box((0.9, 1.4, 0.9)),
              _pr.PBRMaterial("#2850a0", roughness=0.4),
              position=(1.5, 0.7, -0.2))
    scene.add(_pr.cylinder(0.35, 1.1, 32),
              _pr.PBRMaterial("#e8e6e1", roughness=0.6),
              position=(0.2, 0.55, 0.9))
    camera = _pr.Camera(position=(0, 1.7, 4.6), look_at=(0, 0.55, -0.3),
                        fov_deg=45)
    return scene, camera


# --------------------------------------------------------------- benchmark
def _median(xs):
    return float(np.median(xs)) if xs else None


def benchmark_perf(width=1280, height=720, tile=128, repeats=3,
                   pathtrace_size=(320, 180), pathtrace_spp=16,
                   include_pathtrace=True, include_gl=True):
    """Exact-number benchmark: serial vs thread vs process shading
    (interleaved repeats, medians), dirty-tile incremental,
    progressive pathtrace, pathtrace thread/worker scaling, GL
    tonemap (labelled), memory. Returns a JSON-able dict."""
    import pickle
    scene, camera = demo_pbr_scene()
    rss0 = rss_mb()
    if scene.env is None:
        scene.env = _pr.Environment.procedural_sky(
            sun_dir=scene.light.direction)
    t0 = time.perf_counter()
    g = _pr._rasterize(scene._items, camera, width, height)
    raster_ms = (time.perf_counter() - t0) * 1000.0
    ctx = _shade_ctx(scene, camera, g, width, height, 1.0, True, 0.0)
    tiles = make_tiles(width, height, tile)
    configs = [("serial", 1), ("thread", 2), ("thread", 4),
               ("process", 2), ("process", 4)]
    times = {f"{m}{w}": [] for m, w in configs}
    ref_hdr, last_stats, diffs = None, {}, {}
    for rep in range(repeats):  # interleave: drift hits every config
        order = configs if rep % 2 == 0 else configs[::-1]
        for mode, workers in order:
            hdr, stats = shade_gbuffer(g, ctx, tiles=tiles,
                                       workers=workers, mode=mode)
            times[f"{mode}{workers}"].append(stats["wall_ms"])
            last_stats[f"{mode}{workers}"] = stats
            if ref_hdr is None:
                ref_hdr = hdr
            else:
                d = float(np.abs(hdr - ref_hdr).max())
                diffs[f"{mode}{workers}"] = max(
                    diffs.get(f"{mode}{workers}", 0.0), d)
                assert d < 1e-12, f"{mode}{workers} diff {d} vs serial"
    shade = {}
    serial_ms = _median(times["serial1"])
    for name, xs in times.items():
        med = _median(xs)
        shade[name] = {"median_ms": round(med, 3),
                       "runs_ms": [round(x, 3) for x in xs],
                       "speedup_vs_serial": round(serial_ms / med, 3),
                       "stats": last_stats[name]}
    # correctness vs the shipped monolithic render (same scope)
    mono = _pr.render(scene, camera, width=width, height=height,
                      ssao=False, ssr=False, bloom=False,
                      transmission=False, contact_shadows=False)
    mono_diff = float(np.abs(mono["passes"]["hdr_pre_bloom"]
                             - ref_hdr).max())

    # incremental: move one sphere a little
    inc = DirtyTileRenderer(width, height, tile=tile, workers=4,
                            mode="thread")
    f1 = inc.update(scene, camera)
    scene2, _ = demo_pbr_scene(moved=0.18)
    scene2.env = scene.env
    f2 = inc.update(scene2, camera)
    full2 = render_pbr_tiled(scene2, camera, width, height, workers=4,
                             mode="thread", tile=tile)
    inc_diff = float(np.abs(f2["hdr"] - full2["hdr"]).max())
    inc_identical = inc_diff < 1e-12
    # no-change frame: zero dirty tiles
    f3 = inc.update(scene2, camera)

    result = {
        "machine": {"cpus": os.cpu_count(), "width": width,
                    "height": height, "tile": tile, "repeats": repeats},
        "gpu_probe": probe_gpu(),
        "backend_choice": {k: v for k, v in
                           select_backend("gpu").items() if k != "probe"},
        "raster_ms_serial": round(raster_ms, 3),
        "shade": shade,
        "shade_max_abs_diff_vs_serial": diffs,
        "shade_identical_to_float_rounding": all(
            v < 1e-12 for v in diffs.values()),
        "max_abs_diff_vs_pbr_raster_render_same_scope": mono_diff,
        "incremental": {
            "first_frame": f1["stats"], "moved_frame": f2["stats"],
            "no_change_frame": f3["stats"],
            "identical_to_full_reshade_float_rounding": inc_identical,
            "max_abs_diff_vs_full_reshade": inc_diff,
            "full_reshade_shade_ms": full2["stats"]["wall_ms"],
        },
        "memory": {
            "rss_peak_mb_start": round(rss0, 1),
            "rss_peak_mb_end": round(rss_mb(), 1),
            "gbuffer_bytes": int(sum(g[k].nbytes for k in _GBUFFER_KEYS)),
            "hdr_bytes": int(ref_hdr.nbytes),
            "shared_memory_bytes_process_mode":
                last_stats["process4"]["shared_memory_bytes"],
            "pickle_bytes_gbuffer_naive_pool": len(pickle.dumps(
                {k: g[k] for k in _GBUFFER_KEYS})),
            "note": "process tiles read/write shared memory; the "
                    "pickle figure is what shipping the G-buffer to "
                    "each worker task would cost instead",
        },
        "scope": _TILE_SCOPE,
    }
    if include_gl:
        try:
            _img, first = gl_tonemap(ref_hdr)   # includes shader compile
            _img, info = gl_tonemap(ref_hdr)    # steady state
            info["gl_ms_first_call_incl_compile"] = first["gl_ms"]
            t0 = time.perf_counter()
            _pr._finish_image(ref_hdr, 1.0, "aces", False, 0.55, 1.0)
            info["cpu_tonemap_ms"] = round(
                (time.perf_counter() - t0) * 1000.0, 3)
            result["gl_tonemap"] = info
        except Exception as exc:
            result["gl_tonemap"] = {"available": False,
                                    "error": repr(exc)}
    if include_pathtrace:
        try:
            from . import pathtrace as _pt
        except ImportError:
            import pathtrace as _pt
        pw, ph = pathtrace_size
        pt = {}
        ref_px = None
        for name, kw in (("rust_threads1",
                          dict(backend="rust", threads=1)),
                         ("rust_threads2",
                          dict(backend="rust", threads=2)),
                         ("rust_threads4",
                          dict(backend="rust", threads=4)),
                         ("python_workers1",
                          dict(backend="python", workers=1)),
                         ("python_workers4",
                          dict(backend="python", workers=4))):
            runs, img = [], None
            # Python loop is ~17x slower/ray: 1 run, labelled by runs_ms
            for _ in range(1 if name.startswith('python') else 2):
                t0 = time.perf_counter()
                img = _pt.render(_pt.default_scene(), _pt.Camera(),
                                 width=pw, height=ph,
                                 spp=pathtrace_spp, seed=3, **kw)
                runs.append((time.perf_counter() - t0) * 1000.0)
            px = np.asarray(img.pixels, dtype=np.float64)
            if ref_px is None:
                ref_px = px
            pt[name] = {
                "median_ms": round(_median(runs), 3),
                "runs_ms": [round(x, 3) for x in runs],
                "backend": img.backend, "threads": img.threads,
                "rays": img.rays,
                "max_abs_diff_vs_rust_threads1":
                    float(np.abs(px - ref_px).max()),
            }
        base = pt["rust_threads1"]["median_ms"]
        for v in pt.values():
            v["speedup_vs_rust_threads1"] = round(base / v["median_ms"], 3)
        prog_px, prog = progressive_pathtrace(
            _pt.default_scene(), _pt.Camera(), width=pw, height=ph,
            batch_spp=4, max_spp=64, delta_threshold=0.004, seed=5)
        ref64 = _pt.render(_pt.default_scene(), _pt.Camera(), width=pw,
                           height=ph, spp=64, seed=99, backend="auto")
        ref64_px = np.asarray(ref64.pixels, dtype=np.float64).reshape(
            ph, pw, 3)
        mse = float(((prog_px - ref64_px) ** 2).mean())
        prog["psnr_vs_spp64_reference_db"] = round(
            10 * math.log10(1.0 / mse), 3) if mse > 0 else None
        result["pathtrace"] = {"size": [pw, ph], "spp": pathtrace_spp,
                               "scaling": pt, "progressive": prog}
    result["memory"]["rss_peak_mb_final"] = round(rss_mb(), 1)
    return result


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(benchmark_perf(), indent=2, default=str))
