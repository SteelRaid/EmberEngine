"""Render-speed benchmark + optimized geometry packing for Ashen Core.

Heitik's direction (2026-12-27): everything Blender does except modelling,
no GUI, no 2D -- and faster than Ashen main. This module is the speed
workstream's deliverable. It does NOT edit Ashen Core; it prototypes the
hot-path fix here so it can be measured before anyone touches core.

Where main spends CPU time every frame (``ashen_core/renderer.py``):

1. ``_geometry(scene)`` rebuilds the whole vertex buffer from scratch:
   per instance it does a float64 matmul, ``np.linalg.inv`` on the 3x3
   transform, a norm, re-parses the material colour (``linear_rgb``),
   ``np.column_stack`` + ``np.broadcast_to`` allocations, then
   ``np.concatenate`` -- and duplicates shadow casters into a second
   array. For the bundled ``meridian`` scene (748 objects, 133,104
   vertices) that is ~33 ms/frame on this VM before any GL work, even
   when only the camera moved.
2. ``Renderer.render`` then creates fresh GL buffers + VAOs, uploads
   ~8 MB, draws shadow (1536^2) + optional half-res reflection + main
   pass at 4x MSAA, and reads the full frame back. Buffer/VAO reuse is
   a core change, so it is measured/reported here, not prototyped.
3. ``render_sequence`` re-saves a PNG per frame and the example scene
   builders rebuild geometry per frame; both are timed separately.

Optimizations prototyped here (``fast_geometry``), same output contract
as ``renderer._geometry`` -- ``(vertices float32 Nx13, casters float32
Mx3)``, either may be ``None`` for an empty scene:

* instances sharing a mesh are packed with one batched float64
  matmul per mesh (meridian: 748 objects, 46 meshes) into one
  preallocated output array -- no per-instance column_stack/concat,
  and bit-identical to upstream's float64-then-cast result;
* single moved objects are repacked with an analytic 3x3 inverse
  (adjugate) in Python floats instead of ``np.linalg.inv``;
* material attribute rows cached per material (colour parsed once);
* optional ``GeometryCache``: whole-scene hit when nothing moved
  (camera-only animation -- the common film case), else per-instance
  chunk reuse for the objects that did not move. Keys include the
  mesh object, material, transform bytes, position bytes and the
  shadow flag, so a moved/edited object can never hit stale data.
  Cached arrays are returned as-is: callers must not mutate them
  (``Renderer.render`` only reads them).

Usage (Linux, from the repo root; see contrib/linux/LINUX.md)::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="Ashen Core/src:contrib" \
        xvfb-run -a python -m ashen_easy.benchmark --json /tmp/bench.json

or directly: ``python contrib/ashen_easy/benchmark.py`` (it adds
``Ashen Core/src`` to ``sys.path`` itself). The packing functions and
their tests need only numpy; the full-render benchmark imports the
real ``ashen_core`` (moderngl) lazily.

On a software-GL VM (Mesa llvmpipe, no GPU) set ``LP_NUM_THREADS=2``:
the default thread pool oversubscribes the CPU quota and frame times
go bimodal (190-280 ms for identical meridian frames here, vs
207 +/- 3 ms at 2 threads). Absolute ms on llvmpipe say nothing about
a real GPU; the A/B ratios and packing ms are the portable result.

Method: A/B frames are interleaved (main, fast, fast, main, ...) on
identical prebuilt scenes/cameras so machine drift hits both modes;
reported numbers are median/min/mean ms per frame after warmup.
Pixel equality between main and fast is checked and reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

__all__ = [
    "pixel_diff",
    "pixel_identical",
    "GeometryCache",
    "naive_geometry",
    "fast_geometry",
    "scene_stats",
    "time_call",
    "benchmark_packing",
    "benchmark_render",
    "main",
]

# Vertex layout written by renderer._geometry and consumed by the
# surface shader: point(3) normal(3) pigment(3) finish(3) mirror(1).
VERTEX_FLOATS = 13


# --------------------------------------------------------------------------
# Baseline: the upstream packing algorithm, reimplemented so packing can
# be timed/tested without moderngl. Keep in sync with
# Ashen Core/src/ashen_core/renderer.py::_geometry.
# --------------------------------------------------------------------------
def naive_geometry(scene):
    chunks, casters = [], []
    for item in scene.objects:
        pos = item.mesh.positions @ item.transform.T + item.position
        normals = item.mesh.normals @ np.linalg.inv(item.transform)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        mat = item.material
        attrs = np.r_[mat.linear_rgb(), mat.roughness, mat.metallic,
                      mat.grain, mat.reflection]
        chunks.append(np.column_stack(
            (pos, normals, np.broadcast_to(attrs, (len(pos), 7)))).astype("f4"))
        if item.casts_shadow:
            casters.append(pos.astype("f4"))
    return (np.concatenate(chunks) if chunks else None,
            np.concatenate(casters) if casters else None)


# --------------------------------------------------------------------------
# Optimized packing
# --------------------------------------------------------------------------
def _inv3(m):
    """Inverse of a 3x3 matrix (nested sequences) via the adjugate.

    Pure Python floats: for a 3x3 this beats np.linalg.inv's dispatch
    overhead, and transforms here are rotation*scale (well conditioned).
    Raises ValueError on a singular transform, like np.linalg.inv.
    """
    (a, b, c), (d, e, f), (g, h, i) = m
    A = e * i - f * h
    B = f * g - d * i
    C = d * h - e * g
    det = a * A + b * B + c * C
    if det == 0.0 or not np.isfinite(det):
        raise ValueError("singular instance transform")
    s = 1.0 / det
    return np.array([
        [A * s, (c * h - b * i) * s, (b * f - c * e) * s],
        [B * s, (a * i - c * g) * s, (c * d - a * f) * s],
        [C * s, (b * g - a * h) * s, (a * e - b * d) * s],
    ])


class GeometryCache:
    """Reuse packed geometry across frames. See module docstring.

    ``hits`` counts whole-scene hits, ``chunk_hits`` per-instance hits,
    ``misses`` whole-scene misses. Not thread-safe; one per renderer.
    """

    def __init__(self, max_chunks=8192):
        self.max_chunks = max_chunks
        self.hits = self.chunk_hits = self.misses = 0
        self._scene_key = None
        self._scene_value = None
        self._chunks = {}
        self._attrs = {}
        self._mesh_refs = {}  # id(mesh) -> mesh, prevents id recycling

    def clear(self):
        self.__init__(self.max_chunks)

    def _item_key(self, item):
        # Key on mesh identity; keep a strong ref so the id cannot be
        # recycled by a different mesh while cached. Material is
        # frozen/hashable by value. Transform/position bytes make any
        # move a miss.
        self._mesh_refs[id(item.mesh)] = item.mesh
        return (id(item.mesh), item.material,
                np.asarray(item.transform, dtype="f8").tobytes(),
                np.asarray(item.position, dtype="f8").tobytes(),
                bool(item.casts_shadow))

    def attrs_for(self, material):
        row = self._attrs.get(material)
        if row is None:
            row = np.array([*material.linear_rgb(), material.roughness,
                            material.metallic, material.grain,
                            material.reflection], dtype="f8")
            self._attrs[material] = row
        return row


def _pack_item(item, out, casters_out, attrs):
    """Write one instance into preallocated slices (float64 math)."""
    mesh = item.mesh
    out[:, :3] = mesh.positions @ item.transform.T + item.position
    normals = mesh.normals @ _inv3(np.asarray(item.transform).tolist())
    normals /= np.sqrt(np.einsum("ij,ij->i", normals, normals))[:, None]
    out[:, 3:6] = normals
    out[:, 6:] = attrs
    if casters_out is not None:
        casters_out[:] = out[:, :3]


def _offsets(objects):
    offsets, caster_offsets = [], []
    offset = caster_offset = 0
    for item in objects:
        offsets.append(offset)
        caster_offsets.append(caster_offset)
        offset += len(item.mesh.positions)
        if item.casts_shadow:
            caster_offset += len(item.mesh.positions)
    return offsets, caster_offsets, offset, caster_offset


def _pack_grouped(objects, vertices, casters, offsets, caster_offsets,
                  attrs_for):
    """Pack all instances, batching instances that share one mesh.

    Scenes built from primitives reuse meshes heavily (meridian: 748
    objects, 46 meshes, largest group 430 boxes). One batched float64
    matmul per mesh replaces hundreds of tiny per-instance numpy calls
    and is bit-identical to the upstream float64-then-cast result.
    """
    groups = {}
    for index, item in enumerate(objects):
        groups.setdefault(id(item.mesh), []).append(index)
    for indices in groups.values():
        mesh = objects[indices[0]].mesh
        n = len(mesh.positions)
        transforms = np.stack([objects[i].transform for i in indices])
        positions = np.stack([objects[i].position for i in indices])
        try:
            inverse = np.linalg.inv(transforms)
        except np.linalg.LinAlgError as exc:
            raise ValueError("singular instance transform") from exc
        pos = (np.matmul(mesh.positions.astype("f8"),
                         np.swapaxes(transforms, 1, 2))
               + positions[:, None, :])
        normals = np.matmul(mesh.normals.astype("f8"), inverse)
        normals /= np.sqrt(np.einsum("nvi,nvi->nv", normals, normals))[:, :, None]
        block = np.empty((len(indices), n, VERTEX_FLOATS))
        block[:, :, :3] = pos
        block[:, :, 3:6] = normals
        block[:, :, 6:] = np.stack(
            [attrs_for(objects[i].material) for i in indices])[:, None, :]
        rows = (np.array([offsets[i] for i in indices])[:, None]
                + np.arange(n)).ravel()
        vertices[rows] = block.reshape(-1, VERTEX_FLOATS)
        casting = [j for j, i in enumerate(indices)
                   if objects[i].casts_shadow]
        if casting and casters is not None:
            crows = (np.array([caster_offsets[indices[j]] for j in casting])
                     [:, None] + np.arange(n)).ravel()
            casters[crows] = pos[casting].reshape(-1, 3)


def fast_geometry(scene, cache=None):
    """Drop-in replacement for ``renderer._geometry``; see docstring."""
    objects = scene.objects
    if not objects:
        return None, None

    scene_key = None
    if cache is not None:
        scene_key = tuple(cache._item_key(o) for o in objects)
        if scene_key == cache._scene_key:
            cache.hits += 1
            return cache._scene_value
        cache.misses += 1

    offsets, caster_offsets, total, caster_total = _offsets(objects)
    vertices = np.empty((total, VERTEX_FLOATS), dtype="f4")
    casters = np.empty((caster_total, 3), dtype="f4") if caster_total else None

    chunk_hits = 0
    if cache is not None:
        chunk_hits = sum(key in cache._chunks for key in scene_key)
    if chunk_hits:
        # Some objects moved, most did not: reuse their packed chunks,
        # repack only the movers.
        cache.chunk_hits += chunk_hits
        for index, item in enumerate(objects):
            n = len(item.mesh.positions)
            offset, caster_offset = offsets[index], caster_offsets[index]
            chunk = cache._chunks.get(scene_key[index])
            if chunk is not None:
                vertices[offset:offset + n] = chunk[0]
                if item.casts_shadow:
                    casters[caster_offset:caster_offset + n] = chunk[1]
            else:
                caster_slice = (casters[caster_offset:caster_offset + n]
                                if item.casts_shadow else None)
                _pack_item(item, vertices[offset:offset + n], caster_slice,
                           cache.attrs_for(item.material))
                _store_chunk(cache, scene_key[index], vertices, casters,
                             offset, caster_offset, n, item.casts_shadow)
    else:
        if cache is not None:
            attrs_for = cache.attrs_for
        else:
            local_attrs = {}

            def attrs_for(material, _cache=local_attrs):
                row = _cache.get(material)
                if row is None:
                    row = np.array([*material.linear_rgb(),
                                    material.roughness, material.metallic,
                                    material.grain, material.reflection])
                    _cache[material] = row
                return row

        # Batched grouping wins when hundreds of instances share
        # meshes (meridian); per-item wins for few/large meshes
        # (mobile, colonnade). Measured crossover is well under 128.
        if len(objects) >= 128:
            _pack_grouped(objects, vertices, casters, offsets,
                          caster_offsets, attrs_for)
        else:
            for index, item in enumerate(objects):
                n = len(item.mesh.positions)
                caster_slice = (casters[caster_offsets[index]:
                                        caster_offsets[index] + n]
                                if item.casts_shadow else None)
                _pack_item(item, vertices[offsets[index]:offsets[index] + n],
                           caster_slice, attrs_for(item.material))
        if cache is not None:
            for index, item in enumerate(objects):
                _store_chunk(cache, scene_key[index], vertices, casters,
                             offsets[index], caster_offsets[index],
                             len(item.mesh.positions), item.casts_shadow)

    result = (vertices, casters)
    if cache is not None:
        cache._scene_key = scene_key
        cache._scene_value = result
    return result


def _store_chunk(cache, key, vertices, casters, offset, caster_offset, n,
                 casts_shadow):
    if len(cache._chunks) >= cache.max_chunks:
        cache._chunks.clear()
        cache._mesh_refs.clear()
    # Views into the returned arrays, not copies: cached arrays are
    # documented read-only, and copying 748 chunks cost ~2 ms/frame.
    cache._chunks[key] = (
        vertices[offset:offset + n],
        casters[caster_offset:caster_offset + n] if casts_shadow else None)


# --------------------------------------------------------------------------
# Timing helpers
# --------------------------------------------------------------------------
def _stats(samples_ms):
    return {
        "median_ms": round(statistics.median(samples_ms), 3),
        "min_ms": round(min(samples_ms), 3),
        "mean_ms": round(statistics.mean(samples_ms), 3),
        "samples_ms": [round(s, 3) for s in samples_ms],
    }


def time_call(fn, repeats=20, warmup=3):
    """Median/min/mean wall time of fn() in ms, after warmup calls."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return _stats(samples)


def pixel_diff(a, b):
    """Exact pixel comparison of two renders (the pixel-identical check).

    ``a``/``b``: HxWx3/HxWx4 arrays (uint8 renders, or float buffers --
    compared bit-exactly after asarray, no tolerance). Returns a plain
    dict: ``identical`` (bool, True only when shape, dtype and every
    byte match), ``pixels_differing``/``pixels_total``,
    ``max_channel_diff``/``mean_abs_diff`` (in array units; None when
    shapes differ), ``shape_a``/``shape_b``, ``dtype_a``/``dtype_b`` and
    ``sha256_a``/``sha256_b`` of the raw bytes. Shape/dtype mismatch is
    reported, not raised, so a benchmark can record it.
    """
    arr_a, arr_b = np.asarray(a), np.asarray(b)
    report = {
        "identical": False,
        "shape_a": list(arr_a.shape), "shape_b": list(arr_b.shape),
        "dtype_a": str(arr_a.dtype), "dtype_b": str(arr_b.dtype),
        "sha256_a": hashlib.sha256(
            np.ascontiguousarray(arr_a).tobytes()).hexdigest(),
        "sha256_b": hashlib.sha256(
            np.ascontiguousarray(arr_b).tobytes()).hexdigest(),
        "pixels_total": int(arr_a.shape[0] * arr_a.shape[1])
        if arr_a.ndim >= 2 else int(arr_a.size),
        "pixels_differing": None,
        "max_channel_diff": None,
        "mean_abs_diff": None,
    }
    if arr_a.shape != arr_b.shape:
        report["error"] = (f"shape mismatch {arr_a.shape} vs "
                           f"{arr_b.shape}; renders are not comparable")
        return report
    if arr_a.dtype != arr_b.dtype:
        report["error"] = (f"dtype mismatch {arr_a.dtype} vs "
                           f"{arr_b.dtype}; convert before comparing")
        # still measure the numeric difference below
    diff = np.abs(arr_a.astype("float64") - arr_b.astype("float64"))
    if diff.ndim == 3:
        differing = int((diff.max(axis=2) > 0).sum())
    else:
        differing = int((diff > 0).sum())
    report["pixels_differing"] = differing
    report["max_channel_diff"] = float(diff.max()) if diff.size else 0.0
    report["mean_abs_diff"] = float(diff.mean()) if diff.size else 0.0
    report["identical"] = bool(
        arr_a.dtype == arr_b.dtype and differing == 0
        and report["sha256_a"] == report["sha256_b"])
    return report


def pixel_identical(a, b):
    """True iff two renders are pixel-identical (see pixel_diff).

    Raises ValueError on shape/dtype mismatch -- a silent False there
    would hide a broken comparison setup; use pixel_diff() when you
    want the mismatch recorded instead.
    """
    report = pixel_diff(a, b)
    if "error" in report:
        raise ValueError(report["error"] + ". Fix: render both sides at "
                         "the same resolution/format, then compare.")
    return report["identical"]


def scene_stats(scene):
    vertices = sum(len(o.mesh.positions) for o in scene.objects)
    casters = sum(len(o.mesh.positions) for o in scene.objects
                  if o.casts_shadow)
    return {"objects": len(scene.objects), "vertices": vertices,
            "triangles": vertices // 3, "caster_vertices": casters,
            "vertex_bytes": vertices * VERTEX_FLOATS * 4,
            "caster_bytes": casters * 3 * 4}


def benchmark_packing(scene, repeats=30):
    """naive (upstream algorithm) vs fast vs fast+cached, one scene."""
    cache = GeometryCache()
    fast_geometry(scene, cache)  # prime
    result = {
        "scene": scene_stats(scene),
        "naive": time_call(lambda: naive_geometry(scene), repeats),
        "fast_nocache": time_call(lambda: fast_geometry(scene), repeats),
        "fast_cached": time_call(lambda: fast_geometry(scene, cache), repeats),
        "cache": {"hits": cache.hits, "chunk_hits": cache.chunk_hits,
                  "misses": cache.misses},
    }
    ref_v, ref_c = naive_geometry(scene)
    fast_v, fast_c = fast_geometry(scene)
    result["max_abs_diff_vs_naive"] = {
        "vertices": float(np.abs(ref_v - fast_v).max()) if ref_v is not None else None,
        "casters": float(np.abs(ref_c - fast_c).max()) if ref_c is not None else None,
    }
    for mode in ("fast_nocache", "fast_cached"):
        result[mode]["speedup_vs_naive_median"] = round(
            result["naive"]["median_ms"] / result[mode]["median_ms"], 2)
    return result


# --------------------------------------------------------------------------
# Full-render benchmark against the real Ashen Core (lazy import).
# --------------------------------------------------------------------------
def _load_core():
    try:
        import ashen_core  # noqa: F401
    except ImportError:
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        sys.path.insert(0, os.path.join(root, "Ashen Core", "src"))
    import ashen_core
    import ashen_core.renderer as renderer_module
    from ashen_core.examples import SCENES
    return ashen_core, renderer_module, SCENES


def benchmark_render(scene_name="meridian", width=1280, height=720,
                     frames=12, fps=24.0, shadow_size=1536, samples=4,
                     settings_sweep=False, png_path=None):
    """Interleaved main-vs-fast render timing on identical frames.

    Frames are prebuilt once (scene build timed separately), then each
    frame is rendered by both modes back to back, alternating order.
    ``fast`` swaps ``renderer._geometry`` for ``fast_geometry`` with a
    persistent cache -- exactly the change proposed for core, done
    from outside so core stays untouched.
    """
    ashen_core, renderer_module, SCENES = _load_core()
    build = time_call(lambda: SCENES[scene_name](2.5), repeats=10, warmup=2)
    prebuilt = [SCENES[scene_name](2.5 + i / fps) for i in range(frames)]
    stats = scene_stats(prebuilt[0][0])

    cache = GeometryCache()
    upstream_geometry = renderer_module._geometry
    modes = {
        "main": upstream_geometry,
        "fast_cached": lambda scene: fast_geometry(scene, cache),
    }
    render_samples = {name: [] for name in modes}
    first_rgb = {}
    with ashen_core.Renderer(width, height, shadow_size, samples) as renderer:
        device = renderer.device
        for name, geometry in modes.items():  # warmup: shader compile etc.
            renderer_module._geometry = geometry
            first_rgb[name] = renderer.render(*prebuilt[0])
        try:
            for i, (scene, camera) in enumerate(prebuilt):
                order = list(modes) if i % 2 == 0 else list(reversed(modes))
                for name in order:
                    renderer_module._geometry = modes[name]
                    start = time.perf_counter()
                    rgb = renderer.render(scene, camera)
                    render_samples[name].append((time.perf_counter() - start) * 1000.0)
                    if i == 0:
                        first_rgb[name] = rgb
        finally:
            renderer_module._geometry = upstream_geometry

    pdiff = pixel_diff(first_rgb["main"], first_rgb["fast_cached"])
    result = {
        "scene_name": scene_name, "width": width, "height": height,
        "frames_per_mode": frames, "shadow_size": shadow_size,
        "samples": samples, "device": device, "scene": stats,
        "scene_build": build,
        "packing": benchmark_packing(prebuilt[0][0]),
        "upstream_packing": time_call(
            lambda: upstream_geometry(prebuilt[0][0]), repeats=20, warmup=3),
        "render": {name: _stats(s) for name, s in render_samples.items()},
        "cache": {"hits": cache.hits, "chunk_hits": cache.chunk_hits,
                  "misses": cache.misses},
"pixel_identical_main_vs_fast": pdiff["identical"],
        "pixel_diff_main_vs_fast": {
            "identical": pdiff["identical"],
            "max_channel_diff": pdiff["max_channel_diff"],
            "mean_abs_diff": pdiff["mean_abs_diff"],
            "pixels_differing": pdiff["pixels_differing"],
            "pixels_total": pdiff["pixels_total"],
            "sha256_main": pdiff["sha256_a"],
            "sha256_fast": pdiff["sha256_b"],
        },
    }
    result["render"]["fast_cached"]["speedup_vs_main_median"] = round(
        result["render"]["main"]["median_ms"]
        / result["render"]["fast_cached"]["median_ms"], 3)
    result["render"]["main"]["fps_at_median"] = round(
        1000.0 / result["render"]["main"]["median_ms"], 2)
    result["render"]["fast_cached"]["fps_at_median"] = round(
        1000.0 / result["render"]["fast_cached"]["median_ms"], 2)

    if png_path:
        rgb = first_rgb["main"]
        result["save_png"] = time_call(
            lambda: ashen_core.save_png(png_path, rgb), repeats=10, warmup=2)
    if settings_sweep:
        result["settings_sweep"] = _settings_sweep(
            ashen_core, prebuilt, width, height)
    return result


def _settings_sweep(ashen_core, prebuilt, width, height, frames=8):
    """What main's existing quality knobs cost. Tradeoffs, not free wins.

    One Renderer at a time: several live llvmpipe contexts contend and
    invalidate the numbers. Run with LP_NUM_THREADS=2 on this VM for
    stable software-GL timing (see module docstring).
    """
    scene, camera = prebuilt[0]
    variants = [
        ("default samples=4 shadow=1536", dict(shadow_size=1536, samples=4), {}, False),
        ("samples=1", dict(shadow_size=1536, samples=1), {}, False),
        ("shadow=768", dict(shadow_size=768, samples=4), {}, False),
        ("samples=1 shadow=768", dict(shadow_size=768, samples=1), {}, False),
        ("shadows off", dict(shadow_size=1536, samples=4), {"shadows": False}, False),
    ]
    if scene.reflection_z is not None:
        variants.append(("reflection off",
                         dict(shadow_size=1536, samples=4), {}, True))
    saved_reflection = scene.reflection_z
    sweep = {}
    try:
        for label, kwargs, render_kwargs, no_reflection in variants:
            scene.reflection_z = None if no_reflection else saved_reflection
            with ashen_core.Renderer(width, height, **kwargs) as renderer:
                sweep[label] = time_call(
                    lambda: renderer.render(scene, camera, **render_kwargs),
                    repeats=frames, warmup=2)
    finally:
        scene.reflection_z = saved_reflection
    return sweep


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default="meridian,colonnade,mobile")
    parser.add_argument("--resolutions", default="640x360,1280x720")
    parser.add_argument("--frames", type=int, default=12,
                        help="frames per mode per scene/resolution")
    parser.add_argument("--settings-sweep", action="store_true",
                        help="also time samples/shadow/reflection knobs "
                             "on the first scene at the last resolution")
    parser.add_argument("--json", default=None, help="write full JSON here")
    args = parser.parse_args(argv)

    resolutions = [tuple(int(x) for x in r.split("x"))
                   for r in args.resolutions.split(",")]
    report = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "results": [],
    }
    for scene_name in args.scenes.split(","):
        for width, height in resolutions:
            result = benchmark_render(
                scene_name, width, height, frames=args.frames,
                settings_sweep=args.settings_sweep
                and scene_name == args.scenes.split(",")[0]
                and (width, height) == resolutions[-1],
                png_path="/tmp/ashen-benchmark-frame.png")
            report["results"].append(result)
            r, p = result["render"], result["packing"]
            print(f"{scene_name} {width}x{height} "
                  f"({result['scene']['objects']} obj, "
                  f"{result['scene']['triangles']} tris, "
                  f"{result['device']['GL_RENDERER']})")
            print(f"  packing naive {p['naive']['median_ms']:.2f} ms | "
                  f"fast {p['fast_nocache']['median_ms']:.2f} ms "
                  f"({p['fast_nocache']['speedup_vs_naive_median']}x) | "
                  f"cached {p['fast_cached']['median_ms']:.3f} ms "
                  f"({p['fast_cached']['speedup_vs_naive_median']}x)")
            print(f"  render main {r['main']['median_ms']:.1f} ms/frame "
                  f"(min {r['main']['min_ms']:.1f}) | "
                  f"fast {r['fast_cached']['median_ms']:.1f} ms/frame "
                  f"(min {r['fast_cached']['min_ms']:.1f}) | "
                  f"{r['fast_cached']['speedup_vs_main_median']}x median")
            print(f"  scene build {result['scene_build']['median_ms']:.2f} ms | "
                  f"save_png {result['save_png']['median_ms']:.1f} ms | "
                  f"pixel diff max {result['pixel_diff_main_vs_fast']['max_channel_diff']}, "
                  f"{result['pixel_diff_main_vs_fast']['pixels_differing']} px differ")
            for label, s in result.get("settings_sweep", {}).items():
                print(f"  sweep {label}: {s['median_ms']:.1f} ms/frame "
                      f"(min {s['min_ms']:.1f})")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
