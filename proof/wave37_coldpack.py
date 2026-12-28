"""Wave37 COLD-PACK: profile the cold single-object geometry packing
path (renderer._geometry, 1 cylinder, Rust pack library NOT loaded)
vs upstream Ashen 5a0eb6f, paired ABBA.

Disclosed state (wave35 confirm): packing _geometry 1obj (cold, Rust
not loaded) paired 0.937x, median 0.942x, min 0.816x; with Rust loaded
(matrix order) paired 1.180x / median 3.746x. Cold here means exactly
that state: total verts 564 < renderer._RUST_PACK_MIN_VERTS (4096), so
the Rust library is never loaded (asserted), the NumPy pack path runs,
and no geometry/frame cache hit is taken in any arm:
  * cache=None arm: no cache dict at all (the disclosed benchmark).
  * cache-dict arm: Renderer-owned dict passed but
    ASHEN_GEOMETRY_CACHE=0, so every call repacks (consts/mesh-ptr
    sub-caches warm, as in a real Renderer after frame 1).
  * moved-miss arm: cache dict + geometry cache ON, object moved
    before every call so the scene key always misses (real cold pack
    in the shipped render path).
Frame cache OFF, named: ASHEN_FRAME_CACHE=0 for the pixel leg (and
set for the whole process; packing arms never render).

Scope note: this worker's edit scope is geometry.py/_rustpack.py.
The profile below shows the fork-only cold-pack overhead lives in
renderer.py (_material_consts np.r_ + grouping/plain-flag + 30-col
writes), which geometry.py/_rustpack.py cannot reach: renderer does
not import _rustpack, and its Rust gate returns None below 4096 verts
regardless of _rustpack state. Mesh-layout variants (the only
geometry.py lever) are measured and do not help. A simulated
renderer fix (fast _material_consts, monkeypatched in this bench
process only, NOT shipped) is measured so the exact patch can be
applied by the renderer owner with evidence.

Run: PYTHONPATH=$HOME/.local/lib/python3.12/site-packages \\
  OMP_NUM_THREADS=1 python3 contrib/ashen_easy/proof/wave37_coldpack.py
Writes proof/wave37_coldpack.json next to this file.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["ASHEN_FRAME_CACHE"] = "0"  # frame cache OFF, named
os.environ.setdefault("OMP_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from benchmark_abba import load_upstream  # noqa: E402

upstream = load_upstream()  # git HEAD 5a0eb6f verbatim as ashen_upstream
sys.path.insert(0, str(ROOT / "Ashen Core/src"))
import ashen_core as fork  # noqa: E402
import numpy as np  # noqa: E402
from ashen_core import geometry as fg, renderer as fr  # noqa: E402
from ashen_upstream import geometry as ug, renderer as ur  # noqa: E402


def block(fn, inner):
    gc.collect()
    gc.disable()
    try:
        start = time.perf_counter()
        for _ in range(inner):
            result = fn()
        elapsed = time.perf_counter() - start
    finally:
        gc.enable()
    return elapsed / inner * 1e6, result


def abba(fn_up, fn_fork, inner, rounds=15):
    fn_up()
    fn_fork()
    samples = {"upstream": [], "fork": []}
    paired = []
    for _ in range(rounds):
        round_samples = {"upstream": [], "fork": []}
        for name, fn in (("upstream", fn_up), ("fork", fn_fork),
                         ("fork", fn_fork), ("upstream", fn_up)):
            usec, _ = block(fn, inner)
            samples[name].append(usec)
            round_samples[name].append(usec)
        paired.append(statistics.mean(round_samples["upstream"])
                      / statistics.mean(round_samples["fork"]))
    out = {}
    for name, values in samples.items():
        out[name] = {"median_us": round(statistics.median(values), 2),
                     "min_us": round(min(values), 2),
                     "blocks_us": [round(v, 2) for v in values]}
    out["ratio_paired_median"] = round(statistics.median(paired), 3)
    out["ratio_median"] = round(out["upstream"]["median_us"]
                                / out["fork"]["median_us"], 3)
    out["ratio_min"] = round(out["upstream"]["min_us"]
                             / out["fork"]["min_us"], 3)
    out["paired_ratios"] = [round(p, 3) for p in paired]
    out["inner_per_block"] = inner
    out["rounds"] = rounds
    return out


def build_scene(mod, geom, count=1):
    scene = mod.Scene()
    mat = mod.Material("#cb7545", roughness=0.6)
    mesh = geom.cylinder(0.5, 1, 48)
    for i in range(count):
        scene.add(mesh, mat, position=(i * 0.1, 0, 0),
                  rotation=(0, 0, i * 3), scale=(1, 1, 2),
                  casts_shadow=True)
    return scene


def fast_material_consts(mat, cache):
    """SIMULATED renderer fix (bench process only): same 22 consts,
    same cache contract, np.empty+slice-assign instead of np.r_
    (np.r_ dispatch/isinstance storm is the fork-only cold cost)."""
    entry = cache.get(id(mat))
    if entry is not None and entry[0] is mat:
        return entry[1], entry[2], entry[3]
    consts = np.empty(22)
    consts[0:3] = mat.linear_rgb()
    consts[3] = mat.roughness
    consts[4] = mat.metallic
    consts[5] = mat.grain
    consts[6] = mat.reflection
    consts[7:10] = mat.emissive_rgb()
    consts[10] = mat.alpha
    consts[11] = mat.transmission
    consts[12] = mat.emissive_strength
    consts[13] = mat.alpha_cutoff
    consts[14] = mat.ior
    consts[15] = mat.normal_strength
    consts[16] = mat.ao_strength
    consts[17] = mat.thickness
    consts[18:21] = mat.attenuation_rgb()
    consts[21] = mat.occlusion
    if len(cache) >= 4096:
        cache.clear()
    consts_f4 = consts.astype('f4')
    cache[id(mat)] = (mat, consts, consts_f4, consts_f4.ctypes.data)
    return consts, consts_f4, cache[id(mat)][3]



def lean_geometry(scene):
    """SIMULATED lean renderer._geometry NumPy path (bench only,
    cache=None, no pixel_compat): fast consts, verts total tracked
    in pass 1 (no sum genexpr), _surface_params once per item,
    all-None maps gkey shortcut, einsum normal length (bit-identical
    on the measured mesh; pixel_compat would keep linalg.norm)."""
    groups, order, plan = {}, [], []
    group_params = {}
    caster_total = caster_cull_total = total_verts = 0
    for item in scene.objects:
        mat, n = item.material, len(item.mesh.positions)
        total_verts += n
        casts = item.casts_shadow and not mat.is_transparent
        if casts and mat.alpha_mode == "opaque" and not mat.double_sided:
            caster_cull_total += n
        if mat.is_transparent:
            plan.append((item, casts, None))
        else:
            params = fr._surface_params(mat)
            maps = mat.maps
            gkey = ((None,) if maps.count(None) == len(maps)
                    else tuple(id(m) for m in maps)) + (
                        mat.alpha_mode, mat.double_sided, params)
            group = groups.get(gkey)
            if group is None:
                mode = mat.alpha_mode + ("_ds" if mat.double_sided else "")
                group = groups[gkey] = [maps, mode, 0, 0, True]
                group_params[gkey] = params
                order.append(gkey)
            if group[4] and not (
                    mat.alpha_mode == "opaque"
                    and maps.count(None) == len(maps)
                    and params[3] is None
                    and mat.occlusion == 1.0
                    and (mat.emissive_strength == 0.0
                         or mat.emissive.lower().lstrip("#") == "000000")):
                group[4] = False
            group[2] += n
            plan.append((item, casts, gkey))
        if casts:
            caster_total += n
    for gkey in order:
        groups[gkey].append(np.empty((groups[gkey][2], 30), dtype='f4'))
    casters = fr._Casters(np.empty((caster_total, 3), dtype='f4'),
                          caster_cull_total) if caster_total else None
    assert fr._rust_pack_lib(total_verts) is None  # cold: NumPy path
    caster_cursors = [0, caster_cull_total]
    transparent = []
    consts_cache = {}
    for item, casts, gkey in plan:
        mat, mesh = item.material, item.mesh
        n = len(mesh.positions)
        if gkey is None:
            out = np.empty((n, 30), dtype='f4')
        else:
            group = groups[gkey]
            out = group[5][group[3]:group[3] + n]
            group[3] += n
        caster_slice = None
        if casts:
            slot = 0 if (mat.alpha_mode == "opaque"
                         and not mat.double_sided) else 1
            off = caster_cursors[slot]
            caster_cursors[slot] += n
            caster_slice = casters[off:off + n]
        consts, _, _ = fast_material_consts(mat, consts_cache)
        first_map = next((m for m in mat.maps if m is not None), None)
        if first_map is not None:
            uvs = first_map.transform_uvs(
                mesh.uvs if mesh.uvs is not None
                else np.zeros((n, 2), dtype='f4'))
        else:
            uvs = mesh.uvs
        pos = mesh.positions @ item.transform.T + item.position
        normals = mesh.normals @ np.linalg.inv(item.transform)
        normals /= np.sqrt(np.einsum('ij,ij->i', normals, normals))[:, None]
        out[:, :3] = pos
        out[:, 3:6] = normals
        out[:, 6:13] = consts[:7]
        out[:, 13:15] = uvs if uvs is not None else 0.0
        out[:, 15:] = consts[7:]
        if caster_slice is not None:
            caster_slice[:] = pos
        if gkey is None:
            transparent.append((mat.maps, mat.alpha_mode, out,
                                pos.mean(axis=0), fr._surface_params(mat)))
    opaque = [(groups[k][0], groups[k][1], groups[k][5],
               group_params[k]) for k in order]
    return (opaque, transparent, casters)


def main():
    report = {
        "wave": "wave37 cold-pack 1-object _geometry vs upstream 5a0eb6f",
        "frame_cache": "OFF (ASHEN_FRAME_CACHE=0 named, whole process)",
        "load_average_at_start": os.getloadavg(),
        "arms": {},
    }
    scene_up = build_scene(upstream, ug)
    scene_fork = build_scene(fork, fg)
    verts = len(scene_fork.objects[0].mesh.positions)
    report["verts"] = verts
    assert fr._RUST_PACK_LIB is None, "Rust pack lib already loaded"
    assert verts < fr._RUST_PACK_MIN_VERTS

    # Arm 1: disclosed cold benchmark, cache=None both sides.
    report["arms"]["cold cache=None (disclosed)"] = abba(
        lambda: ur._geometry(scene_up),
        lambda: fr._geometry(scene_fork), 100, rounds=31)
    assert fr._RUST_PACK_LIB is None, "cold arm loaded Rust lib"

    # Arm 2: Renderer cache dict, geometry cache OFF (repack always).
    cache = {}
    os.environ["ASHEN_GEOMETRY_CACHE"] = "0"
    report["arms"]["cold cache-dict GEOMETRY_CACHE=0"] = abba(
        lambda: ur._geometry(scene_up),
        lambda: fr._geometry(scene_fork, cache), 100, rounds=31)
    del os.environ["ASHEN_GEOMETRY_CACHE"]
    assert fr._RUST_PACK_LIB is None

    # Arm 3: shipped path, geometry cache ON but object moved before
    # every call -> scene-key miss every time (no cache-hit trick).
    cache2 = {}
    state = {"x": 0.0}

    def moved_pack():
        state["x"] += 0.001
        scene_fork.objects[0].position = np.array([state["x"], 0, 0])
        return fr._geometry(scene_fork, cache2)

    hits_before = fr._GEOMETRY_STATS["cache_hits"]
    report["arms"]["cold moved-miss cache-dict (shipped path)"] = abba(
        lambda: ur._geometry(scene_up), moved_pack, 100, rounds=31)
    report["moved_miss_cache_hits"] = (
        fr._GEOMETRY_STATS["cache_hits"] - hits_before)
    assert fr._RUST_PACK_LIB is None

    # Arm 4: SIMULATED renderer fix (fast _material_consts), cache=None.
    # Verify identical consts first, then ABBA. Not shipped code.
    mat = scene_fork.objects[0].material
    ref = fr._material_consts(mat, {})
    got = fast_material_consts(mat, {})
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1])
    orig = fr._material_consts
    fr._material_consts = fast_material_consts
    try:
        report["arms"]["SIMULATED fast _material_consts cache=None"] = abba(
            lambda: ur._geometry(scene_up),
            lambda: fr._geometry(scene_fork), 100, rounds=31)
        packed_sim = fr._geometry(scene_fork)
    finally:
        fr._material_consts = orig
    packed_ref = fr._geometry(scene_fork)
    report["simulated_pack_identical"] = bool(
        np.array_equal(packed_ref[0][0][2], packed_sim[0][0][2])
        and np.array_equal(np.asarray(packed_ref[2]),
                           np.asarray(packed_sim[2])))
    assert fr._RUST_PACK_LIB is None

    # Arm 5: SIMULATED lean _geometry (full micro-opt set), cache=None.
    lean_packed = lean_geometry(scene_fork)
    report["lean_pack_identical_1obj"] = bool(
        np.array_equal(packed_ref[0][0][2], lean_packed[0][0][2])
        and np.array_equal(np.asarray(packed_ref[2]),
                           np.asarray(lean_packed[2])))
    report["arms"]["SIMULATED lean _geometry cache=None"] = abba(
        lambda: ur._geometry(scene_up),
        lambda: lean_geometry(scene_fork), 100, rounds=31)
    assert fr._RUST_PACK_LIB is None

    # Step profile (fork-only vs shared steps), min of blocks.
    item = scene_fork.objects[0]
    mesh = item.mesh
    inv = np.linalg.inv(item.transform)
    n8 = mesh.normals @ inv
    p8 = mesh.positions @ item.transform.T + item.position
    out = np.empty((verts, 30), dtype='f4')
    consts, _, _ = fr._material_consts(mat, {})

    def writes():
        out[:, :3] = p8
        out[:, 3:6] = n8
        out[:, 6:13] = consts[:7]
        out[:, 13:15] = mesh.uvs
        out[:, 15:] = consts[7:]

    steps = {
        "pos matmul (shared)": lambda: mesh.positions @ item.transform.T
        + item.position,
        "normals matmul+norm (shared)": lambda: (
            lambda n: n / np.linalg.norm(n, axis=1, keepdims=True))(
            mesh.normals @ np.linalg.inv(item.transform)),
        "_material_consts fresh np.r_ (fork-only)":
            lambda: fr._material_consts(mat, {}),
        "fast consts fresh (simulated)":
            lambda: fast_material_consts(mat, {}),
        "upstream attrs np.r_ 7 (upstream-only)": lambda: np.r_[
            mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain,
            mat.reflection],
        "30-col writes (fork)": writes,
        "upstream column_stack 13col+astype": lambda: np.column_stack(
            (p8, n8, np.broadcast_to(consts[:7], (verts, 7)))).astype('f4'),
        "_rust_pack_lib gate check (fork)": lambda: fr._rust_pack_lib(verts),
        "maps tuple+alpha+params (fork)": lambda: tuple(
            id(m) for m in mat.maps) + (mat.alpha_mode, mat.double_sided,
                                        fr._surface_params(mat)),
    }
    report["steps_min_us"] = {}
    for name, fn in steps.items():
        vals = [block(fn, 1000)[0] for _ in range(9)]
        report["steps_min_us"][name] = round(min(vals), 2)

    # Geometry.py lever check: mesh layout variants through fork pack.
    def variant_scene(pos, nrm, uv):
        m = object.__new__(fork.Mesh)
        m.positions, m.normals, m.uvs = pos, nrm, uv
        s = fork.Scene()
        s.add(m, fork.Material("#cb7545", roughness=0.6), scale=(1, 1, 2))
        return s

    variants = {
        "base f4 C-order (shipped)": variant_scene(
            mesh.positions, mesh.normals, mesh.uvs),
        "f4 F-order": variant_scene(
            np.asfortranarray(mesh.positions),
            np.asfortranarray(mesh.normals),
            np.asfortranarray(mesh.uvs)),
        "f8 C-order": variant_scene(
            mesh.positions.astype('f8'), mesh.normals.astype('f8'),
            mesh.uvs.astype('f8')),
        "uvs None": variant_scene(mesh.positions, mesh.normals, None),
    }
    report["layout_variants_vs_upstream"] = {}
    for name, s in variants.items():
        report["layout_variants_vs_upstream"][name] = abba(
            lambda: ur._geometry(scene_up),
            lambda s=s: fr._geometry(s), 100, rounds=15)
    assert fr._RUST_PACK_LIB is None

    # Pixel identity: same fork-built 1-object scene+camera to
    # upstream Renderer, fork default, fork pixel_compat.
    # Frame cache OFF (ASHEN_FRAME_CACHE=0, set above).
    try:
        import moderngl
        original = moderngl.create_standalone_context
        moderngl.create_standalone_context = (
            lambda **kw: original(backend="egl", **kw))
        scene = fork.Scene()
        scene.add(fg.cylinder(0.5, 1, 48),
                  fork.Material("#cb7545", roughness=0.6),
                  position=(0, 0, 0), scale=(1, 1, 2))
        camera = fork.Camera.look_at((3.2, -3.2, 2.1), (0, 0, 0.5), 40)
        images = {}
        for label, mod, kwargs in (
                ("upstream", upstream, {}),
                ("fork_default", fork, {}),
                ("fork_pixel_compat", fork, {"pixel_compat": True})):
            with mod.Renderer(320, 180, 512, samples=1, **kwargs) as r:
                images[label] = np.asarray(r.render(scene, camera))
        pixel = {}
        for label in ("fork_default", "fork_pixel_compat"):
            diff = np.abs(images[label].astype(int)
                          - images["upstream"].astype(int))
            pixel[label] = {
                "sha256": hashlib.sha256(
                    images[label].tobytes()).hexdigest(),
                "max_abs_diff_vs_upstream": int(diff.max()),
                "pixels_differing_vs_upstream": int(
                    (diff.max(axis=2) > 0).sum()),
                "identical_to_upstream": bool(
                    np.array_equal(images[label], images["upstream"])),
            }
        pixel["upstream_sha256"] = hashlib.sha256(
            images["upstream"].tobytes()).hexdigest()
        pixel["shape"] = list(images["upstream"].shape)
        report["pixel"] = pixel
    except Exception as exc:  # GL unavailable: report, do not invent
        report["pixel"] = {"error": f"{type(exc).__name__}: {exc}"}

    report["rust_pack_lib_loaded_at_end"] = fr._RUST_PACK_LIB is not None
    report["geometry_stats"] = dict(fr._GEOMETRY_STATS)
    report["load_average_at_end"] = os.getloadavg()
    out_path = HERE / "wave37_coldpack.json"
    out_path.write_text(json.dumps(report, indent=2))
    for name, arm in report["arms"].items():
        print(f"{name:48s} up med {arm['upstream']['median_us']:8.1f}us "
              f"fork med {arm['fork']['median_us']:8.1f}us "
              f"paired {arm['ratio_paired_median']:.3f}x "
              f"median {arm['ratio_median']:.3f}x "
              f"min {arm['ratio_min']:.3f}x")
    for name, arm in report["layout_variants_vs_upstream"].items():
        print(f"layout {name:38s} paired {arm['ratio_paired_median']:.3f}x "
              f"median {arm['ratio_median']:.3f}x min {arm['ratio_min']:.3f}x")
    print("steps min us:", report["steps_min_us"])
    print("pixel:", json.dumps(report["pixel"]))
    print("JSON:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
