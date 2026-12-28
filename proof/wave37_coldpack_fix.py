"""Wave37 COLD-PACK-FIX: rerun of wave37_coldpack.py arms against the
SHIPPED renderer patch (np.empty consts, tracked verts,
surface_params once, all-None maps gkey shortcut, einsum normal
length with linalg.norm kept under pixel_compat).

Paired ABBA vs upstream Ashen 5a0eb6f (git archive verbatim),
1 object = cylinder(0.5, 1, 48) = 564 verts, scale (1,1,2),
inner 100, rounds 31, gc off in blocks, OMP_NUM_THREADS=1.
Cold = Rust pack library not loaded (asserted), no cache hit in any
arm. Frame cache OFF, named: ASHEN_FRAME_CACHE=0 whole process.
Then: packed identity checks, pixel_compat identity vs upstream
(320x180 shadow512 samples1, EGL llvmpipe), and a main-render spot
check (meridian sequence, 1280x720, Renderer defaults
shadow1536/samples4, ABBA rounds=2 frames=4) -- a spot check only,
not the full wave34 4-scene matrix.

Run: PYTHONPATH=$HOME/.local/lib/python3.12/site-packages \\
  OMP_NUM_THREADS=1 LP_NUM_THREADS=2 \\
  python3 contrib/ashen_easy/proof/wave37_coldpack_fix.py
Writes proof/wave37_coldpack_fix.json next to this file.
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
from benchmark_abba import abba as render_abba, load_upstream  # noqa: E402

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


def abba(fn_up, fn_fork, inner, rounds=31):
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


def identity_checks():
    out = {}
    # Consts bit-identical to the old np.r_ build.
    mat = fork.Material("#cb7545", roughness=0.6, metallic=0.25,
                        emissive="#ff8800", emissive_strength=1.5,
                        alpha=0.9, transmission=0.3, ior=1.4,
                        attenuation_color="#88ccff", occlusion=0.7)
    consts, consts_f4, _ = fr._material_consts(mat, {})
    ref = np.r_[mat.linear_rgb(), mat.roughness, mat.metallic,
                mat.grain, mat.reflection, mat.emissive_rgb(),
                mat.alpha, mat.transmission, mat.emissive_strength,
                mat.alpha_cutoff, mat.ior, mat.normal_strength,
                mat.ao_strength, mat.thickness,
                mat.attenuation_rgb(), mat.occlusion]
    out["consts_bit_identical_to_np_r"] = bool(
        np.array_equal(consts, ref)
        and np.array_equal(consts_f4, ref.astype("f4")))
    # Default (einsum) packed == pixel_compat (linalg.norm) packed,
    # single opaque object and a 60-object opaque scene (compat
    # groups concatenated in plan order vs the merged default group).
    for label, scene in (("cylinder48", build_scene(fork, fg)),
                         ("opaque60", None)):
        if scene is None:
            rng = np.random.default_rng(7)
            scene = fork.Scene()
            for i in range(60):
                scene.add(
                    fg.cylinder(0.5, 1, 24),
                    fork.Material("#%02x%02x%02x" % (i * 4 % 256,
                                                     i * 7 % 256,
                                                     i * 11 % 256),
                                  roughness=float(rng.random()),
                                  metallic=float(rng.random())),
                    position=tuple(rng.normal(size=3)),
                    rotation=tuple(rng.uniform(0, 360, 3)),
                    scale=tuple(rng.uniform(0.3, 3, 3)))
        os.environ["ASHEN_RUST_PACK"] = "0"
        try:
            default = fr._geometry(scene)
            compat = fr._geometry(scene, pixel_compat=True)
        finally:
            del os.environ["ASHEN_RUST_PACK"]
        compat_rows = np.vstack([g[2] for g in compat[0]])
        out[f"packed_default_eq_compat_{label}"] = bool(
            np.array_equal(default[0][0][2], compat_rows)
            and np.array_equal(np.asarray(default[2]),
                               np.asarray(compat[2])))
    # Einsum vs linalg length on random normals: f8 may differ by
    # 1 ulp; the packed f4 rows are what ships.
    rng = np.random.default_rng(37)
    f8_rows = f4_rows = total = 0
    for _ in range(5):
        n = rng.normal(size=(200000, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        x = n @ rng.normal(size=(3, 3))
        a = x / np.linalg.norm(x, axis=1, keepdims=True)
        b = x / np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
        f8_rows += int((a != b).any(axis=1).sum())
        f4_rows += int((a.astype("f4") != b.astype("f4")).any(axis=1).sum())
        total += len(x)
    out["einsum_vs_linalg_random"] = {
        "rows": total, "f8_rows_differing": f8_rows,
        "f4_packed_rows_differing": f4_rows}
    return out


def main():
    report = {
        "wave": "wave37 cold-pack FIX shipped, _geometry vs upstream 5a0eb6f",
        "frame_cache": "OFF (ASHEN_FRAME_CACHE=0 named, whole process)",
        "load_average_at_start": os.getloadavg(),
        "arms": {},
    }
    report["identity"] = identity_checks()
    scene_up = build_scene(upstream, ug)
    scene_fork = build_scene(fork, fg)
    verts = len(scene_fork.objects[0].mesh.positions)
    report["verts"] = verts
    assert fr._RUST_PACK_LIB is None, "Rust pack lib already loaded"
    assert verts < fr._RUST_PACK_MIN_VERTS

    # Arm 1: disclosed cold benchmark, cache=None both sides.
    report["arms"]["cold cache=None (disclosed)"] = abba(
        lambda: ur._geometry(scene_up),
        lambda: fr._geometry(scene_fork), 100)
    assert fr._RUST_PACK_LIB is None, "cold arm loaded Rust lib"

    # Arm 2: Renderer cache dict, geometry cache OFF (repack always).
    cache = {}
    os.environ["ASHEN_GEOMETRY_CACHE"] = "0"
    report["arms"]["cold cache-dict GEOMETRY_CACHE=0"] = abba(
        lambda: ur._geometry(scene_up),
        lambda: fr._geometry(scene_fork, cache), 100)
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
        lambda: ur._geometry(scene_up), moved_pack, 100)
    report["moved_miss_cache_hits"] = (
        fr._GEOMETRY_STATS["cache_hits"] - hits_before)
    assert fr._RUST_PACK_LIB is None

    if "--arms-only" in sys.argv:
        # Cold arms only (repeat runs under varying load); the full
        # run's JSON (pixel + main spot) is left untouched.
        print("load start/end:", report["load_average_at_start"],
              os.getloadavg())
        for name, arm in report["arms"].items():
            print(f"{name:48s} up med {arm['upstream']['median_us']:8.1f}us "
                  f"fork med {arm['fork']['median_us']:8.1f}us "
                  f"paired {arm['ratio_paired_median']:.3f}x "
                  f"median {arm['ratio_median']:.3f}x "
                  f"min {arm['ratio_min']:.3f}x")
        return 0

    # Pixel identity: same fork-built 1-object scene+camera to
    # upstream Renderer, fork default, fork pixel_compat.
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
    assert fr._RUST_PACK_LIB is None, "pixel leg loaded Rust lib"

    # Main-render spot check (not the full wave34 matrix): meridian
    # sequence 1280x720, Renderer defaults, ABBA rounds=2 frames=4.
    # This leg is expected to load the Rust pack lib (large scene).
    try:
        from ashen_core.examples import SCENES
        frames = [SCENES["meridian"](2.5 + i / 24) for i in range(4)]
        report["main_render_spot"] = {
            "scene": "meridian sequence", "width": 1280, "height": 720,
            "frames_per_block": 4, "rounds": 2,
            "result": render_abba(upstream, fork, 1280, 720, frames, 2),
        }
    except Exception as exc:
        report["main_render_spot"] = {
            "error": f"{type(exc).__name__}: {exc}"}

    report["rust_pack_lib_loaded_at_end"] = fr._RUST_PACK_LIB is not None
    report["geometry_stats"] = dict(fr._GEOMETRY_STATS)
    report["load_average_at_end"] = os.getloadavg()
    out_path = HERE / "wave37_coldpack_fix.json"
    out_path.write_text(json.dumps(report, indent=2))
    for name, arm in report["arms"].items():
        print(f"{name:48s} up med {arm['upstream']['median_us']:8.1f}us "
              f"fork med {arm['fork']['median_us']:8.1f}us "
              f"paired {arm['ratio_paired_median']:.3f}x "
              f"median {arm['ratio_median']:.3f}x "
              f"min {arm['ratio_min']:.3f}x")
    print("identity:", json.dumps(report["identity"]))
    print("pixel:", json.dumps(report["pixel"]))
    spot = report["main_render_spot"]
    if "result" in spot:
        r = spot["result"]
        print(f"main spot meridian seq 1280x720: up med "
              f"{r['upstream']['median_ms']:.1f} min "
              f"{r['upstream']['min_ms']:.1f} ms | fork med "
              f"{r['fork']['median_ms']:.1f} min {r['fork']['min_ms']:.1f} "
              f"ms | {r['speedup_median']:.2f}x median "
              f"{r['speedup_min']:.2f}x min n={r['fork']['n']}/arm")
    else:
        print("main spot:", json.dumps(spot))
    print("load start/end:", report["load_average_at_start"],
          report["load_average_at_end"])
    print("JSON:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
