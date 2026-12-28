"""Wave25 SPEED-A proof: fork vs upstream Ashen main (git HEAD 5a0eb6f)
for every comparable non-render operation, ABBA, small inputs.

Areas: geometry build/normals (triangles/box/prism/cylinder/lathe/ring,
Mesh construct), vertex packing (renderer._geometry), scene load
(built-in example scenes + Scene.add), material colour, texture/UV.

Honest scope notes:
* Upstream has NO UVs/textures: fork geometry additionally builds
  corner UVs on every primitive, and fork packing writes 30 floats per
  vertex vs upstream 13. Ratios below are despite that extra work.
* Texture/UV-only ops (Texture construct, transform_uvs, triangles
  with uvs, textured packing) have no upstream equivalent; they are
  reported as fork-only timings against a stated budget, never as a
  vs-main ratio.
* Render is not measured here (separate ABBA in benchmark_abba.py;
  light-work window). Packing/scene/geometry paths use no GL context;
  if moderngl is absent a stub satisfies the package import only.
* Method: warmup both sides, then ABBA blocks x rounds, gc disabled
  inside blocks, median of per-block per-call microseconds is the
  headline (min also reported). Checksums: sha256 of positions+normals
  bytes plus max abs diff vs upstream; fork UV shape/sha256 stated.

Usage: OMP_NUM_THREADS=1 python3 contrib/ashen_easy/proof_wave25_speed_main.py
Writes proof/wave25_speed_main.json next to this file.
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

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from benchmark_abba import load_upstream  # noqa: E402

upstream = load_upstream()  # also stubs moderngl if absent (see docstring)
sys.path.insert(0, str(ROOT / "Ashen Core/src"))
import ashen_core as fork  # noqa: E402
from ashen_core import geometry as fg  # noqa: E402
from ashen_upstream import geometry as ug  # noqa: E402

ROUNDS = 5


def _block(fn, inner):
    gc.collect()
    gc.disable()
    try:
        start = time.perf_counter()
        for _ in range(inner):
            result = fn()
        elapsed = time.perf_counter() - start
    finally:
        gc.enable()
    return elapsed / inner * 1e6, result  # us per call


def abba(fn_up, fn_fork, inner, rounds=ROUNDS):
    fn_up(); fn_fork()  # warmup (caches, imports, topology)
    samples = {"upstream": [], "fork": []}
    for _ in range(rounds):
        for name, fn in (("upstream", fn_up), ("fork", fn_fork),
                         ("fork", fn_fork), ("upstream", fn_up)):
            us, _ = _block(fn, inner)
            samples[name].append(us)
    out = {}
    for name, values in samples.items():
        out[name] = {"median_us": round(statistics.median(values), 2),
                     "min_us": round(min(values), 2),
                     "blocks_us": [round(v, 2) for v in values]}
    out["ratio_median"] = round(out["upstream"]["median_us"]
                                / out["fork"]["median_us"], 3)
    out["ratio_min"] = round(out["upstream"]["min_us"]
                             / out["fork"]["min_us"], 3)
    out["inner_per_block"] = inner
    return out


def mesh_checksum(mesh_up, mesh_fork):
    def sha(mesh):
        return hashlib.sha256(
            np.ascontiguousarray(mesh.positions).tobytes()
            + np.ascontiguousarray(mesh.normals).tobytes()).hexdigest()
    return {
        "verts": int(len(mesh_fork.positions)),
        "positions_max_abs_diff": float(np.abs(
            mesh_up.positions - mesh_fork.positions).max()),
        "normals_max_abs_diff": float(np.abs(
            mesh_up.normals - mesh_fork.normals).max()),
        "pos_norm_sha256_upstream": sha(mesh_up),
        "pos_norm_sha256_fork": sha(mesh_fork),
        "pos_norm_identical": sha(mesh_up) == sha(mesh_fork),
        "fork_uvs": None if mesh_fork.uvs is None else {
            "shape": list(mesh_fork.uvs.shape),
            "sha256": hashlib.sha256(
                np.ascontiguousarray(mesh_fork.uvs).tobytes()).hexdigest()},
        "upstream_uvs": None,
    }


def scene_checksum(scene_up, camera_up, scene_fork, camera_fork):
    def stats(scene):
        return {"objects": len(scene.objects),
                "total_verts": int(sum(len(o.mesh.positions)
                                       for o in scene.objects)),
                "positions_sum": float(sum(
                    float(o.mesh.positions.sum()) for o in scene.objects))}
    a, b = stats(scene_up), stats(scene_fork)
    return {"upstream": a, "fork": b,
            "objects_equal": a["objects"] == b["objects"],
            "total_verts_equal": a["total_verts"] == b["total_verts"],
            "positions_sum_abs_diff": abs(a["positions_sum"]
                                          - b["positions_sum"])}


def main():
    ops = {}

    # --- geometry build / normals -------------------------------------
    n = 24
    verts = np.array([(i, j, 0.1 * ((i * j) % 5))
                      for j in range(n) for i in range(n)], dtype='f4')
    faces = np.array(
        [(j * n + i, j * n + i + 1, (j + 1) * n + i)
         for j in range(n - 1) for i in range(n - 1)]
        + [(j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
           for j in range(n - 1) for i in range(n - 1)])
    profile = [(1, 0), (2, 0), (2.5, 1), (1.5, 2), (0.5, 2), (0, 1)]
    lathe_profile = [(0.2, 0), (0.5, 0.3), (0.4, 0.8), (0.25, 1.2)]
    geometry_ops = [
        ("triangles grid 1058tri", 200,
         lambda: ug.triangles(verts, faces),
         lambda: fg.triangles(verts, faces)),
        ("box 1x2x3", 600,
         lambda: ug.box(1, 2, 3), lambda: fg.box(1, 2, 3)),
        ("prism hexagon", 600,
         lambda: ug.prism(profile, 1.5), lambda: fg.prism(profile, 1.5)),
        ("cylinder sides48", 200,
         lambda: ug.cylinder(0.5, 1, 48), lambda: fg.cylinder(0.5, 1, 48)),
        ("lathe 4row sides48", 150,
         lambda: ug.lathe(lathe_profile, 48),
         lambda: fg.lathe(lathe_profile, 48)),
        ("ring 96x10", 20,
         lambda: ug.ring(1, 0.3), lambda: fg.ring(1, 0.3)),
    ]
    for name, inner, fn_up, fn_fork in geometry_ops:
        ops[name] = {**abba(fn_up, fn_fork, inner),
                     "checksum": mesh_checksum(fn_up(), fn_fork()),
                     "note": "fork also builds corner UVs; upstream none"}

    rng = np.random.default_rng(1)
    pos = rng.random((3000, 3), dtype=np.float32)
    nrm = np.tile([0, 0, 1], (3000, 1)).astype('f4')
    ops["Mesh construct 3000verts"] = {
        **abba(lambda: upstream.Mesh(pos.copy(), nrm.copy()),
               lambda: fork.Mesh(pos.copy(), nrm.copy()), 400),
        "checksum": mesh_checksum(upstream.Mesh(pos, nrm),
                                  fork.Mesh(pos, nrm))}

    # --- packing --------------------------------------------------------
    def build_scene(mod, geom):
        scene = mod.Scene()
        mat = mod.Material("#cb7545", roughness=0.6)
        mesh = geom.cylinder(0.5, 1, 48)
        for i in range(40):
            scene.add(mesh, mat, position=(i * 0.1, 0, 0),
                      rotation=(0, 0, i * 3), scale=(1, 1, 2))
        return scene

    scene_up = build_scene(upstream, ug)
    scene_fork = build_scene(fork, fg)
    from ashen_upstream.renderer import _geometry as pack_up
    from ashen_core.renderer import _geometry as pack_fork
    up_chunk, up_casters = pack_up(scene_up)
    fork_opaque, fork_transparent, fork_casters = pack_fork(scene_fork)
    fork_chunk = fork_opaque[0][2]
    ops["packing _geometry 40obj"] = {
        **abba(lambda: pack_up(scene_up), lambda: pack_fork(scene_fork), 15),
        "checksum": {
            "upstream_chunk_shape": list(up_chunk.shape),
            "fork_chunk_shape": list(fork_chunk.shape),
            "shared13_max_abs_diff": float(np.abs(
                up_chunk - fork_chunk[:, :13]).max()),
            "casters_shape_upstream": list(up_casters.shape),
            "casters_shape_fork": list(fork_casters.shape),
            "casters_max_abs_diff": float(np.abs(
                np.sort(up_casters, axis=0)
                - np.sort(np.asarray(fork_casters), axis=0)).max())},
        "note": "fork packs 30 floats/vert (uv+pbr) vs upstream 13; "
                "Rust pack30 path when built, else NumPy"}

    # --- scene load -----------------------------------------------------
    from ashen_upstream.examples import SCENES as scenes_up
    from ashen_core.examples import SCENES as scenes_fork
    for name, inner in (("colonnade", 8), ("courtyard", 8),
                        ("mobile", 3)):
        ops[f"scene load {name}"] = {
            **abba(lambda name=name: scenes_up[name](2.5),
                   lambda name=name: scenes_fork[name](2.5), inner, rounds=8),
            "checksum": scene_checksum(*scenes_up[name](2.5),
                                       *scenes_fork[name](2.5))}
    # meridian caches its structure (lru_cache both sides): cold load =
    # clear cache before every single call, ABBA order, median of singles.
    import importlib
    meridian_up = importlib.import_module("ashen_upstream.examples.meridian")
    meridian_fork = importlib.import_module("ashen_core.examples.meridian")

    def cold(module_scenes, module_meridian):
        module_meridian._structure.cache_clear()
        return module_scenes["meridian"](2.5)

    samples = {"upstream": [], "fork": []}
    for _ in range(6):
        for name, fn in (("upstream", lambda: cold(scenes_up, meridian_up)),
                         ("fork", lambda: cold(scenes_fork, meridian_fork)),
                         ("fork", lambda: cold(scenes_fork, meridian_fork)),
                         ("upstream", lambda: cold(scenes_up, meridian_up))):
            us, _ = _block(fn, 1)
            samples[name].append(us)
    ops["scene load meridian (cold, cache cleared)"] = {
        **{name: {"median_us": round(statistics.median(v), 2),
                  "min_us": round(min(v), 2),
                  "blocks_us": [round(x, 2) for x in v]}
           for name, v in samples.items()},
        "checksum": scene_checksum(*cold(scenes_up, meridian_up),
                                   *cold(scenes_fork, meridian_fork))}
    ops["scene load meridian (cold, cache cleared)"]["ratio_median"] = round(
        ops["scene load meridian (cold, cache cleared)"]["upstream"]["median_us"]
        / ops["scene load meridian (cold, cache cleared)"]["fork"]["median_us"], 3)
    ops["scene load meridian (cold, cache cleared)"]["ratio_min"] = round(
        ops["scene load meridian (cold, cache cleared)"]["upstream"]["min_us"]
        / ops["scene load meridian (cold, cache cleared)"]["fork"]["min_us"], 3)
    ops["scene load meridian (cold, cache cleared)"]["inner_per_block"] = 1

    ops["Scene build 40 adds (mesh+mat prebuilt)"] = abba(
        lambda: build_scene(upstream, ug), lambda: build_scene(fork, fg), 30)
    # note: build_scene also builds one cylinder + one Material per call

    # --- material -------------------------------------------------------
    mat_up = upstream.Material("#cb7545", roughness=0.6)
    mat_fork = fork.Material("#cb7545", roughness=0.6)
    ops["Material construct"] = {
        **abba(lambda: upstream.Material("#cb7545", roughness=0.6),
               lambda: fork.Material("#cb7545", roughness=0.6), 3000),
        "note": "fork Material validates ~35 PBR/map fields vs upstream 5"}
    ops["Material.linear_rgb (prebuilt)"] = {
        **abba(mat_up.linear_rgb, mat_fork.linear_rgb, 5000),
        "checksum": {"max_abs_diff": float(np.abs(
            mat_up.linear_rgb() - mat_fork.linear_rgb()).max())}}

    # --- fork-only texture/UV (no upstream equivalent) ------------------
    from ashen_core.scene import Texture
    tex = Texture(64, 64, bytes(64 * 64 * 3), uv_scale=(2, 3),
                  uv_offset=(0.1, -0.2), uv_rotation=30)
    uvs10k = np.random.default_rng(2).random((10000, 2), dtype=np.float32)
    uv_grid = np.random.default_rng(3).random((len(verts), 2), dtype=np.float32)
    textured_scene = fork.Scene()
    textured_scene.add(fg.box(1, 1, 1),
                       fork.Material("#ffffff", texture=tex))
    fork_only = {}
    for name, fn, inner, budget in (
            ("Texture construct 64x64",
             lambda: Texture(64, 64, bytes(64 * 64 * 3)), 2000, 50),
            ("Texture.transform_uvs 10k",
             lambda: tex.transform_uvs(uvs10k), 100, 1000),
            ("triangles with uvs grid 1058tri",
             lambda: fg.triangles(verts, faces, uv_grid), 200, 400),
            ("packing textured 1 box",
             lambda: pack_fork(textured_scene), 200, 200)):
        fn()
        blocks = [_block(fn, inner)[0] for _ in range(4)]
        median = round(statistics.median(blocks), 2)
        fork_only[name] = {"median_us": median, "budget_us": budget,
                           "within_budget": median <= budget,
                           "blocks_us": [round(b, 2) for b in blocks]}
    try:
        import rust_pack
        rust_available = rust_pack.available()
    except Exception:
        rust_available = False

    below = [name for name, op in ops.items() if op["ratio_median"] < 1.0]
    report = {
        "wave": "wave25 SPEED-A vs-main comparable ops",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "method": "ABBA blocks x5 rounds (scene load x8, finer blocks), warmup, gc off in blocks, "
                  "median of per-block per-call us; small inputs; "
                  "single-thread env recommended OMP_NUM_THREADS=1",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "rust_pack_available": rust_available,
        "load_average_at_start": os.getloadavg(),
        "ops": ops,
        "fork_only_no_upstream_equivalent": fork_only,
        "ops_below_1x_median": below,
    }
    out_path = HERE / "proof" / "wave25_speed_main.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    for name, op in ops.items():
        print(f"{name:42s} up {op['upstream']['median_us']:10.1f}us "
              f"fork {op['fork']['median_us']:10.1f}us "
              f"ratio {op['ratio_median']:.3f}x median "
              f"{op['ratio_min']:.3f}x min")
    for name, item in fork_only.items():
        print(f"{name:42s} fork-only {item['median_us']:10.1f}us "
              f"budget {item['budget_us']}us ok={item['within_budget']}")
    print("below 1x:", below or "none")
    print("JSON:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
