"""Wave26 SPEED proof: faster than Ashen main on every comparable
operation, Rust image kernels, main render ABBA rerun (current tree).

Sections (default: main + rust; render is heavy, run it quiet):
  --main    fork vs upstream Ashen main (git HEAD 5a0eb6f) operation
            matrix, ABBA median: geometry build/normals, Mesh and
            Material construct, Material.linear_rgb, vertex packing,
            scene load (all 4 built-in scenes, genuine upstream
            classes), Scene build. Fork-only ops (texture/UV, full
            PBR validation) timed against a budget, never as a ratio.
            -> proof/wave26_speed_main.json
  --rust    Rust-vs-Python ABBA matrix (benchmark_rust.matrix):
            pathtrace, cloth/liquid/particles, scatter, formats IO,
            and the wave26 image blur/resize kernels (bit-identical
            checksums asserted). Tiny physics gated to Python ~1.0x
            by construction, named. -> proof/wave26_speed_rust.json
  --render  Main render ABBA, current tree, ALL built-in scenes
            (meridian/colonnade/mobile/courtyard), sequence +
            same-frame, 1280x720. CACHE-OFF stated and enforced:
            ASHEN_GEOMETRY_CACHE=0 ASHEN_GPU_CACHE=0
            ASHEN_SHADOW_CACHE=0 ASHEN_FRAME_CACHE=0 for the fork
            (upstream has no such caches), so no ratio is cache
            inflation. Identical fork-built Scene/Camera objects are
            fed to both renderers (upstream duck-types them), as in
            benchmark_abba.py. Needs real moderngl + a GL context:
              LP_NUM_THREADS=1 PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:"Ashen Core/src" \
                xvfb-run -a python3 contrib/ashen_easy/proof_wave26_speed.py --render
            -> proof/wave26_speed_render.json
  --render-cache-on  Same render ABBA with fork caches at their
            shipped defaults, labelled as such (comparison only).
            -> proof/wave26_speed_render_cache_on.json

Exit 1 if any comparable vs-main op or measured Rust op is <1x
median (gated tiny physics: <0.95 fails), or any render scene/mode
is <3x median (the standing main-render bar).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proof_wave25_speed_main as base  # noqa: E402  (loads upstream+fork)

upstream, fork = base.upstream, base.fork
fg, ug = base.fg, base.ug
abba = base.abba

CACHE_ENV = ("ASHEN_GEOMETRY_CACHE", "ASHEN_GPU_CACHE",
             "ASHEN_SHADOW_CACHE", "ASHEN_FRAME_CACHE")


def _upstream_scenes():
    """Genuine upstream example scenes: upstream studies/meridian do
    `from ashen_core import ...`, which binds the FORK classes once
    the fork is loaded (wave25 SPEED-A bug). Execute the extracted
    upstream sources with that import rewritten to ashen_upstream."""
    scenes, modules = {}, {}
    for mod_name, names in (("studies", ("colonnade", "courtyard", "mobile")),
                            ("meridian", ("meridian",))):
        src = (Path(upstream.__file__).parent / "examples"
               / f"{mod_name}.py").read_text()
        module = types.ModuleType(f"ashen_upstream_{mod_name}")
        exec(compile(src.replace("from ashen_core import",
                                 "from ashen_upstream import"),
                     f"ashen_upstream/examples/{mod_name}.py", "exec"),
             module.__dict__)
        assert module.Material.__module__ == "ashen_upstream.scene", \
            module.Material.__module__
        modules[mod_name] = module
        for name in names:
            scenes[name] = getattr(module, name)
    return scenes, modules["meridian"]


def run_main():
    ops = {}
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
    for name, inner, fn_up, fn_fork in [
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
             lambda: ug.ring(1, 0.3), lambda: fg.ring(1, 0.3))]:
        ops[name] = {**abba(fn_up, fn_fork, inner),
                     "checksum": base.mesh_checksum(fn_up(), fn_fork()),
                     "note": "fork also builds corner UVs; upstream none"}

    rng = np.random.default_rng(1)
    pos = rng.random((3000, 3), dtype=np.float32)
    nrm = np.tile([0, 0, 1], (3000, 1)).astype('f4')
    ops["Mesh construct 3000verts"] = {
        **abba(lambda: upstream.Mesh(pos.copy(), nrm.copy()),
               lambda: fork.Mesh(pos.copy(), nrm.copy()), 400),
        "checksum": base.mesh_checksum(upstream.Mesh(pos, nrm),
                                       fork.Mesh(pos, nrm))}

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
    fork_opaque, _fork_transparent, fork_casters = pack_fork(scene_fork)
    fork_chunk = fork_opaque[0][2]
    ops["packing _geometry 40obj"] = {
        **abba(lambda: pack_up(scene_up), lambda: pack_fork(scene_fork), 15),
        "checksum": {
            "upstream_chunk_shape": list(up_chunk.shape),
            "fork_chunk_shape": list(fork_chunk.shape),
            "shared13_max_abs_diff": float(np.abs(
                up_chunk - fork_chunk[:, :13]).max()),
            "casters_shape_upstream": list(up_casters.shape),
            "casters_shape_fork": list(fork_casters.shape)},
        "note": "fork packs 30 floats/vert (uv+pbr) vs upstream 13"}

    scenes_up, meridian_up = _upstream_scenes()
    from ashen_core.examples import SCENES as scenes_fork
    import importlib
    # `import ...examples.meridian as` binds the exported meridian()
    # function, not the submodule; import_module returns the module.
    meridian_fork = importlib.import_module("ashen_core.examples.meridian")
    for name, inner in (("colonnade", 8), ("courtyard", 8), ("mobile", 3)):
        ops[f"scene load {name}"] = {
            **abba(lambda name=name: scenes_up[name](2.5),
                   lambda name=name: scenes_fork[name](2.5), inner, rounds=8),
            "checksum": base.scene_checksum(*scenes_up[name](2.5),
                                            *scenes_fork[name](2.5))}
    # meridian caches its structure (lru_cache both sides): cold load.
    def cold(scenes, meridian):
        meridian._structure.cache_clear()
        return scenes["meridian"](2.5)
    samples = {"upstream": [], "fork": []}
    for _ in range(6):
        for name, fn in (
                ("upstream", lambda: cold(scenes_up, meridian_up)),
                ("fork", lambda: cold(scenes_fork, meridian_fork)),
                ("fork", lambda: cold(scenes_fork, meridian_fork)),
                ("upstream", lambda: cold(scenes_up, meridian_up))):
            us, _ = base._block(fn, 1)
            samples[name].append(us)
    med = {k: statistics.median(v) for k, v in samples.items()}
    ops["scene load meridian (cold, cache cleared)"] = {
        **{name: {"median_us": round(statistics.median(v), 2),
                  "min_us": round(min(v), 2),
                  "blocks_us": [round(x, 2) for x in v]}
           for name, v in samples.items()},
        "ratio_median": round(med["upstream"] / med["fork"], 3),
        "ratio_min": round(min(samples["upstream"])
                           / min(samples["fork"]), 3),
        "inner_per_block": 1,
        "checksum": base.scene_checksum(*cold(scenes_up, meridian_up),
                                        *cold(scenes_fork, meridian_fork))}

    ops["Scene build 40 adds (mesh+mat prebuilt)"] = abba(
        lambda: build_scene(upstream, ug), lambda: build_scene(fork, fg), 30)

    # Material: the wave25 <1x op (0.959x), wave26 identity-chain
    # fast path. Variants cover default-only and all-core-fields.
    for name, kwargs in (
            ("Material construct", {"roughness": 0.6}),
            ("Material construct default", {}),
            ("Material construct core fields",
             {"roughness": 0.6, "metallic": 0.8, "grain": 0.4,
              "reflection": 0.2})):
        ops[name] = {
            **abba(lambda kw=kwargs: upstream.Material("#cb7545", **kw),
                   lambda kw=kwargs: fork.Material("#cb7545", **kw), 3000),
            "note": "fork canonical-default extras take the core-only "
                    "validation path; any explicit extra field takes "
                    "full 29-field validation (fork-only, below)"}
    mat_up = upstream.Material("#cb7545", roughness=0.6)
    mat_fork = fork.Material("#cb7545", roughness=0.6)
    ops["Material.linear_rgb (prebuilt)"] = {
        **abba(mat_up.linear_rgb, mat_fork.linear_rgb, 5000),
        "checksum": {"max_abs_diff": float(np.abs(
            mat_up.linear_rgb() - mat_fork.linear_rgb()).max())}}

    # Fork-only: no upstream equivalent, budget timings, never ratios.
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
             lambda: pack_fork(textured_scene), 200, 200),
            ("Material construct full PBR validation",
             lambda: fork.Material("#cb7545", roughness=0.6, alpha=0.9,
                                   emissive="#221100", ior=1.4,
                                   double_sided=True), 3000, 10)):
        fn()
        blocks = [base._block(fn, inner)[0] for _ in range(4)]
        median = round(statistics.median(blocks), 2)
        fork_only[name] = {"median_us": median, "budget_us": budget,
                           "within_budget": median <= budget,
                           "blocks_us": [round(b, 2) for b in blocks]}

    below = [name for name, op in ops.items() if op["ratio_median"] < 1.0]
    report = {
        "wave": "wave26 SPEED vs-main operation matrix",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "method": "ABBA blocks x5 rounds (scene load x8, meridian cold "
                  "singles x6), warmup, gc off in blocks, median of "
                  "per-block per-call us; upstream scenes executed "
                  "against ashen_upstream (genuine upstream classes); "
                  "OMP_NUM_THREADS=1 recommended",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "load_average_at_start": os.getloadavg(),
        "ops": ops,
        "fork_only_no_upstream_equivalent": fork_only,
        "ops_below_1x_median": below,
    }
    out_path = HERE / "proof" / "wave26_speed_main.json"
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
    return 1 if below else 0


def run_rust():
    import benchmark_rust
    rows = benchmark_rust.matrix(rounds=3)
    slow = [r for r in rows if r["ratio_median"] is not None
            and r["ratio_median"] < (0.95 if r.get("gated_to_python")
                                     else 1.0)]
    no_rust = [r for r in rows if r["ratio_median"] is None]
    print(f"\n{len(rows)} ops: "
          f"{len(rows) - len(slow) - len(no_rust)} rust >=1x, "
          f"{len(slow)} rust <1x, {len(no_rust)} no Rust kernel")
    for r in slow:
        print(f"  <1x: {r['op']} {r['ratio_median']}x")
    for r in no_rust:
        print(f"  no-rust: {r['op']} owner={r['owner_no_rust']}")
    out = HERE / "proof" / "wave26_speed_rust.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(
        {"note": "wave26 small ABBA median (3 rounds, 6 samples/side), "
                 "same public API, python = bridge forced off, "
                 "checksums asserted; image blur/resize are the "
                 "wave26 Rust kernels (rust_core v4), bit-identical; "
                 "tiny physics gated to Python ~1.0x by construction",
         "load_average_at_start": os.getloadavg(),
         "rows": rows}, indent=2) + "\n")
    print(f"wrote {out}")
    return 1 if slow or no_rust else 0


def run_render(cache_off=True):
    # cache_off=True: every fork cache off (strictest).
    # cache_off="frame": shipped geometry/GPU/shadow caches at
    # defaults, frame cache OFF only -- the changing-frame render
    # path; frame-cache hits (~1ms) are never claimed as render
    # speed, so full cache-on is not a reported mode.
    if cache_off is True:
        for name in CACHE_ENV:
            os.environ[name] = "0"
    elif cache_off == "frame":
        for name in CACHE_ENV:
            os.environ.pop(name, None)
        os.environ["ASHEN_FRAME_CACHE"] = "0"
    else:
        for name in CACHE_ENV:
            os.environ.pop(name, None)
    import benchmark_abba
    from ashen_core.examples import SCENES
    width, height, frames, rounds = 1280, 720, 5, 3
    report = {
        "wave": "wave26 main render ABBA, current tree, all scenes",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "width": width, "height": height, "frames_per_block": frames,
        "rounds": rounds,
        "cache_off": cache_off if cache_off is True else False,
        "frame_cache_only_off": cache_off == "frame",
        "cache_env": {name: os.environ.get(name) for name in CACHE_ENV},
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "method": "ABBA blocks (upstream,fork,fork,upstream) x3 rounds, "
                  "1 warmup frame per block, median/min ms; identical "
                  "fork-built Scene/Camera objects fed to both "
                  "renderers; software GL llvmpipe, ratios are the "
                  "result" + ("; fork geometry/GPU/shadow/frame caches "
                              "ALL OFF (env above), upstream has none"
                              if cache_off is True else
                              "; geometry/GPU/shadow caches at shipped "
                              "defaults, frame cache OFF (no trivial "
                              "frame hits claimed)"),
        "load_average_at_start": os.getloadavg(),
        "results": {},
    }
    below = []
    for name in ("meridian", "colonnade", "mobile", "courtyard"):
        sequence = [SCENES[name](2.5 + i / 24) for i in range(frames)]
        same = [SCENES[name](2.5)] * frames
        for label, frame_list in (("sequence", sequence),
                                  ("same-frame", same)):
            result = benchmark_abba.abba(upstream, fork, width, height,
                                        frame_list, rounds)
            report["results"][f"{name} {label}"] = result
            if result["speedup_median"] < 3.0:
                below.append(f"{name} {label}")
            print(f"{name} {label} {width}x{height} "
                  f"cache_off={cache_off}: upstream med "
                  f"{result['upstream']['median_ms']:.1f} min "
                  f"{result['upstream']['min_ms']:.1f} ms | fork med "
                  f"{result['fork']['median_ms']:.1f} min "
                  f"{result['fork']['min_ms']:.1f} ms | "
                  f"{result['speedup_median']:.2f}x median "
                  f"{result['speedup_min']:.2f}x min | pixdiff max "
                  f"{result['pixel_diff']['max_channel']} n "
                  f"{result['pixel_diff']['pixels_differing']}/"
                  f"{result['pixel_diff']['pixels_total']}", flush=True)
    report["scenes_below_3x_median"] = below
    suffix = "" if cache_off is True else "_framecache_off"
    out = HERE / "proof" / f"wave26_speed_render{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print("below 3x median:", below or "none")
    print("JSON:", out)
    return 1 if below else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", action="store_true")
    parser.add_argument("--rust", action="store_true")
    parser.add_argument("--render", action="store_true",
                        help="main render ABBA, caches OFF (heavy, quiet)")
    parser.add_argument("--render-cache-on", action="store_true",
                        help="main render ABBA, shipped geometry/GPU/"
                             "shadow defaults, frame cache OFF")
    args = parser.parse_args(argv)
    if not (args.main or args.rust or args.render or args.render_cache_on):
        args.main = args.rust = True
    rc = 0
    if args.main:
        rc |= run_main()
    if args.rust:
        rc |= run_rust()
    if args.render:
        rc |= run_render(cache_off=True)
    if args.render_cache_on:
        rc |= run_render(cache_off="frame")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
