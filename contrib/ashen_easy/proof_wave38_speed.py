"""Wave38 SPEED extra legs vs Ashen main 5a0eb6f.

--cold-extra : MUST run in a fresh process before anything loads the
  Rust pack lib. Cold 1-obj packing (wave37 fix recheck), warm packing,
  Instance construct (only upstream-comparable op not in the 46-op
  matrix), and fork-only timings for scatter/cloth/formats/normals
  (upstream Ashen has NO scatter/cloth/format IO at all, so no ratio
  is possible -- timing only, honest NO).
--render : main render ABBA, all 4 Ashen scenes, 1280x720,
  sequence + same-frame, frame cache OFF, EGL llvmpipe.
Writes proof/wave38_speed_cold_extra.json / wave38_speed_render.json.
"""
from __future__ import annotations
import argparse, json, os, statistics, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("ASHEN_FRAME_CACHE", "0")
import proof_wave25_speed_main as base  # noqa: E402
upstream, fork = base.upstream, base.fork
fg, ug = base.fg, base.ug
from ashen_upstream import scene as us, renderer as ur  # noqa: E402
from ashen_core import scene as fs, renderer as fr  # noqa: E402
import proof_wave35_speed_ops as w35  # noqa: E402  (abba helper only)
abba = w35.abba


def build_scene(mod, geom, count=1):
    scene = mod.Scene()
    mat = mod.Material("#cb7545", roughness=0.6)
    mesh = geom.cylinder(0.5, 1, 48)
    for i in range(count):
        scene.add(mesh, mat, position=(i * 0.1, 0, 0),
                  rotation=(0, 0, i * 3), scale=(1, 1, 2),
                  casts_shadow=True)
    return scene


def fork_only(name, fn, inner, blocks=6):
    fn()
    vals = [base._block(fn, inner)[0] for _ in range(blocks)]
    return {"median_us": round(statistics.median(vals), 2),
            "min_us": round(min(vals), 2),
            "blocks_us": [round(v, 2) for v in vals],
            "inner_per_block": inner,
            "note": "fork-only: upstream Ashen has no equivalent; no ratio"}


def run_cold_extra():
    report = {"wave": "wave38 cold-pack + extra comparable + fork-only",
              "upstream_commit": "5a0eb6f",
              "frame_cache": os.environ.get("ASHEN_FRAME_CACHE"),
              "load_average_at_start": os.getloadavg(), "ops": {},
              "fork_only": {}}
    # 1. Cold packing FIRST, before Rust pack lib can load (>=4096 gate).
    s1u, s1f = build_scene(upstream, ug), build_scene(fork, fg)
    report["ops"]["packing _geometry 1obj (cold, Rust not loaded)"] = abba(
        lambda: ur._geometry(s1u), lambda: fr._geometry(s1f), 200, rounds=21)
    # 2. Instance construct (comparable, not in 46-op matrix).
    mesh_u, mesh_f = ug.cylinder(0.5, 1, 48), fg.cylinder(0.5, 1, 48)
    mat_u = upstream.Material("#cb7545", roughness=0.6)
    mat_f = fork.Material("#cb7545", roughness=0.6)
    pos = np.zeros(3); tr = np.eye(4)
    report["ops"]["Instance construct"] = abba(
        lambda: us.Instance(mesh_u, mat_u, pos, tr, True),
        lambda: fs.Instance(mesh_f, mat_f, pos, tr, True), 5000, rounds=15)
    # 3. Warm packing (40obj loads Rust, matrix order).
    s40f = build_scene(fork, fg, 40)
    fr._geometry(s40f)
    report["ops"]["packing _geometry 1obj (Rust loaded)"] = abba(
        lambda: ur._geometry(s1u), lambda: fr._geometry(s1f), 200, rounds=21)

    # 4. Fork-only: scatter / cloth / formats / normals.
    sys.path.insert(0, str(HERE.parent))
    from ashen_easy.scatter import scatter_points
    report["fork_only"]["scatter_points 10k"] = fork_only(
        "scatter", lambda: scatter_points(10000, seed=1), 5)
    report["fork_only"]["scatter_points 100k"] = fork_only(
        "scatter100k", lambda: scatter_points(100000, seed=1), 1)
    from ashen_easy.cloth import Cloth
    def cloth_step():
        c = Cloth(cols=21, rows=21, wind=(2.0, 0.5, 0.0))
        c.pin_top_row() if hasattr(c, "pin_top_row") else None
        for _ in range(10):
            c.step(1 / 60)
        return c
    report["fork_only"]["cloth construct+10 steps 21x21"] = fork_only(
        "cloth", cloth_step, 3)
    from ashen_easy import formats as fmt
    mesh = fg.cylinder(0.5, 1, 96)
    verts = [tuple(map(float, v)) for v in mesh.positions]
    faces = [(i, i + 1, i + 2) for i in range(0, len(verts), 3)]
    model = fmt.Model(vertices=verts, faces=faces,
                      normals=[tuple(map(float, n)) for n in mesh.normals],
                      uvs=[tuple(map(float, u)) for u in mesh.uvs]
                      if mesh.uvs is not None else [],
                      name="cyl96")
    report["fork_only"][f"formats OBJ save bytes ({len(verts)} verts)"] = \
        fork_only("obj_save", lambda: fmt.save_model_bytes(model, "obj"), 5)
    obj_bytes = fmt.save_model_bytes(model, "obj")
    report["fork_only"]["formats OBJ load bytes"] = fork_only(
        "obj_load", lambda: fmt.load_model_bytes(obj_bytes, "obj"), 5)
    report["fork_only"]["formats GLB save bytes"] = fork_only(
        "glb_save", lambda: fmt.save_model_bytes(model, "glb"), 5)
    glb_bytes = fmt.save_model_bytes(model, "glb")
    report["fork_only"]["formats GLB load bytes"] = fork_only(
        "glb_load", lambda: fmt.load_model_bytes(glb_bytes, "glb"), 5)
    report["fork_only"]["formats FBX save bytes"] = fork_only(
        "fbx_save", lambda: fmt.save_model_bytes(model, "fbx"), 3)
    # normals: cloth normals + triangles already covers mesh normals in matrix
    c = Cloth(cols=41, rows=41)
    report["fork_only"]["cloth normals 41x41"] = fork_only(
        "normals", lambda: c.normals(), 20)
    report["load_average_at_end"] = os.getloadavg()
    out = HERE / "proof" / "wave38_speed_cold_extra.json"
    out.write_text(json.dumps(report, indent=2))
    for name, op in report["ops"].items():
        print(f"{name:48s} up {op['upstream']['median_us']:9.1f}us "
              f"fork {op['fork']['median_us']:9.1f}us "
              f"paired {op['ratio_paired_median']:.3f}x "
              f"median {op['ratio_median']:.3f}x min {op['ratio_min']:.3f}x")
    for name, item in report["fork_only"].items():
        print(f"{name:48s} fork-only median {item['median_us']:10.1f}us "
              f"min {item['min_us']:.1f}us (no upstream equivalent)")
    print("load start", report["load_average_at_start"],
          "end", report["load_average_at_end"])
    print("JSON:", out)
    return 0


def run_render():
    os.environ["ASHEN_FRAME_CACHE"] = "0"
    import moderngl
    if os.environ.get("ASHEN_GL_BACKEND", "egl") == "egl":
        original = moderngl.create_standalone_context
        moderngl.create_standalone_context = (
            lambda **kw: original(backend="egl", **kw))
    # else x11 under xvfb-run: same Mesa llvmpipe rasteriser
    import benchmark_abba
    from ashen_core.examples import SCENES
    width, height, frames, rounds = 1280, 720, 5, 3
    report = {"wave": "wave38 main render ABBA all 4 scenes 720p",
              "upstream_commit": "5a0eb6f", "width": width, "height": height,
              "frames_per_block": frames, "rounds": rounds,
              "frame_cache": "OFF (ASHEN_FRAME_CACHE=0)",
              "method": "ABBA blocks x3 rounds, 1 warmup frame/block, "
                        "identical fork-built Scene/Camera to both "
                        "renderers, EGL llvmpipe, geometry/GPU/shadow "
                        "caches at shipped defaults",
              "load_average_at_start": os.getloadavg(), "results": {}}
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
            print(f"{name} {label}: upstream med "
                  f"{result['upstream']['median_ms']:.1f} min "
                  f"{result['upstream']['min_ms']:.1f} ms | fork med "
                  f"{result['fork']['median_ms']:.1f} min "
                  f"{result['fork']['min_ms']:.1f} ms | "
                  f"{result['speedup_median']:.3f}x median "
                  f"{result['speedup_min']:.3f}x min "
                  f"load={os.getloadavg()}", flush=True)
    report["scenes_below_3x_median"] = below
    report["load_average_at_end"] = os.getloadavg()
    out = HERE / "proof" / "wave38_speed_render.json"
    out.write_text(json.dumps(report, indent=2))
    print("below 3x median:", below or "none")
    print("JSON:", out)
    return 1 if below else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold-extra", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    if args.render:
        sys.exit(run_render())
    sys.exit(run_cold_extra())
