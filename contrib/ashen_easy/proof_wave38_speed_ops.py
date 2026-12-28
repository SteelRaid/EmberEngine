"""Wave38 SPEED ops: wave35 46-op matrix re-run verbatim (same ops/inputs/
inner/ABBA) on the current tree; copied from proof_wave35_speed_ops.py
with only wave labels/output names changed vs Ashen main (git HEAD 5a0eb6f), same conditions.

Identical ops, inner counts, ABBA rounds and paired-median headline
as proof_wave34_speed.py --main (wave34: 46/46 >1x, slowest
Camera.look_at 1.147x paired). Tree changed since, so that claim
expired; this re-runs it. --ram/--render legs are inherited but
NOT part of wave38 ops (render in proof_wave38_speed.py).

Usage:
  TMPDIR=contrib/ashen_easy/.wave35-tmp OMP_NUM_THREADS=1 \
    python3 contrib/ashen_easy/proof_wave38_speed_ops.py --main
Writes proof/wave38_speed_ops.json. Exit 1 if any comparable op
paired median < 1x.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proof_wave25_speed_main as base  # noqa: E402

upstream, fork = base.upstream, base.fork
fg, ug = base.fg, base.ug
from ashen_upstream import scene as us, renderer as ur, output as uo  # noqa: E402
from ashen_core import scene as fs, renderer as fr, output as fo  # noqa: E402


def abba(fn_up, fn_fork, inner, rounds=5):
    fn_up(); fn_fork()
    samples = {"upstream": [], "fork": []}
    paired = []
    for _ in range(rounds):
        round_samples = {"upstream": [], "fork": []}
        for name, fn in (("upstream", fn_up), ("fork", fn_fork),
                         ("fork", fn_fork), ("upstream", fn_up)):
            usec, _ = base._block(fn, inner)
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
    out["inner_per_block"] = inner
    out["rounds"] = rounds
    return out


def grid(n):
    verts = np.array([(i, j, 0.1 * ((i * j) % 5))
                      for j in range(n) for i in range(n)], dtype='f4')
    faces = np.array(
        [(j * n + i, j * n + i + 1, (j + 1) * n + i)
         for j in range(n - 1) for i in range(n - 1)]
        + [(j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
           for j in range(n - 1) for i in range(n - 1)])
    return verts, faces


def run_main():
    ops = {}
    profile = [(1, 0), (2, 0), (2.5, 1), (1.5, 2), (0.5, 2), (0, 1)]
    lathe_profile = [(0.2, 0), (0.5, 0.3), (0.4, 0.8), (0.25, 1.2)]
    verts24, faces24 = grid(24)
    verts64, faces64 = grid(64)
    quad_verts = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                          dtype='f4')
    quad_faces = np.array([(0, 1, 2), (0, 2, 3)])
    geometry_ops = [
        ("triangles grid 1058tri", 200,
         lambda: ug.triangles(verts24, faces24),
         lambda: fg.triangles(verts24, faces24)),
        ("triangles grid 7938tri (Rust expand)", 30,
         lambda: ug.triangles(verts64, faces64),
         lambda: fg.triangles(verts64, faces64)),
        ("triangles 2tri", 2000,
         lambda: ug.triangles(quad_verts, quad_faces),
         lambda: fg.triangles(quad_verts, quad_faces)),
        ("box default", 600, lambda: ug.box(), lambda: fg.box()),
        ("box 1x2x3", 600, lambda: ug.box(1, 2, 3), lambda: fg.box(1, 2, 3)),
        ("prism triangle", 600,
         lambda: ug.prism([(0, 0), (1, 0), (0, 1)], 1),
         lambda: fg.prism([(0, 0), (1, 0), (0, 1)], 1)),
        ("prism hexagon", 600,
         lambda: ug.prism(profile, 1.5), lambda: fg.prism(profile, 1.5)),
        ("cylinder default", 200, lambda: ug.cylinder(), lambda: fg.cylinder()),
        ("cylinder sides8", 600,
         lambda: ug.cylinder(0.5, 1, 8), lambda: fg.cylinder(0.5, 1, 8)),
        ("cylinder sides48", 200,
         lambda: ug.cylinder(0.5, 1, 48), lambda: fg.cylinder(0.5, 1, 48)),
        ("cylinder sides256", 30,
         lambda: ug.cylinder(0.5, 1, 256), lambda: fg.cylinder(0.5, 1, 256)),
        ("lathe 4row sides48", 150,
         lambda: ug.lathe(lathe_profile, 48),
         lambda: fg.lathe(lathe_profile, 48)),
        ("ring default 96x10", 20, lambda: ug.ring(1, 0.3), lambda: fg.ring(1, 0.3)),
        ("ring small 24x6", 100,
         lambda: ug.ring(1, 0.3, 24, 6), lambda: fg.ring(1, 0.3, 24, 6)),
        ("ring large 256x16", 5,
         lambda: ug.ring(1, 0.3, 256, 16), lambda: fg.ring(1, 0.3, 256, 16)),
    ]
    for name, inner, fn_up, fn_fork in geometry_ops:
        ops[name] = {**abba(fn_up, fn_fork, inner),
                     "checksum": base.mesh_checksum(fn_up(), fn_fork()),
                     "note": "fork also builds corner UVs; upstream none"}

    rng = np.random.default_rng(1)
    pos = rng.random((3000, 3), dtype=np.float32)
    nrm = np.tile([0, 0, 1], (3000, 1)).astype('f4')
    scene_ops = [
        ("Mesh construct 36verts", 2000,
         lambda: upstream.Mesh(pos[:36], nrm[:36]),
         lambda: fork.Mesh(pos[:36], nrm[:36])),
        ("Mesh construct 3000verts", 400,
         lambda: upstream.Mesh(pos, nrm), lambda: fork.Mesh(pos, nrm)),
        ("vector tuple", 5000,
         lambda: us.vector((1, 2, 3), "x"), lambda: fs.vector((1, 2, 3), "x")),
        ("unit tuple", 5000,
         lambda: us.unit((1, 2, 3), "x"), lambda: fs.unit((1, 2, 3), "x")),
        ("Camera direct construct", 10000,
         lambda: upstream.Camera((0, 0, 5), (0, 0, 0)),
         lambda: fork.Camera((0, 0, 5), (0, 0, 0))),
        ("Camera.look_at", 10000,
         lambda: upstream.Camera.look_at((0, 0, 5), (0, 0, 0)),
         lambda: fork.Camera.look_at((0, 0, 5), (0, 0, 0))),
        ("Camera.orbit", 2000,
         lambda: upstream.Camera.orbit((0, 0, 0), 10, 30, 20),
         lambda: fork.Camera.orbit((0, 0, 0), 10, 30, 20)),
        ("Sun default", 5000, lambda: upstream.Sun(), lambda: fork.Sun()),
        ("Sun custom", 5000,
         lambda: upstream.Sun((-1, -1, 2), 3, (1, 0.9, 0.8)),
         lambda: fork.Sun((-1, -1, 2), 3, (1, 0.9, 0.8))),
        ("Scene construct", 2000, lambda: upstream.Scene(), lambda: fork.Scene()),
    ]
    arr = np.array([1.0, 2, 3])
    scene_ops.append(("vector array", 5000,
                      lambda: us.vector(arr, "x"), lambda: fs.vector(arr, "x")))
    cam_up = upstream.Camera((0, -10, 5), (0, 0, 1))
    cam_fork = fork.Camera((0, -10, 5), (0, 0, 1))
    scene_ops += [
        ("Camera.matrix", 2000,
         lambda: cam_up.matrix(16 / 9), lambda: cam_fork.matrix(16 / 9)),
        ("view_matrix", 2000,
         lambda: us.view_matrix((0, -10, 5), (0, 0, 1)),
         lambda: fs.view_matrix((0, -10, 5), (0, 0, 1))),
    ]
    for name, inner, fn_up, fn_fork in scene_ops:
        # Sub-microsecond identical-dataclass constructs need many
        # rounds: CPU-steal bursts otherwise dominate a 5-round median.
        rounds = 15 if name in ("Camera direct construct",
                                "Camera.look_at") else \
            9 if name == "Mesh construct 36verts" else 5
        ops[name] = abba(fn_up, fn_fork, inner, rounds=rounds)
    ops["Camera.matrix"]["checksum"] = {
        "max_abs_diff": float(np.abs(cam_up.matrix(16 / 9)
                                     - cam_fork.matrix(16 / 9)).max())}

    def build_scene(mod, geom, count=40, scale=(1, 1, 2), shadow=True):
        scene = mod.Scene()
        mat = mod.Material("#cb7545", roughness=0.6)
        mesh = geom.cylinder(0.5, 1, 48)
        for i in range(count):
            scene.add(mesh, mat, position=(i * 0.1, 0, 0),
                      rotation=(0, 0, i * 3), scale=scale,
                      casts_shadow=shadow)
        return scene

    ops["Scene build 40 adds"] = abba(
        lambda: build_scene(upstream, ug), lambda: build_scene(fork, fg), 30)
    ops["Scene build 1 add"] = abba(
        lambda: build_scene(upstream, ug, 1), lambda: build_scene(fork, fg, 1),
        1000)
    ops["Scene build 40 adds scalar scale"] = abba(
        lambda: build_scene(upstream, ug, 40, scale=2),
        lambda: build_scene(fork, fg, 40, scale=2), 30)

    scene_up, scene_fork = build_scene(upstream, ug), build_scene(fork, fg)
    scene1_up = build_scene(upstream, ug, 1)
    scene1_fork = build_scene(fork, fg, 1)
    ops["packing _geometry 40obj"] = {
        **abba(lambda: ur._geometry(scene_up), lambda: fr._geometry(scene_fork), 15),
        "note": "fork packs 30 floats/vert vs upstream 13"}
    ops["packing _geometry 1obj"] = {
        **abba(lambda: ur._geometry(scene1_up), lambda: fr._geometry(scene1_fork),
               200),
        "note": "fork packs 30 floats/vert vs upstream 13"}

    sun_pos = rng.random((100000, 3)).astype('f4') * 20
    direction = np.array([-0.55, -0.55, 0.8])
    direction = direction / np.linalg.norm(direction)
    ops["_sun_matrix 100k positions"] = abba(
        lambda: ur._sun_matrix(sun_pos, direction),
        lambda: fr._sun_matrix(sun_pos, direction), 50)
    ops["_sun_matrix 36 positions"] = abba(
        lambda: ur._sun_matrix(sun_pos[:36], direction),
        lambda: fr._sun_matrix(sun_pos[:36], direction), 1000)

    # Scene load: genuine upstream classes (wave26 loader).
    import proof_wave26_speed as w26
    scenes_up, meridian_up = w26._upstream_scenes()
    from ashen_core.examples import SCENES as scenes_fork
    import importlib
    meridian_fork = importlib.import_module("ashen_core.examples.meridian")
    for name, inner in (("colonnade", 8), ("courtyard", 8), ("mobile", 3)):
        ops[f"scene load {name}"] = {
            **abba(lambda name=name: scenes_up[name](2.5),
                   lambda name=name: scenes_fork[name](2.5), inner, rounds=8),
            "checksum": base.scene_checksum(*scenes_up[name](2.5),
                                            *scenes_fork[name](2.5))}

    def cold(scenes, meridian):
        meridian._structure.cache_clear()
        return scenes["meridian"](2.5)
    ops["scene load meridian (cold, cache cleared)"] = {
        **abba(lambda: cold(scenes_up, meridian_up),
               lambda: cold(scenes_fork, meridian_fork), 1, rounds=6),
        "checksum": base.scene_checksum(*cold(scenes_up, meridian_up),
                                        *cold(scenes_fork, meridian_fork))}

    for name, kwargs in (
            ("Material construct", {"roughness": 0.6}),
            ("Material construct default", {}),
            ("Material construct core fields",
             {"roughness": 0.6, "metallic": 0.8, "grain": 0.4,
              "reflection": 0.2})):
        ops[name] = abba(lambda kw=kwargs: upstream.Material("#cb7545", **kw),
                         lambda kw=kwargs: fork.Material("#cb7545", **kw), 3000)
    mat_up = upstream.Material("#cb7545", roughness=0.6)
    mat_fork = fork.Material("#cb7545", roughness=0.6)
    ops["Material.linear_rgb (prebuilt)"] = {
        **abba(mat_up.linear_rgb, mat_fork.linear_rgb, 5000),
        "checksum": {"max_abs_diff": float(np.abs(
            mat_up.linear_rgb() - mat_fork.linear_rgb()).max())}}
    colors = [f"#{i:06x}" for i in range(0, 900000, 11)]
    state = {"u": 0, "f": 40000}

    def cold_up():
        state["u"] += 1
        return upstream.Material(colors[state["u"]]).linear_rgb()

    def cold_fork():
        state["f"] += 1
        return fork.Material(colors[state["f"]]).linear_rgb()
    ops["Material+linear_rgb cold colour"] = {
        **abba(cold_up, cold_fork, 1000, rounds=7),
        "note": "every call a new hex colour (fork cache miss each time)"}

    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="wave38-png-"))
    noise = (np.random.default_rng(2).random((360, 640, 3)) * 255).astype('u1')
    y, x = np.mgrid[0:720, 0:1280]
    smooth = np.stack([(x / 5 + y / 9) % 256, (x / 7) % 256,
                       (y / 3) % 256], axis=2).astype('u1')
    for name, img, inner in (("save_png 640x360 noise", noise, 3),
                             ("save_png 1280x720 smooth", smooth, 10)):
        up_path, fork_path = tmp / "w34_up.png", tmp / "w34_fork.png"
        ops[name] = abba(lambda: uo.save_png(up_path, img),
                         lambda: fo.save_png(fork_path, img), inner)
        from PIL import Image
        ops[name]["checksum"] = {
            "pixels_identical": bool(np.array_equal(
                np.asarray(Image.open(up_path)),
                np.asarray(Image.open(fork_path)))),
            "upstream_bytes": up_path.stat().st_size,
            "fork_bytes": fork_path.stat().st_size}

    # Fork-only: no upstream equivalent, budget timings, never ratios.
    from ashen_core.scene import Texture
    tex = Texture(64, 64, bytes(64 * 64 * 3), uv_scale=(2, 3),
                  uv_offset=(0.1, -0.2), uv_rotation=30)
    uvs10k = np.random.default_rng(2).random((10000, 2), dtype=np.float32)
    uv_grid = np.random.default_rng(3).random((len(verts24), 2), dtype=np.float32)
    uv64 = np.random.default_rng(3).random((len(verts64), 2), dtype=np.float32)
    textured_scene = fork.Scene()
    textured_scene.add(fg.box(1, 1, 1), fork.Material("#ffffff", texture=tex))
    fork_only = {}
    for name, fn, inner, budget in (
            ("Texture construct 64x64",
             lambda: Texture(64, 64, bytes(64 * 64 * 3)), 2000, 50),
            ("Texture.transform_uvs 10k (Rust)",
             lambda: tex.transform_uvs(uvs10k), 100, 1000),
            ("triangles with uvs grid 1058tri",
             lambda: fg.triangles(verts24, faces24, uv_grid), 200, 400),
            ("triangles with uvs grid 7938tri (Rust)",
             lambda: fg.triangles(verts64, faces64, uv64), 30, 1000),
            ("packing textured 1 box",
             lambda: fr._geometry(textured_scene), 200, 200),
            ("Material construct full PBR validation",
             lambda: fork.Material("#cb7545", roughness=0.6, alpha=0.9,
                                   emissive="#221100", ior=1.4,
                                   double_sided=True), 3000, 10)):
        fn()
        blocks = [base._block(fn, inner)[0] for _ in range(6)]
        median = round(statistics.median(blocks), 2)
        fork_only[name] = {"median_us": median,
                           "min_us": round(min(blocks), 2),
                           "budget_us": budget,
                           "within_budget": median <= budget,
                           "blocks_us": [round(b, 2) for b in blocks]}
    # transform_uvs identity vs the NumPy formula
    xy = (uvs10k.astype(float) - tex.uv_center) * tex.uv_scale
    r = np.radians(tex.uv_rotation)
    xy = xy @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
    ref = (xy + tex.uv_center + tex.uv_offset).astype('f4')
    fork_only["Texture.transform_uvs 10k (Rust)"]["identical_to_numpy"] = \
        bool(np.array_equal(tex.transform_uvs(uvs10k), ref))

    below = [name for name, op in ops.items()
             if op["ratio_paired_median"] < 1.0]
    report = {
        "wave": "wave38 SPEED ops vs-main operation matrix (wave35/34 matrix, same conditions)",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "method": "ABBA blocks x5 rounds (scene load x8, meridian/cold "
                  "colour x6-7), warmup, gc off in blocks; headline "
                  "ratio_paired_median = median per-round mean ratio; "
                  "ratio_median/ratio_min from block medians/mins",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "load_average_at_start": os.getloadavg(),
        "ops_count": len(ops),
        "ops": ops,
        "fork_only_no_upstream_equivalent": fork_only,
        "ops_below_1x_paired_median": below,
    }
    out_path = HERE / "proof" / "wave38_speed_ops.json"
    out_path.write_text(json.dumps(report, indent=2))
    for name, op in sorted(ops.items(),
                           key=lambda kv: kv[1]["ratio_paired_median"]):
        print(f"{name:44s} up {op['upstream']['median_us']:10.1f}us "
              f"fork {op['fork']['median_us']:10.1f}us "
              f"paired {op['ratio_paired_median']:.3f}x "
              f"median {op['ratio_median']:.3f}x min {op['ratio_min']:.3f}x")
    for name, item in fork_only.items():
        print(f"{name:44s} fork-only median {item['median_us']:10.1f}us "
              f"min {item['min_us']:.1f}us budget {item['budget_us']}us "
              f"ok={item['within_budget']}")
    print(f"{len(ops)} comparable ops; below 1x paired median:",
          below or "none")
    print("JSON:", out_path)
    return 1 if below else 0


def run_ram():
    """Fresh-process import time + VmHWM, fork vs upstream."""
    fork_src = str(HERE.parents[1] / "Ashen Core" / "src")
    upstream_pkg = str(Path(upstream.__file__).resolve().parents[1])
    child = (
        "import sys, types, time\n"
        "sys.modules.setdefault('moderngl', types.ModuleType('moderngl'))\n"
        "t0 = time.perf_counter()\n"
        "import PKG as m\n"
        "t1 = time.perf_counter()\n"
        "scene = m.Scene(); scene.add(m.box(1, 2, 3), m.Material('#cb7545'))\n"
        "t2 = time.perf_counter()\n"
        "hwm = [l for l in open('/proc/self/status')\n"
        "       if l.startswith('VmHWM')][0].split()[1]\n"
        "print(f'{(t1-t0)*1000:.2f} {(t2-t0)*1000:.2f} {hwm}')\n")
    legs = {}
    for leg, pkg, path in (("fork", "ashen_core", fork_src),
                           ("upstream", "ashen_upstream", upstream_pkg)):
        legs[leg] = {"import_ms": [], "import_scene_box_ms": [],
                     "vmhwm_kib": []}
    for _ in range(8):
        for leg, pkg, path in (("upstream", "ashen_upstream", upstream_pkg),
                               ("fork", "ashen_core", fork_src),
                               ("fork", "ashen_core", fork_src),
                               ("upstream", "ashen_upstream", upstream_pkg)):
            env = {**os.environ, "PYTHONPATH": path,
                   "OMP_NUM_THREADS": "1"}
            out = subprocess.run(
                [sys.executable, "-c", child.replace("PKG", pkg)],
                capture_output=True, text=True, env=env, check=True).stdout
            import_ms, total_ms, hwm = out.split()
            legs[leg]["import_ms"].append(float(import_ms))
            legs[leg]["import_scene_box_ms"].append(float(total_ms))
            legs[leg]["vmhwm_kib"].append(int(hwm))
    report = {"wave": "wave34 import/RAM leg (fresh subprocess ABBA x8)",
              "note": "moderngl stubbed both sides (upstream imports it "
                      "eagerly; fork loads renderer lazily); VmHWM after "
                      "import + Scene + box + Material",
              "legs": {}}
    for leg, values in legs.items():
        report["legs"][leg] = {
            key: {"median": round(statistics.median(v), 2),
                  "min": min(v), "samples": v}
            for key, v in values.items()}
    for key in ("import_ms", "import_scene_box_ms", "vmhwm_kib"):
        report[f"{key}_ratio_upstream_over_fork"] = round(
            report["legs"]["upstream"][key]["median"]
            / report["legs"]["fork"][key]["median"], 3)
    report["vmhwm_ratio_fork_over_upstream"] = round(
        report["legs"]["fork"]["vmhwm_kib"]["median"]
        / report["legs"]["upstream"]["vmhwm_kib"]["median"], 4)
    out_path = HERE / "proof" / "wave34_ram_import.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("JSON:", out_path)
    return 0


def run_render():
    os.environ["ASHEN_FRAME_CACHE"] = "0"
    if os.environ.get("ASHEN_GL_BACKEND") == "egl":
        # /tmp full breaks Xvfb's X11 socket on this VM; EGL llvmpipe
        # is the same software rasteriser. Both renderers share the
        # moderngl module object, so one patch covers both.
        import moderngl
        original = moderngl.create_standalone_context
        moderngl.create_standalone_context = (
            lambda **kw: original(backend="egl", **kw))
    import benchmark_abba
    from ashen_core.examples import SCENES
    width, height, frames, rounds = 1280, 720, 5, 3
    report = {
        "wave": "wave34 main render ABBA, current tree, all scenes",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "width": width, "height": height, "frames_per_block": frames,
        "rounds": rounds,
        "method": "ABBA blocks x3 rounds, 1 warmup frame per block, "
                  "median/min ms; identical fork-built Scene/Camera "
                  "objects fed to both renderers; software GL "
                  "llvmpipe; geometry/GPU/shadow caches at shipped "
                  "defaults, frame cache OFF (no trivial frame hits)",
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
            print(f"{name} {label} {width}x{height}: upstream med "
                  f"{result['upstream']['median_ms']:.1f} min "
                  f"{result['upstream']['min_ms']:.1f} ms | fork med "
                  f"{result['fork']['median_ms']:.1f} min "
                  f"{result['fork']['min_ms']:.1f} ms | "
                  f"{result['speedup_median']:.2f}x median "
                  f"{result['speedup_min']:.2f}x min", flush=True)
    report["scenes_below_3x_median"] = below
    out = HERE / "proof" / "wave34_speed_render.json"
    out.write_text(json.dumps(report, indent=2))
    print("below 3x median:", below or "none")
    print("JSON:", out)
    return 1 if below else 0



def run_confirm():
    """Wave35 focused confirm: slowest ops + run1's two <=1x paired
    ops, same inputs/inner as the matrix, many more ABBA rounds.
    Writes proof/wave35_speed_ops_confirm.json."""
    rng = np.random.default_rng(1)
    pos = rng.random((3000, 3), dtype=np.float32)
    nrm = np.tile([0, 0, 1], (3000, 1)).astype('f4')

    def build_scene(mod, geom, count=1):
        scene = mod.Scene()
        mat = mod.Material("#cb7545", roughness=0.6)
        mesh = geom.cylinder(0.5, 1, 48)
        for i in range(count):
            scene.add(mesh, mat, position=(i * 0.1, 0, 0),
                      rotation=(0, 0, i * 3), scale=(1, 1, 2),
                      casts_shadow=True)
        return scene
    scene1_up = build_scene(upstream, ug)
    scene1_fork = build_scene(fork, fg)
    scene40_fork = build_scene(fork, fg, 40)
    arr = np.array([1.0, 2, 3])
    ops = {}
    # Packing first, before anything loads the Rust pack library:
    # renderer gates Rust loading at >=4096 verts (RAM leg), so a
    # cold 1-object pack takes the NumPy path. The matrix packs
    # 40 objects first, which loads Rust, so its 1obj op is warm.
    # Both states are measured and labelled; neither is hidden.
    ops["packing _geometry 1obj (cold, Rust not loaded)"] = abba(
        lambda: ur._geometry(scene1_up),
        lambda: fr._geometry(scene1_fork), 200, rounds=21)
    fr._geometry(scene40_fork)  # matrix order: loads Rust pack lib
    ops["packing _geometry 1obj (Rust loaded, matrix order)"] = abba(
        lambda: ur._geometry(scene1_up),
        lambda: fr._geometry(scene1_fork), 200, rounds=21)
    ops.update({
        "Camera.look_at": abba(
            lambda: upstream.Camera.look_at((0, 0, 5), (0, 0, 0)),
            lambda: fork.Camera.look_at((0, 0, 5), (0, 0, 0)),
            10000, rounds=31),
        "Camera direct construct": abba(
            lambda: upstream.Camera((0, 0, 5), (0, 0, 0)),
            lambda: fork.Camera((0, 0, 5), (0, 0, 0)),
            10000, rounds=31),
        "Mesh construct 36verts": abba(
            lambda: upstream.Mesh(pos[:36], nrm[:36]),
            lambda: fork.Mesh(pos[:36], nrm[:36]), 2000, rounds=21),
        "vector array": abba(
            lambda: us.vector(arr, "x"), lambda: fs.vector(arr, "x"),
            5000, rounds=21),
    })
    below = [n for n, o in ops.items() if o["ratio_paired_median"] < 1.0]
    report = {"wave": "wave35 SPEED ops focused confirm (slowest + "
                      "run1 <=1x ops, same inputs/inner, more rounds)",
              "load_average_at_start": os.getloadavg(),
              "ops": ops, "ops_below_1x_paired_median": below}
    out_path = HERE / "proof" / "wave35_speed_ops_confirm.json"
    out_path.write_text(json.dumps(report, indent=2))
    for name, op in sorted(ops.items(),
                           key=lambda kv: kv[1]["ratio_paired_median"]):
        print(f"{name:44s} up {op['upstream']['median_us']:10.1f}us "
              f"fork {op['fork']['median_us']:10.1f}us "
              f"paired {op['ratio_paired_median']:.3f}x "
              f"median {op['ratio_median']:.3f}x min {op['ratio_min']:.3f}x")
    print("below 1x paired median:", below or "none")
    print("JSON:", out_path)
    return 1 if below else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", action="store_true")
    parser.add_argument("--ram", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    if not (args.main or args.ram or args.render or args.confirm):
        args.main = args.ram = True
    rc = 0
    if args.main:
        rc |= run_main()
    if args.ram:
        rc |= run_ram()
    if args.render:
        rc |= run_render()
    if args.confirm:
        rc |= run_confirm()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
