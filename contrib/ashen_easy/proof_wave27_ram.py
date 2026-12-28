"""Wave27 RAM-last proof: fork RAM below Ashen main (5a0eb6f), speed
>= main, N3060-class budget under a declared CPU/RAM constraint.

What changed (no feature removed):
* ``ashen_easy/__init__`` and fork ``ashen_core/__init__`` are fully
  lazy (PEP 562): importing either package loads no submodule --
  no numpy/moderngl/Pillow -- until a name is first accessed.
* ``scene_easy`` defers loading the core scene/geometry stack until
  first real use, so COLORS/presets/golden.check stay light.
* ``api_stability.snapshot()`` force-resolves the lazy surface so
  fingerprints are unchanged; ``list_api`` stays light.
* Renderer: plain-mirror/minpass/depth-prepass programs compile
  lazily on first need; caster depth reads the shadow depth
  texture (no duplicate R32F target, hero pixel hash unchanged);
  frame memo is a weakref+hash (no stored frame copy); Rust pack
  library loads only for scenes >=4096 vertices; GPU geometry
  cache bounded to 2 entries/128MiB; golden/cli/scene_easy defer
  subprocess/shutil/tempfile/argparse/difflib to their only users.

Method: every leg is a fresh subprocess reporting its own peak RSS
(ru_maxrss) and wall/frame times; parent alternates ABBA blocks
(upstream, fork, fork, upstream) and reports medians/mins.  Upstream
is ``git archive HEAD`` extracted verbatim as ``ashen_upstream``
(only the importlib.resources package name patched, as in
benchmark_abba.py).  Hero = the A20 budget scene (golden spec for the
fork; the same four objects + ground + sunset sun built with the
upstream API for main), 1280x720, shadow 1024, samples=2, 1 warmup +
3 timed frames with the sphere shifted per frame (no frame-cache
hit; shipped cache defaults on both sides -- upstream has none).
Fork hero imports ``make_scene`` + ``Renderer`` only: no Pillow, no
output module.  Upstream's eager ``__init__`` pulls renderer+output
+Pillow+geometry for any import -- that is main's real shipped cost.

N3060-class leg: NOT real N3060 hardware (none available).  Declared
equivalent constraint: taskset to 2 CPUs, LP_NUM_THREADS=2/
OMP_NUM_THREADS=2, RLIMIT_AS=4GiB address-space cap (the N3060's
total RAM) set in-child, peak RSS measured against the 1536MiB
budget.  A cgroup v2 memory.max cap was attempted first and is
unavailable in this VM (cgroup.controllers is empty/read-only);
that failure is recorded in the JSON, not papered over.
Per-core speed here (EPYC) is far above an N3060, so times do not
transfer; the leg proves the memory budget + 2-CPU completion only.
Do not flip A20-4 on this alone if the adjudicator requires real
hardware.

Run (quiet box):
  PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:Ashen Core/src" \
    python3 contrib/ashen_easy/proof_wave27_ram.py
Writes proof/wave27_ram.json + proof/wave27_ram_hero_720p.png.
Exit 1 if fork hero median RSS >= upstream or hero speed < main.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROOF = HERE / "proof"
SPEC = {"lighting": "sunset", "camera": "hero", "items": [
    {"shape": "box", "size": [3, 3, 0.4], "at": [0, 0, 0],
     "color": "terracotta"},
    {"shape": "sphere", "radius": 0.8, "at": [-1.2, 0, 0.4],
     "material": "gold"},
    {"shape": "cylinder", "radius": 0.45, "height": 1.8,
     "at": [1.3, 0.4, 0.4], "color": "teal"},
    {"shape": "box", "size": [0.7, 0.7, 2.4], "at": [0.2, 1.4, 0.4],
     "color": "sand"}]}


# ---------------------------------------------------------------- child
def _rss_mib():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _upstream_scene(shift):
    import math
    from ashen_upstream import (Camera, Material, Scene, Sun, box,
                                cylinder, lathe)
    scene = Scene(sun=Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)),
                  ambient=0.3, fog=0.012, horizon=(0.95, 0.62, 0.42),
                  zenith=(0.18, 0.22, 0.42))
    scene.add(box(24, 24, 0.2), Material("#8a9a8b", roughness=0.9),
              (0, 0, -0.2), casts_shadow=False)
    scene.add(box(3, 3, 0.4), Material("#bc552c", roughness=0.9), (0, 0, 0.2))
    profile = [(max(0.8 * math.sin(a), 0.02), 0.8 - 0.8 * math.cos(a))
               for a in [i * math.pi / 24 for i in range(25)]]
    scene.add(lathe(profile, 48),
              Material("#efb049", roughness=0.25, metallic=1.0),
              (-1.2 + shift, 0, 0.4))
    scene.add(cylinder(0.45, 1.8, 48), Material("#448380", roughness=0.9),
              (1.3, 0.4, 0.4))
    scene.add(box(0.7, 0.7, 2.4), Material("#d9c29a", roughness=0.9),
              (0.2, 1.4, 1.6))
    return scene, Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40)


def _fork_scene(shift):
    import copy
    from ashen_easy import make_scene
    spec = copy.deepcopy(SPEC)
    spec["items"][1]["at"][0] += shift
    return make_scene(spec)


def child(mode):
    cgroup = os.environ.get("WAVE27_CGROUP")
    if cgroup:  # self-move into the constrained cgroup before any work
        Path(cgroup, "cgroup.procs").write_text(str(os.getpid()))
    rlimit_as = os.environ.get("WAVE27_RLIMIT_AS_BYTES")
    if rlimit_as:
        import resource
        cap = int(rlimit_as)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    t0 = time.perf_counter()
    out = {"mode": mode}
    if mode == "import_fork_easy":
        import ashen_easy  # noqa: F401
    elif mode == "import_fork_core":
        import ashen_core  # noqa: F401
    elif mode == "import_upstream":
        import ashen_upstream  # noqa: F401
    elif mode == "check_fork":
        from ashen_easy import check
        out["ok"] = check(SPEC)["ok"]
    elif mode == "scenebuild_fork":
        scene, _cam = _fork_scene(0.0)
        out["objects"] = len(scene.objects)
    elif mode == "scenebuild_upstream":
        scene, _cam = _upstream_scene(0.0)
        out["objects"] = len(scene.objects)
    elif mode in ("hero_fork", "hero_upstream"):
        if mode == "hero_fork":
            from ashen_core import Renderer
            build = _fork_scene
        else:
            from ashen_upstream import Renderer
            build = _upstream_scene
        renderer = Renderer(1280, 720, 1024, samples=2)
        image = renderer.render(*build(0.0))  # warmup, untimed
        frames = []
        for i in range(3):
            scene, cam = build(0.1 * (i + 1))
            start = time.perf_counter()
            image = renderer.render(scene, cam)
            frames.append((time.perf_counter() - start) * 1000.0)
        renderer.close()
        import hashlib
        out["frame_ms"] = [round(f, 2) for f in frames]
        out["shape"] = list(image.shape)
        out["mean_rgb"] = [round(float(v), 2)
                           for v in image.reshape(-1, 3).mean(axis=0)]
        out["sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
        raw = os.environ.get("WAVE27_RAW")
        if raw:
            Path(raw).write_bytes(image.tobytes())
    else:
        raise SystemExit(f"unknown mode {mode}")
    out["wall_s"] = round(time.perf_counter() - t0, 4)
    out["peak_rss_mib"] = round(_rss_mib(), 2)
    out["modules"] = len(sys.modules)
    print("WAVE27_CHILD " + json.dumps(out))
    return 0


# ---------------------------------------------------------------- parent
def extract_upstream():
    import subprocess
    import tarfile
    import tempfile
    from io import BytesIO
    tmp = Path(tempfile.mkdtemp(prefix="wave27-upstream-"))
    archive = subprocess.run(
        ["git", "archive", "HEAD", "Ashen Core/src/ashen_core"],
        cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=BytesIO(archive)) as tar:
        tar.extractall(tmp)
    pkg_root = tmp / "pkg"
    pkg_root.mkdir()
    (tmp / "Ashen Core/src/ashen_core").rename(pkg_root / "ashen_upstream")
    renderer = pkg_root / "ashen_upstream/renderer.py"
    renderer.write_text(renderer.read_text().replace(
        'files("ashen_core")', 'files("ashen_upstream")'))
    return pkg_root


def run_child(mode, upstream_pkg, hero=False, constrained=False, raw=None):
    import subprocess
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        str(Path.home() / ".local/lib/python3.12/site-packages"),
        str(ROOT / "contrib"), str(ROOT / "Ashen Core/src"),
        str(upstream_pkg)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LP_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    if raw:
        env["WAVE27_RAW"] = str(raw)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", mode]
    cgroup = None
    if constrained:
        env["WAVE27_RLIMIT_AS_BYTES"] = str(4 * 1024 ** 3)
        try:
            cgroup = Path(f"/sys/fs/cgroup/wave27-{mode}-{os.getpid()}")
            cgroup.mkdir(exist_ok=True)
            (cgroup / "memory.max").write_text(str(1536 * 1024 * 1024))
            (cgroup / "cpu.max").write_text("200000 100000")  # 2 CPUs
            env["WAVE27_CGROUP"] = str(cgroup)
        except OSError as exc:  # controllers not delegated in this VM
            cgroup = None
            run_child.cgroup_error = f"{type(exc).__name__}: {exc}"
        cmd = ["taskset", "-c", "0,1"] + cmd
    if hero:
        cmd = ["xvfb-run", "-a"] + cmd
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=600)
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("WAVE27_CHILD "):
            result = json.loads(line[len("WAVE27_CHILD "):])
    if proc.returncode != 0 or result is None:
        raise RuntimeError(f"{mode} failed rc={proc.returncode}\n"
                           f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    if cgroup is not None:
        result["cgroup_memory_peak_mib"] = round(
            int((cgroup / "memory.peak").read_text()) / 1048576, 2)
        result["cgroup_memory_events"] = dict(
            line.split() for line in
            (cgroup / "memory.events").read_text().splitlines())
        try:
            cgroup.rmdir()
        except OSError:
            pass
    return result


def abba(fork_mode, upstream_mode, upstream_pkg, rounds, hero=False):
    import statistics
    runs = {"fork": [], "upstream": []}
    for _ in range(rounds):
        for side, mode in (("upstream", upstream_mode), ("fork", fork_mode),
                           ("fork", fork_mode), ("upstream", upstream_mode)):
            runs[side].append(run_child(mode, upstream_pkg, hero=hero))
    summary = {}
    for side, rows in runs.items():
        rss = [r["peak_rss_mib"] for r in rows]
        entry = {"runs": rows, "peak_rss_mib_median":
                 round(statistics.median(rss), 2),
                 "peak_rss_mib_min": min(rss),
                 "wall_s_median": round(statistics.median(
                     [r["wall_s"] for r in rows]), 4)}
        if hero:
            frames = [f for r in rows for f in r["frame_ms"]]
            entry["frame_ms_median"] = round(statistics.median(frames), 2)
            entry["frame_ms_min"] = min(frames)
        summary[side] = entry
    summary["rss_ratio_fork_over_upstream"] = round(
        summary["fork"]["peak_rss_mib_median"] /
        summary["upstream"]["peak_rss_mib_median"], 4)
    if hero:
        summary["speedup_median"] = round(
            summary["upstream"]["frame_ms_median"] /
            summary["fork"]["frame_ms_median"], 3)
    return summary


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    upstream_pkg = extract_upstream()
    load = [round(v, 2) for v in os.getloadavg()]
    report = {
        "wave": 27, "leg": "RAM last (A20-2 speed>=main RAM<main; "
                           "A20-4 N3060-class budget, constrained equiv)",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "method": "fresh subprocess per run, ABBA blocks, peak RSS "
                  "ru_maxrss, LP_NUM_THREADS=2, shipped cache defaults",
        "load_average_at_start": load,
        "python": sys.version.split()[0],
    }
    print("import ABBA (fork ashen_easy vs upstream ashen_core)...")
    report["import_package"] = abba("import_fork_easy", "import_upstream",
                                    upstream_pkg, rounds=3)
    report["import_core"] = abba("import_fork_core", "import_upstream",
                                 upstream_pkg, rounds=3)
    report["check_fork"] = [run_child("check_fork", upstream_pkg)
                            for _ in range(3)]
    print("scene-build ABBA...")
    report["scene_build"] = abba("scenebuild_fork", "scenebuild_upstream",
                                 upstream_pkg, rounds=3)
    print("hero ABBA 1280x720 (warmup + 3 timed frames per run)...")
    report["hero"] = abba("hero_fork", "hero_upstream", upstream_pkg,
                          rounds=4, hero=True)
    import tempfile
    raw = Path(tempfile.mktemp(suffix=".raw"))
    print("N3060-class constrained leg (taskset 2CPU + RLIMIT_AS 4GiB)...")
    constrained = {"fork": [], "upstream": []}
    for side, mode in (("fork", "hero_fork"), ("upstream", "hero_upstream"),
                       ("fork", "hero_fork")):
        constrained[side].append(run_child(
            mode, upstream_pkg, hero=True, constrained=True,
            raw=raw if side == "fork" else None))
    budget = {"rss_mib_max": 1536, "hero_frame_s_max": 30,
              "target": "Celeron N3060/4GB class: fits 4GB with OS headroom"}
    fork_runs = constrained["fork"]
    checks = {
        "fork_rss_within_budget": all(
            r["peak_rss_mib"] <= budget["rss_mib_max"] for r in fork_runs),
        "fork_cgroup_peak_within_budget": all(
            r.get("cgroup_memory_peak_mib", 0) <= budget["rss_mib_max"]
            for r in fork_runs),
        "fork_no_oom": all(
            r.get("cgroup_memory_events", {}).get("oom", "0") == "0"
            and r.get("cgroup_memory_events", {}).get("oom_kill", "0") == "0"
            for r in fork_runs),
        "fork_frame_within_budget": all(
            max(r["frame_ms"]) / 1000 <= budget["hero_frame_s_max"]
            for r in fork_runs),
        "hero_rich_not_black": all(
            max(r["mean_rgb"]) > 20 for r in fork_runs),
    }
    report["n3060_class_constrained"] = {
        "cgroup_cap_error": getattr(run_child, "cgroup_error", None),
        "constraint": "taskset -c 0,1, LP/OMP threads=2, "
                      "RLIMIT_AS=4GiB in-child, peak RSS vs 1536MiB "
                      "budget (cgroup memory.max unavailable, see "
                      "cgroup_cap_error); NOT real "
                      "N3060 hardware, per-core EPYC speed does not "
                      "transfer -- memory budget + 2-CPU completion only",
        "budget_predeclared": budget, "runs": constrained,
        "checks": checks, "all_checks_pass": all(checks.values())}
    hero = report["hero"]
    report["verdict"] = {
        "hero_rss_fork_median_mib": hero["fork"]["peak_rss_mib_median"],
        "hero_rss_upstream_median_mib":
            hero["upstream"]["peak_rss_mib_median"],
        "hero_ram_below_main": hero["rss_ratio_fork_over_upstream"] < 1,
        "hero_speedup_median": hero["speedup_median"],
        "hero_speed_at_least_main": hero["speedup_median"] >= 1,
        "import_ram_below_main":
            report["import_package"]["rss_ratio_fork_over_upstream"] < 1,
        "scene_build_ram_below_main":
            report["scene_build"]["rss_ratio_fork_over_upstream"] < 1,
        "n3060_constrained_budget_met": all(checks.values()),
        "limits": ["llvmpipe software GL; absolute ms/RSS do not "
                   "transfer to a real GPU/N3060",
                   "upstream scene built with upstream API, fork via "
                   "golden spec -- same 4 objects+ground+sunset, "
                   "camera/ground details differ slightly",
                   "A20-4 real-hardware flip still needs a real N3060 "
                   "if the adjudicator requires it"]}
    PROOF.mkdir(exist_ok=True)
    if raw.exists() and raw.stat().st_size == 1280 * 720 * 3:
        import numpy as np
        from PIL import Image
        img = np.frombuffer(raw.read_bytes(), dtype=np.uint8).reshape(
            720, 1280, 3)
        Image.fromarray(img).save(PROOF / "wave27_ram_hero_720p.png")
        report["hero_png"] = "proof/wave27_ram_hero_720p.png"
        report["hero_unique_colours"] = int(
            len(np.unique(img.reshape(-1, 3), axis=0)))
    out = PROOF / "wave27_ram.json"
    out.write_text(json.dumps(report, indent=2))
    v = report["verdict"]
    print(f"import fork {report['import_package']['fork']['peak_rss_mib_median']}"
          f" vs upstream {report['import_package']['upstream']['peak_rss_mib_median']} MiB")
    print(f"scene-build fork {report['scene_build']['fork']['peak_rss_mib_median']}"
          f" vs upstream {report['scene_build']['upstream']['peak_rss_mib_median']} MiB")
    print(f"hero RSS fork {v['hero_rss_fork_median_mib']} vs upstream "
          f"{v['hero_rss_upstream_median_mib']} MiB "
          f"(ratio {hero['rss_ratio_fork_over_upstream']}), "
          f"speedup {v['hero_speedup_median']}x")
    print(f"N3060-class constrained budget met: "
          f"{v['n3060_constrained_budget_met']} {checks}")
    print("WAVE27_RAM", out)
    ok = (v["hero_ram_below_main"] and v["hero_speed_at_least_main"]
          and v["import_ram_below_main"] and v["scene_build_ram_below_main"]
          and v["n3060_constrained_budget_met"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
