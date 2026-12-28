"""Wave28 RAM recheck (measure only; RAM reduction is the LAST phase).

Question: is the wave27 A20-2 hero margin real?  Wave27 reported fork
193.24 vs upstream 193.78 MiB peak RSS (median, n=8/side, ratio
0.9972) -- a 0.54 MiB / 0.28% margin, inside run-to-run spread
(fork runs 192.97-193.78, upstream 193.60-194.34, ranges overlap).

Method: identical scenes/settings to proof_wave27_ram.py (golden-spec
fork hero vs hand-built upstream hero, 1280x720, shadow 1024,
samples=2, 1 warmup + 3 timed frames, sphere shifted per frame,
LP/OMP threads=2, fresh subprocess per run, peak RSS = ru_maxrss),
but more runs and paired statistics:
  * import / scene-build: 6 ABBA rounds = 12 runs/side
  * hero (A20-2 leg):     10 ABBA rounds = 20 runs/side
  * hero identical-scene:  6 ABBA rounds = 12 runs/side -- the SAME
    hand-built scene code on both sides (fork ashen_core vs upstream
    ashen_core), isolating renderer/core RAM from the easy-layer
    import and golden-spec scene differences in the A20-2 leg.
Per leg: median/min/max/IQR/stdev per side, per-ABBA-block paired
difference (mean fork - mean upstream in that block), sign count,
and a seeded bootstrap 95% CI for the median difference.
Also recorded per hero run: VmHWM/PSS/Private_Dirty (smaps_rollup,
renderer alive after timed frames), object/vertex counts, frame ms,
image mean/sha -- so a RAM "win" bought by rendering less is visible.

Fork tree is snapshotted (ashen_easy *.py/*.so + Ashen Core/src)
before measuring and hashed, so concurrent swarm edits cannot drift
a run; upstream is `git archive HEAD` (5a0eb6f) extracted verbatim
as ashen_upstream (only the importlib.resources name patched, as in
wave27/benchmark_abba).  No source files are modified by this script
(worker F owns only wave28_ram* files), so no RAM-reduction change
is made or claimed here; candidate safe wins are reported, not applied.

Run:  python3 contrib/ashen_easy/wave28_ram.py [--quick]
Writes wave28_ram.json + wave28_ram.md beside this file.
Exit 0 always on completed measurement (verdict is in the report);
exit 1 only if a child fails.
"""
from __future__ import annotations

# NOTE: top-level imports are deliberately minimal (wave27-identical):
# the child process loads this file, so every top-level import counts
# toward measured RSS.  Heavy imports live inside parent-only functions.
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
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


def _smaps():
    out = {}
    try:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("Pss", "Private_Dirty", "Private_Clean"):
                out[key.lower() + "_mib"] = round(int(rest.split()[0]) / 1024, 2)
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("VmHWM", "VmRSS"):
                out[key.lower() + "_mib"] = round(int(rest.split()[0]) / 1024, 2)
    except OSError:
        pass
    return out


def _hand_scene(pkg, shift):
    """The wave27 upstream hand-built scene, parameterised by package
    so the identical code can run on fork core and upstream core."""
    import importlib
    import math
    m = importlib.import_module(pkg)
    scene = m.Scene(sun=m.Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)),
                    ambient=0.3, fog=0.012, horizon=(0.95, 0.62, 0.42),
                    zenith=(0.18, 0.22, 0.42))
    scene.add(m.box(24, 24, 0.2), m.Material("#8a9a8b", roughness=0.9),
              (0, 0, -0.2), casts_shadow=False)
    scene.add(m.box(3, 3, 0.4), m.Material("#bc552c", roughness=0.9),
              (0, 0, 0.2))
    profile = [(max(0.8 * math.sin(a), 0.02), 0.8 - 0.8 * math.cos(a))
               for a in [i * math.pi / 24 for i in range(25)]]
    scene.add(m.lathe(profile, 48),
              m.Material("#efb049", roughness=0.25, metallic=1.0),
              (-1.2 + shift, 0, 0.4))
    scene.add(m.cylinder(0.45, 1.8, 48),
              m.Material("#448380", roughness=0.9), (1.3, 0.4, 0.4))
    scene.add(m.box(0.7, 0.7, 2.4), m.Material("#d9c29a", roughness=0.9),
              (0.2, 1.4, 1.6))
    return scene, m.Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40)


def _fork_scene(shift):
    import copy
    from ashen_easy import make_scene
    spec = copy.deepcopy(SPEC)
    spec["items"][1]["at"][0] += shift
    return make_scene(spec)


def _scene_stats(scene):
    verts = 0
    for o in scene.objects:
        mesh = getattr(o, "mesh", None)
        pos = getattr(mesh, "positions", None)
        if pos is not None:
            verts += len(pos)
    return {"objects": len(scene.objects), "vertices": verts}


def child(mode):
    t0 = time.perf_counter()
    out = {"mode": mode}
    if mode == "import_fork_easy":
        import ashen_easy  # noqa: F401
    elif mode == "import_fork_core":
        import ashen_core  # noqa: F401
    elif mode == "import_upstream":
        import ashen_upstream  # noqa: F401
    elif mode == "scenebuild_fork":
        scene, _cam = _fork_scene(0.0)
        out.update(_scene_stats(scene))
    elif mode == "scenebuild_upstream":
        scene, _cam = _hand_scene("ashen_upstream", 0.0)
        out.update(_scene_stats(scene))
    elif mode == "scenebuild_fork_identical":
        scene, _cam = _hand_scene("ashen_core", 0.0)
        out.update(_scene_stats(scene))
    elif mode in ("hero_fork", "hero_upstream", "hero_fork_identical"):
        if mode == "hero_fork":
            from ashen_core import Renderer
            build = _fork_scene
        elif mode == "hero_fork_identical":
            from ashen_core import Renderer
            build = lambda s: _hand_scene("ashen_core", s)  # noqa: E731
        else:
            from ashen_upstream import Renderer
            build = lambda s: _hand_scene("ashen_upstream", s)  # noqa: E731
        renderer = Renderer(1280, 720, 1024, samples=2)
        image = renderer.render(*build(0.0))  # warmup, untimed
        frames = []
        scene = cam = None
        for i in range(3):
            scene, cam = build(0.1 * (i + 1))
            start = time.perf_counter()
            image = renderer.render(scene, cam)
            frames.append((time.perf_counter() - start) * 1000.0)
        out.update(_scene_stats(scene))
        out.update(_smaps())  # renderer alive, last scene held
        renderer.close()
        out["frame_ms"] = [round(f, 2) for f in frames]
        out["shape"] = list(image.shape)
        out["mean_rgb"] = [round(float(v), 2)
                           for v in image.reshape(-1, 3).mean(axis=0)]
        import hashlib
        out["sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    else:
        raise SystemExit(f"unknown mode {mode}")
    out["wall_s"] = round(time.perf_counter() - t0, 4)
    out["peak_rss_mib"] = round(_rss_mib(), 2)
    out["modules"] = len(sys.modules)
    print("WAVE28_CHILD " + json.dumps(out))
    return 0


# ---------------------------------------------------------------- parent
def _hash_tree(root):
    import hashlib
    digest = hashlib.sha256()
    count = total = 0
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(base, name)
            data = Path(path).read_bytes()
            digest.update(os.path.relpath(path, root).encode())
            digest.update(data)
            count += 1
            total += len(data)
    return {"files": count, "bytes": total, "sha256": digest.hexdigest()}


def prepare(work):
    """Snapshot fork + extract upstream; return PYTHONPATH pieces."""
    import shutil
    import subprocess
    import tarfile
    from io import BytesIO
    snap = work / "fork"
    easy_dst = snap / "contrib" / "ashen_easy"
    easy_dst.mkdir(parents=True)
    for pat in ("*.py", "*.so"):
        for src in HERE.glob(pat):
            shutil.copy2(src, easy_dst / src.name)
    shutil.copytree(ROOT / "Ashen Core" / "src",
                    snap / "Ashen Core" / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    archive = subprocess.run(
        ["git", "archive", "HEAD", "Ashen Core/src/ashen_core"],
        cwd=ROOT, capture_output=True, check=True).stdout
    up_tmp = work / "upstream_extract"
    up_tmp.mkdir()
    with tarfile.open(fileobj=BytesIO(archive)) as tar:
        tar.extractall(up_tmp, filter="data")
    pkg_root = work / "pkg"
    pkg_root.mkdir()
    (up_tmp / "Ashen Core/src/ashen_core").rename(pkg_root / "ashen_upstream")
    renderer = pkg_root / "ashen_upstream/renderer.py"
    renderer.write_text(renderer.read_text().replace(
        'files("ashen_core")', 'files("ashen_upstream")'))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True,
                          check=True).stdout.strip()
    return snap, pkg_root, head


def run_child(mode, snap, pkg_root, hero=False):
    import subprocess
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        str(Path.home() / ".local/lib/python3.12/site-packages"),
        str(snap / "contrib"), str(snap / "Ashen Core/src"),
        str(pkg_root)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LP_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", mode]
    if hero:
        cmd = ["xvfb-run", "-a"] + cmd
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=600)
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("WAVE28_CHILD "):
            result = json.loads(line[len("WAVE28_CHILD "):])
    if proc.returncode != 0 or result is None:
        raise RuntimeError(f"{mode} failed rc={proc.returncode}\n"
                           f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return result


def _side_stats(rows, hero):
    import statistics
    rss = [r["peak_rss_mib"] for r in rows]
    q = statistics.quantiles(rss, n=4, method="inclusive")
    entry = {"n": len(rows), "runs": rows,
             "peak_rss_mib_median": round(statistics.median(rss), 2),
             "peak_rss_mib_min": min(rss), "peak_rss_mib_max": max(rss),
             "peak_rss_mib_q1": round(q[0], 2),
             "peak_rss_mib_q3": round(q[2], 2),
             "peak_rss_mib_stdev": round(statistics.pstdev(rss), 3),
             "wall_s_median": round(statistics.median(
                 [r["wall_s"] for r in rows]), 4)}
    if hero:
        frames = [f for r in rows for f in r["frame_ms"]]
        entry["frame_ms_median"] = round(statistics.median(frames), 2)
        entry["frame_ms_min"] = min(frames)
        for key in ("pss_mib", "private_dirty_mib", "vmhwm_mib"):
            vals = [r[key] for r in rows if key in r]
            if vals:
                entry[key + "_median"] = round(statistics.median(vals), 2)
    return entry


def abba(fork_mode, upstream_mode, snap, pkg_root, rounds, hero=False):
    import random
    import statistics
    runs = {"fork": [], "upstream": []}
    block_diffs = []
    for _ in range(rounds):
        block = {"fork": [], "upstream": []}
        for side, mode in (("upstream", upstream_mode), ("fork", fork_mode),
                           ("fork", fork_mode), ("upstream", upstream_mode)):
            row = run_child(mode, snap, pkg_root, hero=hero)
            runs[side].append(row)
            block[side].append(row["peak_rss_mib"])
        block_diffs.append(round(
            statistics.mean(block["fork"]) - statistics.mean(block["upstream"]), 3))
    summary = {side: _side_stats(rows, hero) for side, rows in runs.items()}
    f = [r["peak_rss_mib"] for r in runs["fork"]]
    u = [r["peak_rss_mib"] for r in runs["upstream"]]
    # Seeded bootstrap CI for (median fork - median upstream).
    rng = random.Random(20261228)
    diffs = []
    for _ in range(10000):
        diffs.append(statistics.median(rng.choices(f, k=len(f)))
                     - statistics.median(rng.choices(u, k=len(u))))
    diffs.sort()
    summary["median_diff_mib"] = round(
        summary["fork"]["peak_rss_mib_median"]
        - summary["upstream"]["peak_rss_mib_median"], 2)
    summary["rss_ratio_fork_over_upstream"] = round(
        summary["fork"]["peak_rss_mib_median"]
        / summary["upstream"]["peak_rss_mib_median"], 4)
    summary["block_diffs_mib"] = block_diffs
    summary["blocks_fork_below"] = sum(1 for d in block_diffs if d < 0)
    summary["blocks_total"] = rounds
    summary["bootstrap_median_diff_ci95_mib"] = [
        round(diffs[int(0.025 * len(diffs))], 2),
        round(diffs[int(0.975 * len(diffs))], 2)]
    summary["ranges_overlap"] = not (
        summary["fork"]["peak_rss_mib_max"] < summary["upstream"]["peak_rss_mib_min"]
        or summary["upstream"]["peak_rss_mib_max"] < summary["fork"]["peak_rss_mib_min"])
    if hero:
        summary["speedup_median"] = round(
            summary["upstream"]["frame_ms_median"]
            / summary["fork"]["frame_ms_median"], 3)
    return summary


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    import shutil  # parent-only; must stay below the --child dispatch
    import subprocess
    quick = "--quick" in sys.argv
    precompile = "--precompile" in sys.argv
    suffix = ""
    if "--suffix" in sys.argv:
        suffix = sys.argv[sys.argv.index("--suffix") + 1]
    rounds = {"import": 1 if quick else 6, "scene": 1 if quick else 6,
              "hero": 1 if quick else 10, "identical": 1 if quick else 6}
    work = HERE / "wave28_ram_snapshot_tmp"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    try:
        snap, pkg_root, head = prepare(work)
        if precompile:
            # Match a shipped/installed tree: .pyc present for BOTH
            # sides (wave27 fork had live __pycache__, upstream did
            # not; the default both-source run is the other fair arm).
            subprocess.run([sys.executable, "-m", "compileall", "-q",
                            str(snap), str(pkg_root)], check=True)
        report = {
            "wave": 28, "leg": "RAM measurement recheck (reduction LAST; "
                               "measure only, no source change)",
            "question": "A20-2 thin margin: wave27 hero fork 193.24 vs "
                        "upstream 193.78 MiB median (n=8/side) -- real?",
            "upstream_commit": head,
            "fork_snapshot": _hash_tree(snap),
            "method": "fresh subprocess/run, ABBA blocks, peak RSS "
                      "ru_maxrss, LP/OMP threads=2, fork snapshotted+"
                      "hashed, upstream git archive HEAD verbatim; "
                      "hero 1280x720 shadow1024 samples2 warmup+3 "
                      "timed frames (wave27-identical settings)",
            "load_average_at_start": [round(v, 2) for v in os.getloadavg()],
            "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
            "rounds": rounds,
            "bytecode": "precompiled .pyc both sides" if precompile
                        else "source compile both sides (no __pycache__)",
        }
        print("import ABBA...")
        report["import_package"] = abba("import_fork_easy", "import_upstream",
                                        snap, pkg_root, rounds["import"])
        report["import_core"] = abba("import_fork_core", "import_upstream",
                                     snap, pkg_root, rounds["import"])
        print("scene-build ABBA...")
        report["scene_build"] = abba("scenebuild_fork", "scenebuild_upstream",
                                     snap, pkg_root, rounds["scene"])
        print("hero ABBA (A20-2 leg)...")
        report["hero"] = abba("hero_fork", "hero_upstream",
                              snap, pkg_root, rounds["hero"], hero=True)
        print("hero identical-scene ABBA...")
        report["hero_identical_scene"] = abba(
            "hero_fork_identical", "hero_upstream",
            snap, pkg_root, rounds["identical"], hero=True)
        report["load_average_at_end"] = [round(v, 2)
                                         for v in os.getloadavg()]
    finally:
        shutil.rmtree(work, ignore_errors=True)

    hero, ident = report["hero"], report["hero_identical_scene"]
    ci = hero["bootstrap_median_diff_ci95_mib"]
    report["verdict"] = {
        "hero_rss_fork_median_mib": hero["fork"]["peak_rss_mib_median"],
        "hero_rss_upstream_median_mib": hero["upstream"]["peak_rss_mib_median"],
        "hero_median_diff_mib": hero["median_diff_mib"],
        "hero_ratio": hero["rss_ratio_fork_over_upstream"],
        "hero_blocks_fork_below": f"{hero['blocks_fork_below']}/{hero['blocks_total']}",
        "hero_bootstrap_ci95_mib": ci,
        "hero_ci_excludes_zero": ci[1] < 0 or ci[0] > 0,
        "hero_ranges_overlap": hero["ranges_overlap"],
        "hero_speedup_median": hero["speedup_median"],
        "identical_scene_median_diff_mib": ident["median_diff_mib"],
        "identical_scene_ratio": ident["rss_ratio_fork_over_upstream"],
        "identical_scene_blocks_fork_below":
            f"{ident['blocks_fork_below']}/{ident['blocks_total']}",
        "identical_scene_bootstrap_ci95_mib":
            ident["bootstrap_median_diff_ci95_mib"],
        "import_median_diff_mib": report["import_package"]["median_diff_mib"],
        "scene_build_median_diff_mib": report["scene_build"]["median_diff_mib"],
        "limits": ["llvmpipe software GL; absolute RSS does not transfer "
                   "to a real GPU/N3060",
                   "A20-2 leg scenes differ (fork golden spec vs upstream "
                   "hand-built; same 4 objects+ground+sunset) -- the "
                   "identical-scene leg isolates that",
                   "bootstrap treats runs as iid; ABBA block diffs are "
                   "the drift-robust check",
                   "concurrent swarm load on this box (see load averages); "
                   "peak RSS is mostly load-insensitive, frame ms is not",
                   "measure only: no RAM-reduction change applied "
                   "(reduction is the last phase; worker owns only "
                   "wave28_ram* files)"],
    }
    out = HERE / f"wave28_ram{suffix}.json"
    out.write_text(json.dumps(report, indent=2))
    lines = ["# Wave28 RAM recheck — measure only (reduction LAST)", "",
             f"Upstream `{head[:12]}` (git archive verbatim) · fork snapshot "
             f"`{report['fork_snapshot']['sha256'][:12]}` "
             f"({report['fork_snapshot']['files']} files) · "
             f"load start {report['load_average_at_start']} end "
             f"{report['load_average_at_end']} · Python {report['python']}",
             "", "Peak RSS (ru_maxrss), fresh subprocess/run, ABBA blocks, "
             "LP/OMP=2. Hero = wave27 A20-2 scene/settings "
             "(1280×720, shadow 1024, samples 2, warmup+3 frames).", "",
             "| Leg | Fork median (min–max) MiB | Upstream median (min–max) MiB "
             "| Δmedian | Ratio | Blocks fork below | Bootstrap 95% CI Δ |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, key in (("import ashen_easy", "import_package"),
                       ("import ashen_core", "import_core"),
                       ("scene build", "scene_build"),
                       ("hero (A20-2)", "hero"),
                       ("hero identical-scene", "hero_identical_scene")):
        e = report[key]
        lines.append(
            f"| {label} (n={e['fork']['n']}/side) "
            f"| {e['fork']['peak_rss_mib_median']:.2f} "
            f"({e['fork']['peak_rss_mib_min']:.2f}–{e['fork']['peak_rss_mib_max']:.2f}) "
            f"| {e['upstream']['peak_rss_mib_median']:.2f} "
            f"({e['upstream']['peak_rss_mib_min']:.2f}–{e['upstream']['peak_rss_mib_max']:.2f}) "
            f"| {e['median_diff_mib']:+.2f} | {e['rss_ratio_fork_over_upstream']:.4f} "
            f"| {e['blocks_fork_below']}/{e['blocks_total']} "
            f"| [{e['bootstrap_median_diff_ci95_mib'][0]:+.2f}, "
            f"{e['bootstrap_median_diff_ci95_mib'][1]:+.2f}] |")
    v = report["verdict"]
    lines += ["",
              f"Hero frame median: fork {hero['fork']['frame_ms_median']} ms vs "
              f"upstream {hero['upstream']['frame_ms_median']} ms "
              f"(speedup {v['hero_speedup_median']}×). "
              f"Identical-scene frame median: fork "
              f"{ident['fork']['frame_ms_median']} ms vs upstream "
              f"{ident['upstream']['frame_ms_median']} ms.",
              f"Hero PSS median (renderer alive): fork "
              f"{hero['fork'].get('pss_mib_median')} vs upstream "
              f"{hero['upstream'].get('pss_mib_median')} MiB; "
              f"Private_Dirty fork {hero['fork'].get('private_dirty_mib_median')} "
              f"vs upstream {hero['upstream'].get('private_dirty_mib_median')} MiB.",
              f"Scene sizes: hero fork {hero['fork']['runs'][0].get('objects')} obj / "
              f"{hero['fork']['runs'][0].get('vertices')} verts, upstream "
              f"{hero['upstream']['runs'][0].get('objects')} obj / "
              f"{hero['upstream']['runs'][0].get('vertices')} verts; "
              f"identical-scene fork {ident['fork']['runs'][0].get('vertices')} verts.",
              "", f"Raw per-run data: `wave28_ram{suffix}.json`. "
              "Re-run: `python3 contrib/ashen_easy/wave28_ram.py`.",
              "", "Limits: " + "; ".join(v["limits"]) + "."]
    (HERE / f"wave28_ram{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("WAVE28_RAM", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
