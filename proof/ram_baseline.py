"""RAM baseline: upstream Ashen Core vs fork (core-only and core+ashen_easy).

Measure-only baseline for the later RAM-reduction phase. No optimisation
is done or claimed here; this records where RAM stands so a later change
can be compared on identical workloads.

Arms (same scene code, same frames, fresh child process per run):
  upstream   git HEAD "Ashen Core/src" only
  fork-core  working-tree "Ashen Core/src" only (snapshot)
  fork-easy  working-tree core + `import ashen_easy` (snapshot)

Scenes: import (import only, no GL), colonnade (25 obj), meridian
(748 obj, reflection). Render scenes: Renderer() defaults (1280x720,
shadow 1536, samples 4), 3 frames, scene rebuilt per frame at
t=2.5+i/24 (the render_sequence pattern), no PNG save.

Metrics per child, read from /proc/self before exit:
  VmHWM (peak RSS), VmRSS, PSS + private/shared split from
  smaps_rollup -- once with the renderer alive, once after close+gc.
PSS divides shared pages among sharers, so it moves with what else is
running; VmHWM counts shared pages in full. Report both, median/max
over runs. Runs are interleaved across arms (rotating order) so
machine drift does not favour one arm.

Run (from repo root, venv with moderngl/numpy/Pillow):
  LP_NUM_THREADS=2 xvfb-run -a python contrib/ashen_easy/proof/ram_baseline.py \
      --runs 5 --out contrib/ashen_easy/proof/ram_baseline.json
The parent snapshots the fork (core src + ashen_easy .py/.so, no
__pycache__/proof/tests/rust targets) and extracts upstream via
`git archive HEAD`, so concurrent edits cannot change a run mid-flight
and both arms compile from source (PYTHONDONTWRITEBYTECODE=1).
Software GL (llvmpipe) numbers include Mesa CPU-side buffers; they are
a baseline for this VM, not a GPU machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

ARMS = ("upstream", "fork-core", "fork-easy")
SCENES = ("import", "colonnade", "meridian")
FRAMES = 3
T0 = 2.5


# ---------------------------------------------------------------- child
def _metrics():
    out = {}
    with open("/proc/self/status") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("VmHWM", "VmRSS"):
                out[key + "_kB"] = int(rest.split()[0])
    with open("/proc/self/smaps_rollup") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("Pss", "Private_Clean", "Private_Dirty",
                       "Shared_Clean", "Shared_Dirty", "SwapPss"):
                out[key + "_kB"] = int(rest.split()[0])
    return out


def child(arm, scene_name, root):
    import gc
    import resource

    sys.path.insert(0, os.path.join(root, "Ashen Core", "src"))
    if arm == "fork-easy":
        sys.path.insert(0, os.path.join(root, "contrib"))
        import ashen_easy  # noqa: F401  (the fork's public layer)
    import ashen_core
    from ashen_core.examples import SCENES as EXAMPLES

    result = {"arm": arm, "scene": scene_name,
              "python": sys.version.split()[0]}
    import numpy
    import moderngl
    result["numpy"] = numpy.__version__
    result["moderngl"] = moderngl.__version__

    if scene_name == "import":
        result["alive"] = _metrics()
    else:
        renderer = ashen_core.Renderer()  # 1280x720, shadow 1536, samples 4
        result["device"] = renderer.device
        rgb = scene = None
        for i in range(FRAMES):
            scene, camera = EXAMPLES[scene_name](T0 + i / 24)
            rgb = renderer.render(scene, camera)
        result["objects"] = len(scene.objects)
        result["vertices"] = sum(len(o.mesh.positions) for o in scene.objects)
        result["frame_mean"] = round(float(rgb.mean()), 4)
        result["alive"] = _metrics()          # renderer + last scene held
        renderer.close()
        del rgb, scene, camera
        gc.collect()
        result["closed"] = _metrics()         # after close + gc
    result["ru_maxrss_kB"] = resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(result))
    return 0


# ---------------------------------------------------------------- parent
def _hash_tree(root):
    digest = hashlib.sha256()
    count = total = 0
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(base, name)
            with open(path, "rb") as fh:
                data = fh.read()
            digest.update(os.path.relpath(path, root).encode())
            digest.update(data)
            count += 1
            total += len(data)
    return {"files": count, "bytes": total, "sha256": digest.hexdigest()}


def prepare(repo, work):
    upstream = os.path.join(work, "upstream")
    fork = os.path.join(work, "fork")
    os.makedirs(upstream)
    archive = subprocess.run(
        ["git", "-C", repo, "archive", "HEAD", "Ashen Core/src"],
        capture_output=True, check=True).stdout
    with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as fh:
        fh.write(archive)
        tar_path = fh.name
    with tarfile.open(tar_path) as tar:
        tar.extractall(upstream, filter="data")
    os.unlink(tar_path)

    shutil.copytree(os.path.join(repo, "Ashen Core", "src"),
                    os.path.join(fork, "Ashen Core", "src"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(repo, "contrib", "ashen_easy"),
                    os.path.join(fork, "contrib", "ashen_easy"),
                    ignore=shutil.ignore_patterns(
                        "__pycache__", "proof", "tests", "rust", "rust_core",
                        "rust_pack", "rust_scatter", "*.md"))
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                          capture_output=True, text=True,
                          check=True).stdout.strip()
    return {"upstream": upstream, "fork-core": fork, "fork-easy": fork}, head


def stats(values):
    return {"median": statistics.median(values), "max": max(values),
            "min": min(values), "runs": values}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--repo", default=os.getcwd())
    parser.add_argument("--out", default=None)
    parser.add_argument("--child", nargs=3, metavar=("ARM", "SCENE", "ROOT"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        return child(*args.child)

    scenes = args.scenes.split(",")
    work = tempfile.mkdtemp(prefix="ashen-ram-")
    roots, head = prepare(args.repo, work)
    env = dict(os.environ, LP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED="0")
    print(f"snapshot {work}  HEAD {head[:12]}  runs {args.runs}  "
          f"scenes {scenes}  frames {FRAMES} @1280x720 defaults")

    raw = []
    for scene in scenes:
        for rep in range(args.runs):
            order = ARMS[rep % len(ARMS):] + ARMS[:rep % len(ARMS)]
            for arm in order:
                cmd = [sys.executable, os.path.abspath(__file__),
                       "--child", arm, scene, roots[arm]]
                if not env.get("DISPLAY"):
                    cmd = ["xvfb-run", "-a"] + cmd
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      env=env, timeout=600)
                if proc.returncode != 0:
                    print(proc.stdout[-2000:], proc.stderr[-2000:],
                          file=sys.stderr)
                    raise SystemExit(f"child failed: {arm} {scene} rep {rep}")
                row = json.loads(proc.stdout.strip().splitlines()[-1])
                row["rep"] = rep
                raw.append(row)
                print(f"  {scene:9s} rep{rep} {arm:9s} "
                      f"VmHWM {row['alive']['VmHWM_kB']/1024:7.1f} MiB  "
                      f"PSS {row['alive']['Pss_kB']/1024:7.1f} MiB")

    summary = {}
    for scene in scenes:
        summary[scene] = {}
        for arm in ARMS:
            rows = [r for r in raw if r["scene"] == scene and r["arm"] == arm]
            entry = {}
            for phase in ("alive", "closed"):
                if phase not in rows[0]:
                    continue
                entry[phase] = {
                    key: stats([r[phase][key] for r in rows])
                    for key in rows[0][phase]}
            summary[scene][arm] = entry
        for arm in ("fork-core", "fork-easy"):
            for metric in ("VmHWM_kB", "Pss_kB"):
                up = summary[scene]["upstream"]["alive"][metric]["median"]
                fk = summary[scene][arm]["alive"][metric]["median"]
                summary[scene][arm][f"delta_{metric}_median_vs_upstream"] = {
                    "kB": fk - up, "pct": round(100 * (fk - up) / up, 2)}

    report = {
        "kind": "ram_baseline_measure_only_no_optimisation_claim",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo_head": head,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "env": {"LP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0", "display": "xvfb if unset"},
        "runs_per_arm_scene": args.runs,
        "frames_per_render_run": FRAMES,
        "renderer": "Renderer() defaults 1280x720 shadow1536 samples4, "
                    "scene rebuilt per frame t=2.5+i/24, no PNG save",
        "snapshot_hashes": {arm: _hash_tree(roots[arm]) for arm in ARMS},
        "summary_kB": summary,
        "raw": raw,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"JSON: {args.out}")

    print("\nmedian (max) MiB, renderer alive:")
    for scene in scenes:
        print(f"[{scene}]")
        for arm in ARMS:
            a = summary[scene][arm]["alive"]
            line = (f"  {arm:9s} VmHWM {a['VmHWM_kB']['median']/1024:7.1f} "
                    f"({a['VmHWM_kB']['max']/1024:.1f})  "
                    f"PSS {a['Pss_kB']['median']/1024:7.1f} "
                    f"({a['Pss_kB']['max']/1024:.1f})  "
                    f"PrivDirty {a['Private_Dirty_kB']['median']/1024:7.1f} "
                    f"({a['Private_Dirty_kB']['max']/1024:.1f})")
            if arm != "upstream":
                d = summary[scene][arm]
                line += (f"  dVmHWM {d['delta_VmHWM_kB_median_vs_upstream']['pct']:+.1f}%"
                         f"  dPSS {d['delta_Pss_kB_median_vs_upstream']['pct']:+.1f}%")
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
