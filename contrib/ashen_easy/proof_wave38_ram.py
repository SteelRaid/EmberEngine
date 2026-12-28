"""Wave38 RAM requeue: fresh ABBA VmHWM, hero arms (measure only).

Wave37 was blocked on execution-risk approval and measured nothing;
Heitik has now authorized run/test/edit.  This is the wave37 rerun
plan executed as wave38, hero leg only, same harness as wave36
(proof_wave36_pixel.py hero leg, wave28 hero verbatim):

  upstream                  Ashen main, git archive HEAD verbatim
  fork_default_identical    Renderer(pixel_compat=False), identical scene
  fork_compat_identical     Renderer(pixel_compat=True),  identical scene
  fork_compat_golden        Renderer(pixel_compat=True),  golden scene

1280x720 shadow1024 samples2, warmup + 3 timed frames (sphere
shifted), fresh subprocess per run, palindromic ABBA-generalised
blocks (U D C G G C D U), 6 rounds = n=12/arm (>=8 required).
Cold source compile both sides (no __pycache__,
PYTHONDONTWRITEBYTECODE=1).  Primary RAM = VmHWM renderer-alive;
ru_maxrss + PSS alongside.  Fork snapshotted+hashed before
measuring so concurrent swarm edits cannot drift a run.

Frame cache OFF, named: ASHEN_FRAME_CACHE=0 in every child.
All other ASHEN_* toggles cleared to shipped defaults.
GL: EGL llvmpipe both sides.  LP/OMP threads=2.
Absolute ms/VmHWM do not transfer to a real GPU; ABBA
ratios/diffs are the result.  No renderer edit, no push.

Run: LP_NUM_THREADS=2 OMP_NUM_THREADS=2 \\
    python3 contrib/ashen_easy/proof_wave38_ram.py
Writes proof/wave38_ram.json + proof/wave38_ram.md.
"""
from __future__ import annotations

# Top-level imports minimal: children load this file and every
# import counts toward measured VmHWM (all arms alike).
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRAME_CACHE = {"ASHEN_FRAME_CACHE": "0"}  # frame cache OFF, named

# Wave36 reference (WAVE36-PIXEL.md, n=12/arm) for delta reporting.
WAVE36 = {
    "upstream": {"vmhwm_median": 196.32, "frame_ms_median": 195.78},
    "fork_default_identical": {"vmhwm_median": 189.94,
                               "vmhwm_ratio_vs_upstream": 0.9675,
                               "frame_ms_median": 39.83},
    "fork_compat_identical": {"vmhwm_median": 195.61,
                              "vmhwm_ratio_vs_upstream": 0.9964,
                              "frame_ms_median": 186.00},
    "fork_compat_golden": {"vmhwm_median": 195.82,
                           "vmhwm_ratio_vs_upstream": 0.9975,
                           "frame_ms_median": 189.60},
}


def _egl_patch():
    import moderngl
    original = moderngl.create_standalone_context
    moderngl.create_standalone_context = (
        lambda **kw: original(backend="egl", **kw))


# ---------------------------------------------------------------- child
def child(mode):
    """One hero run.  Snapshot paths arrive via PYTHONPATH."""
    os.environ.update(FRAME_CACHE)
    for key in [k for k in os.environ
                if k.startswith("ASHEN_") and k not in FRAME_CACHE]:
        del os.environ[key]
    _egl_patch()
    import wave28_ram as hero  # snapshot copy; wave28 hero verbatim
    if mode == "hero_upstream":
        from ashen_upstream import Renderer
        build = lambda s: hero._hand_scene("ashen_upstream", s)  # noqa: E731
        kwargs = {}
    elif mode in ("hero_fork_default_identical",
                  "hero_fork_compat_identical",
                  "hero_fork_compat_golden"):
        from ashen_core import Renderer
        kwargs = {"pixel_compat": "compat" in mode}
        if mode.endswith("golden"):
            build = hero._fork_scene
        else:
            build = lambda s: hero._hand_scene("ashen_core", s)  # noqa: E731
    else:
        raise SystemExit(f"unknown mode {mode}")
    renderer = Renderer(1280, 720, 1024, samples=2, **kwargs)
    image = renderer.render(*build(0.0))  # warmup, untimed
    frames = []
    scene = cam = None
    for i in range(3):
        scene, cam = build(0.1 * (i + 1))
        start = time.perf_counter()
        image = renderer.render(scene, cam)
        frames.append((time.perf_counter() - start) * 1000.0)
    out = {"mode": mode, "kwargs": kwargs,
           "frame_cache_env": os.environ.get("ASHEN_FRAME_CACHE")}
    out.update(hero._scene_stats(scene))
    out.update(hero._smaps())  # renderer alive, last scene held
    out["device"] = getattr(renderer, "device", None)
    renderer.close()
    out["frame_ms"] = [round(f, 2) for f in frames]
    out["shape"] = list(image.shape)
    out["mean_rgb"] = [round(float(v), 2)
                       for v in image.reshape(-1, 3).mean(axis=0)]
    import hashlib
    out["sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
    import resource
    out["peak_rss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    out["modules"] = len(sys.modules)
    print("WAVE38_CHILD " + json.dumps(out))
    return 0


# ---------------------------------------------------------------- parent
def prepare(work):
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


def hash_tree(root):
    import hashlib
    digest = hashlib.sha256()
    count = total = 0
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".pyc"):
                continue
            path = os.path.join(base, name)
            data = Path(path).read_bytes()
            digest.update(os.path.relpath(path, root).encode())
            digest.update(data)
            count += 1
            total += len(data)
    return {"files": count, "bytes": total, "sha256": digest.hexdigest()}


def run_child(mode, snap, pkg_root):
    import subprocess
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("ASHEN_")}
    env.update(FRAME_CACHE)
    env["PYTHONPATH"] = os.pathsep.join([
        str(Path.home() / ".local/lib/python3.12/site-packages"),
        str(snap / "contrib"), str(snap / "contrib/ashen_easy"),
        str(snap / "Ashen Core/src"), str(pkg_root)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LP_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["TMPDIR"] = str(snap.parent)
    proc = subprocess.run(
        [sys.executable, str(snap / "contrib/ashen_easy"
                             / "proof_wave38_ram.py"),
         "--child", mode],
        capture_output=True, text=True, env=env, timeout=600)
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("WAVE38_CHILD "):
            result = json.loads(line[len("WAVE38_CHILD "):])
    if proc.returncode != 0 or result is None:
        raise RuntimeError(f"{mode} failed rc={proc.returncode}\n"
                           f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return result


HERO_ARMS = {
    "upstream": "hero_upstream",
    "fork_default_identical": "hero_fork_default_identical",
    "fork_compat_identical": "hero_fork_compat_identical",
    "fork_compat_golden": "hero_fork_compat_golden",
}


def hero_leg(snap, pkg_root, rounds):
    import statistics
    order = list(HERO_ARMS) + list(reversed(HERO_ARMS))  # palindrome
    runs = {arm: [] for arm in HERO_ARMS}
    round_ratios = {arm: [] for arm in HERO_ARMS if arm != "upstream"}
    for rnd in range(rounds):
        block = {arm: [] for arm in HERO_ARMS}
        for arm in order:
            row = run_child(HERO_ARMS[arm], snap, pkg_root)
            runs[arm].append(row)
            block[arm].append(row)
        up_frame = statistics.median(
            f for r in block["upstream"] for f in r["frame_ms"])
        for arm in round_ratios:
            frame = statistics.median(
                f for r in block[arm] for f in r["frame_ms"])
            round_ratios[arm].append(round(up_frame / frame, 3))
        print(f"hero round {rnd + 1}/{rounds}: " + " ".join(
            f"{arm}={statistics.median([r['vmhwm_mib'] for r in block[arm]]):.1f}MiB/"
            f"{statistics.median([f for r in block[arm] for f in r['frame_ms']]):.0f}ms"
            for arm in HERO_ARMS), flush=True)
    summary = {}
    for arm, rows in runs.items():
        frames = [f for r in rows for f in r["frame_ms"]]
        vm = [r["vmhwm_mib"] for r in rows]
        summary[arm] = {
            "n": len(rows), "runs": rows,
            "vmhwm_median": round(statistics.median(vm), 2),
            "vmhwm_min": min(vm), "vmhwm_max": max(vm),
            "rss_median": round(statistics.median(
                [r["peak_rss_mib"] for r in rows]), 2),
            "pss_median": round(statistics.median(
                [r["pss_mib"] for r in rows if "pss_mib" in r]), 2),
            "frame_ms_median": round(statistics.median(frames), 2),
            "frame_ms_min": min(frames), "frame_ms_max": max(frames),
            "frame_n": len(frames),
            "objects": rows[0]["objects"], "vertices": rows[0]["vertices"],
            "sha256": rows[0]["sha256"],
            "sha_all_same": len({r["sha256"] for r in rows}) == 1,
            "mean_rgb": rows[0]["mean_rgb"],
            "frame_cache_env_all": sorted(
                {r["frame_cache_env"] for r in rows}),
        }
    up = summary["upstream"]
    for arm in round_ratios:
        e = summary[arm]
        e["vmhwm_ratio_vs_upstream"] = round(
            e["vmhwm_median"] / up["vmhwm_median"], 4)
        e["vmhwm_diff_mib"] = round(e["vmhwm_median"] - up["vmhwm_median"], 2)
        e["rss_ratio_vs_upstream"] = round(
            e["rss_median"] / up["rss_median"], 4)
        e["speedup_median"] = round(
            up["frame_ms_median"] / e["frame_ms_median"], 3)
        e["speedup_min_frame"] = round(
            up["frame_ms_min"] / e["frame_ms_min"], 3)
        e["round_speedup_ratios"] = round_ratios[arm]
        e["pixel_identical_to_upstream"] = e["sha256"] == up["sha256"]
    return summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--child"]:
        return child(argv[1])
    rounds = 6  # palindromic block = 2/arm/round -> n=12/arm
    while argv:
        flag, argv = argv[0], argv[1:]
        if flag == "--rounds":
            rounds, argv = int(argv[0]), argv[1:]
        else:
            raise SystemExit(f"unknown flag {flag}")
    import shutil
    import tempfile
    work = Path(tempfile.mkdtemp(prefix=".wave38-ram-", dir=HERE))
    report = {
        "wave": 38, "leg": "RAM requeue (wave37 blocked, now authorized)",
        "frame_cache": "OFF (ASHEN_FRAME_CACHE=0 named, every arm)",
        "gl": "EGL llvmpipe both sides",
        "hero": "wave28 hero 1280x720 shadow1024 samples2 warmup+3, "
                "fresh subprocess, palindromic ABBA blocks "
                "(U D C G G C D U), cold source compile both sides, "
                "VmHWM renderer-alive, LP/OMP threads=2",
        "load_average_at_start": [round(v, 2) for v in os.getloadavg()],
        "python": sys.version.split()[0],
        "rounds": rounds,
        "wave36_reference": WAVE36,
    }
    try:
        snap, pkg_root, head = prepare(work)
        report["upstream_commit"] = head
        report["fork_snapshot"] = hash_tree(snap)
        report["hero_leg"] = hero_leg(snap, pkg_root, rounds)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    report["load_average_at_end"] = [round(v, 2) for v in os.getloadavg()]
    hero = report["hero_leg"]
    checks = {
        "n_ge_8_per_arm": all(e["n"] >= 8 for e in hero.values()),
        "frame_cache_off_all_arms": all(
            e["frame_cache_env_all"] == ["0"] for e in hero.values()),
        "fork_default_vmhwm_below_upstream":
            hero["fork_default_identical"]["vmhwm_ratio_vs_upstream"] < 1.0,
        "fork_compat_vmhwm_below_upstream":
            hero["fork_compat_identical"]["vmhwm_ratio_vs_upstream"] < 1.0,
        "fork_compat_golden_vmhwm_below_upstream":
            hero["fork_compat_golden"]["vmhwm_ratio_vs_upstream"] < 1.0,
        "compat_pixel_identical_to_upstream":
            hero["fork_compat_identical"]["pixel_identical_to_upstream"],
    }
    report["checks"] = checks
    out = HERE / "proof" / "wave38_ram"
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Wave38 RAM — fresh ABBA VmHWM (measure only)", "",
             f"Upstream `{report['upstream_commit'][:12]}` · fork snapshot "
             f"`{report['fork_snapshot']['sha256'][:12]}` "
             f"({report['fork_snapshot']['files']} files) · load "
             f"{report['load_average_at_start']} -> "
             f"{report['load_average_at_end']}",
             "", "Frame cache OFF (`ASHEN_FRAME_CACHE=0`, named, every arm). "
             "EGL llvmpipe both sides, LP/OMP threads=2. Hero: wave28 "
             "scene/settings 1280x720 shadow1024 samples2 warmup+3, fresh "
             "subprocess per run, palindromic ABBA (U D C G G C D U), cold "
             "source both sides, VmHWM renderer-alive.", "",
             "## Hero (n=" + str(hero["upstream"]["n"]) + "/arm)", "",
             "| arm | VmHWM med MiB (min–max) | ratio vs upstream | "
             "frame med ms (min–max) | speedup med | speedup min-frame | "
             "pixel = upstream |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for arm, e in hero.items():
        lines.append(
            f"| {arm} | {e['vmhwm_median']} ({e['vmhwm_min']}–{e['vmhwm_max']}) | "
            f"{e.get('vmhwm_ratio_vs_upstream', 1.0)} | "
            f"{e['frame_ms_median']} ({e['frame_ms_min']}–{e['frame_ms_max']}) | "
            f"{e.get('speedup_median', 1.0)}x | "
            f"{e.get('speedup_min_frame', 1.0)}x | "
            f"{e.get('pixel_identical_to_upstream', '-')} |")
    lines += ["", "Wave36 reference ratios: fork default 0.9675, "
              "compat identical 0.9964, compat golden 0.9975 "
              "(upstream med 196.32 MiB).", "",
              f"Checks: `{json.dumps(checks)}`", ""]
    Path(str(out) + ".md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("wrote", str(out) + ".json/.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
