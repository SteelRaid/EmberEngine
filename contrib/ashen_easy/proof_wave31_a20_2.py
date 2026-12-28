"""Wave31 A20-2 retry: hero RAM+speed vs upstream, ABBA, VmHWM.

Same hero as wave27/28 (golden-spec fork vs hand-built upstream,
1280x720, shadow 1024, samples 2, warmup + 3 timed frames, sphere
shifted per frame) plus the identical-scene leg (same hand-built
scene on fork core vs upstream core).  Fresh subprocess per run,
ABBA blocks, LP/OMP threads=2, fork snapshotted+hashed, upstream =
git archive HEAD verbatim.  Two bytecode arms: precompiled both
sides (shipped/installed) and source-compile both sides (cold).
Primary RAM = VmHWM MiB read with the renderer alive after the
timed frames (wave28_ram child); ru_maxrss reported alongside.
Child scene code is wave28_ram's, imported by the child process.

PASS-ready bar (strict, pre-registered): hero median VmHWM ratio
<=0.98 AND fork max < upstream min in BOTH bytecode arms, and
hero frame-median speedup >=3x.  Anything less is reported as NO
with the numbers, however close.

Run: python3 contrib/ashen_easy/proof_wave31_a20_2.py
     [--rounds-hero 8] [--rounds-ident 6] [--out proof/wave31_a20_2]
Writes <out>.json + <out>.md.  Sequential, one child at a time.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def prepare(work):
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
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        str(Path.home() / ".local/lib/python3.12/site-packages"),
        str(snap / "contrib"), str(snap / "Ashen Core/src"),
        str(pkg_root)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LP_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    # Child code = wave28_ram.py from the snapshot (same scenes).
    cmd = ["xvfb-run", "-a", sys.executable,
           str(snap / "contrib/ashen_easy/wave28_ram.py"),
           "--child", mode]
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


def side_stats(rows):
    vm = [r["vmhwm_mib"] for r in rows]
    rss = [r["peak_rss_mib"] for r in rows]
    frames = [f for r in rows for f in r["frame_ms"]]
    return {
        "n": len(rows), "runs": rows,
        "vmhwm_median": round(statistics.median(vm), 2),
        "vmhwm_min": min(vm), "vmhwm_max": max(vm),
        "rss_median": round(statistics.median(rss), 2),
        "frame_ms_median": round(statistics.median(frames), 2),
        "frame_ms_min": min(frames),
        "objects": rows[0]["objects"], "vertices": rows[0]["vertices"],
        "modules_median": statistics.median([r["modules"] for r in rows]),
        "sha256": rows[0]["sha256"], "mean_rgb": rows[0]["mean_rgb"],
    }


def abba(fork_mode, upstream_mode, snap, pkg_root, rounds):
    runs = {"fork": [], "upstream": []}
    block_diffs = []
    for _ in range(rounds):
        block = {"fork": [], "upstream": []}
        for side, mode in (("upstream", upstream_mode), ("fork", fork_mode),
                           ("fork", fork_mode), ("upstream", upstream_mode)):
            row = run_child(mode, snap, pkg_root)
            runs[side].append(row)
            block[side].append(row["vmhwm_mib"])
        block_diffs.append(round(
            statistics.mean(block["fork"])
            - statistics.mean(block["upstream"]), 3))
    summary = {side: side_stats(rows) for side, rows in runs.items()}
    f = [r["vmhwm_mib"] for r in runs["fork"]]
    u = [r["vmhwm_mib"] for r in runs["upstream"]]
    rng = random.Random(20261228)
    diffs = sorted(
        statistics.median(rng.choices(f, k=len(f)))
        - statistics.median(rng.choices(u, k=len(u)))
        for _ in range(10000))
    summary["median_diff_mib"] = round(
        summary["fork"]["vmhwm_median"]
        - summary["upstream"]["vmhwm_median"], 2)
    summary["ratio"] = round(
        summary["fork"]["vmhwm_median"]
        / summary["upstream"]["vmhwm_median"], 4)
    summary["block_diffs_mib"] = block_diffs
    summary["blocks_fork_below"] = sum(1 for d in block_diffs if d < 0)
    summary["blocks_total"] = rounds
    summary["bootstrap_ci95_mib"] = [round(diffs[250], 2),
                                     round(diffs[9750], 2)]
    summary["ranges_overlap"] = not (
        summary["fork"]["vmhwm_max"] < summary["upstream"]["vmhwm_min"]
        or summary["upstream"]["vmhwm_max"] < summary["fork"]["vmhwm_min"])
    summary["speedup_median"] = round(
        summary["upstream"]["frame_ms_median"]
        / summary["fork"]["frame_ms_median"], 3)
    summary["speedup_min_frame"] = round(
        summary["upstream"]["frame_ms_min"]
        / summary["fork"]["frame_ms_min"], 3)
    return summary


def main():
    rounds_hero = 8
    rounds_ident = 6
    out_base = HERE / "proof" / "wave31_a20_2"
    argv = sys.argv[1:]
    while argv:
        flag, argv = argv[0], argv[1:]
        if flag == "--rounds-hero":
            rounds_hero, argv = int(argv[0]), argv[1:]
        elif flag == "--rounds-ident":
            rounds_ident, argv = int(argv[0]), argv[1:]
        elif flag == "--out":
            out_base, argv = Path(argv[0]), argv[1:]
        else:
            raise SystemExit(f"unknown flag {flag}")
    report = {
        "wave": 31, "leg": "A20-2 retry hero RAM+speed vs upstream",
        "method": "fresh subprocess/run, ABBA blocks, VmHWM (renderer "
                  "alive) primary + ru_maxrss, LP/OMP=2, hero "
                  "1280x720 shadow1024 samples2 warmup+3 timed "
                  "frames (wave27/28-identical), fork snapshotted+"
                  "hashed, upstream git archive HEAD verbatim, "
                  "sequential children",
        "pass_bar": "hero ratio<=0.98 AND fork max<upstream min in "
                    "BOTH bytecode arms AND speedup_median>=3x; "
                    "else NO with numbers",
        "load_average_at_start": [round(v, 2) for v in os.getloadavg()],
        "python": sys.version.split()[0],
        "rounds": {"hero": rounds_hero, "identical": rounds_ident},
        "arms": {},
    }
    for arm in ("precompiled", "cold"):
        work = Path(tempfile.mkdtemp(prefix=f"wave31-a20-{arm}-"))
        try:
            snap, pkg_root, head = prepare(work)
            report["upstream_commit"] = head
            report.setdefault("fork_snapshot", hash_tree(snap))
            if arm == "precompiled":
                subprocess.run([sys.executable, "-m", "compileall", "-q",
                                str(snap), str(pkg_root)], check=True)
            print(f"{arm} hero ABBA x{rounds_hero}...", flush=True)
            hero = abba("hero_fork", "hero_upstream", snap, pkg_root,
                        rounds_hero)
            print(f"{arm} identical ABBA x{rounds_ident}...", flush=True)
            ident = abba("hero_fork_identical", "hero_upstream",
                         snap, pkg_root, rounds_ident)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        report["arms"][arm] = {"hero": hero, "identical_scene": ident}
        for label, e in (("hero", hero), ("identical", ident)):
            print(f"{arm} {label}: fork {e['fork']['vmhwm_median']} "
                  f"({e['fork']['vmhwm_min']}-{e['fork']['vmhwm_max']}) vs "
                  f"upstream {e['upstream']['vmhwm_median']} "
                  f"({e['upstream']['vmhwm_min']}-"
                  f"{e['upstream']['vmhwm_max']}) MiB VmHWM "
                  f"diff {e['median_diff_mib']:+.2f} ratio {e['ratio']} "
                  f"blocks {e['blocks_fork_below']}/{e['blocks_total']} "
                  f"CI {e['bootstrap_ci95_mib']} "
                  f"speedup {e['speedup_median']}x "
                  f"(fork {e['fork']['frame_ms_median']}ms vs upstream "
                  f"{e['upstream']['frame_ms_median']}ms)", flush=True)
    report["load_average_at_end"] = [round(v, 2) for v in os.getloadavg()]
    arms = report["arms"]
    hero_ok = all(
        arms[a]["hero"]["ratio"] <= 0.98
        and arms[a]["hero"]["fork"]["vmhwm_max"]
        < arms[a]["hero"]["upstream"]["vmhwm_min"]
        and arms[a]["hero"]["speedup_median"] >= 3.0
        for a in arms)
    report["verdict"] = {
        "pass_ready": bool(hero_ok),
        "hero": {a: {"diff_mib": arms[a]["hero"]["median_diff_mib"],
                     "ratio": arms[a]["hero"]["ratio"],
                     "blocks": f"{arms[a]['hero']['blocks_fork_below']}"
                               f"/{arms[a]['hero']['blocks_total']}",
                     "ci95": arms[a]["hero"]["bootstrap_ci95_mib"],
                     "speedup_median": arms[a]["hero"]["speedup_median"]}
                 for a in arms},
        "identical_scene": {
            a: {"diff_mib": arms[a]["identical_scene"]["median_diff_mib"],
                "ratio": arms[a]["identical_scene"]["ratio"],
                "blocks": f"{arms[a]['identical_scene']['blocks_fork_below']}"
                          f"/{arms[a]['identical_scene']['blocks_total']}",
                "ci95": arms[a]["identical_scene"]["bootstrap_ci95_mib"],
                "speedup_median":
                    arms[a]["identical_scene"]["speedup_median"]}
            for a in arms},
        "limits": [
            "llvmpipe software GL; absolute VmHWM does not transfer "
            "to a real GPU/N3060, paired ABBA diffs are the result",
            "hero leg scenes differ (fork golden spec 4 items vs "
            "upstream hand-built same 4+ground; vertex counts in "
            "json) -- identical-scene leg isolates renderer/core",
            "fork pixels are not upstream-identical (wave30 root "
            "cause); sha/mean per side in json so rendering less "
            "would be visible",
            "concurrent swarm load inflates frame ms; medians and "
            "ABBA order are the guard, speedup is a floor-ish read",
        ],
    }
    out_base.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out_base) + ".json").write_text(
        json.dumps(report, indent=2) + "\n")
    lines = ["# Wave31 A20-2 retry — hero RAM+speed vs upstream", "",
             f"Upstream `{head[:12]}` · fork snapshot "
             f"`{report['fork_snapshot']['sha256'][:12]}` "
             f"({report['fork_snapshot']['files']} files) · load "
             f"{report['load_average_at_start']} -> "
             f"{report['load_average_at_end']}", "",
             "VmHWM MiB (renderer alive), fresh subprocess/run, ABBA, "
             "LP/OMP=2, hero 1280x720 shadow1024 samples2 warmup+3. "
             f"PASS bar: {report['pass_bar']}.", "",
             "| Arm / leg | Fork median (min-max) | Upstream median "
             "(min-max) | Δ | Ratio | Blocks below | CI95 Δ | "
             "Speedup med |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("precompiled", "cold"):
        for label, key in (("hero", "hero"),
                           ("identical", "identical_scene")):
            e = arms[arm][key]
            lines.append(
                f"| {arm} {label} (n={e['fork']['n']}/side) "
                f"| {e['fork']['vmhwm_median']:.2f} "
                f"({e['fork']['vmhwm_min']:.2f}-{e['fork']['vmhwm_max']:.2f}) "
                f"| {e['upstream']['vmhwm_median']:.2f} "
                f"({e['upstream']['vmhwm_min']:.2f}-"
                f"{e['upstream']['vmhwm_max']:.2f}) "
                f"| {e['median_diff_mib']:+.2f} | {e['ratio']:.4f} "
                f"| {e['blocks_fork_below']}/{e['blocks_total']} "
                f"| [{e['bootstrap_ci95_mib'][0]:+.2f}, "
                f"{e['bootstrap_ci95_mib'][1]:+.2f}] "
                f"| {e['speedup_median']}x |")
    lines += ["", f"**Verdict: {'PASS-ready' if hero_ok else 'NO'}** "
              "(strict bar above; numbers in table/json).", ""]
    Path(str(out_base) + ".md").write_text("\n".join(lines))
    print("verdict pass_ready=", hero_ok)
    print("wrote", str(out_base) + ".json/.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
