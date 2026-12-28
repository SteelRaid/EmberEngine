"""Wave33 A20 RAM: cold hero ratio <= 0.98 vs upstream, repeatable.

Context: wave32 A20-2 strict NO -- precompiled hero ratio 0.9679
(189.41 vs 195.69 MiB VmHWM) but cold (source-compile both sides)
0.9846 > 0.98 bar.  Diagnosis: the hero child creates the Renderer
first, then ``from ashen_easy import make_scene`` cold-compiles
golden.py (44 KB) + scene_easy.py (88 KB) + cli_easy.py (47 KB) on
top of the live renderer; that compile transient is the VmHWM peak
(cold-vs-precompiled fork delta +4.17 MiB vs upstream +0.91).

Fix (no feature removed, exact code moved): hero-path modules split
into lazy siblings re-exported via PEP 562 __getattr__ --
scene_film.py + scene_units.py + scene_builder_extra.py (EasyScene
convenience methods, preset_scene, render_png) out of scene_easy.py,
golden_extra.py out of golden.py, cli_extra.py out of cli_easy.py.
make_scene now compiles golden 22.7 KB + scene_easy 48.6 KB +
cli_easy 30.4 KB; film/units/builder/help/preview/video/CLI
compile only on first use.

Method: proof_wave31_a20_2 prepare/abba verbatim (fork snapshot+
hash, upstream git archive HEAD, fresh subprocess/run, ABBA blocks,
VmHWM renderer-alive primary + ru_maxrss, LP/OMP=2, hero 1280x720
shadow1024 samples2 warmup+3, identical-scene leg alongside).
Two bytecode arms: precompiled both sides, cold source both sides.
Pre-change baseline this session (same script, hero x6): cold hero
fork 193.31 vs upstream 196.70 MiB, ratio 0.9828; precompiled
190.54 vs 197.03, ratio 0.9671.

Bar for this leg: cold hero median VmHWM ratio <= 0.98 (and report
precompiled + identical + RSS ratios honestly either way).

Run: python3 contrib/ashen_easy/proof_wave33_ram.py
     [--rounds-hero 8] [--rounds-ident 4]
Writes proof/wave33_ram.json + proof/wave33_ram.md.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from proof_wave31_a20_2 import abba, hash_tree, prepare  # noqa: E402

BASELINE = {
    "note": "same harness, pre-split tree, hero ABBA x6, this session",
    "cold_hero": {"fork_median": 193.31, "upstream_median": 196.70,
                  "ratio": 0.9828},
    "precompiled_hero": {"fork_median": 190.54,
                         "upstream_median": 197.03, "ratio": 0.9671},
    "wave32_context": {"cold_hero_ratio": 0.9846,
                       "precompiled_hero_ratio": 0.9679},
}


def main():
    rounds_hero, rounds_ident = 8, 4
    argv = sys.argv[1:]
    while argv:
        flag, argv = argv[0], argv[1:]
        if flag == "--rounds-hero":
            rounds_hero, argv = int(argv[0]), argv[1:]
        elif flag == "--rounds-ident":
            rounds_ident, argv = int(argv[0]), argv[1:]
        else:
            raise SystemExit(f"unknown flag {flag}")
    report = {
        "wave": 33, "leg": "A20 RAM cold-import lazy split",
        "method": "proof_wave31_a20_2 harness verbatim: fresh "
                  "subprocess/run, ABBA blocks, VmHWM (renderer "
                  "alive) primary + ru_maxrss, LP/OMP=2, hero "
                  "1280x720 shadow1024 samples2 warmup+3, fork "
                  "snapshotted+hashed, upstream git archive HEAD",
        "bar": "cold hero median VmHWM ratio <= 0.98",
        "baseline_pre_split": BASELINE,
        "module_sizes_bytes": {
            name: (HERE / name).stat().st_size for name in (
                "golden.py", "golden_extra.py", "scene_easy.py",
                "scene_film.py", "scene_units.py",
                "scene_builder_extra.py", "cli_easy.py",
                "cli_extra.py")},
        "load_average_at_start": [round(v, 2) for v in os.getloadavg()],
        "python": sys.version.split()[0],
        "rounds": {"hero": rounds_hero, "identical": rounds_ident},
        "arms": {},
    }
    for arm in ("precompiled", "cold"):
        # /tmp is a 512M tmpfs shared with the swarm; snapshot on disk.
        tmp_root = HERE / ".wave33_tmp"
        tmp_root.mkdir(exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"wave33-ram-{arm}-",
                                     dir=tmp_root))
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
                  f"vs upstream {e['upstream']['vmhwm_median']} MiB "
                  f"VmHWM ratio {e['ratio']} blocks "
                  f"{e['blocks_fork_below']}/{e['blocks_total']}",
                  flush=True)
    report["load_average_at_end"] = [round(v, 2)
                                     for v in os.getloadavg()]
    arms = report["arms"]
    verdict = {}
    for arm in arms:
        for leg in ("hero", "identical_scene"):
            e = arms[arm][leg]
            verdict[f"{arm}_{leg}"] = {
                "fork_vmhwm_median": e["fork"]["vmhwm_median"],
                "upstream_vmhwm_median": e["upstream"]["vmhwm_median"],
                "diff_mib": e["median_diff_mib"], "ratio": e["ratio"],
                "fork_rss_median": e["fork"]["rss_median"],
                "upstream_rss_median": e["upstream"]["rss_median"],
                "rss_ratio": round(e["fork"]["rss_median"]
                                   / e["upstream"]["rss_median"], 4),
                "blocks_fork_below":
                    f"{e['blocks_fork_below']}/{e['blocks_total']}",
                "ci95_diff_mib": e["bootstrap_ci95_mib"],
                "fork_max_below_upstream_min":
                    e["fork"]["vmhwm_max"] < e["upstream"]["vmhwm_min"],
                "speedup_median": e["speedup_median"],
            }
    verdict["cold_hero_ratio_le_0.98"] = (
        verdict["cold_hero"]["ratio"] <= 0.98)
    verdict["limits"] = [
        "llvmpipe software GL; absolute VmHWM does not transfer to "
        "a real GPU/N3060, paired ABBA diffs are the result",
        "hero leg scenes differ (fork golden spec vs upstream "
        "hand-built); identical-scene leg isolates renderer/core",
        "concurrent swarm load inflates frame ms / speedup; RAM "
        "medians + ABBA blocks are the guard",
        "RAM reduction is last overall: this leg only moves the "
        "cold-compile peak; retained code when every lazy sibling "
        "is loaded is unchanged (no feature removed)",
    ]
    report["verdict"] = verdict
    out = HERE / "proof" / "wave33_ram"
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".json").write_text(json.dumps(report, indent=2)
                                        + "\n")
    lines = ["# Wave33 A20 RAM — cold-import lazy split", "",
             f"Upstream `{head[:12]}` · fork snapshot "
             f"`{report['fork_snapshot']['sha256'][:12]}` "
             f"({report['fork_snapshot']['files']} files) · load "
             f"{report['load_average_at_start']} -> "
             f"{report['load_average_at_end']}", "",
             "VmHWM MiB (renderer alive), fresh subprocess/run, ABBA, "
             "LP/OMP=2, hero 1280x720 shadow1024 samples2 warmup+3. "
             f"Bar: {report['bar']}. Baseline pre-split cold hero "
             "193.31 vs 196.70 ratio 0.9828 (wave32: 0.9846).", "",
             "| Arm / leg | Fork median (min-max) | Upstream median "
             "(min-max) | Δ | VmHWM ratio | RSS ratio | Blocks below "
             "| CI95 Δ | Speedup med |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("precompiled", "cold"):
        for label, key in (("hero", "hero"),
                           ("identical", "identical_scene")):
            e, v = arms[arm][key], verdict[f"{arm}_{key}"]
            lines.append(
                f"| {arm} {label} (n={e['fork']['n']}/side) "
                f"| {e['fork']['vmhwm_median']:.2f} "
                f"({e['fork']['vmhwm_min']:.2f}-{e['fork']['vmhwm_max']:.2f}) "
                f"| {e['upstream']['vmhwm_median']:.2f} "
                f"({e['upstream']['vmhwm_min']:.2f}-"
                f"{e['upstream']['vmhwm_max']:.2f}) "
                f"| {e['median_diff_mib']:+.2f} | {e['ratio']:.4f} "
                f"| {v['rss_ratio']:.4f} "
                f"| {e['blocks_fork_below']}/{e['blocks_total']} "
                f"| [{e['bootstrap_ci95_mib'][0]:+.2f}, "
                f"{e['bootstrap_ci95_mib'][1]:+.2f}] "
                f"| {e['speedup_median']}x |")
    lines += ["",
              f"**Cold hero ratio <= 0.98: "
              f"{'YES' if verdict['cold_hero_ratio_le_0.98'] else 'NO'}**"
              f" ({verdict['cold_hero']['ratio']}). "
              "Limits: " + "; ".join(verdict["limits"]) + ".", ""]
    Path(str(out) + ".md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("wrote", str(out) + ".json/.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
