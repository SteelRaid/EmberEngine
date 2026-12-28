"""Wave36 PIXEL: would pixel_compat as the DEFAULT keep >=3x + RAM<main?

Candidate row only -- measures, does not flip anything.  Arms:
  upstream          Ashen main, git archive HEAD verbatim
  fork_default      Renderer(pixel_compat=False)  (shipped default)
  fork_compat       Renderer(pixel_compat=True)   (candidate default)

Hero leg (RAM + speed + pixel): wave28 hero verbatim (1280x720,
shadow1024, samples2, warmup + 3 timed frames, sphere shifted),
fresh subprocess per run, palindromic ABBA-generalised blocks
(U Cid Did Cgold Cgold Did Cid U) so every arm is drift-guarded
against upstream.  Cid/Did = identical hand-built scene on fork
core (isolates renderer); Cgold = fork golden-spec scene under
compat (the literal A20-2 hero scene pair).  Cold source compile
both sides (no __pycache__, PYTHONDONTWRITEBYTECODE=1): the
stricter RAM arm (wave33).  Primary RAM = VmHWM renderer-alive;
ru_maxrss + PSS alongside.

Main-render leg (speed + pixel): wave34 scenes/settings
(meridian/colonnade/mobile/courtyard sequence, 1280x720, default
shadow1536 samples4, 1 warmup + 4 timed frames/block, identical
Scene/Camera objects to every renderer), palindromic blocks
(U C D D C U) x2 rounds, in-process, one live Renderer at a time.

Frame cache OFF, named: ASHEN_FRAME_CACHE=0 in every child and in
the main-render process (no trivial frame hits; compat disables
the frame cache internally anyway).  All other ASHEN_* toggles are
cleared to shipped defaults and recorded.  Geometry/GPU/shadow
caches stay at shipped defaults for fork_default; pixel_compat
disables them internally -- that is part of the candidate cost.

GL: EGL llvmpipe both sides (/tmp is 100% full on this VM, Xvfb
socket fails; wave34 precedent).  Absolute ms/VmHWM do not
transfer to a real GPU; ABBA ratios/diffs are the result.

Flip bar (pre-registered): compat speedup median >= 3.0x vs
upstream on hero-identical AND every main-render scene, hero
VmHWM ratio < 1.0 (identical and golden), pixel-identical to
upstream, AND safe as a default.  Safety is assessed statically
in the wave36 report, not by this script: compat ignores
fork-only material features by design, so safe=False regardless;
this script only settles the speed/RAM/pixel numbers.

Run: LP_NUM_THREADS=2 OMP_NUM_THREADS=2 \\
    python3 contrib/ashen_easy/proof_wave36_pixel.py
Writes proof/wave36_pixel.json + proof/wave36_pixel.md.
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
    print("WAVE36_CHILD " + json.dumps(out))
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
                             / "proof_wave36_pixel.py"),
         "--child", mode],
        capture_output=True, text=True, env=env, timeout=600)
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("WAVE36_CHILD "):
            result = json.loads(line[len("WAVE36_CHILD "):])
    if proc.returncode != 0 or result is None:
        raise RuntimeError(f"{mode} failed rc={proc.returncode}\n"
                           f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return result


HERO_ARMS = {
    "upstream": "hero_upstream",
    "fork_compat_identical": "hero_fork_compat_identical",
    "fork_default_identical": "hero_fork_default_identical",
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
            "frame_ms_min": min(frames),
            "objects": rows[0]["objects"], "vertices": rows[0]["vertices"],
            "sha256": rows[0]["sha256"],
            "sha_all_same": len({r["sha256"] for r in rows}) == 1,
            "mean_rgb": rows[0]["mean_rgb"],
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


def main_render_leg(snap, pkg_root, rounds, scenes):
    import statistics
    os.environ.update(FRAME_CACHE)
    cleared = [k for k in list(os.environ)
               if k.startswith("ASHEN_") and k not in FRAME_CACHE]
    for key in cleared:
        del os.environ[key]
    for path in (str(pkg_root), str(snap / "Ashen Core/src"),
                 str(snap / "contrib"),
                 str(Path.home() / ".local/lib/python3.12/site-packages")):
        sys.path.insert(0, path)
    _egl_patch()
    import ashen_core as fork
    import ashen_upstream as upstream
    from ashen_core.examples import SCENES
    arms = {"upstream": (upstream, {}),
            "fork_compat": (fork, {"pixel_compat": True}),
            "fork_default": (fork, {"pixel_compat": False})}
    order = list(arms) + list(reversed(arms))  # U C D D C U
    results = {}
    for name in scenes:
        frames = [SCENES[name](2.5 + i / 24) for i in range(4)]
        samples = {arm: [] for arm in arms}
        images = {}
        round_ratios = {arm: [] for arm in arms if arm != "upstream"}
        for _ in range(rounds):
            block = {arm: [] for arm in arms}
            for arm in order:
                module, kwargs = arms[arm]
                with module.Renderer(1280, 720, **kwargs) as renderer:
                    image = renderer.render(*frames[0])  # warmup
                    for scene, camera in frames:
                        start = time.perf_counter()
                        image = renderer.render(scene, camera)
                        ms = (time.perf_counter() - start) * 1000.0
                        samples[arm].append(ms)
                        block[arm].append(ms)
                images[arm] = image
            up_frame = statistics.median(block["upstream"])
            for arm in round_ratios:
                round_ratios[arm].append(round(
                    up_frame / statistics.median(block[arm]), 3))
        entry = {"frames_per_block": len(frames), "rounds": rounds,
                 "block_order": order}
        for arm in arms:
            entry[arm] = {
                "median_ms": round(statistics.median(samples[arm]), 2),
                "min_ms": round(min(samples[arm]), 2),
                "max_ms": round(max(samples[arm]), 2),
                "n": len(samples[arm]),
            }
        import hashlib

        def pixdiff(a, b):
            import numpy as np
            d = np.abs(a.astype(np.int16) - b.astype(np.int16))
            return {"max_channel_diff": int(d.max()),
                    "pixels_differing": int((d.max(axis=2) > 0).sum()),
                    "pixels_total": int(a.shape[0] * a.shape[1]),
                    "sha256_a": hashlib.sha256(a.tobytes()).hexdigest(),
                    "sha256_b": hashlib.sha256(b.tobytes()).hexdigest()}
        for arm in round_ratios:
            entry[arm]["speedup_median"] = round(
                entry["upstream"]["median_ms"] / entry[arm]["median_ms"], 3)
            entry[arm]["speedup_min"] = round(
                entry["upstream"]["min_ms"] / entry[arm]["min_ms"], 3)
            entry[arm]["round_speedup_ratios"] = round_ratios[arm]
            entry[arm]["pixdiff_vs_upstream_last_frame"] = pixdiff(
                images["upstream"], images[arm])
        results[name] = entry
        print(f"main {name}: upstream med {entry['upstream']['median_ms']}ms | "
              f"compat med {entry['fork_compat']['median_ms']}ms "
              f"({entry['fork_compat']['speedup_median']}x) | "
              f"default med {entry['fork_default']['median_ms']}ms "
              f"({entry['fork_default']['speedup_median']}x) | "
              f"compat pixdiff max "
              f"{entry['fork_compat']['pixdiff_vs_upstream_last_frame']['max_channel_diff']}",
              flush=True)
    return {"cleared_ashen_env": cleared, "results": results}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--child"]:
        return child(argv[1])
    hero_rounds, main_rounds = 6, 2
    scenes = ["meridian", "colonnade", "mobile", "courtyard"]
    while argv:
        flag, argv = argv[0], argv[1:]
        if flag == "--hero-rounds":
            hero_rounds, argv = int(argv[0]), argv[1:]
        elif flag == "--main-rounds":
            main_rounds, argv = int(argv[0]), argv[1:]
        elif flag == "--scenes":
            scenes, argv = argv[0].split(","), argv[1:]
        else:
            raise SystemExit(f"unknown flag {flag}")
    import shutil
    import tempfile
    # /tmp is 100% full on this VM; snapshot on workspace disk.
    work = Path(tempfile.mkdtemp(prefix=".wave36-pixel-", dir=HERE))
    report = {
        "wave": 36, "leg": "PIXEL pixel_compat as default candidate",
        "frame_cache": "OFF (ASHEN_FRAME_CACHE=0 named, every arm)",
        "gl": "EGL llvmpipe both sides (/tmp full, Xvfb unusable)",
        "hero": "wave28 hero 1280x720 shadow1024 samples2 warmup+3, "
                "fresh subprocess, palindromic ABBA blocks, cold "
                "source compile both sides, VmHWM renderer-alive",
        "main_render": "wave34 scenes sequence 1280x720 shadow1536 "
                       "samples4 warmup+4/block, palindromic ABBA, "
                       "identical Scene/Camera objects",
        "load_average_at_start": [round(v, 2) for v in os.getloadavg()],
        "python": sys.version.split()[0],
        "hero_rounds": hero_rounds, "main_rounds": main_rounds,
    }
    try:
        snap, pkg_root, head = prepare(work)
        report["upstream_commit"] = head
        report["fork_snapshot"] = hash_tree(snap)
        if hero_rounds:
            report["hero_leg"] = hero_leg(snap, pkg_root, hero_rounds)
        if main_rounds:
            report["main_render_leg"] = main_render_leg(
                snap, pkg_root, main_rounds, scenes)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    report["load_average_at_end"] = [round(v, 2) for v in os.getloadavg()]
    hero = report.get("hero_leg", {})
    main_res = report.get("main_render_leg", {}).get("results", {})
    checks = {}
    if hero:
        c = hero["fork_compat_identical"]
        g = hero["fork_compat_golden"]
        checks["hero_compat_speedup_median_ge_3"] = c["speedup_median"] >= 3.0
        checks["hero_compat_vmhwm_below_upstream"] = (
            c["vmhwm_ratio_vs_upstream"] < 1.0
            and g["vmhwm_ratio_vs_upstream"] < 1.0)
        checks["hero_compat_pixel_identical"] = (
            c["pixel_identical_to_upstream"])
    if main_res:
        checks["main_compat_speedup_median_ge_3_all_scenes"] = all(
            e["fork_compat"]["speedup_median"] >= 3.0
            for e in main_res.values())
        checks["main_compat_pixel_identical_all_scenes"] = all(
            e["fork_compat"]["pixdiff_vs_upstream_last_frame"]
            ["max_channel_diff"] == 0 for e in main_res.values())
    checks["safe_as_default_static"] = False
    checks["safe_note"] = ("compat ignores fork-only material features "
                           "(maps/emissive/AO/alpha/transmission/"
                           "procedural) by design; default-on would "
                           "silently drop them for every Renderer() "
                           "caller that does not opt out")
    report["checks"] = checks
    report["flip_default"] = bool(checks) and all(
        v for k, v in checks.items() if isinstance(v, bool))
    out = HERE / "proof" / "wave36_pixel"
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Wave36 PIXEL — pixel_compat as default? (measure only)", "",
             f"Upstream `{report['upstream_commit'][:12]}` · fork snapshot "
             f"`{report['fork_snapshot']['sha256'][:12]}` "
             f"({report['fork_snapshot']['files']} files) · load "
             f"{report['load_average_at_start']} -> "
             f"{report['load_average_at_end']}",
             "", "Frame cache OFF (`ASHEN_FRAME_CACHE=0`, named, every arm). "
             "EGL llvmpipe both sides. Hero: wave28 scene/settings, fresh "
             "subprocess palindromic ABBA, cold source both sides, VmHWM "
             "renderer-alive. Main render: wave34 scenes sequence 1280x720 "
             "shadow1536 samples4, palindromic ABBA.", ""]
    if hero:
        lines += ["## Hero (n=" + str(hero["upstream"]["n"]) + "/arm)", "",
                  "| arm | VmHWM med MiB | ratio vs upstream | frame med ms "
                  "| speedup med | speedup min-frame | pixel = upstream |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for arm, e in hero.items():
            lines.append(
                f"| {arm} | {e['vmhwm_median']} | "
                f"{e.get('vmhwm_ratio_vs_upstream', 1.0)} | "
                f"{e['frame_ms_median']} | {e.get('speedup_median', 1.0)}x | "
                f"{e.get('speedup_min_frame', 1.0)}x | "
                f"{e.get('pixel_identical_to_upstream', '-')} |")
        lines.append("")
    if main_res:
        lines += ["## Main render 1280x720 sequence", "",
                  "| scene | upstream med ms | compat med ms | compat "
                  "speedup | default med ms | default speedup | compat "
                  "pixdiff max |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name, e in main_res.items():
            lines.append(
                f"| {name} | {e['upstream']['median_ms']} | "
                f"{e['fork_compat']['median_ms']} | "
                f"{e['fork_compat']['speedup_median']}x | "
                f"{e['fork_default']['median_ms']} | "
                f"{e['fork_default']['speedup_median']}x | "
                f"{e['fork_compat']['pixdiff_vs_upstream_last_frame']['max_channel_diff']} |")
        lines.append("")
    lines += [f"Checks: `{json.dumps(checks)}`", "",
              f"**Flip default: {'YES' if report['flip_default'] else 'NO'}** "
              "(bar: compat >=3x hero + every main scene, hero VmHWM < "
              "upstream, pixel-identical, safe as default).", ""]
    Path(str(out) + ".md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("wrote", str(out) + ".json/.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
