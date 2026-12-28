"""ABBA render benchmark: fork vs upstream Ashen (git HEAD), same scene/res.

Method (important on this VM):
* Upstream is extracted from ``git archive HEAD`` into a temp dir and
  imported as ``ashen_upstream`` (only the importlib.resources package
  name is patched; shaders/code are upstream verbatim). The identical
  Scene/Camera objects are fed to both renderers.
* Blocks alternate A B B A. Only one Renderer exists at a time:
  interleaving two live moderngl standalone contexts corrupts the
  first context's image on Mesa, so per-frame interleaving of two
  renderers is invalid here. Each block: 1 warmup frame (shader
  compile, first upload/shadow draw) then timed frames.
* ``sequence`` renders frame_scene(2.5 + i/24) like render_sequence
  (scene rebuilt per frame, camera moves); ``same-frame`` repeats one
  frame. Report median/min ms and pixel diff of the last frames.
* Software GL (llvmpipe): set LP_NUM_THREADS=2. Absolute ms do not
  transfer to a real GPU; ratios and pixel diffs are the result.
  Other agents/processes on the box inflate medians; mins and the
  ABBA order are the guard.

Usage:
    LP_NUM_THREADS=2 PYTHONPATH="Ashen Core/src" xvfb-run -a \
        python contrib/ashen_easy/benchmark_abba.py --json /tmp/abba.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_upstream():
    """Extract upstream ashen_core from git HEAD as ashen_upstream.

    If moderngl is not installed, a stub module is registered first:
    importing the package pulls in renderer.py, but the geometry /
    packing / scene-load paths benchmarked without a GL context never
    call into moderngl. Render benchmarks still need the real thing.
    """
    try:
        import moderngl  # noqa: F401
    except ImportError:
        import types
        sys.modules.setdefault("moderngl", types.ModuleType("moderngl"))
    tmp = Path(tempfile.mkdtemp(prefix="ashen-upstream-"))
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
    sys.path.insert(0, str(pkg_root))
    import ashen_upstream
    return ashen_upstream


def block(module, width, height, frames):
    with module.Renderer(width, height) as renderer:
        image = renderer.render(*frames[0])  # warmup, untimed
        samples = []
        for scene, camera in frames:
            start = time.perf_counter()
            image = renderer.render(scene, camera)
            samples.append((time.perf_counter() - start) * 1000.0)
        stats = getattr(renderer, "stats", None)
        device = renderer.device
    return samples, image, stats, device


def abba(upstream, fork, width, height, frames, rounds):
    samples = {"upstream": [], "fork": []}
    images, stats, device = {}, None, None
    for _ in range(rounds):
        for name, module in (("upstream", upstream), ("fork", fork),
                             ("fork", fork), ("upstream", upstream)):
            block_samples, image, block_stats, device = block(
                module, width, height, frames)
            samples[name].extend(block_samples)
            images[name] = image
            if name == "fork":
                stats = block_stats
    try:
        from ashen_easy.benchmark import pixel_diff
    except ImportError:  # run as a loose script inside ashen_easy/
        from benchmark import pixel_diff  # type: ignore
    pdiff = pixel_diff(images["upstream"], images["fork"])
    result = {"device": device, "fork_stats_last_block": stats,
              "pixel_identical": pdiff["identical"],
              "pixel_diff": {
                  "identical": pdiff["identical"],
                  "max_channel": pdiff["max_channel_diff"],
                  "mean_abs_diff": pdiff["mean_abs_diff"],
                  "pixels_differing": pdiff["pixels_differing"],
                  "pixels_total": pdiff["pixels_total"],
                  "sha256_upstream": pdiff["sha256_a"],
                  "sha256_fork": pdiff["sha256_b"]}}
    for name in samples:
        ordered = sorted(samples[name])
        result[name] = {
            "median_ms": round(statistics.median(samples[name]), 2),
            "min_ms": round(min(samples[name]), 2),
            "max_ms": round(max(samples[name]), 2),
            "p25_ms": round(ordered[len(ordered) // 4], 2),
            "n": len(samples[name])}
    result["speedup_median"] = round(
        result["upstream"]["median_ms"] / result["fork"]["median_ms"], 3)
    result["speedup_min"] = round(
        result["upstream"]["min_ms"] / result["fork"]["min_ms"], 3)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default="meridian,colonnade,mobile,courtyard")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT / "Ashen Core/src"))
    import ashen_core as fork
    from ashen_core.examples import SCENES
    upstream = load_upstream()

    report = {"width": args.width, "height": args.height,
              "frames_per_block": args.frames, "rounds": args.rounds,
              "results": {}}
    for name in args.scenes.split(","):
        sequence = [SCENES[name](2.5 + i / 24) for i in range(args.frames)]
        same = [SCENES[name](2.5)] * args.frames
        for label, frames in (("sequence", sequence), ("same-frame", same)):
            result = abba(upstream, fork, args.width, args.height,
                          frames, args.rounds)
            report["results"][f"{name} {label}"] = result
            print(f"{name} {label} {args.width}x{args.height}: "
                  f"upstream med {result['upstream']['median_ms']:.1f} "
                  f"min {result['upstream']['min_ms']:.1f} "
                  f"max {result['upstream']['max_ms']:.1f} ms | "
                  f"fork med {result['fork']['median_ms']:.1f} "
                  f"min {result['fork']['min_ms']:.1f} "
                  f"max {result['fork']['max_ms']:.1f} ms | "
                  f"{result['speedup_median']:.2f}x median "
                  f"{result['speedup_min']:.2f}x min | "
                  f"pixel_identical={result['pixel_identical']} "
                  f"pixdiff max {result['pixel_diff']['max_channel']} "
                  f"n {result['pixel_diff']['pixels_differing']}/"
                  f"{result['pixel_diff']['pixels_total']}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
