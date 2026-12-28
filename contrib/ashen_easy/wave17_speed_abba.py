"""Wave17 fork-only ABBA: mobile/courtyard render-speed margin.

Arms (same fork code, env toggles only -- no upstream extraction):
* ``off``  -- ASHEN_FRAME_CACHE=0, ASHEN_LIT_FASTPATH=0 (wave16 path)
* ``lit``  -- frame cache off, exact fully-lit shadow early-out on
* ``full`` -- both on (whole-frame memo for identical frames)

Blocks run ABCCBA per round (off, lit, full, full, lit, off), one
Renderer at a time (interleaved live llvmpipe contexts corrupt each
other), 1 warmup frame then timed frames. ``sequence`` renders
frame_scene(2.5 + i/24); ``same-frame`` repeats one frame. Note
courtyard's builder ignores time, so its sequence is one identical
frame repeated -- the ``full`` arm there measures the frame memo,
and the ``lit`` arm is the underlying shading cost. Mobile's
sequence moves rings+camera, so the memo never hits there.

Pixel check: last frame of each arm must be byte-identical
(sha256) to ``off``; any diff is reported, not hidden.

The unconditional CPU fixes (per-column bounds instead of
axis=0 reductions, per-column changed mask) are in all arms;
``cpu_micro`` measures old-vs-new expressions directly and
asserts exact equality of results.

Contention: other agents on this VM inflate medians several-fold.
Mins/p25 and the symmetric block order are the guard; do not
quote a >=3x claim from a contended run.

Usage:
    LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 xvfb-run -a \
        python3 contrib/ashen_easy/wave17_speed_abba.py \
        --json /tmp/wave17_speed.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARMS = {
    "off": {"ASHEN_FRAME_CACHE": "0", "ASHEN_LIT_FASTPATH": "0"},
    "lit": {"ASHEN_FRAME_CACHE": "0", "ASHEN_LIT_FASTPATH": "1"},
    "full": {"ASHEN_FRAME_CACHE": "1", "ASHEN_LIT_FASTPATH": "1"},
}
ORDER = ("off", "lit", "full", "full", "lit", "off")


def cpu_micro(repeats=100):
    """Old vs new CPU expressions, exact-equality asserted."""
    rng = np.random.default_rng(17)
    casters = rng.random((18444, 3), dtype=np.float32)
    vuv = rng.random((34560, 2))
    prev = casters.copy()
    prev[::100] += 1

    def col_bounds(a):
        cols = [a[:, i] for i in range(a.shape[1])]
        return (np.array([c.min() for c in cols]),
                np.array([c.max() for c in cols]))

    cases = {
        "caster_bounds_18444x3": (
            lambda: (casters.min(axis=0), casters.max(axis=0)),
            lambda: col_bounds(casters)),
        "region_bounds_34560x2": (
            lambda: (vuv.min(axis=0), vuv.max(axis=0)),
            lambda: col_bounds(vuv)),
        "changed_mask_18444x3": (
            lambda: np.any(casters != prev, axis=1),
            lambda: (casters[:, 0] != prev[:, 0])
                    | (casters[:, 1] != prev[:, 1])
                    | (casters[:, 2] != prev[:, 2])),
    }
    out = {}
    for name, (old, new) in cases.items():
        ref, got = old(), new()
        if isinstance(ref, tuple):
            assert all(np.array_equal(a, b) for a, b in zip(ref, got)), name
        else:
            assert np.array_equal(ref, got), name
        entry = {"exact_equal": True}
        for label, fn in (("old", old), ("new", new)):
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                fn()
                samples.append((time.perf_counter() - start) * 1000.0)
            entry[label + "_median_ms"] = round(
                statistics.median(samples), 3)
            entry[label + "_min_ms"] = round(min(samples), 3)
        entry["speedup_median"] = round(
            entry["old_median_ms"] / entry["new_median_ms"], 2)
        out[name] = entry
    return out


def block(ashen_core, arm, width, height, frames, warmup):
    os.environ.update(ARMS[arm])
    with ashen_core.Renderer(width, height) as renderer:
        # Warmup is a distinct frame (t=2.5-1/24), never a timed
        # frame, so the frame memo cannot hit on mobile sequence
        # merely because warmup repeated frame 0. Courtyard is
        # time-invariant, so it still hits -- that is the point.
        image = renderer.render(*warmup)
        samples = []
        for scene, camera in frames:
            start = time.perf_counter()
            image = renderer.render(scene, camera)
            samples.append((time.perf_counter() - start) * 1000.0)
        stats = renderer.stats
    return samples, image, stats


def stats_of(samples):
    ordered = sorted(samples)
    return {"median_ms": round(statistics.median(samples), 2),
            "min_ms": round(min(samples), 2),
            "p25_ms": round(ordered[len(ordered) // 4], 2),
            "max_ms": round(max(samples), 2), "n": len(samples)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default="mobile,courtyard")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--json", default=None)
    parser.add_argument("--skip-cpu-micro", action="store_true")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT / "Ashen Core/src"))
    import ashen_core
    from ashen_core.examples import SCENES

    report = {"width": args.width, "height": args.height,
              "frames_per_block": args.frames, "rounds": args.rounds,
              "order": list(ORDER),
              "loadavg_start": list(os.getloadavg()),
              "results": {}}
    if not args.skip_cpu_micro:
        report["cpu_micro"] = cpu_micro()
        for name, e in report["cpu_micro"].items():
            print(f"cpu {name}: old med {e['old_median_ms']} ms | "
                  f"new med {e['new_median_ms']} ms | "
                  f"{e['speedup_median']}x | exact={e['exact_equal']}")
    for name in args.scenes.split(","):
        sequence = [SCENES[name](2.5 + i / 24)
                    for i in range(args.frames)]
        same = [SCENES[name](2.5)] * args.frames
        for label, frames in (("sequence", sequence),
                              ("same-frame", same)):
            samples = {arm: [] for arm in ARMS}
            images, arm_stats = {}, {}
            for _ in range(args.rounds):
                for arm in ORDER:
                    got, image, stats = block(
                        ashen_core, arm, args.width, args.height, frames,
                        SCENES[name](2.5 - 1 / 24))
                    samples[arm].extend(got)
                    images[arm] = image
                    arm_stats[arm] = stats
            result = {arm: stats_of(samples[arm]) for arm in ARMS}
            hashes = {arm: hashlib.sha256(
                np.ascontiguousarray(images[arm]).tobytes()).hexdigest()
                for arm in ARMS}
            result["sha256"] = hashes
            result["pixel_identical_vs_off"] = {
                arm: hashes[arm] == hashes["off"] for arm in ARMS}
            if not all(result["pixel_identical_vs_off"].values()):
                diff = np.abs(images["off"].astype(int)
                              - images["full"].astype(int))
                result["pixel_diff_full_vs_off"] = {
                    "max_channel": int(diff.max()),
                    "pixels_differing": int((diff.max(axis=2) > 0).sum())}
            for arm in ("lit", "full"):
                result[arm + "_speedup_vs_off"] = {
                    "median": round(result["off"]["median_ms"]
                                    / result[arm]["median_ms"], 3),
                    "min": round(result["off"]["min_ms"]
                                 / result[arm]["min_ms"], 3),
                    "p25": round(result["off"]["p25_ms"]
                                 / result[arm]["p25_ms"], 3)}
            result["stats_last_block"] = arm_stats
            report["results"][f"{name} {label}"] = result
            print(f"{name} {label} {args.width}x{args.height}: " + " | ".join(
                f"{arm} med {result[arm]['median_ms']:.1f} "
                f"min {result[arm]['min_ms']:.1f} "
                f"p25 {result[arm]['p25_ms']:.1f}" for arm in ARMS)
                + f" | lit {result['lit_speedup_vs_off']['median']:.2f}x med "
                  f"{result['lit_speedup_vs_off']['min']:.2f}x min"
                + f" | full {result['full_speedup_vs_off']['median']:.2f}x med "
                  f"{result['full_speedup_vs_off']['min']:.2f}x min"
                + f" | pixel_identical={result['pixel_identical_vs_off']}")
    report["loadavg_end"] = list(os.getloadavg())
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
