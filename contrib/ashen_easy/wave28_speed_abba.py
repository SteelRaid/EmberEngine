"""Wave28 SPEED re-proof: main render ABBA, fork (working tree) vs
upstream Ashen (git HEAD 5a0eb6f, extracted verbatim by
benchmark_abba.load_upstream), same scenes/res as wave15/16/26:
meridian/colonnade/mobile/courtyard, sequence + same-frame,
1280x720, 5 frames/block, 3 ABBA rounds, 1 warmup/block, LP=1.

Cache state is an explicit argument, named in the output JSON:
  --cache all-off       ASHEN_GEOMETRY/GPU/SHADOW/FRAME_CACHE=0
                        (strictest; upstream has no such caches)
  --cache frame-off     geometry/GPU/shadow at shipped defaults,
                        ASHEN_FRAME_CACHE=0 only (no trivial frame
                        hits claimed as render speed)
Full cache-on is never a reported mode.

Usage (from repo root):
  LP_NUM_THREADS=1 PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:"Ashen Core/src":contrib/ashen_easy \
    xvfb-run -a python3 contrib/ashen_easy/wave28_speed_abba.py --cache all-off
Writes proof/wave28_speed_render[_framecache_off].json.
Exit 1 if any scene/mode median < 3x (reported, not hidden).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "Ashen Core/src"))

CACHE_ENV = ("ASHEN_GEOMETRY_CACHE", "ASHEN_GPU_CACHE",
             "ASHEN_SHADOW_CACHE", "ASHEN_FRAME_CACHE")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", choices=("all-off", "frame-off"),
                        required=True)
    parser.add_argument("--resume", action="store_true",
                        help="keep results already in the output JSON "
                             "(e.g. after the Xvfb display died) and "
                             "only run the missing scene/modes; each "
                             "result carries its own load average")
    args = parser.parse_args(argv)

    if args.cache == "all-off":
        for name in CACHE_ENV:
            os.environ[name] = "0"
        cache_desc = ("fork geometry/GPU/shadow/frame caches ALL OFF "
                      "(env below); upstream has none")
        suffix = ""
    else:
        for name in CACHE_ENV:
            os.environ.pop(name, None)
        os.environ["ASHEN_FRAME_CACHE"] = "0"
        cache_desc = ("geometry/GPU/shadow caches at shipped defaults, "
                      "frame cache OFF (no trivial frame hits claimed)")
        suffix = "_framecache_off"

    import benchmark_abba
    import ashen_core as fork
    from ashen_core.examples import SCENES
    upstream = benchmark_abba.load_upstream()

    width, height, frames, rounds = 1280, 720, 5, 3
    report = {
        "wave": "wave28 main render ABBA re-proof, current tree, all scenes",
        "upstream_commit": "5a0eb6f (git HEAD, extracted verbatim)",
        "fork": "working tree (uncommitted changes on top of HEAD)",
        "width": width, "height": height,
        "frames_per_block": frames, "rounds": rounds,
        "cache_state": args.cache,
        "cache_env": {name: os.environ.get(name) for name in CACHE_ENV},
        "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        "method": ("ABBA blocks (upstream,fork,fork,upstream) x3 rounds, "
                   "1 warmup frame per block, median/min ms; identical "
                   "fork-built Scene/Camera objects fed to both "
                   "renderers; software GL llvmpipe, ratios are the "
                   "result; " + cache_desc),
        "started_unix": time.time(),
        "load_average_at_start": os.getloadavg(),
        "results": {},
    }
    out = HERE / "proof" / f"wave28_speed_render{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    if args.resume and out.exists():
        prior = json.loads(out.read_text())
        assert prior["cache_state"] == args.cache, prior["cache_state"]
        report["results"] = prior["results"]
        report["resumed_from_started_unix"] = prior.get("started_unix")
        print(f"resume: keeping {sorted(report['results'])}", flush=True)

    def flush():
        report["scenes_below_3x_median"] = [
            key for key, res in report["results"].items()
            if res["speedup_median"] < 3.0]
        report["load_average_at_last_write"] = os.getloadavg()
        out.write_text(json.dumps(report, indent=2))

    for name in ("meridian", "colonnade", "mobile", "courtyard"):
        sequence = [SCENES[name](2.5 + i / 24) for i in range(frames)]
        same = [SCENES[name](2.5)] * frames
        for label, frame_list in (("sequence", sequence),
                                  ("same-frame", same)):
            if f"{name} {label}" in report["results"]:
                continue
            result = benchmark_abba.abba(upstream, fork, width, height,
                                         frame_list, rounds)
            result["load_average_at_result"] = os.getloadavg()
            result["finished_unix"] = time.time()
            report["results"][f"{name} {label}"] = result
            flush()  # incremental: a dead display must not lose cells
            print(f"{name} {label} {width}x{height} cache={args.cache}: "
                  f"upstream med {result['upstream']['median_ms']:.1f} "
                  f"min {result['upstream']['min_ms']:.1f} ms | "
                  f"fork med {result['fork']['median_ms']:.1f} "
                  f"min {result['fork']['min_ms']:.1f} ms | "
                  f"{result['speedup_median']:.2f}x median "
                  f"{result['speedup_min']:.2f}x min | pixdiff max "
                  f"{result['pixel_diff']['max_channel']} n "
                  f"{result['pixel_diff']['pixels_differing']}/"
                  f"{result['pixel_diff']['pixels_total']}", flush=True)
    report["load_average_at_end"] = os.getloadavg()
    report["finished_unix"] = time.time()
    flush()
    below = report["scenes_below_3x_median"]
    print("below 3x median:", below or "none")
    print("JSON:", out)
    return 1 if below else 0


if __name__ == "__main__":
    raise SystemExit(main())
