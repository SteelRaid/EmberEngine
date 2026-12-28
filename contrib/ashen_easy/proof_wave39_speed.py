"""Wave39 SPEED: courtyard sequence recheck vs Ashen main 5a0eb6f.

Wave38: courtyard sequence 2.586x median (below 3x), same-frame
4.833x on confirm, min >3x everywhere. Courtyard's builder ignores
time, so sequence frames are identical content in fresh objects;
fork frame times are bimodal (~25-35 ms vs ~80-90 ms on llvmpipe),
which makes the median a coin-flip statistic. This proof reruns
ABBA (benchmark_abba.block, fresh Renderer per block, 1 warmup +
5 timed frames) for courtyard sequence + same-frame and spot
colonnade/mobile sequence, reporting mean AND median AND min AND
p25 with every raw sample kept, so the bimodality is visible.

Frame cache is OFF (ASHEN_FRAME_CACHE=0) for both arms: no
whole-frame memo is counted as render speed. Geometry/GPU/shadow
caches are at shipped defaults; fork stats (frame_hits must be 0)
are recorded. Run under Xvfb (Mesa llvmpipe, same rasteriser both
arms) with moderngl importable:

    PYTHONPATH=~/workspace/.w26gaps/pylibs xvfb-run -a \
        python3 contrib/ashen_easy/proof_wave39_speed.py [--rounds N]
"""
from __future__ import annotations
import argparse, json, os, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "Ashen Core/src"))
os.environ["ASHEN_FRAME_CACHE"] = "0"
import benchmark_abba  # noqa: E402
import ashen_core as fork  # noqa: E402
from ashen_core.examples import SCENES  # noqa: E402


def summarise(samples):
    ordered = sorted(samples)
    return {"mean_ms": round(statistics.mean(samples), 2),
            "median_ms": round(statistics.median(samples), 2),
            "p25_ms": round(ordered[len(ordered) // 4], 2),
            "min_ms": round(min(samples), 2),
            "max_ms": round(max(samples), 2),
            "n": len(samples),
            "samples_ms": [round(s, 2) for s in samples]}


def abba(upstream, frames, rounds):
    samples = {"upstream": [], "fork": []}
    stats = device = None
    for _ in range(rounds):
        for name, module in (("upstream", upstream), ("fork", fork),
                             ("fork", fork), ("upstream", upstream)):
            block_samples, _image, block_stats, device = \
                benchmark_abba.block(module, 1280, 720, frames)
            samples[name].extend(block_samples)
            if name == "fork":
                stats = block_stats
    up, fk = summarise(samples["upstream"]), summarise(samples["fork"])
    return {"upstream": up, "fork": fk, "device": device,
            "fork_stats_last_block": stats,
            "speedup_mean": round(up["mean_ms"] / fk["mean_ms"], 3),
            "speedup_median": round(up["median_ms"] / fk["median_ms"], 3),
            "speedup_min": round(up["min_ms"] / fk["min_ms"], 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", default=str(HERE / "proof" /
                                         "wave39_speed.json"))
    args = ap.parse_args()
    upstream = benchmark_abba.load_upstream()
    report = {"wave": "wave39 courtyard sequence recheck",
              "upstream_commit": "5a0eb6f", "width": 1280, "height": 720,
              "frames_per_block": 5, "rounds": args.rounds,
              "frame_cache": "OFF (ASHEN_FRAME_CACHE=0, both arms; "
                             "no whole-frame memo counted)",
              "method": "ABBA blocks, fresh Renderer per block, "
                        "1 warmup + 5 timed, identical fork-built "
                        "Scene/Camera to both renderers, Xvfb "
                        "llvmpipe, geometry/GPU/shadow caches at "
                        "shipped defaults",
              "load_average_at_start": os.getloadavg(), "results": {}}
    legs = [("courtyard sequence",
             [SCENES["courtyard"](2.5 + i / 24) for i in range(5)]),
            ("courtyard same-frame", [SCENES["courtyard"](2.5)] * 5),
            ("colonnade sequence",
             [SCENES["colonnade"](2.5 + i / 24) for i in range(5)]),
            ("mobile sequence",
             [SCENES["mobile"](2.5 + i / 24) for i in range(5)])]
    for label, frames in legs:
        result = abba(upstream, frames, args.rounds)
        report["results"][label] = result
        print(f"{label}: upstream mean {result['upstream']['mean_ms']:.1f} "
              f"med {result['upstream']['median_ms']:.1f} "
              f"min {result['upstream']['min_ms']:.1f} ms | fork mean "
              f"{result['fork']['mean_ms']:.1f} med "
              f"{result['fork']['median_ms']:.1f} min "
              f"{result['fork']['min_ms']:.1f} ms | "
              f"{result['speedup_mean']:.3f}x mean "
              f"{result['speedup_median']:.3f}x median "
              f"{result['speedup_min']:.3f}x min "
              f"load={os.getloadavg()}", flush=True)
    report["load_average_at_end"] = os.getloadavg()
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("JSON:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
