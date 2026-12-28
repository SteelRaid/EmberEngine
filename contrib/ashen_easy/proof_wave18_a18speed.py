"""Wave18 A18 proof: 4K60 pipeline speed, interleaved profiles.

Same wave16 scene/camera sweep, native 3840x2160, 60 fps container.
Profiles rotate order each round (contention on this VM inflates
absolute ms; interleaving + medians/mins are the guard):

  quality_wave16  s4 medium  serial   (wave16 path)
  exact_async     s4 medium  async    (overlap only, same encode)
  balanced        s4 veryfast async   (MSAA kept, cheaper encode)
  fast            s1 veryfast async   (stated quality tradeoffs)

Outputs proof/wave18_a18speed_{quality,exact,fast}_3840x2160_60.mp4
(last round), wave18_a18speed_contact.png, wave18_a18speed.json
with per-round wall/render ms, PSNR fast-vs-quality and
exact-vs-quality (decoded), file sizes, loadavg, and the honest
realtime-gap verdict. Realtime 4K60 is NOT claimed.

Run: LP_NUM_THREADS=2 xvfb-run -a /tmp/ashen-venv/bin/python \
        proof_wave18_a18speed.py [--frames 12] [--rounds 3]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # contrib/
from ashen_easy.wave18_a18speed import (  # noqa: E402
    wave18_profiles, wave18_psnr, wave18_sequence, wave18_verdict)

OUT = Path(__file__).resolve().parent / "proof"
NAMES = {"quality_wave16": "quality", "exact_async": "exact",
         "balanced": "balanced", "fast": "fast"}


def contact_sheet(quality_mp4, fast_mp4, out):
    from PIL import Image
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for label, mp4 in (("quality", quality_mp4), ("fast", fast_mp4)):
            thumbs = []
            for i, t in enumerate((0.0, 0.1)):
                frame = Path(td) / f"{label}{i}.png"
                subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                     "-ss", str(t), "-i", str(mp4), "-frames:v", "1",
                     "-vf", "scale=480:270", str(frame)],
                    check=True, capture_output=True, text=True)
                with Image.open(frame) as img:
                    thumbs.append(img.convert("RGB"))
            rows.append(thumbs)
    sheet = Image.new("RGB", (960, 540), (16, 16, 20))
    for r, thumbs in enumerate(rows):
        for c, thumb in enumerate(thumbs):
            sheet.paste(thumb, (c * 480, r * 270))
    sheet.save(out)
    return {"contact": str(out), "size": list(sheet.size),
            "rows": ["quality_wave16 s4 medium serial",
                     "fast s1 veryfast async"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    profiles = list(NAMES)
    report = {"wave": "wave18_a18speed", "width": 3840, "height": 2160,
              "fps": 60, "frames_per_run": args.frames,
              "rounds": args.rounds,
              "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
              "loadavg_start": list(os.getloadavg()),
              "profiles": wave18_profiles(), "runs": []}
    t0 = time.perf_counter()
    for round_ in range(args.rounds):
        order = profiles[round_:] + profiles[:round_]  # rotate
        for profile in order:
            out = OUT / f"wave18_a18speed_{NAMES[profile]}_3840x2160_60.mp4"
            r = wave18_sequence(profile, out=out, frames=args.frames)
            r["round"] = round_
            report["runs"].append(r)
            print(f"r{round_} {profile}: wall {r['wall_ms_per_frame']} ms/f "
                  f"render med {r['render_ms_median']} min "
                  f"{r['render_ms_min']} bytes {r['file_bytes']} "
                  f"probe {r['probe']['width']}x{r['probe']['height']}@"
                  f"{r['probe']['fps']} n={r['probe']['nb_frames']}",
                  flush=True)
    summary = {}
    for profile in profiles:
        runs = [r for r in report["runs"] if r["profile"] == profile]
        wall = [r["wall_ms_per_frame"] for r in runs]
        summary[profile] = {
            "wall_ms_per_frame_runs": wall,
            "wall_ms_median": round(statistics.median(wall), 1),
            "wall_ms_min": round(min(wall), 1),
            "render_ms_median_runs": [r["render_ms_median"] for r in runs],
            "file_bytes_last": runs[-1]["file_bytes"],
            "verdict": wave18_verdict(statistics.median(wall)),
        }
    base = summary["quality_wave16"]["wall_ms_median"]
    for profile in profiles:
        summary[profile]["wall_speedup_vs_quality_median"] = round(
            base / summary[profile]["wall_ms_median"], 3)
    report["summary"] = summary
    quality = OUT / "wave18_a18speed_quality_3840x2160_60.mp4"
    report["psnr_exact_vs_quality"] = wave18_psnr(
        quality, OUT / "wave18_a18speed_exact_3840x2160_60.mp4")
    report["psnr_balanced_vs_quality"] = wave18_psnr(
        quality, OUT / "wave18_a18speed_balanced_3840x2160_60.mp4")
    report["psnr_fast_vs_quality"] = wave18_psnr(
        quality, OUT / "wave18_a18speed_fast_3840x2160_60.mp4")
    report["contact"] = contact_sheet(
        quality, OUT / "wave18_a18speed_fast_3840x2160_60.mp4",
        OUT / "wave18_a18speed_contact.png")
    report["loadavg_end"] = list(os.getloadavg())
    report["total_wall_s"] = round(time.perf_counter() - t0, 1)
    (OUT / "wave18_a18speed.json").write_text(json.dumps(report, indent=2))
    for profile in profiles:
        s = summary[profile]
        print(f"{profile}: wall med {s['wall_ms_median']} ms/f "
              f"({s['wall_speedup_vs_quality_median']}x vs quality) "
              f"gap {s['verdict']['slowdown_vs_realtime']}x realtime")
    print("psnr exact", report["psnr_exact_vs_quality"])
    print("psnr balanced", report["psnr_balanced_vs_quality"])
    print("psnr fast", report["psnr_fast_vs_quality"])
    print("wrote", OUT / "wave18_a18speed.json",
          f"total={report['total_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
