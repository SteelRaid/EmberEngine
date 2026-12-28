"""Wave16 4K proof: 3840x2160 still + 4K60 short sequence, main path.

Still    : golden make_scene + render_png (Renderer defaults MSAA4).
Sequence : make_scene + Ashen Core Renderer + encoder_pipe pipe to
           ffmpeg libx264 (golden make_video is capped at 1280x720).
           60 frames @ 60 fps = 1.0 s container, rendered offline;
           per-frame time/RSS are measured, realtime is NOT claimed.

Run (headless):  xvfb-run -a /tmp/ashen-venv/bin/python proof_wave16_4k.py
Outputs in proof/: wave16_4k_still_3840x2160.png,
wave16_4k_seq_3840x2160_60.mp4, wave16_4k_contact.png, wave16_4k.json
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # contrib/
from ashen_easy.wave16_4k import (  # noqa: E402
    wave16_4k_budget, wave16_4k_sequence, wave16_4k_still)

OUT = Path(__file__).resolve().parent / "proof"


def contact_sheet(still_png: Path, mp4: Path, out: Path) -> dict:
    """Still (top) + first/mid/last video frames (bottom) + motion diff."""
    from PIL import Image, ImageChops
    sheet = Image.new("RGB", (960, 540 + 180), (16, 16, 20))
    with Image.open(still_png) as img:
        sheet.paste(img.convert("RGB").resize((960, 540)), (0, 0))
    thumbs = []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate((0.0, 0.5, 0.95)):
            frame = Path(td) / f"f{i}.png"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-ss", str(t), "-i", str(mp4), "-frames:v", "1",
                 "-vf", "scale=320:180", str(frame)],
                check=True, capture_output=True, text=True)
            with Image.open(frame) as img:
                thumb = img.convert("RGB")
            thumbs.append(thumb)
            sheet.paste(thumb, (i * 320, 540))
    diff = ImageChops.difference(thumbs[0], thumbs[-1])
    hist = diff.convert("L").histogram()
    mean_diff = sum(i * n for i, n in enumerate(hist)) / (320 * 180)
    sheet.save(out)
    return {"contact": str(out), "size": list(sheet.size),
            "first_vs_last_mean_abs_diff": round(mean_diff, 3),
            "frames_differ": bool(mean_diff > 1.0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--skip-sequence", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    budget = wave16_4k_budget(frames=args.frames)
    print("budget:", json.dumps({k: budget[k] for k in (
        "pixels", "raw_rgb_frame_mb", "framebuffer_mb_range",
        "raw_sequence_mb", "realtime_frame_budget_ms")}))
    t0 = time.perf_counter()
    still = wave16_4k_still(out=OUT / "wave16_4k_still_3840x2160.png")
    print(f"still {still['width']}x{still['height']} "
          f"render+save={still['render_save_s']}s "
          f"rss_peak={still['rss_peak_mb']}MB bytes={still['file_bytes']}")
    report = {"wave": "wave16_4k", "budget": budget, "still": still}
    if not args.skip_sequence:
        seq = wave16_4k_sequence(
            out=OUT / "wave16_4k_seq_3840x2160_60.mp4",
            frames=args.frames, fps=60)
        print(f"seq {seq['width']}x{seq['height']}@{seq['fps']} "
              f"frames={seq['frames']} steady={seq['steady_frame_s_mean']}s/f "
              f"wall={seq['total_wall_s']}s rss_peak={seq['rss_peak_mb']}MB "
              f"bytes={seq['file_bytes']} verdict={seq['plan']['verdict']}")
        report["sequence"] = seq
        report["contact"] = contact_sheet(
            Path(still["out"]), Path(seq["out"]),
            OUT / "wave16_4k_contact.png")
    report["total_wall_s"] = round(time.perf_counter() - t0, 2)
    (OUT / "wave16_4k.json").write_text(json.dumps(report, indent=2))
    print("wrote", OUT / "wave16_4k.json",
          f"total={report['total_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
