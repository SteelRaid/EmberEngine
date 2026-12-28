"""Wave8 proof: VSE render_video execution (picture was spec-only before).

Builds a timeline (red movie -> 1s crossfade -> blue movie, text strip on
top, voice strip, markers), renders it for real via tl.render_video(),
then measures the encoded file back: ffprobe facts + centre-pixel RGB at
0.5s (red), 1.5s (mid-crossfade purple), 2.5s (blue + white text pixels).
Writes proof/vse_render.mp4, proof/vse_contact_sheet.png, proof/vse_proof.json.

    python contrib/ashen_easy/proof_wave8_vse.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy.timeline import Timeline  # noqa: E402

PROOF = HERE / "proof"
FFMPEG = shutil.which("ffmpeg")


def centre_rgb(path, t):
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(t), "-i", str(path),
         "-frames:v", "1", "-vf", "crop=60:60:210:30,scale=1:1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True).stdout
    return list(raw[:3])


def main():
    PROOF.mkdir(exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(("PASS " if ok else "FAIL ") + name, detail)

    with tempfile.TemporaryDirectory(prefix="ashen_vse_proof_") as tmp:
        tmp = Path(tmp)
        for name, colour in (("red", "red"), ("blue", "blue")):
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi",
                            "-i", f"color=c={colour}:s=480x270:r=15:d=3",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            str(tmp / f"{name}.mp4")], check=True)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi",
                        "-i", "sine=frequency=440:d=5", "-c:a", "pcm_s16le",
                        str(tmp / "vo.wav")], check=True)
        tl = (Timeline(fps=15, width=480, height=270, name="wave8_vse")
              .video(str(tmp / "red.mp4"), seconds=2).crossfade(seconds=1)
              .video(str(tmp / "blue.mp4"), seconds=2)
              .text("Chapter 1", seconds=1, at_seconds=2)
              .voice(str(tmp / "vo.wav"), seconds=3)
              .marker("Intro", at_seconds=0).marker("Main", at_seconds=2))
        check("timeline validate clean", tl.validate() == [], tl.validate())
        out = PROOF / "vse_render.mp4"
        report = tl.render_video(out, preset="ultrafast", crf=24)

    check("frames 45 (3s@15fps)", report["frames"] == 45, report["frames"])
    check("size 480x270", (report["width"], report["height"]) == (480, 270))
    check("duration ~3s", abs(report["duration_s"] - 3.0) < 0.15,
          report["duration_s"])
    check("audio muxed (aac)", report["has_audio"]
          and report["audio_codec"] == "aac", report["audio_codec"])
    check("chapters from markers", report["chapters"] == ["Intro", "Main"],
          report["chapters"])
    check("crossfade executed",
          report["transitions_executed"] == ["crossfade:red->blue"])
    px = {t: centre_rgb(out, t) for t in (0.5, 1.5, 2.5)}
    check("t=0.5 red strip", px[0.5][0] > 200 and px[0.5][2] < 60, px[0.5])
    check("t=1.5 mid-crossfade purple",
          80 < px[1.5][0] < 180 and 80 < px[1.5][2] < 180, px[1.5])
    check("t=2.5 blue strip under text",
          px[2.5][2] > 200 and px[2.5][0] < 60, px[2.5])
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", "2.5", "-i", str(out),
         "-frames:v", "1", "-vf", "crop=480:75:0:195",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True).stdout
    white = sum(b > 200 for b in raw)
    check("text strip white pixels", white > 50, white)

    # Contact sheet: the three measured moments side by side.
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-i", str(out), "-vf",
         "select='eq(n\\,7)+eq(n\\,22)+eq(n\\,37)',scale=320:180,"
         "tile=3x1", "-frames:v", "1",
         str(PROOF / "vse_contact_sheet.png")], check=True)

    summary = {"wave": 8, "feature": "VSE render_video execution",
               "checks": checks,
               "passed": sum(c["ok"] for c in checks), "total": len(checks),
               "pixels_centre_rgb": {str(t): v for t, v in px.items()},
               "report": {k: v for k, v in report.items()
                          if k != "filter_complex"}}
    (PROOF / "vse_proof.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{summary['passed']}/{summary['total']} checks -> "
          f"{PROOF / 'vse_proof.json'}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
