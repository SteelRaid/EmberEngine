"""VSE depth proof: blend modes, wipe, transform, colour, editing ops,
audio EQ/keyframes/ducking/loudnorm -- one edit, measured back.

Builds a 480x270@15 timeline (colour strips + wipe transition + scaled/
offset PiP strip + multiply blend plate + text + voice/music with bass EQ,
volume keyframes, sidechain ducking, YouTube loudnorm, markers), renders
it for real, then measures the encoded file: centre/edge pixels at five
moments, ffprobe facts, chapters, integrated LUFS. Also exercises
split/ripple_delete on a copy and export_frame for a preview still.
Writes proof/vse_depth.mp4, proof/vse_depth_contact_sheet.png,
proof/vse_depth_preview.png, proof/vse_depth_proof.json.

    python contrib/ashen_easy/proof_vse_depth.py
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy import audio_render as ar  # noqa: E402
from ashen_easy.timeline import Timeline  # noqa: E402
from ashen_easy.video_render import export_frame  # noqa: E402

PROOF = HERE / "proof"
FFMPEG = shutil.which("ffmpeg")


def pixel(path, t, x=240, y=135):
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(t), "-i", str(path),
         "-frames:v", "1", "-vf", f"crop=4:4:{x}:{y},scale=1:1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True).stdout
    return list(raw[:3])


def tone(path, freq, peak_db, secs=8.0, sr=48000, gate=None):
    amp = 10 ** (peak_db / 20)
    samples = array("h")
    for i in range(int(secs * sr)):
        t = i / sr
        on = gate is None or gate[0] <= t < gate[1]
        v = int(32767 * amp * math.sin(2 * math.pi * freq * t)) if on else 0
        samples.extend([v, v])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return str(path)


def main():
    PROOF.mkdir(exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(("PASS " if ok else "FAIL ") + name, detail)

    with tempfile.TemporaryDirectory(prefix="ashen_vse_depth_") as tmp:
        tmp = Path(tmp)
        voice = tone(tmp / "voice.wav", 1000, -6, gate=(1, 7))
        music = tone(tmp / "music.wav", 150, -12)
        tl = (Timeline(fps=15, width=480, height=270, name="vse_depth")
              .color("#203040", seconds=3, name="intro")
              .transition("wipe", seconds=1, direction="right")
              .color("#C86432", seconds=3, name="main")
              .crossfade(seconds=0.5)
              .color("#306040", seconds=3.5, name="final")
              .color("#FFD23F", seconds=3, name="pip", channel=7,
                     at_seconds=1, scale=0.35, offset_x=150, offset_y=-70)
              .color("#808080", seconds=3, name="multiply_plate", channel=5,
                     at_seconds=5, blend="multiply")
              .text("VSE DEPTH", seconds=2, channel=6, at_seconds=5.5)
              .voice(voice, seconds=8, bass_db=3, reverb=0.2)
              .music(music, seconds=8, at_seconds=0, volume_db=-18,
                     volume_keyframes=((0, -18), (105, -18), (120, -36)))
              .duck_music_under_voice(reduction_db=-12)
              .loudnorm("youtube")
              .marker("Intro", at_seconds=0).marker("Wipe", at_seconds=2)
              .marker("Final", at_seconds=5))
        check("timeline validate clean", tl.validate() == [], tl.validate())

        # Editing ops on a copy: split the final strip, ripple-delete intro.
        edit = Timeline.from_dict(tl.to_dict())
        first, second = edit.split("final", at_seconds=6)
        check("split final strip", (first, second) == ("final", "final_2")
              and edit.strip(second).frame_start == 90,
              [s.name for s in edit.strips])
        edit.ripple_delete("intro")
        check("ripple delete closes gap",
              edit.strip("main").frame_start == 0 and edit.validate() == [],
              edit.validate())

        out = PROOF / "vse_depth.mp4"
        report = tl.render_video(out, preset="ultrafast", crf=20)
        preview = export_frame(tl, PROOF / "vse_depth_preview.png",
                               at_seconds=2.5)

    check("frames 120 (8s@15fps)", report["frames"] == 120, report["frames"])
    check("size 480x270", (report["width"], report["height"]) == (480, 270))
    check("audio muxed (aac)", report["has_audio"]
          and report["audio_codec"] == "aac", report["audio_codec"])
    check("chapters from markers",
          report["chapters"] == ["Intro", "Wipe", "Final"],
          report["chapters"])
    check("wipe+crossfade executed",
          report["transitions_executed"] ==
          ["wipe:intro->main", "crossfade:main->final"],
          report["transitions_executed"])
    px = {"intro": pixel(out, 0.5), "wipe_left": pixel(out, 2.5, x=40),
          "wipe_right": pixel(out, 2.5, x=430),
          "pip": pixel(out, 3.5, x=390, y=60),
          "main_centre": pixel(out, 3.5),
          "multiply": pixel(out, 6.5)}
    check("t=0.5 intro colour #203040",
          all(abs(a - b) < 14 for a, b in zip(px["intro"], (32, 48, 64))),
          px["intro"])
    check("t=2.5 wipe mid: left revealed orange, right still intro",
          px["wipe_left"][0] > 160 and px["wipe_right"][0] < 70, px)
    check("t=3.5 PiP strip at offset (yellow), centre still main",
          px["pip"][0] > 220 and px["pip"][1] > 170
          and px["main_centre"][0] > 160, px)
    check("t=6.5 multiply plate halves final green #306040 -> ~#183020",
          all(abs(a - b) < 14 for a, b in zip(px["multiply"], (24, 48, 32))),
          px["multiply"])
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", "6.5", "-i", str(out),
         "-frames:v", "1", "-vf", "crop=480:60:0:200",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True).stdout
    check("text strip white pixels", sum(b > 200 for b in raw) > 50,
          sum(b > 200 for b in raw))
    loud = ar.measure_loudness(out)
    check("loudnorm -14 LUFS +-1 in muxed audio",
          abs(loud["integrated_lufs"] + 14) <= 1.0, loud["integrated_lufs"])
    check("preview still exported 480x270",
          (preview["width"], preview["height"]) == (480, 270), preview)

    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-i", str(out), "-vf",
         "select='eq(n\\,7)+eq(n\\,37)+eq(n\\,52)+eq(n\\,97)',"
         "scale=320:180,tile=4x1", "-frames:v", "1",
         str(PROOF / "vse_depth_contact_sheet.png")], check=True)

    summary = {"feature": "VSE/timeline/audio render depth",
               "checks": checks,
               "passed": sum(c["ok"] for c in checks), "total": len(checks),
               "pixels_rgb": px,
               "loudness": {k: loud[k] for k in
                            ("integrated_lufs", "true_peak_dbtp")},
               "report": {k: v for k, v in report.items()
                          if k != "filter_complex"}}
    (PROOF / "vse_depth_proof.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"{summary['passed']}/{summary['total']} checks -> "
          f"{PROOF / 'vse_depth_proof.json'}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
