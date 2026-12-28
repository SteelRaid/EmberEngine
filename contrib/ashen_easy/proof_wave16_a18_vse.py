"""Wave16 A18 proof: proxies + effect strips + timeline/compositor/audio
compose at 1280x720, 5s. Run from anywhere:

    python3 contrib/ashen_easy/proof_wave16_a18_vse.py

Writes proof/wave16_a18_compose_720p.mp4 (final, from 50% proxies),
proof/wave16_a18_preview_360p.mp4 (proxy preview), contact sheet,
proxy files + manifest, and proof/wave16_a18_vse.json with measured
checks. Exits non-zero if any check fails.
"""
import json
import math
import subprocess
import sys
import time
import wave
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy import wave16_a18_vse as w16  # noqa: E402
from ashen_easy.timeline import Timeline  # noqa: E402

PROOF = HERE / "proof"
WORK = PROOF / "wave16_a18_work"
FPS, W, H = 24, 1280, 720


def clip(path, lavfi):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                    "-i", lavfi, "-c:v", "libx264", "-crf", "20",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return str(path)


def tone(path, freq, peak_db, secs, gate=False):
    sr, amp = 48000, 10 ** (peak_db / 20)
    samples = array("h")
    for i in range(int(secs * sr)):
        t = i / sr
        on = (t % 1.0) < 0.6 if gate else True
        v = int(32767 * amp * math.sin(2 * math.pi * freq * t)) if on else 0
        samples.extend([v, v])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return str(path)


def main():
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    a = clip(WORK / "wave16_a18_a.mp4", f"testsrc2=s={W}x{H}:r={FPS}:d=2.5")
    b = clip(WORK / "wave16_a18_b.mp4", f"smptehdbars=s={W}x{H}:r={FPS}:d=2.5")
    c = clip(WORK / "wave16_a18_c.mp4",
             f"gradients=s={W}x{H}:r={FPS}:d=2.5:c0=0x102040:c1=0xFF8040"
             ":c2=0x20C080:c3=0x8020C0:speed=0.02")
    vo = tone(WORK / "wave16_a18_vo.wav", 440, -12, 5.0, gate=True)
    bed = tone(WORK / "wave16_a18_bed.wav", 196, -18, 5.0)

    # A -glow-> B -blur-> C, 2s each, 0.5s overlaps = 5.0s total.
    tl = (Timeline(fps=FPS, width=W, height=H, name="wave16_a18")
          .video(a, seconds=2).transition("glow", seconds=0.5)
          .video(b, seconds=2).transition("blur", seconds=0.5)
          .video(c, seconds=2)
          .voice(vo, seconds=5).music(bed, seconds=5)
          .duck_music_under_voice(reduction_db=-12)
          .loudnorm("youtube")
          .marker("Intro", at_seconds=0)
          .marker("Bars", at_seconds=2)
          .marker("Gradient", at_seconds=3.5))
    assert tl.validate() == [], tl.validate()
    # Standalone effect strips: speed ramp inside B, title over C.
    standalone = [
        w16.EffectStrip("speed", start_frame=52, duration_frames=16,
                        params={"speed_from": 0.3, "speed_to": 2.0},
                        name="speed_ramp"),
        w16.EffectStrip("text", start_frame=88, duration_frames=28,
                        params={"text": "Wave16 A18", "size": 64},
                        envelope="in_out", name="title"),
    ]
    effects = w16.effects_from_timeline(tl) + standalone

    manifest = w16.build_proxies(tl, PROOF / "wave16_a18_proxies",
                                 percent=50)
    preview = w16.render_preview(
        tl, PROOF / "wave16_a18_preview_360p.mp4",
        proxy_dir=PROOF / "wave16_a18_proxies", percent=50,
        effects=effects, budget_seconds=600)
    final = w16.render_compose(
        tl, PROOF / "wave16_a18_compose_720p.mp4",
        proxy_manifest=manifest, effects=effects,
        compositor_nodes=[{"type": "vignette", "strength": 0.35},
                          {"type": "color_balance",
                           "gain": (1.08, 1.0, 0.92)}],
        budget_seconds=600, budget_rss_mb=4096)

    # Contact sheet from the final file (measured frames, labelled).
    from PIL import Image, ImageDraw
    shots = [(0.5, "A"), (1.75, "glow mid"), (2.6, "speed ramp"),
             (3.25, "blur mid"), (4.4, "text + grade")]
    tiles = []
    for t, label in shots:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(t), "-i", final["out"],
             "-frames:v", "1", "-vf", "scale=426:240", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        img = Image.frombytes("RGB", (426, 240), raw[:426 * 240 * 3])
        d = ImageDraw.Draw(img)
        d.rectangle([0, 216, 426, 240], fill=(0, 0, 0))
        d.text((8, 221), f"t={t}s {label}", fill=(255, 255, 255))
        tiles.append(img)
    sheet = Image.new("RGB", (426 * len(tiles), 240))
    for i, img in enumerate(tiles):
        sheet.paste(img, (426 * i, 0))
    contact = PROOF / "wave16_a18_contact.png"
    sheet.save(contact)

    checks = {
        "final_720p": (final["width"], final["height"]) == (1280, 720),
        "final_duration_ge_2s": final["duration_s"] >= 2.0,
        "final_frames_120": final["frames_written"] == 120,
        "final_audio": final["has_audio"] is True,
        "final_chapters": final["chapters"] == ["Intro", "Bars", "Gradient"],
        "effects_applied": all(e["frames_applied"] > 0
                               for e in final["effects"]),
        "effect_kinds": sorted(e["kind"] for e in final["effects"])
                        == ["blur", "glow", "speed", "text"],
        "compositor_all_frames": final["compositor"]["frames_applied"] == 120,
        "proxy_used": final["proxy"]["used"] is True,
        "proxy_dims_half": all(
            (e["proxy_width"], e["proxy_height"]) == (640, 360)
            for e in manifest["entries"]),
        "preview_360p": (preview["width"], preview["height"]) == (640, 360),
        "budget_within": final["budget"]["within"] is True,
        "contact_sheet": contact.is_file() and contact.stat().st_size > 0,
    }
    report = {
        "wave": "wave16_a18", "checks": checks,
        "all_checks_pass": all(checks.values()),
        "timeline": tl.describe(),
        "proxy_manifest": manifest,
        "preview": {k: v for k, v in preview.items()
                    if k != "proxy_manifest"},
        "final": final,
        "contact_sheet": str(contact),
        "proof_wall_s": round(time.monotonic() - t0, 2),
    }
    out_json = PROOF / "wave16_a18_vse.json"
    out_json.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({
        "all_checks_pass": report["all_checks_pass"], "checks": checks,
        "final": {k: final[k] for k in
                  ("out", "width", "height", "duration_s", "frames",
                   "frames_written", "has_audio", "chapters", "bytes",
                   "wall_s", "peak_rss_mb")},
        "effects": [(e["kind"], e["frames_applied"])
                    for e in final["effects"]],
        "proxy_totals": manifest["totals"],
        "preview_wall_s": preview["wall_s"],
        "proof_wall_s": report["proof_wall_s"],
        "json": str(out_json), "contact": str(contact)}, indent=1))
    if not report["all_checks_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
