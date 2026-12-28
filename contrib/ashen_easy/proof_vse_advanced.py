"""A18 VSE/timeline ADVANCED proof: >=720p edited sequence, measured back.

Predeclared budget (constants below, printed before any render):
1280x720@30, 12 s / 360 frames; render wall <= 120 s; whole proof
<= 240 s; peak RSS self <= 512 MiB, largest child (ffmpeg) <= 1024 MiB,
conservative self+child <= 1280 MiB; output <= 30 MB.

Edit under test (all executed by Timeline.render_video -> ffmpeg):
4 movie strips on ch.2 joined by wipe(right) + gamma_cross + wipe(left),
one strip trimmed + speed=1.5, a scaled/offset PiP image strip, a
multiply-blend grade plate, 2 text strips, voice + music + 2 SFX audio
strips (volume keyframes, pan, fades, sidechain ducking of music under
voice, two-pass YouTube loudnorm), 4 markers -> chapters. Split /
ripple-delete exercised on a copy. Source movie clips are generated in a
temp dir by pan/zoom over existing 1080p Ashen hero stills in proof/
(disclosed in the JSON; the VSE edit itself is what is measured).
Frames are extracted from the encoded MP4 and checked numerically
(wipe halves vs source frames, gamma midpoint between both sources,
PiP rect vs its source image, motion, unique colours, text pixels)
and tiled into a labelled contact sheet for visual inspection.

    python contrib/ashen_easy/proof_vse_advanced.py
Writes proof/vse_advanced_720p.mp4, proof/vse_advanced_contact.png,
proof/vse_advanced_preview.png, proof/vse_advanced_proof.json.
"""
import json
import math
import resource
import shutil
import subprocess
import sys
import tempfile
import time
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

# ---- predeclared budget (declared before rendering, checked after) ----
BUDGET = {
    "width": 1280, "height": 720, "fps": 30, "duration_s": 12.0,
    "frames": 360, "render_wall_s_max": 120.0, "total_wall_s_max": 240.0,
    "peak_rss_self_mib_max": 512.0, "peak_rss_child_mib_max": 1024.0,
    "peak_rss_self_plus_child_mib_max": 1280.0, "output_bytes_max": 30_000_000,
}
SOURCES = {  # existing rendered Ashen stills -> pan/zoom movie clips
    "clip_a": "hero_advanced_final.png",
    "clip_b": "advanced_hero_unseen_1080p.png",
    "clip_c": "proof_a03_hero_1080p.png",
    "clip_d": "pbr_hero.png",
    "pip": "multilight_gl_720p.png",
}


def build_timeline(paths):
    """The 720p edit. `paths` maps clip_a..d / voice / music / sfx to files."""
    return (Timeline(fps=30, width=1280, height=720, name="vse_advanced")
            .video(paths["clip_a"], seconds=4, name="a_hero")
            .transition("wipe", seconds=1, direction="right")
            .video(paths["clip_b"], seconds=4, name="b_unseen")
            .transition("gamma_cross", seconds=1)
            .video(paths["clip_c"], seconds=4, name="c_observatory",
                   trim_start_frames=30, speed=1.5)
            .transition("wipe", seconds=1, direction="left")
            .video(paths["clip_d"], seconds=3, name="d_pbr")
            .image(str(PROOF / SOURCES["pip"]), seconds=3, name="pip",
                   channel=7, at_seconds=4.5, scale=0.32,
                   offset_x=400, offset_y=-220)
            .color("#B0B0B0", seconds=2, name="grade_multiply", channel=5,
                   at_seconds=8, blend="multiply", opacity=0.5)
            .text("ASHEN VSE 720p", seconds=2.5, channel=6, at_seconds=0.5)
            .text("WIPE - GAMMA - PiP - DUCKING", seconds=2.5,
                  channel=6, at_seconds=9.25)
            .voice(paths["voice"], seconds=12, bass_db=2, reverb=0.15,
                   fade_in_seconds=0.25, fade_out_seconds=0.5)
            .music(paths["music"], seconds=12, at_seconds=0, volume_db=-18,
                   fade_in_seconds=0.5,
                   volume_keyframes=((0, -18), (315, -18), (360, -36)))
            .sound(paths["sfx"], seconds=0.5, name="sfx_wipe1", channel=8,
                   at_seconds=3, role="sfx", volume_db=-14, pan=-0.5)
            .sound(paths["sfx"], seconds=0.5, name="sfx_wipe2", channel=8,
                   at_seconds=9, role="sfx", volume_db=-14, pan=0.5)
            .duck_music_under_voice(reduction_db=-12)
            .loudnorm("youtube")
            .marker("Hero", at_seconds=0).marker("Wipe", at_seconds=3)
            .marker("Gamma", at_seconds=6).marker("Finale", at_seconds=9))


def make_clip(src_png, out, seconds, pan="right"):
    """Pan a still into a 1280x720@30 movie clip (source generation only)."""
    x = {"right": "(iw-ow)*t/{d}", "left": "(iw-ow)*(1-t/{d})",
         "down": "(iw-ow)/2"}[pan]
    y = "(ih-oh)*t/{d}" if pan == "down" else "(ih-oh)/2"
    vf = (f"scale=1600:900,crop=1280:720:x='{x.format(d=seconds)}'"
          f":y='{y.format(d=seconds)}',fps=30,format=yuv420p")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-loop", "1", "-i",
                    str(src_png), "-t", str(seconds), "-vf", vf,
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                    str(out)], check=True)
    return str(out)


def tone(path, freqs, peak_db, secs=12.0, sr=48000, gate=None, sweep=None):
    amp = 10 ** (peak_db / 20)
    samples = array("h")
    for i in range(int(secs * sr)):
        t = i / sr
        on = gate is None or gate[0] <= t < gate[1]
        if sweep:
            f = sweep[0] + (sweep[1] - sweep[0]) * t / secs
            v = math.sin(2 * math.pi * f * t)
        else:
            v = sum(math.sin(2 * math.pi * f * t) for f in freqs) / len(freqs)
        val = int(32767 * amp * v) if on else 0
        samples.extend([val, val])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return str(path)


def frame(path, t):
    from PIL import Image
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(t), "-i", str(path),
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True).stdout
    return Image.frombytes("RGB", (1280, 720), raw[:1280 * 720 * 3])


def mad(a, b, box=None):
    """Mean absolute per-channel difference, optionally inside a box."""
    import numpy as np
    x = np.asarray(a, dtype=np.int16)
    y = np.asarray(b, dtype=np.int16)
    if box:
        x, y = x[box[1]:box[3], box[0]:box[2]], y[box[1]:box[3], box[0]:box[2]]
    return float(np.abs(x - y).mean())


def rss_mib():
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"self": self_kb / 1024, "child_max": child_kb / 1024,
            "self_plus_child": (self_kb + child_kb) / 1024}


def main():
    print("PREDECLARED BUDGET", json.dumps(BUDGET))
    t_total = time.perf_counter()
    PROOF.mkdir(exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(("PASS " if ok else "FAIL ") + name, detail)

    with tempfile.TemporaryDirectory(prefix="ashen_vse_adv_") as tmp:
        tmp = Path(tmp)
        t_prep = time.perf_counter()
        paths = {
            "clip_a": make_clip(PROOF / SOURCES["clip_a"], tmp / "a.mp4", 5, "right"),
            "clip_b": make_clip(PROOF / SOURCES["clip_b"], tmp / "b.mp4", 5, "left"),
            "clip_c": make_clip(PROOF / SOURCES["clip_c"], tmp / "c.mp4", 8, "down"),
            "clip_d": make_clip(PROOF / SOURCES["clip_d"], tmp / "d.mp4", 4, "right"),
            "voice": tone(tmp / "voice.wav", [1000], -6, gate=(2, 10)),
            "music": tone(tmp / "music.wav", [150], -12),
            "sfx": tone(tmp / "sfx.wav", [], -10, secs=0.5, sweep=(600, 1200)),
        }
        prep_s = time.perf_counter() - t_prep
        tl = build_timeline(paths)
        check("timeline validate clean", tl.validate() == [], tl.validate())
        check("strips/transitions/markers counts",
              len(tl.strips) == 12 and len(tl.transitions) == 3
              and len(tl.markers) == 4,
              f"{len(tl.strips)} strips {len(tl.transitions)} transitions "
              f"{len(tl.markers)} markers")
        edit = Timeline.from_dict(tl.to_dict())
        first, second = edit.split("d_pbr", at_seconds=10.5)
        edit.ripple_delete("a_hero")
        check("split + ripple_delete on copy",
              (first, second) == ("d_pbr", "d_pbr_2")
              and edit.strip("b_unseen").frame_start == 0  # noqa: B005 -- Timeline.strip(name) lookup, not str.strip
              and edit.validate() == [], edit.validate())

        out = PROOF / "vse_advanced_720p.mp4"
        t_render = time.perf_counter()
        report = tl.render_video(out, preset="ultrafast", crf=19)
        render_s = time.perf_counter() - t_render
        preview = export_frame(tl, PROOF / "vse_advanced_preview.png",
                               at_seconds=5.5)
        # Reference frames from the source clips (for wipe/gamma checks).
        ref = {"a35": frame(paths["clip_a"], 3.5),
               "b05": frame(paths["clip_b"], 0.5),
               "b35": frame(paths["clip_b"], 3.5),
               "c175": frame(paths["clip_c"], 1.75),   # trim1s+0.5s*1.5
               "c475": frame(paths["clip_c"], 4.75)}   # t8.5: 1+2.5*1.5

    check("720p30 360 frames 12s",
          (report["width"], report["height"]) == (1280, 720)
          and report["fps"] == 30 and report["frames"] == 360
          and abs(report["duration_s"] - 12) < 0.1,
          f"{report['width']}x{report['height']}@{report['fps']} "
          f"{report['frames']}f {report['duration_s']}s")
    check("h264+aac muxed", report["video_codec"] == "h264"
          and report["audio_codec"] == "aac",
          f"{report['video_codec']}+{report['audio_codec']}")
    check("chapters from markers",
          report["chapters"] == ["Hero", "Wipe", "Gamma", "Finale"],
          report["chapters"])
    check("3 transitions executed",
          report["transitions_executed"] ==
          ["wipe:a_hero->b_unseen", "gamma_cross:b_unseen->c_observatory",
           "wipe:c_observatory->d_pbr"], report["transitions_executed"])
    check("8 visual strips rendered", len(report["strips_rendered"]) == 8,
          report["strips_rendered"])
    check("preview still 1280x720",
          (preview["width"], preview["height"]) == (1280, 720), preview)

    fr = {t: frame(out, t) for t in (0.5, 1.0, 3.5, 4.0, 5.5, 6.5, 7.0, 7.5,
                                     8.5, 11.5)}
    import numpy as np
    uniq = len(np.unique(np.asarray(fr[5.5]).reshape(-1, 3), axis=0))
    check("detailed frame, not flat colour (>10000 unique colours)",
          uniq > 10000, uniq)
    check("camera motion in strip a (MAD t0.5 vs t1.0 > 1)",
          mad(fr[0.5], fr[1.0]) > 1, round(mad(fr[0.5], fr[1.0]), 2))
    left, right = (0, 0, 320, 720), (960, 0, 1280, 720)
    wl = (mad(fr[3.5], ref["b05"], left), mad(fr[3.5], ref["a35"], left))
    wr = (mad(fr[3.5], ref["a35"], right), mad(fr[3.5], ref["b05"], right))
    check("wipe mid t3.5: left=incoming b, right=outgoing a",
          wl[0] < wl[1] / 2 and wr[0] < wr[1] / 2,
          f"left MAD b={wl[0]:.1f} a={wl[1]:.1f}; "
          f"right MAD a={wr[0]:.1f} b={wr[1]:.1f}")
    g_b, g_c = mad(fr[6.5], ref["b35"]), mad(fr[6.5], ref["c175"])
    g_bc = mad(ref["b35"], ref["c175"])
    check("gamma mid t6.5 between both sources",
          5 < g_b < g_bc * 0.9 and 5 < g_c < g_bc * 0.9,
          f"MAD to b={g_b:.1f} c={g_c:.1f} b-vs-c={g_bc:.1f}")
    pip_box = (835, 25, 1245, 255)
    from PIL import Image
    pip_src = Image.open(PROOF / SOURCES["pip"]).convert("RGB").resize((410, 230))
    pip_mad = mad(fr[5.5].crop(pip_box), pip_src)
    check("PiP rect matches its source image (MAD < 25)", pip_mad < 25,
          round(pip_mad, 2))
    check("speed strip c motion (MAD t7.0 vs t7.5 > 2)",
          mad(fr[7.0], fr[7.5]) > 2, round(mad(fr[7.0], fr[7.5]), 2))
    lum = lambda im: float(np.asarray(im, dtype=float).mean())  # noqa: E731
    # vs the ungraded source frame at the same source instant:
    # 50% multiply #B0B0B0 => ratio 0.5*176/255 + 0.5 = 0.845 expected.
    ratio = lum(fr[8.5]) / max(1.0, lum(ref["c475"]))
    check("multiply grade plate darkens vs source (lum ratio 0.76..0.93)",
          0.76 < ratio < 0.93, round(ratio, 3))
    band = np.asarray(fr[1.0])[540:700]
    white = int(((band > 200).all(axis=2)).sum())
    check("text strip white pixels in lower band", white > 200, white)

    loud = ar.measure_loudness(out)
    check("loudnorm -14 LUFS +-1, TP <= -0.8",
          abs(loud["integrated_lufs"] + 14) <= 1.0
          and loud["true_peak_dbtp"] <= -0.8,
          f"{loud['integrated_lufs']} LUFS {loud['true_peak_dbtp']} dBTP")
    # Spectral level at exactly 150 Hz (music tone): a bandpass level
    # measure is masked by 1000 Hz voice leakage (dip read 2.1 dB while
    # the true spectral dip is ~12.8 dB -- measured 2026-12-28).
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(out), "-map", "0:a", "-ac", "1",
         "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout
    audio = np.frombuffer(raw, dtype=np.float32).astype(float)

    def tone_db(t0, t1, freq=150.0):
        seg = audio[int(t0 * 48000):int(t1 * 48000)]
        seg = seg * np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(len(seg), 1 / 48000)
        return float(20 * np.log10(
            spec[np.argmin(abs(freqs - freq))] / len(seg) * 4 + 1e-12))

    music_early = tone_db(0.6, 1.9)
    music_ducked = tone_db(4.0, 6.0)
    check("music ducked under voice (>=6 dB spectral dip at 150 Hz)",
          music_early - music_ducked >= 6,
          f"early {music_early:.1f} dB ducked {music_ducked:.1f} dB")

    # Labelled contact sheet for visual inspection.
    from PIL import ImageDraw
    times = [0.5, 3.5, 5.5, 6.5, 7.5, 8.5, 9.5, 11.5]
    labels = ["0.5 hero+text", "3.5 wipe mid", "5.5 PiP", "6.5 gamma mid",
              "7.5 speed strip", "8.5 multiply grade", "9.5 wipe2+text",
              "11.5 finale"]
    sheet = Image.new("RGB", (4 * 640, 2 * 360), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (t, lab) in enumerate(zip(times, labels)):
        im = (fr[t] if t in fr else frame(out, t)).resize((640, 360))
        x, y = (i % 4) * 640, (i // 4) * 360
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 300, y + 26], fill="black")
        draw.text((x + 8, y + 6), lab, fill="white")
    sheet.save(PROOF / "vse_advanced_contact.png")

    total_s = time.perf_counter() - t_total
    rss = rss_mib()
    check("render wall within budget", render_s <= BUDGET["render_wall_s_max"],
          f"{render_s:.1f}s <= {BUDGET['render_wall_s_max']}s")
    check("total wall within budget", total_s <= BUDGET["total_wall_s_max"],
          f"{total_s:.1f}s <= {BUDGET['total_wall_s_max']}s")
    check("peak RSS within budget",
          rss["self"] <= BUDGET["peak_rss_self_mib_max"]
          and rss["child_max"] <= BUDGET["peak_rss_child_mib_max"]
          and rss["self_plus_child"]
          <= BUDGET["peak_rss_self_plus_child_mib_max"],
          {k: round(v, 1) for k, v in rss.items()})
    check("output size within budget",
          out.stat().st_size <= BUDGET["output_bytes_max"],
          f"{out.stat().st_size} bytes")

    summary = {
        "feature": "A18 VSE/timeline advanced 720p edited sequence",
        "budget_predeclared": BUDGET,
        "measured": {"prep_s": round(prep_s, 2),
                     "render_wall_s": round(render_s, 2),
                     "total_wall_s": round(total_s, 2),
                     "peak_rss_mib": {k: round(v, 1) for k, v in rss.items()},
                     "rss_method": "resource.getrusage ru_maxrss; child_max "
                                   "is largest single ffmpeg child, "
                                   "self_plus_child is a conservative sum",
                     "output_bytes": out.stat().st_size,
                     "unique_colours_t5.5": uniq},
        "sources": {"note": "movie clips pan/zoom-generated in temp dir "
                            "from existing proof stills; edit measured "
                            "from encoded MP4",
                    "stills": SOURCES},
        "timeline": tl.to_dict(),
        "loudness": {k: loud[k] for k in
                     ("integrated_lufs", "true_peak_dbtp")},
        "ducking_db": {"music_150hz_early": round(music_early, 2),
                       "music_150hz_under_voice": round(music_ducked, 2)},
        "checks": checks,
        "passed": sum(c["ok"] for c in checks), "total": len(checks),
        "report": {k: v for k, v in report.items() if k != "filter_complex"},
        "honest_limits": [
            "source clips are pan/zoom over stills, not camera footage",
            "voice/music are synthetic tones (1000 Hz gated / 150 Hz), "
            "not speech or a real score",
            "effect-strip transitions (glow/blur/transform/speed/color) "
            "and adjustment/meta strips remain spec-only in video_render",
        ],
    }
    (PROOF / "vse_advanced_proof.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"{summary['passed']}/{summary['total']} checks, "
          f"render {render_s:.1f}s total {total_s:.1f}s "
          f"RSS self {rss['self']:.0f}MiB child {rss['child_max']:.0f}MiB "
          f"-> {PROOF / 'vse_advanced_proof.json'}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
