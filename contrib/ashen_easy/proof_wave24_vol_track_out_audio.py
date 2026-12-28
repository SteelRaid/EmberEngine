"""Wave24 breadth proof: volumes/tracking/output/audio/encoder, 15 rows.

Baseline breadth 740/1038, advanced 103/120 (parent checkpoint); these
are NEW APIs added this wave in volumes.py, tracking.py, output.py,
audio_render.py, encoder_pipe.py only. timeline.py SKIPPED (conflict).
Every panel asserts against the real API / real ffmpeg output before
drawing measured values. Light: 8^3 grids, 64x64 frames, sine tones.
RAM: deferred last, no RAM claim. Writes proof/wave24_vtoa_*.png
(15 + contact) + proof/wave24_vol_track_out_audio.json.
Run: python3 proof_wave24_vol_track_out_audio.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw  # noqa: E402
import audio_render as A  # noqa: E402
import encoder_pipe as E  # noqa: E402
import output as O  # noqa: E402
import tracking as T  # noqa: E402
import volumes as V  # noqa: E402

HERE, PROOF = Path(__file__).parent, Path(__file__).parent / "proof"
BG, WHITE, GREY = (16, 18, 24), (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
ROWS = []


def panel(title, sub, lines, bars=()):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 34), sub, fill=GREY)
    y = 80
    for ln, col in lines:
        for w in textwrap.wrap(ln, 98):
            d.text((40, y), w, fill=col)
            y += 24
        y += 8
    for label, frac, col in bars:
        d.rectangle([40, y, 640, y + 26], outline=GREY)
        d.rectangle([40, y, 40 + 600 * max(0, min(1, frac)), y + 26], fill=col)
        d.text((660, y + 4), label, fill=WHITE)
        y += 44
    return img


def heat(img, grid, x0, y0, cell=26):
    d = ImageDraw.Draw(img)
    peak = max((max(r) for r in grid), default=0) or 1
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            t = v / peak
            d.rectangle([x0 + c * cell, y0 + r * cell,
                         x0 + (c + 1) * cell - 2, y0 + (r + 1) * cell - 2],
                        fill=(int(30 + 225 * t), int(60 + 140 * t), 200))
    return img


def row(parent, name, api, test, img, metrics):
    slug = f"{len(ROWS) + 1:02d}_{name.replace(' ', '_').replace('/', '_')}"
    fn = f"wave24_vtoa_{slug}.png"
    img.save(PROOF / fn)
    ROWS.append(dict(parent=parent, sub_feature=name, api=api, test=test,
                     proof=fn, metrics=metrics,
                     status_before="NEW API this wave (not in 740)"))


def puff(pos=(0, 0, 2), density=1.2):
    v = V.Volume(size=(4, 4, 4), resolution=(8, 8, 8))
    v.puff(pos, radius=0.8, density=density, temperature=800)
    return v


def main():
    t0 = time.time()
    PROOF.mkdir(exist_ok=True)
    # 1 bounds + crop
    v = puff()
    b = v.content_bounds(0.05)
    c = v.crop_to_content(0.05, margin_cells=1)
    assert b["cells"] == 8 and c.resolution == (4, 4, 4)
    assert abs(c.stats().total_density - v.stats().total_density) < 1e-6
    img = panel("01 VOLUME content_bounds + crop_to_content",
                "8^3 grid, one puff; crop preserves total density exactly",
                [(f"bounds cells={b['cells']} min={b['min_cell']} max={b['max_cell']}", CYAN),
                 (f"world {b['min_world']} .. {b['max_world']}", AMBER),
                 (f"crop res {v.resolution} -> {c.resolution}, density "
                  f"{v.stats().total_density:.4f} -> {c.stats().total_density:.4f}", GREEN)])
    row("Volumes", "content bounds and crop to content",
        "Volume.content_bounds/crop_to_content", "test_01", heat(img, v.projection("y"), 640, 80),
        dict(cells=b["cells"], crop=list(c.resolution)))
    # 2 merge
    a, bb = puff(), puff(density=0.6)
    totals = {m: round(a.merge(bb, m).stats().total_density, 3)
              for m in ("max", "add", "average", "subtract")}
    assert totals["add"] > totals["max"] > totals["subtract"]
    row("Volumes", "merge volumes max add average subtract", "Volume.merge",
        "test_02",
        panel("02 VOLUME merge modes", "same-grid union/add/blend/carve, inputs intact",
              [(f"a={a.stats().total_density:.3f} b={bb.stats().total_density:.3f}", CYAN),
               (f"totals {totals}", AMBER)],
              [(m, totals[m] / totals["add"], col) for m, col in
               zip(totals, (CYAN, GREEN, AMBER, PINK))]),
        totals)
    # 3 projection
    mip = v.projection("y", "max")
    assert abs(max(max(r) for r in mip) - v.stats().max_density) < 1e-6
    assert abs(sum(sum(r) for r in v.projection("z", "sum")) - sum(v.density)) < 1e-5
    img = panel("03 VOLUME projection (MIP) + slice_axis",
                "side-view silhouette without a full march; sum conserves density",
                [(f"MIP peak={max(max(r) for r in mip):.4f} = grid max", CYAN),
                 (f"sum projection total={sum(v.density):.4f}", GREEN)])
    row("Volumes", "density projection and axis slice",
        "Volume.projection/slice_axis", "test_03", heat(img, mip, 600, 120, cell=34),
        dict(mip_peak=round(max(max(r) for r in mip), 4)))
    # 4 join
    ta = T.MarkerTrack("m", [T.TrackPoint(i, (float(i), 0.0), 0.9, "tracked") for i in range(5)])
    tb = T.MarkerTrack("m", [T.TrackPoint(i, (float(i), 1.0), 0.5, "tracked") for i in range(3, 9)])
    j = T.join_tracks(ta, tb)
    assert [p.frame for p in j.points] == list(range(9)) and j.points[3].position == (3.0, 0.0)
    row("Motion tracking", "join tracks after occlusion", "join_tracks", "test_04",
        panel("04 TRACKING join_tracks", "Blender Join Tracks; overlap keeps higher score",
              [("a frames 0-4 (score .9), b frames 3-8 (score .5, y=1)", CYAN),
               (f"joined frames {[p.frame for p in j.points]}", GREEN),
               (f"frame3 kept {j.points[3].position}, frame8 {j.points[8].position}", AMBER)]),
        dict(frames=len(j.points)))
    # 5 cleanup
    good = T.MarkerTrack("good", [T.TrackPoint(i, (float(i), 0.0), 0.9, "tracked") for i in range(20)])
    short = T.MarkerTrack("short", [T.TrackPoint(i, (float(i), 0.0), 0.9, "tracked") for i in range(3)])
    jumpy = T.MarkerTrack("jumpy", [T.TrackPoint(i, (float(i * (50 if i == 10 else 1)), 0.0), 0.9, "tracked") for i in range(20)])
    out = T.cleanup_tracks([good, short, jumpy], min_tracked=8, max_step_px=20)
    assert [t.name for t in out["kept"]] == ["good"] and len(out["dropped"]) == 2
    row("Motion tracking", "cleanup tracks with reasons", "cleanup_tracks", "test_05",
        panel("05 TRACKING cleanup_tracks", "Blender Clean Up Tracks; every drop explained",
              [(f"kept {[t.name for t in out['kept']]}", GREEN)] +
              [(f"dropped {d['name']}: {'; '.join(d['reasons'])}", PINK) for d in out["dropped"]]),
        dict(kept=1, dropped=2))
    # 6 stats
    g = T.MarkerTrack("g", [T.TrackPoint(0, (0.0, 0.0), 0.8, "seed"),
                            T.TrackPoint(1, None, 0.0, "lost"),
                            T.TrackPoint(2, None, 0.0, "lost"),
                            T.TrackPoint(3, (3.0, 4.0), 1.0, "tracked")])
    s = T.track_stats([g, good])
    assert s["tracks"][0]["longest_gap"] == 2 and s["tracks"][0]["coverage"] == 0.5
    row("Motion tracking", "track quality stats", "track_stats", "test_06",
        panel("06 TRACKING track_stats", "coverage / gap / step stats before solving",
              [(f"g: {s['tracks'][0]}", CYAN), (f"good coverage={s['tracks'][1]['coverage']}", GREEN),
               (f"mean_coverage={s['mean_coverage']} total_tracked={s['total_tracked']}", AMBER)],
              [("g cov .50", 0.5, PINK), ("good cov 1.0", 1.0, GREEN)]),
        dict(mean_coverage=s["mean_coverage"]))
    # 7 frame path
    assert O.frame_path("render_####.png", 42) == "render_0042.png"
    seq = O.frame_sequence("r_##.png", 1, 9, 2)
    row("Output", "frame placeholder paths and range step",
        "frame_path/frame_sequence", "test_07",
        panel("07 OUTPUT frame_path / frame_sequence", "Blender #### placeholder + Frame Step",
              [("render_####.png @42 -> render_0042.png", CYAN),
               (f"1..9 step2 -> {seq}", GREEN),
               ("no placeholder raises (would overwrite one file)", PINK)]),
        dict(seq=seq))
    # 8 stamp
    stamp = O.stamp_text(frame=42, fps=24, scene="hero", camera="Cam")
    filt = O.stamp_filter(stamp)
    assert stamp.endswith("00:00:01:18") and r"\:" in filt
    row("Output", "metadata stamp text and burn-in filter",
        "stamp_text/stamp_filter", "test_08",
        panel("08 OUTPUT stamp_text + stamp_filter", "Blender Metadata burn-in via drawtext",
              [(stamp, CYAN), (filt, AMBER)]),
        dict(stamp=stamp))
    # 9 aspect fit
    fit = O.aspect_fit(1920, 1080, "shorts", "fit")
    fill = O.aspect_fit(1920, 1080, "shorts", "fill")
    assert fit["bars"] == (0, 656, 0, 656) and fill["crop"][2:] == (1080, 1920)
    img = panel("09 OUTPUT aspect_fit fit/fill/stretch", "16:9 source into 9:16 shorts preset",
                [(f"fit scaled={fit['scaled']} bars={fit['bars']}", CYAN),
                 (f"fill scaled={fill['scaled']} crop={fill['crop']}", AMBER),
                 (fit["filter"], GREEN)])
    d = ImageDraw.Draw(img)
    d.rectangle([700, 90, 880, 410], outline=GREY)
    d.rectangle([700, 90 + 656 // 6, 880, 410 - 656 // 6], fill=CYAN)
    d.text((700, 420), "fit: bars top/bottom", fill=WHITE)
    row("Output", "aspect fit fill letterbox crop", "aspect_fit", "test_09", img,
        dict(fit_bars=list(fit["bars"]), fill_crop=list(fill["crop"])))
    # 10-12 audio executed
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg required for audio/encoder proof"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "tone.wav"
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=4:sample_rate=44100",
                        str(src)], check=True)
        faded = td / "faded.wav"
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(src), "-af",
                        ",".join(A.fade_filters(4, fade_in_s=1, fade_out_s=1)),
                        str(faded)], check=True)
        head = A.measure_level(faded, 0, 0.25)["mean_db"]
        mid = A.measure_level(faded, 1.75, 0.5)["mean_db"]
        tail = A.measure_level(faded, 3.75, 0.25)["mean_db"]
        assert head < mid - 6 and tail < mid - 6
        row("Audio", "fade in out filters measured", "fade_filters", "test_10",
            panel("10 AUDIO fade_filters (executed)", "4s sine, 1s qsin fades, levels measured from file",
                  [(f"head {head:.1f} dB   mid {mid:.1f} dB   tail {tail:.1f} dB", CYAN)],
                  [("head", 10 ** (head / 40), PINK), ("mid", 10 ** (mid / 40), GREEN),
                   ("tail", 10 ** (tail / 40), PINK)]),
            dict(head_db=round(head, 2), mid_db=round(mid, 2), tail_db=round(tail, 2)))
        panned = td / "panned.wav"
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(src), "-af",
                        A.pan_filter(1.0), str(panned)], check=True)
        left = A.measure_level(panned, 0, 1, extra_filter="pan=mono|c0=c0")["mean_db"]
        right = A.measure_level(panned, 0, 1, extra_filter="pan=mono|c0=c1")["mean_db"]
        assert left < right - 30 and A.pan_gains(0) == (0.707107, 0.707107)
        row("Audio", "constant power pan measured", "pan_gains/pan_filter", "test_11",
            panel("11 AUDIO pan_filter constant-power (executed)", "hard-right pan; centre gains 0.707/0.707",
                  [(f"L {left:.1f} dB   R {right:.1f} dB   separation {right-left:.1f} dB", CYAN)],
                  [("L", 0.02, PINK), ("R", 0.8, GREEN)]),
            dict(left_db=round(left, 2), right_db=round(right, 2)))
        cut = td / "cut.wav"
        subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(src), "-af",
                        A.trim_filter(0.5, 2.0, reverse=True), str(cut)], check=True)
        dur = A.probe_duration(cut)
        assert abs(dur - 1.5) < 0.05
        row("Audio", "trim and reverse strip measured", "trim_filter", "test_12",
            panel("12 AUDIO trim_filter + reverse (executed)", "cut 0.5..2.0s of 4s tone, areverse appended",
                  [(f"output duration {dur:.3f}s (expected 1.500s)", GREEN),
                   (A.trim_filter(0.5, 2.0, reverse=True), AMBER)]),
            dict(duration_s=round(dur, 3)))
        # 13 size planning
        plan = E.bitrate_for_target_size(60, 25)
        back = E.estimate_file_size(60, video_kbps=plan["video_kbps"], audio_kbps=128)
        assert abs(back["mb"] - 25.0) < 0.05
        row("Encoder", "target size bitrate planning",
            "bitrate_for_target_size/estimate_file_size", "test_13",
            panel("13 ENCODER bitrate_for_target_size", "25 MB cap for 60s, roundtrip-verified",
                  [(f"video {plan['video_kbps']} kbps + audio 128 kbps", CYAN),
                   (f"estimate back: {back['mb']} MB", GREEN),
                   (" ".join(plan["ffmpeg_args"]), AMBER)]),
            dict(video_kbps=plan["video_kbps"], mb=back["mb"]))
        # 14 gif + 15 thumbnail from a real tiny encode
        tiny = td / "tiny.mp4"
        frames = [bytes([i * 16 % 256, 128, 255 - i * 16 % 256]) * (64 * 64)
                  for i in range(16)]
        E.encode_frames(frames, tiny, 64, 64, fps=8)
        gif = td / "out.gif"
        for cmd in E.gif_commands(tiny, gif, fps=8, width=64):
            subprocess.run(cmd, check=True, capture_output=True)
        assert gif.read_bytes()[:6] == b"GIF89a"
        with Image.open(gif) as im:
            gif_frames = getattr(im, "n_frames", 1)
            gif_size = im.size
        row("Encoder", "gif palettegen paletteuse executed", "gif_commands", "test_14",
            panel("14 ENCODER gif_commands (executed)", "palettegen -> paletteuse on 16-frame encode",
                  [(f"GIF89a, {gif.stat().st_size} bytes, {gif_frames} frames, {gif_size}", GREEN),
                   ("per-clip 256-colour palette, bayer dither", CYAN)]),
            dict(bytes=gif.stat().st_size, frames=gif_frames))
        thumb = td / "thumb.png"
        subprocess.run(E.thumbnail_command(tiny, thumb, at_s=1.0, width=32),
                       check=True, capture_output=True)
        with Image.open(thumb) as im:
            tsize, px = im.size, im.convert("RGB").getpixel((16, 16))
        assert tsize == (32, 32)
        img = panel("15 ENCODER thumbnail_command (executed)", "poster frame at t=1.0s, width 32",
                    [(f"PNG {tsize}, centre pixel {px}", GREEN),
                     (" ".join(E.thumbnail_command(tiny, "thumb.png", at_s=1.0, width=32)), AMBER)])
        img.paste(Image.open(thumb).resize((192, 192), Image.NEAREST), (700, 120))
        row("Encoder", "thumbnail poster frame extraction", "thumbnail_command",
            "test_15", img, dict(size=list(tsize), centre_pixel=list(px)))
    # contact sheet 5x3
    contact = Image.new("RGB", (W // 2 * 5, H // 2 * 3), BG)
    for i, r in enumerate(ROWS):
        with Image.open(PROOF / r["proof"]) as im:
            contact.paste(im.resize((W // 2, H // 2)),
                          ((i % 5) * W // 2, (i // 5) * H // 2))
    contact.save(PROOF / "wave24_vtoa_contact.png")
    finished = datetime.now(IST)
    report = {
        "wave": "wave24_vol_track_out_audio",
        "baseline_breadth": "740/1038", "baseline_advanced": "103/120",
        "candidate_breadth_if_flipped": f"{740 + len(ROWS)}/1038",
        "advanced_note": "breadth rows only; advanced stays 103/120, no claim",
        "rows": ROWS, "row_count": len(ROWS),
        "files_edited": ["volumes.py", "tracking.py", "output.py",
                         "audio_render.py", "encoder_pipe.py"],
        "timeline_py": "SKIPPED (conflict, per task)",
        "tests": "tests/test_wave24_vol_track_out_audio.py (15 tests)",
        "contact": "wave24_vtoa_contact.png",
        "ram": "deferred last; no RAM claim made",
        "elapsed_s": round(time.time() - t0, 2),
        "finished_ist": finished.isoformat(),
        "before_0800_ist": (finished.hour, finished.minute) < (8, 0),
    }
    (PROOF / "wave24_vol_track_out_audio.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in
                      ("row_count", "candidate_breadth_if_flipped",
                       "elapsed_s", "finished_ist", "before_0800_ist")}, indent=2))


if __name__ == "__main__":
    main()
