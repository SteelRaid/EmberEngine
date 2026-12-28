"""Wave21 breadth6 isolated proofs: formats / output / timeline.

12 frozen rows, unflipped at breadth 481 (CHECKLIST-FINAL 457 + wave20
+24). Excluded: wave21 breadth1 units/check, breadth2 camera/lights,
breadth3 materials/textures/color, and all earlier breadth flips
(verified: none of these row names appear in proof/*breadth*.json).
Each panel isolates one row; metrics come from wave21_breadth6.run_all()
which asserts numerically against the real API before any PNG is drawn.
CHECKLIST-FINAL NOT edited. Local only, freeze 07:40 IST.
Writes proof/wave21_breadth6_*.png (12 + contact) + JSON.
Run: python3 proof_wave21_breadth6_isolated.py
"""
import json
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import wave21_breadth6 as b6  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = ((80, 200, 255), (255, 200, 80),
                            (110, 230, 140), (255, 110, 160))
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
SLUGS = ["01_format_registry", "02_magic_sniff", "03_obj_quad",
         "04_bvh_skeleton", "05_batch_resume", "06_batch_collision",
         "07_mux_still_loudnorm", "08_output_plan_catalogue",
         "09_timecode_roundtrip", "10_timeline_gaps",
         "11_ducking_filter", "12_marker_chapters"]
TESTS = ["test_wave21_format_registry_native_counts",
         "test_wave21_magic_sniff_overrides_extension",
         "test_wave21_obj_quad_negative_indices_groups",
         "test_wave21_bvh_skeleton_and_motion",
         "test_wave21_batch_resume_recovers",
         "test_wave21_batch_output_collision_refused",
         "test_wave21_mux_still_duration_loudnorm_flags",
         "test_wave21_output_plan_json_describe_catalogue",
         "test_wave21_timeline_timecode_round_trip",
         "test_wave21_timeline_gaps_detection",
         "test_wave21_audio_ducking_sidechain_filter",
         "test_wave21_marker_youtube_chapters_sorted"]


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def bar(d, x, y, w, frac, col, label):
    d.rectangle([x, y, x + w, y + 26], outline=GREY)
    d.rectangle([x, y, x + int(w * max(0.0, min(1.0, frac))), y + 26],
                fill=col)
    d.text((x, y + 32), label, fill=WHITE)


def lines(d, x, y, texts, col=WHITE, step=26):
    for i, t in enumerate(texts):
        d.text((x, y + i * step), str(t), fill=col)


def draw(i, row):
    m = row["metrics"]
    title = f"{i + 1:02d} {row['parent'].upper()}: {row['row']}"
    img, d = canvas(title, f"api {row['api']}  test {TESTS[i]}")
    if i == 0:
        bar(d, 60, 110, 700, m["native_import"] / 16, CYAN,
            f"native import {m['native_import']}")
        bar(d, 60, 210, 700, m["native_export"] / 16, GREEN,
            f"native export {m['native_export']}")
        bar(d, 60, 310, 700, m["external"] / 16, PINK,
            f"external {m['external']}: {', '.join(m['external_names'])}")
        lines(d, 60, 420, textwrap.wrap(
            " ".join(m["native_extensions"]), 78), GREY)
    elif i == 1:
        d.rectangle([60, 120, 420, 320], outline=AMBER, width=3)
        lines(d, 90, 160, [m["file"], "extension says: obj",
                           f"magic says: {m['detected']}"], AMBER, 40)
        d.polygon([(560, 320), (700, 140), (840, 320)], outline=CYAN,
                  width=3)
        lines(d, 560, 350, [f"loaded cube {m['vertices']}v {m['faces']}f",
                            f"bounds {m['bounds']}"], CYAN)
    elif i == 2:
        d.polygon([(120, 400), (460, 400), (460, 140), (120, 140)],
                  outline=CYAN, width=3)
        d.line([120, 400, 460, 140], fill=PINK, width=3)
        for x, y, lab in [(120, 400, "-4"), (460, 400, "-3"),
                          (460, 140, "-2"), (120, 140, "-1")]:
            d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=AMBER)
            d.text((x + 14, y - 8), lab, fill=AMBER)
        lines(d, 560, 180, [f"quad -> {m['faces']} triangles",
                            f"vertices {m['vertices']}",
                            f"normals {m['normals']}",
                            f"groups {m['groups']}"], WHITE, 40)
    elif i == 3:
        pts = [(300, 430), (300, 280), (300, 130)]
        d.line([pts[0], pts[2]], fill=CYAN, width=4)
        for (x, y), lab in zip(pts, ["Hips y=100", "Spine", "End y=120"]):
            d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=AMBER)
            d.text((x + 24, y - 8), lab, fill=WHITE)
        lines(d, 560, 180, [f"kind {m['kind']} (0 faces)",
                            f"joints {m['joints']}  channels "
                            f"{m['channels']}",
                            f"motion frames {m['motion_frames']}"], WHITE, 40)
    elif i == 4:
        for j, (name, state, col) in enumerate(
                [("a running -> pending", "resume", AMBER),
                 ("b done, file gone -> pending", "resume", AMBER),
                 ("c done, file ok -> done", "kept", GREEN)]):
            y = 120 + j * 110
            d.rectangle([60, y, 760, y + 64], outline=col, width=3)
            d.text((90, y + 22), name, fill=col)
        lines(d, 60, 470, [f"pending after resume: "
                           f"{m['pending_after_resume']}  total "
                           f"{m['total']}"], CYAN)
    elif i == 5:
        lines(d, 60, 110, ["add a/%06d.png -> a.mp4   OK",
                           "add a/%06d.png -> a.mp4   deduped (same id)",
                           "add other/%06d.png -> a.mp4   REFUSED"],
              WHITE, 44)
        lines(d, 60, 300, textwrap.wrap(m["collision_error"], 76), PINK)
        d.text((60, 430), f"total after dedupe: {m['total_after_dedupe']}",
               fill=GREEN)
    elif i == 6:
        lines(d, 60, 110, [f"still no duration: {m['still_error']}",
                           f"-loop {m['loop']}   -t {m['duration_flag']}"
                           f"   -y {m['overwrite']}"], AMBER, 44)
        lines(d, 60, 260, textwrap.wrap(m["loudnorm"], 76), CYAN)
        bar(d, 60, 380, 700, 14 / 24, GREEN, "loudnorm target -14 LUFS")
    elif i == 7:
        d.rectangle([60, 110, 300, 430], outline=CYAN, width=3)
        lines(d, 90, 150, ["shorts_4k", f"{m['plan_width']} wide",
                           f"{m['plan_frames']} frames",
                           "30s @ 60fps", "plan = JSON"], CYAN, 40)
        lines(d, 380, 130, ["presets:"] + textwrap.wrap(
            " ".join(m["presets"]), 44), WHITE)
        lines(d, 380, 300, ["looks:"] + textwrap.wrap(
            " ".join(m["looks"]), 44), AMBER)
    elif i == 8:
        lines(d, 60, 120, [f"frame {m['frame']} @30fps",
                           f"-> {m['timecode']}",
                           f"-> parse -> {m['frame']}  exact"], CYAN, 48)
        lines(d, 60, 330, [f"24fps {k} -> {v}" for k, v in
                           m["fps24_cases"].items()], WHITE, 36)
    elif i == 9:
        # channel strip: a 0-10, gap 10-30, b 30-40 (frames @10fps)
        for x0, x1, col, lab in [(60, 240, CYAN, "a.mp4 0-10"),
                                 (240, 600, PINK, "GAP 10-30 (20f)"),
                                 (600, 780, CYAN, "b.mp4 30-40")]:
            d.rectangle([x0, 200, x1, 290], fill=col if col != PINK else BG,
                        outline=col, width=3)
            d.text((x0 + 16, 232), lab, fill=WHITE if col != PINK else PINK)
        lines(d, 60, 350, [f"gaps(2) = {m['gaps']}",
                           f"duration {m['duration_frames']} frames"], WHITE,
              40)
    elif i == 10:
        # music level dips under voice
        pts = [(60, 180), (300, 180), (380, 340), (620, 340), (700, 180),
               (900, 180)]
        d.line(pts, fill=AMBER, width=4)
        d.rectangle([380, 120, 620, 150], fill=CYAN)
        d.text((400, 126), "voice", fill=BG)
        lines(d, 60, 400, textwrap.wrap(m["filter"], 80), CYAN)
        d.text((60, 470), f"threshold linear {m['threshold_linear']}",
               fill=WHITE)
    else:
        for j, chap in enumerate(m["youtube"]):
            y = 140 + j * 110
            d.ellipse([70, y, 110, y + 40], fill=GREEN)
            d.text((140, y + 10), chap, fill=WHITE)
        lines(d, 60, 400, [f"markers sorted: {m['markers']}",
                           f"ffmetadata START={m['ffmetadata_start_ms']}ms"
                           " title=Later"], GREY, 36)
    return img


def main():
    started = time.time()
    report = b6.run_all()          # asserts every row before drawing
    PROOF.mkdir(parents=True, exist_ok=True)
    panels = []
    for i, row in enumerate(report["rows"]):
        img = draw(i, row)
        name = f"wave21_breadth6_{SLUGS[i]}.png"
        img.save(PROOF / name)
        row["proof_png"] = name
        row["named_test"] = TESTS[i]
        row["prior_status"] = "API+TEST, NO INSPECTED PROOF"
        panels.append(img)
    contact = Image.new("RGB", (W // 2 * 3, H // 2 * 4), BG)
    for i, img in enumerate(panels):
        contact.paste(img.resize((W // 2, H // 2)),
                      ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave21_breadth6_contact.png")
    out = {"wave": "wave21_breadth6", "baseline_breadth": 481,
           "candidate_flip_to": 493,
           "excluded": "wave21 breadth1/2/3 + all earlier breadth flips; "
                       "row names absent from proof/*breadth*.json",
           "rows": report["rows"], "row_count": 12,
           "checks_all_true": True,
           "contact_png": "wave21_breadth6_contact.png",
           "checklist_final_edited": False,
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "freeze_ist": "07:40",
           "seconds": round(time.time() - started, 2)}
    (PROOF / "wave21_breadth6.json").write_text(
        json.dumps(out, indent=2) + "\n")
    print(json.dumps({"rows": 12, "checks_all_true": True,
                      "seconds": out["seconds"],
                      "contact": "proof/wave21_breadth6_contact.png"}))


if __name__ == "__main__":
    main()
