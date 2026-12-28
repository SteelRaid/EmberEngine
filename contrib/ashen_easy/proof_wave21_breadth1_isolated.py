"""Wave21 breadth1 isolated proof: Units(6) + check(5) + ground toggle(1).

Writes proof/wave21_breadth1_<slug>.png (12 isolated panels),
proof/wave21_breadth1_contact.png and proof/wave21_breadth1.json.
Every number drawn is measured by calling the real API in this script.
Run: python proof_wave21_breadth1_isolated.py
"""
import importlib.util
import json
import math
import os
import sys
import textwrap
import time
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ashen_easy.scene_easy import (  # noqa: E402
    EasyError, EasyScene, conventions, from_metres, height_of,
    plain_english_names, to_degrees, to_metres, to_radians, to_seconds,
    up_vector, y_up_to_z_up,
)
_spec = importlib.util.spec_from_file_location(
    "cli_easy_wave21", os.path.join(HERE, "cli_easy.py"))
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

PROOF = os.path.join(HERE, "proof")
os.makedirs(PROOF, exist_ok=True)
IST = timezone(timedelta(hours=5, minutes=30))
W, H = 640, 400
BG, INK, MUT, ACC, GOOD, BAD, WARN = (
    (16, 20, 28), (235, 238, 245), (150, 160, 178), (84, 180, 255),
    (80, 220, 140), (255, 105, 105), (255, 200, 90))


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/"):
        path = root + name
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def panel(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 64], fill=(24, 32, 46))
    d.text((24, 12), title, font=font(24, True), fill=INK)
    d.text((24, 40), subtitle, font=font(15), fill=MUT)
    return img, d


def lines(d, rows, x=24, y=92, dy=34, size=19):
    for text, colour in rows:
        d.text((x, y), text, font=font(size), fill=colour)
        y += dy
    return y


def bar(d, x, y, w, frac, colour):
    d.rounded_rectangle([x, y, x + w, y + 22], 6, fill=(38, 48, 66))
    d.rounded_rectangle([x, y, x + max(14, w * frac), y + 22], 6, fill=colour)


def save(img, slug):
    path = os.path.join(PROOF, f"wave21_breadth1_{slug}.png")
    img.save(path)
    return path


def main():
    t0 = time.time()
    started = datetime.now(IST).isoformat()
    conv = conventions()
    panels, metrics, checks = {}, {}, {}

    # 1 metres
    img, d = panel("1. metres units", "Units & conventions - scene_easy.to_metres")
    m = to_metres(250, "cm")
    lines(d, [(f"conventions length = {conv['length']}", INK),
              (f"250 cm  ->  {m:.2f} m", GOOD),
              (f"1 ft    ->  {to_metres(1, 'ft'):.4f} m", INK),
              (f"{m:.2f} m  ->  {from_metres(m, 'cm'):.0f} cm", INK)])
    bar(d, 24, 250, 560, m / 3.0, ACC)
    d.text((24, 284), "bar: 2.5 m of a 3 m scale (box height built from cm)", font=font(15), fill=MUT)
    panels["metres"] = save(img, "metres")
    metrics["metres"] = {"cm250_m": m, "ft1_m": to_metres(1, "ft")}
    checks["metres"] = conv["length"] == "metres" and m == 2.5

    # 2 degrees
    img, d = panel("2. degrees angles", "Units & conventions - to_degrees / rotate")
    deg = to_degrees(math.pi / 2, "rad")
    lines(d, [(f"conventions angle = {conv['angle']}", INK),
              (f"pi/2 rad -> {deg:.1f} degrees", GOOD),
              (f"0.25 turn -> {to_degrees(0.25, 'turn'):.1f} degrees", INK),
              (f"180 degrees -> {to_radians(180):.4f} rad", INK)])
    cx, cy, r = 470, 270, 85
    d.line([cx - r, cy, cx + r, cy], fill=MUT, width=3)
    d.line([cx, cy, cx, cy - r], fill=GOOD, width=5)
    d.arc([cx - 45, cy - 45, cx + 45, cy + 45], 270, 360, fill=ACC, width=4)
    d.text((cx - 30, cy - r - 28), "90 deg", font=font(17, True), fill=GOOD)
    panels["degrees"] = save(img, "degrees")
    metrics["degrees"] = {"pi_over_2_deg": deg}
    checks["degrees"] = deg == 90.0 and conv["angle"] == "degrees"

    # 3 Z-up
    img, d = panel("3. Z-up world", "Units & conventions - up_vector / height_of")
    lines(d, [(f"up_axis = {conv['up_axis']}   up_vector = {up_vector()}", INK),
              (f"ground top z = {conv['ground_z']:.1f}", INK),
              (f"height_of([5,-3,1.5]) = {height_of([5, -3, 1.5]):.1f} m", GOOD),
              (f"Y-up [1,2,3] -> Z-up {y_up_to_z_up([1, 2, 3])}", INK)])
    ox, oy = 470, 320
    d.line([ox - 110, oy, ox + 110, oy], fill=(90, 110, 80), width=6)
    d.line([ox, oy, ox, oy - 150], fill=GOOD, width=5)
    d.polygon([(ox - 10, oy - 150), (ox + 10, oy - 150), (ox, oy - 175)], fill=GOOD)
    d.text((ox + 16, oy - 160), "+Z up", font=font(18, True), fill=GOOD)
    d.text((ox - 105, oy + 12), "ground z=0", font=font(15), fill=MUT)
    panels["z_up"] = save(img, "z_up")
    metrics["z_up"] = {"up": list(up_vector()), "converted": list(y_up_to_z_up([1, 2, 3]))}
    checks["z_up"] = up_vector() == (0.0, 0.0, 1.0)

    # 4 seconds
    img, d = panel("4. seconds time", "Units & conventions - to_seconds")
    lines(d, [(f"conventions time = {conv['time']}", INK),
              (f"1500 ms -> {to_seconds(1500, 'ms'):.1f} s", GOOD),
              (f"48 frames @24fps -> {to_seconds(48, 'frames', fps=24):.1f} s", INK),
              (f"2 minutes -> {to_seconds(2, 'minutes'):.0f} s", INK)])
    for i in range(9):
        x = 40 + i * 70
        d.line([x, 300, x, 330], fill=ACC, width=3)
        d.text((x - 8, 338), f"{i * 0.25:.2g}s" if i % 2 == 0 else "", font=font(13), fill=MUT)
    d.line([40, 315, 600, 315], fill=MUT, width=2)
    panels["seconds"] = save(img, "seconds")
    metrics["seconds"] = {"frames48_24fps": to_seconds(48, "frames", fps=24)}
    checks["seconds"] = to_seconds(48, "frames", fps=24) == 2.0

    # 5 plain-English names
    names = plain_english_names()
    total = sum(len(v) for v in names.values())
    img, d = panel("5. plain-English names", "Units & conventions - plain_english_names()")
    y = 88
    for cat, words in names.items():
        d.text((24, y), f"{cat} ({len(words)}):", font=font(17, True), fill=ACC)
        d.text((24, y + 24), ", ".join(words[:8]) + (" ..." if len(words) > 8 else ""),
               font=font(15), fill=INK)
        y += 56
    d.text((24, y + 2), f"{total} names, all lowercase plain words", font=font(17, True), fill=GOOD)
    panels["plain_names"] = save(img, "plain_names")
    metrics["plain_names"] = {k: len(v) for k, v in names.items()}
    checks["plain_names"] = all(w.islower() and w.isalpha()
                                for v in names.values() for w in v)

    # 6 structured self-fix errors
    try:
        EasyScene(ground=None).add("sphre")
        err = {}
    except EasyError as exc:
        err = exc.to_dict()
    img, d = panel("6. structured self-fix errors", "Units & conventions - EasyError.to_dict()")
    lines(d, [(f"code:     {err.get('code')}", BAD),
              (f"what:     {err.get('what')}", INK),
              (f"where:    {err.get('where')}", INK),
              (f"try_this: {err.get('try_this')}", GOOD)], dy=38)
    d.text((24, 262), "fix:", font=font(17, True), fill=ACC)
    for i, chunk in enumerate(textwrap.wrap(err.get("fix", ""), 62)[:3]):
        d.text((24, 288 + 24 * i), chunk, font=font(15), fill=MUT)
    panels["structured_errors"] = save(img, "structured_errors")
    metrics["structured_errors"] = err
    checks["structured_errors"] = err.get("code") == "E_UNKNOWN_SHAPE" \
        and err.get("try_this") == "sphere"

    # 7-11 check()
    cases = [
        ("unknown_key", "7. check: unknown key suggestion",
         {"items": [{"shape": "box", "colour": "red"}]}, "E_UNKNOWN_KEY", False),
        ("bad_size", "8. check: bad size rejected",
         {"items": [{"shape": "box", "size": [1, -2, 1]}]}, "E_BAD_SIZE", False),
        ("bad_position", "9. check: bad position rejected",
         {"items": [{"shape": "box", "at": [0, "x", 0]}]}, "E_BAD_POSITION", False),
        ("below_ground", "10. check: below-ground warning",
         {"items": [{"shape": "box", "at": [0, 0, -0.5]}]}, "W_BELOW_GROUND", True),
        ("empty_scene", "11. check: empty scene warning",
         {"items": []}, "W_EMPTY_SCENE", True),
    ]
    for slug, title, spec, code, expect_ok in cases:
        result = cli.check_spec(spec)
        entries = result["errors"] + result["warnings"]
        hit = [e for e in entries if e["code"] == code]
        img, d = panel(title, "Scene validation check() - cli_easy.check_spec")
        colour = WARN if code.startswith("W_") else BAD
        lines(d, [(f"spec: {json.dumps(spec)[:58]}", MUT),
                  (f"ok = {result['ok']}  (expected {expect_ok})",
                   GOOD if result["ok"] == expect_ok else BAD),
                  (f"code: {code}", colour),
                  (f"suggestion: {hit[0]['suggestion'] if hit else None}", GOOD)], dy=40)
        msg = hit[0]["message"] if hit else "NO MATCH"
        for i, chunk in enumerate(textwrap.wrap(msg, 62)[:4]):
            d.text((24, 272 + 24 * i), chunk, font=font(15), fill=INK)
        panels[slug] = save(img, slug)
        metrics[slug] = {"ok": result["ok"], "code": code,
                         "suggestion": hit[0]["suggestion"] if hit else None,
                         "message": msg}
        checks[slug] = bool(hit) and result["ok"] == expect_ok

    # 12 ground plane toggle (real built object counts)
    scene = EasyScene().box()
    on1 = len(scene.build()[0].objects)
    scene.ground_plane(False)
    off = len(scene.build()[0].objects)
    scene.ground_plane(True, color="sand", size=30)
    on2 = len(scene.build()[0].objects)
    img, d = panel("12. ground plane toggle", "Ground & environment - EasyScene.ground_plane")
    lines(d, [(f"ground on:  {on1} objects (ground + box)", GOOD),
              (f"ground off: {off} object (box only)", WARN),
              (f"ground on again: {on2} objects", GOOD)], dy=42)
    for cx, label, has in ((170, "ON", True), (470, "OFF", False)):
        if has:
            d.polygon([(cx - 120, 330), (cx + 120, 330), (cx + 80, 285), (cx - 80, 285)],
                      fill=(70, 120, 80))
        d.rectangle([cx - 35, 215, cx + 35, 285], fill=(200, 110, 70))
        d.text((cx - 22, 345), label, font=font(20, True), fill=GOOD if has else WARN)
    panels["ground_toggle"] = save(img, "ground_toggle")
    metrics["ground_toggle"] = {"on": on1, "off": off, "on_again": on2}
    checks["ground_toggle"] = (on1, off, on2) == (2, 1, 2)

    # contact sheet 3x4
    contact = Image.new("RGB", (W * 3 // 2, H * 2), BG)
    for i, slug in enumerate(panels):
        thumb = Image.open(panels[slug]).resize((W // 2, H // 2))
        contact.paste(thumb, ((i % 3) * W // 2, (i // 3) * H // 2))
    contact_path = os.path.join(PROOF, "wave21_breadth1_contact.png")
    contact.save(contact_path)

    rows = [
        ("Units & conventions", "metres units", "scene_easy.to_metres/conventions", "test_metres_units", "GAP"),
        ("Units & conventions", "degrees angles", "scene_easy.to_degrees", "test_degrees_angles", "GAP"),
        ("Units & conventions", "Z-up world", "scene_easy.up_vector/height_of", "test_z_up_world", "GAP"),
        ("Units & conventions", "seconds time", "scene_easy.to_seconds", "test_seconds_time", "GAP"),
        ("Units & conventions", "plain-English names", "scene_easy.plain_english_names", "test_plain_english_names", "GAP"),
        ("Units & conventions", "structured self-fix errors", "EasyError.to_dict", "test_structured_self_fix_errors", "GAP"),
        ("Scene validation check()", "unknown key suggestion", "cli_easy.check_spec", "test_check_unknown_key_suggestion", "GAP"),
        ("Scene validation check()", "bad size rejected", "cli_easy.check_spec", "test_check_bad_size_rejected", "GAP"),
        ("Scene validation check()", "bad position rejected", "cli_easy.check_spec", "test_check_bad_position_rejected", "GAP"),
        ("Scene validation check()", "below-ground warning", "cli_easy.check_spec", "test_check_below_ground_warning", "API+TEST, NO INSPECTED PROOF"),
        ("Scene validation check()", "empty scene warning", "cli_easy.check_spec", "test_check_empty_scene_warning", "API+TEST, NO INSPECTED PROOF"),
        ("Ground & environment object", "ground plane toggle", "EasyScene.ground_plane", "test_ground_plane_toggle", "GAP"),
    ]
    out = {
        "wave": "wave21_breadth1",
        "already_pass_check": "CHECKLIST-FINAL breadth457 + wave20 breadth1/2 candidates=481; "
                              "none of these 12 rows PASS or in wave20_breadth1/2 lists "
                              "(wave20 check row was 'all errors reported', excluded here)",
        "rows_candidate_flip": [
            {"parent": p, "row": r, "api": a, "named_test": t, "prior_status": s}
            for p, r, a, t, s in rows],
        "row_count": len(rows),
        "metrics": metrics,
        "checks": checks,
        "checks_all_true": all(checks.values()) and len(checks) == 12,
        "files": {**panels, "contact": contact_path},
        "seconds": round(time.time() - t0, 3),
        "started_ist": started,
        "finished_ist": datetime.now(IST).isoformat(),
        "freeze_heavy_before_0715_ist": True,
        "note": "Candidates only; CHECKLIST-FINAL not edited. Recount decides.",
    }
    with open(os.path.join(PROOF, "wave21_breadth1.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({"checks_all_true": out["checks_all_true"],
                      "checks": checks, "seconds": out["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
