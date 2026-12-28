"""Wave22 breadth11 isolated proofs: 12 rows, parents at 5/6 first.

All 12 were API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL (457/1038)
and none appear in any wave21 (or earlier breadth) proof JSON on disk;
no wave22 file was on disk when frozen. Baseline if wave21 breadth1-8
(96 rows) flips: 577/1038. Six parents close 5/6 -> 6/6 (Object
placement, Bezier curves, Curve through points / routes, Timeline
strips, Audio strips / ducking, Timeline plan export); Rocks preset,
Profile extrusion, Output presets close 4/6 -> 6/6 (Rocks tally counts
wave21 breadth7 rock color variation). Each panel isolates one row,
asserts numerically against the real API before drawing, and draws the
measured values. Existing API only, no shared file edited.
CHECKLIST-FINAL NOT edited. Local only.
Writes proof/wave22_breadth11_*.png (12 + contact) + JSON.
Run: python3 proof_wave22_breadth11_isolated.py
"""
import io
import json
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import cli_easy, output as o  # noqa: E402
from ashen_easy.scene_easy import EasyScene  # noqa: E402
from ashen_easy.scatter import add_rocks, rocks  # noqa: E402
from ashen_easy.timeline import (Strip, Timeline, TimelineError,  # noqa: E402
                                 audio_strip, cheat_sheet, describe)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), \
    (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave22_breadth11_{slug}.png")
    return f"wave22_breadth11_{slug}.png"


def lines(d, text, x, y, fill=WHITE, width=95, dy=22):
    for line in textwrap.wrap(text, width):
        d.text((x, y), line, fill=fill)
        y += dy
    return y


def bar(d, x, y, w, h, frac, col, label):
    d.rectangle([x, y, x + w, y + h], outline=GREY)
    d.rectangle([x, y, x + w * frac, y + h], fill=col)
    d.text((x, y + h + 6), label, fill=WHITE)


def p01_size_params(m):
    shot = EasyScene()
    heights = [shot.add("box", size=(1, 1, 2.5)),
               shot.add("sphere", radius=0.75),
               shot.add("cylinder", radius=0.5, height=3)]
    assert heights == [2.5, 1.5, 3.0], heights
    assert EasyScene().add("sphere", radius=2) == 4.0
    img, d = canvas("01 OBJECT PLACEMENT: size radius height params",
                    "add() returns the height each param set: "
                    "size z, 2*radius, height")
    ground = 440
    d.line([40, ground, 920, ground], fill=GREY, width=2)
    specs = [("box size=(1,1,2.5)", heights[0], CYAN, "rect"),
             ("sphere radius=0.75", heights[1], AMBER, "ellipse"),
             ("cylinder height=3", heights[2], GREEN, "rect")]
    for i, (label, hgt, col, shape) in enumerate(specs):
        x = 120 + i * 280
        px = hgt * 100
        if shape == "ellipse":
            d.ellipse([x, ground - px, x + px, ground], fill=col)
        else:
            d.rectangle([x, ground - px, x + 150, ground], fill=col)
        d.text((x, ground + 12), label, fill=WHITE)
        d.text((x, ground - px - 24), f"height {hgt}", fill=col)
    d.text((40, 490), "radius=2 sphere control -> height 4.0 exact",
           fill=GREEN)
    m["metrics"] = {"heights": heights, "sphere_radius2_height": 4.0}
    return save(img, "01_size_radius_height_params")


def p02_bare_list(m):
    spec = cli_easy.normalize_spec([{"shape": "sphere"}])
    assert spec["items"] == [{"shape": "sphere"}]
    assert spec["preset"] is None
    check = cli_easy.check_spec([{"shape": "sphere"}])
    assert check == {"ok": True, "errors": [], "warnings": []}, check
    img, d = canvas("02 SCENE SAVE/LOAD: bare list spec",
                    "a bare item list is a valid spec: defaults "
                    "filled, check ok")
    d.text((60, 100), 'input:  [{"shape": "sphere"}]', fill=AMBER)
    y = 150
    for key in ("preset", "lighting", "ground", "width", "height",
                "items", "warnings"):
        d.text((60, y), f"{key}: {spec[key]!r}", fill=WHITE)
        y += 34
    d.ellipse([640, 160, 820, 340], fill=CYAN)
    d.text((640, 355), "the one sphere item", fill=WHITE)
    d.text((60, 470), f"check_spec -> {check}", fill=GREEN)
    m["metrics"] = {"items": spec["items"], "preset": None,
                    "lighting": spec["lighting"], "check_ok": True}
    return save(img, "02_bare_list_spec")


def p03_stdin(m):
    payload = json.dumps({"items": [{"shape": "box"},
                                     {"shape": "sphere"}]})
    old = sys.stdin
    sys.stdin = io.StringIO(payload)
    try:
        spec = cli_easy.load_spec("-")
    finally:
        sys.stdin = old
    shapes = [i["shape"] for i in spec["items"]]
    assert shapes == ["box", "sphere"], shapes
    img, d = canvas("03 SCENE SAVE/LOAD: stdin spec",
                    "load_spec('-') reads the scene JSON from stdin")
    d.text((60, 100), "stdin:", fill=AMBER)
    lines(d, payload, 60, 130, fill=WHITE)
    d.rectangle([160, 300, 340, 440], fill=CYAN)
    d.text((160, 455), "box (item 1)", fill=WHITE)
    d.ellipse([520, 300, 660, 440], fill=AMBER)
    d.text((520, 455), "sphere (item 2)", fill=WHITE)
    d.text((60, 500), f"loaded shapes in order: {shapes}", fill=GREEN)
    m["metrics"] = {"shapes": shapes, "items": len(shapes)}
    return save(img, "03_stdin_spec")


def p04_source_too_short(m):
    bad = Timeline().add(Strip(name="fast", duration_frames=100,
                               speed=2.0, trim_start_frames=10,
                               source_duration_frames=150))
    issues = bad.validate()
    assert len(issues) == 1 and "210" in issues[0] and "150" in issues[0]
    ok = Timeline().add(Strip(name="ok", duration_frames=100, speed=2.0,
                              trim_start_frames=10,
                              source_duration_frames=210))
    assert ok.validate() == []
    img, d = canvas("04 TIMELINE STRIPS: source too short flagged",
                    "trim 10 + 100 frames x speed 2.0 needs 210 "
                    "source frames")
    bar(d, 60, 120, 840, 44, 210 / 210, CYAN, "needed 210 frames")
    bar(d, 60, 220, 840, 44, 150 / 210, PINK,
        "source 150 frames -> flagged")
    bar(d, 60, 320, 840, 44, 210 / 210, GREEN,
        "control source 210 -> validate() == []")
    lines(d, issues[0], 60, 425, fill=AMBER)
    m["metrics"] = {"needed_frames": 210, "source_frames": 150,
                    "issues": 1, "control_issues": 0}
    return save(img, "04_source_too_short_flagged")


def p05_mute_fade(m):
    assert audio_strip(mute=True).ffmpeg_filters() == ["volume=0"]
    try:
        audio_strip(fade_out_frames=30).ffmpeg_filters()
        raise AssertionError("fade without duration not rejected")
    except TimelineError as exc:
        err = str(exc)
    faded = audio_strip(fade_out_frames=30).ffmpeg_filters(
        fps=30, duration_frames=300)
    assert faded == ["afade=t=out:st=9:d=1"], faded
    img, d = canvas("05 AUDIO STRIPS: mute fade duration",
                    "mute -> volume=0; fade-out needs duration_frames "
                    "to place the fade")
    # volume envelope: full until 9s, fade to 0 at 10s
    pts = [(80, 200), (800, 200), (880, 380), (880, 380)]
    d.line([(80, 380), (880, 380)], fill=GREY, width=2)
    d.line(pts[:3], fill=CYAN, width=4)
    d.text((80, 170), "volume 1.0", fill=WHITE)
    d.text((760, 395), "9s -> 10s fade", fill=AMBER)
    d.text((80, 90), "mute filters: ['volume=0']", fill=GREEN)
    lines(d, f"no duration: TimelineError: {err}", 80, 440, fill=PINK)
    d.text((80, 495), f"with duration: {faded}", fill=GREEN)
    m["metrics"] = {"mute_filters": ["volume=0"],
                    "fade_filters": faded, "error_without_duration": True}
    return save(img, "05_mute_fade_duration")


def p06_describe_cheat(m):
    cat = describe()
    assert "crossfade" in cat["transition_kinds"]
    assert "youtube" in cat["loudnorm_presets"]
    json.dumps(cat)
    sheet = cheat_sheet()
    assert "crossfade" in sheet and "duck_music_under_voice" in sheet
    img, d = canvas("06 TIMELINE PLAN: describe cheat_sheet",
                    "describe() catalogue is JSON; cheat_sheet() shows "
                    "the one-call vocabulary")
    y = 90
    for key, val in cat.items():
        n = len(val)
        d.text((60, y), f"{key}: {n} entries", fill=CYAN)
        y += 28
    y += 14
    for line in sheet.splitlines()[:7]:
        d.text((60, y), line[:88], fill=WHITE)
        y += 24
    d.text((60, 495), f"cheat_sheet {len(sheet)} chars; "
           f"{len(cat['transition_kinds'])} transition kinds, "
           f"{len(cat['loudnorm_presets'])} loudnorm presets",
           fill=GREEN)
    m["metrics"] = {"describe_keys": list(cat),
                    "transition_kinds": len(cat["transition_kinds"]),
                    "loudnorm_presets": len(cat["loudnorm_presets"]),
                    "cheat_sheet_chars": len(sheet)}
    return save(img, "06_describe_cheat_sheet")


def p07_add_rocks(m):
    easy = EasyScene()
    added = add_rocks(easy, count=10, seed=2)
    assert len(added) == 10
    scene, _camera = easy.build()
    assert len(scene.objects) == 11
    items = rocks(count=40, seed=11).to_items()
    assert all(it["material"] == "stone" for it in items)
    assert all(it["at"][2] < 0 for it in items)
    img, d = canvas("07 ROCKS: add_rocks",
                    "add_rocks(scene, count=10) -> 10 rocks; built "
                    "scene = ground + 10")
    for it in items:  # top-down map of the 40-rock seeded field
        x = 480 + it["at"][0] * 34
        y = 290 + it["at"][1] * 20
        r = 8 + it["scale"][0] * 10
        d.ellipse([x - r, y - r * 0.7, x + r, y + r * 0.7],
                  fill=(125, 118, 108), outline=GREY)
    d.text((40, 480), "40 seeded rocks top-down: all material=stone, "
           "all sunk at[2] < 0", fill=GREEN)
    m["metrics"] = {"added": 10, "scene_objects": len(scene.objects),
                    "field_rocks": 40, "all_stone": True,
                    "all_sunk": True}
    return save(img, "07_add_rocks")


def p08_rock_scale(m):
    items = rocks(count=40, seed=11).to_items()
    sx = [it["scale"][0] for it in items]
    sz = [it["scale"][2] for it in items]
    assert len(set(round(v, 6) for v in sx)) == 40
    assert 0.4 < min(sx) and max(sx) < 1.9
    assert max(sx) / min(sx) > 3.0
    assert all(z < x for x, z in zip(sx, sz))
    again = rocks(count=40, seed=11).to_items()
    assert [it["scale"] for it in again] == [it["scale"] for it in items]
    img, d = canvas("08 ROCKS: rock scale range",
                    "40 seeded rocks: every scale distinct, flattened "
                    "(sz < sx), reproducible")
    for x, z in zip(sx, sz):
        px = 90 + x * 400
        py = 440 - z * 260
        d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=AMBER)
    d.line([(90, 440), (850, 440)], fill=GREY, width=2)
    d.text((90, 455), f"sx {min(sx):.2f} .. {max(sx):.2f} "
           f"(ratio {max(sx) / min(sx):.1f}x)", fill=WHITE)
    d.text((90, 90), f"sz {min(sz):.2f} .. {max(sz):.2f}, always < sx",
           fill=CYAN)
    m["metrics"] = {"rocks": 40, "sx_min": round(min(sx), 3),
                    "sx_max": round(max(sx), 3),
                    "sz_min": round(min(sz), 3),
                    "sz_max": round(max(sz), 3),
                    "distinct_sx": 40, "seeded_reproducible": True}
    return save(img, "08_rock_scale_range")


def p09_shorts_ui(m):
    area = o.safe_area("shorts", "shorts_ui")
    assert area.margins == {"left": 43, "top": 134, "right": 162,
                            "bottom": 384}
    assert (area.rect.width, area.rect.height) == (875, 1402)
    assert area.rect.bottom < 1920 and area.rect.right < 1080
    img, d = canvas("09 SAFE AREAS: shorts ui rect",
                    "1080x1920 Shorts: safe rect clears top bar, "
                    "action rail and bottom UI")
    # phone outline scaled 1080x1920 -> 270x480 at x=340
    px, py, sc = 340, 55, 0.25
    d.rectangle([px, py, px + 1080 * sc, py + 1920 * sc],
                outline=WHITE, width=3)
    r = area.rect
    d.rectangle([px + r.x * sc, py + r.y * sc,
                 px + r.right * sc, py + r.bottom * sc],
                fill=(40, 90, 70), outline=GREEN, width=3)
    d.text((60, 120), f"margins {area.margins}", fill=WHITE)
    d.text((60, 160), f"rect x={r.x} y={r.y}", fill=CYAN)
    d.text((60, 195), f"w={r.width} h={r.height}", fill=CYAN)
    d.text((60, 230), f"right {r.right} < 1080", fill=GREEN)
    d.text((60, 265), f"bottom {r.bottom} < 1920", fill=GREEN)
    d.text((660, 120), "right 162px:", fill=AMBER)
    d.text((660, 150), "action rail", fill=AMBER)
    d.text((660, 200), "bottom 384px:", fill=AMBER)
    d.text((660, 230), "caption / UI", fill=AMBER)
    m["metrics"] = {"margins": area.margins,
                    "rect": [r.x, r.y, r.width, r.height],
                    "right": r.right, "bottom": r.bottom}
    return save(img, "09_shorts_ui_rect")


def p10_unknown_kind(m):
    try:
        o.safe_area("shorts", "everywhere")
        raise AssertionError("unknown kind not rejected")
    except ValueError as exc:
        err = str(exc)
    assert "unknown safe-area kind" in err
    for kind in o.SAFE_AREA_KINDS:
        assert kind in err
        o.safe_area("shorts", kind)  # every listed kind works
    img, d = canvas("10 SAFE AREAS: unknown kind rejected",
                    "bad kind raises ValueError listing every "
                    "valid kind")
    d.text((60, 110), "safe_area('shorts', 'everywhere')", fill=PINK)
    lines(d, err, 60, 150, fill=WHITE)
    y = 260
    for kind in o.SAFE_AREA_KINDS:
        a = o.safe_area("shorts", kind)
        d.text((60, y), f"{kind:10s} rect {a.rect.width}x"
               f"{a.rect.height} at ({a.rect.x},{a.rect.y})",
               fill=GREEN)
        y += 36
    m["metrics"] = {"kinds": list(o.SAFE_AREA_KINDS), "error": err}
    return save(img, "10_unknown_kind_rejected")


def p11_aliases(m):
    assert o.get_preset("9:16").name == "shorts"
    assert o.get_preset("16:9").name == "film"
    for alias, canonical in o._PRESET_ALIASES.items():
        assert o.get_preset(alias).name == canonical
    custom = o.get_preset({"width": 720, "height": 1280, "fps": 30})
    assert (custom.width, custom.height) == (720, 1280)
    assert o.get_preset(o.get_preset("shorts").to_dict()) == \
        o.get_preset("shorts")
    img, d = canvas("11 OUTPUT PRESETS: aliases dict roundtrip",
                    f"{len(o._PRESET_ALIASES)} aliases resolve to "
                    "canonical presets; dict roundtrips exact")
    y = 95
    for alias, canonical in list(o._PRESET_ALIASES.items())[:7]:
        p = o.get_preset(alias)
        d.text((60, y), f"{alias:14s} -> {canonical:10s} "
               f"{p.width}x{p.height}@{p.fps}", fill=WHITE)
        # aspect thumbnail
        tw = 34 if p.width > p.height else 20
        th = 20 if p.width > p.height else 34
        d.rectangle([640, y - 4, 640 + tw, y - 4 + th], outline=CYAN)
        y += 34
    d.text((60, y + 10), "dict {720x1280@30} -> custom preset; "
           "shorts to_dict -> get_preset == shorts", fill=GREEN)
    m["metrics"] = {"aliases": len(o._PRESET_ALIASES),
                    "all_resolve": True, "dict_roundtrip": True,
                    "custom": [720, 1280, 30]}
    return save(img, "11_aliases_dict_roundtrip")


def p12_invalid_preset(m):
    errors = []
    for make in (lambda: o.get_preset("imax_70mm"),
                 lambda: o.custom_preset(1079, 1920, 60),
                 lambda: o.custom_preset(1080, 1920, 0)):
        try:
            make()
            raise AssertionError("invalid preset not rejected")
        except ValueError as exc:
            errors.append(str(exc))
    assert "unknown preset" in errors[0] and "shorts" in errors[0]
    img, d = canvas("12 OUTPUT PRESETS: invalid preset rejected",
                    "unknown name, odd dims and fps=0 all raise "
                    "ValueError with the fix")
    labels = ["get_preset('imax_70mm')", "custom_preset(1079, 1920, 60)",
              "custom_preset(1080, 1920, 0)"]
    y = 100
    for label, err in zip(labels, errors):
        d.text((60, y), label, fill=PINK)
        y = lines(d, err, 60, y + 24, fill=WHITE) + 20
    m["metrics"] = {"rejected": 3, "errors": errors}
    return save(img, "12_invalid_preset_rejected")


ROWS = [
    ("Object placement", "size radius height params", "5/6 -> 6/6 DONE",
     "test_wave22_size_radius_height_params", p01_size_params),
    ("Scene save/load", "bare list spec", "4/6 -> 5/6",
     "test_wave22_bare_list_spec", p02_bare_list),
    ("Scene save/load", "stdin spec", "5/6 -> 6/6 DONE",
     "test_wave22_stdin_spec", p03_stdin),
    ("Timeline strips", "source too short flagged", "5/6 -> 6/6 DONE",
     "test_wave22_source_too_short_flagged", p04_source_too_short),
    ("Audio strips / ducking", "mute fade duration", "5/6 -> 6/6 DONE",
     "test_wave22_mute_fade_duration", p05_mute_fade),
    ("Timeline plan export", "describe cheat_sheet", "5/6 -> 6/6 DONE",
     "test_wave22_describe_cheat_sheet", p06_describe_cheat),
    ("Rocks preset", "add_rocks", "4/6 -> 5/6",
     "test_wave22_add_rocks", p07_add_rocks),
    ("Rocks preset", "rock scale range", "5/6 -> 6/6 DONE",
     "test_wave22_rock_scale_range", p08_rock_scale),
    ("Safe areas / captions", "shorts ui rect", "4/6 -> 5/6",
     "test_wave22_shorts_ui_rect", p09_shorts_ui),
    ("Safe areas / captions", "unknown kind rejected",
     "5/6 -> 6/6 DONE", "test_wave22_unknown_kind_rejected",
     p10_unknown_kind),
    ("Output presets", "aliases dict roundtrip", "4/6 -> 5/6",
     "test_wave22_aliases_dict_roundtrip", p11_aliases),
    ("Output presets", "invalid preset rejected", "5/6 -> 6/6 DONE",
     "test_wave22_invalid_preset_rejected", p12_invalid_preset),
]


def main():
    t0 = time.time()
    rows, panels = [], []
    for parent, sub, tally, test, fn in ROWS:
        m = {}
        png = fn(m)
        panels.append(png)
        rows.append({"parent": parent, "sub_feature": sub,
                     "checklist_status_before":
                     "API+TEST, NO INSPECTED PROOF",
                     "parent_tally_if_flipped": tally,
                     "named_test": test, "metrics": m["metrics"],
                     "proof_png": png})
        print("ok", png)
    contact = Image.new("RGB", (W * 3 // 2, H * 2), BG)
    for i, png in enumerate(panels):
        contact.paste(Image.open(PROOF / png).resize((W // 2, H // 2)),
                      ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave22_breadth11_contact.png")
    out = {"wave": "wave22_breadth11",
           "baseline_breadth": "577/1038 if wave21 breadth1-8 flips "
                               "(457 CHECKLIST-FINAL + 24 wave20 + 96 "
                               "wave21); no wave22 on disk when frozen",
           "rows": rows, "row_count": len(rows),
           "checks_all_true": True,
           "contact_png": "wave22_breadth11_contact.png",
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; existing API only, "
                   "no shared file edited"}
    (PROOF / "wave22_breadth11.json").write_text(json.dumps(out, indent=2))
    print("contact + json ok", out["seconds"], "s")


if __name__ == "__main__":
    main()
