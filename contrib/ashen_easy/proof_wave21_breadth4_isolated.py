"""Wave21 breadth4 isolated proofs: animation / rig, 12 rows.

Base breadth 481 (CHECKLIST-FINAL 457 + wave20 breadth1/2 +24).
Rows from Areas 8/9/10, none PASS in CHECKLIST-FINAL, none in wave20
breadth1/2 or wave21 breadth1/2/3 candidates (asserted below from
their proof JSONs). Closes Keyframe tracks, Easing library, NLA
strips, FK posing, Two-bone IK to 6/6; Armature bones 2->3/6.
Each panel isolates one row, asserts numerically before writing.
CHECKLIST-FINAL NOT edited. Local only, freeze ~07:40 IST.
Writes proof/wave21_breadth4_*.png (12 + contact) + JSON.
Run: python3 proof_wave21_breadth4_isolated.py
"""
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy.animation import (  # noqa: E402
    Clip, Layer, Mixer, Strip, Track, ease, easing_names, get_easing)
from ashen_easy.rigging import Armature, transform_point  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK, RED = ((80, 200, 255), (255, 200, 80),
                                 (110, 230, 140), (255, 110, 160),
                                 (255, 90, 90))
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
ROWS = []  # dicts for JSON
CHECKS = {}


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave21_breadth4_{slug}.png")
    return f"wave21_breadth4_{slug}.png"


def lines(d, rows, x=40, y=90, dy=34):
    for text, col in rows:
        d.text((x, y), text, fill=col)
        y += dy


def plot(d, series, box=(90, 110, 880, 460), xr=(0, 1), yr=(0, 1)):
    x0, y0, x1, y1 = box
    d.rectangle(box, outline=GREY)
    for vals, col in series:
        pts = [(x0 + (x - xr[0]) / (xr[1] - xr[0]) * (x1 - x0),
                y1 - (y - yr[0]) / (yr[1] - yr[0]) * (y1 - y0))
               for x, y in vals]
        d.line(pts, fill=col, width=3)


def skeleton(d, joints, col, box=(150, 90, 820, 470), xr=(-0.2, 0.9),
             yr=(1.1, 2.3), label="", label_dy=0):
    """Side view x-z of a joint chain."""
    x0, y0, x1, y1 = box
    def px(p):
        return (x0 + (p[0] - xr[0]) / (xr[1] - xr[0]) * (x1 - x0),
                y1 - (p[2] - yr[0]) / (yr[1] - yr[0]) * (y1 - y0))
    d.rectangle(box, outline=(60, 65, 75))
    pts = [px(p) for p in joints]
    d.line(pts, fill=col, width=6)
    for p in pts:
        d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=WHITE)
    if label:
        d.text((x0 + 8, y0 + 8 + label_dy), label, fill=col)
    return pts


def arm_chain():
    arm = Armature()
    arm.add_chain(["upper", "fore", "hand"],
                  [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4),
                   (0.7, 0, 1.4)])
    return arm


def joints(arm):
    return [arm.head("upper"), arm.tail("upper"), arm.tail("fore"),
            arm.tail("hand")]


def row(parent, sub, api, test, prior, before, slug, metrics):
    ROWS.append({"parent": parent, "sub_feature": sub, "api": api,
                 "named_test": test, "prior_status": prior,
                 "parent_pass_before": before,
                 "proof_png": f"wave21_breadth4_{slug}.png",
                 "metrics": metrics})


def main():
    t0 = time.time()
    # --- no-double guard: prior candidate lists ---
    prior = set()
    for name in ("wave20_breadth1.json", "wave20_breadth2_isolated.json",
                 "wave21_breadth1.json", "wave21_breadth2.json",
                 "wave21_breadth3.json"):
        d = json.loads((PROOF / name).read_text())
        for r in d.get("rows") or d.get("rows_candidate_flip") or []:
            if isinstance(r, dict):
                prior.add((r.get("parent"), r.get("sub_feature")))
            else:
                prior.add((None, str(r)))
    mine = {("Keyframe tracks", "invalid track errors"),
            ("Easing library", "monotonic family"),
            ("Easing library", "unknown easing names"),
            ("NLA strips", "strip validation"),
            ("NLA strips", "end value hold"),
            ("FK posing", "rotate world axis"),
            ("FK posing", "rotation accumulates"),
            ("FK posing", "euler single axis"),
            ("Two-bone IK", "default pole bend"),
            ("Two-bone IK", "too close folds"),
            ("Two-bone IK", "ik validation"),
            ("Armature bones", "rest pose identity")}
    assert not (mine & prior), mine & prior
    CHECKS["no_overlap_wave20_wave21_breadth123"] = True

    # 01 invalid track errors
    bad = [("empty track sample", lambda: Track("empty").sample(0)),
           ("scalar+vector mix", lambda: Track("m", [(0, 1), (1, (1, 2))])),
           ("vector length mix",
            lambda: Track("m", [(0, (1, 2)), (1, (1, 2, 3))])),
           ("extrapolation=bounce",
            lambda: Track("x", [(0, 0)], extrapolation="bounce")),
           ("easing=nope", lambda: Track("x", [(0, 0, "nope"), (1, 1)]))]
    msgs = []
    for label, fn in bad:
        try:
            fn(); raise AssertionError(label)
        except ValueError as e:
            msgs.append((label, str(e)[:64]))
    assert Track("one", [(3, 7)]).sample(99) == 7.0
    img, d = canvas("01 Keyframe tracks: invalid track errors",
                    "5 invalid tracks rejected; 1-key track still samples")
    lines(d, [(f"REJECT {a}: {b}", RED) for a, b in msgs] +
          [("OK one-key Track(3,7).sample(99) = 7.0", GREEN)], y=110)
    save(img, "01_invalid_track_errors")
    CHECKS["invalid_track_errors_5_rejected"] = len(msgs) == 5
    row("Keyframe tracks", "invalid track errors", "Track",
        "test_w21_invalid_track_errors", "API+TEST, NO INSPECTED PROOF",
        "5/6", "01_invalid_track_errors", {"rejected": 5})

    # 02 monotonic family
    names = ("linear", "smoothstep", "ease_in_out", "ease_out_cubic",
             "ease_in_sine", "ease_out_expo")
    cols = (CYAN, AMBER, GREEN, PINK, WHITE, RED)
    series = []
    for name, col in zip(names, cols):
        vals = [(t / 50, ease(name, t / 50)) for t in range(51)]
        ys = [v for _, v in vals]
        assert ys == sorted(ys) and abs(ys[-1] - 1) < 1e-9, name
        series.append((vals, col))
    img, d = canvas("02 Easing library: monotonic family",
                    "6 easings, 51 samples each, never decreasing, 0->1")
    plot(d, series)
    lines(d, [(n, c) for n, c in zip(names, cols)], x=110, y=120, dy=24)
    save(img, "02_monotonic_family")
    CHECKS["monotonic_6_easings"] = True
    row("Easing library", "monotonic family", "ease/get_easing",
        "test_w21_monotonic_family", "TEST ONLY", "4/6",
        "02_monotonic_family", {"easings": 6, "samples_each": 51})

    # 03 unknown easing names
    try:
        get_easing("wobbly"); raise AssertionError
    except ValueError as e:
        msg = str(e)
    assert "unknown easing 'wobbly'" in msg and "linear" in msg
    img, d = canvas("03 Easing library: unknown easing names",
                    "error names the bad easing and lists all valid ones")
    lines(d, [("get_easing('wobbly') -> ValueError", RED),
              (msg[:96], AMBER), (msg[96:192], AMBER),
              (msg[192:288], AMBER),
              (f"easing_names() = {len(easing_names())} names", GREEN)],
          y=130, dy=40)
    save(img, "03_unknown_easing_names")
    CHECKS["unknown_easing_lists_valid"] = len(easing_names()) == 27
    row("Easing library", "unknown easing names", "get_easing",
        "test_w21_unknown_easing_names", "API+TEST, NO INSPECTED PROOF",
        "4/6", "03_unknown_easing_names", {"valid_names": 27})

    # 04 strip validation
    walk = Clip("walk", {"x": [(0, 0), (2, 10)]})
    bad_kw = [{"speed": 0}, {"mode": "bogus_blend"}, {"repeat": 0},
              {"blend_in": -1}, {"extrapolation": "forever"}]
    msgs = []
    for kw in bad_kw:
        try:
            Strip(walk, **kw); raise AssertionError(kw)
        except ValueError as e:
            msgs.append((str(kw), str(e)[:58]))
    try:
        Strip(Clip("empty")); raise AssertionError
    except ValueError as e:
        msgs.append(("zero-duration clip", str(e)[:58]))
    assert Strip(walk).end == 2.0
    img, d = canvas("04 NLA strips: strip validation",
                    "6 invalid strips rejected; valid strip end = 2.0s")
    lines(d, [(f"REJECT {a}: {b}", RED) for a, b in msgs] +
          [("OK Strip(walk).end = 2.0", GREEN)], y=110)
    save(img, "04_strip_validation")
    CHECKS["strip_validation_6_rejected"] = len(msgs) == 6
    row("NLA strips", "strip validation", "Strip",
        "test_w21_strip_validation", "API+TEST, NO INSPECTED PROOF",
        "4/6", "04_strip_validation", {"rejected": 6})

    # 05 end value hold
    clip = Clip("c", {"x": [(0, 0), (2, 10)]})
    held = Mixer([Layer("l", [Strip(clip, start=1,
                                     extrapolation="hold_forward")])],
                 base={"x": -1})
    dropped = Mixer([Layer("l", [Strip(clip, start=1)])], base={"x": -1})
    ts = [i / 10 for i in range(0, 61)]
    hv = [(t, held.sample(t)["x"]) for t in ts]
    dv = [(t, dropped.sample(t)["x"]) for t in ts]
    assert held.sample(99)["x"] == 10.0 and dropped.sample(99)["x"] == -1.0
    img, d = canvas("05 NLA strips: end value hold",
                    "hold_forward keeps x=10 after strip end t=3; "
                    "default falls back to base -1")
    plot(d, [(hv, GREEN), (dv, RED)], xr=(0, 6), yr=(-2, 12))
    lines(d, [("hold_forward: x(99)=10.0", GREEN),
              ("nothing (default): x(99)=-1.0 base", RED)], x=110, y=120)
    save(img, "05_end_value_hold")
    CHECKS["end_value_held_at_99"] = True
    row("NLA strips", "end value hold", "Strip extrapolation=hold_forward",
        "test_w21_end_value_hold", "API+TEST, NO INSPECTED PROOF",
        "4/6", "05_end_value_hold", {"held_x_at_99": 10.0})

    # 06 rotate world axis
    arm = arm_chain(); rest = joints(arm)
    arm.rotate("upper", axis=(0, 1, 0), degrees=-90)
    posed = joints(arm)
    assert posed[1] == (0.0, 0.0, 1.7) or abs(posed[1][2] - 1.7) < 1e-9
    img, d = canvas("06 FK posing: rotate world axis",
                    "rotate upper -90deg about world Y: +X arm -> +Z, "
                    "children follow")
    skeleton(d, rest, GREY, label="rest")
    skeleton(d, posed, CYAN, label="posed tail hand z=2.10", label_dy=18)
    save(img, "06_rotate_world_axis")
    CHECKS["rotate_world_axis_tail_z_2_1"] = abs(posed[3][2] - 2.1) < 1e-9
    row("FK posing", "rotate world axis", "Armature.rotate",
        "test_w21_rotate_world_axis", "API+TEST, NO INSPECTED PROOF",
        "3/6", "06_rotate_world_axis", {"hand_tail": posed[3]})

    # 07 rotation accumulates
    arm = arm_chain()
    arm.rotate("upper", (0, 1, 0), -45)
    mid = joints(arm)
    arm.rotate("upper", (0, 1, 0), -45)
    full = joints(arm)
    assert abs(full[1][2] - 1.7) < 1e-9
    arm.set_rotation("upper", (0, 1, 0), 0)
    assert abs(arm.tail("upper")[0] - 0.3) < 1e-9
    img, d = canvas("07 FK posing: rotation accumulates",
                    "rotate -45 then -45 = -90 (tail z=1.70); "
                    "set_rotation(0) replaces -> rest")
    skeleton(d, rest, GREY, label="rest / set_rotation(0)")
    skeleton(d, mid, AMBER, label="after first -45", label_dy=18)
    skeleton(d, full, GREEN, label="after second -45", label_dy=36)
    save(img, "07_rotation_accumulates")
    CHECKS["rotation_accumulates_to_90"] = True
    row("FK posing", "rotation accumulates", "Armature.rotate/set_rotation",
        "test_w21_rotation_accumulates", "API+TEST, NO INSPECTED PROOF",
        "3/6", "07_rotation_accumulates", {"tail_after_2x45": full[1]})

    # 08 euler single axis
    arm = arm_chain()
    arm.set_euler("upper", (90, 0, 0))
    posed = joints(arm)
    assert abs(posed[1][2] - 1.7) < 1e-9
    img, d = canvas("08 FK posing: euler single axis",
                    "set_euler upper (90,0,0): local X of +X bone is "
                    "world -Y, arm pitches up")
    skeleton(d, rest, GREY, label="rest euler (0,0,0)")
    skeleton(d, posed, PINK, label="euler (90,0,0) tail z=1.70", label_dy=18)
    save(img, "08_euler_single_axis")
    CHECKS["euler_single_axis_up"] = True
    row("FK posing", "euler single axis", "Armature.set_euler",
        "test_w21_euler_single_axis", "API+TEST, NO INSPECTED PROOF",
        "3/6", "08_euler_single_axis", {"tail": posed[1]})

    # 09 default pole bend
    arm = arm_chain()
    arm.rotate("upper", (0, 1, 0), 30)
    arm.rotate("fore", (0, 1, 0), -60)
    before = joints(arm)
    result = arm.solve_ik("upper", "fore", target=(0.4, 0, 1.4))
    assert result.reached and result.elbow[2] < 1.4
    img, d = canvas("09 Two-bone IK: default pole bend",
                    "no pole given: elbow keeps its dropped bend side "
                    f"(elbow z={result.elbow[2]:.3f} < 1.4), target reached")
    skeleton(d, before, GREY, label="pre-IK bent down")
    skeleton(d, joints(arm), CYAN, label="IK end (0.40,0,1.40)", label_dy=18)
    save(img, "09_default_pole_bend")
    CHECKS["default_pole_keeps_bend"] = True
    row("Two-bone IK", "default pole bend", "Armature.solve_ik",
        "test_w21_default_pole_bend", "API+TEST, NO INSPECTED PROOF",
        "3/6", "09_default_pole_bend",
        {"elbow": result.elbow, "end": result.end})

    # 10 too close folds
    arm = arm_chain()
    result = arm.solve_ik("upper", "fore", target=(0.01, 0, 1.4),
                          pole=(0, 0, 0))
    dist = math.dist(arm.head("upper"), result.end)
    assert not result.reached and abs(dist - 0.05) < 1e-9
    img, d = canvas("10 Two-bone IK: too close folds",
                    "target 0.01 from root < min reach |0.30-0.25|=0.05: "
                    "folds, end stops at 0.05, reached=False")
    skeleton(d, rest, GREY, label="rest")
    skeleton(d, joints(arm), AMBER, label=f"folded end dist={dist:.3f}", label_dy=18)
    save(img, "10_too_close_folds")
    CHECKS["too_close_min_reach_0_05"] = True
    row("Two-bone IK", "too close folds", "Armature.solve_ik",
        "test_w21_too_close_folds", "TEST ONLY", "3/6",
        "10_too_close_folds", {"end_dist_from_root": dist})

    # 11 ik validation
    arm = arm_chain()
    bad = [("mid not child of root",
            lambda: arm.solve_ik("upper", "hand", (0.4, 0, 1.4))),
           ("target NaN",
            lambda: arm.solve_ik("upper", "fore", (0, 0, float("nan")))),
           ("unknown bone",
            lambda: arm.solve_ik("nope", "fore", (0.4, 0, 1.4))),
           ("blend=2", lambda: arm.solve_ik("upper", "fore",
                                             (0.4, 0, 1.4), blend=2.0))]
    msgs = []
    for label, fn in bad:
        try:
            fn(); raise AssertionError(label)
        except ValueError as e:
            msgs.append((label, str(e)[:62]))
    assert arm.tail("fore") == (0.55, 0.0, 1.4)
    img, d = canvas("11 Two-bone IK: ik validation",
                    "4 invalid solves rejected; pose untouched "
                    "(fore tail still 0.55,0,1.40)")
    lines(d, [(f"REJECT {a}: {b}", RED) for a, b in msgs], y=130, dy=44)
    skeleton(d, joints(arm), GREEN, box=(150, 330, 820, 510),
             yr=(1.15, 1.65), label="unchanged rest chain")
    save(img, "11_ik_validation")
    CHECKS["ik_validation_4_rejected_pose_kept"] = len(msgs) == 4
    row("Two-bone IK", "ik validation", "Armature.solve_ik",
        "test_w21_ik_validation", "API+TEST, NO INSPECTED PROOF",
        "3/6", "11_ik_validation", {"rejected": 4})

    # 12 rest pose identity
    arm = arm_chain()
    moved = [transform_point(p.skin_matrix, (1, 2, 3))
             for p in arm.evaluate().values()]
    assert all(m == (1.0, 2.0, 3.0) for m in moved)
    img, d = canvas("12 Armature bones: rest pose identity",
                    "rest skin matrices are identity: (1,2,3) -> (1,2,3) "
                    "for all 3 bones; joints at rest heads/tails")
    skeleton(d, joints(arm), GREEN,
             label="rest upper/fore/hand, skin_matrix = I")
    save(img, "12_rest_pose_identity")
    CHECKS["rest_skin_identity_3_bones"] = len(moved) == 3
    row("Armature bones", "rest pose identity",
        "Armature.evaluate/skin_matrix", "test_w21_rest_pose_identity",
        "API+TEST, NO INSPECTED PROOF", "2/6", "12_rest_pose_identity",
        {"bones": 3, "point": [1, 2, 3]})

    # contact sheet 3x4
    contact = Image.new("RGB", (W // 2 * 3, H // 2 * 4), BG)
    for i, r in enumerate(ROWS):
        im = Image.open(PROOF / r["proof_png"]).resize((W // 2, H // 2))
        contact.paste(im, ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave21_breadth4_contact.png")

    out = {
        "wave": "wave21_breadth4_animation_rig",
        "base_breadth": 481,
        "base_note": "CHECKLIST-FINAL 457 + wave20 breadth1/2 +24; "
                     "wave21 breadth1/2/3 candidates excluded, no overlap "
                     "asserted from their proof JSONs",
        "already_pass_check": "none of the 12 rows is PASS in "
                              "CHECKLIST-FINAL (Areas 8/9/10 read directly)",
        "rows": ROWS,
        "row_count": len(ROWS),
        "parents_closing_to_6_of_6": ["Keyframe tracks", "Easing library",
                                      "NLA strips", "FK posing",
                                      "Two-bone IK"],
        "parents_advancing": {"Armature bones": "2/6 -> 3/6"},
        "checks": CHECKS,
        "checks_all_true": all(CHECKS.values()) and len(ROWS) == 12,
        "contact_sheet": "wave21_breadth4_contact.png",
        "checklist_final_edited": False,
        "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
        "freeze_ist": "~07:40",
        "seconds": round(time.time() - t0, 3),
    }
    (PROOF / "wave21_breadth4.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"rows": len(ROWS), "checks_all_true":
                      out["checks_all_true"], "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
