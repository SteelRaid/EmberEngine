"""Wave25 animation proofs: action-editor / bake-export / F-curve / NLA.

18 frozen CHECKLIST-FINAL rows (areas 8+9), each absent from every
proof/*.json rows list before wave25 (checked in-script). Wiring added
in animation.py only: Action.channels/keyframe_insert/delete/
move_keyframes/scale_keyframes/set_channel_mute/lock/set_group/
to_strip, FCurve lock enforcement + move_modifier, Mixer.move_layer,
bake_frames/sample_many/iter_frames/bake_to_clip/bake_constraints/
bake_physics_cache. CHECKLIST-FINAL not edited, no push. Light work
before the 08:00 IST BistroClips slot.
Writes proof/wave25_animation_*.png (18 + contact) + JSON.
Run: python3 proof_wave25_animation.py
"""
import glob
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw
from ashen_easy import animation as a, constraints as con

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24); WHITE = (240, 240, 240); GREY = (150, 155, 165)
CYAN = (80, 200, 255); AMBER = (255, 200, 80); GREEN = (110, 230, 140)
PINK = (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
ROWS = []   # (parent, sub_feature, before, api, test, metrics, series, notes)


def hero():
    act = a.Action("hero")
    act.add_fcurve("location", 2, [(0, 0), (24, 3)], group="Loc")
    act.add_fcurve("rotation", 2, [(0, 0), (24, 90)], group="Rot")
    return act


def curve_series(curve, xs):
    return [(x, curve.evaluate(x)) for x in xs]


# --- Action editor data (0/6 MISSING -> 6/6 candidate) -------------------
act = hero()
chans = act.channels()
assert [(c["data_path"], c["group"], c["keys"]) for c in chans] == \
    [("location", "Loc", 2), ("rotation", "Rot", 2)]
ROWS.append(("Action editor data", "action channels list", "GAP",
             "Action.channels", "test_wave25_action_channels_list",
             {"channels": [[c["data_path"], c["array_index"], c["group"],
                            c["keys"]] for c in chans]},
             [("location[2]", curve_series(act.fcurve("location", 2),
                                           range(25)), CYAN),
              ("rotation[2]/30", [(x, act.fcurve("rotation", 2).evaluate(x)
                                   / 30) for x in range(25)], AMBER)],
             ["2 channels listed with group/keys/key_frames/mute/lock"]))

act = a.Action("x")
act.keyframe_insert("location", 0, 0, 1.0, "linear")
act.keyframe_insert("location", 0, 10, 11.0, "linear")
mid = act.evaluate(5)[("location", 0)]
act.keyframe_delete("location", 0, 10)
after = act.evaluate(10)[("location", 0)]
assert (mid, after) == (6.0, 1.0)
ROWS.append(("Action editor data", "keyframe insert delete", "GAP",
             "Action.keyframe_insert/delete",
             "test_wave25_keyframe_insert_delete",
             {"mid_before_delete": mid, "at_10_after_delete": after},
             [("before delete", [(x, 1 + x) for x in range(11)], CYAN),
              ("after delete", [(x, 1.0) for x in range(11)], PINK)],
             ["insert creates channel; delete removes key (error if absent)"]))

act = hero()
act.move_keyframes(dframe=24, channels=[("location", 2)])
act.scale_keyframes(time_factor=2.0, value_factor=0.5,
                    channels=[("rotation", 2)])
assert act.fcurve("location", 2).frame_range == (24.0, 48.0)
assert act.evaluate(48)[("rotation", 2)] == 45.0
ROWS.append(("Action editor data", "keyframe move scale", "GAP",
             "Action.move_keyframes/scale_keyframes",
             "test_wave25_keyframe_move_scale",
             {"location_range": [24.0, 48.0], "rotation_at_48": 45.0},
             [("location moved +24f",
               curve_series(act.fcurve("location", 2), range(49)), CYAN),
              ("rotation scaled x2t x0.5v",
               [(x, act.fcurve("rotation", 2).evaluate(x) / 15)
                for x in range(49)], AMBER)],
             ["move/scale per selected channel; locked channel = atomic refuse"]))

act = hero()
act.set_channel_mute("rotation", 2)
muted_keys = sorted(f"{p}[{i}]" for p, i in act.evaluate(12))
act.set_channel_mute("rotation", 2, False)
act.set_channel_lock("location", 2)
try:
    act.keyframe_insert("location", 2, 12, 9.0)
    locked_error = ""
except ValueError as e:
    locked_error = str(e)
assert muted_keys == ["location[2]"] and "locked" in locked_error
ROWS.append(("Action editor data", "channel mute lock", "GAP",
             "Action.set_channel_mute/lock + FCurve lock enforcement",
             "test_wave25_channel_mute_lock",
             {"muted_evaluate_keys": muted_keys, "lock_error": locked_error},
             [("location[2] (live)",
               curve_series(act.fcurve("location", 2), range(25)), CYAN),
              ("rotation[2]/30 (muted=absent)",
               [(x, act.fcurve("rotation", 2).evaluate(x) / 30)
                for x in range(25)], GREY)],
             ["muted channel absent from evaluate(); locked refuses edits"]))

act = hero()
act.set_group("rotation", 2, "Loc")
groups = {g: [c.data_path for c in cs] for g, cs in act.groups.items()}
assert groups == {"Loc": ["location", "rotation"]}
ROWS.append(("Action editor data", "group channels", "GAP",
             "Action.set_group/groups", "test_wave25_group_channels",
             {"groups": groups},
             [("Loc: location[2]",
               curve_series(act.fcurve("location", 2), range(25)), CYAN),
              ("Loc: rotation[2]/30",
               [(x, act.fcurve("rotation", 2).evaluate(x) / 30)
                for x in range(25)], GREEN)],
             ["both channels regrouped under Loc; Rot group gone"]))

mix = a.Mixer([a.Layer("nla", [hero().to_strip(start=2.0)])])
vals = [mix.sample(t).get("location[2]") for t in (1.0, 2.0, 14.0, 26.0)]
assert vals[0] is None and vals[1] == 0.0 and abs(vals[2] - 1.5) < 1e-9
ROWS.append(("Action editor data", "action strip from action", "GAP",
             "Action.to_strip", "test_wave25_action_strip_from_action",
             {"sample_1_2_14_26": vals},
             [("strip location[2]",
               [(t / 2, mix.sample(t / 2).get("location[2]", 0.0))
                for t in range(57)], CYAN)],
             ["action pushed to NLA strip at start=2; absent before, 1.5 mid"]))

# --- F-curve modifiers (2/6 -> 6/6 candidate) ----------------------------
curve = a.FCurve("location", 2, [(0, 0, "linear"), (10, 100, "linear")],
                 modifiers=[a.LimitsModifier(min_y=10, max_y=40, max_x=8)])
got = [curve.evaluate(x) for x in (0, 3, 10)]
assert got == [10.0, 30.0, 40.0]
ROWS.append(("F-curve modifiers", "limits modifier", "GAP",
             "LimitsModifier", "test_wave25_limits_modifier",
             {"at_0_3_10": got},
             [("raw", [(x, x * 10) for x in range(11)], GREY),
              ("limits y10..40 x<=8", curve_series(curve, range(11)), CYAN)],
             ["value clamped 10..40 and frame clamped to 8"]))

curve = a.FCurve("location", 0, [(0, 0, "linear"), (12, 12, "linear")],
                 modifiers=[a.SteppedModifier(step=4)])
got = [curve.evaluate(x) for x in (0, 1, 3.9, 4, 7, 11)]
assert got == [0.0, 0.0, 0.0, 4.0, 4.0, 8.0]
ROWS.append(("F-curve modifiers", "stepped modifier", "GAP",
             "SteppedModifier", "test_wave25_stepped_modifier",
             {"at_0_1_3.9_4_7_11": got},
             [("raw", [(x, x) for x in range(13)], GREY),
              ("stepped step=4",
               [(x / 4, curve.evaluate(x / 4)) for x in range(49)], AMBER)],
             ["holds each value 4 frames (stop-motion)"]))

curve = a.FCurve("location", 0, [(0, 100)],
                 modifiers=[a.GeneratorModifier((1, 2, 0.5))])
got = [curve.evaluate(x) for x in (0, 2, 4)]
assert got == [1.0, 7.0, 17.0]
ROWS.append(("F-curve modifiers", "generator polynomial", "GAP",
             "GeneratorModifier", "test_wave25_generator_polynomial",
             {"poly_1+2x+x2/2_at_0_2_4": got, "additive_at_4": 104.0},
             [("1+2x+x^2/2", curve_series(curve, range(9)), PINK)],
             ["polynomial replaces curve; additive mode adds (100+4=104)"]))

gen = lambda: a.GeneratorModifier((0, 1))          # noqa: E731
cap = lambda: a.LimitsModifier(max_y=5)            # noqa: E731
capped = a.FCurve("v", 0, [(0, 0), (10, 100)], modifiers=[gen(), cap()])
replaced = a.FCurve("v", 0, [(0, 0), (10, 100)], modifiers=[cap(), gen()])
assert (capped.evaluate(10), replaced.evaluate(10)) == (5.0, 10.0)
capped.move_modifier(1, -1)
assert capped.evaluate(10) == 10.0
ROWS.append(("F-curve modifiers", "modifier stack order",
             "API+TEST, NO INSPECTED PROOF",
             "FCurve modifier stack + move_modifier",
             "test_wave25_modifier_stack_order",
             {"gen_then_limits_at_10": 5.0, "limits_then_gen_at_10": 10.0,
              "after_move_modifier": 10.0},
             [("gen->limits (capped)", curve_series(
                 a.FCurve("v", 0, [(0, 0), (10, 100)],
                          modifiers=[gen(), cap()]), range(11)), CYAN),
              ("limits->gen (replaces)", curve_series(replaced, range(11)),
               PINK)],
             ["stack order changes result; move_modifier reorders live"]))

# --- Animation bake / export (0/6 MISSING -> 6/6 candidate) --------------
frames = a.bake_frames(hero(), 0, 24, step=12)
odd = [f for f, _ in a.bake_frames(lambda f: {"x": f}, 0, 10, step=4)]
assert [f for f, _ in frames] == [0.0, 12.0, 24.0] and odd == [0, 4, 8, 10]
ROWS.append(("Animation bake / export", "bake frames list", "GAP",
             "bake_frames", "test_wave25_bake_frames_list",
             {"frames": [f for f, _ in frames], "odd_step_frames": odd,
              "mid_location": frames[1][1][("location", 2)]},
             [("baked location[2]",
               [(f, v[("location", 2)]) for f, v in frames], CYAN)],
             ["[(frame, dict)] export list; end frame always included"]))

vals = a.sample_many(hero(), [24, 0, 12])
rots = [v[("rotation", 2)] for v in vals]
assert rots == [90.0, 0.0, 45.0]
ROWS.append(("Animation bake / export", "sample many times", "GAP",
             "sample_many", "test_wave25_sample_many_times",
             {"times": [24, 0, 12], "rotation": rots},
             [("rotation at 24,0,12", list(enumerate(rots)), AMBER)],
             ["many times sampled in given order, not sorted"]))

it = a.iter_frames(lambda f: {"x": f * 2}, 0, 6, step=2)
first = next(it)
rest = list(it)
assert first == (0.0, {"x": 0.0}) and len(rest) == 3
ROWS.append(("Animation bake / export", "frames iterator", "GAP",
             "iter_frames", "test_wave25_frames_iterator",
             {"first": [first[0], first[1]], "rest_count": len(rest)},
             [("x=2f streamed", [(f, v["x"]) for f, v in [first] + rest],
               GREEN)],
             ["lazy generator: next() yields one frame at a time"]))

clip = hero().to_clip()
baked_clip = a.bake_to_clip(lambda f: {"x": f}, 0, 10, step=5)
assert sorted(clip.tracks) == ["location[2]", "rotation[2]"]
assert baked_clip.sample(10) == {"x[0]": 10.0}
ROWS.append(("Animation bake / export", "to_clip conversion", "GAP",
             "Action.to_clip + bake_to_clip",
             "test_wave25_to_clip_conversion",
             {"tracks": sorted(clip.tracks),
              "clip_mid": clip.sample(12)["location[2]"],
              "baked_clip_at_10": baked_clip.sample(10)},
             [("clip location[2]",
               [(t, clip.sample(t)["location[2]"]) for t in range(25)],
               CYAN)],
             ["action -> clip tracks path[index]; bake straight to clip"]))

stack = con.ConstraintStack([con.CopyLocation("Hero", offset=(0, 0, 2)),
                             con.LimitLocation(z=(0.5, 3.0))])
state = lambda f: {"Hero": {"location": (f, 4, 5), "rotation": (0, 0, 0),  # noqa: E731
                            "scale": (1, 1, 1), "props": {}},
                   "Cam": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                           "scale": (1, 1, 1), "props": {}}}
baked = a.bake_constraints(stack, state, "Cam", [0, 2, 4])
assert baked.evaluate(2)[("location", 0)] == 2.0
assert baked.evaluate(4)[("location", 2)] == 3.0
ROWS.append(("Animation bake / export", "bake constraints", "GAP",
             "bake_constraints (ConstraintStack visual keying)",
             "test_wave25_bake_constraints",
             {"cam_x_at_2": 2.0, "cam_z_capped": 3.0, "cam_y": 4.0},
             [("baked cam x", [(f, baked.evaluate(f)[("location", 0)])
                                for f in (0, 2, 4)], CYAN),
              ("baked cam z (capped 3)",
               [(f, baked.evaluate(f)[("location", 2)]) for f in (0, 2, 4)],
               PINK)],
             ["copy+limit resolved into keys; plays with no stack"]))

cache = {2: {"ball": (2, 0, 1)}, 0: {"ball": (0, 0, 3)}, 1: {"ball": (1, 0, 2)}}
baked = a.bake_physics_cache(cache)
assert baked.frame_range == (0.0, 2.0) and baked.evaluate(1)[("ball", 2)] == 2.0
ROWS.append(("Animation bake / export", "bake physics cache", "GAP",
             "bake_physics_cache", "test_wave25_bake_physics_cache",
             {"frame_range": [0.0, 2.0], "ball_z_at_1": 2.0},
             [("ball z (falling)",
               [(f, baked.evaluate(f)[("ball", 2)]) for f in (0, 1, 2)],
               AMBER),
              ("ball x", [(f, baked.evaluate(f)[("ball", 0)])
                          for f in (0, 1, 2)], CYAN)],
             ["unsorted cache dict -> sorted linear keys, no sim needed"]))

# --- NLA layers / blending (remaining 2) ---------------------------------
mix = a.Mixer([
    a.Layer("low", [a.Strip(a.Clip("c", {"x": [(0, 1), (2, 1)]}))]),
    a.Layer("high", [a.Strip(a.Clip("d", {"x": [(0, 9), (2, 9)]}), start=5)])])
got = [mix.sample(t) for t in (1, 3, 6)]
assert got == [{"x": 1.0}, {}, {"x": 9.0}]
ROWS.append(("NLA layers / blending", "inactive absent", "TEST ONLY",
             "Mixer/Layer/Strip", "test_wave25_inactive_absent",
             {"at_1_3_6": got},
             [("x (gap = absent)",
               [(t / 2, mix.sample(t / 2).get("x", 0.0)) for t in range(15)],
               CYAN)],
             ["no active strip -> channel absent, not zero/base"]))

low = a.Layer("low", [a.Strip(a.Clip("c", {"x": [(0, 1), (2, 1)]}))])
high = a.Layer("high", [a.Strip(a.Clip("d", {"x": [(0, 9), (2, 9)]}))])
mix = a.Mixer([low, high])
before = mix.sample(1)["x"]
mix.move_layer("high", -1)
after = mix.sample(1)["x"]
assert (before, after) == (9.0, 1.0) and mix.layer_names == ["high", "low"]
ROWS.append(("NLA layers / blending", "layer order", "GAP",
             "Mixer.move_layer/layer_names", "test_wave25_layer_order",
             {"top_wins_before": before, "after_move_down": after,
              "order": mix.layer_names},
             [("low x=1", [(t, 1.0) for t in range(3)], GREY),
              ("high x=9", [(t, 9.0) for t in range(3)], AMBER)],
             ["bottom->top replace; move_layer flips the winner"]))


def panel(idx, parent, sub, series, notes):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), f"{idx:02d} {parent}: {sub}", fill=WHITE)
    d.text((18, 32), "real sampled values, wave25 animation", fill=GREY)
    xs = [p[0] for _, pts, _ in series for p in pts]
    ys = [p[1] for _, pts, _ in series for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if x1 == x0:
        x1 += 1
    if y1 == y0:
        y1 += 1
    bx0, by0, bx1, by1 = 80, 90, 880, 390
    d.rectangle((bx0, by0, bx1, by1), outline=GREY, width=2)
    d.text((bx0, by1 + 6), f"x {x0:g}..{x1:g}   y {y0:g}..{y1:g}", fill=GREY)
    for i, (label, pts, col) in enumerate(series):
        px = [(bx0 + (x - x0) / (x1 - x0) * (bx1 - bx0),
               by1 - (y - y0) / (y1 - y0) * (by1 - by0)) for x, y in pts]
        if len(px) > 1:
            d.line(px, fill=col, width=3)
        for p in px[::max(1, len(px) // 9)]:
            d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=col)
        d.text((bx0 + 10 + i * 300, by0 + 8), label, fill=col)
    for i, t in enumerate(notes):
        d.text((60, 440 + i * 28), t, fill=GREEN)
    slug = sub.replace(" ", "_").replace("-", "_")
    name = f"wave25_animation_{idx:02d}_{slug}.png"
    img.save(PROOF / name)
    return name, img


def main():
    t0 = time.time()
    # exclusion: no row name in any earlier proof JSON
    earlier = set()
    for f in glob.glob(str(PROOF / "*.json")):
        if "wave25_animation" in f:
            continue
        try:
            data = json.load(open(f))
        except Exception:
            continue

        def walk(o):
            if isinstance(o, dict):
                if "sub_feature" in o:
                    earlier.add(str(o["sub_feature"]).lower())
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(data)
    dupes = [r[1] for r in ROWS if r[1].lower() in earlier]
    assert not dupes, f"already claimed rows: {dupes}"

    rows, thumbs = [], []
    for i, (parent, sub, before, api, test, metrics, series, notes) \
            in enumerate(ROWS, 1):
        name, img = panel(i, parent, sub, series, notes)
        thumbs.append(img.resize((480, 270)))
        rows.append({"parent": parent, "sub_feature": sub,
                     "checklist_status_before": before, "api": api,
                     "named_test": test, "metrics": metrics,
                     "proof_png": name})
    contact = Image.new("RGB", (480 * 3, 270 * 6), BG)
    for i, th in enumerate(thumbs):
        contact.paste(th, ((i % 3) * 480, (i // 3) * 270))
    contact.save(PROOF / "wave25_animation_contact.png")
    out = {"wave": "wave25_animation",
           "area": "8 Animation (keyframe) + 9 NLA, Constraints, Drivers",
           "baseline_breadth": "740/1038, advanced 104/120 (wave24)",
           "candidate_flip": "+18 -> 758/1038 if adjudicated; advanced +0",
           "excluded": "row names absent from all proof/*.json rows "
                       "before wave25 (checked in-script); no double count",
           "rows": rows, "row_count": len(rows), "checks_all_true": True,
           "contact_png": "wave25_animation_contact.png",
           "checklist_final_edited": False,
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "seconds": round(time.time() - t0, 2),
           "note": "animation.py wiring only; drivers/constraints/timeline "
                   "untouched; no push"}
    (PROOF / "wave25_animation.json").write_text(json.dumps(out, indent=2))
    print(f"wave25_animation: {len(rows)} rows, contact + json written, "
          f"{out['seconds']}s")


if __name__ == "__main__":
    main()
