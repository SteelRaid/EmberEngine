"""Wave26 proof areas 9/10 (+Drivers): last unclaimed frozen rows.
768x432 contact, 6 panels drawn from real computed values."""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw, ImageFont
from ashen_easy import constraints as C
from ashen_easy import drivers as D
from ashen_easy.animation import fly
from ashen_easy.rigging import PoseLibrary, humanoid

HERE = Path(__file__).parent
PROOF = HERE / "proof"
t0 = time.time()


def font(s, bold=False):
    p = Path("/usr/share/fonts/truetype/dejavu") / (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(p), s) if p.exists() \
        else ImageFont.load_default()


def state():
    return {"Hero": {"location": (1, 2, 3), "rotation": (0, 0, 90),
                     "scale": (1, 1, 1)},
            "Prop": {"location": (4, 2, 3), "rotation": (0, 0, 0),
                     "scale": (2, 1, 1)},
            "Other": {"location": (-2, 5, 1), "rotation": (0, 0, -45),
                      "scale": (1, 1, 1)}}


rows = []
img = Image.new("RGB", (768, 432), (18, 20, 28))
d = ImageDraw.Draw(img)
PW, PH = 256, 216
COL = [(90, 200, 140), (240, 180, 80), (90, 160, 230),
       (240, 120, 160), (180, 140, 240), (120, 220, 220)]


def panel(i, title, lines):
    x, y = (i % 3) * PW, (i // 3) * PH
    d.rectangle([x + 4, y + 4, x + PW - 5, y + PH - 5],
                outline=COL[i], width=2)
    d.text((x + 12, y + 10), title, font=font(13, True), fill=COL[i])
    for j, ln in enumerate(lines):
        d.text((x + 12, y + 132 + j * 15), ln, font=font(11),
               fill=(235, 235, 235))
    return x, y


def dot(x, y, px, py, col, r=5, label=""):
    d.ellipse([x + px - r, y + py - r, x + px + r, y + py + r], fill=col)
    if label:
        d.text((x + px + 8, y + py - 6), label, font=font(10), fill=col)


# 1 fixed sync callable: eye path + 3 target modes top-down (x,y)
paths = {"fixed": fly([(0, 0, 2), (10, 0, 2)], look_at=(5, 5, 1),
                      duration=2, easing="linear"),
         "sync": fly([(0, 0, 2), (10, 0, 2)],
                     look_at=[(0, 10, 0), (10, 10, 0)], duration=2,
                     easing="linear", smooth=False),
         "call": fly([(0, 0, 2), (10, 0, 2)],
                     look_at=lambda t: (t * t, 9, 0), duration=2,
                     easing="linear")}
tg = {k: [p.sample(t).target for t in (0, 1, 2)] for k, p in paths.items()}
x, y = panel(0, "1 fixed sync callable",
             [f"fixed t1 {tg['fixed'][1]}", f"sync  t1 {tg['sync'][1]}",
              f"call  t2 {tg['call'][2]}"])
for j, (k, col) in enumerate(zip(paths, COL)):
    pts = [(x + 45 + p[0] * 18, y + 122 - p[1] * 8) for p in tg[k]]
    d.line(pts, fill=col, width=2)
    for px, py in pts:
        dot(x, y, px - x, py - y, col, 4)
    d.text((x + 205, y + 34 + j * 14), k, font=font(11), fill=col)
rows.append({"parent": "Constraints: track/follow",
             "sub_feature": "fixed sync callable",
             "api": "animation.fly look_at fixed/list/callable",
             "named_test": "test_wave26_fixed_sync_callable",
             "metrics": {k: [list(p) for p in v] for k, v in tg.items()},
             "check": tg["fixed"][1] == (5.0, 5.0, 1.0)
             and tg["sync"][1] == (5.0, 10.0, 0.0)
             and tg["call"][2] == (4.0, 9.0, 0.0)})

# 2 constraint validation
s = state()
bad = C.ConstraintStack([C.CopyLocation("Ghost", name="a"),
                         C.CopyLocation("Prop", name="a"),
                         C.ChildOf("Prop", name="self")])
rep = bad.validate(s, "Prop")
good = C.ConstraintStack([C.CopyLocation("Hero"),
                          C.LimitLocation(z=(0, 5))]).validate(s, "Prop")
x, y = panel(1, "2 constraint validation",
             [f"good stack ok={good['ok']} checked={good['checked']}",
              f"bad stack ok={rep['ok']} errors={len(rep['errors'])}",
              "all errors in one pass, no raise"])
for j, e in enumerate(rep["errors"]):
    d.text((x + 14, y + 40 + j * 20), "X " + e["error"][:34],
           font=font(11), fill=(240, 110, 110))
rows.append({"parent": "Constraints: track/follow",
             "sub_feature": "constraint validation",
             "api": "Constraint.validate/ConstraintStack.validate",
             "named_test": "test_wave26_constraint_validation",
             "metrics": {"good": good, "bad_errors": rep["errors"]},
             "check": good["ok"] and not rep["ok"]
             and len(rep["errors"]) == 4})

# 3 child-of parent switch
s = state(); ch = C.ChildOf("Hero"); ch.set_inverse(s, "Prop")
sw = ch.switch_parent(s, "Prop", "Other")
s2 = state(); s2["Other"]["location"] = (-2, 6, 1)
moved = C.ConstraintStack([ch]).evaluate(s2, "Prop")["Prop"]["location"]
x, y = panel(2, "3 child-of parent switch",
             [f"Hero -> Other keep_transform",
              f"world {sw['world_before']['location']} -> "
              f"{tuple(round(v,6) for v in sw['world_after']['location'])}",
              f"new parent +1y: prop y={moved[1]:.3f}"])
for name, col in (("Hero", COL[0]), ("Other", COL[1]), ("Prop", COL[2])):
    p = s[name]["location"]
    dot(x, y, 128 + p[0] * 20, 95 - p[1] * 11, col, 6, name)
rows.append({"parent": "Constraints: copy/limit",
             "sub_feature": "child-of parent switch",
             "api": "ChildOf.switch_parent/set_inverse",
             "named_test": "test_wave26_child_of_parent_switch",
             "metrics": {"from": sw["from"], "to": sw["to"],
                         "world_before": list(sw["world_before"]["location"]),
                         "world_after": list(sw["world_after"]["location"]),
                         "moved_with_new_parent": list(moved)},
             "check": math.dist(sw["world_before"]["location"],
                                sw["world_after"]["location"]) < 1e-9
             and abs(moved[1] - 3.0) < 1e-9})

# 4 maintain offset
s = state()
jumped = C.ConstraintStack([C.CopyLocation("Hero")]).evaluate(
    s, "Prop")["Prop"]["location"]
keep = C.CopyLocation("Hero"); off = keep.maintain_offset(s, "Prop")
kept = C.ConstraintStack([keep]).evaluate(s, "Prop")["Prop"]["location"]
x, y = panel(3, "4 maintain offset",
             [f"offset captured {off}", f"without: prop snaps {jumped}",
              f"with:    prop stays {kept}"])
dot(x, y, 92, 59, COL[0], 7, "Hero=snap")
dot(x, y, 188, 59, COL[3], 7, "kept")
d.line([x + 92, y + 59, x + 188, y + 59], fill=(120, 120, 130), width=1)
rows.append({"parent": "Constraints: copy/limit",
             "sub_feature": "maintain offset",
             "api": "CopyLocation/Rotation/Scale.maintain_offset",
             "named_test": "test_wave26_maintain_offset",
             "metrics": {"offset": list(off), "jumped": list(jumped),
                         "kept": list(kept)},
             "check": kept == (4.0, 2.0, 3.0) and jumped == (1.0, 2.0, 3.0)})

# 5 pose dict roundtrip
arm = humanoid(1.8)
arm.rotate("upper_arm.L", (0, 0, 1), 35); arm.rotate("head", (1, 0, 0), -12)
lib = PoseLibrary(); lib.add("wave", arm)
data = json.loads(json.dumps(lib.to_dict()))
clone = PoseLibrary.from_dict(data)
arm.reset_pose(); clone.apply(arm, "wave")
tail = arm.tail("hand.L")
x, y = panel(4, "5 pose dict roundtrip",
             [f"poses {sorted(clone.names)} bones {len(data['wave'])}",
              f"JSON roundtrip equal={clone.to_dict() == lib.to_dict()}",
              f"hand.L tail {tuple(round(v,3) for v in tail)}"])
for name in arm.names:
    a, b = arm.head(name), arm.tail(name)
    d.line([x + 128 + a[0] * 55, y + 122 - a[2] * 55,
            x + 128 + b[0] * 55, y + 122 - b[2] * 55], fill=COL[4], width=3)
rows.append({"parent": "Pose library",
             "sub_feature": "pose dict roundtrip",
             "api": "PoseLibrary.to_dict/from_dict (validated)",
             "named_test": "test_wave26_pose_dict_roundtrip",
             "metrics": {"poses": sorted(clone.names),
                         "bones": len(data["wave"]),
                         "hand_tail": list(tail)},
             "check": clone.to_dict() == lib.to_dict()})

# 6 driver error report
s = state(); ds = D.DriverSystem()
ds.add("Prop.location.z", "a*2", variables={"a": "Hero.location.z"})
ds.add("Prop.location.x", "1/(a-3)", variables={"a": "Hero.location.z"})
ds.add("Prop.location.y", "b+1", variables={"b": "Prop.location.z"})
rep = ds.report(s, frame=12)
x, y = panel(5, "6 driver error report",
             [f"ok={rep['ok']} errors={rep['errors']} frame={rep['frame']}",
              f"result loc {rep['state']['Prop']['location']}",
              "broken channel unchanged, rest applied"])
for j, r in enumerate(rep["drivers"]):
    col = COL[0] if r["ok"] else (240, 110, 110)
    txt = f"{r['target'].split('.')[-1]}: " + (
        str(r["value"]) if r["ok"] else "ERROR div0")
    d.text((x + 16, y + 42 + j * 22), txt, font=font(12), fill=col)
rows.append({"parent": "Drivers", "sub_feature": "driver error report",
             "api": "Driver.report/DriverSystem.report",
             "named_test": "test_wave26_driver_error_report",
             "metrics": {"ok": rep["ok"], "errors": rep["errors"],
                         "result_location": list(
                             rep["state"]["Prop"]["location"]),
                         "drivers": [{k: r.get(k) for k in
                                      ("target", "ok", "value", "error")}
                                     for r in rep["drivers"]]},
             "check": rep["errors"] == 1
             and rep["state"]["Prop"]["location"] == (4, 7.0, 6.0)})

assert all(r["check"] for r in rows), rows
PROOF.mkdir(exist_ok=True)
img.save(PROOF / "wave26_nla_rig.png")
out = {"wave": "wave26_nla_rig",
       "area": "9 NLA/Constraints/Drivers + 10 Rigging (Drivers parent "
               "is frozen under area 8, labelled)",
       "baseline_breadth": "874/1038, advanced 104/120 (wave25 confirmed)",
       "candidate_rows": [{"parent": r["parent"],
                           "sub_feature": r["sub_feature"]} for r in rows],
       "candidate_flip": "+6 -> 880/1038 if adjudicated; advanced +0",
       "rows": rows, "row_count": len(rows), "checks_all_true": True,
       "excluded": "these 6 were the only area 9/10 (+Drivers) frozen "
                   "rows absent from every prior proof/*.json row set "
                   "and not frozen-PASS; reconstruction script-checked",
       "contact_png": "wave26_nla_rig.png",
       "checklist_final_edited": False,
       "seconds": round(time.time() - t0, 3),
       "note": "no other area 9/10 rows remain unclaimed; RAM last, "
               "no removal"}
(PROOF / "wave26_nla_rig.json").write_text(json.dumps(out, indent=1))
print("proof ok", len(rows), "rows", out["seconds"], "s")
