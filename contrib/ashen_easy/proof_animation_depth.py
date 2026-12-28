"""Proof: graph-editor F-curves, NLA mixing, drivers+constraints depth.

Renders proof/animation_depth_frames.png (curve plot with handles,
NLA strip bars + sampled channel, 6 top-down scene frames driven by
drivers/constraints) and proof/animation_depth.json with asserted
metrics. Run: python contrib/ashen_easy/proof_animation_depth.py
"""
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw

from ashen_easy import animation as anim
from ashen_easy import constraints as con
from ashen_easy import drivers as drv

OUT = pathlib.Path(__file__).parent / "proof"
W, H = 1280, 860
img = Image.new("RGB", (W, H), (18, 20, 26))
d = ImageDraw.Draw(img)


def panel(x, y, w, h, title):
    d.rounded_rectangle([x, y, x + w, y + h], 8, fill=(28, 31, 40),
                        outline=(70, 76, 92))
    d.text((x + 12, y + 8), title, fill=(220, 225, 235))
    return x + 16, y + 34, w - 32, h - 50


def plot(x, y, w, h, series, xr, yr):
    for gx in range(5):
        px = x + w * gx / 4
        d.line([px, y, px, y + h], fill=(45, 50, 62))
    for gy in range(5):
        py = y + h * gy / 4
        d.line([x, py, x + w, py], fill=(45, 50, 62))
    for pts, color, width in series:
        mapped = [(x + (px - xr[0]) / (xr[1] - xr[0]) * w,
                    y + h - (py - yr[0]) / (yr[1] - yr[0]) * h)
                   for px, py in pts]
        d.line(mapped, fill=color, width=width)
    return lambda px, py: (x + (px - xr[0]) / (xr[1] - xr[0]) * w,
                           y + h - (py - yr[0]) / (yr[1] - yr[0]) * h)


# --- 1. Graph editor: Bezier keys/handles + cycles/noise modifiers
curve = anim.FCurve("location", 2, [(0, 0), (12, 3), (24, 0.5), (36, 2.5)])
cyc = anim.FCurve("rotation", 2, [(0, 0, "linear"), (12, 2)])
cyc.add_modifier(anim.CyclesModifier("repeat_offset", "repeat_offset"))
noise = anim.FCurve("props.shake", 0, [(0, 1), (48, 1)])
noise.add_modifier(anim.NoiseModifier(0.35, 0.25, seed=5, depth=2))
x, y, w, h = panel(16, 16, 620, 330,
                   "Graph editor data: Bezier F-curve + handles, "
                   "Cycles(repeat_offset), Noise")
to_px = plot(x, y, w, h, [
    ([(f / 4, curve.evaluate(f / 4)) for f in range(0, 193)],
     (90, 200, 255), 3),
    ([(f / 4, cyc.evaluate(f / 4) / 3) for f in range(0, 193)],
     (255, 190, 90), 2),
    ([(f / 4, noise.evaluate(f / 4)) for f in range(0, 193)],
     (150, 255, 170), 2),
], (0, 48), (-0.5, 3.6))
for i, pt in enumerate(curve.points):
    left, right = curve.handles(i)
    for handle in (left, right):
        d.line([to_px(*pt.co), to_px(*handle)], fill=(200, 120, 255), width=1)
        hx, hy = to_px(*handle)
        d.ellipse([hx - 3, hy - 3, hx + 3, hy + 3], fill=(200, 120, 255))
    px, py = to_px(*pt.co)
    d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 255, 255))

# --- 2. NLA: layers/strips (blend, hold, meta, animated influence)
walk = anim.Clip("walk", {"bob": [(0, 0), (0.5, 0.4), (1, 0)]})
wave = anim.Clip("wave", {"bob": [(0, 0.8), (1, 0.8)]})
meta = anim.MetaStrip([anim.Strip(walk, repeat=2)], start=3.0, scale=1.0)
mixer = anim.Mixer([
    anim.Layer("base", [anim.Strip(walk, repeat=6)]),
    anim.Layer("meta", [meta]),
    anim.Layer("top", [anim.Strip(
        wave, start=4.0, blend_in=1.0, blend_out=0.5, mode="add",
        influence_curve=anim.FCurve("i", 0, [(4, 0, "linear"), (6, 1)]))]),
], base={"bob": 0.0})
x, y, w, h = panel(652, 16, 612, 330,
                   "NLA: base walk + meta strip + additive wave "
                   "(animated influence)")
rows = [("base", 0, 6, (90, 200, 255)), ("meta", 3, 5, (150, 255, 170)),
        ("top", 4, 5, (255, 190, 90))]
for i, (name, start, end, color) in enumerate(rows):
    ry = y + 14 + i * 34
    d.text((x, ry + 4), name, fill=(200, 205, 215))
    bx = x + 60 + start / 6 * (w - 70)
    bw = (end - start) / 6 * (w - 70)
    d.rounded_rectangle([bx, ry, bx + bw, ry + 22], 5, fill=color)
plot(x + 60, y + 130, w - 70, h - 140,
     [([(t / 20, mixer.sample(t / 20)["bob"]) for t in range(121)],
       (255, 120, 160), 3)], (0, 6), (-0.1, 1.6))

# --- 3. Drivers + constraints scene frames (top-down)
action = anim.Action("wave", [anim.FCurve("rotation", 2,
                                          [(0, 0), (24, 90)])])
frames_data = []
x, y, w, h = panel(16, 362, 1248, 482,
                   "Drivers + constraints, 6 frames: hero (FollowPath), "
                   "arrow (TrackTo), arm (StretchTo), crate "
                   "(LimitDistance), piston (distance driver)")
cell_w = w / 6
for fi, frame in enumerate([0, 10, 20, 30, 40, 48]):
    state = {
        "Hero": {"location": (-4, -3, 0), "rotation": (0, 0, 0),
                 "scale": (1, 1, 1), "props": {"u": frame / 48}},
        "Arrow": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                  "scale": (1, 1, 1), "props": {}},
        "Arm": {"location": (-2.5, 2.5, 0), "rotation": (0, 0, 0),
                "scale": (1, 1, 1), "props": {}},
        "Crate": {"location": (4.5, 3.5, 0), "rotation": (0, 0, 0),
                  "scale": (1, 1, 1), "props": {}},
        "Piston": {"location": (2.5, -2.5, 0), "rotation": (0, 0, 0),
                   "scale": (1, 1, 1), "props": {}},
    }
    stacks = {
        "Hero": con.ConstraintStack([con.FollowPath(
            [(-4, -3, 0), (0, 3, 0), (4, -3, 0)], offset_channel="Hero.props.u",
            face=True)]),
        "Arrow": con.ConstraintStack([con.TrackTo("Hero")]),
        "Arm": con.ConstraintStack([con.StretchTo("Hero", rest_length=3,
                                                  volume=0.7)]),
        "Crate": con.ConstraintStack([con.LimitDistance("Hero", 3.0,
                                                        "on_surface")]),
        "Piston": con.ConstraintStack([con.ActionConstraint(
            action, "Hero.props.u", (0, 1))]),
    }
    drivers = drv.DriverSystem()
    drivers.add("Piston.location.z", "d * 0.2", variables={
        "d": {"type": "distance", "objects": ("Hero", "Piston")}})
    # hero path first (drivers read its location), then rest
    state = stacks["Hero"].evaluate(state, "Hero", frame=frame)
    state = drivers.evaluate(state, frame=frame)
    for name in ("Arrow", "Arm", "Crate", "Piston"):
        state = stacks[name].evaluate(state, name, frame=frame)
    frames_data.append({"frame": frame,
                        "hero": [round(v, 3) for v in state["Hero"]["location"]],
                        "arrow_yaw": round(state["Arrow"]["rotation"][2], 2),
                        "arm_stretch": round(state["Arm"]["scale"][1], 3),
                        "crate_dist": round(math.dist(
                            state["Crate"]["location"],
                            state["Hero"]["location"]), 3),
                        "piston_z": round(state["Piston"]["location"][2], 3),
                        "piston_yaw": round(state["Piston"]["rotation"][2], 2)})
    cx = x + fi * cell_w
    d.rectangle([cx + 4, y, cx + cell_w - 8, y + h - 30],
                outline=(55, 60, 74))
    d.text((cx + 10, y + h - 24), f"f{frame}", fill=(200, 205, 215))

    def P(px, py, cx=cx):
        return (cx + cell_w / 2 + px * (cell_w / 13),
                y + (h - 30) / 2 - py * (cell_w / 13))
    hero = state["Hero"]["location"]
    for name, color, r in (("Hero", (255, 210, 90), 9),
                           ("Crate", (150, 255, 170), 7),
                           ("Piston", (255, 120, 160), 7)):
        px, py = P(*state[name]["location"][:2])
        d.ellipse([px - r, py - r, px + r, py + r], fill=color)
        d.text((px - r, py + r + 2), name, fill=color)
    for name, color in (("Arrow", (90, 200, 255)), ("Arm", (200, 120, 255))):
        loc = state[name]["location"]
        yaw = math.radians(state[name]["rotation"][2])
        length = 1.2 if name == "Arrow" else 3 * state[name]["scale"][1] / 2
        tip = (loc[0] + math.sin(yaw) * length, loc[1] + math.cos(yaw) * length)
        d.line([P(*loc[:2]), P(*tip)], fill=color, width=4)
        px, py = P(*loc[:2])
        d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=color)
        d.text((px - 10, py + 9), name, fill=color)
    d.line([P(*hero[:2]), P(*state["Crate"]["location"][:2])],
           fill=(90, 95, 110), width=1)

metrics = {
    "fcurve_at_keys": [curve.evaluate(p.frame) for p in curve.points],
    "cycles_repeat_offset_f30": round(cyc.evaluate(30), 4),
    "noise_deterministic": noise.evaluate(7) == noise.evaluate(7),
    "nla_bob_t0_t45_t55": [round(mixer.sample(t)["bob"], 4)
                           for t in (0, 4.5, 5.5)],
    "frames": frames_data,
}
assert metrics["fcurve_at_keys"] == [0.0, 3.0, 0.5, 2.5]
assert metrics["cycles_repeat_offset_f30"] == 5.0
assert all(abs(f["crate_dist"] - 3.0) < 1e-6 for f in frames_data)
assert frames_data[0]["piston_yaw"] == 0.0
assert abs(frames_data[-1]["piston_yaw"] - 90.0) < 1e-6
OUT.mkdir(exist_ok=True)
img.save(OUT / "animation_depth_frames.png")
(OUT / "animation_depth.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
print("wrote", OUT / "animation_depth_frames.png")
