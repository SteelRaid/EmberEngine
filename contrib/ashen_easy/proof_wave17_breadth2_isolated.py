"""Wave17 breadth2 isolated proofs: animation/rig/physics/output.

12 rows CHECKLIST-FINAL lists as API+TEST, NO INSPECTED PROOF, all
different from wave16 breadth1 (kelvin/noise/bezier) and breadth2
(overshoot/extrapolation/NLA-strip/IK-pole/wall/heavy/wind/snow/
shorts/caption/glow/mux). Each proof isolates one row (same setup,
only that switch/mode/value changes), asserts numerically before
writing, and writes one labelled PNG. Fit-modes runs real ffmpeg
through output.filter_complex. CHECKLIST-FINAL is NOT edited here;
recount decides PASS.

Writes proof/wave17_breadth2_*.png (12 + contact + exact 1920x1080)
and proof/wave17_breadth2_isolated.json.
Run: python proof_wave17_breadth2_isolated.py
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import Clip, Layer, Mixer, Strip, Track, ease, steps  # noqa: E402
from ashen_easy.physics import World, rain, sparks  # noqa: E402
from ashen_easy.rigging import Armature, ShapeKeys  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, PINK, GREEN, RED = ((80, 200, 255), (255, 200, 80),
                                 (255, 110, 160), (110, 230, 140),
                                 (255, 90, 90))
W, H = 960, 540


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def plot(d, box, series, xr, yr, xlabel="", ylabel="", hlines=(), vlines=()):
    x0, y0, x1, y1 = box
    d.rectangle(box, outline=(70, 75, 85))
    px = lambda x: x0 + (x - xr[0]) / (xr[1] - xr[0]) * (x1 - x0)  # noqa: E731
    py = lambda y: y1 - (y - yr[0]) / (yr[1] - yr[0]) * (y1 - y0)  # noqa: E731
    for hy, lab in hlines:
        d.line([(x0, py(hy)), (x1, py(hy))], fill=(90, 60, 60))
        d.text((x0 + 4, py(hy) - 14), lab, fill=RED)
    for vx, lab in vlines:
        d.line([(px(vx), y0), (px(vx), y1)], fill=(60, 70, 60))
        d.text((px(vx) + 4, y0 + 4), lab, fill=GREEN)
    for pts, color, _label in series:
        d.line([(px(x), py(y)) for x, y in pts], fill=color, width=3)
    ly = y0 + 6
    for _pts, color, label in series:
        d.line([(x1 - 300, ly + 6), (x1 - 272, ly + 6)], fill=color, width=3)
        d.text((x1 - 266, ly), label, fill=color)
        ly += 18
    d.text((x0, y1 + 6), f"{xlabel}  x:{xr[0]}..{xr[1]}  y:{yr[0]}..{yr[1]} {ylabel}",
           fill=GREY)
    return px, py


def save(img, slug):
    path = PROOF / f"wave17_breadth2_{slug}.png"
    img.save(path)
    return path.name


# ---------------------------------------------------------------- animation
def a1_steps_easing(m):
    fn = steps(4)
    probes = [0, 0.24, 0.25, 0.49, 0.5, 0.74, 0.75, 0.99, 1]
    vals = [fn(t) for t in probes]
    assert vals == [0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0], vals
    assert len({fn(i / 400) for i in range(400)}) == 4  # 4 treads before 1
    ts = [i / 400 for i in range(401)]
    img, d = canvas("A1 EASING: steps(4) staircase (vs linear)",
                    "same t 0..1; only easing changes; flat treads, jumps at .25/.5/.75")
    plot(d, (60, 70, 920, 480),
         [([(t, ease("linear", t)) for t in ts], GREY, "linear"),
          ([(t, fn(t)) for t in ts], CYAN, "steps(4): 0,.25,.5,.75,1")],
         (0, 1), (-0.05, 1.1), "t", "value",
         vlines=[(0.25, ".25"), (0.5, ".5"), (0.75, ".75")])
    m["metrics"] = {"probes": dict(zip(map(str, probes), vals)),
                    "distinct_values_before_t1": 4}
    return save(img, "a1_steps_easing")


def a2_hold_jumps(m):
    hold = Track("x", [(0, 1, "hold"), (2, 9)])
    lin = Track("x", [(0, 1, "linear"), (2, 9)])
    assert hold.sample(0) == hold.sample(1.999) == 1.0
    assert hold.sample(2) == 9.0 and lin.sample(1) == 5.0
    ts = [i * 0.01 for i in range(261)]
    img, d = canvas("A2 KEYFRAME TRACK: hold jumps at next key (vs linear)",
                    "same keys (0,1)->(2,9); only segment easing hold/linear changes")
    plot(d, (60, 70, 920, 480),
         [([(t, lin.sample(t)) for t in ts], GREY, "linear: 5.0 at t=1"),
          ([(t, hold.sample(t)) for t in ts], PINK,
           "hold: 1.0 until t=2, then 9.0")],
         (0, 2.6), (0, 10), "t seconds", "x", vlines=[(2, "key t=2")])
    m["metrics"] = {"hold_at_1.999": hold.sample(1.999),
                    "hold_at_2": hold.sample(2), "linear_at_1": lin.sample(1)}
    return save(img, "a2_hold_jumps_next_key")


def a3_angle_shortest_arc(m):
    tr = Track("az", [(0, 350), (2, 10)], angle=True)
    naive = Track("az", [(0, 350), (2, 10)])  # control: long way through 180
    mid = tr.sample(1) % 360
    assert abs(mid) < 1e-9 and naive.sample(1) == 180.0
    swept = [tr.sample(i * 0.02) % 360 for i in range(101)]
    # shortest arc stays within 20deg of 0/360, never near 180
    assert all(min(v, 360 - v) <= 10.0001 for v in swept)
    img, d = canvas("A3 KEYFRAME TRACK: angle shortest arc 350->10 deg",
                    "same keys; angle=True crosses 0 (20deg sweep), control sweeps 340deg")
    cx, cy, r = 330, 290, 180
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(70, 75, 85), width=2)
    for deg, lab, col, dx, dy in ((350, "350 start", CYAN, -95, -22),
                          (0, "0 mid", GREEN, -18, -34),
                          (10, "10 end", AMBER, 14, -10),
                          (180, "180 naive mid", RED, 14, -8)):
        a = math.radians(deg - 90)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=col)
        d.text((x + dx, y + dy), lab, fill=col)
    for i in range(101):  # travelled arc, thick green near top
        a = math.radians(swept[i] - 90)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=GREEN)
    for i, line in enumerate([
            "angle=True sample(1) % 360 = 0.0",
            "naive linear sample(1) = 180.0",
            "travelled sweep = 20 deg (350->360/0->10)",
            "max distance from 0 along path = 10 deg",
            "green dots = actual sampled path"]):
        d.text((580, 150 + i * 34), line, fill=WHITE if i < 2 else GREY)
    m["metrics"] = {"angle_mid_mod360": round(mid, 9),
                    "naive_mid": naive.sample(1), "sweep_deg": 20,
                    "max_dist_from_zero_deg": round(
                        max(min(v, 360 - v) for v in swept), 4)}
    return save(img, "a3_angle_shortest_arc")


def a4_add_multiply_modes(m):
    add = Clip("a", {"x": [(0, 10), (1, 10)]})
    mul = Clip("m", {"x": [(0, 3), (1, 3)]})
    rep = Clip("r", {"x": [(0, 10), (1, 10)]})
    variants = {
        "replace (base 2)": Mixer([Layer("l", [Strip(rep)])], base={"x": 2}),
        "add (base 2)": Mixer([Layer("l", [Strip(add, mode="add")])],
                              base={"x": 2}),
        "add then multiply": Mixer(
            [Layer("l", [Strip(add, mode="add"),
                         Strip(mul, mode="multiply")])], base={"x": 2}),
    }
    got = {k: v.sample(0.5)["x"] for k, v in variants.items()}
    assert got == {"replace (base 2)": 10.0, "add (base 2)": 12.0,
                   "add then multiply": 36.0}, got  # (2+10)*3
    img, d = canvas("A4 NLA LAYERS: add / multiply modes (vs replace)",
                    "same base x=2, same strip values 10 and 3; only Strip mode changes")
    for i, (name, val) in enumerate(got.items()):
        y = 140 + i * 110
        col = (GREY, CYAN, AMBER)[i]
        d.text((70, y - 26), f"{name}: x = {val:.0f}", fill=col)
        d.rectangle([70, y, 70 + val * 20, y + 44], fill=col)
    d.text((70, 480), "replace=10   add=2+10=12   add+multiply=(2+10)*3=36",
           fill=WHITE)
    m["metrics"] = got
    return save(img, "a4_nla_add_multiply_modes")


# ------------------------------------------------------------------ rigging
def _arm():
    arm = Armature()
    arm.add_chain(["upper", "fore", "hand"],
                  [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    return arm


def r1_ik_unreachable_clamps(m):
    near = _arm().solve_ik("upper", "fore", target=(0.4, 0, 1.4),
                           pole=(0.3, 0, 2.4))
    far = _arm().solve_ik("upper", "fore", target=(2, 0, 1.4))
    assert near.reached and not far.reached
    assert all(abs(a - b) < 1e-9 for a, b in zip(far.end, (0.55, 0, 1.4)))
    assert abs(far.distance - 1.45) < 1e-9
    assert abs(math.dist((0, 0, 1.4), far.elbow) - 0.3) < 1e-6
    assert abs(math.dist(far.elbow, far.end) - 0.25) < 1e-6
    img, d = canvas("R1 TWO-BONE IK: unreachable target clamps to full extension",
                    "same arm 0.30+0.25=0.55 reach; target 0.4 reached, target 2.0 clamped")
    px = lambda x: 90 + x * 300  # noqa: E731
    for row, (label, r, tx, col) in enumerate((
            ("target x=0.4: reached", near, 0.4, GREEN),
            ("target x=2.0: NOT reached, end x=0.55", far, 2.0, PINK))):
        y = 190 + row * 190
        pts = [(px(0), y), (px(r.elbow[0]), y - (r.elbow[2] - 1.4) * 300),
               (px(r.end[0]), y)]
        d.line(pts, fill=col, width=7)
        for p in pts:
            d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], fill=col)
        d.ellipse([px(tx) - 11, y - 11, px(tx) + 11, y + 11],
                  outline=AMBER, width=3)
        d.text((px(tx) - 30, y + 20), f"target {tx}", fill=AMBER)
        d.text((90, y - 95), label, fill=col)
        d.line([(px(0.55), y - 55), (px(0.55), y + 45)], fill=(90, 60, 60))
    d.text((px(0.55) + 8, 120), "max reach 0.55", fill=RED)
    m["metrics"] = {"near_reached": near.reached, "far_reached": far.reached,
                    "far_end": [round(v, 4) for v in far.end],
                    "far_distance_to_target": round(far.distance, 4),
                    "bone_lengths": [0.3, 0.25]}
    return save(img, "r1_ik_unreachable_clamps")


def r2_shape_blend_values(m):
    base = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    keys = ShapeKeys(base)
    keys.add("up", [(x, y, 1) for x, y, _z in base])
    keys.add_delta("wide", [(0, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0)])
    assert keys.blend({"up": 0}) == base
    assert keys.blend({"up": 0.5})[1] == (1, 0, 0.5)
    both = keys.blend({"up": 1, "wide": 0.5})
    assert both[1] == (1.5, 0, 1) and both[3] == (1.5, 1, 1)
    img, d = canvas("R2 SHAPE KEYS: blend values (up 0 / 0.5 / 1, +wide 0.5)",
                    "same 4-vertex quad; only blend weights change; side view x/z + top inset")
    panels = [("up=0 (base)", keys.blend({"up": 0}), GREY),
              ("up=0.5", keys.blend({"up": 0.5}), CYAN),
              ("up=1 + wide=0.5", both, AMBER)]
    for i, (label, verts, col) in enumerate(panels):
        x0 = 50 + i * 305
        d.rectangle([x0, 90, x0 + 280, 440], outline=(70, 75, 85))
        d.text((x0 + 10, 100), label, fill=col)
        # side view: x horizontal, z vertical (front edge verts 0->1)
        P = lambda v: (x0 + 40 + v[0] * 120, 400 - v[2] * 220)  # noqa: E731
        d.line([P(verts[0]), P(verts[1])], fill=col, width=6)
        for v in (verts[0], verts[1]):
            x, y = P(v)
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=col)
        d.line([(x0 + 20, 400), (x0 + 260, 400)], fill=GREEN, width=2)
        d.text((x0 + 10, 410), f"v1={tuple(round(c,2) for c in verts[1])}",
               fill=WHITE)
    m["metrics"] = {"up0_v1": list(keys.blend({"up": 0})[1]),
                    "up05_v1": list(keys.blend({"up": 0.5})[1]),
                    "up1_wide05_v1": list(both[1])}
    return save(img, "r2_shape_blend_values")


# ------------------------------------------------------------------ physics
def p1_static_sphere_deflect(m):
    def run(sphere):
        w = World(ground_z=None, gravity=(0, 0, 0))
        if sphere:
            w.add_static_sphere((2, 0, 0), radius=1)
        b = w.ball((0, 0.3, 0), radius=0.5, velocity=(3, 0, 0),
                   bounciness=1, friction=0)
        traj = [(0.0, 0.3)]
        for _ in range(20):
            w.step(1 / 24, substeps=4)
            traj.append(tuple(b.position[:2]))
        return b, traj
    b, traj = run(True)
    _c, free = run(False)
    assert abs(b.velocity[1]) > 0.5 and abs(free[-1][1] - 0.3) < 1e-9
    speed = math.hypot(*b.velocity[:2])
    assert abs(speed - 3.0) < 0.05, speed  # elastic: speed kept, dir changed
    img, d = canvas("P1 COLLIDERS: static sphere deflects (vs no-sphere control)",
                    "same ball r=0.5 v=(3,0) offset y=0.3; sphere r=1 at (2,0) on/off")
    px = lambda x: 300 + x * 150  # noqa: E731
    py = lambda y: 300 - y * 150  # noqa: E731
    d.ellipse([px(0.5), py(1.5), px(3.5), py(-1.5)], outline=(90,95,105), width=1)
    d.text((px(0.5), py(1.5) - 18), "contact dist 1.5 (sphere+ball r)", fill=GREY)
    d.ellipse([px(1), py(1), px(3), py(-1)], outline=AMBER, width=4)
    d.text((px(2) - 45, py(0) - 8), "sphere r=1", fill=AMBER)
    d.line([(px(x), py(y)) for x, y in free], fill=GREY, width=3)
    d.line([(px(x), py(y)) for x, y in traj], fill=CYAN, width=4)
    d.text((60, 480), "grey = control straight y=0.3    "
                       f"cyan = deflected, vy={b.velocity[1]:+.2f}, |v|={speed:.2f}",
           fill=WHITE)
    m["metrics"] = {"final_velocity": [round(v, 4) for v in b.velocity],
                    "speed_after": round(speed, 4),
                    "control_final_y": round(free[-1][1], 4)}
    return save(img, "p1_static_sphere_deflect")


def p2_rain_dies_ground(m):
    e = rain(center=(0, 0, 5), size=(10, 6), rate=240, seed=3)
    e.prewarm(1.0)
    before = [(p.position[0], p.position[2]) for p in e.particles]
    vz = [p.velocity[2] for p in e.particles]
    assert len(before) > 50 and all(v < -5 for v in vz)
    assert all(z > 0 for _x, z in before)
    assert all(p.stretch == 8.0 for p in e.particles)
    e.rate = 0  # same drops: they must die at ground, not pile up
    for _ in range(120):
        e.step(1 / 60)
    assert len(e) == 0, len(e)
    img, d = canvas("P2 RAIN PRESET: falls fast, dies at ground (no pile-up)",
                    "prewarm 1s, then rate=0 same drops; left live streaks, right +2s")
    for pts, x0, label, col in ((before, 40, f"live: {len(before)} drops, "
                                 f"vz {min(vz):.1f}..{max(vz):.1f}", CYAN),
                                ([], 500, "after +2s rate=0: 0 left", PINK)):
        d.rectangle([x0, 80, x0 + 420, 460], outline=(70, 75, 85))
        gy = 440
        d.line([(x0, gy), (x0 + 420, gy)], fill=GREEN, width=3)
        d.text((x0 + 8, 88), label, fill=col)
        d.text((x0 + 8, gy + 8), "ground z=0 (kill)", fill=GREEN)
        for x, z in pts:
            cx, cy = x0 + 210 + x * 38, gy - z * 62
            d.line([(cx, cy), (cx, cy + 16)], fill=col, width=2)  # stretch=8
    m["metrics"] = {"drops_after_prewarm": len(before),
                    "vz_min": round(min(vz), 3), "vz_max": round(max(vz), 3),
                    "stretch": 8.0, "remaining_after_2s_rate0": len(e)}
    return save(img, "p2_rain_falls_dies_ground")


def p3_alpha_fades_snapshot(m):
    e = sparks(rate=0, seed=0)
    e.burst(3)
    snap_keys = sorted(e.snapshot()[0])
    assert snap_keys == ["alpha", "color", "position", "size", "stretch",
                         "velocity"], snap_keys
    p = e.particles[0]
    fracs = [i / 20 for i in range(21)]
    alphas = []
    for f in fracs:
        p.age = p.lifetime * f
        alphas.append(e.snapshot()[0]["alpha"])
    assert alphas[0] == 0.0 and alphas[10] == 1.0 and alphas[-1] == 0.0
    assert alphas[18] < 0.5  # age 90% -> faded
    img, d = canvas("P3 PARTICLES: alpha fades over life (snapshot alpha)",
                    "same particle, age fraction swept 0..1; alpha read via snapshot()")
    plot(d, (60, 70, 700, 480),
         [(list(zip(fracs, alphas)), AMBER, "snapshot alpha")],
         (0, 1), (-0.05, 1.15), "age / lifetime", "alpha",
         vlines=[(0.75, "fade starts .75")])
    for i, f in enumerate((0.0, 0.5, 0.9, 1.0)):
        p.age = p.lifetime * f
        a = e.snapshot()[0]["alpha"]
        y = 120 + i * 90
        shade = int(30 + a * 225)
        d.ellipse([760, y, 820, y + 60], fill=(shade, int(shade * 0.7), 40))
        d.text((835, y + 20), f"age {f:.0%} a={a:.2f}", fill=WHITE)
    d.text((60, 505), "snapshot keys: " + ", ".join(snap_keys), fill=GREY)
    m["metrics"] = {"alpha_at_age_frac": {str(f): round(a, 4)
                                          for f, a in zip(fracs, alphas)
                                          if f in (0.0, 0.5, 0.75, 0.9, 1.0)},
                    "snapshot_keys": snap_keys}
    return save(img, "p3_alpha_fades_snapshot")


# ------------------------------------------------------------------- output
def o1_film_exact(m):
    f = out.get_preset("film")
    k = out.get_preset("film_4k")
    assert (f.width, f.height, f.fps) == (1920, 1080, 24)
    assert f.aspect_label == "16:9" and f.orientation == "landscape"
    assert (k.width, k.height) == (3840, 2160)
    exact = Image.new("RGB", (f.width, f.height), (24, 60, 110))
    ed = ImageDraw.Draw(exact)
    ed.rectangle([0, 0, f.width - 1, f.height - 1], outline=AMBER, width=8)
    ed.ellipse([f.width / 2 - 300, f.height / 2 - 300,
                f.width / 2 + 300, f.height / 2 + 300], outline=WHITE, width=6)
    ed.text((40, 40), "1920x1080 @24  16:9 exact", fill=WHITE)
    exact_path = PROOF / "wave17_breadth2_film_exact_1920x1080.png"
    exact.save(exact_path)
    with Image.open(exact_path) as reopened:
        assert reopened.size == (1920, 1080), reopened.size
    img, d = canvas("O1 OUTPUT PRESET: film 16:9 exact",
                    "exact artifact scaled to fit (circle stays circle); file is 1920x1080")
    img.paste(exact.resize((640, 360)), (60, 90))
    d.rectangle([60, 90, 700, 450], outline=AMBER, width=2)
    for i, line in enumerate([
            f"film: {f.width}x{f.height} @ {f.fps}fps",
            f"aspect={f.aspect_label} ratio={f.width / f.height:.4f} (=16/9)",
            f"orientation={f.orientation}",
            f"film_4k: {k.width}x{k.height} @ {k.fps}fps",
            "reopened size verified (1920, 1080)"]):
        d.text((60, 465 + i * 16) if i == 4 else (725, 120 + i * 40),
               line, fill=WHITE if i < 2 else GREY)
    m["metrics"] = {"width": f.width, "height": f.height, "fps": f.fps,
                    "aspect_label": f.aspect_label,
                    "film_4k": [k.width, k.height],
                    "exact_file": exact_path.name}
    return save(img, "o1_film_16x9_exact")


def o2_broadcast_areas(m):
    title = out.safe_area("film", "title")
    action = out.safe_area("film", "action")
    assert (title.rect.x, title.rect.y) == (96, 54)  # 5% of 1920x1080
    assert action.margins["left"] < title.margins["left"]
    assert action.contains_rect(title.rect)  # title nested inside action
    img, d = canvas("O2 SAFE AREAS: broadcast action/title (film 1920x1080)",
                    "frame scaled; cyan = action safe, green = title safe (nested)")
    sx, sy, scale = 190, 70, 0.33
    R = lambda r: [sx + r.x * scale, sy + r.y * scale,  # noqa: E731
                   sx + r.right * scale, sy + r.bottom * scale]
    d.rectangle([sx, sy, sx + 1920 * scale, sy + 1080 * scale],
                outline=WHITE, width=2)
    d.rectangle(R(action.rect), outline=CYAN, width=3)
    d.rectangle(R(title.rect), fill=(25, 70, 40), outline=GREEN, width=3)
    d.text((sx + title.rect.x * scale + 10, sy + title.rect.y * scale + 10),
           "TITLE SAFE: keep text inside", fill=WHITE)
    for i, line in enumerate([
            f"action rect x={action.rect.x} y={action.rect.y} "
            f"{action.rect.width}x{action.rect.height}  margins {action.margins}",
            f"title rect x={title.rect.x} y={title.rect.y} "
            f"{title.rect.width}x{title.rect.height}  margins {title.margins}",
            "title inside action: True;  title inset = 5% of frame (96, 54)"]):
        d.text((sx, sy + 1080 * scale + 16 + i * 22),
               line, fill=WHITE if i < 2 else GREY)
    m["metrics"] = {"action_rect": action.rect.to_dict(),
                    "action_margins": action.margins,
                    "title_rect": title.rect.to_dict(),
                    "title_margins": title.margins,
                    "title_inside_action": True}
    return save(img, "o2_broadcast_areas")


def o3_fit_modes(m):
    preset = out.custom_preset(320, 180, fps=24)
    src = PROOF / "wave17_breadth2_fit_src.png"
    im = Image.new("RGB", (180, 320), (40, 90, 160))  # portrait source
    dd = ImageDraw.Draw(im)
    dd.ellipse([40, 110, 140, 210], fill=(255, 240, 200))  # 100px circle
    dd.rectangle([0, 0, 179, 24], fill=(255, 110, 160))
    dd.rectangle([0, 295, 179, 319], fill=(110, 230, 140))
    im.save(src)
    panels, stats = {}, {}
    for fit in ("pad", "crop", "stretch"):
        graph = out.filter_complex(preset, out.get_look("clean"), fit=fit)
        dst = PROOF / f"wave17_breadth2_fit_{fit}.png"
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-y", "-i", str(src),
             "-filter_complex", graph, "-map", "[vout]",
             "-frames:v", "1", str(dst)],
            capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr[-1200:]
        panels[fit] = Image.open(dst).convert("RGB")
        assert panels[fit].size == (320, 180)
        px = panels[fit].load()
        bright = [(x, y) for y in range(180) for x in range(320)
                  if sum(px[x, y]) > 600]  # the pale disc
        xs = [x for x, _y in bright]
        ys = [y for _x, y in bright]
        corner = sum(px[2, 2]) / 3
        stats[fit] = {"disc_w": max(xs) - min(xs) + 1,
                      "disc_h": max(ys) - min(ys) + 1,
                      "corner_mean": round(corner, 1)}
    # pad: black side bars + round disc; crop: filled + round disc, bars gone
    # (pink/green source edges cropped away); stretch: disc squashed wide
    assert stats["pad"]["corner_mean"] < 20
    assert stats["crop"]["corner_mean"] > 40
    assert abs(stats["pad"]["disc_w"] - stats["pad"]["disc_h"]) <= 3
    assert stats["stretch"]["disc_w"] > stats["stretch"]["disc_h"] * 2
    img, d = canvas("O3 LOOKS: fit modes pad/crop/stretch (real ffmpeg)",
                    "same portrait 180x320 source -> 320x180; only fit= changes")
    labels = {"pad": "pad: bars, disc round",
              "crop": "crop: fills, edges cut",
              "stretch": "stretch: disc squashed"}
    for i, fit in enumerate(("pad", "crop", "stretch")):
        x0 = 30 + i * 315
        img.paste(panels[fit].resize((300, 169)), (x0, 110))
        d.rectangle([x0, 110, x0 + 300, 279], outline=WHITE, width=1)
        d.text((x0, 85), labels[fit], fill=AMBER)
        s = stats[fit]
        d.text((x0, 292), f"disc {s['disc_w']}x{s['disc_h']}px", fill=WHITE)
        d.text((x0, 314), f"corner mean {s['corner_mean']}", fill=GREY)
    d.text((30, 370), "source 180x320 portrait, 100px disc, pink top / green "
                      "bottom edge bands", fill=GREY)
    d.text((30, 398), "pad keeps whole frame (black bars); crop fills frame "
                      "and cuts top/bottom;", fill=GREY)
    d.text((30, 426), "stretch fills frame but distorts disc aspect >2:1.",
           fill=GREY)
    m["metrics"] = stats
    return save(img, "o3_fit_modes")


ROWS = [
    ("8 Animation", "Easing library", "steps easing", a1_steps_easing),
    ("8 Animation", "Keyframe tracks", "hold jumps next key", a2_hold_jumps),
    ("8 Animation", "Keyframe tracks", "angle shortest arc",
     a3_angle_shortest_arc),
    ("9 NLA, Constraints, Drivers", "NLA layers / blending",
     "add multiply modes", a4_add_multiply_modes),
    ("10 Rigging, Skinning, Shape Keys", "Two-bone IK",
     "unreachable clamps", r1_ik_unreachable_clamps),
    ("10 Rigging, Skinning, Shape Keys", "Shape keys",
     "shape blend values", r2_shape_blend_values),
    ("11 Rigid Body & Particles", "Colliders", "static sphere deflect",
     p1_static_sphere_deflect),
    ("11 Rigid Body & Particles", "Rain/snow/sparks presets",
     "rain falls dies ground", p2_rain_dies_ground),
    ("11 Rigid Body & Particles", "Particle emitter core",
     "alpha fades snapshot", p3_alpha_fades_snapshot),
    ("18 Output, Video, Timeline (VSE)", "Output presets",
     "film 16:9 exact", o1_film_exact),
    ("18 Output, Video, Timeline (VSE)", "Safe areas / captions",
     "broadcast areas", o2_broadcast_areas),
    ("18 Output, Video, Timeline (VSE)", "Looks / grade on output",
     "fit modes", o3_fit_modes),
]


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    rows, thumbs = [], []
    for area, parent, sub, fn in ROWS:
        entry = {"area": area, "parent": parent, "sub_feature": sub,
                 "checklist_status_before": "API+TEST, NO INSPECTED PROOF"}
        entry["proof_png"] = fn(entry)
        rows.append(entry)
        thumbs.append(Image.open(PROOF / entry["proof_png"]).resize((480, 270)))
        print(sub, "ok", entry["proof_png"], entry["metrics"])
    contact = Image.new("RGB", (480 * 3 + 32, 270 * 4 + 40), BG)
    for i, th in enumerate(thumbs):
        contact.paste(th, (8 + (i % 3) * 488, 8 + (i // 3) * 278))
    contact.save(PROOF / "wave17_breadth2_contact.png")
    doc = {"wave": "wave17_breadth2", "rows": rows, "row_count": len(rows),
           "contact_sheet": "wave17_breadth2_contact.png",
           "checklist_final_edited": False,
           "seconds": round(time.perf_counter() - t0, 2),
           "checks_all_true": True}
    (PROOF / "wave17_breadth2_isolated.json").write_text(json.dumps(doc, indent=2))
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
