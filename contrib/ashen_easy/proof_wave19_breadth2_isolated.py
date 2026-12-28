"""Wave19 breadth2 isolated proofs: animation/rig/physics/output.

12 rows API+TEST, NO INSPECTED PROOF, all different from wave14/16/17/18
breadth rows. Each proof isolates one row (same setup, only that
switch/mode/value changes), asserts numerically before writing, and
writes one labelled PNG. CHECKLIST-FINAL is NOT edited; recount decides.
Local only. Freeze: heavy work must finish before 08:00 IST (in JSON).

Writes proof/wave19_breadth2_*.png (12 + contact)
and proof/wave19_breadth2_isolated.json.
Run: python proof_wave19_breadth2_isolated.py
"""
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import (  # noqa: E402
    Clip, Layer, Mixer, Strip, Track, ease, get_easing)
from ashen_easy.physics import Emitter, World  # noqa: E402
from ashen_easy.rigging import Armature, humanoid  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, PINK, GREEN, RED = ((80, 200, 255), (255, 200, 80),
                                 (255, 110, 160), (110, 230, 140),
                                 (255, 90, 90))
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def plot(d, box, series, xr, yr, xlabel="", ylabel=""):
    x0, y0, x1, y1 = box
    d.rectangle(box, outline=(70, 75, 85))
    px = lambda x: x0 + (x - xr[0]) / (xr[1] - xr[0]) * (x1 - x0)  # noqa: E731
    py = lambda y: y1 - (y - yr[0]) / (yr[1] - yr[0]) * (y1 - y0)  # noqa: E731
    for pts, color, _label in series:
        d.line([(px(x), py(y)) for x, y in pts], fill=color, width=3)
    ly = y0 + 6
    for _pts, color, label in series:
        d.line([(x1 - 360, ly + 6), (x1 - 332, ly + 6)], fill=color, width=3)
        d.text((x1 - 326, ly), label, fill=color)
        ly += 18
    d.text((x0, y1 + 6), f"{xlabel}  x:{xr[0]}..{xr[1]}  y:{yr[0]}..{yr[1]} {ylabel}",
           fill=GREY)
    return px, py


def save(img, slug):
    path = PROOF / f"wave19_breadth2_{slug}.png"
    img.save(path)
    return path.name


def bars(d, rows, x=70, y0=120, dy=78, scale=6.0):
    for i, (label, val, col) in enumerate(rows):
        y = y0 + i * dy
        d.text((x, y - 24), label, fill=col)
        d.rectangle([x, y, x + max(2, val * scale), y + 34], fill=col)


# ---------------------------------------------------------------- animation
def a1_easing_aliases_clamp(m):
    assert get_easing("ease-in-out") is get_easing("ease_in_out") or \
        get_easing("ease-in-out") == get_easing("ease_in_out")
    assert get_easing("smooth") == get_easing("smoothstep")
    assert ease(lambda t: t * t, 0.5) == 0.25
    assert ease(None, 0.4) == 0.4
    assert ease("linear", 5) == 1.0 and ease("linear", -5) == 0.0
    ts = [i / 20 - 0.5 for i in range(41)]  # -0.5 .. 1.5, past both ends
    img, d = canvas("A1 EASING: aliases, callable, t clamp",
                    "same t sweep -0.5..1.5; alias names and out-of-range t")
    px, py = plot(d, (60, 70, 920, 480),
                  [([(t, ease("ease-in-out", t)) for t in ts], CYAN,
                    "ease-in-out == ease_in_out"),
                   ([(t, ease("smooth", t)) for t in ts], GREEN,
                    "smooth == smoothstep"),
                   ([(t, ease(lambda u: u * u, t)) for t in ts], AMBER,
                    "callable t*t: 0.25 @0.5"),
                   ([(t, ease(None, t)) for t in ts], GREY,
                    "None = linear identity")],
                  (-0.5, 1.5), (-0.05, 1.1), "t (clamped to 0..1)", "value")
    for x in (0, 1):
        d.line([(px(x), py(-0.05)), (px(x), py(1.1))], fill=(90, 60, 60))
    d.text((px(-0.48), py(0.12)), "flat 0", fill=RED)
    d.text((px(1.28), py(0.9)), "flat 1", fill=RED)
    m["metrics"] = {"alias_ease_in_out": True, "alias_smooth": True,
                    "callable_at_0p5": ease(lambda t: t * t, 0.5),
                    "none_at_0p4": ease(None, 0.4),
                    "clamp_high": ease("linear", 5),
                    "clamp_low": ease("linear", -5)}
    return save(img, "a1_easing_aliases_clamp")


def a2_rekey_replaces_sort(m):
    tr = Track("x").add(2, 10).add(0, 0).add(2, 20)
    assert len(tr) == 2 and tr.sample(2) == 20.0
    assert (tr.start, tr.end, tr.duration) == (0.0, 2.0, 2.0)
    assert tr.sample(1) == 10.0  # halfway to replaced 20, not old 10
    ts = [i * 0.02 for i in range(101)]
    img, d = canvas("A2 KEYFRAME TRACKS: rekey replaces, keys sort",
                    "add(2,10) then add(0,0) then add(2,20): one key at t=2")
    px, py = plot(d, (60, 70, 920, 480),
                  [([(t, tr.sample(t)) for t in ts], CYAN,
                    "track after rekey: 0 -> 20"),
                   ([(0, 0), (2, 10)], PINK, "old key (2,10) replaced")],
                  (0, 2), (0, 22), "t seconds", "x")
    for t, v, col in ((0, 0, CYAN), (2, 20, CYAN), (2, 10, PINK)):
        x, y = px(t), py(v)
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=col, width=3)
    d.text((px(1) - 60, py(13)), "sample(1)=10", fill=WHITE)
    m["metrics"] = {"key_count": len(tr), "sample_2": tr.sample(2),
                    "sample_1": tr.sample(1), "start_end_duration":
                    [tr.start, tr.end, tr.duration]}
    return save(img, "a2_rekey_replaces_sort")


def a3_crossfade(m):
    a = Clip("a", {"x": [(0, 0), (4, 0)]})
    b = Clip("b", {"x": [(0, 100), (2, 100)]})
    mixer = Mixer.crossfade(a, b, at=1, duration=2)
    vals = {t: mixer.sample(t)["x"] for t in (0.5, 1, 1.5, 2, 2.5, 3)}
    assert vals[0.5] == 0.0 and abs(vals[2] - 50.0) < 1e-9
    assert abs(vals[3] - 100.0) < 1e-9
    try:
        Mixer.crossfade(a, b, at=0, duration=0)
        raise AssertionError("duration=0 accepted")
    except ValueError:
        pass
    ts = [i * 0.03 for i in range(101)]  # proven range 0..3 only
    img, d = canvas("A3 NLA: crossfade a(0) -> b(100) at t=1 over 2s",
                    "same constant clips; only the crossfade window moves x")
    plot(d, (60, 70, 920, 480),
         [([(t, mixer.sample(t)["x"]) for t in ts], CYAN,
           "x: 0 @0.5, 50 @2, 100 @3")],
         (0, 3), (-5, 110), "t seconds (proven 0..3)", "x")
    m["metrics"] = {"samples": {str(k): round(v, 4) for k, v in vals.items()},
                    "zero_duration_raises": True}
    return save(img, "a3_crossfade")


def a4_vector_channels_mix(m):
    a = Clip("a", {"pos": [(0, (0, 0, 0)), (1, (0, 0, 0))]})
    b = Clip("b", {"pos": [(0, (2, 4, 6)), (1, (2, 4, 6))]})
    mixer = Mixer([Layer("l", [Strip(a), Strip(b, mode="add")])])
    got = mixer.sample(0)["pos"]
    assert got == (2.0, 4.0, 6.0), got
    bad = Mixer([Layer("l", [Strip(a),
                              Strip(Clip("s", {"pos": [(0, 1), (1, 1)]}))])])
    try:
        bad.sample(0)
        raise AssertionError("scalar/vector mix accepted")
    except ValueError:
        pass
    img, d = canvas("A4 NLA: vector channels mix component-wise",
                    "pos (0,0,0) + add (2,4,6); scalar into pos raises")
    bars(d, [("pos.x = 0 + 2 = 2", got[0], CYAN),
             ("pos.y = 0 + 4 = 4", got[1], GREEN),
             ("pos.z = 0 + 6 = 6", got[2], AMBER)], scale=90)
    d.text((70, 420), "each component mixed separately; shape mismatch = ValueError",
           fill=WHITE)
    m["metrics"] = {"pos": list(got), "scalar_mix_raises": True}
    return save(img, "a4_vector_channels_mix")


# ------------------------------------------------------------------ rigging
def _arm():
    arm = Armature()
    arm.add_chain(["upper", "fore", "hand"],
                  [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    return arm


def _draw_arm(d, tails, ox, oy, scale, col, label):
    pts = [(ox, oy)] + [(ox + t[0] * scale, oy - (t[2] - 1.4) * scale)
                        for t in tails]
    d.line(pts, fill=col, width=7)
    for p in pts:
        d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], fill=col)
    d.text((ox, oy - 120), label, fill=col)
    return pts


def r1_bone_lengths_preserved(m):
    arm = humanoid()
    rest = {n: arm[n].length for n in arm.names}
    arm.rotate("chest", (1, 0, 0), 20)
    arm.rotate("upper_arm.L", (0, 1, 0), -35)
    arm.rotate("thigh.R", (1, 0, 0), 50)
    worst = 0.0
    for name, pose in arm.evaluate().items():
        worst = max(worst, abs(math.dist(pose.head, pose.tail) - rest[name]))
    assert worst < 1e-9, worst
    img, d = canvas("R1 FK POSING: bone lengths preserved (humanoid)",
                    "chest 20, upper_arm.L -35, thigh.R 50 deg; lengths exact")
    names = list(arm.names)
    for i, n in enumerate(names):
        x = 70 + (i % 6) * 145
        y = 120 + (i // 6) * 110
        d.rectangle([x, y, x + rest[n] * 120, y + 26], fill=CYAN)
        d.text((x, y - 22), f"{n} {rest[n]:.2f}", fill=WHITE)
    d.text((70, 470), f"{len(names)} bones, worst length error {worst:.1e} m",
           fill=GREEN)
    m["metrics"] = {"bone_count": len(names),
                    "worst_length_error": worst,
                    "lengths": {n: round(rest[n], 4) for n in names}}
    return save(img, "r1_bone_lengths_preserved")


def r2_local_twist_keeps_tail(m):
    rest, world, local = _arm(), _arm(), _arm()
    world.rotate("upper", axis=(0, 1, 0), degrees=90)  # swing
    local.rotate("upper", axis=(0, 1, 0), degrees=90, space="local")  # twist
    for got, want in zip(local.tail("fore"), (0.55, 0, 1.4)):
        assert abs(got - want) < 1e-9
    assert abs(world.tail("fore")[2] - 1.4) > 0.1  # world swing really moves it
    img, d = canvas("R2 FK POSING: local twist keeps tail, world swings",
                    "same arm, upper 90deg about Y; only space=local vs world")
    _draw_arm(d, [rest.tail(n) for n in ("upper", "fore", "hand")],
              110, 210, 420, GREY, "rest")
    _draw_arm(d, [world.tail(n) for n in ("upper", "fore", "hand")],
              110, 360, 420, PINK, "world 90: arm swings down")
    _draw_arm(d, [local.tail(n) for n in ("upper", "fore", "hand")],
              560, 360, 420, GREEN, "local 90: tail fixed (0.55,0,1.4)")
    m["metrics"] = {"local_fore_tail": [round(v, 6) for v in local.tail("fore")],
                    "world_fore_tail": [round(v, 6) for v in world.tail("fore")]}
    return save(img, "r2_local_twist_keeps_tail")


def r3_move_root_translates(m):
    arm = _arm()
    arm.move("upper", (1, 2, 0.5))
    head, tail = arm.head("upper"), arm.tail("hand")
    for got, want in zip(head, (1, 2, 1.9)):
        assert abs(got - want) < 1e-9
    for got, want in zip(tail, (1.7, 2, 1.9)):
        assert abs(got - want) < 1e-9
    arm.reset_pose()
    for got, want in zip(arm.tail("hand"), (0.7, 0, 1.4)):
        assert abs(got - want) < 1e-9
    img, d = canvas("R3 FK POSING: move root translates whole subtree",
                    "move upper by (1,2,0.5); shape unchanged, reset restores")
    _draw_arm(d, [(0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)],
              110, 430, 420, GREY, "rest hand tail (0.7,0,1.4)")
    pts = [(110 + 1 * 180, 430 - 0.5 * 180)]
    tails = [(1.3, 2, 1.9), (1.55, 2, 1.9), (1.7, 2, 1.9)]
    pts += [(110 + t[0] * 180, 430 - (t[2] - 1.4) * 180) for t in tails]
    d.line(pts, fill=CYAN, width=7)
    for p in pts:
        d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], fill=CYAN)
    d.text((pts[0][0], pts[0][1] - 40),
           "moved: head (1,2,1.9) hand tail (1.7,2,1.9)", fill=CYAN)
    m["metrics"] = {"moved_head": [round(v, 6) for v in head],
                    "moved_hand_tail": [round(v, 6) for v in tail],
                    "reset_hand_tail": [round(v, 6) for v in arm.tail("hand")]}
    return save(img, "r3_move_root_translates")


# ------------------------------------------------------------------ physics
def p1_gravity_accelerates(m):
    w = World(ground_z=None)
    b = w.ball((0, 0, 10))
    traj = [(0.0, 10.0, 0.0)]
    for i in range(10):
        w.step(0.1)
        traj.append(((i + 1) / 10, b.position[2], b.velocity[2]))
    assert abs(b.velocity[2] + 9.81) < 1e-6, b.velocity
    assert b.position[2] < 10
    img, d = canvas("P1 RIGID BODY: gravity accelerates down (Z up)",
                    "ball dropped z=10, no ground; v = -9.81 after 1.0s")
    plot(d, (60, 70, 920, 480),
         [([(t, z) for t, z, _v in traj], CYAN, "z position (m)"),
          ([(t, 10 + v) for t, _z, v in traj], PINK, "10 + vz (vz -> -9.81)")],
         (0, 1), (0, 11), "t seconds", "z / 10+vz")
    m["metrics"] = {"vz_after_1s": round(b.velocity[2], 6),
                    "z_after_1s": round(b.position[2], 4)}
    return save(img, "p1_gravity_accelerates")


def p2_friction_slows_sliding(m):
    def slide(friction):
        w = World()
        b = w.ball((0, 0, 0.5), radius=0.5, velocity=(4, 0, 0),
                   bounciness=0, friction=friction)
        xs = [b.position[0]]
        for _ in range(24):
            w.step(1 / 24, substeps=2)
            xs.append(b.position[0])
        return xs
    slick, rough = slide(0.0), slide(0.9)
    assert rough[-1] < slick[-1], (rough[-1], slick[-1])
    ts = [i / 24 for i in range(25)]
    img, d = canvas("P2 RIGID BODY: friction slows sliding",
                    "same ball v=4 on ground 1s; only friction 0 vs 0.9")
    plot(d, (60, 70, 920, 480),
         [(list(zip(ts, slick)), CYAN, f"friction 0: x={slick[-1]:.2f}"),
          (list(zip(ts, rough)), PINK, f"friction 0.9: x={rough[-1]:.2f}")],
         (0, 1), (0, max(slick) * 1.1), "t seconds", "x position")
    m["metrics"] = {"x_friction_0": round(slick[-1], 4),
                    "x_friction_0p9": round(rough[-1], 4)}
    return save(img, "p2_friction_slows_sliding")


def p3_emitter_deterministic_seed(m):
    def run(seed):
        e = Emitter.sparks(rate=120, seed=seed)
        for _ in range(30):
            e.step(1 / 30)
        return e.positions()
    a, a2, b = run(7), run(7), run(8)
    assert a == a2 and a != b and len(a) > 0
    img, d = canvas("P3 PARTICLES: emitter deterministic by seed",
                    "sparks rate=120, 1s; seed 7 twice identical, seed 8 differs")
    for pts, ox, col, lab in ((a, 90, CYAN, f"seed 7 ({len(a)} pts)"),
                              (a2, 390, GREEN, "seed 7 again: identical"),
                              (b, 690, PINK, f"seed 8 ({len(b)} pts)")):
        d.rectangle([ox - 20, 90, ox + 220, 440], outline=(70, 75, 85))
        for p in pts:
            x = ox + 100 + p[0] * 45
            y = 430 - max(p[2], 0) * 90
            if ox - 18 < x < ox + 218 and 92 < y < 438:
                d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col)
        d.text((ox - 10, 455), lab, fill=col)
    m["metrics"] = {"seed7_count": len(a), "seed7_repeat_identical": True,
                    "seed8_count": len(b), "seed8_differs": True,
                    "seed7_first": [round(v, 4) for v in a[0]]}
    return save(img, "p3_emitter_deterministic_seed")


# ------------------------------------------------------------------- output
def o1_frame_math(m):
    s = out.get_preset("shorts")
    assert s.frames_for(30) == 1800 and s.duration_for(1800) == 30.0
    try:
        s.frames_for(0)
        raise AssertionError("frames_for(0) accepted")
    except ValueError:
        pass
    secs = [5, 10, 15, 30, 60]
    frames = [s.frames_for(v) for v in secs]
    assert frames == [v * 60 for v in secs]
    img, d = canvas("O1 OUTPUT: frame math (shorts 60fps)",
                    "frames_for(seconds) and duration_for(frames) invert exactly")
    bars(d, [(f"{v}s -> {f} frames", f, CYAN)
             for v, f in zip(secs, frames)], dy=62, scale=0.19)
    d.text((70, 470), "duration_for(1800)=30.0s; frames_for(0) raises ValueError",
           fill=WHITE)
    m["metrics"] = {"fps": s.fps, "frames_for_30s": s.frames_for(30),
                    "duration_for_1800": s.duration_for(1800),
                    "table": dict(zip(map(str, secs), frames))}
    return save(img, "o1_frame_math")


def o2_safe_contains_clamp(m):
    area = out.safe_area("shorts")
    assert area.contains_point(*area.rect.center)
    assert not area.contains_point(1079, 1919)
    clamped = out.clamp_rect_to_safe((900, 1800, 400, 200), area)
    assert area.contains_rect(clamped)
    huge = out.clamp_rect_to_safe((0, 0, 5000, 5000), area)
    assert (huge.width, huge.height) == (area.rect.width, area.rect.height)
    img, d = canvas("O2 SAFE AREAS: contains point/rect + clamp into safe",
                    "shorts frame; rect at (900,1800) 400x200 clamped inside")
    preset = out.get_preset("shorts")
    scale = 400 / preset.height
    x0 = 260
    d.rectangle([x0, 80, x0 + preset.width * scale, 480], outline=WHITE, width=2)
    r = area.rect
    d.rectangle([x0 + r.x * scale, 80 + r.y * scale,
                 x0 + r.right * scale, 80 + r.bottom * scale],
                fill=(25, 60, 45), outline=GREEN, width=3)
    d.rectangle([x0 + 900 * scale, 80 + 1800 * scale,
                 x0 + 1300 * scale, 80 + 2000 * scale], outline=RED, width=3)
    d.rectangle([x0 + clamped.x * scale, 80 + clamped.y * scale,
                 x0 + clamped.right * scale, 80 + clamped.bottom * scale],
                outline=AMBER, width=3)
    for i, line in enumerate([
            "green = safe rect (centre inside)",
            "corner (1079,1919) outside",
            "red = asked rect, spills out",
            f"amber = clamped ({clamped.x},{clamped.y}) "
            f"{clamped.width}x{clamped.height}, fully inside",
            f"huge 5000x5000 -> shrunk to {huge.width}x{huge.height}"]):
        d.text((540, 130 + i * 44), line, fill=WHITE if i < 2 else GREY)
    m["metrics"] = {"safe_rect": r.to_dict(), "centre_inside": True,
                    "corner_inside": False, "clamped": clamped.to_dict(),
                    "huge_clamped_size": [huge.width, huge.height]}
    return save(img, "o2_safe_contains_clamp")


ROWS = [
    ("8 Animation", "Easing library", "easing aliases clamp",
     "test_aliases_and_callable_and_clamp", a1_easing_aliases_clamp),
    ("8 Animation", "Keyframe tracks", "rekey replaces sort",
     "test_rekey_replaces_and_keys_sort", a2_rekey_replaces_sort),
    ("9 NLA, Constraints, Drivers", "NLA strips", "crossfade",
     "test_crossfade", a3_crossfade),
    ("9 NLA, Constraints, Drivers", "NLA strips", "vector channels mix",
     "test_vector_channels_mix", a4_vector_channels_mix),
    ("10 Rigging, Skinning, Shape Keys", "FK posing",
     "bone lengths preserved", "test_bone_lengths_preserved_under_fk",
     r1_bone_lengths_preserved),
    ("10 Rigging, Skinning, Shape Keys", "FK posing",
     "local twist keeps tail", "test_local_twist_keeps_tail",
     r2_local_twist_keeps_tail),
    ("10 Rigging, Skinning, Shape Keys", "FK posing",
     "move root translates subtree", "test_move_root_translates_subtree",
     r3_move_root_translates),
    ("11 Rigid Body & Particles", "Rigid body core", "gravity accelerates",
     "test_gravity_accelerates_down_z_up", p1_gravity_accelerates),
    ("11 Rigid Body & Particles", "Rigid body core",
     "friction slows sliding", "test_friction_slows_sliding",
     p2_friction_slows_sliding),
    ("11 Rigid Body & Particles", "Particle emitter core",
     "emitter deterministic seed", "test_emitter_deterministic_by_seed",
     p3_emitter_deterministic_seed),
    ("18 Output, Video, Timeline (VSE)", "Output presets", "frame math",
     "test_frame_math", o1_frame_math),
    ("18 Output, Video, Timeline (VSE)", "Safe areas / captions",
     "safe contains clamp", "test_contains_and_clamp", o2_safe_contains_clamp),
]


def main():
    PROOF.mkdir(exist_ok=True)
    started = datetime.now(IST)
    t0 = time.perf_counter()
    rows, thumbs = [], []
    for area, parent, sub, test, fn in ROWS:
        entry = {"area": area, "parent": parent, "sub_feature": sub,
                 "named_test": test,
                 "checklist_status_before": "API+TEST, NO INSPECTED PROOF"}
        entry["proof_png"] = fn(entry)
        rows.append(entry)
        thumbs.append(Image.open(PROOF / entry["proof_png"]).resize((480, 270)))
        print(sub, "ok", entry["proof_png"], entry["metrics"])
    contact = Image.new("RGB", (480 * 3 + 32, 270 * 4 + 40), BG)
    for i, th in enumerate(thumbs):
        contact.paste(th, (8 + (i % 3) * 488, 8 + (i // 3) * 278))
    contact.save(PROOF / "wave19_breadth2_contact.png")
    finished = datetime.now(IST)
    doc = {"wave": "wave19_breadth2", "rows": rows, "row_count": len(rows),
           "contact_sheet": "wave19_breadth2_contact.png",
           "checklist_final_edited": False,
           "seconds": round(time.perf_counter() - t0, 2),
           "started_ist": started.isoformat(),
           "finished_ist": finished.isoformat(),
           "freeze_heavy_before_0800_ist": finished.hour < 8,
           "checks_all_true": True}
    (PROOF / "wave19_breadth2_isolated.json").write_text(json.dumps(doc, indent=2))
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
