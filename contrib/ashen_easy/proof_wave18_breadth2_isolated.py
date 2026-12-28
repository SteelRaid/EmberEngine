"""Wave18 breadth2 isolated proofs: animation/rig/physics/output.

12 rows CHECKLIST-FINAL lists as API+TEST, NO INSPECTED PROOF, all
different from wave14/16/17 breadth rows (steps/hold/angle/add-multiply/
IK-clamp/shape-blend/sphere/rain/alpha/film/broadcast/fit, overshoot/
extrapolation/NLA-strip-speed/IK-pole/wall/heavy/wind/snow/shorts/
caption/glow/mux, kelvin/noise/bezier, color/uv/routes). Each proof
isolates one row (same setup, only that switch/mode/value changes),
asserts numerically before writing, and writes one labelled PNG.
CHECKLIST-FINAL is NOT edited here; recount decides PASS.

Writes proof/wave18_breadth2_*.png (12 + contact + exact 720x1280)
and proof/wave18_breadth2_isolated.json.
Run: python proof_wave18_breadth2_isolated.py
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import Clip, Layer, Mixer, Strip, Track, ease  # noqa: E402
from ashen_easy.physics import Emitter, World  # noqa: E402
from ashen_easy.rigging import Armature, auto_weights, skin  # noqa: E402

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


def plot(d, box, series, xr, yr, xlabel="", ylabel=""):
    x0, y0, x1, y1 = box
    d.rectangle(box, outline=(70, 75, 85))
    px = lambda x: x0 + (x - xr[0]) / (xr[1] - xr[0]) * (x1 - x0)  # noqa: E731
    py = lambda y: y1 - (y - yr[0]) / (yr[1] - yr[0]) * (y1 - y0)  # noqa: E731
    for pts, color, _label in series:
        d.line([(px(x), py(y)) for x, y in pts], fill=color, width=3)
    ly = y0 + 6
    for _pts, color, label in series:
        d.line([(x1 - 330, ly + 6), (x1 - 302, ly + 6)], fill=color, width=3)
        d.text((x1 - 296, ly), label, fill=color)
        ly += 18
    d.text((x0, y1 + 6), f"{xlabel}  x:{xr[0]}..{xr[1]}  y:{yr[0]}..{yr[1]} {ylabel}",
           fill=GREY)
    return px, py


def save(img, slug):
    path = PROOF / f"wave18_breadth2_{slug}.png"
    img.save(path)
    return path.name


def bars(d, rows, x=70, y0=120, dy=78, scale=6.0):
    for i, (label, val, col) in enumerate(rows):
        y = y0 + i * dy
        d.text((x, y - 24), label, fill=col)
        d.rectangle([x, y, x + max(2, val * scale), y + 34], fill=col)


# ---------------------------------------------------------------- animation
def a1_easing_known(m):
    names = ["linear", "ease_in", "ease_out", "smoothstep", "ease_in_out_cubic"]
    at_half = {n: ease(n, 0.5) for n in names}
    assert at_half == {"linear": 0.5, "ease_in": 0.25, "ease_out": 0.75,
                       "smoothstep": 0.5, "ease_in_out_cubic": 0.5}, at_half
    assert ease("linear", 0.3) == 0.3
    for n in names:  # all pin endpoints, differ only in between
        assert ease(n, 0) == 0.0 and ease(n, 1) == 1.0, n
    ts = [i / 200 for i in range(201)]
    cols = [GREY, PINK, CYAN, GREEN, AMBER]
    img, d = canvas("A1 EASING LIBRARY: known values at t=0.5",
                    "same t sweep 0..1, same endpoints 0/1; only easing name changes")
    px, py = plot(d, (60, 70, 920, 480),
                  [([(t, ease(n, t)) for t in ts], c,
                    f"{n}: {at_half[n]:.2f} @0.5")
                   for n, c in zip(names, cols)],
                  (0, 1), (-0.05, 1.1), "t", "value")
    d.line([(px(0.5), py(-0.05)), (px(0.5), py(1.1))], fill=(90, 60, 60))
    for n, c in zip(names, cols):
        x, y = px(0.5), py(at_half[n])
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=c)
    m["metrics"] = {"at_t_0.5": at_half, "linear_at_0.3": ease("linear", 0.3),
                    "endpoints_all_0_1": True}
    return save(img, "a1_easing_known_values")


def a2_linear_scalar_vector(m):
    scalar = Track("x", [(0, 0), (2, 10)])
    vec = Track("pos", [(0, (0, 0, 0)), (2, (2, 4, 6))])
    assert scalar.sample(1) == 5.0
    assert vec.sample(1) == (1.0, 2.0, 3.0)
    assert vec.sample(0.5) == (0.5, 1.0, 1.5)
    ts = [i * 0.02 for i in range(101)]
    img, d = canvas("A2 KEYFRAME TRACKS: linear scalar + vector keys",
                    "same keys t=0..2; scalar 0->10 and vector (0,0,0)->(2,4,6)")
    px, py = plot(d, (60, 70, 920, 480),
                  [([(t, scalar.sample(t)) for t in ts], GREY,
                    "scalar x: 5.0 @t=1"),
                   ([(t, vec.sample(t)[0]) for t in ts], CYAN, "vec x: 1.0 @t=1"),
                   ([(t, vec.sample(t)[1]) for t in ts], GREEN, "vec y: 2.0 @t=1"),
                   ([(t, vec.sample(t)[2]) for t in ts], AMBER, "vec z: 3.0 @t=1")],
                  (0, 2), (0, 10.5), "t seconds", "value")
    for val, col in ((5, GREY), (1, CYAN), (2, GREEN), (3, AMBER)):
        x, y = px(1), py(val)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col)
    m["metrics"] = {"scalar_at_1": scalar.sample(1),
                    "vector_at_1": list(vec.sample(1)),
                    "vector_at_0.5": list(vec.sample(0.5))}
    return save(img, "a2_linear_scalar_vector_keys")


def _const_clip(name="c", chan="x", val=100):
    return Clip(name, {chan: [(0, val), (2, val)]})


def a3_strip_blend_in_out(m):
    clip = _const_clip()
    variants = {"no blend": {}, "blend_in=2": {"blend_in": 2},
                "blend_out=2": {"blend_out": 2}}
    series = {}
    for label, kw in variants.items():
        mx = Mixer([Layer("l", [Strip(clip, **kw)])], base={"x": 0})
        series[label] = [mx.sample(t)["x"] for t in (0, 0.5, 1, 1.5, 2)]
    assert series["no blend"] == [100.0] * 5
    assert series["blend_in=2"] == [0.0, 15.625, 50.0, 84.375, 100.0]
    assert series["blend_out=2"] == [100.0, 84.375, 50.0, 15.625, 0.0]
    ts = [i * 0.02 for i in range(101)]
    img, d = canvas("A3 NLA STRIPS: blend in / blend out envelope",
                    "same constant clip x=100 over base 0; only blend_in/out changes")
    plot(d, (60, 70, 920, 480),
         [([(t, Mixer([Layer("l", [Strip(clip, **kw)])],
                       base={"x": 0}).sample(t)["x"]) for t in ts], c,
           f"{label}: {series[label][0]:.0f}->{series[label][-1]:.0f}")
          for (label, kw), c in zip(variants.items(), (GREY, CYAN, PINK))],
         (0, 2), (-5, 110), "t seconds", "x")
    m["metrics"] = series
    return save(img, "a3_strip_blend_in_out")


def a4_strip_weight_mute_solo(m):
    clip, wave = _const_clip(), _const_clip("w", "arm", 7)
    full = Mixer([Layer("l", [Strip(clip)])], base={"x": 0}).sample(1)["x"]
    half = Mixer([Layer("l", [Strip(clip, weight=0.5)])],
                 base={"x": 0}).sample(1)["x"]
    muted = Mixer([Layer("a", [Strip(clip)], mute=True),
                   Layer("b", [Strip(wave)])]).sample(0)
    solo = Mixer([Layer("a", [Strip(clip)]),
                  Layer("b", [Strip(wave)], solo=True)]).sample(0.5)
    assert (full, half) == (100.0, 50.0)
    assert "x" not in muted and muted["arm"] == 7.0
    assert set(solo) == {"arm"} and solo["arm"] == 7.0
    img, d = canvas("A4 NLA STRIPS: weight / mute / solo",
                    "same clips x=100, arm=7; only weight, Layer mute, Layer solo change")
    bars(d, [("weight 1.0: x = 100", full, CYAN),
             ("weight 0.5: x = 50 (half toward base 0)", half, AMBER),
             ("mute layer a: x absent, arm = 7 only", muted["arm"], PINK),
             ("solo layer b: channels = {arm} only, arm = 7", solo["arm"], GREEN)],
         scale=6.5)
    d.text((70, 470), "mute/solo remove the x channel entirely, not just scale it",
           fill=WHITE)
    m["metrics"] = {"weight1_x": full, "weight05_x": half,
                    "muted_channels": sorted(muted),
                    "solo_channels": sorted(solo)}
    return save(img, "a4_strip_weight_mute_solo")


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


def r1_child_no_move_parent(m):
    rest = _arm()
    posed = _arm()
    posed.rotate("fore", (0, 1, 0), 90)  # forearm points down
    for got, want in zip(posed.tail("upper"), (0.3, 0, 1.4)):
        assert abs(got - want) < 1e-9
    for got, want in zip(posed.tail("fore"), (0.3, 0, 1.15)):
        assert abs(got - want) < 1e-9
    for got, want in zip(posed.tail("hand"), (0.3, 0, 1.0)):
        assert abs(got - want) < 1e-9
    img, d = canvas("R1 FK POSING: child rotation does not move parent",
                    "same arm; only fore rotates 90deg about Y; upper tail fixed")
    _draw_arm(d, [rest.tail(n) for n in ("upper", "fore", "hand")],
              110, 230, 420, GREY, "rest: straight along +X")
    pts = _draw_arm(d, [posed.tail(n) for n in ("upper", "fore", "hand")],
                    110, 430, 420, CYAN, "fore +90deg: fore/hand swing down")
    d.ellipse([pts[1][0] - 16, pts[1][1] - 16, pts[1][0] + 16, pts[1][1] + 16],
              outline=GREEN, width=3)
    d.text((pts[1][0] + 24, pts[1][1] - 8),
           "upper tail still (0.3, 0, 1.4) exactly", fill=GREEN)
    m["metrics"] = {"upper_tail": [round(v, 6) for v in posed.tail("upper")],
                    "fore_tail": [round(v, 6) for v in posed.tail("fore")],
                    "hand_tail": [round(v, 6) for v in posed.tail("hand")]}
    return save(img, "r1_child_does_not_move_parent")


def r2_full_weight_follows(m):
    arm = _arm()
    arm.rotate("upper", (0, 1, 0), -90)
    elbow = skin([(0.3, 0, 1.4)], ["upper"], arm)[0]
    offset = skin([(0.3, 0.1, 1.4)], [{"upper": 1}], arm)[0]
    for got, want in zip(elbow, (0, 0, 1.7)):
        assert abs(got - want) < 1e-9
    for got, want in zip(offset, (0, 0.1, 1.7)):
        assert abs(got - want) < 1e-9
    img, d = canvas("R2 SKINNING: full weight follows bone exactly",
                    "upper rotates -90deg; verts weight upper=1.0 ride it, no lag/blend")
    # side view x/z: rest arm grey, posed arm cyan (points up)
    _draw_arm(d, [(0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)],
              300, 430, 420, GREY, "")
    d.text((430, 438), "rest upper along +X, elbow vert (0.3,0,1.4)", fill=GREY)
    _draw_arm(d, [arm.tail(n) for n in ("upper", "fore", "hand")],
              300, 430, 420, CYAN, "")
    d.text((330, 120), "posed: upper up", fill=CYAN)
    ex, ey = 300 + elbow[0] * 420, 430 - (elbow[2] - 1.4) * 420
    d.ellipse([ex - 13, ey - 13, ex + 13, ey + 13], outline=AMBER, width=4)
    d.text((ex + 22, ey - 8), "skinned elbow vert = posed elbow (0,0,1.7)",
           fill=AMBER)
    d.text((70, 500), "offset vert (0.3,0.1,1.4) -> (0,0.1,1.7): offset rotates too",
           fill=WHITE)
    m["metrics"] = {"elbow_vert": [round(v, 6) for v in elbow],
                    "offset_vert": [round(v, 6) for v in offset]}
    return save(img, "r2_full_weight_follows_bone")


def r3_auto_weights(m):
    verts = [(0.05, 0, 1.4), (0.5, 0, 1.4), (0.3, 0, 1.4)]
    weights = auto_weights(verts, _arm(), max_bones=2)
    for w in weights:
        assert abs(sum(w.values()) - 1.0) < 1e-9 and len(w) <= 2
    assert weights[0]["upper"] > 0.8 and weights[1]["fore"] > 0.8
    assert "upper" in weights[2] and "fore" in weights[2]
    img, d = canvas("R3 SKINNING: auto weights by distance (max 2 bones)",
                    "same arm; only vertex position changes: shoulder / wrist / elbow")
    labels = ["x=0.05 near shoulder", "x=0.50 near wrist", "x=0.30 elbow joint"]
    for i, (lab, w) in enumerate(zip(labels, weights)):
        y = 120 + i * 125
        d.text((70, y - 26), f"{lab}: " +
               ", ".join(f"{k} {v:.3f}" for k, v in sorted(w.items())),
               fill=WHITE)
        x = 70
        for bone, col in (("upper", CYAN), ("fore", AMBER), ("hand", PINK)):
            if bone in w:
                wid = w[bone] * 760
                d.rectangle([x, y, x + wid, y + 40], fill=col)
                d.text((x + 8, y + 12), bone, fill=BG)
                x += wid
    d.text((70, 505), "each row sums to 1.0; elbow vertex is shared upper+fore",
           fill=GREY)
    m["metrics"] = {"weights": [{k: round(v, 4) for k, v in w.items()}
                                for w in weights]}
    return save(img, "r3_auto_weights_distance")


# ------------------------------------------------------------------ physics
def p1_two_balls_momentum(m):
    w = World(ground_z=None, gravity=(0, 0, 0))
    a = w.ball((-2, 0, 0), radius=0.5, velocity=(2, 0, 0),
               bounciness=1, friction=0)
    b = w.ball((2, 0, 0), radius=0.5, velocity=(-2, 0, 0),
               bounciness=1, friction=0)
    traj_a, traj_b = [a.position[0]], [b.position[0]]
    for _ in range(48):
        w.step(1 / 24, substeps=2)
        traj_a.append(a.position[0])
        traj_b.append(b.position[0])
    assert abs(a.velocity[0] + 2) < 1e-5 and abs(b.velocity[0] - 2) < 1e-5
    assert a.position[0] < -1 and b.position[0] > 1  # bounced back apart
    ts = [i / 24 for i in range(49)]
    img, d = canvas("P1 BODY-BODY: equal balls exchange momentum",
                    "head-on v=+2 / -2, elastic, no gravity; velocities swap sign")
    plot(d, (60, 70, 920, 480),
         [(list(zip(ts, traj_a)), CYAN, f"ball A x, final vx={a.velocity[0]:+.2f}"),
          (list(zip(ts, traj_b)), PINK, f"ball B x, final vx={b.velocity[0]:+.2f}")],
         (0, 2), (-2.4, 2.4), "t seconds", "x position")
    m["metrics"] = {"final_vx": [round(a.velocity[0], 6), round(b.velocity[0], 6)],
                    "final_x": [round(a.position[0], 4), round(b.position[0], 4)]}
    return save(img, "p1_two_balls_momentum")


def p2_rate_fractional(m):
    # rate 7/s at dt=0.1 -> 0.7/step: fractional remainder must accumulate
    e = Emitter(rate=7, lifetime=10, ground_z=None, seed=0)
    counts = []
    for _ in range(10):
        e.step(0.1)
        counts.append(len(e))
    assert counts[-1] == 7, counts  # exactly 7 after 1s, none lost to flooring
    assert counts[0] == 0 and counts[1] == 1  # 0.7 then 1.4 accumulated
    e2 = Emitter(rate=10, lifetime=10, ground_z=None, seed=0)
    for _ in range(10):
        e2.step(0.1)
    assert len(e2) == 10
    img, d = canvas("P2 PARTICLES: emitter rate accumulates fractionally",
                    "rate=7/s, dt=0.1 (0.7/step); flooring each step would spawn 0")
    for i, c in enumerate(counts):
        x = 80 + i * 86
        d.rectangle([x, 450 - c * 45, x + 56, 450], fill=CYAN)
        d.text((x + 18, 460), f"{(i + 1) / 10:.1f}s", fill=GREY)
        d.text((x + 22, 450 - c * 45 - 22), str(c), fill=WHITE)
    d.text((80, 100), "live count after each 0.1s step: " +
           " ".join(map(str, counts)) + "  -> 7 at 1.0s exactly", fill=WHITE)
    d.text((80, 130), "control rate=10/s same steps -> 10 at 1.0s", fill=GREY)
    m["metrics"] = {"counts_rate7": counts, "count_rate10_after_1s": len(e2)}
    return save(img, "p2_emitter_rate_fractional")


def p3_max_particles_cap(m):
    capped = Emitter(rate=10000, lifetime=10, max_particles=50, seed=0,
                     ground_z=None)
    capped.step(1.0)
    assert len(capped) == 50
    capped.burst(100)
    assert len(capped) == 50  # burst cannot break the cap either
    free = Emitter(rate=10000, lifetime=10, max_particles=5000, seed=0,
                   ground_z=None)
    free.step(0.1)
    assert len(free) > 500
    img, d = canvas("P3 PARTICLES: max_particles cap holds (rate + burst)",
                    "same rate=10000/s; only max_particles 50 vs 5000 changes")
    bars(d, [(f"max=50, step 1.0s: {50} live (cap)", 50, PINK),
             (f"max=50, then burst(100): {len(capped)} live (still cap)",
              len(capped), AMBER),
             (f"max=5000 control, step 0.1s: {len(free)} live",
              len(free), CYAN)], scale=0.75)
    d.line([(70 + 50 * 0.75, 90), (70 + 50 * 0.75, 380)], fill=RED, width=2)
    d.text((70 + 50 * 0.75 + 8, 60), "cap = 50", fill=RED)
    m["metrics"] = {"capped_after_step": 50, "capped_after_burst100": len(capped),
                    "control_max5000_after_0.1s": len(free)}
    return save(img, "p3_max_particles_cap")


# ------------------------------------------------------------------- output
def o1_custom_preset(m):
    p = out.custom_preset(720, 1280, fps=30)
    assert (p.width, p.height, p.fps) == (720, 1280, 30.0)
    assert abs(p.width / p.height - 9 / 16) < 1e-12
    named = out.get_preset("shorts")
    assert (named.width, named.height) != (p.width, p.height)
    exact = Image.new("RGB", (p.width, p.height), (24, 60, 110))
    ed = ImageDraw.Draw(exact)
    ed.rectangle([0, 0, p.width - 1, p.height - 1], outline=AMBER, width=8)
    ed.ellipse([p.width / 2 - 220, p.height / 2 - 220,
                p.width / 2 + 220, p.height / 2 + 220], outline=WHITE, width=6)
    ed.text((30, 30), "720x1280 @30 custom exact", fill=WHITE)
    exact_path = PROOF / "wave18_breadth2_custom_exact_720x1280.png"
    exact.save(exact_path)
    with Image.open(exact_path) as reopened:
        assert reopened.size == (720, 1280), reopened.size
    img, d = canvas("O1 OUTPUT PRESETS: custom preset 720x1280 @30 exact",
                    "custom_preset(720,1280,fps=30) vs named shorts 1080x1920 @60")
    img.paste(exact.resize((225, 400)), (80, 80))
    d.rectangle([80, 80, 305, 480], outline=AMBER, width=2)
    for i, line in enumerate([
            f"custom: {p.width}x{p.height} @ {p.fps:.0f}fps, name={p.name}",
            f"aspect {p.width}/{p.height} = 9:16 exactly",
            f"named shorts: {named.width}x{named.height} @ {named.fps}fps",
            "reopened exact file size verified (720, 1280)",
            "circle stays circle: no stretch"]):
        d.text((350, 130 + i * 44), line, fill=WHITE if i < 2 else GREY)
    m["metrics"] = {"width": p.width, "height": p.height, "fps": p.fps,
                    "named_shorts": [named.width, named.height, named.fps],
                    "exact_file": exact_path.name}
    return save(img, "o1_custom_preset")


def o2_safe_area_4k(m):
    a, b = out.safe_area("shorts"), out.safe_area("shorts_4k")
    assert b.rect.x == 2 * a.rect.x and b.rect.width == 2 * a.rect.width
    assert abs(b.rect.y - 2 * a.rect.y) <= 1  # rounding, stated not hidden
    assert abs(b.rect.height - 2 * a.rect.height) <= 1
    img, d = canvas("O2 SAFE AREAS: shorts_ui scales to 4K (x2)",
                    "same kind shorts_ui; only preset shorts -> shorts_4k changes")
    for i, (label, preset, s, col) in enumerate((
            ("shorts 1080x1920", out.get_preset("shorts"), a, CYAN),
            ("shorts_4k 2160x3840", out.get_preset("shorts_4k"), b, AMBER))):
        x0, scale = 150 + i * 420, 400 / preset.height
        fw, fh = preset.width * scale, preset.height * scale
        d.rectangle([x0, 80, x0 + fw, 80 + fh], outline=WHITE, width=2)
        r = s.rect
        d.rectangle([x0 + r.x * scale, 80 + r.y * scale,
                     x0 + r.right * scale, 80 + r.bottom * scale],
                    fill=(25, 60, 45), outline=col, width=3)
        d.text((x0 - 30, 492), label, fill=col)
        d.text((x0 - 30, 510), f"rect x={r.x} y={r.y} {r.width}x{r.height}",
               fill=GREY)
    d.text((150, 62), "both frames drawn same height: safe rect fraction identical",
           fill=GREY)
    m["metrics"] = {"shorts_rect": a.rect.to_dict(),
                    "shorts_4k_rect": b.rect.to_dict(),
                    "x_width_exact_double": True,
                    "y_height_double_within_1px_rounding": True}
    return save(img, "o2_safe_area_4k_scale")


ROWS = [
    ("8 Animation", "Easing library", "easing known values",
     "test_known_values", a1_easing_known),
    ("8 Animation", "Keyframe tracks", "linear scalar vector keys",
     "test_linear_scalar_and_vector", a2_linear_scalar_vector),
    ("9 NLA, Constraints, Drivers", "NLA strips", "strip blend in out",
     "test_replace_blends_against_base_and_lower", a3_strip_blend_in_out),
    ("9 NLA, Constraints, Drivers", "NLA strips", "strip weight mute solo",
     "test_blend_out_and_weight_and_mute_solo", a4_strip_weight_mute_solo),
    ("10 Rigging, Skinning, Shape Keys", "FK posing",
     "child does not move parent",
     "test_child_rotation_does_not_move_parent", r1_child_no_move_parent),
    ("10 Rigging, Skinning, Shape Keys", "Skinning weights",
     "full weight follows bone", "test_full_weight_follows_bone",
     r2_full_weight_follows),
    ("10 Rigging, Skinning, Shape Keys", "Skinning weights",
     "auto weights distance", "test_auto_weights", r3_auto_weights),
    ("11 Rigid Body & Particles", "Body-body collision",
     "two balls momentum",
     "test_two_balls_collide_and_exchange_momentum", p1_two_balls_momentum),
    ("11 Rigid Body & Particles", "Particle emitter core",
     "emitter rate fractional", "test_rate_accumulates_fractionally",
     p2_rate_fractional),
    ("11 Rigid Body & Particles", "Particle emitter core",
     "max particles cap", "test_max_particles_cap", p3_max_particles_cap),
    ("18 Output, Video, Timeline (VSE)", "Output presets", "custom preset",
     "test_custom_preset_job_survives_reload", o1_custom_preset),
    ("18 Output, Video, Timeline (VSE)", "Safe areas / captions",
     "safe area 4k scale", "test_safe_area_scales_to_4k", o2_safe_area_4k),
]


def main():
    PROOF.mkdir(exist_ok=True)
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
    contact.save(PROOF / "wave18_breadth2_contact.png")
    doc = {"wave": "wave18_breadth2", "rows": rows, "row_count": len(rows),
           "contact_sheet": "wave18_breadth2_contact.png",
           "checklist_final_edited": False,
           "seconds": round(time.perf_counter() - t0, 2),
           "checks_all_true": True}
    (PROOF / "wave18_breadth2_isolated.json").write_text(json.dumps(doc, indent=2))
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
