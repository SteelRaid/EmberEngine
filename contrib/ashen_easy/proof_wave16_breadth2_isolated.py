"""Wave16 breadth2 isolated proofs: animation / physics / output.

12 rows that CHECKLIST-FINAL lists as API+TEST, NO INSPECTED PROOF
(4 animation, 4 physics, 4 output). Each proof isolates exactly one
row (same setup, only that switch/mode changes), asserts numerically
before writing, and writes one labelled PNG. Output glow/mux rows run
real ffmpeg through the actual filter_complex / mux_command builders.
CHECKLIST-FINAL is NOT edited here; recount decides PASS.

Writes proof/wave16_breadth2_*.png (12 + contact + exact 1080x1920),
proof/wave16_breadth2_mux.mp4 and proof/wave16_breadth2_isolated.json.
Run: python proof_wave16_breadth2_isolated.py
"""
import json
import math
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import Clip, Layer, Mixer, Strip, Track, ease  # noqa: E402
from ashen_easy.physics import Emitter, World, snow  # noqa: E402
from ashen_easy.rigging import Armature  # noqa: E402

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
    """series: [(points, color, label)]; box=(x0,y0,x1,y1) pixels."""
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
    for pts, color, label in series:
        d.line([(px(x), py(y)) for x, y in pts], fill=color, width=3)
    ly = y0 + 6
    for _pts, color, label in series:
        d.line([(x1 - 250, ly + 6), (x1 - 222, ly + 6)], fill=color, width=3)
        d.text((x1 - 216, ly), label, fill=color)
        ly += 18
    d.text((x0, y1 + 6), f"{xlabel}  x:{xr[0]}..{xr[1]}  y:{yr[0]}..{yr[1]} {ylabel}",
           fill=GREY)
    return px, py


def save(img, slug):
    path = PROOF / f"wave16_breadth2_{slug}.png"
    img.save(path)
    return path.name


# ---------------------------------------------------------------- animation
def a1_easing_overshoot(m):
    ts = [i / 200 for i in range(201)]
    back = [(t, ease("back_out", t)) for t in ts]
    elas = [(t, ease("elastic_out", t)) for t in ts]
    lin = [(t, ease("linear", t)) for t in ts]
    bmax, emax = max(v for _, v in back), max(v for _, v in elas)
    assert 1.09 < bmax < 1.11 and emax > 1.3, (bmax, emax)
    assert max(v for _, v in lin) == 1.0
    assert abs(back[-1][1] - 1) < 1e-9 and abs(elas[-1][1] - 1) < 1e-6
    img, d = canvas("A1 EASING: back/elastic overshoot (vs linear)",
                    "same t 0..1; only easing name changes; red line = target 1.0")
    plot(d, (60, 70, 920, 480), [(lin, GREY, "linear (max 1.000)"),
                                 (back, CYAN, f"back_out (max {bmax:.3f})"),
                                 (elas, PINK, f"elastic_out (max {emax:.3f})")],
         (0, 1), (-0.1, 1.5), "t", "value", hlines=[(1.0, "target 1.0")])
    m["metrics"] = {"back_out_max": round(bmax, 4),
                    "elastic_out_max": round(emax, 4), "linear_max": 1.0}
    return save(img, "a1_easing_overshoot")


def a2_extrapolation(m):
    keys = [(0, 0), (2, 10)]
    modes = {}
    for mode in ("clamp", "loop", "pingpong", "extend"):
        tr = Track("x", keys) if mode == "clamp" else \
            Track("x", keys, extrapolation=mode)
        modes[mode] = tr
    assert (modes["clamp"].sample(-1), modes["clamp"].sample(99)) == (0.0, 10.0)
    assert modes["loop"].sample(3) == 5.0 and modes["loop"].sample(4) == 0.0
    assert modes["pingpong"].sample(6) == 10.0
    assert modes["extend"].sample(4) == 20.0 and modes["extend"].sample(-2) == -10.0
    ts = [-2 + i * 0.04 for i in range(201)]
    colors = {"clamp": GREY, "loop": CYAN, "pingpong": GREEN, "extend": AMBER}
    img, d = canvas("A2 KEYFRAME TRACK: extrapolation modes",
                    "same keys (0,0)->(2,10); only extrapolation= changes; sampled t -2..6")
    plot(d, (60, 70, 920, 480),
         [([(t, modes[k].sample(t)) for t in ts], colors[k], k)
          for k in modes],
         (-2, 6), (-12, 22), "t (keys at 0 and 2)", "value",
         vlines=[(0, "key0"), (2, "key1")])
    m["metrics"] = {k: {"sample_-1": modes[k].sample(-1),
                        "sample_3": modes[k].sample(3),
                        "sample_6": modes[k].sample(6)} for k in modes}
    return save(img, "a2_extrapolation_modes")


def a3_nla_strip(m):
    clip = Clip("c", {"x": [(0, 0), (1, 10)]})
    variants = {
        "speed=2": Mixer([Layer("l", [Strip(clip, speed=2)])]),
        "repeat=2": Mixer([Layer("l", [Strip(clip, repeat=2)])]),
        "reverse": Mixer([Layer("l", [Strip(clip, reverse=True)])]),
    }
    assert variants["speed=2"].sample(0.25)["x"] == 5.0
    assert variants["speed=2"].duration == 0.5
    assert variants["repeat=2"].sample(1.5)["x"] == 5.0
    assert variants["repeat=2"].sample(2.0)["x"] == 10.0
    assert variants["reverse"].sample(0.25)["x"] == 7.5
    colors = {"speed=2": CYAN, "repeat=2": GREEN, "reverse": PINK}
    series = []
    for name, mx in variants.items():
        pts = [(t, mx.sample(t)["x"])
               for t in (i * mx.duration / 100 for i in range(101))]
        series.append((pts, colors[name], f"{name} (dur {mx.duration}s)"))
    img, d = canvas("A3 NLA STRIP: speed / repeat / reverse",
                    "same clip x:0->10 in 1s; only Strip speed/repeat/reverse changes")
    plot(d, (60, 70, 920, 480), series, (0, 2), (0, 11), "t seconds", "x")
    m["metrics"] = {"speed2_at_0.25": 5.0, "speed2_duration": 0.5,
                    "repeat2_at_1.5": 5.0, "repeat2_at_2.0_end": 10.0,
                    "reverse_at_0.25": 7.5}
    return save(img, "a3_nla_strip_speed_repeat_reverse")


def _arm():
    arm = Armature()
    arm.add_chain(["upper", "fore", "hand"],
                  [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    return arm


def a4_ik_pole(m):
    results = {}
    for label, pole in (("pole y=-1", (0.3, -1, 1.4)),
                        ("pole y=+1", (0.3, 1, 1.4))):
        r = _arm().solve_ik("upper", "fore", target=(0.4, 0, 1.4), pole=pole)
        assert r.reached, label
        assert math.copysign(1, r.elbow[1]) == math.copysign(1, pole[1])
        l1 = math.dist((0, 0, 1.4), r.elbow)
        l2 = math.dist(r.elbow, r.end)
        assert abs(l1 - 0.3) < 1e-6 and abs(l2 - 0.25) < 1e-6, (l1, l2)
        results[label] = r
    img, d = canvas("A4 TWO-BONE IK: pole controls elbow side (top view x/y)",
                    "same arm 0.30+0.25, same target (0.4,0); only pole y sign changes")
    px = lambda x: 480 + x * 700   # noqa: E731
    py = lambda y: 300 - y * 700   # noqa: E731
    d.line([(px(-0.1), py(0)), (px(0.6), py(0))], fill=(60, 65, 75))
    for (label, r), color in zip(results.items(), (CYAN, PINK)):
        pts = [(px(0), py(0)), (px(r.elbow[0]), py(r.elbow[1])),
               (px(r.end[0]), py(r.end[1]))]
        d.line(pts, fill=color, width=6)
        for p in pts:
            d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=color)
        d.text((pts[1][0] + 12, pts[1][1] - 8),
               f"{label}: elbow y={r.elbow[1]:+.3f}", fill=color)
    d.ellipse([px(0.4) - 10, py(0) - 10, px(0.4) + 10, py(0) + 10],
              outline=AMBER, width=3)
    d.text((px(0.4) + 14, py(0) + 12), "target (0.4, 0) reached both", fill=AMBER)
    d.text((px(0) - 30, py(0) + 14), "shoulder", fill=GREY)
    m["metrics"] = {k: {"elbow": [round(v, 4) for v in r.elbow],
                        "end": [round(v, 4) for v in r.end],
                        "reached": r.reached} for k, r in results.items()}
    return save(img, "a4_ik_pole_elbow_side")


# ------------------------------------------------------------------ physics
def p1_wall_bounce(m):
    def run(wall):
        w = World(ground_z=None, gravity=(0, 0, 0))
        if wall:
            w.add_plane(normal=(-1, 0, 0), offset=-2, name="wall")
        b = w.ball((0, 0, 0), radius=0.5, velocity=(3, 0, 0),
                   bounciness=1, friction=0)
        traj, events = [(0.0, 0.0)], []
        for i in range(24):
            events += w.step(1 / 24)
            traj.append(((i + 1) / 24, b.position[0]))
        return b, traj, events
    b, traj, events = run(True)
    _b2, traj_free, _e = run(False)
    assert b.velocity[0] < 0 and max(x for _, x in traj) <= 1.5 + 1e-9
    assert any(e.other == "wall" for e in events)
    assert traj_free[-1][1] > 2.9  # control passes through where wall was
    img, d = canvas("P1 COLLIDERS: wall plane bounce (vs no-wall control)",
                    "same ball r=0.5 v=+3; wall plane x=2 (contact x=1.5) on/off")
    px, py = plot(d, (60, 70, 920, 480),
                  [(traj_free, GREY, "no wall: x->3.0"),
                   (traj, CYAN, "wall: bounces back")],
                  (0, 1), (0, 3.4), "t seconds", "ball x",
                  hlines=[(1.5, "contact x=1.5"), (2.0, "wall x=2")])
    m["metrics"] = {"max_x_with_wall": round(max(x for _, x in traj), 4),
                    "final_vx": round(b.velocity[0], 4),
                    "final_x_no_wall": round(traj_free[-1][1], 4),
                    "wall_events": sum(1 for e in events if e.other == "wall")}
    return save(img, "p1_wall_plane_bounce")


def p2_heavy_pushes_light(m):
    w = World(ground_z=None, gravity=(0, 0, 0))
    heavy = w.ball((-2, 0, 0), radius=0.5, velocity=(2, 0, 0), mass=10,
                   bounciness=1, friction=0)
    light = w.ball((0, 0, 0), radius=0.5, mass=1, bounciness=1, friction=0)
    p_before = 10 * 2 + 1 * 0
    ht, lt = [(0, -2)], [(0, 0)]
    for i in range(48):
        w.step(1 / 24, substeps=2)
        ht.append(((i + 1) / 24, heavy.position[0]))
        lt.append(((i + 1) / 24, light.position[0]))
    p_after = 10 * heavy.velocity[0] + light.velocity[0]
    assert light.velocity[0] > heavy.velocity[0] > 0
    assert light.position[0] > 0 and abs(p_after - p_before) < 1e-6
    img, d = canvas("P2 BODY-BODY: heavy (10kg) pushes light (1kg)",
                    "elastic, no gravity/friction; momentum conserved check in JSON")
    plot(d, (60, 70, 920, 480),
         [(ht, AMBER, f"heavy x (v={heavy.velocity[0]:.2f})"),
          (lt, CYAN, f"light x (v={light.velocity[0]:.2f})")],
         (0, 2), (-2.5, 6), "t seconds", "x")
    m["metrics"] = {"heavy_vx": round(heavy.velocity[0], 4),
                    "light_vx": round(light.velocity[0], 4),
                    "momentum_before": p_before,
                    "momentum_after": round(p_after, 6),
                    "light_final_x": round(light.position[0], 3)}
    return save(img, "p2_heavy_pushes_light")


def p3_wind_particles(m):
    def run(wind):
        e = Emitter(rate=0, lifetime=10, gravity=(0, 0, 0), wind=wind,
                    ground_z=None, speed=1.0, seed=3)
        e.burst(40)
        start = e.positions()
        for _ in range(10):
            e.step(0.1)
        return start, e.positions()
    s0, calm = run((0, 0, 0))
    _s1, windy = run((2, 0, 0))
    shifts = [w[0] - c[0] for w, c in zip(windy, calm)]
    assert all(abs(s - 2.0) < 1e-9 for s in shifts), shifts[:3]
    img, d = canvas("P3 PARTICLES: wind pushes (same seed, wind on/off)",
                    "40 particles, 1s, gravity 0; wind=(2,0,0) shifts every x by +2.0")
    px = lambda x: 330 + x * 150   # noqa: E731
    py = lambda z: 240 - z * 150   # noqa: E731
    d.line([(px(0), 80), (px(0), 480)], fill=(60, 65, 75))
    for (sx, _sy, sz), c, wpos in zip(s0, calm, windy):
        d.line([(px(sx), py(sz)), (px(c[0]), py(c[2]))], fill=GREY, width=1)
        d.ellipse([px(c[0]) - 3, py(c[2]) - 3, px(c[0]) + 3, py(c[2]) + 3],
                  fill=GREY)
        d.line([(px(c[0]), py(c[2])), (px(wpos[0]), py(wpos[2]))],
               fill=CYAN, width=1)
        d.ellipse([px(wpos[0]) - 3, py(wpos[2]) - 3,
                   px(wpos[0]) + 3, py(wpos[2]) + 3], fill=CYAN)
    d.text((60, 490), "grey = no wind end   cyan = wind end (+2.0 x, all 40)",
           fill=WHITE)
    m["metrics"] = {"particles": 40, "mean_x_shift": round(
        sum(shifts) / len(shifts), 6), "min_x_shift": round(min(shifts), 6),
        "max_x_shift": round(max(shifts), 6)}
    return save(img, "p3_wind_pushes_particles")


def p4_snow_settles(m):
    e = snow(center=(0, 0, 2), size=(8, 8), rate=60, seed=2)
    e.prewarm(2.0)
    assert len(e) > 20
    airborne = [abs(p.velocity[2]) for p in e.particles if p.position[2] > 0]
    assert airborne and all(s < 3 for s in airborne)
    before = [(p.position[0], p.position[2]) for p in e.particles]
    settled_before = sum(1 for _x, z in before if z == 0.0)
    e.rate = 0  # stop spawning: isolate settling of the same flakes
    for _ in range(60 * 6):
        e.step(1 / 60)
    after = [(p.position[0], p.position[2]) for p in e.particles]
    settled_after = sum(1 for _x, z in after if z == 0.0)
    assert settled_after > settled_before
    img, d = canvas("P4 SNOW PRESET: falls slowly, settles on ground",
                    "prewarm 2s then rate=0 (same flakes); airborne |vz| < 3 m/s")
    for (pts, xoff, label, color) in (
            (before, 40, f"after prewarm: settled {settled_before}/{len(before)}", GREY),
            (after, 500, f"+6s: settled {settled_after}/{len(after)}", CYAN)):
        d.rectangle([xoff, 80, xoff + 420, 460], outline=(70, 75, 85))
        gy = 440
        d.line([(xoff, gy), (xoff + 420, gy)], fill=GREEN, width=3)
        for x, z in pts:
            cx, cy = xoff + 210 + x * 45, gy - z * 110
            d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color)
        d.text((xoff + 8, 88), label, fill=color)
        d.text((xoff + 8, gy + 8), "ground z=0", fill=GREEN)
    m["metrics"] = {"flakes": len(before),
                    "max_airborne_abs_vz": round(max(airborne), 3),
                    "settled_after_prewarm": settled_before,
                    "settled_after_6s_rate0": settled_after,
                    "remaining_after_6s": len(after)}
    return save(img, "p4_snow_settles_slow")


# ------------------------------------------------------------------- output
def o1_shorts_exact(m):
    p = out.get_preset("shorts")
    k = out.get_preset("shorts_4k")
    assert (p.width, p.height, p.fps) == (1080, 1920, 60)
    assert p.aspect_label == "9:16" and p.orientation == "portrait"
    assert (k.width, k.height) == (2160, 3840)
    exact = Image.new("RGB", (p.width, p.height), (24, 60, 110))
    ed = ImageDraw.Draw(exact)
    ed.rectangle([0, 0, p.width - 1, p.height - 1], outline=AMBER, width=8)
    ed.ellipse([p.width / 2 - 300, p.height / 2 - 300,
                p.width / 2 + 300, p.height / 2 + 300], outline=WHITE, width=6)
    ed.text((40, 40), "1080x1920 @60  9:16 exact", fill=WHITE)
    exact_path = PROOF / "wave16_breadth2_shorts_exact_1080x1920.png"
    exact.save(exact_path)
    with Image.open(exact_path) as reopened:
        assert reopened.size == (1080, 1920), reopened.size
    img, d = canvas("O1 OUTPUT PRESET: shorts 9:16 exact",
                    "left: exact artifact scaled to fit (circle stays circle); "
                    "file itself is 1080x1920")
    thumb = exact.resize((216, 384))
    img.paste(thumb, (80, 80))
    d.rectangle([80, 80, 296, 464], outline=AMBER, width=2)
    for i, line in enumerate([
            f"shorts: {p.width}x{p.height} @ {p.fps}fps",
            f"aspect_label={p.aspect_label}  ratio={p.width / p.height:.4f} (=9/16)",
            f"orientation={p.orientation}",
            f"shorts_4k: {k.width}x{k.height} @ {k.fps}fps",
            "exact file: wave16_breadth2_shorts_exact_1080x1920.png",
            "reopened size verified (1080, 1920)"]):
        d.text((340, 110 + i * 34), line, fill=WHITE if i < 2 else GREY)
    m["metrics"] = {"width": p.width, "height": p.height, "fps": p.fps,
                    "aspect_label": p.aspect_label,
                    "shorts_4k": [k.width, k.height],
                    "exact_file": exact_path.name}
    return save(img, "o1_shorts_9x16_exact")


def o2_caption_clear(m):
    cap = out.caption_area("shorts")
    ui = out.safe_area("shorts", "shorts_ui")
    assert cap.rect.bottom <= ui.rect.bottom
    assert cap.rect.right <= ui.rect.right
    assert ui.contains_rect(cap.rect)
    img, d = canvas("O2 SAFE AREAS: caption area clear of Shorts UI",
                    "1080x1920 frame scaled; red = UI zones, green = caption rect")
    sx, sy, scale = 330, 65, 0.235
    R = lambda r: [sx + r.x * scale, sy + r.y * scale,  # noqa: E731
                   sx + r.right * scale, sy + r.bottom * scale]
    d.rectangle([sx, sy, sx + 1080 * scale, sy + 1920 * scale],
                outline=WHITE, width=2)
    # bottom UI block + right action rail (outside caption rect)
    d.rectangle([sx, sy + cap.rect.bottom * scale,
                 sx + 1080 * scale, sy + 1920 * scale], fill=(90, 35, 35))
    d.rectangle([sx + cap.rect.right * scale, sy,
                 sx + 1080 * scale, sy + cap.rect.bottom * scale],
                fill=(90, 35, 35))
    d.rectangle(R(ui.rect), outline=CYAN, width=2)
    d.rectangle(R(cap.rect), fill=(30, 90, 50), outline=GREEN, width=3)
    d.text((sx + cap.rect.x * scale + 6, sy + cap.rect.y * scale + 22),
           "CAPTIONS HERE", fill=WHITE)
    for i, line in enumerate([
            f"caption rect x={cap.rect.x} y={cap.rect.y} "
            f"{cap.rect.width}x{cap.rect.height}",
            f"caption right={cap.rect.right} bottom={cap.rect.bottom}",
            f"shorts_ui rect x={ui.rect.x} y={ui.rect.y} "
            f"{ui.rect.width}x{ui.rect.height}",
            f"ui right={ui.rect.right} bottom={ui.rect.bottom}",
            "caption inside shorts_ui safe rect: True",
            "bottom UI starts below caption bottom 1440",
            "right rail starts at caption right 918"]):
        d.text((40, 110 + i * 30), line, fill=WHITE if i < 4 else GREY)
    d.text((sx + 1080 * scale + 16, sy + 160), "right\naction\nrail", fill=RED)
    d.text((sx + 1080 * scale + 16, sy + 400), "bottom\ntitle/UI\nblock", fill=RED)
    m["metrics"] = {"caption_rect": cap.rect.to_dict(),
                    "shorts_ui_rect": ui.rect.to_dict(),
                    "caption_inside_ui": True}
    return save(img, "o2_caption_clear_ui")


def _ffmpeg_filter(src, graph, dst):
    cmd = ["ffmpeg", "-hide_banner", "-y", "-i", str(src),
           "-filter_complex", graph, "-map", "[vout]",
           "-frames:v", "1", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-1500:]
    return cmd


def o3_glow_graph(m):
    preset = out.custom_preset(270, 480, fps=30)
    src = PROOF / "wave16_breadth2_glow_src.png"
    im = Image.new("RGB", (270, 480), (8, 8, 12))
    dd = ImageDraw.Draw(im)
    dd.ellipse([95, 200, 175, 280], fill=(255, 240, 200))
    dd.rectangle([30, 380, 240, 392], fill=(60, 120, 255))
    im.save(src)
    # glow-only Look (no vignette/eq) so glow is the only variable
    looks = {"clean": out.get_look("clean"),
             "glow": out.Look(name="glow_only", glow_strength=0.55,
                              glow_radius_px=36, glow_threshold=0.30)}
    panels, means = {}, {}
    for look in ("clean", "glow"):
        graph = out.filter_complex(preset, looks[look])
        dst = PROOF / f"wave16_breadth2_glow_{look}.png"
        _ffmpeg_filter(src, graph, dst)
        panels[look] = Image.open(dst).convert("RGB")
        # halo ring: annulus 55..80px from disc centre (135,240), dark in src
        vals = []
        px = panels[look].load()
        for y in range(480):
            for x in range(270):
                if 43 <= math.hypot(x - 135, y - 240) <= 62:
                    vals.append(sum(px[x, y]) / 3)
        means[look] = sum(vals) / len(vals)
    graph = out.filter_complex(preset, looks["glow"])
    for token in ("split=2", "gblur=sigma=9", "blend=all_mode=screen",
                  "all_opacity=0.55", "[vout]"):
        assert token in graph, token
    assert means["glow"] > means["clean"] + 5, means
    img, d = canvas("O3 LOOKS: filter_complex glow graph (real ffmpeg)",
                    "same 270x480 frame; clean vs glow-only Look; halo ring measured")
    img.paste(panels["clean"], (90, 60))
    img.paste(panels["glow"], (430, 60))
    d.text((90, 40 + 480), f"clean halo mean {means['clean']:.1f}", fill=GREY)
    d.text((430, 40 + 480), f"glow halo mean {means['glow']:.1f}", fill=AMBER)
    for i, line in enumerate(["graph tokens:", "split=2", "gblur=sigma=9",
                              "(36 @1080w scaled)", "blend screen 0.55",
                              "curves threshold 0.3"]):
        d.text((740, 90 + i * 28), line, fill=WHITE if i == 0 else GREY)
    m["metrics"] = {"halo_ring_mean_clean": round(means["clean"], 2),
                    "halo_ring_mean_glow": round(means["glow"], 2),
                    "sigma_at_270w": 9}
    return save(img, "o3_filter_complex_glow")


def o4_mux_shorts_audio(m):
    frames_dir = PROOF / "wave16_breadth2_mux_frames"
    frames_dir.mkdir(exist_ok=True)
    n = 18
    for i in range(n):
        fr = Image.new("RGB", (270, 480), (20, 30, 70))
        fd = ImageDraw.Draw(fr)
        cx = 35 + i * 12
        fd.ellipse([cx - 28, 210, cx + 28, 266], fill=AMBER)
        fd.text((16, 16), f"frame {i + 1}/{n}", fill=WHITE)
        fr.save(frames_dir / f"{i + 1:06d}.png")
    wav_path = PROOF / "wave16_breadth2_mux_tone.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1), wf.setsampwidth(2), wf.setframerate(48000)
        wf.writeframes(b"".join(
            struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * t / 48000)))
            for t in range(14400)))  # 0.3 s
    mp4 = PROOF / "wave16_breadth2_mux.mp4"
    result = out.run_mux(frames=str(frames_dir / "%06d.png"),
                         audio=str(wav_path), out=str(mp4),
                         preset="shorts", look="clean", overwrite=True,
                         timeout_s=180)
    assert result["ok"], result.get("error")
    joined = " ".join(result["command"])
    for token in ("-framerate 60", "-map [vout]", "-map 1:a:0",
                  "-c:v libx264", "-c:a aac", "+faststart"):
        assert token in joined, token
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height:format=duration",
         "-of", "json", str(mp4)], capture_output=True, text=True, timeout=60)
    info = json.loads(probe.stdout)
    vids = [s for s in info["streams"] if s["codec_type"] == "video"]
    auds = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert vids and (vids[0]["width"], vids[0]["height"]) == (1080, 1920)
    assert auds and auds[0]["codec_name"] == "aac"
    mid = PROOF / "wave16_breadth2_mux_midframe.png"
    subprocess.run(["ffmpeg", "-hide_banner", "-y", "-ss", "0.15", "-i", str(mp4),
                    "-frames:v", "1", "-vf", "scale=216:384", str(mid)],
                   capture_output=True, timeout=60, check=True)
    img, d = canvas("O4 FFMPEG MUX: shorts sequence + audio (real mux)",
                    "18 PNG frames + 0.3s tone -> run_mux(preset=shorts) -> MP4")
    img.paste(Image.open(mid).convert("RGB"), (70, 80))
    d.text((70, 472), "extracted MP4 frame (scaled)", fill=GREY)
    for i, line in enumerate([
            f"mp4: wave16_breadth2_mux.mp4 ({result['output_bytes']} bytes)",
            f"video: {vids[0]['codec_name']} {vids[0]['width']}x{vids[0]['height']}",
            f"audio: {auds[0]['codec_name']}",
            f"duration: {float(info['format']['duration']):.2f}s "
            f"(18 frames @60fps = 0.30s)",
            "command: -framerate 60, -map [vout], -map 1:a:0,",
            "         libx264 + aac + faststart, bt709"]):
        d.text((330, 110 + i * 34), line, fill=WHITE if i < 4 else GREY)
    m["metrics"] = {"output_bytes": result["output_bytes"],
                    "video": vids[0], "audio_codec": auds[0]["codec_name"],
                    "duration_s": round(float(info["format"]["duration"]), 3),
                    "frames_in": n}
    return save(img, "o4_mux_shorts_sequence_audio")


ROWS = [
    ("8 Animation", "Easing library", "back elastic overshoot", a1_easing_overshoot),
    ("8 Animation", "Keyframe tracks", "extrapolation modes", a2_extrapolation),
    ("9 NLA", "NLA strips", "strip speed repeat reverse", a3_nla_strip),
    ("10 Rigging", "Two-bone IK", "pole elbow side", a4_ik_pole),
    ("11 Rigid/Particles", "Colliders", "wall plane bounce", p1_wall_bounce),
    ("11 Rigid/Particles", "Body-body collision", "heavy pushes light", p2_heavy_pushes_light),
    ("11 Rigid/Particles", "Particle emitter core", "wind pushes", p3_wind_particles),
    ("11 Rigid/Particles", "Rain/snow/sparks presets", "snow settles slow", p4_snow_settles),
    ("18 Output", "Output presets", "shorts 9:16 exact", o1_shorts_exact),
    ("18 Output", "Safe areas / captions", "caption clear ui", o2_caption_clear),
    ("18 Output", "Looks / grade on output", "filter complex glow", o3_glow_graph),
    ("18 Output", "ffmpeg mux builder", "shorts sequence audio", o4_mux_shorts_audio),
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
    contact.save(PROOF / "wave16_breadth2_contact.png")
    doc = {"wave": "wave16_breadth2", "rows": rows, "row_count": len(rows),
           "contact_sheet": "wave16_breadth2_contact.png",
           "checklist_final_edited": False,
           "seconds": round(time.perf_counter() - t0, 2),
           "checks_all_true": True}
    (PROOF / "wave16_breadth2_isolated.json").write_text(json.dumps(doc, indent=2))
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
