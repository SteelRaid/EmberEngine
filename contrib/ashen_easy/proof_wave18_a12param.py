"""Wave18 A12 sub6: parameter-change robustness, >=2 s sim video, 2 params.

Bug found first (reproduced before the fix): on the Rust path, cloth
constraint compliance was cached after the first step, so changing it
mid-simulation was silently ignored -- a twin with compliance forced
to 0.05 stayed bit-identical (max position diff 0.0) to an unchanged
twin.  Wind/gravity/damping/pressure were already read fresh per step.

Fix: ``rust_accel`` now syncs cloth rest+compliance and soft-body
compliance into the cached buffers every step (only topology stays
cached), and ``Cloth.set_compliance`` / ``SoftBody.set_compliance``
give a validated, atomic mid-simulation setter.

Proof shot (one continuous sim, no restart, 4.5 s at 30 fps):
two identical XPBD flags step on the same clock.  Left = control
(parameters never change).  Right = live-change: at t=1.5 s PARAM 1
wind (1.2,0.8,0) -> (7.0,4.5,1.0) m/s; at t=3.0 s PARAM 2 compliance
via set_compliance(structural/shear/bend -> 0.02/0.02/0.05, rubbery).
HUD shows phase, live values, twin divergence and strain every frame.

PREDECLARED BUDGET (JSON reports pass/fail against exactly these):
    video        1280x720, 30 fps, >= 2.0 s (4.5 s / 135 frames)
    pre-change   twin divergence < 1e-9 m before t=1.5 s (float zero)
    param 1      mean twin divergence > 0.05 m by t=2.9 s (wind only)
    param 2      changed-flag mean strain > 3x control at t=4.5 s
    robustness   extreme sweep (wind 30, compliance 0->0.1->0,
                 damping 0->2, pressure -50->100, gravity flip):
                 all positions finite, |pos| < 20 m, pins unmoved
    validation   negative / empty set_compliance raises, state intact
    equivalence  Rust vs Python solver, same mid-run changes:
                 max position diff < 1e-9 m
    soft body    jelly-cube twin diverges after set_compliance
    motion       mean frame diff > 0.002; wall <= 180 s

Honest limits: flat-shaded painter renderer for the proof video (the
solver is the real XPBD cloth; shading is not the claim), flags only
(cloth is the A12 solver whose compliance was cached; liquid/hair
scalars were already read fresh per step).

Run:  python3 proof_wave18_a12param.py
Out:  proof/wave18_a12param_video.mp4, proof/wave18_a12param_hero.png,
      proof/wave18_a12param_contact.png, proof/wave18_a12param.json
"""
from __future__ import annotations

import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cloth as cloth_mod  # noqa: E402
import rust_accel  # noqa: E402
from cloth import ClothError, flag  # noqa: E402
from soft_hair import jelly_cube  # noqa: E402

PROOF = HERE / "proof"
W, H, FPS, DUR = 1280, 720, 30, 4.5
T_WIND, T_COMP = 1.5, 3.0
WIND0, WIND1 = (1.2, 0.8, 0.0), (7.0, 4.5, 1.0)
COMP1 = {"structural": 0.02, "shear": 0.02, "bend": 0.05}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def rel(cloth, origin_x):
    return [(p[0] - origin_x, p[1], p[2]) for p in cloth.positions]


def divergence(a, b):
    d = [math.dist(x, y) for x, y in zip(a, b)]
    return sum(d) / len(d), max(d)


# ------------------------------------------------------------------ checks
def extreme_sweep():
    """Hammer every live parameter; sim must stay finite and bounded."""
    c = flag(width=2.2, height=1.3, at=(0, 0, 1.9), wind=WIND0,
             cols=25, rows=15)
    pins0 = [c.positions[i] for i in c.pinned]
    script = [
        lambda: setattr(c, "wind", (30.0, 18.0, 6.0)),
        lambda: c.set_compliance(structural=0.1, shear=0.1, bend=0.1),
        lambda: c.set_compliance(structural=0.0, shear=0.0, bend=0.0),
        lambda: setattr(c, "damping", 0.0),
        lambda: setattr(c, "damping", 2.0),
        lambda: setattr(c, "pressure", -50.0),
        lambda: setattr(c, "pressure", 100.0),
        lambda: setattr(c, "gravity", (0, 0, 9.81)),
        lambda: setattr(c, "gravity", (0, 0, -9.81)),
        lambda: setattr(c, "wind", (-25.0, -15.0, -4.0)),
    ]
    worst = 0.0
    for apply in script:
        apply()
        for _ in range(30):
            c.step(1 / 30, substeps=20)
            for p in c.positions:
                assert all(math.isfinite(v) for v in p), f"non-finite {p}"
                worst = max(worst, max(abs(v) for v in p))
    pins_moved = max(math.dist(a, c.positions[i])
                     for a, i in zip(pins0, c.pinned))
    return {"steps": len(script) * 30, "max_abs_coord_m": worst,
            "pins_moved_m": pins_moved, "finite": True,
            "bounded_20m": worst < 20.0}


def validation():
    c = flag(wind=WIND0, cols=9, rows=7)
    before = dict(c.compliances)
    errors = []
    for bad in ({"structural": -1e-3}, {"bend": float("nan")}, {}):
        try:
            c.set_compliance(**bad)
            errors.append(None)
        except ClothError as exc:
            errors.append(str(exc))
    return {"errors": errors, "state_unchanged": c.compliances == before,
            "all_rejected": all(errors)}


def soft_twin():
    def run(change):
        b = jelly_cube(size=1.0, at=(0, 0, 1.2), resolution=4)
        for _ in range(15):
            b.step(1 / 30)
        if change:
            b.set_compliance(structural=0.08, shear=0.08, bend=0.08)
        for _ in range(30):
            b.step(1 / 30)
        return b.positions
    a, b = run(False), run(True)
    return {"max_divergence_m": max(math.dist(x, y) for x, y in zip(a, b))}


_TWIN_SRC = """
import json, sys
sys.path.insert(0, {here!r})
from cloth import flag
c = flag(width=2.2, height=1.3, at=(0,0,1.9), wind=(1.2,0.8,0.0), cols=17, rows=11)
for i in range(90):
    if i == 30: c.wind = (7.0, 4.5, 1.0)
    if i == 60: c.set_compliance(structural=0.02, shear=0.02, bend=0.05)
    c.step(1/30, substeps=20)
print(json.dumps(c.positions))
"""


def rust_vs_python():
    src = _TWIN_SRC.format(here=str(HERE))
    outs = []
    for env_extra in ({}, {"ASHEN_RUST": "0"}):
        env = dict(os.environ, **env_extra)
        r = subprocess.run([sys.executable, "-c", src], capture_output=True,
                           text=True, env=env, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        outs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    return {"max_diff_m": max(math.dist(x, y)
                              for x, y in zip(outs[0], outs[1]))}


# ------------------------------------------------------------------ render
CAM = np.array([0.0, 8.6, 2.6])
LOOK = np.array([0.0, 0.0, 1.55])
FWD = (LOOK - CAM); FWD /= np.linalg.norm(FWD)
RIGHT = np.cross(FWD, [0, 0, 1]); RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FWD)
FOCAL = 1050.0


def project(p):
    d = np.asarray(p, float) - CAM
    z = float(d @ FWD)
    return (W / 2 + FOCAL * float(d @ RIGHT) / z,
            H / 2 - FOCAL * float(d @ UP) / z, z)


def render(control, changed, t, div_mean, phase):
    img = Image.new("RGB", (W, H))
    px = np.zeros((H, W, 3), np.uint8)
    grad = np.linspace(0, 1, H)[:, None]
    px[:] = (np.array([16, 24, 44]) * (1 - grad)
             + np.array([58, 84, 120]) * grad)[:, None, :]
    img = Image.fromarray(px)
    dr = ImageDraw.Draw(img, "RGBA")
    # ground grid
    for gx in np.arange(-4.5, 4.51, 0.75):
        a, b = project((gx, -1.2, 0)), project((gx, 2.4, 0))
        dr.line([a[:2], b[:2]], fill=(120, 150, 190, 90), width=1)
    for gy in np.arange(-1.2, 2.41, 0.6):
        a, b = project((-4.5, gy, 0)), project((4.5, gy, 0))
        dr.line([a[:2], b[:2]], fill=(120, 150, 190, 90), width=1)
    # poles
    for ox in (-1.7, 1.7):
        a, b = project((ox - 1.1, 0, 0)), project((ox - 1.1, 0, 2.75))
        dr.line([a[:2], b[:2]], fill=(210, 215, 225), width=7)
        dr.ellipse([b[0] - 7, b[1] - 7, b[0] + 7, b[1] + 7],
                   fill=(240, 200, 90))
    # cloth triangles, painter sorted far -> near
    light = np.array([0.35, 0.75, 0.55]); light /= np.linalg.norm(light)
    tris = []
    for cloth, base in ((control, (30, 170, 190)), (changed, (235, 130, 40))):
        pos = [np.asarray(p, float) for p in cloth.positions]
        for k, f in enumerate(cloth.faces):
            cell, cols = k // 2, cloth.cols - 1
            checker = ((cell % cols) + (cell // cols)) % 2
            n = np.cross(pos[f[1]] - pos[f[0]], pos[f[2]] - pos[f[0]])
            ln = np.linalg.norm(n)
            shade = 0.35 + 0.65 * abs(float(n @ light) / ln) if ln else 0.35
            mul = shade * (1.0 if checker else 0.62)
            col = tuple(min(255, int(c * mul)) for c in base)
            pts = [project(pos[i]) for i in f]
            tris.append((sum(p[2] for p in pts), [p[:2] for p in pts], col))
    for _, pts, col in sorted(tris, key=lambda x: -x[0]):
        dr.polygon(pts, fill=col)
    # HUD
    f_big = ImageFont.truetype(FONT, 30)
    f_mid = ImageFont.truetype(FONT, 21)
    f_small = ImageFont.truetype(FONT_R, 17)
    dr.rectangle([0, 0, W, 96], fill=(8, 12, 24, 215))
    dr.text((24, 12), phase, font=f_big, fill=(255, 255, 255))
    wind = changed.wind
    comp = changed.compliances
    dr.text((24, 54),
            f"right flag wind=({wind[0]:.1f},{wind[1]:.1f},{wind[2]:.1f}) m/s"
            f"  compliance={comp['structural']:.3f}/{comp['shear']:.3f}"
            f"/{comp['bend']:.3f}  divergence={div_mean:.3f} m"
            f"  strain ctrl={control.strain()[0]*100:.2f}%"
            f" changed={changed.strain()[0]*100:.2f}%",
            font=f_small, fill=(190, 215, 245))
    dr.text((250, 108), "CONTROL (no change)", font=f_mid,
            fill=(120, 225, 240))
    dr.text((820, 108), "LIVE-CHANGE", font=f_mid, fill=(255, 180, 110))
    # timeline
    y = H - 34
    dr.rectangle([60, y, W - 60, y + 10], fill=(40, 55, 80))
    dr.rectangle([60, y, 60 + (W - 120) * t / DUR, y + 10],
                 fill=(90, 200, 255))
    for tm, label in ((T_WIND, "1.5s wind"), (T_COMP, "3.0s compliance")):
        x = 60 + (W - 120) * tm / DUR
        dr.line([x, y - 8, x, y + 18], fill=(255, 210, 90), width=3)
        dr.text((x - 52, y - 34), label, font=f_small, fill=(255, 220, 140))
    dr.text((60, y - 34), f"t={t:.2f}s", font=f_small, fill=(220, 235, 255))
    return img


def main():
    t0 = time.time()
    PROOF.mkdir(exist_ok=True)
    control = flag(width=2.2, height=1.3, at=(1.7, 0, 1.9), wind=WIND0,
                   cols=25, rows=15)
    changed = flag(width=2.2, height=1.3, at=(-1.7, 0, 1.9), wind=WIND0,
                   cols=25, rows=15)
    n_frames = int(DUR * FPS)
    metrics, frames = [], []
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-movflags", "+faststart",
         str(PROOF / "wave18_a12param_video.mp4")],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    prev = None
    frame_diffs = []
    for i in range(n_frames):
        t = i / FPS
        if abs(t - T_WIND) < 1e-9:
            changed.wind = WIND1            # PARAM 1: wind, mid-sim
        if abs(t - T_COMP) < 1e-9:
            changed.set_compliance(**COMP1)  # PARAM 2: compliance
        phase = ("PHASE 1  identical twins (no change yet)" if t < T_WIND
                 else "PHASE 2  PARAM 1: wind changed live on right flag"
                 if t < T_COMP else
                 "PHASE 3  PARAM 2: compliance changed live (rubbery)")
        div_mean, div_max = divergence(rel(control, 1.7), rel(changed, -1.7))
        img = render(control, changed, t, div_mean, phase)
        arr = np.asarray(img, float) / 255.0
        if prev is not None:
            frame_diffs.append(float(np.abs(arr - prev).mean()))
        prev = arr
        proc.stdin.write(np.asarray(img, np.uint8).tobytes())
        if i in (15, 60, 105, n_frames - 1):
            frames.append(img.copy())
        metrics.append({"t": round(t, 3), "div_mean": div_mean,
                        "div_max": div_max,
                        "strain_control": control.strain()[0],
                        "strain_changed": changed.strain()[0]})
        control.step(1 / FPS, substeps=20)
        changed.step(1 / FPS, substeps=20)
    proc.stdin.close(); proc.wait()
    assert proc.returncode == 0

    frames[-1].save(PROOF / "wave18_a12param_hero.png")
    contact = Image.new("RGB", (W, H // 2))
    for j, fr in enumerate(frames):
        contact.paste(fr.resize((W // 2, H // 4)),
                      ((j % 2) * W // 2, (j // 2) * H // 4))
    contact.save(PROOF / "wave18_a12param_contact.png")

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", str(PROOF / "wave18_a12param_video.mp4")],
        capture_output=True, text=True)
    info = json.loads(probe.stdout)
    pre = max(m["div_mean"] for m in metrics if m["t"] < T_WIND)
    at_29 = [m for m in metrics if abs(m["t"] - 2.9) < 0.02][0]
    last = metrics[-1]
    checks = {
        "extreme_sweep": extreme_sweep(),
        "validation": validation(),
        "soft_twin": soft_twin(),
        "rust_vs_python": rust_vs_python(),
    }
    result = {
        "rust": rust_accel.status(),
        "video": {"duration_s": float(info["format"]["duration"]),
                  "width": info["streams"][0]["width"],
                  "height": info["streams"][0]["height"],
                  "frames": int(info["streams"][0]["nb_frames"]),
                  "fps": FPS, "mean_frame_diff": float(np.mean(frame_diffs))},
        "params_changed_live": [
            {"t": T_WIND, "param": "wind", "from": WIND0, "to": WIND1},
            {"t": T_COMP, "param": "compliance (set_compliance)",
             "to": COMP1}],
        "pre_change_divergence_mean_m": pre,
        "divergence_at_2.9s_m": at_29["div_mean"],
        "final": last,
        "strain_ratio_final": last["strain_changed"] / last["strain_control"],
        **checks,
        "wall_s": time.time() - t0,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    result["pass"] = bool(
        result["video"]["duration_s"] >= 2.0
        and result["video"]["frames"] == n_frames
        and pre < 1e-9
        and at_29["div_mean"] > 0.05
        and result["strain_ratio_final"] > 3.0
        and result["video"]["mean_frame_diff"] > 0.002
        and checks["extreme_sweep"]["finite"]
        and checks["extreme_sweep"]["bounded_20m"]
        and checks["extreme_sweep"]["pins_moved_m"] == 0.0
        and checks["validation"]["all_rejected"]
        and checks["validation"]["state_unchanged"]
        and checks["soft_twin"]["max_divergence_m"] > 0.01
        and checks["rust_vs_python"]["max_diff_m"] < 1e-9
        and result["wall_s"] <= 180)
    (PROOF / "wave18_a12param.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
