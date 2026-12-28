"""Wave21 breadth5 isolated proofs: physics / cloth / liquid / particles.

12 frozen rows, unflipped at breadth 481 (CHECKLIST-FINAL 457 + wave20
+24; wave21 breadth1-3 candidates on disk excluded, no double count).
Parents at 5/6 first (Soft body closes), then 4/6 parents (Colliders,
Particle emitter core, Rain/snow/sparks, Cloth close to 6/6), then
Liquid fluid advances 2/6 -> 5/6. Each panel isolates one row, asserts
numerically before writing. New API this wave:
physics.RigidBody.collision_margin + physics.StaticMesh /
World.add_static_mesh. CHECKLIST-FINAL NOT edited. Local only,
freeze 07:40 IST, slot 08:00.
Writes proof/wave21_breadth5_*.png (12 + contact) + JSON.
Run: python3 proof_wave21_breadth5_isolated.py
"""
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import cloth as cl  # noqa: E402
from ashen_easy import liquid as lq  # noqa: E402
from ashen_easy import physics as ph  # noqa: E402
from ashen_easy.soft_hair import jelly_cube  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    d.line([(40, 470), (920, 470)], fill=GREY, width=2)  # ground z=0
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave21_breadth5_{slug}.png")
    return f"wave21_breadth5_{slug}.png"


def dots(d, pts, sx, sz, ox=480, oy=470, col=CYAN, r=3):
    for x, z in pts:
        px, py = ox + x * sx, oy - z * sz
        d.ellipse([px - r, py - r, px + r, py + r], fill=col)


def p01_soft_bake(m):
    frames = jelly_cube(at=(0, 0, 1.0)).bake(duration=0.5, fps=12)
    assert len(frames) == 7 and frames[-1]["height"] < frames[0]["height"]
    img, d = canvas("01 SOFT BODY: soft bake",
                    "jelly_cube().bake(0.5s,12fps): 7 frames, height squashes")
    for i, f in enumerate(frames):
        ox = 110 + i * 125
        dots(d, [(p[0], p[2]) for p in f["positions"]], 55, 130,
             ox=ox, col=CYAN if i < 6 else AMBER, r=2)
        d.text((ox - 30, 486), f"t={f['time']:.2f} h={f['height']:.2f}",
               fill=WHITE)
    m["metrics"] = {"frames": len(frames),
                    "height_first": round(frames[0]["height"], 3),
                    "height_last": round(frames[-1]["height"], 3),
                    "particles": len(frames[0]["positions"])}
    return save(img, "01_soft_bake")


def p02_margin(m):
    rests = {}
    img, d = canvas("02 COLLIDERS: collision margin (new API)",
                    "ball r=0.5 rests at z=radius+margin; margin is a contact skin")
    for i, margin in enumerate((0.0, 0.25)):
        w = ph.World()
        b = w.ball((0, 0, 2), radius=0.5, bounciness=0,
                   collision_margin=margin)
        traj = []
        for k in range(120):
            w.step(1 / 60)
            if k % 4 == 0:
                traj.append(b.position[2])
        rests[margin] = b.position[2]
        ox = 300 + i * 360
        for k, z in enumerate(traj):
            d.ellipse([ox + k * 3, 470 - z * 150, ox + k * 3 + 4,
                       474 - z * 150], fill=CYAN)
        cz, r = 470 - rests[margin] * 150, 0.5 * 150
        d.ellipse([ox - r, cz - r, ox + r, cz + r], outline=AMBER, width=3)
        if margin:
            mr = (0.5 + margin) * 150
            d.ellipse([ox - mr, cz - mr, ox + mr, cz + mr],
                      outline=PINK, width=2)
        d.text((ox - 90, 90), f"margin={margin} rest z={rests[margin]:.2f}",
               fill=WHITE)
    assert abs(rests[0.0] - 0.5) < 1e-6 and abs(rests[0.25] - 0.75) < 1e-6
    m["metrics"] = {"rest_z_margin_0": rests[0.0],
                    "rest_z_margin_025": rests[0.25]}
    return save(img, "02_collision_margin")


def p03_mesh(m):
    w = ph.World()
    w.colliders.append(ph.StaticMesh.ramp(width=4, depth=3, height=1.5))
    b = w.ball((0, 0.8, 2.6), radius=0.4, bounciness=0.1, friction=0.05)
    traj, events = [], []
    for k in range(300):
        events += w.step(1 / 60)
        if k % 5 == 0:
            traj.append((b.position[1], b.position[2]))
    mesh_ev = sum(1 for e in events if e.other == "ramp")
    assert mesh_ev > 10 and b.position[1] < -1.5
    img, d = canvas("03 COLLIDERS: collider shapes mesh (new API)",
                    "StaticMesh.ramp triangle collider: ball rolls downhill (side view y-z)")
    # ramp profile: y -1.5..1.5, z slope 0..1.5
    d.polygon([(480 - 1.5 * 150, 470), (480 + 1.5 * 150, 470),
               (480 + 1.5 * 150, 470 - 1.5 * 150)], outline=GREEN, width=3)
    dots(d, traj, 150, 150, col=AMBER, r=4)
    d.text((60, 90), f"mesh contact events={mesh_ev}  final y={b.position[1]:.2f} "
           f"z={b.position[2]:.2f}", fill=CYAN)
    m["metrics"] = {"mesh_events": mesh_ev,
                    "final": [round(v, 3) for v in b.position]}
    return save(img, "03_collider_shapes_mesh")


def p04_particle_bake(m):
    e = ph.Emitter.rain(center=(0, 0, 8), size=(6, 4), rate=200, seed=3)
    frames = e.bake(0.5, 12)
    counts = [len(f["particles"]) for f in frames]
    assert len(frames) == 7 and all(b > a for a, b in zip(counts, counts[1:]))
    img, d = canvas("04 PARTICLE EMITTER: particle bake",
                    "Emitter.rain().bake(0.5s,12fps): snapshot counts grow per frame")
    for i, f in enumerate(frames[1:], 1):
        ox = 60 + i * 125
        dots(d, [(p["position"][0], p["position"][2] / 8)
                 for p in f["particles"]], 16, 330, ox=ox, r=2)
        d.text((ox - 25, 486), f"f{i} n={counts[i]}", fill=WHITE)
    m["metrics"] = {"frames": len(frames), "counts": counts}
    return save(img, "04_particle_bake")


def p05_validation(m):
    bad = [("rate=-1", dict(rate=-1)),
           ("spread=999", dict(spread_degrees=999)),
           ("ground_action=x", dict(ground_action="x")),
           ("max_particles=0", dict(max_particles=0)),
           ("spawn_box<0", dict(spawn_box=(-1, 0, 0))),
           ("direction=0", dict(direction=(0, 0, 0))),
           ("bounce=2", dict(bounce=2)),
           ("lifetime=(2,1)", dict(lifetime=(2, 1)))]
    msgs = []
    for label, kw in bad:
        try:
            ph.Emitter(**kw)
            raise AssertionError(label)
        except ValueError as e:
            msgs.append((label, str(e)))
    img, d = canvas("05 PARTICLE EMITTER: emitter validation",
                    "8 bad emitter configs raise ValueError, defaults valid")
    for i, (label, msg) in enumerate(msgs):
        y = 90 + i * 46
        d.text((60, y), f"X {label}", fill=PINK)
        d.text((330, y), msg[:62], fill=WHITE)
    m["metrics"] = {"rejected": len(msgs),
                    "examples": [msg for _, msg in msgs[:3]]}
    return save(img, "05_emitter_validation")


def p06_prewarm(m):
    r = ph.Emitter.rain(center=(0, 0, 8), size=(6, 4), rate=400, seed=1)
    assert len(r) == 0
    r.prewarm(1.0)
    zs = [p[2] for p in r.positions()]
    assert len(r) > 100 and r.time == 0.0 and min(zs) < 1.0
    img, d = canvas("06 RAIN/SNOW/SPARKS: prewarm emitter",
                    "rain.prewarm(1s): frame already filled at t=0, clock reset")
    dots(d, [(p[0], p[2] / 8) for p in r.positions()], 110, 380, r=2)
    d.text((60, 90), f"particles at t=0: {len(r)}  z {min(zs):.2f}..{max(zs):.2f}",
           fill=CYAN)
    m["metrics"] = {"particles_t0": len(r), "z_min": round(min(zs), 3),
                    "z_max": round(max(zs), 3), "time": r.time}
    return save(img, "06_prewarm_emitter")


def p07_shape_area(m):
    s = ph.Emitter(origin=(0, 0, 5), rate=0, spawn_box=(3, 2, 0), seed=2)
    s.burst(500)
    xs = [p[0] for p in s.positions()]
    ys = [p[1] for p in s.positions()]
    assert all(-3 <= x <= 3 for x in xs) and all(-2 <= y <= 2 for y in ys)
    img, d = canvas("07 RAIN/SNOW/SPARKS: emitter shape area",
                    "spawn_box=(3,2,0): 500 spawns fill the 6x4 m area, none outside (top view)")
    d.rectangle([480 - 3 * 110, 470 - 4 * 90, 480 + 3 * 110, 470],
                outline=GREEN, width=3)
    dots(d, [(p[0], (p[1] + 2) / 4 * 4) for p in s.positions()],
         110, 90, r=2)
    d.text((60, 90), f"x {min(xs):.2f}..{max(xs):.2f}  y {min(ys):.2f}..{max(ys):.2f}",
           fill=CYAN)
    m["metrics"] = {"n": len(xs), "x_span": round(max(xs) - min(xs), 3),
                    "y_span": round(max(ys) - min(ys), 3)}
    return save(img, "07_emitter_shape_area")


def p08_cloth_thickness(m):
    rests = {}
    img, d = canvas("08 CLOTH: cloth thickness",
                    "horizontal cloth dropped: rests at z=thickness (side view, z x6)")
    for i, t in enumerate((0.01, 0.08)):
        c = cl.Cloth(width=1, height=1, cols=7, rows=7, at=(0, 0, 0.3),
                     orientation="horizontal", thickness=t)
        for _ in range(30):
            c.step(1 / 24)
        rests[t] = min(p[2] for p in c.positions)
        ox = 280 + i * 400
        dots(d, [(p[0], p[2] * 6) for p in c.positions], 260, 150,
             ox=ox, col=CYAN if i == 0 else AMBER, r=3)
        d.line([(ox - 150, 470 - t * 6 * 150), (ox + 150, 470 - t * 6 * 150)],
               fill=PINK, width=2)
        d.text((ox - 110, 90), f"thickness={t} rest z={rests[t]:.2f}",
               fill=WHITE)
    assert abs(rests[0.01] - 0.01) < 1e-6 and abs(rests[0.08] - 0.08) < 1e-6
    m["metrics"] = {"rest_z_t001": rests[0.01], "rest_z_t008": rests[0.08]}
    return save(img, "08_cloth_thickness")


def p09_cloth_bake(m):
    flag = cl.flag()
    frames = flag.bake(0.5, 12)
    assert len(frames) == 7
    assert frames[0]["positions"] != frames[-1]["positions"]
    img, d = canvas("09 CLOTH: cloth bake cache",
                    "flag().bake(0.5s,12fps): 7 cached frames, grid billows (x-z)")
    for i in (0, 2, 4, 6):
        ox = 140 + i * 115
        pts = frames[i]["positions"]
        cols = flag.cols
        for r_ in range(flag.rows):
            row = [(pts[r_ * cols + c][0], pts[r_ * cols + c][2] - 1.2)
                   for c in range(cols)]
            d.line([(ox + x * 55, 470 - z * 130) for x, z in row],
                   fill=CYAN if i < 6 else AMBER, width=1)
        d.text((ox - 30, 486), f"t={frames[i]['time']:.2f}", fill=WHITE)
    m["metrics"] = {"frames": len(frames),
                    "particles": len(frames[0]["positions"])}
    return save(img, "09_cloth_bake_cache")


def _liquid_emitter():
    li = lq.Liquid(method="flip", size=(1.2, 1.2, 1.5), seed=1)
    li.add_emitter((0.45, 0.45, 1.2), (0.75, 0.75, 1.4),
                   velocity=(0, 0, -1), rate=300)
    return li


def p10_liquid_emitter(m):
    li = _liquid_emitter()
    assert len(li) == 0
    snaps = []
    for k in range(12):
        li.step(1 / 24)
        if k % 3 == 2:
            snaps.append(li.positions())
    assert len(li) > 100 and li.stats().centroid[2] < 1.2
    img, d = canvas("10 LIQUID: liquid emitter",
                    "add_emitter(rate=300/s): stream spawns and falls (x-z)")
    for i, pos in enumerate(snaps):
        ox = 160 + i * 220
        d.rectangle([ox - 0.6 * 150, 470 - 1.5 * 240, ox + 0.6 * 150, 470],
                    outline=GREY)
        dots(d, [(p[0] - 0.6, p[2]) for p in pos], 150, 240, ox=ox, r=2)
        d.text((ox - 30, 486), f"n={len(pos)}", fill=WHITE)
    m["metrics"] = {"particles_after_0p5s": len(li),
                    "centroid_z": round(li.stats().centroid[2], 3)}
    return save(img, "10_liquid_emitter")


def p11_liquid_viscosity(m):
    ke, snaps = {}, {}
    for vis in (0.0, 0.5):
        li = lq.Liquid(method="sph", size=(1.2, 1.2, 1.2),
                       viscosity=vis, seed=1)
        li.fill_box((0.2, 0.2, 0.6), (1.0, 1.0, 1.1), spacing=0.12)
        for _ in range(12):
            li.step(1 / 24)
        ke[vis] = li.stats().kinetic_energy
        snaps[vis] = li.positions()
    assert ke[0.5] < ke[0.0] * 0.8
    img, d = canvas("11 LIQUID: liquid viscosity",
                    "SPH dam block 0.5s: viscosity 0.5 (honey) far calmer than 0 (water)")
    for i, vis in enumerate((0.0, 0.5)):
        ox = 280 + i * 400
        d.rectangle([ox - 0.6 * 220, 470 - 1.2 * 300, ox + 0.6 * 220, 470],
                    outline=GREY)
        dots(d, [(p[0] - 0.6, p[2]) for p in snaps[vis]], 220, 300,
             ox=ox, col=CYAN if i == 0 else AMBER, r=3)
        d.text((ox - 130, 90), f"viscosity={vis} KE={ke[vis]:.1f} J",
               fill=WHITE)
    m["metrics"] = {"ke_vis_0": round(ke[0.0], 2),
                    "ke_vis_05": round(ke[0.5], 2),
                    "ratio": round(ke[0.5] / ke[0.0], 3)}
    return save(img, "11_liquid_viscosity")


def p12_liquid_bake(m):
    frames = _liquid_emitter().bake(0.25, 12)
    counts = [len(f["positions"]) for f in frames]
    assert len(frames) == 4 and all(b > a for a, b in zip(counts, counts[1:]))
    img, d = canvas("12 LIQUID: liquid bake",
                    "Liquid.bake(0.25s,12fps): cached frames with stats (x-z)")
    for i, f in enumerate(frames):
        ox = 140 + i * 230
        d.rectangle([ox - 0.6 * 150, 470 - 1.5 * 240, ox + 0.6 * 150, 470],
                    outline=GREY)
        dots(d, [(p[0] - 0.6, p[2]) for p in f["positions"]], 150, 240,
             ox=ox, r=2)
        d.text((ox - 55, 486), f"t={f['time']:.2f} n={counts[i]}", fill=WHITE)
    m["metrics"] = {"frames": len(frames), "counts": counts}
    return save(img, "12_liquid_bake")


ROWS = [
    ("Soft body", "soft bake", "GAP", "5/6 -> 6/6",
     "test_wave21_soft_bake", p01_soft_bake),
    ("Colliders", "collision margin", "GAP (new API)", "4/6 -> 5/6",
     "test_wave21_collision_margin", p02_margin),
    ("Colliders", "collider shapes mesh", "GAP (new API)", "5/6 -> 6/6",
     "test_wave21_collider_shapes_mesh", p03_mesh),
    ("Particle emitter core", "particle bake",
     "API+TEST, NO INSPECTED PROOF", "4/6 -> 5/6",
     "test_wave21_particle_bake", p04_particle_bake),
    ("Particle emitter core", "emitter validation", "GAP", "5/6 -> 6/6",
     "test_wave21_emitter_validation", p05_validation),
    ("Rain/snow/sparks presets", "prewarm emitter",
     "API+TEST, NO INSPECTED PROOF", "4/6 -> 5/6",
     "test_wave21_prewarm_emitter", p06_prewarm),
    ("Rain/snow/sparks presets", "emitter shape area", "GAP", "5/6 -> 6/6",
     "test_wave21_emitter_shape_area", p07_shape_area),
    ("Cloth simulation", "cloth thickness", "GAP", "4/6 -> 5/6",
     "test_wave21_cloth_thickness", p08_cloth_thickness),
    ("Cloth simulation", "cloth bake cache", "GAP", "5/6 -> 6/6",
     "test_wave21_cloth_bake_cache", p09_cloth_bake),
    ("Liquid fluid (SPH/grid)", "liquid emitter", "GAP", "2/6 -> 3/6",
     "test_wave21_liquid_emitter", p10_liquid_emitter),
    ("Liquid fluid (SPH/grid)", "liquid viscosity", "GAP", "3/6 -> 4/6",
     "test_wave21_liquid_viscosity", p11_liquid_viscosity),
    ("Liquid fluid (SPH/grid)", "liquid bake", "GAP", "4/6 -> 5/6",
     "test_wave21_liquid_bake", p12_liquid_bake),
]


def main():
    t0 = time.time()
    PROOF.mkdir(exist_ok=True)
    rows, panels = [], []
    for parent, sub, status, tally, test, fn in ROWS:
        m = {}
        png = fn(m)
        panels.append(png)
        rows.append({"parent": parent, "sub_feature": sub,
                     "checklist_status_before": status,
                     "parent_tally_if_flipped": tally,
                     "named_test": test, "metrics": m["metrics"],
                     "proof_png": png})
        print(png, m["metrics"])
    contact = Image.new("RGB", (W * 3 // 2, H * 2), BG)
    for i, png in enumerate(panels):
        thumb = Image.open(PROOF / png).resize((W // 2, H // 2))
        contact.paste(thumb, ((i % 3) * W // 2, (i // 3) * H // 2))
    contact.save(PROOF / "wave21_breadth5_contact.png")
    out = {"wave": "wave21_breadth5", "baseline_breadth": "481/1038",
           "rows": rows, "checks_all_true": True,
           "contact_png": "wave21_breadth5_contact.png",
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "freeze_ist": "07:40", "slot_ist": "08:00",
           "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; wave21 breadth1-3 excluded"}
    (PROOF / "wave21_breadth5.json").write_text(json.dumps(out, indent=2))
    print("OK 12 panels + contact + json in", out["seconds"], "s")


if __name__ == "__main__":
    main()
