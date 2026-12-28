"""Wave23 sim isolated proofs: Rigid/Particles + Cloth/Soft/Hair/Fluid area.

12 frozen rows, all API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL
areas 11-12, none claimed in wave20/21/22 breadth JSONs (wave21
breadth5 already took soft/cloth/liquid bake etc. - excluded here).
Existing API only, no shared file edited, CHECKLIST-FINAL NOT edited.
Light only: <=96 rigid steps, 12^3 volumes, <=24 volume steps.
Writes proof/wave23_sim_*.png (12 + contact) + proof/wave23_sim.json.
Run: python3 proof_wave23_sim_isolated.py
"""
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw  # noqa: E402

from ashen_easy import EasyScene  # noqa: E402
from ashen_easy.scatter import PointCloud, instance_on_points, noise_attribute  # noqa: E402
import physics as ph  # noqa: E402
import volumes as vol  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
TREE = [{"shape": "cylinder", "radius": 0.1, "height": 1.0, "color": "brown"},
        {"shape": "cone", "radius": 0.8, "height": 2.4, "at": [0, 0, 0.9],
         "color": "green", "_tint": True}]


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    d.line([60, 460, 900, 460], fill=GREY, width=2)  # ground
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave23_sim_{slug}.png")
    return f"wave23_sim_{slug}.png"


def lines(d, texts, y=472):
    for i, t in enumerate(texts):
        d.text((60, y + i * 22), str(t), fill=GREEN)


def ball(d, x, z, r=26, col=CYAN):
    y = 460 - z * 90
    d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=4)
    return y


def small_vol(**kw):
    kw.setdefault("size", (4.0, 4.0, 4.0))
    kw.setdefault("resolution", (12, 12, 12))
    return vol.Volume(**kw)


def heat(d, v, x0=180, y0=90, cell=26):
    """Real density slice z=mid, x/y grid, amber intensity."""
    res = v.resolution
    k = res[2] // 2
    peak = max(v.density) or 1.0
    for j in range(res[1]):
        for i in range(res[0]):
            dens = v.density[v.index(i, j, k)]
            if dens > 0.01:
                t = min(1.0, dens / peak)
                col = (int(40 + 215 * t), int(30 + 140 * t), 40)
                d.rectangle([x0 + i * cell, y0 + j * cell,
                             x0 + (i + 1) * cell - 2, y0 + (j + 1) * cell - 2],
                            fill=col)
    d.rectangle([x0, y0, x0 + res[0] * cell, y0 + res[1] * cell], outline=GREY)


def p01_bake_frames(m):
    w = ph.World(); w.ball((0, 0, 3), name="hero")
    frames = w.bake(duration=1, fps=24)
    assert len(frames) == 25 and frames[0]["bodies"]["hero"] == (0.0, 0.0, 3.0)
    assert abs(frames[-1]["time"] - 1.0) < 1e-9 and frames[-1]["bodies"]["hero"][2] < 3.0
    img, d = canvas("01 RIGID WORLD: bake frames", "World.bake(1s,24fps)=25 frames, hero falls")
    for i in range(0, 25, 4):
        z = frames[i]["bodies"]["hero"][2]
        ball(d, 120 + i * 30, z, 20, CYAN if i else AMBER)
        d.text((100 + i * 30, 468), f"{frames[i]['time']:.2f}s", fill=GREY)
    lines(d, [f"frames={len(frames)} first z=3.0 last z={frames[-1]['bodies']['hero'][2]:.3f} t=1.0"], 500)
    m["metrics"] = {"frames": len(frames), "first_z": 3.0,
                    "last_z": round(frames[-1]["bodies"]["hero"][2], 4), "last_time": round(frames[-1]["time"], 6)}
    return save(img, "01_bake_frames")


def run_world():
    w = ph.World()
    w.ball((0, 0, 3), velocity=(1, 0.5, 0), bounciness=0.6, name="ball")
    w.box((1, 0, 2), bounciness=0.4, name="box")
    return [f["bodies"] for f in w.bake(1, fps=24, substeps=2)]


def p02_deterministic(m):
    a, b = run_world(), run_world()
    assert a == b and len(a) == 25
    h = hashlib.sha256(repr(a).encode()).hexdigest()[:16]
    img, d = canvas("02 RIGID WORLD: deterministic world", "same bake twice = identical bodies, hash match")
    for run, col, dy in ((a, CYAN, 0), (b, PINK, 14)):
        pts = [(120 + i * 30, 460 - f["ball"][2] * 90 + dy) for i, f in enumerate(run[::4])]
        d.line(pts, fill=col, width=3)
        for x, y in pts:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col)
    lines(d, [f"25 frames x2 identical=True sha256[:16]={h} (cyan run1, pink run2 offset)"], 500)
    m["metrics"] = {"frames": 25, "identical": True, "sha256_16": h}
    return save(img, "02_deterministic_world")


def p03_angular(m):
    w = ph.World(ground_z=None, gravity=(0, 0, 0))
    b = w.ball((0, 0, 0), angular_velocity=(0, 0, 90))
    rots = [b.rotation[2]]
    for _ in range(4):
        w.step(0.25); rots.append(b.rotation[2])
    assert rots == [0.0, 22.5, 45.0, 67.5, 90.0]
    img, d = canvas("03 BALL/BOX: angular velocity rotates", "angular_velocity z=90deg/s, 4x0.25s steps")
    for i, r in enumerate(rots):
        cx, cy = 140 + i * 170, 260
        d.ellipse([cx - 60, cy - 60, cx + 60, cy + 60], outline=CYAN, width=4)
        a = math.radians(r)
        d.line([cx, cy, cx + 55 * math.cos(a), cy - 55 * math.sin(a)], fill=AMBER, width=5)
        d.text((cx - 25, cy + 75), f"{r:.1f} deg", fill=WHITE)
    lines(d, ["rotation z: 0 -> 22.5 -> 45 -> 67.5 -> 90.0 exact"], 500)
    m["metrics"] = {"rotations_deg": rots}
    return save(img, "03_angular_velocity_rotates")


def p04_drag_gravity(m):
    w = ph.World(ground_z=None); slow = w.ball((0, 0, 0), gravity_scale=0.5); w.step(1.0)
    assert abs(slow.velocity[2] + 4.905) < 1e-9
    w2 = ph.World(ground_z=None, gravity=(0, 0, 0))
    b = w2.ball((0, 0, 0), velocity=(10, 0, 0), drag=1.0); w2.step(1.0)
    assert abs(b.velocity[0] - 10 / math.e) < 1e-9
    img, d = canvas("04 BALL/BOX: drag gravity scale", "gravity_scale=0.5 halves fall; drag=1 decays vx by e")
    d.rectangle([120, 160, 120 + 49, 200], fill=AMBER); d.text((120, 130), "vz=-4.905 (half of -9.81)", fill=WHITE)
    d.rectangle([120, 280, 120 + 98, 320], fill=GREY); d.text((230, 290), "full gravity -9.81 for scale", fill=GREY)
    d.rectangle([520, 160, 520 + 37, 200], fill=CYAN); d.text((520, 130), "vx 10 -> 3.679 (=10/e)", fill=WHITE)
    d.rectangle([520, 280, 520 + 100, 320], fill=GREY); d.text((630, 290), "start vx=10", fill=GREY)
    lines(d, [f"slow vz={slow.velocity[2]:.3f}  drag vx={b.velocity[0]:.4f}  10/e={10/math.e:.4f}"], 500)
    m["metrics"] = {"gravity_scale_vz": slow.velocity[2], "drag_vx": round(b.velocity[0], 6)}
    return save(img, "04_drag_gravity_scale")


def p05_box_ball(m):
    w = ph.World()
    crate = w.box((0, 0, 0.5), size=(1, 1, 1), bounciness=0)
    ballb = w.ball((0, 0, 3), radius=0.4, bounciness=0.2)
    trail = []
    for i in range(96):
        w.step(1 / 24, substeps=4)
        if i % 16 == 0:
            trail.append(round(ballb.position[2], 3))
    assert ballb.position[2] > 1.0 and abs(crate.position[2] - 0.5) < 0.05
    img, d = canvas("05 BODY-BODY: box ball no overlap", "ball drops on crate, rests on top, no sink-through")
    d.rectangle([400, 460 - 90, 560, 460], outline=AMBER, width=5)
    d.text((430, 410), "crate top z=1.0", fill=AMBER)
    ball(d, 480, ballb.position[2], 36, CYAN)
    for i, z in enumerate(trail):
        ball(d, 120 + i * 40, z, 12, GREY)
    lines(d, [f"trail z={trail} final ball z={ballb.position[2]:.3f} crate z={crate.position[2]:.3f}"], 500)
    m["metrics"] = {"trail_z": trail, "ball_z": round(ballb.position[2], 4),
                    "crate_z": round(crate.position[2], 4)}
    return save(img, "05_box_ball_no_overlap")


def p06_impulse_wakes(m):
    w = ph.World(); b = w.ball((0, 0, 0.5), radius=0.5, bounciness=0)
    for _ in range(24):
        w.step(1 / 24)
    was = b.sleeping
    b.apply_impulse((0, 0, 5))
    assert was and not b.sleeping and b.velocity[2] == 5.0
    img, d = canvas("06 BODY-BODY: impulse wakes sleeping", "sleeping ball + apply_impulse((0,0,5)) wakes, vz=5")
    ball(d, 280, 0.5, 45, GREY); d.text((215, 360), "sleeping=True vz=0", fill=GREY)
    d.line([380, 380, 560, 380], fill=AMBER, width=5)
    d.polygon([(560, 365), (560, 395), (600, 380)], fill=AMBER)
    d.text((400, 340), "impulse +5z", fill=AMBER)
    ball(d, 700, 1.6, 45, CYAN); d.text((620, 260), "sleeping=False vz=5.0", fill=CYAN)
    lines(d, ["before sleeping=True -> after sleeping=False, velocity z=5.0 exact"], 500)
    m["metrics"] = {"sleeping_before": True, "sleeping_after": False, "vz": 5.0}
    return save(img, "06_impulse_wakes_sleeping")


def particle_points(n_steps=12):
    e = ph.Emitter.sparks(origin=(0, 0, 1), seed=7) if hasattr(ph.Emitter, "sparks") else None
    if e is None:
        e = ph.sparks(origin=(0, 0, 1), seed=7)
    for _ in range(n_steps):
        e.step(1 / 24)
    return [tuple(p["position"]) for p in e.snapshot()]


def p07_instance_on_particles(m):
    pts = particle_points()
    assert len(pts) >= 8, len(pts)
    inst = instance_on_points(PointCloud(pts), variants=TREE, seed=1)
    assert len(inst) == len(pts)
    assert [tuple(i.position) for i in inst] == [tuple(p) for p in pts]
    img, d = canvas("07 PARTICLE INSTANCES: instance on particle points",
                    "sparks snapshot positions -> instance_on_points, 1 instance each")
    for p in pts:
        x, y = 480 + p[0] * 160, 460 - p[2] * 110
        d.polygon([(x, y - 34), (x - 16, y), (x + 16, y)], outline=GREEN, width=3)
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=AMBER)
    lines(d, [f"particles={len(pts)} instances={len(inst)} positions identical=True (amber=particle, green=instance)"], 500)
    m["metrics"] = {"particles": len(pts), "instances": len(inst), "positions_identical": True}
    return save(img, "07_instance_on_particle_points")


def p08_particle_scale(m):
    pts = particle_points()
    cloud = noise_attribute(PointCloud(pts), name="scale", seed=3, scale=1.0, low=0.5, high=2.0)
    scales = cloud.attribute("scale")
    inst = instance_on_points(cloud, variants=TREE, seed=1)
    got = [i.scale[0] for i in inst]
    assert all(abs(g - s) < 1e-9 for g, s in zip(got, scales))
    assert max(scales) - min(scales) > 0.2
    img, d = canvas("08 PARTICLE INSTANCES: particle scale attribute",
                    "noise_attribute scale 0.5..2.0 drives each instance scale")
    for p, s in zip(pts, scales):
        x, y = 480 + p[0] * 160, 460 - p[2] * 110
        r = 8 + s * 14
        d.polygon([(x, y - r * 2), (x - r, y), (x + r, y)], outline=CYAN, width=3)
    lines(d, [f"scale min={min(scales):.3f} max={max(scales):.3f} instance scales match attribute exactly"], 500)
    m["metrics"] = {"scale_min": round(min(scales), 4), "scale_max": round(max(scales), 4),
                    "count": len(scales), "match": True}
    return save(img, "08_particle_scale_attribute")


def p09_realize(m):
    pts = particle_points()
    inst = instance_on_points(PointCloud(pts), variants=TREE, seed=7)
    easy = EasyScene(ground="sage")
    added = inst.add_to_easy(easy)
    scene, _cam = easy.build()
    assert added == 2 * len(pts) and len(scene.objects) == 1 + added
    img, d = canvas("09 PARTICLE INSTANCES: realize instances",
                    "InstanceSet.add_to_easy realizes trunk+canopy per particle")
    for p in pts:
        x, y = 480 + p[0] * 160, 460 - p[2] * 110
        d.rectangle([x - 3, y - 18, x + 3, y], fill=AMBER)
        d.polygon([(x, y - 62), (x - 20, y - 18), (x + 20, y - 18)], outline=GREEN, width=3)
    lines(d, [f"instances={len(pts)} realized parts={added} scene objects={len(scene.objects)} (1 ground + parts)"], 500)
    m["metrics"] = {"instances": len(pts), "realized_parts": added,
                    "scene_objects": len(scene.objects)}
    return save(img, "09_realize_instances")


def p10_wind_centroid(m):
    v = small_vol(wind=(1.5, 0, 0), diffusion=0.0, dissipation=0.0,
                  buoyancy=0.0, turbulence=0.0)
    v.puff((-1, 0, 2), radius=0.6, density=1.0)
    x0 = v.stats().centroid[0]
    for _ in range(24):
        v.step(1 / 24)
    x1 = v.stats().centroid[0]
    assert x1 > x0 + 0.5
    img, d = canvas("10 SMOKE: wind centroid", "wind +x 1.5, puff centroid moves downwind in 1s (12^3)")
    heat(d, v)
    d.line([180, 440, 520, 440], fill=AMBER, width=5)
    d.polygon([(520, 428), (520, 452), (560, 440)], fill=AMBER)
    lines(d, [f"centroid x {x0:.3f} -> {x1:.3f}  delta={x1-x0:.3f} (>0.5)  slice z=mid density"], 500)
    m["metrics"] = {"centroid_x_before": round(x0, 4), "centroid_x_after": round(x1, 4)}
    return save(img, "10_wind_centroid")


def p11_diffusion(m):
    v = small_vol(boundary="closed", diffusion=0.05, dissipation=0.0,
                  buoyancy=0.0, turbulence=0.0)
    v.puff((0, 0, 2), radius=0.5, density=2.0)
    before = v.stats()
    for _ in range(24):
        v.step(1 / 24)
    after = v.stats()
    assert after.max_density < before.max_density
    assert abs(after.total_density - before.total_density) < 0.02
    assert v.sample((1.0, 0, 2)) > 0.0
    img, d = canvas("11 SMOKE: diffusion spreads", "closed box: peak drops, total conserved, spreads outward")
    heat(d, v)
    lines(d, [f"max {before.max_density:.3f}->{after.max_density:.3f} total {before.total_density:.3f}->{after.total_density:.3f} sample@x=1 {v.sample((1.0,0,2)):.4f}"], 500)
    m["metrics"] = {"max_before": round(before.max_density, 4),
                    "max_after": round(after.max_density, 4),
                    "total_before": round(before.total_density, 4),
                    "total_after": round(after.total_density, 4)}
    return save(img, "11_diffusion_spreads")


def p12_cooling(m):
    v = small_vol(diffusion=0.0, dissipation=0.8, cooling=1.5,
                  buoyancy=0.0, turbulence=0.0)
    v.puff((0, 0, 2), radius=1.0, density=1.0, temperature=1200.0)
    peak_d, peak_t = v.stats().max_density, v.stats().max_temperature
    v.step(1.0)
    s = v.stats()
    assert s.max_density < peak_d * 0.6 and v.ambient < s.max_temperature < peak_t
    img, d = canvas("12 SMOKE: cooling decay", "dissipation+cooling 1s: density and temperature decay")
    heat(d, v)
    d.rectangle([620, 140, 620 + int(peak_d * 200), 180], fill=GREY)
    d.rectangle([620, 200, 620 + int(s.max_density * 200), 240], fill=CYAN)
    d.text((620, 110), f"max density {peak_d:.3f} -> {s.max_density:.3f}", fill=WHITE)
    d.rectangle([620, 300, 620 + int(peak_t / 6), 340], fill=GREY)
    d.rectangle([620, 360, 620 + int(s.max_temperature / 6), 400], fill=PINK)
    d.text((620, 270), f"max temp {peak_t:.0f}K -> {s.max_temperature:.0f}K (ambient {v.ambient:.0f}K)", fill=WHITE)
    lines(d, ["both decay in 1 step(1.0), still above ambient - not zeroed"], 500)
    m["metrics"] = {"max_density_before": round(peak_d, 4),
                    "max_density_after": round(s.max_density, 4),
                    "max_temp_before": round(peak_t, 1),
                    "max_temp_after": round(s.max_temperature, 1)}
    return save(img, "12_cooling_decay")


ROWS = [
    ("Rigid body world", "bake frames", "3/6 -> 4/6", "test_bake_frames", p01_bake_frames),
    ("Rigid body world", "deterministic world", "4/6 -> 5/6", "test_deterministic_world", p02_deterministic),
    ("Ball/box bodies", "angular velocity rotates", "3/6 -> 4/6", "test_angular_velocity_rotates", p03_angular),
    ("Ball/box bodies", "drag gravity scale", "4/6 -> 5/6", "test_drag_and_gravity_scale", p04_drag_gravity),
    ("Body-body collision", "box ball no overlap", "2/6 -> 3/6", "test_box_vs_ball_and_box_vs_box_do_not_overlap_forever", p05_box_ball),
    ("Body-body collision", "impulse wakes sleeping", "3/6 -> 4/6", "test_impulse_wakes_sleeping_body", p06_impulse_wakes),
    ("Particle render as instances", "instance on particle points", "0/6 -> 1/6", "test_instance_errors", p07_instance_on_particles),
    ("Particle render as instances", "particle scale attribute", "1/6 -> 2/6", "test_attribute_overrides_variant_scale_rotation_color", p08_particle_scale),
    ("Particle render as instances", "realize instances", "2/6 -> 3/6", "test_realize_into_easy_and_raw_scene", p09_realize),
    ("Smoke simulation", "wind centroid", "2/6 -> 3/6", "test_wind_moves_centroid_downwind", p10_wind_centroid),
    ("Smoke simulation", "diffusion spreads", "3/6 -> 4/6", "test_diffusion_spreads_and_conserves_in_closed_box", p11_diffusion),
    ("Smoke simulation", "cooling decay", "4/6 -> 5/6", "test_dissipation_and_cooling_decay", p12_cooling),
]


def main():
    t0 = time.time()
    PROOF.mkdir(exist_ok=True)
    rows, imgs = [], []
    for parent, sub, tally, test, fn in ROWS:
        m = {"parent": parent, "sub_feature": sub,
             "checklist_status_before": "API+TEST, NO INSPECTED PROOF",
             "parent_tally_if_flipped": tally,
             "named_test": test,
             "wave23_test": "test_wave23_" + sub.replace(" ", "_").replace("-", "_")}
        m["proof_png"] = fn(m)
        rows.append(m)
        imgs.append(Image.open(PROOF / m["proof_png"]).resize((480, 270)))
        print("ok", sub, m["metrics"])
    contact = Image.new("RGB", (480 * 3, 270 * 4), BG)
    for i, im in enumerate(imgs):
        contact.paste(im, ((i % 3) * 480, (i // 3) * 270))
    contact.save(PROOF / "wave23_sim_contact.png")
    report = {
        "wave": "wave23_sim",
        "area": "11 Rigid Body & Particles + 12 Cloth, Soft, Hair, Fluid (remaining)",
        "baseline_breadth": "608/1038",
        "baseline_note": "wave22 checkpoint 608; candidate +12 = 620/1038 if adjudicated",
        "excluded": "wave20/21/22 breadth rows incl. wave21 breadth5 soft/cloth/liquid bake etc.; row names absent from proof/*breadth*.json",
        "rows": rows, "row_count": len(rows), "checks_all_true": True,
        "contact_png": "wave23_sim_contact.png",
        "checklist_final_edited": False,
        "heavy_sim": False,
        "light_note": "<=96 rigid steps, 12^3 volumes <=24 steps, sparks 12 steps",
        "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 2),
    }
    (PROOF / "wave23_sim.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("row_count", "checks_all_true", "seconds", "contact_png")}, indent=1))


if __name__ == "__main__":
    main()
