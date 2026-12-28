"""Wave21 A09 sub2/3 + A11 sub1/3/4/5/6 proof (new wave21_a09a11* only).

PREDECLARED BUDGET (before first render): heroes 1280x720, each render
<=150 s, tris <=120k/hero, sim 2.4 s motion + CCD, scale 10k bodies +
100k particles x60 steps <=30 s, script <=600 s, peak RSS <=1024 MiB.
A09 hero: constraint/IK-driven close-up; OFF = FK pose, no constraints.
A11 hero: OBB stack/planks, hinge crane+rope, cloth banner on rigid bar,
wind+vortex debris instances (shaded boxes), CCD bullet vs thin wall;
OFF = CCD off (bullet tunnels) + no debris/cloth wind.
Motion: 8 main-render frames 640x360 over 2.4 s contact sheet.
"""
import copy, json, math, os, resource, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy.pbr_raster import (Camera, DirectionalLight, Environment,
    Mesh, PBRMaterial, Scene, box as pbr_box, cylinder as pbr_cyl,
    sphere as pbr_sphere, render)
from ashen_easy.wave21_a09a11 import (a09_evaluate, a09_driver_errors,
    build_a11, step_a11, fire_bullet, scale_bench, rot_euler)
PROOF = HERE / "proof"; W, H = 1280, 720
BUDGET = {"declared_before_hero_render": True, "hero": [W, H],
          "render_s_max_each": 150.0, "tris_max": 120000,
          "scale_s_max": 30.0, "script_s_max": 600.0,
          "peak_rss_mib_max": 1024.0}
SWAP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)

class B:
    def __init__(self): self.by = {}
    def add(self, mesh, mat, matrix, offset):
        pos = mesh.positions @ matrix.T + np.asarray(offset, float)
        nor = mesh.normals @ matrix.T
        slot = self.by.setdefault(mat, ([], [], [])); base = len(slot[0])
        slot[0].extend(pos.tolist()); slot[1].extend(nor.tolist())
        slot[2].extend([(a+base, b+base, c+base) for a, b, c in mesh.indices])
    def box(self, center, size, mat, R=None):
        self.add(pbr_box((size[0], size[2], size[1])), mat,
                 (R if R is not None else np.eye(3)) @ SWAP, center)
    def sphere(self, c, r, mat, seg=24, rings=16):
        self.add(pbr_sphere(r, seg, rings), mat, np.eye(3), c)
    def rod(self, a, b, r, mat, seg=16):
        a, b = np.asarray(a, float), np.asarray(b, float); d = b - a
        L = np.linalg.norm(d)
        if L < 1e-9: return
        ax = d / L; helper = np.array([0, 0, 1.]) if abs(ax[2]) < .9 \
            else np.array([1., 0, 0])
        u = np.cross(ax, helper); u /= np.linalg.norm(u); v = np.cross(ax, u)
        self.add(pbr_cyl(r, L, seg), mat, np.stack([u, ax, v], 1), (a+b)/2)
    def cloth(self, cloth, mat):
        pos = np.array(cloth.positions); faces = np.array(cloth.faces)
        nor = np.zeros_like(pos)
        fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]],
                      pos[faces[:, 2]] - pos[faces[:, 0]])
        for k in range(3): np.add.at(nor, faces[:, k], fn)
        nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
        slot = self.by.setdefault(mat, ([], [], [])); base = len(slot[0])
        slot[0].extend(pos.tolist()); slot[1].extend(nor.tolist())
        slot[2].extend([(a+base, b+base, c+base) for a, b, c in faces])
        slot[2].extend([(a+base, c+base, b+base) for a, b, c in faces])
    def scene(self, sun=(0.5, 0.75, 0.35), dusk=False):
        env = Environment.procedural_sky(
            sun_dir=sun, zenith=(0.05, 0.10, 0.32) if dusk else (0.07, 0.17, 0.45),
            horizon=(0.85, 0.45, 0.25) if dusk else (0.52, 0.60, 0.72))
        sc = Scene(env=env)
        sc.light = DirectionalLight(direction=sun, intensity=4.5)
        sc.ibl_intensity = 1.3; tris = 0
        for (color, rough, metal, emis, estr), (pos, nor, idx) in \
                sorted(self.by.items()):
            p = np.asarray(pos)[:, [0, 2, 1]] * [1, 1, -1]
            n = np.asarray(nor)[:, [0, 2, 1]] * [1, 1, -1]
            tris += len(idx)
            sc.add(Mesh(p, n, np.asarray(idx, int)),
                   PBRMaterial(color, roughness=rough, metallic=metal,
                               emissive=emis, emissive_strength=estr))
        return sc, tris

ARMOR = ("#2e6f8e", .32, .85, "#000000", 0); ARMOR2 = ("#d96c26", .38, .6, "#000000", 0)
DARK = ("#23272e", .5, .8, "#000000", 0); GOLD = ("#c9a227", .28, .95, "#000000", 0)
GLOW = ("#7fe7ff", .2, 0, "#19b8e6", 3.2); GROUND = ("#3d4148", .95, 0, "#000000", 0)
WOOD = [("#b07a45", .8, 0, "#000000", 0), ("#9c6a3c", .85, 0, "#000000", 0),
        ("#c08a52", .8, 0, "#000000", 0)]
TEAL = ("#1f7a78", .45, .3, "#000000", 0); RED = ("#a33f2e", .65, .1, "#000000", 0)
CLOTHM = ("#c23b4e", .85, 0, "#000000", 0)
DEBRIS = [("#d96c26", .5, .2, "#000000", 0), ("#1f7a78", .5, .2, "#000000", 0),
          ("#c9a227", .4, .7, "#000000", 0), ("#8a5f36", .85, 0, "#000000", 0),
          ("#5b7fa6", .45, .5, "#000000", 0)]

def a09_geometry(ev, on=True):
    b = B(); j = ev["joints"]; st = ev["state"]
    b.box((0, 0.8, -0.16), (16, 12, 0.32), GROUND)
    for x in (-3.2, 3.4):                       # backdrop pillars
        b.box((x, 2.6, 2.2), (0.9, 0.9, 4.4), DARK)
        b.box((x, 2.6, 4.55), (1.2, 1.2, 0.3), GOLD)
        b.box((x, 2.12, 2.2), (0.14, 0.06, 3.6), GLOW)
    for k in range(5):
        b.box((-2.4 + k * 1.2, -1.9, 0.02), (0.7, 0.08, 0.04), GLOW)
    # legs / torso from evaluated joints (large in frame)
    for side in "LR":
        b.rod(j[f"thigh.{side}"], j[f"thigh.{side}_tail"], .22, ARMOR)
        b.rod(j[f"shin.{side}"], j[f"shin.{side}_tail"], .16, DARK)
        b.sphere(j[f"thigh.{side}_tail"], .18, GOLD)
        foot = np.array(j[f"foot.{side}_tail"]); b.box(
            (foot[0], foot[1]-0.05, 0.09), (.34, .62, .18), DARK)
    hips, chest = np.array(j["hips"]), np.array(j["chest_tail"])
    b.box(tuple((hips+chest)/2 + [0, 0, 0.28]), (1.12, .66, .72), ARMOR,
          R=rot_euler(0, 0, -14 if on else 0))
    b.box(tuple((hips+chest)/2 - [0, 0, 0.38]), (.72, .5, .62), DARK,
          R=rot_euler(0, 0, -8 if on else 0))
    b.box(tuple(hips + [0, 0, -0.08]), (.86, .56, .34), ARMOR2)
    b.sphere(tuple(chest + [0, -0.34, -0.1]), .20, GLOW)          # core
    b.rod(j["neck"], j["head_tail"], .17, DARK)
    head = np.array(j["head"]); head[2] += 0.18
    yaw = st["Head"]["rotation"][2] if on else 0.0
    b.sphere(tuple(head), .34, ARMOR, 28, 20)
    b.box(tuple(head + [0, 0, 0.30]), (.16, .5, .22), ARMOR2, R=rot_euler(0, 0, yaw))
    visor = head + rot_euler(0, 0, yaw) @ np.array([0, -0.29, 0.05])
    b.box(tuple(visor), (.40, .05, .13), GLOW, R=rot_euler(0, 0, yaw))
    for side in "LR":
        b.sphere(j[f"upper_arm.{side}"], .34, ARMOR2 if side == "L" else ARMOR)
        b.rod(j[f"upper_arm.{side}"], j[f"upper_arm.{side}_tail"], .185, ARMOR)
        b.sphere(j[f"upper_arm.{side}_tail"], .17, GOLD)
        b.rod(j[f"forearm.{side}"], j[f"forearm.{side}_tail"], .16,
              ARMOR2 if side == "L" else DARK)
        b.sphere(j[f"forearm.{side}_tail"], .15, GOLD)
    orb = np.array(st["Orb"]["location"]) if on else np.array([2.6, -0.6, 3.4])
    b.sphere(tuple(orb), .25, GLOW, 32, 22)
    for a in range(6):
        th = a * math.pi / 3
        b.sphere(tuple(orb + .34 * np.array([math.cos(th), 0, math.sin(th)])),
                 .07, GOLD, 14, 10)
    beacon = np.array(st["Beacon"]["location"]) if on else np.array([-2.6, 1.4, 3.6])
    b.sphere(tuple(beacon), .17, GLOW)
    b.rod((beacon[0], beacon[1], 0), tuple(beacon), .035, DARK)
    tether = np.array(st["Tether"]["location"])
    if on: b.rod(tuple(tether), tuple(beacon), .045, GOLD)   # StretchTo visual
    # jetpack ChildOf-style on back
    b.box((0, 0.48, 2.35), (.7, .34, 1.0), ARMOR2)
    for dx in (-0.2, 0.2):
        b.rod((dx, 0.48, 1.9), (dx, 0.48, 1.55), .11, GOLD)
        if on: b.sphere((dx, 0.48, 1.42), .13, GLOW)
    return b

def a11_geometry(w, refs, on=True):
    b = B()
    b.box((0, 0.4, -0.16), (18, 13, 0.32), GROUND)
    b.box((0, 3.9, 2.0), (18, 0.4, 4.4), ("#565d68", .95, 0, "#000000", 0))
    for i, body in enumerate(refs["crates"]):
        b.box(tuple(body.pos), tuple(body.size), WOOD[i % 3], R=body.R)
    wall = refs["wall"]; b.box(tuple(wall.pos), tuple(wall.size), RED, R=wall.R)
    pivot, tip = refs["pivot"], refs.get("arm_tip", refs["pivot"] + [2, 0, 0])
    b.rod((pivot[0], pivot[1], 0), tuple(pivot), .13, DARK)
    b.sphere(tuple(pivot), .24, GOLD); b.rod(tuple(pivot), tuple(tip), .09, ARMOR)
    hook = refs["hook"]; b.rod(tuple(tip), tuple(hook.pos), .03, DARK)
    b.box(tuple(hook.pos), tuple(hook.size), TEAL, R=hook.R)
    panel = refs["panel"]
    b.rod((1.55, -3.0, 0), (1.55, -3.0, 2.55), .07, DARK)
    b.rod((1.55, -3.0, 2.55), tuple(panel.pos), .025, DARK)
    b.box(tuple(panel.pos), tuple(panel.size), ARMOR2, R=panel.R)
    if on:
        b.cloth(refs["cloth"], CLOTHM)
        top = [refs["cloth"].positions[refs["cloth"].index(c, 0)]
               for c in (0, refs["cloth"].cols - 1)]
        b.rod(top[0], top[1], .05, GOLD)
        for x in (top[0][0], top[1][0]): b.rod((x, top[0][1], 0), (x, top[0][1], 4.0), .06, DARK)
        # particle instances: shaded oriented boxes, not dots
        pos, size, rot = refs["debris_pos"], refs["debris_size"], refs["debris_rot"]
        for i in range(len(pos)):
            s = size[i]
            b.box(tuple(pos[i]), (s, s * 0.72, s * 1.25), DEBRIS[i % len(DEBRIS)],
                  R=rot_euler(*rot[i]))
    bullet = refs.get("bullet")
    if bullet is not None:
        b.box(tuple(bullet.pos), tuple(bullet.size), GOLD, R=bullet.R)
        for k in range(10):
            t = k / 10
            b.sphere((-1.2 + (bullet.pos[0] + 1.2) * t, -0.9, 2.6),
                     .025 + .05 * t, ("#ffd9a0", .4, 0, "#ff9d2e", 1.6), 10, 8)
    return b

def render_b(b, cam, w=W, h=H, dusk=False):
    scene, tris = b.scene(dusk=dusk); t0 = time.perf_counter()
    out = render(scene, cam, width=w, height=h, ssr=False, ssao=True,
                 exposure=1.3)
    return out["image"], time.perf_counter() - t0, tris

def snap(w, refs):
    return (copy.deepcopy([ (b.pos.copy(), b.R.copy()) for b in w.bodies]),
            copy.deepcopy(refs["cloth"].positions),
            refs["debris_pos"].copy(), refs["debris_rot"].copy(),
            refs.get("arm_tip", np.zeros(3)).copy())

def main():
    started = time.perf_counter(); PROOF.mkdir(exist_ok=True)
    report = {"budget": BUDGET, "renders": {}}
    # ---- A09
    ev_on = a09_evaluate(use_constraints=True)
    ev_off = a09_evaluate(ik_weight_raw=-1.0, use_constraints=False)
    sweep = {}
    for raw in (-1.0, 0.5, 1.4):
        e = a09_evaluate(ik_weight_raw=raw)
        sweep[str(raw)] = {"ik_weight": e["ik_weight"],
                           "hand": [round(x, 3) for x in e["ik_hand"]],
                           "reached": e["ik_reached"]}
    cam09 = Camera(position=(-2.5, 2.35, 6.7), look_at=(0.25, 1.85, 0), fov_deg=38)
    imgs = {}
    for label, ev, on in (("a09_hero", ev_on, True), ("a09_off", ev_off, False)):
        img, secs, tris = render_b(a09_geometry(ev, on), cam09, dusk=True)
        imgs[label] = img
        Image.fromarray(img).save(PROOF / f"wave21_a09a11_{label}_720p.png")
        report["renders"][label] = {"s": round(secs, 2), "tris": tris,
            "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0)))}
        assert secs <= BUDGET["render_s_max_each"] and tris <= BUDGET["tris_max"]
    diff09 = float((np.abs(imgs["a09_hero"].astype(int)
                    - imgs["a09_off"].astype(int)).max(axis=2) > 12).mean())
    report["a09"] = {"ik_sweep": sweep, "fk_hand": [round(x, 3) for x in ev_on["fk_hand"]],
        "ik_hand": [round(x, 3) for x in ev_on["ik_hand"]],
        "target": ev_on["target"], "glow_clamped": ev_on["glow"],
        "beacon_u_generator": ev_on["beacon_u"],
        "head_track_rotation": [round(x, 2) for x in ev_on["state"]["Head"]["rotation"]],
        "orb_in_hand_err_m": round(float(np.linalg.norm(
            np.array(ev_on["state"]["Orb"]["location"]) - np.array(ev_on["ik_hand"]))), 4),
        "tether_stretch_scale_y": round(ev_on["state"]["Tether"]["scale"][1], 3),
        "constraints": ev_on["constraint_names"],
        "driver_errors": a09_driver_errors(),
        "hero_vs_off_changed_fraction": round(diff09, 4)}
    if os.environ.get("WAVE21_A09_ONLY"):
        old = json.loads((PROOF / "wave21_a09a11.json").read_text()) \
            if (PROOF / "wave21_a09a11.json").exists() else {}
        old["a09"] = report["a09"]; old.setdefault("renders", {}).update(report["renders"])
        old["budget"] = BUDGET
        (PROOF / "wave21_a09a11.json").write_text(json.dumps(old, indent=1))
        print(json.dumps(report, indent=1)); return
    # ---- A11 sim with motion snapshots (2.4 s), then CCD shot
    w, refs = build_a11(ccd=True); snaps = []; max_speed = 0.0
    cloth0 = np.mean(refs["cloth"].positions, axis=0)
    for i in range(144):
        step_a11(w, refs, 1/60, i/60)
        max_speed = max(max_speed, max(float(np.linalg.norm(b.vel))
                                       for b in w.bodies if not b.static))
        if i == 84: w.max_pen = 0.0   # settled-window penetration
        if i % 18 == 17: snaps.append(snap(w, refs))
    bullet = fire_bullet(w, refs)
    for i in range(6): step_a11(w, refs, 1/60, 2.4 + i/60)
    w_off, refs_off = build_a11(ccd=False)
    for i in range(144): step_a11(w_off, refs_off, 1/60, i/60)
    w_off.substeps = 1   # discrete baseline: 2 m/step tunnels the 8 cm wall
    bullet_off = fire_bullet(w_off, refs_off)
    for i in range(6): step_a11(w_off, refs_off, 1/60, 2.4 + i/60)
    cam11 = Camera(position=(0.1, 3.4, 13.5), look_at=(-0.2, 1.9, 0), fov_deg=42)
    for label, ww, rr, on in (("a11_hero", w, refs, True),
                              ("a11_off", w_off, refs_off, False)):
        img, secs, tris = render_b(a11_geometry(ww, rr, on), cam11)
        imgs[label] = img
        Image.fromarray(img).save(PROOF / f"wave21_a09a11_{label}_720p.png")
        report["renders"][label] = {"s": round(secs, 2), "tris": tris,
            "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0)))}
        assert secs <= BUDGET["render_s_max_each"] and tris <= BUDGET["tris_max"]
    # motion contact: restore snapshots, render 640x360 main path
    frames = []
    saved = snap(w, refs)
    for bodies, cloth_pos, dpos, drot, tip in snaps:
        for b, (p, R) in zip(w.bodies, bodies): b.pos, b.R = p, R
        refs["cloth"].positions = cloth_pos
        refs["debris_pos"], refs["debris_rot"] = dpos, drot
        refs["arm_tip"] = tip; refs["bullet"] = None
        img, secs, _ = render_b(a11_geometry(w, refs, True), cam11, 640, 360)
        frames.append(img)
    contact = Image.new("RGB", (640 * 4, 360 * 2 + 24), (16, 16, 20))
    for i, f in enumerate(frames):
        contact.paste(Image.fromarray(f), ((i % 4) * 640, 24 + (i // 4) * 360))
    ImageDraw.Draw(contact).text((10, 6),
        "A11 motion 2.4s: OBB stack/cloth/debris/crane, 8 main-render frames",
        fill=(255, 255, 255))
    contact.save(PROOF / "wave21_a09a11_motion_contact.png")
    scale = scale_bench()
    cloth1 = np.mean(refs["cloth"].positions, axis=0)
    report["a11"] = {
        "bodies": len(w.bodies), "contacts": w.contacts,
        "max_penetration_settled_m": round(w.max_pen, 4),
        "stack_top_z": round(max(b.pos[2] for b in refs["crates"]), 3),
        "crane_deg": round(refs["crane_deg"], 2),
        "rope_len_m": round(refs["rope_len"], 3),
        "bullet_pos": [round(x, 3) for x in bullet.pos],
        "bullet_vel": [round(x, 2) for x in bullet.vel],
        "ccd_hits": w.ccd_hits,
        "bullet_off_pos": [round(x, 3) for x in bullet_off.pos],
        "debris_instances": int(len(refs["debris_pos"])),
        "debris_size_m": [round(float(refs["debris_size"].min()), 3),
                          round(float(refs["debris_size"].max()), 3)],
        "cloth_centre_moved_m": round(float(np.linalg.norm(cloth1 - cloth0)), 3),
        "cloth_bounds": [[round(x, 2) for x in row]
                         for row in refs["cloth"].bounds()],
        "panel_pos": [round(x, 3) for x in refs["panel"].pos],
        "motion_frames": len(frames), "motion_duration_s": 2.4,
        "motion_max_body_speed": round(max_speed, 3),
        "scale": scale,
        "hero_vs_off_changed_fraction": round(float(
            (np.abs(imgs["a11_hero"].astype(int)
                    - imgs["a11_off"].astype(int)).max(axis=2) > 12).mean()), 4)}
    assert scale["bodies_s"] + scale["particles_s"] <= BUDGET["scale_s_max"]
    report["script_s"] = round(time.perf_counter() - started, 2)
    report["peak_rss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    report["limits"] = [
        "pair contact = penetrating-corner manifold (not full clipping); stack is yawed OBB",
        "scale-bench neighbour repulsion is sphere-proxy on spatial hash; "
        "hero bodies are full 15-axis SAT OBB",
        "cloth one-way coupled (rigid bar drives pins)",
        "hero figure is stylised armour primitives, large in frame"]
    (PROOF / "wave21_a09a11.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))

if __name__ == "__main__":
    main()
