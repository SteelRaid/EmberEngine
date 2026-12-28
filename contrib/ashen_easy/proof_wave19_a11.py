"""Wave19 A11 proof: rigid joints + stacking + CCD + particles, rendered.

One unseen yard, simulated for real then rendered 1280x720 CPU PBR:
  * 10-crate pyramid + 6-crate tower dropped and island-slept (stacking)
  * crane arm on a hinge motor, crate hanging from a rope joint
  * spring pendulum, slider cart on a rail, hinged door at its limit
  * 140 m/s bullet vs an 8 cm wall -- CCD stops it, sparks burst
  * particle fountain colliding with crates/ground/wall
Baseline = identical scene with CCD off and no particles: the bullet
tunnels through the wall.  Same camera/light both renders.

PREDECLARED BUDGET (written before the first render):
  bodies <= 40, particles <= 600, triangles <= 90000,
  physics wall <= 30 s, each 1280x720 render <= 180 s,
  script <= 480 s, peak RSS <= 1024 MiB

    python3 proof_wave19_a11.py
    -> proof/wave19_a11_hero_720p.png / _baseline_720p.png /
       _contact.png / wave19_a11.json
"""
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy.pbr_raster import (  # noqa: E402
    Camera, DirectionalLight, Environment, Mesh, PBRMaterial, Scene,
    box as pbr_box, cylinder as pbr_cylinder, render,
    sphere as pbr_sphere,
)
from ashen_easy.wave19_a11_physics import (  # noqa: E402
    ParticleSystem, World, hinge, point, rope, slider, spring,
)

PROOF = HERE / "proof"
W, H = 1280, 720
BUDGET = {"declared_before_hero_render": True, "max_bodies": 40,
          "max_particles": 600, "max_triangles": 90_000,
          "physics_s_max": 30.0, "render_s_max_each": 180.0,
          "script_s_max": 480.0, "peak_rss_mib_max": 1024.0,
          "width": W, "height": H}
WALL_X = 4.6


def build_world(ccd=True):
    """Simulate the yard; return (world, refs, particles, events)."""
    w = World(ccd=ccd)
    refs = {"crates": []}
    # stacking: pyramid (left) + tower (back-centre)
    for row, n in enumerate((4, 3, 2, 1)):
        for k in range(n):
            refs["crates"].append(w.box(
                (-4.6 + (k - (n - 1) / 2) * 1.02, 0.6, 0.51 + row * 1.02),
                size=(1, 1, 1), bounciness=0, friction=0.7,
                name=f"pyr{row}_{k}"))
    for i in range(6):
        refs["crates"].append(w.box(
            (-0.9, 2.2, 0.51 + i * 1.02), size=(1, 1, 1),
            bounciness=0, friction=0.6, name=f"tower{i}"))
    # thin CCD wall (right) + its frame posts are static geometry only
    w.add_static_box((WALL_X, -0.6, 2.0), size=(0.08, 3.4, 4.0),
                     name="thin_wall")
    # crane: hinge-motor arm + rope-hung crate
    arm = w.box((1.3, 1.9, 4.4), size=(1.8, 0.18, 0.18), gravity_scale=0,
                name="crane_arm")
    refs["crane"] = hinge(w, arm, pivot=(0.4, 1.9, 4.4), axis=(0, 0, 1),
                          limits=(-50, 10), motor_speed=-14)
    refs["arm"] = arm
    hook = w.box((2.2, 1.9, 2.6), size=(0.8, 0.8, 0.8), bounciness=0,
                 friction=0.6, name="hook_crate")
    refs["hook"] = hook
    refs["rope"] = rope(w, hook, arm, length=1.9, name="crane_rope")
    # spring pendulum (back right)
    bob = w.ball((3.4, 2.4, 2.2), radius=0.34, bounciness=0.2,
                 name="pendulum_bob")
    refs["bob"] = bob
    refs["spring"] = spring(w, bob, anchor=(3.4, 2.4, 4.6), stiffness=26,
                            damping=0.35, rest_length=1.7, name="spring")
    # point pendulum (front left of tower)
    bob2 = w.ball((-2.6, -1.6, 1.8), radius=0.26, name="point_bob")
    refs["bob2"] = bob2
    refs["point"] = point(w, bob2, pivot=(-2.6, -1.6, 3.9), name="point")
    # slider cart on a front rail
    cart = w.box((-3.4, -2.7, 0.45), size=(1.1, 0.8, 0.7), bounciness=0,
                 friction=0.4, name="cart")
    refs["cart"] = cart
    refs["slider"] = slider(w, cart, axis=(1, 0, 0), limits=(0, 5.2),
                            motor_speed=0.85, name="cart_slider")
    # hinged door panel (front right), motorised to its limit
    door = w.box((2.9, -2.9, 1.1), size=(1.5, 0.09, 2.2), gravity_scale=0,
                 name="door")
    refs["door"] = door
    refs["door_hinge"] = hinge(w, door, pivot=(2.15, -2.9, 1.1),
                               axis=(0, 0, 1), limits=(0, 105),
                               motor_speed=38, name="door_hinge")

    events = []
    for _ in range(360):                       # 6 s settle / swing / slide
        events.extend(w.step(1 / 60))

    # bullet: spawned after settling so the freeze-frame catches impact
    bullet = w.ball((0.2, -0.6, 2.6), radius=0.13, velocity=(140, 0, 0),
                    gravity_scale=0, bounciness=0.35, friction=0.1,
                    name="bullet")
    refs["bullet"] = bullet
    refs["bullet_start"] = bullet.position
    for _ in range(3):                         # 0.05 s: hits wall if CCD
        events.extend(w.step(1 / 60))

    particles = None
    if ccd:
        fountain = ParticleSystem.fountain(
            origin=(0.9, -1.5, 0.25), rate=200, seed=11,
            speed=(4.6, 6.2), lifetime=(1.4, 2.4))
        fountain.prewarm(1.6, world=w)
        sparks = ParticleSystem.sparks(
            origin=(WALL_X - 0.25, -0.6, 2.6), rate=0, seed=4,
            direction=(-1, 0, 0.25), spread_degrees=48, speed=(2.5, 6.0),
            lifetime=(0.5, 1.1))
        sparks.burst(130)
        for _ in range(14):
            sparks.step(1 / 60, world=w)
            fountain.step(1 / 60, world=w)
        particles = (fountain, sparks)
    return w, refs, particles, events


# ---------------------------------------------------------------- geometry
class Builder:
    """Collect transformed primitives, merge per material (Z-up)."""

    def __init__(self):
        self.by_mat = {}

    def add(self, mesh, mat_key, matrix, offset):
        pos = mesh.positions @ matrix.T + np.asarray(offset, float)
        nor = mesh.normals @ matrix.T
        slot = self.by_mat.setdefault(mat_key, ([], [], []))
        base = len(slot[0])
        slot[0].extend(pos.tolist())
        slot[1].extend(nor.tolist())
        slot[2].extend([(a + base, b + base, c + base)
                        for a, b, c in mesh.indices])

    def box(self, center, size, mat, yaw_deg=0.0):
        # pbr box is Y-up; local size (sx, height, depth), rotate into
        # Z-up frame local (x, y, z) -> world (x, -z, y) (det +1, so
        # winding/normals stay outward), then yaw about world Z.
        mesh = pbr_box((size[0], size[2], size[1]))
        th = math.radians(yaw_deg)
        swap = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
        yaw = np.array([[math.cos(th), -math.sin(th), 0],
                        [math.sin(th), math.cos(th), 0],
                        [0, 0, 1]], float)
        self.add(mesh, mat, yaw @ swap, center)

    def octa(self, center, radius, mat):
        """8-triangle droplet -- particles stay cheap at 720p."""
        r = radius
        pos = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0],
                        [0, 0, r], [0, 0, -r]], float)
        idx = np.array([(4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0),
                        (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3)])
        nor = pos / r
        self.add(Mesh(pos, nor, idx), mat, np.eye(3), center)

    def sphere(self, center, radius, mat, seg=20, rings=14):
        self.add(pbr_sphere(radius, seg, rings), mat, np.eye(3), center)

    def rod(self, a, b, radius, mat):
        """Cylinder between two Z-up points."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            return
        axis = d / length
        helper = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 \
            else np.array([1.0, 0, 0])
        u = np.cross(axis, helper); u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        # pbr cylinder runs along local Y
        matrix = np.stack([u, axis, v], axis=1)
        self.add(pbr_cylinder(radius, length, 14), mat, matrix,
                 (a + b) / 2)

    def scene(self):
        scene = Scene(env=Environment.procedural_sky(
            sun_dir=(0.45, 0.75, 0.35)))
        scene.light = DirectionalLight(direction=(0.45, 0.75, 0.35),
                                       intensity=4.2)
        scene.ibl_intensity = 1.4
        tris = 0
        for (color, rough, metal, emissive, estr), (pos, nor, idx) in \
                sorted(self.by_mat.items()):
            # Z-up -> Y-up: (x, y, z) -> (x, z, -y)
            p = np.asarray(pos, float)[:, [0, 2, 1]] * [1, 1, -1]
            n = np.asarray(nor, float)[:, [0, 2, 1]] * [1, 1, -1]
            tris += len(idx)
            scene.add(Mesh(p, n, np.asarray(idx, int)),
                      PBRMaterial(color, roughness=rough, metallic=metal,
                                  emissive=emissive,
                                  emissive_strength=estr))
        return scene, tris


WOOD = [("#b07a45", 0.8, 0.0, "#000000", 0.0),
        ("#9c6a3c", 0.85, 0.0, "#000000", 0.0),
        ("#c08a52", 0.8, 0.0, "#000000", 0.0),
        ("#8a5f36", 0.85, 0.0, "#000000", 0.0)]
DARK = ("#4a3421", 0.9, 0.0, "#000000", 0.0)
STEEL = ("#7d8791", 0.35, 0.85, "#000000", 0.0)
STEEL_D = ("#3c434a", 0.45, 0.8, "#000000", 0.0)
CONCRETE = ("#74777d", 0.95, 0.0, "#000000", 0.0)
WALL_MAT = ("#a33f2e", 0.7, 0.1, "#000000", 0.0)
TEAL = ("#1f7a78", 0.5, 0.2, "#000000", 0.0)
ORANGE = ("#d96c26", 0.5, 0.1, "#000000", 0.0)
GOLD = ("#c9a227", 0.3, 0.9, "#000000", 0.0)
WATER = ("#3fa9d9", 0.15, 0.0, "#1b6f9e", 0.55)
SPARK = ("#ffb347", 0.4, 0.0, "#ff8c1a", 2.2)
TRAIL = ("#ffd9a0", 0.4, 0.0, "#ff9d2e", 1.4)


def crate(builder, center, size=1.0, tone=0):
    builder.box(center, (size, size, size), WOOD[tone % len(WOOD)])
    h = size / 2
    bar = 0.09 * size
    for sx in (-1, 1):
        for sy in (-1, 1):
            builder.box((center[0] + sx * (h - bar / 2),
                         center[1] + sy * (h - bar / 2), center[2]),
                        (bar, bar, size), DARK)
    for sz in (-1, 1):
        for sy in (-1, 1):
            builder.box((center[0], center[1] + sy * (h - bar / 2),
                         center[2] + sz * (h - bar / 2)),
                        (size, bar, bar), DARK)


def build_geometry(world, refs, particles):
    b = Builder()
    b.box((0, 0, -0.15), (17, 11, 0.3), CONCRETE)               # ground
    b.box((0, 3.6, 1.6), (17, 0.4, 3.5),
          ("#565d68", 0.95, 0.0, "#000000", 0.0))               # back wall
    for i, body in enumerate(refs["crates"]):
        crate(b, body.position, 1.0, i)
    # thin CCD wall + frame
    b.box((WALL_X, -0.6, 2.0), (0.08, 3.4, 4.0), WALL_MAT)
    for y in (-2.25, 1.05):
        b.box((WALL_X, y, 2.1), (0.22, 0.22, 4.2), STEEL_D)
    b.box((WALL_X, -0.6, 4.12), (0.22, 3.6, 0.22), STEEL_D)
    # crane post, arm, rope, hook crate
    b.rod((0.4, 1.9, 0), (0.4, 1.9, 4.4), 0.14, STEEL_D)
    b.sphere((0.4, 1.9, 4.4), 0.22, GOLD, 16, 12)
    arm = refs["arm"]
    b.rod((0.4, 1.9, 4.4), arm.position, 0.09, STEEL)
    b.rod(arm.position, refs["hook"].position, 0.025, STEEL_D)
    crate(b, refs["hook"].position, 0.8, 2)
    # spring pendulum: post + zigzag spring + bob
    b.rod((3.4, 2.4, 0), (3.4, 2.4, 4.6), 0.09, STEEL_D)
    b.rod((3.4, 2.4, 4.6), (3.4, 1.9, 4.6), 0.07, STEEL_D)
    top = np.array([3.4, 2.4, 4.6])
    bob = np.asarray(refs["bob"].position, float)
    for i in range(9):
        t0, t1 = i / 9, (i + 1) / 9
        off = 0.09 if i % 2 else -0.09
        p0 = top + (bob - top) * t0 + [off, 0, 0]
        p1 = top + (bob - top) * t1 + [-off, 0, 0]
        b.rod(tuple(p0), tuple(p1), 0.022, GOLD)
    b.sphere(refs["bob"].position, 0.34, ORANGE)
    # point pendulum
    b.rod((-2.6, -1.6, 0), (-2.6, -1.6, 3.9), 0.08, STEEL_D)
    b.rod((-2.6, -1.6, 3.9), refs["bob2"].position, 0.02, STEEL_D)
    b.sphere(refs["bob2"].position, 0.26, TEAL)
    # slider rail + cart
    for y in (-3.05, -2.35):
        b.box((-0.8, y, 0.08), (6.4, 0.09, 0.16), STEEL_D)
    cart = refs["cart"].position
    b.box(cart, (1.1, 0.8, 0.7), TEAL)
    b.box((cart[0], cart[1], cart[2] + 0.5), (0.8, 0.6, 0.3), ORANGE)
    for dx in (-0.4, 0.4):
        for dy in (-0.35, 0.35):
            b.sphere((cart[0] + dx, cart[1] + dy, 0.14), 0.14,
                     STEEL_D, 14, 10)
    # door (yaw from hinge angle)
    door = refs["door"]
    b.rod((2.15, -2.9, 0), (2.15, -2.9, 2.3), 0.07, STEEL_D)
    b.box(door.position, (1.5, 0.09, 2.2), ORANGE,
          yaw_deg=refs["door_hinge"].hinge_angle)
    # fountain basin
    b.rod((0.9, -1.5, 0), (0.9, -1.5, 0.25), 0.3, STEEL_D)
    # bullet + trail
    bullet = refs["bullet"]
    b.sphere(bullet.position, 0.13, GOLD, 18, 12)
    start = refs["bullet_start"]
    for i in range(14):
        t = i / 14
        x = start[0] + (bullet.position[0] - start[0]) * t
        b.octa((x, -0.6, 2.6), 0.025 + 0.06 * t, TRAIL)
    # particles
    particle_count = 0
    if particles:
        fountain, sparks = particles
        for p in fountain.particles:
            b.octa(p.position, max(0.04, p.size * 1.25), WATER)
            particle_count += 1
        for p in sparks.particles:
            b.octa(p.position, max(0.03, p.size * 1.8), SPARK)
            particle_count += 1
    return b, particle_count


def render_world(world, refs, particles):
    builder, particle_count = build_geometry(world, refs, particles)
    scene, tris = builder.scene()
    camera = Camera(position=(0.2, 5.4, 13.8), look_at=(-0.4, 2.0, 0),
                    fov_deg=42)
    t0 = time.perf_counter()
    out = render(scene, camera, width=W, height=H, ssr=False, ssao=False, exposure=1.35)
    return out["image"], time.perf_counter() - t0, tris, particle_count


def main():
    started = time.perf_counter()
    PROOF.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    world, refs, particles, events = build_world(ccd=True)
    base_world, base_refs, _, _ = build_world(ccd=False)
    physics_s = time.perf_counter() - t0

    crates = refs["crates"]
    contacts = world._collect_contacts()
    max_pen = max((c.penetration for c in contacts), default=0.0)
    fountain, sparks = particles
    metrics = {
        "bodies": len(world.bodies),
        "crates_sleeping": sum(b.sleeping for b in crates),
        "crates_total": len(crates),
        "pyramid_top_z": round(max(b.position[2] for b in crates[:10]), 3),
        "tower_top_z": round(max(b.position[2] for b in crates[10:]), 3),
        "max_penetration_m": round(max_pen, 4),
        "crane_hinge_deg": round(refs["crane"].hinge_angle, 2),
        "rope_length_m": round(refs["rope"].length, 4),
        "spring_length_m": round(refs["spring"].length, 3),
        "point_length_m": round(refs["point"].length, 4),
        "slider_travel_m": round(refs["slider"].travel, 3),
        "door_hinge_deg": round(refs["door_hinge"].hinge_angle, 2),
        "bullet_x": round(refs["bullet"].position[0], 3),
        "bullet_vx": round(refs["bullet"].velocity[0], 2),
        "baseline_bullet_x": round(base_refs["bullet"].position[0], 3),
        "ccd_hits": world.stats["ccd_hits"],
        "ccd_impact_m_s": round(max((e.impact_speed for e in events
                                     if e.ccd), default=0.0), 1),
        "particle_collisions": fountain.collisions + sparks.collisions,
        "physics_s": round(physics_s, 3),
        "world_stats": world.stats,
    }
    assert metrics["bodies"] <= BUDGET["max_bodies"]
    assert metrics["crates_sleeping"] == metrics["crates_total"], metrics
    assert abs(metrics["pyramid_top_z"] - 3.5) < 0.06, metrics
    assert abs(metrics["tower_top_z"] - 5.5) < 0.06, metrics
    assert metrics["max_penetration_m"] < 0.02, metrics
    assert abs(metrics["rope_length_m"] - 1.9) < 0.02, metrics
    assert abs(metrics["point_length_m"]
               - math.dist((-2.6, -1.6, 1.8), (-2.6, -1.6, 3.9))) < 0.02
    assert metrics["slider_travel_m"] > 4.5, metrics
    assert abs(metrics["door_hinge_deg"] - 105) < 3, metrics
    assert metrics["bullet_x"] < WALL_X and metrics["bullet_vx"] < 0, metrics
    assert metrics["baseline_bullet_x"] > WALL_X + 2, metrics
    assert metrics["ccd_hits"] >= 1 and metrics["ccd_impact_m_s"] > 130
    assert metrics["particle_collisions"] > 500, metrics
    assert physics_s <= BUDGET["physics_s_max"]

    images, renders = {}, {}
    for label, args in (("hero", (world, refs, particles)),
                        ("baseline", (base_world, base_refs, None))):
        image, render_s, tris, pcount = render_world(*args)
        assert render_s <= BUDGET["render_s_max_each"], (label, render_s)
        assert tris <= BUDGET["max_triangles"], (label, tris)
        assert pcount <= BUDGET["max_particles"], pcount
        assert image.shape == (H, W, 3)
        images[label] = image
        renders[label] = {"render_s": round(render_s, 3),
                          "triangles": tris, "particles_rendered": pcount,
                          "mean_rgb": [round(float(image[..., i].mean()), 2)
                                       for i in range(3)]}
        Image.fromarray(image).save(PROOF / f"wave19_a11_{label}_720p.png")

    diff = np.abs(images["hero"].astype(int)
                  - images["baseline"].astype(int))
    changed = float((diff.max(axis=2) > 12).mean())
    assert changed > 0.005, f"hero/baseline barely differ: {changed}"

    contact = Image.new("RGB", (W * 2, H + 28), (18, 18, 22))
    contact.paste(Image.fromarray(images["hero"]), (0, 28))
    contact.paste(Image.fromarray(images["baseline"]), (W, 28))
    draw = ImageDraw.Draw(contact)
    draw.text((12, 8), "A11: CCD ON (bullet stopped, sparks, fountain)",
              fill=(255, 255, 255))
    draw.text((W + 12, 8), "BASELINE: CCD OFF (bullet through wall)",
              fill=(255, 255, 255))
    contact.save(PROOF / "wave19_a11_contact.png")

    script_s = time.perf_counter() - started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert script_s <= BUDGET["script_s_max"]
    assert rss <= BUDGET["peak_rss_mib_max"]
    report = {
        "scene": "crate pyramid+tower island-slept, hinge crane + rope "
                 "crate, spring/point pendulums, slider cart, hinged "
                 "door, 140 m/s bullet vs 8 cm wall (CCD), colliding "
                 "particle fountain + impact sparks; baseline CCD off",
        "budget": BUDGET, "metrics": metrics, "renders": renders,
        "hero_vs_baseline_changed_pixel_fraction": round(changed, 4),
        "script_s": round(script_s, 3), "peak_rss_mib": round(rss, 1),
        "limits": [
            "sphere/AABB collision shapes; rotation visual, no torque "
            "tensor (stacks cannot tip from off-centre loads)",
            "CCD vs dynamic bodies sweeps against substep-start pose",
            "particle-particle is positional repulsion, not SPH",
            "freeze-safe: new wave19_a11_* files only, no shared edits",
        ],
        "files": ["proof/wave19_a11_hero_720p.png",
                  "proof/wave19_a11_baseline_720p.png",
                  "proof/wave19_a11_contact.png"],
    }
    (PROOF / "wave19_a11.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"metrics": metrics, "renders": renders,
                      "changed_fraction": round(changed, 4),
                      "script_s": round(script_s, 2),
                      "peak_rss_mib": round(rss, 1)}, indent=1))
    print("PROOF OK -> proof/wave19_a11.json")


if __name__ == "__main__":
    main()
