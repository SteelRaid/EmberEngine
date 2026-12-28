"""Liquid depth proof: APIC, viscosity, surface tension, moving
obstacle, outflow, reseed, state resume, disk cache, SDF surface,
bubbles -- measured, rendered, written to proof/liquid_depth.*.
Run: python proof_liquid_depth.py
"""
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from liquid import Liquid, dam_break, drop, load_cache_frame
from liquid_surface import FoamSpray, surface_mesh

HERE = Path(__file__).parent
PROOF = HERE / "proof"
DAM = dict(size=(1.2, 0.6, 0.9), resolution=(24, 12, 18))


def droplet(method, gamma):
    sim = Liquid(method=method, size=(1.2, 1.2, 1.2),
                 resolution=(24, 24, 24), gravity=(0, 0, 0),
                 surface_tension=gamma)
    sim.fill_box((0.25, 0.45, 0.45), (0.95, 0.75, 0.75), spacing=0.04)
    p = sim._pos
    keep = ((p[:, 0] - 0.6) / 0.35) ** 2 \
        + ((p[:, 1] - 0.6) / 0.15) ** 2 \
        + ((p[:, 2] - 0.6) / 0.15) ** 2 <= 1
    sim._pos, sim._vel, sim._affine = p[keep], sim._vel[keep], \
        sim._affine[keep]
    return sim


def aspect(sim):
    ext = sim._pos.max(axis=0) - sim._pos.min(axis=0)
    return float(ext[0] / ext[1])


def panel(draw, box, title, xrange, zrange):
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline=(70, 80, 95), width=2)
    draw.text((x0 + 10, y0 + 8), title, fill=(230, 238, 248))

    def project(points):
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(pts):
            return pts.reshape(0, 2)
        u = x0 + (pts[:, 0] - xrange[0]) \
            / (xrange[1] - xrange[0]) * (x1 - x0)
        v = y1 - (pts[:, 2] - zrange[0]) \
            / (zrange[1] - zrange[0]) * (y1 - y0)
        return np.stack([u, v], axis=1)
    return project


def dots(draw, uv, colour, radius=2):
    for u, v in uv:
        draw.ellipse([u - radius, v - radius, u + radius, v + radius],
                     fill=colour)


def main():
    PROOF.mkdir(exist_ok=True)
    t_start = time.time()
    out = {}

    # --- APIC vs PIC vs FLIP dam break
    transfers = {}
    apic_sim = apic_foam = None
    snapshots = {}
    for transfer in ("pic", "flip", "apic"):
        sim = dam_break(transfer=transfer, **DAM)
        foam = FoamSpray()
        for frame in range(24):
            sim.step(1 / 24)
            if transfer == "apic":
                foam.spawn_from(sim, 1 / 24)
                foam.step(1 / 24, sim)
                if frame in (11, 23):
                    snapshots[frame] = (
                        sim._pos.copy(), foam.positions("foam"),
                        foam.positions("spray"),
                        foam.positions("bubble"))
        s = sim.stats()
        transfers[transfer] = {
            "kinetic_energy": s.kinetic_energy,
            "max_speed": s.max_speed,
            "centroid": list(s.centroid),
            "divergence_rms": s.divergence_rms}
        if transfer == "apic":
            apic_sim, apic_foam = sim, foam
    out["transfers_1s"] = transfers
    out["apic_secondaries"] = apic_foam.stats()
    mesh = surface_mesh(apic_sim, method="sdf", taubin=3,
                        velocities=True)
    out["apic_sdf_surface"] = mesh.stats()
    out["apic_density_surface"] = surface_mesh(
        apic_sim, method="density").stats()
    out["apic_particle_volume"] = len(apic_sim) \
        * apic_sim._spacing ** 3
    mesh.save_obj(PROOF / "liquid_depth_surface.obj")
    mesh.save_ply(PROOF / "liquid_depth_surface.ply")
    apic_foam.save_ply(PROOF / "liquid_depth_secondaries.ply")
    print("transfers", transfers)
    print("secondaries", apic_foam.stats(), "mesh", mesh.stats())

    # --- viscosity sweep
    viscosity = {}
    viscosity_pts = {}
    for nu in (0.0, 0.02, 0.1):
        sim = dam_break(transfer="pic", flip_viscosity=nu, **DAM)
        for _ in range(8):
            sim.step(1 / 24)
        viscosity[str(nu)] = {
            "front_x": sim.stats().bbox_max[0],
            "kinetic_energy": sim.stats().kinetic_energy}
        viscosity_pts[nu] = sim._pos.copy()
    out["flip_viscosity_frame8"] = viscosity
    print("viscosity", viscosity)

    # --- surface tension droplets
    tension = {}
    droplet_before = droplet_after = None
    for method, gamma in (("sph", 0.0), ("sph", 0.5),
                          ("flip", 0.072)):
        sim = droplet(method, gamma)
        a0 = aspect(sim)
        if method == "sph" and gamma:
            droplet_before = sim._pos.copy()
        for _ in range(24):
            sim.step(1 / 24)
        tension[f"{method}_gamma{gamma}"] = {
            "aspect_before": a0, "aspect_after": aspect(sim),
            "max_speed": sim.stats().max_speed,
            "centroid": list(sim.stats().centroid)}
        if method == "sph" and gamma:
            droplet_after = sim._pos.copy()
    out["surface_tension_droplet_1s"] = tension
    print("tension", tension)

    # --- moving obstacle + outflow + reseed
    paddle = Liquid(size=(1.2, 0.6, 0.6), resolution=(24, 12, 12))
    paddle.fill_box((0.05, 0.05, 0.02), (1.15, 0.55, 0.3))
    paddle.add_obstacle((0.1, 0.0, 0.0), (0.2, 0.6, 0.6),
                        velocity=(0.5, 0, 0))
    centroid0 = paddle.stats().centroid
    for _ in range(24):
        paddle.step(1 / 24)
    out["moving_obstacle"] = {
        "obstacle_final": [list(paddle.obstacles[0][0]),
                           list(paddle.obstacles[0][1])],
        "centroid_before": list(centroid0),
        "centroid_after": list(paddle.stats().centroid)}
    drain = dam_break(**DAM)
    drain.add_outflow((1.0, 0, 0), (1.2, 0.6, 0.9))
    n0 = len(drain)
    for _ in range(24):
        drain.step(1 / 24)
    out["outflow"] = {"particles_before": n0,
                      "particles_after": len(drain),
                      "removed": drain.stats().removed_particles}
    reseed_sim = dam_break(**DAM)
    for _ in range(12):
        reseed_sim.step(1 / 24)
    before = len(reseed_sim)
    added, removed = reseed_sim.reseed()
    out["reseed"] = {"before": before, "added": added,
                     "removed": removed, "after": len(reseed_sim)}
    print(out["moving_obstacle"], out["outflow"], out["reseed"])

    # --- state resume + disk cache
    def make():
        sim = dam_break(transfer="apic", surface_tension=0.1, **DAM)
        sim.add_obstacle((0.8, 0, 0), (0.9, 0.6, 0.4),
                         velocity=(0.1, 0, 0))
        sim.add_emitter((0.1, 0.2, 0.8), (0.3, 0.4, 0.88), rate=300)
        return sim
    a = make()
    for _ in range(4):
        a.step(1 / 24)
    with tempfile.TemporaryDirectory() as tmp:
        a.save_state(Path(tmp) / "state.npz")
        b = Liquid.load_state(Path(tmp) / "state.npz")
        for _ in range(4):
            a.step(1 / 24)
            b.step(1 / 24)
        out["state_resume"] = {
            "max_position_diff": float(np.abs(a._pos - b._pos).max()),
            "particles": len(a), "time": a.time}
        cache_sim = dam_break(**DAM)
        manifest = cache_sim.bake_to_cache(
            Path(tmp) / "cache", 0.25, fps=12, surface=True,
            surface_method="sdf")
        frame = load_cache_frame(Path(tmp) / "cache", 3)
        out["disk_cache"] = {
            "frames": len(manifest["frames"]),
            "all_surfaces_watertight": all(
                e["surface_watertight"] for e in manifest["frames"]),
            "frame3_time": frame["time"],
            "frame3_particles": len(frame["positions"])}
    print(out["state_resume"], out["disk_cache"])

    # --- SDF sphere ground truth + curvature
    sphere = Liquid(size=(1.2, 1.2, 1.2), resolution=(24, 24, 24),
                    gravity=(0, 0, 0))
    sphere.fill_sphere((0.6, 0.6, 0.6), 0.35, spacing=0.04,
                       velocity=(1, 0, 0))
    exact = 4 / 3 * math.pi * 0.35 ** 3
    sdf_mesh = surface_mesh(sphere, method="sdf", velocities=True)
    density_mesh = surface_mesh(sphere, method="density")
    out["sdf_sphere"] = {
        "exact_volume": exact,
        "sdf_volume": sdf_mesh.volume(),
        "sdf_volume_error_pct":
            100 * (sdf_mesh.volume() - exact) / exact,
        "density_volume_error_pct":
            100 * (density_mesh.volume() - exact) / exact,
        "watertight": sdf_mesh.is_watertight(),
        "mean_curvature": float(np.mean(sdf_mesh.curvature())),
        "mean_vertex_speed":
            sdf_mesh.stats()["mean_vertex_speed"]}
    print("sdf sphere", out["sdf_sphere"])

    # --- bubbles in a drop
    drop_sim = drop(size=(1.0, 1.0, 1.0), resolution=(20, 20, 20))
    drop_foam = FoamSpray()
    for _ in range(36):
        drop_sim.step(1 / 24)
        drop_foam.spawn_from(drop_sim, 1 / 24)
        drop_foam.step(1 / 24, drop_sim)
    out["drop_secondaries_1p5s"] = drop_foam.stats()
    print("drop secondaries", drop_foam.stats())

    out["limits"] = [
        "APIC/viscosity/tension/moving obstacles run the Python "
        "solver (Rust core is plain FLIP/SPH); same API, slower",
        "surface tension is Akinci cohesion, not a curvature "
        "pressure-jump solve; pure FLIP at gamma >> 0.1 breaks "
        "droplets up, PIC/APIC stay stable",
        "SDF surface is reconstructed at export, not an advected "
        "narrow-band level set (thin sheets read low volume: "
        "SDF 0.082 vs particle 0.134 m3 on the APIC dam, density "
        "mesh closer there); curvature is a cotan estimate, "
        "noisy on the scalloped SDF mesh",
        "obstacles are kinematic one-way (no two-way rigid "
        "coupling); foam/bubbles are points, not a volume mesh",
    ]
    out["wall_seconds"] = time.time() - t_start
    (PROOF / "liquid_depth.json").write_text(
        json.dumps(out, indent=2, default=str))

    # --- contact sheet
    img = Image.new("RGB", (1600, 1020), (13, 18, 28))
    draw = ImageDraw.Draw(img)
    draw.text((16, 10), "Ashen liquid depth: APIC dam + foam/spray/"
              "bubbles, viscosity, surface tension, paddle, SDF",
              fill=(240, 246, 255))
    boxes = [(16, 40, 530, 520), (545, 40, 1059, 520),
             (1074, 40, 1584, 520), (16, 535, 530, 1005),
             (545, 535, 1059, 1005), (1074, 535, 1584, 1005)]
    for idx, frame in enumerate((11, 23)):
        pos, foam_p, spray_p, bubble_p = snapshots[frame]
        proj = panel(draw, boxes[idx],
                     f"APIC dam t={(frame + 1) / 24:.2f}s "
                     f"(foam white, spray cyan, bubble magenta)",
                     (0, 1.2), (0, 0.9))
        dots(draw, proj(pos), (64, 140, 255), 2)
        dots(draw, proj(bubble_p), (255, 64, 200), 3)
        dots(draw, proj(foam_p), (245, 248, 255), 2)
        dots(draw, proj(spray_p), (64, 230, 255), 3)
    proj = panel(draw, boxes[2], "SDF surface wireframe (APIC t=1s)",
                 (0, 1.2), (0, 0.9))
    verts = proj(mesh.vertices)
    for a, b, c in mesh.faces[::3]:
        draw.line([tuple(verts[a]), tuple(verts[b]),
                   tuple(verts[c]), tuple(verts[a])],
                  fill=(90, 180, 255), width=1)
    proj = panel(draw, boxes[3],
                 "SPH droplet surface tension: grey before, "
                 "blue after 1s", (0.1, 1.1), (0.1, 1.1))
    dots(draw, proj(droplet_before), (120, 130, 145), 2)
    dots(draw, proj(droplet_after), (64, 160, 255), 2)
    proj = panel(draw, boxes[4],
                 "FLIP viscosity frame 8: nu=0 blue, 0.02 teal, "
                 "0.1 orange", (0, 1.2), (0, 0.9))
    for nu, colour in ((0.0, (64, 140, 255)), (0.02, (64, 220, 200)),
                       (0.1, (255, 150, 64))):
        dots(draw, proj(viscosity_pts[nu][::3]), colour, 2)
    proj = panel(draw, boxes[5],
                 "moving paddle obstacle pushed pool (t=1s)",
                 (0, 1.2), (0, 0.6))
    dots(draw, proj(paddle._pos), (64, 160, 255), 2)
    lo, hi = paddle.obstacles[0]
    corners = proj([(lo[0], 0, lo[2]), (hi[0], 0, hi[2])])
    draw.rectangle([corners[0][0], corners[1][1],
                    corners[1][0], corners[0][1]],
                   outline=(255, 90, 90), width=3)
    img.save(PROOF / "liquid_depth.png")
    print(f"wrote proof/liquid_depth.json/png/obj/ply "
          f"in {out['wall_seconds']:.1f}s")


if __name__ == "__main__":
    main()
