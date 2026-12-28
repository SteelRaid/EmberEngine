"""Wave16 A12 hero: 10k-vert cape on an animated rigged character.

A crimson striped cape (101x101 = 10,201 particles, 60,198 XPBD
constraints, self-collision on) pinned to the shoulders of the wave16
rigged humanoid walking briskly in place (locomotion NLA, speed 1.5),
streaming in wind, colliding with 11 animated bone capsules
(torso/head/arms/legs) interpolated per substep in the dedicated Rust
core (wave16_a12cloth_rust).  Rendered through pbr_raster (GGX + IBL +
shadow map + SSAO + SSR + bloom + ACES) at 1280x720, character and
cape sharing one camera/sun/tonemap.  Contact sheet = diagnostic
painter renders of the simulated snapshots (labelled as such; the
hero is the PBR frame).

PREDECLARED BUDGET (declared here before the run; JSON reports
pass/fail against exactly these numbers):
    resolution      1280x720                 wall time   <= 300 s
    peak RSS        <= 1024 MiB              cloth verts >= 10000
    sim time        >= 2.5 s (3.0 s run)     mean strain <= 0.03
    max strain      <= 0.60 (after wind ramp, t >= 0.5 s)
    residual penetration <= 0.001 m          pin anchor error <= 1e-6 m
    cape coverage   >= 4% of hero pixels     unique colours >= 8000
    hem travel      >= 0.15 m range (flap)   body contacts > 0

Honest limits: capsule colliders are round approximations of the
skinned tubes (cape floats a few cm off the back centreline);
self-collision is thickness push-apart; one-way coupling (cape does
not push the character); wind ramps in over the first 0.5 s (counted
in the 3.0 s); character walks in place, wind supplies the streaming.

Run:  python3 proof_wave16_a12cloth_hero.py            (full proof)
      python3 proof_wave16_a12cloth_hero.py --preview  (small, /tmp)
Out:  proof/wave16_a12cloth_hero.png, proof/wave16_a12cloth_contact.png,
      proof/wave16_a12cloth_hero.json
"""
from __future__ import annotations

import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

try:
    from .pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                             PBRMaterial, PointLight, Scene, box, cylinder,
                             plane, render, save_png)
    from .wave16_a12cloth_character import cape_on_character, rust_status
except ImportError:
    from pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                            PBRMaterial, PointLight, Scene, box, cylinder,
                            plane, render, save_png)
    from wave16_a12cloth_character import cape_on_character, rust_status

BUDGET = {
    "width": 1280, "height": 720, "max_wall_s": 300.0,
    "max_peak_rss_mib": 1024.0, "min_cloth_verts": 10000,
    "min_sim_s": 2.5, "max_mean_strain": 0.03, "max_max_strain": 0.60,
    "max_residual_penetration_m": 0.001, "max_pin_anchor_error_m": 1e-6,
    "min_cape_coverage_frac": 0.04, "min_unique_colours": 8000,
    "min_hem_travel_m": 0.15,
}
SUN_YUP = (-0.50, 0.80, 0.45)          # toward the light, Y-up raster
CAPE_COLOURS = ["#7e1a28", "#9c2434", "#7e1a28", "#9c2434", "#7e1a28"]
HEM_COLOUR = "#e6d7b8"
PART_MATERIALS = {
    "skin": ("#c68863", 0.55), "shirt": ("#14666b", 0.8),
    "pants": ("#26324a", 0.85), "shoes": ("#e8e4da", 0.6),
    "hair": ("#241a14", 0.7), "eyes": ("#14100c", 0.3),
    "mouth": ("#8a4a3a", 0.6),
}


def zup_to_yup(points):
    """(x, y, z) Z-up -> (x, z, -y) Y-up.  Proper rotation, det +1."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_scene(hero, t, positions=None):
    scene = Scene(
        env=Environment.procedural_sky(
            sun_dir=SUN_YUP, ground=(0.26, 0.25, 0.23),
            horizon=(0.42, 0.50, 0.64)),
        light=DirectionalLight(direction=SUN_YUP, intensity=3.2),
        ibl_intensity=0.9)
    scene.point_lights.append(PointLight(position=(2.8, 2.2, 2.6),
                                         color=(1.0, 0.85, 0.7),
                                         intensity=6.0))
    stone = PBRMaterial("#7d7668", roughness=0.9)
    dark_stone = PBRMaterial("#4c463e", roughness=0.85)
    scene.add(plane(60), PBRMaterial("#5d594f", roughness=0.95))
    # Plaza disc + steps + colonnade behind the character (-Z in Y-up,
    # the way he faces); cape streams toward the camera (+Z).
    scene.add(cylinder(radius=2.7, height=0.06, segments=48), stone,
              position=(0, 0.03, 0))
    for i, (z, hgt) in enumerate(((-2.3, 0.14), (-2.75, 0.28),
                                  (-3.2, 0.42))):
        scene.add(box(size=(6.4, hgt, 0.5)), stone if i % 2 else dark_stone,
                  position=(0, hgt / 2, z))
    for x in (-2.4, -0.8, 0.8, 2.4):
        scene.add(box(size=(0.42, 2.6, 0.42)), stone,
                  position=(x, 0.42 + 1.3, -3.6))
        scene.add(box(size=(0.62, 0.22, 0.62)), dark_stone,
                  position=(x, 0.42 + 2.6 + 0.11, -3.6))
    scene.add(box(size=(6.2, 0.4, 0.55)), dark_stone,
              position=(0, 0.42 + 2.6 + 0.42, -3.6))
    bronze = PBRMaterial("#5a4632", roughness=0.38, metallic=0.85)
    flame = PBRMaterial("#3a2410", roughness=0.6, emissive="#ff7a26",
                        emissive_strength=2.2)
    for x in (-1.7, 1.7):                    # braziers flanking the steps
        scene.add(cylinder(radius=0.16, height=0.75, segments=20), bronze,
                  position=(x, 0.55, -2.05))
        scene.add(cylinder(radius=0.30, height=0.16, segments=20), bronze,
                  position=(x, 0.98, -2.05))
        scene.add(cylinder(radius=0.20, height=0.10, segments=20), flame,
                  position=(x, 1.10, -2.05))
    for x in (-3.1, 3.1):                     # low side walls
        scene.add(box(size=(0.35, 0.7, 5.5)), stone, position=(x, 0.35, -0.6))

    # Character: skinned parts, expanded triangles from the rig module.
    for part, (pos, normals) in hero.character.posed_meshes(t).items():
        colour, rough = PART_MATERIALS[part]
        idx = np.arange(len(pos)).reshape(-1, 3)
        scene.add(Mesh(zup_to_yup(pos), zup_to_yup(normals), idx),
                  PBRMaterial(colour, roughness=rough))

    # Cape: one mesh per stripe band + hem, double-sided, smooth normals.
    if positions is not None:
        saved = hero.positions
        hero.positions = positions
        pos, normals, _ = hero.mesh_data()
        hero.positions = saved
    else:
        pos, normals, _ = hero.mesh_data()
    pos_yup, nor_yup = zup_to_yup(pos), zup_to_yup(normals)
    for (name, faces), colour in zip(hero.stripe_faces(bands=5, hem_rows=6),
                                     CAPE_COLOURS + [HEM_COLOUR]):
        scene.add(Mesh(pos_yup, nor_yup, faces),
                  PBRMaterial(colour, roughness=0.85))
    return scene


def contact_sheet(hero, snapshots, path):
    """Diagnostic painter renders (side view) of simulated snapshots."""
    from PIL import Image, ImageDraw
    panel_w, panel_h = 480, 360
    sheet = Image.new("RGB", (panel_w * 2, panel_h * 2), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    # Side view: screen x = world Y (forward +), screen y = world Z.
    def project(p, ox, oy):
        return (ox + panel_w * 0.54 + p[1] * 150.0,
                oy + panel_h * 0.92 - p[2] * 150.0)
    cols, rows = hero.cols, hero.rows
    for k, (t, positions) in enumerate(snapshots):
        ox, oy = (k % 2) * panel_w, (k // 2) * panel_h
        grid = positions.reshape(rows, cols, 3)
        # Cape triangles, coarse (every 2nd cell), depth = world X.
        tris = []
        for r in range(0, rows - 2, 2):
            for c in range(0, cols - 2, 2):
                quad = [grid[r, c], grid[r, c + 2], grid[r + 2, c + 2],
                        grid[r + 2, c]]
                shade = 120 + int(90 * abs(math.sin(c / cols * 3.1)))
                tris.append((float(np.mean([q[0] for q in quad])),
                             quad, (shade, 36, 48)))
        for _, quad, colour in sorted(tris, key=lambda v: v[0]):
            draw.polygon([project(q, ox, oy) for q in quad], fill=colour)
        # Character capsules as thick lines.
        for cap in hero.character.capsules(t):
            pa, pb = project(cap["a"], ox, oy), project(cap["b"], ox, oy)
            wdt = max(3, int(cap["radius"] * 150))
            draw.line([pa, pb], fill=(210, 190, 170), width=wdt)
            for pc in (pa, pb):
                draw.ellipse([pc[0] - wdt / 2, pc[1] - wdt / 2,
                              pc[0] + wdt / 2, pc[1] + wdt / 2],
                             fill=(210, 190, 170))
        draw.text((ox + 12, oy + 10), f"t = {t:.1f} s  (diagnostic side view)",
                  fill=(235, 235, 235))
    sheet.save(path)
    return path


def run(preview=False):
    t_start = time.time()
    timings = {}
    if preview:
        cols, duration, width, height = 61, 2.0, 640, 360
    else:
        cols, duration, width, height = 101, 3.0, 1280, 720
    hero = cape_on_character(cols=cols, rows=cols, speed=1.5,
                             wind=(0.35, -3.2, 0.25), wind_strength=1.6,
                             substeps=20, iterations=3)
    print(f"backend={hero.backend} rust={rust_status()} "
          f"verts={hero.particle_count} constraints={hero.constraint_counts()}",
          flush=True)

    t = time.time()
    frames = hero.bake(duration=duration, fps=30,
                       snapshot_times=[0.0, duration / 3, 2 * duration / 3,
                                       duration])
    timings["sim_bake_s"] = time.time() - t
    snapshots = [(f["time"], f["positions"]) for f in frames
                 if "positions" in f]
    diags = [f["diagnostics"] for f in frames]
    settled = [d for d in diags if d["time"] >= 0.5]
    stats = [f["stats"] for f in frames if f["stats"]]
    hem = np.array([d["hem_centre"] for d in diags])
    # Character joint travel over the take (animation really happened).
    foot = np.array([hero.character.joints(f["time"])["shin.L"][1]
                     for f in frames])
    hand = np.array([hero.character.joints(f["time"])["forearm.L"][1]
                     for f in frames])

    # Hero frame = snapshot with the most lifted/streaming hem
    # (a real simulated frame; character posed at the same time).
    def hem_score(item):
        t_snap, pos_snap = item
        hem = pos_snap[-hero.cols:].mean(axis=0)
        return float(hem[2] - hem[1]) if t_snap >= 0.5 else -1e9
    hero_t, hero_pos = max(snapshots, key=hem_score)
    camera = Camera(position=(-3.05, 1.78, 2.0),
                    look_at=(0.05, 0.95, -0.15), fov_deg=40.0)
    t = time.time()
    out = render(build_scene(hero, hero_t, hero_pos), camera, width=width,
                 height=height, exposure=1.05, ssao_strength=0.55,
                 fog_density=0.008)
    timings["pbr_render_s"] = time.time() - t
    image = out["image"]
    albedo = out["passes"]["albedo"]
    cape_albedos = [PBRMaterial(c).albedo
                    for c in set(CAPE_COLOURS + [HEM_COLOUR])]
    cape_mask = np.zeros(albedo.shape[:2], dtype=bool)
    for alb in cape_albedos:
        cape_mask |= np.linalg.norm(albedo - alb, axis=-1) < 0.02
    cape_frac = float(cape_mask.mean())
    unique = int(len(np.unique(image.reshape(-1, 3), axis=0)))
    clipped = float((image >= 254).all(axis=-1).mean())

    out_dir = Path("/tmp") if preview else Path(__file__).parent / "proof"
    out_dir.mkdir(exist_ok=True)
    prefix = "wave16_a12cloth_preview" if preview else "wave16_a12cloth"
    hero_png = out_dir / f"{prefix}_hero.png"
    contact_png = out_dir / f"{prefix}_contact.png"
    save_png(image, hero_png)
    t = time.time()
    contact_sheet(hero, snapshots, contact_png)
    timings["contact_sheet_s"] = time.time() - t

    wall = time.time() - t_start
    report = {
        "budget_predeclared": BUDGET,
        "preview": preview,
        "resolution": [width, height],
        "wall_s": round(wall, 2),
        "peak_rss_mib": round(peak_rss_mib(), 1),
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "backend": hero.backend, "rust": rust_status(), "hero_time_s": hero_t,
        "cloth": {
            "verts": hero.particle_count, "faces": len(hero.faces),
            "constraints": hero.constraint_counts(),
            "pinned": hero.cols, "self_collision": hero.self_collision,
            "sim_s": duration, "fps": 30, "substeps_per_frame": 20,
            "iterations": 3, "wind": list(hero.wind),
            "wind_ramp_s": hero.wind_ramp,
            "mean_strain_worst_settled": max(d["mean_strain"]
                                             for d in settled),
            "max_strain_worst_settled": max(d["max_strain"]
                                            for d in settled),
            "kinetic_energy_max": max(d["kinetic_energy"] for d in diags),
            "max_speed": max(d["max_speed"] for d in diags),
            "residual_penetration_max": max(d["penetration_max"]
                                            for d in diags),
            "pin_anchor_error_max": max(d["pin_anchor_error"] for d in diags),
            "hem_centre_final": diags[-1]["hem_centre"],
            "hem_travel_range": [float(v) for v in hem.max(0) - hem.min(0)],
            "bounds_min": diags[-1]["bounds_min"],
            "bounds_max": diags[-1]["bounds_max"],
            "finite_all_frames": all(d["finite"] for d in diags),
        },
        "contacts": {
            "body_contacts_total": int(sum(s["contacts"] or 0 for s in stats)),
            "self_contacts_total": int(sum(s["self_contacts"] or 0
                                           for s in stats)),
            "max_penetration_before_projection": max(
                s["max_penetration_before_projection"] or 0 for s in stats),
            "max_pin_speed": max(s["max_pin_speed"] or 0 for s in stats),
        },
        "character": {
            "bones": len(hero.character.character.bone_names),
            "capsule_colliders": len(hero.character.capsules(0.0)),
            "skinned_vertices": hero.character.character.vertex_count,
            "skinned_triangles": hero.character.character.triangle_count,
            "foot_L_travel_range": [float(v) for v in
                                    foot.max(0) - foot.min(0)],
            "hand_L_travel_range": [float(v) for v in
                                    hand.max(0) - hand.min(0)],
        },
        "image": {"unique_colours": unique, "clipped_frac": clipped,
                  "cape_coverage_frac": cape_frac,
                  "mean": [float(v) for v in image.reshape(-1, 3).mean(0)]},
    }
    checks = {
        "resolution_720p": [width, height] == [1280, 720],
        "wall_in_budget": wall <= BUDGET["max_wall_s"],
        "rss_in_budget": peak_rss_mib() <= BUDGET["max_peak_rss_mib"],
        "cloth_10k_verts": hero.particle_count >= BUDGET["min_cloth_verts"],
        "sim_time": duration >= BUDGET["min_sim_s"],
        "mean_strain": report["cloth"]["mean_strain_worst_settled"]
                       <= BUDGET["max_mean_strain"],
        "max_strain": report["cloth"]["max_strain_worst_settled"]
                      <= BUDGET["max_max_strain"],
        "residual_penetration": report["cloth"]["residual_penetration_max"]
                                <= BUDGET["max_residual_penetration_m"],
        "pin_anchor_error": report["cloth"]["pin_anchor_error_max"]
                            <= BUDGET["max_pin_anchor_error_m"],
        "cape_coverage": cape_frac >= BUDGET["min_cape_coverage_frac"],
        "unique_colours": unique >= BUDGET["min_unique_colours"],
        "hem_travel": max(report["cloth"]["hem_travel_range"])
                      >= BUDGET["min_hem_travel_m"],
        "body_contacts": report["contacts"]["body_contacts_total"] > 0,
        "finite": report["cloth"]["finite_all_frames"],
        "rust_backend": hero.backend == "rust",
    }
    report["checks"] = checks
    report["all_checks_pass"] = all(checks.values())
    json_path = out_dir / f"{prefix}_hero.json"
    json_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {hero_png} {contact_png} {json_path}")
    return report


if __name__ == "__main__":
    run(preview="--preview" in sys.argv)
