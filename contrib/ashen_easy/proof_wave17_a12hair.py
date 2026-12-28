"""Wave17 A12: hair strand shading (sub1) + >=2 s sim video (sub6).

Sub1 is ``wave17_a12hair.shade_groom``: vectorised Marschner/Chiang
(identical to ``hair_bsdf`` when extras are zero) plus multi-light,
root shadow, melanin gradient/tip lighten, per-strand variation,
grey fraction, wet look, Kajiya-Kay bands, rim translucency,
hemisphere ambient and density occlusion.

Sub6 composes cloth + liquid + hair in ONE moving shot, not a still:
all three solvers step on the same 24 Hz clock for 2.5 s of simulated
time (XPBD banner with self-collision in gusting wind, FLIP splash
with marching-cubes surface + foam/spray, XPBD hair guides with
interpolated children), snapshotted at 12 fps into a 1280x720 video.
The static terrace/bust/tank is rendered once through ``pbr_raster``
(GGX + IBL + shadow map); every frame the dynamic cloth/liquid
triangles (flat-shaded, painter-sorted, tested against the static
depth) and the wave17-shaded hair strands (depth-tested splats) are
composited into that HDR buffer, then identical bloom + ACES is
applied per frame -- one camera, one sun, one tonemap throughout.
Children topology (guide blend weights + frizz/kink offsets) and
density occlusion are built once and reused, so the groom cannot
flicker between frames.

PREDECLARED BUDGET (declared here before the run; JSON reports
pass/fail against exactly these numbers):
    resolution      1280x720 every frame    wall time   <= 300 s
    peak RSS        <= 1536 MiB             video       >= 2.0 s,
                                            >= 25 frames at 12 fps
    sim time        cloth/liquid/hair each >= 2.0 s (2.5 s run)
    cloth           >= 1200 verts, self-collision on
    liquid          >= 10000 FLIP particles, watertight MC surface
    hair            >= 3000 rendered strands, >= 200 guides
    motion          mean frame diff >= 0.004 (0..1), cloth free-edge
                    travel >= 0.20 m, hair tip travel >= 0.05 m,
                    liquid surface-top range >= 0.15 m
    coverage        cloth/liquid/hair each >= 0.4% of hero pixels
    strand shading  vectorised-vs-scalar max err <= 1e-9; backlit
                    TT > front TT; root darker than tip; wet darker
                    than dry; grey strands present at 6% setting

Honest limits: dynamic triangles are painter-sorted flat shading
(not per-pixel GGX; the static set is full PBR), liquid material is
glossy dielectric shading without refraction (wave16_a12liquid
covers refraction for stills), hair has no strand shadow maps,
children are interpolated (only guides simulated), 12 fps output
from a 24 Hz sim clock.

Run:  python3 proof_wave17_a12hair.py            (full proof)
      python3 proof_wave17_a12hair.py --preview  (small, /tmp)
Out:  proof/wave17_a12hair_video.mp4, proof/wave17_a12hair_hero.png,
      proof/wave17_a12hair_contact.png,
      proof/wave17_a12hair_strands.png, proof/wave17_a12hair.json
"""
from __future__ import annotations

import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from .cloth import Cloth
    from .hair_bsdf import hair_material, shade_strands
    from .liquid import Liquid
    from .liquid_surface import FoamSpray, surface_mesh
    from .pbr_raster import (Camera, DirectionalLight, Environment,
                             PBRMaterial, PointLight, Scene,
                             aces_tonemap, bloom_pass, box, cylinder,
                             linear_to_srgb, plane, render, save_png,
                             sphere)
    from .soft_hair import Hair
    from .wave17_a12hair import (WAVE17_A12HAIR_LIMITS, StrandShading,
                                 shade_groom, strand_alpha,
                                 strand_occlusion)
except ImportError:
    from cloth import Cloth
    from hair_bsdf import hair_material, shade_strands
    from liquid import Liquid
    from liquid_surface import FoamSpray, surface_mesh
    from pbr_raster import (Camera, DirectionalLight, Environment,
                            PBRMaterial, PointLight, Scene, aces_tonemap,
                            bloom_pass, box, cylinder, linear_to_srgb,
                            plane, render, save_png, sphere)
    from soft_hair import Hair
    from wave17_a12hair import (WAVE17_A12HAIR_LIMITS, StrandShading,
                                shade_groom, strand_alpha,
                                strand_occlusion)

BUDGET = {
    "width": 1280, "height": 720, "fps": 12,
    "max_wall_s": 300.0, "max_peak_rss_mib": 1536.0,
    "min_video_s": 2.0, "min_frames": 25, "min_sim_s": 2.0,
    "min_cloth_verts": 1200, "min_liquid_particles": 10000,
    "min_hair_strands": 3000, "min_hair_guides": 200,
    "min_frame_diff": 0.004, "min_cloth_travel_m": 0.20,
    "min_hair_tip_travel_m": 0.05, "min_liquid_top_range_m": 0.15,
    "min_coverage_frac": 0.004, "max_scalar_err": 1e-9,
}
HERO = dict(width=1280, height=720, frames=31, sim_hz=24, fps=12,
            cloth_cols=49, cloth_rows=31, liquid_spacing=0.043,
            surface_res=(30, 20, 18), hair_guides=260,
            hair_children=11, hero_frame=12)
SMALL = dict(width=320, height=180, frames=7, sim_hz=24, fps=12,
             cloth_cols=17, cloth_rows=11, liquid_spacing=0.07,
             surface_res=(24, 16, 15), hair_guides=60,
             hair_children=3, hero_frame=4)

CAM_ZUP = (0.0, -6.6, 2.65)
LOOK_ZUP = (0.0, 0.0, 1.22)
SUN_YUP = (-0.45, 0.75, 0.55)          # toward the light, Y-up raster
SUN_ZUP = (SUN_YUP[0], -SUN_YUP[2], SUN_YUP[1])
SCALP = (2.05, 0.30, 2.02)
SCALP_R = 0.48
TANK = (-0.15, -0.80)
HAIR_LIGHTS = [(SUN_ZUP, (2.6, 2.4, 2.15)),
               ((0.65, 0.85, 0.35), (0.35, 0.45, 0.65))]  # sun + rim


def zup_to_yup(points):
    """(x, y, z) Z-up -> (x, z, -y) Y-up.  Proper rotation, det +1."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------- simulations
def make_cloth(cfg):
    cloth = Cloth(width=2.4, height=1.45, cols=cfg["cloth_cols"],
                  rows=cfg["cloth_rows"], at=(-1.25, 0.65, 2.60),
                  wind=(4.2, -1.6, 0.35), ripple=0.035, mass=0.55,
                  bend_compliance=8e-4, shear_compliance=5e-6,
                  self_collision=True, thickness=0.025, name="banner")
    cloth.pin_edge("left")
    return cloth


def make_liquid(cfg):
    sim = Liquid(method="flip", size=(2.2, 1.5, 1.35),
                 resolution=(38, 26, 23), flip_ratio=0.95, seed=5)
    sp = cfg["liquid_spacing"]
    sim.fill_box((0.02, 0.02, 0.02), (2.18, 1.48, 0.30), spacing=sp)
    sim.fill_sphere((1.10, 0.75, 1.02), radius=0.40, spacing=sp)
    return sim, FoamSpray(amount=0.8, bubble_amount=0.3,
                          cap=4000, seed=5)


def make_hair(cfg):
    hair = Hair(center=SCALP, radius=SCALP_R, guides=0, length=1.1,
                segments=16, wind=(0.45, 0.80, 0.0), damping=1.6,
                bend_compliance=6e-4, clump=0.30, seed=7)
    want, cand = cfg["hair_guides"], 1400
    golden = math.pi * (3.0 - math.sqrt(5.0))
    normals = []
    for i in range(cand):
        z = 1.0 - (i / (cand - 1)) * 1.55
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        n = (r * math.cos(th), r * math.sin(th), z)
        if n[1] < -0.02 and z < 0.92:              # face: no roots
            continue
        normals.append(n)
    pick = np.linspace(0, len(normals) - 1, want).astype(int)
    for n in [normals[i] for i in pick]:
        root = tuple(SCALP[c] + n[c] * SCALP_R for c in range(3))
        d = (n[0] * 0.45, n[1] * 0.45 + 1.15, n[2] * 0.45 - 0.80)
        length = 0.95 + 0.35 * max(0.0, -n[2] + 0.4)
        hair.add_guide(root, d, length=length)
    return hair


def children_topology(guides, per_guide, seed=11):
    """Fixed child topology: (guide pair, blend weight, point offsets).

    Built once from the rest groom and reused every frame, so children
    track their guides with no per-frame re-interpolation flicker.
    Offsets carry the groom: root spread + frizz + wave kink, growing
    root->tip, roots planted.
    """
    guides = np.asarray(guides, dtype=float)       # (G, P, 3)
    g_count, p_count, _ = guides.shape
    roots = guides[:, 0]
    dist = np.linalg.norm(roots[:, None] - roots[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    neighbour = np.argmin(dist, axis=1)
    rng = np.random.default_rng(seed)
    along = np.linspace(0.0, 1.0, p_count)
    pairs, weights, offsets = [], [], []
    for gi in range(g_count):                      # guides themselves
        pairs.append((gi, neighbour[gi]))
        weights.append(0.0)
        offsets.append(np.zeros((p_count, 3)))
    for gi in range(g_count):
        for _ in range(per_guide):
            off = rng.uniform(-0.025, 0.025, 3)
            off[2] *= 0.4
            child_root = roots[gi] + off
            d0 = np.linalg.norm(off) + 1e-6
            d1 = np.linalg.norm(child_root - roots[neighbour[gi]]) + 1e-6
            pairs.append((gi, neighbour[gi]))
            weights.append(d0 / (d0 + d1))
            frizz = rng.normal(0.0, 0.012, (p_count, 3)) * along[:, None]
            phase = rng.uniform(0, 2 * math.pi)
            kink = np.zeros((p_count, 3))
            kink[:, 0] = 0.010 * np.sin(phase + along * 4 * math.pi) \
                * along
            kink[:, 1] = 0.010 * np.cos(phase + along * 4 * math.pi) \
                * along
            offsets.append(off[None] * (1 - 0.5 * along)[:, None]
                           + frizz + kink)
    return (np.asarray(pairs), np.asarray(weights),
            np.asarray(offsets))


def apply_children(guides, topology):
    pairs, weights, offsets = topology
    guides = np.asarray(guides, dtype=float)
    a = guides[pairs[:, 0]]
    b = guides[pairs[:, 1]]
    return a * (1 - weights)[:, None, None] \
        + b * weights[:, None, None] + offsets


def _component_labels(faces):
    """Connected-component label per face (label propagation)."""
    faces = np.asarray(faces, int)
    label = np.arange(faces.max() + 1)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                            faces[:, [2, 0]]])
    for _ in range(200):
        before = label.copy()
        np.minimum.at(label, edges[:, 0], label[edges[:, 1]])
        np.minimum.at(label, edges[:, 1], label[edges[:, 0]])
        label = label[label]
        if np.array_equal(label, before):
            break
    return label[faces[:, 0]]


def largest_component_mask(faces):
    """Face mask of the largest connected component."""
    faces = np.asarray(faces, int)
    if len(faces) == 0:
        return np.zeros(0, bool)
    face_label = _component_labels(faces)
    values, counts = np.unique(face_label, return_counts=True)
    return face_label == values[np.argmax(counts)]


def liquid_surface_keep(faces, verts):
    """Faces to render from a marching-cubes liquid surface.

    Keeps substantial components (pool, splash, and the still-airborne
    drop before it merges) and drops the domain-ceiling sheet the MC
    density field leaves at the top of the box plus tiny droplet
    blobs (foam/spray splats carry those)."""
    faces = np.asarray(faces, int)
    if len(faces) == 0:
        return np.zeros(0, bool)
    face_label = _component_labels(faces)
    centroid_z = np.asarray(verts, float)[faces].mean(axis=1)[:, 2]
    keep = np.zeros(len(faces), bool)
    values, counts = np.unique(face_label, return_counts=True)
    min_faces = max(40, int(0.01 * counts.max()))
    for value, count in zip(values, counts):
        sel = face_label == value
        if count >= min_faces and centroid_z[sel].mean() < 1.15:
            keep |= sel
    return keep


def simulate(cfg):
    """Step all three solvers on one clock; snapshot per output frame."""
    cloth, (liquid, foam), hair = make_cloth(cfg), make_liquid(cfg), \
        make_hair(cfg)
    steps_per_frame = cfg["sim_hz"] // cfg["fps"]
    dt = 1.0 / cfg["sim_hz"]
    topology = children_topology(hair.strands(), cfg["hair_children"])
    snapshots = []

    def snapshot(t):
        surf = surface_mesh(liquid, resolution=cfg["surface_res"],
                            taubin=1)
        keep = liquid_surface_keep(surf.faces, surf.vertices)
        foam_pos = np.concatenate([
            np.asarray(foam.positions(kind=k), float).reshape(-1, 3)
            for k in ("foam", "spray")]) if len(foam.positions()) \
            else np.zeros((0, 3))
        snapshots.append({
            "t": t,
            "cloth": np.asarray(cloth.positions, float),
            "liquid_verts": np.asarray(surf.vertices, float),
            "liquid_faces": np.asarray(surf.faces, int)[keep],
            "liquid_dropped_faces": int((~keep).sum()),
            "liquid_normals": np.asarray(surf.normals, float),
            "liquid_watertight": bool(surf.stats()["watertight"]),
            "foam": foam_pos,
            "guides": np.asarray(hair.strands(), float),
        })

    snapshot(0.0)
    for frame in range(1, cfg["frames"]):
        for _ in range(steps_per_frame):
            t = cloth.time
            gust = 1.0 + 0.38 * math.sin(2 * math.pi * 0.55 * t) \
                + 0.18 * math.sin(2 * math.pi * 1.7 * t + 1.3)
            cloth.wind = (4.2 * gust, -1.6 * gust, 0.35)
            hair.wind = (0.45 * gust, 0.80 * gust, 0.0)
            cloth.step(dt, substeps=10)
            liquid.step(dt)
            foam.spawn_from(liquid, dt)
            foam.step(dt, liquid)
            hair.step(dt, substeps=8)
        snapshot(cloth.time)
    stats = {"cloth": cloth.stats(), "liquid": liquid.stats(),
             "foam": foam.stats(), "hair": hair.stats(),
             "liquid_particles": len(liquid.positions())}
    return snapshots, topology, stats


# ---------------------------------------------------------- static set
def build_static_scene():
    scene = Scene(env=Environment.procedural_sky(
        sun_dir=SUN_YUP, ground=(0.30, 0.32, 0.36),
        horizon=(0.62, 0.68, 0.78)),
        light=DirectionalLight(direction=SUN_YUP, intensity=3.2),
        ibl_intensity=0.75)
    scene.point_lights.append(PointLight(position=(2.6, 2.6, 3.2),
                                         color=(1.0, 0.82, 0.62),
                                         intensity=6.0))
    stone = PBRMaterial("#5d626b", roughness=0.5)
    dark = PBRMaterial("#33373e", roughness=0.35)
    bronze = PBRMaterial("#5a4632", roughness=0.38, metallic=0.85)
    gold = PBRMaterial("#c9973f", roughness=0.28, metallic=1.0)
    skin = PBRMaterial("#c89878", roughness=0.55)
    scene.add(plane(70), PBRMaterial("#6a6e66", roughness=0.62))
    for x, h in ((-4.2, 4.6), (4.4, 5.2), (0.6, 3.6)):
        scene.add(cylinder(0.34, h, 20), stone, position=(x, h / 2, -3.8))
        scene.add(box((0.95, 0.22, 0.95)), dark,
                  position=(x, h + 0.11, -3.8))
    scene.add(cylinder(0.045, 3.55, 14), bronze, position=(-2.45, 1.78, -0.65))
    scene.add(sphere(0.11, 18, 12), gold, position=(-2.45, 3.62, -0.65))
    scene.add(cylinder(0.30, 0.16, 20), dark, position=(-2.45, 0.08, -0.65))
    tx, tz = TANK[0], -TANK[1]
    for dx, dz, sx, sz in ((0, 0.86, 2.55, 0.14), (0, -0.86, 2.55, 0.14),
                           (1.21, 0, 0.14, 1.58), (-1.21, 0, 0.14, 1.58)):
        scene.add(box((sx, 0.72, sz)), stone, position=(tx + dx, 0.36, tz + dz))
        scene.add(box((sx + 0.10, 0.09, sz + 0.10)), dark,
                  position=(tx + dx, 0.76, tz + dz))
    scene.add(box((2.55, 0.08, 1.85)), dark, position=(tx, 0.04, tz))
    bx, bz = SCALP[0], -SCALP[1]
    scene.add(cylinder(0.34, 1.05, 24), stone, position=(bx, 0.53, bz))
    scene.add(cylinder(0.46, 0.12, 24), dark, position=(bx, 1.10, bz))
    scene.add(sphere(0.52, 28, 20), skin, position=(bx, 1.22, bz),
              scale=(1.45, 0.40, 0.75))
    scene.add(cylinder(0.16, 0.42, 18), skin, position=(bx, 1.62, bz))
    scene.add(sphere(SCALP_R, 32, 24), skin, position=(bx, SCALP[2], bz),
              scale=(0.92, 1.08, 0.98))
    scene.add(sphere(SCALP_R + 0.015, 32, 24),
              PBRMaterial("#2e1c10", roughness=0.62),
              position=(bx, SCALP[2] + 0.035, bz - 0.075),
              scale=(0.94, 1.10, 1.0))
    return scene


# ---------------------------------------------------------- compositing
def project(points_yup, camera, width, height):
    eye, right, up, fwd = camera.basis()
    rel = np.asarray(points_yup, float) - eye
    vx, vy, vz = rel @ right, rel @ up, rel @ fwd
    tan_half = math.tan(math.radians(camera.fov_deg) / 2)
    sx = (vx / (vz * tan_half * width / height) * 0.5 + 0.5) * width
    sy = (0.5 - vy / (vz * tan_half) * 0.5) * height
    return sx, sy, vz


def _face_data(verts_zup, faces, normals_zup=None):
    verts = np.asarray(verts_zup, float)
    faces = np.asarray(faces, int)
    tri = verts[faces]                                   # (F,3,3)
    centroid = tri.mean(axis=1)
    if normals_zup is not None:
        normal = np.asarray(normals_zup, float)[faces].mean(axis=1)
    else:
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal / np.maximum(n, 1e-12)
    return tri, centroid, normal


def _shade_cloth(centroid, normal, band):
    sun = np.asarray(SUN_ZUP, float)
    sun /= np.linalg.norm(sun)
    view = np.asarray(CAM_ZUP, float) - centroid
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    n = np.where((normal @ sun)[:, None] < 0, -normal, normal)
    diffuse = 0.22 + 0.95 * np.maximum(n @ sun, 0) ** 0.8
    sheen = (1 - np.abs(np.sum(n * view, axis=1))) ** 3 * 0.35
    # stripes in material coordinates (column band), so they travel
    # with the cloth instead of swimming across it as it deforms
    albedo = np.where(band[:, None] == 0,
                      np.array([0.36, 0.015, 0.030]),
                      np.array([0.62, 0.52, 0.36]))
    return albedo * diffuse[:, None] * np.array([1.55, 1.45, 1.30]) \
        + sheen[:, None] * np.array([0.9, 0.75, 0.6])


def _shade_liquid(centroid, normal):
    sun = np.asarray(SUN_ZUP, float)
    sun /= np.linalg.norm(sun)
    view = np.asarray(CAM_ZUP, float) - centroid
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    half = view + sun
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    ndv = np.clip(np.sum(normal * view, axis=1), 0, 1)
    fres = 0.02 + 0.98 * (1 - ndv) ** 5
    diffuse = np.maximum(normal @ sun, 0)
    spec = np.maximum(np.sum(normal * half, axis=1), 0) ** 90
    deep = np.array([0.003, 0.07, 0.16])
    shallow = np.array([0.012, 0.22, 0.34])
    height_mix = np.clip((centroid[:, 2] - 0.45) / 0.8, 0, 1)[:, None]
    albedo = deep + (shallow - deep) * height_mix
    return albedo * (0.25 + 1.15 * diffuse)[:, None] \
        + (fres * 0.22 + spec * 0.7)[:, None] \
        * np.array([0.85, 0.92, 1.0])


def dynamic_triangles(snap, cfg):
    """Cloth + liquid triangles: screen xy, depth, HDR colour, owner."""
    cloth_pos = snap["cloth"]
    cols, rows = cfg["cloth_cols"], cfg["cloth_rows"]
    faces, bands = [], []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a, b = r * cols + c, r * cols + c + 1
            d, e = (r + 1) * cols + c, (r + 1) * cols + c + 1
            faces += [(a, b, d), (b, e, d)]
            band = int(c / max(cols - 1, 1) * 6) % 2
            bands += [band, band]
    tri_c, cen_c, nor_c = _face_data(cloth_pos, faces)
    col_c = _shade_cloth(cen_c, nor_c, np.asarray(bands))

    verts = (snap["liquid_verts"] - np.array([1.10, 0.75, 0.0])) * 0.95
    verts[:, 0] += TANK[0]
    verts[:, 1] += TANK[1]
    verts[:, 2] += 0.44
    tri_l, cen_l, nor_l = _face_data(verts, snap["liquid_faces"],
                                     snap["liquid_normals"])
    facing = np.sum(nor_l * (np.asarray(CAM_ZUP) - cen_l), axis=1) > 0
    tri_l, cen_l, nor_l = tri_l[facing], cen_l[facing], nor_l[facing]
    col_l = _shade_liquid(cen_l, nor_l)

    tri = np.concatenate([tri_c, tri_l])
    colours = np.concatenate([col_c, col_l])
    owner = np.concatenate([np.zeros(len(tri_c), int),
                            np.ones(len(tri_l), int)])
    return tri, colours, owner


def raster_triangles(tri_zup, colours, owner, camera, width, height,
                     static_depth):
    """Painter-sorted triangle IDs -> HDR layer + depth + owner mask."""
    flat = tri_zup.reshape(-1, 3)
    sx, sy, vz = project(zup_to_yup(flat), camera, width, height)
    sx, sy, vz = sx.reshape(-1, 3), sy.reshape(-1, 3), vz.reshape(-1, 3)
    depth_tri = vz.mean(axis=1)
    order = np.argsort(-depth_tri)                       # far -> near
    id_img = Image.new("I", (width, height), 0)
    draw = ImageDraw.Draw(id_img)
    for idx in order:
        if (vz[idx] <= 0.05).any():
            continue
        draw.polygon([(float(sx[idx, k]), float(sy[idx, k]))
                      for k in range(3)], fill=int(idx) + 1)
    ids = np.asarray(id_img)
    layer = np.zeros((height, width, 3))
    depth = np.full((height, width), np.inf)
    owner_img = np.full((height, width), -1)
    hit = ids > 0
    if hit.any():
        sel = ids[hit] - 1
        layer[hit] = colours[sel]
        depth[hit] = depth_tri[sel]
        owner_img[hit] = owner[sel]
    visible = hit & (depth < static_depth + 0.02)
    return layer, depth, owner_img, visible


def raster_hair(strands, colours, camera, width, height, depth):
    """Depth-tested tapered strand splats -> (rgb, alpha)."""
    # Densify to 33 points/strand first (17 sim points leave dotted
    # splats at 720p), colours interpolated the same way.
    if strands.shape[1] < 33:
        src = np.linspace(0, strands.shape[1] - 1, 33)
        lo = np.minimum(src.astype(int), strands.shape[1] - 2)
        frac = (src - lo)[None, :, None]
        strands = strands[:, lo] * (1 - frac) + strands[:, lo + 1] * frac
        colours = colours[:, lo] * (1 - frac) + colours[:, lo + 1] * frac
    s_count, p_count, _ = strands.shape
    sub = 2
    a, b = strands[:, :-1], strands[:, 1:]
    ca, cb = colours[:, :-1], colours[:, 1:]
    f = (np.arange(sub) / sub)[None, None, :, None]
    pts = (a[:, :, None] + (b - a)[:, :, None] * f).reshape(-1, 3)
    cols = (ca[:, :, None] + (cb - ca)[:, :, None] * f).reshape(-1, 3)
    along = np.broadcast_to(
        (np.arange(p_count - 1)[None, :, None]
         + np.arange(sub)[None, None, :] / sub) / (p_count - 1),
        (s_count, p_count - 1, sub)).reshape(-1)
    sx, sy, vz = project(zup_to_yup(pts), camera, width, height)
    offsets = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    alpha_base = strand_alpha(along, taper=0.25)
    xs, ys, zs, cs, al = [], [], [], [], []
    for k, (ox, oy) in enumerate(offsets):
        keep = along < 0.92 if k else np.ones_like(along, bool)
        xs.append(sx[keep] + ox)
        ys.append(sy[keep] + oy)
        zs.append(vz[keep])
        cs.append(cols[keep])
        al.append(alpha_base[keep] * (1.0 if k == 0 else 0.9))
    x = np.concatenate(xs).astype(int)
    y = np.concatenate(ys).astype(int)
    z = np.concatenate(zs)
    col = np.concatenate(cs)
    alpha = np.concatenate(al)
    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (z > 0.05)
    idx = y[ok] * width + x[ok]
    sel = np.nonzero(ok)[0]
    ok2 = z[ok] < depth.ravel()[idx] + 0.02
    idx, sel, zsel = idx[ok2], sel[ok2], z[ok][ok2]
    # Far -> near assignment: the nearest splat writes last and wins
    # each pixel (one argsort instead of a lexsort over splats).
    order = np.argsort(-zsel)
    idx_s, sel_s = idx[order], sel[order]
    rgb = np.zeros((height * width, 3))
    a_out = np.zeros(height * width)
    rgb[idx_s] = col[sel_s]
    a_out[idx_s] = alpha[sel_s]
    return rgb.reshape(height, width, 3), \
        np.clip(a_out.reshape(height, width), 0, 1)


def raster_foam(foam_pos, camera, width, height, depth):
    if len(foam_pos) == 0:
        return np.zeros((height, width, 3)), np.zeros((height, width))
    pos = (foam_pos - np.array([1.10, 0.75, 0.0])) * 0.95
    pos[:, 0] += TANK[0]
    pos[:, 1] += TANK[1]
    pos[:, 2] += 0.44
    pos = pos[pos[:, 2] < 1.30]
    if len(pos) > 1200:
        pos = pos[:: int(np.ceil(len(pos) / 1200))]
    if len(pos) == 0:
        return np.zeros((height, width, 3)), np.zeros((height, width))
    sx, sy, vz = project(zup_to_yup(pos), camera, width, height)
    x, y = sx.astype(int), sy.astype(int)
    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (vz > 0.05)
    ok[ok] &= vz[ok] < depth[y[ok], x[ok]] + 0.03
    rgb = np.zeros((height, width, 3))
    a = np.zeros((height, width))
    rgb[y[ok], x[ok]] = (0.85, 0.92, 0.95)
    a[y[ok], x[ok]] = 0.55
    return rgb, a


def compose_frame(snap, topology, occlusion, static_hdr, static_depth,
                  camera, cfg):
    width, height = cfg["width"], cfg["height"]
    tri, colours, owner = dynamic_triangles(snap, cfg)
    layer, dyn_depth, owner_img, visible = raster_triangles(
        tri, colours, owner, camera, width, height, static_depth)
    hdr = static_hdr.copy()
    hdr[visible] = layer[visible]
    depth = np.where(visible, dyn_depth, static_depth)

    strands = apply_children(snap["guides"], topology)
    hair_rgb_pts = shade_groom(
        strands, hair_material("brown", melanin=0.85, roughness=0.30),
        camera=CAM_ZUP, lights=HAIR_LIGHTS, occlusion=occlusion,
        grey_fraction=0.04, melanin_variation=0.25,
        rim=0.10, kajiya_kay=0.25, tip_lighten=0.15, ambient=0.05,
        melanin_gradient=0.20, root_shadow=0.65)
    hair_rgb, hair_a = raster_hair(strands, hair_rgb_pts, camera,
                                   width, height, depth)
    hdr = hdr * (1 - hair_a[..., None]) + hair_rgb * hair_a[..., None]
    foam_rgb, foam_a = raster_foam(snap["foam"], camera, width, height,
                                   depth)
    hdr = hdr * (1 - foam_a[..., None]) + foam_rgb * foam_a[..., None]
    # Bloom is a soft glow: compute it at half resolution and upsample
    # (identical look, ~4x cheaper per frame than full-res mip chain).
    bloom_small = bloom_pass(hdr[::2, ::2], 1.0, 0.40, levels=4)
    bloom = np.repeat(np.repeat(bloom_small, 2, axis=0), 2, axis=1)
    final = hdr + bloom[:height, :width]
    image = np.clip(linear_to_srgb(aces_tonemap(final * 1.05)) * 255
                    + 0.5, 0, 255).astype(np.uint8)
    coverage = {
        "cloth": float((visible & (owner_img == 0)).mean()),
        "liquid": float((visible & (owner_img == 1)).mean()),
        "hair": float((hair_a > 0.25).mean()),
    }
    return image, coverage, len(strands)


# ---------------------------------------------------------- strand checks
def strand_shading_checks():
    """Sub1 evidence: scalar parity + each new term moves the needle."""
    rng = np.random.default_rng(0)
    strands = np.cumsum(rng.normal(0, 0.05, (48, 17, 3))
                        + np.array([0, 0, -0.07]), axis=1) \
        + np.array([2.05, 0.3, 2.5])
    zero = StrandShading(root_shadow=0, tip_lighten=0,
                         melanin_gradient=0, melanin_variation=0,
                         grey_fraction=0, wetness=0, kajiya_kay=0,
                         rim=0, ambient=0)
    rgb = shade_groom(strands, "brown", camera=CAM_ZUP,
                      lights=[(SUN_ZUP, (1, 1, 1))], shading=zero)
    ref = np.asarray(shade_strands(
        [list(map(tuple, s)) for s in strands], hair_material("brown"),
        CAM_ZUP, SUN_ZUP))
    front = shade_groom(strands, "brown", camera=CAM_ZUP,
                        lights=[((-0.2, -1.0, 0.1), (1, 1, 1))],
                        return_lobes=True)[1]
    back = shade_groom(strands, "brown", camera=CAM_ZUP,
                       lights=[((0.0, 1.0, -0.25), (1, 1, 1))],
                       return_lobes=True)[1]
    dry = shade_groom(strands, "brown", camera=CAM_ZUP,
                      lights=HAIR_LIGHTS)
    wet = shade_groom(strands, "brown", camera=CAM_ZUP,
                      lights=HAIR_LIGHTS, wetness=0.9)
    grey_rgb, grey_lobes = shade_groom(
        strands, "brown", camera=CAM_ZUP, lights=HAIR_LIGHTS,
        grey_fraction=0.06, return_lobes=True)
    occ = strand_occlusion(strands)
    return {
        "scalar_max_err": float(np.abs(rgb - ref).max()),
        "front_R_mean": float(front["R"].mean()),
        "front_TT_mean": float(front["TT"].mean()),
        "back_TT_mean": float(back["TT"].mean()),
        "back_rim_mean": float(back["rim"].mean()),
        "kajiya_kay_mean": float(front["kajiya_kay"].mean()),
        "root_mean": float(dry[:, 0].mean()),
        "tip_mean": float(dry[:, -1].mean()),
        "dry_mean": float(dry.mean()),
        "wet_mean": float(wet.mean()),
        "grey_strands": int(grey_lobes["grey_strands"].sum()),
        "grey_fraction_setting": 0.06,
        "occlusion_min": float(occ.min()),
        "occlusion_mean": float(occ.mean()),
    }


def strand_panel(strands, camera_pos, lights, width=320, height=360,
                 **kwargs):
    """One labelled-look panel: strands splatted on a dark backdrop."""
    merged = {"grey_fraction": 0.06, "melanin_variation": 0.32}
    merged.update(kwargs)
    colours = shade_groom(strands, hair_material(
        "brown", melanin=0.88, roughness=0.30), camera=camera_pos,
        lights=lights, **merged)
    cam = Camera(position=(camera_pos[0], camera_pos[2], -camera_pos[1]),
                 look_at=(SCALP[0], SCALP[2] - 0.25, -SCALP[1]),
                 fov_deg=34.0)
    depth = np.full((height, width), 1e9)
    rgb, alpha = raster_hair(strands, colours, cam, width, height, depth)
    bg = np.linspace(0.10, 0.03, height)[:, None, None] \
        * np.array([0.8, 0.9, 1.1])
    hdr = bg + rgb * alpha[..., None] * 0.8
    return np.clip(linear_to_srgb(aces_tonemap(hdr * 1.05)) * 255 + 0.5,
                   0, 255).astype(np.uint8)


# ---------------------------------------------------------- video
def encode_mp4(frames, fps, path):
    height, width = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
           "-movflags", "+faststart", str(path)]
    proc = subprocess.run(cmd, input=b"".join(
        f.tobytes() for f in frames), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: "
                           f"{proc.stderr.decode()[-500:]}")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_frames,"
         "duration", "-of", "json", str(path)],
        capture_output=True, text=True)
    info = json.loads(probe.stdout)["streams"][0]
    num, den = info["r_frame_rate"].split("/")
    return {"width": info["width"], "height": info["height"],
            "fps": float(num) / float(den),
            "nb_frames": int(info["nb_frames"]),
            "duration_s": float(info["duration"]),
            "bytes": Path(path).stat().st_size}


def render_video(cfg=HERO):
    t0 = time.time()
    timings = {}
    t = time.time()
    snapshots, topology, stats = simulate(cfg)
    timings["simulate_all_s"] = time.time() - t

    camera = Camera(position=(CAM_ZUP[0], CAM_ZUP[2], -CAM_ZUP[1]),
                    look_at=(LOOK_ZUP[0], LOOK_ZUP[2], -LOOK_ZUP[1]),
                    fov_deg=38.0)
    t = time.time()
    out = render(build_static_scene(), camera, width=cfg["width"],
                 height=cfg["height"], exposure=1.05, ssao=False,
                 ssr=False, bloom=False)
    timings["static_pbr_s"] = time.time() - t
    static_hdr = out["passes"]["hdr_pre_bloom"].copy()
    static_depth = out["passes"]["depth"].copy()

    strands0 = apply_children(snapshots[0]["guides"], topology)
    occlusion = strand_occlusion(strands0)

    t = time.time()
    frames, coverages, strand_count = [], [], 0
    for snap in snapshots:
        image, coverage, strand_count = compose_frame(
            snap, topology, occlusion, static_hdr, static_depth,
            camera, cfg)
        frames.append(image)
        coverages.append(coverage)
    timings["compose_frames_s"] = time.time() - t

    # motion evidence from the snapshots + the actual pixels
    cols = cfg["cloth_cols"]
    free_edge = [snap["cloth"].reshape(cfg["cloth_rows"], cols, 3)
                 [:, -1].mean(axis=0) for snap in snapshots]
    cloth_travel = float(max(
        np.linalg.norm(free_edge[i] - free_edge[0])
        for i in range(len(free_edge))))
    tips = [snap["guides"][:, -1].mean(axis=0) for snap in snapshots]
    hair_travel = float(max(np.linalg.norm(tips[i] - tips[0])
                            for i in range(len(tips))))
    liquid_top = []
    for snap in snapshots:
        kept = snap["liquid_verts"][np.unique(snap["liquid_faces"])]
        liquid_top.append(float(np.percentile(kept[:, 2], 99))
                          if len(kept) else 0.0)
    frame_diffs = [float(np.abs(frames[i].astype(float)
                                - frames[i - 1].astype(float)).mean()
                         / 255.0) for i in range(1, len(frames))]
    hero = frames[cfg["hero_frame"]]
    report = {
        "budget_predeclared": BUDGET,
        "resolution": [cfg["width"], cfg["height"]],
        "frames": len(frames), "fps": cfg["fps"],
        "video_s": len(frames) / cfg["fps"],
        "wall_s": round(time.time() - t0, 2),
        "peak_rss_mib": round(peak_rss_mib(), 1),
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "cloth": {"verts": stats["cloth"]["particles"],
                  "constraints": stats["cloth"]["constraints"],
                  "pinned": stats["cloth"]["pinned"],
                  "self_collision": True,
                  "sim_s": stats["cloth"]["time"],
                  "mean_strain": stats["cloth"]["mean_strain"],
                  "free_edge_travel_m": cloth_travel},
        "liquid": {"particles": stats["liquid_particles"],
                   "sim_s": stats["liquid"].time,
                   "divergence_rms": stats["liquid"].divergence_rms,
                   "max_speed": stats["liquid"].max_speed,
                   "foam": stats["foam"],
                   "surface_dropped_faces_mean": float(np.mean(
                       [s["liquid_dropped_faces"]
                        for s in snapshots])),
                   "surface_watertight_all_frames": all(
                       s["liquid_watertight"] for s in snapshots),
                   "surface_top_range_m": max(liquid_top)
                   - min(liquid_top),
                   "surface_top_m": [round(v, 3) for v in liquid_top]},
        "hair": {"guides": stats["hair"]["guides"],
                 "segments": stats["hair"]["segments"],
                 "strands_rendered": strand_count,
                 "sim_s": stats["hair"]["time"],
                 "mean_tip_travel_m": hair_travel},
        "motion": {"mean_frame_diff": float(np.mean(frame_diffs)),
                   "min_frame_diff": float(np.min(frame_diffs)),
                   "max_frame_diff": float(np.max(frame_diffs))},
        "coverage_hero": coverages[cfg["hero_frame"]],
        "coverage_mean": {k: float(np.mean([c[k] for c in coverages]))
                          for k in coverages[0]},
        "image": {"unique_colours": int(len(np.unique(
                      hero.reshape(-1, 3), axis=0))),
                  "mean": [round(float(hero[..., c].mean()), 1)
                           for c in range(3)]},
        "strand_shading": strand_shading_checks(),
        "limits": list(WAVE17_A12HAIR_LIMITS) + [
            "dynamic cloth/liquid triangles are painter-sorted flat "
            "shading composited into the PBR HDR buffer; static set "
            "is full pbr_raster GGX/IBL/shadows",
            "liquid has no refraction in the video path "
            "(wave16_a12liquid covers refraction stills)",
            "12 fps output from a 24 Hz sim clock; children strands "
            "interpolated, only guides simulated",
        ],
    }
    return frames, snapshots, topology, report


def budget_checks(report, video_info=None):
    b, s = BUDGET, report["strand_shading"]
    checks = {
        "resolution_720p": report["resolution"] == [b["width"],
                                                    b["height"]],
        "wall_in_budget": report["wall_s"] <= b["max_wall_s"],
        "rss_in_budget": report["peak_rss_mib"] <= b["max_peak_rss_mib"],
        "video_duration": report["video_s"] >= b["min_video_s"]
        and report["frames"] >= b["min_frames"],
        "sim_time_all": all(report[k]["sim_s"] >= b["min_sim_s"]
                            for k in ("cloth", "liquid", "hair")),
        "cloth_scale": report["cloth"]["verts"] >= b["min_cloth_verts"],
        "liquid_scale": report["liquid"]["particles"]
        >= b["min_liquid_particles"],
        "liquid_watertight":
            report["liquid"]["surface_watertight_all_frames"],
        "hair_scale": report["hair"]["strands_rendered"]
        >= b["min_hair_strands"]
        and report["hair"]["guides"] >= b["min_hair_guides"],
        "motion_pixels": report["motion"]["mean_frame_diff"]
        >= b["min_frame_diff"],
        "motion_cloth": report["cloth"]["free_edge_travel_m"]
        >= b["min_cloth_travel_m"],
        "motion_hair": report["hair"]["mean_tip_travel_m"]
        >= b["min_hair_tip_travel_m"],
        "motion_liquid": report["liquid"]["surface_top_range_m"]
        >= b["min_liquid_top_range_m"],
        "coverage": all(report["coverage_hero"][k]
                        >= b["min_coverage_frac"]
                        for k in ("cloth", "liquid", "hair")),
        "strand_scalar_parity": s["scalar_max_err"]
        <= b["max_scalar_err"],
        "strand_backlit_tt": s["back_TT_mean"] > s["front_TT_mean"] * 3,
        "strand_root_darker": s["root_mean"] < s["tip_mean"],
        "strand_wet_darker": s["wet_mean"] < s["dry_mean"],
        "strand_grey_present": s["grey_strands"] > 0,
    }
    if video_info is not None:
        checks["mp4_720p_duration"] = (
            video_info["width"] == b["width"]
            and video_info["height"] == b["height"]
            and video_info["duration_s"] >= b["min_video_s"]
            and video_info["nb_frames"] >= b["min_frames"])
    return checks


def main():
    preview = "--preview" in sys.argv
    cfg = SMALL if preview else HERO
    print("wave17_a12hair predeclared budget:", json.dumps(BUDGET),
          flush=True)
    frames, snapshots, topology, report = render_video(cfg)
    out_dir = Path("/tmp") if preview else \
        Path(__file__).resolve().parent / "proof"
    out_dir.mkdir(exist_ok=True)
    prefix = out_dir / "wave17_a12hair"
    video_info = encode_mp4(frames, cfg["fps"],
                            str(prefix) + "_video.mp4")
    report["video_file"] = video_info
    report["checks"] = budget_checks(report, video_info) \
        if not preview else {}
    report["all_checks_pass"] = bool(report["checks"]) and all(
        report["checks"].values())
    save_png(frames[cfg["hero_frame"]], str(prefix) + "_hero.png")
    # contact sheet: 4 moments across the 2.5 s
    picks = [0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]
    sheet = Image.new("RGB", (1280, 720), (18, 18, 22))
    for i, pick in enumerate(picks):
        thumb = Image.fromarray(frames[pick]).resize((640, 360))
        sheet.paste(thumb, ((i % 2) * 640, (i // 2) * 360))
    sheet.save(str(prefix) + "_contact.png")
    # strand shading sheet: dry / backlit TT / wet / grey+gradient
    hero_snap = snapshots[cfg["hero_frame"]]
    strands = apply_children(hero_snap["guides"], topology)
    panel_cam = (SCALP[0], -2.4, 2.15)
    panels = [
        strand_panel(strands, panel_cam, HAIR_LIGHTS),
        strand_panel(strands, panel_cam,
                     [((0.0, 1.0, -0.25), (1.6, 1.4, 1.2))]),
        strand_panel(strands, panel_cam, HAIR_LIGHTS, wetness=0.9),
        strand_panel(strands, panel_cam, HAIR_LIGHTS, grey_fraction=0.35,
                     melanin_gradient=0.8, tip_lighten=0.7),
    ]
    strand_sheet = Image.new("RGB", (1280, 360), (18, 18, 22))
    for i, panel in enumerate(panels):
        strand_sheet.paste(Image.fromarray(panel), (i * 320, 0))
    strand_sheet.save(str(prefix) + "_strands.png")
    Path(str(prefix) + ".json").write_text(
        json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    print("wrote", str(prefix) + "_video.mp4",
          str(prefix) + "_hero.png", str(prefix) + "_contact.png",
          str(prefix) + "_strands.png", str(prefix) + ".json")
    return 0 if (preview or report["all_checks_pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
