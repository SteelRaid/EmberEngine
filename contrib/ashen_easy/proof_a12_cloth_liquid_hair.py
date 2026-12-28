"""A12 advanced hero: cloth + liquid + hair in ONE >=720p frame.

Wave14 / ADVANCED-BAR A12 (cloth/soft/hair/fluid).  Wave13 verdict was
"solver sheets, no >=720p hero, hair still scribble-grade".  This proof
composes the three real solvers into a single unseen scene -- a windy
terrace: striped XPBD banner on a pole (left), FLIP splash in a stone
tank with marching-cubes surface + foam/spray (front), and a groomed
hair bust (right) -- rendered through the main PBR raster path
(``pbr_raster``: GGX + IBL + shadow map + SSAO + SSR + bloom + ACES).

Hair is NOT the old tube scribble: ~260 simulated XPBD guides +
interpolated children (~5.5k strands), groom modifiers (clump/frizz/
wave kink), Catmull-Rom resampled smooth curves, per-point
Marschner/Chiang hair-BSDF shading (``hair_bsdf.shade_strands``,
melanin variation), rasterised as tapered anti-aliased strands at 2x
supersampling, depth-tested against the PBR depth pass and composited
into the HDR buffer before bloom/ACES -- so hair, cloth and liquid
share one camera, one sun, one tonemap.

PREDECLARED BUDGET (declared here, before any run; the JSON reports
pass/fail against exactly these numbers, they are not fitted after):
    resolution      1280x720 (hero)          wall time   <= 300 s total
    peak RSS        <= 1536 MiB              cloth       >= 1200 verts,
                                             self-collision on, pinned edge
    liquid          >= 10000 FLIP particles, watertight MC surface
    hair            >= 2000 rendered strands, guides simulated >= 2 s
    sim time        cloth/hair >= 2.0 s, liquid >= 1.2 s (temporal leg)

Honest limits: liquid material is glossy dielectric PBR + SSR/IBL --
``pbr_raster`` has no refraction/transmission, so water does not bend
light like Blender glass/fluid; hair strands are camera-facing splats
(no strand shadows, no multiple-scattering volume); cloth is a
rectangular grid (no garment/sewing); children strands are
interpolated, only guides are simulated.  Sims are Z-up, the raster
is Y-up; conversion (x, z, -y) is a proper rotation (det +1).

Run:  python3 proof_a12_cloth_liquid_hair.py
Out:  proof/a12_hero_720p.png, proof/a12_contact.png, proof/a12_hero.json
"""
from __future__ import annotations

import json
import math
import resource
import time
from pathlib import Path

import numpy as np

try:  # package or flat import, like the other proof scripts
    from .cloth import Cloth
    from .hair_bsdf import apply_groom_modifiers, hair_material, shade_strands
    from .liquid import Liquid
    from .liquid_surface import FoamSpray, surface_mesh
    from .pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                             PBRMaterial, PointLight, Scene, aces_tonemap,
                             bloom_pass, box, cylinder, linear_to_srgb,
                             plane, render, save_png, sphere)
    from .soft_hair import Hair
except ImportError:
    from cloth import Cloth
    from hair_bsdf import apply_groom_modifiers, hair_material, shade_strands
    from liquid import Liquid
    from liquid_surface import FoamSpray, surface_mesh
    from pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                            PBRMaterial, PointLight, Scene, aces_tonemap,
                            bloom_pass, box, cylinder, linear_to_srgb,
                            plane, render, save_png, sphere)
    from soft_hair import Hair

# ---------------------------------------------------------- predeclared
BUDGET = {
    "width": 1280, "height": 720,
    "max_wall_s": 300.0, "max_peak_rss_mib": 1536.0,
    "min_cloth_verts": 1200, "min_liquid_particles": 10000,
    "min_hair_strands": 2000, "min_cloth_hair_sim_s": 2.0,
    "min_liquid_sim_s": 1.2,
}
HERO = dict(width=1280, height=720, cloth_cols=49, cloth_rows=31,
            cloth_frames=60, liquid_frames=32, liquid_spacing=0.04,
            hair_guides_target=260, hair_children=20, hair_frames=60,
            surface_res=(56, 38, 34))
SMALL = dict(width=320, height=180, cloth_cols=17, cloth_rows=11,
             cloth_frames=12, liquid_frames=8, liquid_spacing=0.07,
             hair_guides_target=60, hair_children=3, hair_frames=12,
             surface_res=(32, 22, 20))

# Scene layout, Z-up metres.  Camera in front (-Y), sun front-left-top.
CAM_ZUP = (0.0, -6.6, 2.65)
LOOK_ZUP = (0.0, 0.0, 1.22)
SUN_YUP = (-0.45, 0.75, 0.55)          # toward the light, Y-up raster
SUN_ZUP = (SUN_YUP[0], -SUN_YUP[2], SUN_YUP[1])
SCALP = (2.05, 0.30, 2.02)
SCALP_R = 0.48
TANK = (-0.15, -0.80)                  # liquid tank centre (x, y)


def zup_to_yup(points):
    """(x, y, z) Z-up -> (x, z, -y) Y-up.  Proper rotation, det +1."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------- simulations
def largest_component(mesh):
    """Keep the largest connected component of an MC surface.  Isolated
    airborne droplet blobs mesh as smooth ellipsoids that read as fake
    floating bubbles; the pool+splash crown is one component.  The
    dropped face count is recorded on the mesh for the JSON report."""
    faces = [tuple(f) for f in mesh.faces]
    parent = list(range(len(mesh.vertices)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in faces:
        for x, y in ((a, b), (b, c)):
            ra, rb = find(x), find(y)
            if ra != rb:
                parent[ra] = rb
    from collections import Counter
    counts = Counter(find(a) for a, _, _ in faces)
    keep_root, keep_faces = counts.most_common(1)[0]
    kept = [f for f in faces if find(f[0]) == keep_root]
    used = sorted({i for f in kept for i in f})
    remap = {old: new for new, old in enumerate(used)}
    from liquid_surface import Mesh as _SurfMesh
    out = _SurfMesh([mesh.vertices[i] for i in used],
                    [tuple(remap[i] for i in f) for f in kept],
                    [mesh.normals[i] for i in used])
    out.dropped_faces = len(faces) - len(kept)
    out.components = len(counts)
    return out


def simulate_cloth(cfg):
    cloth = Cloth(width=2.4, height=1.45, cols=cfg["cloth_cols"],
                  rows=cfg["cloth_rows"], at=(-1.25, 0.65, 2.60),
                  wind=(4.2, -1.6, 0.35), ripple=0.035, mass=0.55,
                  bend_compliance=8e-4, shear_compliance=5e-6,
                  self_collision=True, thickness=0.025, name="banner")
    cloth.pin_edge("left")
    for _ in range(cfg["cloth_frames"]):
        cloth.step(1 / 24, substeps=12)
    return cloth


def simulate_liquid(cfg):
    sim = Liquid(method="flip", size=(2.2, 1.5, 1.35),
                 resolution=(44, 30, 27), flip_ratio=0.95, seed=5)
    sp = cfg["liquid_spacing"]
    sim.fill_box((0.02, 0.02, 0.02), (2.18, 1.48, 0.30), spacing=sp)
    sim.fill_sphere((1.10, 0.75, 1.02), radius=0.40, spacing=sp)
    foam = FoamSpray(amount=1.2, seed=5)
    for _ in range(cfg["liquid_frames"]):
        sim.step(1 / 24)
        foam.spawn_from(sim, 1 / 24)
        foam.step(1 / 24, sim)
    mesh = surface_mesh(sim, resolution=cfg["surface_res"], taubin=1)
    mesh = largest_component(mesh)
    return sim, foam, mesh


def simulate_hair(cfg):
    """Groomed guides on a scalp sphere, face region left bare."""
    hair = Hair(center=SCALP, radius=SCALP_R, guides=0, length=1.1,
                segments=16, wind=(0.7, 1.15, 0.0), damping=1.0,
                bend_compliance=1.2e-3, clump=0.30, seed=7)
    # Fibonacci sphere roots; keep top/back/sides, exclude the face
    # (front -Y and below brow height) so the bust reads as a head.
    want, cand = cfg["hair_guides_target"], 1400
    golden = math.pi * (3.0 - math.sqrt(5.0))
    normals = []
    for i in range(cand):
        z = 1.0 - (i / (cand - 1)) * 1.55          # z from 1 down to -0.55
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        n = (r * math.cos(th), r * math.sin(th), z)
        if n[1] < -0.12 and z < 0.78:              # face: no roots
            continue
        normals.append(n)
    # Even stride over the whole cap (NOT top-first: that gave a curtain
    # hanging from the crown over the face in the first hero attempt).
    stride = max(1, len(normals) // want)
    for n in normals[::stride][:want]:
        root = tuple(SCALP[c] + n[c] * SCALP_R for c in range(3))
        # Back-swept growth: out along the normal, then droop down/back.
        d = (n[0] * 0.45, n[1] * 0.45 + 0.85, n[2] * 0.45 - 0.80)
        length = 0.95 + 0.35 * max(0.0, -n[2] + 0.4)  # longer back/sides
        hair.add_guide(root, d, length=length)
    for _ in range(cfg["hair_frames"]):
        hair.step(1 / 24, substeps=10)
    strands = hair.all_strands(children_per_guide=cfg["hair_children"],
                               spread=0.055, seed=11)
    strands = apply_groom_modifiers(strands, clump=0.32, frizz=0.012,
                                    kink=0.008, kink_type="wave",
                                    kink_frequency=2.0, seed=3)
    return hair, strands


# ---------------------------------------------------------- scene build
def cloth_band_meshes(cloth, bands=6):
    """Striped banner: column bands as separate PBR meshes (the raster
    material is one albedo, so stripes are real geometry bands).
    Double-sided with negated normals on the back copy."""
    pos = zup_to_yup(cloth.positions)
    nor = zup_to_yup(cloth.normals())
    cols, rows = cloth.cols, cloth.rows
    out = []
    for b in range(bands):
        c0 = round(b * (cols - 1) / bands)
        c1 = round((b + 1) * (cols - 1) / bands)
        faces = []
        for r in range(rows - 1):
            for c in range(c0, c1):
                a, bb = r * cols + c, r * cols + c + 1
                d, e = (r + 1) * cols + c, (r + 1) * cols + c + 1
                faces += [(a, bb, d), (bb, e, d)]
        idx = np.array(faces)
        # front + back (duplicated verts, flipped winding + normals)
        verts = np.concatenate([pos, pos])
        norms = np.concatenate([nor, -nor])
        both = np.concatenate([idx, idx[:, ::-1] + len(pos)])
        out.append(Mesh(verts, norms, both))
    return out


def liquid_mesh(mesh):
    """MC surface (sim-local Z-up) -> tank position, Y-up."""
    v = np.asarray(mesh.vertices, float)
    v = (v - np.array([1.10, 0.75, 0.0])) * 0.95
    v[:, 0] += TANK[0]
    v[:, 1] += TANK[1]
    v[:, 2] += 0.44
    return Mesh(zup_to_yup(v), zup_to_yup(mesh.normals),
                np.asarray(mesh.faces))


def build_scene(cloth, surf):
    scene = Scene(env=Environment.procedural_sky(sun_dir=SUN_YUP, ground=(0.30, 0.32, 0.36), horizon=(0.62, 0.68, 0.78)),
                  light=DirectionalLight(direction=SUN_YUP, intensity=3.2),
                  ibl_intensity=0.75)
    scene.point_lights.append(PointLight(position=(2.6, 2.6, 3.2),
                                         color=(1.0, 0.82, 0.62),
                                         intensity=6.0))
    stone = PBRMaterial("#5d626b", roughness=0.5)
    dark_stone = PBRMaterial("#33373e", roughness=0.35)
    bronze = PBRMaterial("#5a4632", roughness=0.38, metallic=0.85)
    gold = PBRMaterial("#c9973f", roughness=0.28, metallic=1.0)
    skin = PBRMaterial("#c89878", roughness=0.55)
    # ground + backdrop pillars for depth / SSR
    scene.add(plane(70), PBRMaterial("#6a6e66", roughness=0.62))
    for x, h in ((-4.2, 4.6), (4.4, 5.2), (0.6, 3.6)):
        scene.add(cylinder(0.34, h, 28), stone, position=(x, h / 2, -3.8))
        scene.add(box((0.95, 0.22, 0.95)), dark_stone,
                  position=(x, h + 0.11, -3.8))
    # banner pole (Z-up x=-2.45, y=0.65 -> Y-up (-2.45, *, -0.65))
    scene.add(cylinder(0.045, 3.55, 20), bronze, position=(-2.45, 1.78, -0.65))
    scene.add(sphere(0.11, 24, 18), gold, position=(-2.45, 3.62, -0.65))
    scene.add(cylinder(0.30, 0.16, 28), dark_stone,
              position=(-2.45, 0.08, -0.65))
    stripes = [PBRMaterial("#a3162e", roughness=0.82),
               PBRMaterial("#f2e3c2", roughness=0.85)]
    for i, band in enumerate(cloth_band_meshes(cloth)):
        scene.add(band, stripes[i % 2])
    # liquid tank: outer walls + rim, water surface inside
    tx, tz = TANK[0], -TANK[1]
    for dx, dz, sx, sz in ((0, 0.86, 2.55, 0.14), (0, -0.86, 2.55, 0.14),
                           (1.21, 0, 0.14, 1.58), (-1.21, 0, 0.14, 1.58)):
        scene.add(box((sx, 0.72, sz)), stone, position=(tx + dx, 0.36, tz + dz))
        scene.add(box((sx + 0.10, 0.09, sz + 0.10)), dark_stone,
                  position=(tx + dx, 0.76, tz + dz))
    scene.add(box((2.55, 0.08, 1.85)), dark_stone, position=(tx, 0.04, tz))
    scene.add(liquid_mesh(surf),
              PBRMaterial("#0b6e99", roughness=0.42, metallic=0.0))
    # hair bust: pedestal, shoulders, neck, head (scalp sphere)
    bx, bz = SCALP[0], -SCALP[1]
    scene.add(cylinder(0.34, 1.05, 32), stone, position=(bx, 0.53, bz))
    scene.add(cylinder(0.46, 0.12, 32), dark_stone, position=(bx, 1.10, bz))
    scene.add(sphere(0.52, 40, 28), skin, position=(bx, 1.22, bz),
              scale=(1.45, 0.40, 0.75))                    # shoulders
    scene.add(cylinder(0.16, 0.42, 24), skin, position=(bx, 1.62, bz))
    scene.add(sphere(SCALP_R, 48, 36), skin, position=(bx, SCALP[2], bz),
              scale=(0.92, 1.08, 0.98))                    # head
    # groom undercap: dark shell under the strands (offset back/up so
    # the face stays bare), gaps in the groom read as hair, not skin
    scene.add(sphere(SCALP_R + 0.015, 48, 36),
              PBRMaterial("#2e1c10", roughness=0.62),
              position=(bx, SCALP[2] + 0.035, bz - 0.075),
              scale=(0.94, 1.10, 1.0))
    return scene


# ---------------------------------------------------------- hair raster
def _resample(strands, colours, points=33):
    """Catmull-Rom resample strands + per-point colours (smooth curves,
    no angular scribble segments)."""
    out_p, out_c = [], []
    for strand, cols in zip(strands, colours):
        p = np.asarray(strand, float)
        c = np.asarray(cols, float)
        ext_p = np.concatenate([p[:1], p, p[-1:]])
        ext_c = np.concatenate([c[:1], c, c[-1:]])
        t = np.linspace(0, len(p) - 1, points)
        i = np.minimum(t.astype(int), len(p) - 2)
        f = (t - i)[:, None]
        def cr(ext):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            return 0.5 * ((2 * p1) + (-p0 + p2) * f
                          + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)
        out_p.append(cr(ext_p))
        out_c.append(np.maximum(cr(ext_c), 0.0))
    return np.stack(out_p), np.stack(out_c)     # (S, P, 3) Z-up


def raster_hair(strands, width, height, camera, depth):
    """Marschner-shaded strands -> RGBA layer at hero res (2x SSAA),
    depth-tested against the PBR depth pass.  Returns (rgb, alpha)."""
    params = hair_material("brown", melanin=0.78, melanin_variation=0.30,
                           roughness=0.32)
    colours = shade_strands(strands, params, CAM_ZUP, SUN_ZUP,
                            light_color=(2.6, 2.4, 2.15))
    pts, cols = _resample(strands, colours)
    cols = cols + np.array([0.012, 0.007, 0.004])   # ambient fill floor
    # densify along each strand so splats overlap into solid hair
    sub = 4
    a, b = pts[:, :-1], pts[:, 1:]
    ca, cb = cols[:, :-1], cols[:, 1:]
    f = (np.arange(sub) / sub)[None, None, :, None]
    P = (a[:, :, None] + (b - a)[:, :, None] * f).reshape(-1, 3)
    C = (ca[:, :, None] + (cb - ca)[:, :, None] * f).reshape(-1, 3)
    along = np.broadcast_to(
        (np.arange(pts.shape[1] - 1)[None, :, None]
         + np.arange(sub)[None, None, :] / sub) / (pts.shape[1] - 1),
        (pts.shape[0], pts.shape[1] - 1, sub)).reshape(-1)
    # project (Y-up camera basis, same maths as pbr_raster._rasterize)
    eye, right, up, fwd = camera.basis()
    rel = zup_to_yup(P) - eye
    vx, vy, vz = rel @ right, rel @ up, rel @ fwd
    ss = 2
    W, H = width * ss, height * ss
    tan_half = math.tan(math.radians(camera.fov_deg) / 2)
    sx = (vx / (vz * tan_half * width / height) * 0.5 + 0.5) * W
    sy = (0.5 - vy / (vz * tan_half) * 0.5) * H
    # tapered splat: cross offsets, radius shrinks root -> tip
    offsets = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    xs, ys, zs, cs, al = [], [], [], [], []
    for k, (ox, oy) in enumerate(offsets):
        keep = (along < (0.90 if k < 5 else 0.65)) if k else np.ones_like(along, bool)
        xs.append(sx[keep] + ox)
        ys.append(sy[keep] + oy)
        zs.append(vz[keep])
        cs.append(C[keep])
        al.append((1.0 - 0.25 * along[keep]) * (1.0 if k == 0 else 0.8))
    x = np.concatenate(xs).astype(int)
    y = np.concatenate(ys).astype(int)
    z = np.concatenate(zs)
    col = np.concatenate(cs)
    alpha = np.concatenate(al)
    scene_depth = np.repeat(np.repeat(depth, ss, 0), ss, 1)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z > 0.05)
    idx = y[ok] * W + x[ok]
    ok_idx = np.nonzero(ok)[0]
    ok = z[ok] < scene_depth.ravel()[idx] + 0.02   # in front of bust
    idx, sel, zsel = idx[ok], ok_idx[ok], z[ok]
    # nearest sample wins per pixel (solid groom, no see-through noise)
    order = np.lexsort((zsel, idx))
    idx_s, sel_s = idx[order], sel[order]
    first = np.ones(len(idx_s), bool)
    first[1:] = idx_s[1:] != idx_s[:-1]
    layer_rgb = np.zeros((H * W, 3))
    layer_a = np.zeros(H * W)
    layer_rgb[idx_s[first]] = col[sel_s[first]]
    layer_a[idx_s[first]] = alpha[sel_s[first]]
    rgb = layer_rgb.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
    a_out = layer_a.reshape(height, ss, width, ss).mean(axis=(1, 3))
    # premultiplied downsample: un-premultiply where covered
    cov = np.clip(a_out, 0, 1)
    rgb = rgb / np.maximum(cov, 1e-6)[..., None] * (cov > 0)[..., None]
    return rgb, cov


def splat_foam(foam, width, height, camera, depth):
    """Foam/spray points as small bright splats, depth-tested."""
    # surface foam + airborne spray only (bubbles are under water)
    parts = [np.asarray(foam.positions(kind=k), float).reshape(-1, 3)
             for k in ("foam", "spray")]
    pos = np.concatenate(parts) if parts else np.zeros((0, 3))
    if len(pos) > 900:                      # cap: sparkle, not gravel
        pos = pos[:: int(np.ceil(len(pos) / 900))]
    if len(pos) == 0:
        return np.zeros((height, width, 3)), np.zeros((height, width))
    pos = (pos - np.array([1.10, 0.75, 0.0])) * 0.95
    pos[:, 0] += TANK[0]
    pos[:, 1] += TANK[1]
    pos[:, 2] += 0.44
    pos = pos[pos[:, 2] < 1.25]
    eye, right, up, fwd = camera.basis()
    rel = zup_to_yup(pos) - eye
    vx, vy, vz = rel @ right, rel @ up, rel @ fwd
    tan_half = math.tan(math.radians(camera.fov_deg) / 2)
    x = ((vx / (vz * tan_half * width / height) * 0.5 + 0.5) * width).astype(int)
    y = ((0.5 - vy / (vz * tan_half) * 0.5) * height).astype(int)
    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (vz > 0.05)
    ok[ok] &= vz[ok] < depth[y[ok], x[ok]] + 0.03
    rgb = np.zeros((height, width, 3))
    a = np.zeros((height, width))
    rgb[y[ok], x[ok]] = (0.85, 0.92, 0.95)
    a[y[ok], x[ok]] = 0.55
    return rgb, a


# ---------------------------------------------------------- hero render
def render_hero(cfg=HERO):
    t0 = time.time()
    timings = {}
    t = time.time(); cloth = simulate_cloth(cfg)
    timings["cloth_sim_s"] = time.time() - t
    t = time.time(); sim, foam, surf = simulate_liquid(cfg)
    timings["liquid_sim_surface_s"] = time.time() - t
    t = time.time(); hair, strands = simulate_hair(cfg)
    timings["hair_sim_groom_s"] = time.time() - t

    camera = Camera(position=(CAM_ZUP[0], CAM_ZUP[2], -CAM_ZUP[1]),
                    look_at=(LOOK_ZUP[0], LOOK_ZUP[2], -LOOK_ZUP[1]),
                    fov_deg=38.0)
    t = time.time()
    out = render(build_scene(cloth, surf), camera,
                 width=cfg["width"], height=cfg["height"], exposure=1.05,
                 ssao_strength=0.55)
    timings["pbr_render_s"] = time.time() - t
    hdr = out["passes"]["hdr_pre_bloom"].copy()
    depth = out["passes"]["depth"]

    t = time.time()
    hair_rgb, hair_a = raster_hair(strands, cfg["width"], cfg["height"],
                                   camera, depth)
    foam_rgb, foam_a = splat_foam(foam, cfg["width"], cfg["height"],
                                  camera, depth)
    timings["hair_foam_raster_s"] = time.time() - t
    hdr = hdr * (1 - hair_a[..., None]) + hair_rgb * hair_a[..., None]
    hdr = hdr * (1 - foam_a[..., None]) + foam_rgb * foam_a[..., None]
    final = hdr + bloom_pass(hdr, 1.0, 0.45)
    image = (linear_to_srgb(aces_tonemap(final * 1.05)) * 255 + 0.5)
    image = np.clip(image, 0, 255).astype(np.uint8)

    cs, ls, hs = cloth.stats(), sim.stats(), hair.stats()
    surf_stats = surf.stats()
    wall = time.time() - t0
    report = {
        "budget_predeclared": BUDGET,
        "resolution": [cfg["width"], cfg["height"]],
        "wall_s": round(wall, 2),
        "peak_rss_mib": round(peak_rss_mib(), 1),
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "cloth": {"verts": cs["particles"], "faces": len(cloth.faces),
                  "constraints": cs["constraints"], "pinned": cs["pinned"],
                  "self_collision": True, "sim_s": cs["time"],
                  "mean_strain": cs["mean_strain"],
                  "max_strain": cs["max_strain"], "bounds": cs["bounds"]},
        "liquid": {"particles": ls.particles, "sim_s": ls.time,
                   "divergence_rms": ls.divergence_rms,
                   "max_speed": ls.max_speed, "foam": foam.stats(),
                   "surface": surf_stats,
                   "surface_components": getattr(surf, "components", 1),
                   "surface_dropped_faces": getattr(surf, "dropped_faces", 0)},
        "hair": {"guides": hs["guides"], "segments": hs["segments"],
                 "strands_rendered": len(strands), "sim_s": hs["time"],
                 "coverage_px": int((hair_a > 0.25).sum()),
                 "coverage_frac": round(float((hair_a > 0.25).mean()), 4)},
        "image": {"unique_colours": int(len(np.unique(
                      image.reshape(-1, 3), axis=0))),
                  "clipped_frac": round(float((image >= 254).mean()), 4),
                  "mean": [round(float(image[..., c].mean()), 1)
                           for c in range(3)]},
    }
    report["checks"] = {
        "resolution_720p": cfg["width"] >= 1280 and cfg["height"] >= 720,
        "wall_in_budget": wall <= BUDGET["max_wall_s"],
        "rss_in_budget": report["peak_rss_mib"] <= BUDGET["max_peak_rss_mib"],
        "cloth_scale": cs["particles"] >= BUDGET["min_cloth_verts"],
        "liquid_scale": ls.particles >= BUDGET["min_liquid_particles"],
        "liquid_watertight": bool(surf_stats["watertight"]),
        "hair_scale": len(strands) >= BUDGET["min_hair_strands"],
        "hair_coverage": report["hair"]["coverage_px"] > 12000,
        "sim_time": (cs["time"] >= BUDGET["min_cloth_hair_sim_s"]
                     and hs["time"] >= BUDGET["min_cloth_hair_sim_s"]
                     and ls.time >= BUDGET["min_liquid_sim_s"]),
        "finite_strain": math.isfinite(cs["max_strain"]),
    }
    report["all_checks_pass"] = all(report["checks"].values())
    return image, report


def main():
    print("A12 predeclared budget:", json.dumps(BUDGET), flush=True)
    image, report = render_hero(HERO)
    out_dir = Path(__file__).resolve().parent / "proof"
    out_dir.mkdir(exist_ok=True)
    save_png(image, out_dir / "a12_hero_720p.png")
    # contact sheet: hero + hair / liquid / cloth crops (from the hero)
    from PIL import Image
    hero = Image.fromarray(image)
    crops = [hero.crop((820, 120, 1080, 520)),      # hair bust
             hero.crop((300, 380, 900, 640)),       # liquid tank
             hero.crop((120, 30, 620, 430))]        # cloth banner
    sheet = Image.new("RGB", (1280, 720 + 300), (18, 18, 22))
    sheet.paste(hero, (0, 0))
    for i, crop in enumerate(crops):
        sheet.paste(crop.resize((426, 300)), (i * 427, 720))
    sheet.save(out_dir / "a12_contact.png")
    (out_dir / "a12_hero.json").write_text(json.dumps(report, indent=2,
                                                      default=str))
    print(json.dumps(report, indent=2, default=str))
    print("wrote", out_dir / "a12_hero_720p.png",
          out_dir / "a12_contact.png", out_dir / "a12_hero.json")
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
