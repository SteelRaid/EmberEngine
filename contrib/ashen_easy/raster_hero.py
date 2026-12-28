"""All-systems raster hero scene (wave26, A14-1/3/5).

One scene-build path composing every raster system together:
imported rigged animated character (KayKit Knight CC0, wave20 Hero
evaluator), XPBD cloth flag (cloth.py, stepped), scatter instances
(scatter.py points -> merged cone/rock instances), a simulated
volume (volumes.py fire/smoke, raymarched in apply_volume),
multilight shadows (sun + 2 coloured point lights), PBR maps
(base/MR/normal textures on the floor), transmission glass,
reflective floor for SSR, red/teal walls for probe colour bleed.
`systems` toggles each system for ablations; nothing is per-pair
glue -- every system lands in the same pbr_raster Scene and the
same render()/render_taa() call (probes via bake_light_cache,
compositor grade applied by the caller on the result).
"""
from __future__ import annotations

import functools
import math

import numpy as np

try:
    from .pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                             PBRMaterial, PointLight, Scene, box, cylinder,
                             plane, sphere)
except ImportError:  # direct module import (tests/proofs)
    from pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                            PBRMaterial, PointLight, Scene, box, cylinder,
                            plane, sphere)

__all__ = ["build_all_systems_scene", "apply_volume", "SYSTEMS"]

SYSTEMS = ("character", "cloth", "scatter", "volume", "transmission",
           "multilight", "pbr_maps")


def _floor_maps(size=256):
    """Procedural stone tiles: base colour + metallic-roughness +
    normal maps (the PBR-maps leg; knight brings its own texture)."""
    yy, xx = np.mgrid[0:size, 0:size]
    tile = ((xx // 64) + (yy // 64)) % 2
    grout = ((xx % 64) < 3) | ((yy % 64) < 3)
    noise = np.random.default_rng(7).normal(0, 9, (size, size))
    base = np.zeros((size, size, 3))
    warm = np.array([196, 178, 152])
    cool = np.array([152, 160, 170])
    base[:] = np.where(tile[..., None] > 0, warm, cool)
    base += noise[..., None]
    base[grout] = (70, 64, 58)
    mr = np.zeros((size, size, 3), np.uint8)
    mr[..., 1] = np.where(grout, 235, 26)     # G roughness: polished
    mr[..., 2] = 24                            # B metallic
    normal = np.zeros((size, size, 3), np.uint8)
    normal[..., 0] = 128 + ((xx % 64) - 32) // 2
    normal[..., 1] = 128 + ((yy % 64) - 32) // 2
    normal[..., 2] = 235
    normal[grout] = (128, 128, 180)
    return (np.clip(base, 0, 255).astype(np.uint8), mr, normal)


def _cone(radius=0.16, height=0.55, segments=9):
    pos = [[0, height, 0]]
    nor = [[0, 1, 0]]
    idx = []
    for s in range(segments + 1):
        th = 2 * math.pi * s / segments
        d = np.array([math.cos(th), 0, math.sin(th)])
        pos.append([radius * d[0], 0, radius * d[2]])
        n = d + np.array([0, radius / height, 0])
        nor.append(list(n / np.linalg.norm(n)))
    for s in range(segments):
        idx.append((0, s + 2, s + 1))
    return Mesh(np.array(pos, float), np.array(nor, float),
                np.array(idx))


def _merge(meshes):
    pos, nor, idx, base = [], [], [], 0
    for m in meshes:
        pos.append(m.positions)
        nor.append(m.normals)
        idx.append(np.asarray(m.indices) + base)
        base += len(m.positions)
    return Mesh(np.concatenate(pos), np.concatenate(nor),
                np.concatenate(idx))


@functools.lru_cache(maxsize=1)
def _cloth_mesh(steps=72):
    """XPBD flag (cloth.py, Z-up) stepped in wind -> Y-up Mesh."""
    try:
        from .cloth import flag
    except ImportError:
        from cloth import flag
    cloth = flag(width=1.7, height=1.05, at=(0, 0, 2.05),
                 wind=(3.2, 1.6, 0.25), cols=22, rows=14)
    for _ in range(steps):
        cloth.step(1 / 60)
    data = cloth.mesh_data(double_sided=False)
    pos = np.asarray(data.vertices, float)
    # Z-up (x, y, z) -> Y-up (x, z, -y)
    pos = np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1)
    idx = np.asarray(data.faces, int)
    nor = np.zeros_like(pos)
    tri_n = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]],
                     pos[idx[:, 2]] - pos[idx[:, 0]])
    for k in range(3):
        np.add.at(nor, idx[:, k], tri_n)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
    return Mesh(pos, nor, idx), cloth.stats()


@functools.lru_cache(maxsize=1)
def _scatter_meshes(count=150):
    """scatter.py points -> merged pine-cone + rock instances."""
    try:
        from .scatter import scatter_points
    except ImportError:
        from scatter import scatter_points
    cloud = scatter_points(count, size=(13.0, 7.5), center=(0, 0.9, 0),
                           seed=26, min_distance=0.42,
                           avoid=[(0, 0, 2.6), (2.6, -0.4, 1.2),
                                  (-2.7, 0.2, 1.1), (0, -2.6, 2.2)])
    cones, rocks = [], []
    cone = _cone()
    rock = sphere(0.10, segments=9, rings=7)
    rng = np.random.default_rng(26)
    for i, (x, y, _z) in enumerate(cloud.positions):
        scale = float(rng.uniform(0.7, 1.7))
        # scatter ground (x, y) -> world (x, 0, -y)
        if i % 3 == 2:
            rocks.append(rock.transformed(
                position=(x, 0.05 * scale, -y), scale=scale,
                rotate_y=float(rng.uniform(0, 6.28))))
        else:
            cones.append(cone.transformed(
                position=(x, 0, -y), scale=scale,
                rotate_y=float(rng.uniform(0, 6.28))))
    return _merge(cones), _merge(rocks), len(cloud.positions)


@functools.lru_cache(maxsize=1)
def _volume():
    """Simulated fire/smoke volume over the brazier (volumes.py)."""
    try:
        from .volumes import Volume
    except ImportError:
        from volumes import Volume
    vol = Volume(size=(1.5, 2.4, 1.5), resolution=(20, 32, 20),
                 origin=(3.15, 0.55, -1.45), tint=(0.55, 0.5, 0.48),
                 diffusion=0.03, dissipation=0.10, cooling=0.55,
                 buoyancy=2.2, wind=(-0.22, 0.0, 0.05), turbulence=0.22,
                 extinction=3.4, seed=26)
    vol.add_emitter((3.9, 0.62, -0.7), radius=0.34, rate=5.5,
                    temperature=1150.0)
    vol.prewarm(2.4, fps=24)
    return vol


def build_all_systems_scene(t=5.2, systems=None, hero=None):
    """(Scene, Camera, info) with every system on unless toggled off.

    t = knight take time (seconds, wave20 take). systems = dict of
    SYSTEM name -> bool for ablations."""
    on = {name: True for name in SYSTEMS}
    if systems:
        unknown = set(systems) - set(SYSTEMS)
        if unknown:
            raise ValueError(f"unknown systems {sorted(unknown)}; "
                             f"valid: {list(SYSTEMS)}")
        on.update(systems)
    sun = (0.45, 0.72, 0.5)
    scene = Scene(env=Environment.procedural_sky(
        sun_dir=sun, zenith=(0.10, 0.20, 0.42), horizon=(0.62, 0.58, 0.50),
        ground=(0.07, 0.06, 0.05)))
    scene.light = DirectionalLight(direction=sun, intensity=3.4,
                                   color=(1.0, 0.93, 0.82))
    scene.ibl_intensity = 0.85
    info = {"systems_on": [k for k, v in on.items() if v], "counts": {}}

    # reflective PBR-mapped floor (SSR + maps legs)
    if on["pbr_maps"]:
        base, mr, normal = _floor_maps()
        floor_mat = PBRMaterial(
            "#ffffff", roughness=1.0, metallic=1.0,
            base_color_texture=base, metallic_roughness_texture=mr,
            normal_texture=normal, normal_scale=0.35)
        # plane() has no uvs: build a uv quad
        h = 9.0
        floor = Mesh(
            np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h], [-h, 0, h]],
                     float),
            np.tile([0, 1, 0], (4, 1)).astype(float),
            np.array([(0, 1, 2), (0, 2, 3)]),
            uvs=np.array([[0, 0], [6, 0], [6, 6], [0, 6]], float))
        scene.add(floor, floor_mat)
    else:
        scene.add(plane(18.0),
                  PBRMaterial("#7d7466", roughness=0.14, metallic=0.05))
    # colour-bleed walls (probe leg) + striped backdrop behind glass
    scene.add(box((13.0, 4.6, 0.3)),
              PBRMaterial("#8c3226", roughness=0.92),
              position=(-1.2, 2.3, -4.4))
    scene.add(box((0.3, 4.6, 9.0)),
              PBRMaterial("#1d5a63", roughness=0.92),
              position=(-5.6, 2.3, -0.6))
    for i, colour in enumerate(("#e8b13a", "#20303c", "#c8402e",
                                "#e8e2d4", "#2e7d8c")):
        scene.add(box((0.34, 2.6, 0.12)),
                  PBRMaterial(colour, roughness=0.5,
                              emissive=colour, emissive_strength=0.35),
                  position=(2.05 + i * 0.38, 1.3, -3.15))
    for i in range(5):
        scene.add(box((0.85, 1.25, 0.08)),
                  PBRMaterial("#2b1c14", roughness=0.4,
                              emissive="#ffb45e", emissive_strength=0.55),
                  position=(-4.4 + i * 1.7, 3.15, -4.22))
    scene.add(box((13.0, 0.22, 0.36)),
              PBRMaterial("#c8a24a", roughness=0.35, metallic=0.8),
              position=(-1.2, 4.35, -4.4))
    scene.add(box((13.0, 0.3, 0.36)),
              PBRMaterial("#5a4632", roughness=0.8),
              position=(-1.2, 0.15, -4.4))
    # columns for contact shadows / SSR reflections
    for x, z in ((-3.4, -2.6), (4.3, -2.6), (-3.4, 1.6)):
        scene.add(cylinder(0.21, 3.1, segments=20),
                  PBRMaterial("#cfc4ae", roughness=0.55),
                  position=(x, 1.55, z))
        scene.add(box((0.62, 0.18, 0.62)),
                    PBRMaterial("#a99a7e", roughness=0.7),
                    position=(x, 0.09, z))

    if on["character"]:
        if hero is None:
            try:
                from .wave20_a10_hero_motion import Hero
            except ImportError:
                from wave20_a10_hero_motion import Hero
            hero = Hero()
        posed = hero.evaluate(t)
        mesh = Mesh(posed["positions"], posed["normals"],
                    posed["indices"][:, [0, 2, 1]], uvs=posed["uvs"])
        # recentre the take travel so the hero stays in frame
        mesh = mesh.transformed(
            position=(-posed["travel_x"] - 0.55, 0, 0.15))
        scene.add(mesh, PBRMaterial(
            "#ffffff", roughness=0.48, metallic=0.05, double_sided=True,
            base_color_texture=hero.texture))
        info["counts"]["knight_triangles"] = int(len(posed["indices"]))
        info["counts"]["knight_travel_x"] = round(
            float(posed["travel_x"]), 3)

    if on["cloth"]:
        cloth_mesh, cloth_stats = _cloth_mesh()
        scene.add(cloth_mesh.transformed(position=(-2.75, 0.35, -1.15)),
                  PBRMaterial("#a8232a", roughness=0.82,
                              double_sided=True))
        scene.add(cylinder(0.035, 3.4, segments=10),
                  PBRMaterial("#3a332a", roughness=0.5, metallic=0.6),
                  position=(-3.62, 1.7, -1.15))
        info["counts"]["cloth"] = {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in cloth_stats.items()
            if isinstance(v, (int, float))}

    if on["scatter"]:
        cones, rocks, n = _scatter_meshes()
        scene.add(cones, PBRMaterial("#2e5a38", roughness=0.9))
        scene.add(rocks, PBRMaterial("#6d675e", roughness=0.95))
        info["counts"]["scatter_instances"] = n
        info["counts"]["scatter_triangles"] = int(
            len(cones.indices) + len(rocks.indices))

    # transmission glass in front of the striped backdrop
    glass_mat = PBRMaterial(
        "#cfeaf2", roughness=0.05, metallic=0.0,
        transmission=1.0 if on["transmission"] else 0.0,
        ior=1.5, thickness=0.85)
    scene.add(sphere(0.62, segments=40, rings=28), glass_mat,
              position=(2.55, 0.78, -1.55))
    scene.add(box((0.55, 1.5, 0.55)),
              PBRMaterial("#f2d8a8", roughness=0.08,
                          transmission=1.0 if on["transmission"] else 0.0,
                          ior=1.45, thickness=0.6),
              position=(3.55, 0.75, -2.15), rotate_y=0.5)
    scene.add(cylinder(0.5, 0.16, segments=24),
              PBRMaterial("#4a4038", roughness=0.6, metallic=0.4),
              position=(2.55, 0.08, -1.55))

    # brazier under the volume
    scene.add(cylinder(0.42, 0.5, segments=18),
              PBRMaterial("#38302a", roughness=0.55, metallic=0.55),
              position=(3.9, 0.25, -0.7))
    scene.add(sphere(0.3, segments=18, rings=12),
              PBRMaterial("#2a1408", roughness=0.9, emissive="#ff6a1e",
                          emissive_strength=2.2),
              position=(3.9, 0.52, -0.7), scale=(1.0, 0.45, 1.0))

    if on["multilight"]:
        scene.point_lights.append(PointLight(
            position=(-3.2, 2.6, 1.8), color=(1.0, 0.55, 0.3),
            intensity=14.0))
        scene.point_lights.append(PointLight(
            position=(3.6, 2.2, 0.6), color=(0.35, 0.65, 1.0),
            intensity=11.0))
    info["counts"]["point_lights"] = len(scene.point_lights)
    info["counts"]["scene_items"] = len(scene._items)
    info["counts"]["scene_triangles"] = int(
        sum(len(m.indices) for m, _ in scene._items))
    info["volume"] = _volume() if on["volume"] else None
    if info["volume"] is not None:
        st = info["volume"].stats()
        info["counts"]["volume_cells"] = st.cells
        info["counts"]["volume_filled"] = st.filled
    camera = Camera(position=(0.35, 2.05, 6.4), look_at=(0.15, 1.05, -1.2),
                    fov_deg=44.0)
    return scene, camera, info


def apply_volume(hdr, passes, camera, volume, steps=26):
    """Raymarch the simulated volume into HDR (front-to-back).

    Density/temperature sampled from the volumes.py field; colour =
    tint scatter + blackbody-ish emission from temperature. Depth
    from the raster G-buffer bounds each ray. Returns (hdr, alpha).
    """
    if volume is None:
        return hdr, np.zeros(hdr.shape[:2])
    h, w = hdr.shape[:2]
    eye, right, up, fwd = camera.basis()
    tan_half = math.tan(math.radians(camera.fov_deg) / 2)
    depth = passes["depth"]
    nx, ny, nz = volume.resolution
    density = np.asarray(volume.density, float).reshape(nz, ny, nx)
    temp = np.asarray(volume.temperature, float).reshape(nz, ny, nx)
    origin = np.asarray(volume.origin, float)
    size = np.asarray(volume.size, float)
    out = hdr.copy()
    alpha_out = np.zeros((h, w))
    ys_all, xs_all = np.mgrid[0:h, 0:w]
    ndc_x = (xs_all + 0.5) / w * 2 - 1
    ndc_y = 1 - (ys_all + 0.5) / h * 2
    for r0 in range(0, h, 90):                    # row chunks, bounded RAM
        sl = slice(r0, min(r0 + 90, h))
        dirs = (right * (ndc_x[sl] * tan_half * w / h)[..., None]
                + up * (ndc_y[sl] * tan_half)[..., None] + fwd)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        # slab intersection with the volume box
        inv = 1.0 / np.where(np.abs(dirs) < 1e-9, 1e-9, dirs)
        t0 = (origin - eye) * inv
        t1 = (origin + size - eye) * inv
        tmin = np.maximum(np.minimum(t0, t1).max(-1), 0.0)
        tmax = np.maximum(t0, t1).min(-1)
        surf = np.where(np.isfinite(depth[sl]), depth[sl]
                        / np.maximum(dirs @ fwd, 1e-6), 60.0)
        tmax = np.minimum(tmax, surf)
        active = tmax > tmin
        if not active.any():
            continue
        acc = np.zeros(dirs.shape)
        trans = np.ones(dirs.shape[:2])
        dt = np.maximum(tmax - tmin, 0) / steps
        for k in range(steps):
            tt = tmin + (k + 0.5) * dt
            pos = eye + dirs * tt[..., None]
            cell = ((pos - origin) / size
                    * np.array([nx, ny, nz])).astype(int)
            inside = active & (cell >= 0).all(-1) & \
                (cell < np.array([nx, ny, nz])).all(-1)
            if not inside.any():
                continue
            cx = np.clip(cell[..., 0], 0, nx - 1)
            cy = np.clip(cell[..., 1], 0, ny - 1)
            cz = np.clip(cell[..., 2], 0, nz - 1)
            dens = np.where(inside, density[cz, cy, cx], 0.0)
            tmp = np.where(inside, temp[cz, cy, cx], volume.ambient)
            a = 1 - np.exp(-volume.extinction * dens * dt)
            heat = np.clip((tmp - 650.0) / 700.0, 0, 1.6)
            emit = np.stack([heat * 1.9, heat ** 2 * 0.75,
                             heat ** 3 * 0.22], -1)
            scatter = np.asarray(volume.tint) * (0.32 + 0.5 * heat[..., None])
            acc += trans[..., None] * a[..., None] * (scatter + emit)
            trans *= (1 - a)
        out[sl] = out[sl] * trans[..., None] + acc
        alpha_out[sl] = 1 - trans
    return out, alpha_out
