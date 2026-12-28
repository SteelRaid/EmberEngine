"""Wave18 A06: REAL external CC0 asset, physics scatter, textured hero.

Wave17 A06 scattered procedurally-authored "external-ish" assets and
wave17 external lit a local scene with a downloaded HDRI.  This closes
the remaining gap: a genuinely downloaded external 3D model -- Poly
Haven "Barrel 03" by Serhii Khromov, CC0 1.0, 1K glTF set fetched
2026-12-28 from dl.polyhaven.org via the official files API (per-file
MD5 matched the API manifest; SHA-256 record in
proof/wave18_a06ext_LICENSE.md, asserted by verify_asset()).

    from ashen_easy.wave18_a06ext import verify_asset, place_barrels, build_scene
    verify_asset()                  # hashes + load_model counts/bounds
    result = place_barrels()        # scatter_points -> physics.World drop
    scene, tris = build_scene(result)          # textured PBR, Y-up
    scene, tris = build_scene(result, "flat")  # z=0 no-physics baseline

The barrel geometry/UVs/normals and its diffuse / ARM / normal maps
are the external files, unmodified.  Ground and two stone plinths are
local Ashen boxes (stated plainly).  Physics proxy is an AABB
(footprint x height, yaw-only, no tipping -- physics.World limit).
ARM map: G=roughness, B=metallic used; R (AO) not applied by
pbr_raster.  No network needed to re-run: asset is on disk.
"""
from __future__ import annotations

import hashlib
import math
import random
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path

try:  # package or flat import, like the rest of ashen_easy
    from .physics import World
    from .scatter import scatter_points
except ImportError:  # pragma: no cover
    from physics import World
    from scatter import scatter_points

__all__ = ["ASSET", "PLINTHS", "BARREL", "verify_asset", "load_barrel",
           "place_barrels", "build_scene", "peak_rss_mib"]

HERE = Path(__file__).resolve().parent
ASSET_DIR = HERE / "proof" / "wave18_a06ext_assets"

# Recorded at download time from api.polyhaven.com/info + /files
# (files_hash c57f576af2df8ce2cfefe1190365213b5cb4f1ea).  md5 is the
# API manifest value; sha256 computed locally on the fetched bytes.
ASSET = {
    "asset": "Barrel 03 (1K glTF set)",
    "asset_id": "barrel_03",
    "source": "Poly Haven",
    "author": "Serhii Khromov",
    "licence": "CC0 1.0 (public domain, no attribution required)",
    "licence_url": "https://polyhaven.com/license",
    "asset_url": "https://polyhaven.com/a/barrel_03",
    "info_api": "https://api.polyhaven.com/info/barrel_03",
    "files_api": "https://api.polyhaven.com/files/barrel_03",
    "files_hash": "c57f576af2df8ce2cfefe1190365213b5cb4f1ea",
    "polycount_api": 1473,
    "downloaded": "2026-12-28 ~04:11 IST",
    "external": True, "procedural": False,
    "licence_record": "proof/wave18_a06ext_LICENSE.md",
    "files": [
        {"path": "barrel_03_1k.gltf", "bytes": 2638,
         "url": "https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/barrel_03/barrel_03_1k.gltf",
         "md5": "204eec2159a38a1dc4b826ef255f9468",
         "sha256": "80e2faf48b7423bb522b573e459d99c5656a16763285ec8268e957fc7d41f9b8"},
        {"path": "barrel_03.bin", "bytes": 44872,
         "url": "https://dl.polyhaven.org/file/ph-assets/Models/gltf/4k/barrel_03/barrel_03.bin",
         "md5": "6993587e3ef8e0603334e615ab292288",
         "sha256": "10f3202e9ac9acf8dd896f1562c64db58311ffef89efb402d8433e03ad486427"},
        {"path": "textures/barrel_03_diff_1k.jpg", "bytes": 149997,
         "url": "https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/barrel_03/barrel_03_diff_1k.jpg",
         "md5": "6e77dc1af60c48787fd80dbbcf125040",
         "sha256": "62feb27dfa9a0daf3f323fdc1ddc2d8e4a5996cf2c72fe50197b55c2b9cba7f3"},
        {"path": "textures/barrel_03_nor_gl_1k.jpg", "bytes": 126707,
         "url": "https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/barrel_03/barrel_03_nor_gl_1k.jpg",
         "md5": "fd181365eb7397d55773987d145f0420",
         "sha256": "ade97c52985047858a4f38226a9b8a888e3a766ba0434700b4618fb25424c4b6"},
        {"path": "textures/barrel_03_arm_1k.jpg", "bytes": 249922,
         "url": "https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/barrel_03/barrel_03_arm_1k.jpg",
         "md5": "3520338e30b4d257745db34848098688",
         "sha256": "2cec2338b36d7322bef55e6a1d0884b223c5ed383cf986a58bfa461478c64c7e"},
    ],
}

# Measured from the downloaded glTF (Y-up, base y=0): accessor bounds
# x +-0.3170, y 0..0.9305, z +-0.3193; 1126 verts, 1473 tris.
BARREL = {"vertices": 1126, "triangles": 1473, "height": 0.9305,
          "footprint": (0.6339, 0.6386), "mass": 22.0,
          "friction": 0.62, "bounciness": 0.10}

# Static raised supports physics must discover (physics Z-up frame:
# name, centre xy, size xy, top z).  Flat z=0 buries barrels inside.
PLINTHS = [
    {"name": "plinth_west", "center": (-3.1, -1.6), "size": (4.8, 3.9),
     "top": 0.62, "color": "#9a8f7d"},
    {"name": "plinth_east", "center": (3.0, 1.8), "size": (4.4, 3.6),
     "top": 1.05, "color": "#8d8271"},
]


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return round(max(mib, kids), 1)


def verify_asset(asset_dir=ASSET_DIR):
    """Hash every downloaded file + load via formats.load_model.

    Raises AssertionError on any mismatch, so a hero cannot silently
    be rendered from a stand-in.  Returns the measured report."""
    try:
        from .formats import load_model
    except ImportError:  # pragma: no cover
        from formats import load_model
    from PIL import Image
    asset_dir = Path(asset_dir)
    files = {}
    for rec in ASSET["files"]:
        raw = (asset_dir / rec["path"]).read_bytes()
        files[rec["path"]] = {
            "bytes": len(raw),
            "md5_ok": hashlib.md5(raw).hexdigest() == rec["md5"],
            "sha256_ok": hashlib.sha256(raw).hexdigest() == rec["sha256"],
            "size_ok": len(raw) == rec["bytes"],
        }
        assert all(files[rec["path"]].values()), (rec["path"], files)
    model = load_model(str(asset_dir / "barrel_03_1k.gltf"))
    (lo, hi) = model.bounds()
    tex = {}
    for name in ("diff", "nor_gl", "arm"):
        with Image.open(asset_dir / "textures"
                        / f"barrel_03_{name}_1k.jpg") as im:
            tex[name] = {"size": list(im.size), "mode": im.mode}
    report = {
        "files": files,
        "vertices": model.vertex_count, "triangles": model.face_count,
        "normals": len(model.normals), "uvs": len(model.uvs),
        "bounds_min": [round(v, 4) for v in lo],
        "bounds_max": [round(v, 4) for v in hi],
        "materials": model.materials, "textures": tex,
    }
    assert model.vertex_count == BARREL["vertices"]
    assert model.face_count == BARREL["triangles"] == ASSET["polycount_api"]
    assert len(model.uvs) == len(model.normals) == model.vertex_count
    assert abs(lo[1]) < 1e-6 and abs(hi[1] - BARREL["height"]) < 1e-3
    assert all(t["size"] == [1024, 1024] for t in tex.values()), tex
    report["all_ok"] = True
    return report


def load_barrel(asset_dir=ASSET_DIR, textured=True):
    """External barrel -> (pbr_raster Mesh with UVs, PBRMaterial).

    textured=False keeps geometry/material factors, drops the maps
    (the texture ablation).  glTF factors are roughness=metallic=1,
    modulated per-pixel by the ARM map when textured."""
    try:
        from .formats import load_model
        from .pbr_raster import Mesh, PBRMaterial
    except ImportError:  # pragma: no cover
        from formats import load_model
        from pbr_raster import Mesh, PBRMaterial
    import numpy as np
    from PIL import Image
    asset_dir = Path(asset_dir)
    model = load_model(str(asset_dir / "barrel_03_1k.gltf"))
    # glTF front faces are CCW (positive signed volume); pbr_raster's
    # primitives/culling use the opposite winding, so flip each
    # triangle or the rasterizer keeps the barrel's far interior
    # instead of its front surface (wave18 hero v1 bug, caught by eye).
    faces = np.asarray(model.faces, int)[:, [0, 2, 1]]
    mesh = Mesh(np.asarray(model.vertices, float),
                np.asarray(model.normals, float), faces,
                uvs=np.asarray(model.uvs, float))
    maps = {}
    if textured:
        for key, name in (("base_color_texture", "diff"),
                          ("metallic_roughness_texture", "arm"),
                          ("normal_texture", "nor_gl")):
            with Image.open(asset_dir / "textures"
                            / f"barrel_03_{name}_1k.jpg") as im:
                maps[key] = np.asarray(im.convert("RGB"))
    mat = PBRMaterial("#ffffff" if textured else "#8a6a4a",
                      roughness=1.0 if textured else 0.85,
                      metallic=1.0 if textured else 0.0,
                      double_sided=bool(model.materials[0].get(
                          "double_sided")), **maps)
    return mesh, mat


@dataclass
class PlacementResult:
    instances: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    plinths: list = field(default_factory=lambda: list(PLINTHS))
    seed: int = 18


def _support_height(x, y, plinths=PLINTHS):
    top = 0.0
    for p in plinths:
        if (abs(x - p["center"][0]) <= p["size"][0] / 2
                and abs(y - p["center"][1]) <= p["size"][1] / 2):
            top = max(top, p["top"])
    return top


def _settle(world, max_sim_s=6.0, dt=1 / 60):
    events, steps = [], 0
    while steps * dt < max_sim_s:
        events += world.step(dt, substeps=2)
        steps += 1
        if all(b.sleeping for b in world.bodies):
            break
        if steps > 90 and max(b.speed for b in world.bodies) < 0.04:
            break
    return events, steps * dt


def place_barrels(count=30, seed=18, size=(12.0, 8.0), min_distance=1.25,
                  stack=6, plinths=PLINTHS):
    """Scatter external barrels, drop through physics, report rests.

    Phase 1: `count` barrels scattered over the yard (some over the
    two plinths) and dropped from staggered heights.  Phase 2: `stack`
    more dropped onto settled phase-1 barrels (body-body stacking).
    Deterministic per seed."""
    rng = random.Random(seed * 104729 + 7)
    t0 = time.perf_counter()
    cloud = scatter_points(count, size=size, seed=seed,
                           min_distance=min_distance)
    scatter_s = time.perf_counter() - t0

    world = World()
    for p in plinths:
        world.add_static_box(
            (p["center"][0], p["center"][1], p["top"] / 2),
            size=(p["size"][0], p["size"][1], p["top"]), name=p["name"])

    records, bodies = [], []

    def drop(x, y, base_z, scale, stacked_phase, host=None):
        h = BARREL["height"] * scale
        body = world.box(
            (x, y, base_z + h / 2),
            size=(BARREL["footprint"][0] * scale,
                  BARREL["footprint"][1] * scale, h),
            name=f"barrel_{len(records)}",
            mass=BARREL["mass"] * scale ** 3,
            bounciness=BARREL["bounciness"], friction=BARREL["friction"])
        bodies.append(body)
        records.append({
            "index": len(records),
            "scatter_xy": [round(x, 4), round(y, 4)],
            "yaw_deg": round(rng.uniform(0, 360), 2),
            "scale": round(scale, 4), "drop_base_z": round(base_z, 3),
            "stacked_phase": stacked_phase, "host": host})

    for i, (x, y, _z) in enumerate(cloud.points):
        drop(x, y, 1.6 + (i % 6) * 0.45 + rng.uniform(0, 0.25),
             rng.uniform(1.05, 1.45), False)

    t0 = time.perf_counter()
    events, sim_s = _settle(world)

    hosts = [r for r, b in zip(records, bodies) if b.sleeping]
    rng.shuffle(hosts)
    # spread hosts so stacked barrels do not collide with each other
    picked = []
    for r in hosts:
        bx, by = bodies[r["index"]].position[:2]
        if all(math.hypot(bx - bodies[p["index"]].position[0],
                          by - bodies[p["index"]].position[1]) > 1.6
               for p in picked):
            picked.append(r)
        if len(picked) == stack:
            break
    for host in picked:
        hb = bodies[host["index"]]
        top = hb.position[2] + hb.half_extents[2]
        drop(hb.position[0] + rng.uniform(-0.06, 0.06),
             hb.position[1] + rng.uniform(-0.06, 0.06),
             top + 0.5, rng.uniform(0.95, 1.2), True, host["index"])
    if picked:
        ev2, sim2 = _settle(world, max_sim_s=4.0)
        events += ev2
        sim_s += sim2
    physics_s = time.perf_counter() - t0

    names = {b.name for b in bodies}
    hits = {}
    for e in events:
        hits[e.body] = hits.get(e.body, 0) + 1
        if e.other in names:
            hits[e.other] = hits.get(e.other, 0) + 1
    for rec, body in zip(records, bodies):
        base_z = body.position[2] - body.half_extents[2]
        rec["base"] = [round(body.position[0], 4),
                       round(body.position[1], 4), round(base_z, 4)]
        rec["moved_xy"] = round(math.hypot(
            body.position[0] - rec["scatter_xy"][0],
            body.position[1] - rec["scatter_xy"][1]), 4)
        rec["sleeping"] = bool(body.sleeping)
        rec["speed"] = round(body.speed, 5)
        rec["collisions"] = hits.get(body.name, 0)
        on_plinth = next(
            (p["name"] for p in plinths
             if abs(base_z - p["top"]) <= 0.03
             and abs(body.position[0] - p["center"][0])
             <= p["size"][0] / 2 + body.half_extents[0]
             and abs(body.position[1] - p["center"][1])
             <= p["size"][1] / 2 + body.half_extents[1]), None)
        if on_plinth:
            rec["support"] = on_plinth
        elif abs(base_z) <= 0.03:
            rec["support"] = "ground"
        elif base_z > _support_height(body.position[0],
                                      body.position[1], plinths) + 0.1:
            rec["support"] = "stacked"
        else:
            rec["support"] = "airborne"

    supports = {}
    for r in records:
        supports[r["support"]] = supports.get(r["support"], 0) + 1
    worst_static = worst_pair = 0.0
    for b in bodies:
        worst_static = max(worst_static,
                           -(b.position[2] - b.half_extents[2]))
        for p in plinths:
            ov = [b.half_extents[0] + p["size"][0] / 2
                  - abs(b.position[0] - p["center"][0]),
                  b.half_extents[1] + p["size"][1] / 2
                  - abs(b.position[1] - p["center"][1]),
                  b.half_extents[2] + p["top"] / 2
                  - abs(b.position[2] - p["top"] / 2)]
            if min(ov) > 0:
                worst_static = max(worst_static, min(ov))
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            ov = [a.half_extents[k] + b.half_extents[k]
                  - abs(a.position[k] - b.position[k]) for k in range(3)]
            if min(ov) > 0:
                worst_pair = max(worst_pair, min(ov))
    stats = {
        "instances": len(records), "supports": dict(sorted(supports.items())),
        "sleeping": sum(r["sleeping"] for r in records),
        "collision_events": len(events),
        "max_speed": max(r["speed"] for r in records),
        "max_moved_xy": max(r["moved_xy"] for r in records),
        "worst_static_penetration": round(worst_static, 5),
        "worst_pair_penetration": round(worst_pair, 5),
        "flat_z0_buried_in_plinths": sum(
            1 for r in records
            if _support_height(r["scatter_xy"][0], r["scatter_xy"][1],
                               plinths) > 0.03),
        "base_z_min": min(r["base"][2] for r in records),
        "base_z_max": max(r["base"][2] for r in records),
        "triangles": len(records) * BARREL["triangles"] + 2
                     + 12 * len(plinths),
        "scatter_s": round(scatter_s, 4),
        "physics_s": round(physics_s, 4), "sim_s": round(sim_s, 3),
    }
    return PlacementResult(instances=records, stats=stats,
                           plinths=list(plinths), seed=seed)


def build_scene(result, mode="physics", env=None):
    """Placement -> pbr_raster Scene (Y-up) + triangle count.

    mode: "physics" (textured, physics bases), "flat" (textured,
    every base z=0), "untextured" (physics bases, maps dropped)."""
    if mode not in ("physics", "flat", "untextured"):
        raise ValueError(f"mode must be physics/flat/untextured, got {mode!r}")
    try:
        from .pbr_raster import (Camera, DirectionalLight, Environment,
                                 PBRMaterial, Scene, box, plane)
    except ImportError:  # pragma: no cover
        from pbr_raster import (Camera, DirectionalLight, Environment,
                                PBRMaterial, Scene, box, plane)
    mesh, mat = load_barrel(textured=(mode != "untextured"))
    sun = (0.45, 0.75, 0.35)
    scene = Scene(env=env or Environment.procedural_sky(sun_dir=sun, ground=(0.10, 0.095, 0.08)))
    scene.light = DirectionalLight(direction=sun, intensity=4.5)
    scene.ibl_intensity = 1.35
    scene.add(plane(90.0), PBRMaterial("#5d594f", roughness=0.96))
    tris = 2
    for p in result.plinths:  # physics (x,y,z-up) -> render (x,up,-y)
        scene.add(box((p["size"][0], p["top"], p["size"][1])),
                  PBRMaterial(p["color"], roughness=0.9),
                  position=(p["center"][0], p["top"] / 2, -p["center"][1]))
        tris += 12
    for rec in result.instances:
        x, y, base_z = rec["base"] if mode != "flat" else \
            (*rec["scatter_xy"], 0.0)
        scene.add(mesh, mat, position=(x, base_z, -y), scale=rec["scale"],
                  rotate_y=math.radians(rec["yaw_deg"]))
        tris += BARREL["triangles"]
    camera = Camera(position=(7.8, 4.7, 9.4), look_at=(0, 0.5, 0),
                    fov_deg=42)
    return scene, camera, tris
