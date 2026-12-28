"""Wave17 A06: physics placement + external-ish detailed asset scatter.

Blender-style workflow this closes: scatter detailed library assets
(Geometry Nodes distribute/instance) and let rigid-body physics decide
where each copy actually rests -- on the ground, on a raised plinth, or
stacked on another asset -- instead of every copy sitting at z=0 and
sinking into whatever is under it.

    from ashen_easy.wave17_a06phys import place_assets, ASSETS
    result = place_assets(count=72, seed=17, stack_crates=6)
    result.stats          # supports, collisions, penetration, tris, time
    result.instances[0]   # variant, scatter xy, final base, support, yaw

"External-ish" assets: each library asset carries external-catalog
metadata (source URI, author, licence, version) and multi-part detailed
geometry (trunk + 3 canopy cones + root flare, crate planks + battens +
corner posts, barrel staves + hoops, lantern post + cage + emissive
core, faceted rock + shards, oak trunk + branches + canopy blobs).
``export_library(dir)`` writes each asset as a real OBJ + JSON sidecar
(the shape an external CC0 pack arrives in) and ``verify_library(dir)``
loads them back through ``ashen_easy.formats.load_model`` and checks
vertex/face counts and bounds against the in-code definition -- so the
scatter is proven against files, not just dicts.  Honest limit: the
assets are procedurally authored here, not downloaded; no network.

Physics: the existing ``ashen_easy.physics.World`` solver (Rust core
when present).  Each instance drops as an axis-aligned box proxy
(footprint radius x asset height, scaled) from a staggered height
above its scatter point, bounces/frictions against the ground plane,
static plinth boxes and every other body, and sleeps where it rests.
Phase 2 drops extra crates above settled crates to prove body-body
stacking (host+stack pairs may keep a <=0.10 m/s solver limit-cycle
instead of sleeping; penetration stays ~0 and speeds are reported).
Rotation is yaw-only (upright assets); the proxy does not
tip over -- that is the documented physics.World limit, stated not
hidden.  Deterministic per seed.

Budget: ``Budget`` caps instances / rendered triangles / scatter and
physics wall time; exceeding any cap raises ``BudgetExceeded`` with
the fix in the message, before the expensive step runs.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

try:  # package or flat import, like the rest of ashen_easy
    from .physics import World
    from .scatter import instance_on_points, scatter_points
except ImportError:  # pragma: no cover
    from physics import World
    from scatter import instance_on_points, scatter_points

__all__ = [
    "ASSETS", "PLINTHS", "Budget", "BudgetExceeded", "PlacementResult",
    "asset_triangles", "library_stats", "export_library",
    "verify_library", "place_assets", "build_triangles",
    "support_height_at", "peak_rss_mib",
]


class BudgetExceeded(RuntimeError):
    """A predeclared budget cap was hit; message says how to fix it."""


@dataclass(frozen=True)
class Budget:
    max_instances: int = 140
    max_triangles: int = 60_000
    max_scatter_s: float = 5.0
    max_physics_s: float = 20.0

    def check(self, instances, triangles):
        if instances > self.max_instances:
            raise BudgetExceeded(
                f"{instances} instances > budget {self.max_instances}. "
                f"Fix: lower count/stack_crates or raise "
                f"Budget(max_instances=...).")
        if triangles > self.max_triangles:
            raise BudgetExceeded(
                f"{triangles} triangles > budget {self.max_triangles}. "
                f"Fix: lower count, pick lighter variants, or raise "
                f"Budget(max_triangles=...).")


# ------------------------------------------------------------------ assets
# Part: (shape, params, at-centre, colour, roughness, metallic, emissive)
# Shapes (Z-up, metres, asset base at z=0): box(size), cyl(r,h,seg),
# cone(r,h,seg), sphere(r,seg,rings,scale).  "at" is the part centre.
def _p(shape, params, at, color, rough=0.8, metal=0.0, emissive=None):
    return {"shape": shape, "params": params, "at": at, "color": color,
            "roughness": rough, "metallic": metal,
            "emissive": emissive or "#000000",
            "emissive_strength": 2.2 if emissive else 0.0}


ASSETS = {
    "pine": {
        "source_uri": "external://cc0-pack/forest/pine_detailed.obj",
        "author": "wave17 procedural (CC0-style)", "license": "CC0-1.0",
        "version": "1.2", "height": 3.4, "footprint_r": 0.34,
        "mass": 38.0, "friction": 0.7, "bounciness": 0.05,
        "parts": [
            _p("cyl", (0.13, 1.15, 10), (0, 0, 0.57), "#6b4a2f", 0.95),
            _p("cone", (0.34, 0.42, 10), (0, 0, 0.21), "#5d3f28", 0.95),
            _p("cone", (0.92, 1.55, 12), (0, 0, 1.62), "#2e5d3a", 0.9),
            _p("cone", (0.68, 1.35, 12), (0, 0, 2.38), "#356b45", 0.9),
            _p("cone", (0.42, 1.15, 10), (0, 0, 3.02), "#3e7c4f", 0.9),
            _p("sphere", (0.09, 8, 6, (1, 1, 1.4)), (0, 0, 3.55),
               "#4c8a52", 0.85),
        ],
    },
    "oak": {
        "source_uri": "external://cc0-pack/forest/oak_detailed.obj",
        "author": "wave17 procedural (CC0-style)", "license": "CC0-1.0",
        "version": "1.0", "height": 3.1, "footprint_r": 0.38,
        "mass": 44.0, "friction": 0.7, "bounciness": 0.05,
        "parts": [
            _p("cyl", (0.17, 1.5, 10), (0, 0, 0.75), "#71543a", 0.95),
            _p("cyl", (0.07, 0.95, 8), (0.34, 0.1, 1.72), "#71543a", 0.95),
            _p("cyl", (0.06, 0.85, 8), (-0.32, -0.12, 1.78), "#65492f", 0.95),
            _p("sphere", (1.02, 12, 8, (1.05, 0.95, 0.82)), (0, 0, 2.42),
               "#4c7a3f", 0.9),
            _p("sphere", (0.68, 10, 7, (1, 1, 0.85)), (0.66, 0.28, 2.86),
               "#5d8a4a", 0.9),
            _p("sphere", (0.58, 10, 7, (1, 1, 0.85)), (-0.62, -0.3, 2.95),
               "#3e6e38", 0.9),
            _p("sphere", (0.45, 9, 6, (1, 1, 0.8)), (0.05, -0.62, 2.72),
               "#6b9a4e", 0.9),
        ],
    },
    "crate": {
        "source_uri": "external://cc0-pack/props/crate_planked.obj",
        "author": "wave17 procedural (CC0-style)", "license": "CC0-1.0",
        "version": "2.0", "height": 0.82, "footprint_r": 0.46,
        "mass": 14.0, "friction": 0.62, "bounciness": 0.12,
        "parts": (
            [_p("box", (0.84, 0.84, 0.78), (0, 0, 0.41), "#a97c50", 0.85)]
            + [_p("box", (0.88, 0.1, 0.13), (0, sy * 0.4, z), "#8a6238", 0.9)
               for sy in (-1, 1) for z in (0.14, 0.41, 0.68)]
            + [_p("box", (0.1, 0.88, 0.13), (sx * 0.4, 0, z), "#96693d", 0.9)
               for sx in (-1, 1) for z in (0.14, 0.68)]
            + [_p("box", (0.11, 0.11, 0.84), (sx * 0.4, sy * 0.4, 0.42),
                  "#7d5830", 0.9) for sx in (-1, 1) for sy in (-1, 1)]
            + [_p("box", (0.88, 0.88, 0.07), (0, 0, 0.815), "#b98a5a", 0.85)]
        ),
    },
    "barrel": {
        "source_uri": "external://cc0-pack/props/barrel_hooped.obj",
        "author": "wave17 procedural (CC0-style)", "license": "CC0-1.0",
        "version": "1.1", "height": 0.95, "footprint_r": 0.36,
        "mass": 18.0, "friction": 0.55, "bounciness": 0.18,
        "parts": (
            [_p("cyl", (0.33, 0.95, 14), (0, 0, 0.475), "#8a6238", 0.88),
             _p("cyl", (0.365, 0.3, 14), (0, 0, 0.475), "#96693d", 0.88),
             _p("cyl", (0.30, 0.05, 14), (0, 0, 0.965), "#a97c50", 0.85)]
            + [_p("cyl", (0.375, 0.07, 14), (0, 0, z), "#3c4147", 0.45, 0.85)
               for z in (0.14, 0.475, 0.81)]
        ),
    },
    "lantern": {
        "source_uri": "external://cc0-pack/props/lantern_post.obj",
        "author": "wave17 procedural (CC0-style)", "license": "CC0-1.0",
        "version": "1.0", "height": 2.25, "footprint_r": 0.30,
        "mass": 22.0, "friction": 0.65, "bounciness": 0.08,
        "parts": [
            _p("cyl", (0.30, 0.18, 12), (0, 0, 0.09), "#565d63", 0.7, 0.3),
            _p("cyl", (0.055, 1.55, 10), (0, 0, 0.95), "#2f353b", 0.5, 0.8),
            _p("cyl", (0.11, 0.1, 10), (0, 0, 1.68), "#3c4147", 0.5, 0.8),
            _p("box", (0.34, 0.34, 0.06), (0, 0, 1.76), "#2f353b", 0.5, 0.8),
            _p("box", (0.26, 0.26, 0.34), (0, 0, 1.96), "#ffb84d", 0.4, 0.0,
               emissive="#ff9a2e"),
            _p("box", (0.045, 0.045, 0.4), (0.16, 0.16, 1.96),
               "#23282d", 0.5, 0.8),
            _p("box", (0.045, 0.045, 0.4), (-0.16, 0.16, 1.96),
               "#23282d", 0.5, 0.8),
            _p("box", (0.045, 0.045, 0.4), (0.16, -0.16, 1.96),
               "#23282d", 0.5, 0.8),
            _p("box", (0.045, 0.045, 0.4), (-0.16, -0.16, 1.96),
               "#23282d", 0.5, 0.8),
            _p("cone", (0.32, 0.26, 4), (0, 0, 2.26), "#23282d", 0.5, 0.8),
            _p("sphere", (0.05, 8, 6, (1, 1, 1)), (0, 0, 2.44),
               "#c8a13d", 0.35, 0.9),
        ],
    },
    "rock": {
        "source_uri": "external://cc0-pack/nature/rock_cluster.obj",
        "author": "wave17 procedural (CC0-style)", "license": "CC0-1.0",
        "version": "1.3", "height": 0.85, "footprint_r": 0.55,
        "mass": 55.0, "friction": 0.8, "bounciness": 0.22,
        "parts": [
            _p("sphere", (0.58, 11, 7, (1.15, 0.9, 0.72)), (0, 0, 0.42),
               "#7d838a", 0.95),
            _p("sphere", (0.34, 9, 6, (1.0, 0.85, 0.7)), (0.48, 0.3, 0.24),
               "#6b7178", 0.95),
            _p("sphere", (0.26, 9, 6, (0.9, 1.0, 0.75)), (-0.5, -0.28, 0.2),
               "#8d939a", 0.95),
            _p("cone", (0.2, 0.5, 7), (0.18, -0.42, 0.25), "#757b82", 0.95),
        ],
    },
}

WEIGHTS = {"pine": 3, "oak": 2, "crate": 3, "barrel": 2, "lantern": 1,
           "rock": 2}

# Static raised supports the physics must discover (name, centre xy,
# size xy, top z).  Flat z=0 placement buries assets inside these.
PLINTHS = [
    {"name": "plinth_west", "center": (-6.2, -2.6), "size": (7.4, 5.6),
     "top": 0.7, "color": "#9a8f7d"},
    {"name": "plinth_east", "center": (5.8, 3.1), "size": (6.6, 5.2),
     "top": 1.25, "color": "#8d8271"},
    {"name": "plinth_south", "center": (5.2, -4.4), "size": (5.6, 4.2),
     "top": 0.45, "color": "#a39a89"},
]


def support_height_at(x, y, plinths=PLINTHS):
    """Top z of the highest plinth under (x, y), else ground 0."""
    top = 0.0
    for p in plinths:
        if (abs(x - p["center"][0]) <= p["size"][0] / 2
                and abs(y - p["center"][1]) <= p["size"][1] / 2):
            top = max(top, p["top"])
    return top


# ------------------------------------------------------------- geometry
def _part_triangles(part):
    """One part -> list of Z-up triangles (3 verts each), asset-local."""
    shape, prm, (cx, cy, cz) = part["shape"], part["params"], part["at"]
    tris = []
    if shape == "box":
        sx, sy, sz = (v / 2 for v in prm)
        c = {(i, j, k): (cx + i * sx, cy + j * sy, cz + k * sz)
             for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)}
        # outward-wound quads (signed-volume tested per asset)
        quads = [((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)),
                 ((1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)),
                 ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)),
                 ((-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)),
                 ((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)),
                 ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1))]
        for a, b, cc, d in quads:
            tris += [(c[a], c[b], c[cc]), (c[a], c[cc], c[d])]
    elif shape in ("cyl", "cone"):
        r, h, seg = prm
        ring = [(cx + r * math.cos(2 * math.pi * i / seg),
                 cy + r * math.sin(2 * math.pi * i / seg)) for i in range(seg)]
        bot = [(x, y, cz - h / 2) for x, y in ring]
        if shape == "cyl":
            top = [(x, y, cz + h / 2) for x, y in ring]
            for i in range(seg):
                j = (i + 1) % seg
                tris += [(bot[i], bot[j], top[j]), (bot[i], top[j], top[i]),
                         ((cx, cy, cz + h / 2), top[i], top[j]),
                         ((cx, cy, cz - h / 2), bot[j], bot[i])]
        else:
            apex = (cx, cy, cz + h / 2)
            for i in range(seg):
                j = (i + 1) % seg
                tris += [(bot[i], bot[j], apex),
                         ((cx, cy, cz - h / 2), bot[j], bot[i])]
    elif shape == "sphere":
        r, seg, rings, scale = prm
        def pt(i, j):
            phi = math.pi * j / rings
            th = 2 * math.pi * i / seg
            return (cx + r * scale[0] * math.sin(phi) * math.cos(th),
                    cy + r * scale[1] * math.sin(phi) * math.sin(th),
                    cz + r * scale[2] * math.cos(phi))
        for j in range(rings):
            for i in range(seg):
                a, b = pt(i, j), pt(i + 1, j)
                cc, d = pt(i + 1, j + 1), pt(i, j + 1)
                if j:
                    tris.append((a, d, cc))
                if j < rings - 1:
                    tris.append((a, cc, b))
    else:  # pragma: no cover - guarded by tests
        raise ValueError(f"unknown part shape {shape!r}")
    return tris


def asset_triangles(name):
    """[(material_key, triangle)] for one asset, asset-local Z-up."""
    out = []
    for part in ASSETS[name]["parts"]:
        key = (part["color"], part["roughness"], part["metallic"],
               part["emissive"], part["emissive_strength"])
        out += [(key, t) for t in _part_triangles(part)]
    return out


def library_stats():
    return {name: {"parts": len(a["parts"]),
                   "triangles": len(asset_triangles(name)),
                   "height": a["height"], "footprint_r": a["footprint_r"],
                   "source_uri": a["source_uri"], "license": a["license"],
                   "version": a["version"]}
            for name, a in sorted(ASSETS.items())}


# ------------------------------------------------- external-ish OBJ pack
def export_library(directory):
    """Write each asset as OBJ + JSON sidecar; return manifest dict."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, asset in sorted(ASSETS.items()):
        tris = asset_triangles(name)
        verts, index, faces = [], {}, []
        for _key, tri in tris:
            face = []
            for v in tri:
                k = tuple(round(c, 6) for c in v)
                if k not in index:
                    index[k] = len(verts) + 1
                    verts.append(k)
                face.append(index[k])
            faces.append(face)
        lines = [f"# {name} {asset['source_uri']} {asset['license']}"]
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
        lines += [f"f {a} {b} {c}" for a, b, c in faces]
        obj_path = directory / f"{name}.obj"
        obj_path.write_text("\n".join(lines) + "\n")
        sidecar = {k: asset[k] for k in ("source_uri", "author", "license",
                                         "version", "height",
                                         "footprint_r", "mass",
                                         "friction", "bounciness")}
        sidecar.update(parts=len(asset["parts"]), triangles=len(tris),
                       vertices=len(verts))
        (directory / f"{name}.obj.json").write_text(
            json.dumps(sidecar, indent=1, sort_keys=True) + "\n")
        manifest[name] = dict(sidecar, obj=obj_path.name,
                              sha256=hashlib.sha256(
                                  obj_path.read_bytes()).hexdigest())
    (directory / "wave17_a06phys_manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def verify_library(directory):
    """Load exported OBJs back via formats.load_model; check counts/bounds."""
    try:
        from .formats import load_model
    except ImportError:  # pragma: no cover
        from formats import load_model
    directory = Path(directory)
    report = {}
    for name, asset in sorted(ASSETS.items()):
        model = load_model(str(directory / f"{name}.obj"))
        sidecar = json.loads((directory / f"{name}.obj.json").read_text())
        zs = [v[2] for v in model.vertices]
        report[name] = {
            "vertices": len(model.vertices), "faces": len(model.faces),
            "sidecar_triangles": sidecar["triangles"],
            "z_min": round(min(zs), 4), "z_max": round(max(zs), 4),
            "declared_height": asset["height"],
            "counts_match": (len(model.faces) == sidecar["triangles"]
                             and len(model.vertices)
                             == sidecar["vertices"]),
            # geometry may overshoot declared height by a finial/top
            # plank; require it to at least reach it, within 0.35 m
            "height_ok": asset["height"] - 0.05 <= max(zs) \
                <= asset["height"] + 0.35,
            "base_ok": min(zs) >= -0.02,
        }
    report["_all_ok"] = all(v["counts_match"] and v["height_ok"]
                            and v["base_ok"]
                            for k, v in report.items() if k != "_all_ok")
    return report


# ---------------------------------------------------------- placement
@dataclass
class PlacementResult:
    instances: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    plinths: list = field(default_factory=lambda: list(PLINTHS))
    seed: int = 0


def _settle(world, max_sim_s=6.0, dt=1 / 60):
    """Step until every body sleeps (or timeout); return (events, sim_s)."""
    events, steps = [], 0
    while steps * dt < max_sim_s:
        events += world.step(dt, substeps=2)
        steps += 1
        if all(b.sleeping for b in world.bodies):
            break
        if steps > 90 and max(b.speed for b in world.bodies) < 0.04:
            break  # settled enough: residual creep, reported via speed
    return events, steps * dt


def place_assets(count=72, seed=17, size=(24.0, 16.0), min_distance=1.5,
                 stack_crates=6, plinths=PLINTHS, budget=None,
                 weights=None):
    """Scatter detailed assets, drop them through physics, report rests.

    Returns PlacementResult; each instance: variant, scatter_xy, yaw,
    scale, base (final x,y,z of asset base), support
    (ground/<plinth>/stacked/airborne), sleeping, collisions, drop_z.
    """
    budget = budget or Budget()
    weights = weights or WEIGHTS
    total = count + stack_crates
    # exact triangle estimate before any expensive work
    worst = max(len(asset_triangles(n)) for n in weights)
    budget.check(total, worst * total + 64)

    t0 = time.perf_counter()
    cloud = scatter_points(count, size=size, seed=seed,
                           min_distance=min_distance,
                           avoid=[(0.0, 0.0, 1.6)])  # hero clearing
    inst_set = instance_on_points(
        cloud, variants={n: {"shape": "box"} for n in weights},
        weights=weights, seed=seed, scale=(0.85, 1.18))
    scatter_s = time.perf_counter() - t0
    if scatter_s > budget.max_scatter_s:
        raise BudgetExceeded(
            f"scatter took {scatter_s:.2f}s > budget "
            f"{budget.max_scatter_s}s. Fix: lower count/min_distance.")

    rng = random.Random(seed * 7919 + 13)
    world = World()
    for p in plinths:
        world.add_static_box(
            (p["center"][0], p["center"][1], p["top"] / 2),
            size=(p["size"][0], p["size"][1], p["top"]), name=p["name"])

    records, bodies = [], []
    for i, inst in enumerate(inst_set.instances):
        asset = ASSETS[inst.variant]
        scale = inst.scale[0]
        half_h = asset["height"] * scale / 2
        drop_base = 1.7 + (i % 7) * 0.42 + rng.uniform(0, 0.25)
        body = world.box(
            (inst.position[0], inst.position[1], drop_base + half_h),
            size=(2 * asset["footprint_r"] * scale,
                  2 * asset["footprint_r"] * scale,
                  asset["height"] * scale),
            name=f"{inst.variant}_{i}", mass=asset["mass"] * scale ** 3,
            bounciness=min(asset["bounciness"], 0.15),
            friction=asset["friction"])
        bodies.append(body)
        records.append({"variant": inst.variant, "index": i,
                        "scatter_xy": [round(inst.position[0], 4),
                                       round(inst.position[1], 4)],
                        "yaw": round(inst.rotation[2] % 360, 3),
                        "scale": round(scale, 4),
                        "drop_base_z": round(drop_base, 3),
                        "stacked_phase": False})

    t0 = time.perf_counter()
    events, sim_s = _settle(world)

    # phase 2: crates dropped onto settled crates (body-body stacking)
    settled_crates = [r for r, b in zip(records, bodies)
                      if r["variant"] == "crate" and b.sleeping]
    rng.shuffle(settled_crates)
    for k, host in enumerate(settled_crates[:stack_crates]):
        host_body = bodies[host["index"]]
        asset, scale = ASSETS["crate"], rng.uniform(0.85, 1.05)
        half_h = asset["height"] * scale / 2
        top = host_body.position[2] + host_body.half_extents[2]
        body = world.box(
            (host_body.position[0] + rng.uniform(-0.08, 0.08),
             host_body.position[1] + rng.uniform(-0.08, 0.08),
             top + 0.55 + half_h),
            size=(2 * asset["footprint_r"] * scale,
                  2 * asset["footprint_r"] * scale,
                  asset["height"] * scale),
            name=f"crate_stack_{k}", mass=asset["mass"] * scale ** 3,
            bounciness=asset["bounciness"], friction=asset["friction"])
        bodies.append(body)
        records.append({"variant": "crate", "index": len(records),
                        "scatter_xy": [round(host_body.position[0], 4),
                                       round(host_body.position[1], 4)],
                        "yaw": round(rng.uniform(0, 360), 3),
                        "scale": round(scale, 4),
                        "drop_base_z": round(top + 0.55, 3),
                        "stacked_phase": True, "host": host["index"]})
    if stack_crates:
        events2, sim2 = _settle(world, max_sim_s=4.0)
        events += events2
        sim_s += sim2
    physics_s = time.perf_counter() - t0
    if physics_s > budget.max_physics_s:
        raise BudgetExceeded(
            f"physics took {physics_s:.2f}s > budget "
            f"{budget.max_physics_s}s. Fix: lower count or raise "
            f"Budget(max_physics_s=...).")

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
        # support = plinth whose top matches base z and whose footprint
        # the proxy AABB overlaps (centre may overhang an edge)
        on_plinth = next(
            (p["name"] for p in plinths
             if abs(base_z - p["top"]) <= 0.03
             and abs(body.position[0] - p["center"][0])
             <= p["size"][0] / 2 + body.half_extents[0]
             and abs(body.position[1] - p["center"][1])
             <= p["size"][1] / 2 + body.half_extents[1]), None)
        support_z = support_height_at(body.position[0], body.position[1],
                                      plinths)
        if on_plinth:
            rec["support"] = on_plinth
        elif abs(base_z) <= 0.03:
            rec["support"] = "ground"
        elif base_z > support_z + 0.1:
            rec["support"] = "stacked"
        else:
            rec["support"] = "airborne"

    stats = _placement_stats(records, bodies, plinths, events)
    stats.update(scatter_s=round(scatter_s, 4),
                 physics_s=round(physics_s, 4), sim_s=round(sim_s, 3),
                 triangles=sum(len(asset_triangles(r["variant"]))
                               for r in records) + 2 + 12 * len(plinths),
                 budget={"max_instances": budget.max_instances,
                         "max_triangles": budget.max_triangles,
                         "max_scatter_s": budget.max_scatter_s,
                         "max_physics_s": budget.max_physics_s})
    budget.check(len(records), stats["triangles"])
    return PlacementResult(instances=records, stats=stats,
                           plinths=list(plinths), seed=seed)


def _placement_stats(records, bodies, plinths, events):
    supports = {}
    for r in records:
        supports[r["support"]] = supports.get(r["support"], 0) + 1
    variants = {}
    for r in records:
        variants[r["variant"]] = variants.get(r["variant"], 0) + 1
    # worst AABB penetration vs plinths/ground and vs other bodies
    worst_static = 0.0
    for b in bodies:
        worst_static = max(worst_static,
                           -(b.position[2] - b.half_extents[2]))
        for p in plinths:
            overlap = [b.half_extents[0] + p["size"][0] / 2
                       - abs(b.position[0] - p["center"][0]),
                       b.half_extents[1] + p["size"][1] / 2
                       - abs(b.position[1] - p["center"][1]),
                       b.half_extents[2] + p["top"] / 2
                       - abs(b.position[2] - p["top"] / 2)]
            if min(overlap) > 0:
                worst_static = max(worst_static, min(overlap))
    worst_pair = 0.0
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            overlap = [a.half_extents[k] + b.half_extents[k]
                       - abs(a.position[k] - b.position[k])
                       for k in range(3)]
            if min(overlap) > 0:
                worst_pair = max(worst_pair, min(overlap))
    buried_flat = sum(1 for r in records
                      if support_height_at(r["scatter_xy"][0],
                                           r["scatter_xy"][1],
                                           plinths) > 0.03)
    return {
        "instances": len(records), "variants": dict(sorted(variants.items())),
        "supports": dict(sorted(supports.items())),
        "sleeping": sum(r["sleeping"] for r in records),
        "collision_events": len(events),
        "max_speed": max((r["speed"] for r in records), default=0.0),
        "max_moved_xy": max((r["moved_xy"] for r in records), default=0.0),
        "worst_static_penetration": round(worst_static, 5),
        "worst_pair_penetration": round(worst_pair, 5),
        "flat_z0_buried_in_plinths": buried_flat,
        "base_z_min": min(r["base"][2] for r in records),
        "base_z_max": max(r["base"][2] for r in records),
    }


# ------------------------------------------------------- render geometry
def build_triangles(result, mode="physics", ground_size=(27.0, 19.0)):
    """Material-keyed Z-up triangle soup for a PlacementResult.

    mode="physics": bases where physics rested them.
    mode="flat":    same scatter xy/yaw/scale, every base at z=0
                    (the no-physics baseline: plinth copies buried).
    Returns {material_key: [triangle, ...]} incl. ground + plinths.
    """
    if mode not in ("physics", "flat"):
        raise ValueError(f"mode must be physics|flat, got {mode!r}")
    by_mat = {}

    def add(key, tri):
        by_mat.setdefault(key, []).append(tri)

    gw, gd = ground_size
    gkey = ("#7a8a5a", 0.95, 0.0, "#000000", 0.0)
    add(gkey, ((-gw / 2, -gd / 2, 0), (gw / 2, -gd / 2, 0),
               (gw / 2, gd / 2, 0)))
    add(gkey, ((-gw / 2, -gd / 2, 0), (gw / 2, gd / 2, 0),
               (-gw / 2, gd / 2, 0)))
    for p in result.plinths:
        part = _p("box", (p["size"][0], p["size"][1], p["top"]),
                  (p["center"][0], p["center"][1], p["top"] / 2),
                  p["color"], 0.9)
        key = (p["color"], 0.9, 0.0, "#000000", 0.0)
        for tri in _part_triangles(part):
            add(key, tri)
    cache = {name: asset_triangles(name) for name in ASSETS}
    for rec in result.instances:
        if mode == "physics":
            bx, by, bz = rec["base"]
        else:
            bx, by, bz = rec["scatter_xy"][0], rec["scatter_xy"][1], 0.0
        a = math.radians(rec["yaw"])
        ca, sa, s = math.cos(a), math.sin(a), rec["scale"]
        for key, tri in cache[rec["variant"]]:
            add(key, tuple(
                (bx + (x * ca - y * sa) * s,
                 by + (x * sa + y * ca) * s, bz + z * s)
                for x, y, z in tri))
    return by_mat


def peak_rss_mib():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF)
                     .ru_maxrss / 1024, 1)
    except Exception:  # pragma: no cover
        return None
