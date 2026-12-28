"""Unseen proof: GN fields/zones/sim depth wave.

A scene no test builds: a spiral terraced orchard whose tree growth
comes from a noise field -> map-range -> blur -> grouped accumulate
(terrace heights) -> foreach-element placement with a state counter,
plus a bouncing-rain simulation zone (substeps, state bounce count,
bake_frames trails).  Asserts determinism + graph JSON round-trip,
draws a 3-panel contact sheet from the actual geometry:

    python3 proof_geometry_nodes_depth.py
    -> proof/geometry_nodes_depth.png, proof/geometry_nodes_depth.json
"""
import json
import math
import random
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.geometry_nodes import (  # noqa: E402
    Geometry, GeometryNodes, SimulationZone, attribute_field,
    cone_mesh, field_statistics, foreach_zone, index_of_nearest,
    sample_nearest, transform_geometry,
)
from ashen_easy.scatter import PointCloud  # noqa: E402
from ashen_easy.scene_graph import box_mesh  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
PANEL_W, PANEL_H, LABEL_H = 460, 340, 24

SUBFEATURES = [
    "edges domain", "corners domain", "domain aliases",
    "attribute interpolation between mesh domains",
    "normal field", "id field", "noise fBm field",
    "switch field", "map-range field", "float-curve field",
    "captured-values field", "random bool/vector/int kinds",
    "extra math ops (atan2/log/snap/pingpong/smooth-min-max/wrap/"
    "sign/round/trunc/fraction/exp/trig/radians/degrees/inverse-sqrt)",
    "vector rotate/reflect/project/distance fields",
    "equal with epsilon", "field statistics (scalar+vector+selection)",
    "accumulate leading/trailing/total grouped",
    "sample index clamp/wrap/error", "evaluate at index",
    "index of nearest", "sample nearest",
    "blur attribute points kNN", "blur attribute mesh topology",
    "convert/interpolate domain values", "capture attribute function",
    "store attribute on corners", "delete faces by selection field",
    "delete vertices by selection field",
    "set position on vertices", "instance pick field",
    "domain size node", "field statistics/accumulate/sample/nearest/"
    "blur/interpolate/switch/noise/map-range/curve/normal/id nodes",
    "foreach geometry element zone (points/instances/vertices/faces)",
    "foreach selection", "zone state sockets (repeat/sim/foreach)",
    "repeat break", "nested zone parent values",
    "simulation substeps", "simulation frame cache + seek",
    "bake_frames / simulate_frames",
]


def orchard_graph():
    """Spiral points -> noise growth -> blur -> grouped accumulate
    terrace height -> lifted points.  Pure graph, JSON round-trips."""
    positions, sectors = [], []
    for i in range(42):
        angle = i * 0.62
        radius = 1.2 + i * 0.16
        positions.append((radius * math.cos(angle),
                          radius * math.sin(angle), 0.0))
        sectors.append(i // 14)
    g = GeometryNodes("terraced_orchard")
    pts = g.points(positions=positions, attributes={"sector": sectors})
    growth = g.field_map_range(g.field_noise(seed=11, scale=0.35,
                                             octaves=4),
                               from_min=0, from_max=1,
                               to_min=0.55, to_max=1.6)
    pts = g.store_attribute(pts, growth, name="growth")
    pts = g.blur_attribute(pts, g.field_attribute(name="growth"),
                           name="growth_soft", neighbors=3, weight=0.45,
                           iterations=2)
    terrace = g.accumulate_field(
        pts, g.field_constant(value=0.11),
        group=g.field_attribute(name="sector"), output="leading")
    pts = g.store_attribute(pts, terrace, name="terrace")
    lift = g.field_vector(z=g.field_attribute(name="terrace"))
    pts = g.set_position(pts, offset_field=lift)
    g.set_output(pts)
    return g


def plant_trees(points_geo):
    """Foreach element: one tree per point, sized by growth_soft,
    state counter proves every element ran exactly once."""
    def body(element, zone):
        growth = zone["attributes"]["growth_soft"]
        x, y, z = zone["position"]
        trunk = transform_geometry(
            Geometry(mesh=box_mesh("Trunk", size=(0.14, 0.14,
                                                  0.9 * growth),
                                   color="#6d4c41")),
            translate=(x, y, z))
        canopy = transform_geometry(
            Geometry(mesh=cone_mesh("Canopy", radius=0.55 * growth,
                                    height=1.7 * growth, sides=10,
                                    color="#2e7d32" if growth > 1.0
                                    else "#66bb6a")),
            translate=(x, y, z + 0.75 * growth))
        return trunk.joined(canopy), \
            {"placed": zone["state"]["placed"] + 1}

    return foreach_zone(points_geo, body, state={"placed": 0},
                        return_state=True)


def rain_sim():
    rng = random.Random(23)
    positions = [(rng.uniform(-7, 7), rng.uniform(-3, 3),
                  rng.uniform(3.5, 7.5)) for _ in range(60)]
    initial = Geometry(points=PointCloud(
        positions, {"vz": [rng.uniform(-1.5, 0) for _ in positions]}))

    def fall(geo, zone):
        dt = zone["delta_time"]
        bounces = zone["state"]["bounces"]
        pos, vel = [], []
        for (x, y, z), vz in zip(geo.points.positions,
                                 geo.points.attributes["vz"]):
            vz -= 9.8 * dt
            z += vz * dt
            if z < 0.05:
                z, vz = 0.05, -vz * 0.55
                bounces += 1
            pos.append((x, y, z))
            vel.append(vz)
        return Geometry(points=PointCloud(pos, {"vz": vel})), \
            {"bounces": bounces}

    zone = SimulationZone(initial, fall, dt=1 / 24, substeps=3,
                          cache=True, state={"bounces": 0})
    frames = zone.bake_frames(36)
    return zone, frames


def hex_rgb(value, fallback=(150, 150, 150)):
    if isinstance(value, str) and value.startswith("#") \
            and len(value) == 7:
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    return fallback


def draw_mesh(draw, ox, oy, mesh, project, depth):
    faces = []
    for fi, face in enumerate(mesh.faces):
        pts = [mesh.vertices[i] for i in face]
        slot = mesh.material_slots[mesh.face_materials[fi]]
        faces.append((depth(pts), [project(p) for p in pts],
                      hex_rgb(slot.material.get("color"))))
    for _d, poly, colour in sorted(faces, key=lambda f: f[0]):
        draw.polygon([(ox + x, oy + y) for x, y in poly], fill=colour,
                     outline=(25, 35, 25))


def main():
    started = time.perf_counter()
    graph = orchard_graph()
    points = graph.evaluate()
    restored = GeometryNodes.from_dict(
        json.loads(json.dumps(graph.to_dict()))).evaluate()
    assert restored.points.positions == points.points.positions
    assert restored.points.attributes == points.points.attributes

    growth = field_statistics(attribute_field("growth_soft"), points)
    assert growth["count"] == 42 and 0.5 < growth["mean"] < 1.65
    terraces = points.points.attributes["terrace"]
    assert terraces[0] == 0.0 and terraces[14] == 0.0  # group restart
    assert abs(terraces[13] - 13 * 0.11) < 1e-9

    orchard, state = plant_trees(points)
    assert state == {"placed": 42}
    assert len(orchard.mesh.faces) == 42 * (6 + 11)  # trunk+cone(10)
    again, _ = plant_trees(points)
    assert again.mesh.vertices == orchard.mesh.vertices  # deterministic

    nearest_idx, nearest_dist = index_of_nearest(points, (0, 0, 0))
    nearest_growth = sample_nearest("growth_soft", points, (0, 0, 0))

    zone, frames = rain_sim()
    assert len(frames) == 37
    assert zone.state["bounces"] > 0
    assert all(z >= 0.05 for _x, _y, z in frames[-1].points.positions)
    assert zone.seek(18).points.positions == frames[18].points.positions
    assert zone.seek(36).points.positions == frames[36].points.positions

    image = Image.new("RGB", (PANEL_W * 3, PANEL_H + LABEL_H),
                      (18, 22, 28))
    draw = ImageDraw.Draw(image)
    mesh = orchard.mesh
    scale = 26.0
    draw_mesh(draw, PANEL_W // 2, PANEL_H - 30, mesh,
              lambda p: (p[0] * scale, -(p[2] + p[1] * 0.18) * scale),
              lambda pts: sum(p[1] for p in pts))
    draw_mesh(draw, PANEL_W + PANEL_W // 2, PANEL_H // 2, mesh,
              lambda p: (p[0] * scale, p[1] * scale),
              lambda pts: -sum(p[2] for p in pts))
    # rain trails: every frame's drops, side view, fading by frame
    for fi, frame in enumerate(frames):
        shade = 60 + int(180 * fi / max(len(frames) - 1, 1))
        for x, _y, z in frame.points.positions:
            px = PANEL_W * 2 + PANEL_W // 2 + x * 26
            py = PANEL_H - 30 - z * 34
            draw.ellipse([px - 2, py - 2, px + 2, py + 2],
                         fill=(shade // 3, shade // 2, shade))
    draw.line([PANEL_W * 2 + 30, PANEL_H - 32,
                PANEL_W * 3 - 30, PANEL_H - 32], fill=(120, 120, 120))
    for i, label in enumerate(
            ("orchard side: noise+blur+accumulate+foreach",
             "orchard top: spiral terraces",
             "rain sim trails: 36f, substeps=3, bounces")):
        draw.text((i * PANEL_W + 10, PANEL_H + 4), label,
                  fill=(230, 235, 240), font=FONT)
    PROOF.mkdir(exist_ok=True)
    image.save(PROOF / "geometry_nodes_depth.png")

    report = {
        "subfeatures_added": len(SUBFEATURES),
        "subfeatures": SUBFEATURES,
        "orchard": {"points": 42, "faces": len(orchard.mesh.faces),
                    "placed_state": state,
                    "growth_soft": {k: round(v, 4) if isinstance(
                        v, float) else v for k, v in growth.items()},
                    "terrace_max": round(max(terraces), 4),
                    "bounds": orchard.describe()["bounds"]},
        "nearest_to_origin": {"index": nearest_idx,
                              "distance": round(nearest_dist, 4),
                              "growth_soft": round(nearest_growth, 4)},
        "rain": {"particles": 60, "frames_baked": len(frames),
                 "substeps": 3, "bounces": zone.state["bounces"],
                 "cache_seek_exact": True},
        "graph_json_round_trip_identical": True,
        "deterministic": True,
        "total_s": round(time.perf_counter() - started, 3),
    }
    (PROOF / "geometry_nodes_depth.json").write_text(
        json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
