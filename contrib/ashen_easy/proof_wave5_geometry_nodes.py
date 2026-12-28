"""Wave-5 proof: Geometry Nodes lite (scatter/transform/join/instance).

Builds the forest preset graph, evaluates it, checks determinism +
JSON round-trip + scene-graph sharing + error paths with asserts,
times a 1000-instance graph, and draws a labelled contact sheet
(scatter points | realized forest top | realized forest side -- a
painter's-algorithm projection of the actual realized mesh, slot
colours, not a GPU render):

    python3 proof_wave5_geometry_nodes.py
    -> proof/wave5_geometry_nodes.png, proof/wave5_geometry_nodes.json
"""
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.geometry_nodes import (  # noqa: E402
    GeometryNodeError, GeometryNodes, forest_graph,
)

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
PANEL_W, PANEL_H, LABEL_H = 420, 320, 24


def hex_rgb(value, fallback=(160, 160, 160)):
    if isinstance(value, str) and value.startswith("#") and len(value) == 7:
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    return fallback


def draw_mesh(draw, ox, oy, mesh, project, depth_key):
    faces = []
    for fi, face in enumerate(mesh.faces):
        pts = [mesh.vertices[i] for i in face]
        slot = mesh.material_slots[mesh.face_materials[fi]]
        colour = hex_rgb(slot.material.get("color"))
        faces.append((depth_key(pts), [project(p) for p in pts], colour))
    for _depth, poly, colour in sorted(faces, key=lambda f: f[0]):
        draw.polygon([(ox + x, oy + y) for x, y in poly],
                     fill=colour, outline=(30, 40, 30))


def main():
    started = time.perf_counter()
    graph, out = forest_graph(count=70, seed=7)
    geo = graph.evaluate(out)
    desc = geo.describe()
    assert desc["instances"] == 70 + 17, desc       # trees + rocks
    assert desc["instance_meshes"] == 3, desc       # pine / oak / rock
    assert graph.describe() == {"name": "forest", "nodes": 16,
                                "links": 15, "output": "output",
                                "types": graph.describe()["types"]}

    # determinism + JSON round-trip give identical geometry
    again = forest_graph(count=70, seed=7)[0].evaluate()
    assert [i.position for i in again.instances] == \
        [i.position for i in geo.instances]
    restored = GeometryNodes.from_dict(
        json.loads(json.dumps(graph.to_dict()))).evaluate()
    assert restored.describe() == desc

    # realized bake + scene-graph sharing
    baked = geo.realized()
    assert baked.instances == [] and len(baked.mesh.faces) == \
        desc["instance_faces"] + desc["mesh_faces"]
    scene = geo.to_scene_graph()
    assert scene.describe()["meshes"] == 4          # ground+3 shared
    assert scene.check()["ok"]

    # error paths are loud, with fixes
    errors = {}
    for label, fn in {
            "cycle": lambda: _cycle(),
            "type_mismatch": _type_mismatch,
            "unknown_node": lambda: GeometryNodes().add_node("scater"),
    }.items():
        try:
            fn()
            raise AssertionError(f"{label} did not raise")
        except GeometryNodeError as exc:
            errors[label] = str(exc)

    # scale: 1000 instances evaluate + realize, timed
    t0 = time.perf_counter()
    big_graph, big_out = forest_graph(count=1000, seed=11,
                                      size=(80.0, 50.0))
    big = big_graph.evaluate(big_out)
    eval_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    big_baked = big.realized()
    realize_s = time.perf_counter() - t0
    assert len(big.instances) == 1250
    assert len(big_baked.mesh.faces) == \
        big.describe()["instance_faces"] + 1

    graph_desc, order = graph.describe(), graph.last_stats["order"]
    # ---- contact sheet ---------------------------------------------------
    img = Image.new("RGB", (PANEL_W * 3, PANEL_H + LABEL_H), (18, 22, 18))
    draw = ImageDraw.Draw(img)
    scatter_geo = graph.evaluate("tree_points")
    pts = scatter_geo.points.positions
    for x, y, _z in pts:
        px = (x / 24 + 0.5) * PANEL_W
        py = (0.5 - y / 16) * PANEL_H
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(120, 220, 120))
    draw.ellipse([PANEL_W / 2 - 52, PANEL_H / 2 - 52,
                  PANEL_W / 2 + 52, PANEL_H / 2 + 52],
                 outline=(220, 90, 90), width=2)    # avoid clearing
    mesh = baked.mesh
    draw_mesh(draw, PANEL_W, 0, mesh,
              lambda p: ((p[0] / 26 + 0.5) * PANEL_W,
                         (0.5 - p[1] / 18) * PANEL_H),
              lambda pts_: min(p[2] for p in pts_))
    draw_mesh(draw, PANEL_W * 2, 0, mesh,
              lambda p: ((p[0] / 26 + 0.5) * PANEL_W,
                         PANEL_H - p[2] / 6.5 * PANEL_H),
              lambda pts_: max(p[1] for p in pts_))
    labels = [f"scatter node: {len(pts)} pts, clearing r=3.5",
              f"join+instance: {desc['instances']} instances, "
              f"{desc['instance_meshes']} shared meshes (top)",
              f"realized: {len(mesh.faces)} faces, "
              f"{len(mesh.material_slots)} slots (side)"]
    for i, label in enumerate(labels):
        draw.rectangle([i * PANEL_W, PANEL_H, (i + 1) * PANEL_W,
                        PANEL_H + LABEL_H], fill=(10, 12, 10))
        draw.text((i * PANEL_W + 8, PANEL_H + 5), label,
                  fill=(235, 240, 235), font=FONT)
    PROOF.mkdir(exist_ok=True)
    png = PROOF / "wave5_geometry_nodes.png"
    img.save(png)

    report = {
        "graph": graph_desc,
        "evaluation_order": order,
        "geometry": desc,
        "realized_faces": len(baked.mesh.faces),
        "scene_graph": {k: scene.describe()[k] for k in
                        ("objects", "meshes", "evaluated")},
        "deterministic": True, "json_round_trip_identical": True,
        "errors_checked": errors,
        "scale_1250_instances": {
            "evaluate_s": round(eval_s, 3),
            "realize_s": round(realize_s, 3),
            "realized_faces": len(big_baked.mesh.faces)},
        "proof_png": png.name,
        "total_s": round(time.perf_counter() - started, 3),
    }
    (PROOF / "wave5_geometry_nodes.json").write_text(
        json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("OK", png)


def _type_mismatch():
    g = GeometryNodes()
    g.connect(g.value(value=1), g.transform(), "geometry")


def _cycle():
    g = GeometryNodes()
    a, b = g.transform(), g.transform()
    g.connect(a, b)
    g.connect(b, a)
    g.evaluate(b)


if __name__ == "__main__":
    main()
