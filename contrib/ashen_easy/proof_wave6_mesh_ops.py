"""Wave-6 proof: Boolean / Remesh / Subdivision nodes + mesh_ops.

Asserts analytic volumes (offset unit cubes: union 1.5, difference
0.5, intersect 0.5), watertightness (closed, Euler 2, no flipped
edges), exact subdivision counts, node-graph + JSON round-trip, and
loud error paths; draws a labelled contact sheet (painter's-algorithm
projection of the actual result meshes, slot colours, flat shading --
not a GPU render):

    python3 proof_wave6_mesh_ops.py
    -> proof/wave6_mesh_ops.png, proof/wave6_mesh_ops.json
"""
import json
import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ashen_easy.geometry_nodes import (  # noqa: E402
    Geometry, GeometryNodeError, GeometryNodes, transform_geometry,
)
from ashen_easy.mesh_ops import (  # noqa: E402
    MeshOpError, boolean, is_closed, manifold_report, mesh_volume,
    remesh, subdivide,
)
from ashen_easy.scene_graph import (  # noqa: E402
    box_mesh, plane_mesh, sphere_mesh,
)

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
PANEL_W, PANEL_H, LABEL_H = 420, 320, 24
NAMED = {"gold": (212, 160, 32), "red": (190, 60, 50),
         "blue": (60, 110, 200), "sage": (140, 170, 130),
         "teal": (40, 160, 160), "purple": (150, 80, 160)}


def slot_rgb(mesh, fi):
    slot = mesh.material_slots[mesh.face_materials[fi]]
    colour = slot.material.get("color") if slot.material else None
    if isinstance(colour, str) and colour.startswith("#"):
        return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return NAMED.get(colour, (165, 165, 165))


def draw_mesh(draw, ox, oy, mesh, wire=False):
    """Isometric painter projection, flat-shaded by face normal."""
    lo, hi = mesh.bounds()
    centre = [(lo[a] + hi[a]) / 2 for a in range(3)]
    span = max(hi[a] - lo[a] for a in range(3)) or 1.0
    scale = min(PANEL_W, PANEL_H - LABEL_H) * 0.72 / span
    ca, sa = math.cos(math.radians(35)), math.sin(math.radians(35))

    def project(p):
        x, y, z = (p[a] - centre[a] for a in range(3))
        return (PANEL_W / 2 + (x * ca - y * sa) * scale,
                (PANEL_H - LABEL_H) / 2 - (z - 0.42 * (x * sa + y * ca))
                * scale)

    def depth(p):
        return p[0] * sa + p[1] * ca - 0.42 * p[2]

    faces = []
    for fi, face in enumerate(mesh.faces):
        pts = [mesh.vertices[i] for i in face]
        normal = mesh.face_normal(fi)
        light = 0.45 + 0.55 * abs(normal[0] * 0.4 + normal[1] * -0.3
                                   + normal[2] * 0.85)
        base = slot_rgb(mesh, fi)
        colour = tuple(min(255, int(c * light)) for c in base)
        faces.append((sum(depth(p) for p in pts) / len(pts),
                      [project(p) for p in pts], colour))
    for _d, poly, colour in sorted(faces, key=lambda f: f[0]):
        draw.polygon([(ox + x, oy + y) for x, y in poly], fill=colour,
                     outline=(35, 40, 45) if wire else None)


def moved(mesh, dx=0.0, dz=0.0):
    return transform_geometry(Geometry(mesh=mesh),
                              translate=(dx, 0, dz)).mesh


def main():
    started = time.perf_counter()
    stats = {}

    # analytic boolean: unit cubes offset 0.5 -> overlap exactly 0.5
    a = box_mesh("A", size=(1, 1, 1))
    b = moved(box_mesh("B", size=(1, 1, 1)), dx=0.5)
    for op, expected in (("union", 1.5), ("difference", 0.5),
                         ("intersect", 0.5)):
        t = time.perf_counter()
        out = boolean(a, b, operation=op, resolution=40)
        report = manifold_report(out)
        assert report["closed"] and report["euler"] == 2, (op, report)
        assert report["flipped_edges"] == 0, (op, report)
        assert abs(mesh_volume(out) - expected) < 0.04, \
            (op, mesh_volume(out))
        stats[f"boolean_{op}"] = {
            "volume": round(mesh_volume(out), 4), "expected": expected,
            "faces": len(out.faces), "closed": True,
            "seconds": round(time.perf_counter() - t, 2)}

    # node graph: gold cube carved by red sphere (cavity takes slot 1)
    g = GeometryNodes("carve")
    cube = g.cube(size=(2, 2, 2), color="gold")
    ball = g.transform(g.sphere(radius=0.8, segments=24, rings=16,
                                color="red"), translate=(0, 0, 0.7))
    carved = g.evaluate(g.boolean(cube, ball, operation="difference",
                                  resolution=40)).mesh
    assert is_closed(carved) and set(carved.face_materials) == {0, 1}
    assert 5.8 < mesh_volume(carved) < 6.4, mesh_volume(carved)
    restored = GeometryNodes.from_dict(json.loads(json.dumps(g.to_dict())))
    assert abs(mesh_volume(restored.evaluate().mesh)
               - mesh_volume(carved)) < 1e-9
    stats["node_difference"] = {"volume": round(mesh_volume(carved), 3),
                                "faces": len(carved.faces),
                                "slots_used": [0, 1], "json_round_trip": True}

    # smooth union of two spheres blends (volume above plain union)
    s1 = sphere_mesh("S1", radius=0.55, segments=24, rings=16,
                     color="teal")
    s2 = moved(sphere_mesh("S2", radius=0.55, segments=24, rings=16,
                           color="purple"), dx=0.85, dz=0.0)
    plain = boolean(s1, s2, operation="union", resolution=40)
    smooth = boolean(s1, s2, operation="union", resolution=40, smooth=0.3)
    assert is_closed(smooth)
    assert mesh_volume(smooth) > mesh_volume(plain) + 0.03
    stats["smooth_union"] = {"volume": round(mesh_volume(smooth), 3),
                             "plain_volume": round(mesh_volume(plain), 3),
                             "faces": len(smooth.faces)}

    # subdivision: exact counts, all three modes, open-mesh boundary
    cube2 = box_mesh("Cube", size=(1.6, 1.6, 1.6), color="blue")
    cc = subdivide(cube2, levels=2)
    assert (len(cc.faces), is_closed(cc)) == (96, True)
    assert len(cc.uv_layers["UVMap"]) == cc.corner_count
    loop = subdivide(cube2, levels=1, mode="loop")
    assert len(loop.faces) == 48 and is_closed(loop)
    simple = subdivide(cube2, levels=2, mode="simple")
    assert abs(mesh_volume(simple) - 1.6 ** 3) < 1e-6
    plane = subdivide(plane_mesh("P", size=(2, 2)), levels=1)
    assert plane.bounds() == ((-1.0, -1.0, 0.0), (1.0, 1.0, 0.0))
    stats["subdivision"] = {
        "catmull_clark_faces": len(cc.faces),
        "catmull_clark_volume": round(mesh_volume(cc), 3),
        "loop_faces": len(loop.faces),
        "simple_volume_exact": round(mesh_volume(simple), 4)}

    # voxel remesh of a sphere: volume/bounds kept, uniform quads
    ball2 = sphere_mesh("Ball", radius=0.8, segments=24, rings=16,
                        color="sage")
    remeshed = remesh(ball2, resolution=40, smooth_iterations=1)
    assert is_closed(remeshed)
    assert all(len(f) == 4 for f in remeshed.faces)
    assert abs(mesh_volume(remeshed) - mesh_volume(ball2)) < 0.1
    stats["voxel_remesh"] = {"volume": round(mesh_volume(remeshed), 3),
                             "source_volume": round(mesh_volume(ball2), 3),
                             "faces": len(remeshed.faces)}

    # error paths are loud, with fixes
    errors = {}
    for label, fn in {
            "open_mesh_boolean": lambda: boolean(plane_mesh("P"), a),
            "bad_operation": lambda: boolean(a, b, operation="xor"),
            "disjoint_intersect": lambda: boolean(
                a, moved(b, dx=9), operation="intersect"),
            "grid_cap": lambda: boolean(a, b, resolution=400),
            "bad_levels": lambda: subdivide(a, levels=9),
            "node_open_boolean": _bad_graph}.items():
        try:
            fn()
        except (MeshOpError, GeometryNodeError) as exc:
            errors[label] = str(exc)[:90]
    assert len(errors) == 6, errors
    stats["errors"] = errors
    stats["total_seconds"] = round(time.perf_counter() - started, 2)

    panels = [
        ("BOOLEAN difference node: cube - sphere (red cavity)", carved,
         False),
        ("BOOLEAN smooth union: two spheres, smooth=0.3", smooth, False),
        ("SUBDIVISION Catmull-Clark cube, levels=2 (96 quads)", cc, True),
        ("REMESH voxel sphere, resolution=40 (uniform quads)", remeshed,
         True),
    ]
    image = Image.new("RGB", (PANEL_W * 2, PANEL_H * 2), (24, 26, 30))
    draw = ImageDraw.Draw(image)
    for n, (label, mesh, wire) in enumerate(panels):
        ox, oy = (n % 2) * PANEL_W, (n // 2) * PANEL_H
        draw_mesh(draw, ox, oy + LABEL_H, mesh, wire=wire)
        draw.text((ox + 10, oy + 5), label, font=FONT, fill=(235, 235, 235))
    PROOF.mkdir(exist_ok=True)
    image.save(PROOF / "wave6_mesh_ops.png")
    (PROOF / "wave6_mesh_ops.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("proof ->", PROOF / "wave6_mesh_ops.png")


def _bad_graph():
    g = GeometryNodes("bad")
    return g.evaluate(g.boolean(g.plane(size=(2, 2)),
                                g.cube(size=(1, 1, 1))))


if __name__ == "__main__":
    main()
