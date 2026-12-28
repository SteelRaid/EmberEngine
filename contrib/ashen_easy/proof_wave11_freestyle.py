"""Wave11 proof: Freestyle line art (freestyle.py).

Scene: cube + sphere + cylinder + torus (raw verts/faces). Panels: toon
(flat fill + thick outline + thin crease), silhouette only, crease only,
hidden-line dashed (CAD), blueprint (white on blue), custom taper/dash
line sets. Ground truths asserted: cube = 12 welded ridge edges, 6
silhouette, 9 visible / 3 hidden segments; sphere silhouette is ONE
closed chain and round (radius spread < 14%); cylinder crease count drops
when crease_angle passes the 15deg facet angle; dashed ink < solid ink;
SVG path count == stroke count and carries the dash. Writes
proof/wave11_freestyle.png + .json + wave11_freestyle.svg.
Run: python proof_wave11_freestyle.py
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from ashen_easy.freestyle import (LineSet, LineStyle, classify_edges,  # noqa: E402
                                  line_art)
from ashen_easy.scene_graph import (box_mesh, cylinder_mesh,  # noqa: E402
                                    sphere_mesh)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 640, 480


def torus(name="Ring", major=0.55, minor=0.2, seg=40, sides=18,
          at=(0.1, -1.7, 0.62), tilt_deg=68):
    verts, faces = [], []
    tilt = math.radians(tilt_deg)
    for i in range(seg):
        u = math.tau * i / seg
        for j in range(sides):
            v = math.tau * j / sides
            x = (major + minor * math.cos(v)) * math.cos(u)
            y = (major + minor * math.cos(v)) * math.sin(u)
            z = minor * math.sin(v)
            y, z = y * math.cos(tilt) - z * math.sin(tilt), \
                y * math.sin(tilt) + z * math.cos(tilt)
            verts.append((x + at[0], y + at[1], z + at[2]))
    for i in range(seg):
        for j in range(sides):
            a, b = i * sides + j, ((i + 1) % seg) * sides + j
            faces.append((a, b, b + (j + 1) % sides - j,
                          a + (j + 1) % sides - j))
    return {"name": name, "vertices": verts, "faces": faces,
            "color": (0.9, 0.65, 0.2)}


def scene():
    return [
        {"mesh": box_mesh("Cube", size=(1.4, 1.4, 1.4)),
         "color": (0.85, 0.45, 0.3)},
        {"mesh": sphere_mesh("Ball", radius=0.8, segments=40, rings=26),
         "at": (1.95, 0.1, 0), "color": (0.35, 0.55, 0.85)},
        {"mesh": cylinder_mesh("Can", radius=0.45, height=1.6, sides=36),
         "at": (-1.95, 0.35, 0), "color": (0.4, 0.75, 0.45)},
        torus(),
    ]


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    meshes = scene()

    # --- ground truths on primitives
    cube_edges = classify_edges([box_mesh("C", size=(1.4, 1.4, 1.4))])
    assert len(cube_edges) == 12
    assert all("ridge" in e["types"] for e in cube_edges)
    assert sum("silhouette" in e["types"] for e in cube_edges) == 6
    cube = line_art([box_mesh("C", size=(1.4, 1.4, 1.4))], width=W, height=H)
    assert cube.counts()["segments_kept"] == 9
    assert cube.counts()["segments_hidden"] == 3

    ball = line_art([sphere_mesh("B", radius=0.8, segments=48, rings=32)],
                    style="silhouette", width=W, height=H, target=(0, 0, 0.8))
    assert len(ball.strokes) == 1 and len(ball.strokes[0].points2d) > 60
    pts = ball.strokes[0].points2d
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    radii = [math.hypot(p[0] - cx, p[1] - cy) for p in pts]
    roundness = (max(radii) - min(radii)) / (sum(radii) / len(radii))
    assert roundness < 0.14, roundness

    can = cylinder_mesh("Can", radius=0.5, height=1.6, sides=24)
    crease_counts = {}
    for ang in (10, 30):
        art = line_art([can], line_sets=[LineSet("c", ("crease",),
                                                 crease_angle=ang)],
                       width=W, height=H)
        crease_counts[ang] = art.counts()["segments_kept"]
    assert crease_counts[10] > crease_counts[30] * 1.3, crease_counts

    # --- panels
    panels = []
    toon = line_art(meshes, style="toon", width=W, height=H)
    panels.append((toon.render(fill=True),
                   f"toon: fill + outline/crease ({toon.counts()['strokes']} strokes)"))
    sil = line_art(meshes, style="silhouette", width=W, height=H)
    panels.append((sil.render(), "silhouette/contour only"))
    cre = line_art(meshes, style="crease", width=W, height=H)
    panels.append((cre.render(), "crease + border only (no silhouette)"))
    hid = line_art(meshes, style="hidden_dashed", width=W, height=H)
    panels.append((hid.render(fill=True),
                   "hidden lines dashed (CAD x-ray)"))
    blue = line_art(meshes, style="blueprint", width=W, height=H)
    panels.append((blue.render(background=(0.05, 0.15, 0.45)),
                   "blueprint: white on blue"))
    custom = line_art(meshes, line_sets=[
        LineSet("Brush", ("contour",),
                LineStyle(thickness=7, taper=(1.7, 0.15), depth_scale=0.6)),
        LineSet("Stitch", ("crease", "border"),
                LineStyle(color="red", thickness=2.2, dash=(9, 6)))],
        width=W, height=H)
    panels.append((custom.render(),
                   "custom: tapered brush contour + red dashed crease"))

    # dashed really is less ink than solid, blueprint really is white lines
    solid = line_art([box_mesh("C", size=(1.4, 1.4, 1.4))],
                     line_sets=[LineSet("s", ("crease",),
                                        LineStyle(thickness=4))],
                     width=W, height=H)
    dashed = line_art([box_mesh("C", size=(1.4, 1.4, 1.4))],
                      line_sets=[LineSet("d", ("crease",),
                                         LineStyle(thickness=4, dash=(6, 6)))],
                      width=W, height=H)
    ink = lambda a: int((a.render().mean(axis=2) < 0.5).sum())  # noqa: E731
    assert ink(dashed) < ink(solid) * 0.75
    assert int((panels[4][0].mean(axis=2) > 0.8).sum()) > 1000
    # torus inner hole must produce its own contour stroke(s)
    ring = [s for s in sil.strokes if s.object == "Ring"]
    assert len(ring) >= 2, [repr(s) for s in sil.strokes]

    svg_path = hid.save_svg(PROOF / "wave11_freestyle.svg")
    svg = Path(svg_path).read_text()
    assert svg.count("<path") == len(hid.strokes)
    assert "stroke-dasharray" in svg

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Wave11 Freestyle line art: classified edges + BVH "
                 "hidden-line removal + chained strokes", fontsize=12)
    fig.tight_layout()
    fig.savefig(PROOF / "wave11_freestyle.png", dpi=110)
    plt.close(fig)

    stats = {
        "cube_edges": len(cube_edges), "cube_silhouette": 6,
        "cube_visible_segments": 9, "cube_hidden_segments": 3,
        "sphere_silhouette_strokes": len(ball.strokes),
        "sphere_silhouette_points": len(pts),
        "sphere_radius_spread_frac": round(roundness, 4),
        "cylinder_crease_segments": crease_counts,
        "toon": toon.counts(), "silhouette": sil.counts(),
        "hidden_dashed": hid.counts(), "custom": custom.counts(),
        "ring_contour_strokes": len(ring),
        "svg_paths": svg.count("<path"),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (PROOF / "wave11_freestyle.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print("wrote", PROOF / "wave11_freestyle.png", "+ .json + .svg")


if __name__ == "__main__":
    main()
