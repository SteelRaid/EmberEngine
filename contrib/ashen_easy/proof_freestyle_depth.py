"""Freestyle depth proof: silhouette / crease / material boundary.

Panels: two-material cube (boundary loop + per-material fill), coplanar
checker (boundary with zero dihedral, slot colours), striped cylinder
(boundary vs crease as separate coloured line sets), sphere+cube
silhouettes (analytic radius), shallow roof (20deg crease, angle gate),
ortho occlusion cut (bisected to the occluder's exact edge).
Ground truths asserted; writes proof/freestyle_depth.png + .json + .svg.
Run: python proof_freestyle_depth.py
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
from ashen_easy.scene_graph import (IndexedMesh, box_mesh,  # noqa: E402
                                    cylinder_mesh, sphere_mesh)

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 640, 480


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    panels, stats = [], {}

    # 1. two-material cube: top loop is the only material boundary
    cube = {"mesh": box_mesh("Cube", size=(1.4, 1.4, 1.4)),
            "face_materials": [0, 1, 0, 0, 0, 0],
            "material_colors": {0: "#3366cc", 1: "#cc3333"}}
    mb_edges = [e for e in classify_edges([cube])
                if "material_boundary" in e["types"]]
    assert len(mb_edges) == 4 and all(e["materials"] == [0, 1]
                                      for e in mb_edges)
    art = line_art([cube], line_sets=[
        LineSet("Outline", ("silhouette", "border"), LineStyle(thickness=4)),
        LineSet("Boundary", ("material_boundary",),
                LineStyle(color="#ffd23f", thickness=5))], width=W, height=H)
    boundary = [s for s in art.strokes if s.line_set == "Boundary"]
    assert len(boundary) == 1 and boundary[0].materials == {0, 1}
    img = art.render(fill=True)
    red = int(((img[:, :, 0] > 0.55) & (img[:, :, 2] < 0.45)).sum())
    blue = int(((img[:, :, 2] > 0.5) & (img[:, :, 0] < 0.45)).sum())
    assert red > 1000 and blue > 1000, (red, blue)
    panels.append((img, "material boundary: red top / blue sides, "
                        "yellow boundary loop"))
    stats["cube_boundary_edges"] = len(mb_edges)
    stats["cube_fill_px"] = {"red_top": red, "blue_sides": blue}

    # 2. coplanar checker: boundary with dihedral 0, no crease at all
    verts = [(x, y, 0) for y in (-1, 0, 1) for x in (-1, 0, 1)]
    faces = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]
    checker = IndexedMesh("Chk", verts, faces, face_materials=[0, 1, 1, 0],
                          material_slots=[{"name": "dark", "color": "#2b2b3a"},
                                          {"name": "light",
                                           "color": "#e8e3d5"}])
    edges = classify_edges([checker])
    mb = [e for e in edges if "material_boundary" in e["types"]]
    assert len(mb) == 4 and all(e["dihedral_deg"] == 0 for e in mb)
    assert not any("crease" in e["types"] for e in edges)
    art = line_art([checker], line_sets=[
        LineSet("Border", ("border",), LineStyle(thickness=3.5)),
        LineSet("Boundary", ("material_boundary",),
                LineStyle(color="red", thickness=4))],
        width=W, height=H, target=(0, 0, 0))
    assert art.counts()["segments_kept"] == 12    # 8 border + 4 boundary
    panels.append((art.render(fill=True),
                   "coplanar checker: boundary cross, zero crease, "
                   "slot colours"))
    stats["checker_boundary_edges"] = len(mb)

    # 3. striped cylinder: boundary (red) vs crease (ink) line sets
    can = {"mesh": cylinder_mesh("Can", radius=0.55, height=1.7, sides=24),
           "face_materials": [i % 2 for i in range(24)] + [0, 0],
           "material_colors": {0: "#7fb069", 1: "#ece4b7"}}
    edges = classify_edges([can])
    n_mb = sum("material_boundary" in e["types"] for e in edges)
    n_crease = sum("crease" in e["types"] for e in edges)
    assert n_mb == 48 and n_crease == 48, (n_mb, n_crease)  # rims only
    art = line_art([can], line_sets=[
        LineSet("Crease", ("crease", "silhouette"), LineStyle(thickness=3)),
        LineSet("Boundary", ("material_boundary",),
                LineStyle(color="red", thickness=2.2))], width=W, height=H)
    panels.append((art.render(fill=True),
                   "striped cylinder: red material stripes, ink crease rims"))
    stats["cylinder"] = {"boundary_edges": n_mb, "crease_edges": n_crease,
                         **art.counts()}

    # 4. silhouettes: sphere radius vs analytic asin(r/D), cube hexagon
    ball = sphere_mesh("Ball", radius=0.8, segments=64, rings=40)
    art = line_art([ball, {"mesh": box_mesh("Cube", size=(1.1, 1.1, 1.1)),
                           "at": (2.0, 0.4, 0), "color": (0.85, 0.55, 0.3)}],
                   style="silhouette", width=W, height=H, target=(0.6, 0, 0.8))
    sphere = [s for s in art.strokes if s.object == "Ball"]
    assert len(sphere) == 1
    solo = line_art([ball], style="silhouette", width=W, height=H,
                    target=(0, 0, 0.8))
    pts = solo.strokes[0].points2d
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    radii = [math.hypot(p[0] - cx, p[1] - cy) for p in pts]
    dist = math.dist((4.5, -6.5, 3.2), (0, 0, 0.8))
    predicted = (H / 2) / math.tan(math.radians(20)) \
        * math.tan(math.asin(0.8 / dist))
    mean_r = sum(radii) / len(radii)
    assert abs(mean_r - predicted) < 0.03 * predicted, (mean_r, predicted)
    cube_sil = line_art([box_mesh("C", size=(1, 1, 1))], line_sets=[
        LineSet("s", ("silhouette",))], width=W, height=H)
    assert len(cube_sil.strokes) == 1
    assert len(cube_sil.strokes[0].points2d) == 7   # closed hexagon
    assert cube_sil.strokes[0].types == {"silhouette"}
    panels.append((art.render(fill=True),
                   "silhouette only: sphere ring + cube hexagon"))
    stats["sphere_silhouette"] = {"points": len(pts),
                                  "radius_px": round(mean_r, 2),
                                  "predicted_px": round(predicted, 2)}

    # 5. shallow roof: 20deg dihedral crease, gated by crease_angle
    h = math.tan(math.radians(10))
    roof = IndexedMesh("Roof",
                       [(-1.4, -1, 0), (0, -1, h), (1.4, -1, 0),
                        (-1.4, 1, 0), (0, 1, h), (1.4, 1, 0)],
                       [(0, 1, 4, 3), (1, 2, 5, 4)])
    inner = [e for e in classify_edges([roof]) if e["faces"] == 2]
    # wider roof -> shallower: dihedral = 2*atan(h/1.4)
    expected = 2 * math.degrees(math.atan(h / 1.4))
    assert abs(inner[0]["dihedral_deg"] - expected) < 1e-6
    kept = {}
    for angle in (5, 30):
        a = line_art([roof], line_sets=[
            LineSet("c", ("crease",), crease_angle=angle)],
            width=W, height=H, target=(0, 0, 0))
        kept[angle] = a.counts()["edges_selected"]
    assert kept == {5: 1, 30: 0}, kept
    art = line_art([roof], line_sets=[
        LineSet("Border", ("border",), LineStyle(thickness=3)),
        LineSet("Crease", ("crease",),
                LineStyle(color="red", thickness=5), crease_angle=5)],
        width=W, height=H, target=(0, 0, 0))
    panels.append((art.render(fill=True),
                   f"shallow roof: {expected:.1f}deg ridge crease "
                   "(red, angle-gated)"))
    stats["roof"] = {"dihedral_deg": round(expected, 3), "kept": kept}

    # 6. occlusion cut bisected onto the occluder's exact edge (ortho)
    bar = {"mesh": box_mesh("Bar", size=(6, 0.2, 0.2)), "at": (0, 0, -0.1)}
    occ = {"mesh": box_mesh("Occ", size=(0.5, 0.2, 1.0)), "at": (0, -1, -0.5)}
    art = line_art([bar, occ], line_sets=[
        LineSet("Bar", ("crease",), objects=["Bar"]),
        LineSet("Occ", ("silhouette", "border", "crease"),
                LineStyle(color="red", thickness=3), objects=["Occ"])],
        eye=(0, -10, 0), target=(0, 0, 0), ortho=True, ortho_scale=4,
        width=800, height=400)
    xs = sorted({round(x, 1) for s in art.strokes if s.object == "Bar"
                 for x, _y in s.points2d})
    assert any(abs(x - 375) < 2.5 for x in xs), xs
    assert any(abs(x - 425) < 2.5 for x in xs), xs
    assert not any(378 < x < 422 for x in xs), xs
    panels.append((art.render(fill=True),
                   "occlusion cut at exact occluder edge (375/425 px)"))
    stats["occlusion_cut_xs"] = xs

    svg = art.save_svg(PROOF / "freestyle_depth.svg")
    assert 'data-materials=' in Path(svg).read_text()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Freestyle depth: silhouette / crease / material boundary",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(PROOF / "freestyle_depth.png", dpi=110)
    plt.close(fig)

    stats["seconds"] = round(time.perf_counter() - t0, 2)
    (PROOF / "freestyle_depth.json").write_text(json.dumps(stats, indent=1,
                                                           default=str))
    print(json.dumps(stats, indent=1, default=str))
    print("wrote", PROOF / "freestyle_depth.png", "+ .json + .svg")


if __name__ == "__main__":
    main()
