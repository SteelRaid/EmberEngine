"""Wave11 proof: displacement + adaptive subdivision (displacement.py).

Panels: adaptive terrain (Gaussian bump, wireframe shows density
following curvature), uniform Simple subdivision displaced to the same
tolerance, adaptive displaced sphere.  Ground truths asserted:
error estimate <= tolerance, no non-manifold/flipped edges, Euler
preserved (disk 1 / sphere 2, sphere closed), bump peak exact,
adaptive faces < uniform/3.  Writes proof/wave11_displacement.png
+ .json.  Run from contrib/ashen_easy/: python proof_wave11_displacement.py
"""
import json
import math
import time
from pathlib import Path

from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from ashen_easy.displacement import adaptive_displace_report, displace  # noqa: E402
from ashen_easy.mesh_ops import mesh_volume, subdivide  # noqa: E402
from ashen_easy.scene_graph import plane_mesh, sphere_mesh  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BUMP = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))  # noqa: E731
TOL = 0.005


def panel(mesh, size=320, tilt=0.9):
    """Painter-shaded panel, orthographic, camera tilted about x."""
    img = Image.new("RGB", (size, size), (18, 20, 26))
    draw = ImageDraw.Draw(img)
    lo, hi = mesh.bounds()
    centre = [(lo[i] + hi[i]) / 2 for i in range(3)]
    span = max(hi[i] - lo[i] for i in range(3)) or 1.0
    scale = size * 0.86 / span
    ct, st = math.cos(tilt), math.sin(tilt)

    def project(p):
        x, y, z = (p[i] - centre[i] for i in range(3))
        return (size / 2 + x * scale,
                size / 2 - (z * ct - y * st) * scale,
                y * ct + z * st)          # depth, larger = nearer

    tris = []
    for _fi, tri in mesh.triangulate():
        pts = [mesh.vertices[i] for i in tri]
        # face normal for a fixed key light
        u = [pts[1][i] - pts[0][i] for i in range(3)]
        v = [pts[2][i] - pts[0][i] for i in range(3)]
        n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0])
        length = math.sqrt(sum(c * c for c in n)) or 1.0
        shade = 0.25 + 0.75 * abs(n[2] / length * 0.8
                                   + n[1] / length * 0.35)
        proj = [project(p) for p in pts]
        tris.append((sum(p[2] for p in proj) / 3,
                     [(p[0], p[1]) for p in proj], shade,
                     sum(p[2] for p in pts) / 3))
    zmax = max(t[3] for t in tris) or 1.0
    for _depth, poly, shade, z in sorted(tris):
        heat = max(0.0, min(1.0, z / zmax))
        colour = tuple(int(255 * shade * c) for c in
                       (0.25 + 0.75 * heat, 0.55, 0.95 - 0.65 * heat))
        draw.polygon(poly, fill=colour,
                     outline=(10, 12, 16) if len(tris) <= 3000 else None)
    return img


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    plane = plane_mesh("Ground", size=(4, 4))
    terrain, rep = adaptive_displace_report(
        plane, BUMP, scale=0.8, tolerance=TOL)

    # uniform Simple subdivision until centroid error meets TOL
    base, level, uniform = plane, 0, None
    while level < 7:
        level += 1
        base = subdivide(base, levels=1, mode="simple")
        dense = displace(base, BUMP, scale=0.8)
        worst = 0.0
        for face in dense.faces:
            pts = [dense.vertices[i] for i in face]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            worst = max(worst, abs(0.8 * math.exp(-8 * (cx * cx + cy * cy))
                                   - sum(p[2] for p in pts) / len(pts)))
        if worst <= TOL:
            uniform = dense
            break
    assert uniform is not None, "uniform never reached tolerance"

    ball, ball_rep = adaptive_displace_report(
        sphere_mesh("Ball", radius=1.0, segments=24, rings=16),
        lambda x, y, z, u, v: 0.08 * math.sin(3 * x) * math.cos(3 * y)
        + 0.05 * math.sin(4 * z),   # position-based: no UV seam issue
        tolerance=0.002)

    checks = {
        "adaptive_error_within_tolerance":
            rep["max_error_estimate"] <= TOL,
        "terrain_no_cracks": rep["manifold"]["nonmanifold_edges"] == 0
            and rep["manifold"]["flipped_edges"] == 0,
        "terrain_euler_disk": rep["manifold"]["euler"] == 1,
        "bump_peak_exact": abs(max(v[2] for v in terrain.vertices)
                               - 0.8) < 1e-9,
        "adaptive_beats_uniform_3x":
            rep["output_faces"] * 3 < len(uniform.faces),
        "sphere_closed_euler2": ball_rep["manifold"]["closed"]
            and ball_rep["manifold"]["euler"] == 2,
        "sphere_volume_positive": mesh_volume(ball) > 3.5,
        "sphere_error_within_tolerance":
            ball_rep["max_error_estimate"] <= 0.002
            and not ball_rep["capped"],
    }
    assert all(checks.values()), checks

    panels = [panel(terrain), panel(uniform), panel(ball, tilt=0.5)]
    sheet = Image.new("RGB", (320 * 3, 320), (18, 20, 26))
    for i, img in enumerate(panels):
        sheet.paste(img, (320 * i, 0))
    sheet.save(PROOF / "wave11_displacement.png")

    report = {
        "tolerance": TOL,
        "adaptive_terrain": rep,
        "uniform_faces_same_tolerance": len(uniform.faces),
        "uniform_levels": level,
        "face_saving_x": round(len(uniform.faces)
                               / rep["output_faces"], 2),
        "adaptive_sphere": ball_rep,
        "sphere_volume": mesh_volume(ball),
        "checks": checks,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    (PROOF / "wave11_displacement.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
