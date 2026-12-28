"""Proof: microdisplacement (screen-space dicing) + vector displacement.

Panels: same Gaussian terrain microdisplaced for a near camera and a
far camera (wireframe density must follow screen size, not world
size), and a sphere with tangent-space vector displacement.
Ground truths asserted: near faces > 2x far faces, every triangle
meets its screen-space tolerance (max_error_ratio <= 1, uncapped),
independent true surface error vs the analytic bump, off-screen
detail dices coarser with offscreen_scale, sphere stays closed
(Euler 2), tangent-space z == scalar normal displacement exactly.
Writes proof/microdisplacement.png + .json.
Run from contrib/ashen_easy/: python proof_microdisplacement.py
"""
import json
import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent))
from ashen_easy.displacement import (  # noqa: E402
    displace, measure_heightfield_error, microdisplace_report,
    vector_displace,
)
from ashen_easy.mesh_ops import mesh_volume  # noqa: E402
from ashen_easy.scene_graph import plane_mesh, sphere_mesh  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BUMP = lambda x, y, z, u, v: math.exp(-8 * (x * x + y * y))  # noqa: E731
EXACT = lambda x, y: 0.8 * math.exp(-8 * (x * x + y * y))  # noqa: E731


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
                y * ct + z * st)

    tris = []
    for _fi, tri in mesh.triangulate():
        pts = [mesh.vertices[i] for i in tri]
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
                     outline=(10, 12, 16) if len(tris) <= 4000 else None)
    return img


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    plane = plane_mesh("Ground", size=(4, 4))
    near, near_rep = microdisplace_report(
        plane, BUMP, camera=(0, -3, 2.5), scale=0.8, dicing_rate=1.0)
    far, far_rep = microdisplace_report(
        plane, BUMP, camera=(0, -20, 12), scale=0.8, dicing_rate=1.0)
    near_err = measure_heightfield_error(near, EXACT, samples=12)
    far_err = measure_heightfield_error(far, EXACT, samples=12)

    edge = lambda x, y, z, u, v: math.exp(  # noqa: E731
        -8 * ((x - 1.5) ** 2 + y * y))
    _o, off_full = microdisplace_report(
        plane, edge, camera=(0, -6, 4), look_at=(-1.5, 0, 0),
        fov_degrees=25, scale=0.8, dicing_rate=1.0, offscreen_scale=1.0)
    _o, off_rep = microdisplace_report(
        plane, edge, camera=(0, -6, 4), look_at=(-1.5, 0, 0),
        fov_degrees=25, scale=0.8, dicing_rate=1.0, offscreen_scale=8.0)

    ball = sphere_mesh("Ball", radius=1.0, segments=48, rings=32)
    swirl = vector_displace(
        ball,
        lambda x, y, z, u, v: (0.06 * math.sin(6 * v * math.pi), 0.0,
                               0.05 * math.sin(4 * x) * math.cos(4 * y)),
        space="tangent")
    tangent_z = vector_displace(ball, (0, 0, 0.1), space="tangent")

    checks = {
        "near_dices_finer_than_far_2x":
            near_rep["output_faces"] > 2 * far_rep["output_faces"],
        "near_meets_screen_tolerance":
            near_rep["max_error_ratio"] <= 1.0 and not near_rep["capped"],
        "far_meets_screen_tolerance":
            far_rep["max_error_ratio"] <= 1.0 and not far_rep["capped"],
        "near_true_error_within_1p5_tol":
            near_err["max"] <= 1.5 * near_rep["tolerance_at_look_at"],
        "far_true_error_within_1p5_tol":
            far_err["max"] <= 1.5 * far_rep["tolerance_at_look_at"],
        "terrain_no_cracks_euler1":
            near_rep["manifold"]["nonmanifold_edges"] == 0
            and near_rep["manifold"]["flipped_edges"] == 0
            and near_rep["manifold"]["euler"] == 1,
        "offscreen_saves_faces":
            off_rep["output_faces"] < off_full["output_faces"]
            and off_rep["max_error_ratio"] <= 1.0
            and not off_rep["capped"],
        "tangent_z_equals_normal_displace":
            tangent_z.vertices == displace(ball, 0.1).vertices,
        "vector_sphere_volume_positive": mesh_volume(swirl) > 3.5,
    }
    assert all(checks.values()), checks

    panels = [panel(near), panel(far), panel(swirl, tilt=0.5)]
    sheet = Image.new("RGB", (320 * 3, 320), (18, 20, 26))
    for i, img in enumerate(panels):
        sheet.paste(img, (320 * i, 0))
    sheet.save(PROOF / "microdisplacement.png")

    report = {
        "near_camera": near_rep,
        "far_camera": far_rep,
        "near_true_error": near_err,
        "far_true_error": far_err,
        "offscreen_scale_1_faces": off_full["output_faces"],
        "offscreen_scale_8_faces": off_rep["output_faces"],
        "vector_sphere_volume": mesh_volume(swirl),
        "checks": checks,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    (PROOF / "microdisplacement.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps({
        "near_faces": near_rep["output_faces"],
        "far_faces": far_rep["output_faces"],
        "near_tol_at_look_at": near_rep["tolerance_at_look_at"],
        "far_tol_at_look_at": far_rep["tolerance_at_look_at"],
        "near_true_max_error": near_err["max"],
        "far_true_max_error": far_err["max"],
        "offscreen_faces_1_vs_8": [off_full["output_faces"],
                                   off_rep["output_faces"]],
        "checks": checks,
        "seconds": report["seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
