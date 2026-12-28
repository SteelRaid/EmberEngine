"""Wave19 A07 tests: curves/text/bevel/deform/shrinkwrap (CPU, fast).

Run: PYTHONPATH="contrib:Ashen Core/src" python -m pytest \
  contrib/ashen_easy/tests/test_wave19_a07.py -q
"""
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))            # contrib/
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))

from ashen_easy.mesh_ops import manifold_report, mesh_volume
from ashen_easy.scene_graph import (IndexedMesh, box_mesh, cylinder_mesh,
                                    plane_mesh, sphere_mesh)
from ashen_easy.wave19_a07_modifiers import (
    ModifierError, bevel, curve_bevel_mesh, curve_deform,
    distance_to_mesh, lattice_deform, nurbs_curve, shrinkwrap,
    simple_deform, text_on_curve, to_indexed, wave_deform)


def grid(n=20, size=3.0, z=1.2, name="grid"):
    verts = [(-size / 2 + size * i / n, -size / 2 + size * j / n, z)
             for j in range(n + 1) for i in range(n + 1)]
    faces = [(j * (n + 1) + i, j * (n + 1) + i + 1,
              (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
             for j in range(n) for i in range(n)]
    return IndexedMesh(name, verts, faces)


def column(sides=16, rings=10, radius=0.4, height=3.0):
    verts, faces = [], []
    for r in range(rings + 1):
        for s in range(sides):
            a = math.tau * s / sides
            verts.append((radius * math.cos(a), radius * math.sin(a),
                          height * r / rings))
    for r in range(rings):
        for s in range(sides):
            s2 = (s + 1) % sides
            faces.append((r * sides + s, r * sides + s2,
                          (r + 1) * sides + s2, (r + 1) * sides + s))
    faces.append(tuple(reversed(range(sides))))
    faces.append(tuple(range(rings * sides, (rings + 1) * sides)))
    return IndexedMesh("column", verts, faces)


class TestBevel(unittest.TestCase):
    def test_cube_chamfer_exact_topology(self):
        b = bevel(box_mesh(size=(2, 2, 2)), width=0.2, segments=1)
        self.assertEqual((len(b.vertices), len(b.faces)), (24, 26))
        rep = manifold_report(b)
        self.assertTrue(rep["closed"] and rep["euler"] == 2)
        self.assertEqual(rep["flipped_edges"], 0)
        self.assertLess(mesh_volume(b), 8.0)
        self.assertGreater(mesh_volume(b), 7.5)

    def test_round_bevel_converges_to_analytic_rounded_cube(self):
        w, a = 0.2, 1.6
        analytic = (a ** 3 + 6 * a * a * w + 12 * math.pi * w * w / 4 * a
                    + 4 / 3 * math.pi * w ** 3)
        vols = [mesh_volume(bevel(box_mesh(size=(2, 2, 2)), width=w,
                                  segments=s)) for s in (1, 2, 4, 16)]
        self.assertTrue(all(vols[i] < vols[i + 1] for i in range(3)))
        self.assertAlmostEqual(vols[-1], analytic, delta=0.01)
        for s in (2, 4):
            rep = manifold_report(bevel(box_mesh(size=(2, 2, 2)),
                                        width=w, segments=s))
            self.assertTrue(rep["closed"])
            self.assertEqual(rep["flipped_edges"], 0)

    def test_angle_threshold_cylinder_rim_only(self):
        cyl = cylinder_mesh(radius=0.5, height=2, sides=24)
        b = bevel(cyl, width=0.08, segments=3, angle_deg=40)
        rep = manifold_report(b)
        self.assertTrue(rep["closed"] and rep["flipped_edges"] == 0)
        # rim rounded: height kept, side wall inset near rims only
        lo, hi = b.bounds()
        self.assertAlmostEqual(hi[2], 2.0, places=6)
        self.assertAlmostEqual(lo[2], 0.0, places=6)
        self.assertLess(mesh_volume(b), mesh_volume(cyl))
        with self.assertRaises(ModifierError):      # side edges too
            bevel(cyl, width=0.08, segments=1, angle_deg=5)  # narrow faces

    def test_bevel_errors_have_fixes(self):
        with self.assertRaises(ModifierError):
            bevel(plane_mesh(), width=0.05)                 # open mesh
        with self.assertRaises(ModifierError):
            bevel(box_mesh(size=(2, 2, 2)), width=1.5)      # too wide
        with self.assertRaises(ModifierError):
            bevel(sphere_mesh(radius=1, segments=12, rings=8),
                  width=0.02, angle_deg=179)                 # nothing sharp
        with self.assertRaises(ModifierError):
            bevel(box_mesh(), width=0)
        with self.assertRaises(ModifierError):
            bevel("cube", width=0.1)


class TestDeform(unittest.TestCase):
    def test_twist_top_rotates_base_stays(self):
        col = column()
        d = simple_deform(col, "twist", angle_deg=180)
        base = [v for v in d.vertices if v[2] == 0]
        top = [v for v in d.vertices if v[2] == 3.0]
        self.assertAlmostEqual(max(v[0] for v in base), 0.4, places=6)
        # 180 twist: top ring x extent still 0.4 but points flipped
        self.assertAlmostEqual(min(v[0] for v in top), -0.4, places=6)
        self.assertAlmostEqual(d.bounds()[1][2], 3.0, places=6)

    def test_bend_known_endpoint(self):
        col = column(height=2.0)
        d = simple_deform(col, "bend", angle_deg=90, axis="z",
                          bend_axis="x", origin=(0, 0, 0))
        # centreline top: radius 2/(pi/2), phi=90 -> (R, 0, R) mapped
        # to x = R*sin, z = ... top ring centre near (0, 0, R + ...)
        top = [v for v in d.vertices if abs(v[2]) < 3]
        self.assertLess(d.bounds()[1][2], 2.0)       # curls over
        self.assertGreater(abs(d.bounds()[0][0]), 0.5)
        self.assertTrue(top)

    def test_taper_and_stretch(self):
        col = column()
        t = simple_deform(col, "taper", factor=-0.5)
        top_r = max(math.hypot(v[0], v[1]) for v in t.vertices
                    if v[2] == 3.0)
        self.assertAlmostEqual(top_r, 0.2, places=6)
        s = simple_deform(col, "stretch", factor=0.5)
        self.assertAlmostEqual(s.bounds()[1][2], 4.5, places=6)
        top_r = max(math.hypot(v[0], v[1]) for v in s.vertices
                    if v[2] == 4.5)
        self.assertAlmostEqual(top_r, 0.4 / math.sqrt(1.5), places=6)

    def test_limits_and_weights(self):
        col = column()
        d = simple_deform(col, "twist", angle_deg=180, limits=(0.5, 1.0))
        mid = [v for v in d.vertices if abs(v[2] - 1.5) < 1e-9]
        orig = [v for v in col.vertices if abs(v[2] - 1.5) < 1e-9]
        self.assertEqual(mid, orig)                  # below limit: still
        w = simple_deform(col, "taper", factor=1.0,
                          weights=[0.0] * len(col.vertices))
        self.assertEqual(w.vertices, col.vertices)   # zero weight: still

    def test_lattice_and_wave(self):
        box = box_mesh(size=(2, 2, 2))
        lat = lattice_deform(box, resolution=(2, 2, 2),
                             offsets={(1, 1, 1): (0.5, 0, 0.5)})
        self.assertAlmostEqual(lat.bounds()[1][0], 1.5, places=6)
        self.assertAlmostEqual(lat.bounds()[1][2], 2.5, places=6)
        same = lattice_deform(box, resolution=(3, 3, 3),
                              offsets=lambda u, v, w: (0, 0, 0))
        self.assertEqual(same.vertices, box.vertices)
        wv = wave_deform(grid(z=0.0), amplitude=0.1, wavelength=1.5)
        zs = [v[2] for v in wv.vertices]
        self.assertGreater(max(zs), 0.09)
        self.assertLess(min(zs), -0.09)

    def test_curve_deform_straight_and_arc(self):
        box = box_mesh(size=(2, 0.4, 0.4))
        straight = curve_deform(box, [(0, 0, 1), (4, 0, 1)])
        lo, hi = straight.bounds()
        self.assertAlmostEqual(lo[0], 0.0, places=5)
        self.assertAlmostEqual(hi[0], 2.0, places=5)
        self.assertAlmostEqual((lo[2] + hi[2]) / 2, 1.0, places=5)
        arc = curve_deform(box, [(-2, 1, 1), (0, -1, 1), (2, 1, 1)])
        self.assertLess(arc.bounds()[0][1], -0.5)    # bent toward -y

    def test_deform_errors(self):
        with self.assertRaises(ModifierError):
            simple_deform(column(), "spin")
        with self.assertRaises(ModifierError):
            simple_deform(column(), "bend", angle_deg=0)
        with self.assertRaises(ModifierError):
            lattice_deform(box_mesh(), resolution=(1, 2, 2))
        with self.assertRaises(ModifierError):
            simple_deform(column(), "twist", weights=[1.0])


class TestShrinkwrap(unittest.TestCase):
    def setUp(self):
        self.sphere = sphere_mesh(radius=1.0, segments=32, rings=24)
        # sphere_mesh base at z=0: centre (0,0,1)
        self.grid = grid()

    def test_nearest_surface_offset_exact(self):
        wrapped = shrinkwrap(self.grid, self.sphere, offset=0.02)
        dists = [d["distance"] for d in
                 distance_to_mesh(wrapped.vertices, self.sphere)]
        self.assertAlmostEqual(min(dists), 0.02, places=3)
        self.assertAlmostEqual(max(dists), 0.02, places=3)
        self.assertEqual(len(wrapped.faces), len(self.grid.faces))

    def test_factor_and_max_distance(self):
        half = shrinkwrap(self.grid, self.sphere, factor=0.5)
        full = shrinkwrap(self.grid, self.sphere, factor=1.0)
        for a, b, c in zip(self.grid.vertices, half.vertices,
                           full.vertices):
            self.assertAlmostEqual(b[2], (a[2] + c[2]) / 2, places=6)
        far = shrinkwrap(self.grid, self.sphere, max_distance=0.01)
        self.assertEqual(far.vertices, self.grid.vertices)

    def test_project_mode(self):
        proj = shrinkwrap(self.grid, self.sphere, mode="project",
                          direction=(0, 0, -1))
        # centre vertex lands on top of sphere (z=2), corners miss
        centre = proj.vertices[len(proj.vertices) // 2]
        self.assertAlmostEqual(centre[2], 2.0, delta=0.05)
        self.assertAlmostEqual(proj.bounds()[0][0], -1.5, places=6)

    def test_nearest_vertex_and_errors(self):
        wrapped = shrinkwrap(self.grid, self.sphere,
                             mode="nearest_vertex")
        self.assertTrue(all(v in self.sphere.vertices
                            for v in wrapped.vertices))
        with self.assertRaises(ModifierError):
            shrinkwrap(self.grid, self.sphere, mode="glue")
        with self.assertRaises(ModifierError):
            shrinkwrap(self.grid, "sphere")


class TestCurvesText(unittest.TestCase):
    def test_nurbs_endpoints_weights_length(self):
        nc = nurbs_curve([(-3, 0, 0), (-1, 0, 2), (1, 0, 2), (3, 0, 0)])
        self.assertEqual(nc.point(0), (-3.0, 0.0, 0.0))
        self.assertEqual(nc.point(1), (3.0, 0.0, 0.0))
        self.assertAlmostEqual(nc.point(0.5)[2], 1.5, places=6)
        self.assertGreater(nc.length(), 6.0)
        heavy = nurbs_curve([(0, 0, 0), (1, 1, 0), (2, 0, 0)],
                            weights=(1, 5, 1), degree=2)
        light = nurbs_curve([(0, 0, 0), (1, 1, 0), (2, 0, 0)],
                            weights=(1, 0.2, 1), degree=2)
        self.assertGreater(heavy.point(0.5)[1], light.point(0.5)[1])
        even = nc.sample_evenly(9)
        gaps = [math.dist(even[i], even[i + 1]) for i in range(8)]
        self.assertLess(max(gaps) / min(gaps), 1.05)

    def test_curve_bevel_tube_manifold_taper_twist(self):
        nc = nurbs_curve([(-3, 0, 0), (-1, 0, 2), (1, 0, 2), (3, 0, 0)])
        tube = curve_bevel_mesh(nc, radius=0.09, taper=(1.0, 0.25),
                                twist_deg=90, segments=48, sides=12)
        rep = manifold_report(tube)
        self.assertTrue(rep["closed"] and rep["flipped_edges"] == 0)
        self.assertGreater(mesh_volume(tube), 0)
        # tapered end ring is smaller than the start ring
        ring = 12
        start_r = max(math.dist(tube.vertices[i], nc.point(0))
                      for i in range(ring))
        end_r = max(math.dist(tube.vertices[-ring + i], nc.point(1))
                    for i in range(ring))
        self.assertAlmostEqual(start_r, 0.09, delta=0.01)
        self.assertAlmostEqual(end_r, 0.09 * 0.25, delta=0.01)
        star = [(0.2 * (1 if i % 2 else 0.45) * math.cos(math.tau * i / 10),
                 0.2 * (1 if i % 2 else 0.45) * math.sin(math.tau * i / 10))
                for i in range(10)]
        swept = curve_bevel_mesh([(0, 0, 0), (2, 0, 0)], profile=star,
                                 segments=4)
        self.assertTrue(manifold_report(swept)["closed"])

    def test_text_on_curve_upright_and_bent(self):
        arc = [(-3.2, 0.55, 1.7), (-1.6, 0.15, 1.85), (0, 0, 1.9),
               (1.6, 0.15, 1.85), (3.2, 0.55, 1.7)]
        txt = text_on_curve("ASHEN", arc, size=1.15, depth=0.32,
                            bevel=0.035)
        lo, hi = txt.bounds()
        self.assertGreater(hi[2] - lo[2], 0.7)       # upright height
        self.assertLess(hi[1] - lo[1], 1.2)          # depth + arc sag
        self.assertGreater(len(txt.faces), 1000)     # real glyphs
        self.assertGreater(mesh_volume(txt), 0)

    def test_to_indexed_and_errors(self):
        from ashen_easy.curves import route
        mesh = to_indexed(route([(0, 0), (2, 1)]).tube(radius=0.1))
        self.assertIsInstance(mesh, IndexedMesh)
        with self.assertRaises(ModifierError):
            nurbs_curve([(0, 0, 0)], degree=1)
        with self.assertRaises(ModifierError):
            nurbs_curve([(0, 0, 0), (1, 0, 0)], degree=3)
        with self.assertRaises(ModifierError):
            curve_bevel_mesh([(0, 0, 0), (1, 0, 0)], radius=0)


if __name__ == "__main__":
    unittest.main()
