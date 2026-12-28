"""Tests for contrib/ashen_easy/cloth.py (XPBD). Run: python this file."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloth import Cloth, ClothError, curtain, drape, flag


def run(cloth, seconds, fps=24, substeps=15):
    for _ in range(round(seconds * fps)):
        cloth.step(1 / fps, substeps=substeps)
    return cloth


class TestLayout(unittest.TestCase):
    def test_vertical_grid_top_row_is_highest(self):
        c = Cloth(width=2, height=1, cols=5, rows=4, at=(0, 0, 2))
        self.assertEqual(c.particle_count, 20)
        self.assertAlmostEqual(c.positions[c.index(0, 0)][2], 2.5)
        self.assertAlmostEqual(c.positions[c.index(0, 3)][2], 1.5)
        self.assertAlmostEqual(c.positions[c.index(0, 0)][0], -1.0)
        self.assertTrue(all(p[1] == 0 for p in c.positions))

    def test_horizontal_grid_lies_flat(self):
        c = drape(size=2, at=(0, 0, 3), cols=5, rows=5)
        self.assertTrue(all(p[2] == 3 for p in c.positions))
        self.assertAlmostEqual(c.bounds()[1][0], 1.0)

    def test_constraint_counts(self):
        c = Cloth(cols=4, rows=3)
        s = c.stats()["constraints"]
        self.assertEqual(s["structural"], 3 * 3 + 4 * 2)   # right + down
        self.assertEqual(s["shear"], 2 * 3 * 2)            # both diagonals
        self.assertEqual(s["bend"], 3 * 2 + 4 * 1)         # skip-one

    def test_faces_and_double_sided_mesh(self):
        c = Cloth(cols=5, rows=4)
        self.assertEqual(len(c.faces), 2 * 4 * 3)
        mesh = c.mesh_data()
        self.assertEqual(mesh.vertex_count, 20)
        self.assertEqual(mesh.face_count, 2 * len(c.faces))
        self.assertEqual(c.mesh_data(double_sided=False).face_count,
                         len(c.faces))

    def test_normals_face_plus_y_for_vertical(self):
        c = Cloth(cols=5, rows=4)
        for n in c.normals():
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in n)), 1.0,
                                   places=6)
            self.assertGreater(n[1], 0.99)

    def test_validation(self):
        with self.assertRaises(ClothError):
            Cloth(cols=1)
        with self.assertRaises(ClothError):
            Cloth(orientation="diagonal")
        with self.assertRaises(ClothError):
            Cloth(u=(1, 0, 0), v=(1, 1, 0))       # not perpendicular
        with self.assertRaises(ClothError):
            Cloth(structural_compliance=-1)
        with self.assertRaises(ClothError):
            Cloth(at=(0, 0, float("inf")))
        with self.assertRaises(ClothError):
            Cloth().pin(10 ** 6)
        with self.assertRaises(ClothError):
            Cloth().pin_edge("middle")
        with self.assertRaises(ClothError):
            Cloth().step(0)
        with self.assertRaises(ClothError):
            Cloth().add_sphere((0, 0, 0), -1)


class TestPinning(unittest.TestCase):
    def test_pinned_particles_never_move(self):
        c = curtain(cols=9, rows=7)
        before = [c.positions[i] for i in c.pinned]
        run(c, 1.0)
        self.assertEqual([c.positions[i] for i in c.pinned], before)
        # ...while the free bottom actually swung/fell.
        self.assertNotEqual(c.positions[c.index(4, 6)][1], 0.0)

    def test_pin_corners_and_unpin(self):
        c = Cloth(cols=5, rows=5)
        c.pin_corners("top")
        self.assertEqual(c.pinned, [0, 4])
        c.unpin(0)
        self.assertEqual(c.pinned, [4])

    def test_move_pin(self):
        c = Cloth(cols=3, rows=3, gravity=(0, 0, 0))
        c.pin(0)
        c.move_pin(0, (5, 5, 5))
        self.assertEqual(c.positions[0], (5.0, 5.0, 5.0))
        with self.assertRaises(ClothError):
            c.move_pin(1, (0, 0, 0))


class TestXPBD(unittest.TestCase):
    def test_hanging_curtain_stays_near_inextensible(self):
        c = curtain(cols=13, rows=11, wind=(0, 0, 0))
        run(c, 2.0, substeps=20)
        mean, worst = c.strain()
        self.assertLess(mean, 0.01)      # <1% mean structural strain
        self.assertLess(worst, 0.05)

    def test_compliance_makes_it_stretchier(self):
        def bottom_z(compliance):
            c = Cloth(width=0.2, height=2, cols=2, rows=11, at=(0, 0, 3),
                      mass=1.0, damping=0.6,
                      structural_compliance=compliance,
                      shear_compliance=compliance,
                      bend_compliance=compliance)
            c.pin_edge("top")
            run(c, 2.0, substeps=20)
            return c.positions[-1][2]
        rigid, soft = bottom_z(0.0), bottom_z(2e-2)
        self.assertLess(soft, rigid - 0.05)   # soft strip hangs longer

    def test_stiffness_is_substep_independent(self):
        # The defining XPBD property: same compliance, different
        # substep counts -> (nearly) same settled stretch.  Plain PBD
        # would get stiffer with more substeps.
        def bottom_z(substeps):
            c = Cloth(width=0.2, height=2, cols=2, rows=11, at=(0, 0, 3),
                      mass=1.0, damping=0.6,
                      structural_compliance=5e-3,
                      shear_compliance=5e-3, bend_compliance=5e-3)
            c.pin_edge("top")
            run(c, 2.0, substeps=substeps)
            return c.positions[-1][2]
        self.assertAlmostEqual(bottom_z(5), bottom_z(40), delta=0.03)

    def test_free_cloth_falls_under_gravity(self):
        c = drape(size=1, at=(0, 0, 5), cols=5, rows=5, ground_z=None)
        run(c, 0.5)
        zs = [p[2] for p in c.positions]
        self.assertLess(max(zs), 5 - 0.8)    # fell ~1.2 m in 0.5 s
        self.assertLess(max(zs) - min(zs), 0.05)   # stayed flat

    def test_deterministic(self):
        def once():
            c = flag(cols=11, rows=7)
            run(c, 0.5)
            return c.positions
        self.assertEqual(once(), once())

    def test_bake_frames(self):
        c = flag(cols=7, rows=5)
        frames = c.bake(duration=0.5, fps=10, substeps=8)
        self.assertEqual(len(frames), 6)
        self.assertEqual(len(frames[0]["positions"]), 35)
        self.assertAlmostEqual(frames[-1]["time"], 0.5)
        self.assertNotEqual(frames[0]["positions"], frames[-1]["positions"])

    def test_reset_restores(self):
        c = flag(cols=7, rows=5)
        start = list(c.positions)
        run(c, 0.5)
        c.reset()
        self.assertEqual(c.positions, start)
        self.assertEqual(c.time, 0.0)


class TestWindAndColliders(unittest.TestCase):
    def test_flag_billows_in_wind_and_tip_lifts(self):
        calm = run(flag(cols=15, rows=9, wind=(0, 0, 0)), 1.5)
        windy = run(flag(cols=15, rows=9), 1.5)
        tip = windy.index(14, 4)
        # Wind pushes the free edge sideways (+y) and holds it up
        # against gravity compared with the calm, drooping flag.
        self.assertGreater(windy.positions[tip][1], 0.15)
        self.assertGreater(windy.positions[tip][2],
                           calm.positions[tip][2] + 0.1)
        self.assertLess(windy.strain()[1], 0.08)

    def test_no_wind_flag_droops(self):
        c = run(flag(cols=13, rows=9, wind=(0, 0, 0)), 2.0)
        tip = c.positions[c.index(12, 4)]
        self.assertLess(tip[2], 2.2 - 0.3)   # centre height minus droop

    def test_drape_settles_over_sphere_without_penetrating(self):
        c = drape(size=2.4, at=(0, 0, 1.9), cols=15, rows=15)
        c.add_sphere((0, 0, 0.8), radius=0.8)
        run(c, 2.5, substeps=20)
        centre = (0, 0, 0.8)
        closest = min(math.dist(p, centre) for p in c.positions)
        self.assertGreaterEqual(closest, 0.8 - 1e-6)
        # Centre of the cloth rests on top of the sphere...
        middle = c.positions[c.index(7, 7)]
        self.assertAlmostEqual(middle[2], 1.6, delta=0.06)
        # ...and the corners hang below the sphere's equator.
        self.assertLess(c.positions[c.index(0, 0)][2], 0.8)
        self.assertLess(c.kinetic_energy(), 0.05)   # settled

    def test_ground_catches_cloth(self):
        c = drape(size=1.2, at=(0, 0, 0.8), cols=9, rows=9)
        run(c, 1.5)
        self.assertTrue(all(p[2] >= c.thickness - 1e-9
                            for p in c.positions))
        self.assertLess(c.bounds()[1][2], 0.35)     # lying on the floor

    def test_box_collider(self):
        c = drape(size=2.0, at=(0, 0, 1.8), cols=13, rows=13)
        c.add_box((0, 0, 0.5), size=(1.2, 1.2, 1.0))   # top at z=1
        run(c, 2.0, substeps=20)
        middle = c.positions[c.index(6, 6)]
        self.assertAlmostEqual(middle[2], 1.0, delta=0.1)  # top + thickness/fold
        for p in c.positions:      # nothing inside the box volume
            inside = abs(p[0]) < 0.6 and abs(p[1]) < 0.6 and p[2] < 1.0 - 1e-6
            self.assertFalse(inside)

    def test_wall_plane(self):
        c = flag(cols=11, rows=7, wind=(0, 4, 0))
        c.add_plane(normal=(0, -1, 0), offset=-0.4)    # keep y <= 0.4
        run(c, 1.0)
        self.assertTrue(all(p[1] <= 0.4 + c.thickness + 1e-6
                            for p in c.positions))


class TestTearingAndSelfCollision(unittest.TestCase):
    def test_tearing_removes_overstretched_constraints(self):
        c = Cloth(width=1, height=1, cols=6, rows=6, at=(0, 0, 3),
                  tear_strain=0.05, structural_compliance=1e-2,
                  shear_compliance=1e-2, bend_compliance=1e-2, mass=5.0)
        c.pin_corners("top")
        run(c, 1.0)
        self.assertGreater(c.torn, 0)
        alive = sum(1 for con in c.constraints if con.alive)
        self.assertLess(alive, len(c.constraints))

    def test_no_tearing_by_default(self):
        c = run(curtain(cols=9, rows=7), 1.0)
        self.assertEqual(c.torn, 0)

    def test_self_collision_keeps_layers_apart(self):
        # Fold a strip back on itself: pin both short edges close
        # together in the air so the middle sags onto itself.
        c = Cloth(width=0.3, height=2.4, cols=3, rows=25, at=(0, 0, 2),
                  orientation="horizontal", thickness=0.03,
                  self_collision=True, ground_z=None, damping=0.4)
        c.pin_edge("top")
        c.pin_edge("bottom")
        run(c, 2.0, substeps=15)
        # Non-neighbour particles should mostly respect 2*thickness.
        bad = 0
        total = 0
        for i, p in enumerate(c.positions):
            for j, q in enumerate(c.positions):
                if j <= i:
                    continue
                if abs(i % 3 - j % 3) <= 1 and abs(i // 3 - j // 3) <= 1:
                    continue
                total += 1
                if math.dist(p, q) < 0.04:
                    bad += 1
        self.assertLess(bad / total, 0.02)


class TestCoreMeshIdentity(unittest.TestCase):
    def test_to_ashen_mesh_is_scene_easy_mesh_class(self):
        try:
            mesh = flag(cols=5, rows=4).to_ashen_mesh()
        except ImportError:
            self.skipTest("numpy/ashen_core not available in this environment")
        import scene_easy
        self.assertIs(type(mesh), scene_easy.Mesh)
        self.assertIsInstance(mesh, scene_easy.Mesh)


if __name__ == "__main__":
    unittest.main(verbosity=2)
