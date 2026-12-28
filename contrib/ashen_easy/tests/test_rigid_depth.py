"""Depth tests: full Blender constraint set, Voronoi/bonds/collapse
destruction, and the remaining Blender force-field types.

Run: python3 -m unittest tests.test_rigid_depth  (from contrib/ashen_easy)
"""
import math
import sys
import unittest
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import force_fields as ff
from destruction import (MATERIAL_PRESETS, Destructible, fracture_box,
                         from_material, impact_damage, wall)
from joints import (JointError, distance, fixed, generic, generic_spring,
                    motor, piston, point, rope)
from physics import World


def run(world, seconds, substeps=4):
    for _ in range(round(seconds * 24)):
        world.step(1 / 24, substeps=substeps)


class TestPointFixedDistance(unittest.TestCase):
    def test_point_spherical_pendulum_keeps_length_in_3d(self):
        w = World(ground_z=None)
        b = w.ball((1, 0, 2), radius=0.2, velocity=(0, 1.5, 0))
        j = point(w, b, pivot=(0, 0, 2))
        run(w, 2.0)
        self.assertAlmostEqual(math.dist(b.position, (0, 0, 2)), 1.0,
                               places=5)
        self.assertGreater(abs(b.position[1]), 0.1)   # swung out of plane
        self.assertFalse(j.broken)

    def test_point_cone_limit(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 1), radius=0.2, velocity=(6, 0, 0))
        j = point(w, b, pivot=(0, 0, 2), cone_deg=20)
        for _ in range(48):
            w.step(1 / 24, substeps=4)
            self.assertLessEqual(j.swing_deg, 20.5)
        self.assertGreater(j.swing_deg, 10)           # reached the cone

    def test_fixed_weld_keeps_offset_and_rotation(self):
        w = World(ground_z=None)
        a = w.box((0, 0, 3), velocity=(1, 0, 0))
        b = w.box((1.5, 0.5, 3), velocity=(-2, 1, 0))
        b.rotation = (0, 0, 30)
        fixed(w, a, b)
        run(w, 1.0)
        offset = tuple(a.position[i] - b.position[i] for i in range(3))
        self.assertAlmostEqual(offset[0], -1.5, places=5)
        self.assertAlmostEqual(offset[1], -0.5, places=5)
        self.assertAlmostEqual(a.rotation[2] - b.rotation[2], -30,
                               places=4)

    def test_rope_slack_then_taut(self):
        w = World(gravity=(0, 0, 0), ground_z=None)
        b = w.ball((0.5, 0, 0), radius=0.1, velocity=(1, 0, 0))
        j = rope(w, b, anchor=(0, 0, 0), length=2.0)
        run(w, 1.0)
        self.assertFalse(j.taut)
        self.assertAlmostEqual(b.velocity[0], 1.0, places=6)  # no force
        run(w, 1.0)
        self.assertTrue(j.taut)
        self.assertAlmostEqual(j.length, 2.0, places=5)
        self.assertLess(abs(b.velocity[0]), 0.1)      # outward motion killed

    def test_distance_min_length_strut(self):
        w = World(gravity=(0, 0, 0), ground_z=None)
        a = w.ball((-1, 0, 0), radius=0.1, velocity=(1, 0, 0))
        b = w.ball((1, 0, 0), radius=0.1, velocity=(-1, 0, 0))
        j = distance(w, a, b, min_length=1.2)
        run(w, 1.5)
        self.assertGreaterEqual(j.length, 1.2 - 1e-6)

    def test_point_and_fixed_break_under_load(self):
        w = World(ground_z=None)
        heavy = w.ball((1, 0, 2), mass=50)
        j = point(w, heavy, pivot=(0, 0, 2), break_force=10)
        run(w, 0.5)
        self.assertTrue(j.broken)
        self.assertGreater(j.break_load, 10)
        with self.assertRaises(JointError):
            distance(World(), w.ball((0, 0, 5)), anchor=(0, 0, 6))


class TestPistonGenericMotor(unittest.TestCase):
    def test_piston_slides_and_spins_to_limits(self):
        w = World(ground_z=None)
        b = w.box((0, 0, 2))
        j = piston(w, b, axis=(1, 0, 0), limits=(-1, 1), motor_speed=0.5,
                   spin_speed=90, spin_limits=(0, 180))
        run(w, 1.0)
        self.assertAlmostEqual(j.travel, 0.5, delta=0.02)
        self.assertAlmostEqual(j.angle, 90, delta=2)
        self.assertAlmostEqual(b.position[2], 2.0, places=5)  # held on axis
        run(w, 3.0)
        self.assertAlmostEqual(j.travel, 1.0, places=5)
        self.assertAlmostEqual(j.angle, 180, places=5)

    def test_generic_per_axis_limits(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 3), radius=0.2, velocity=(3, 0, 0))
        j = generic(w, b, anchor=(0, 0, 3),
                    linear_limits=((-0.5, 0.5), None, (-0.2, 0.2)),
                    angular_limits=(None, None, (-45, 45)))
        b.angular_velocity = (0, 0, 720)
        for _ in range(48):
            w.step(1 / 24, substeps=4)
            off = j.offset()
            self.assertLessEqual(abs(off[0]), 0.5 + 1e-6)
            self.assertLessEqual(abs(off[2]), 0.2 + 1e-6)
        rot = (b.rotation[2] + 180) % 360 - 180
        self.assertLessEqual(abs(rot), 45 + 1e-6)

    def test_generic_spring_equilibrium_per_axis(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 3), mass=2.0, velocity=(0.5, 0, 0))
        j = generic_spring(w, b, anchor=(0, 0, 3),
                           stiffness=(0, 0, 100), damping=(0, 0, 6))
        run(w, 5.0, substeps=8)
        off = j.offset()
        self.assertAlmostEqual(off[2], -2 * 9.81 / 100, delta=0.01)
        self.assertAlmostEqual(b.velocity[0], 0.5, places=6)  # x axis free
        self.assertGreater(b.position[0], 2.0)

    def test_motor_linear_strength_cap_and_angular(self):
        w = World(gravity=(0, 0, 0), ground_z=None)
        b = w.ball((0, 0, 0), radius=0.1)
        motor(w, b, axis=(1, 0, 0), speed=2.0, strength=1.0)
        run(w, 1.0)
        self.assertAlmostEqual(b.velocity[0], 1.0, delta=0.05)  # capped accel
        run(w, 2.0)
        self.assertAlmostEqual(b.velocity[0], 2.0, delta=0.01)
        w2 = World(gravity=(0, 0, 0), ground_z=None)
        c = w2.box((0, 0, 0))
        motor(w2, c, axis=(0, 0, 1), speed=90, mode="angular")
        run(w2, 1.0)
        self.assertAlmostEqual(c.rotation[2], 90, delta=2)


class TestForceFieldDepth(unittest.TestCase):
    def test_harmonic_period_and_shell(self):
        h = ff.harmonic(strength=4.0)
        self.assertAlmostEqual(h.period, math.pi, places=9)
        w = World(gravity=(0, 0, 0), ground_z=None)
        b = w.ball((1, 0, 0), radius=0.1)
        prev, crossings = b.position[0], []
        for _ in range(240 * 5):
            ff.step_with_fields(w, [h], 1 / 240)
            if prev > 0 >= b.position[0]:
                crossings.append(w.time)
            prev = b.position[0]
        self.assertAlmostEqual(crossings[1] - crossings[0], h.period,
                               delta=0.02)
        shell = ff.harmonic(strength=4.0, rest_length=1.0)
        self.assertAlmostEqual(shell.acceleration((1, 0, 0))[0], 0.0)
        self.assertLess(shell.acceleration((2, 0, 0))[0], 0)   # pulled in
        self.assertGreater(shell.acceleration((0.5, 0, 0))[0], 0)  # pushed out

    def test_charge_inverse_square_and_sign(self):
        c = ff.charge(strength=10, softening=0)
        a1 = c.acceleration((1, 0, 0), charge=1)[0]
        a2 = c.acceleration((2, 0, 0), charge=1)[0]
        self.assertAlmostEqual(a1 / a2, 4.0, places=9)
        self.assertLess(c.acceleration((1, 0, 0), charge=-1)[0], 0)
        self.assertEqual(c.acceleration((1, 0, 0), charge=0), (0, 0, 0))

    def test_drag_exponential_decay_and_quadratic(self):
        w = World(gravity=(0, 0, 0), ground_z=None)
        b = w.ball((0, 0, 0), radius=0.1, velocity=(4, 0, 0))
        for _ in range(240):
            ff.step_with_fields(w, [ff.drag(linear=1.0)], 1 / 240)
        self.assertAlmostEqual(b.velocity[0], 4 * math.exp(-1), delta=0.03)
        fast = ff.drag(linear=0, quadratic=0.1).acceleration(
            (0, 0, 0), velocity=(10, 0, 0))[0]
        slow = ff.drag(linear=0, quadratic=0.1).acceleration(
            (0, 0, 0), velocity=(1, 0, 0))[0]
        self.assertAlmostEqual(fast / slow, 100.0, places=6)

    def test_lennard_jones_equilibrium(self):
        lj = ff.lennard_jones(strength=5, equilibrium=1.0)
        self.assertAlmostEqual(lj.acceleration((1, 0, 0))[0], 0.0, places=9)
        self.assertGreater(lj.acceleration((0.8, 0, 0))[0], 0)   # repel
        self.assertLess(lj.acceleration((1.5, 0, 0))[0], 0)      # attract
        self.assertLessEqual(abs(lj.acceleration((0.05, 0, 0))[0]),
                             lj.max_accel)                        # clamped

    def test_curve_guide_nearest_and_closed_loop_flow(self):
        g = ff.curve_guide([(0, 0, 0), (3, 0, 0), (3, 3, 0), (0, 3, 0)],
                           strength=10, flow=2.0, closed=True)
        closest, tangent, dist = g.nearest((3.5, 1, 0))
        self.assertEqual(closest, (3.0, 1.0, 0.0))
        self.assertEqual(tangent, (0.0, 1.0, 0.0))
        self.assertAlmostEqual(g.length, 12.0)
        w = World(gravity=(0, 0, 0), ground_z=None)
        b = w.ball((0, 0.8, 0), radius=0.1)
        travelled = 0.0
        prev = b.position
        for _ in range(24 * 4):
            ff.step_with_fields(w, [g], 1 / 24)
            travelled += math.dist(b.position, prev)
            prev = b.position
        self.assertGreater(travelled, 5.0)            # flowed around loop
        self.assertLess(g.nearest(b.position)[2], 0.6)  # stayed near path

    def test_boid_arrival_flee_and_cap(self):
        w = World(gravity=(0, 0, 0), ground_z=None)
        b = w.ball((4, 0, 0), radius=0.1)
        for _ in range(24 * 6):
            ff.step_with_fields(w, [ff.boid(target=(0, 0, 0))], 1 / 24)
        self.assertLess(math.dist(b.position, (0, 0, 0)), 0.4)
        self.assertLess(b.speed, 0.4)                  # settled, not orbiting
        flee = ff.boid(target=(0, 0, 0), flee=True)
        self.assertGreater(flee.acceleration((1, 0, 0))[0], 0)
        capped = ff.boid(target=(100, 0, 0), max_accel=3.0)
        a = capped.acceleration((0, 0, 0), velocity=(-50, 0, 0))
        self.assertLessEqual(math.sqrt(sum(v * v for v in a)), 3.0 + 1e-9)

    def test_weighted_envelope(self):
        f = ff.weighted(ff.wind(direction=(1, 0, 0), strength=2),
                        weight=0.5, start=1, end=5, fade_in=2, fade_out=1)
        self.assertEqual(f.acceleration((0, 0, 0), time=0.5), (0, 0, 0))
        self.assertAlmostEqual(f.acceleration((0, 0, 0), time=2)[0], 0.5)
        self.assertAlmostEqual(f.acceleration((0, 0, 0), time=3)[0], 1.0)
        self.assertAlmostEqual(f.acceleration((0, 0, 0), time=4.5)[0], 0.5)
        self.assertEqual(f.acceleration((0, 0, 0), time=6), (0, 0, 0))


class TestDestructionDepth(unittest.TestCase):
    def test_voronoi_exact_tiling_polyhedra(self):
        chunks = fracture_box((0, 0, 1), (2, 3, 2), count=25, seed=7,
                              pattern="voronoi", mass=30)
        self.assertEqual(len(chunks), 25)
        self.assertAlmostEqual(sum(c.volume for c in chunks), 12.0, places=9)
        self.assertAlmostEqual(sum(c.mass for c in chunks), 30.0, places=9)
        for c in chunks:
            self.assertGreaterEqual(len(c.vertices), 4)
            self.assertGreaterEqual(len(c.faces), 4)
            for face in c.faces:
                self.assertTrue(all(0 <= i < len(c.vertices) for i in face))
            for i in range(3):   # centroid inside its own bounding box
                self.assertLessEqual(c.minimum[i] - 1e-9, c.center[i])
                self.assertLessEqual(c.center[i], c.maximum[i] + 1e-9)
        again = fracture_box((0, 0, 1), (2, 3, 2), count=25, seed=7,
                             pattern="voronoi", mass=30)
        self.assertEqual([c.center for c in chunks],
                         [c.center for c in again])    # deterministic

    def test_voronoi_impact_concentration(self):
        chunks = fracture_box((0, 0, 0), (4, 4, 4), count=60, seed=5,
                              pattern="voronoi", impact_point=(1.8, 0, 0))
        near = [c.volume for c in chunks
                if math.dist(c.center, (1.8, 0, 0)) < 1.2]
        far = [c.volume for c in chunks
               if math.dist(c.center, (1.8, 0, 0)) > 2.5]
        self.assertLess(sum(near) / len(near), 0.3 * sum(far) / len(far))

    def test_bonds_and_structural_collapse(self):
        w = World()
        obj = wall(center=(0, 0, 1.5), size=(3, 0.4, 3), health=1000,
                   chunks=27, seed=1)
        bonds = obj.build_bonds(bond_strength=5)
        self.assertGreater(len(bonds), 40)
        self.assertEqual(len(obj.supported_chunks()), 27)
        # Weak hit at the base: no chunk health runs out, but base bonds
        # snap and everything above loses support and falls.
        result = obj.damage(30, point=(0, 0, 0.2), radius=1.6, world=w,
                            structural=True)
        self.assertEqual(len(obj.attached_chunks), 9)   # base row remains
        self.assertEqual(result.detached_count, 18)
        self.assertTrue(all(c.body is not None for c in result.detached))

    def test_no_bonds_means_no_collapse_and_anchor_supports(self):
        obj = wall(center=(0, 0, 1.5), size=(3, 0.4, 3), chunks=27, seed=1)
        self.assertEqual(obj.collapse_unsupported(), [])
        obj.build_bonds(bond_strength=5)
        for bond in obj.bonds:
            bond.broken = True
        top = max(obj.chunks, key=lambda c: c.center[2]).index
        obj.anchor([top])
        falling = obj.collapse_unsupported()
        self.assertEqual(len(obj.attached_chunks), 10)  # base row + anchored
        self.assertEqual(len(falling), 17)

    def test_material_presets(self):
        for name in MATERIAL_PRESETS:
            obj = from_material(name, center=(0, 0, 1), size=(2, 2, 2),
                                chunks=12, seed=2)
            self.assertAlmostEqual(sum(c.volume for c in obj.chunks), 8.0,
                                   places=6)
        glass = from_material("glass", size=(2, 0.2, 2), chunks=20, seed=3)
        self.assertTrue(all(c.vertices for c in glass.chunks))
        concrete = from_material("concrete", size=(2, 2, 2), chunks=12)
        glass_big = from_material("glass", size=(2, 2, 2), chunks=12)
        self.assertGreater(concrete.health, glass_big.health)
        self.assertGreater(concrete.mass, glass_big.mass)
        with self.assertRaises(ValueError):
            from_material("unobtanium")

    def test_refracture_conserves_mass_and_momentum(self):
        w = World()
        obj = from_material("glass", center=(0, 0, 1), size=(2, 0.2, 2),
                            chunks=20, seed=3)
        obj.break_apart(world=w, impulse=2)
        chunk = next(c for c in obj.chunks if c.body is not None)
        momentum = tuple(chunk.mass * chunk.body.velocity[k]
                         for k in range(3))
        bodies_before = len(w.bodies)
        subs = obj.refracture(chunk, w, count=5, seed=1)
        self.assertAlmostEqual(sum(s.mass for s in subs), chunk.mass,
                               places=9)
        for k in range(3):
            self.assertAlmostEqual(
                sum(s.mass * s.body.velocity[k] for s in subs),
                momentum[k], places=9)
        self.assertEqual(len(w.bodies), bodies_before + 4)  # -1 parent +5
        with self.assertRaises(ValueError):
            obj.refracture(chunk, w)          # parent already spent

    def test_impact_damage_from_collision_events(self):
        w = World()
        obj = Destructible(center=(0, 0, 1), size=(2, 2, 2), health=500,
                           name="tower").fracture(16, seed=4)
        obj.damage(10, point=(1, 0, 1), radius=1.0, world=w)
        # Force one detached chunk to exist as a falling body.
        if not any(c.body for c in obj.chunks):
            obj.chunks[0].attached = False
            obj._detach(obj.chunks[0], obj.center, 1.0, None, w)
        chunk = next(c for c in obj.chunks if c.body is not None)
        Event = namedtuple("Event", "body other normal impact_speed point")
        soft = [Event(chunk.body.name, "ground", (0, 0, 1), 1.0,
                      chunk.center)]
        self.assertEqual(impact_damage(w, soft, [obj]), [])
        hard = [Event(chunk.body.name, "ground", (0, 0, 1), 6.0,
                      (0, 0, 0.2))]
        health_before = obj.health
        results = impact_damage(w, hard, [obj], scale=2.0)
        self.assertEqual(len(results), 1)
        self.assertLess(obj.health, health_before)


if __name__ == "__main__":
    unittest.main()
