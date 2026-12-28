"""Tests for joints.py (hinge/slider/motor/spring/breakable) and cloth
pressure in cloth.py.  Run: python this file (unittest), light grids."""
import math
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("ASHEN_RUST", "0")   # joints/pressure are Python-path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloth import Cloth, ClothError
from joints import JointError, hinge, slider, spring
from physics import World


def run(world, seconds, fps=24, substeps=4):
    for _ in range(round(seconds * fps)):
        world.step(1 / fps, substeps=substeps)
    return world


class TestHinge(unittest.TestCase):
    def test_pendulum_keeps_radius_and_plane(self):
        w = World(ground_z=None)
        b = w.ball((1, 0, 2), radius=0.2)
        h = hinge(w, b, pivot=(0, 0, 2), axis=(0, 1, 0))
        for _ in range(48):
            w.step(1 / 24, substeps=4)
            self.assertAlmostEqual(math.dist(b.position, (0, 0, 2)), 1.0,
                                   places=6)
            self.assertAlmostEqual(b.position[1], 0.0, places=9)
        self.assertFalse(h.broken)
        self.assertGreater(h.load, 0)       # real load, not iteration dust

    def test_motor_door_opens_at_speed_and_stops_at_limit(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        door = w.box((1, 0, 1), size=(2, 0.1, 2))
        h = hinge(w, door, pivot=(0, 0, 1), axis=(0, 0, 1),
                  limits=(0, 110), motor_speed=45)
        run(w, 1.0)
        self.assertAlmostEqual(h.angle, 45.0, delta=1.0)   # 45 deg/s x 1 s
        self.assertAlmostEqual(door.angular_velocity[2], 45.0, places=6)
        run(w, 3.0)
        self.assertAlmostEqual(h.angle, 110.0, delta=0.5)  # limit holds

    def test_motor_strength_caps_acceleration(self):
        def angle_after(strength):
            w = World(ground_z=None, gravity=(0, 0, 0))
            b = w.ball((1, 0, 0), radius=0.2)
            h = hinge(w, b, pivot=(0, 0, 0), axis=(0, 0, 1),
                      motor_speed=90, motor_strength=strength)
            run(w, 0.5)
            return h.angle
        self.assertLess(angle_after(0.5), angle_after(None) - 10)

    def test_two_body_hinge_keeps_distance(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        a = w.ball((0, 0, 0), velocity=(0, 1, 0))
        b = w.ball((1, 0, 0))
        hinge(w, a, b, axis=(0, 0, 1))
        run(w, 2.0)
        self.assertAlmostEqual(math.dist(a.position, b.position), 1.0,
                               places=6)

    def test_validation(self):
        w = World(ground_z=None)
        b = w.ball((1, 0, 0))
        with self.assertRaises(JointError):      # centre on the axis
            hinge(w, b, pivot=(1, 0, 5), axis=(0, 0, 1))
        with self.assertRaises(JointError):      # no pivot, no second body
            hinge(w, b)
        with self.assertRaises(JointError):      # bad limits
            hinge(w, b, pivot=(0, 0, 0), limits=(10, -10))
        outsider = World(ground_z=None).ball((2, 0, 0))
        with self.assertRaises(ValueError):      # body not in this world
            hinge(w, outsider, pivot=(0, 0, 0))


class TestSlider(unittest.TestCase):
    def test_motor_slider_travels_and_holds_line_and_limit(self):
        w = World(ground_z=None)                 # gravity pulls -z, off-axis
        cart = w.box((0, 0, 2))
        s = slider(w, cart, axis=(1, 0, 0), limits=(-1, 2), motor_speed=0.5)
        run(w, 2.0)
        self.assertAlmostEqual(s.travel, 1.0, delta=0.02)  # 0.5 m/s x 2 s
        self.assertAlmostEqual(cart.position[2], 2.0, places=6)
        run(w, 4.0)
        self.assertAlmostEqual(s.travel, 2.0, places=6)    # end stop
        self.assertGreater(s.load, 0)

    def test_slider_without_motor_resists_gravity_slide(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 2), velocity=(0, 3, 0))  # shoved off-axis
        s = slider(w, b, axis=(1, 0, 0))
        run(w, 1.0)
        self.assertAlmostEqual(b.position[1], 0.0, places=6)
        self.assertAlmostEqual(b.position[2], 2.0, places=6)
        self.assertAlmostEqual(s.travel, 0.0, places=6)


class TestSpring(unittest.TestCase):
    def test_hanging_spring_equilibrium_stretch_is_mg_over_k(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 4), mass=2.0)
        sp = spring(w, b, anchor=(0, 0, 5), rest_length=1.0,
                    stiffness=100, damping=4)
        run(w, 6.0, substeps=8)
        self.assertAlmostEqual(sp.stretch, 2 * 9.81 / 100, delta=0.01)
        self.assertAlmostEqual(sp.force(), 2 * 9.81, delta=1.0)

    def test_spring_oscillates_and_damping_settles(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        b = w.ball((2, 0, 0))
        spring(w, b, anchor=(0, 0, 0), rest_length=1.0,
               stiffness=50, damping=0.5)
        xs = []
        for _ in range(96):
            w.step(1 / 24, substeps=8)
            xs.append(b.position[0])
        self.assertLess(min(xs), 0.5)            # swung past rest length
        self.assertLess(max(xs[48:]), 2.0)       # damping ate energy

    def test_two_body_spring_conserves_momentum(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        a = w.ball((-1, 0, 0), velocity=(1, 0, 0))
        b = w.ball((1, 0, 0), velocity=(-1, 0, 0))
        spring(w, a, b, rest_length=1.0, stiffness=30)
        run(w, 2.0, substeps=8)
        self.assertAlmostEqual(a.velocity[0] + b.velocity[0], 0.0, places=6)
        self.assertAlmostEqual(a.position[0] + b.position[0], 0.0, places=6)


class TestBreakable(unittest.TestCase):
    def test_spring_snaps_over_break_force_then_body_falls(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 0), mass=5.0)
        sp = spring(w, b, anchor=(0, 0, 2), rest_length=1.0,
                    stiffness=20, break_force=30)
        run(w, 1.0, substeps=8)
        self.assertTrue(sp.broken)
        self.assertGreater(sp.break_load, 30)
        z = b.position[2]
        run(w, 0.5, substeps=8)
        self.assertLess(b.position[2], z - 0.5)  # free fall after the snap

    def test_hinge_breaks_under_heavy_load_not_light(self):
        def trial(mass):
            w = World(ground_z=None)
            b = w.ball((1, 0, 2), mass=mass)
            h = hinge(w, b, pivot=(0, 0, 2), axis=(0, 1, 0),
                      break_force=50)
            run(w, 2.0)
            return h, b
        heavy, hb = trial(10.0)                  # m*g = 98 N > 50 N
        self.assertTrue(heavy.broken)
        self.assertGreater(heavy.break_load, 50)
        self.assertLess(hb.position[2], 0.0)     # fell away
        light, _ = trial(1.0)                    # m*g = 9.8 N < 50 N
        self.assertFalse(light.broken)

    def test_slider_breaks_when_shoved_off_axis_hard(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        b = w.ball((0, 0, 0), mass=10.0, velocity=(0, 5, 0))
        s = slider(w, b, axis=(1, 0, 0), break_force=100)
        run(w, 0.5)
        self.assertTrue(s.broken)
        self.assertGreater(b.position[1], 0.5)   # escaped the rail


class TestWorldIntegration(unittest.TestCase):
    def test_bake_and_remove_joint_and_determinism(self):
        def build():
            w = World(ground_z=None, gravity=(0, 0, 0))
            b = w.ball((1, 0, 0), radius=0.2)
            hinge(w, b, pivot=(0, 0, 0), axis=(0, 0, 1), motor_speed=30)
            return w, b
        w1, b1 = build()
        frames = w1.bake(duration=1.0, fps=24, substeps=4)
        self.assertEqual(len(frames), 25)
        w2, b2 = build()
        run(w2, 1.0)
        self.assertEqual(b1.position, b2.position)   # deterministic
        w2.remove_joint(w2.joints[0])
        self.assertEqual(w2.joints, [])


def bulge(pressure, seconds=1.5):
    c = Cloth(width=1.6, height=1.2, cols=13, rows=11, at=(0, 0, 2),
              gravity=(0, 0, 0), pressure=pressure, damping=0.5)
    for edge in ("top", "bottom", "left", "right"):
        c.pin_edge(edge)
    for _ in range(round(seconds * 24)):
        c.step(1 / 24, substeps=15)
    return c


class TestClothPressure(unittest.TestCase):
    def test_pressure_bulges_toward_normal_monotonic(self):
        centre = lambda c: c.positions[c.index(6, 5)][1]  # noqa: E731
        self.assertAlmostEqual(centre(bulge(0)), 0.0, places=9)
        low, high = centre(bulge(10)), centre(bulge(40))
        self.assertGreater(low, 0.03)
        self.assertGreater(high, low + 0.02)

    def test_negative_pressure_deflates_inward(self):
        c = bulge(-20)
        self.assertLess(c.positions[c.index(6, 5)][1], -0.03)

    def test_pinned_edges_stay_and_strain_bounded(self):
        c = bulge(40)
        for i in c.pinned:
            self.assertAlmostEqual(c.positions[i][1], 0.0, places=9)
        mean, worst = c.strain()
        self.assertLess(mean, 0.05)
        self.assertLess(worst, 0.15)
        self.assertEqual(c.stats()["pressure"], 40.0)

    def test_pressure_validation_and_determinism(self):
        with self.assertRaises(ClothError):
            Cloth(pressure=float("nan"))
        a, b = bulge(25, seconds=0.5), bulge(25, seconds=0.5)
        self.assertEqual(a.positions, b.positions)


if __name__ == "__main__":
    unittest.main(verbosity=2)
