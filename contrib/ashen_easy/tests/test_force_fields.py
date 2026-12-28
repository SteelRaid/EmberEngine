"""Tests for force_fields.py. Run: python -m pytest this file, or plain."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from force_fields import (FieldStack, MagneticField, TurbulenceField,
                          VortexField, apply_fields, bake_with_fields, magnet,
                          sample_field, step_with_fields, tornado, turbulence,
                          vortex, wind)
from physics import Emitter, World


def length(v):
    return math.sqrt(sum(c * c for c in v))


class TestTurbulence(unittest.TestCase):
    def test_nonzero_bounded_and_deterministic(self):
        f = turbulence(strength=6, size=1.5, seed=3)
        pts = [(x * 0.7, y * 0.7, 1.0) for x in range(-3, 4) for y in range(-3, 4)]
        a = sample_field(f, pts, time=0.5)
        b = sample_field(turbulence(strength=6, size=1.5, seed=3), pts, time=0.5)
        self.assertEqual(a, b)
        self.assertTrue(any(length(v) > 0.1 for v in a))
        self.assertTrue(all(length(v) < 30 for v in a))

    def test_divergence_free(self):
        f = turbulence(strength=5, size=2.0, seed=1, flow=0)
        p, h = (0.4, -0.3, 0.8), 1e-4
        div = 0.0
        for axis in range(3):
            plus = list(p); plus[axis] += h
            minus = list(p); minus[axis] -= h
            div += (f.acceleration(plus)[axis]
                    - f.acceleration(minus)[axis]) / (2 * h)
        self.assertAlmostEqual(div, 0.0, places=3)

    def test_radius_falloff_and_seed_changes_field(self):
        f = turbulence(strength=5, radius=2.0, seed=1)
        self.assertEqual(f.acceleration((10, 0, 0)), (0.0, 0.0, 0.0))
        other = turbulence(strength=5, seed=2)
        self.assertNotEqual(turbulence(seed=1).acceleration((0.3, 0.2, 0.1)),
                            other.acceleration((0.3, 0.2, 0.1)))

    def test_evolves_with_time(self):
        f = turbulence(seed=1, flow=1.0)
        self.assertNotEqual(f.acceleration((0.3, 0.2, 0.1), time=0),
                            f.acceleration((0.3, 0.2, 0.1), time=2.0))


class TestVortex(unittest.TestCase):
    def test_tangential_direction_and_lift(self):
        v = vortex(center=(0, 0, 0), strength=8, core_radius=1.0, lift=2.0)
        a = v.acceleration((1, 0, 0))          # +x point, axis +z -> +y push
        self.assertAlmostEqual(a[0], 0.0, places=9)
        self.assertAlmostEqual(a[1], 8.0, places=9)
        self.assertAlmostEqual(a[2], 2.0, places=9)

    def test_core_profile_no_singularity(self):
        v = vortex(strength=8, core_radius=1.0)
        self.assertEqual(v.acceleration((0, 0, 5)), (0.0, 0.0, 0.0))
        near = length(v.acceleration((0.1, 0, 0)))
        peak = length(v.acceleration((1, 0, 0)))
        far = length(v.acceleration((4, 0, 0)))
        self.assertLess(near, peak)
        self.assertLess(far, peak)
        self.assertAlmostEqual(far, 2.0, places=9)   # 8 * core/r

    def test_inflow_pulls_to_axis_and_spins_particles(self):
        e = Emitter(origin=(2, 0, 1), rate=0, lifetime=(10, 10),
                    speed=(0, 0), gravity=(0, 0, 0), ground_z=None, seed=0)
        e.burst(1)
        fields = [vortex(center=(0, 0, 0), strength=6, inflow=2.0, lift=1.0)]
        angles = []
        for _ in range(48):
            step_with_fields(e, fields, 1 / 24)
            p = e.particles[0].position
            angles.append(math.atan2(p[1], p[0]))
        self.assertGreater(abs(angles[-1] - angles[0]), 0.3)   # it orbited
        self.assertGreater(e.particles[0].position[2], 1.0)    # lift worked


class TestMagnetic(unittest.TestCase):
    def test_pole_attracts_and_charge_flips(self):
        m = magnet(center=(0, 0, 0), strength=20)
        pos = m.acceleration((2, 0, 0), charge=1)
        neg = m.acceleration((2, 0, 0), charge=-1)
        self.assertLess(pos[0], 0)             # pulled toward pole
        self.assertGreater(neg[0], 0)          # opposite charge repelled
        self.assertEqual(m.acceleration((2, 0, 0), charge=0), (0.0, 0.0, 0.0))

    def test_pole_stronger_nearer_but_finite_at_centre(self):
        m = magnet(strength=20)
        self.assertGreater(length(m.acceleration((0.5, 0, 0))),
                           length(m.acceleration((3, 0, 0))))
        self.assertEqual(m.acceleration((0, 0, 0)), (0.0, 0.0, 0.0))
        self.assertTrue(math.isfinite(length(m.acceleration((0.01, 0, 0)))))

    def test_lorentz_perpendicular_preserves_speed(self):
        m = MagneticField(mode="lorentz", b_field=(0, 0, 1), strength=1.0)
        a = m.acceleration((0, 0, 0), velocity=(3, 0, 0))
        self.assertAlmostEqual(a[0], 0.0, places=9)
        self.assertAlmostEqual(a[1], -3.0, places=9)   # v x B
        # Integrate a charged particle: speed ~constant, path curves.
        e = Emitter(origin=(0, 0, 0), rate=0, lifetime=(10, 10),
                    speed=(0, 0), gravity=(0, 0, 0), ground_z=None, seed=0)
        e.burst(1)
        e.particles[0].velocity = (3.0, 0.0, 0.0)
        for _ in range(240):
            step_with_fields(e, [m], 1 / 240)
        v = e.particles[0].velocity
        self.assertAlmostEqual(length(v), 3.0, delta=0.05)
        self.assertLess(v[1], -1.0)            # direction rotated


class TestApplying(unittest.TestCase):
    def test_stack_sums_and_wind_gusts(self):
        stack = FieldStack([wind((1, 0, 0), 3), wind((0, 1, 0), 4)])
        self.assertEqual(stack.acceleration((0, 0, 0)), (3.0, 4.0, 0.0))
        gusty = wind(strength=3, gust=1.0, gust_frequency=0.25)
        self.assertNotEqual(gusty.acceleration((0, 0, 0), time=0),
                            gusty.acceleration((0, 0, 0), time=1))

    def test_world_body_pulled_by_magnet_and_wakes(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        ball = w.ball((3, 0, 0), radius=0.3)
        ball.sleeping = True
        pushed = apply_fields(w, [magnet(center=(0, 0, 0), strength=30)], 0.1)
        self.assertEqual(pushed, 1)
        self.assertFalse(ball.sleeping)
        self.assertLess(ball.velocity[0], 0)

    def test_bake_with_tornado_deterministic(self):
        def run():
            e = Emitter(origin=(0, 0, 0.2), rate=120, lifetime=(1, 2),
                        speed=(0.5, 1), seed=5)
            return bake_with_fields(e, tornado(seed=5), duration=1, fps=12)
        a, b = run(), run()
        self.assertEqual(len(a), 13)
        self.assertEqual(a[-1]["particles"], b[-1]["particles"])
        self.assertGreater(len(a[-1]["particles"]), 20)

    def test_validation(self):
        with self.assertRaises(ValueError):
            VortexField(axis=(0, 0, 0))
        with self.assertRaises(ValueError):
            MagneticField(mode="magic")
        with self.assertRaises(ValueError):
            TurbulenceField(size=0)


if __name__ == "__main__":
    unittest.main()
