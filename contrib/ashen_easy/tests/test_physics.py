"""Tests for contrib/ashen_easy/physics.py. Run: python -m pytest this file,
or plain: python this file (unittest)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physics import (Emitter, Placement, RigidBody, World, add_to_scene,
                     grid, rain, ring, scatter, snow, sparks)


class TestRigidBody(unittest.TestCase):
    def test_gravity_accelerates_down_z_up(self):
        w = World(ground_z=None)
        b = w.ball((0, 0, 10))
        w.step(1.0)
        self.assertAlmostEqual(b.velocity[2], -9.81, places=6)
        self.assertLess(b.position[2], 10)

    def test_ball_bounces_and_loses_height_then_rests(self):
        w = World()
        b = w.ball((0, 0, 3), radius=0.5, bounciness=0.7, friction=0.0)
        peaks, rising = [], False
        prev_v = 0.0
        for _ in range(24 * 8):
            w.step(1 / 24, substeps=4)
            self.assertGreaterEqual(b.position[2], 0.5 - 1e-9)  # never sinks
            if prev_v <= 0 < b.velocity[2]:
                peaks.append(b.position[2])
            prev_v = b.velocity[2]
        self.assertGreaterEqual(len(peaks), 2)
        self.assertTrue(b.sleeping)
        self.assertAlmostEqual(b.position[2], 0.5, places=6)
        self.assertEqual(b.velocity, (0.0, 0.0, 0.0))

    def test_bounce_peak_is_lower_than_drop(self):
        w = World()
        b = w.ball((0, 0, 3), radius=0.5, bounciness=0.5, friction=0)
        apex_after = 0.0
        bounced = False
        for _ in range(24 * 3):
            events = w.step(1 / 24, substeps=8)
            bounced = bounced or any(e.other == "ground" for e in events)
            if bounced:
                apex_after = max(apex_after, b.position[2])
        self.assertTrue(bounced)
        self.assertLess(apex_after, 3.0)
        self.assertGreater(apex_after, 0.5)

    def test_no_bounce_when_bounciness_zero(self):
        w = World()
        b = w.ball((0, 0, 1), radius=0.5, bounciness=0)
        for _ in range(48):
            w.step(1 / 24, substeps=4)
        self.assertAlmostEqual(b.position[2], 0.5, places=6)
        self.assertTrue(b.sleeping)

    def test_box_rests_on_ground_at_half_height(self):
        w = World()
        b = w.box((0, 0, 2), size=(1, 2, 0.6), bounciness=0.3)
        for _ in range(24 * 4):
            w.step(1 / 24, substeps=4)
        self.assertAlmostEqual(b.position[2], 0.3, places=6)
        self.assertTrue(b.sleeping)

    def test_friction_slows_sliding(self):
        def slide(friction):
            w = World()
            b = w.ball((0, 0, 0.5), radius=0.5, velocity=(4, 0, 0),
                       bounciness=0, friction=friction)
            for _ in range(24):
                w.step(1 / 24, substeps=2)
            return b.position[0]
        self.assertLess(slide(0.9), slide(0.0))

    def test_wall_plane_bounces_back(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        w.add_plane(normal=(-1, 0, 0), offset=-2, name="wall")  # x <= 2
        b = w.ball((0, 0, 0), radius=0.5, velocity=(3, 0, 0), bounciness=1,
                   friction=0)
        events = []
        for _ in range(24):
            events += w.step(1 / 24)
        self.assertLess(b.velocity[0], 0)
        self.assertLessEqual(b.position[0], 1.5 + 1e-9)
        self.assertTrue(any(e.other == "wall" for e in events))

    def test_static_box_is_a_step(self):
        w = World()
        w.add_static_box((0, 0, 0.5), size=(4, 4, 1), name="step")
        b = w.ball((0, 0, 3), radius=0.5, bounciness=0)
        for _ in range(24 * 3):
            w.step(1 / 24, substeps=4)
        self.assertAlmostEqual(b.position[2], 1.5, places=5)

    def test_static_sphere_deflects(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        w.add_static_sphere((2, 0, 0), radius=1)
        b = w.ball((0, 0.3, 0), radius=0.5, velocity=(3, 0, 0),
                   bounciness=1, friction=0)
        for _ in range(24):
            w.step(1 / 24, substeps=4)
        self.assertNotAlmostEqual(b.velocity[1], 0.0, places=3)

    def test_two_balls_collide_and_exchange_momentum(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        a = w.ball((-2, 0, 0), radius=0.5, velocity=(2, 0, 0),
                   bounciness=1, friction=0)
        b = w.ball((2, 0, 0), radius=0.5, velocity=(-2, 0, 0),
                   bounciness=1, friction=0)
        for _ in range(48):
            w.step(1 / 24, substeps=2)
        self.assertLess(a.velocity[0], 0)   # equal mass elastic: swap
        self.assertGreater(b.velocity[0], 0)
        self.assertAlmostEqual(a.velocity[0], -2, places=5)

    def test_heavy_ball_pushes_light_ball(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        heavy = w.ball((-2, 0, 0), radius=0.5, velocity=(2, 0, 0),
                       mass=10, bounciness=1, friction=0)
        light = w.ball((0, 0, 0), radius=0.5, mass=1, bounciness=1,
                       friction=0)
        for _ in range(48):
            w.step(1 / 24, substeps=2)
        self.assertGreater(light.velocity[0], heavy.velocity[0])
        self.assertGreater(light.position[0], 0)

    def test_box_vs_ball_and_box_vs_box_do_not_overlap_forever(self):
        w = World()
        crate = w.box((0, 0, 0.5), size=(1, 1, 1), bounciness=0)
        ball = w.ball((0, 0, 3), radius=0.4, bounciness=0.2)
        for _ in range(24 * 4):
            w.step(1 / 24, substeps=4)
        self.assertGreater(ball.position[2], 1.0)  # rests on/near crate top
        self.assertAlmostEqual(crate.position[2], 0.5, delta=0.05)

    def test_impulse_wakes_sleeping_body(self):
        w = World()
        b = w.ball((0, 0, 0.5), radius=0.5, bounciness=0)
        for _ in range(24):
            w.step(1 / 24)
        self.assertTrue(b.sleeping)
        b.apply_impulse((0, 0, 5))
        self.assertFalse(b.sleeping)
        self.assertAlmostEqual(b.velocity[2], 5.0)

    def test_drag_and_gravity_scale(self):
        w = World(ground_z=None)
        slow = w.ball((0, 0, 0), gravity_scale=0.5)
        w.step(1.0)
        self.assertAlmostEqual(slow.velocity[2], -4.905, places=6)
        w2 = World(ground_z=None, gravity=(0, 0, 0))
        b = w2.ball((0, 0, 0), velocity=(10, 0, 0), drag=1.0)
        w2.step(1.0)
        self.assertAlmostEqual(b.velocity[0], 10 / math.e, places=5)

    def test_angular_velocity_rotates(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        b = w.ball((0, 0, 0), angular_velocity=(0, 0, 90))
        w.step(1.0)
        self.assertAlmostEqual(b.rotation[2], 90.0)

    def test_bake_frames(self):
        w = World()
        w.ball((0, 0, 3), name="hero")
        frames = w.bake(duration=1, fps=24)
        self.assertEqual(len(frames), 25)
        self.assertEqual(frames[0]["bodies"]["hero"], (0.0, 0.0, 3.0))
        self.assertLess(frames[-1]["bodies"]["hero"][2], 3.0)
        self.assertAlmostEqual(frames[-1]["time"], 1.0)

    def test_deterministic_world(self):
        def run():
            w = World()
            w.ball((0, 0, 3), velocity=(1, 0.5, 0), bounciness=0.6)
            w.box((1, 0, 2), bounciness=0.4)
            return [f["bodies"] for f in w.bake(2, fps=24, substeps=2)]
        self.assertEqual(run(), run())

    def test_collision_event_reports_impact(self):
        w = World()
        w.ball((0, 0, 2), radius=0.5, name="drop")
        events = []
        for _ in range(24):
            events += w.step(1 / 24, substeps=4)
        ground = [e for e in events if e.other == "ground"]
        self.assertTrue(ground)
        self.assertGreater(ground[0].impact_speed, 3)
        self.assertEqual(ground[0].body, "drop")
        self.assertEqual(ground[0].normal, (0.0, 0.0, 1.0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            RigidBody((0, 0), shape="sphere")
        with self.assertRaises(ValueError):
            RigidBody((0, 0, 0), shape="cone")
        with self.assertRaises(ValueError):
            RigidBody((0, 0, 0), bounciness=2)
        with self.assertRaises(ValueError):
            World().step(0)
        with self.assertRaises(ValueError):
            World().ball((0, 0, float("nan")))


class TestParticles(unittest.TestCase):
    def test_rain_falls_down_and_dies_at_ground(self):
        e = rain(center=(0, 0, 5), size=(10, 6), rate=240, seed=3)
        e.prewarm(1.0)
        self.assertGreater(len(e), 50)
        self.assertTrue(all(p.velocity[2] < -5 for p in e.particles))
        self.assertTrue(all(p.position[2] > 0 for p in e.particles))
        self.assertTrue(all(abs(p.position[0]) <= 5.01 for p in e.particles))
        self.assertTrue(all(abs(p.position[1]) <= 3.01 for p in e.particles))
        self.assertEqual(e.particles[0].stretch, 8.0)

    def test_sparks_burst_up_then_fall_and_bounce(self):
        e = sparks(origin=(0, 0, 0.2), rate=0, seed=1)
        e.burst(100)
        self.assertEqual(len(e), 100)
        self.assertTrue(all(p.velocity[2] > 0 for p in e.particles))
        for _ in range(60):
            e.step(1 / 60)
        self.assertTrue(all(p.position[2] >= 0 for p in e.particles))
        self.assertLess(len(e), 100)  # some expired

    def test_snow_falls_slowly_and_settles(self):
        e = snow(center=(0, 0, 2), size=(8, 8), rate=60, seed=2)
        e.prewarm(2.0)
        self.assertGreater(len(e), 20)
        speeds = [abs(p.velocity[2]) for p in e.particles if p.position[2] > 0]
        self.assertTrue(all(s < 3 for s in speeds))
        for _ in range(60 * 6):
            e.step(1 / 60)
        settled = [p for p in e.particles if p.position[2] == 0.0]
        self.assertTrue(settled)

    def test_emitter_deterministic_by_seed(self):
        def run(seed):
            e = Emitter.sparks(rate=120, seed=seed)
            for _ in range(30):
                e.step(1 / 30)
            return e.positions()
        self.assertEqual(run(7), run(7))
        self.assertNotEqual(run(7), run(8))

    def test_rate_accumulates_fractionally(self):
        e = Emitter(rate=10, lifetime=10, ground_z=None, seed=0)
        for _ in range(10):
            e.step(0.1)
        self.assertEqual(len(e), 10)

    def test_max_particles_cap(self):
        e = Emitter(rate=10000, lifetime=10, max_particles=50, seed=0, ground_z=None)
        e.step(1.0)
        self.assertEqual(len(e), 50)
        e.burst(100)
        self.assertEqual(len(e), 50)

    def test_wind_pushes_particles(self):
        e = Emitter(rate=0, lifetime=10, gravity=(0, 0, 0), wind=(2, 0, 0),
                    ground_z=None, speed=0, seed=0)
        e.burst(5)
        e.step(1.0)
        self.assertTrue(all(abs(p.position[0] - 2) < 1e-9
                            for p in e.particles))

    def test_alpha_fades_and_snapshot_shape(self):
        e = sparks(rate=0, seed=0)
        e.burst(3)
        snap = e.snapshot()
        self.assertEqual(set(snap[0]),
                         {"position", "velocity", "size", "color", "alpha",
                          "stretch"})
        p = e.particles[0]
        p.age = p.lifetime * 0.9
        self.assertLess(p.alpha, 0.5)

    def test_bake(self):
        e = rain(rate=120, seed=0)
        frames = e.bake(duration=0.5, fps=10)
        self.assertEqual(len(frames), 6)
        self.assertGreater(len(frames[-1]["particles"]), 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Emitter(direction=(0, 0, 0))
        with self.assertRaises(ValueError):
            Emitter(ground_action="explode")
        with self.assertRaises(ValueError):
            Emitter(lifetime=(2, 1))


class TestScatter(unittest.TestCase):
    def test_scatter_rect_bounds_count_determinism(self):
        a = scatter(50, center=(10, 0, 1), size=(20, 10), seed=5)
        b = scatter(50, center=(10, 0, 1), size=(20, 10), seed=5)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 50)
        self.assertTrue(all(0 <= p.position[0] <= 20 for p in a))
        self.assertTrue(all(-5 <= p.position[1] <= 5 for p in a))
        self.assertTrue(all(p.position[2] == 1 for p in a))
        self.assertTrue(all(0.8 <= p.scale <= 1.2 for p in a))
        self.assertTrue(all(0 <= p.rotation[2] <= 360 for p in a))
        self.assertNotEqual(a, scatter(50, center=(10, 0, 1),
                                       size=(20, 10), seed=6))

    def test_scatter_disc_and_ring_shape(self):
        disc = scatter(100, radius=5, seed=1)
        self.assertTrue(all(math.hypot(p.position[0], p.position[1]) <= 5.001
                            for p in disc))
        ring_pts = scatter(20, radius=5, shape="ring", seed=1)
        self.assertTrue(all(abs(math.hypot(p.position[0], p.position[1]) - 5)
                            < 1e-9 for p in ring_pts))

    def test_min_distance_respected(self):
        pts = scatter(40, size=(30, 30), seed=2, min_distance=2.0)
        for i, p in enumerate(pts):
            for q in pts[i + 1:]:
                d = math.hypot(p.position[0] - q.position[0],
                               p.position[1] - q.position[1])
                self.assertGreaterEqual(d, 2.0 - 1e-9)

    def test_min_distance_impossible_raises_not_clumps(self):
        with self.assertRaises(ValueError):
            scatter(100, size=(2, 2), seed=0, min_distance=5, attempts=20)

    def test_avoid_clearing_and_rect(self):
        pts = scatter(80, size=(20, 20), seed=3, avoid=[(0, 0, 4)],
                      avoid_rects=[(6, 6, 4, 4)])
        self.assertTrue(all(math.hypot(p.position[0], p.position[1]) >= 4
                            for p in pts))
        self.assertTrue(all(not (4 < p.position[0] < 8
                                 and 4 < p.position[1] < 8) for p in pts))

    def test_height_function_follows_terrain(self):
        pts = scatter(10, size=(10, 10), seed=0,
                      height=lambda x, y: 0.1 * x + 2)
        self.assertTrue(all(abs(p.position[2] - (0.1 * p.position[0] + 2))
                            < 1e-9 for p in pts))

    def test_grid(self):
        pts = grid(3, 4, spacing=2, center=(0, 0, 0))
        self.assertEqual(len(pts), 12)
        xs = sorted({p.position[0] for p in pts})
        self.assertEqual(xs, [-3.0, -1.0, 1.0, 3.0])
        jittered = grid(3, 4, spacing=2, jitter=0.3, seed=1)
        self.assertNotEqual(pts, jittered)
        self.assertEqual(jittered, grid(3, 4, spacing=2, jitter=0.3, seed=1))

    def test_ring_face_center(self):
        pts = ring(8, radius=5, face_center=True)
        self.assertEqual(len(pts), 8)
        self.assertTrue(all(abs(math.hypot(p.position[0], p.position[1]) - 5)
                            < 1e-9 for p in pts))
        # Point at angle 0 sits at +x and must yaw 180 to face the centre.
        self.assertAlmostEqual(pts[0].rotation[2], 180.0)

    def test_add_to_scene_duck_typed(self):
        calls = []

        class FakeScene:
            def add(self, mesh, material, position, rotation, scale,
                    casts_shadow=True):
                calls.append((mesh, material, position, rotation, scale,
                              casts_shadow))
                return ("instance", len(calls))

        pts = scatter(5, seed=0)
        out = add_to_scene(FakeScene(), "mesh", "mat", pts)
        self.assertEqual(len(out), 5)
        self.assertEqual(calls[0][2], pts[0].position)
        self.assertEqual(calls[0][4], pts[0].scale)
        with self.assertRaises(TypeError):
            add_to_scene(object(), "m", "m", pts)

    def test_placement_dict_and_validation(self):
        p = Placement((1, 2, 3), (0, 0, 90), 2.0, 4)
        self.assertEqual(p.as_dict()["scale"], 2.0)
        with self.assertRaises(ValueError):
            scatter(5, shape="blob")
        with self.assertRaises(ValueError):
            scatter(-1)
        self.assertEqual(scatter(0), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
