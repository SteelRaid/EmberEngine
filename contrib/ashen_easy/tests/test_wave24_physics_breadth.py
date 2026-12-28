"""Wave24 physics/sim breadth: new Blender sub-feature helpers.
Run: python3 tests/test_wave24_physics_breadth.py  (unittest, light)"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import physics as ph  # noqa: E402
import cloth as cl  # noqa: E402
import liquid as lq  # noqa: E402
import soft_hair as sh  # noqa: E402
import destruction as de  # noqa: E402
import force_fields as ff  # noqa: E402
import joints as jo  # noqa: E402


class TestPhysicsBreadth(unittest.TestCase):
    def test_volume_inertia_density(self):
        w = ph.World()
        ball = w.ball((0, 0, 1), radius=0.5)
        self.assertAlmostEqual(ph.body_volume(ball), 4 / 3 * math.pi * 0.125)
        self.assertAlmostEqual(ph.body_inertia(ball)[0], 0.4 * 0.25)
        ph.apply_density(ball, 1000)
        self.assertAlmostEqual(ball.mass, 1000 * ph.body_volume(ball))
        box = w.box((2, 0, 1), size=(2, 2, 2))
        self.assertAlmostEqual(ph.body_volume(box), 8.0)

    def test_momentum_com_energy(self):
        w = ph.World()
        w.ball((0, 0, 1), velocity=(2, 0, 0), mass=3)
        w.ball((2, 0, 1), velocity=(0, 0, 0), mass=1)
        self.assertEqual(ph.world_momentum(w), (6.0, 0.0, 0.0))
        self.assertAlmostEqual(ph.center_of_mass(w)[0], 0.5)
        energy = ph.world_energy(w)
        self.assertAlmostEqual(energy["kinetic"], 6.0)
        self.assertGreater(energy["potential"], 0)

    def test_explosion_falloff(self):
        w = ph.World(ground_z=None)
        near = w.ball((0.5, 0, 0), mass=1)
        far = w.ball((4.9, 0, 0), mass=1)
        outside = w.ball((9, 0, 0), mass=1)
        hit = ph.explosion(w, (0, 0, 0), power=10, radius=5)
        self.assertEqual(len(hit), 2)
        self.assertGreater(near.speed, far.speed)
        self.assertEqual(outside.speed, 0.0)

    def test_queries_and_raycast(self):
        w = ph.World()
        a = w.ball((0, 0, 1), radius=0.5)
        w.box((3, 0, 1), size=(1, 1, 1))
        self.assertEqual(ph.bodies_in_sphere(w, (0, 0, 1), 1), [a])
        self.assertEqual(len(ph.bodies_in_box(w, (-1, -1, 0), (1, 1, 2))), 1)
        hit = ph.raycast_world(w, (-3, 0, 1), (1, 0, 0))
        self.assertIs(hit["body"], a)
        self.assertAlmostEqual(hit["distance"], 2.5)
        self.assertIsNone(ph.raycast_world(w, (-3, 5, 1), (1, 0, 0)))

    def test_sleep_wake(self):
        w = ph.World()
        w.ball((0, 0, 1), velocity=(0.01, 0, 0))
        w.ball((2, 0, 1), velocity=(5, 0, 0))
        self.assertEqual(ph.sleep_bodies(w, speed=0.1), 1)
        self.assertEqual(ph.wake_bodies(w), 1)

    def test_trajectory_and_presets(self):
        pts = ph.ballistic_trajectory((0, 0, 0), (10, 0, 10), duration=2,
                                      steps=20)
        self.assertEqual(len(pts), 21)
        self.assertAlmostEqual(pts[-1][0], 20.0)
        for preset in (ph.smoke, ph.fire, ph.confetti):
            emitter = preset(seed=1)
            emitter.burst(10)
            self.assertEqual(len(emitter.particles), 10)
        conf = ph.confetti(seed=2)
        conf.burst(5)
        self.assertEqual(ph.recolour_confetti(conf), 5)
        self.assertEqual(conf.particles[1].color, ph.CONFETTI_PALETTE[1])
        removed = ph.kill_particles_in_box(conf, (-9, -9, -9), (9, 9, 9))
        self.assertEqual(removed, 5)


class TestClothBreadth(unittest.TestCase):
    def make(self):
        return cl.Cloth(width=2, height=1, cols=9, rows=7, at=(0, 0, 2))

    def test_area_uv_centroid(self):
        c = self.make()
        self.assertAlmostEqual(cl.cloth_area(c), 2.0, places=5)
        self.assertEqual(len(cl.cloth_uvs(c)), 63)
        self.assertEqual(cl.cloth_uvs(c)[0], (0.0, 0.0))
        self.assertAlmostEqual(cl.cloth_centroid(c)[2], 2.0)

    def test_sew_shrink_tear(self):
        c = self.make()
        before = len(c.constraints)
        self.assertEqual(cl.sew_edges(c, "left", "right", shrink=0.5), 7)
        self.assertEqual(len(c.constraints), before + 7)
        rest = c.constraints[0].rest
        cl.set_rest_scale(c, 0.5)
        self.assertAlmostEqual(c.constraints[0].rest, rest * 0.5)
        self.assertGreater(cl.tear_at(c, (0, 0, 2), 0.3), 0)

    def test_pin_weights_wrinkles_wet(self):
        c = self.make()
        targets = [(p[0], p[1], p[2] + 1) for p in c.positions]
        moved = cl.apply_pin_weights(c, targets, [1.0] * 63, strength=0.5)
        self.assertAlmostEqual(moved, 0.5)
        self.assertGreater(cl.add_wrinkles(c, amplitude=0.05), 0)
        mass, damping = cl.wet_cloth(c, 1.0)
        self.assertGreater(mass, 0.4)
        self.assertGreater(damping, 0.08)

    def test_cache_strain_solidify_gust(self):
        c = self.make()
        c.pin_edge("top")
        cache = cl.cloth_cache(c)
        c.step(1 / 24, substeps=4)
        cl.restore_cloth_cache(c, cache)
        self.assertEqual(c.positions[0], tuple(cache["positions"][0]))
        self.assertEqual(len(cl.strain_colours(c)), 63)
        front, back = cl.solidify_positions(c, 0.02)
        self.assertEqual(len(front), len(back))
        self.assertNotEqual(cl.gust_wind((2, 0, 0), 0.5), (2.0, 0.0, 0.0))


class TestLiquidBreadth(unittest.TestCase):
    def make(self):
        sim = lq.Liquid(size=(1, 1, 1), resolution=(10, 10, 10), seed=0)
        sim.fill_box((0.1, 0.1, 0.1), (0.5, 0.5, 0.5), spacing=0.1)
        return sim

    def test_materials(self):
        self.assertGreater(lq.fluid_material("honey")["viscosity"],
                           lq.fluid_material("water")["viscosity"])
        with self.assertRaises(ValueError):
            lq.fluid_material("plasma")

    def test_fill_cylinder_volume_probe(self):
        sim = lq.Liquid(size=(1, 1, 1), resolution=(10, 10, 10))
        lq.fill_cylinder(sim, (0.5, 0.5, 0), radius=0.3, height=0.5,
                         spacing=0.1)
        self.assertGreater(len(sim), 0)
        self.assertGreater(lq.liquid_volume(sim), 0)
        self.assertIsNotNone(lq.surface_height(sim))
        self.assertIsNone(lq.surface_height(lq.Liquid(size=(1, 1, 1),
                                                      resolution=(4, 4, 4))))

    def test_splash_stir_drain_scale(self):
        sim = self.make()
        self.assertGreater(lq.splash(sim, (0.3, 0.3, 0.3), power=2), 0)
        self.assertGreater(sim.stats().max_speed, 0)
        self.assertGreater(lq.stir(sim, center=(0.3, 0.3, 0)), 0)
        before = sim.stats().max_speed
        lq.scale_velocities(sim, 0.5)
        self.assertAlmostEqual(sim.stats().max_speed, before * 0.5, places=5)
        removed = lq.drain_below(sim, 0.35)
        self.assertGreater(removed, 0)
        self.assertEqual(sim.removed_particles, removed)

    def test_merge_colours_buoyancy_wavetank(self):
        a, b = self.make(), self.make()
        count = lq.merge_liquid(a, b)
        self.assertEqual(count, 2 * len(b))
        self.assertEqual(len(lq.speed_colours(a)), count)
        self.assertAlmostEqual(lq.buoyancy_force(1.0), 9810.0)
        tank = lq.wave_tank(size=(2, 1, 1), resolution=(20, 10, 10))
        self.assertGreater(len(tank), 0)
        lo, hi = lq.add_sphere_obstacle(tank, (1, 0.5, 0.5), 0.2)
        self.assertAlmostEqual(hi[0] - lo[0], 0.4)


class TestSoftHairBreadth(unittest.TestCase):
    def test_materials_squash_poke(self):
        body = sh.jelly_cube(size=1.2, at=(0, 0, 2), resolution=3,
                             **sh.soft_material("rubber"))
        self.assertAlmostEqual(sh.volume_ratio(body), 1.0, places=4)
        sh.squash(body, axis=2, amount=0.4)
        lo, hi = body.bounds()
        self.assertLess(hi[2] - lo[2], 1.2)
        self.assertGreater(sh.poke(body, (0, 0, 3), radius=1.0), 0)
        self.assertGreater(sh.soft_impulse(body, (0, 0, 1)), 0)
        with self.assertRaises(sh.SoftHairError):
            sh.soft_material("steel")

    def test_hair_groom_ops(self):
        hair = sh.hair_cap(guides=12, length=1.0, seed=1)
        before = sum(sh.strand_lengths(hair)) / 12
        sh.curl_hair(hair, curl=0.6)
        sh.frizz_hair(hair, amount=0.03)
        mean = sh.cut_hair(hair, 0.5)
        self.assertLess(mean, before)
        clump, droop, damping = sh.wet_hair(hair, 1.0)
        self.assertGreater(clump, 0.35)
        self.assertGreaterEqual(sh.scalp_collide(hair), 0)
        self.assertEqual(len(sh.hair_colours(hair)), 12)

    def test_groom_presets(self):
        self.assertEqual(sh.mohawk(guides=10).guide_count, 10)
        tail = sh.ponytail(guides=10)
        self.assertEqual(tail.guide_count, 10)
        self.assertLess(tail.tips()[0][2], tail.center[2])


class TestDestructionBreadth(unittest.TestCase):
    def make(self):
        obj = de.crate(center=(0, 0, 0.5), size=1.0, chunks=12, seed=1)
        return obj

    def test_queries_preview(self):
        obj = self.make()
        self.assertIsNotNone(de.chunk_at_point(obj, (0, 0, 0.5)))
        self.assertIsNone(de.chunk_at_point(obj, (9, 9, 9)))
        self.assertIsNotNone(de.weakest_chunk(obj))
        self.assertEqual(len(de.largest_chunks(obj, 3)), 3)
        health = obj.health
        would = de.damage_preview(obj, 10000)
        self.assertEqual(len(would), len(obj.attached_chunks))
        self.assertEqual(obj.health, health)  # dry run, no mutation

    def test_repair_mesh_cracks_stats(self):
        obj = de.brick_wall(seed=2)
        self.assertGreater(len(de.support_edges(obj)), 0)
        obj.damage(60, point=(0, 0, 1.5), radius=2)
        self.assertLess(de.health_fraction(obj), 1.0)
        self.assertGreater(len(de.crack_points(obj, count=20)), 0)
        mesh = de.chunk_mesh_data(obj)
        self.assertGreater(len(mesh["vertices"]), 0)
        self.assertGreater(de.debris_estimate(obj), 40)
        de.repair(obj)
        self.assertEqual(de.health_fraction(obj), 1.0)

    def test_shatter_rubble_presets(self):
        world = ph.World()
        obj = de.glass_pane(seed=3)
        result = de.shatter_into_world(obj, world, impulse=1.5)
        self.assertGreater(result.detached_count, 0)
        stats = de.rubble_stats(obj)
        self.assertEqual(stats["count"], result.detached_count)
        self.assertGreater(stats["mass"], 0)


class TestForceFieldBreadth(unittest.TestCase):
    def test_new_fields(self):
        self.assertEqual(ff.uniform((1, 2, 3)).acceleration((0, 0, 0)),
                         (1.0, 2.0, 3.0))
        self.assertGreater(ff.buoyancy(surface_z=1).acceleration((0, 0, 0))[2], 0)
        self.assertEqual(ff.buoyancy(surface_z=0).acceleration((0, 0, 1)),
                         (0.0, 0.0, 0.0))
        repel = ff.repel_sphere(center=(0, 0, 0), radius=1, strength=10)
        self.assertGreater(repel.acceleration((0.5, 0, 0))[0], 0)
        self.assertEqual(repel.acceleration((2, 0, 0)), (0.0, 0.0, 0.0))
        plane = ff.plane_attractor(strength=4)
        self.assertLess(plane.acceleration((0, 0, 2))[2], 0)
        self.assertGreater(plane.acceleration((0, 0, -2))[2], 0)

    def test_wrappers(self):
        inner = ff.uniform((10, 0, 0))
        self.assertEqual(ff.masked(inner, radius=1).acceleration((5, 0, 0)),
                         (0.0, 0.0, 0.0))
        self.assertEqual(ff.masked(inner, radius=1, invert=True)
                         .acceleration((5, 0, 0)), (10.0, 0.0, 0.0))
        pulse = ff.pulsed(inner, period=1, duty=0.5)
        self.assertEqual(pulse.acceleration((0, 0, 0), time=0.25), (10.0, 0.0, 0.0))
        self.assertEqual(pulse.acceleration((0, 0, 0), time=0.75), (0.0, 0.0, 0.0))
        capped = ff.clamped(inner, max_accel=3).acceleration((0, 0, 0))
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in capped)), 3.0)
        self.assertEqual(ff.scaled(inner, -1).acceleration((0, 0, 0)),
                         (-10.0, 0.0, 0.0))

    def test_stats_and_well(self):
        stats = ff.field_stats([ff.uniform((0, 0, -9.81))],
                               [(0, 0, 0), (1, 0, 0)])
        self.assertAlmostEqual(stats["max"], 9.81)
        well = ff.gravity_well(center=(0, 0, 0), strength=30, radius=6)
        self.assertLess(well.acceleration((2, 0, 0))[0], 0)  # pulled in


class TestJointBreadth(unittest.TestCase):
    def test_spring_tuning(self):
        stiffness, damping = jo.spring_tuning(mass=2, period=1.0,
                                              damping_ratio=0.2)
        self.assertAlmostEqual(stiffness, 2 * (2 * math.pi) ** 2)
        self.assertGreater(damping, 0)

    def test_presets_step(self):
        world = ph.World()
        body, joint = jo.pendulum(world, pivot=(0, 0, 4), length=2)
        door_body, door_joint = jo.door(world, hinge_at=(3, 0, 1))
        bodies, joints = jo.chain(world, start=(-3, 0, 4), links=4)
        self.assertEqual(len(bodies), 4)
        self.assertEqual(len(joints), 4)
        for _ in range(24):
            world.step(1 / 24, substeps=2)
        self.assertLess(body.position[2], 4)
        report = jo.joint_report(world)
        self.assertEqual(len(report), len(world.joints))
        self.assertGreaterEqual(jo.max_joint_load(world), 0)

    def test_break_repair(self):
        world = ph.World()
        jo.chain(world, links=3)
        self.assertEqual(jo.break_all_joints(world), 3)
        self.assertEqual(len(jo.broken_joints(world)), 3)
        self.assertEqual(jo.repair_joints(world), 3)
        self.assertEqual(jo.broken_joints(world), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
