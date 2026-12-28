"""Wave23 sim named tests: 12 frozen rows, light only.
Run: python3 tests/test_wave23_sim.py  (unittest)"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ashen_easy import EasyScene  # noqa: E402
from ashen_easy.scatter import PointCloud, instance_on_points, noise_attribute  # noqa: E402
import physics as ph  # noqa: E402
import volumes as vol  # noqa: E402

TREE = [{"shape": "cylinder", "radius": 0.1, "height": 1.0, "color": "brown"},
        {"shape": "cone", "radius": 0.8, "height": 2.4, "at": [0, 0, 0.9],
         "color": "green", "_tint": True}]


def particle_points():
    e = ph.sparks(origin=(0, 0, 1), seed=7)
    for _ in range(12):
        e.step(1 / 24)
    return [tuple(p["position"]) for p in e.snapshot()]


def small_vol(**kw):
    kw.setdefault("size", (4.0, 4.0, 4.0))
    kw.setdefault("resolution", (12, 12, 12))
    return vol.Volume(**kw)


class TestWave23Sim(unittest.TestCase):
    def test_wave23_bake_frames(self):
        w = ph.World(); w.ball((0, 0, 3), name="hero")
        frames = w.bake(duration=1, fps=24)
        self.assertEqual(len(frames), 25)
        self.assertEqual(frames[0]["bodies"]["hero"], (0.0, 0.0, 3.0))
        self.assertLess(frames[-1]["bodies"]["hero"][2], 3.0)
        self.assertAlmostEqual(frames[-1]["time"], 1.0, places=9)

    def test_wave23_deterministic_world(self):
        def run():
            w = ph.World()
            w.ball((0, 0, 3), velocity=(1, 0.5, 0), bounciness=0.6, name="ball")
            w.box((1, 0, 2), bounciness=0.4, name="box")
            return [f["bodies"] for f in w.bake(1, fps=24, substeps=2)]
        self.assertEqual(run(), run())

    def test_wave23_angular_velocity_rotates(self):
        w = ph.World(ground_z=None, gravity=(0, 0, 0))
        b = w.ball((0, 0, 0), angular_velocity=(0, 0, 90))
        w.step(1.0)
        self.assertAlmostEqual(b.rotation[2], 90.0)

    def test_wave23_drag_gravity_scale(self):
        w = ph.World(ground_z=None)
        slow = w.ball((0, 0, 0), gravity_scale=0.5); w.step(1.0)
        self.assertAlmostEqual(slow.velocity[2], -4.905, places=6)
        w2 = ph.World(ground_z=None, gravity=(0, 0, 0))
        b = w2.ball((0, 0, 0), velocity=(10, 0, 0), drag=1.0); w2.step(1.0)
        self.assertAlmostEqual(b.velocity[0], 10 / math.e, places=6)

    def test_wave23_box_ball_no_overlap(self):
        w = ph.World()
        crate = w.box((0, 0, 0.5), size=(1, 1, 1), bounciness=0)
        ball = w.ball((0, 0, 3), radius=0.4, bounciness=0.2)
        for _ in range(96):
            w.step(1 / 24, substeps=4)
        self.assertGreater(ball.position[2], 1.0)
        self.assertAlmostEqual(crate.position[2], 0.5, delta=0.05)

    def test_wave23_impulse_wakes_sleeping(self):
        w = ph.World(); b = w.ball((0, 0, 0.5), radius=0.5, bounciness=0)
        for _ in range(24):
            w.step(1 / 24)
        self.assertTrue(b.sleeping)
        b.apply_impulse((0, 0, 5))
        self.assertFalse(b.sleeping)
        self.assertAlmostEqual(b.velocity[2], 5.0)

    def test_wave23_instance_on_particle_points(self):
        pts = particle_points()
        self.assertGreaterEqual(len(pts), 8)
        inst = instance_on_points(PointCloud(pts), variants=TREE, seed=1)
        self.assertEqual(len(inst), len(pts))
        self.assertEqual([tuple(i.position) for i in inst],
                         [tuple(p) for p in pts])

    def test_wave23_particle_scale_attribute(self):
        pts = particle_points()
        cloud = noise_attribute(PointCloud(pts), name="scale", seed=3, scale=1.0,
                                low=0.5, high=2.0)
        scales = cloud.attribute("scale")
        inst = instance_on_points(cloud, variants=TREE, seed=1)
        self.assertTrue(all(abs(i.scale[0] - s) < 1e-9
                            for i, s in zip(inst, scales)))
        self.assertGreater(max(scales) - min(scales), 0.2)

    def test_wave23_realize_instances(self):
        pts = particle_points()
        inst = instance_on_points(PointCloud(pts), variants=TREE, seed=7)
        easy = EasyScene(ground="sage")
        self.assertEqual(inst.add_to_easy(easy), 2 * len(pts))
        scene, _ = easy.build()
        self.assertEqual(len(scene.objects), 1 + 2 * len(pts))

    def test_wave23_wind_centroid(self):
        v = small_vol(wind=(1.5, 0, 0), diffusion=0.0, dissipation=0.0,
                      buoyancy=0.0, turbulence=0.0)
        v.puff((-1, 0, 2), radius=0.6, density=1.0)
        x0 = v.stats().centroid[0]
        for _ in range(24):
            v.step(1 / 24)
        self.assertGreater(v.stats().centroid[0], x0 + 0.5)

    def test_wave23_diffusion_spreads(self):
        v = small_vol(boundary="closed", diffusion=0.05, dissipation=0.0,
                      buoyancy=0.0, turbulence=0.0)
        v.puff((0, 0, 2), radius=0.5, density=2.0)
        before = v.stats()
        for _ in range(24):
            v.step(1 / 24)
        after = v.stats()
        self.assertLess(after.max_density, before.max_density)
        self.assertAlmostEqual(after.total_density, before.total_density,
                               delta=0.02)
        self.assertGreater(v.sample((1.0, 0, 2)), 0.0)

    def test_wave23_cooling_decay(self):
        v = small_vol(diffusion=0.0, dissipation=0.8, cooling=1.5,
                      buoyancy=0.0, turbulence=0.0)
        v.puff((0, 0, 2), radius=1.0, density=1.0, temperature=1200.0)
        peak_d, peak_t = v.stats().max_density, v.stats().max_temperature
        v.step(1.0)
        s = v.stats()
        self.assertLess(s.max_density, peak_d * 0.6)
        self.assertLess(s.max_temperature, peak_t)
        self.assertGreater(s.max_temperature, v.ambient)


if __name__ == "__main__":
    unittest.main(verbosity=2)
