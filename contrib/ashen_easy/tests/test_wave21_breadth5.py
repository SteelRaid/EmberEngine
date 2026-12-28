"""Wave21 breadth5 tests: physics / cloth / liquid / particles, 12 rows.

Unflipped at breadth 481 (CHECKLIST-FINAL 457 + wave20 +24), excluding
wave21 breadth1-3 candidates on disk. Parents at 5/6 first (Soft body
closes), then 4/6 parents (Colliders, Particle emitter core,
Rain/snow/sparks, Cloth close), then Liquid fluid advances 2/6 -> 5/6.
New API this wave: physics.RigidBody.collision_margin +
physics.StaticMesh / World.add_static_mesh (triangle-mesh collider).
Run: python3 -m unittest tests.test_wave21_breadth5  (from ashen_easy/)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import cloth as cl          # noqa: E402
from ashen_easy import liquid as lq         # noqa: E402
from ashen_easy import physics as ph        # noqa: E402
from ashen_easy.soft_hair import jelly_cube  # noqa: E402


class TestWave21Breadth5(unittest.TestCase):
    def test_wave21_soft_bake(self):
        # Soft body: soft bake (5/6 -> 6/6)
        frames = jelly_cube(at=(0, 0, 1.0)).bake(duration=0.5, fps=12)
        self.assertEqual(len(frames), 7)               # frame 0 + 6
        self.assertEqual(len(frames[0]["positions"]), 64)
        self.assertAlmostEqual(frames[0]["height"], 1.2, places=6)
        self.assertLess(frames[-1]["height"], frames[0]["height"])  # squash
        self.assertAlmostEqual(frames[-1]["time"], 0.5, places=9)

    def test_wave21_collision_margin(self):
        # Colliders: collision margin (4/6 -> 5/6), new API
        rests = {}
        for margin in (0.0, 0.25):
            w = ph.World()
            b = w.ball((0, 0, 2), radius=0.5, bounciness=0,
                       collision_margin=margin)
            for _ in range(120):
                w.step(1 / 60)
            rests[margin] = b.position[2]
        self.assertAlmostEqual(rests[0.0], 0.5, places=6)
        self.assertAlmostEqual(rests[0.25], 0.75, places=6)  # radius+margin
        with self.assertRaises(ValueError):
            ph.RigidBody((0, 0, 1), collision_margin=-0.1)

    def test_wave21_collider_shapes_mesh(self):
        # Colliders: collider shapes mesh (5/6 -> 6/6), new API
        w = ph.World()
        w.colliders.append(ph.StaticMesh.ramp(width=4, depth=3, height=1.5))
        b = w.ball((0, 0.8, 2.6), radius=0.4, bounciness=0.1, friction=0.05)
        events = []
        for _ in range(300):
            events += w.step(1 / 60)
        self.assertGreater(sum(1 for e in events if e.other == "ramp"), 10)
        self.assertLess(b.position[1], -1.5)      # rolled downhill off ramp
        self.assertAlmostEqual(b.position[2], 0.4, places=6)  # rests ground
        with self.assertRaises(ValueError):       # bad face index rejected
            ph.StaticMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 9),))

    def test_wave21_particle_bake(self):
        # Particle emitter core: particle bake (4/6 -> 5/6)
        e = ph.Emitter.rain(center=(0, 0, 8), size=(6, 4), rate=200, seed=3)
        frames = e.bake(0.5, 12)
        self.assertEqual(len(frames), 7)
        counts = [len(f["particles"]) for f in frames]
        self.assertEqual(counts[0], 0)
        self.assertTrue(all(b > a for a, b in zip(counts, counts[1:])))
        self.assertIn("alpha", frames[-1]["particles"][0])

    def test_wave21_emitter_validation(self):
        # Particle emitter core: emitter validation (5/6 -> 6/6)
        bad = [dict(rate=-1), dict(spread_degrees=999),
               dict(ground_action="x"), dict(max_particles=0),
               dict(spawn_box=(-1, 0, 0)), dict(direction=(0, 0, 0)),
               dict(bounce=2), dict(lifetime=(2, 1))]
        for kw in bad:
            with self.assertRaises(ValueError, msg=str(kw)):
                ph.Emitter(**kw)
        ph.Emitter()  # defaults valid

    def test_wave21_prewarm_emitter(self):
        # Rain/snow/sparks presets: prewarm emitter (4/6 -> 5/6)
        r = ph.Emitter.rain(center=(0, 0, 8), size=(6, 4), rate=400, seed=1)
        self.assertEqual(len(r), 0)
        r.prewarm(1.0)
        self.assertGreater(len(r), 100)           # frame already filled
        self.assertEqual(r.time, 0.0)             # clock reset to t=0
        zs = [p[2] for p in r.positions()]
        self.assertLess(min(zs), 1.0)             # rain reached near ground
        self.assertGreater(max(zs), 7.0)

    def test_wave21_emitter_shape_area(self):
        # Rain/snow/sparks presets: emitter shape area (5/6 -> 6/6)
        s = ph.Emitter(origin=(0, 0, 5), rate=0, spawn_box=(3, 2, 0),
                       seed=2)
        s.burst(500)
        xs = [p[0] for p in s.positions()]
        ys = [p[1] for p in s.positions()]
        self.assertTrue(all(-3 <= x <= 3 for x in xs))   # 6 m wide area
        self.assertTrue(all(-2 <= y <= 2 for y in ys))   # 4 m deep area
        self.assertGreater(max(xs) - min(xs), 5.5)        # area is filled
        self.assertGreater(max(ys) - min(ys), 3.5)

    def test_wave21_cloth_thickness(self):
        # Cloth simulation: cloth thickness (4/6 -> 5/6)
        rests = {}
        for t in (0.01, 0.08):
            c = cl.Cloth(width=1, height=1, cols=7, rows=7, at=(0, 0, 0.3),
                         orientation="horizontal", thickness=t)
            for _ in range(30):
                c.step(1 / 24)
            rests[t] = min(p[2] for p in c.positions)
        self.assertAlmostEqual(rests[0.01], 0.01, places=6)
        self.assertAlmostEqual(rests[0.08], 0.08, places=6)  # rests on skin

    def test_wave21_cloth_bake_cache(self):
        # Cloth simulation: cloth bake cache (5/6 -> 6/6)
        frames = cl.flag().bake(0.5, 12)
        self.assertEqual(len(frames), 7)
        self.assertTrue(all(len(f["positions"]) == len(frames[0]["positions"])
                            for f in frames))
        self.assertNotEqual(frames[0]["positions"], frames[-1]["positions"])
        self.assertAlmostEqual(frames[-1]["time"], 0.5, places=9)

    def test_wave21_liquid_emitter(self):
        # Liquid fluid (SPH/grid): liquid emitter (2/6 -> 3/6)
        li = lq.Liquid(method="flip", size=(1.2, 1.2, 1.5), seed=1)
        li.add_emitter((0.45, 0.45, 1.2), (0.75, 0.75, 1.4),
                       velocity=(0, 0, -1), rate=300)
        self.assertEqual(len(li), 0)
        for _ in range(12):
            li.step(1 / 24)
        self.assertGreater(len(li), 100)          # ~300/s * 0.5 s spawned
        self.assertLess(li.stats().centroid[2], 1.2)   # and fell

    def test_wave21_liquid_viscosity(self):
        # Liquid fluid (SPH/grid): liquid viscosity (3/6 -> 4/6)
        ke = {}
        for vis in (0.0, 0.5):
            li = lq.Liquid(method="sph", size=(1.2, 1.2, 1.2),
                           viscosity=vis, seed=1)
            li.fill_box((0.2, 0.2, 0.6), (1.0, 1.0, 1.1), spacing=0.12)
            for _ in range(12):
                li.step(1 / 24)
            ke[vis] = li.stats().kinetic_energy
        self.assertLess(ke[0.5], ke[0.0] * 0.8)   # honey calmer than water

    def test_wave21_liquid_bake(self):
        # Liquid fluid (SPH/grid): liquid bake (4/6 -> 5/6)
        li = lq.Liquid(method="flip", size=(1.2, 1.2, 1.5), seed=1)
        li.add_emitter((0.45, 0.45, 1.2), (0.75, 0.75, 1.4),
                       velocity=(0, 0, -1), rate=300)
        frames = li.bake(0.25, 12)
        self.assertEqual(len(frames), 4)          # frame 0 + 3
        counts = [len(f["positions"]) for f in frames]
        self.assertTrue(all(b > a for a, b in zip(counts, counts[1:])))
        self.assertEqual(frames[-1]["stats"].particles, counts[-1])


if __name__ == "__main__":
    unittest.main()
