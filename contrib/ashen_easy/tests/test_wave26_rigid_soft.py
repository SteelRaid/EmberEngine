"""Wave26 Area11+12: destruction break-on-impact / constraint break
force / cluster fracture; smoke prewarm, fire explosion/temperature/
buoyancy, fog mist/density sample, unified sim cache (bake dict,
dict roundtrip, clear/reset, deterministic seed, large-step cap,
compression). One named test per remaining frozen row (15).
Run: python3 -m pytest tests/test_wave26_rigid_soft.py
"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from destruction import (Destructible, break_on_impact, cluster_fracture,
                         constraint_break_force, detach_cluster)
from physics import World
from volumes import SimCache, Volume, explosion, fire, mist, smoke


def crate():
    return Destructible(center=(0, 0, 1), size=(2, 2, 2), health=200,
                        name="crate").fracture(24, seed=7,
                                               bond_strength=20)


def wall():
    return Destructible(center=(0, 0, 1.5), size=(4, 0.4, 3), health=500,
                        name="wall").fracture(27, seed=1, pattern="grid",
                                              bond_strength=30)


def small_smoke(seed=5):
    return smoke(size=(4, 4, 5), resolution=(12, 12, 14), seed=seed)


class TestDestructionWave26(unittest.TestCase):
    def test_wave26_break_on_impact(self):
        # At/below threshold: untouched. Above: local chunks detach
        # into the world as rigid bodies, damage = scaled KE above
        # threshold, object survives a medium hit.
        for speed in (0.5, 2.0):
            obj, world = crate(), World()
            r = break_on_impact(obj, speed, impact_mass=2,
                                point=(1, 0, 1), world=world)
            self.assertFalse(r["broke"])
            self.assertEqual((r["detached"], r["damage"]), ([], 0.0))
            self.assertEqual((obj.health, obj.integrity), (200.0, 1.0))
            self.assertEqual(len(world.bodies), 0)
        obj, world = crate(), World()
        r = break_on_impact(obj, 6.0, impact_mass=2, point=(1, 0, 1),
                            world=world)
        self.assertTrue(r["broke"])
        self.assertGreater(len(r["detached"]), 0)
        self.assertAlmostEqual(r["energy"], 0.5 * 2 * (36 - 4))
        self.assertAlmostEqual(r["damage"], 2.0 * r["energy"])
        self.assertEqual(len(world.bodies), len(r["detached"]))
        self.assertFalse(r["destroyed"])
        self.assertLess(r["integrity"], 1.0)
        self.assertTrue(all(not c.attached for c in obj.chunks
                            if c.index in r["detached"]))

    def test_wave26_constraint_break_force(self):
        # Bond break force = strength: below every strength nothing
        # breaks; above some, exactly those break; above all, the
        # unsupported upper chunks collapse into the world.
        obj, world = wall(), World()
        strengths = sorted(b.strength for b in obj.bonds)
        r = constraint_break_force(obj, strengths[0] - 0.1, world=world)
        self.assertEqual((r["broken_count"], r["detached"]), (0, []))
        self.assertEqual(r["intact_bonds"], len(strengths))

        obj, world = wall(), World()
        mid = strengths[len(strengths) // 2]
        r = constraint_break_force(obj, mid + 0.1, world=world)
        expect = sum(1 for s in strengths if s < mid + 0.1)
        self.assertEqual(r["broken_count"], expect)
        self.assertTrue(all(s < mid + 0.1
                            for _, _, s in r["broken_bonds"]))

        obj, world = wall(), World()
        r = constraint_break_force(obj, strengths[-1] + 10, world=world)
        self.assertEqual(r["broken_count"], len(strengths))
        self.assertEqual(r["intact_bonds"], 0)
        self.assertGreater(len(r["detached"]), 0)   # top collapses
        self.assertEqual(len(world.bodies), len(r["detached"]))
        # Localised force only snaps nearby constraints.
        obj = wall()
        r = constraint_break_force(obj, 1e6, point=(-2, 0, 0.2),
                                   radius=0.8, collapse=False)
        self.assertGreater(r["broken_count"], 0)
        self.assertLess(r["broken_count"], len(strengths))

    def test_wave26_cluster_fracture(self):
        obj = Destructible(center=(0, 0, 1), size=(3, 2, 2),
                           health=200).fracture(32, seed=3,
                                                bond_strength=10)
        clusters = cluster_fracture(obj, 4, seed=1)
        self.assertEqual(len(clusters), 4)
        seen = [i for c in clusters for i in c["chunk_indices"]]
        self.assertEqual(sorted(seen), list(range(32)))  # exact partition
        self.assertAlmostEqual(sum(c["mass"] for c in clusters),
                               obj.mass, places=9)
        self.assertAlmostEqual(sum(c["volume"] for c in clusters),
                               12.0, places=9)
        for c in clusters:                    # balanced, real lumps
            self.assertGreaterEqual(len(c["chunk_indices"]), 4)
            lo, hi = c["bounds"]
            self.assertTrue(all(lo[k] <= c["center"][k] <= hi[k]
                                for k in range(3)))
        # Deterministic for a seed; a cluster detaches as one lump
        # sharing a single velocity.
        self.assertEqual([c["chunk_indices"] for c in clusters],
                         [c["chunk_indices"] for c in
                          cluster_fracture(obj, 4, seed=1)])
        world = World()
        detached = detach_cluster(obj, clusters[0], world=world,
                                  impulse=2.0)
        self.assertEqual(detached, clusters[0]["chunk_indices"])
        self.assertEqual(len(world.bodies), len(detached))
        self.assertEqual(len({b.velocity for b in world.bodies}), 1)


class TestSmokeFireFogWave26(unittest.TestCase):
    def test_wave26_emitter_fills_prewarm(self):
        vol = smoke(size=(4, 4, 5), resolution=(14, 14, 18), seed=3)
        self.assertEqual(vol.stats().filled, 0)
        vol.prewarm(1.0)
        stats = vol.stats()
        self.assertGreater(stats.filled, 50)
        self.assertGreater(stats.total_density, 5.0)
        self.assertGreater(stats.centroid[2], 0.4)   # column developed
        self.assertAlmostEqual(vol.time, 1.0, places=6)

    def test_wave26_explosion_hot_cools(self):
        vol = explosion(size=(5, 5, 5), resolution=(16, 16, 16), seed=2)
        temps, totals = [vol.stats().max_temperature], \
            [vol.stats().total_density]
        for _ in range(3):
            vol.prewarm(0.5)
            temps.append(vol.stats().max_temperature)
            totals.append(vol.stats().total_density)
        self.assertGreater(temps[0], 1500)            # starts hot
        self.assertTrue(all(a > b for a, b in zip(temps, temps[1:])))
        self.assertLess(temps[-1], 600)               # cooled to smoke
        self.assertLess(totals[-1], totals[0])        # and fading

    def test_wave26_temperature_field(self):
        vol = fire(size=(3, 3, 4), resolution=(14, 14, 18), seed=1)
        vol.prewarm(0.75)
        self.assertEqual(len(vol.temperature), len(vol.density))
        base = vol.temperature_at((0, 0, 0.4))
        top = vol.temperature_at((0, 0, 3.5))
        self.assertGreater(base, 900)                 # hot at flame base
        self.assertLess(top, base - 400)              # cold above
        self.assertAlmostEqual(vol.temperature_at((99, 0, 0)),
                               vol.ambient)           # outside = ambient
        self.assertGreater(vol.stats().max_temperature, 1000)

    def test_wave26_buoyancy_hot_rises(self):
        def puff_z(temperature, buoyancy):
            vol = Volume(size=(4, 4, 6), resolution=(12, 12, 18),
                         buoyancy=buoyancy, turbulence=0.0,
                         wind=(0, 0, 0), diffusion=0.005,
                         dissipation=0.01, cooling=0.2, seed=1)
            vol.puff((0, 0, 1.0), radius=0.7, density=1.5,
                     temperature=temperature)
            z0 = vol.stats().centroid[2]
            vol.prewarm(1.5)
            return z0, vol.stats().centroid[2]
        z0, hot = puff_z(1200.0, 3.0)
        _, cold = puff_z(293.15, 3.0)
        _, no_buoy = puff_z(1200.0, 0.0)
        self.assertGreater(hot, z0 + 1.0)             # hot gas rises
        self.assertAlmostEqual(cold, z0, delta=0.05)  # cold stays
        self.assertAlmostEqual(no_buoy, z0, delta=0.05)

    def test_wave26_mist_preset(self):
        vol = mist(size=(20, 20, 6), resolution=(16, 16, 10), seed=1)
        stats = vol.stats()
        self.assertGreater(stats.filled, 0)
        self.assertLess(stats.max_density, 0.6)       # thin, not pea-soup
        self.assertAlmostEqual(stats.max_temperature, vol.ambient)
        vol.step(1 / 24)                              # steps cleanly
        self.assertTrue(all(math.isfinite(d) for d in vol.density))

    def test_wave26_fog_density_sample(self):
        vol = mist(size=(20, 20, 6), resolution=(16, 16, 10), seed=1)
        low = vol.density_at((0, 0, 0.5))
        high = vol.density_at((0, 0, 5.0))
        self.assertGreater(low, high)                 # ground-hugging
        self.assertGreater(low, 0.05)
        # Mist is a closed box: outside samples clamp to the edge.
        self.assertGreater(vol.density_at((99, 0, 0.5)), 0.0)
        open_vol = small_smoke()
        self.assertEqual(open_vol.density_at((99, 0, 1)), 0.0)
        self.assertEqual(low, vol.sample((0, 0, 0.5)))


class TestSimCacheWave26(unittest.TestCase):
    def test_wave26_bake_frames_dict(self):
        cache = SimCache(small_smoke())
        frames = cache.bake_frames(0.5, fps=12)
        self.assertIsInstance(frames, dict)
        self.assertEqual(sorted(frames), list(range(7)))
        self.assertEqual(frames[0]["stats"]["filled"], 0)
        self.assertGreater(frames[6]["stats"]["filled"], 0)
        self.assertAlmostEqual(frames[6]["time"], 0.5, places=6)
        vol6 = cache.frame_volume(6)
        self.assertAlmostEqual(vol6.stats().total_density,
                               frames[6]["stats"]["total_density"],
                               delta=0.01)

    def test_wave26_dict_roundtrip_volume(self):
        cache = SimCache(small_smoke())
        cache.bake_frames(0.25, fps=12)
        data = json.loads(json.dumps(cache.to_dict()))  # JSON-safe
        back = SimCache.from_dict(data)
        self.assertEqual(sorted(back.frames), sorted(cache.frames))
        self.assertEqual(back.frames[3]["volume"]["density"],
                         cache.frames[3]["volume"]["density"])
        self.assertEqual(back.volume.resolution,
                         cache.volume.resolution)
        self.assertEqual(len(back.volume.emitters), 1)
        # Volume-level dict roundtrip too.
        vol = Volume.from_dict(json.loads(
            json.dumps(cache.volume.to_dict())))
        self.assertEqual(vol.density, [round(d, 5) for d in
                                       cache.volume.density])

    def test_wave26_clear_reset(self):
        cache = SimCache(small_smoke())
        cache.bake_frames(0.5, fps=12)
        self.assertGreater(cache.volume.stats().filled, 0)
        cache.clear()
        self.assertEqual(cache.frames, {})
        self.assertEqual(cache.volume.time, 0.0)
        self.assertEqual(cache.volume.stats().filled, 0)
        self.assertTrue(all(t == cache.volume.ambient
                            for t in cache.volume.temperature))
        cache.bake_frames(0.25, fps=12)               # reusable after
        self.assertGreater(cache.frames[3]["stats"]["filled"], 0)

    def test_wave26_deterministic_seed(self):
        a = SimCache(small_smoke(seed=5)).bake_frames(0.5, fps=12)
        b = SimCache(small_smoke(seed=5)).bake_frames(0.5, fps=12)
        c = SimCache(small_smoke(seed=6)).bake_frames(0.5, fps=12)
        self.assertEqual(a[6]["volume"]["density"],
                         b[6]["volume"]["density"])
        self.assertEqual(a[6]["volume"]["temperature"],
                         b[6]["volume"]["temperature"])
        self.assertNotEqual(a[6]["volume"]["density"],
                            c[6]["volume"]["density"])

    def test_wave26_large_step_stable_capped(self):
        cache = SimCache(small_smoke())
        cache.bake_frames(0.25, fps=12)
        r = cache.step(30.0)
        self.assertTrue(r["capped"])
        self.assertEqual(r["simulated_dt"], cache.max_step)
        self.assertGreaterEqual(r["substeps"], 20)    # h <= 1/20 s
        self.assertTrue(r["finite"])
        self.assertLessEqual(r["max_density"],
                             cache.volume.max_density)
        r2 = cache.step(0.1)
        self.assertFalse(r2["capped"])
        self.assertAlmostEqual(r2["simulated_dt"], 0.1)

    def test_wave26_cache_compression(self):
        cache = SimCache(small_smoke())
        cache.bake_frames(0.5, fps=12)
        stats = cache.compression_stats()
        self.assertLess(stats["compressed_bytes"], stats["raw_bytes"])
        self.assertLess(stats["ratio"], 0.25)
        back = SimCache.decompress(cache.compress())
        self.assertEqual(sorted(back.frames), list(range(7)))
        self.assertEqual(back.frames[6]["volume"]["density"],
                         cache.frames[6]["volume"]["density"])
        self.assertAlmostEqual(back.frame_volume(6).stats().total_density,
                               cache.frames[6]["stats"]["total_density"],
                               delta=0.01)


if __name__ == "__main__":
    unittest.main()
