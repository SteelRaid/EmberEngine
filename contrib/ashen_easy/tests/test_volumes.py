"""Tests for contrib/ashen_easy/volumes.py. Run: python -m pytest this file,
or plain: python this file (unittest)."""
import math
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import volumes
from volumes import (PRESETS, Volume, campfire, chimney_smoke, explosion,
                     fire, fog, ground_fog, make_volume, mist, shade, smoke)


def small(**kw):
    kw.setdefault("size", (4.0, 4.0, 4.0))
    kw.setdefault("resolution", (12, 12, 12))
    return Volume(**kw)


class TestValidation(unittest.TestCase):
    def test_bad_size_resolution_boundary(self):
        with self.assertRaises(ValueError):
            Volume(size=(0, 1, 1))
        with self.assertRaises(ValueError):
            Volume(resolution=(1, 8, 8))
        with self.assertRaises(ValueError):
            Volume(resolution=(64, 64, 64))  # over the small-grid cap
        with self.assertRaises(ValueError):
            Volume(boundary="sealed-ish")
        with self.assertRaises(ValueError):
            Volume(wind=(1, 2))
        with self.assertRaises(ValueError):
            Volume(diffusion=-1)

    def test_bad_calls(self):
        v = small()
        with self.assertRaises(ValueError):
            v.step(-1)
        with self.assertRaises(ValueError):
            v.puff((0, 0, 1), radius=0)
        with self.assertRaises(ValueError):
            v.march((0, 0, 1), (0, 0, 0))
        with self.assertRaises(ValueError):
            make_volume("lava")
        with self.assertRaises(IndexError):
            v.index(99, 0, 0)

    def test_default_origin_sits_on_ground_centred(self):
        v = Volume(size=(6, 4, 3), resolution=(6, 4, 3))
        self.assertEqual(v.origin, (-3.0, -2.0, 0.0))
        self.assertEqual(v.cell, (1.0, 1.0, 1.0))


class TestField(unittest.TestCase):
    def test_puff_centre_denser_than_edge_and_outside_empty(self):
        v = small()
        v.puff((0, 0, 2), radius=1.0, density=1.5)
        self.assertGreater(v.sample((0, 0, 2)), v.sample((0.8, 0, 2)))
        self.assertGreater(v.sample((0.8, 0, 2)), 0.0)
        self.assertEqual(v.sample((50, 0, 2)), 0.0)  # open boundary
        self.assertAlmostEqual(v.sample_temperature((50, 0, 2)), v.ambient)

    def test_closed_boundary_samples_clamp(self):
        v = small(boundary="closed")
        v.fill(0.7)
        self.assertAlmostEqual(v.sample((50, 0, 2)), 0.7, places=6)

    def test_diffusion_spreads_and_conserves_in_closed_box(self):
        v = small(boundary="closed", diffusion=0.05, dissipation=0.0,
                  buoyancy=0.0, turbulence=0.0)
        v.puff((0, 0, 2), radius=0.5, density=2.0)
        before_total, before_max = v.stats().total_density, v.stats().max_density
        for _ in range(24):
            v.step(1 / 24)
        after = v.stats()
        self.assertLess(after.max_density, before_max)
        self.assertAlmostEqual(after.total_density, before_total, delta=0.02)
        self.assertGreater(v.sample((1.0, 0, 2)), 0.0)  # spread outward

    def test_dissipation_and_cooling_decay(self):
        v = small(diffusion=0.0, dissipation=0.8, cooling=1.5,
                  buoyancy=0.0, turbulence=0.0)
        v.puff((0, 0, 2), radius=1.0, density=1.0, temperature=1200.0)
        peak_d, peak_t = v.stats().max_density, v.stats().max_temperature
        v.step(1.0)
        self.assertLess(v.stats().max_density, peak_d * 0.6)
        self.assertLess(v.stats().max_temperature, peak_t)
        self.assertGreater(v.stats().max_temperature, v.ambient)

    def test_wind_moves_centroid_downwind(self):
        v = small(wind=(1.5, 0, 0), diffusion=0.0, dissipation=0.0,
                  buoyancy=0.0, turbulence=0.0)
        v.puff((-1, 0, 2), radius=0.6, density=1.0)
        x0 = v.stats().centroid[0]
        for _ in range(24):
            v.step(1 / 24)
        self.assertGreater(v.stats().centroid[0], x0 + 0.5)

    def test_hot_puff_rises_cold_puff_does_not(self):
        def centroid_z(temperature):
            v = small(diffusion=0.002, dissipation=0.0, turbulence=0.0)
            v.puff((0, 0, 1), radius=0.6, density=1.0, temperature=temperature)
            for _ in range(24):
                v.step(1 / 24)
            return v.stats().centroid[2]
        self.assertGreater(centroid_z(1100.0), centroid_z(293.15) + 0.3)

    def test_emitter_fills_over_time_and_prewarm(self):
        v = small()
        v.add_emitter((0, 0, 0.4), radius=0.5, rate=2.0, temperature=600.0)
        self.assertEqual(v.stats().filled, 0)
        v.prewarm(1.0)
        self.assertGreater(v.stats().filled, 10)
        self.assertGreater(v.stats().max_temperature, 400.0)
        self.assertAlmostEqual(v.time, 1.0, places=6)

    def test_large_step_is_stable_and_capped(self):
        v = fire(seed=2)
        v.step(2.0)  # auto-substepped, must not explode or go negative
        self.assertTrue(all(math.isfinite(d) and 0.0 <= d <= v.max_density
                            for d in v.density))
        self.assertTrue(all(math.isfinite(t) for t in v.temperature))

    def test_deterministic_per_seed(self):
        a, b, c = smoke(seed=7), smoke(seed=7), smoke(seed=8)
        for v in (a, b, c):
            v.prewarm(0.5)
        self.assertEqual(a.density, b.density)
        self.assertNotEqual(a.density, c.density)  # turbulence differs

    def test_numpy_and_pure_paths_agree(self):
        if not volumes.HAS_NUMPY:
            self.skipTest("numpy not installed; pure path is the only path")
        fast = smoke(resolution=(10, 10, 12), seed=3)
        fast.prewarm(0.5)
        saved = volumes._np
        try:
            volumes._np = None
            slow = smoke(resolution=(10, 10, 12), seed=3)
            slow.prewarm(0.5)
        finally:
            volumes._np = saved
        self.assertAlmostEqual(fast.stats().total_density,
                               slow.stats().total_density, delta=0.5)
        self.assertAlmostEqual(fast.stats().centroid[2],
                               slow.stats().centroid[2], delta=0.25)


class TestPresets(unittest.TestCase):
    def test_all_presets_build_and_step(self):
        self.assertEqual(set(PRESETS), {"fog", "mist", "ground_fog", "smoke",
                                        "chimney_smoke", "fire", "campfire",
                                        "explosion"})
        for name in PRESETS:
            v = make_volume(name, seed=1)
            v.step(1 / 24)
            self.assertTrue(all(d >= 0.0 for d in v.density), name)

    def test_fog_is_ground_hugging_and_pale(self):
        v = fog(seed=1)
        self.assertGreater(v.sample((0, 0, 0.5)), v.sample((0, 0, 6.0)) * 3)
        r, g, b = v.color_at((0, 0, 0.5))
        self.assertGreater(min(r, g, b), 0.5)  # pale, not smoke-dark
        self.assertLess(ground_fog(seed=1).stats().centroid[2],
                        mist(seed=1).stats().centroid[2])

    def test_smoke_rises_and_stays_grey(self):
        v = smoke(seed=1)
        v.prewarm(2.0)
        s = v.stats()
        self.assertGreater(s.centroid[2], 0.6)  # above the emitter
        self.assertGreater(s.filled, 100)
        sprite = max(v.sprites(), key=lambda sp: sp["density"])
        r, g, b = sprite["color"]
        self.assertLess(max(r, g, b) - min(r, g, b), 0.08)  # grey

    def test_fire_is_hot_and_orange_at_base(self):
        v = fire(seed=1)
        v.prewarm(1.5)
        self.assertGreater(v.stats().max_temperature, 900.0)
        r, g, b = v.color_at((0, 0, 0.4))
        self.assertGreater(r, g)
        self.assertGreater(g, b)
        self.assertGreater(v.march((-5, 0, 0.6), (1, 0, 0)).opacity, 0.3)

    def test_campfire_and_chimney_have_emitters(self):
        self.assertEqual(len(campfire().emitters), 2)
        v = chimney_smoke(seed=1)
        v.prewarm(2.0)
        self.assertGreater(v.stats().centroid[0], 0.3)  # bent by wind

    def test_explosion_starts_hot_then_cools_and_fades(self):
        v = explosion(seed=1)
        hot_max, hot_temp = v.stats().max_density, v.stats().max_temperature
        self.assertGreater(hot_temp, 1200.0)
        v.prewarm(1.5)
        self.assertLess(v.stats().max_density, hot_max)
        self.assertLess(v.stats().max_temperature, hot_temp)


class TestOutput(unittest.TestCase):
    def test_march_empty_vs_filled_and_miss(self):
        v = small()
        self.assertEqual(v.march((-5, 0, 2), (1, 0, 0)).opacity, 0.0)
        self.assertEqual(v.march((-5, 50, 2), (1, 0, 0)).distance, 0.0)
        v.fill(0.8)
        hit = v.march((-5, 0, 2), (1, 0, 0))
        self.assertGreater(hit.opacity, 0.5)
        self.assertAlmostEqual(hit.opacity + hit.transmittance, 1.0)
        self.assertAlmostEqual(hit.distance, 4.0, places=6)

    def test_points_and_sprites_capped(self):
        v = fog(seed=0)
        pts = v.points(threshold=0.05, max_points=100)
        self.assertEqual(len(pts), 100)
        self.assertTrue(all(len(p) == 5 and p[3] > 0.05 for p in pts))
        sprites = v.sprites(max_points=50)
        self.assertEqual(len(sprites), 50)
        for sp in sprites:
            self.assertTrue(0.0 <= sp["alpha"] <= 1.0)
            self.assertGreater(sp["scale"], 0.0)
            self.assertEqual(len(sp["color"]), 3)

    def test_slice_ascii_gradient_stats(self):
        v = small()
        v.puff((0, 0, 2), radius=0.8, density=1.0)
        rows = v.slice_z(2.0)
        self.assertEqual((len(rows), len(rows[0])), (12, 12))
        art = v.ascii_slice(2.0)
        self.assertEqual(len(art.splitlines()), 12)
        self.assertIn("@", art)
        gx, gy, gz = v.gradient((0.7, 0, 2))  # density falls off +x
        self.assertLess(gx, 0.0)
        s = v.stats()
        self.assertEqual(s.cells, 12 ** 3)
        self.assertGreater(s.filled, 0)
        self.assertAlmostEqual(s.centroid[0], 0.0, delta=0.2)

    def test_shade_cold_tint_and_hot_ramp(self):
        cold = shade(0.5, 293.15, tint=(0.8, 0.85, 0.9))
        self.assertGreater(cold[2], cold[0])  # tint preserved
        hot = shade(1.0, 1400.0, tint=(0.2, 0.2, 0.2))
        self.assertGreater(hot[0], hot[1])
        self.assertGreater(hot[1], hot[2])

    def test_dict_roundtrip(self):
        v = campfire(seed=5)
        v.prewarm(0.25)
        clone = Volume.from_dict(v.to_dict())
        self.assertEqual(clone.resolution, v.resolution)
        self.assertEqual(len(clone.emitters), len(v.emitters))
        self.assertAlmostEqual(clone.stats().total_density,
                               v.stats().total_density, delta=0.01)
        self.assertAlmostEqual(clone.time, v.time, places=6)

    def test_bake_frames(self):
        v = smoke(resolution=(10, 10, 12), seed=1)
        frames = v.bake(0.5, fps=12)
        self.assertEqual(len(frames), 7)  # t=0 plus 6 steps
        self.assertLess(frames[0]["time"], frames[-1]["time"])
        self.assertGreater(len(frames[-1]["sprites"]), 0)

    def test_clear_and_reset(self):
        v = fire(seed=1)
        v.prewarm(0.5)
        v.clear()
        self.assertEqual(v.stats().filled, 0)
        self.assertGreater(v.time, 0.0)
        v.reset()
        self.assertEqual(v.time, 0.0)


class TestPerformance(unittest.TestCase):
    def test_step_is_fast_enough_for_shot_dressing(self):
        # Loose bound (not a benchmark): a preset step must stay well
        # under a frame budget at 24 fps on modest hardware.
        v = fire(seed=1)
        v.step(1 / 24)  # warm caches
        start = time.perf_counter()
        for _ in range(24):
            v.step(1 / 24)
        per_step_ms = (time.perf_counter() - start) / 24 * 1000
        self.assertLess(per_step_ms, 40.0,
                        f"fire step took {per_step_ms:.1f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
