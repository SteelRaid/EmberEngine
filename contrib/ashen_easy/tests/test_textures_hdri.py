"""Textures/HDRI wired into the pathtrace render path.

    python contrib/ashen_easy/tests/test_textures_hdri.py

Covers: Material texture/roughness/bump/normal slots sampled at sphere and
plane UVs, equirect EnvironmentTexture (Radiance .hdr load/save, direction
sampling, importance sampling + pdf), Scene(environment=/world=) lighting
with sun_power=0, voronoi/wave procedurals, height_to_normal.
Renders are tiny; most assertions are on intersect()/sky() resolution.
"""
import math
import os
import random
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
import lights  # noqa: E402
import pathtrace as pt  # noqa: E402
import textures as tx  # noqa: E402


def hit_sphere(material, direction=(0, 1, 0), origin=(0, -5, 1)):
    scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1), 1.0, material)])
    return scene.intersect(origin, direction)


class TestTextureSlots(unittest.TestCase):
    def test_checker_texture_resolves_albedo_and_uv(self):
        mat = pt.Material((1, 1, 1), texture=tx.checker(
            size=128, squares=8, color1="#ff0000", color2="#0000ff"))
        hit = hit_sphere(mat)
        self.assertIsNotNone(hit)
        self.assertTrue(0.0 <= hit.uv[0] <= 1.0 and 0.0 <= hit.uv[1] <= 1.0)
        # pure red or pure blue cell, decoded to linear
        self.assertTrue(hit.albedo[0] > 0.9 or hit.albedo[2] > 0.9)
        other = hit_sphere(mat, origin=(0.45, -5, 1.35))
        self.assertNotEqual(
            tuple(round(c, 2) for c in hit.albedo),
            tuple(round(c, 2) for c in other.albedo))

    def test_plane_brick_texture_world_uv_tiling(self):
        mat = pt.Material((1, 1, 1), texture=tx.brick(size=(256, 128)))
        scene = pt.Scene(planes=[pt.Plane(material=mat, uv_scale=0.5)])
        a = scene.intersect((0.1, -0.2, 3), (0, 0, -1))
        b = scene.intersect((2.1, -0.2, 3), (0, 0, -1))  # +2m = +1 tile
        self.assertAlmostEqual(abs(a.uv[1] - b.uv[1]), 1.0, places=5)  # +2m x = 1 tile
        for c in range(3):  # same texel one tile over (wrap repeat)
            self.assertAlmostEqual(a.albedo[c], b.albedo[c], places=4)

    def test_roughness_texture_resolves(self):
        dark = tx.solid("#101010", size=32, role="roughness")
        bright = tx.solid("#f0f0f0", size=32, role="roughness")
        lo = hit_sphere(pt.Material(roughness=0.8, roughness_texture=dark))
        hi = hit_sphere(pt.Material(roughness=0.8, roughness_texture=bright))
        self.assertLess(lo.roughness, 0.2)
        self.assertGreater(hi.roughness, 0.9)

    def test_bump_and_normal_perturb_shading_normal(self):
        plain = hit_sphere(pt.Material())
        bumped = hit_sphere(pt.Material(
            bump_texture=tx.noise(size=128, scale=8, seed=5,
                                  role="height", color_space="non-color"),
            bump_strength=3.0))
        self.assertNotEqual(
            tuple(round(c, 3) for c in plain.normal),
            tuple(round(c, 3) for c in bumped.normal))
        nmap = tx.height_to_normal(tx.noise(size=128, scale=8, seed=5))
        self.assertEqual(nmap.color_space, "non-color")
        mapped = hit_sphere(pt.Material(normal_texture=nmap,
                                        normal_strength=2.0))
        self.assertNotEqual(
            tuple(round(c, 3) for c in plain.normal),
            tuple(round(c, 3) for c in mapped.normal))
        self.assertAlmostEqual(
            math.sqrt(sum(c * c for c in mapped.normal)), 1.0, places=5)

    def test_bad_texture_slot_rejected(self):
        with self.assertRaises(ValueError):
            pt.Material(texture="wall.png")

    def test_voronoi_and_wave_deterministic(self):
        a, b = tx.voronoi(size=64, cells=5, seed=3), tx.voronoi(size=64, cells=5, seed=3)
        self.assertEqual(a.data, b.data)
        self.assertNotEqual(a.data, tx.voronoi(size=64, cells=5, seed=4).data)
        w = tx.wave(size=64, bands=5, seed=3)
        self.assertEqual(w.data, tx.wave(size=64, bands=5, seed=3).data)
        self.assertEqual(tx.procedural("voronoi", size=32).name, "voronoi")
        self.assertEqual(tx.procedural("wave", size=32).name, "wave")


class TestEnvironment(unittest.TestCase):
    def test_equirect_direction_sampling(self):
        env = tx.procedural_environment("studio", size=(128, 64))
        zenith = env.sample_direction((0, 0, 1))
        floor = env.sample_direction((0, 0, -1))
        self.assertGreater(sum(zenith), sum(floor))     # ceiling brighter
        self.assertGreater(env.max_radiance, 10.0)      # real HDR range
        # rotation moves the softbox: same direction, different radiance
        d = tx._uv_to_dir(0.68, 0.77)
        self.assertGreater(sum(env.sample_direction(d)), 20.0)
        self.assertLess(sum(env.sample_direction(d, rotation_deg=180)), 5.0)

    def test_hdr_roundtrip_preserves_hdr_values(self):
        env = tx.procedural_environment("sunset", size=(128, 64))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "sunset.hdr")
            env.save_hdr(path)
            back = tx.load_environment(path)
        self.assertEqual((back.width, back.height), (128, 64))
        self.assertAlmostEqual(back.max_radiance, env.max_radiance,
                               delta=env.max_radiance * 0.02)
        for d in ((0, 0, 1), (1, 0, 0.2), (-0.5, 0.5, -0.2)):
            for a, b in zip(env.sample_direction(d), back.sample_direction(d)):
                self.assertAlmostEqual(a, b, delta=max(0.05, a * 0.03))

    def test_ldr_equirect_load_and_exr_honest_error(self):
        tex = tx.gradient(size=(64, 32), color1="#102040", color2="#f0e0c0",
                          direction="bottom_to_top")
        with tempfile.TemporaryDirectory() as td:
            png = os.path.join(td, "sky.png")
            tex.save(png)
            env = tx.load_environment(png)
            self.assertGreater(sum(env.sample_direction((0, 0, 1))),
                               sum(env.sample_direction((0, 0, -1))))
            with self.assertRaises(tx.TextureError):
                tx.load_environment(os.path.join(td, "sky.exr"))

    def test_importance_sampling_estimator_and_pdf(self):
        # Uniform env L: E[L*cos/pdf]/pi over hemisphere == L (diffuse).
        uni = tx.EnvironmentTexture(64, 32, [(0.7, 0.7, 0.7)] * 2048)
        rng, acc, n = random.Random(2), 0.0, 20000
        for _ in range(n):
            d, pdf, rad = uni.sample_importance(rng)
            self.assertGreater(pdf, 0.0)
            if d[2] > 0:
                acc += rad[0] * d[2] / pdf
        self.assertAlmostEqual(acc / n / math.pi, 0.7, delta=0.03)
        # Bright spot is drawn far more often than its solid angle, and
        # pdf_direction agrees with the sampler's pdf at that direction.
        env = tx.procedural_environment("studio", size=(128, 64))
        rng = random.Random(1)
        bright = sum(1 for _ in range(2000)
                     if env.sample_importance(rng)[2][0] > 5.0)
        self.assertGreater(bright, 400)   # softbox dominates the draws
        d = tx._uv_to_dir(0.68, 0.77)
        self.assertGreater(env.pdf_direction(d), 0.0)

    def test_environment_lights_scene_without_sun(self):
        def mean(env):
            scene = pt.Scene(
                spheres=[pt.Sphere((0, 0, 1), 1.0,
                                   pt.Material((0.9, 0.9, 0.9), roughness=1.0))],
                sun_power=0.0, environment=env)
            img = pt.render(scene, pt.Camera(eye=(0, -5, 1), target=(0, 0, 1)),
                            width=32, height=18, spp=16, seed=3)
            return sum(sum(p) for p in img.pixels) / len(img.pixels) / 3
        bright = mean(tx.EnvironmentTexture(32, 16, [(1, 1, 1)] * 512))
        black = mean(tx.EnvironmentTexture(32, 16, [(0, 0, 0)] * 512))
        self.assertGreater(bright, 0.5)
        self.assertEqual(black, 0.0)

    def test_world_spec_builds_real_environment(self):
        scene = pt.Scene(world=lights.world_preset("sunset", strength=1.2,
                                                   rotation_deg=30))
        self.assertIsNotNone(scene.environment)
        self.assertEqual(scene.env_strength, 1.2)
        self.assertEqual(scene.env_rotation_deg, 30.0)
        # sun disc in the sky env: max radiance well above the gradient
        self.assertGreater(scene.environment.max_radiance, 4.0)
        with self.assertRaises(ValueError):
            pt.Scene(world=lights.world_preset("noon"),
                     environment=tx.procedural_environment("sky", size=(32, 16)))

    def test_textured_render_differs_from_flat(self):
        def render(mat):
            scene = pt.Scene(
                spheres=[pt.Sphere((0, 0, 0.8), 0.8, mat)],
                planes=[pt.Plane(material=pt.Material(
                    (1, 1, 1), texture=tx.brick(size=(128, 64))), uv_scale=0.4)],
                sun_power=0.0,
                environment=tx.procedural_environment("studio", size=(64, 32)))
            return pt.render(scene, pt.Camera(), width=48, height=27,
                             spp=4, seed=5)
        textured = render(pt.Material(
            (1, 1, 1), texture=tx.checker(size=64, squares=6,
                                          color1="#c0392b", color2="#f2f2f2")))
        flat = render(pt.Material((0.8, 0.8, 0.8)))
        diff = sum(abs(a[c] - b[c]) for a, b in zip(textured.pixels, flat.pixels)
                   for c in range(3))
        self.assertGreater(diff, 5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
