"""Tests for contrib/ashen_easy/benchmark.py packing + timing helpers.

Numpy-only: duck-typed fake scene objects, no moderngl / GPU needed.
Run from repo root:
    python -m unittest discover -s contrib/ashen_easy/tests -p test_benchmark.py
"""
import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark as bench  # noqa: E402


class FakeMaterial:
    def __init__(self, rgb=(0.5, 0.25, 0.125), roughness=0.7, metallic=0.1,
                 grain=0.2, reflection=0.3):
        self._rgb = np.array(rgb)
        self.roughness, self.metallic = roughness, metallic
        self.grain, self.reflection = grain, reflection

    def linear_rgb(self):
        return self._rgb.copy()

    def __hash__(self):
        return hash((tuple(self._rgb), self.roughness, self.metallic,
                     self.grain, self.reflection))

    def __eq__(self, other):
        return isinstance(other, FakeMaterial) and hash(self) == hash(other)


def rotation(rx, ry, rz):
    ax, ay, az = (math.radians(a) for a in (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)],
                   [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0],
                   [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0],
                   [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def make_item(rng, nverts=36, casts=True, material=None):
    positions = rng.normal(size=(nverts, 3)).astype("f4")
    normals = rng.normal(size=(nverts, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    transform = rotation(*rng.uniform(-80, 80, 3)) @ np.diag(
        rng.uniform(0.3, 3.0, 3))  # non-uniform scale: normal matrix matters
    return SimpleNamespace(
        mesh=SimpleNamespace(positions=positions,
                             normals=normals.astype("f4")),
        material=material or FakeMaterial(),
        position=rng.normal(size=3),
        transform=transform,
        casts_shadow=casts)


def make_scene(rng, count=25):
    objects = [make_item(rng, nverts=3 * int(rng.integers(1, 40)),
                         casts=bool(i % 3)) for i in range(count)]
    return SimpleNamespace(objects=objects)


class PackingEquivalenceTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261227)

    def test_fast_matches_naive(self):
        scene = make_scene(self.rng)
        ref_v, ref_c = bench.naive_geometry(scene)
        fast_v, fast_c = bench.fast_geometry(scene)
        self.assertEqual(ref_v.shape, fast_v.shape)
        self.assertEqual(ref_v.dtype, fast_v.dtype)
        self.assertEqual(ref_c.shape, fast_c.shape)
        # float32 matmul vs upstream float64-then-cast: tiny diffs only.
        np.testing.assert_allclose(fast_v, ref_v, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(fast_c, ref_c, rtol=1e-5, atol=1e-5)

    def test_normals_unit_length_under_nonuniform_scale(self):
        scene = make_scene(self.rng)
        vertices, _ = bench.fast_geometry(scene)
        lengths = np.linalg.norm(vertices[:, 3:6], axis=1)
        np.testing.assert_allclose(lengths, 1.0, atol=1e-6)

    def test_empty_scene(self):
        scene = SimpleNamespace(objects=[])
        self.assertEqual(bench.fast_geometry(scene), (None, None))
        self.assertEqual(bench.naive_geometry(scene), (None, None))

    def test_no_casters(self):
        scene = SimpleNamespace(objects=[make_item(self.rng, casts=False)])
        vertices, casters = bench.fast_geometry(scene)
        self.assertIsNotNone(vertices)
        self.assertIsNone(casters)

    def test_casters_are_position_subset(self):
        scene = make_scene(self.rng)
        vertices, casters = bench.fast_geometry(scene)
        expected = sum(len(o.mesh.positions) for o in scene.objects
                       if o.casts_shadow)
        self.assertEqual(len(casters), expected)
        # First object does not cast (i=0); caster block starts at object 1.
        n0 = len(scene.objects[0].mesh.positions)
        n1 = len(scene.objects[1].mesh.positions)
        np.testing.assert_array_equal(casters[:n1],
                                      vertices[n0:n0 + n1, :3])

    def test_material_attrs_written(self):
        mat = FakeMaterial(rgb=(0.1, 0.2, 0.3), roughness=0.4,
                           metallic=0.5, grain=0.6, reflection=0.7)
        scene = SimpleNamespace(objects=[make_item(self.rng, material=mat)])
        vertices, _ = bench.fast_geometry(scene)
        np.testing.assert_allclose(
            vertices[0, 6:], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], atol=1e-7)

    def test_shared_mesh_group_matches_naive_exactly(self):
        # Many instances of one mesh take the batched grouped path,
        # which packs in float64 like upstream: bit-identical output.
        base = make_item(self.rng, nverts=36)
        objects = []
        for i in range(50):
            item = make_item(self.rng, nverts=36, casts=bool(i % 2))
            item.mesh = base.mesh
            objects.append(item)
        scene = SimpleNamespace(objects=objects)
        ref_v, ref_c = bench.naive_geometry(scene)
        fast_v, fast_c = bench.fast_geometry(scene)
        np.testing.assert_array_equal(fast_v, ref_v)
        np.testing.assert_array_equal(fast_c, ref_c)

    def test_singular_transform_raises(self):
        item = make_item(self.rng)
        item.transform = np.zeros((3, 3))
        with self.assertRaises(ValueError):
            bench.fast_geometry(SimpleNamespace(objects=[item]))


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.scene = make_scene(self.rng, count=10)
        self.cache = bench.GeometryCache()

    def test_whole_scene_hit_returns_same_arrays(self):
        first = bench.fast_geometry(self.scene, self.cache)
        second = bench.fast_geometry(self.scene, self.cache)
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])
        self.assertEqual(self.cache.hits, 1)
        self.assertEqual(self.cache.misses, 1)

    def test_moved_object_misses_and_repacks_correctly(self):
        bench.fast_geometry(self.scene, self.cache)
        self.scene.objects[3].position = np.array([10.0, 0.0, 0.0])
        vertices, _ = bench.fast_geometry(self.scene, self.cache)
        ref_v, _ = bench.naive_geometry(self.scene)
        np.testing.assert_allclose(vertices, ref_v, rtol=1e-5, atol=1e-5)
        self.assertEqual(self.cache.hits, 0)
        # The nine unmoved objects were reused as chunks.
        self.assertEqual(self.cache.chunk_hits, 9)

    def test_material_change_misses(self):
        bench.fast_geometry(self.scene, self.cache)
        self.scene.objects[0].material = FakeMaterial(rgb=(1.0, 0.0, 0.0))
        vertices, _ = bench.fast_geometry(self.scene, self.cache)
        self.assertEqual(self.cache.hits, 0)
        np.testing.assert_allclose(vertices[0, 6:9], [1.0, 0.0, 0.0],
                                   atol=1e-7)

    def test_shadow_flag_change_misses(self):
        bench.fast_geometry(self.scene, self.cache)
        self.scene.objects[1].casts_shadow = False
        _, casters = bench.fast_geometry(self.scene, self.cache)
        self.assertEqual(self.cache.hits, 0)
        expected = sum(len(o.mesh.positions) for o in self.scene.objects
                       if o.casts_shadow)
        self.assertEqual(len(casters), expected)

    def test_clear(self):
        bench.fast_geometry(self.scene, self.cache)
        self.cache.clear()
        bench.fast_geometry(self.scene, self.cache)
        self.assertEqual(self.cache.hits, 0)
        self.assertEqual(self.cache.misses, 1)


class TimingHelperTest(unittest.TestCase):
    def test_time_call_stats(self):
        calls = []
        stats = bench.time_call(lambda: calls.append(1), repeats=5, warmup=2)
        self.assertEqual(len(calls), 7)
        self.assertEqual(len(stats["samples_ms"]), 5)
        self.assertLessEqual(stats["min_ms"], stats["median_ms"])
        self.assertGreaterEqual(stats["mean_ms"], 0)

    def test_scene_stats(self):
        rng = np.random.default_rng(1)
        scene = make_scene(rng, count=4)
        stats = bench.scene_stats(scene)
        self.assertEqual(stats["objects"], 4)
        self.assertEqual(stats["triangles"] * 3, stats["vertices"])
        self.assertEqual(stats["vertex_bytes"],
                         stats["vertices"] * bench.VERTEX_FLOATS * 4)

    def test_benchmark_packing_shape(self):
        rng = np.random.default_rng(2)
        result = bench.benchmark_packing(make_scene(rng, count=30),
                                         repeats=5)
        for mode in ("naive", "fast_nocache", "fast_cached"):
            self.assertGreater(result[mode]["median_ms"], 0)
        self.assertLess(result["max_abs_diff_vs_naive"]["vertices"], 1e-4)


if __name__ == "__main__":
    unittest.main()
