"""Wave21 breadth7 tests: geometry/scatter/GN/instancing, 12 frozen rows.

Baseline breadth 481 (CHECKLIST-FINAL 457 + wave20 +24). Parents at
5/6 first: Mesh data core, Instance on points, Forest preset close to
6/6; Instancing performance + Raster instancing/culling (4/6) close;
Grid/ring/line distributions (2/6) closes; Rocks preset advances.
New API this wave: Model.set_attribute/attribute (custom attributes),
instancing.occlusion_mask, instancing.lod_level/lod_levels,
rocks(colors=...) per-rock colour variation.
Run: python3 -m unittest tests.test_wave21_breadth7  (from ashen_easy/)
"""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import benchmark as bench          # noqa: E402
from ashen_easy import instancing as inst          # noqa: E402
from ashen_easy import scatter as sc               # noqa: E402
from ashen_easy.formats import Model               # noqa: E402
from ashen_easy.scene_easy import EasyScene        # noqa: E402


class FakeMaterial:
    def __init__(self, rgb=(0.5, 0.25, 0.125)):
        self._rgb = np.array(rgb)
        self.roughness, self.metallic = 0.7, 0.1
        self.grain, self.reflection = 0.2, 0.3

    def linear_rgb(self):
        return self._rgb.copy()

    def __hash__(self):
        return hash(tuple(self._rgb))

    def __eq__(self, other):
        return isinstance(other, FakeMaterial) and hash(self) == hash(other)


def fake_scene(count=10, seed=7):
    rng = np.random.default_rng(seed)
    objects = []
    for i in range(count):
        n = 36
        pos = rng.normal(size=(n, 3)).astype("f4")
        nor = rng.normal(size=(n, 3))
        nor /= np.linalg.norm(nor, axis=1, keepdims=True)
        objects.append(SimpleNamespace(
            mesh=SimpleNamespace(positions=pos, normals=nor.astype("f4")),
            material=FakeMaterial(), position=rng.normal(size=3),
            transform=np.eye(3), casts_shadow=bool(i % 3)))
    return SimpleNamespace(objects=objects)


class TestWave21Breadth7(unittest.TestCase):
    def test_wave21_custom_attributes(self):
        # Mesh data core: custom attributes (GAP -> new Model API)
        m = Model(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                  faces=[(0, 1, 2), (0, 1, 3)])
        out = m.set_attribute("heat", [0.0, 0.5, 1.0, 0.25])
        self.assertIs(out, m)                       # chainable
        m.set_attribute("zone", ["a", "b"], domain="face")
        m.set_attribute("tag", 7)                   # scalar broadcast
        self.assertEqual(m.attribute("heat"), [0.0, 0.5, 1.0, 0.25])
        self.assertEqual(m.attribute("zone"), ["a", "b"])
        self.assertEqual(m.attribute("tag"), [7, 7, 7, 7])
        self.assertEqual(m.attribute_names(), ["heat", "tag", "zone"])
        self.assertEqual(m.attribute_names("face"), ["zone"])
        self.assertIsNone(m.attribute("missing"))
        with self.assertRaises(ValueError) as cm:
            m.set_attribute("bad", [1, 2, 3])
        self.assertIn("needs 4 values", str(cm.exception))
        with self.assertRaises(ValueError):
            m.set_attribute("bad", [1, 2], domain="corner")
        m.drop_attribute("tag")
        self.assertEqual(m.attribute_names(), ["heat", "zone"])

    def test_wave21_color_per_instance(self):
        # Instance on points: color per instance
        cloud = sc.grid_points(rows=4, cols=5, spacing=2.0)
        cloud = cloud.with_attribute("t", lambda p, i: (p[0] + 4) / 8)
        cloud = sc.color_ramp_attribute(
            cloud, "t", stops=[(0, "#ff0000"), (1, "#00c8ff")])
        insts = sc.instance_on_points(
            cloud, variants={"cone": {"shape": "cone", "radius": 0.5,
                                      "height": 1.5, "color": "grey"}},
            seed=3, scale=1.0, rotation_z=0)
        items = insts.to_items()
        self.assertEqual(len(items), 20)
        colors = [it["color"] for it in items]
        self.assertEqual(len(set(colors)), 5)       # one per column
        self.assertIn("#ff0000", colors)            # ramp endpoints exact
        self.assertIn("#00c8ff", colors)
        self.assertNotIn("grey", colors)            # attribute wins
        for it, one in zip(items, insts):
            self.assertEqual(it["color"], one.attributes["color"])

    def test_wave21_add_forest_one_call(self):
        # Forest preset: add_forest one call
        easy = EasyScene()
        trees = sc.add_forest(easy, count=20, seed=2)
        self.assertEqual(len(trees), 20)
        self.assertEqual(sum(trees.variant_counts().values()), 20)
        self.assertTrue(all(math.hypot(x, y) >= 4 - 1e-9
                            for x, y, _ in trees.positions))  # clearing
        scene, camera = easy.build()
        self.assertGreater(len(scene.objects), 20)  # composites expanded
        self.assertIsNotNone(camera.eye)

    def test_wave21_moved_object_repack(self):
        # Instancing performance: moved object repack
        scene, cache = fake_scene(), bench.GeometryCache()
        bench.fast_geometry(scene, cache)
        scene.objects[3].position = np.array([10.0, 0.0, 0.0])
        vertices, _ = bench.fast_geometry(scene, cache)
        ref_v, _ = bench.naive_geometry(scene)
        np.testing.assert_allclose(vertices, ref_v, rtol=1e-5, atol=1e-5)
        self.assertEqual(cache.hits, 0)             # whole-scene miss
        self.assertEqual(cache.chunk_hits, 9)       # 9 unmoved reused

    def test_wave21_material_change_miss(self):
        # Instancing performance: material change miss
        scene, cache = fake_scene(), bench.GeometryCache()
        before, _ = bench.fast_geometry(scene, cache)
        scene.objects[0].material = FakeMaterial(rgb=(1.0, 0.0, 0.0))
        after, _ = bench.fast_geometry(scene, cache)
        self.assertEqual(cache.hits, 0)
        np.testing.assert_allclose(after[0, 6:9], [1.0, 0.0, 0.0], atol=1e-7)
        self.assertFalse(np.allclose(before[0, 6:9], after[0, 6:9]))

    def test_wave21_occlusion_culling(self):
        # Raster instancing / culling: occlusion culling (GAP -> new API)
        centres = [[0, 0, 10], [0, 0, 20], [5, 0, 20], [0, 0, 12]]
        radii = [2.0, 1.0, 1.0, 3.0]
        keep = inst.occlusion_mask(centres, radii, eye=[0, 0, 0])
        # occluder kept, fully-hidden culled, offset kept, big near kept
        self.assertEqual(keep.tolist(), [True, False, True, True])
        # Explicit occluders; partial cover is never culled.
        keep2 = inst.occlusion_mask([[0, 0, 20], [3.5, 0, 20]], [1, 1],
                                    eye=[0, 0, 0],
                                    occluder_centres=[[0, 0, 10]],
                                    occluder_radii=[2.0])
        self.assertEqual(keep2.tolist(), [False, True])
        # Eye inside a sphere keeps it; empty input is empty.
        self.assertEqual(inst.occlusion_mask([[0, 0, 0]], [5], [0, 0, 0])
                         .tolist(), [True])
        self.assertEqual(len(inst.occlusion_mask([], [], [0, 0, 0])), 0)
        with self.assertRaises(ValueError):
            inst.occlusion_mask([[0, 0, 1]], [1, 2], [0, 0, 0])

    def test_wave21_lod_switching(self):
        # Raster instancing / culling: lod switching (GAP -> new API)
        self.assertEqual([inst.lod_level(d) for d in
                          (0, 9.9, 10, 24.9, 25, 59.9, 60, 500)],
                         [0, 0, 1, 1, 2, 2, 3, 3])
        levels = inst.lod_levels([[0, 0, 5], [0, 0, 30], [0, 0, 90]],
                                 eye=[0, 0, 0])
        self.assertEqual(levels.tolist(), [0, 2, 3])
        # Hysteresis: no flicker hovering on the 10 m boundary.
        self.assertEqual(inst.lod_level(10.5, previous=0, hysteresis=0.1), 0)
        self.assertEqual(inst.lod_level(11.5, previous=0, hysteresis=0.1), 1)
        self.assertEqual(inst.lod_level(9.5, previous=1, hysteresis=0.1), 1)
        self.assertEqual(inst.lod_level(8.5, previous=1, hysteresis=0.1), 0)
        with self.assertRaises(ValueError):
            inst.lod_level(5, distances=(25, 10))

    def test_wave21_grid_distribution(self):
        # Grid/ring/line distributions: grid distribution
        grid = sc.grid_points(rows=3, cols=4, spacing=2.0)
        self.assertEqual(len(grid), 12)
        self.assertEqual(sorted({p[0] for p in grid.positions}),
                         [-3.0, -1.0, 1.0, 3.0])
        self.assertEqual(sorted({p[1] for p in grid.positions}),
                         [-2.0, 0.0, 2.0])
        self.assertTrue(all(p[2] == 0.0 for p in grid.positions))
        insts = sc.instance_on_points(
            grid, variants={"box": {"shape": "box", "size": 1}}, seed=1)
        self.assertEqual(len(insts), 12)            # GN-style instancing

    def test_wave21_distribution_errors(self):
        # Grid/ring/line distributions: distribution errors
        with self.assertRaises(sc.ScatterError) as cm:
            sc.scatter_points(10, shape="hexagon")
        self.assertIn("Unknown distribution", str(cm.exception))
        self.assertIn("rect", str(cm.exception))
        with self.assertRaises(sc.ScatterError) as cm:
            sc.scatter_points(10, shape="ring", radius=5, inner_radius=6)
        self.assertIn("inner_radius", str(cm.exception))
        with self.assertRaises(sc.ScatterError):
            sc.grid_points(rows=2, cols=2, spacing=0)
        with self.assertRaises(sc.ScatterError):
            sc.grid_points(rows=2, cols=2, spacing=2, jitter=-0.1)

    def test_wave21_spacing_control(self):
        # Grid/ring/line distributions: spacing control
        wide = sc.grid_points(rows=2, cols=3, spacing=(3.0, 1.0))
        tall = sc.grid_points(rows=2, cols=3, spacing=(1.0, 3.0))
        self.assertEqual(sorted({p[0] for p in wide.positions}),
                         [-3.0, 0.0, 3.0])
        self.assertEqual(sorted({p[1] for p in wide.positions}),
                         [-0.5, 0.5])
        self.assertEqual(sorted({p[0] for p in tall.positions}),
                         [-1.0, 0.0, 1.0])
        self.assertEqual(sorted({p[1] for p in tall.positions}),
                         [-1.5, 1.5])
        ring = sc.ring_points(8, radius=3.0)
        self.assertTrue(all(abs(math.hypot(x, y) - 3) < 1e-9
                            for x, y, _ in ring.positions))

    def test_wave21_jitter_amount(self):
        # Grid/ring/line distributions: jitter amount
        plain = sc.grid_points(rows=4, cols=5, spacing=2.0)
        jit = sc.grid_points(rows=4, cols=5, spacing=2.0, jitter=0.45,
                             seed=9)
        again = sc.grid_points(rows=4, cols=5, spacing=2.0, jitter=0.45,
                               seed=9)
        self.assertEqual(jit.positions, again.positions)   # seeded
        self.assertNotEqual(jit.positions, plain.positions)
        disp = [max(abs(a[0] - b[0]), abs(a[1] - b[1]))
                for a, b in zip(jit.positions, plain.positions)]
        self.assertTrue(all(d <= 0.45 + 1e-9 for d in disp))
        self.assertGreater(max(disp), 0.2)          # jitter really moves

    def test_wave21_rock_color_variation(self):
        # Rocks preset: rock color variation (GAP -> rocks(colors=...))
        boulders = sc.rocks(count=40, seed=11)
        colors = [i.attributes["color"] for i in boulders]
        self.assertGreaterEqual(len(set(colors)), 5)
        items = boulders.to_items()
        self.assertEqual([it["color"] for it in items], colors)
        again = sc.rocks(count=40, seed=11)
        self.assertEqual([i.attributes["color"] for i in again], colors)
        flat = sc.rocks(count=40, seed=11, colors=False)
        self.assertEqual({it["color"] for it in flat.to_items()},
                         {"grey", "charcoal", "sand"})
        # Colour stream never reshuffles placement.
        self.assertEqual(boulders.positions, flat.positions)
        custom = sc.rocks(count=12, seed=4, colors=["#111111", "#eeeeee"])
        self.assertTrue({i.attributes["color"] for i in custom}
                        <= {"#111111", "#eeeeee"})
        with self.assertRaises(sc.ScatterError):
            sc.rocks(count=4, colors=[])


if __name__ == "__main__":
    unittest.main()
