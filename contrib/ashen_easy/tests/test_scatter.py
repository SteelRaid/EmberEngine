"""Tests for contrib/ashen_easy/scatter.py. Run from the repo root:

    python -m unittest contrib.ashen_easy.tests.test_scatter -v
    # or: python contrib/ashen_easy/tests/test_scatter.py

No GPU/renderer needed: presets realize into real ashen_core Scenes.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import EasyScene, make_material  # noqa: E402
from ashen_easy.scatter import (  # noqa: E402
    Instance, InstanceSet, PointCloud, ScatterError, add_forest, add_rocks,
    cheat_sheet, clearing_mask, color_ramp_attribute, distance_attribute,
    forest, forest_scene, grid_points, instance_on_points, line_points,
    math_attribute, noise_attribute, noise_mask, normalize_attribute,
    preset_scatter_scene, radial_mask, random_attribute, remap_attribute,
    ring_points, rocks, rocks_scene, scatter_instances, scatter_into,
    scatter_points, scatter_preset, value_noise,
)

TREE = [{"shape": "cylinder", "radius": 0.1, "height": 1.0, "color": "brown"},
        {"shape": "cone", "radius": 0.8, "height": 2.4, "at": [0, 0, 0.9],
         "color": "green", "_tint": True}]


class TestDistributions(unittest.TestCase):
    def test_seeded_is_deterministic_and_seed_matters(self):
        a = scatter_points(40, size=(20, 12), seed=7)
        b = scatter_points(40, size=(20, 12), seed=7)
        c = scatter_points(40, size=(20, 12), seed=8)
        self.assertEqual(a.positions, b.positions)
        self.assertEqual(a.attributes, b.attributes)
        self.assertNotEqual(a.positions, c.positions)
        self.assertEqual(len(a), 40)
        self.assertEqual(a.attribute("id"), list(range(40)))
        self.assertTrue(all(0 <= r < 1 for r in a.attribute("random")))

    def test_rect_bounds_and_centre(self):
        pts = scatter_points(200, size=(10, 6), center=(5, -2, 1), seed=1)
        (x0, y0, z0), (x1, y1, z1) = pts.bounds()
        self.assertTrue(0 <= x0 and x1 <= 10)
        self.assertTrue(-5 <= y0 and y1 <= 1)
        self.assertEqual((z0, z1), (1.0, 1.0))
        self.assertTrue(all(0 <= u <= 1 for u in pts.attribute("u")))

    def test_disc_and_ring_radii(self):
        disc = scatter_points(100, shape="disc", radius=5, seed=2)
        self.assertTrue(all(math.hypot(x, y) <= 5 + 1e-9
                            for x, y, _ in disc.positions))
        ring = scatter_points(100, shape="ring", radius=6, inner_radius=4,
                              seed=2)
        self.assertTrue(all(4 - 1e-9 <= math.hypot(x, y) <= 6 + 1e-9
                            for x, y, _ in ring.positions))

    def test_density_becomes_count(self):
        pts = scatter_points(density=0.25, size=(20, 10), seed=3)
        self.assertEqual(len(pts), 50)  # 0.25/m2 * 200 m2

    def test_min_distance_is_respected(self):
        pts = scatter_points(50, size=(30, 20), seed=4, min_distance=2.0)
        for i, p in enumerate(pts.positions):
            for q in pts.positions[i + 1:]:
                self.assertGreaterEqual(math.hypot(p[0] - q[0], p[1] - q[1]),
                                        2.0 - 1e-9)

    def test_avoid_zones_and_height_fn(self):
        pts = scatter_points(60, size=(20, 20), seed=5, avoid=[(0, 0, 4)],
                             height=lambda x, y: 0.1 * x)
        for x, y, z in pts.positions:
            self.assertGreaterEqual(math.hypot(x, y), 4 - 1e-9)
            self.assertAlmostEqual(z, 0.1 * x)

    def test_mask_thins_and_records_density(self):
        pts = scatter_points(30, size=(20, 20), seed=6,
                             mask=clearing_mask(radius=5, softness=0))
        self.assertTrue(all(math.hypot(x, y) >= 5 - 1e-9
                            for x, y, _ in pts.positions))
        self.assertTrue(all(d == 1.0 for d in pts.attribute("density")))
        clumpy = scatter_points(30, size=(20, 20), seed=6,
                                mask=noise_mask(seed=1, threshold=0.45))
        self.assertEqual(len(clumpy), 30)
        self.assertEqual(radial_mask(inner=2, outer=6)(0, 0), 1.0)
        self.assertEqual(radial_mask(inner=2, outer=6)(10, 0), 0.0)
        self.assertEqual(clearing_mask(radius=4, softness=0)(0, 0), 0.0)

    def test_shortfall_raises_or_returns(self):
        with self.assertRaises(ScatterError) as ctx:
            scatter_points(500, size=(4, 4), seed=1, min_distance=2.0,
                           attempts=2000)
        self.assertIn("on_shortfall='return'", str(ctx.exception))
        few = scatter_points(500, size=(4, 4), seed=1, min_distance=2.0,
                             attempts=2000, on_shortfall="return")
        self.assertLess(len(few), 500)
        self.assertGreater(len(few), 0)

    def test_grid_ring_line(self):
        grid = grid_points(rows=2, cols=3, spacing=2)
        self.assertEqual(len(grid), 6)
        self.assertEqual(sorted({p[0] for p in grid.positions}), [-2.0, 0.0, 2.0])
        jittered = grid_points(rows=3, cols=3, spacing=2, jitter=0.3, seed=9)
        self.assertEqual(jittered.positions,
                         grid_points(3, 3, 2, jitter=0.3, seed=9).positions)
        self.assertNotEqual(jittered.positions, grid_points(3, 3, 2).positions)
        ring = ring_points(8, radius=3)
        self.assertTrue(all(abs(math.hypot(x, y) - 3) < 1e-9
                            for x, y, _ in ring.positions))
        line = line_points(5, start=(-4, 0, 0), end=(4, 2, 1))
        self.assertEqual(line.positions[0], (-4.0, 0.0, 0.0))
        self.assertEqual(line.positions[-1], (4.0, 2.0, 1.0))
        self.assertEqual(line.positions[2], (0.0, 1.0, 0.5))


class TestAttributes(unittest.TestCase):
    def setUp(self):
        self.pts = scatter_points(30, size=(20, 10), seed=7)

    def test_with_attribute_scalar_list_fn_and_immutability(self):
        a = self.pts.with_attribute("kind", "tree")
        self.assertEqual(set(a.attribute("kind")), {"tree"})
        self.assertFalse(self.pts.has_attribute("kind"))  # original untouched
        b = a.with_attribute("double_x", lambda p, i: 2 * p[0])
        self.assertAlmostEqual(b.attribute("double_x")[0],
                               2 * b.positions[0][0])
        c = b.with_attribute("n", list(range(30)))
        self.assertEqual(c.attribute("n")[-1], 29)
        self.assertEqual(c.drop_attribute("n").has_attribute("n"), False)
        self.assertEqual(c.attribute("missing", default=1.5), [1.5] * 30)

    def test_filter_and_filter_attribute(self):
        kept = self.pts.filter(lambda p, i, a: p[0] > 0)
        self.assertTrue(all(p[0] > 0 for p in kept.positions))
        self.assertEqual(len(kept.attribute("id")), len(kept))
        mask = [i % 2 == 0 for i in range(len(self.pts))]
        self.assertEqual(len(self.pts.filter(mask)), 15)
        top = self.pts.filter_attribute("random", lo=0.8)
        self.assertTrue(all(r >= 0.8 for r in top.attribute("random")))

    def test_join_transform_bounds_roundtrip(self):
        other = scatter_points(5, seed=8).with_attribute("extra", 1)
        joined = self.pts.join(other)
        self.assertEqual(len(joined), 35)
        self.assertEqual(joined.attribute("extra")[:30], [None] * 30)
        moved = PointCloud([(1, 0, 0)]).transformed(rotate_z=90,
                                                    translate=(0, 0, 2))
        self.assertAlmostEqual(moved.positions[0][0], 0.0, places=9)
        self.assertAlmostEqual(moved.positions[0][1], 1.0, places=9)
        self.assertEqual(moved.positions[0][2], 2.0)
        clone = PointCloud.from_dict(self.pts.to_dict())
        self.assertEqual(clone.positions, self.pts.positions)
        self.assertEqual(clone.attributes, self.pts.attributes)

    def test_random_noise_distance_remap_math(self):
        a = random_attribute(self.pts, "pick", seed=3, choices=["pine", "oak"])
        self.assertTrue(set(a.attribute("pick")) <= {"pine", "oak"})
        self.assertEqual(a.attribute("pick"),
                         random_attribute(self.pts, "pick", seed=3,
                                          choices=["pine", "oak"]).attribute("pick"))
        ints = random_attribute(self.pts, "n", low=1, high=3, seed=3,
                                integer=True)
        self.assertTrue(all(v in (1, 2, 3) for v in ints.attribute("n")))
        noisy = noise_attribute(self.pts, "wear", seed=2, low=0.5, high=1.5)
        self.assertTrue(all(0.5 <= v <= 1.5 for v in noisy.attribute("wear")))
        dist = distance_attribute(self.pts, "d", to=(0, 0))
        self.assertAlmostEqual(dist.attribute("d")[0],
                               math.hypot(*self.pts.positions[0][:2]))
        scaled = remap_attribute(self.pts, "random", to_range=(0.5, 1.5),
                                 out="s")
        self.assertTrue(all(0.5 <= v <= 1.5 for v in scaled.attribute("s")))
        norm = normalize_attribute(dist, "d", out="dn")
        self.assertEqual(min(norm.attribute("dn")), 0.0)
        self.assertEqual(max(norm.attribute("dn")), 1.0)
        doubled = math_attribute(self.pts, "random", "*", 2, out="r2")
        self.assertAlmostEqual(doubled.attribute("r2")[0],
                               2 * self.pts.attribute("random")[0])

    def test_value_noise_range_determinism_smoothness(self):
        vals = [value_noise(x * 0.7, 1.3, seed=4) for x in range(50)]
        self.assertTrue(all(0 <= v < 1 for v in vals))
        self.assertEqual(value_noise(2.5, -1.5, seed=4),
                         value_noise(2.5, -1.5, seed=4))
        self.assertNotEqual(value_noise(2.5, -1.5, seed=4),
                            value_noise(2.5, -1.5, seed=5))
        # smooth: tiny step -> tiny change (no white-noise jumps)
        self.assertLess(abs(value_noise(3.0, 3.0, seed=1)
                            - value_noise(3.01, 3.0, seed=1)), 0.05)

    def test_color_ramp(self):
        ramped = color_ramp_attribute(self.pts, "random",
                                      stops=[(0, "#000000"), (1, "#ffffff")])
        for v, col in zip(self.pts.attribute("random"),
                          ramped.attribute("color")):
            self.assertRegex(col, r"^#[0-9a-f]{6}$")
            self.assertAlmostEqual(int(col[1:3], 16), round(255 * v), delta=1)
        named = color_ramp_attribute(self.pts, "u",
                                     stops=[(0, "sand"), (1, "green")])
        self.assertTrue(all(c.startswith("#") for c in named.attribute("color")))


class TestInstancing(unittest.TestCase):
    def setUp(self):
        self.pts = scatter_points(60, size=(30, 20), seed=7, min_distance=1.5)

    def test_seeded_weighted_variants(self):
        kw = dict(variants={"pine": TREE, "oak": {"shape": "sphere",
                                                   "radius": 1}},
                  weights={"pine": 3, "oak": 1}, seed=7, scale=(0.8, 1.4))
        a, b = instance_on_points(self.pts, **kw), instance_on_points(self.pts, **kw)
        self.assertEqual([i.variant for i in a], [i.variant for i in b])
        self.assertEqual([i.scale for i in a], [i.scale for i in b])
        self.assertEqual([i.rotation for i in a], [i.rotation for i in b])
        counts = a.variant_counts()
        self.assertEqual(sum(counts.values()), 60)
        self.assertGreater(counts["pine"], counts["oak"])  # 3:1 weights
        self.assertTrue(all(0.8 <= i.scale[0] <= 1.4 for i in a))
        self.assertTrue(all(i.scale[0] == i.scale[2] for i in a))  # uniform
        self.assertTrue(all(0 <= i.rotation[2] < 360 for i in a))

    def test_attribute_overrides_variant_scale_rotation_color(self):
        pts = (self.pts.with_attribute("variant", "oak")
               .with_attribute("scale", 2.0)
               .with_attribute("rotation_z", 45)
               .with_attribute("color", "#123456"))
        inst = instance_on_points(pts, variants={"pine": TREE, "oak": TREE},
                                  seed=1)
        self.assertTrue(all(i.variant == "oak" for i in inst))
        self.assertTrue(all(i.scale == (2.0, 2.0, 2.0) for i in inst))
        self.assertTrue(all(i.rotation[2] == 45 for i in inst))
        items = inst.to_items()
        canopies = [it for it in items if it["shape"] == "cone"]
        trunks = [it for it in items if it["shape"] == "cylinder"]
        self.assertTrue(all(it["color"] == "#123456" for it in canopies))
        self.assertTrue(all(it["color"] == "brown" for it in trunks))

    def test_composite_offset_rotates_and_scales(self):
        cloud = PointCloud([(10, 0, 0)])
        spec = [{"shape": "box", "at": [1, 0, 0.5], "scale": (1, 2, 1)}]
        inst = instance_on_points(
            cloud.with_attribute("rotation_z", 90).with_attribute("scale", 2),
            variants=spec, seed=0)
        (item,) = inst.to_items()
        # offset (1,0) scaled x2 then turned 90deg -> (0, 2); z 0.5*2 = 1
        self.assertAlmostEqual(item["at"][0], 10.0, places=9)
        self.assertAlmostEqual(item["at"][1], 2.0, places=9)
        self.assertAlmostEqual(item["at"][2], 1.0, places=9)
        self.assertEqual(item["scale"], (2.0, 4.0, 2.0))
        self.assertNotIn("_tint", item)

    def test_tilt_and_per_axis_scale(self):
        inst = instance_on_points(self.pts, variants=TREE, seed=2, tilt=10,
                                  scale=((0.8, 1.2), (0.8, 1.2), (1.0, 2.0)))
        self.assertTrue(all(abs(i.rotation[0]) <= 10 for i in inst))
        self.assertTrue(all(1.0 <= i.scale[2] <= 2.0 for i in inst))

    def test_realize_into_easy_and_raw_scene(self):
        inst = instance_on_points(self.pts, variants=TREE, seed=7)
        easy = EasyScene(ground="sage")
        self.assertEqual(inst.add_to_easy(easy), 120)  # trunk + canopy each
        scene, _camera = easy.build()
        self.assertEqual(len(scene.objects), 1 + 120)  # ground + parts
        # raw Scene: reuse a real mesh/material from the built scene
        mesh, mat = scene.objects[1].mesh, make_material("stone")
        raw = EasyScene(ground=None).build()[0]
        self.assertEqual(inst.add_to_scene(raw, mesh=mesh, material=mat), 60)
        self.assertEqual(len(raw.objects), 60)
        self.assertTrue(all(o.mesh is mesh for o in raw.objects))
        named = instance_on_points(self.pts, variants={"a": TREE}, seed=7)
        raw2 = EasyScene(ground=None).build()[0]
        named.add_to_scene(raw2, variants={"a": (mesh, mat)})
        self.assertEqual(len(raw2.objects), 60)

    def test_filter_transform_roundtrip_describe(self):
        inst = instance_on_points(self.pts, variants=TREE, seed=7)
        half = inst.filter(lambda i, n: i.position[0] > 0)
        self.assertTrue(all(i.position[0] > 0 for i in half))
        moved = inst.transformed(translate=(100, 0, 0), rotate_z=30)
        self.assertAlmostEqual(moved.positions[0][0],
                               inst.positions[0][0] + 100, delta=30)
        self.assertAlmostEqual(moved.instances[0].rotation[2],
                               inst.instances[0].rotation[2] + 30)
        clone = InstanceSet.from_dict(inst.to_dict(), variants=TREE)
        self.assertEqual(clone.positions, inst.positions)
        self.assertEqual(inst.describe()["instances"], 60)

    def test_one_call_helpers(self):
        inst = scatter_instances({"shape": "cone", "height": 3}, 25,
                                 size=(20, 10), seed=3, min_distance=1.0)
        self.assertEqual(len(inst), 25)
        easy = EasyScene()
        result = scatter_into(easy, {"shape": "cone", "height": 3}, 10, seed=3)
        self.assertEqual(len(result), 10)
        self.assertEqual(len(easy.build()[0].objects), 1 + 10)


class TestPresets(unittest.TestCase):
    def test_forest_counts_clearing_determinism(self):
        trees = forest(count=60, seed=7)
        self.assertEqual(len(trees), 60)
        self.assertEqual(set(trees.variant_counts()), {"pine", "oak", "birch"})
        self.assertTrue(all(math.hypot(x, y) >= 4 - 1e-9
                            for x, y, _ in trees.positions))
        again = forest(count=60, seed=7)
        self.assertEqual(trees.positions, again.positions)
        self.assertEqual([i.variant for i in trees],
                         [i.variant for i in again])
        self.assertNotEqual(trees.positions, forest(count=60, seed=8).positions)
        items = trees.to_items()
        self.assertGreater(len(items), 60)  # composites expand
        canopy_colors = {it["color"] for it in items
                         if it["shape"] in ("cone", "sphere")}
        self.assertGreater(len(canopy_colors), 2)  # per-tree tint variation

    def test_rocks_tilted_sunk_variants(self):
        boulders = rocks(count=40, seed=11)
        self.assertEqual(len(boulders), 40)
        self.assertEqual(set(boulders.variant_counts()),
                         {"granite", "basalt", "sandstone"})
        self.assertTrue(all(abs(i.rotation[0]) <= 16 for i in boulders))
        items = boulders.to_items()
        self.assertTrue(all(it["at"][2] < 0 for it in items))  # sunk in
        self.assertTrue(all(it["material"] == "stone" for it in items))

    def test_preset_scenes_build_real_scenes(self):
        scene, camera = forest_scene(count=30, seed=7)
        self.assertEqual(type(scene).__name__, "Scene")
        self.assertGreater(len(scene.objects), 30)
        self.assertIsNotNone(camera.eye)
        scene2, _ = rocks_scene(count=20, seed=11)
        self.assertEqual(len(scene2.objects), 1 + 20)
        scene3, _ = preset_scatter_scene("forest", count=15, seed=1)
        self.assertGreater(len(scene3.objects), 15)
        easy = EasyScene()
        self.assertEqual(len(add_forest(easy, count=20, seed=2)), 20)
        self.assertEqual(len(add_rocks(easy, count=10, seed=2)), 10)
        self.assertGreater(len(easy.build()[0].objects), 30)
        self.assertEqual(len(scatter_preset("rocks", count=12, seed=2)), 12)

    def test_cheat_sheet(self):
        text = cheat_sheet()
        for word in ("scatter_points", "instance_on_points", "forest",
                     "rocks", "add_to_easy", "noise_mask", "_tint"):
            self.assertIn(word, text)


class TestSelfFixErrors(unittest.TestCase):
    def assertFix(self, fn, *needles):
        with self.assertRaises(ScatterError) as ctx:
            fn()
        for needle in needles:
            self.assertIn(needle, str(ctx.exception))

    def test_distribution_errors(self):
        self.assertFix(lambda: scatter_points(10, shape="hexagon"),
                       "Unknown distribution", "rect")
        self.assertFix(lambda: scatter_points(size=(10, 10)),
                       "count or density", "scatter_points(80")
        self.assertFix(lambda: scatter_points(10, density=0.2), "OR density")
        self.assertFix(lambda: scatter_points(-1), "count", ">= 0")
        self.assertFix(lambda: scatter_points(10, size=(0, 5)), "positive")
        self.assertFix(lambda: scatter_points(10, shape="ring", radius=5,
                                              inner_radius=6),
                       "inner_radius", "smaller")
        self.assertFix(lambda: scatter_points(10, mask=42), "mask",
                       "noise_mask")
        self.assertFix(lambda: scatter_points(10, avoid=[{"at": (0, 0)}]),
                       "radius")

    def test_attribute_errors(self):
        pts = scatter_points(5, seed=1)
        self.assertFix(lambda: pts.attribute("colour"), "No attribute",
                       "with_attribute")
        self.assertFix(lambda: pts.with_attribute("x", [1, 2]),
                       "one per point")
        self.assertFix(lambda: pts.filter([True]), "booleans")
        self.assertFix(lambda: PointCloud([(0, 0)], {"a": [1, 2]}),
                       "attribute 'a'", "one value per point")
        self.assertFix(lambda: math_attribute(pts, "random", "divide", 0),
                       "divide", "non-zero")
        self.assertFix(lambda: math_attribute(pts, "random", "frobnicate", 2),
                       "Unknown math operation", "multiply")
        self.assertFix(lambda: color_ramp_attribute(
            pts, "random", stops=[(0, "notacolor"), (1, "red")]),
            "not a name or '#rrggbb'")

    def test_instance_errors(self):
        pts = scatter_points(5, seed=1)
        self.assertFix(lambda: instance_on_points("nope"), "PointCloud",
                       "scatter_points")
        self.assertFix(lambda: instance_on_points(
            pts, variants={"pine": TREE}, weights={"oak": 1}),
            "unknown variant", "pine")
        self.assertFix(lambda: instance_on_points(
            pts, variants={"pine": TREE, "oak": TREE}, weights=[1]),
            "weights list needs 2")
        self.assertFix(lambda: instance_on_points(pts, variants=TREE,
                                                  scale=(0, 1)),
                       "scale must be > 0")
        bad = pts.with_attribute("variant", "sequoia")
        self.assertFix(lambda: instance_on_points(
            bad, variants={"pine": TREE, "oak": TREE}),
            "sequoia", "Valid variants")
        orphan = InstanceSet([Instance((0, 0, 0))])
        self.assertFix(lambda: orphan.to_items(), "No variant spec",
                       "instance_on_points")
        self.assertFix(lambda: orphan.add_to_easy(object()), "EasyScene")
        self.assertFix(lambda: scatter_preset("jungle"),
                       "Unknown scatter preset", "forest")


if __name__ == "__main__":
    unittest.main(verbosity=2)
