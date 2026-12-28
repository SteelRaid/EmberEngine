"""Tests for contrib/ashen_easy/rust_scatter.py (Rust scatter/instancing).

Run from the repo root:
    python -m unittest contrib.ashen_easy.tests.test_rust_scatter -v
    # or: python contrib/ashen_easy/tests/test_rust_scatter.py

Skipped (not failed) when the Rust lib is unbuilt: build with
    cd contrib/ashen_easy/rust_scatter && cargo build --release
Core claim: same seed -> bit-identical scatter points and instance
draws as the pure-Python scatter module, at any count.
"""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np  # noqa: E402

from ashen_easy import rust_scatter as rs  # noqa: E402
from ashen_easy.scatter import instance_on_points, scatter_points  # noqa: E402
import ashen_easy.instancing as inst  # noqa: E402


@unittest.skipUnless(rs.available(), "rust_scatter not built")
class TestScatterExact(unittest.TestCase):
    def check(self, count, **kw):
        orig = rs.available
        rs.available = lambda: False  # force pure-Python reference
        try:
            py = scatter_points(count, **kw)
        finally:
            rs.available = orig
        pos, rnd, uv = rs.scatter_arrays(count, **kw)
        self.assertTrue(np.array_equal(np.array(py.positions), pos))
        self.assertTrue(np.array_equal(
            np.array(py.attributes["random"]), rnd))
        self.assertTrue(np.array_equal(
            np.array([py.attributes["u"], py.attributes["v"]]).T, uv))

    def test_rect(self):
        self.check(800, size=(30, 20), seed=7)

    def test_rect_min_distance_and_avoid(self):
        self.check(800, size=(60, 60), seed=3, min_distance=1.0,
                   avoid=[(0, 0, 5)])

    def test_disc_ring_line(self):
        self.check(800, shape="disc", radius=15, seed=9)
        self.check(800, shape="ring", radius=25, inner_radius=6, seed=9,
                   min_distance=0.8)
        self.check(800, shape="line", size=(40, 3), seed=5)

    def test_negative_seed_and_height(self):
        self.check(300, size=(20, 20), seed=-3, height=2.5)

    def test_wired_scatter_points_large(self):
        # >= 512 goes through Rust inside scatter_points itself; the
        # result must still equal the direct Rust arrays (and hence
        # Python, per the exactness tests above).
        cloud = scatter_points(5000, size=(80, 80), seed=11,
                               min_distance=0.7, avoid=[(0, 0, 4)])
        pos, rnd, _uv = rs.scatter_arrays(
            5000, size=(80, 80), seed=11, min_distance=0.7,
            avoid=[(0, 0, 4)])
        self.assertTrue(np.array_equal(np.array(cloud.positions), pos))
        self.assertTrue(np.array_equal(
            np.array(cloud.attributes["random"]), rnd))

    def test_shortfall_returns_partial(self):
        pos, _rnd, _uv = rs.scatter_arrays(
            5000, size=(5, 5), seed=1, min_distance=2.0, attempts=20000)
        self.assertLess(len(pos), 5000)


@unittest.skipUnless(rs.available(), "rust_scatter not built")
class TestInstanceDrawsExact(unittest.TestCase):
    def check(self, **kw):
        cloud = scatter_points(500, size=(30, 20), seed=7)
        made = instance_on_points(
            cloud,
            variants={"pine": {"shape": "cone"}, "oak": {"shape": "sphere"}},
            weights={"pine": 3, "oak": 1}, seed=7, **kw)
        var, scl, rot = rs.instance_draws(500, seed=7, weights=[3, 1], **kw)
        names = ["pine", "oak"]
        self.assertTrue(all(names[v] == i.variant
                            for v, i in zip(var, made.instances)))
        self.assertTrue(np.array_equal(
            scl, np.array([i.scale for i in made.instances])))
        self.assertTrue(np.array_equal(
            rot, np.array([i.rotation for i in made.instances])))

    def test_scale_range_and_tilt(self):
        self.check(scale=(0.8, 1.5), tilt=8)

    def test_axis_ranges_tilt_range_rotation_range(self):
        self.check(scale=((0.8, 1.2), (0.8, 1.2), (1.0, 2.0)),
                   tilt=(2, 8), rotation_z=(-30, 30))

    def test_fixed_scales_draw_nothing(self):
        self.check(scale=1.3)
        self.check(scale=(1, 2, 3))


@unittest.skipUnless(rs.available(), "rust_scatter not built")
class TestPack36(unittest.TestCase):
    def _items(self, n, seed=4):
        rng = np.random.default_rng(seed)

        class Mat:  # hashable, unlike SimpleNamespace
            roughness, metallic, grain, reflection = 0.5, 0.1, 0.0, 0.2

            def linear_rgb(self):
                return np.array([0.2, 0.4, 0.6])

        mat = Mat()
        items = []
        for _ in range(n):
            a = rng.random((3, 3)) + np.eye(3)
            items.append(types.SimpleNamespace(
                transform=a, position=rng.random(3) * 10, material=mat))
        return items

    def test_pack36_matches_numpy_path(self):
        items = self._items(400)  # < 512: _pack_instances stays NumPy
        rows_py, centres_py, radii_py = inst._pack_instances(
            items, np.array([0.1, -0.2, 0.3]), 1.7)
        transforms = np.stack([o.transform for o in items])
        positions = np.stack([o.position for o in items])
        attrs = inst._material_attrs(items[0].material)
        rows, centres, radii = rs.pack36(
            transforms, positions, attrs, (0.1, -0.2, 0.3), 1.7)
        self.assertEqual(rows.shape, (400, 36))
        # Only 1/det (col 19) may differ by float rounding of det.
        self.assertTrue(np.array_equal(
            np.delete(rows, 19, axis=1), np.delete(rows_py, 19, axis=1)))
        self.assertLess(float(np.abs(rows[:, 19] - rows_py[:, 19]).max()),
                        1e-5)
        self.assertTrue(np.allclose(centres, centres_py, rtol=0, atol=1e-12))
        self.assertTrue(np.allclose(radii, radii_py, rtol=1e-9, atol=1e-12))

    def test_wired_pack_instances_large(self):
        items = self._items(2000)  # >= 512: Rust inside _pack_instances
        rows, centres, radii = inst._pack_instances(
            items, np.array([0.0, 0.0, 0.0]), 1.0)
        self.assertEqual(rows.shape, (2000, 36))
        self.assertTrue(np.isfinite(rows).all())
        self.assertTrue((radii > 0).all())

    def test_singular_raises(self):
        with self.assertRaises(ValueError):
            rs.pack36(np.zeros((1, 3, 3)), np.zeros((1, 3)),
                      np.zeros(24), (0, 0, 0), 1.0)

    def test_transforms_trs_matches_core_formula(self):
        rng = np.random.default_rng(1)
        rot, scl = rng.random((1000, 3)) * 360, rng.random((1000, 3)) + 0.5
        got = rs.transforms_trs(rot, scl)
        ang = np.radians(rot)
        sx, sy, sz = np.sin(ang).T
        cx, cy, cz = np.cos(ang).T
        n = len(rot)
        rx = np.zeros((n, 3, 3)); ry = np.zeros((n, 3, 3))
        rz = np.zeros((n, 3, 3))
        rx[:, 0, 0] = 1; rx[:, 1, 1] = cx; rx[:, 1, 2] = -sx
        rx[:, 2, 1] = sx; rx[:, 2, 2] = cx
        ry[:, 0, 0] = cy; ry[:, 0, 2] = sy; ry[:, 1, 1] = 1
        ry[:, 2, 0] = -sy; ry[:, 2, 2] = cy
        rz[:, 0, 0] = cz; rz[:, 0, 1] = -sz; rz[:, 1, 0] = sz
        rz[:, 1, 1] = cz; rz[:, 2, 2] = 1
        want = rz @ ry @ rx @ np.array(
            [np.diag(s) for s in scl])
        self.assertLess(float(np.abs(got - want).max()), 1e-12)

    def test_visible_mask_matches_numpy(self):
        rng = np.random.default_rng(2)
        centres, radii = rng.random((5000, 3)) * 20 - 10, rng.random(5000)
        planes = inst.frustum_planes(np.eye(4))
        self.assertTrue(np.array_equal(
            rs.visible_mask(centres, radii, planes),
            inst.visible_mask(centres, radii, planes)))


@unittest.skipUnless(rs.available(), "rust_scatter not built")
class TestScatterToRows100k(unittest.TestCase):
    def test_100k_end_to_end(self):
        attrs = np.zeros((2, 24))
        attrs[:, 0] = [0.2, 0.6]
        out = rs.scatter_to_rows(
            100_000, size=(500, 500), seed=7, min_distance=1.0,
            weights=[3, 1], variant_attrs=attrs,
            local_centre=(0, 0, 1.2), local_radius=1.6,
            scale=(0.8, 1.5), tilt=5)
        self.assertEqual(out["rows"].shape, (100_000, 36))
        self.assertTrue(np.isfinite(out["rows"]).all())
        counts = np.bincount(out["variant"], minlength=2)
        self.assertTrue(70_000 < counts[0] < 80_000)  # 3:1 weights
        # Uniform scale + rotation: radius = local_radius * scale.
        self.assertTrue(np.allclose(
            out["radii"], 1.6 * out["scales"][:, 0], rtol=1e-9))
        # Deterministic: same seed, identical rows.
        again = rs.scatter_to_rows(
            100_000, size=(500, 500), seed=7, min_distance=1.0,
            weights=[3, 1], variant_attrs=attrs,
            local_centre=(0, 0, 1.2), local_radius=1.6,
            scale=(0.8, 1.5), tilt=5)
        self.assertTrue(np.array_equal(out["rows"], again["rows"]))


if __name__ == "__main__":
    unittest.main()
