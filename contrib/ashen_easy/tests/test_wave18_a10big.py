"""Wave18 A10 sub4+sub5: 100k-vert rig subdivision, cape, light rig.

Run: python -m pytest tests/test_wave18_a10big.py
 or: python tests/test_wave18_a10big.py   (unittest)
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
from wave17_a10_rig import (PARTS17, SHAPE_KEYS17, Character17,  # noqa: E402
                            build_character17, make_nla17)
from wave18_a10big_rig import (build_character18, cheat_sheet,  # noqa: E402
                               make_cape18, make_light_rig18)

BIG = build_character18()
BASE = build_character17()
NLA = make_nla17(BIG)


class TestSubdivision100k(unittest.TestCase):
    def test_counts(self):
        self.assertGreaterEqual(BIG.vertex_count, 100000)
        self.assertLessEqual(BIG.triangle_count, 260000)
        self.assertEqual(BIG.subdivision["base_vertices"],
                         BASE.vertex_count)
        self.assertEqual(BIG.subdivision["vertices"], BIG.vertex_count)
        summary = BIG.summary()
        self.assertEqual(summary["bones"], 17)
        self.assertEqual(summary["shape_keys"], list(SHAPE_KEYS17))
        self.assertEqual(set(summary["parts"]), set(PARTS17))

    def test_weights_normalised_and_bones_known(self):
        bones = set(BIG.bone_names)
        for entry in BIG.weights:
            self.assertAlmostEqual(sum(entry.values()), 1.0, places=9)
            self.assertTrue(set(entry) <= bones)

    def test_original_vertices_pose_exactly_as_wave17(self):
        big = BIG.evaluate(1.5, NLA)
        base = BASE.evaluate(1.5, make_nla17(BASE))
        dev = np.abs(big["vertices"][:BASE.vertex_count]
                     - np.asarray(base["vertices"])).max()
        self.assertLess(float(dev), 1e-9)
        self.assertEqual(big["shapes"], base["shapes"])
        for chain in ("foot.L", "foot.R", "hand.R"):
            self.assertAlmostEqual(big["ik"][chain]["distance"],
                                   base["ik"][chain]["distance"], places=9)

    def test_skin_fast_matches_wave17_maths(self):
        # Character18 returns ndarrays; Character17._skin_fast on the
        # same subdivided arrays must agree numerically.
        shapes = {name: 0.37 for name in SHAPE_KEYS17}
        verts, normals = BIG._skin_fast(shapes)
        ref_v, ref_n = Character17._skin_fast(BIG, shapes)
        self.assertIsInstance(verts, np.ndarray)
        self.assertLess(float(np.abs(verts - np.asarray(ref_v)).max()),
                        1e-12)
        self.assertLess(float(np.abs(normals - np.asarray(ref_n)).max()),
                        1e-12)

    def test_rest_bbox_unchanged(self):
        # Midpoint split cannot move the silhouette.
        for axis in range(3):
            big = [v[axis] for v in BIG.vertices]
            base = [v[axis] for v in BASE.vertices]
            self.assertAlmostEqual(min(big), min(base), places=12)
            self.assertAlmostEqual(max(big), max(base), places=12)

    def test_shape_keys_move_subdivided_mesh(self):
        neutral = BIG.evaluate(channels={})
        jaw = BIG.evaluate(channels={"shape:jaw_open": 1.0})
        drop = float(neutral["vertices"][:, 2].min()
                     - jaw["vertices"][:, 2].min())
        self.assertGreaterEqual(drop, 0.0)
        moved = np.abs(jaw["vertices"] - neutral["vertices"]).max()
        self.assertGreater(float(moved), 0.02)

    def test_meshes_from_frame_parts(self):
        meshes = BIG.meshes_from_frame(BIG.evaluate(1.5, NLA))
        self.assertEqual(set(meshes), set(PARTS17))
        total = sum(len(pos) // 3 for pos, _ in meshes.values())
        self.assertEqual(total, BIG.triangle_count)


class TestCapeAndLights(unittest.TestCase):
    def test_cape_stable_over_take(self):
        cape = make_cape18()
        base_nla = make_nla17(BASE)
        cape.warmup(BASE.evaluate(0.0, base_nla)["joints"],
                    seconds=0.5)
        hems, strains = [], []
        for i in range(36):
            joints = BASE.evaluate(i / 12, base_nla)["joints"]
            cape.step(1.0 / 12.0, joints)
            hems.append(cape.hem())
            strains.append(cape.cloth.strain())
        self.assertTrue(all(math.isfinite(x)
                            for p in cape.cloth.positions for x in p))
        self.assertLessEqual(cape.pin_error, 1e-9)
        self.assertLessEqual(max(s[0] for s in strains), 0.03)
        self.assertLessEqual(max(s[1] for s in strains), 1.0)
        self.assertGreaterEqual(max(h[1] for h in hems)
                                - min(h[1] for h in hems), 0.10)
        bands = cape.band_meshes()
        self.assertEqual(set(bands), {"cape", "cape_dark", "cape_hem"})
        for pos, normals in bands.values():
            self.assertEqual(len(pos), len(normals))
            self.assertEqual(len(pos) % 3, 0)

    def test_light_rig_all_types(self):
        lights = make_light_rig18()
        self.assertEqual(len(lights), 7)
        self.assertEqual(sorted({light.kind for light in lights}),
                         ["area", "point", "spot", "sun"])
        # Atlas tiles: point=6, spot/area=1, sun=0; capacity 16.
        tiles = sum(6 if light.kind == "point" else
                    0 if light.kind == "sun" else 1
                    for light in lights if light.cast_shadow)
        self.assertLessEqual(tiles, 16)
        self.assertIn("build_character18", cheat_sheet())


if __name__ == "__main__":
    unittest.main()
