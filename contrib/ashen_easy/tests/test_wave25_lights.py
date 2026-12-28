"""Wave25 lights: IES/gobo/portals/disk/spread wired CPU+GL pack.

Frozen candidate rows (Area light): area size disk, faces target,
disk area power, spread angle. IES/gobo/portal have no unclaimed
frozen row (light portals claimed by wave25 render) = uncounted.
"""
import math
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import area_ltc as A  # noqa: E402
import lights as L  # noqa: E402
import multilight as M  # noqa: E402

ARGS = ((0, 0, 0), (0, 0, 1), (0, -1, 1), (0.8,) * 3)


class TestWave25Lights(unittest.TestCase):
    def test_area_size_disk(self):
        d1 = L.area(shape="disk", width=1)
        d2 = L.area(shape="disk", width=2)
        self.assertAlmostEqual(d1.area, math.pi / 4)
        self.assertAlmostEqual(d2.area, math.pi)
        self.assertEqual(len(A.area_corners(d2)), 8)  # octagon disk
        # same power, bigger disk: wider/softer, centre not brighter
        small = M.shade_point(*ARGS, [L.area(shape="disk", width=0.5,
                                             at=(0, 0, 3), target=(0, 0, 0),
                                             power=60)])
        big = M.shade_point(*ARGS, [L.area(shape="disk", width=3,
                                           at=(0, 0, 3), target=(0, 0, 0),
                                           power=60)])
        self.assertGreater(small[0], 0)
        self.assertLess(big[0], small[0] * 1.5)

    def test_area_faces_target(self):
        left = L.area(shape="disk", width=1, at=(0, 0, 3), target=(-2, 0, 0))
        right = L.area(shape="disk", width=1, at=(0, 0, 3), target=(2, 0, 0))
        self.assertLess(left.direction[0], 0)
        self.assertGreater(right.direction[0], 0)
        self.assertGreater(left.irradiance_at((-2, 0, 0))[0],
                           left.irradiance_at((2, 0, 0))[0])
        self.assertGreater(right.irradiance_at((2, 0, 0))[0],
                           right.irradiance_at((-2, 0, 0))[0])

    def test_disk_area_power(self):
        disk = L.area(shape="disk", width=2, power=60, at=(0, 0, 3),
                      target=(0, 0, 0))
        self.assertAlmostEqual(disk.area, math.pi)
        comp = A.ltc_components(ARGS[0], ARGS[1], ARGS[2], disk)
        self.assertAlmostEqual(comp["radiance"], 60 / math.pi, places=6)
        double = L.area(shape="disk", width=2, power=120, at=(0, 0, 3),
                        target=(0, 0, 0))
        a = M.shade_point(*ARGS, [disk])[0]
        b = M.shade_point(*ARGS, [double])[0]
        self.assertAlmostEqual(b / a, 2.0, places=5)

    def test_spread_angle(self):
        wide = L.area(shape="disk", width=1, spread_deg=180, at=(0, 0, 3),
                      target=(0, 0, 0), power=60)
        narrow = L.area(shape="disk", width=1, spread_deg=30, at=(0, 0, 3),
                        target=(0, 0, 0), power=60)
        edge_w = M.shade_point((2.5, 0, 0), (0, 0, 1), (0, -1, 1),
                               (0.8,) * 3, [wide])[0]
        edge_n = M.shade_point((2.5, 0, 0), (0, 0, 1), (0, -1, 1),
                               (0.8,) * 3, [narrow])[0]
        self.assertGreater(edge_w, 0)
        self.assertEqual(edge_n, 0.0)
        packed = M.pack_lights([narrow])
        self.assertAlmostEqual(packed.extra[0][0], math.cos(math.radians(15)))
        self.assertIn("ml_extra", M.GLSL_DECLARATIONS)
        self.assertIn("smoothstep(ml_extra[i].x", M.GLSL_DECLARATIONS)

    def test_ies_gobo_gl_baked(self):
        spot = L.spot(at=(0, 0, 5), target=(0, 0, 0), ies="downlight",
                      gobo="grid", cone_deg=60)
        packed = M.pack_lights([spot, L.point()])
        ies = struct.unpack(f"<{len(packed.ies_data)//4}f", packed.ies_data)
        gobo = struct.unpack(f"<{len(packed.gobo_data)//4}f",
                             packed.gobo_data)
        self.assertEqual(len(ies), 64 * 16)
        self.assertEqual(len(gobo), 512 * 32)
        self.assertAlmostEqual(ies[0], 1.0, places=5)       # nadir peak
        self.assertLess(ies[63], 0.2)                       # 180deg dim
        self.assertTrue(all(v == 1.0 for v in ies[64:128]))  # no-IES light
        tile0 = [gobo[y * 512 + x] for y in range(32) for x in range(32)]
        self.assertLess(min(tile0), 0.5)                    # grid cells dark
        self.assertIn("ashen_ies_gobo", M.GLSL_DECLARATIONS)
        self.assertIn("uniform sampler2D ml_ies", M.GLSL_DECLARATIONS)
        self.assertIn("uniform sampler2D ml_gobo", M.GLSL_DECLARATIONS)
        # CPU still exact: gobo/IES reduce off-centre irradiance
        plain = L.spot(at=(0, 0, 5), target=(0, 0, 0), cone_deg=60)
        self.assertLess(spot.irradiance_at((1.5, 0, 0))[0],
                        plain.irradiance_at((1.5, 0, 0))[0])

    def test_portal_guides_not_emits(self):
        portal = L.area(shape="disk", width=2, is_portal=True, at=(0, 0, 3),
                        target=(0, 0, 0), power=60)
        self.assertEqual(portal.irradiance_at((0, 0, 0)), (0.0, 0.0, 0.0))
        self.assertEqual(M.shade_point(*ARGS, [portal]), (0.0, 0.0, 0.0))
        self.assertEqual(M.estimate_contribution(portal, (0, 0, 0)), 0.0)
        self.assertGreater(A.portal_sampling_weight(portal, (0, 0, 0),
                                                    (0, 0, 1)), 0)
        packed = M.pack_lights([portal])
        self.assertEqual(packed.extra[0][2], 1.0)
        self.assertIn("portal: guides, no emit", M.GLSL_DECLARATIONS)
        normal = L.area(shape="disk", width=2, at=(0, 0, 3),
                        target=(0, 0, 0), power=60)
        self.assertGreater(M.shade_point(*ARGS, [normal])[0], 0)


if __name__ == "__main__":
    unittest.main()
