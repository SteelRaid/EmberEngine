"""Tests for contrib/ashen_easy/area_ltc.py (wave-6 area LTC + shadows).

Standalone like test_multilight.py: modules loaded by file path.
    python3 -m unittest contrib/ashen_easy/tests/test_area_ltc.py
Real-GL proof lives in proof/wave6_area_ltc_proof.py.
"""
import importlib.util
import math
import os
import statistics
import struct
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    # Reuse an already-loaded copy of the same file: other test modules
    # load these by path too, and a second copy breaks isinstance.
    path = os.path.abspath(os.path.join(_HERE, "..", name + ".py"))
    existing = sys.modules.get(name)
    if existing is not None and os.path.abspath(
            getattr(existing, "__file__", "")) == path:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ltc = _load("area_ltc")
ml = _load("multilight")
sa = _load("shadow_atlas")

SOFTBOX = {"type": "area", "name": "softbox", "position": (0, 0, 3),
           "target": (0, 0, 0), "width": 2.0, "height": 1.0,
           "power": 30.0, "color": (1.0, 1.0, 1.0)}
ORIGIN = (0.0, 0.0, 0.0)
UP = (0.0, 0.0, 1.0)
GREY = (0.7, 0.7, 0.7)


def shade(light=SOFTBOX, point=ORIGIN, normal=UP, view=(0, 0, 1),
          roughness=0.55, metallic=0.0, visibility=1.0):
    return ltc.ltc_shade(point, normal, view, GREY, light,
                         roughness=roughness, metallic=metallic,
                         visibility=visibility)


class PolygonIntegral(unittest.TestCase):
    def test_hemisphere_is_one(self):
        huge = [(-1e4, -1e4, 1), (1e4, -1e4, 1), (1e4, 1e4, 1),
                (-1e4, 1e4, 1)]
        self.assertAlmostEqual(ltc.polygon_integral(huge) / (2 * math.pi),
                               1.0, places=6)

    def test_below_horizon_is_zero_and_winding_free(self):
        below = [(-1, -1, -2), (1, -1, -2), (1, 1, -2), (-1, 1, -2)]
        self.assertEqual(ltc.polygon_integral(below), 0.0)
        rect = [(-1, -0.5, 3), (1, -0.5, 3), (1, 0.5, 3), (-1, 0.5, 3)]
        self.assertAlmostEqual(ltc.polygon_integral(rect),
                               ltc.polygon_integral(rect[::-1]), places=12)

    def test_diffuse_matches_quadrature(self):
        # Independent grid integral of cos(theta) over the rect solid angle.
        comp = ltc.ltc_components(ORIGIN, UP, (0, 0, 1), SOFTBOX)
        n, total = 400, 0.0
        for iy in range(n):
            y = ((iy + 0.5) / n - 0.5) * 1.0
            for ix in range(n):
                x = ((ix + 0.5) / n - 0.5) * 2.0
                d2 = x * x + y * y + 9.0
                total += (3.0 / math.sqrt(d2)) ** 2 / d2
        quad = total * (2.0 / (n * n)) / math.pi   # E/(2pi) = int cos/pi
        self.assertAlmostEqual(comp["diffuse"], quad, places=5)


class LtcShade(unittest.TestCase):
    def test_far_field_matches_old_lambertian(self):
        # Small distant light: diffuse must equal the pre-LTC formula
        # power*cos_emit/(pi d^2) * nl, so rigs keep their exposure.
        light = {**SOFTBOX, "position": (1.0, 0.5, 12.0),
                 "width": 0.4, "height": 0.3, "power": 50.0}
        comp = ltc.ltc_components(ORIGIN, UP, (0, 0, 1), light)
        d = math.sqrt(1 + 0.25 + 144)
        cos_emit = 12.0 / d            # aimed at origin
        old = 50.0 * cos_emit / (math.pi * d * d) * (12.0 / d)
        self.assertAlmostEqual(comp["radiance"] * comp["diffuse"], old,
                               delta=old * 0.01)

    def test_behind_light_plane_is_dark(self):
        behind = {**SOFTBOX, "target": (0, 0, 6)}   # shines away/up
        self.assertEqual(shade(behind), (0.0, 0.0, 0.0))
        below = shade(point=(0, 0, 5))              # receiver behind face
        self.assertEqual(below, (0.0, 0.0, 0.0))

    def test_bigger_light_same_power_spreads_not_brightens_centre(self):
        small = shade({**SOFTBOX, "width": 0.5, "height": 0.5})
        big = shade({**SOFTBOX, "width": 4.0, "height": 4.0})
        # Same total power: centre diffuse similar, edges gain a lot.
        edge_small = shade({**SOFTBOX, "width": 0.5, "height": 0.5},
                           point=(2.5, 0, 0))
        edge_big = shade({**SOFTBOX, "width": 4.0, "height": 4.0},
                         point=(2.5, 0, 0))
        # Gentler centre->edge falloff for the big light (same power,
        # so far-field totals match; shape is what changes).
        self.assertGreater(edge_big[0] / big[0],
                           edge_small[0] / small[0] * 1.3)
        self.assertLess(big[0], small[0] * 1.6)

    def test_visibility_and_range_scale(self):
        full = shade()
        half = shade(visibility=0.5)
        self.assertAlmostEqual(half[0], full[0] * 0.5, places=12)
        ranged = shade({**SOFTBOX, "range": 2.0})   # centre 3m away
        self.assertEqual(ranged, (0.0, 0.0, 0.0))

    def test_metal_specular_tinted_and_stronger(self):
        light = {**SOFTBOX, "color": (1.0, 1.0, 1.0), "power": 60.0}
        dielectric = ltc.ltc_shade(ORIGIN, UP, (0, 0, 1), (0.9, 0.3, 0.1),
                                   light, roughness=0.25, metallic=0.0)
        metal = ltc.ltc_shade(ORIGIN, UP, (0, 0, 1), (0.9, 0.3, 0.1),
                              light, roughness=0.25, metallic=1.0)
        self.assertGreater(metal[0], dielectric[0])
        self.assertGreater(metal[0] / max(metal[2], 1e-9),
                           dielectric[0] / max(dielectric[2], 1e-9))

    def test_disk_corners_area_matched(self):
        disk = {**SOFTBOX, "shape": "disk", "width": 2.0}
        corners = ltc.area_corners(disk)
        self.assertEqual(len(corners), 8)
        # Octagon area (shoelace in its plane, z=3) equals disk area.
        area = 0.0
        for i in range(8):
            x1, y1 = corners[i][0], corners[i][1]
            x2, y2 = corners[(i + 1) % 8][0], corners[(i + 1) % 8][1]
            area += x1 * y2 - x2 * y1
        self.assertAlmostEqual(abs(area) / 2, math.pi, places=9)
        self.assertGreater(shade(disk)[0], 0)

    def test_bad_light_rejected(self):
        with self.assertRaises(ValueError):
            shade({"type": "point", "position": (0, 0, 3)})
        with self.assertRaises(ValueError):
            shade({**SOFTBOX, "width": 0})


class QuadratureError(unittest.TestCase):
    """LTC vs brute-force grid integration over the light face."""

    CASES = [
        # (light overrides, point, view, roughness, metallic)
        ({}, ORIGIN, (0, 0, 1), 0.55, 0.0),
        ({}, ORIGIN, (0.6, 0, 0.8), 0.3, 0.0),
        ({"position": (1.5, 0, 2.5), "width": 2, "height": 2},
         ORIGIN, (0.6, 0, 0.8), 0.55, 1.0),
        ({"position": (-2, 0, 2), "width": 3, "height": 1},
         ORIGIN, (0.94, 0, 0.34), 0.15, 1.0),
        ({"position": (0, 0, 1.2), "width": 4, "height": 4},
         ORIGIN, (0, 0, 1), 0.8, 0.0),
        ({"position": (2.5, 0, 1.0), "width": 1.5, "height": 1.5},
         ORIGIN, (0.94, 0, 0.34), 0.3, 0.0),
        ({"position": (0, 0, 5), "width": 1, "height": 1},
         ORIGIN, (0, 0, 1), 0.1, 1.0),
        ({"position": (0.5, -1, 2), "width": 0.4, "height": 3},
         (0.3, 0.2, 0), (0.3, -0.4, 0.87), 0.25, 1.0),
        ({}, (1.0, 0.5, 0), (0, 0, 1), 0.4, 0.0),
        ({"shape": "disk", "width": 2.0}, ORIGIN, (0.6, 0, 0.8), 0.35, 0.0),
    ]

    def test_ltc_vs_quadrature(self):
        errors = []
        for overrides, point, view, rough, metal in self.CASES:
            light = {**SOFTBOX, **overrides}
            view = tuple(v / math.sqrt(sum(c * c for c in view))
                         for v in view)
            got = ltc.ltc_shade(point, UP, view, GREY, light,
                                roughness=rough, metallic=metal)
            truth = ltc.rect_quadrature(point, UP, view, GREY, light,
                                        roughness=rough, metallic=metal,
                                        grid=140)
            for k in range(3):
                if truth[k] > 0.01:
                    errors.append(abs(got[k] - truth[k]) / truth[k])
        self.assertGreater(len(errors), 10)
        self.assertLess(statistics.median(errors), 0.12,
                        f"median LTC rel err {statistics.median(errors):.3f}")
        self.assertLess(max(errors), 0.45,
                        f"max LTC rel err {max(errors):.3f}")


class Table(unittest.TestCase):
    def test_lookup_grid_points_and_bounds(self):
        # roughness min / cos_view 1 is table[0][0]
        self.assertEqual(ltc.ltc_lookup(ltc.ROUGH_MIN, 1.0),
                         tuple(ltc._TABLE[0][0]))
        for rough in (0.0, 0.05, 0.3, 1.0, 2.0):
            for cosv in (0.0, 0.02, 0.5, 1.0):
                a, b, c, d, amp_a, amp_c = ltc.ltc_lookup(rough, cosv)
                self.assertTrue(all(math.isfinite(v)
                                    for v in (a, b, c, d, amp_a, amp_c)))
                self.assertGreater(a, 0)
                self.assertGreater(c, 0)
                self.assertGreaterEqual(amp_a, amp_c)
                self.assertGreaterEqual(amp_c, 0)

    def test_texture_bytes(self):
        mat, amp = ltc.ltc_texture_bytes()
        self.assertEqual(len(mat), 16 * 16 * 4 * 4)
        self.assertEqual(len(amp), 16 * 16 * 4 * 4)
        first = struct.unpack("<4f", mat[:16])
        self.assertEqual(first, tuple(
            struct.unpack("<f", struct.pack("<f", v))[0]
            for v in ltc._TABLE[0][0][:4]))


class Visibility(unittest.TestCase):
    LIGHT = {**SOFTBOX, "position": (0, 0, 4), "width": 2.0,
             "height": 2.0, "power": 80.0}
    BALL = [{"sphere": ((0, 0, 1.0), 0.7)}]

    def vis(self, x, light=None, occluders=None):
        return ltc.area_visibility((x, 0, 0), UP, light or self.LIGHT,
                                   self.BALL if occluders is None
                                   else occluders, samples=24)

    def test_umbra_penumbra_lit(self):
        self.assertEqual(self.vis(0.0), 0.0)          # full umbra
        self.assertEqual(self.vis(4.0), 1.0)          # fully lit
        pen = [self.vis(x) for x in (0.8, 1.0, 1.2, 1.4)]
        self.assertTrue(all(0.0 < v < 1.0 for v in pen), pen)
        self.assertEqual(pen, sorted(pen))            # monotonic edge

    def test_bigger_light_wider_penumbra(self):
        # Same receiver offset in the penumbra: bigger light -> closer
        # to half-lit (wider, softer edge); smaller -> more extreme.
        small = self.vis(1.3, {**self.LIGHT, "width": 0.4, "height": 0.4})
        big = self.vis(1.3, {**self.LIGHT, "width": 4.0, "height": 4.0})
        self.assertLess(abs(big - 0.5), abs(small - 0.5))

    def test_occluder_near_receiver_hardens(self):
        # Ball dropped toward the ground: shadow edge sharpens.
        high = self.vis(1.3)
        low = self.vis(1.3, occluders=[{"sphere": ((0, 0, 0.75), 0.7)}])
        self.assertLess(abs(low - round(low)), abs(high - round(high)))

    def test_box_occluder_and_no_occluder(self):
        self.assertEqual(self.vis(0.0, occluders=[]), 1.0)
        box = [{"box": ((-1, -1, 0.5), (1, 1, 1.5))}]
        self.assertEqual(self.vis(0.0, occluders=box), 0.0)
        with self.assertRaises(ValueError):
            self.vis(0.0, occluders=[{"cone": 1}])


class PcssMath(unittest.TestCase):
    def test_contact_zero_and_monotonic(self):
        r = ltc.pcss_radius_texels
        self.assertEqual(r(1.0, 3.0, 3.0, 512, 1.732), 0.0)   # contact
        self.assertGreater(r(2.0, 2.0, 4.0, 512, 1.732),
                           r(0.5, 2.0, 4.0, 512, 1.732))       # light size
        self.assertGreater(r(1.0, 2.0, 6.0, 512, 1.732),
                           r(1.0, 2.0, 3.0, 512, 1.732))       # separation
        self.assertGreater(r(1.0, 2.0, 4.0, 1024, 1.732),
                           r(1.0, 2.0, 4.0, 512, 1.732))       # tile size

    def test_linear_depth_round_trip(self):
        near, far = 0.1, 20.0
        for dist in (0.5, 2.0, 10.0):
            # OpenGL perspective depth for a view distance
            z = (far * (dist - near)) / (dist * (far - near))
            self.assertAlmostEqual(ltc.linear_depth(z, near, far), dist,
                                   places=6)


class Integration(unittest.TestCase):
    def test_normalize_pack_corners(self):
        norm = ml.normalize_lights([SOFTBOX])[0]
        self.assertEqual(len(norm["corners"]), 4)
        self.assertAlmostEqual(norm["area_m2"], 2.0)
        packed = ml.pack_lights([SOFTBOX])
        self.assertEqual(len(packed.area_pts), 128)
        self.assertEqual(packed.area_pts[0][:3], (-1.0, -0.5, 3.0))
        self.assertEqual(packed.area_pts[4], packed.area_pts[3])  # repeat
        # re-normalizing keeps corners (round-trip)
        self.assertEqual(ml.normalize_lights([norm])[0]["corners"],
                         norm["corners"])

    def test_shade_point_area_is_ltc(self):
        got = ml.shade_point(ORIGIN, UP, (0, 0, 1), GREY, [SOFTBOX],
                             roughness=0.4, metallic=0.2)
        want = ltc.ltc_shade(ORIGIN, UP, (0, 0, 1), GREY, SOFTBOX,
                             roughness=0.4, metallic=0.2)
        for k in range(3):
            self.assertAlmostEqual(got[k], want[k], places=12)
        shadowed = ml.shade_point(ORIGIN, UP, (0, 0, 1), GREY, [SOFTBOX],
                                  visibility=[0.0])
        self.assertEqual(shadowed, (0.0, 0.0, 0.0))

    def test_glsl_has_ltc_and_pcss(self):
        for token in ("ml_area_pts[128]", "ml_ltc_mat", "ml_ltc_amp",
                      "ashen_ltc_integral", "ASHEN_POISSON",
                      "ashen_linear_depth"):
            self.assertIn(token, ml.GLSL_DECLARATIONS)

    def test_atlas_area_tile_and_overflow(self):
        plan = sa.plan_atlas([SOFTBOX])
        self.assertEqual(plan.base, (0,))
        self.assertEqual(len(plan.tiles), 1)
        many = [{**SOFTBOX, "name": f"a{i}"} for i in range(17)]
        plan = sa.plan_atlas(many)
        self.assertEqual(len(plan.tiles), 16)
        self.assertEqual(plan.dropped, ("a16",))
        opt_out = sa.plan_atlas([{**SOFTBOX, "cast_shadow": False}])
        self.assertEqual(opt_out.base, (-1,))

    def test_area_matrix_covers_receivers(self):
        norm = ml.normalize_lights([SOFTBOX])[0]
        entries = sa.light_matrices(norm, ((-3, -3, 0), (3, 3, 1)))
        self.assertEqual(len(entries), 1)
        _face, matrix, near, far = entries[0]
        clip = sa.transform_point(matrix, (0, 0, 0))
        uvw = tuple(c / clip[3] * 0.5 + 0.5 for c in clip[:3])
        self.assertAlmostEqual(uvw[0], 0.5, places=5)
        self.assertAlmostEqual(uvw[1], 0.5, places=5)
        self.assertTrue(0 < uvw[2] < 1)
        self.assertLess(near, far)


if __name__ == "__main__":
    unittest.main(verbosity=2)
