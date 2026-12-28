"""Wave17 breadth1 isolated rows: color / UV / routes (12 rows).

One test per CHECKLIST-FINAL API+TEST-no-proof row claimed by
proof_wave17_breadth1_isolated.py; none flipped in wave13/14/16.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashen_easy.curves import curve_through, route  # noqa: E402
from ashen_easy.materials import (  # noqa: E402
    hex_to_rgb, material, mix_colors, parse_color, shade, tint)
from ashen_easy.textures import Texture, UVTransform  # noqa: E402


def marker_texture(size=64):
    data = bytearray()
    for y in range(size):
        for x in range(size):
            if x < 10 and y < 10:
                data += bytes((255, 255, 255))
            elif x >= size - 10 and y >= size - 10:
                data += bytes((255, 40, 40))
            else:
                data += bytes((x * 255 // (size - 1),
                               y * 255 // (size - 1), 140))
    return Texture(size, size, bytes(data))


class TestWave17Color(unittest.TestCase):
    def test_01_parse_color_forms(self):
        self.assertEqual(parse_color("#ABC"), "#aabbcc")
        self.assertEqual(parse_color("FF9933"), "#ff9933")
        self.assertEqual(parse_color("saffron"), "#ff9933")
        self.assertEqual(parse_color((255, 128, 0)), "#ff8000")
        self.assertEqual(parse_color((1.0, 0.5, 0.0)), "#ff8000")
        for bad in ("#12345", "#gggggg", (1, 2), (300, 0, 0), 42):
            with self.assertRaises(ValueError):
                parse_color(bad)

    def test_02_mix_colors(self):
        ramp = [mix_colors("#000000", "#ffffff", t)
                for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        self.assertEqual(ramp, ["#000000", "#404040", "#808080",
                                "#bfbfbf", "#ffffff"])
        self.assertEqual(mix_colors("#ff0000", "#0000ff", 0.5), "#800080")

    def test_03_tint_and_shade(self):
        base = "#0ca678"
        self.assertEqual(tint(base, 0.0), base)
        self.assertEqual(shade(base, 0.0), base)
        self.assertEqual(tint(base, 1.0), "#ffffff")
        self.assertEqual(shade(base, 1.0), "#000000")
        lum = lambda c: sum(hex_to_rgb(c))  # noqa: E731
        self.assertLess(lum(base), lum(tint(base, 0.5)))
        self.assertGreater(lum(base), lum(shade(base, 0.5)))

    def test_04_recolour_override(self):
        recol = material("plastic", "#ff006e", roughness=0.1)
        self.assertEqual((recol.color, recol.roughness), ("#ff006e", 0.1))
        self.assertEqual(material("plastic").color, "#3a86ff")  # untouched
        gold = material("gold", roughness=0.15)
        self.assertEqual(gold.color, material("gold").color)
        self.assertEqual(gold.roughness, 0.15)
        with self.assertRaises(ValueError):
            material("gold", roughness=1.5)
        with self.assertRaises(ValueError):
            material("gold", shininess=0.5)


class TestWave17UV(unittest.TestCase):
    def test_05_uv_scale_offset_rotation(self):
        uv = UVTransform(scale=(4, 2), offset=(0.25, 0))
        self.assertEqual(uv.apply(0.5, 0.5), (0.75, 0.5))
        self.assertEqual(uv.apply(0.75, 0.5), (1.75, 0.5))
        u, v = UVTransform(rotation=90).apply(1.0, 0.5)
        self.assertAlmostEqual(u, 0.5, places=9)
        self.assertAlmostEqual(v, 1.0, places=9)
        tex = marker_texture()
        plain = [tex.sample(i / 16, j / 16) for i in range(16)
                 for j in range(16)]
        tiled = tex.with_params(tiling=(2, 2), offset=(0.25, 0))
        moved = [tiled.sample(i / 16, j / 16) for i in range(16)
                 for j in range(16)]
        self.assertNotEqual(plain, moved)

    def test_06_uv_matrix(self):
        t = UVTransform(scale=(2, 3), offset=(0.1, -0.2), rotation=30)
        mat = t.matrix()
        for i in range(6):
            for j in range(6):
                u, v = i / 5, j / 5
                got = (mat[0][0] * u + mat[0][1] * v + mat[0][2],
                       mat[1][0] * u + mat[1][1] * v + mat[1][2])
                self.assertAlmostEqual(math.dist(got, t.apply(u, v)), 0.0,
                                       places=9)

    def test_07_flip_x_flip_y(self):
        tex = marker_texture()
        self.assertEqual(tex.pixel(0, 0), (255, 255, 255))
        self.assertEqual(tex.flip_x().pixel(63, 0), (255, 255, 255))
        self.assertEqual(tex.flip_x().pixel(0, 63), (255, 40, 40))
        self.assertEqual(tex.flip_y().pixel(0, 63), (255, 255, 255))
        self.assertEqual(tex.flip_y().pixel(63, 0), (255, 40, 40))
        self.assertEqual(
            tex.flip_x().flip_y().flip_x().flip_y().data, tex.data)

    def test_08_resize_texture(self):
        tex = marker_texture()
        small = tex.resize((16, 16), filter="nearest")
        wide = tex.resize((128, 32), filter="linear")
        self.assertEqual(small.size, (16, 16))
        self.assertEqual(wide.size, (128, 32))
        self.assertEqual(small.pixel(0, 0), (255, 255, 255))
        mean = lambda t: tuple(  # noqa: E731
            sum(t.data[c::3]) / (t.width * t.height) for c in range(3))
        for a, b in zip(mean(tex), mean(wide)):
            self.assertLess(abs(a - b), 6)


class TestWave17Routes(unittest.TestCase):
    def test_09_curve_through_waypoints(self):
        wps = [(0, 0, 0), (4, 3, 1), (8, 0, 2), (12, 3, 0)]
        curves = curve_through(wps)
        self.assertEqual(len(curves), 3)
        for curve, wp in zip(curves, wps):
            self.assertEqual(curve.start, tuple(float(v) for v in wp))
        self.assertEqual(curves[-1].end, (12.0, 3.0, 0.0))
        for a, b in zip(curves, curves[1:]):
            self.assertEqual(math.dist(a.end, b.start), 0.0)

    def test_10_closed_loop_route(self):
        loop = curve_through([(0, 0), (4, 0), (4, 4), (0, 4)], closed=True)
        self.assertEqual(len(loop), 4)
        self.assertEqual(loop[-1].end, (0.0, 0.0, 0.0))
        self.assertEqual(loop[-1].end, loop[0].start)

    def test_11_route_length_point_at(self):
        r = route([(0, 0), (3, 4)])
        self.assertAlmostEqual(r.length, 5.0, places=9)
        self.assertEqual(r.point_at(0), (0.0, 0.0, 0.0))
        self.assertEqual(r.point_at(2.5), (1.5, 2.0, 0.0))
        self.assertEqual(r.point_at(99), (3.0, 4.0, 0.0))  # clamped
        self.assertAlmostEqual(r.segments()[0]["yaw_degrees"],
                               math.degrees(math.atan2(4, 3)), places=9)

    def test_12_climbing_pitch(self):
        climb = route([(0, 0, 0), (0, 0, 5), (5, 0, 5)])
        segs = climb.segments()
        self.assertAlmostEqual(segs[0]["pitch_degrees"], 90.0, places=9)
        self.assertAlmostEqual(segs[1]["pitch_degrees"], 0.0, places=9)
        self.assertAlmostEqual(segs[1]["yaw_degrees"], 0.0, places=9)
        self.assertGreater(climb.direction_at(0)[2], 0.999999)
        self.assertGreater(climb.direction_at(7.5)[0], 0.999999)


if __name__ == "__main__":
    unittest.main()
