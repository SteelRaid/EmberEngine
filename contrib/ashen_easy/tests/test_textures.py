"""Tests for contrib/ashen_easy/textures.py. Run: python -m pytest this file,
or plain: python this file (unittest)."""
import math
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from textures import (Sampler, Texture, TextureError, UVTransform, brick,
                      checker, color_space_for_role, gradient,
                      linear_to_srgb, load_texture, load_texture_bytes, noise,
                      parse_color, procedural, solid, srgb_to_linear, texture)


def png_bytes(w, h, rows, ctype=2, depth=8, palette=None, trns=None, filt=0):
    """Hand-build a PNG (rows = raw scanline bytes without filter byte)."""
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))
    raw = b""
    prev = bytes(len(rows[0]))
    for row in rows:  # apply the requested filter so decoder must undo it
        bpp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype] * (depth // 8)
        enc = bytearray(len(row))
        for i, v in enumerate(row):
            a = row[i - bpp] if i >= bpp else 0
            b, c = prev[i], prev[i - bpp] if i >= bpp else 0
            pred = {0: 0, 1: a, 2: b, 3: (a + b) // 2}.get(filt)
            if filt == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
            enc[i] = (v - pred) & 255
        raw += bytes([filt]) + bytes(enc)
        prev = row
    out = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
    if palette:
        out += chunk(b"PLTE", b"".join(bytes(p) for p in palette))
    if trns:
        out += chunk(b"tRNS", trns)
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class TestColorAndParams(unittest.TestCase):
    def test_parse_color_forms(self):
        self.assertEqual(parse_color("#ff8000"), (255, 128, 0))
        self.assertEqual(parse_color("#f80"), (255, 136, 0))
        self.assertEqual(parse_color("red"), (255, 0, 0))
        self.assertEqual(parse_color((1.0, 0.5, 0.0)), (255, 128, 0))
        self.assertEqual(parse_color((255, 128, 0)), (255, 128, 0))
        self.assertEqual(parse_color((1, 1, 1)), (1, 1, 1))  # ints: 0..255
        self.assertEqual(parse_color("#ff8000", 4), (255, 128, 0, 255))
        self.assertEqual(parse_color("#ffffff", 1), (255,))
        with self.assertRaises(TextureError):
            parse_color("not-a-colour")

    def test_srgb_linear_roundtrip_and_known_value(self):
        self.assertAlmostEqual(srgb_to_linear(0.5), 0.2140, places=3)
        self.assertAlmostEqual(srgb_to_linear(1.0), 1.0)
        for v in (0.0, 0.02, 0.25, 0.75, 1.0):
            self.assertAlmostEqual(linear_to_srgb(srgb_to_linear(v)), v, places=6)
        self.assertEqual(len(srgb_to_linear((0.5, 0.5, 0.5))), 3)

    def test_role_color_spaces(self):
        self.assertEqual(color_space_for_role("albedo"), "srgb")
        self.assertEqual(color_space_for_role("emissive"), "srgb")
        for role in ("roughness", "metallic", "normal", "ao", "height"):
            self.assertEqual(color_space_for_role(role), "non-color")
        with self.assertRaises(TextureError):
            color_space_for_role("sparkle")

    def test_sampler_aliases_and_validation(self):
        s = Sampler.make(wrap="tile", filter="bilinear", anisotropy=8)
        self.assertEqual((s.wrap_u, s.wrap_v, s.filter), ("repeat", "repeat", "linear"))
        self.assertEqual(Sampler.make(wrap_u="clamp_to_edge").wrap_u, "clamp")
        self.assertEqual(Sampler.make(wrap="mirror").wrap_v, "mirrored")
        with self.assertRaises(TextureError):
            Sampler.make(wrap="bounce")
        with self.assertRaises(TextureError):
            Sampler.make(anisotropy=64)

    def test_uv_transform_math_and_matrix(self):
        uv = UVTransform(scale=(4, 2), offset=(0.25, 0))
        self.assertEqual(uv.apply(0.5, 0.5), (0.75, 0.5))   # centre + offset
        self.assertEqual(uv.apply(0.75, 0.5), (1.75, 0.5))  # tiled 4x in u
        rot = UVTransform(rotation=90)
        u, v = rot.apply(1.0, 0.5)
        self.assertAlmostEqual(u, 0.5, places=6)
        self.assertAlmostEqual(v, 1.0, places=6)
        m = UVTransform(scale=(2, 3), offset=(0.1, -0.2), rotation=30).matrix()
        u0, v0 = 0.3, 0.8
        expect = UVTransform(scale=(2, 3), offset=(0.1, -0.2),
                             rotation=30).apply(u0, v0)
        got = (m[0][0] * u0 + m[0][1] * v0 + m[0][2],
               m[1][0] * u0 + m[1][1] * v0 + m[1][2])
        self.assertAlmostEqual(got[0], expect[0], places=9)
        self.assertAlmostEqual(got[1], expect[1], places=9)
        with self.assertRaises(TextureError):
            UVTransform(scale=0)


class TestSampling(unittest.TestCase):
    def setUp(self):
        # 2x2: top row red/green, bottom row blue/white (row 0 = top)
        self.tex = Texture.from_pixels(
            [[(255, 0, 0), (0, 255, 0)], [(0, 0, 255), (255, 255, 255)]],
            sampler=Sampler.make(filter="nearest"))

    def test_uv_origin_v_up(self):
        self.assertEqual(self.tex.sample(0.25, 0.75), (1.0, 0.0, 0.0))  # top-left
        self.assertEqual(self.tex.sample(0.25, 0.25), (0.0, 0.0, 1.0))  # bottom-left
        self.assertEqual(self.tex.sample(0.75, 0.25), (1.0, 1.0, 1.0))

    def test_wrap_modes(self):
        self.assertEqual(self.tex.sample(1.25, 0.75), (1.0, 0.0, 0.0))   # repeat
        self.assertEqual(self.tex.sample(-0.75, 0.75), (1.0, 0.0, 0.0))  # repeat neg
        clamped = self.tex.with_params(wrap="clamp")
        self.assertEqual(clamped.sample(5.0, 0.75), (0.0, 1.0, 0.0))
        self.assertEqual(clamped.sample(-5.0, 0.75), (1.0, 0.0, 0.0))
        mirrored = self.tex.with_params(wrap="mirrored")
        self.assertEqual(mirrored.sample(1.25, 0.75), (0.0, 1.0, 0.0))
        self.assertEqual(mirrored.sample(2.25, 0.75), (1.0, 0.0, 0.0))

    def test_bilinear_midpoint(self):
        tex = self.tex.with_params(filter="linear")
        mid = tex.sample(0.5, 0.5)
        for c in mid:
            self.assertAlmostEqual(c, 0.5, places=6)

    def test_tiling_applies_in_sample(self):
        tiled = checker(size=64, squares=2).with_params(tiling=(2, 2))
        plain = checker(size=64, squares=2)
        # tiling (2,2): the pattern repeats every 0.5 in u and v
        self.assertEqual(tiled.sample(0.125, 0.875), tiled.sample(0.625, 0.875))
        self.assertNotEqual(plain.sample(0.125, 0.875),
                            plain.sample(0.625, 0.875))

    def test_sample_linear_only_decodes_srgb(self):
        gray = solid("#808080", size=4)
        self.assertAlmostEqual(gray.sample_linear(0.5, 0.5)[0],
                               srgb_to_linear(128 / 255), places=6)
        data = solid("#808080", size=4, role="roughness")
        self.assertEqual(data.color_space, "non-color")
        self.assertAlmostEqual(data.sample_linear(0.5, 0.5)[0], 128 / 255, places=6)

    def test_average_and_material_color(self):
        self.assertEqual(solid("#ff8000", size=8).material_color(), "#ff8000")
        avg = checker(size=64, squares=2, color1="#000000",
                      color2="#ffffff").average_color()
        self.assertAlmostEqual(avg[0], 0.5, places=2)


class TestProcedural(unittest.TestCase):
    def test_checker_pattern(self):
        tex = checker(size=64, squares=2, color1="#000000", color2="#ffffff")
        self.assertEqual(tex.pixel(0, 0), (0, 0, 0))
        self.assertEqual(tex.pixel(63, 0), (255, 255, 255))
        self.assertEqual(tex.pixel(0, 63), (255, 255, 255))
        self.assertEqual(tex.pixel(63, 63), (0, 0, 0))
        rect = checker(size=(64, 32), squares=(4, 2))
        self.assertEqual(rect.size, (64, 32))

    def test_gradient_directions_and_stops(self):
        g = gradient(size=101, color1="#000000", color2="#ffffff")
        self.assertLess(g.pixel(0, 0)[0], 5)
        self.assertGreater(g.pixel(100, 0)[0], 250)
        self.assertAlmostEqual(g.pixel(50, 0)[0], 128, delta=2)
        up = gradient(size=101, color1="#000000", color2="#ffffff",
                      direction="bottom_to_top")
        self.assertGreater(up.pixel(0, 0)[0], 250)    # top row = color2
        self.assertLess(up.pixel(0, 100)[0], 5)       # bottom row = color1
        stops = gradient(size=101, stops=[(0, "#000000"), (0.5, "#ff0000"),
                                          (1, "#ffffff")])
        self.assertEqual(stops.pixel(50, 0), (255, 0, 0))
        radial = gradient(size=101, color1="#000000", color2="#ffffff",
                          direction="radial")
        self.assertLess(radial.pixel(50, 50)[0], 5)
        self.assertGreater(radial.pixel(0, 0)[0], 250)
        with self.assertRaises(TextureError):
            gradient(direction="diagonal-ish")

    def test_noise_deterministic_seeded_and_ranged(self):
        a, b = noise(size=64, seed=7), noise(size=64, seed=7)
        c = noise(size=64, seed=8)
        self.assertEqual(a.data, b.data)
        self.assertNotEqual(a.data, c.data)
        vals = a.data[0::3]
        self.assertLess(min(vals), 40)      # fBm normalised across the ramp
        self.assertGreater(max(vals), 215)
        coloured = noise(size=32, color1="#ff0000", color2="#0000ff")
        self.assertTrue(all(p[1] == 0 for p in
                            (coloured.pixel(x, 0) for x in range(32))))
        with self.assertRaises(TextureError):
            noise(tileable=True, scale=2.5)

    def test_noise_tileable_edges_match(self):
        # Tileable => pattern continues across the seam: the step from the
        # last column to the first (wrapped) is no bigger than inner steps.
        tex = noise(size=128, scale=4, seed=3, tileable=True)
        row = [tex.pixel(x, 64)[0] for x in range(128)]
        seam = abs(row[0] - row[-1])
        inner = max(abs(row[i + 1] - row[i]) for i in range(127))
        self.assertLessEqual(seam, inner + 2)

    def test_brick_mortar_offset_and_variation(self):
        tex = brick(size=(256, 128), rows=4, cols=2, color="#b5654a",
                    mortar="#d8d0c4", mortar_width=0.1, variation=0)
        self.assertEqual(tex.pixel(10, 0), (216, 208, 196))     # mortar row
        self.assertEqual(tex.pixel(64, 16), (181, 101, 74))     # brick centre
        self.assertEqual(tex.pixel(0, 16), (216, 208, 196))     # vertical joint
        # second course is offset half a brick: joint moves to x=64 area
        self.assertEqual(tex.pixel(64, 48), (216, 208, 196))
        varied = brick(size=(256, 128), rows=4, cols=2, variation=0.3, seed=5)
        self.assertEqual(varied.data, brick(size=(256, 128), rows=4, cols=2,
                                            variation=0.3, seed=5).data)
        self.assertNotEqual(varied.data, tex.data)
        with self.assertRaises(TextureError):
            brick(rows=0)

    def test_procedural_dispatch_and_solid(self):
        self.assertEqual(procedural("checker", size=16).source,
                         "procedural:checker")
        self.assertEqual(solid("red").size, (1, 1))
        self.assertEqual(solid("red").sample(9.9, -3.3), (1.0, 0.0, 0.0))
        with self.assertRaises(TextureError):
            procedural("not_a_procedural_xyz")


class TestLoaders(unittest.TestCase):
    def test_png_rgb_all_filters(self):
        rows = [bytes([255, 0, 0, 0, 255, 0]), bytes([0, 0, 255, 255, 255, 255])]
        for filt in range(5):
            tex = load_texture_bytes(png_bytes(2, 2, rows, filt=filt))
            self.assertEqual(tex.pixel(0, 0), (255, 0, 0), f"filter {filt}")
            self.assertEqual(tex.pixel(1, 1), (255, 255, 255), f"filter {filt}")
            self.assertEqual(tex.format, "png")

    def test_png_rgba_gray_palette_16bit(self):
        rgba = load_texture_bytes(png_bytes(1, 1, [bytes([10, 20, 30, 40])],
                                            ctype=6))
        self.assertEqual((rgba.channels, rgba.pixel(0, 0)), (4, (10, 20, 30, 40)))
        gray = load_texture_bytes(png_bytes(2, 1, [bytes([0, 200])], ctype=0))
        self.assertEqual((gray.channels, gray.pixel(1, 0)), (1, (200,)))
        pal = load_texture_bytes(png_bytes(
            2, 1, [bytes([0, 1])], ctype=3,
            palette=[(255, 0, 0), (0, 0, 255)], trns=bytes([128])))
        self.assertEqual(pal.pixel(0, 0), (255, 0, 0, 128))
        self.assertEqual(pal.pixel(1, 0), (0, 0, 255, 255))
        deep = load_texture_bytes(png_bytes(
            1, 1, [struct.pack(">HHH", 0xFF00, 0x8000, 0x0000)], depth=16))
        self.assertEqual(deep.pixel(0, 0), (255, 128, 0))

    def test_png_save_load_roundtrip_and_params(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "wall.png")
            brick(size=(64, 32)).save(path)
            tex = load_texture(path, role="roughness", tiling=(4, 4),
                               wrap="mirrored", filter="nearest", anisotropy=4)
            self.assertEqual(tex.size, (64, 32))
            self.assertEqual(tex.color_space, "non-color")  # from role
            self.assertEqual(tex.uv_transform.scale, (4.0, 4.0))
            self.assertEqual(tex.sampler.wrap_u, "mirrored")
            self.assertEqual(tex.name, "wall")
            self.assertEqual(tex.data, brick(size=(64, 32)).data)
            self.assertEqual(texture(path).size, (64, 32))  # alias
        with self.assertRaises(TextureError):
            load_texture("/nonexistent/nope.png")

    def test_ppm_pgm_binary_and_ascii(self):
        ppm = load_texture_bytes(b"P6\n# comment\n2 1\n255\n"
                                 + bytes([255, 0, 0, 0, 255, 0]))
        self.assertEqual(ppm.pixel(1, 0), (0, 255, 0))
        pgm = load_texture_bytes(b"P2\n2 1\n15\n0 15\n")
        self.assertEqual(pgm.pixel(1, 0), (255,))
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "x.ppm")
            checker(size=16).save(p)
            self.assertEqual(load_texture(p).data, checker(size=16).data)

    def test_bmp_24bit_bottom_up(self):
        w, h = 2, 2
        row = bytes([255, 0, 0, 255, 255, 255, 0, 0])   # BGR blue, white + pad
        top = bytes([0, 0, 255, 0, 255, 0, 0, 0])       # BGR red, green + pad
        pixels = row + top                              # stored bottom first
        header = (b"BM" + struct.pack("<IHHI", 54 + len(pixels), 0, 0, 54)
                  + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0,
                                len(pixels), 2835, 2835, 0, 0))
        tex = load_texture_bytes(header + pixels)
        self.assertEqual(tex.pixel(0, 0), (255, 0, 0))
        self.assertEqual(tex.pixel(0, 1), (0, 0, 255))

    def test_tga_rle_and_origin(self):
        # 2x1, 24-bit RLE, bottom-left origin: one packet of 2 red pixels
        data = (bytes([0, 0, 10]) + b"\x00" * 9 + struct.pack("<HH", 2, 1)
                + bytes([24, 0]) + bytes([0x81, 0, 0, 255]))  # BGR red
        tex = load_texture_bytes(data, format="tga")
        self.assertEqual(tex.pixel(0, 0), (255, 0, 0))
        self.assertEqual(tex.pixel(1, 0), (255, 0, 0))

    def test_loader_options_flip_channels_resize_space(self):
        rows = [bytes([255, 0, 0]), bytes([0, 0, 255])]  # red over blue, 1x2
        data = png_bytes(1, 2, rows)
        self.assertEqual(load_texture_bytes(data).pixel(0, 0), (255, 0, 0))
        self.assertEqual(load_texture_bytes(data, flip_y=True).pixel(0, 0),
                         (0, 0, 255))
        self.assertEqual(load_texture_bytes(data, channels=4).pixel(0, 0),
                         (255, 0, 0, 255))
        self.assertEqual(load_texture_bytes(data, resize=(4, 4)).size, (4, 4))
        self.assertEqual(load_texture_bytes(
            data, color_space="linear").color_space, "linear")
        with self.assertRaises(TextureError):
            load_texture_bytes(b"not an image at all........")
        with self.assertRaises(TextureError):  # uv_transform + tiling clash
            load_texture_bytes(data, uv_transform=UVTransform(), tiling=(2, 2))

    def test_jpeg_via_pillow_if_present(self):
        try:
            import io
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, "JPEG")
        tex = load_texture_bytes(buf.getvalue())
        self.assertEqual(tex.size, (8, 8))
        self.assertGreater(tex.pixel(4, 4)[0], 150)


class TestTransforms(unittest.TestCase):
    def test_flip_resize_mips(self):
        tex = Texture.from_pixels([[(255, 0, 0), (0, 255, 0)],
                                   [(0, 0, 255), (255, 255, 255)]])
        self.assertEqual(tex.flip_y().pixel(0, 0), (0, 0, 255))
        self.assertEqual(tex.flip_x().pixel(0, 0), (0, 255, 0))
        big = checker(size=64, squares=2).resize((16, 16), filter="nearest")
        self.assertEqual(big.pixel(0, 0), checker(size=64, squares=2).pixel(0, 0))
        levels = checker(size=64, squares=8).mip_levels()
        self.assertEqual([t.width for t in levels], [64, 32, 16, 8, 4, 2, 1])
        self.assertAlmostEqual(levels[-1].pixel(0, 0)[0], 134, delta=12)

    def test_convert_channels_and_space(self):
        rgba = solid((255, 0, 0, 128), size=4, channels=4)
        self.assertEqual(rgba.convert_channels(3).pixel(0, 0), (255, 0, 0))
        self.assertEqual(rgba.grayscale().pixel(0, 0), (54,))  # 0.2126*255
        dark = Texture.from_pixels([[(1, 1, 1)]])
        self.assertEqual(dark.grayscale().pixel(0, 0), (1,))    # not 255!
        lin = solid("#808080", size=4).convert_color_space("linear")
        self.assertEqual(lin.color_space, "linear")
        self.assertAlmostEqual(lin.pixel(0, 0)[0],
                               round(srgb_to_linear(128 / 255) * 255), delta=1)
        back = lin.convert_color_space("srgb")
        self.assertAlmostEqual(back.pixel(0, 0)[0], 128, delta=1)
        alpha = solid((128, 128, 128, 77), size=2, channels=4)
        self.assertEqual(alpha.convert_color_space("linear").pixel(0, 0)[3], 77)

    def test_with_params_and_to_dict(self):
        tex = checker(size=32).with_params(tiling=(3, 3), wrap="clamp",
                                           rotation=45)
        d = tex.to_dict()
        self.assertEqual(d["uv_transform"]["scale"], (3.0, 3.0))
        self.assertEqual(d["sampler"]["wrap_u"], "clamp")
        self.assertEqual(d["color_space"], "srgb")
        self.assertEqual(len(d["uv_transform"]["matrix"]), 3)

    def test_numpy_roundtrip_if_present(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        tex = checker(size=16, squares=2)
        arr = tex.to_numpy()
        self.assertEqual(arr.shape, (16, 16, 3))
        self.assertEqual(Texture.from_numpy(arr).data, tex.data)
        floats = Texture.from_numpy(np.full((4, 4), 0.5, dtype=float))
        self.assertEqual(floats.pixel(0, 0), (128,))

    def test_validation_errors(self):
        with self.assertRaises(TextureError):
            Texture(2, 2, b"\x00" * 5, channels=3)     # wrong data length
        with self.assertRaises(TextureError):
            checker(size=0)
        with self.assertRaises(TextureError):
            checker(channels=2)
        with self.assertRaises(TextureError):
            solid("#fff").save("/tmp/x.jpg")
        with self.assertRaises(TextureError):
            solid("#fff").pixel(5, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
