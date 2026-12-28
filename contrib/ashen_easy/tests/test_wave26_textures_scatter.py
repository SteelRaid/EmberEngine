"""Wave26 AREA5+6 remaining frozen rows (10): TGA rle origin, JPEG via
pillow, two-color mix, Texture edit ops x6, instance errors explain.
Run: python3 -m unittest tests.test_wave26_textures_scatter (from ashen_easy/)
"""
import io, json, os, struct, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from ashen_easy.textures import (Texture, TextureError, checker, gradient,
    load_texture_bytes, procedural, solid, two_color_mix)
from ashen_easy.scatter import (Instance, InstanceSet, ScatterError,
    instance_on_points, scatter_points, scatter_preset)

TREE = [{"shape": "cone", "radius": 0.8, "height": 2.4, "color": "green"}]

def tga_rle(descriptor):
    # 4x2 24-bit RLE: packet1 = 4 blue (BGR), packet2 = 4 red (BGR)
    return (bytes([0, 0, 10]) + b"\x00" * 9 + struct.pack("<HH", 4, 2)
            + bytes([24, descriptor])
            + bytes([0x83, 255, 0, 0]) + bytes([0x83, 0, 0, 255]))

class TestWave26(unittest.TestCase):
    def test_tga_rle_origin(self):
        bottom = load_texture_bytes(tga_rle(0x00), format="tga")  # origin bottom-left
        self.assertEqual(bottom.size, (4, 2))
        self.assertEqual(bottom.pixel(0, 0), (255, 0, 0))  # top row = red packet
        self.assertEqual(bottom.pixel(3, 1), (0, 0, 255))
        top = load_texture_bytes(tga_rle(0x20), format="tga")     # origin top-left
        self.assertEqual(top.pixel(0, 0), (0, 0, 255))
        self.assertEqual(top.pixel(0, 1), (255, 0, 0))
        with self.assertRaises(TextureError):
            load_texture_bytes(tga_rle(0)[:20], format="tga")    # truncated RLE

    def test_jpeg_via_pillow(self):
        from PIL import Image  # present on this box; row is "via pillow"
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (200, 30, 30)).save(buf, "JPEG", quality=95)
        tex = load_texture_bytes(buf.getvalue())
        self.assertEqual((tex.size, tex.format), ((16, 16), "jpg"))
        r, g, b = tex.pixel(8, 8)
        self.assertTrue(r > 180 and g < 60 and b < 60, (r, g, b))

    def test_two_color_mix(self):
        self.assertEqual(two_color_mix("#000000", "#ffffff", 0).pixel(0, 0), (0, 0, 0))
        self.assertEqual(two_color_mix("#000000", "#ffffff", 0.5).pixel(0, 0), (128, 128, 128))
        self.assertEqual(two_color_mix("#000000", "#ffffff", 1).pixel(0, 0), (255, 255, 255))
        self.assertEqual(two_color_mix("red", "blue", 0.25, size=4).pixel(0, 0), (191, 0, 64))
        tinted = two_color_mix(checker(size=8, squares=2, color1="#000000",
                                       color2="#ffffff"), "#ff0000", 0.5)
        self.assertEqual(tinted.pixel(0, 0), (128, 0, 0))
        self.assertEqual(tinted.pixel(7, 0), (255, 128, 128))
        self.assertEqual(procedural("two_color_mix", color1="#000", color2="#fff",
                                    factor=0.5, size=2).pixel(0, 0), (128, 128, 128))
        for bad in (-0.1, 1.5, "half"):
            with self.assertRaises(TextureError):
                two_color_mix(factor=bad)
        with self.assertRaises(TextureError):  # mismatched texture sizes explain
            two_color_mix(checker(size=8), checker(size=16), 0.5)

    def test_convert_channels(self):
        rgba = solid((255, 0, 0, 128), size=4, channels=4)
        self.assertEqual(rgba.convert_channels(3).pixel(0, 0), (255, 0, 0))
        self.assertEqual(rgba.convert_channels(1).pixel(0, 0), (54,))
        self.assertEqual(rgba.convert_channels(4).data, rgba.data)
        gray = solid((128,), size=2, channels=1)
        self.assertEqual(gray.convert_channels(3).pixel(0, 0), (128, 128, 128))
        self.assertEqual(gray.convert_channels(4).pixel(0, 0), (128, 128, 128, 255))
        with self.assertRaises(TextureError):
            rgba.convert_channels(2)

    def test_grayscale(self):
        self.assertEqual(solid((255, 0, 0), size=2).grayscale().pixel(0, 0), (54,))
        self.assertEqual(solid((0, 255, 0), size=2).grayscale().pixel(0, 0), (182,))
        g = gradient(size=16, color1="#ff0000", color2="#0000ff").grayscale()
        self.assertEqual(g.channels, 1)
        self.assertTrue(all(len(g.pixel(x, 0)) == 1 for x in range(16)))

    def test_flip_resize_mips(self):
        tex = Texture.from_pixels([[(255, 0, 0), (0, 255, 0)],
                                   [(0, 0, 255), (255, 255, 255)]])
        self.assertEqual(tex.flip_y().pixel(0, 0), (0, 0, 255))
        self.assertEqual(tex.flip_x().pixel(0, 0), (0, 255, 0))
        self.assertEqual(tex.flip_x().flip_x().data, tex.data)
        big = checker(size=64, squares=2).resize((16, 16), filter="nearest")
        self.assertEqual(big.size, (16, 16))
        levels = checker(size=64, squares=8).mip_levels()
        self.assertEqual([t.width for t in levels], [64, 32, 16, 8, 4, 2, 1])
        self.assertAlmostEqual(levels[-1].pixel(0, 0)[0], 134, delta=12)

    def test_with_params_copy(self):
        base = checker(size=32)
        copy = base.with_params(tiling=(3, 3), wrap="clamp", rotation=45,
                                role="roughness", name="tinted")
        self.assertEqual(copy.data, base.data)               # pixels shared/kept
        self.assertEqual(base.sampler.wrap_u, "repeat")      # original untouched
        self.assertEqual(base.uv_transform.scale, (1.0, 1.0))
        self.assertEqual((copy.sampler.wrap_u, copy.role, copy.name),
                         ("clamp", "roughness", "tinted"))
        self.assertEqual(copy.uv_transform.scale, (3.0, 3.0))
        self.assertNotEqual(copy.sample(0.1, 0.1), base.sample(0.1, 0.1))

    def test_to_dict_spec(self):
        tex = checker(size=32).with_params(tiling=(3, 2), wrap="clamp", rotation=30)
        d = tex.to_dict()
        json.dumps(d)  # spec is plain JSON-able data
        self.assertEqual((d["width"], d["height"], d["channels"]), (32, 32, 3))
        self.assertEqual(d["uv_transform"]["scale"], (3.0, 2.0))
        self.assertEqual(d["sampler"]["wrap_u"], "clamp")
        self.assertEqual(d["color_space"], "srgb")
        self.assertEqual(len(d["uv_transform"]["matrix"]), 3)
        self.assertNotIn("data", d)  # params spec, no pixel blob

    def test_numpy_roundtrip(self):
        import numpy as np
        tex = checker(size=16, squares=2)
        arr = tex.to_numpy()
        self.assertEqual(arr.shape, (16, 16, 3))
        self.assertEqual(arr.dtype, np.uint8)
        self.assertEqual(Texture.from_numpy(arr).data, tex.data)
        arr[0, 0] = (1, 2, 3)
        self.assertNotEqual(tex.pixel(0, 0), (1, 2, 3))  # copy, not a view
        floats = Texture.from_numpy(np.full((4, 4), 0.5, dtype=float))
        self.assertEqual(floats.pixel(0, 0), (128,))

    def test_instance_errors_explain(self):
        pts = scatter_points(5, seed=1)
        cases = [
            (lambda: instance_on_points("nope"), ("PointCloud", "scatter_points")),
            (lambda: instance_on_points(pts, variants={"pine": TREE},
                                        weights={"oak": 1}), ("unknown variant", "pine")),
            (lambda: instance_on_points(pts, variants={"pine": TREE, "oak": TREE},
                                        weights=[1]), ("weights list needs 2",)),
            (lambda: instance_on_points(pts, variants=TREE, scale=(0, 1)),
             ("scale must be > 0",)),
            (lambda: instance_on_points(pts.with_attribute("variant", "sequoia"),
                                        variants={"pine": TREE}),
             ("sequoia", "Valid variants")),
            (lambda: InstanceSet([Instance((0, 0, 0))]).to_items(),
             ("No variant spec", "instance_on_points")),
            (lambda: scatter_preset("jungle"), ("Unknown scatter preset", "forest")),
        ]
        for fn, needles in cases:
            with self.assertRaises(ScatterError) as cm:
                fn()
            for n in needles:
                self.assertIn(n, str(cm.exception))

if __name__ == "__main__":
    unittest.main(verbosity=2)
