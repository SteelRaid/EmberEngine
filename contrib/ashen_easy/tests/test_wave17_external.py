"""Wave17 external truth: a truly external permissive HDRI, on disk.

The asset is Poly Haven "Studio Small 09" 1K .hdr, CC0, downloaded
2026-12-28 and recorded in proof/wave17_external_LICENSE.md (source
URL, author, licence, SHA-256). These tests need no network and fail
loudly if the file is swapped for a procedural/local stand-in: exact
hash, exact dims, real HDR peak (>100, a tonemapped/procedural fake
would not match), and a working IBL bake from the file itself.

Run: PYTHONPATH="contrib:Ashen Core/src" \
  python contrib/ashen_easy/tests/test_wave17_external.py
"""
import hashlib
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                    # contrib/
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))

from ashen_easy import wave16_a03_hdri_kelvin as w16       # noqa: E402
from ashen_easy.textures import load_environment           # noqa: E402

PROOF = HERE.parent / "proof"
HDR = PROOF / "wave17_external_studio_small_09_1k.hdr"
LICENCE = PROOF / "wave17_external_LICENSE.md"
SHA256 = "e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45"
BYTES = 1615248
URL = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/" \
      "studio_small_09_1k.hdr"


class TestWave17ExternalHDRI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = HDR.read_bytes()
        cls.env = load_environment(str(HDR))
        cls.world = w16.hdri_world(str(HDR), strength=0.4,
                                   background_strength=0.35)
        cls.baked = cls.world.bake()

    def test_file_is_the_recorded_external_asset(self):
        self.assertEqual(len(self.raw), BYTES)
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), SHA256)
        self.assertTrue(self.raw.startswith(b"#?RADIANCE\n"))
        self.assertIn(b"FORMAT=32-bit_rle_rgbe", self.raw[:128])
        self.assertIn(b"-Y 512 +X 1024", self.raw[:128])

    def test_licence_recorded(self):
        text = LICENCE.read_text()
        for needle in ("CC0", "Poly Haven", "Sergej Majboroda", URL,
                       "https://polyhaven.com/license", SHA256,
                       str(BYTES)):
            self.assertIn(needle, text)

    def test_real_hdr_range_not_tonemapped(self):
        self.assertEqual((self.env.width, self.env.height), (1024, 512))
        self.assertGreater(self.env.max_radiance, 100.0)   # measured 526
        mean = [sum(p[c] for p in self.env.pixels) / len(self.env.pixels)
                for c in range(3)]
        for v in mean:                                     # measured ~0.72
            self.assertTrue(0.3 < v < 1.5, mean)
        self.assertTrue(all(math.isfinite(c) and c >= 0
                            for p in self.env.pixels[::997] for c in p))

    def test_directional_not_flat(self):
        samples = [self.env.sample_direction(d) for d in
                   ((1, 0, 0.3), (-1, 0, 0.3), (0, 1, 0.3), (0, -1, 0.3),
                    (0, 0, 1), (0, 0, -1))]
        lums = [sum(s) for s in samples]
        self.assertGreater(max(lums), 2.0 * min(lums), samples)

    def test_ibl_bake_from_external_file(self):
        stats = self.baked.stats
        self.assertEqual(stats["env_size"], [1024, 512])
        self.assertGreater(stats["peak_radiance"], 50.0)   # 496 @ strength 1
        up, down = stats["irradiance_up"], stats["irradiance_down"]
        self.assertGreater(up[0], down[0])
        self.assertTrue(all(math.isfinite(v) and v > 0 for v in up + down))

    def test_rotation_moves_background(self):
        a = w16.hdri_world(str(HDR)).background_rgb((1, 0, 0.25))
        b = w16.hdri_world(str(HDR),
                           rotation_deg=180).background_rgb((1, 0, 0.25))
        self.assertGreater(sum(abs(x - y) for x, y in zip(a, b)), 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
