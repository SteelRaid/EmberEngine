"""Wave18 A16 sub6: external CC0 EXR loads (PIZ) and grades.

The asset is Poly Haven "Venice Sunset" 2K OpenEXR, CC0, recorded in
proof/wave18_a16ext_LICENSE.md. It is PIZ-compressed float32 -- the
format real external EXRs use, unreadable by ashen_easy before
wave18. Tests need no network and fail loudly if the file is swapped
for a procedural/local stand-in: exact hash, PIZ header, real HDR
peak, and an AgX grade that moves pixels. Full pixel-exactness vs
ffmpeg is asserted by proof_wave18_a16ext.py, not here (no ffmpeg
dependency in the test suite).

Run: PYTHONPATH="contrib:Ashen Core/src" \
  python contrib/ashen_easy/tests/test_wave18_a16ext.py
"""
import hashlib
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                    # contrib/
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))

import numpy as np                                          # noqa: E402

from ashen_easy import passes                              # noqa: E402
from ashen_easy import proof_wave18_a16ext as proof        # noqa: E402

PROOF = HERE.parent / "proof"
EXR = PROOF / "wave18_a16ext_venice_sunset_2k.exr"
LICENCE = PROOF / "wave18_a16ext_LICENSE.md"
SHA256 = "14c6480f538134595dc390530bfb8e5467df17ceaaea190b1bce135b1f5c32b9"
BYTES = 4764846
URL = "https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/" \
      "venice_sunset_2k.exr"


class TestWave18ExternalEXR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = EXR.read_bytes()
        cls.header = passes.read_exr_header(str(EXR))
        cls.channels = passes.read_exr(str(EXR))

    def test_file_is_the_recorded_external_asset(self):
        self.assertEqual(len(self.raw), BYTES)
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), SHA256)

    def test_licence_recorded(self):
        text = LICENCE.read_text()
        for needle in ("CC0", "Poly Haven", "Greg Zaal", URL,
                       "https://polyhaven.com/license", SHA256,
                       str(BYTES)):
            self.assertIn(needle, text)

    def test_header_is_piz_float(self):
        self.assertEqual(self.header["compression_name"], "piz")
        self.assertEqual((self.header["width"], self.header["height"]),
                         (2048, 1024))
        self.assertEqual(self.header["channels"],
                         {"B": "float", "G": "float", "R": "float"})

    def test_load_real_hdr_range(self):
        self.assertEqual(set(self.channels), {"R", "G", "B"})
        for c in "RGB":
            self.assertEqual(self.channels[c].shape, (1024, 2048))
            self.assertTrue(np.isfinite(self.channels[c]).all())
            self.assertGreaterEqual(float(self.channels[c].min()), 0.0)
        peak = max(float(self.channels[c].max()) for c in "RGB")
        self.assertGreater(peak, 100.0)  # sun in frame, not tonemapped

    def test_agx_grade_moves_pixels(self):
        linear = np.stack([self.channels[c] for c in "RGB"],
                          axis=-1).astype(np.float64)
        lum = linear @ np.array([0.2126, 0.7152, 0.0722])
        exposed = linear * (0.18 / float(np.percentile(lum, 75)))
        agx = proof.agx_vectorised(exposed[::4, ::4])
        naive = np.clip(exposed[::4, ::4], 0, 1)
        self.assertGreater(float(np.abs(agx - naive).mean()), 0.01)
        self.assertGreater(len(np.unique(
            (agx * 255).round().astype(np.uint8).reshape(-1, 3),
            axis=0)), 15000)


if __name__ == "__main__":
    unittest.main()
