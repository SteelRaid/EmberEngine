"""Wave19 A04: principled lobes must move final pixels (ablation).

Small/fast version of wave19_a04_materials.py: 640x360, spp 32, Rust
backend forced.  Each lobe (glass transmission, SSS, sheen, coat,
emission) is zeroed in turn; its sphere ROI must change far above the
different-seed noise floor.  Run:
  python -m pytest contrib/ashen_easy/tests/test_wave19_a04_materials.py -q
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # contrib/ashen_easy/

import wave19_a04_materials as a04            # noqa: E402


class TestWave19A04Materials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kw = dict(width=640, height=360, spp=32)
        cls.on = a04.render(**kw)
        cls.offs = {name: a04.render(off=name, **kw) for name in a04.LOBES}
        cls.noise = a04.render(seed=a04.SEED + 777, **kw)
        cls.rows = a04.analyse(cls.on, cls.offs, cls.noise)

    def test_rust_backend(self):
        self.assertEqual(self.on.backend, "rust")

    def test_all_five_lobes_in_final_pixels(self):
        self.assertEqual(set(self.rows),
                         {"glass", "sss", "sheen", "coat", "emission"})
        for name, row in self.rows.items():
            with self.subTest(lobe=name):
                self.assertGreater(row["delta_over_noise"], 5.0, row)
                self.assertTrue(row["pass"], row)

    def test_ablation_zeroes_only_one_lobe(self):
        # Scene construction: off=<lobe> changes exactly that sphere's
        # material; every other hero sphere is bit-identical data.
        base = a04.build_scene()
        for i, name in enumerate(a04.LOBES):
            off = a04.build_scene(off=name)
            for j in range(len(a04.LOBES)):
                same = (base.spheres[j].material
                        == off.spheres[j].material)
                self.assertEqual(same, i != j, f"{name} vs sphere {j}")


if __name__ == "__main__":
    unittest.main()
