"""Wave18 A14 beauty hero tests (CPU-only, no GL, fast).

Run: PYTHONPATH="contrib:Ashen Core/src" python -m pytest \
  contrib/ashen_easy/tests/test_wave18_a14_beauty.py -q
(or plain unittest; moderngl import is stubbed if absent.)
"""
import sys
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))            # contrib/
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))
if "moderngl" not in sys.modules:
    try:
        import moderngl  # noqa: F401
    except ImportError:
        sys.modules["moderngl"] = types.ModuleType("moderngl")

from ashen_easy import proof_wave18_a14_beauty as a14


class TestWave18A14(unittest.TestCase):
    def test_budget_predeclared(self):
        self.assertEqual((a14.W, a14.H), (1920, 1080))
        self.assertLessEqual(a14.BUDGET_BAKE_S, 20)
        self.assertLessEqual(a14.BUDGET_HERO_MEDIAN_S, 90)
        self.assertLessEqual(a14.BUDGET_WALL_S, 900)
        self.assertLessEqual(a14.BUDGET_RSS_MIB, 1500)

    def test_scene_is_rich_and_unseen(self):
        scene, camera = a14.build_scene()
        self.assertGreater(len(scene.objects), 240)
        mats = [o.material for o in scene.objects]
        self.assertTrue(any(m.transmission > 0.5 for m in mats))   # glass
        self.assertTrue(any(m.metallic > 0.9 for m in mats))       # gold/chrome
        self.assertTrue(any(m.emissive_strength > 1 for m in mats))  # glow
        self.assertTrue(any(m.alpha_mode == "blend" for m in mats))  # sheer
        self.assertTrue(any(m.texture is not None for m in mats))   # PBR maps
        self.assertTrue(any(m.normal_map is not None for m in mats))
        self.assertTrue(any(m.reflection > 0 for m in mats))        # water
        self.assertEqual(scene.reflection_z, 0.0)

    def test_rig_kelvin_watts(self):
        lights = a14.rig()
        self.assertEqual(len(lights), 7)
        kinds = {l["type"] for l in lights}
        self.assertEqual(kinds, {"sun", "area", "spot", "point"})
        kelvins = [l["_blender"]["kelvin"] for l in lights]
        self.assertLess(min(kelvins), 2500)      # warm lanterns
        self.assertGreater(max(kelvins), 6000)   # cool fill

    def test_world_is_external_cc0_hdri(self):
        import hashlib
        self.assertTrue(a14.HDRI.exists())
        self.assertEqual(hashlib.sha256(a14.HDRI.read_bytes()).hexdigest(),
                         a14.HDRI_SHA256)
        world, hdr = a14.build_world()
        self.assertEqual(hdr, a14.HDRI)
        self.assertEqual(world.env.shape, (512, 1024, 3))
        self.assertGreater(float(world.env.max()), 100.0)  # real softboxes
        self.assertEqual(world.background_strength, 0.0)   # IBL only
        baked = world.bake()
        self.assertGreater(sum(baked.irradiance((0, 0, 1))), 0)

    def test_compositor_chain_moves_pixels(self):
        rng = np.random.default_rng(3)
        img = (rng.random((120, 200, 3)) * 255).astype("u1")
        img[40:80, 80:120] = (255, 190, 90)      # bright core for glare
        out = a14.compositor_chain(img)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(a14.diff_stats(out, img)["changed_frac_gt8"], 0.2)

    def test_metrics_discriminate(self):
        flat = np.full((90, 160, 3), 128, dtype="u1")
        rng = np.random.default_rng(1)
        rich = (rng.random((90, 160, 3)) * 255).astype("u1")
        mf, mr = a14.image_metrics(flat), a14.image_metrics(rich)
        self.assertEqual(mf["unique_colours"], 1)
        self.assertGreater(mr["unique_colours"], 5000)
        self.assertGreater(mr["luminance_entropy_bits"],
                           mf["luminance_entropy_bits"])
        self.assertGreater(mr["laplacian_variance"], mf["laplacian_variance"])
        self.assertEqual(mr["pixels"], 160 * 90)

    def test_original_is_800x450(self):
        from PIL import Image
        with Image.open(a14.ORIGINAL) as im:
            self.assertEqual(im.size, (800, 450))
        self.assertGreater(a14.W * a14.H, 800 * 450 * 5)


if __name__ == "__main__":
    unittest.main()
