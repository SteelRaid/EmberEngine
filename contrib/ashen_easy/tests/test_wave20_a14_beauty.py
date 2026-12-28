"""Wave20 A14 beauty eye tests (CPU-only, no GL render).
Run: PYTHONPATH="contrib:Ashen Core/src" /tmp/ashen-venv/bin/python \
  -m pytest contrib/ashen_easy/tests/test_wave20_a14_beauty.py -q
"""
import sys, types, unittest
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))
if "moderngl" not in sys.modules:
    try: import moderngl  # noqa
    except ImportError: sys.modules["moderngl"] = types.ModuleType("moderngl")
from ashen_easy import proof_wave20_a14_beauty as a14

class TestWave20A14(unittest.TestCase):
    def test_budget_and_size(self):
        self.assertEqual((a14.W, a14.H), (1920, 1080))
        self.assertLessEqual(a14.BUDGET_WALL_S, 600)
    def test_external_hashes(self):
        h = a14.verify_external()
        self.assertEqual(len(h), 14)
        self.assertTrue(all(len(v["sha256"]) == 64 for v in h.values()))
    def test_scene_external_vs_off(self):
        scene, cam, info = a14.build_scene(external=True)
        off, _, _ = a14.build_scene(external=False)
        self.assertEqual(info["brass_pot_01"]["triangles"], 3760)
        self.assertGreater(len(scene.objects), len(off.objects))
        mats = [o.material for o in scene.objects]
        self.assertTrue(any(m.metallic_map is not None for m in mats))  # ORM
        self.assertTrue(any(m.mapping == "triplanar" for m in mats))    # marble
        self.assertTrue(any(m.transmission > 0.5 for m in mats))        # glass
        self.assertFalse(any(m.metallic_map is not None
                             for m in [o.material for o in off.objects]))
    def test_world_external_hdri_ibl_only(self):
        world, hdr = a14.build_world()
        self.assertEqual(hdr.name, "autumn_field_1k.hdr")
        self.assertEqual(world.background_strength, 0.0)
        self.assertGreater(float(world.env.max()), 1.0)
    def test_compositor_and_metrics(self):
        rng = np.random.default_rng(3)
        img = (rng.random((90, 160, 3)) * 255).astype("u1")
        out = a14.compositor_chain(img)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(a14.image_metrics(img)["unique_colours"], 5000)
if __name__ == "__main__":
    unittest.main()
