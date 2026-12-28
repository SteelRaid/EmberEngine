"""Wave21 A14 temple beauty tests (CPU-only, no GL render).
Run: PYTHONPATH="contrib:Ashen Core/src" /tmp/ashen-venv/bin/python \
  -m pytest contrib/ashen_easy/tests/test_wave21_a14_beauty.py -q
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
from ashen_easy import proof_wave21_a14_beauty as a14

class TestWave21A14(unittest.TestCase):
    def test_budget_and_size(self):
        self.assertEqual((a14.W, a14.H), (1920, 1080))
        self.assertLessEqual(a14.BUDGET_WALL_S, 480)
        self.assertLessEqual(a14.BUDGET_HERO_S, 60)
    def test_external_hashes(self):
        h = a14.verify_external()
        self.assertEqual(len(h), 8)
        self.assertTrue(all(len(v["sha256"]) == 64 for v in h.values()))
    def test_scene_detail_vs_off(self):
        scene, cam, info = a14.build_scene(detail=True, external=True)
        off, _, info_off = a14.build_scene(detail=False, external=True)
        ext_off, _, _ = a14.build_scene(detail=True, external=False)
        c = info["counts"]
        self.assertEqual(c["teeth"], 72)
        self.assertGreaterEqual(c["columns"], 16)
        self.assertEqual(c["towers"], 4)
        self.assertGreaterEqual(c["windows"], 18)
        self.assertGreater(c["dentils"], 100)
        self.assertGreater(c["balusters"], 70)
        self.assertGreater(c["foliage_blobs"], 10)
        self.assertEqual(info_off["counts"]["teeth"], 0)
        self.assertGreater(len(scene.objects), len(off.objects) + 40)
        self.assertEqual(info["external"]["brass_pot_01"]["triangles"], 3760)
        mats = [o.material for o in scene.objects]
        self.assertTrue(any(m.metallic_map is not None for m in mats))  # ORM
        self.assertTrue(any(m.mapping == "triplanar" for m in mats))    # marble
        self.assertFalse(any(m.metallic_map is not None
                             for m in [o.material for o in ext_off.objects]))
    def test_mesh_helpers(self):
        shaft = a14.fluted_shaft(3.55, 0.34)
        self.assertGreater(len(shaft.positions), 3000)
        blob = a14.foliage_blob(7)
        r = np.linalg.norm(blob.positions, axis=1)
        self.assertGreater(r.max() / r.min(), 1.3)  # irregular, not a sphere
        cyp = a14.cypress_mesh(4.6, 0.44, 3)
        self.assertGreater(len(cyp.positions), 1000)
    def test_compositor_and_metrics(self):
        rng = np.random.default_rng(3)
        img = (rng.random((90, 160, 3)) * 255).astype("u1")
        out = a14.compositor_chain(img)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(a14.image_metrics(img)["unique_colours"], 5000)
if __name__ == "__main__":
    unittest.main()
