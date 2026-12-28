import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import wave23_rigging as w
class TestWave23Rigging(unittest.TestCase):
    def _row(self,i):
        r=w.PROBES[i](); self.assertTrue(r["lines"]); return r
    def test_wave23_remove_reparent(self): self.assertEqual(self._row(0)["metrics"]["hand_parent"],"upper")
    def test_wave23_dict_roundtrip_pose(self): self.assertLess(self._row(1)["metrics"]["clone_dist"],1e-9)
    def test_wave23_bone_validation(self): self.assertEqual(self._row(2)["metrics"]["rejected"],6)
    def test_wave23_humanoid_preset_bones(self): self.assertGreaterEqual(self._row(3)["metrics"]["bones"],11)
    def test_wave23_rig_object_deform(self): self.assertGreater(self._row(4)["metrics"]["hand_moved"],0.05)
    def test_wave23_weighted_average_normalised(self): [self.assertAlmostEqual(a,b) for a,b in zip(self._row(5)["metrics"]["blended"],[0.425,0.0,1.275])]
    def test_wave23_weight_formats_zero(self): self.assertEqual(self._row(6)["metrics"]["zero_stays"],[0.3,0.0,1.4])
    def test_wave23_groups_normalize_prune(self): self.assertAlmostEqual(self._row(7)["metrics"]["vert1"]["fore"],0.75)
    def test_wave23_skin_matrices_dict(self): self.assertEqual(self._row(8)["metrics"]["result"],[0.0,0.0,1.7])
    def test_wave23_stored_values_extrapolation(self): self.assertEqual(self._row(9)["metrics"]["extrapolated"],[0,0,2])
    def test_wave23_shape_validation_roundtrip(self): self.assertEqual(self._row(10)["metrics"]["rejected"],3)
    def test_wave23_deform_shape_then_skin(self): self.assertAlmostEqual(self._row(11)["metrics"]["result"][2],2.05)
if __name__=="__main__": unittest.main()
