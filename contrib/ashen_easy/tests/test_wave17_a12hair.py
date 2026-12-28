"""Wave17 A12: strand shading (sub1) + >=2 s sim video compose (sub6).

Run: python3 -m unittest tests.test_wave17_a12hair
     (from contrib/ashen_easy)
The video itself is exercised at SMALL scale; the 720p budget numbers
are asserted as declared constants, not re-rendered here.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proof_wave17_a12hair as proof
from hair_bsdf import hair_material, shade_strands
from wave17_a12hair import (StrandShading, Wave17HairError, shade_groom,
                            strand_alpha, strand_occlusion)

CAM = proof.CAM_ZUP
SUN = proof.SUN_ZUP


def sample_strands(count=40, points=17, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, 0.05, (count, points, 3))
                     + np.array([0, 0, -0.07]), axis=1) \
        + np.array([2.05, 0.3, 2.5])


class TestStrandShadingParity(unittest.TestCase):
    def test_extras_zero_matches_scalar_bsdf(self):
        strands = sample_strands()
        zero = StrandShading(root_shadow=0, tip_lighten=0,
                             melanin_gradient=0, melanin_variation=0,
                             grey_fraction=0, wetness=0, kajiya_kay=0,
                             rim=0, ambient=0)
        rgb = shade_groom(strands, "brown", camera=CAM,
                          lights=[(SUN, (1, 1, 1))], shading=zero)
        ref = np.asarray(shade_strands(
            [list(map(tuple, s)) for s in strands],
            hair_material("brown"), CAM, SUN))
        self.assertEqual(rgb.shape, strands.shape)
        self.assertLess(np.abs(rgb - ref).max(), 1e-9)

    def test_deterministic_and_finite(self):
        strands = sample_strands()
        a = shade_groom(strands, "chestnut", camera=CAM,
                        lights=proof.HAIR_LIGHTS, grey_fraction=0.2)
        b = shade_groom(strands, "chestnut", camera=CAM,
                        lights=proof.HAIR_LIGHTS, grey_fraction=0.2)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.all(np.isfinite(a)) and (a >= 0).all())


class TestStrandShadingTerms(unittest.TestCase):
    def setUp(self):
        self.strands = sample_strands(64)

    def shade(self, **kw):
        return shade_groom(self.strands, "brown", camera=CAM,
                           lights=proof.HAIR_LIGHTS, **kw)

    def test_root_shadow_and_tip_lighten(self):
        rgb = self.shade()
        self.assertLess(rgb[:, 0].mean(), rgb[:, -1].mean())
        flat = self.shade(root_shadow=0, tip_lighten=0,
                          melanin_gradient=0)
        self.assertGreater(flat[:, 0].mean(), rgb[:, 0].mean())

    def test_wet_is_darker(self):
        self.assertLess(self.shade(wetness=0.9).mean(),
                        self.shade(wetness=0.0).mean())

    def test_grey_fraction_selects_strands(self):
        _, lobes = shade_groom(self.strands, "brown", camera=CAM,
                               lights=proof.HAIR_LIGHTS,
                               grey_fraction=0.25, return_lobes=True)
        grey = int(lobes["grey_strands"].sum())
        self.assertGreater(grey, 0)
        self.assertLess(grey, len(self.strands))

    def test_backlit_tt_and_rim_beat_front(self):
        front = shade_groom(self.strands, "brown", camera=CAM,
                            lights=[((-0.2, -1.0, 0.1), (1, 1, 1))],
                            return_lobes=True)[1]
        back = shade_groom(self.strands, "brown", camera=CAM,
                           lights=[((0.0, 1.0, -0.25), (1, 1, 1))],
                           return_lobes=True)[1]
        self.assertGreater(back["TT"].mean(), front["TT"].mean() * 3)
        self.assertGreater(back["rim"].mean(), front["rim"].mean())
        self.assertGreater(front["R"].mean(), front["TT"].mean())
        self.assertGreater(front["kajiya_kay"].mean(), 0)

    def test_multi_light_adds_energy(self):
        one = shade_groom(self.strands, "brown", camera=CAM,
                          lights=[proof.HAIR_LIGHTS[0]])
        two = self.shade()
        self.assertGreater(two.mean(), one.mean())

    def test_occlusion_darkens_and_validates(self):
        occ = strand_occlusion(self.strands)
        self.assertEqual(occ.shape, self.strands.shape[:2])
        self.assertTrue(((occ > 0) & (occ <= 1)).all())
        shaded = shade_groom(self.strands, "brown", camera=CAM,
                             lights=proof.HAIR_LIGHTS, occlusion=occ)
        self.assertLess(shaded.mean(), self.shade().mean())
        with self.assertRaises(Wave17HairError):
            shade_groom(self.strands, "brown", camera=CAM,
                        occlusion=np.ones((3, 3)))

    def test_alpha_taper_and_validation(self):
        alpha = strand_alpha(np.linspace(0, 1, 9))
        self.assertGreater(alpha[0], alpha[-1])
        with self.assertRaises(Wave17HairError):
            StrandShading(wetness=2)
        with self.assertRaises(Wave17HairError):
            shade_groom(np.zeros((4, 1, 3)), "brown", camera=CAM)
        with self.assertRaises(Wave17HairError):
            shade_groom(self.strands, "brown", camera=CAM, bogus=1)


class TestChildrenTopology(unittest.TestCase):
    def test_children_track_guides_without_flicker(self):
        guides = sample_strands(20)
        topo = proof.children_topology(guides, per_guide=3)
        a = proof.apply_children(guides, topo)
        b = proof.apply_children(guides + np.array([0.1, 0, 0]), topo)
        self.assertEqual(a.shape, (80, 17, 3))
        # every strand (guides + children) follows a guide translation
        self.assertTrue(np.allclose(b - a, np.array([0.1, 0, 0]),
                                    atol=1e-9))
        # roots stay near their guide roots
        self.assertLess(np.abs(a[20:, 0] - np.repeat(
            guides[:, 0], 3, axis=0)).max(), 0.15)


class TestLargestComponent(unittest.TestCase):
    def test_drops_ceiling_sheet_and_droplets(self):
        faces = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4],
                          [5, 6, 7], [8, 9, 10]])
        mask = proof.largest_component_mask(faces)
        self.assertEqual(mask.tolist(),
                         [True, True, True, False, False])
        self.assertEqual(len(proof.largest_component_mask(
            np.zeros((0, 3), int))), 0)

    def test_liquid_keep_drops_ceiling_keeps_drop(self):
        # pool component (low), airborne drop component (mid), and a
        # ceiling sheet component (high): keep pool + drop only.
        rng = np.random.default_rng(0)
        faces, verts = [], []
        for base, z in ((0, 0.3), (100, 1.0), (200, 1.32)):
            start = len(verts)
            verts.extend(rng.normal(0, 0.01, (60, 3))
                         + np.array([0, 0, z]))
            for i in range(50):
                faces.append([start + i, start + i + 1, start + i + 2])
        mask = proof.liquid_surface_keep(np.array(faces),
                                         np.array(verts))
        self.assertEqual(mask.sum(), 100)
        self.assertTrue(mask[:100].all())
        self.assertFalse(mask[100:].any())


class TestBudgetDeclared(unittest.TestCase):
    def test_budget_is_720p_two_second_video(self):
        b = proof.BUDGET
        self.assertEqual((b["width"], b["height"]), (1280, 720))
        self.assertGreaterEqual(b["min_video_s"], 2.0)
        self.assertGreaterEqual(b["min_frames"] / b["fps"], 2.0)
        self.assertGreaterEqual(b["min_sim_s"], 2.0)
        self.assertGreater(b["max_wall_s"], 0)
        self.assertGreater(b["max_peak_rss_mib"], 0)

    def test_hero_config_meets_declared_scale(self):
        h = proof.HERO
        self.assertEqual((h["width"], h["height"]), (1280, 720))
        self.assertGreaterEqual(h["frames"] / h["fps"],
                                proof.BUDGET["min_video_s"])
        sim_s = (h["frames"] - 1) * (h["sim_hz"] // h["fps"]) / h["sim_hz"]
        self.assertGreaterEqual(sim_s, proof.BUDGET["min_sim_s"])
        self.assertGreaterEqual(h["cloth_cols"] * h["cloth_rows"],
                                proof.BUDGET["min_cloth_verts"])
        self.assertGreaterEqual(
            h["hair_guides"] * (1 + h["hair_children"]),
            proof.BUDGET["min_hair_strands"])


class TestSmallVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.snapshots, cls.topology, cls.report = \
            proof.render_video(proof.SMALL)

    def test_frames_and_motion(self):
        self.assertEqual(len(self.frames), proof.SMALL["frames"])
        for frame in self.frames:
            self.assertEqual(frame.shape, (proof.SMALL["height"],
                                           proof.SMALL["width"], 3))
        self.assertGreater(self.report["motion"]["mean_frame_diff"],
                           0.001)
        self.assertGreater(self.report["image"]["unique_colours"], 500)

    def test_all_three_systems_present_and_moving(self):
        r = self.report
        self.assertGreater(r["cloth"]["verts"], 100)
        self.assertGreater(r["liquid"]["particles"], 1000)
        self.assertTrue(r["liquid"]["surface_watertight_all_frames"])
        self.assertGreater(r["hair"]["strands_rendered"], 100)
        for key in ("cloth", "liquid", "hair"):
            self.assertGreater(r["coverage_mean"][key], 0.001)
        self.assertGreater(r["cloth"]["free_edge_travel_m"], 0.01)
        self.assertGreater(r["liquid"]["surface_top_range_m"], 0.01)

    def test_strand_checks_in_report(self):
        s = self.report["strand_shading"]
        self.assertLess(s["scalar_max_err"], 1e-9)
        self.assertGreater(s["back_TT_mean"], s["front_TT_mean"])
        self.assertLess(s["root_mean"], s["tip_mean"])
        self.assertLess(s["wet_mean"], s["dry_mean"])


if __name__ == "__main__":
    unittest.main()
