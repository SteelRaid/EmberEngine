"""Wave34 A17-1: FBX + USD legs of the Blender asset.

Shipped Blender 5.3 exports (proof/wave34_a17_1_asset.fbx/.usda/
.usdc, source proof/wave30_a17_1_source.blend) loaded through the
generic loader and measured against the Blender source truth.
USDC leg needs real pxr; when pxr is unavailable the loader must
refuse honestly (FormatUnavailable), never fake a parse.
"""
import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import formats as F  # noqa: E402


def _proof_dir(marker):
    """Locate proof/ in either tree layout, cwd-independently.

    Local tree: contrib/ashen_easy/proof/.  Published tree: proof/
    at the repo root (audit HIGH-2 -- the old single hardcoded
    location aborted pytest collection with FileNotFoundError
    there).  Missing assets skip collection cleanly instead of
    aborting the whole suite."""
    here = Path(__file__).resolve().parent
    candidates = [here.parent / "proof",
                  *(p / "proof" for p in here.parents[1:3]),
                  here / "proof"]
    for cand in dict.fromkeys(candidates):
        if (cand / marker).is_file():
            return cand
    raise unittest.SkipTest(
        f"proof asset {marker!r} not found under any of "
        f"{[str(c) for c in dict.fromkeys(candidates)]}")

PROOF = _proof_dir("wave30_a17_1_source.json")
TRUTH = json.loads((PROOF / "wave30_a17_1_source.json").read_text())
PARENTS = [None, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15]


def check_leg(tc, model, leg):
    tc.assertEqual(model.face_count, 7700, leg)
    lo, hi = model.bounds()
    tc.assertAlmostEqual(lo[1], 0.0, places=5, msg=leg)
    tc.assertAlmostEqual(hi[1], 2.015, places=4, msg=leg)
    # camera
    tc.assertEqual(len(model.cameras), 1, leg)
    cam = model.cameras[0]
    tc.assertEqual(cam["name"], "HeroCamera", leg)
    for got, want in zip(cam["position"], (2.6, 1.9, 4.6)):
        tc.assertAlmostEqual(got, want, places=4, msg=leg)
    src_fwd = TRUTH["camera"]["forward"]
    want_fwd = (src_fwd[0], src_fwd[2], -src_fwd[1])
    dot = sum(a * b for a, b in zip(cam["forward"], want_fwd))
    tc.assertGreater(dot, 0.999999, leg)
    tc.assertAlmostEqual(cam["yfov"],
                         TRUTH["camera"]["angle_y_rad"], places=5,
                         msg=leg)
    tc.assertAlmostEqual(cam["znear"], 0.1, places=4, msg=leg)
    tc.assertAlmostEqual(cam["zfar"], 100.0, places=3, msg=leg)
    # lights
    by_name = {li["name"]: li for li in model.lights}
    tc.assertEqual(by_name["KeySun"]["type"], "directional", leg)
    tc.assertEqual(by_name["RimPoint"]["type"], "point", leg)
    for got, want in zip(by_name["RimPoint"]["position"],
                         (-2.2, 2.4, -1.8)):
        tc.assertAlmostEqual(got, want, places=4, msg=leg)
    # materials
    tc.assertEqual(len(model.materials), 5, leg)
    tc.assertEqual(sorted(model.face_materials.count(i)
                          for i in range(5)),
                   [12, 172, 1136, 2940, 3440], leg)
    for mat in model.materials:
        src = TRUTH["materials"][mat["name"]]
        tc.assertAlmostEqual(mat["metallic"], src["metallic"],
                             places=5, msg=(leg, mat["name"]))
        tc.assertAlmostEqual(mat["roughness"], src["roughness"],
                             places=5, msg=(leg, mat["name"]))
        for got, want in zip(mat["emissive"],
                             [c * src["emission_strength"]
                              for c in src["emission_color"][:3]]):
            tc.assertAlmostEqual(got, want, places=4,
                                 msg=(leg, mat["name"]))
    armour = next(m for m in model.materials
                  if m["name"] == "ArmourSteel")
    tc.assertTrue(armour.get("base_color_texture"), leg)
    tc.assertTrue(armour.get("has_base_color_texture"), leg)
    if leg == "fbx":  # USD diffuse is texture-connected, no factor
        for got, want in zip(armour["base_color"],
                             TRUTH["materials"]["ArmourSteel"]
                             ["base_color"]):
            tc.assertAlmostEqual(got, want, places=5, msg=leg)
    # skin
    tc.assertEqual(len(model.skins), 1, leg)
    skin = model.skins[0]
    tc.assertEqual(len(skin["joints"]), 17, leg)
    tc.assertEqual([jn["parent"] for jn in skin["joint_nodes"]],
                   PARENTS, leg)
    tc.assertEqual(len(skin["inverse_bind_matrices"]), 17, leg)
    tc.assertEqual(len(model.uvs), model.vertex_count, leg)
    tc.assertGreater(sum(u[0] for u in model.uvs)
                     / model.vertex_count, 0.4, leg)  # not zero-filled
    tc.assertEqual(len(model.joint_weights), model.vertex_count, leg)
    tc.assertLess(max(abs(sum(w) - 1.0)
                      for w in model.joint_weights), 1e-5, leg)
    # animation
    tc.assertEqual(len(model.animations), 1, leg)
    anim = model.animations[0]
    joint_ch = [c for c in anim["channels"]
                if c.get("target_joint") is not None]
    tc.assertGreaterEqual(len(joint_ch), 51, leg)
    tc.assertEqual({c["target_joint"] for c in joint_ch},
                   set(range(17)), leg)
    tc.assertAlmostEqual(min(min(c["times"]) for c in joint_ch), 0.0,
                         places=9, msg=leg)
    tc.assertAlmostEqual(max(max(c["times"]) for c in joint_ch), 2.0,
                         places=9, msg=leg)
    # posed vertices vs Blender evaluated truth (exact NN, both ways)
    import numpy as np

    def nn(src_pts, dst_pts):
        a, b = np.array(src_pts), np.array(dst_pts)
        d = np.empty(len(a))
        for i in range(0, len(a), 512):
            d[i:i + 512] = np.linalg.norm(
                a[i:i + 512, None, :] - b[None, :, :],
                axis=2).min(axis=1)
        return float(np.sqrt((d ** 2).mean())), float(d.max())

    for frame in TRUTH["frames"]:
        t = (frame - 1) / TRUTH["fps"]
        posed = F.evaluate_pose(model, t)
        truth_v = [(v[0], v[2], -v[1]) for v in
                   TRUTH["evaluated"][str(frame)]["vertices"]]
        for src_pts, dst_pts in ((truth_v, posed), (posed, truth_v)):
            rms, worst = nn(src_pts, dst_pts)
            tc.assertLess(rms, 5e-6, (leg, frame, rms))
            tc.assertLess(worst, 1e-5, (leg, frame, worst))


class Wave34A171(unittest.TestCase):
    def test_fbx_leg(self):
        model = F.load_model(PROOF / "wave34_a17_1_asset.fbx")
        self.assertEqual(model.vertex_count, 4439)
        check_leg(self, model, "fbx")

    def test_usda_leg(self):
        model = F.load_model(PROOF / "wave34_a17_1_asset.usda")
        self.assertEqual(model.vertex_count, 23100)
        self.assertEqual(len(model.uvs), 23100)
        check_leg(self, model, "usda")

    def test_usdc_leg_via_pxr_or_honest_refusal(self):
        try:
            model = F.load_model(PROOF / "wave34_a17_1_asset.usdc")
        except F.FormatUnavailable:
            self.skipTest("pxr unavailable; honest refusal verified")
        self.assertEqual(model.vertex_count, 23100)
        check_leg(self, model, "usdc")


if __name__ == "__main__":
    unittest.main()
