"""Wave18 A06: real external CC0 barrel + physics scatter + UV PBR.

No network: the downloaded Poly Haven Barrel 03 set is on disk under
proof/wave18_a06ext_assets/ with proof/wave18_a06ext_LICENSE.md.
Tests fail loudly if any file is swapped for a local stand-in (exact
MD5/SHA-256), if placement stops resting on ground/plinth/stack, or
if pbr_raster texture sampling regresses.

Run: PYTHONPATH=contrib python contrib/ashen_easy/tests/test_wave18_a06ext.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                    # contrib/

from ashen_easy.pbr_raster import (                        # noqa: E402
    Camera, DirectionalLight, Environment, Mesh, PBRMaterial, Scene,
    render)
from ashen_easy.wave18_a06ext import (                     # noqa: E402
    ASSET, build_scene, load_barrel, place_barrels, verify_asset)

PROOF = HERE.parent / "proof"


class TestExternalAsset(unittest.TestCase):
    def test_hashes_counts_bounds(self):
        rep = verify_asset()
        self.assertTrue(rep["all_ok"])
        self.assertEqual((rep["vertices"], rep["triangles"]), (1126, 1473))
        self.assertEqual(rep["uvs"], 1126)
        self.assertAlmostEqual(rep["bounds_max"][1], 0.9305, places=3)

    def test_licence_record_complete(self):
        text = (PROOF / "wave18_a06ext_LICENSE.md").read_text()
        for needle in ("Barrel 03", "Serhii Khromov", "CC0 1.0",
                       "https://polyhaven.com/license",
                       ASSET["files_hash"]):
            self.assertIn(needle, text)
        for rec in ASSET["files"]:
            self.assertIn(rec["sha256"], text)
            self.assertIn(rec["md5"], text)
            self.assertIn(rec["url"], text)

    def test_load_barrel_textured_and_plain(self):
        mesh, mat = load_barrel(textured=True)
        self.assertEqual(mesh.uvs.shape, (1126, 2))
        self.assertEqual(mat.base_color_texture.shape, (1024, 1024, 3))
        self.assertEqual(mat.metallic_roughness_texture.shape,
                         (1024, 1024, 3))
        self.assertEqual(mat.normal_texture.shape, (1024, 1024, 3))
        _mesh, plain = load_barrel(textured=False)
        self.assertFalse(plain.textured)


class TestPhysicsScatter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = place_barrels()

    def test_supports_and_penetration(self):
        s = self.result.stats
        self.assertEqual(s["instances"], 36)
        self.assertEqual(s["supports"]["stacked"], 6)
        self.assertGreaterEqual(s["supports"]["ground"], 10)
        self.assertGreaterEqual(s["supports"]["plinth_west"], 3)
        self.assertGreaterEqual(s["supports"]["plinth_east"], 3)
        self.assertNotIn("airborne", s["supports"])
        self.assertLessEqual(s["worst_static_penetration"], 0.01)
        self.assertLessEqual(s["worst_pair_penetration"], 0.01)
        self.assertGreaterEqual(s["flat_z0_buried_in_plinths"], 8)

    def test_deterministic(self):
        again = place_barrels()
        self.assertEqual(
            [i["base"] for i in again.instances],
            [i["base"] for i in self.result.instances])

    def test_build_scene_modes(self):
        for mode in ("physics", "flat", "untextured"):
            scene, camera, tris = build_scene(self.result, mode)
            self.assertEqual(tris, 53054)
            self.assertEqual(len(scene._items), 39)  # ground+2+36
        with self.assertRaises(ValueError):
            build_scene(self.result, "bogus")


class TestTextureSampling(unittest.TestCase):
    """pbr_raster UV maps: orientation, MR channels, normal perturb."""

    @classmethod
    def setUpClass(cls):
        cls.env = Environment.procedural_sky(sun_dir=(0, 0, 1))
        pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0],
                        [-1, 1, 0]], float)
        cls.mesh = Mesh(pos, np.tile([0, 0, 1.0], (4, 1)),
                        np.array([(0, 2, 1), (0, 3, 2)]),
                        uvs=np.array([[0, 1], [1, 1], [1, 0], [0, 0]],
                                     float))

    def render_mat(self, mat):
        scene = Scene(env=self.env)
        scene.add(self.mesh, mat)
        scene.light = DirectionalLight(direction=(0, 0, 1), intensity=2,
                                       shadows=False)
        return render(scene, Camera(position=(0, 0, 4),
                                    look_at=(0, 0, 0)),
                      width=64, height=64, ssao=False, ssr=False,
                      bloom=False)

    def test_base_colour_orientation(self):
        tex = np.zeros((2, 2, 3), np.uint8)
        tex[0, 0], tex[0, 1] = (255, 0, 0), (0, 255, 0)   # top row v~0
        tex[1, 0], tex[1, 1] = (0, 0, 255), (255, 255, 0)
        out = self.render_mat(PBRMaterial(
            "#ffffff", roughness=1.0, base_color_texture=tex))
        alb = out["passes"]["albedo"]
        self.assertGreater(alb[20, 20, 0], 0.4)   # top-left red
        self.assertGreater(alb[20, 44, 1], 0.4)   # top-right green
        self.assertGreater(alb[44, 20, 2], 0.3)   # bottom-left blue

    def test_metallic_roughness_channels(self):
        mr = np.tile(np.array([0, 128, 255], np.uint8), (2, 2, 1))
        out = self.render_mat(PBRMaterial(
            "#ffffff", roughness=1.0, metallic=1.0,
            metallic_roughness_texture=mr))
        self.assertAlmostEqual(out["passes"]["roughness"][32, 32],
                               128 / 255, places=3)   # G
        self.assertAlmostEqual(out["passes"]["metallic"][32, 32],
                               1.0, places=3)          # B

    def test_normal_map_perturbs_and_flat_is_identity(self):
        flat = np.tile(np.array([128, 128, 255], np.uint8), (2, 2, 1))
        out = self.render_mat(PBRMaterial(
            "#ffffff", roughness=1.0, normal_texture=flat))
        self.assertGreater(out["passes"]["normal"][32, 32, 2], 0.99)
        tilted = np.tile(np.array([255, 128, 128], np.uint8), (2, 2, 1))
        out = self.render_mat(PBRMaterial(
            "#ffffff", roughness=1.0, normal_texture=tilted))
        self.assertGreater(abs(out["passes"]["normal"][32, 32, 0]), 0.5)

    def test_double_sided_backface(self):
        # reversed winding = backface in pbr_raster convention
        mesh = Mesh(self.mesh.positions, self.mesh.normals,
                    self.mesh.indices[:, [0, 2, 1]], uvs=self.mesh.uvs)
        for double, expect_hit in ((False, False), (True, True)):
            scene = Scene(env=self.env)
            scene.add(mesh, PBRMaterial("#ff0000", roughness=1.0,
                                        double_sided=double))
            scene.light = DirectionalLight(direction=(0, 0, 1),
                                           intensity=2, shadows=False)
            out = render(scene, Camera(position=(0, 0, 4),
                                       look_at=(0, 0, 0)),
                         width=64, height=64, ssao=False, ssr=False,
                         bloom=False)
            hit = np.isfinite(out["passes"]["depth"][32, 32])
            self.assertEqual(bool(hit), expect_hit)

    def test_textured_without_uvs_raises(self):
        mesh = Mesh(self.mesh.positions, self.mesh.normals,
                    self.mesh.indices)
        scene = Scene(env=self.env)
        scene.add(mesh, PBRMaterial(
            base_color_texture=np.zeros((2, 2, 3), np.uint8)))
        with self.assertRaises(ValueError):
            render(scene, Camera(position=(0, 0, 4), look_at=(0, 0, 0)),
                   width=16, height=16, ssao=False, ssr=False, bloom=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
