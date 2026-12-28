"""Wave18 A15 sub6: external CC0 texture/model assets, on disk.

Ceramic Vase 01 glTF bundle (James Ray Cock) + Brick Floor diffuse
(Rob Tuytel), Poly Haven CC0, downloaded 2026-12-28, recorded in
proof/wave18_a15ext_LICENSE.md. No network needed; fails loudly if
an asset is swapped for a procedural/local stand-in: exact hashes,
glTF counts/UVs/normals, texture dims/colour spaces, and the vase
mesh actually building in the pathtracer with texture slots set.

Run: PYTHONPATH="contrib:Ashen Core/src" \
  python contrib/ashen_easy/tests/test_wave18_a15ext.py
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                    # contrib/
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))

from ashen_easy import proof_wave18_a15ext as w18          # noqa: E402
from ashen_easy.formats import load_model                  # noqa: E402
from ashen_easy.textures import load_texture               # noqa: E402

PROOF = HERE.parent / "proof"
LICENCE = PROOF / "wave18_a15ext_LICENSE.md"


class TestWave18ExternalAssets(unittest.TestCase):
    def test_files_are_the_recorded_external_assets(self):
        for name, (nbytes, sha) in w18.ASSETS.items():
            raw = (PROOF / name).read_bytes()
            self.assertEqual(len(raw), nbytes, name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), sha, name)

    def test_licence_recorded(self):
        text = LICENCE.read_text()
        for needle in ("CC0", "Poly Haven", "James Ray Cock",
                       "Rob Tuytel", "https://polyhaven.com/license",
                       "ceramic_vase_01", "brick_floor",
                       "8f11b5472424578c2c505dee271a0868",  # upstream glTF MD5
                       "78fc2f035f3bd16aef594e2c8e632040"):  # brick MD5
            self.assertIn(needle, text)
        for _, sha in w18.ASSETS.values():
            self.assertIn(sha, text)

    def test_gltf_uris_point_at_prefixed_bundle(self):
        doc = json.loads(
            (PROOF / "wave18_a15ext_ceramic_vase_01_1k.gltf").read_text())
        uris = [img["uri"] for img in doc["images"]] + \
               [b["uri"] for b in doc["buffers"]]
        self.assertEqual(len(uris), 4)
        for uri in uris:
            self.assertTrue(uri.startswith("wave18_a15ext_"), uri)
            self.assertTrue((PROOF / uri).exists(), uri)
        self.assertEqual(doc["buffers"][0]["byteLength"], 272656)

    def test_model_loads_with_uvs_and_normals(self):
        model = load_model(
            str(PROOF / "wave18_a15ext_ceramic_vase_01_1k.gltf"))
        self.assertEqual(len(model.vertices), 6590)
        self.assertEqual(len(model.faces), 10296)
        self.assertEqual(len(model.normals), 6590)
        self.assertEqual(len(model.uvs), 6590)
        lo, hi = model.bounds()          # native glTF Y-up, metres
        self.assertAlmostEqual(hi[1] - lo[1], 0.4003, places=3)

    def test_textures_load_with_roles(self):
        diff = load_texture(
            str(PROOF / "wave18_a15ext_ceramic_vase_01_diff_1k.jpg"),
            role="albedo")
        nor = load_texture(
            str(PROOF / "wave18_a15ext_ceramic_vase_01_nor_gl_1k.jpg"),
            role="normal")
        brick = load_texture(
            str(PROOF / "wave18_a15ext_brick_floor_diff_1k.jpg"),
            role="albedo")
        for tex in (diff, nor, brick):
            self.assertEqual((tex.width, tex.height), (1024, 1024))
        self.assertEqual(diff.color_space, "srgb")
        self.assertEqual(nor.color_space, "non-color")

    def test_vase_mesh_builds_textured_and_z_up(self):
        _, vase = w18.load_vase(textured=True)
        self.assertEqual(vase.triangle_count, 10296)
        self.assertIsNotNone(vase.uvs)
        self.assertIsNotNone(vase.material.texture)
        self.assertIsNotNone(vase.material.normal_texture)
        self.assertIsNotNone(vase.material.roughness_texture)
        lo, hi = vase.bounds
        self.assertAlmostEqual(lo[2], w18.PLINTH_TOP, places=5)
        self.assertAlmostEqual(hi[2] - lo[2], 1.601, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
