"""Wave-10 tests: texture baking (diffuse/normal/AO/roughness/combined).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_baking_wave10.py -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import baking as bk  # noqa: E402

FLAT = {  # unit quad in XY, full UV, red->green vertex colours
    "vertices": [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
    "faces": [[0, 1, 2], [0, 2, 3]],
    "uvs": [[0, 0], [1, 0], [1, 1], [0, 1]],
    "colors": [[1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0]],
    "normals": [[0, 0, 1]] * 4,
}


class TestBaking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = bk.bake(bk.grid_mesh(segments=16, bump=0.25, uv_margin=0.05),
                        size=128, ao_samples=24,
                        occluders=[bk.box_occluder(at=(-0.3, 0.2, 0.75),
                                                    size=(1.1, 1.1, 0.5))])

    def test_all_five_maps_shapes_and_finite(self):
        r = self.r
        self.assertEqual(r.names(), list(bk.BAKE_TYPES))
        for name in ("diffuse", "normal", "combined"):
            self.assertEqual(getattr(r, name).shape, (128, 128, 3), name)
        self.assertEqual(r.ao.shape, (128, 128))
        self.assertEqual(r.roughness.shape, (128, 128))
        for name in bk.BAKE_TYPES:
            a = getattr(r, name)
            self.assertEqual(a.dtype, np.float32, name)
            self.assertTrue(np.isfinite(a).all(), name)
        json.dumps(r.stats()); json.dumps(bk.describe())

    def test_coverage_and_margin(self):
        r = self.r
        self.assertAlmostEqual(float(r.mask.mean()), 0.81, delta=0.03)
        # margin bleeds past the island: ring just outside mask is filled,
        # far corner stays black, mask itself is unchanged truth
        ring = np.zeros_like(r.mask); ring[3, 64] = True
        self.assertFalse(r.mask[3, 64])
        self.assertGreater(float(r.diffuse[3, 64].sum()), 0.0)
        self.assertEqual(float(r.diffuse[0, 0].sum()), 0.0)
        self.assertEqual(float(r.ao[0, 0]), 0.0)  # outside island+margin

    def test_diffuse_is_checker_not_solid(self):
        d = self.r.diffuse[self.r.mask]
        self.assertGreater(float(d.std()), 0.15)
        self.assertGreater(len(np.unique(
            (d * 20).astype(int), axis=0)), 4)

    def test_flat_normal_is_exact_and_bumpy_varies(self):
        flat = bk.bake(FLAT, size=64, types=["normal"], margin=0)
        n = flat.normal[flat.mask]
        self.assertLess(float(np.abs(n - [0.5, 0.5, 1.0]).max()), 1e-6)
        bumpy = self.r.normal[self.r.mask]
        self.assertGreater(float(bumpy[:, :2].std()), 0.01)  # real R/G detail
        dec = bumpy * 2 - 1
        self.assertLess(float(np.abs(
            np.linalg.norm(dec, axis=1) - 1).max()), 1e-5)   # unit normals

    def test_ao_open_is_one_and_occluder_darkens(self):
        open_r = bk.bake(FLAT, size=64, types=["ao"], margin=0)
        self.assertTrue((open_r.ao[open_r.mask] == 1).all())
        ao, mask = self.r.ao, self.r.mask
        centre = ao[40:72, 32:64][mask[40:72, 32:64]]   # under the box
        corner = ao[100:120, 100:120][mask[100:120, 100:120]]
        self.assertLess(float(centre.mean()), float(corner.mean()) - 0.15)
        self.assertGreaterEqual(float(ao[mask].min()), 0.0)
        self.assertLessEqual(float(ao[mask].max()), 1.0)

    def test_ao_distance_and_determinism(self):
        kw = dict(size=64, types=["ao"], margin=0, ao_samples=16,
                  occluders=[bk.box_occluder(at=(0, 0, 2.0))])
        near = bk.bake(FLAT, ao_distance=0.5, **kw)   # box beyond range
        self.assertTrue((near.ao[near.mask] == 1).all())
        a = bk.bake(FLAT, **kw); b = bk.bake(FLAT, **kw)
        self.assertTrue(np.array_equal(a.ao, b.ao))   # deterministic
        self.assertLess(float(a.ao[a.mask].mean()), 0.95)

    def test_combined_formula_exact(self):
        r = bk.bake(FLAT, size=64, margin=0, ao_samples=16,
                    occluders=[bk.box_occluder(at=(0, 0, 0.8))],
                    light_dir=(0, 0, 1), light_color=(1, 1, 1), ambient=0.25)
        expect = r.diffuse * r.ao[..., None] * 1.25   # N.L=1 on flat quad
        self.assertLess(float(np.abs(
            r.combined[r.mask] - expect[r.mask]).max()), 1e-6)
        self.assertLess(float(r.combined[r.mask].mean()),
                        float(r.diffuse[r.mask].mean()) * 1.25)

    def test_diffuse_interpolation_and_face_colour(self):
        r = bk.bake(FLAT, size=64, types=["diffuse"], margin=0)
        # left edge red, right edge green (vertex colour interpolation)
        self.assertGreater(float(r.diffuse[32, 2, 0]), 0.9)
        self.assertGreater(float(r.diffuse[32, 61, 1]), 0.9)
        fc = dict(FLAT); fc.pop("colors")
        fc["face_colors"] = [[0.2, 0.4, 0.6], [0.2, 0.4, 0.6]]
        r2 = bk.bake(fc, size=32, types=["diffuse"], margin=0)
        self.assertLess(float(np.abs(
            r2.diffuse[r2.mask] - [0.2, 0.4, 0.6]).max()), 1e-6)
        base = dict(FLAT); base.pop("colors")
        r3 = bk.bake(base, size=32, types=["diffuse"], margin=0,
                     base_color=(0.1, 0.2, 0.3))
        self.assertLess(float(np.abs(
            r3.diffuse[r3.mask] - [0.1, 0.2, 0.3]).max()), 1e-6)

    def test_selection_aliases_and_rect_size(self):
        r = bk.bake(FLAT, size=(96, 48), types=["colour", "occlusion"],
                    margin=0)
        self.assertEqual(r.names(), ["diffuse", "ao"])
        self.assertEqual(r.diffuse.shape, (48, 96, 3))
        self.assertIsNone(r.normal)
        with self.assertRaises(bk.BakeError):
            r["normal"]

    def test_save_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.r.save_pngs(tmp)
            self.assertEqual(sorted(paths), sorted(bk.BAKE_TYPES))
            for p in paths.values():
                self.assertTrue(Path(p).read_bytes()
                                .startswith(b"\x89PNG\r\n\x1a\n"))

    def test_errors(self):
        bad = [dict(FLAT, uvs=None), dict(FLAT, faces=[[0, 1, 9]]),
               dict(FLAT, vertices=[[0, 0]] * 4),
               dict(FLAT, normals=[[0, 0, 0]] * 4)]
        for mesh in bad:
            with self.assertRaises(bk.BakeError):
                bk.bake(mesh, size=32)
        for kw in (dict(size=4), dict(size=4096), dict(types=["metallic"]),
                   dict(types=[]), dict(ao_samples=0), dict(margin=-1),
                   dict(light_dir=(0, 0, 0)), dict(ao_distance=0)):
            with self.assertRaises(bk.BakeError, msg=str(kw)):
                bk.bake(FLAT, **kw)
        outside = dict(FLAT, uvs=[[2, 2], [3, 2], [3, 3], [2, 3]])
        with self.assertRaises(bk.BakeError):
            bk.bake(outside, size=32)


class TestRoughnessBaking(unittest.TestCase):
    def test_grid_roughness_varies_and_correlates_with_diffuse(self):
        r = bk.bake(bk.grid_mesh(segments=16, bump=0.25, uv_margin=0.05),
                    size=128, types=["diffuse", "roughness"], margin=4)
        rough = r.roughness[r.mask]
        self.assertEqual(r.metadata["roughness_source"], "vertex")
        self.assertGreaterEqual(float(rough.min()), 0.24 - 1e-6)
        self.assertLessEqual(float(rough.max()), 0.88 + 1e-6)
        self.assertGreater(float(rough.std()), 0.15)  # not a solid fill
        orange = r.mask & (r.diffuse[..., 0] > 0.7)   # matte blocks
        blue = r.mask & (r.diffuse[..., 2] > 0.7)     # polished blocks
        self.assertGreater(float(r.roughness[orange].mean()),
                           float(r.roughness[blue].mean()) + 0.4)
        # margin bleeds roughness past the island, far corner stays 0
        self.assertGreater(float(r.roughness[3, 64]), 0.0)
        self.assertFalse(r.mask[3, 64])
        self.assertEqual(float(r.roughness[0, 0]), 0.0)

    def test_vertex_interpolation_and_precedence(self):
        mesh = dict(FLAT, roughness=[0.0, 1.0, 1.0, 0.0],
                    face_roughness=[0.9, 0.9])
        r = bk.bake(mesh, size=64, types=["rough"], margin=0)  # alias
        self.assertEqual(r.metadata["roughness_source"], "vertex")
        self.assertLess(float(r.roughness[32, 2]), 0.1)    # left: smooth
        self.assertGreater(float(r.roughness[32, 61]), 0.9)  # right: matte
        # face beats scalar/material, scalar beats material, bake() wins
        face = bk.bake(dict(FLAT, face_roughness=[0.2, 0.8], roughness=0.5),
                       size=32, types=["roughness"], margin=0)
        self.assertEqual(face.metadata["roughness_source"], "face")
        self.assertEqual({round(float(v), 3) for v in
                          np.unique(face.roughness[face.mask])}, {0.2, 0.8})
        scalar = bk.bake(dict(FLAT, roughness=0.35), size=32,
                         types=["roughness"], margin=0)
        self.assertEqual(scalar.metadata["roughness_source"], "mesh_scalar")
        self.assertLess(float(np.abs(
            scalar.roughness[scalar.mask] - 0.35).max()), 1e-6)
        over = bk.bake(mesh, size=32, types=["roughness"], margin=0,
                       roughness=0.42)
        self.assertEqual(over.metadata["roughness_source"], "bake_override")
        self.assertLess(float(np.abs(
            over.roughness[over.mask] - 0.42).max()), 1e-6)
        default = bk.bake(FLAT, size=32, types=["roughness"], margin=0)
        self.assertEqual(default.metadata["roughness_source"], "default")
        self.assertLess(float(np.abs(
            default.roughness[default.mask] - 0.5).max()), 1e-6)

    def test_material_sources(self):
        import materials
        copper = materials.material("copper")
        for mat in (copper, "copper",
                    {"roughness": copper.roughness, "color": copper.color}):
            r = bk.bake({k: FLAT[k] for k in
                         ("vertices", "faces", "uvs", "normals")},
                        size=32, types=["roughness", "diffuse"], margin=0,
                        material=mat)
            self.assertEqual(r.metadata["roughness_source"], "material")
            self.assertLess(float(np.abs(r.roughness[r.mask]
                                         - copper.roughness).max()), 1e-6)
            # material colour becomes diffuse base (sRGB hex -> linear)
            expect = [int(copper.color[i:i + 2], 16) / 255.0
                      for i in (1, 3, 5)]
            expect = [c ** 2.2 for c in expect]
            self.assertLess(float(np.abs(
                r.diffuse[r.mask] - expect).max()), 1e-6)
        # vertex colours still win over the material colour
        r = bk.bake(FLAT, size=32, types=["diffuse"], margin=0,
                    material="copper")
        self.assertGreater(float(r.diffuse[16, 2, 0]), 0.9)

    def test_orm_glossiness_and_png(self):
        r = bk.bake(FLAT, size=32, types=["ao", "roughness"], margin=0,
                    roughness=0.3)
        orm = r.orm(metallic=0.25)
        self.assertEqual(orm.shape, (32, 32, 3))
        self.assertTrue(np.array_equal(orm[..., 0], r.ao))
        self.assertTrue(np.array_equal(orm[..., 1], r.roughness))
        self.assertLess(float(np.abs(orm[..., 2][r.mask] - 0.25).max()),
                        1e-6)
        self.assertLess(float(np.abs(r.glossiness + r.roughness
                                     - 1.0).max()), 1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            paths = r.save_pngs(tmp, orm=True, metallic=0.25)
            self.assertEqual(sorted(paths), ["ao", "orm", "roughness"])
            self.assertTrue(Path(paths["orm"]).read_bytes()
                            .startswith(b"\x89PNG\r\n\x1a\n"))
        only_rough = bk.bake(FLAT, size=16, types=["roughness"], margin=0)
        with self.assertRaises(bk.BakeError):
            only_rough.orm()          # ao not baked
        with self.assertRaises(bk.BakeError):
            r.orm(metallic=1.5)
        no_rough = bk.bake(FLAT, size=16, types=["ao"], margin=0)
        self.assertIsNone(no_rough.glossiness)
        self.assertIsNone(no_rough.roughness)

    def test_specular_combined_uses_roughness(self):
        kw = dict(size=32, types=["combined", "roughness"], margin=0,
                  light_dir=(0, 0, 1), light_color=(1, 1, 1), ambient=0.0,
                  view_dir=(0, 0, 1))
        smooth = bk.bake(FLAT, roughness=0.08, specular=1.0, **kw)
        matte = bk.bake(FLAT, roughness=0.95, specular=1.0, **kw)
        plain = bk.bake(FLAT, roughness=0.08, **kw)  # specular=0 default
        c = (16, 16)
        self.assertGreater(float(smooth.combined[c].mean()),
                           float(matte.combined[c].mean()) + 0.05)
        self.assertGreater(float(smooth.combined[c].mean()),
                           float(plain.combined[c].mean()) + 0.05)
        # specular=0 keeps the exact old diffuse formula (N.L=1, ambient 0)
        self.assertLess(float(np.abs(
            plain.combined[plain.mask]
            - plain["combined"][plain.mask]).max()), 1e-6)
        with self.assertRaises(bk.BakeError):
            bk.bake(FLAT, specular=-1.0)
        with self.assertRaises(bk.BakeError):
            bk.bake(FLAT, specular=1.0, view_dir=(0, 0, 0))

    def test_roughness_errors(self):
        for mesh, kw in [(dict(FLAT, roughness=[0.1, 0.2]), {}),
                         (dict(FLAT, roughness=[0, 0, 0, 1.2]), {}),
                         (dict(FLAT, roughness=-0.1), {}),
                         (dict(FLAT, face_roughness=[0.5]), {}),
                         (dict(FLAT, face_roughness=[0.5, float("nan")]), {}),
                         (FLAT, dict(roughness=2.0)),
                         (FLAT, dict(roughness=[0.1, 0.2])),
                         (FLAT, dict(material="no_such_preset_xyz")),
                         (FLAT, dict(material={"roughness": 9})),
                         (FLAT, dict(material={"color": "not-a-colour"}))]:
            with self.assertRaises(bk.BakeError, msg=f"{mesh} {kw}"):
                bk.bake(mesh, size=16, types=["roughness"], **kw)


if __name__ == "__main__":
    unittest.main()
