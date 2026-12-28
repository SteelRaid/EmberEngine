"""Rust pack30 + whole-scene cache in the core render path.

Geometry-level only (no GL): NumPy packing is the reference, the Rust
path must match it (f64 summation order may differ ~1e-16 on near-zero
components), the cache must hit only when nothing moved, and a
singular transform must raise the same error on both paths.
Rust tests skip when the cdylib is not built.
"""
import os
import unittest
from unittest import mock

import numpy as np

import ashen_core.renderer as renderer
from ashen_core import Material, Scene, Texture, box, cylinder


def mixed_scene():
    scene = Scene()
    tex = Texture(2, 2, bytes([255, 0, 0, 0, 255, 0,
                               0, 0, 255, 255, 255, 0]),
                  uv_scale=(2, 3), uv_offset=(0.1, -0.2), uv_rotation=30)
    scene.add(box(1, 1, 1), Material("#cb7545", roughness=0.4),
              rotation=(10, 20, 30), scale=(1, 2, 0.5))
    scene.add(box(1, 1, 1),
              Material("#ffffff", texture=tex, alpha_mode="mask",
                       alpha_cutoff=0.3),
              position=(2, 0, 0), rotation=(0, 0, 45))
    scene.add(box(1, 1, 1),
              Material("#2244aa", alpha=0.5, alpha_mode="blend",
                       emissive="#ff8800", emissive_strength=2),
              position=(4, 0, 0), scale=1.5)
    scene.add(box(1, 1, 1),
              Material("#ffffff", transmission=0.8, ior=1.4,
                       thickness=1.2, attenuation_color="#88ccff"),
              position=(6, 0, 0))
    scene.add(box(1, 1, 1), Material("#00aa55"), position=(8, 0, 0),
              casts_shadow=False)
    return scene


def geometry(scene, mode, cache=None):
    with mock.patch.dict(os.environ, {"ASHEN_RUST_PACK": mode}):
        return renderer._geometry(scene, cache)


class PackingTests(unittest.TestCase):
    def test_numpy_layout_groups_and_casters(self):
        opaque, transparent, casters = geometry(mixed_scene(), "0")
        self.assertEqual(len(opaque), 2)       # plain + mask-textured
        self.assertEqual(len(transparent), 2)  # blend + transmission
        for _, _, verts, _params in opaque:
            self.assertEqual(verts.shape[1], 30)
            self.assertEqual(verts.dtype, np.float32)
        # casters: opaque + mask only, 36 verts each
        self.assertEqual(casters.shape, (72, 3))
        for _, _, verts, centroid, _params in transparent:
            self.assertEqual(verts.shape, (36, 30))
            self.assertEqual(centroid.shape, (3,))

    def test_rust_matches_numpy(self):
        if renderer._rust_pack_lib() is None:
            self.skipTest("libashen_rust_pack not built")
        scene = mixed_scene()
        ref = geometry(scene, "0")
        before = renderer._GEOMETRY_STATS["rust_chunks"]
        got = geometry(scene, "1")
        self.assertGreater(renderer._GEOMETRY_STATS["rust_chunks"], before)
        for (_, _, a, _), (_, _, b, _) in zip(ref[0], got[0]):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
        for (_, _, a, ca, _), (_, _, b, cb, _) in zip(ref[1], got[1]):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
            np.testing.assert_allclose(ca, cb, rtol=0, atol=1e-12)
        np.testing.assert_allclose(ref[2], got[2], rtol=0, atol=1e-12)

    def test_singular_transform_both_paths(self):
        scene = Scene()
        inst = scene.add(box(1, 1, 1), Material("#ffffff"))
        inst.transform[:] = 0
        for mode in ("0", "1"):
            if mode == "1" and renderer._rust_pack_lib() is None:
                continue
            with self.assertRaises(np.linalg.LinAlgError):
                geometry(scene, mode)


class ColdPackTests(unittest.TestCase):
    """Wave37 cold-pack micro-opts: same values, less dispatch."""

    def test_material_consts_bit_identical_to_np_r(self):
        mat = Material("#cb7545", roughness=0.6, metallic=0.25,
                       emissive="#ff8800", emissive_strength=1.5,
                       alpha=0.9, transmission=0.3, ior=1.4,
                       attenuation_color="#88ccff", occlusion=0.7)
        consts, consts_f4, _ptr = renderer._material_consts(mat, {})
        ref = np.r_[mat.linear_rgb(), mat.roughness, mat.metallic,
                    mat.grain, mat.reflection, mat.emissive_rgb(),
                    mat.alpha, mat.transmission, mat.emissive_strength,
                    mat.alpha_cutoff, mat.ior, mat.normal_strength,
                    mat.ao_strength, mat.thickness,
                    mat.attenuation_rgb(), mat.occlusion]
        self.assertTrue(np.array_equal(consts, ref))
        self.assertTrue(np.array_equal(consts_f4, ref.astype("f4")))

    def test_einsum_normals_packed_identical_to_pixel_compat(self):
        # Single opaque object: default (einsum length) and
        # pixel_compat (upstream linalg.norm) pack the same group.
        scene = Scene()
        scene.add(cylinder(0.5, 1, 48),
                  Material("#cb7545", roughness=0.6),
                  rotation=(10, 20, 30), scale=(1, 1, 2))
        with mock.patch.dict(os.environ, {"ASHEN_RUST_PACK": "0"}):
            default = renderer._geometry(scene)
            compat = renderer._geometry(scene, pixel_compat=True)
        self.assertTrue(np.array_equal(default[0][0][2],
                                       compat[0][0][2]))
        self.assertTrue(np.array_equal(np.asarray(default[2]),
                                       np.asarray(compat[2])))

    def test_surface_params_once_per_item(self):
        scene = mixed_scene()  # 3 opaque/mask + 2 transparent
        real = renderer._surface_params
        with mock.patch.object(renderer, "_surface_params",
                               wraps=real) as spy, \
                mock.patch.dict(os.environ, {"ASHEN_RUST_PACK": "0"}):
            renderer._geometry(scene)
        self.assertEqual(spy.call_count, len(scene.objects))

    def test_all_none_maps_materials_merge(self):
        scene = Scene()
        scene.add(box(1, 1, 1), Material("#cb7545"))
        scene.add(box(1, 1, 1), Material("#2244aa", roughness=0.9),
                  position=(2, 0, 0))
        opaque, transparent, _casters = geometry(scene, "0")
        self.assertEqual(len(opaque), 1)
        self.assertEqual(opaque[0][2].shape[0], 72)
        self.assertEqual(transparent, [])


class CacheTests(unittest.TestCase):
    def test_hit_move_and_disable(self):
        scene, cache = mixed_scene(), {}
        first = geometry(scene, "0", cache)
        self.assertIs(geometry(scene, "0", cache), first)
        scene.objects[0].position = scene.objects[0].position + [1, 0, 0]
        moved = geometry(scene, "0", cache)
        self.assertIsNot(moved, first)
        self.assertIs(geometry(scene, "0", cache), moved)
        # replacing the mesh invalidates even at the same transform
        scene.objects[0].mesh = box(2, 1, 1)
        self.assertIsNot(geometry(scene, "0", cache), moved)
        with mock.patch.dict(os.environ, {"ASHEN_GEOMETRY_CACHE": "0"}):
            self.assertIsNot(geometry(scene, "0", cache),
                             geometry(scene, "0", cache))


if __name__ == "__main__":
    unittest.main()
