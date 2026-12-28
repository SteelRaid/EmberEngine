"""Wave19 A05: roughness/metallic maps, triplanar mapping, procedural
node -- all in core (scene.py + surface.frag + renderer uniforms)."""
import unittest

import numpy as np

from ashen_core import (Camera, Material, Mesh, ProceduralNode, Renderer,
                        Scene, Sun, Texture, box, cylinder)


def lum_std(img):
    return float(img.astype(float).mean(axis=2).std())

CAM = Camera.look_at((0, -6, 1), (0, 0, 1))


def grey(v):
    return Texture(1, 1, bytes([v]), channels=1, color_space="linear")


def checker_tex(n=64):
    chk = np.indices((n, n)).sum(axis=0) % 2
    data = np.stack([chk * 255, chk * 60, (1 - chk) * 220],
                    axis=-1).astype("u1")
    return Texture(n, n, data.tobytes(), filter="nearest")


class DataTests(unittest.TestCase):
    def test_validation(self):
        for kwargs in ({"mapping": "box"}, {"triplanar_scale": 0},
                       {"triplanar_blend": 99},
                       {"roughness_map": "rough.png"},
                       {"metallic_map": 3}, {"procedural": "noise"}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                Material("#ffffff", **kwargs)
        for kwargs in ({"kind": "brick"}, {"scale": 0}, {"detail": 9},
                       {"distortion": -1}, {"roughness_a": 2},
                       {"bump": 9}, {"color_a": "red"}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                ProceduralNode(**kwargs)
        mat = Material("#ffffff", mapping="TRIPLANAR",
                       roughness_map=grey(9), metallic_map=grey(9),
                       procedural=ProceduralNode("wave"))
        self.assertEqual(mat.mapping, "triplanar")
        self.assertEqual(len(mat.maps), 7)
        self.assertEqual(mat.maps[5].data, bytes([9]))
        self.assertNotEqual(mat.surface_params,
                            Material("#ffffff").surface_params)

    def test_cpu_factor(self):
        pts = np.random.default_rng(2).normal(size=(400, 3)) * 2
        for kind in ProceduralNode.KINDS:
            f = ProceduralNode(kind, scale=2, distortion=0.4).factor(pts)
            self.assertEqual(f.shape, (400,))
            self.assertGreaterEqual(float(f.min()), 0.0)
            self.assertLessEqual(float(f.max()), 1.0)
            self.assertGreater(float(f.std()), 0.05, kind)
        chk = ProceduralNode("checker").factor(
            [(0.1, 0.1, 0.1), (1.1, 0.1, 0.1), (1.1, 1.1, 0.1)])
        np.testing.assert_array_equal(chk, [0.0, 1.0, 0.0])
        wave = ProceduralNode("wave").factor([(0, 0, 0), (0.5, 0, 0)])
        np.testing.assert_allclose(wave, [0.0, 1.0], atol=1e-9)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer = Renderer(200, 200, 256, samples=1)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def shot(self, material, mesh=None, ambient=0.6, sun=None):
        scene = Scene(ambient=ambient, fog=0)
        if sun is not None:
            scene.sun = sun
        scene.add(mesh if mesh is not None else box(2, 0.2, 2), material,
                  casts_shadow=False)
        return self.renderer.render(scene, CAM, shadows=False)

    def test_roughness_map_orm_green_channel(self):
        smooth = self.shot(Material("#202020", roughness=1.0,
                                    roughness_map=grey(0)), ambient=0.05)
        rough = self.shot(Material("#202020", roughness=1.0,
                                   roughness_map=grey(255)), ambient=0.05)
        # Broad rough highlight at centre vs tight smooth one.
        self.assertGreater(int(rough[100, 100, 0]),
                           int(smooth[100, 100, 0]) + 8)
        # glTF ORM: roughness is the G channel, R/B ignored.
        orm_rough = Texture(1, 1, bytes([0, 255, 0]), color_space="linear")
        orm_smooth = Texture(1, 1, bytes([255, 0, 255]),
                             color_space="linear")
        a = self.shot(Material("#202020", roughness=1.0,
                               roughness_map=orm_rough), ambient=0.05)
        b = self.shot(Material("#202020", roughness=1.0,
                               roughness_map=orm_smooth), ambient=0.05)
        np.testing.assert_array_equal(a[100, 100], rough[100, 100])
        np.testing.assert_array_equal(b[100, 100], smooth[100, 100])
        # Scalar multiplies the map: scalar 0 kills map roughness.
        killed = self.shot(Material("#202020", roughness=0.0,
                                    roughness_map=grey(255)), ambient=0.05)
        np.testing.assert_array_equal(killed[100, 100], smooth[100, 100])

    def test_metallic_map_orm_blue_channel(self):
        kw = dict(mesh=cylinder(1, 2, 64), ambient=1.2, sun=Sun(power=0))
        dielectric = self.shot(Material("#c0a060", roughness=0.3,
                                        metallic=1.0, metallic_map=grey(0)),
                               **kw)
        metal = self.shot(Material("#c0a060", roughness=0.3, metallic=1.0,
                                   metallic_map=grey(255)), **kw)
        plain_metal = self.shot(Material("#c0a060", roughness=0.3,
                                         metallic=1.0), **kw)
        np.testing.assert_array_equal(metal[100, 100],
                                      plain_metal[100, 100])
        diff = np.abs(dielectric.astype(int) - metal.astype(int))
        self.assertGreater(diff.mean(), 0.4)
        self.assertGreater(int(diff.max()), 8)

    def test_triplanar_needs_no_uvs_and_scales(self):
        mesh = box(2, 0.2, 2)
        no_uv = Mesh(mesh.positions, mesh.normals)  # uvs=None
        tex = checker_tex()
        uv = self.shot(Material("#ffffff", texture=tex), mesh=no_uv)
        tri = self.shot(Material("#ffffff", texture=tex,
                                 mapping="triplanar", triplanar_scale=2.0),
                        mesh=no_uv)
        face = (slice(75, 125), slice(75, 125))
        self.assertLess(lum_std(uv[face]), 2.0)       # one texel
        self.assertGreater(lum_std(tri[face]), 10.0)  # real pattern
        finer = self.shot(Material("#ffffff", texture=tex,
                                   mapping="triplanar",
                                   triplanar_scale=5.0), mesh=no_uv)
        self.assertGreater(
            np.abs(tri.astype(int) - finer.astype(int)).mean(), 5)
        # Same texture, UV vs triplanar in ONE scene: groups must not
        # merge (surface_params in the group key).
        scene = Scene(ambient=0.6, fog=0)
        scene.add(box(1, 0.2, 2), Material("#ffffff", texture=tex),
                  position=(-0.6, 0, 0), casts_shadow=False)
        scene.add(box(1, 0.2, 2),
                  Material("#ffffff", texture=tex, mapping="triplanar",
                           triplanar_scale=3.0),
                  position=(0.6, 0, 0), casts_shadow=False)
        img = self.renderer.render(scene, CAM, shadows=False)
        self.assertGreater(lum_std(img[60:140, 110:150]), 15.0)

    def test_triplanar_normal_map(self):
        chk = np.indices((64, 64)).sum(axis=0) % 2
        ntex = Texture(64, 64, np.dstack(
            [128 + chk * 110, 128 - chk * 110,
             np.full((64, 64), 190)]).astype("u1").tobytes(),
            color_space="linear", filter="nearest")
        flat = self.shot(Material("#c0c0c0", roughness=0.5))
        tri = self.shot(Material("#c0c0c0", roughness=0.5, normal_map=ntex,
                                 mapping="triplanar", triplanar_scale=2.0,
                                 normal_strength=2.0))
        self.assertGreater(
            np.abs(tri.astype(int) - flat.astype(int)).mean(), 3)
        self.assertGreater(lum_std(tri[60:140, 60:140]), 3.0)

    def test_procedural_kinds_and_outputs(self):
        for kind in ProceduralNode.KINDS:
            img = self.shot(Material(
                "#ffffff", procedural=ProceduralNode(
                    kind, scale=2.0, color_a="#181818", color_b="#e8e8e8")))
            self.assertGreater(lum_std(img[60:140, 60:140]), 6.0, kind)
        # Roughness output: checker rough/smooth halves differ from
        # either constant-roughness render.
        node = ProceduralNode("checker", scale=1.0, roughness_a=0.0,
                              roughness_b=1.0)
        img = self.shot(Material("#202020", roughness=0.5, procedural=node),
                        ambient=0.05)
        const = self.shot(Material("#202020", roughness=0.5), ambient=0.05)
        self.assertGreater(
            np.abs(img.astype(int) - const.astype(int)).mean(), 1)
        # Bump output perturbs lighting; no-bump twin is the control.
        bumped = self.shot(Material(
            "#c0c0c0", procedural=ProceduralNode("noise", scale=3.0,
                                                bump=1.5)))
        unbumped = self.shot(Material(
            "#c0c0c0", procedural=ProceduralNode("noise", scale=3.0)))
        self.assertGreater(
            np.abs(bumped.astype(int) - unbumped.astype(int)).mean(), 1)
        # Two procedural materials, no maps, one scene: not plain,
        # not merged.
        scene = Scene(ambient=0.6, fog=0)
        scene.add(box(1, 0.2, 2), Material(
            "#ffffff", procedural=ProceduralNode(
                "checker", scale=2.0, color_a="#ff0000",
                color_b="#ffffff")), position=(-0.6, 0, 0),
            casts_shadow=False)
        scene.add(box(1, 0.2, 2), Material(
            "#ffffff", procedural=ProceduralNode(
                "checker", scale=2.0, color_a="#0000ff",
                color_b="#ffffff")), position=(0.6, 0, 0),
            casts_shadow=False)
        img = self.renderer.render(scene, CAM, shadows=False)
        left, right = img[60:140, 50:90], img[60:140, 110:150]
        self.assertGreater(float(left[..., 0].mean())
                           - float(left[..., 2].mean()), 20.0)
        self.assertGreater(float(right[..., 2].mean())
                           - float(right[..., 0].mean()), 20.0)
        # Frame memo: identical scene identical pixels, offset change
        # is not served stale.
        scene2 = Scene(ambient=0.6, fog=0)
        scene2.add(box(2, 0.2, 2), Material(
            "#ffffff", procedural=ProceduralNode(
                "noise", scale=2.0, color_a="#101010", color_b="#f0f0f0")),
            casts_shadow=False)
        a = self.renderer.render(scene2, CAM, shadows=False)
        b = self.renderer.render(scene2, CAM, shadows=False)
        np.testing.assert_array_equal(a, b)
        scene3 = Scene(ambient=0.6, fog=0)
        scene3.add(box(2, 0.2, 2), Material(
            "#ffffff", procedural=ProceduralNode(
                "noise", scale=2.0, offset=(0.37, 0, 0),
                color_a="#101010", color_b="#f0f0f0")),
            casts_shadow=False)
        c = self.renderer.render(scene3, CAM, shadows=False)
        self.assertGreater(np.abs(a.astype(int) - c.astype(int)).mean(), 1)


if __name__ == "__main__":
    unittest.main()
