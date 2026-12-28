"""Wave9 tests: ray visibility + light-path bounce caps (pathtrace).

    python contrib/ashen_easy/tests/test_wave9_ray_visibility.py

Analytic intersect/shadow checks per ray kind + tiny renders proving
each control changes the image in the right direction (camera-hidden
object still shadows, shadow-hidden object brightens its shadow,
diffuse cap kills colour bleed, glossy cap kills the mirror image,
transmission cap kills see-through-glass).
"""
import importlib.util
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "pathtrace", os.path.join(_HERE, "..", "pathtrace.py"))
pt = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("pathtrace", pt)
_SPEC.loader.exec_module(pt)

CAM = pt.Camera(eye=(0, -6, 2.5), target=(0, 0, 0.5))


def region(img, box):
    x0, y0, x1, y1 = box
    ps = [img.pixel(x, y) for y in range(y0, y1) for x in range(x0, x1)]
    return tuple(sum(p[c] for p in ps) / len(ps) for c in range(3))


def red_scene(vis=None, light_path=None):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1,
                           pt.Material((0.9, 0.05, 0.05), roughness=1.0),
                           ray_visibility=vis)],
        planes=[pt.Plane(material=pt.Material((0.9, 0.9, 0.9),
                                              roughness=1.0))],
        sky_horizon=(0, 0, 0), sky_zenith=(0, 0, 0),
        sun_direction=(0.9, -0.3, 1.0), sun_power=3.0,
        backend="python", light_path=light_path)


def render(scene, **kw):
    return pt.render(scene, CAM, width=48, height=27, spp=48, seed=3, **kw)


class TestRayVisibilityAPI(unittest.TestCase):
    def test_defaults_and_presets(self):
        self.assertTrue(pt.RayVisibility().is_default)
        self.assertEqual(pt.RayVisibility.shadow_only().to_dict(),
                         {k: k == "shadow" for k in pt.RAY_KINDS})
        self.assertFalse(any(pt.RayVisibility.none().to_dict().values()))
        self.assertEqual(pt.RayVisibility().without("camera", "shadow"),
                         pt.RayVisibility(camera=False, shadow=False))
        self.assertTrue(pt.RayVisibility().only("glossy").glossy)
        self.assertFalse(pt.RayVisibility().only("glossy").camera)

    def test_dict_coercion_and_errors(self):
        s = pt.Sphere((0, 0, 1), 1, ray_visibility={"camera": False})
        self.assertFalse(s.ray_visibility.camera)
        self.assertTrue(s.ray_visibility.shadow)
        with self.assertRaises(ValueError):
            pt.Sphere((0, 0, 1), 1, ray_visibility={"bogus": False})
        with self.assertRaises(ValueError):
            pt.RayVisibility().visible_to("bogus")
        # aliases used by the tracer's prev_kind names
        self.assertEqual(pt.RayVisibility(glossy=False).visible_to("specular"),
                         False)

    def test_mesh_propagates_to_triangles_and_transforms(self):
        mesh = pt.box_mesh(ray_visibility=pt.RayVisibility.shadow_only())
        self.assertTrue(all(t.ray_visibility.shadow
                            and not t.ray_visibility.camera
                            for t in mesh.triangles()))
        self.assertEqual(mesh.translated((1, 0, 0)).ray_visibility,
                         mesh.ray_visibility)
        self.assertEqual(mesh.scaled(2).ray_visibility, mesh.ray_visibility)
        uv = pt.uv_sphere_mesh(ray_visibility={"diffuse": False})
        self.assertFalse(uv.triangles()[0].ray_visibility.diffuse)

    def test_intersect_per_kind(self):
        occ = pt.Sphere((0, 0, 1), 1,
                        ray_visibility=pt.RayVisibility().only("shadow"))
        scene = pt.Scene(spheres=[occ], backend="python")
        for kind in pt.RAY_KINDS:
            hit = scene.intersect((0, -5, 1), (0, 1, 0), ray_kind=kind)
            if kind == "shadow":
                self.assertIsNotNone(hit, kind)
                self.assertAlmostEqual(hit.t, 4.0)
            else:
                self.assertIsNone(hit, kind)
        self.assertTrue(scene.occluded((0, 0, -1), (0, 0, 1)))

    def test_shadow_visibility_controls_occlusion_and_transmittance(self):
        for vis, blocked in ((None, True), ({"shadow": False}, False),
                             ({"camera": False}, True)):
            scene = pt.Scene(
                spheres=[pt.Sphere((0, 0, 1), 1, ray_visibility=vis)],
                backend="python")
            self.assertEqual(scene.occluded((0, 0, -1), (0, 0, 1)), blocked)
            trans = scene._shadow_transmittance((0, 0, -1), (0, 0, 1))
            self.assertEqual(trans, (0.0, 0.0, 0.0) if blocked
                             else (1.0, 1.0, 1.0))

    def test_glass_shadow_skipped_when_shadow_invisible(self):
        glass = pt.Material((0.2, 0.8, 0.8), transmission=1.0, ior=1.5,
                            roughness=0.0)
        for vis in (None, {"shadow": False}):
            scene = pt.Scene(spheres=[pt.Sphere((0, 0, 1), 1, glass,
                                                ray_visibility=vis)],
                             backend="python")
            trans = scene._shadow_transmittance((0, 0, -1), (0, 0, 1))
            if vis is None:
                self.assertLess(trans[0], 1.0)   # tinted glass shadow
                self.assertGreater(trans[0], 0.0)
            else:
                self.assertEqual(trans, (1.0, 1.0, 1.0))

    def test_diffuse_invisible_emissive_is_not_a_nee_light(self):
        lamp = pt.Sphere((0, 0, 3), 0.5,
                         pt.Material((1, 1, 1), emission=(5, 5, 5)),
                         ray_visibility={"diffuse": False})
        scene = pt.Scene(spheres=[lamp], backend="python")
        self.assertEqual(scene.lights, ())
        scene2 = pt.Scene(spheres=[pt.Sphere(
            (0, 0, 3), 0.5, pt.Material((1, 1, 1), emission=(5, 5, 5)))],
            backend="python")
        self.assertEqual(len(scene2.lights), 1)


class TestLightPathAPI(unittest.TestCase):
    def test_presets_and_validation(self):
        self.assertTrue(pt.LightPath().is_default)
        self.assertEqual(pt.LightPath.blender_default().total, 12)
        self.assertEqual(pt.LightPath.direct_only().diffuse, 0)
        self.assertEqual(pt.LightPath.from_dict({"glossy": 1}).glossy, 1)
        self.assertEqual(pt.LightPath(glossy=2).cap("specular"), 2)
        self.assertEqual(pt.LightPath(volume=3).cap("scatter"), 3)
        for bad in ({"diffuse": -1}, {"bogus": 1}, {"total": 1.5}):
            with self.assertRaises(ValueError):
                pt.LightPath.from_dict(bad)

    def test_rust_backend_refuses_visibility_and_caps(self):
        scene = red_scene(vis={"camera": False})
        if pt.backend_info().get("rust_available"):
            with self.assertRaises(ValueError):
                pt.render(scene, CAM, width=8, height=8, spp=1,
                          backend="rust")
            img = pt.render(scene, CAM, width=8, height=8, spp=1,
                            backend="auto")
            self.assertEqual(img.backend, "python")
            with self.assertRaises(ValueError):
                pt.render(red_scene(), CAM, width=8, height=8, spp=1,
                          backend="rust",
                          light_path=pt.LightPath(diffuse=0))


class TestRenderProofs(unittest.TestCase):
    """Each control must move the image the right way, same seed."""

    @classmethod
    def setUpClass(cls):
        cls.base = render(red_scene())
        cls.nocam = render(red_scene(vis={"camera": False}))
        cls.noshadow = render(red_scene(vis={"shadow": False}))
        cls.nodiffuse_vis = render(red_scene(vis={"diffuse": False}))
        cls.diffuse0 = render(red_scene(),
                              light_path=pt.LightPath(diffuse=0))
        cls.diffuse1 = render(red_scene(),
                              light_path=pt.LightPath(diffuse=1))

    def test_camera_invisible_but_shadow_and_bleed_remain(self):
        centre_base = region(self.base, (20, 10, 28, 17))
        centre_nocam = region(self.nocam, (20, 10, 28, 17))
        # red sphere gone from camera: green/blue jump up
        self.assertGreater(centre_nocam[1], centre_base[1] + 0.15)
        # ...but its shadow still darkens the floor vs no-shadow render
        floor_nocam = region(self.nocam, (2, 16, 18, 26))
        floor_noshadow = region(self.noshadow, (2, 16, 18, 26))
        self.assertLess(sum(floor_nocam), sum(floor_noshadow))

    def test_shadow_invisible_brightens_floor(self):
        floor_base = region(self.base, (2, 16, 18, 26))
        floor_noshadow = region(self.noshadow, (2, 16, 18, 26))
        self.assertGreater(sum(floor_noshadow), sum(floor_base) + 0.05)

    def test_diffuse_visibility_and_cap_kill_colour_bleed(self):
        # red bleed = floor red excess over green
        def bleed(img):
            f = region(img, (4, 20, 44, 26))
            return f[0] - f[1]
        self.assertGreater(bleed(self.base), bleed(self.nodiffuse_vis))
        self.assertGreater(bleed(self.base), bleed(self.diffuse0) + 0.015)
        self.assertGreaterEqual(bleed(self.diffuse1) + 0.01,
                                bleed(self.diffuse0))
        self.assertLess(self.diffuse0.rays, self.base.rays)

    def test_glossy_cap_and_visibility_kill_mirror_image(self):
        def scene(vis=None):
            return pt.Scene(
                spheres=[pt.Sphere((0, 0, 1), 1,
                                   pt.Material((1, 1, 1), roughness=0.05,
                                               metallic=1.0)),
                         pt.Sphere((0, -9, 2.5), 2.0,
                                   pt.Material((0.9, 0.05, 0.05),
                                               roughness=1.0,
                                               emission=(2, 0, 0)),
                                   ray_visibility=vis)],
                planes=[pt.Plane(material=pt.Material((0.5, 0.5, 0.5),
                                                      roughness=1.0))],
                sky_horizon=(0.05, 0.05, 0.05),
                sky_zenith=(0.05, 0.05, 0.05),
                sun_power=0.5, backend="python")
        base = render(scene())
        noglossy = render(scene(vis={"glossy": False}))
        cap0 = render(scene(), light_path=pt.LightPath(glossy=0))
        mirror = lambda img: region(img, (20, 8, 28, 16))[0]
        self.assertGreater(mirror(base), mirror(noglossy) + 0.03)
        self.assertGreater(mirror(base), mirror(cap0) + 0.05)

    def test_transmission_cap_and_visibility_kill_see_through(self):
        def scene(vis=None):
            return pt.Scene(
                spheres=[pt.Sphere((0, 0, 1), 1,
                                   pt.Material((1, 1, 1), transmission=1.0,
                                               ior=1.5, roughness=0.0)),
                         pt.Sphere((0, 2.5, 1), 1,
                                   pt.Material((0.9, 0.05, 0.05),
                                               roughness=1.0,
                                               emission=(1.5, 0, 0)),
                                   ray_visibility=vis)],
                planes=[pt.Plane(material=pt.Material((0.5, 0.5, 0.5),
                                                      roughness=1.0))],
                sun_power=1.0, backend="python")
        base = render(scene())
        notrans = render(scene(vis={"transmission": False}))
        cap0 = render(scene(), light_path=pt.LightPath(transmission=0))
        centre = lambda img: region(img, (20, 10, 28, 17))[0]
        self.assertGreater(centre(base), centre(notrans) + 0.05)
        self.assertGreater(centre(base), centre(cap0) + 0.05)

    def test_total_cap_and_direct_only(self):
        direct = render(red_scene(), light_path=pt.LightPath.direct_only())
        total0 = render(red_scene(), light_path=pt.LightPath(total=0))
        self.assertLess(direct.rays, self.base.rays)
        self.assertAlmostEqual(region(direct, (4, 20, 44, 26))[0],
                               region(total0, (4, 20, 44, 26))[0],
                               delta=0.05)

    def test_volume_cap_reduces_fog_bounces(self):
        scene = pt.Scene(
            spheres=[pt.Sphere((0, 0, 1), 1,
                               pt.Material((0.9, 0.9, 0.9), roughness=1.0))],
            planes=[pt.Plane(material=pt.Material((0.8, 0.8, 0.8),
                                                  roughness=1.0))],
            medium=pt.Medium(density=0.25, anisotropy=0.3),
            sun_power=2.2, backend="python")
        foggy = render(scene, light_path=pt.LightPath(volume=4))
        capped = render(scene, light_path=pt.LightPath(volume=0))
        self.assertLess(capped.rays, foggy.rays)


if __name__ == "__main__":
    unittest.main(verbosity=2)
