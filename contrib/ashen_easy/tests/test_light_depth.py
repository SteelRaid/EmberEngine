"""Depth tests: light linking + light passes + ray visibility, together.

passes.render_passes(linked_rig=..., ray_visibility=...) shades real
geometry with a LinkedRig: linking filters receivers, shadow linking
and ray-visibility filter shadow-ray occluders (BVH), raw light-group
passes reconstruct/relight beauty exactly, and camera-invisible
objects still cast shadows. Bounce-ray visibility flags are exact
no-ops in the direct-light rasteriser (they act in pathtrace).

Run: python3 -m unittest tests.test_light_depth  (from ashen_easy/)
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy.scene_easy import make_scene  # noqa: E402
import passes as p  # noqa: E402
from lights import (AreaLight, LightRig, PointLight, SpotLight,  # noqa: E402
                    SunLight)
from light_linking import LinkedRig  # noqa: E402

NAMES = ["ground", "hero", "backdrop", "blocker"]
W, H = 128, 72


def demo_scene(fog=None):
    src = make_scene([
        {"shape": "sphere", "radius": 0.75, "at": [-1.2, 0, 0.75],
         "color": "#dddddd", "material": "matte", "sides": 20},
        {"shape": "box", "size": [2, 0.3, 2.4], "at": [1.6, 1.2, 1.2],
         "color": "#888888", "material": "matte"},
        {"shape": "box", "size": [0.8, 0.8, 1.6], "at": [0.2, -0.2, 0.8],
         "color": "#aa3333", "material": "matte"},
    ], lighting="noon", camera="hero", distance=9)
    if fog is not None:
        src[0].fog = fog
    return src


def demo_rig(warm_intensity=1.5, shadow_unlink=()):
    rig = LinkedRig(LightRig("depth", lights=[
        PointLight("key", power=60, position=(-3, -3, 4),
                   color=(1, 0.2, 0.1)),
        PointLight("fill", power=60, position=(3, -3, 4),
                   color=(0.1, 0.3, 1)),
        SunLight("sun", power=1.0, direction=(-0.4, -0.4, 1)),
    ]))
    rig.collection("heroes", ["hero"])
    rig.link("key", "@heroes")                 # warm ONLY on hero
    rig.link("fill", "backdrop", "exclude")    # cool everywhere else
    rig.group("warm", ["key"], intensity=warm_intensity)
    rig.group("cool", ["fill"])
    for blocker in shadow_unlink:
        for light in ("key", "fill", "sun"):
            rig.shadow_link(light, blocker, "exclude")
    return rig


def render(**kw):
    kw.setdefault("passes", "color depth object_id emission light")
    return p.render_passes(demo_scene(kw.pop("fog", None)), width=W,
                           height=H, names=NAMES, **kw)


def mask(result, name):
    return result.object_id == NAMES.index(name) + 1


class TestLinkedPasses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = render(linked_rig=demo_rig())
        cls.unlinked = render(linked_rig=demo_rig(
            shadow_unlink=("blocker", "hero")))
        cls.hidden = render(linked_rig=demo_rig(),
                            ray_visibility={"blocker": {"camera": False}})
        cls.hidden_unlinked = render(
            linked_rig=demo_rig(shadow_unlink=("blocker", "hero")),
            ray_visibility={"blocker": {"camera": False}})

    def test_light_linking_filters_receivers_exactly(self):
        warm, cool = self.base.light_groups["warm"], \
            self.base.light_groups["cool"]
        self.assertGreater(float(warm[mask(self.base, "hero")].mean()), 0.1)
        for name in ("ground", "backdrop", "blocker"):
            self.assertEqual(float(np.abs(warm[mask(self.base, name)]).max()),
                             0.0, name)
        self.assertEqual(
            float(np.abs(cool[mask(self.base, "backdrop")]).max()), 0.0)
        self.assertGreater(float(cool[mask(self.base, "ground")].mean()),
                           0.01)
        self.assertIn("ungrouped", self.base.light_groups)   # the sun
        self.assertIn("environment", self.base.light_groups)

    def test_group_and_lobe_reconstruction_exact(self):
        hit = self.base.color[..., 3] > 0
        recon = self.base.relight_light_groups()
        self.assertLess(float(np.abs(
            recon - self.base.color[..., :3])[hit].max()), 2e-6)
        lobes = (self.base.diffuse + self.base.glossy
                 + self.base.transmission + self.base.volume)
        self.assertLess(float(np.abs(
            lobes - self.base.color[..., :3])[hit].max()), 2e-6)
        for arr in self.base.light_groups.values():
            self.assertEqual(float(np.abs(arr[~hit]).max()), 0.0)

    def test_relight_without_rerender(self):
        hero = mask(self.base, "hero")
        off = self.base.relight_light_groups({"warm": 0.0})
        # removing warm removes exactly raw_warm * rig intensity (1.5)
        delta = self.base.color[..., :3] - off
        expected = self.base.light_groups["warm"] * 1.5
        self.assertLess(float(np.abs(delta - expected)[hero].max()), 2e-6)
        tinted = self.base.relight_light_groups(
            {"cool": (2.0, (1.0, 0.5, 0.0))})
        self.assertGreater(float(tinted[hero].mean()),
                           float(off[hero].mean()))
        with self.assertRaises(p.PassError):
            self.base.relight_light_groups({"nope": 1.0})
        with self.assertRaises(p.PassError):
            self.base.relight_light_groups({"warm": -1.0})

    def test_group_intensity_is_in_beauty_and_lobes(self):
        plain = render(linked_rig=demo_rig(warm_intensity=1.0))
        hero = mask(self.base, "hero")
        delta = self.base.color[..., :3] - plain.color[..., :3]
        self.assertLess(float(np.abs(
            delta - 0.5 * self.base.light_groups["warm"])[hero].max()),
            2e-6)
        # raw group pass itself is intensity-independent
        self.assertTrue(np.array_equal(plain.light_groups["warm"],
                                       self.base.light_groups["warm"]))

    def test_shadow_linking_removes_shadow_not_light(self):
        ground = mask(self.base, "ground")
        self.assertGreater(float(self.unlinked.color[ground].mean()),
                           float(self.base.color[ground].mean()) + 0.001)
        # hero still receives warm light either way
        hero = mask(self.base, "hero")
        self.assertGreater(
            float(self.unlinked.light_groups["warm"][hero].mean()), 0.1)

    def test_shadows_false_disables_occlusion_only(self):
        flat = render(linked_rig=demo_rig(), shadows=False)
        ground = mask(self.base, "ground")
        self.assertGreaterEqual(float(flat.color[ground].mean()),
                                float(self.unlinked.color[ground].mean())
                                - 1e-6)
        self.assertEqual(float(np.abs(
            flat.light_groups["warm"][ground]).max()), 0.0)

    def test_camera_invisible_still_casts_shadow(self):
        self.assertEqual(int(mask(self.hidden, "blocker").sum()), 0)
        ground = mask(self.hidden, "ground")
        self.assertGreater(
            float(self.hidden_unlinked.color[ground].mean()),
            float(self.hidden.color[ground].mean()) + 0.001)

    def test_fog_and_emission_still_reconstruct(self):
        foggy = render(linked_rig=demo_rig(), fog=0.05,
                       emission={"hero": ("#ffb347", 2.0)})
        hit = foggy.color[..., 3] > 0
        recon = foggy.relight_light_groups()
        self.assertLess(float(np.abs(
            recon - foggy.color[..., :3])[hit].max()), 2e-6)

    def test_exr_roundtrip_light_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "depth.exr")
            self.base.save_exr(path)
            channels = p.read_exr_header(path)["channels"]
            for group in self.base.light_groups:
                self.assertIn(f"lightgroup.{group}.R", channels)
            loaded = p.load_exr(path)
            self.assertEqual(sorted(loaded.light_groups),
                             sorted(self.base.light_groups))
            for group, arr in self.base.light_groups.items():
                self.assertTrue(np.array_equal(loaded.light_groups[group],
                                               arr), group)

    def test_plain_rig_and_dict_accepted(self):
        plain = render(linked_rig=demo_rig().rig, passes="color object_id")
        self.assertIn("ungrouped", plain.light_groups)
        as_dict = render(linked_rig=demo_rig().to_dict(),
                         passes="color object_id")
        self.assertTrue(np.array_equal(as_dict.color, self.base.color))
        with self.assertRaises(p.PassError):
            render(linked_rig=42, passes="color")

    def test_no_group_passes_without_rig_or_shading(self):
        legacy = render(passes="color object_id")
        self.assertEqual(legacy.light_groups, {})
        with self.assertRaises(p.PassError):
            legacy.relight_light_groups()
        depth_only = render(linked_rig=demo_rig(), passes="depth")
        self.assertEqual(depth_only.light_groups, {})


class TestRayVisibilityPasses(unittest.TestCase):
    def test_shadow_false_brightens_stock_sun(self):
        shadowed = render(passes="color object_id",
                          ray_visibility={"backdrop": {"shadow": True},
                                          "blocker": {"camera": True}})
        # camera/shadow flags present but True: still legacy (no shadow
        # rays) -- use a camera-hidden object to switch shadows on
        hidden = render(passes="color object_id",
                        ray_visibility={"blocker": {"camera": False}})
        hidden_no_shadow = render(
            passes="color object_id",
            ray_visibility={"blocker": {"camera": False, "shadow": False},
                            "hero": {"shadow": False}})
        ground = mask(hidden, "ground")
        self.assertGreater(float(hidden_no_shadow.color[ground].mean()),
                           float(hidden.color[ground].mean()) + 0.001)
        self.assertGreater(int(mask(shadowed, "blocker").sum()), 0)

    def test_bounce_flags_are_exact_noop_in_raster(self):
        legacy = render(passes="color object_id light")
        bounce = render(passes="color object_id light",
                        ray_visibility={"hero": {"diffuse": False,
                                                 "specular": False,
                                                 "volume": False}})
        self.assertTrue(np.array_equal(legacy.color, bounce.color))
        self.assertTrue(np.array_equal(legacy.diffuse, bounce.diffuse))
        hero_obj = bounce.objects[NAMES.index("hero")]
        self.assertFalse(hero_obj["ray_visibility"]["glossy"])
        self.assertFalse(hero_obj["ray_visibility"]["scatter"])

    def test_ray_visibility_validation(self):
        for bad in ({"hero": {"bogus": False}},
                    {"hero": {"camera": "no"}},
                    {"hero": {"glossy": False, "specular": True}},
                    {"nope": {"camera": False}}):
            with self.assertRaises(p.PassError, msg=str(bad)):
                render(passes="color", ray_visibility=bad)

    def test_pathtrace_alias_and_bool_validation(self):
        import pathtrace as pt
        vis = pt.RayVisibility.from_dict({"specular": False,
                                          "volume": False})
        self.assertFalse(vis.glossy)
        self.assertFalse(vis.scatter)
        with self.assertRaises(ValueError):
            pt.RayVisibility.from_dict({"glossy": False,
                                        "specular": True})
        with self.assertRaises(ValueError):
            pt.RayVisibility(camera="no")
        with self.assertRaises(ValueError):
            pt.Sphere((0, 0, 1), 1, ray_visibility={"camera": 0})


class TestLightMathsAndBVH(unittest.TestCase):
    def test_attenuation_matches_lights_irradiance(self):
        rng = np.random.default_rng(7)
        points = rng.uniform(-3, 3, size=(40, 3))
        points[:, 2] = rng.uniform(0, 2, size=40)
        normal = np.array([0.2, -0.3, 1.0])
        normal /= np.linalg.norm(normal)
        lights = [SunLight("s", power=2.0, direction=(-0.4, -0.4, 1)),
                  PointLight("p", power=50, position=(1, -2, 3),
                             range=8.0),
                  SpotLight("sp", power=80, position=(2, -3, 4),
                            target=(0, 0, 0), cone_deg=50, blend=0.5),
                  AreaLight("a", power=40, position=(-2, -2, 3),
                            target=(0, 0, 0))]
        for light in lights:
            spec = p._light_spec(light, "g")
            direction, atten, _ = p._light_vectors(
                spec, points.reshape(1, -1, 3))
            nl = np.maximum(direction[0] @ normal, 0.0)
            mine = atten[0] * nl[:, None]
            theirs = np.array([light.irradiance_at(tuple(pt), tuple(normal))
                               for pt in points])
            self.assertLess(float(np.abs(mine - theirs).max()), 1e-9,
                            light.kind)

    def test_bvh_matches_brute_force(self):
        rng = np.random.default_rng(3)
        tris = rng.uniform(-2, 2, size=(300, 3, 3))
        origins = rng.uniform(-3, 3, size=(200, 3))
        directions = rng.normal(size=(200, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        max_t = rng.uniform(0.5, 6, size=200)
        lit = p._shadow_visible(origins, directions, max_t,
                                p._prepare_occluders(tris))
        # brute force Moller-Trumbore, same t window
        brute = np.ones(200, dtype=bool)
        for i in range(200):
            o, d = origins[i], directions[i]
            e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
            pvec = np.cross(np.broadcast_to(d, e2.shape), e2)
            det = np.einsum("ij,ij->i", e1, pvec)
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            tvec = o - tris[:, 0]
            u = np.einsum("ij,ij->i", tvec, pvec) * inv
            qvec = np.cross(tvec, e1)
            v = np.einsum("j,ij->i", d, qvec) * inv
            t = np.einsum("ij,ij->i", e2, qvec) * inv
            hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) \
                & (t > 1e-3) & (t < max_t[i] - 1e-3)
            brute[i] = not hit.any()
        self.assertTrue(np.array_equal(lit, brute))
        self.assertTrue((~lit).any() and lit.any())


if __name__ == "__main__":
    unittest.main()
