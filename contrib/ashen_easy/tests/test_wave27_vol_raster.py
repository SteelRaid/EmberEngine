"""Wave27 AREA13 Volumes (13 rows) + AREA14 Raster (11 rows).

Exact remaining rows from REMAINING-164.md (868/1038 baseline).
Wave26 built fluid_volume pressure + raster transmission/TAA/probes/
external/contact-shadow but claimed no breadth flips, so these rows
are claimed here first time; none overlap wave23 volumes-raster rows
(boundary clamp, diffusion, dissipation, wind, hot rises, campfire,
render_png path, renderer missing, flag/rigs, preview counts/writes).
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import cli_easy as cli
from ashen_easy import pbr_raster as R
from ashen_easy import volumes as V

GOOD = {"name": "shot", "lighting": "sunset", "ground": "sand",
        "camera": {"view": "hero", "distance": 10},
        "width": 1280, "height": 720, "output": "out.png",
        "items": [{"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
                  {"shape": "sphere", "radius": 0.5, "at": [0, 0, 1],
                   "material": "gold"}]}


def small(**kw):
    kw.setdefault("size", (4.0, 4.0, 4.0))
    kw.setdefault("resolution", (12, 12, 12))
    return V.Volume(**kw)


class TestVolumesCore(unittest.TestCase):
    def test_wave27_temperature_field(self):
        v = small()
        self.assertEqual(len(v.temperature), 12 ** 3)
        self.assertTrue(all(t == v.ambient for t in v.temperature))
        v.puff((0, 0, 2), radius=0.8, density=1.0, temperature=1200.0)
        self.assertGreater(max(v.temperature), 900.0)
        self.assertGreater(v.stats().max_temperature, 900.0)

    def test_wave27_sample_density(self):
        v = small()
        v.puff((0, 0, 2), radius=0.8, density=1.5)
        centre = v.sample_density((0, 0, 2))
        edge = v.sample((1.5, 0, 2))
        self.assertGreater(centre, 0.5)
        self.assertLess(edge, centre)
        self.assertEqual(v.sample((50, 0, 2)), 0.0)  # open boundary

    def test_wave27_sample_temperature(self):
        v = small()
        v.puff((0, 0, 2), radius=0.8, density=1.0, temperature=1200.0)
        self.assertGreater(v.sample_temperature((0, 0, 2)), 800.0)
        self.assertAlmostEqual(v.sample_temperature((50, 0, 2)),
                               v.ambient, places=6)
        self.assertAlmostEqual(v.temperature_at((0, 0, 2)),
                               v.sample_temperature((0, 0, 2)), places=9)


class TestVolumeSolver(unittest.TestCase):
    def test_wave27_advection_step(self):
        # advection only: centroid transports downwind, no decay/spread
        v = small(wind=(1.5, 0, 0), diffusion=0.0, dissipation=0.0,
                  buoyancy=0.0, turbulence=0.0)
        v.puff((-1, 0, 2), radius=0.6, density=1.0, temperature=900.0)
        x0, total0, peak0 = (v.stats().centroid[0],
                             v.stats().total_density,
                             v.stats().max_density)
        v.advect(0.5)
        s = v.stats()
        self.assertGreater(s.centroid[0], x0 + 0.5)
        self.assertAlmostEqual(s.total_density, total0, delta=0.05)
        # semi-Lagrangian transport has some numerical diffusion, but
        # the peak survives (no explicit diffusion/decay stage ran)
        self.assertGreater(s.max_density, peak0 * 0.45)
        self.assertAlmostEqual(v.time, 0.5, places=6)
        with self.assertRaises(ValueError):
            v.advect(-1.0)

    def test_wave27_numpy_pure_agree(self):
        def run():
            v = V.Volume(size=(4, 4, 4), resolution=(16, 16, 16),
                         wind=(0.8, 0.2, 0), diffusion=0.01,
                         dissipation=0.05, turbulence=0.1, seed=3)
            v.puff((-0.5, 0, 1.5), radius=0.7, density=1.2,
                   temperature=900.0)
            for _ in range(8):
                v.step(1 / 24)
            return v
        numpy_vol = run()
        saved = V._np
        try:
            V._np = None
            pure_vol = run()
        finally:
            V._np = saved
        max_diff = max(abs(a - b) for a, b in
                       zip(numpy_vol.density, pure_vol.density))
        self.assertLess(max_diff, 0.02)
        self.assertAlmostEqual(numpy_vol.stats().centroid[0],
                               pure_vol.stats().centroid[0], delta=0.05)


class TestVolumePresets(unittest.TestCase):
    def test_wave27_all_presets_build_step(self):
        self.assertEqual(sorted(V.PRESETS),
                         ["campfire", "chimney_smoke", "explosion", "fire",
                          "fog", "ground_fog", "mist", "smoke"])
        for name in V.PRESETS:
            v = V.make_volume(name, seed=1)
            v.step(1 / 24)
            s = v.stats()
            self.assertGreater(s.max_density, 0.0, name)
            self.assertTrue(all(d == d and abs(d) < 1e6
                                for d in v.density), name)

    def test_wave27_explosion_preset(self):
        v = V.make_volume("explosion", seed=2)
        self.assertEqual(v.emitters, [])          # one blast, no source
        self.assertGreater(v.stats().max_temperature, 1200.0)
        peak_t, peak_d = v.stats().max_temperature, v.stats().max_density
        for _ in range(48):
            v.step(1 / 24)
        self.assertLess(v.stats().max_temperature, peak_t)   # cools
        self.assertLess(v.stats().max_density, peak_d)       # fades

    def test_wave27_preset_validation(self):
        self.assertTrue(V.validate_preset("smoke", seed=3)["ok"])
        # name normalisation is part of validation
        self.assertEqual(V.validate_preset(" Ground Fog ")["preset"],
                         "ground_fog")
        for bad in (lambda: V.make_volume("lava"),
                    lambda: V.make_volume("smoke", bogus=1),
                    lambda: V.make_volume("fire", radius=-1),
                    lambda: V.make_volume("fog", density=-0.5),
                    lambda: V.make_volume("smoke", seed=1.5),
                    lambda: V.make_volume("smoke", resolution=(200, 4, 4)),
                    lambda: V.make_volume("smoke", boundary="sealed")):
            with self.assertRaises(ValueError):
                bad()
        with self.assertRaises(ValueError) as ctx:
            V.make_volume("smoke", bogus=1)
        self.assertIn("valid params", str(ctx.exception))

    def test_wave27_preset_params(self):
        params = V.preset_params("explosion")
        self.assertEqual(params["defaults"]["temperature"], 1600.0)
        self.assertEqual(params["volume"]["resolution"], [26, 26, 26])
        self.assertEqual(params["emitters"], [])
        all_params = V.preset_params()
        self.assertEqual(sorted(all_params), sorted(V.PRESETS))
        # **kw-only preset still reports real built values
        self.assertGreater(len(all_params["campfire"]["emitters"]), 0)
        json.dumps(all_params)  # JSON-serialisable
        # params actually drive the build
        hot = V.make_volume("explosion", temperature=2000.0, seed=1)
        self.assertGreater(hot.stats().max_temperature, 1700.0)
        with self.assertRaises(ValueError):
            V.preset_params("lava")


class TestVolumeMarch(unittest.TestCase):
    def test_wave27_ray_miss(self):
        v = small()
        v.puff((0, 0, 2), radius=0.8, density=1.5, temperature=1000.0)
        miss = v.march((-10, 10, 2), (1, 0, 0))     # passes beside box
        away = v.march((10, 0, 2), (1, 0, 0))       # pointing away
        hit = v.march((-10, 0, 2), (1, 0, 0))
        self.assertEqual((miss.opacity, miss.transmittance,
                          miss.distance), (0.0, 1.0, 0.0))
        self.assertEqual(away.opacity, 0.0)
        self.assertGreater(hit.opacity, 0.1)
        self.assertLess(hit.transmittance, 0.9)

    def test_wave27_points_sprites_capped(self):
        v = small()
        v.fill(0.8, temperature=800.0)
        pts = v.points(threshold=0.05, max_points=50)
        sprites = v.sprites(threshold=0.05, max_points=50)
        self.assertEqual(len(pts), 50)
        self.assertEqual(len(sprites), 50)
        self.assertTrue(all(0.0 <= s["alpha"] <= 1.0 for s in sprites))
        self.assertTrue(all(len(s["color"]) == 3 for s in sprites))
        # cap is a cap, not padding: sparse volume returns fewer
        sparse = small()
        sparse.puff((0, 0, 2), radius=0.4, density=1.0)
        self.assertLess(len(sparse.points(max_points=2000)), 2000)

    def test_wave27_slice_ascii_stats(self):
        v = small()
        v.puff((0, 0, 2), radius=0.9, density=1.5)
        rows = v.slice_z(2.0)
        self.assertEqual((len(rows), len(rows[0])), (12, 12))
        art = v.ascii_slice(2.0)
        lines = art.splitlines()
        self.assertEqual(len(lines), 12)
        self.assertIn("@", art)                    # peak cell marked
        s = v.stats()
        self.assertGreater(s.filled, 0)
        self.assertAlmostEqual(s.mean_density,
                               s.total_density / s.cells, places=9)

    def test_wave27_gradient_sample(self):
        v = small()
        v.puff((0, 0, 2), radius=0.9, density=1.5)
        gx, gy, gz = v.gradient((0.5, 0, 2))       # east flank
        self.assertLess(gx, -0.1)                  # density falls +x
        self.assertAlmostEqual(gy, 0.0, delta=0.05)
        cx, cy, cz = v.gradient((0, 0, 2))         # centre: ~flat
        self.assertLess(abs(cx), abs(gx))


_ENV = None


def raster_scene():
    global _ENV
    if _ENV is None:
        _ENV = R.Environment.procedural_sky(sun_dir=(0.4, 0.6, 0.3))
    s = R.Scene(env=_ENV)
    s.add(R.sphere(0.5), R.PBRMaterial("#c9973f", roughness=0.3,
                                       metallic=0.8), position=(0, 0.5, 0))
    s.add(R.plane(20), R.PBRMaterial("#333840", roughness=0.6),
          position=(0, 0, 0))
    s.light = R.DirectionalLight(direction=(0.4, 0.6, 0.3), intensity=3.0)
    return s


CAM = R.Camera(position=(0, 1.6, 4.5), look_at=(0, 0.5, 0))
FAST = dict(width=128, height=72, ssr=False, shadow_size=256)


class TestRasterRenderPng(unittest.TestCase):
    def test_wave27_render_input_forms(self):
        from PIL import Image
        forms = {"tuple": (raster_scene(), CAM),
                 "bare": raster_scene(),
                 "dict_scene": {"scene": raster_scene(), "camera": CAM},
                 "items": {"items": [
                     {"shape": "sphere", "radius": 0.5, "color": "#c9973f",
                      "position": [0, 0.5, 0]},
                     {"shape": "plane", "size": 20, "position": [0, 0, 0]}]}}
        with tempfile.TemporaryDirectory() as tmp:
            for name, src in forms.items():
                path = os.path.join(tmp, name + ".png")
                R.render_png(src, path, width=96, height=54, ssr=False,
                             ssao=False, shadow_size=128)
                with Image.open(path) as im:
                    self.assertEqual(im.size, (96, 54), name)
            with self.assertRaises(ValueError):
                R.render_png("nope", os.path.join(tmp, "x.png"))
            with self.assertRaises(ValueError):
                R.render_png(forms["tuple"], os.path.join(tmp, "x.jpg"))

    def test_wave27_resolution_width_height(self):
        for w, h in ((160, 90), (90, 160), (64, 64)):
            out = R.render(raster_scene(), CAM, width=w, height=h,
                           ssr=False, ssao=False, shadow_size=128)
            self.assertEqual(out["image"].shape, (h, w, 3))
        for bad in ((0, 90), (160, -1), (160.5, 90)):
            with self.assertRaises(ValueError):
                R.render(raster_scene(), CAM, width=bad[0], height=bad[1])

    def test_wave27_transparent_background(self):
        from PIL import Image
        out = R.render(raster_scene(), CAM, transparent=True, ssao=False,
                       **FAST)
        img = out["image"]
        self.assertEqual(img.shape, (72, 128, 4))
        self.assertEqual(int(img[0, 0, 3]), 0)       # sky corner clear
        self.assertEqual(int(img[40, 64, 3]), 255)   # sphere/ground solid
        self.assertGreater(float((out["passes"]["alpha"] == 0).mean()), 0.1)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.png")
            R.render_png((raster_scene(), CAM), path, width=96, height=54,
                         transparent=True, ssr=False, ssao=False,
                         shadow_size=128)
            with Image.open(path) as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertEqual(im.getpixel((0, 0))[3], 0)

    def test_wave27_render_seed(self):
        a = R.render(raster_scene(), CAM, seed=1, **FAST)
        b = R.render(raster_scene(), CAM, seed=1, **FAST)
        c = R.render(raster_scene(), CAM, seed=2, **FAST)
        self.assertTrue((a["image"] == b["image"]).all())   # reproducible
        diff = int((a["image"] != c["image"]).any(axis=2).sum())
        self.assertGreater(diff, 20)                        # seed matters


class TestRasterShadowsEffects(unittest.TestCase):
    def test_wave27_contact_shadow(self):
        off = R.render(raster_scene(), CAM, contact_shadows=False,
                       ssao=False, **FAST)
        on = R.render(raster_scene(), CAM, contact_shadows=True,
                      ssao=False, **FAST)
        contact = on["passes"]["contact_shadow"]
        self.assertLess(float(contact.min()), 0.9)   # real occlusion
        self.assertLess(float(on["image"].mean()),
                        float(off["image"].mean()))

    def test_wave27_shadow_softness(self):
        frac = {}
        for soft in (0, 1, 3):
            out = R.render(raster_scene(), CAM, ssao=False,
                           shadow_softness=soft, **FAST)
            sh = out["passes"]["shadow"]
            frac[soft] = float(((sh > 0.05) & (sh < 0.95)).mean())
        self.assertEqual(frac[0], 0.0)               # hard = binary
        self.assertGreater(frac[1], 0.0)
        self.assertGreater(frac[3], frac[1])         # wider penumbra
        with self.assertRaises(ValueError):
            R.render(raster_scene(), CAM, shadow_softness=9, **FAST)

    def test_wave27_volumetric_light_shafts(self):
        s = R.Scene(env=R.Environment.procedural_sky(sun_dir=(0, 0.35, -1)))
        for x in (-1.2, -0.4, 0.4, 1.2):
            s.add(R.box((0.35, 3, 0.35)),
                  R.PBRMaterial("#22262c", roughness=0.8),
                  position=(x, 1.5, 0))
        s.add(R.plane(20), R.PBRMaterial("#333840", roughness=0.7),
              position=(0, 0, 0))
        s.light = R.DirectionalLight(direction=(0, 0.35, -1), intensity=3.0)
        cam = R.Camera(position=(0, 1.6, 5), look_at=(0, 1.2, 0))
        kw = dict(width=160, height=90, ssr=False, ssao=False,
                  shadow_size=256)
        off = R.render(s, cam, light_shafts=0.0, **kw)
        on = R.render(s, cam, light_shafts=1.2, **kw)
        shafts = on["passes"]["light_shafts"]
        self.assertGreater(float(shafts.mean()), 0.01)
        self.assertGreater(float(on["image"].mean()),
                           float(off["image"].mean()))
        # sun behind camera -> honestly zero, not faked glow
        behind = R.render(raster_scene(), CAM, light_shafts=1.0,
                          ssao=False, **FAST)
        self.assertEqual(float(behind["passes"]["light_shafts"].max()), 0.0)


class TestPreview(unittest.TestCase):
    def _cli(self, argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(argv)
        return code, out.getvalue()

    def test_wave27_preview_json_human(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scene.json")
            with open(path, "w") as fh:
                json.dump(GOOD, fh)
            code, out = self._cli(["preview", "--json", path])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["items"], 2)
            code, out = self._cli(["preview", path])
            self.assertEqual(code, 0)
            self.assertIn("scene objects:", out)
            self.assertIn("render plan: out.png  1280x720", out)

    def test_wave27_dry_run_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scene.json")
            with open(path, "w") as fh:
                json.dump(GOOD, fh)
            code, out = self._cli(["render", "--dry-run", path])
            self.assertEqual(code, 0)
            self.assertIn("dry-run: valid, nothing rendered", out)
            self.assertEqual(os.listdir(tmp), ["scene.json"])
            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w") as fh:
                json.dump({"items": [{"shape": "nope"}]}, fh)
            code, _ = self._cli(["render", "--dry-run", bad])
            self.assertEqual(code, 1)                # validates, rejects

    def test_wave27_preview_preset(self):
        preview = cli.preview_spec({"preset": "colonnade"})
        self.assertEqual(preview["preset"], "colonnade")
        self.assertGreater(preview["scene_objects"], 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            with open(path, "w") as fh:
                json.dump({"preset": "studio"}, fh)
            code, out = self._cli(["preview", path])
            self.assertEqual(code, 0)
            self.assertIn("preset: studio", out)

    def test_wave27_fast_preview_spp(self):
        plan = cli.preview_spec(GOOD, spp=4)["preview"]
        self.assertTrue(plan["fast"])
        self.assertEqual((plan["width"], plan["height"]), (640, 360))
        self.assertEqual(plan["samples"], 640 * 360 * 4)
        quality = cli.preview_spec(GOOD, spp=64)["preview"]
        self.assertFalse(quality["fast"])
        self.assertGreater(quality["samples"], plan["samples"] * 10)
        with self.assertRaises(Exception):
            cli.preview_spec(GOOD, spp=0)
        # raster execution at spp: shape kept, more spp = cleaner edges
        pv1 = R.preview_render((raster_scene(), CAM), width=128,
                               height=72, spp=1)
        pv4 = R.preview_render((raster_scene(), CAM), width=128,
                               height=72, spp=4)
        self.assertEqual(pv1["image"].shape, (72, 128, 3))
        self.assertEqual(pv4["render_width"], 256)
        self.assertFalse((pv1["image"] == pv4["image"]).all())
        with self.assertRaises(ValueError):
            R.preview_render((raster_scene(), CAM), spp=3)


if __name__ == "__main__":
    unittest.main()
