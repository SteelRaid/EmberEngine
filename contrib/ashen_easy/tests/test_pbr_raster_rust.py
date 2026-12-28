"""Tests for the Rust pbr_raster backend (pbr_raster_rust.py).

Core claim: same scene in, same image out (f32 vs f64, so within a
couple of sRGB code values), deterministic across thread counts, and
materially faster than the Python reference on the same scene.

Run: python3 contrib/ashen_easy/tests/test_pbr_raster_rust.py
     python3 -m pytest contrib/ashen_easy/tests/test_pbr_raster_rust.py
Skips (with the build command) if the .so has not been built.
"""
import pathlib
import sys
import time
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import pbr_raster as m            # noqa: E402
import pbr_raster_rust as mr      # noqa: E402


def scene():
    s = m.Scene(env=m.Environment.procedural_sky(width=256), ibl_intensity=1.0)
    s.add(m.plane(20), m.PBRMaterial("#22262c", roughness=0.18))
    s.add(m.sphere(0.5, 32, 24),
          m.PBRMaterial("#c9973f", roughness=0.25, metallic=1.0),
          position=(0, 0.5, 0))
    s.add(m.sphere(0.35, 28, 20), m.PBRMaterial("#b03030", roughness=0.45),
          position=(-1.1, 0.35, 0.3))
    s.add(m.box((0.7, 0.7, 0.7)), m.PBRMaterial("#3050a0", roughness=0.6),
          position=(1.05, 0.35, -0.2), rotate_y=0.5)
    s.add(m.cylinder(0.28, 1.1, 28),
          m.PBRMaterial("#888888", roughness=0.3, metallic=0.9),
          position=(0.2, 0.55, -1.2))
    s.add(m.box((1.6, 0.08, 0.08)),
          m.PBRMaterial("#000000", emissive="#ffb45e", emissive_strength=12),
          position=(0, 1.7, -0.8))
    s.light = m.DirectionalLight(direction=(0.4, 0.6, 0.3), intensity=3.0)
    s.point_lights = [m.PointLight(position=(-2, 2, 2), intensity=8)]
    return s


CAM = m.Camera(position=(0, 1.6, 4.5), look_at=(0, 0.5, 0))


@unittest.skipUnless(mr.available(), mr.build_hint())
class TestRustPBR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = scene()
        cls.py = m.render(cls.scene, CAM, width=320, height=180)
        cls.rs = mr.render_rust(cls.scene, CAM, width=320, height=180)

    def test_image_matches_python(self):
        a = self.py["image"].astype(int)
        b = self.rs["image"].astype(int)
        d = np.abs(a - b)
        self.assertEqual(b.shape, a.shape)
        self.assertLess(d.mean(), 0.05)                    # mean |diff|
        self.assertGreater((d.max(2) <= 1).mean(), 0.99)  # 99% within 1
        self.assertGreater((d.max(2) <= 2).mean(), 0.999)

    def test_passes_match_python(self):
        for key in ("albedo", "normal", "depth", "roughness", "metallic",
                    "ssao", "ssr_weight", "bloom", "shadow"):
            x, y = self.py["passes"][key], self.rs["passes"][key]
            self.assertEqual(y.shape, x.shape, key)
            fin = np.isfinite(x) & np.isfinite(y)
            self.assertLess(np.abs(x[fin] - y[fin]).mean(), 1e-3, key)
        self.assertLess(np.abs(self.py["hdr"] - self.rs["hdr"]).mean(), 1e-3)

    def test_deterministic_across_threads_and_tiles(self):
        one = mr.render_rust(self.scene, CAM, width=320, height=180,
                             threads=1)
        many = mr.render_rust(self.scene, CAM, width=320, height=180,
                              threads=4, tile=32)
        self.assertTrue(np.array_equal(one["image"], self.rs["image"]))
        self.assertTrue(np.array_equal(many["image"], self.rs["image"]))
        self.assertTrue(np.array_equal(one["hdr"], many["hdr"]))

    def test_toggles_and_tonemaps(self):
        for kw in (dict(bloom=False), dict(ssao=False), dict(ssr=False),
                   dict(background=False), dict(tonemap="reinhard"),
                   dict(tonemap="none"), dict(fog_density=0.05),
                   dict(exposure=1.7)):
            py = m.render(self.scene, CAM, width=160, height=90, **kw)
            rs = mr.render_rust(self.scene, CAM, width=160, height=90, **kw)
            d = np.abs(py["image"].astype(int) - rs["image"].astype(int))
            self.assertLess(d.mean(), 0.05, str(kw))
            self.assertGreater((d.max(2) <= 2).mean(), 0.999, str(kw))
        with self.assertRaises(ValueError):
            mr.render_rust(self.scene, CAM, width=32, height=18,
                           tonemap="filmic-ish")

    def test_empty_scene_background_only(self):
        s = m.Scene(env=m.Environment.procedural_sky(width=128))
        py = m.render(s, CAM, width=128, height=72)
        rs = mr.render_rust(s, CAM, width=128, height=72)
        d = np.abs(py["image"].astype(int) - rs["image"].astype(int))
        self.assertLessEqual(d.max(), 1)

    def test_faster_than_python_same_scene(self):
        # interleaved so machine load drift hits both sides equally
        py_t, rs_t = [], []
        for _ in range(3):
            t = time.perf_counter()
            m.render(self.scene, CAM, width=320, height=180)
            py_t.append(time.perf_counter() - t)
            t = time.perf_counter()
            mr.render_rust(self.scene, CAM, width=320, height=180)
            rs_t.append(time.perf_counter() - t)
        speedup = sorted(py_t)[1] / sorted(rs_t)[1]
        print(f"\n320x180 median python {sorted(py_t)[1]:.3f}s "
              f"rust {sorted(rs_t)[1]:.3f}s speedup {speedup:.2f}x")
        self.assertGreater(speedup, 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
