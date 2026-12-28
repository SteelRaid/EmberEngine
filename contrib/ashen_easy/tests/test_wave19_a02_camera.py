"""Wave19 A02 tests: DOF + lens shift + overscan in render_camera.

Ground truths are analytic where possible: aperture diameter from
focal/f-stop, polygon-aperture containment, overscan centre-window
rays identical to the plain frame (so the crop reproduces the plain
render at the same seed), shift = exact pixel offset with verticals
parallel, and small real renders where the focus plane stays sharp
while foreground/background blur (gradient energy), f/64 collapses
to the pinhole image, and workers>1 is bit-identical.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_wave19_a02_camera.py -v
"""
import math
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_projection as cp  # noqa: E402
import pathtrace as pt  # noqa: E402

EYE, TGT = (0.0, 0.0, 1.4), (0.0, 10.0, 1.4)


def scene():
    return pt.Scene(
        spheres=[
            pt.Sphere((0.0, 5.0, 1.4), 0.55,
                      pt.Material("#c33d21", roughness=0.35,
                                  emission=(0.55, 0.08, 0.03))),
            pt.Sphere((-0.45, 1.4, 1.2), 0.13,
                      pt.Material("#ffd9a0", roughness=0.5,
                                  emission=(2.4, 1.5, 0.6))),
            pt.Sphere((1.4, 12.0, 2.0), 0.7,
                      pt.Material("#7fd4ff", roughness=0.5,
                                  emission=(0.2, 0.7, 1.4))),
        ],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material("#b8b0a0", roughness=0.9),
                         checker=("#3a3f46", 1.0))],
        sky_horizon=(0.10, 0.12, 0.16), sky_zenith=(0.05, 0.08, 0.18),
        sun_power=1.4)


class TestAperture(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(cp.aperture_diameter(cp.CameraSpec()), 0.0)
        self.assertEqual(cp.aperture_sample(cp.CameraSpec(),
                                            random.Random(1)), (0.0, 0.0))

    def test_diameter_from_fov_and_fstop(self):
        spec = cp.CameraSpec(fov_deg=32, focus_distance=5.0, f_stop=1.4)
        focal_mm = 24.0 / (2 * math.tan(math.radians(16)))
        self.assertAlmostEqual(cp.aperture_diameter(spec),
                               focal_mm / 1.4 / 1000.0, places=12)
        stopped = cp.CameraSpec(fov_deg=32, focus_distance=5.0, f_stop=2.8)
        self.assertAlmostEqual(cp.aperture_diameter(stopped) * 2,
                               cp.aperture_diameter(spec), places=12)

    def test_diameter_override_and_explicit_focal(self):
        spec = cp.CameraSpec(focus_distance=5.0, f_stop=1.4,
                             aperture_diameter_m=0.05)
        self.assertEqual(cp.aperture_diameter(spec), 0.05)
        spec = cp.CameraSpec(focus_distance=5.0, f_stop=2.0,
                             focal_length_mm=100.0)
        self.assertAlmostEqual(cp.aperture_diameter(spec), 0.05, places=12)

    def test_disc_samples_inside_radius(self):
        spec = cp.CameraSpec(focus_distance=5.0, aperture_diameter_m=0.04)
        rng = random.Random(7)
        pts = [cp.aperture_sample(spec, rng) for _ in range(4000)]
        self.assertTrue(all(math.hypot(x, y) <= 0.02 + 1e-12
                            for x, y in pts))
        # uniform disc: E[r^2] = R^2/2
        mean_r2 = sum(x * x + y * y for x, y in pts) / len(pts)
        self.assertAlmostEqual(mean_r2, 0.02 ** 2 / 2, delta=0.02 ** 2 * 0.06)

    def test_hexagon_samples_inside_polygon(self):
        spec = cp.CameraSpec(focus_distance=5.0, aperture_diameter_m=0.04,
                             blades=6)
        rng = random.Random(7)
        for _ in range(4000):
            x, y = cp.aperture_sample(spec, rng)
            r, theta = math.hypot(x, y), math.atan2(y, x)
            sector = 2 * math.pi / 6
            phase = (theta % sector) - sector / 2
            self.assertLessEqual(
                r, 0.02 * math.cos(math.pi / 6) / math.cos(phase) + 1e-12)

    def test_ratio_makes_oval(self):
        spec = cp.CameraSpec(focus_distance=5.0, aperture_diameter_m=0.04,
                             aperture_ratio=4.0)
        rng = random.Random(7)
        pts = np.array([cp.aperture_sample(spec, rng) for _ in range(4000)])
        self.assertGreater(pts[:, 0].std(), 3.0 * pts[:, 1].std())

    def test_invalid_dof_values(self):
        for kw in ({"focus_distance": 0}, {"focus_distance": -1},
                   {"f_stop": 0.1}, {"blades": 2}, {"blades": 1},
                   {"aperture_ratio": 0}, {"overscan": -0.1},
                   {"overscan": 0.9},
                   {"type": "panoramic", "overscan": 0.1}):
            with self.assertRaises(cp.CameraProjectionError, msg=str(kw)):
                cp.CameraSpec(**kw)


class TestOverscan(unittest.TestCase):
    def test_window_math(self):
        win = cp.overscan_window(cp.CameraSpec(overscan=0.08), 1280, 720)
        self.assertEqual((win["width"], win["height"]), (1484, 836))
        self.assertEqual(win["crop"], (102, 58, 1382, 778))
        self.assertEqual(win["spec"].overscan, 0.0)
        plain = cp.overscan_window(cp.CameraSpec(), 1280, 720)
        self.assertEqual((plain["width"], plain["crop"]),
                         (1280, (0, 0, 1280, 720)))

    def test_centre_window_rays_identical_with_shift(self):
        spec = cp.CameraSpec(fov_deg=40, shift_x=0.07, shift_y=-0.11,
                             overscan=0.1)
        win = cp.overscan_window(spec, 160, 90)
        _, plain_dirs, _ = cp.camera_rays(spec, 160, 90, eye=EYE, target=TGT)
        _, full_dirs, _ = cp.camera_rays(win["spec"], win["width"],
                                         win["height"], eye=EYE, target=TGT)
        x0, y0, x1, y1 = win["crop"]
        self.assertTrue(np.allclose(full_dirs[y0:y1, x0:x1], plain_dirs,
                                    atol=1e-12))

    def test_ortho_overscan_rays_identical(self):
        spec = cp.CameraSpec(type="orthographic", ortho_scale=9.0,
                             shift_x=0.05, shift_y=0.03, overscan=0.1)
        win = cp.overscan_window(spec, 160, 90)
        o1, d1, _ = cp.camera_rays(spec, 160, 90, eye=EYE, target=TGT)
        o2, d2, _ = cp.camera_rays(win["spec"], win["width"], win["height"],
                                   eye=EYE, target=TGT)
        x0, y0, x1, y1 = win["crop"]
        self.assertTrue(np.allclose(o2[y0:y1, x0:x1], o1, atol=1e-12))
        self.assertTrue(np.allclose(d2[y0:y1, x0:x1], d1, atol=1e-12))

    def test_crop_rejects_wrong_size(self):
        with self.assertRaises(cp.CameraProjectionError):
            cp.crop_overscan(np.zeros((90, 160, 3)),
                             cp.CameraSpec(overscan=0.1), 160, 90)


class TestRenderCombined(unittest.TestCase):
    KW = dict(eye=EYE, target=TGT, spp=3, seed=11, max_depth=3)

    def test_overscan_crop_reproduces_plain_render(self):
        base = dict(fov_deg=40, shift_x=0.06, shift_y=0.1)
        full = cp.render_camera(scene(), cp.CameraSpec(overscan=0.1, **base),
                                128, 72, **self.KW)
        plain = cp.render_camera(scene(), cp.CameraSpec(**base),
                                 128, 72, **self.KW)
        crop = cp.crop_overscan(full, cp.CameraSpec(overscan=0.1, **base),
                                128, 72)
        self.assertLess(float(np.abs(crop - plain).max()), 1e-9)

    def test_dof_shift_overscan_crop_reproduces_plain(self):
        base = dict(fov_deg=34, shift_x=0.05, shift_y=0.12,
                    focus_distance=5.0, f_stop=1.4, blades=6)
        full = cp.render_camera(scene(), cp.CameraSpec(overscan=0.1, **base),
                                128, 72, **self.KW)
        plain = cp.render_camera(scene(), cp.CameraSpec(**base),
                                 128, 72, **self.KW)
        crop = cp.crop_overscan(full, cp.CameraSpec(overscan=0.1, **base),
                                128, 72)
        self.assertLess(float(np.abs(crop - plain).max()), 1e-9)
        self.assertTrue(np.isfinite(full).all())

    def test_workers_bit_identical(self):
        spec = cp.CameraSpec(fov_deg=34, focus_distance=5.0, f_stop=1.4,
                             blades=6, overscan=0.1)
        a = cp.render_camera(scene(), spec, 96, 54, **self.KW)
        b = cp.render_camera(scene(), spec, 96, 54, workers=3, **self.KW)
        self.assertTrue(np.array_equal(a, b))

    def test_shift_exact_and_verticals_parallel(self):
        spec = cp.CameraSpec(fov_deg=40, shift_x=0.1, shift_y=0.15)
        base = cp.CameraSpec(fov_deg=40)
        p0 = cp.project(base, (0, 5, 1.4), 640, 360, eye=EYE, target=TGT)
        p1 = cp.project(spec, (0, 5, 1.4), 640, 360, eye=EYE, target=TGT)
        self.assertAlmostEqual(p1["px"] - p0["px"], -64.0, places=9)
        # shift_y>0 = view up, content moves down-frame
        self.assertAlmostEqual(p1["py"] - p0["py"], 54.0, places=9)
        # a world-vertical column stays vertical under shift (no tilt)
        lo = cp.project(spec, (1.5, 5, 0.0), 640, 360, eye=EYE, target=TGT)
        hi = cp.project(spec, (1.5, 5, 4.0), 640, 360, eye=EYE, target=TGT)
        self.assertAlmostEqual(lo["px"], hi["px"], places=9)

    def test_dof_focus_sharp_foreground_blurs(self):
        kw = dict(eye=EYE, target=TGT, spp=16, seed=5, max_depth=2)
        pin = cp.render_camera(scene(), cp.CameraSpec(fov_deg=34),
                               256, 144, **kw)
        dof = cp.render_camera(
            scene(),
            cp.CameraSpec(fov_deg=34, focus_distance=5.0, f_stop=1.0,
                          blades=6),
            256, 144, **kw)

        def grad(img, box):
            # 3x3-smoothed gradient: sampling noise must not count
            # as sharpness (DOF decorrelates per-pixel noise)
            x0, y0, x1, y1 = box
            lum = img[y0:y1, x0:x1].mean(axis=2)
            lum = (lum[:-2, :-2] + lum[:-2, 1:-1] + lum[:-2, 2:]
                   + lum[1:-1, :-2] + lum[1:-1, 1:-1] + lum[1:-1, 2:]
                   + lum[2:, :-2] + lum[2:, 1:-1] + lum[2:, 2:]) / 9.0
            # peak (p99) gradient: mean |grad| is blur-invariant
            # (total variation), peak edge slope is not
            g = np.abs(np.diff(lum, axis=1))[:-1, :] \
                + np.abs(np.diff(lum, axis=0))[:, :-1]
            return float(np.percentile(g, 99))

        # hero sphere at focus (centre), fg orb lower-left, bg orb right
        focus_box = (110, 55, 146, 90)
        fg_box = (20, 78, 85, 140)
        self.assertGreater(grad(dof, focus_box), 0.55 * grad(pin, focus_box))
        self.assertLess(grad(dof, fg_box), 0.75 * grad(pin, fg_box))

    def test_small_aperture_collapses_to_pinhole(self):
        kw = dict(eye=EYE, target=TGT, spp=4, seed=5, max_depth=2)
        pin = cp.render_camera(scene(), cp.CameraSpec(fov_deg=34),
                               128, 72, **kw)
        tiny = cp.render_camera(
            scene(),
            cp.CameraSpec(fov_deg=34, focus_distance=5.0,
                          aperture_diameter_m=1e-6),
            128, 72, **kw)
        # aperture sampling consumes RNG, so per-pixel noise differs;
        # the images must agree in mean (same estimator, ~zero hole)
        self.assertLess(float(np.abs(pin - tiny).mean()), 0.07)


if __name__ == "__main__":
    unittest.main()
