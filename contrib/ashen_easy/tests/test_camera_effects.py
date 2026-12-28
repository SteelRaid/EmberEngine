"""Tests for contrib/ashen_easy/camera_effects.py (stdlib unittest).

Ground truths are analytic: thin-lens CoC, kernel energy, constant-image
invariance, impulse streak/disc geometry, exact temporal average.

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_camera_effects.py -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_effects as ce  # noqa: E402

KW = dict(focus_distance=6.0, f_stop=1.8, focal_length_mm=85.0)


class TestThinLens(unittest.TestCase):
    def test_coc_zero_at_focus_and_grows_both_sides(self):
        depths = np.array([2.0, 4.0, 6.0, 10.0, 30.0, 500.0])
        coc = ce.circle_of_confusion(depths, image_width_px=640, **KW)
        self.assertAlmostEqual(coc[2], 0.0, places=9)
        self.assertTrue(coc[0] > coc[1] > 0)
        self.assertTrue(0 < coc[3] < coc[4] < coc[5])
        # far background saturates: 30m -> 500m grows far less than 2x
        self.assertLess(coc[5], coc[4] * 1.3)

    def test_coc_scales_inverse_fstop(self):
        a = ce.circle_of_confusion(12.0, **KW)
        b = ce.circle_of_confusion(12.0, **{**KW, "f_stop": 3.6})
        self.assertAlmostEqual(a / b, 2.0, places=6)

    def test_dof_limits_known_values(self):
        # 50mm f/2.8, c=0.029mm, focus 5m: hyperfocal ~30.8m,
        # near ~4.30m, far ~5.96m (standard DOF tables).
        lim = ce.dof_limits(focus_distance=5.0, f_stop=2.8,
                            focal_length_mm=50.0)
        self.assertAlmostEqual(lim["hyperfocal_m"], 30.84, delta=0.05)
        self.assertAlmostEqual(lim["near_m"], 4.30, delta=0.03)
        self.assertAlmostEqual(lim["far_m"], 5.96, delta=0.03)
        far_inf = ce.dof_limits(focus_distance=40.0, f_stop=2.8,
                                focal_length_mm=50.0)
        self.assertEqual(far_inf["far_m"], float("inf"))


class TestBokehKernel(unittest.TestCase):
    def test_energy_and_identity(self):
        for blades in (0, 5, 6, 8):
            k = ce.bokeh_kernel(7.0, blades=blades)
            self.assertAlmostEqual(k.sum(), 1.0, places=9)
            self.assertEqual(k.shape, (15, 15))
        self.assertEqual(ce.bokeh_kernel(0.2).tolist(), [[1.0]])

    def test_hexagon_cuts_disc_corners(self):
        disc = ce.bokeh_kernel(8.0, blades=0)
        hexa = ce.bokeh_kernel(8.0, blades=6)
        self.assertGreater((disc > 0).sum(), (hexa > 0).sum())
        self.assertTrue((hexa >= 0).all())

    def test_edge_brightness_makes_rim(self):
        plain = ce.bokeh_kernel(8.0)
        rim = ce.bokeh_kernel(8.0, edge_brightness=1.0)
        c = 8
        self.assertGreater(rim[c, c + 7] / rim[c, c],
                           plain[c, c + 7] / plain[c, c])
        self.assertAlmostEqual(rim.sum(), 1.0, places=9)


class TestDepthOfField(unittest.TestCase):
    def test_constant_image_exact_any_depth(self):
        rng = np.random.default_rng(1)
        img = np.tile([0.3, 0.5, 0.9, 0.7], (40, 60, 1))
        depth = rng.uniform(1.5, 40.0, (40, 60))
        out = ce.depth_of_field(img, depth, blades=6, **KW)
        np.testing.assert_allclose(out, img, atol=1e-9)

    def test_focus_plane_sharp_far_plane_blurred(self):
        yy, xx = np.mgrid[0:160, 0:320]   # CoC ~4.8px diameter at 320 wide
        checker = ((xx // 4 + yy // 4) % 2).astype(float)
        img = np.repeat(checker[..., None], 3, axis=2)
        sharp = ce.depth_of_field(img, np.full((160, 320), 6.0), **KW)
        np.testing.assert_allclose(sharp, img, atol=1e-9)
        blurred = ce.depth_of_field(img, np.full((160, 320), 30.0), **KW)
        self.assertLess(blurred[16:-16, 16:-16].std(),
                        img[16:-16, 16:-16].std() * 0.4)

    def test_highlight_forms_disc_of_coc_radius(self):
        img = np.zeros((81, 81, 3))
        img[40, 40] = 100.0                      # HDR point, far depth
        depth = np.full((81, 81), 30.0)
        out = ce.depth_of_field(img, depth, max_radius_px=20.0, **KW)
        coc_r = ce.circle_of_confusion(30.0, image_width_px=81, **KW) / 2
        lit = out[..., 0] > 0.01
        ys, xs = np.nonzero(lit)
        measured_r = max(xs.max() - 40, 40 - xs.min(),
                         ys.max() - 40, 40 - ys.min())
        self.assertAlmostEqual(measured_r, min(coc_r, 20.0), delta=2.0)
        # energy conserved (coverage-normalised scatter, interior point)
        self.assertAlmostEqual(out[..., 0].sum(), 100.0, delta=2.0)

    def test_no_mutation_and_errors(self):
        img = np.zeros((8, 8, 3))
        depth = np.full((8, 8), 6.0)
        ce.depth_of_field(img, depth, **KW)
        self.assertEqual(img.sum(), 0.0)
        with self.assertRaises(ce.CameraEffectError):
            ce.depth_of_field(img, np.full((4, 4), 6.0), **KW)
        with self.assertRaises(ce.CameraEffectError):
            ce.depth_of_field(img, np.full((8, 8), -1.0), **KW)
        with self.assertRaises(ce.CameraEffectError):
            ce.bokeh_kernel(5.0, blades=2)


class TestMotionBlur(unittest.TestCase):
    def test_impulse_streak_length_centroid_energy(self):
        img = np.zeros((41, 81, 3))
        img[20, 40] = 1.0
        out = ce.motion_blur(img, (20.0, 0.0), shutter=0.5)  # 10px streak
        row = out[20, :, 0]
        lit = np.nonzero(row > 0.005)[0]
        self.assertAlmostEqual(lit.max() - lit.min() + 1, 11, delta=2)
        centroid = (row * np.arange(81)).sum() / row.sum()
        self.assertAlmostEqual(centroid, 40.0, delta=0.6)
        self.assertAlmostEqual(out[..., 0].sum(), 1.0, delta=0.05)
        self.assertEqual(out[10].sum(), 0.0)     # no vertical bleed

    def test_constant_and_zero_shutter_identity(self):
        img = np.tile([0.2, 0.4, 0.6], (20, 30, 1))
        vel = np.zeros((20, 30, 2)); vel[..., 0] = 12.0
        np.testing.assert_allclose(ce.motion_blur(img, vel), img, atol=1e-9)
        noisy = np.random.default_rng(2).random((20, 30, 3))
        np.testing.assert_allclose(
            ce.motion_blur(noisy, (30.0, 5.0), shutter=0.0), noisy)

    def test_depth_weight_keeps_foreground_solid(self):
        img = np.zeros((21, 81, 3)); img[:, :41] = [1.0, 0.0, 0.0]
        img[:, 41:] = [0.0, 0.0, 1.0]
        depth = np.where(np.arange(81)[None, :] < 41, 2.0, 20.0)
        depth = np.repeat(depth, 21, axis=0)
        plain = ce.motion_blur(img, (16.0, 0.0), shutter=0.5)
        guarded = ce.motion_blur(img, (16.0, 0.0), shutter=0.5,
                                 depth=depth)
        # last foreground column: blue contamination much lower guarded
        self.assertLess(guarded[10, 40, 2], plain[10, 40, 2] * 0.5)

    def test_object_streak_extends_over_background(self):
        img = np.zeros((21, 81, 3)); img[8:13, 38:43] = [1.0, 0.0, 0.0]
        vel = np.zeros((21, 81, 2)); vel[8:13, 38:43] = (24.0, 0.0)
        depth = np.full((21, 81), 20.0); depth[8:13, 38:43] = 2.0
        out = ce.motion_blur(img, vel, shutter=0.5, depth=depth)
        # 12px streak: red must appear well right of the 38..42 silhouette
        self.assertGreater(out[10, 48, 0], 0.15)
        self.assertGreater(out[10, 33, 0], 0.15)
        self.assertEqual(out[2, 48, 0], 0.0)    # no vertical bleed
        const = np.tile([0.3, 0.5, 0.9], (21, 81, 1))
        np.testing.assert_allclose(
            ce.motion_blur(const, vel, depth=depth), const, atol=1e-9)

    def test_frames_exact_average_and_weights(self):
        a = np.zeros((4, 4, 3)); b = np.ones((4, 4, 3))
        np.testing.assert_allclose(ce.motion_blur_frames([a, b]), 0.5)
        np.testing.assert_allclose(
            ce.motion_blur_frames([a, b], weights=[3, 1]), 0.25)
        with self.assertRaises(ce.CameraEffectError):
            ce.motion_blur_frames([])
        with self.assertRaises(ce.CameraEffectError):
            ce.motion_blur(a, (1.0, 2.0, 3.0))


class TestAnamorphicAndShutter(unittest.TestCase):
    def test_ratio_oval_extents_area_preserved(self):
        tall = ce.bokeh_kernel(8.0, ratio=0.5)
        wide = ce.bokeh_kernel(8.0, ratio=2.0)
        self.assertGreater(tall.shape[0], tall.shape[1] * 1.8)
        self.assertGreater(wide.shape[1], wide.shape[0] * 1.8)
        for k in (tall, wide):
            self.assertAlmostEqual(k.sum(), 1.0, places=9)

    def test_shutter_position_centroids(self):
        img = np.zeros((21, 101, 3)); img[10, 50] = 1.0
        cents = {}
        for pos in ("end", "center", "start"):
            out = ce.motion_blur(img, (20.0, 0.0), shutter=0.5,
                                 shutter_position=pos)
            row = out[10, :, 0]
            cents[pos] = (row * np.arange(101)).sum() / row.sum()
        # 10px streak: end [40,50], centre [45,55], start [50,60]
        self.assertAlmostEqual(cents["end"], 45.0, delta=0.6)
        self.assertAlmostEqual(cents["center"], 50.0, delta=0.6)
        self.assertAlmostEqual(cents["start"], 55.0, delta=0.6)

    def test_shutter_curve_and_acceleration(self):
        img = np.zeros((21, 101, 3)); img[10, 50] = 1.0
        # triangle curve concentrates exposure mid-streak
        uni = ce.motion_blur(img, (20.0, 0.0), shutter=0.5)
        tri = ce.motion_blur(img, (20.0, 0.0), shutter=0.5,
                             shutter_curve="triangle")
        self.assertGreater(tri[10, 50, 0], uni[10, 50, 0] * 1.3)
        # acceleration from rest, shutter start: mean offset a*S^2/6
        out = ce.motion_blur(img, (0.0, 0.0), shutter=0.5,
                             shutter_position="start",
                             acceleration=(80.0, 0.0))
        row = out[10, :, 0]
        cent = (row * np.arange(101)).sum() / row.sum()
        self.assertAlmostEqual(cent, 50.0 + 80.0 * 0.25 / 6.0, delta=0.6)
        with self.assertRaises(ce.CameraEffectError):
            ce.motion_blur(img, (20.0, 0.0), shutter_position="middle")
        with self.assertRaises(ce.CameraEffectError):
            ce.motion_blur(img, (20.0, 0.0), shutter_curve=[1.0, 2.0])


class TestLensDistortion(unittest.TestCase):
    KW2 = dict(image_shape=(240, 320), k1=-0.3, k2=0.1,
               p1=0.01, p2=-0.005)

    def test_points_roundtrip_and_barrel_direction(self):
        pts = np.array([[0., 0.], [319., 0.], [160., 120.],
                        [319., 239.], [40., 200.]])
        d = ce.distort_points(pts, **self.KW2)
        back = ce.undistort_points(d, **self.KW2)
        np.testing.assert_allclose(back, pts, atol=1e-6)
        centre = np.array([159.5, 119.5])
        # barrel: corner pulled toward centre; centre unmoved
        self.assertLess(np.linalg.norm(d[1] - centre),
                        np.linalg.norm(pts[1] - centre) * 0.85)
        pin = ce.distort_points(pts, image_shape=(240, 320), k1=0.3)
        self.assertGreater(np.linalg.norm(pin[1] - centre),
                           np.linalg.norm(pts[1] - centre))

    def test_image_warp_roundtrip_and_fit(self):
        yy, xx = np.mgrid[0:120, 0:160].astype(float)
        img = np.stack([xx / 160, yy / 120,
                        0.5 + 0.5 * np.sin(xx / 9.0)], axis=2)
        bar = ce.lens_distortion(img, k1=-0.25)
        self.assertGreater((bar.max(2) == 0).mean(), 0.05)  # black wedges
        rec = ce.lens_distortion(bar, k1=-0.25, mode="undistort")
        self.assertLess(np.abs(rec[35:-35, 45:-45]
                               - img[35:-35, 45:-45]).max(), 0.05)
        fit = ce.lens_distortion(img, k1=-0.25, fit=True)
        self.assertEqual((fit.max(2) == 0).mean(), 0.0)
        ident = ce.lens_distortion(img)          # zero coeffs = identity
        np.testing.assert_allclose(ident, img, atol=1e-9)

    def test_dispersion_splits_channels_radially(self):
        img = np.zeros((201, 201, 3)); img[100, 170] = 10.0
        out = ce.lens_distortion(img, k1=-0.2, dispersion=0.02)
        cents = []
        for c in range(3):
            ch = out[..., c]
            cents.append((ch.sum(0) * np.arange(201)).sum() / ch.sum())
        self.assertLess(cents[0], cents[1] - 0.4)   # red inside green
        self.assertGreater(cents[2], cents[1] + 0.4)  # blue outside
        with self.assertRaises(ce.CameraEffectError):
            ce.lens_distortion(img, mode="fisheye")


class TestRollingShutter(unittest.TestCase):
    def test_velocity_skew_slope_exact(self):
        img = np.zeros((101, 201, 3)); img[:, 100] = 1.0
        out = ce.rolling_shutter(img, (40.0, 0.0), readout=1.0)
        cents = []
        for r in (0, 50, 100):
            row = out[r, :, 0]
            cents.append((row * np.arange(201)).sum() / row.sum())
        # middle line at frame instant; top -20px, bottom +20px
        np.testing.assert_allclose(cents, [80, 100, 120], atol=0.6)
        rev = ce.rolling_shutter(img, (40.0, 0.0), readout=1.0,
                                 direction="bottom_to_top")
        row = rev[0, :, 0]
        self.assertAlmostEqual((row * np.arange(201)).sum() / row.sum(),
                               120.0, delta=0.6)
        const = np.tile([0.3, 0.5, 0.9], (30, 40, 1))
        np.testing.assert_allclose(
            ce.rolling_shutter(const, (25.0, 3.0), shutter=0.5),
            const, atol=1e-9)

    def test_frames_exact_jello_and_exposure(self):
        frames = []
        for i in range(11):
            f = np.zeros((101, 201, 3)); f[:, 60 + i * 8] = 1.0
            frames.append(f)
        out = ce.rolling_shutter_frames(frames, readout=1.0)
        cents = []
        for r in (0, 50, 100):
            row = out[r, :, 0]
            cents.append((row * np.arange(201)).sum() / row.sum())
        np.testing.assert_allclose(cents, [60, 100, 140], atol=0.6)
        # readout 0 = global shutter = first frame everywhere
        glob = ce.rolling_shutter_frames(frames, readout=0.0)
        np.testing.assert_allclose(glob, frames[0], atol=1e-9)
        # per-line exposure smears the line along its motion
        exp = ce.rolling_shutter_frames(frames, readout=1.0, exposure=0.25)
        lit = np.nonzero(exp[50, :, 0] > 0.01)[0]
        self.assertGreater(lit.max() - lit.min(), 15)  # 0.25*80px smear
        with self.assertRaises(ce.CameraEffectError):
            ce.rolling_shutter_frames(frames[:1])
        with self.assertRaises(ce.CameraEffectError):
            ce.rolling_shutter(frames[0], (1.0, 0.0), direction="diagonal")


if __name__ == "__main__":
    unittest.main()
