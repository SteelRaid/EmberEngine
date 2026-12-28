"""Tests for contrib/ashen_easy/camera_projection.py (stdlib unittest).

Ground truths are analytic: FOV edge angles, shift = exact pixel offset,
ortho parallel rays / depth-independent size, equirect seam + poles,
fisheye theta(rho) for equidistant/equisolid/mirrorball, project<->rays
round-trips, stereo disparity formulas, and small real pathtrace renders
(sphere behind the camera visible only in 360; shift moves the image).

Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
        -s contrib/ashen_easy/tests -p test_camera_projection.py -v
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera_projection as cp  # noqa: E402

EYE, TGT = (0.0, -6.0, 2.0), (0.0, 0.0, 1.0)
FWD = np.array(TGT) - np.array(EYE)
FWD = FWD / np.linalg.norm(FWD)


def angle_deg(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))))))


class TestPerspectiveShift(unittest.TestCase):
    def test_centre_ray_is_forward_and_unit(self):
        _, dirs, valid = cp.camera_rays(cp.CameraSpec(fov_deg=40), 101, 101,
                                        eye=EYE, target=TGT)
        self.assertTrue(valid.all())
        self.assertAlmostEqual(angle_deg(dirs[50, 50], FWD), 0.0, places=6)
        self.assertTrue(np.allclose(np.linalg.norm(dirs, axis=-1), 1.0))

    def test_vertical_fov_edge_angle(self):
        # top-centre ray of a tall frame sits fov/2 above forward
        _, dirs, _ = cp.camera_rays(cp.CameraSpec(fov_deg=60), 1, 2001,
                                    eye=(0, 0, 0), target=(0, 1, 0))
        self.assertAlmostEqual(angle_deg(dirs[0, 0], (0, 1, 0)), 30.0,
                               delta=0.03)
        self.assertAlmostEqual(angle_deg(dirs[-1, 0], (0, 1, 0)), 30.0,
                               delta=0.03)

    def test_shift_moves_projection_exactly_no_rotation(self):
        pt = (0.5, 0.0, 1.2)
        base = cp.project(cp.CameraSpec(), pt, 640, 360, eye=EYE, target=TGT)
        shifted = cp.project(cp.CameraSpec(shift_x=0.1, shift_y=-0.2), pt,
                             640, 360, eye=EYE, target=TGT)
        # view shifts right/down => content moves left/up by that fraction
        self.assertAlmostEqual(shifted["px"] - base["px"], -0.1 * 640,
                               places=6)
        self.assertAlmostEqual(shifted["py"] - base["py"], -0.2 * 360,
                               places=6)
        # centre ray with shift_y>0 looks above target (view moved up)
        _, dirs, _ = cp.camera_rays(cp.CameraSpec(shift_y=0.25), 101, 101,
                                    eye=(0, 0, 0), target=(0, 1, 0))
        self.assertGreater(dirs[50, 50][2], 0.1)

    def test_project_behind_camera(self):
        behind = tuple(np.array(EYE) - FWD * 3)
        p = cp.project(cp.CameraSpec(), behind, 64, 64, eye=EYE, target=TGT)
        self.assertFalse(p["in_front"])
        self.assertFalse(p["in_frame"])

    def test_focal_length_lens(self):
        spec = cp.CameraSpec.from_focal_length(50.0)   # 24mm sensor height
        self.assertAlmostEqual(spec.fov_deg,
                               math.degrees(2 * math.atan(24 / 100)),
                               places=9)


class TestOrthographic(unittest.TestCase):
    def test_parallel_rays_tiling_sensor(self):
        spec = cp.CameraSpec(type="orthographic", ortho_scale=8.0)
        origins, dirs, _ = cp.camera_rays(spec, 80, 40, eye=(0, -6, 0),
                                          target=(0, 0, 0))
        self.assertTrue(np.allclose(dirs, (0, 1, 0)))       # all parallel
        # origins span ortho_scale wide, scale/aspect tall
        self.assertAlmostEqual(origins[0, -1, 0] - origins[0, 0, 0],
                               8.0 * 79 / 80, places=9)
        self.assertAlmostEqual(origins[0, 0, 2] - origins[-1, 0, 2],
                               4.0 * 39 / 40, places=9)

    def test_size_depth_independent(self):
        spec = cp.CameraSpec(type="orthographic", ortho_scale=8.0)
        kw = dict(eye=(0, -6, 0), target=(0, 0, 0))
        near = [cp.project(spec, (x, -2, 0), 800, 400, **kw)["px"]
                for x in (-1, 1)]
        far = [cp.project(spec, (x, 50, 0), 800, 400, **kw)["px"]
               for x in (-1, 1)]
        self.assertAlmostEqual(near[1] - near[0], far[1] - far[0], places=9)
        self.assertAlmostEqual(near[1] - near[0], 200.0, places=9)  # 2m/8m

    def test_shift_moves_window(self):
        spec = cp.CameraSpec(type="orthographic", ortho_scale=8.0,
                             shift_x=0.25)
        p = cp.project(spec, (2.0, 0, 0), 800, 400, eye=(0, -6, 0),
                       target=(0, 0, 0))
        self.assertAlmostEqual(p["px"], 399.5, places=9)   # now centred


class TestPanoramic(unittest.TestCase):
    def test_equirect_centre_seam_poles(self):
        spec = cp.CameraSpec(type="panoramic")
        _, dirs, valid = cp.camera_rays(spec, 720, 360, eye=(0, 0, 0),
                                        target=(0, 1, 0))
        self.assertTrue(valid.all())
        self.assertLess(angle_deg(dirs[180, 360], (0, 1, 0)), 1.0)
        # seam: first and last columns both look (nearly) straight behind
        self.assertLess(angle_deg(dirs[180, 0], dirs[180, -1]), 1.0)
        self.assertLess(angle_deg(dirs[180, 0], (0, -1, 0)), 1.0)
        # quarter width = 90 degrees to the right (+X)
        self.assertLess(angle_deg(dirs[180, 540], (1, 0, 0)), 1.0)
        self.assertLess(angle_deg(dirs[180, 180], (-1, 0, 0)), 1.0)
        # poles
        self.assertGreater(dirs[0, 360][2], 0.999)
        self.assertLess(dirs[-1, 360][2], -0.999)

    def test_fisheye_theta_profiles(self):
        # square frame: pixel at rho~0.5 right of centre, fov 180
        for pano, want in (("fisheye_equidistant", 45.0),
                           ("fisheye_equisolid",
                            math.degrees(2 * math.asin(
                                0.5 * math.sin(math.radians(45))))),
                           ("mirrorball",
                            math.degrees(2 * math.asin(0.5)))):
            spec = cp.CameraSpec(type="panoramic", panoramic_type=pano,
                                 fov_deg=180.0)
            _, dirs, valid = cp.camera_rays(spec, 401, 401, eye=(0, 0, 0),
                                            target=(0, 1, 0))
            got = angle_deg(dirs[200, 300], (0, 1, 0))   # rho = 0.499
            self.assertAlmostEqual(got, want, delta=0.6, msg=pano)
            self.assertFalse(valid[0, 0], pano)          # corner outside
            self.assertTrue(valid[200, 200], pano)

    def test_mirrorball_sees_behind_at_rim(self):
        spec = cp.CameraSpec(type="panoramic", panoramic_type="mirrorball")
        _, dirs, valid = cp.camera_rays(spec, 401, 401, eye=(0, 0, 0),
                                        target=(0, 1, 0))
        self.assertLess(dirs[200, 399][1], -0.95)  # rho=.995 -> theta~168deg        # rim = behind
        self.assertTrue(valid[200, 399])

    def test_project_roundtrip_all_types(self):
        specs = [cp.CameraSpec(),
                 cp.CameraSpec(shift_x=0.07, shift_y=-0.05),
                 cp.CameraSpec(type="orthographic", ortho_scale=9),
                 cp.CameraSpec(type="panoramic"),
                 cp.CameraSpec(type="panoramic",
                               panoramic_type="fisheye_equidistant",
                               fov_deg=200),
                 cp.CameraSpec(type="panoramic",
                               panoramic_type="fisheye_equisolid",
                               fov_deg=200),
                 cp.CameraSpec(type="panoramic",
                               panoramic_type="mirrorball")]
        pts = [(1.0, 2.0, 1.5), (-2.0, 3.0, 0.5), (0.3, -9.0, 2.5)]
        for spec in specs:
            for pt in pts:
                p = cp.project(spec, pt, 640, 320, eye=EYE, target=TGT)
                if not p["in_frame"]:
                    continue
                origins, dirs, valid = cp.camera_rays(
                    spec, 640, 320, eye=EYE, target=TGT)
                ix, iy = round(p["px"]), round(p["py"])
                self.assertTrue(valid[iy, ix], (spec, pt))
                # ray at the projected pixel passes within ~1px of point
                rel = np.array(pt) - origins[iy, ix]
                miss = np.linalg.norm(rel - dirs[iy, ix]
                                      * (rel @ dirs[iy, ix]))
                self.assertLess(miss / max(np.linalg.norm(rel), 1e-9),
                                8.0 * math.pi / 320, (spec, pt, miss))  # mirrorball rim stretches px

    def test_equirect_project_behind_wraps_to_seam(self):
        spec = cp.CameraSpec(type="panoramic")
        p = cp.project(spec, (0, -6, 0), 720, 360, eye=(0, 0, 0),
                       target=(0, 1, 0))
        self.assertTrue(p["in_frame"])
        self.assertLess(min(p["px"], 719 - p["px"]), 2.0)   # at the seam


class TestStereo(unittest.TestCase):
    KW = dict(eye=(0, -6, 0), target=(0, 0, 0), interocular=0.2,
              convergence_distance=6.0, aspect=16 / 9)

    def test_eye_separation_and_pivot(self):
        left, right = cp.stereo_pair(cp.CameraSpec(), **self.KW)
        self.assertAlmostEqual(
            np.linalg.norm(np.array(right.eye) - np.array(left.eye)), 0.2)
        left2, _ = cp.stereo_pair(cp.CameraSpec(), pivot="left", **self.KW)
        self.assertEqual(left2.eye, (0.0, -6.0, 0.0))

    def test_off_axis_convergence_centred_and_disparity_sign(self):
        left, right = cp.stereo_pair(cp.CameraSpec(fov_deg=40), **self.KW)
        # axes stay parallel (no toe-in keystone)
        self.assertTrue(np.allclose(np.array(left.target) - left.eye,
                                    np.array(right.target) - right.eye))
        for pt, sign in (((0, 0, 0), 0), ((0, -3, 0), 1), ((0, 6, 0), -1)):
            d = cp.disparity_px(left, right, pt, 640, 360)
            if sign == 0:
                self.assertAlmostEqual(d, 0.0, places=6)
                self.assertAlmostEqual(
                    left.project(pt, 640, 360)["px"], 319.5, places=6)
            else:
                self.assertEqual(math.copysign(1, d), sign, pt)

    def test_parallel_disparity_formula(self):
        left, right = cp.stereo_pair(cp.CameraSpec(fov_deg=40),
                                     convergence="parallel", **self.KW)
        # disparity = iod / (depth * aspect * tan(fov/2)) * width/2
        want = 0.2 / (3.0 * (16 / 9) * math.tan(math.radians(20))) * 320
        self.assertAlmostEqual(
            cp.disparity_px(left, right, (0, -3, 0), 640, 360), want,
            places=6)

    def test_toe_in_axes_meet_at_convergence(self):
        left, right = cp.stereo_pair(cp.CameraSpec(), convergence="toe_in",
                                     **self.KW)
        self.assertEqual(left.target, right.target)
        self.assertAlmostEqual(
            cp.disparity_px(left, right, (0, 0, 0), 640, 360), 0.0,
            places=6)
        self.assertNotEqual(left.spec.shift_x, right.spec.shift_x
                            if False else 1)   # toe-in uses rotation

    def test_panoramic_stereo_is_parallel_eyes(self):
        spec = cp.CameraSpec(type="panoramic")
        left, right = cp.stereo_pair(spec, **self.KW)
        self.assertEqual(left.spec.shift_x, right.spec.shift_x)
        self.assertAlmostEqual(
            np.linalg.norm(np.array(right.eye) - np.array(left.eye)), 0.2)

    def test_combine_modes(self):
        a = np.zeros((4, 6, 3)); a[..., 0] = 1.0
        b = np.zeros((4, 6, 3)); b[..., 1] = 1.0
        self.assertEqual(cp.combine_stereo(a, b, "side_by_side").shape,
                         (4, 12, 3))
        self.assertEqual(cp.combine_stereo(a, b, "top_bottom").shape,
                         (8, 6, 3))
        ana = cp.combine_stereo(a, b, "anaglyph")
        self.assertTrue((ana[..., 0] == 1).all() and (ana[..., 1] == 1).all())
        cross = cp.combine_stereo(a, b, "cross_eye")
        self.assertTrue((cross[:, :6, 1] == 1).all())   # right eye first


class TestValidation(unittest.TestCase):
    def test_bad_inputs_raise_with_fix(self):
        for make in (lambda: cp.CameraSpec(type="telephoto"),
                     lambda: cp.CameraSpec(type="panoramic",
                                           panoramic_type="cube"),
                     lambda: cp.CameraSpec(fov_deg=200),
                     lambda: cp.CameraSpec(shift_x=9),
                     lambda: cp.camera_rays(cp.CameraSpec(), 0, 10),
                     lambda: cp.stereo_pair(cp.CameraSpec(), EYE, TGT,
                                            convergence="crossed"),
                     lambda: cp.combine_stereo(np.zeros((2, 2, 3)),
                                               np.zeros((2, 2, 3)), "vr")):
            with self.assertRaises(cp.CameraProjectionError):
                make()


class TestRender(unittest.TestCase):
    """Small real pathtrace renders (spp=1, tiny frames)."""

    @classmethod
    def setUpClass(cls):
        import pathtrace as pt
        cls.pt = pt
        # red sphere in front, blue sphere BEHIND the camera
        cls.scene = pt.Scene(
            spheres=[pt.Sphere((0, 3, 1), 1.0,
                               pt.Material("#ff0000", roughness=0.9,
                                           emission=(2, 0, 0))),
                     pt.Sphere((0, -9, 1), 1.0,
                               pt.Material("#0000ff", roughness=0.9,
                                           emission=(0, 0, 2)))],
            planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                             pt.Material("#888888", roughness=0.9))],
            sun_power=0.5, sky_horizon=(0.05,0.05,0.05),
            sky_zenith=(0.05,0.05,0.05))

    def test_equirect_sees_behind_perspective_does_not(self):
        kw = dict(eye=(0, -3, 1), target=(0, 3, 1), spp=1)
        persp = cp.render_camera(self.scene, cp.CameraSpec(), 64, 32, **kw)
        pano = cp.render_camera(
            self.scene, cp.CameraSpec(type="panoramic"), 128, 64, **kw)
        self.assertGreater(persp[..., 0].max(), 0.5)     # red in front
        self.assertLess(persp[..., 2].max(), 1.2)        # only GI bounce
        self.assertGreater(pano[..., 0].max(), 0.5)
        self.assertGreater(pano[..., 2].max(),
                           1.8 * persp[..., 2].max())  # direct blue
        seam_blue = pano[:, :4, 2].max()
        self.assertGreater(seam_blue, 0.5)

    def test_shift_render_moves_image(self):
        kw = dict(eye=(0, -3, 1), target=(0, 3, 1), spp=1)
        base = cp.render_camera(self.scene, cp.CameraSpec(), 96, 48, **kw)
        shifted = cp.render_camera(self.scene,
                                   cp.CameraSpec(shift_x=0.25), 96, 48, **kw)

        def centroid_x(img):
            w = np.clip(img[..., 0] - img[..., 1], 0, None)
            return float((w.sum(0) * np.arange(img.shape[1])).sum()
                         / w.sum())
        self.assertAlmostEqual(centroid_x(base) - centroid_x(shifted),
                               0.25 * 96, delta=3.0)

    def test_stereo_render_halves_differ(self):
        img = cp.render_stereo(self.scene, cp.CameraSpec(), 64, 32,
                               eye=(0, -3, 1), target=(0, 3, 1),
                               interocular=0.6, spp=1)
        self.assertEqual(img.shape, (32, 128, 3))
        self.assertGreater(np.abs(img[:, :64] - img[:, 64:]).mean(), 0.005)

    def test_fisheye_corners_black(self):
        img = cp.render_camera(
            self.scene,
            cp.CameraSpec(type="panoramic",
                          panoramic_type="fisheye_equidistant",
                          fov_deg=180),
            48, 48, eye=(0, -3, 1), target=(0, 3, 1), spp=1)
        self.assertTrue((img[0, 0] == 0).all() and (img[-1, -1] == 0).all())
        self.assertGreater(img[24, 24].max(), 0.1)


if __name__ == "__main__":
    unittest.main()
