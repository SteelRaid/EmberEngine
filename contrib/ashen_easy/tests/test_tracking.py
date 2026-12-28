"""Tests for contrib/ashen_easy/tracking.py. Run: python -m pytest this
file, or plain: python this file (unittest)."""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking import (Intrinsics, auto_track, bundle_adjust, cheat_sheet,
                      clean_track, detect_features, estimate_affine,
                      estimate_homography, estimate_similarity, klt_track,
                      smooth_trajectory, stabilize, track_planar, warp_frame,
                      warp_points,
                      distort_points, fit_plane, ground_align,
                      interpolate_gaps, load_bvh, load_marker_csv, load_trc,
                      make_camera_pose, mocap_to_armature, project_points,
                      retarget_to_armature, smooth_track, solve_camera,
                      solve_camera_sequence, solve_planar_camera,
                      track_markers, track_template, triangulate,
                      undistort_points, write_bvh)

K = Intrinsics(600, 610, 320, 180, 640, 360)
POSE = make_camera_pose((4, -6, 3), (0, 0, 0.8), K)


def scene_points(n=30, seed=0):
    rng = random.Random(seed)
    return [(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0, 2))
            for _ in range(n)]


BVH = """HIERARCHY
ROOT Hips
{
 OFFSET 0 100 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Spine
 {
  OFFSET 0 20 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT Head
  {
   OFFSET 0 30 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET 0 20 0
   }
  }
  JOINT Arm
  {
   OFFSET 20 10 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET 25 0 0
   }
  }
 }
}
MOTION
Frames: 3
Frame Time: 0.0333333
0 100 0 0 0 0 0 0 0 0 0 0 0 0 0
10 100 0 0 0 0 90 0 0 0 0 0 0 0 0
10 110 5 0 0 0 0 0 0 0 0 0 0 0 -90
"""


class TestIntrinsics(unittest.TestCase):
    def test_from_fov(self):
        k = Intrinsics.from_fov(640, 360, 60)
        self.assertAlmostEqual(k.fov_degrees, 60, places=6)
        self.assertEqual((k.cx, k.cy), (320, 180))

    def test_bad_focal(self):
        with self.assertRaises(ValueError):
            Intrinsics(-1, 600, 0, 0)

    def test_distort_roundtrip(self):
        k = Intrinsics(600, 600, 320, 180, 640, 360, k1=-0.2, k2=0.05)
        pts = [(100.0, 80.0), (320.0, 180.0), (600.0, 330.0)]
        back = undistort_points(distort_points(pts, k), k)
        for a, b in zip(pts, back):
            self.assertAlmostEqual(a[0], b[0], places=6)
            self.assertAlmostEqual(a[1], b[1], places=6)

    def test_project_behind_is_none(self):
        self.assertEqual(project_points([(4, -16, 3)], POSE, K), [None])

    def test_look_at_centre(self):
        uv = POSE.project((0, 0, 0.8))
        self.assertAlmostEqual(uv[0], 320, places=6)
        self.assertAlmostEqual(uv[1], 180, places=6)


class TestSolve(unittest.TestCase):
    def test_known_intrinsics_exact(self):
        pts = scene_points()
        r = solve_camera(pts, project_points(pts, POSE, K), K)
        self.assertLess(math.dist(r.position, POSE.position), 1e-4)
        self.assertLess(r.rmse_px, 1e-3)
        self.assertEqual(len(r.inliers), 30)

    def test_unknown_intrinsics(self):
        pts = scene_points()
        r = solve_camera(pts, project_points(pts, POSE, K))
        self.assertLess(math.dist(r.position, POSE.position), 1e-3)
        self.assertAlmostEqual(r.intrinsics.fx, 600, delta=1.0)
        self.assertAlmostEqual(r.intrinsics.cx, 320, delta=1.0)

    def test_refine_focal(self):
        pts = scene_points()
        rough = Intrinsics(540, 550, 320, 180, 640, 360)
        r = solve_camera(pts, project_points(pts, POSE, K), rough,
                         refine_focal=True)
        self.assertAlmostEqual(r.intrinsics.fx, 600, delta=5)
        self.assertLess(r.rmse_px, 0.5)

    def test_planar_floor(self):
        fp = [(x, y, 0) for x in (-2, -1, 0, 1, 2) for y in (-1, 0, 1, 2)]
        r = solve_camera(fp, project_points(fp, POSE, K), K)
        self.assertIn("planar", r.method)
        self.assertLess(math.dist(r.position, POSE.position), 1e-4)

    def test_planar_direct_wall(self):
        # wall plane x=... u along Y, v along Z at origin (0,-2,0)
        plane = [(u, v) for u in (-1, 0, 1) for v in (0.2, 1.0, 1.8)]
        world = [(0, -2 + u, v) for u, v in plane]
        # camera in front of the wall (+Y side looking -Y): use POSE2
        pose = make_camera_pose((0.5, 3, 1.2), (0, -2, 1), K)
        r = solve_planar_camera(plane, project_points(world, pose, K), K,
                                plane_origin=(0, -2, 0),
                                plane_u=(0, 1, 0), plane_v=(0, 0, 1))
        self.assertLess(math.dist(r.position, pose.position), 1e-3)

    def test_noise(self):
        rng = random.Random(3)
        pts = scene_points(40)
        uv = [(u + rng.gauss(0, 0.5), v + rng.gauss(0, 0.5))
              for u, v in project_points(pts, POSE, K)]
        r = solve_camera(pts, uv, K)
        self.assertLess(math.dist(r.position, POSE.position), 0.05)
        self.assertLess(r.rmse_px, 1.0)

    def test_ransac_rejects_outliers(self):
        rng = random.Random(3)
        pts = scene_points(30)
        uv = [(u + rng.gauss(0, 0.5), v + rng.gauss(0, 0.5))
              for u, v in project_points(pts, POSE, K)]
        uv[3], uv[7] = (10, 10), (630, 350)
        r = solve_camera(pts, uv, K, ransac=True, ransac_iterations=120)
        self.assertEqual(len(r.inliers), 28)
        self.assertNotIn(3, r.inliers)
        self.assertLess(math.dist(r.position, POSE.position), 0.05)

    def test_distorted_input(self):
        k = Intrinsics(600, 610, 320, 180, 640, 360, k1=-0.15)
        pts = scene_points()
        uv = project_points(pts, POSE, k)
        r = solve_camera(pts, uv, k)
        self.assertLess(math.dist(r.position, POSE.position), 0.01)

    def test_too_few_points(self):
        with self.assertRaises(ValueError):
            solve_camera(scene_points(5), [(0, 0)] * 5, K)

    def test_sequence_with_gap(self):
        pts = scene_points()
        tracks = []
        for f in range(4):
            pose = make_camera_pose((4 - f, -6, 3), (0, 0, 0.8), K)
            tracks.append(project_points(pts, pose, K))
        tracks[2] = [None] * len(pts)
        solves = solve_camera_sequence(pts, tracks, K)
        self.assertIsNone(solves[2])
        self.assertLess(math.dist(solves[0].position, (4, -6, 3)), 1e-3)
        self.assertLess(math.dist(solves[3].position, (1, -6, 3)), 1e-3)


class TestTriangulateBundle(unittest.TestCase):
    def test_triangulate_exact(self):
        pose2 = make_camera_pose((-5, -4, 4), (0, 0, 0.8), K)
        pt = (0.7, -0.4, 1.3)
        got, rmse = triangulate(
            [(POSE, K, project_points([pt], POSE, K)[0]),
             (pose2, K, project_points([pt], pose2, K)[0])])
        self.assertLess(math.dist(got, pt), 1e-6)
        self.assertLess(rmse, 1e-6)

    def test_triangulate_needs_two(self):
        with self.assertRaises(ValueError):
            triangulate([(POSE, K, (320, 180))])

    def test_bundle_adjust_improves(self):
        rng = random.Random(5)
        pts = scene_points(20)
        poses = [make_camera_pose(p, (0, 0, 0.8), K)
                 for p in ((4, -6, 3), (-5, -4, 4), (0, -7, 2))]
        obs = [[(u + rng.gauss(0, 0.7), v + rng.gauss(0, 0.7))
                for u, v in project_points(pts, pose, K)] for pose in poses]
        # start from noisy points + perturbed cameras 1..2
        noisy_pts = [tuple(c + rng.gauss(0, 0.03) for c in p) for p in pts]
        starts = [poses[0]] + [make_camera_pose(
            tuple(c + 0.05 for c in pose.position), (0, 0, 0.8), K)
            for pose in poses[1:]]
        cams, points, before, after = bundle_adjust(starts, noisy_pts, obs)
        self.assertLess(after, before)
        self.assertLess(after, 1.2)
        mean_err = sum(math.dist(a, b) for a, b in zip(points, pts)) / 20
        self.assertLess(mean_err, 0.03)
        self.assertEqual(cams[0].position, poses[0].position)  # gauge fixed

    def test_fit_plane_and_ground(self):
        pts = [(x, y, 0.1 * x) for x in (-1, 0, 1) for y in (-1, 0, 1)]
        cen, normal, rms = fit_plane(pts)
        self.assertLess(rms, 1e-9)
        transform, info = ground_align(pts)
        aligned = [transform(p) for p in pts]
        self.assertTrue(all(abs(p[2]) < 1e-9 for p in aligned))


def dot_frames(n=20, occlude=()):
    frames, truth = [], []
    for f in range(n):
        cx, cy = 30 + 3 * f, 60 + 10 * math.sin(f / 4)
        truth.append((cx, cy))
        if f in occlude:
            frames.append([[20.0] * 140 for _ in range(120)])
        else:
            frames.append(
                [[20 + 200 * math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 18)
                  for x in range(140)] for y in range(120)])
    return frames, truth


class TestTracker(unittest.TestCase):
    def test_tracks_moving_dot_subpixel(self):
        frames, truth = dot_frames()
        track = track_markers(frames, {"dot": truth[0]},
                              search_radius=10)["dot"]
        self.assertEqual(track.tracked_count, 20)
        errs = [math.dist(p.position, t)
                for p, t in zip(track.points, truth)]
        self.assertLess(max(errs), 0.5)
        self.assertGreater(track.mean_score, 0.9)

    def test_occlusion_lost_then_reacquire(self):
        frames, truth = dot_frames(occlude=(8, 9))
        track = track_template(frames, truth[0], search_radius=10)
        self.assertIsNone(track.points[8].position)
        self.assertEqual(track.points[8].status, "lost")
        self.assertIsNotNone(track.points[12].position)
        cleaned = clean_track(track, max_gap=5)
        self.assertEqual(cleaned.points[8].status, "filled")
        self.assertLess(math.dist(cleaned.points[8].position, truth[8]), 2.0)

    def test_bytes_frames(self):
        frames, truth = dot_frames(6)
        flat = [bytes(int(min(255, v)) for row in f for v in row)
                for f in frames]
        track = track_template(flat, truth[0], search_radius=10,
                               frame_size=(140, 120))
        self.assertEqual(track.tracked_count, 6)

    def test_flat_template_rejected(self):
        with self.assertRaises(ValueError):
            track_template([[[128] * 50 for _ in range(50)]] * 2, (25, 25))

    def test_clean_smooth_interpolate(self):
        pos = [(0.0, 0.0), None, (2.0, 0.0), (100.0, 0.0), (4.0, 0.0)]
        self.assertEqual(interpolate_gaps(pos)[1], (1.0, 0.0))
        self.assertIsNone(interpolate_gaps([None, (1, 1)])[0])
        smoothed = smooth_track([(0.0, 0.0), (3.0, 0.0), (0.0, 0.0)], 3)
        self.assertAlmostEqual(smoothed[1][0], 1.0)


class TestMocap(unittest.TestCase):
    def test_bvh_cm_yup_to_zup_metres(self):
        clip = load_bvh(BVH)
        self.assertEqual(clip.source_units, "cm")
        self.assertAlmostEqual(clip.fps, 30, delta=0.01)
        pos = clip.joint_positions(0)
        self.assertAlmostEqual(pos["Hips"][2], 1.0)     # 100cm up -> z
        self.assertAlmostEqual(pos["Head"][2], 1.5)
        self.assertAlmostEqual(pos["Arm"][0], 0.2)

    def test_bvh_fk_rotation(self):
        clip = load_bvh(BVH)
        pos = clip.joint_positions(1)   # spine Z-rot 90 (BVH) + hips x+10cm
        self.assertAlmostEqual(pos["Spine"][0], 0.1)
        self.assertAlmostEqual(pos["Head"][0], 0.1 - 0.3, places=6)
        self.assertAlmostEqual(pos["Head"][2], 1.2, places=6)

    def test_bvh_interpolation_and_trajectory(self):
        clip = load_bvh(BVH)
        mid = clip.joint_positions(0.5)["Hips"]
        self.assertAlmostEqual(mid[0], 0.05)
        self.assertEqual(len(clip.root_trajectory()), 3)
        self.assertAlmostEqual(clip.sample_positions(0)["Hips"][2], 1.0)
        tracks = clip.to_marker_tracks()
        self.assertEqual(len(tracks["Head"]), 3)

    def test_bvh_roundtrip(self):
        clip = load_bvh(BVH)
        text = write_bvh(clip)
        again = load_bvh(text, scale=1.0, convert_up=False)
        for name in clip.joint_names:
            a = clip.joint_positions(2)[name]
            b = again.joint_positions(2)[name]
            self.assertLess(math.dist(a, b), 1e-6, name)

    def test_bvh_bad_motion_width(self):
        bad = BVH.replace("0 100 0 0 0 0 0 0 0 0 0 0 0 0 0", "0 100 0")
        with self.assertRaises(ValueError):
            load_bvh(bad)

    def test_trc(self):
        trc = ("PathFileType\t4\t(X/Y/Z)\ttest\n"
               "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\n"
               "60\t60\t2\t2\tmm\n"
               "Frame#\tTime\tA\t\t\tB\n"
               "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\n"
               "1\t0.0\t0\t1000\t0\t500\t1000\t0\n"
               "2\t0.016\t100\t1000\t0\t500\t1000\t0\n")
        markers = load_trc(trc)
        self.assertEqual(markers.names, ["A", "B"])
        self.assertEqual(markers.fps, 60)
        self.assertAlmostEqual(markers.positions(0)["A"][2], 1.0)
        self.assertAlmostEqual(markers.track("A")[1][0], 0.1)

    def test_marker_csv(self):
        text = ("frame,marker,x,y,z\n0,hip,0,0,1\n0,head,0,0,1.7\n"
                "1,hip,0.1,0,1\n")
        markers = load_marker_csv(text, fps=24)
        self.assertEqual(markers.names, ["hip", "head"])
        self.assertAlmostEqual(markers.track("hip")[1][0], 0.1)

    def test_mocap_to_armature(self):
        clip = load_bvh(BVH)
        arm = mocap_to_armature(clip, 0)
        self.assertIn("Head", arm.names)
        self.assertAlmostEqual(arm.tail("Head")[2], 1.5, places=6)

    def test_retarget_aims_bones(self):
        from rigging import Armature
        clip = load_bvh(BVH)
        arm = Armature("rig")
        arm.add_bone("spine", (0, 0, 1.0), (0, 0, 1.2))
        arm.add_bone("head", (0, 0, 1.2), (0, 0, 1.5), parent="spine")
        errors = retarget_to_armature(
            clip, arm, {"spine": ("Hips", "Spine"),
                        "head": ("Spine", "Head")}, frame=1)
        # bone lengths match mocap segments: tails land on the joints
        self.assertLess(errors["spine"], 1e-6)
        self.assertLess(errors["head"], 1e-6)
        target = clip.joint_positions(1)["Head"]
        self.assertLess(math.dist(arm.tail("head"), target), 1e-6)

    def test_cheat_sheet(self):
        self.assertIn("solve_camera", cheat_sheet())



def _textured_base(w=176, h=132, seed=7):
    """Smooth two-octave value-noise texture (corners everywhere)."""
    rng = random.Random(seed)
    grids = []
    for spacing, amp in ((11, 75.0), (5, 38.0)):
        gw, gh = w // spacing + 3, h // spacing + 3
        grids.append((spacing, amp,
                      [[rng.uniform(-1, 1) for _ in range(gw)]
                       for _ in range(gh)]))

    def sample(u, v):
        total = 128.0
        for spacing, amp, grid in grids:
            gx, gy = u / spacing, v / spacing
            x0, y0 = int(gx), int(gy)
            fx, fy = gx - x0, gy - y0
            sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
            top = grid[y0][x0] * (1 - sx) + grid[y0][x0 + 1] * sx
            bot = grid[y0 + 1][x0] * (1 - sx) + grid[y0 + 1][x0 + 1] * sx
            total += amp * (top * (1 - sy) + bot * sy)
        return total
    return [[sample(x, y) for x in range(w)] for y in range(h)]


def _shift(dx, dy):
    return ((1.0, 0.0, dx), (0.0, 1.0, dy), (0.0, 0.0, 1.0))


class TestAutoKLT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = _textured_base()

    def test_detect_features(self):
        feats = detect_features(self.base, max_features=40,
                                min_distance=10)
        self.assertGreaterEqual(len(feats), 20)
        self.assertTrue(all(feats[i].score >= feats[i + 1].score
                            for i in range(len(feats) - 1)))
        for i, a in enumerate(feats):
            for b in feats[i + 1:]:
                self.assertGreaterEqual(math.dist(a.position, b.position),
                                        10 - 1e-9)
        self.assertEqual(detect_features([[128.0] * 60 for _ in range(60)]),
                         [])

    def test_detect_region(self):
        quad = [(40, 30), (120, 30), (120, 95), (40, 95)]
        feats = detect_features(self.base, max_features=60, region=quad,
                                min_distance=6)
        self.assertGreaterEqual(len(feats), 15)
        for f in feats:
            self.assertTrue(40 <= f.x <= 120 and 30 <= f.y <= 95)

    def test_klt_subpixel_shift(self):
        feats = detect_features(self.base, max_features=40, min_distance=9)
        moved = warp_frame(self.base, _shift(3.4, -1.8))
        result = klt_track(self.base, moved, feats)
        self.assertGreaterEqual(result.tracked_count, 35)
        errs = [math.dist(pos, (f.x + 3.4, f.y - 1.8))
                for pos, f, ok in zip(result.positions, feats,
                                      result.status) if ok]
        self.assertLess(sum(errs) / len(errs), 0.25)
        self.assertLess(max(errs), 0.8)

    def test_klt_large_motion_pyramid(self):
        feats = [f for f in detect_features(self.base, max_features=60,
                                            min_distance=9)
                 if 25 < f.x < 130 and 25 < f.y < 100]
        moved = warp_frame(self.base, _shift(14.0, 9.0))
        result = klt_track(self.base, moved, feats, levels=4)
        self.assertGreaterEqual(result.tracked_count, len(feats) * 0.8)
        errs = [math.dist(pos, (f.x + 14, f.y + 9))
                for pos, f, ok in zip(result.positions, feats,
                                      result.status) if ok]
        self.assertLess(sum(errs) / len(errs), 0.5)

    def test_klt_flat_point_rejected(self):
        flat = [[128.0] * 80 for _ in range(80)]
        result = klt_track(flat, flat, [(40.0, 40.0)])
        self.assertEqual(result.status, [False])

    def test_auto_track_clip(self):
        frames = [warp_frame(self.base, _shift(1.6 * f, 0.9 * f))
                  for f in range(8)]
        tracks = auto_track(frames, max_features=40, min_distance=9)
        long_tracks = [t for t in tracks if t.tracked_count >= 7]
        self.assertGreaterEqual(len(long_tracks), 20)
        for t in long_tracks[:10]:
            first = next(p.position for p in t.points if p.position)
            last = [p.position for p in t.points if p.position][-1]
            span = [p.frame for p in t.points if p.position]
            self.assertAlmostEqual(last[0] - first[0],
                                   1.6 * (span[-1] - span[0]), delta=1.0)
            self.assertAlmostEqual(last[1] - first[1],
                                   0.9 * (span[-1] - span[0]), delta=1.0)


class TestPlanar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = _textured_base()

    def test_homography_exact_and_ransac(self):
        rng = random.Random(2)
        src = [(rng.uniform(0, 160), rng.uniform(0, 120))
               for _ in range(30)]
        h_true = ((1.05, -0.08, 12.0), (0.06, 0.97, -6.0),
                  (0.0006, -0.0004, 1.0))
        dst = warp_points(h_true, src)
        est = estimate_homography(src, dst)
        self.assertLess(est.rmse_px, 1e-6)
        self.assertEqual(len(est.inliers), 30)
        noisy = [(u + rng.gauss(0, 0.4), v + rng.gauss(0, 0.4))
                 for u, v in dst]
        noisy[4], noisy[11], noisy[23] = (0, 0), (175, 130), (90, 5)
        est = estimate_homography(src, noisy)
        self.assertEqual(len(est.inliers), 27)
        self.assertLess(est.rmse_px, 0.8)
        probe = warp_points(est.matrix, [(80, 60)])[0]
        self.assertLess(math.dist(probe, warp_points(h_true, [(80, 60)])[0]),
                        1.0)

    def test_affine_and_similarity(self):
        src = [(10.0, 10.0), (90.0, 15.0), (20.0, 80.0), (100.0, 90.0),
               (55.0, 50.0)]
        ang = math.radians(20)
        sim = ((1.3 * math.cos(ang), -1.3 * math.sin(ang), 7.0),
               (1.3 * math.sin(ang), 1.3 * math.cos(ang), -4.0),
               (0.0, 0.0, 1.0))
        est = estimate_similarity(src, warp_points(sim, src))
        self.assertLess(est.rmse_px, 1e-9)
        aff = ((1.1, 0.25, 3.0), (-0.1, 0.85, 9.0), (0.0, 0.0, 1.0))
        est = estimate_affine(src, warp_points(aff, src))
        self.assertLess(est.rmse_px, 1e-9)
        with self.assertRaises(ValueError):
            estimate_homography(src[:3], src[:3])

    def test_warp_frame_shift_and_identity(self):
        same = warp_frame(self.base, _shift(0, 0))
        self.assertAlmostEqual(same[40][50], self.base[40][50], places=9)
        moved = warp_frame(self.base, _shift(5, 0))
        self.assertAlmostEqual(moved[40][55], self.base[40][50], places=9)

    def test_track_planar_quad(self):
        quad = [(45.0, 32.0), (125.0, 32.0), (125.0, 95.0), (45.0, 95.0)]
        frames, truth = [], []
        for f in range(9):
            h = ((1 + 0.008 * f, -0.012 * f, 2.2 * f),
                 (0.006 * f, 1 - 0.004 * f, 1.1 * f),
                 (0.00035 * f, -0.0002 * f, 1.0))
            frames.append(warp_frame(self.base, h))
            truth.append(warp_points(h, quad))
        result = track_planar(frames, quad)
        self.assertEqual(result.tracked_count, 9)
        for got, want in zip(result.corners, truth):
            for g, w_ in zip(got, want):
                self.assertLess(math.dist(g, w_), 2.0)
        self.assertGreaterEqual(min(result.inliers), 12)
        self.assertLess(result.summary()["mean_rmse_px"], 1.0)

    def test_track_planar_blank_quad_raises(self):
        with self.assertRaises(ValueError):
            track_planar([self.base, self.base],
                         [(0, 0), (10, 0), (10, 10), (0, 10)],
                         min_features=12)


class TestStabilize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = _textured_base()

    def test_stabilize_removes_jitter_keeps_pan(self):
        frames, truth = [], []
        for f in range(25):
            dx = 0.7 * f + 3.0 * math.sin(f * 2.1)
            dy = 0.25 * f + 2.2 * math.cos(f * 1.7)
            truth.append((dx, dy))
            frames.append(warp_frame(self.base, _shift(dx, dy)))
        result = stabilize(frames, smoothing_window=9, warp=True)
        self.assertEqual(len(result.frames), 25)
        self.assertGreater(result.jitter_before, 1.0)
        self.assertLess(result.jitter_after, result.jitter_before * 0.35)
        # estimated path tracks the true pan; smoothed path keeps it
        # (edge windows lag the endpoints, so compare mid-clip slope)
        self.assertAlmostEqual(result.trajectory[-1][0],
                               truth[-1][0] - truth[0][0], delta=1.5)
        self.assertAlmostEqual(result.smoothed[18][0] - result.smoothed[6][0],
                               truth[18][0] - truth[6][0], delta=2.0)
        probe = (80.0, 60.0)
        for f in (5, 12, 20):
            in_frame = (probe[0] + truth[f][0], probe[1] + truth[f][1])
            corrected = warp_points(result.corrections[f], [in_frame])[0]
            expect = (probe[0] + truth[0][0] + result.smoothed[f][0],
                      probe[1] + truth[0][1] + result.smoothed[f][1])
            self.assertLess(math.dist(corrected, expect), 1.5)

    def test_smooth_trajectory_window(self):
        traj = [(float(i), 0.0, 0.0, 0.0) for i in range(5)]
        smoothed = smooth_trajectory(traj, 3)
        self.assertAlmostEqual(smoothed[2][0], 2.0)
        with self.assertRaises(ValueError):
            smooth_trajectory(traj, 4)
        with self.assertRaises(ValueError):
            stabilize([self.base])


if __name__ == "__main__":
    unittest.main()


# ------------------------------------------------------- matchmove (SfM)
from tracking import (CameraPose, align_similarity,
                      bundle_adjust_sparse,
                      camera_animation_tracks, decompose_essential,
                      depth_from_views, estimate_essential, export_colmap,
                      intrinsics_from_focal_mm, orient_reconstruction,
                      reconstruct, recover_relative_pose, select_keyframes,
                      set_scale, solve_object, solve_tripod,
                      solved_camera_keyframes, track_errors)
import tracking as _tracking


def _orbit_scene(n_points=45, n_frames=7, noise=0.0, seed=0, k=None,
                 missing=0.0):
    k = k or K
    rng = random.Random(seed)
    pts = [(rng.uniform(-2, 2), rng.uniform(-1, 2), rng.uniform(0, 2))
           for _ in range(n_points)]
    poses = [make_camera_pose(
        (4 * math.sin(a), -6.2 * math.cos(a * 0.7), 2.6), (0, 0.5, 0.9), k)
        for a in [i * 0.13 - 0.4 for i in range(n_frames)]]
    rng = random.Random(seed + 100)
    tracks = []
    for pt in pts:
        col = []
        for pose in poses:
            uv = project_points([pt], pose, k)[0]
            if uv is None or rng.random() < missing:
                col.append(None)
            else:
                col.append((uv[0] + rng.gauss(0, noise),
                            uv[1] + rng.gauss(0, noise)))
        tracks.append(col)
    return pts, poses, tracks


def _rotation_error_deg(r, r_true):
    err = _tracking._mat_mul(r, _tracking._transpose(r_true))
    return math.degrees(math.acos(
        max(-1.0, min(1.0, (err[0][0] + err[1][1] + err[2][2] - 1) / 2))))


class TestEssential(unittest.TestCase):
    def test_relative_pose_exact(self):
        pts, poses, tracks = _orbit_scene()
        uv1 = [col[0] for col in tracks]
        uv2 = [col[-1] for col in tracks]
        rel = recover_relative_pose(uv1, uv2, K)
        self.assertEqual(len(rel.inliers), len(pts))
        self.assertLess(rel.rmse_px, 1e-6)
        self.assertEqual(rel.cheirality, 1.0)
        self.assertGreater(rel.parallax_deg, 5)
        baseline = math.dist(poses[0].position, poses[-1].position)
        cam2 = rel.second_pose(poses[0], scale=baseline)
        self.assertLess(math.dist(cam2.position, poses[-1].position), 1e-6)
        self.assertLess(_rotation_error_deg(cam2.rotation,
                                            poses[-1].rotation), 1e-4)

    def test_essential_ransac_outliers(self):
        pts, poses, tracks = _orbit_scene(noise=0.4, seed=3)
        uv1 = [col[0] for col in tracks]
        uv2 = [col[-1] for col in tracks]
        uv2[2], uv2[9] = (5.0, 5.0), (635.0, 355.0)
        e, inliers, rmse = estimate_essential(uv1, uv2, K)
        self.assertNotIn(2, inliers)
        self.assertNotIn(9, inliers)
        self.assertGreaterEqual(len(inliers), len(pts) - 4)
        self.assertLess(rmse, 1.0)
        candidates = decompose_essential(e)
        self.assertEqual(len(candidates), 4)
        for rotation, translation in candidates:
            self.assertAlmostEqual(_tracking._det3(rotation), 1.0, places=6)
            self.assertAlmostEqual(math.dist(translation, (0, 0, 0)), 1.0,
                                   places=9)

    def test_align_similarity_and_focal_mm(self):
        src = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 2.0, 0.0),
               (0.0, 0.0, 3.0), (1.0, 1.0, 1.0)]
        ang = math.radians(30)
        rot = ((math.cos(ang), -math.sin(ang), 0),
               (math.sin(ang), math.cos(ang), 0), (0, 0, 1))
        dst = [_tracking._add(
            _tracking._scale(_tracking._mat_vec(rot, p), 2.5), (1, -2, 0.5))
            for p in src]
        scale, r, t, rmse = align_similarity(src, dst)
        self.assertAlmostEqual(scale, 2.5, places=9)
        self.assertLess(rmse, 1e-9)
        self.assertLess(_rotation_error_deg(r, rot), 1e-5)
        k = intrinsics_from_focal_mm(24, 36, 1920, 1080)
        self.assertAlmostEqual(k.fx, 1280.0)
        self.assertAlmostEqual(k.cx, 960.0)

    def test_tangential_distortion_roundtrip(self):
        k = Intrinsics(600, 600, 320, 180, 640, 360,
                       k1=-0.2, k2=0.05, p1=0.01, p2=-0.008)
        pts = [(100.0, 80.0), (320.0, 180.0), (600.0, 330.0)]
        back = undistort_points(distort_points(pts, k), k)
        for a, b in zip(pts, back):
            self.assertAlmostEqual(a[0], b[0], places=6)
            self.assertAlmostEqual(a[1], b[1], places=6)


class TestSparseBundle(unittest.TestCase):
    def test_projection_jacobian_numeric(self):
        k = Intrinsics(600, 610, 320, 180, 640, 360,
                       k1=-0.12, k2=0.03, p1=0.008, p2=-0.005)
        pt = (0.7, -0.4, 1.3)
        uv, j_cam, j_pt, j_intr = _tracking._projection_jacobian(
            POSE, pt, k)
        for j in range(3):
            q = list(pt)
            q[j] += 1e-6
            uv2 = CameraPose(POSE.position, POSE.rotation, k).project(
                tuple(q))
            for i in range(2):
                self.assertAlmostEqual(j_pt[i][j],
                                       (uv2[i] - uv[i]) / 1e-6, delta=0.01)
        for name in ("log_fx", "cx", "k1", "p1"):
            k2 = _tracking._apply_intrinsics_delta(k, [name], [1e-7])
            uv2 = CameraPose(POSE.position, POSE.rotation, k2).project(pt)
            for i in range(2):
                self.assertAlmostEqual(j_intr[name][i],
                                       (uv2[i] - uv[i]) / 1e-7, delta=0.01)

    def test_bundle_refines_focal_and_distortion(self):
        k_true = Intrinsics(620, 620, 318, 182, 640, 360,
                            k1=-0.14, k2=0.02, p1=0.004, p2=-0.003)
        pts, poses, tracks = _orbit_scene(70, 8, noise=0.35, seed=1,
                                          k=k_true)
        obs = [[tracks[i][f] for i in range(len(pts))]
               for f in range(len(poses))]
        rough = Intrinsics(590, 590, 320, 180, 640, 360)
        result = bundle_adjust_sparse(
            poses, pts, obs, rough, refine_focal="single",
            refine_principal=True, refine_distortion=True, fix_scale=True)
        self.assertLess(result.rmse_after_px, result.rmse_before_px / 4)
        self.assertLess(result.rmse_after_px, 0.6)
        # focal/distortion are coupled at this FOV: honest bounds, not exact
        self.assertAlmostEqual(result.intrinsics.fx, 620, delta=25)
        self.assertLess(result.intrinsics.k1, -0.03)
        self.assertAlmostEqual(result.intrinsics.cx, 320, delta=12)


class TestReconstruct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pts, cls.poses, tracks = _orbit_scene(
            50, 8, noise=0.4, seed=0, missing=0.12)
        tracks[4][2] = (8.0, 8.0)          # gross outlier observation
        cls.rec = reconstruct(tracks, K, max_rmse_px=2.0)

    def test_registered_and_accurate(self):
        rec = self.rec
        self.assertEqual(len(rec.registered_frames), 8)
        self.assertGreaterEqual(len(rec.reconstructed_points), 45)
        self.assertLess(rec.rmse_px, 0.8)
        known = rec.reconstructed_points
        scale, rot, trans, rmse = align_similarity(
            [rec.points[i] for i in known], [self.pts[i] for i in known])
        self.assertLess(rmse, 0.03)
        cameras, _ = _tracking.apply_similarity(rec.cameras, rec.points,
                                                scale, rot, trans)
        for cam, truth in zip(cameras, self.poses):
            self.assertLess(math.dist(cam.position, truth.position), 0.06)
            self.assertLess(_rotation_error_deg(cam.rotation,
                                                truth.rotation), 0.5)

    def test_exact_reconstruction(self):
        pts, poses, tracks = _orbit_scene(35, 5, noise=0.0, seed=6)
        rec = reconstruct(tracks, K, keyframes=(0, 4))
        self.assertEqual(len(rec.registered_frames), 5)
        self.assertLess(rec.rmse_px, 1e-6)

    def test_pure_rotation_rejected(self):
        rng = random.Random(2)
        pts = [(rng.uniform(-2, 2), rng.uniform(2, 5), rng.uniform(0, 2))
               for _ in range(50)]
        poses = [make_camera_pose(
            (0, 0, 1.6),
            (math.sin(math.radians(-12 + 4 * i)) * 10,
             math.cos(math.radians(-12 + 4 * i)) * 10, 1.6), K)
            for i in range(7)]
        tracks = []
        for pt in pts:
            col = []
            for pose in poses:
                uv = project_points([pt], pose, K)[0]
                col.append(uv if uv and 0 < uv[0] < 640
                           and 0 < uv[1] < 360 else None)
            tracks.append(col)
        with self.assertRaises(ValueError):
            reconstruct(tracks, K)

    def test_scale_orient_export(self):
        rec = self.rec
        known = rec.reconstructed_points
        a, b = known[0], known[1]
        scaled = set_scale(rec, a, b, math.dist(self.pts[a], self.pts[b]))
        self.assertAlmostEqual(
            math.dist(scaled.points[a], scaled.points[b]),
            math.dist(self.pts[a], self.pts[b]), places=9)
        floor = [i for i in known if self.pts[i][2] < 0.35][:6]
        self.assertGreaterEqual(len(floor), 3)
        oriented = orient_reconstruction(scaled, a, x_axis=b,
                                         floor_points=floor)
        self.assertLess(abs(oriented.points[a][0]), 1e-9)
        self.assertLess(abs(oriented.points[a][1]), 1e-9)
        # floor points sit near z=0 (fit through reconstructed points)
        zs = [oriented.points[i][2] for i in floor]
        # floor points are only approximately coplanar (true z < 0.35),
        # so the fitted plane passes through their centroid, spread ok
        self.assertLess(abs(sum(zs) / len(zs)), 0.02)
        self.assertLess(max(abs(z) for z in zs), 0.15)
        keys = solved_camera_keyframes(rec, fps=24)
        self.assertEqual(len(keys), 8)
        self.assertAlmostEqual(keys[1]["time"], 1 / 24)
        tracks = camera_animation_tracks(rec)
        self.assertEqual(len(tracks["camera_position"].keys), 8)
        errors = track_errors(rec.cameras, rec.points, rec.observations,
                              rec.intrinsics)
        self.assertEqual(len(errors), len(rec.points))
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            info = export_colmap(rec, tmp)
            self.assertEqual(info["images"], 8)
            self.assertEqual(info["points"],
                             len(rec.reconstructed_points))
            cameras_txt = Path(tmp, "cameras.txt").read_text()
            self.assertIn("PINHOLE", cameras_txt)
            images = [ln for ln in Path(tmp, "images.txt")
                      .read_text().splitlines()
                      if ln and not ln.startswith("#")]
            self.assertEqual(len(images), 16)   # 2 lines per image
            points = [ln for ln in Path(tmp, "points3D.txt")
                      .read_text().splitlines()
                      if ln and not ln.startswith("#")]
            self.assertEqual(len(points), info["points"])

    def test_select_keyframes(self):
        _, _, tracks = _orbit_scene(40, 8, seed=0)
        chosen = select_keyframes(tracks, 2)
        self.assertEqual(len(chosen), 2)
        self.assertGreater(chosen[1] - chosen[0], 2)


class TestTripodObject(unittest.TestCase):
    def test_tripod_solve(self):
        rng = random.Random(2)
        pts = [(rng.uniform(-2, 2), rng.uniform(2, 5), rng.uniform(0, 2))
               for _ in range(50)]
        poses = []
        for i in range(7):
            yaw = math.radians(-12 + 4 * i)
            poses.append(make_camera_pose(
                (0, 0, 1.6), (math.sin(yaw) * 10, math.cos(yaw) * 10,
                              1.6 + 0.3 * math.sin(i)), K))
        rng = random.Random(5)
        tracks = []
        for pt in pts:
            col = []
            for pose in poses:
                uv = project_points([pt], pose, K)[0]
                col.append((uv[0] + rng.gauss(0, 0.3),
                            uv[1] + rng.gauss(0, 0.3))
                           if uv and 0 < uv[0] < 640 and 0 < uv[1] < 360
                           else None)
            tracks.append(col)
        rough = Intrinsics(585, 585, 320, 180, 640, 360)
        sol = solve_tripod(tracks, rough, refine_focal=True)
        self.assertEqual(sol.summary()["registered"], 7)
        self.assertLess(sol.rmse_px, 0.6)
        self.assertGreater(sol.intrinsics.fx, 588)   # moved toward 600
        for f in range(7):
            gt = _tracking._mat_mul(
                poses[f].rotation,
                _tracking._transpose(poses[0].rotation))
            self.assertLess(_rotation_error_deg(sol.rotations[f], gt), 0.5)

    def test_object_solve(self):
        obj = [(x, y, z) for x in (-0.3, 0.3) for y in (-0.2, 0.2)
               for z in (0.0, 0.4)]
        cam = make_camera_pose((0, -5, 1.5), (0, 0, 0.8), K)
        tracks2d, truth = [], []
        for f in range(5):
            ang = math.radians(15 * f)
            rot = ((math.cos(ang), -math.sin(ang), 0),
                   (math.sin(ang), math.cos(ang), 0), (0, 0, 1))
            pos = (0.2 * f - 0.4, 0.1 * f, 0.5)
            truth.append((pos, rot))
            world = [_tracking._add(_tracking._mat_vec(rot, p), pos)
                     for p in obj]
            tracks2d.append(project_points(world, cam, K))
        tracks2d.append([None] * len(obj))
        out = solve_object(obj, tracks2d, cam, K)
        self.assertIsNone(out[-1])
        for pose, (pos, rot) in zip(out, truth):
            self.assertLess(math.dist(pose.position, pos), 1e-6)
            self.assertLess(_rotation_error_deg(pose.rotation, rot), 1e-4)
            self.assertLess(math.dist(pose.transform_point((0, 0, 0)),
                                      pos), 1e-6)


class TestDepthFromViews(unittest.TestCase):
    def test_plane_sweep_wall(self):
        w, h = 128, 96
        k = Intrinsics(180, 180, w / 2, h / 2, w, h)
        rng = random.Random(7)
        grids = []
        for spacing, amp in ((0.35, 75.0), (0.16, 38.0)):
            grids.append((spacing, amp,
                          [[rng.uniform(-1, 1) for _ in range(40)]
                           for _ in range(40)]))

        def tex(u, v):
            total = 128.0
            for spacing, amp, grid in grids:
                gx, gy = u / spacing + 10, v / spacing + 10
                x0, y0 = int(gx), int(gy)
                fx, fy = gx - x0, gy - y0
                sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
                top = grid[y0][x0] * (1 - sx) + grid[y0][x0 + 1] * sx
                bot = grid[y0 + 1][x0] * (1 - sx) \
                    + grid[y0 + 1][x0 + 1] * sx
                total += amp * (top * (1 - sy) + bot * sy)
            return total

        def render(pose):
            frame = []
            for py in range(h):
                row = []
                for px in range(w):
                    bearing = ((px - k.cx) / k.fx, (py - k.cy) / k.fy, 1.0)
                    d = _tracking._mat_vec(
                        _tracking._transpose(pose.rotation), bearing)
                    t = (2.0 - pose.position[1]) / d[1]
                    hit = _tracking._add(pose.position,
                                         _tracking._scale(d, t))
                    row.append(tex(hit[0], hit[2]))
                frame.append(row)
            return frame

        pose_a = make_camera_pose((-0.6, -3, 1.2), (0, 2, 1.0), k)
        pose_b = make_camera_pose((0.7, -3, 1.3), (0, 2, 1.0), k)
        dm = depth_from_views(render(pose_a), render(pose_b), pose_a,
                              pose_b, k, depth_range=(3, 8), steps=36,
                              stride=4, patch_radius=2)
        summary = dm.summary()
        self.assertGreater(summary["valid_fraction"], 0.8)
        # wall is 5m from camera A along Y; Z-depth median near 5.0
        self.assertAlmostEqual(summary["median_depth"], 5.04, delta=0.2)
