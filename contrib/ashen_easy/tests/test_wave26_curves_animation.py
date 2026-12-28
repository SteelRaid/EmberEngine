"""Wave26 areas 7+8: Curves/Text3D remaining + Animation remaining.

29 frozen CHECKLIST-FINAL rows (exact reconstruction 868/1038 after
wave25; REMAINING-164.md): area7 bevel profile / curve resolution /
expanded positions / merged translated mesh; area8 clips 4, object
transform 5, camera animation 4, driver error report, motion paths 6,
time remap 5.  New API: curves.bevel_profile/sample_at_resolution/
curve_mesh; animation.ActionLibrary/ObjectTransformAnimation/
trajectory_ribbon/velocity_vectors/keyframe_markers/path_length_report/
retime_keyframes/reverse_playback/retime_strip.  Rest is existing API
finally getting named test + inspected proof.  Run:
  python3 -m unittest tests.test_wave26_curves_animation
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ashen_easy import animation as a
from ashen_easy import curves as c
from ashen_easy import drivers as d
from ashen_easy import timeline as t


def hero_anim():
    anim = a.ObjectTransformAnimation("Hero")
    anim.key_location(0, (0, 0, 0)).key_location(2, (4, 0, 1))
    anim.key_rotation(0, (0, 0, 350)).key_rotation(2, (0, 0, 10))
    anim.key_scale(0, 1).key_scale(2, (2, 1, 1))
    return anim


class TestWave26Curves(unittest.TestCase):
    def test_wave26_bevel_profile(self):
        round4 = c.bevel_profile(0.5, resolution=4)
        self.assertEqual(len(round4), 16)          # 4 * resolution sides
        self.assertTrue(all(abs(math.hypot(x, z) - 0.5) < 1e-12
                            for x, z in round4))   # on bevel-depth circle
        self.assertEqual(len(c.bevel_profile(0.5, 1)), 4)
        self.assertEqual(c.bevel_profile(0.5, shape="square"),
                         [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5),
                          (-0.5, 0.5)])
        custom = c.bevel_profile(0.5, shape=[(0, 0), (1, 0), (0, 1)])
        self.assertEqual(len(custom), 3)
        # wired: profile sweeps into a closed tube of the right volume
        mesh = c.curve_mesh([(0, 0, 0), (4, 0, 0)], resolution_u=1,
                            bevel_depth=0.5, bevel_resolution=8)
        self.assertAlmostEqual(mesh.signed_volume(),
                               math.pi * 0.25 * 4, delta=0.05)
        with self.assertRaises(c.CurveError):
            c.bevel_profile(0)
        with self.assertRaises(c.CurveError):
            c.bevel_profile(0.5, shape="hexagon-ish")

    def test_wave26_curve_resolution(self):
        arc = c.cubic_bezier((0, 0, 0), (0, 4, 3), (6, 4, 3), (6, 0, 0))
        lengths = []
        for res in (1, 2, 4, 12, 48):
            pts = c.sample_at_resolution(arc, res)
            self.assertEqual(len(pts), res + 1)    # segments per segment
            self.assertEqual(pts[0], (0.0, 0.0, 0.0))
            self.assertEqual(pts[-1], (6.0, 0.0, 0.0))
            lengths.append(c.polyline_length(pts))
        self.assertEqual(lengths, sorted(lengths))  # converges from below
        self.assertLess(abs(lengths[-1] - arc.length()), 0.01)
        # multi-segment: resolution is per leg, endpoints not duplicated
        pts = c.sample_at_resolution([(0, 0), (4, 0), (4, 4)], 4)
        self.assertEqual(len(pts), 2 * 4 + 1)
        mesh = c.curve_mesh(arc, resolution_u=12, bevel_depth=0.2,
                            bevel_resolution=4)
        self.assertEqual(mesh.vertex_count, 13 * 16)   # rings x sides
        with self.assertRaises(c.CurveError):
            c.sample_at_resolution(arc, 0)

    def test_wave26_expanded_positions(self):
        mesh = c.extrude_profile(c.rectangle_profile(2, 1), depth=0.5)
        expanded = mesh.expanded_positions()
        self.assertEqual(len(expanded), 3 * mesh.face_count)
        self.assertEqual(expanded[:3],
                         tuple(mesh.vertices[i] for i in mesh.faces[0]))
        # every expanded vertex is a real mesh vertex, in draw order
        self.assertTrue(all(p in mesh.vertices for p in expanded))

    def test_wave26_merged_translated_mesh(self):
        box = c.extrude_profile(c.rectangle_profile(1, 1), depth=1)
        moved = box.translated((3, 0, 0))
        self.assertEqual(moved.bounds()[0][0], box.bounds()[0][0] + 3)
        both = box.merged(moved)
        self.assertEqual(both.vertex_count, 2 * box.vertex_count)
        self.assertEqual(both.face_count, 2 * box.face_count)
        self.assertAlmostEqual(both.signed_volume(),
                               2 * box.signed_volume())
        self.assertEqual(box.bounds()[1][0], 0.5)   # original untouched


class TestWave26Clips(unittest.TestCase):
    def test_wave26_clip_tracks_channels(self):
        clip = a.Clip("wave", {"arm": [(0, 0), (1, 90)],
                               "bob": [(0, 0.0), (0.5, 0.1), (1, 0.0)]})
        self.assertEqual(sorted(clip.tracks), ["arm", "bob"])
        self.assertEqual(clip.sample(0.5), {"arm": 45.0, "bob": 0.1})
        clip.key("head", 0, (0, 0, 0)).key("head", 1, (0, 0, 2))
        self.assertEqual(clip.sample(1)["head"], (0.0, 0.0, 2.0))

    def test_wave26_clip_duration_infer(self):
        clip = a.Clip("x", {"a": [(0, 0), (2, 1)], "b": [(0, 0), (3, 1)]})
        self.assertEqual(clip.duration, 3.0)       # longest track wins
        self.assertEqual(a.Clip("y", duration=5).duration, 5.0)
        self.assertEqual(a.Clip("z").duration, 0.0)

    def test_wave26_action_library_reuse(self):
        lib = a.ActionLibrary()
        walk = a.Action("walk")
        walk.add_fcurve("location", 2, [(0, 0), (24, 1)])
        lib.register(walk)
        lib.register(a.Clip("wave", {"arm": [(0, 0), (1, 90)]}))
        self.assertEqual(lib.names, ["walk", "wave"])
        one = lib.instantiate("walk", "HeroA")
        two = lib.instantiate("walk", "HeroB")
        one.keyframe_insert("location", 2, 12, 99.0, "linear")
        # deep copies: library + sibling copy unaffected by the edit
        self.assertEqual(lib.get("walk").evaluate(12)[("location", 2)],
                         0.5)
        self.assertEqual(two.evaluate(12)[("location", 2)], 0.5)
        self.assertEqual(one.evaluate(12)[("location", 2)], 99.0)
        lib.assign("HeroC", "wave")
        self.assertEqual(lib.evaluate("HeroC", 0.5), {"arm": 45.0})
        with self.assertRaises(ValueError):
            lib.register(walk)                     # duplicate, no replace
        with self.assertRaises(ValueError):
            lib.instantiate("run")                 # unknown, lists names

    def test_wave26_pose_basics_unpack(self):
        pose = a.CameraPose((0, -8, 3), (0, 0, 1), fov=50)
        eye, target, fov = pose                    # unpacks for Ashen
        self.assertEqual((eye, target, fov),
                         ((0.0, -8.0, 3.0), (0.0, 0.0, 1.0), 50.0))
        self.assertEqual(pose.to_camera_kwargs(),
                         {"eye": eye, "target": target, "fov": fov})
        self.assertAlmostEqual(pose.distance, math.hypot(8, 2))
        self.assertAlmostEqual(
            math.sqrt(sum(v * v for v in pose.direction)), 1.0)


class TestWave26ObjectTransform(unittest.TestCase):
    def test_wave26_location_keyframes(self):
        anim = a.ObjectTransformAnimation("Hero")
        anim.key_location(0, (0, 0, 0), "ease_in")
        anim.key_location(2, (4, 2, 1))
        self.assertEqual(anim.sample(0)["location"], (0.0, 0.0, 0.0))
        self.assertEqual(anim.sample(2)["location"], (4.0, 2.0, 1.0))
        self.assertEqual(anim.sample(1)["location"], (1.0, 0.5, 0.25))

    def test_wave26_rotation_keyframes(self):
        anim = hero_anim()
        # 350 -> 10 degrees crosses 0 (shortest arc), not through 180
        mid = anim.sample(1)["rotation"][2] % 360
        self.assertAlmostEqual(mid, 0.0)
        self.assertEqual(anim.sample(0)["rotation"], (0.0, 0.0, 350.0))

    def test_wave26_scale_keyframes(self):
        anim = hero_anim()
        self.assertEqual(anim.sample(0)["scale"], (1.0, 1.0, 1.0))
        self.assertEqual(anim.sample(1)["scale"], (1.5, 1.0, 1.0))
        self.assertEqual(anim.sample(2)["scale"], (2.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            anim.key_scale(3, (0, 1, 1))           # zero scale refused

    def test_wave26_sample_at_time(self):
        track = a.Track("h", [(0, 1.0), (2, 3.0)])
        self.assertEqual(track.sample(1.0), 2.0)
        self.assertEqual(track.sample(-5), 1.0)    # clamp holds ends
        self.assertEqual(track.sample(99), 3.0)
        pose = hero_anim().sample(1.0)             # all channels at t
        self.assertEqual(set(pose), {"location", "rotation", "scale"})
        self.assertEqual(pose["location"], (2.0, 0.0, 0.5))

    def test_wave26_bake_to_frames(self):
        baked = hero_anim().bake_to_frames(fps=24)
        self.assertEqual(len(baked), 49)           # 2s * 24 + end frame
        self.assertEqual(baked[0][0], 0.0)
        self.assertEqual(baked[-1][0], 2.0)
        self.assertEqual(baked[24][1]["location"], (2.0, 0.0, 0.5))
        self.assertEqual(baked[-1][1]["scale"], (2.0, 1.0, 1.0))


class TestWave26CameraAnimation(unittest.TestCase):
    def test_wave26_fly_look_ahead(self):
        path = a.FlyPath([(0, 0, 0), (10, 0, 0)], duration=2,
                         easing="linear", smooth=False)
        pose = path.sample(1.0)
        self.assertEqual(pose.eye, (5.0, 0.0, 0.0))
        self.assertGreater(pose.target[0], pose.eye[0])   # gaze ahead
        end = path.sample(2.0)                     # end keeps heading
        self.assertGreater(end.target[0], end.eye[0])

    def test_wave26_map_north_up_invariants(self):
        path = a.MapPath([(0, 0), (10, 20), (30, 20)], height=(60, 25),
                         tilt_deg=30, duration=6)
        for i in range(13):
            pose = path.sample(i * 0.5)
            self.assertEqual(pose.eye[0], pose.target[0])  # never sideways
            self.assertLessEqual(pose.eye[1], pose.target[1])  # eye south
            self.assertGreater(pose.eye[2], pose.target[2])    # eye above

    def test_wave26_shot_combines_path(self):
        shot = a.Shot(
            camera=a.map_path([(0, 0), (0, 40)], height=(60, 25),
                              duration=4),
            clip=a.Clip("bob", {"z": [(0, 0.0), (4, 2.0)]}),
            constraints=[a.LookAtConstraint((0, 40, 0))])
        frame = shot.sample(2.0)
        self.assertEqual(frame.camera.target, (0.0, 40.0, 0.0))
        self.assertEqual(frame.values, {"z": 1.0})
        self.assertEqual(shot.duration, 4.0)

    def test_wave26_static_shot_duration(self):
        clip = a.Clip("bob", {"z": [(0, 0.0), (3, 1.0)]})
        shot = a.Shot(camera=a.CameraPose((0, -5, 1), (0, 0, 0)),
                      clip=clip)
        self.assertEqual(shot.duration, 3.0)       # inferred from clip
        frames = shot.frames(fps=10)
        self.assertEqual(len(frames), 31)
        self.assertTrue(all(f.camera.eye == (0.0, -5.0, 1.0)
                            for f in frames))      # camera static
        self.assertEqual(frames[-1].values, {"z": 1.0})


class TestWave26DriversMotion(unittest.TestCase):
    def test_wave26_driver_error_report(self):
        system = d.DriverSystem()
        system.add("Hero.location.z", "x * 2", {"x": "Rig.location.x"})
        system.add("Hero.rotation.z", "1 / 0", {})
        state = {"Hero": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                          "scale": (1, 1, 1)},
                 "Rig": {"location": (3, 0, 0), "rotation": (0, 0, 0),
                         "scale": (1, 1, 1)}}
        report = system.report(state, frame=12)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], 1)
        good, bad = report["drivers"]
        self.assertTrue(good["ok"])
        self.assertEqual(good["value"], 6.0)       # good driver applied
        self.assertFalse(bad["ok"])
        self.assertIn("division by zero", bad["error"])
        self.assertEqual(report["state"]["Hero"]["location"][2], 6.0)
        self.assertEqual(state["Hero"]["location"][2], 0)  # input intact

    def test_wave26_motion_path_points(self):
        path = a.motion_path(lambda f: (f, f * f / 4, 0), range(5))
        self.assertEqual(len(path["points"]), 5)
        self.assertEqual(path["points"][2], (2.0, 1.0, 0.0))
        self.assertGreater(path["total_length"], 4.0)
        self.assertEqual(len(path["segment_lengths"]), 4)

    def test_wave26_onion_skin_ghosts(self):
        ghosts = a.onion_skin(lambda f: (f, 0, 0), frame=10,
                              before=2, after=2, step=1)
        self.assertEqual(sorted(ghosts), [-2.0, -1.0, 0.0, 1.0, 2.0])
        self.assertEqual(ghosts[0.0], (10, 0, 0))  # current frame
        self.assertEqual(ghosts[-2.0], (8, 0, 0))

    def test_wave26_trajectory_ribbon(self):
        ribbon = a.trajectory_ribbon(lambda f: (f, f * f / 4, 0),
                                     range(5), width=0.4)
        self.assertEqual(ribbon.vertex_count, 10)  # 2 verts per point
        self.assertEqual(ribbon.face_count, 8)
        lo, hi = ribbon.bounds()
        self.assertLess(lo[0], 0.0)                # width spreads trail
        self.assertGreater(hi[1], 4.0)

    def test_wave26_velocity_vectors(self):
        rows = a.velocity_vectors(lambda f: (f * f, 0, 0), [0, 1, 2],
                                  fps=1)
        self.assertEqual([r["speed"] for r in rows], [1.0, 2.0, 3.0])
        self.assertEqual(rows[1]["velocity"], (2.0, 0.0, 0.0))
        per_second = a.velocity_vectors(lambda f: (f / 24, 0, 0), [0, 24],
                                        fps=24)
        self.assertEqual(per_second[0]["speed"], 1.0)   # 1 unit / 1s

    def test_wave26_keyframe_markers_list(self):
        clip = a.Clip("x", {"arm": [(0, 0), (1, 90)],
                            "bob": [(0, 0), (0.5, 1), (1, 0)]})
        markers = a.keyframe_markers(clip)
        self.assertEqual([m["time"] for m in markers], [0.0, 0.5, 1.0])
        self.assertEqual(markers[0]["channels"], ["arm", "bob"])
        self.assertEqual(markers[1]["channels"], ["bob"])
        anim_markers = a.keyframe_markers(hero_anim())
        self.assertEqual([m["time"] for m in anim_markers], [0.0, 2.0])
        self.assertEqual(anim_markers[0]["channels"],
                         ["location", "rotation", "scale"])

    def test_wave26_path_length_report(self):
        report = a.path_length_report(lambda f: (f, 0, 0), [0, 1, 2],
                                      fps=24)
        self.assertEqual(report["total_length"], 2.0)
        self.assertEqual(report["chord_length"], 2.0)
        self.assertEqual(report["tortuosity"], 1.0)     # straight line
        self.assertEqual(report["mean_speed"], 24.0)    # units/second
        curved = a.path_length_report(
            lambda f: (math.cos(f), math.sin(f), 0),
            [i * math.pi / 8 for i in range(9)])
        self.assertGreater(curved["tortuosity"], 1.2)   # arc > chord
        self.assertAlmostEqual(curved["total_length"], math.pi, delta=0.05)


class TestWave26TimeRemap(unittest.TestCase):
    def test_wave26_strip_speed_change(self):
        strip = t.Strip("intro", duration_frames=48, speed=1.0,
                        trim_start_frames=10)
        fast = a.retime_strip(strip, 2.0)
        self.assertEqual((fast.speed, fast.duration_frames), (2.0, 24))
        slow = a.retime_strip(strip, 0.5)
        self.assertEqual(slow.duration_frames, 96)
        self.assertEqual(strip.duration_frames, 48)     # original intact
        with self.assertRaises(ValueError):
            a.retime_strip(strip, 0)

    def test_wave26_source_frames_needed(self):
        strip = t.Strip("intro", duration_frames=48, speed=2.0,
                        trim_start_frames=10)
        self.assertEqual(strip.source_frames_needed, 106.0)
        # retimed strip consumes the same source frames
        self.assertEqual(a.retime_strip(strip, 0.5).source_frames_needed,
                         106.0)

    def test_wave26_seconds_frames_roundtrip(self):
        for seconds, fps in ((2.5, 24), (1.0, 30), (10.0, 60)):
            frames = t.seconds_to_frames(seconds, fps)
            self.assertEqual(t.frames_to_seconds(frames, fps), seconds)
        self.assertEqual(t.seconds_to_frames(0.5, 24), 12)

    def test_wave26_retime_keyframes(self):
        track = a.Track("x", [(0, 0), (2, 10)])
        slow = a.retime_keyframes(track, 2.0)
        self.assertEqual(slow.duration, 4.0)
        self.assertEqual(slow.sample(2), 5.0)      # halfway, half speed
        self.assertEqual(track.sample(2), 10.0)    # source unmutated
        anim = a.retime_keyframes(hero_anim(), 0.5)
        self.assertEqual(anim.duration, 1.0)
        self.assertEqual(anim.sample(0.5)["location"], (2.0, 0.0, 0.5))
        with self.assertRaises(ValueError):
            a.retime_keyframes(track, -1)

    def test_wave26_reverse_playback(self):
        track = a.Track("x", [(0, 0, "ease_in"), (2, 10)])
        rev = a.reverse_playback(track)
        for time in (0.0, 0.5, 1.0, 1.5, 2.0):
            self.assertAlmostEqual(rev.sample(time),
                                   track.sample(2.0 - time))
        anim = a.reverse_playback(hero_anim())
        self.assertEqual(anim.sample(0)["location"], (4.0, 0.0, 1.0))
        self.assertEqual(anim.sample(2)["location"], (0.0, 0.0, 0.0))
        clip = a.reverse_playback(a.Clip("c", {"z": [(0, 0), (3, 9)]}))
        self.assertEqual(clip.sample(0), {"z": 9.0})


if __name__ == "__main__":
    unittest.main()
