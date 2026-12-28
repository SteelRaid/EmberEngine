"""Tests for ashen_easy.animation. Run from the repo root:

    python -m unittest discover -s contrib/ashen_easy/tests -v
    python contrib/ashen_easy/tests/test_animation.py
"""
import math
import pathlib
import sys
import unittest

# Import without assuming contrib/ashen_easy/__init__.py exists yet:
# contrib/ on sys.path makes ashen_easy a namespace package; fall back to
# loading animation.py directly by path if a package __init__ interferes.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
try:
    from ashen_easy import animation as anim
except Exception:  # pragma: no cover
    import importlib.util
    _path = pathlib.Path(__file__).resolve().parents[1] / "animation.py"
    _spec = importlib.util.spec_from_file_location("ashen_easy_animation", _path)
    anim = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(anim)

_NAMES = ("CameraPose Clip DollyZoomPath FlyPath FollowConstraint Layer "
          "LookAtConstraint MapPath Mixer OrbitPath PoseTrack Shot Strip "
          "Track apply_constraints dolly_zoom ease easing_names fly "
          "get_easing lerp_angle map_path orbit steps").split()
for _name in _NAMES:
    globals()[_name] = getattr(anim, _name)


def assert_vec(case, got, want, places=6):
    case.assertEqual(len(got), len(want))
    for g, w in zip(got, want):
        case.assertAlmostEqual(g, w, places=places)


class EasingTests(unittest.TestCase):
    def test_endpoints(self):
        for name in easing_names():
            if name == "hold":
                self.assertEqual(ease(name, 0), 0.0)
                self.assertEqual(ease(name, 1), 0.0)  # jump happens at next key
                continue
            self.assertAlmostEqual(ease(name, 0), 0.0, places=9, msg=name)
            self.assertAlmostEqual(ease(name, 1), 1.0, places=9, msg=name)

    def test_known_values(self):
        self.assertEqual(ease("linear", 0.3), 0.3)
        self.assertEqual(ease("ease_in", 0.5), 0.25)
        self.assertEqual(ease("ease_out", 0.5), 0.75)
        self.assertEqual(ease("smoothstep", 0.5), 0.5)
        self.assertAlmostEqual(ease("ease_in_out_cubic", 0.5), 0.5)

    def test_aliases_and_callable_and_clamp(self):
        self.assertEqual(get_easing("ease-in-out"), get_easing("ease_in_out"))
        self.assertEqual(get_easing("smooth"), get_easing("smoothstep"))
        self.assertEqual(ease(lambda t: t * t, 0.5), 0.25)
        self.assertEqual(ease(None, 0.4), 0.4)
        self.assertEqual(ease("linear", 5), 1.0)
        self.assertEqual(ease("linear", -5), 0.0)

    def test_unknown_easing_raises_with_names(self):
        with self.assertRaisesRegex(ValueError, "unknown easing"):
            get_easing("wobbly")

    def test_steps(self):
        fn = steps(4)
        self.assertEqual([fn(t) for t in (0, 0.24, 0.25, 0.99, 1)],
                         [0.0, 0.0, 0.25, 0.75, 1.0])
        with self.assertRaises(ValueError):
            steps(0)

    def test_back_and_elastic_overshoot(self):
        self.assertGreater(max(ease("back_out", t / 100) for t in range(101)), 1.0)
        self.assertGreater(max(ease("elastic_out", t / 100) for t in range(101)), 1.0)

    def test_monotonic_family(self):
        for name in ("linear", "smoothstep", "ease_in_out", "ease_out_cubic",
                     "ease_in_sine", "ease_out_expo"):
            vals = [ease(name, t / 50) for t in range(51)]
            self.assertEqual(vals, sorted(vals), name)


class TrackTests(unittest.TestCase):
    def test_linear_scalar_and_vector(self):
        self.assertEqual(Track("x", [(0, 0), (2, 10)]).sample(1), 5.0)
        tr = Track("pos", [(0, (0, 0, 0)), (2, (2, 4, 6))])
        self.assertEqual(tr.sample(1), (1.0, 2.0, 3.0))

    def test_easing_shapes_segment_starting_at_key(self):
        tr = Track("x", [(0, 0, "ease_in"), (2, 10, "linear"), (4, 20)])
        self.assertEqual(tr.sample(1), 2.5)    # ease_in(0.5)=0.25
        self.assertEqual(tr.sample(3), 15.0)   # second segment is linear

    def test_hold_jumps_at_next_key(self):
        tr = Track("x", [(0, 1, "hold"), (2, 9)])
        self.assertEqual(tr.sample(1.999), 1.0)
        self.assertEqual(tr.sample(2), 9.0)

    def test_rekey_replaces_and_keys_sort(self):
        tr = Track("x").add(2, 10).add(0, 0).add(2, 20)
        self.assertEqual(len(tr), 2)
        self.assertEqual(tr.sample(2), 20.0)
        self.assertEqual((tr.start, tr.end, tr.duration), (0.0, 2.0, 2.0))

    def test_extrapolation_modes(self):
        keys = [(0, 0), (2, 10)]
        clamp_tr = Track("x", keys)
        self.assertEqual((clamp_tr.sample(-1), clamp_tr.sample(99)), (0.0, 10.0))
        loop = Track("x", keys, extrapolation="loop")
        self.assertEqual(loop.sample(3), 5.0)
        self.assertEqual(loop.sample(4), 0.0)   # exact wrap -> first key
        ping = Track("x", keys, extrapolation="pingpong")
        self.assertEqual(ping.sample(3), 5.0)
        self.assertEqual(ping.sample(4), 0.0)
        self.assertEqual(ping.sample(6), 10.0)
        extend = Track("x", keys, extrapolation="extend")
        self.assertEqual(extend.sample(4), 20.0)
        self.assertEqual(extend.sample(-2), -10.0)

    def test_angle_track_shortest_arc(self):
        tr = Track("az", [(0, 350), (2, 10)], angle=True)
        self.assertAlmostEqual(tr.sample(1) % 360, 0.0)
        self.assertAlmostEqual(lerp_angle(10, 350, 0.5) % 360, 0.0)
        with self.assertRaises(ValueError):
            Track("bad", [(0, (1, 2))], angle=True)

    def test_invalid_tracks(self):
        with self.assertRaises(ValueError):
            Track("empty").sample(0)
        with self.assertRaises(ValueError):
            Track("mix", [(0, 1), (1, (1, 2))])
        with self.assertRaises(ValueError):
            Track("mix", [(0, (1, 2)), (1, (1, 2, 3))])
        with self.assertRaises(ValueError):
            Track("x", [(0, 0)], extrapolation="bounce")
        with self.assertRaises(ValueError):
            Track("x", [(0, 0, "nope"), (1, 1)])
        self.assertEqual(Track("one", [(3, 7)]).sample(99), 7.0)


class ClipTests(unittest.TestCase):
    def test_dict_and_fluent_build(self):
        clip = Clip("wave", {"arm": [(0, 0), (1, 90)]})
        self.assertEqual(clip.sample(0.5), {"arm": 45.0})
        self.assertEqual(clip.duration, 1.0)
        fluent = Clip("wave").key("arm", 0, 0).key("arm", 1, 90, "ease_out")
        self.assertEqual(fluent.sample(1), {"arm": 90.0})

    def test_sample_modes_and_explicit_duration(self):
        clip = Clip("c", {"x": [(0, 0), (2, 10)]}, duration=4)
        self.assertEqual(clip.duration, 4.0)
        self.assertEqual(clip.sample(99), {"x": 10.0})          # clamp
        self.assertEqual(clip.sample(5, mode="loop"), {"x": 5.0})
        self.assertEqual(clip.sample(6, mode="pingpong"), {"x": 10.0})
        with self.assertRaises(ValueError):
            clip.sample(0, mode="spin")


class MixerTests(unittest.TestCase):
    def setUp(self):
        self.walk = Clip("walk", {"bob": [(0, 0.0), (0.5, 0.1), (1, 0.0)]})
        self.wave = Clip("wave", {"arm": [(0, 0), (1, 90)]})

    def test_layered_sample_and_inactive_absent(self):
        mixer = Mixer([Layer("base", [Strip(self.walk, repeat=4)]),
                       Layer("top", [Strip(self.wave, start=1, blend_in=0.5)])])
        self.assertNotIn("arm", mixer.sample(0.25))
        out = mixer.sample(1.25)
        self.assertAlmostEqual(out["bob"], 0.05)
        self.assertAlmostEqual(out["arm"], 22.5)  # no base: value as-is
        self.assertEqual(mixer.duration, 4.0)

    def test_replace_blends_against_base_and_lower(self):
        clip = Clip("c", {"x": [(0, 100), (2, 100)]})
        mixer = Mixer([Layer("l", [Strip(clip, blend_in=2)])], base={"x": 0})
        self.assertEqual(mixer.sample(0)["x"], 0.0)
        self.assertAlmostEqual(mixer.sample(1)["x"], 50.0)  # smoothstep(.5)
        self.assertAlmostEqual(mixer.sample(2)["x"], 100.0)

    def test_add_and_multiply_modes(self):
        add = Clip("a", {"x": [(0, 10), (1, 10)]})
        mul = Clip("m", {"x": [(0, 3), (1, 3)]})
        mixer = Mixer([Layer("l", [Strip(add, mode="add"),
                                   Strip(mul, mode="multiply")])],
                      base={"x": 2})
        self.assertEqual(mixer.sample(0.5)["x"], 36.0)  # (2+10)*3
        no_base = Mixer([Layer("l", [Strip(add, mode="add", blend_in=1)])])
        self.assertAlmostEqual(no_base.sample(0.5)["x"], 5.0)  # fades from 0

    def test_speed_repeat_reverse_and_end_value(self):
        clip = Clip("c", {"x": [(0, 0), (1, 10)]})
        fast = Mixer([Layer("l", [Strip(clip, speed=2)])])
        self.assertEqual(fast.sample(0.25)["x"], 5.0)
        self.assertEqual(fast.duration, 0.5)
        rep = Mixer([Layer("l", [Strip(clip, repeat=2)])])
        self.assertEqual(rep.sample(1.5)["x"], 5.0)
        self.assertEqual(rep.sample(2.0)["x"], 10.0)  # end, not wrapped to 0
        rev = Mixer([Layer("l", [Strip(clip, reverse=True)])])
        self.assertEqual(rev.sample(0.25)["x"], 7.5)

    def test_blend_out_and_weight_and_mute_solo(self):
        clip = Clip("c", {"x": [(0, 100), (2, 100)]})
        mixer = Mixer([Layer("l", [Strip(clip, blend_out=2, weight=0.5)])],
                      base={"x": 0})
        self.assertAlmostEqual(mixer.sample(1)["x"], 25.0)  # .5 env * .5 weight
        muted = Mixer([Layer("a", [Strip(clip)], mute=True),
                       Layer("b", [Strip(self.wave)])])
        self.assertNotIn("x", muted.sample(0))
        solo = Mixer([Layer("a", [Strip(clip)]),
                      Layer("b", [Strip(self.wave)], solo=True)])
        self.assertEqual(set(solo.sample(0.5)), {"arm"})

    def test_crossfade(self):
        a = Clip("a", {"x": [(0, 0), (4, 0)]})
        b = Clip("b", {"x": [(0, 100), (2, 100)]})
        mixer = Mixer.crossfade(a, b, at=1, duration=2)
        self.assertEqual(mixer.sample(0.5)["x"], 0.0)
        self.assertAlmostEqual(mixer.sample(2)["x"], 50.0)
        self.assertAlmostEqual(mixer.sample(3)["x"], 100.0)
        with self.assertRaises(ValueError):
            Mixer.crossfade(a, b, at=0, duration=0)

    def test_vector_channels_mix(self):
        a = Clip("a", {"pos": [(0, (0, 0, 0)), (1, (0, 0, 0))]})
        b = Clip("b", {"pos": [(0, (2, 4, 6)), (1, (2, 4, 6))]})
        mixer = Mixer([Layer("l", [Strip(a), Strip(b, mode="add")])])
        self.assertEqual(mixer.sample(0)["pos"], (2.0, 4.0, 6.0))
        bad = Mixer([Layer("l", [Strip(a),
                                 Strip(Clip("s", {"pos": [(0, 1), (1, 1)]}))])])
        with self.assertRaises(ValueError):
            bad.sample(0)

    def test_strip_validation(self):
        with self.assertRaises(ValueError):
            Strip(self.walk, speed=0)
        with self.assertRaises(ValueError):
            Strip(self.walk, mode="bogus_blend")
        with self.assertRaises(ValueError):
            Strip(Clip("empty"))  # zero duration, no explicit strip duration


class CameraPoseTests(unittest.TestCase):
    def test_pose_basics_and_ashen_unpack(self):
        pose = CameraPose((3, -5, 2), (0, 0, 2), 36)
        eye, target, fov = pose  # Camera.look_at(*pose)
        self.assertEqual((eye, target, fov), ((3.0, -5.0, 2.0), (0.0, 0.0, 2.0), 36.0))
        self.assertEqual(pose.to_camera_kwargs()["fov"], 36.0)
        self.assertAlmostEqual(pose.distance, math.sqrt(34))
        assert_vec(self, pose.direction,
                   (-3 / math.sqrt(34), 5 / math.sqrt(34), 0.0))
        self.assertEqual(pose.to_dict()["eye"], pose.eye)

    def test_pose_validation_and_blend(self):
        with self.assertRaises(ValueError):
            CameraPose((0, 0, 0), (0, 0, 0))
        with self.assertRaises(ValueError):
            CameraPose((1, 0, 0), (0, 0, 0), 200)
        a = CameraPose((0, -10, 0), (0, 0, 0), 40)
        b = CameraPose((10, 0, 0), (0, 0, 2), 60)
        mid = a.blend(b, 0.5)
        self.assertEqual(mid.eye, (5.0, -5.0, 0.0))
        self.assertEqual(mid.fov, 50.0)


class OrbitTests(unittest.TestCase):
    def test_azimuth_convention_matches_ashen_orbit(self):
        path = orbit(target=(0, 0, 1), radius=10, azimuth=(0, 90),
                     elevation=0, duration=4, easing="linear")
        assert_vec(self, path.sample(0).eye, (10, 0, 1))    # +X
        assert_vec(self, path.sample(4).eye, (0, 10, 1))    # toward +Y
        top = OrbitPath((0, 0, 0), 10, 0, 90, duration=1)
        assert_vec(self, top.sample(0).eye, (0, 0, 10))     # elevation = above

    def test_radius_fov_pairs_and_target_drift(self):
        path = orbit((0, 0, 0), radius=(10, 5), azimuth=0, elevation=0,
                     fov=(30, 60), target_end=(10, 0, 0),
                     duration=2, easing="linear")
        end = path.sample(2)
        assert_vec(self, end.target, (10, 0, 0))
        assert_vec(self, end.eye, (15, 0, 0))
        self.assertEqual(end.fov, 60.0)
        self.assertAlmostEqual(path.sample(1).distance, 7.5)

    def test_azimuth_wraps_short_way(self):
        path = orbit((0, 0, 0), 10, azimuth=(350, 10), elevation=0,
                     duration=2, easing="linear")
        assert_vec(self, path.sample(1).eye, (10, 0, 0))  # through 0, not 180

    def test_invalid_and_sampling_helpers(self):
        with self.assertRaises(ValueError):
            orbit(radius=0)
        with self.assertRaises(ValueError):
            orbit(elevation=120)
        path = orbit(duration=2)
        self.assertEqual(len(path.sample_many(5)), 5)
        self.assertEqual(len(path.frames(fps=24)), 49)
        self.assertEqual(path.sample(-99), path.sample(0))   # t clamps
        clip = path.to_clip(keys=5)
        self.assertEqual(set(clip.sample(1)), {"eye", "target", "fov"})


class FlyTests(unittest.TestCase):
    def test_endpoints_and_smooth_passes_waypoint(self):
        path = fly([(0, 0, 2), (0, 10, 2), (10, 10, 2)],
                   duration=4, easing="linear")
        assert_vec(self, path.sample(0).eye, (0, 0, 2))
        assert_vec(self, path.sample(2).eye, (0, 10, 2))  # middle waypoint
        assert_vec(self, path.sample(4).eye, (10, 10, 2))

    def test_look_ahead_and_end_heading(self):
        path = fly([(0, 0, 2), (0, 20, 2)], duration=4, easing="linear")
        pose = path.sample(0)
        self.assertGreater(pose.target[1], pose.eye[1])  # gazes +Y, ahead
        end = path.sample(4)
        self.assertGreater(end.target[1], end.eye[1])    # keeps heading
        self.assertNotEqual(end.eye, end.target)

    def test_fixed_sync_and_callable_targets(self):
        fixed = fly([(0, 0, 2), (10, 0, 2)], look_at=(5, 5, 1),
                    duration=2, easing="linear")
        self.assertEqual(fixed.sample(1).target, (5.0, 5.0, 1.0))
        sync = fly([(0, 0, 2), (10, 0, 2)],
                   look_at=[(0, 10, 0), (10, 10, 0)],
                   duration=2, easing="linear", smooth=False)
        assert_vec(self, sync.sample(1).target, (5, 10, 0))
        fn = fly([(0, 0, 2), (10, 0, 2)], look_at=lambda t: (t, 9, 0),
                 duration=2, easing="linear")
        self.assertEqual(fn.sample(1).target, (1.0, 9.0, 0.0))

    def test_straight_segments_and_static(self):
        path = FlyPath([(0, 0, 0), (10, 0, 0), (10, 10, 0)], smooth=False,
                       duration=2, easing="linear", look_at=(0, 0, 5))
        assert_vec(self, path.sample(0.5).eye, (5, 0, 0))
        static = fly([(1, 2, 3)], duration=1)
        pose = static.sample(0.5)
        self.assertEqual(pose.eye, (1.0, 2.0, 3.0))
        self.assertGreater(pose.target[1], pose.eye[1])  # faces north
        with self.assertRaises(ValueError):
            fly([])


class DollyZoomTests(unittest.TestCase):
    def test_subject_size_preserved_while_dollying_in(self):
        path = dolly_zoom((0, 0, 1), distance=(20, 6), fov_start=35,
                          duration=4, easing="linear")
        sizes = []
        for t in (0, 1, 2, 3, 4):
            pose = path.sample(t)
            sizes.append(math.tan(math.radians(pose.fov) / 2) * pose.distance)
        for size in sizes:
            self.assertAlmostEqual(size, sizes[0], places=9)
        self.assertEqual(path.sample(0).fov, 35.0)
        self.assertGreater(path.sample(4).fov, 90.0)  # zoomed out, closer in
        self.assertAlmostEqual(path.sample(4).distance, 6.0)

    def test_eye_start_subject_height_and_manual_fov(self):
        path = DollyZoomPath((0, 0, 0), eye_start=(-20, 0, 0), distance=5,
                             subject_height=4, duration=2, easing="linear")
        assert_vec(self, path.sample(0).eye, (-20, 0, 0))
        self.assertAlmostEqual(path.sample(0).fov,
                               math.degrees(2 * math.atan(2 / 20)))
        assert_vec(self, path.sample(2).eye, (-5, 0, 0))
        manual = dolly_zoom((0, 0, 0), distance=(10, 10), fov=(30, 60),
                            duration=2, easing="linear")
        self.assertEqual(manual.sample(1).fov, 45.0)

    def test_impossible_zoom_rejected_up_front(self):
        with self.assertRaises(ValueError):
            dolly_zoom((0, 0, 0), distance=(20, 0.5), fov_start=60)
        with self.assertRaises(ValueError):
            dolly_zoom((0, 0, 0), direction=(0, 0, 0))


class MapPathTests(unittest.TestCase):
    def test_north_up_invariants(self):
        path = map_path([(0, 0), (0, 40), (30, 40)], height=(60, 25),
                        duration=6, easing="linear", tilt_deg=30)
        for i in range(13):
            pose = path.sample(i * 0.5)
            self.assertAlmostEqual(pose.eye[0], pose.target[0])  # never sideways
            self.assertLessEqual(pose.eye[1], pose.target[1])    # eye south
            self.assertGreater(pose.eye[2], pose.target[2])

    def test_top_down_altitude_and_zoom(self):
        path = map_path([(0, 0), (0, 40)], height=(60, 25),
                        duration=6, easing="linear")
        start, end = path.sample(0), path.sample(6)
        assert_vec(self, start.eye, (0, 0, 60))
        assert_vec(self, end.eye, (0, 40, 25))
        assert_vec(self, end.target, (0, 40, 0))
        tilted = MapPath([(0, 0)], height=50, tilt_deg=45, duration=1)
        pose = tilted.sample(0)
        self.assertAlmostEqual(pose.eye[2], 50.0)   # altitude preserved
        self.assertAlmostEqual(pose.eye[1], -50.0)  # displaced south

    def test_single_waypoint_zoom_and_validation(self):
        path = map_path([(10, 20)], height=(80, 20), duration=4,
                        easing="linear")
        self.assertEqual(path.sample(2).eye, (10.0, 20.0, 50.0))
        with self.assertRaises(ValueError):
            map_path([(0, 0)], height=0)
        with self.assertRaises(ValueError):
            map_path([(0, 0)], tilt_deg=90)
        with self.assertRaises(ValueError):
            map_path([])


class PoseTrackTests(unittest.TestCase):
    def test_keyframed_poses_with_easing(self):
        track = PoseTrack([(0, (0, -10, 2), (0, 0, 1), 40, "ease_in"),
                           (2, (10, 0, 2), (0, 0, 1), 60)])
        self.assertEqual(track.duration, 2.0)
        mid = track.sample(1)  # ease_in(0.5) = 0.25 of the way
        assert_vec(self, mid.eye, (2.5, -7.5, 2))
        self.assertEqual(mid.fov, 45.0)
        self.assertEqual(track.sample(99).fov, 60.0)  # clamps
        with self.assertRaises(ValueError):
            PoseTrack([(0, (0, 0, 0))])
        with self.assertRaises(ValueError):
            PoseTrack([])


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        self.pose = CameraPose((0, -10, 2), (0, 0, 0), 45)

    def test_look_at_point_offset_influence(self):
        c = LookAtConstraint((5, 5, 0), offset=(0, 0, 1.6))
        out = c.apply(self.pose)
        self.assertEqual(out.eye, self.pose.eye)
        self.assertEqual(out.target, (5.0, 5.0, 1.6))
        half = LookAtConstraint((10, 0, 0), influence=0.5).apply(self.pose)
        self.assertEqual(half.target, (5.0, 0.0, 0.0))

    def test_look_at_moving_targets(self):
        track = Track("hero", [(0, (0, 0, 0)), (2, (10, 0, 0))])
        out = LookAtConstraint(track).apply(self.pose, t=1)
        self.assertEqual(out.target, (5.0, 0.0, 0.0))
        out = LookAtConstraint(lambda t: (t, 0, 0)).apply(self.pose, t=3)
        self.assertEqual(out.target, (3.0, 0.0, 0.0))
        path = map_path([(0, 0), (0, 40)], height=50, duration=4,
                        easing="linear")
        out = LookAtConstraint(path).apply(self.pose, t=2)
        self.assertEqual(out.target, (0.0, 20.0, 0.0))

    def test_follow_offset_heading_and_aim(self):
        hero = Track("hero", [(0, (0, 0, 0)), (2, (10, 0, 0))])
        follow = FollowConstraint(hero, offset=(0, -6, 2))
        out = follow.apply(self.pose, t=1)
        self.assertEqual(out.eye, (5.0, -6.0, 2.0))
        self.assertEqual(out.target, (5.0, 0.0, 0.0))
        swung = FollowConstraint((0, 0, 0), offset=(0, -6, 2),
                                 heading_deg=90).apply(self.pose)
        assert_vec(self, swung.eye, (6, 0, 2))  # offset rotated about Z
        no_aim = FollowConstraint((0, 0, 0), offset=(0, -6, 2),
                                  look_at=False).apply(self.pose)
        self.assertEqual(no_aim.target, self.pose.target)

    def test_follow_influence_and_stack_order(self):
        half = FollowConstraint((10, 0, 0), offset=(0, -10, 2),
                                influence=0.5).apply(self.pose)
        self.assertEqual(half.eye, (5.0, -10.0, 2.0))
        out = apply_constraints(self.pose, [
            FollowConstraint((0, 0, 0), offset=(0, -6, 2)),
            LookAtConstraint((0, 100, 0)),  # later constraint wins the aim
        ])
        self.assertEqual(out.eye, (0.0, -6.0, 2.0))
        self.assertEqual(out.target, (0.0, 100.0, 0.0))
        with self.assertRaises(ValueError):
            LookAtConstraint((0, 0, 0), influence=2)
        with self.assertRaises(TypeError):
            apply_constraints(self.pose, [object()])


class ShotTests(unittest.TestCase):
    def test_shot_combines_path_mixer_constraints(self):
        walk = Clip("walk", {"bob": [(0, 0.0), (0.5, 0.1), (1, 0.0)]})
        mixer = Mixer([Layer("base", [Strip(walk, repeat=4)])])
        shot = Shot(camera=map_path([(0, 0), (0, 40)], height=(60, 25),
                                    duration=4, easing="linear"),
                    clip=mixer,
                    constraints=[LookAtConstraint((0, 40, 0))])
        self.assertEqual(shot.duration, 4.0)
        frame = shot.sample(2)
        self.assertEqual(frame.target, (0.0, 40.0, 0.0))  # constraint applied
        self.assertAlmostEqual(frame.values["bob"], 0.0)
        self.assertEqual(frame.fov, frame.camera.fov)
        frames = shot.frames(fps=24)
        self.assertEqual(len(frames), 97)
        self.assertEqual(frames[-1].t, 4.0)
        self.assertEqual(frame.to_dict()["t"], 2.0)

    def test_shot_static_callable_and_duration_inference(self):
        clip = Clip("c", {"x": [(0, 0), (3, 3)]})
        static = Shot(camera=CameraPose((0, -5, 1), (0, 0, 0)), clip=clip)
        self.assertEqual(static.duration, 3.0)  # inferred from clip
        self.assertEqual(static.sample(1).values, {"x": 1.0})
        fn = Shot(camera=lambda t: CameraPose((t, -5, 1), (0, 0, 0)),
                  duration=2)
        self.assertEqual(fn.sample(1).eye, (1.0, -5.0, 1.0))
        with self.assertRaises(ValueError):
            Shot()
        with self.assertRaises(ValueError):
            Shot(camera=CameraPose((0, -5, 1), (0, 0, 0)))  # no duration

    def test_docstring_tour_smoke(self):
        height = Track("height", [(0, 1.0), (2, 3.0, "ease_out"), (4, 1.0)])
        self.assertGreater(height.sample(1.0), 1.0)
        pose = orbit(target=(0, 0, 1), radius=8, azimuth=(0, 90),
                     elevation=20, duration=4).sample(2.0)
        self.assertAlmostEqual(pose.distance, 8.0)


if __name__ == "__main__":
    unittest.main()
