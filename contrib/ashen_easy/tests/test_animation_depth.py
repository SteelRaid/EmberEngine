"""Depth tests: graph-editor F-curves/F-modifiers/actions, NLA blend/
extrapolation/meta, driver variable types, new constraints.
Run: python contrib/ashen_easy/tests/test_animation_depth.py"""
import json
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ashen_easy import animation as anim
from ashen_easy import constraints as con
from ashen_easy import drivers as drv

FCurve, FCurvePoint, Action = anim.FCurve, anim.FCurvePoint, anim.Action


class FCurveTests(unittest.TestCase):
    def test_bezier_passes_through_keys_smooth(self):
        c = FCurve("location", 2, [(0, 0), (12, 3), (24, 0)])
        self.assertEqual(c.evaluate(0), 0)
        self.assertEqual(c.evaluate(12), 3)
        self.assertAlmostEqual(c.evaluate(6), c.evaluate(18), places=6)
        self.assertGreater(c.evaluate(6), 1.5)  # eased, above linear mid

    def test_explicit_handles_shape_curve(self):
        flat = FCurve("x", 0, [FCurvePoint(0, 0, handle_right=(8, 0)),
                               FCurvePoint(24, 10, handle_left=(16, 10))])
        self.assertLess(flat.evaluate(6), 2.5)   # slow start
        self.assertGreater(flat.evaluate(18), 7.5)

    def test_vector_handles_are_straight(self):
        c = FCurve("x", 0, [FCurvePoint(0, 0, handle_right_type="vector"),
                            FCurvePoint(10, 10, handle_left_type="vector")])
        self.assertAlmostEqual(c.evaluate(5), 5.0, places=6)

    def test_auto_clamped_no_overshoot(self):
        c = FCurve("x", 0, [(0, 0), (10, 10), (11, 10), (21, 0)])
        vals = [c.evaluate(f / 10) for f in range(0, 211)]
        self.assertLessEqual(max(vals), 10.001)
        self.assertGreaterEqual(min(vals), -0.001)

    def test_interpolation_families(self):
        for fam in ("constant", "linear", "sine", "quad", "cubic", "quart",
                    "quint", "expo", "circ", "back", "bounce", "elastic"):
            c = FCurve("x", 0, [(0, 0, fam), (10, 10)])
            self.assertEqual(c.evaluate(0), 0, fam)
            self.assertEqual(c.evaluate(10), 10, fam)
        const = FCurve("x", 0, [(0, 1, "constant"), (10, 9)])
        self.assertEqual(const.evaluate(9.9), 1)
        back = FCurve("x", 0, [FCurvePoint(0, 0, "back", "out"),
                                FCurvePoint(10, 10)])
        self.assertGreater(max(back.evaluate(f / 10) for f in range(101)), 10)

    def test_easing_directions_differ(self):
        ein = FCurve("x", 0, [FCurvePoint(0, 0, "cubic", "in"),
                              FCurvePoint(10, 10)])
        eout = FCurve("x", 0, [FCurvePoint(0, 0, "cubic", "out"),
                               FCurvePoint(10, 10)])
        self.assertLess(ein.evaluate(5), eout.evaluate(5))

    def test_extrapolation(self):
        c = FCurve("x", 0, [(0, 0, "linear"), (10, 10)])
        self.assertEqual(c.evaluate(-5), 0)
        self.assertEqual(c.evaluate(15), 10)
        c.extrapolation = "linear"
        self.assertEqual(c.evaluate(-5), -5)
        self.assertEqual(c.evaluate(15), 15)

    def test_edit_ops(self):
        c = FCurve("x", 0, [(0, 0), (10, 5), (20, 0)])
        c.insert(10, 8)                       # replace
        self.assertEqual(c.evaluate(10), 8)
        c.move_point(10, dframe=2, dvalue=1)
        self.assertEqual(c.evaluate(12), 9)
        c.delete(12)
        self.assertEqual(len(c), 2)
        with self.assertRaises(ValueError):
            c.delete(99)
        c.scale_values(2)
        self.assertEqual(c.evaluate(20), 0)

    def test_smooth_and_decimate(self):
        c = FCurve("x", 0, [(i, float(i % 2)) for i in range(11)])
        c.smooth(1.0)
        self.assertAlmostEqual(c.points[1].value, 0.0)
        line = FCurve("x", 0, [(i, float(i), "linear") for i in range(11)])
        self.assertGreater(line.decimate(0.01), 5)
        self.assertAlmostEqual(line.evaluate(5), 5.0, places=5)

    def test_derivative_and_normalized(self):
        c = FCurve("x", 0, [(0, 0, "linear"), (10, 20)])
        self.assertAlmostEqual(c.derivative(5), 2.0, places=3)
        self.assertAlmostEqual(c.normalized(5), 0.5, places=3)

    def test_dict_roundtrip(self):
        c = FCurve("rotation", 2, [(0, 0), (24, 90)], group="Arm")
        c.add_modifier(anim.NoiseModifier(0.5, seed=7))
        d = json.loads(json.dumps(c.to_dict()))
        c2 = FCurve.from_dict(d)
        self.assertEqual(c2.group, "Arm")
        self.assertAlmostEqual(c.evaluate(7), c2.evaluate(7), places=9)

    def test_track_bridge(self):
        track = anim.Track("h", [(0, 0), (2, 4)])
        curve = FCurve.from_track(track)
        self.assertAlmostEqual(curve.evaluate(1), 2.0, places=6)
        self.assertEqual(curve.to_track().sample(2), 4)


class FModifierTests(unittest.TestCase):
    def base(self):
        return FCurve("x", 0, [(0, 0, "linear"), (10, 10)])

    def test_cycles_repeat_and_offset(self):
        c = self.base()
        c.add_modifier(anim.CyclesModifier("repeat", "repeat"))
        self.assertAlmostEqual(c.evaluate(15), 5)
        self.assertAlmostEqual(c.evaluate(-5), 5)
        c2 = self.base()
        c2.add_modifier(anim.CyclesModifier("repeat_offset",
                                            "repeat_offset"))
        self.assertAlmostEqual(c2.evaluate(25), 25)
        self.assertAlmostEqual(c2.evaluate(-5), -5)

    def test_cycles_mirror_and_limit(self):
        c = self.base()
        c.add_modifier(anim.CyclesModifier("mirror", "mirror",
                                           cycles_after=1))
        self.assertAlmostEqual(c.evaluate(15), 5)
        self.assertAlmostEqual(c.evaluate(35), 10)  # beyond limit: hold end

    def test_noise_deterministic(self):
        a, b = self.base(), self.base()
        a.add_modifier(anim.NoiseModifier(1, 0.2, seed=3, depth=2))
        b.add_modifier(anim.NoiseModifier(1, 0.2, seed=3, depth=2))
        self.assertEqual([a.evaluate(f) for f in range(20)],
                         [b.evaluate(f) for f in range(20)])
        self.assertNotEqual(a.evaluate(3), 3.0)

    def test_limits_stepped_generator_fng_envelope(self):
        c = self.base()
        c.add_modifier(anim.LimitsModifier(min_y=2, max_y=8))
        self.assertEqual((c.evaluate(0), c.evaluate(10)), (2, 8))
        s = self.base()
        s.add_modifier(anim.SteppedModifier(step=4))
        self.assertEqual(s.evaluate(5), s.evaluate(4))
        self.assertEqual(s.evaluate(7.9), s.evaluate(4))
        g = self.base()
        g.add_modifier(anim.GeneratorModifier((1, 2)))  # 1+2x replaces
        self.assertEqual(g.evaluate(3), 7)
        f = self.base()
        f.add_modifier(anim.FNGModifier("sin", amplitude=2, frequency=0))
        self.assertAlmostEqual(f.evaluate(5), 5.0)  # sin(0)=0 added
        e = FCurve("x", 0, [(0, 1, "linear"), (10, 1)])
        e.add_modifier(anim.EnvelopeModifier(
            0, -1, 1, control_points=[(0, -0.5, 0.5), (10, -2, 2)]))
        self.assertAlmostEqual(e.evaluate(0), 0.5)
        self.assertAlmostEqual(e.evaluate(10), 2.0)

    def test_restricted_range_and_influence(self):
        c = self.base()
        c.add_modifier(anim.GeneratorModifier(
            (100,), additive=True, frame_start=2, frame_end=8,
            blend_in=2, blend_out=2))
        self.assertEqual(c.evaluate(0), 0)
        self.assertAlmostEqual(c.evaluate(5), 105)
        self.assertEqual(c.evaluate(10), 10)
        half = self.base()
        half.add_modifier(anim.LimitsModifier(max_y=0, influence=0.5))
        self.assertAlmostEqual(half.evaluate(10), 5.0)


class ActionTests(unittest.TestCase):
    def test_action_evaluate_groups_clip(self):
        action = Action("wave", markers=[(12, "peak")])
        action.add_fcurve("rotation", 2, [(0, 0), (24, 90)], group="Arm")
        action.add_fcurve("location", 2, [(0, 1), (24, 1)])
        self.assertEqual(action.frame_range, (0, 24))
        self.assertAlmostEqual(action.evaluate(24)[("rotation", 2)], 90)
        self.assertIn("Arm", action.groups)
        clip = action.to_clip()
        self.assertAlmostEqual(clip.sample(24)["rotation[2]"], 90)
        back = Action.from_dict(json.loads(json.dumps(action.to_dict())))
        self.assertEqual(back.markers[0].name, "peak")

    def test_action_from_clip_vector(self):
        clip = anim.Clip("c", {"pos": [(0, (0, 0, 0)), (1, (1, 2, 3))]})
        action = Action.from_clip(clip)
        self.assertEqual(len(action.fcurves), 3)
        self.assertAlmostEqual(action.evaluate(1)[("pos", 2)], 3)


class NLADepthTests(unittest.TestCase):
    def clip(self, name="c", value=10.0, dur=2.0):
        return anim.Clip(name, {"x": [(0, value), (dur, value)]})

    def test_blend_modes(self):
        base = anim.Layer("b", [anim.Strip(self.clip(value=0.25))])
        for mode, expected in (("subtract", -0.5), ("darken", 0.25),
                               ("lighten", 0.75), ("difference", 0.5),
                               ("screen", 0.8125), ("multiply", 0.1875)):
            top = anim.Layer("t", [anim.Strip(self.clip(value=0.75),
                                              mode=mode)])
            got = anim.Mixer([base, top]).sample(1)["x"]
            self.assertAlmostEqual(got, expected, places=6, msg=mode)

    def test_extrapolation_hold(self):
        strip = anim.Strip(self.clip(), start=5, extrapolation="hold")
        mixer = anim.Mixer([anim.Layer("l", [strip])], base={"x": 0})
        self.assertEqual(mixer.sample(0)["x"], 10)
        self.assertEqual(mixer.sample(99)["x"], 10)
        fwd = anim.Strip(self.clip(), start=5, extrapolation="hold_forward")
        mixer2 = anim.Mixer([anim.Layer("l", [fwd])], base={"x": 0})
        self.assertEqual(mixer2.sample(0)["x"], 0)
        self.assertEqual(mixer2.sample(99)["x"], 10)

    def test_trim_and_animated_influence(self):
        ramp = anim.Clip("r", {"x": [(0, 0), (4, 40)]})
        strip = anim.Strip(ramp, action_start=1, action_end=3)
        self.assertAlmostEqual(strip.occupied, 2)
        self.assertAlmostEqual(strip.sample_values(0)["x"], 10)
        fade = anim.Strip(self.clip(), influence_curve=FCurve(
            "i", 0, [(0, 0, "linear"), (2, 1)]))
        mixer = anim.Mixer([anim.Layer("l", [fade])], base={"x": 0})
        self.assertAlmostEqual(mixer.sample(1)["x"], 5.0)

    def test_meta_strip_and_tweak_and_bake(self):
        meta = anim.MetaStrip(
            [anim.Strip(self.clip(value=4)), ], start=10, scale=2)
        self.assertAlmostEqual(meta.occupied, 4)
        mixer = anim.Mixer([anim.Layer("l", [meta])], base={"x": 0})
        self.assertEqual(mixer.sample(11)["x"], 4)
        layers = [anim.Layer("a", [anim.Strip(self.clip(value=1))]),
                  anim.Layer("b", [anim.Strip(self.clip(value=100))])]
        self.assertEqual(anim.Mixer(layers, tweak="a").sample(1)["x"], 1)
        baked = anim.Mixer(layers).bake(fps=2)
        self.assertEqual(baked.sample(1)["x"], 100)

    def test_layer_lock_and_strip_mute(self):
        layer = anim.Layer("l", lock=True)
        with self.assertRaises(ValueError):
            layer.add(anim.Strip(self.clip()))
        muted = anim.Strip(self.clip(), mute=True)
        self.assertEqual(anim.Mixer([anim.Layer("l", [muted])],
                                    base={"x": 3}).sample(1)["x"], 3)

    def test_strip_accepts_action(self):
        action = Action("a", [FCurve("x", 0, [(0, 0), (2, 20)])])
        strip = anim.Strip(action)
        self.assertAlmostEqual(strip.sample_values(2)["x[0]"], 20)


def state():
    return {
        "A": {"location": (0, 0, 0), "rotation": (0, 0, 90),
              "scale": (1, 1, 1), "props": {"u": 0.5}},
        "B": {"location": (3, 4, 0), "rotation": (0, 0, 0),
              "scale": (1, 2, 1), "props": {}},
    }


class DriverDepthTests(unittest.TestCase):
    def test_variable_types(self):
        st = state()
        self.assertAlmostEqual(drv.variable_value(
            {"type": "distance", "objects": ("A", "B")}, st), 5.0)
        self.assertAlmostEqual(drv.variable_value(
            {"type": "rotational_difference", "objects": ("A", "B")}, st),
            math.pi / 2)
        self.assertAlmostEqual(drv.variable_value(
            {"type": "transform_channel", "object": "A",
             "channel": "rotation", "axis": "z"}, st), math.pi / 2)
        self.assertAlmostEqual(drv.variable_value(
            {"type": "transform_channel", "object": "B",
             "channel": "location", "axis": "x"}, st), 3.0)

    def test_driver_types(self):
        for dtype, expected in (("average", 3.0), ("sum", 6.0),
                                ("min", 2.0), ("max", 4.0)):
            ds = drv.DriverSystem()
            ds.add("B.location.z", variables={"a": 2.0, "b": 4.0},
                   driver_type=dtype)
            self.assertEqual(ds.evaluate(state())["B"]["location"][2],
                             expected, dtype)

    def test_fmodifier_on_driver_and_roundtrip(self):
        ds = drv.DriverSystem()
        ds.add("B.location.z", "d", variables={
            "d": {"type": "distance", "objects": ("A", "B")}},
            modifiers=[anim.LimitsModifier(max_y=4)])
        self.assertEqual(ds.evaluate(state())["B"]["location"][2], 4)
        ds2 = drv.DriverSystem.from_dict(
            json.loads(json.dumps(ds.to_dict())))
        self.assertEqual(ds2.evaluate(state())["B"]["location"][2], 4)

    def test_bad_variable_type(self):
        with self.assertRaises(drv.DriverError):
            drv.DriverSystem().add("B.location.z", "v",
                                   variables={"v": {"type": "nope"}})


class ConstraintDepthTests(unittest.TestCase):
    def test_copy_transforms_and_limit_distance(self):
        out = con.ConstraintStack([con.CopyTransforms("A")]).evaluate(
            state(), "B")["B"]
        self.assertEqual(out["location"], (0.0, 0.0, 0.0))
        out = con.ConstraintStack(
            [con.LimitDistance("A", 2.5, "on_surface")]).evaluate(
            state(), "B")["B"]
        self.assertAlmostEqual(math.dist(out["location"], (0, 0, 0)), 2.5)
        inside = con.ConstraintStack(
            [con.LimitDistance("A", 10, "inside")]).evaluate(
            state(), "B")["B"]
        self.assertEqual(inside["location"], (3.0, 4.0, 0.0))

    def test_stretch_and_maintain_volume(self):
        out = con.ConstraintStack(
            [con.StretchTo("B", rest_length=2.5, volume=1)]).evaluate(
            state(), "A")["A"]
        self.assertAlmostEqual(out["scale"][1], 2.0)          # 5/2.5
        self.assertAlmostEqual(out["scale"][0], 1 / math.sqrt(2))
        self.assertAlmostEqual(out["rotation"][2],
                               math.degrees(math.atan2(3, 4)))
        vol = con.ConstraintStack([con.MaintainVolume("y")]).evaluate(
            state(), "B")["B"]
        product = vol["scale"][0] * vol["scale"][1] * vol["scale"][2]
        self.assertAlmostEqual(product, 1.0)

    def test_locked_track_and_clamp_to(self):
        out = con.ConstraintStack([con.LockedTrack("B")]).evaluate(
            state(), "A")["A"]
        self.assertAlmostEqual(out["rotation"][2],
                               math.degrees(math.atan2(3, 4)))
        self.assertEqual(out["rotation"][0], 0.0)
        clamped = con.ConstraintStack(
            [con.ClampTo([(0, 0, 0), (10, 0, 0)])]).evaluate(
            state(), "B")["B"]
        self.assertEqual(clamped["location"], (3.0, 0.0, 0.0))

    def test_action_constraint(self):
        action = Action("wave", [FCurve("rotation", 2, [(0, 0), (24, 90)])])
        out = con.ConstraintStack(
            [con.ActionConstraint(action, "A.props.u", (0, 1))]).evaluate(
            state(), "B")["B"]
        self.assertAlmostEqual(out["rotation"][2], 45.0, places=5)

    def test_animated_influence_and_roundtrip(self):
        curve = FCurve("i", 0, [(0, 0, "linear"), (24, 1)])
        stack = con.ConstraintStack(
            [con.CopyLocation("A", influence_curve=curve)])
        self.assertEqual(stack.evaluate(state(), "B", frame=0)
                         ["B"]["location"], (3.0, 4.0, 0.0))
        mid = stack.evaluate(state(), "B", frame=12)["B"]["location"]
        self.assertEqual(mid, (1.5, 2.0, 0.0))
        stack2 = con.ConstraintStack.from_dict(
            json.loads(json.dumps(stack.to_dict())))
        self.assertEqual(stack2.evaluate(state(), "B", frame=12)
                         ["B"]["location"], (1.5, 2.0, 0.0))

    def test_new_types_roundtrip(self):
        stack = con.ConstraintStack([
            con.CopyTransforms("A"), con.LimitDistance("A", 2),
            con.StretchTo("A", 2, 0.5), con.LockedTrack("A"),
            con.ClampTo([(0, 0, 0), (1, 1, 1)], cyclic=True),
            con.MaintainVolume("z")])
        names = con.ConstraintStack.from_dict(
            json.loads(json.dumps(stack.to_dict()))).names
        self.assertEqual(names, stack.names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
