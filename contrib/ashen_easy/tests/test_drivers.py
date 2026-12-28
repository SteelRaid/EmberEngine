"""Tests for ashen_easy.drivers + constraints composition."""
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ashen_easy import drivers as drv
from ashen_easy import constraints as con


def state():
    return {
        "Wheel": {"location": (0, 0, 1), "rotation": (0, 0, 0),
                  "scale": (1, 1, 1), "props": {"speed": 2.0}},
        "Piston": {"location": (2, 0, 1), "rotation": (0, 0, 0),
                   "scale": (1, 1, 1), "props": {}},
        "Hero": {"location": (3, 4, 0), "rotation": (0, 0, 90),
                 "scale": (2, 2, 2), "props": {}},
        "Cam": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                "scale": (1, 1, 1), "props": {}},
    }


class ExpressionTests(unittest.TestCase):
    def test_arithmetic_and_frame(self):
        self.assertEqual(drv.evaluate_expression("-frame*15", frame=4), -60)
        self.assertEqual(drv.evaluate_expression("2**3 + 7//2 + 7%3"), 12)
        self.assertAlmostEqual(drv.evaluate_expression("time*2", frame=48, fps=24), 4)

    def test_functions_and_constants(self):
        self.assertAlmostEqual(drv.evaluate_expression("sin(pi/2)"), 1)
        self.assertEqual(drv.evaluate_expression("clamp(99,0,10)"), 10)
        self.assertEqual(drv.evaluate_expression("lerp(0,10,0.25)"), 2.5)
        self.assertAlmostEqual(drv.evaluate_expression("degrees(radians(33))"), 33)
        self.assertEqual(drv.evaluate_expression("max(1,9,3)+min(4,2)"), 11)

    def test_conditional_and_comparison(self):
        self.assertEqual(drv.evaluate_expression("10 if frame>5 else 1", frame=9), 10)
        self.assertEqual(drv.evaluate_expression("1 if 1<2<3 else 0"), 1)
        self.assertEqual(drv.evaluate_expression("not 0"), 1)

    def test_unsafe_rejected(self):
        for bad in ("__import__('os')", "x.__class__", "[1,2][0]", "'a'",
                    "lambda x: x", "(x for x in y)", "open('f')"):
            with self.assertRaises(drv.DriverError, msg=bad):
                drv.evaluate_expression(bad, {"x": 1, "y": 2})

    def test_unknown_name_and_divzero(self):
        with self.assertRaisesRegex(drv.DriverError, "unknown name"):
            drv.evaluate_expression("nope+1")
        with self.assertRaises(drv.DriverError):
            drv.evaluate_expression("1/0")
        with self.assertRaises(drv.DriverError):
            drv.evaluate_expression("sqrt(-1)")

    def test_names(self):
        self.assertEqual(drv.expression_names("sin(w)+frame+pi"), ["frame", "w"])


class PathTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(drv.parse_path("My Cube.location.z"), ("My Cube", "location", 2))
        self.assertEqual(drv.parse_path("Cube.props.speed"), ("Cube", "props", "speed"))
        for bad in ("Cube", "Cube.color.r", "Cube.location.w", ".location.x"):
            with self.assertRaises(drv.DriverError):
                drv.parse_path(bad)

    def test_get_set(self):
        s = drv._norm_state(state())
        self.assertEqual(drv.get_channel(s, "Wheel.props.speed"), 2)
        drv.set_channel(s, "New.location.y", 5)
        self.assertEqual(s["New"]["location"], (0, 5, 0))
        with self.assertRaises(drv.DriverError):
            drv.get_channel(s, "Ghost.location.x")


class DriverSystemTests(unittest.TestCase):
    def test_spin_and_chain_order(self):
        ds = drv.DriverSystem()
        # Piston added first but depends on Wheel: dependency order must win.
        ds.add("Piston.location.z", "1+0.5*sin(radians(w))",
               variables={"w": "Wheel.rotation.x"})
        ds.add("Wheel.rotation.x", "frame*30")
        out = ds.evaluate(state(), frame=3)  # wheel=90deg -> piston z=1.5
        self.assertEqual(out["Wheel"]["rotation"][0], 90)
        self.assertAlmostEqual(out["Piston"]["location"][2], 1.5)

    def test_input_not_mutated(self):
        s = state()
        ds = drv.DriverSystem([drv.Driver("Wheel.rotation.x", "frame")])
        ds.evaluate(s, frame=9)
        self.assertEqual(s["Wheel"]["rotation"], (0, 0, 0))

    def test_props_and_modifiers(self):
        ds = drv.DriverSystem()
        ds.add("Piston.props.energy", "speed*100",
               variables={"speed": "Wheel.props.speed"},
               modifiers=[("clamp", 0, 10), ("offset", 1)])
        out = ds.evaluate(state(), frame=0)
        self.assertEqual(out["Piston"]["props"]["energy"], 11)

    def test_cycle_detected(self):
        ds = drv.DriverSystem()
        ds.add("Wheel.location.x", "p", variables={"p": "Piston.location.x"})
        ds.add("Piston.location.x", "w", variables={"w": "Wheel.location.x"})
        with self.assertRaisesRegex(drv.DriverError, "cycle"):
            ds.evaluate(state())

    def test_mute_duplicate_remove(self):
        ds = drv.DriverSystem()
        ds.add("Wheel.rotation.x", "frame", mute=True)
        with self.assertRaises(drv.DriverError):
            ds.add("Wheel.rotation.x", "frame")
        self.assertEqual(ds.evaluate(state(), 5)["Wheel"]["rotation"][0], 0)
        ds.remove("Wheel.rotation.x")
        self.assertEqual(len(ds), 0)

    def test_unbound_variable_fails_at_add(self):
        with self.assertRaisesRegex(drv.DriverError, "unbound"):
            drv.Driver("Wheel.rotation.x", "speed*2")

    def test_callable_and_constant_variables(self):
        ds = drv.DriverSystem()
        ds.add("Wheel.location.z", "base + lift",
               variables={"base": 1.5, "lift": lambda s, f: f * 0.1})
        self.assertAlmostEqual(ds.evaluate(state(), 10)["Wheel"]["location"][2], 2.5)

    def test_serialize_roundtrip(self):
        ds = drv.DriverSystem()
        ds.add("Piston.location.z", "1+sin(radians(w))",
               variables={"w": "Wheel.rotation.x"},
               modifiers=[("scale", 2)])
        ds2 = drv.DriverSystem.from_dict(ds.to_dict())
        self.assertEqual(ds2.evaluate(state(), 1), ds.evaluate(state(), 1))

    def test_sample_frames(self):
        ds = drv.DriverSystem([drv.Driver("Wheel.rotation.x", "frame*10")])
        frames = ds.sample_frames(state(), range(4))
        self.assertEqual([f["Wheel"]["rotation"][0] for f in frames],
                         [0, 10, 20, 30])


class ConstraintTests(unittest.TestCase):
    def test_copy_location_offset_axes_influence(self):
        stack = con.ConstraintStack([
            con.CopyLocation("Hero", axes="xy", offset=(0, 0, 5))])
        out = stack.evaluate(state(), "Cam")
        self.assertEqual(out["Cam"]["location"], (3, 4, 0))  # z untouched
        half = con.ConstraintStack([
            con.CopyLocation("Hero", influence=0.5)])
        self.assertEqual(half.evaluate(state(), "Cam")["Cam"]["location"],
                         (1.5, 2.0, 0.0))

    def test_copy_rotation_invert_and_scale(self):
        stack = con.ConstraintStack([
            con.CopyRotation("Hero", invert=True),
            con.CopyScale("Hero")])
        out = stack.evaluate(state(), "Cam")["Cam"]
        self.assertEqual(out["rotation"], (0, 0, -90))
        self.assertEqual(out["scale"], (2, 2, 2))

    def test_limits(self):
        s = state(); s["Cam"]["location"] = (99, -99, 0.1)
        s["Cam"]["rotation"] = (0, 0, 270); s["Cam"]["scale"] = (0.01, 1, 50)
        stack = con.ConstraintStack([
            con.LimitLocation(x=(-5, 5), y=(-5, None), z=(0.5, 3)),
            con.LimitRotation(z=(-90, 90)),
            con.LimitScale(x=(0.1, None), z=(None, 4))])
        out = stack.evaluate(s, "Cam")["Cam"]
        self.assertEqual(out["location"], (5, -5, 0.5))
        self.assertEqual(out["rotation"][2], 90)
        self.assertEqual(out["scale"], (0.1, 1, 4))

    def test_stack_order_matters_and_move(self):
        # Copy then limit clamps; limit then copy does not.
        a = con.ConstraintStack([con.CopyLocation("Hero", name="copy"),
                                 con.LimitLocation(x=(None, 1), name="lim")])
        self.assertEqual(a.evaluate(state(), "Cam")["Cam"]["location"][0], 1)
        a.move("lim", -1)
        self.assertEqual(a.names, ["lim", "copy"])
        self.assertEqual(a.evaluate(state(), "Cam")["Cam"]["location"][0], 3)

    def test_track_to_yaw_pitch(self):
        # Hero at (3,4,0) from origin: yaw atan2(3,4); target above -> pitch.
        stack = con.ConstraintStack([con.TrackTo("Hero")])
        rot = stack.evaluate(state(), "Cam")["Cam"]["rotation"]
        self.assertAlmostEqual(rot[2], math.degrees(math.atan2(3, 4)))
        self.assertAlmostEqual(rot[0], 0)
        up = con.ConstraintStack([con.TrackTo((0, 1, 1))])
        self.assertAlmostEqual(
            up.evaluate(state(), "Cam")["Cam"]["rotation"][0], 45)

    def test_damped_track_steps(self):
        stack = con.ConstraintStack([
            con.DampedTrack((1, 0, 0), max_degrees_per_second=24, pitch=False)])
        rot = stack.evaluate(state(), "Cam", fps=24)["Cam"]["rotation"]
        self.assertAlmostEqual(rot[2], 1.0)  # 24dps / 24fps, toward 90deg

    def test_child_of_rotated_parent(self):
        s = state()  # Hero yaw 90 at (3,4,0); offset +Y -> world -X? Rz90*(0,2,0)=(-2,0,0)
        stack = con.ConstraintStack([con.ChildOf("Hero", offset=(0, 2, 1))])
        out = stack.evaluate(s, "Cam")["Cam"]
        self.assertAlmostEqual(out["location"][0], 1.0)
        self.assertAlmostEqual(out["location"][1], 4.0)
        self.assertEqual(out["location"][2], 1.0)
        self.assertEqual(out["rotation"][2], 90)

    def test_floor_only_raises(self):
        s = state(); s["Cam"]["location"] = (0, 0, -2)
        stack = con.ConstraintStack([con.Floor(offset=0.5)])
        self.assertEqual(stack.evaluate(s, "Cam")["Cam"]["location"][2], 0.5)
        s["Cam"]["location"] = (0, 0, 9)
        self.assertEqual(stack.evaluate(s, "Cam")["Cam"]["location"][2], 9)

    def test_follow_path(self):
        path = con.FollowPath([(0, 0, 0), (10, 0, 0), (10, 10, 0)],
                              offset=0.75, face=True)
        stack = con.ConstraintStack([path])
        out = stack.evaluate(state(), "Cam")["Cam"]
        self.assertEqual(out["location"], (10, 5, 0))
        self.assertAlmostEqual(out["rotation"][2], 0)  # travelling +Y
        self.assertAlmostEqual(path.length, 20)

    def test_follow_path_driven_channel_and_loop(self):
        s = state(); s["Cam"]["props"]["u"] = 1.25
        stack = con.ConstraintStack([con.FollowPath(
            [(0, 0, 0), (4, 0, 0)], offset_channel="Cam.props.u", loop=True)])
        self.assertEqual(stack.evaluate(s, "Cam")["Cam"]["location"], (1, 0, 0))

    def test_transformation_remap(self):
        s = state(); s["Wheel"]["props"]["speed"] = 5.0
        stack = con.ConstraintStack([con.Transformation(
            "Wheel.props.speed", "Cam.rotation.z",
            src_range=(0, 10), dst_range=(-90, 90))])
        self.assertEqual(stack.evaluate(s, "Cam")["Cam"]["rotation"][2], 0)
        s["Wheel"]["props"]["speed"] = 99  # clamped
        self.assertEqual(stack.evaluate(s, "Cam")["Cam"]["rotation"][2], 90)

    def test_mute_and_missing_target(self):
        stack = con.ConstraintStack([con.CopyLocation("Hero", mute=True)])
        self.assertEqual(stack.evaluate(state(), "Cam")["Cam"]["location"], (0, 0, 0))
        bad = con.ConstraintStack([con.CopyLocation("Ghost")])
        with self.assertRaises(drv.DriverError):
            bad.evaluate(state(), "Cam")

    def test_serialize_roundtrip_all_types(self):
        stack = con.ConstraintStack([
            con.CopyLocation("Hero", axes="xy", offset=(0, 0, 2), name="c"),
            con.LimitLocation(z=(0.5, None), name="l"),
            con.TrackTo((1, 2, 3), name="t"),
            con.DampedTrack("Hero", name="d"),
            con.ChildOf("Hero", offset=(1, 0, 0), name="ch"),
            con.Floor(offset=0.2, name="f"),
            con.FollowPath([(0, 0, 0), (1, 0, 0)], offset=0.5, name="p"),
            con.Transformation("Wheel.props.speed", "Cam.rotation.x", name="tr"),
            con.CopyRotation("Hero", name="cr"),
            con.CopyScale("Hero", name="cs"),
            con.LimitRotation(z=(-9, 9), name="lr"),
            con.LimitScale(x=(0.1, 2), name="ls"),
        ])
        clone = con.ConstraintStack.from_dict(stack.to_dict())
        self.assertEqual(clone.to_dict(), stack.to_dict())
        self.assertEqual(clone.evaluate(state(), "Cam"),
                         stack.evaluate(state(), "Cam"))


class CompositionTests(unittest.TestCase):
    def test_driver_then_constraint(self):
        ds = drv.DriverSystem()
        ds.add("Hero.location.z", "frame*0.5")
        stack = con.ConstraintStack([
            con.CopyLocation("Hero", offset=(0, 0, 2)),
            con.LimitLocation(z=(None, 3.0))])
        s = ds.evaluate(state(), frame=10)       # hero z=5
        out = stack.evaluate(s, "Cam")           # copy z=7 -> limited 3
        self.assertEqual(out["Cam"]["location"], (3, 4, 3))

    def test_evaluate_graph_roundtrip(self):
        from ashen_easy.scene_graph import SceneGraph
        g = SceneGraph()
        g.add_box("Hero", at=(1, 2, 0))
        g.add_empty("Cam")
        ds = drv.DriverSystem([drv.Driver("Hero.location.z", "frame*0.25")])
        stacks = {"Cam": con.ConstraintStack(
            [con.CopyLocation("Hero", offset=(0, 0, 2))])}
        out = drv.evaluate_graph(g, ds, stacks, frame=8)
        self.assertEqual(g.objects["Hero"].transform.location, (1, 2, 2))
        self.assertEqual(g.objects["Cam"].transform.location, (1, 2, 4))
        self.assertEqual(out["Cam"]["location"], (1, 2, 4))


if __name__ == "__main__":
    unittest.main()
