"""Breadth wave: animation/rigging sub-features (Blender, no modelling/
GUI/2D). One test per feature added to animation.py, rigging.py,
constraints.py, drivers.py, joints.py, timeline.py.
Run: python3 this file, or pytest."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("ASHEN_RUST", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ashen_easy import animation as a, constraints as con, drivers as drv
from ashen_easy import rigging as rig, timeline as tl
import joints as jnt
from physics import World


def state():
    return {"A": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                  "scale": (1, 1, 1), "props": {}},
            "B": {"location": (2, 0, 0), "rotation": (0, 0, 90),
                  "scale": (2, 2, 2), "props": {"speed": 3.0}},
            "Cam": {"location": (0, 0, 5), "rotation": (0, 0, 90),
                    "scale": (1, 1, 1), "props": {}}}


class TestAnimationBreadth(unittest.TestCase):
    def test_keying_sets(self):
        self.assertEqual(len(a.keying_set_channels("loc_rot_scale")), 9)
        self.assertEqual(a.keying_set_channels("location"),
                         (("location", 0), ("location", 1), ("location", 2)))
        with self.assertRaises(ValueError):
            a.keying_set_channels("nope")

    def test_autokey_replace_and_only_needed(self):
        ak = a.AutoKeyer(keying_set="location", only_insert_needed=True)
        self.assertEqual(len(ak.record(0, {"location": (0, 0, 1)})), 3)
        self.assertEqual(ak.record(0, {"location": (0, 0, 1)}), [])
        self.assertEqual(ak.record(24, {"location": (0, 0, 2)}),
                         [("location", 2)])
        self.assertEqual(ak.action.evaluate(12)[("location", 2)], 1.5)

    def test_autokey_insert_available(self):
        action = a.Action("x")
        action.add_fcurve("location", 2, [(0, 0.0)])
        ak = a.AutoKeyer(action, "loc_rot", mode="insert_available")
        self.assertEqual(ak.record(10, {"location": (1, 2, 3),
                                        "rotation": (0, 0, 90)}),
                         [("location", 2)])

    def test_bake_action_callable_and_clip(self):
        baked = a.bake_action(lambda f: {"x": f * f, "p": (f, 0, 0)},
                              0, 4, step=2)
        self.assertEqual(baked.evaluate(2)[("x", 0)], 4.0)
        self.assertEqual(baked.evaluate(4)[("p", 0)], 4.0)
        clip = a.Clip("c", {"bob": [(0, 0.0), (1, 1.0)]})
        self.assertEqual(a.bake_action(clip, 0, 1, 0.5).evaluate(0.5)
                         [("bob", 0)], 0.5)

    def test_clean_keyframes(self):
        curve = a.FCurve("x", 0, [(0, 0), (1, 1), (2, 2), (3, 5), (4, 6)])
        self.assertEqual(a.clean_keyframes(curve), 1)
        self.assertEqual([p.frame for p in curve.points], [0, 2, 3, 4])

    def test_dope_sheet_and_jump(self):
        action = a.Action("act")
        action.add_fcurve("location", 2, [(0, 0), (24, 1)])
        action.add_fcurve("rotation", 0, [(24, 90)])
        summary = a.dope_sheet_summary(action)
        self.assertEqual(sorted(summary["frames"]), [0.0, 24.0])
        self.assertEqual(len(summary["frames"][24.0]["channels"]), 2)
        self.assertEqual(a.next_keyframe(action, 0), 24.0)
        self.assertEqual(a.previous_keyframe(action, 24), 0.0)
        self.assertIsNone(a.next_keyframe(action, 24))

    def test_mirror_and_scale_fcurve_time(self):
        curve = a.FCurve("x", 0, [(0, 0, "linear"), (10, 5, "linear")])
        mirrored = a.mirror_fcurve(curve)
        self.assertEqual(mirrored.evaluate(0), 5.0)
        self.assertEqual(mirrored.evaluate(10), 0.0)
        slow = a.scale_fcurve_time(curve, 2.0)
        self.assertEqual(slow.frame_range, (0.0, 20.0))
        self.assertEqual(slow.evaluate(10), 2.5)

    def test_motion_path_and_onion_skin(self):
        path = a.motion_path(lambda f: (f * f, 0, 0), [0, 1, 2])
        self.assertEqual(path["segment_lengths"], [1.0, 3.0])
        self.assertEqual(path["total_length"], 4.0)
        ghosts = a.onion_skin(lambda f: f * 10, 5, before=2, after=1)
        self.assertEqual(ghosts, {-2.0: 30.0, -1.0: 40.0, 0.0: 50.0,
                                  1.0: 60.0})

    def test_pose_tools(self):
        self.assertEqual(a.pose_breakdown({"x": 0}, {"x": 10}, 0.25),
                         {"x": 2.5})
        self.assertEqual(a.push_pose({"x": 10}, {"x": 0}, 2.0), {"x": 20.0})
        self.assertEqual(a.relax_pose({"x": 10}, {"x": 0}, 0.5), {"x": 5.0})
        self.assertEqual(a.pose_breakdown({"p": (0, 0, 0)},
                                          {"p": (2, 4, 6)}, 0.5),
                         {"p": (1.0, 2.0, 3.0)})

    def test_slotted_action(self):
        act = a.SlottedAction("walk")
        act.add_slot("Hero").add_fcurve("location", 2, [(0, 0), (24, 1)])
        act.add_slot("Villain").add_fcurve("location", 2, [(0, 5), (24, 5)])
        act.assign("HeroObj", "Hero").assign("BadObj", "Villain")
        self.assertEqual(act.evaluate("HeroObj", 12), {("location", 2): 0.5})
        self.assertEqual(act.evaluate("BadObj", 12), {("location", 2): 5.0})
        clone = a.SlottedAction.from_dict(act.to_dict())
        self.assertEqual(clone.slot_for("HeroObj"), "Hero")
        with self.assertRaises(ValueError):
            act.evaluate("Nobody", 0)


class TestRiggingBreadth(unittest.TestCase):
    def arm(self):
        arm = rig.Armature()
        arm.add_bone("hips", (0, 0, 1), (0, 0, 1.2), collections=("core",))
        arm.add_bone("ctrl", (0, 0, 1.2), (0, 0, 1.5), parent="hips",
                     deform=False, use_connect=True,
                     custom_shape="circle")
        arm.add_bone("spine", (9, 9, 9), (0, 0, 1.6), parent="hips",
                     use_connect=True, bbone_segments=4)
        return arm

    def test_bone_properties_and_connect(self):
        arm = self.arm()
        self.assertEqual(arm.bone("spine").head, (0.0, 0.0, 1.2))
        self.assertEqual(arm.deform_bones, ["hips", "spine"])
        self.assertEqual(arm.bones_in_collection("core"), ["hips"])
        clone = rig.Armature.from_dict(arm.to_dict())
        self.assertFalse(clone.bone("ctrl").deform)
        self.assertEqual(clone.bone("ctrl").custom_shape, "circle")
        with self.assertRaises(ValueError):
            rig.Bone("x", (0, 0, 0), (0, 0, 1), inherit_scale="bogus")

    def test_non_deform_bone_does_not_skin(self):
        arm = self.arm()
        arm.rotate("ctrl", (1, 0, 0), 90)
        out = rig.skin([(0, 0, 1.1)], [{"ctrl": 1.0}], arm)
        self.assertEqual(out, [(0.0, 0.0, 1.1)])   # unweighted: stays
        weights = rig.auto_weights([(0, 0, 1.3)], arm)
        self.assertNotIn("ctrl", weights[0])

    def test_inherit_rotation_off_and_rest_position(self):
        arm = rig.Armature()
        arm.add_bone("root", (0, 0, 0), (0, 0, 1))
        arm.add_bone("child", (0, 0, 1), (0, 0, 2), parent="root",
                     inherit_rotation=False)
        arm.rotate("root", (1, 0, 0), 90)
        head, tail = arm.head("child"), arm.tail("child")
        self.assertAlmostEqual(head[1], -1.0, places=6)  # head follows
        self.assertAlmostEqual(tail[2] - head[2], 1.0, places=6)  # upright
        arm.set_pose_position("rest")
        self.assertEqual(arm.head("child"), (0.0, 0.0, 1.0))

    def test_locks_and_collection_visibility(self):
        arm = self.arm()
        arm.set_lock("hips", location=(True, False, False),
                     scale=(False, False, True))
        arm.set_location("hips", (5, 2, 0))
        self.assertEqual(arm.location("hips"), (0.0, 2.0, 0.0))
        arm.set_scale("hips", (2, 2, 9))
        self.assertEqual(arm.scale("hips"), (2.0, 2.0, 1.0))
        arm.set_collection_visible("core", False)
        self.assertNotIn("hips", arm.visible_bones())

    def test_rotation_orders_roundtrip(self):
        for order in rig.ROTATION_ORDERS:
            q = rig.euler_to_quaternion((20, 30, 40), order)
            e = rig.quaternion_to_euler(q, order)
            for got, want in zip(e, (20, 30, 40)):
                self.assertAlmostEqual(got, want, places=5)
        arm = self.arm()
        arm.set_euler_order("hips", (0, 0, 90), "ZYX")
        self.assertAlmostEqual(arm.euler_order("hips", "ZYX")[2], 90,
                               places=5)
        arm.set_axis_angle("hips", (0, 0, 1), 45)
        self.assertAlmostEqual(arm.euler_order("hips")[2], 45, places=5)

    def test_envelope_and_bbone(self):
        arm = self.arm()
        weights = rig.envelope_weights([(0, 0, 1.1), (5, 5, 5)], arm)
        self.assertAlmostEqual(sum(weights[0].values()), 1.0)
        self.assertEqual(weights[1], {})
        points = rig.bbone_points(arm, "spine")
        self.assertEqual(len(points), 5)
        self.assertEqual(points[0], arm.head("spine"))
        self.assertEqual(points[-1], arm.tail("spine"))

    def test_vertex_groups(self):
        vg = rig.VertexGroups(4)
        vg.assign("hips.L", [0, 1], 0.5)
        vg.assign("hips.L", [1], 0.5, mode="add")
        vg.assign("hips.L", [0], 0.25, mode="subtract")
        self.assertEqual(vg.weights("hips.L"), {0: 0.25, 1: 1.0})
        self.assertEqual(vg.select("hips.L", 0.5), [1])
        self.assertEqual(vg.mirror_names(), ["hips.R"])
        self.assertEqual(vg.to_weights()[1],
                         {"hips.L": 1.0, "hips.R": 1.0})
        vg.copy("hips.L", "backup")
        vg.remove("backup", [0])
        self.assertEqual(vg.weights("backup"), {1: 1.0})

    def test_weight_paint_ops(self):
        self.assertEqual(rig.clean_weights([{"a": 0.99, "b": 0.01}]),
                         [{"a": 1.0}])
        self.assertEqual(rig.quantize_weights([{"a": 0.3, "b": 0.7}], 4),
                         [{"a": 0.25, "b": 0.75}])
        leveled = rig.weight_levels([{"a": 0.25, "b": 0.75}], gain=2.0)
        self.assertAlmostEqual(leveled[0]["a"], 0.5 / 1.5)
        grad = rig.gradient_weights([(0, 0, 0), (1, 0, 0), (2, 0, 0)],
                                    [{"hips": 1.0}] * 3, "spine",
                                    (0, 0, 0), (2, 0, 0))
        self.assertEqual(grad[0], {"hips": 1.0})
        self.assertEqual(grad[1], {"hips": 0.5, "spine": 0.5})
        self.assertEqual(grad[2], {"spine": 1.0})
        moved = rig.transfer_weights([(0, 0, 0), (10, 0, 0)],
                                     [{"a": 1.0}, {"b": 1.0}],
                                     [(9, 0, 0), (1, 0, 0)])
        self.assertEqual(moved, [{"b": 1.0}, {"a": 1.0}])

    def test_flip_and_apply_as_rest(self):
        arm = rig.humanoid()
        arm.rotate("upper_arm.L", (0, 0, 1), 30)
        left_tail = arm.tail("upper_arm.L")
        rig.flip_pose(arm)
        right_tail = arm.tail("upper_arm.R")
        self.assertAlmostEqual(right_tail[0], -left_tail[0], places=6)
        self.assertAlmostEqual(right_tail[1], left_tail[1], places=6)
        rest = rig.apply_pose_as_rest(arm)
        for got, want in zip(rest.head("upper_arm.R"),
                             arm.head("upper_arm.R")):
            self.assertAlmostEqual(got, want, places=9)
        self.assertEqual(rest.quaternion("upper_arm.R"), (1.0, 0.0, 0.0, 0.0))


class TestConstraintsDriversBreadth(unittest.TestCase):
    def test_pivot_orbits_owner(self):
        out = con.ConstraintStack([con.Pivot("A", offset=(1, 0, 0))]) \
            .evaluate(state(), "Cam")
        self.assertAlmostEqual(out["Cam"]["location"][0], 0.0, places=6)
        self.assertAlmostEqual(out["Cam"]["location"][1], 1.0, places=6)

    def test_shrinkwrap_surface_and_points(self):
        wrap = con.Shrinkwrap(vertices=[(0, 0, 0), (2, 0, 0), (0, 2, 0)],
                              faces=[(0, 1, 2)], offset=0.5,
                              along_normal=True)
        point, normal = wrap.nearest((0.5, 0.5, 3))
        self.assertEqual(point, (0.5, 0.5, 0.0))
        self.assertEqual(normal, (0.0, 0.0, 1.0))
        out = con.ConstraintStack([wrap]).evaluate(state(), "Cam")
        self.assertEqual(out["Cam"]["location"], (0.0, 0.0, 0.5))
        cloud = con.Shrinkwrap(points=[(1, 1, 1), (9, 9, 9)])
        self.assertEqual(cloud.nearest((0, 0, 5))[0], (1.0, 1.0, 1.0))
        clone = con.constraint_from_dict(wrap.to_dict())
        self.assertEqual(clone.nearest((0.5, 0.5, 3))[0], point)

    def test_armature_constraint_weighted(self):
        stack = con.ConstraintStack(
            [con.ArmatureConstraint([("A", 1), ("B", 1)])])
        out = stack.evaluate(state(), "Cam")["Cam"]
        self.assertEqual(out["location"], (1.0, 0.0, 0.0))
        self.assertEqual(out["rotation"], (0.0, 0.0, 45.0))
        self.assertEqual(out["scale"], (1.5, 1.5, 1.5))

    def test_stack_duplicate_and_bake(self):
        stack = con.ConstraintStack([con.CopyLocation("B", name="copy")])
        stack.duplicate("copy")
        self.assertEqual(stack.names, ["copy", "copy.copy"])
        baked = stack.bake(state(), "Cam", [0, 24])
        self.assertEqual(baked[0]["location"], (2.0, 0.0, 0.0))
        self.assertEqual(set(baked), {0, 24})

    def test_context_property_and_use_self(self):
        ds = drv.DriverSystem()
        ds.add("Cam.location.z", "self_location_z + f",
               variables={"f": {"type": "context_property",
                                "property": "frame"}},
               use_self=True)
        self.assertEqual(ds.evaluate(state(), frame=2)["Cam"]["location"][2],
                         7.0)
        self.assertEqual(drv.variable_value(
            {"type": "context_property", "property": "time", "fps": 24},
            state(), frame=48), 2.0)

    def test_driver_copy_rename_debug(self):
        driver = drv.Driver("Cam.location.x", "a * 2",
                            variables={"a": "B.location.x"})
        info = driver.debug(state())
        self.assertEqual(info["value"], 4.0)
        self.assertEqual(info["variables"], {"a": 2.0})
        driver.rename_variable("a", "bb")
        self.assertEqual(driver.expression, "bb * 2")
        self.assertEqual(driver.value(state()), 4.0)
        clone = driver.copy_to("Cam.location.y")
        self.assertEqual(clone.target, "Cam.location.y")
        self.assertEqual(clone.value(state()), 4.0)


class TestTimelineBreadth(unittest.TestCase):
    def timeline(self):
        return (tl.Timeline(fps=24)
                .video("a.mp4", seconds=2, channel=2)
                .video("b.mp4", seconds=2, channel=2))

    def test_mask_multicam_and_top_strip(self):
        t = self.timeline().mask("m", seconds=1, channel=3) \
            .multicam("angle2", seconds=1, channel=4, at_frame=0)
        self.assertEqual(t.strip("m").kind, "mask")
        self.assertEqual(t.strip("angle2").meta["angle"], "angle2")
        self.assertEqual(t.top_strip_at(10).name, "angle2")
        t.mute_channel(4)
        self.assertEqual(t.top_strip_at(10).name, "m")
        t.lock_channel(2)
        self.assertIn(2, t.channel_locked)

    def test_preview_range_and_camera_markers(self):
        t = self.timeline()
        t.set_preview_range(10, 50)
        self.assertEqual(t.preview_range, (10, 50))
        t.marker("M", at_frame=0, camera="Cam1") \
            .marker("N", at_frame=60, camera="Cam2")
        self.assertEqual(t.camera_at(30), "Cam1")
        self.assertEqual(t.camera_at(90), "Cam2")
        t.bind_camera("M", "CamWide")
        self.assertEqual(t.camera_at(30), "CamWide")

    def test_roll_ripple_slide_swap(self):
        t = self.timeline()
        t.roll_edit("a", "b", 12)
        self.assertEqual((t.strip("a").duration_frames,
                          t.strip("b").frame_start,
                          t.strip("b").trim_start_frames), (60, 60, 12))
        self.assertEqual(t.strip("b").end_frame, 96)
        t2 = self.timeline().marker("end", at_frame=96)
        t2.ripple_trim("a", -12)
        self.assertEqual(t2.strip("b").frame_start, 36)
        self.assertEqual(t2.markers[0].frame, 84)
        t3 = (tl.Timeline(fps=24).video("a.mp4", seconds=2, channel=2)
              .video("b.mp4", seconds=2, channel=2)
              .video("c.mp4", seconds=2, channel=2))
        t3.slide("b", 12)
        self.assertEqual((t3.strip("a").duration_frames,
                          t3.strip("b").frame_start,
                          t3.strip("c").frame_start,
                          t3.strip("c").end_frame), (60, 60, 108, 144))
        t3.swap("a", "c")
        self.assertEqual(t3.strip("a").frame_start, 108)
        self.assertEqual(t3.strip("c").frame_start, 0)

    def test_edl_export(self):
        edl = self.timeline().to_edl("EDIT")
        self.assertIn("TITLE: EDIT", edl)
        self.assertIn("001  AX", edl)
        self.assertIn("* FROM CLIP NAME: a.mp4", edl)
        self.assertIn("00:00:02:00", edl)


class TestJointsBreadth(unittest.TestCase):
    def test_make_joint_and_summary(self):
        world = World(ground_z=None, gravity=(0, 0, 0))
        door = world.box((1, 0, 1), size=(2, 0.1, 2))
        joint = jnt.make_joint("hinge", world, door, pivot=(0, 0, 1),
                               axis=(0, 0, 1), limits=(0, 110),
                               disable_collision=True,
                               override_iterations=8)
        self.assertTrue(joint.disable_collision)
        self.assertEqual(joint.override_iterations, 8)
        summary = jnt.joint_summary(world)
        self.assertEqual(summary["by_kind"], {"hinge": 1})
        with self.assertRaises(jnt.JointError):
            jnt.make_joint("gear", world, door)

    def test_disabled_joint_does_not_step(self):
        world = World(ground_z=None, gravity=(0, 0, 0))
        ball = world.ball((1, 0, 2), radius=0.2)
        joint = jnt.make_joint("rope", world, ball, anchor=(0, 0, 2),
                               length=0.5, enabled=False)
        self.assertFalse(jnt.step_joint(joint, 1 / 24))
        self.assertEqual(ball.position, (1.0, 0.0, 2.0))
        joint.enabled = True
        self.assertTrue(jnt.step_joint(joint, 1 / 24))
        self.assertLess(ball.position[0], 1.0)

    def test_ragdoll_chain(self):
        world = World(ground_z=None, gravity=(0, 0, 0))
        bodies = [world.ball((0, 0, 3 - i * 0.5), radius=0.2)
                  for i in range(4)]
        joints = jnt.ragdoll(world, bodies, cone_deg=30)
        self.assertEqual(len(joints), 3)
        self.assertTrue(all(j.disable_collision for j in joints))
        self.assertEqual(jnt.joint_summary(world)["total"], 3)


if __name__ == "__main__":
    unittest.main()
