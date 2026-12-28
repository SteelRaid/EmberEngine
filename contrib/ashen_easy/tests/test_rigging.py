"""Tests for contrib/ashen_easy/rigging.py. Run: python -m pytest this file,
or plain: python this file (unittest)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rigging import (Armature, PoseLibrary, Rig, ShapeKeys, auto_weights,
                     blend_shapes, cheat_sheet, corrective_value, deform,
                     humanoid, mirror_bone_name, mirror_weights,
                     normalize_weights, prune_weights, retarget_pose, skin,
                     skin_dqs, skin_normals, smooth_weights,
                     solve_two_bone_ik, symmetrize_weights, transform_point,
                     weights_from_groups)


def arm_chain():
    """Shoulder at origin-ish, arm along +X: upper 0.3, forearm 0.25."""
    arm = Armature()
    arm.add_chain(["upper", "fore", "hand"],
                  [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    return arm


class RigTestCase(unittest.TestCase):
    def assertVec(self, got, want, places=6):
        self.assertEqual(len(got), 3)
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=places)

    def assertDist(self, a, b, want, places=6):
        self.assertAlmostEqual(math.dist(a, b), want, places=places)


class TestConstruction(RigTestCase):
    def test_chain_parents_and_lengths(self):
        arm = arm_chain()
        self.assertEqual(arm.names, ["upper", "fore", "hand"])
        self.assertIsNone(arm["upper"].parent)
        self.assertEqual(arm["fore"].parent, "upper")
        self.assertAlmostEqual(arm["upper"].length, 0.3)
        self.assertEqual(arm.children("upper"), ["fore"])
        self.assertEqual(arm.roots, ["upper"])
        self.assertIn("fore", arm)
        self.assertEqual(len(arm), 3)

    def test_validation(self):
        arm = Armature()
        arm.add_bone("hips", (0, 0, 1), (0, 0, 1.2))
        with self.assertRaises(ValueError):      # duplicate
            arm.add_bone("hips", (0, 0, 0), (0, 0, 1))
        with self.assertRaises(ValueError):      # unknown parent
            arm.add_bone("spine", (0, 0, 1.2), (0, 0, 1.4), parent="nope")
        with self.assertRaises(ValueError):      # zero length
            arm.add_bone("dot", (0, 0, 0), (0, 0, 0))
        with self.assertRaises(ValueError):      # non-finite
            arm.add_bone("bad", (0, 0, float("inf")), (0, 0, 1))
        with self.assertRaises(ValueError):      # unknown bone lookup
            arm.bone("nope")
        with self.assertRaises(ValueError):      # chain name count
            arm.add_chain(["a"], [(0, 0, 0), (1, 0, 0), (2, 0, 0)])
        self.assertEqual(arm.names, ["hips"])    # failed chain added nothing

    def test_remove_and_reparent(self):
        arm = arm_chain()
        with self.assertRaises(ValueError):      # has children
            arm.remove_bone("fore")
        arm.remove_bone("fore", reparent_children=True)
        self.assertEqual(arm["hand"].parent, "upper")
        with self.assertRaises(ValueError):      # cycle
            arm.set_parent("upper", "hand")
        arm.set_parent("hand", None)
        self.assertEqual(arm.roots, ["upper", "hand"])

    def test_dict_roundtrip_preserves_pose(self):
        arm = arm_chain()
        arm.rotate("upper", (0, 0, 1), 30)
        arm.move("upper", (0.1, 0, 0))
        clone = Armature.from_dict(arm.to_dict())
        self.assertVec(clone.tail("fore"), arm.tail("fore"))
        self.assertVec(clone.head("upper"), (0.1, 0, 1.4))
        self.assertVec(arm.copy().tail("hand"), arm.tail("hand"))


class TestFK(RigTestCase):
    def test_rest_pose_is_identity(self):
        arm = arm_chain()
        self.assertVec(arm.head("upper"), (0, 0, 1.4))
        self.assertVec(arm.tail("fore"), (0.55, 0, 1.4))
        for pose in arm.evaluate().values():
            self.assertVec(transform_point(pose.skin_matrix, (1, 2, 3)),
                           (1, 2, 3))

    def test_rotate_world_axis_swings_bone_up(self):
        arm = arm_chain()
        arm.rotate("upper", axis=(0, 1, 0), degrees=-90)
        # +X arm pitched about Y by -90 -> points +Z; children follow.
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        self.assertVec(arm.tail("fore"), (0, 0, 1.95))
        self.assertVec(arm.tail("hand"), (0, 0, 2.1))

    def test_rotate_accumulates_set_rotation_replaces(self):
        arm = arm_chain()
        arm.rotate("upper", (0, 1, 0), -45).rotate("upper", (0, 1, 0), -45)
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        arm.set_rotation("upper", (0, 1, 0), 0)
        self.assertVec(arm.tail("upper"), (0.3, 0, 1.4))

    def test_child_rotation_does_not_move_parent(self):
        arm = arm_chain()
        arm.rotate("fore", (0, 1, 0), 90)        # forearm points down
        self.assertVec(arm.tail("upper"), (0.3, 0, 1.4))
        self.assertVec(arm.tail("fore"), (0.3, 0, 1.15))
        self.assertVec(arm.tail("hand"), (0.3, 0, 1.0))

    def test_bone_lengths_preserved_under_fk(self):
        arm = humanoid()
        arm.rotate("chest", (1, 0, 0), 20)
        arm.rotate("upper_arm.L", (0, 1, 0), -35)
        arm.rotate("thigh.R", (1, 0, 0), 50)
        for name, pose in arm.evaluate().items():
            self.assertDist(pose.head, pose.tail, arm[name].length, places=9)

    def test_local_twist_keeps_tail(self):
        arm = arm_chain()
        arm.rotate("upper", axis=(0, 1, 0), degrees=90, space="local")
        self.assertVec(arm.tail("fore"), (0.55, 0, 1.4))   # twist, no swing

    def test_euler_single_axis(self):
        arm = arm_chain()
        # Local X of a +X bone is world -Y, so Euler x=90 pitches it up.
        arm.set_euler("upper", (90, 0, 0))
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))

    def test_move_root_translates_subtree(self):
        arm = arm_chain()
        arm.move("upper", (1, 2, 0.5))
        self.assertVec(arm.head("upper"), (1, 2, 1.9))
        self.assertVec(arm.tail("hand"), (1.7, 2, 1.9))
        arm.reset_pose()
        self.assertVec(arm.tail("hand"), (0.7, 0, 1.4))

    def test_pose_snapshot(self):
        arm = arm_chain()
        arm.rotate("fore", (0, 0, 1), 40)
        snap = arm.get_pose()
        want = arm.tail("hand")
        arm.reset_pose()
        arm.set_pose(snap)
        self.assertVec(arm.tail("hand"), want)
        with self.assertRaises(ValueError):
            arm.set_pose({"nope": {"quaternion": (1, 0, 0, 0)}})


class TestIK(RigTestCase):
    def test_reaches_target_and_keeps_lengths(self):
        arm = arm_chain()
        result = arm.solve_ik("upper", "fore", target=(0.3, 0.2, 1.1),
                              pole=(0.3, -1, 1.4))
        self.assertTrue(result.reached)
        self.assertVec(result.end, (0.3, 0.2, 1.1))
        self.assertVec(arm.tail("fore"), (0.3, 0.2, 1.1))
        self.assertDist(arm.head("upper"), result.elbow, 0.3)
        self.assertDist(result.elbow, result.end, 0.25)
        self.assertVec(arm.head("upper"), (0, 0, 1.4))   # root stays put

    def test_pole_controls_elbow_side(self):
        for pole, sign in (((0.3, -1, 1.4), -1), ((0.3, 1, 1.4), 1)):
            arm = arm_chain()
            result = arm.solve_ik("upper", "fore", target=(0.4, 0, 1.4),
                                  pole=pole)
            self.assertTrue(result.reached)
            self.assertEqual(math.copysign(1, result.elbow[1]), sign)

    def test_default_pole_keeps_bend_side(self):
        arm = arm_chain()
        arm.rotate("upper", (0, 1, 0), 30)       # elbow dropped below the line
        arm.rotate("fore", (0, 1, 0), -60)
        result = arm.solve_ik("upper", "fore", target=(0.4, 0, 1.4))
        self.assertTrue(result.reached)
        self.assertLess(result.elbow[2], 1.4)    # still bends down

    def test_unreachable_clamps_to_full_extension(self):
        arm = arm_chain()
        result = arm.solve_ik("upper", "fore", target=(2, 0, 1.4))
        self.assertFalse(result.reached)
        self.assertVec(result.end, (0.55, 0, 1.4))       # 0.3 + 0.25 along +X
        self.assertAlmostEqual(result.distance, 1.45)

    def test_too_close_folds(self):
        arm = arm_chain()
        result = arm.solve_ik("upper", "fore", target=(0.01, 0, 1.4),
                              pole=(0, 0, 0))
        self.assertFalse(result.reached)         # min reach is |0.3-0.25|
        self.assertDist(arm.head("upper"), result.end, 0.05)
        self.assertDist(result.elbow, result.end, 0.25)

    def test_ik_under_rotated_parent(self):
        arm = Armature()
        arm.add_bone("chest", (0, 0, 1.2), (0, 0, 1.5))
        arm.add_chain(["upper", "fore"],
                      [(0, 0, 1.5), (0.3, 0, 1.5), (0.55, 0, 1.5)],
                      parent="chest")
        arm.rotate("chest", (0, 0, 1), 90)       # shoulder frame turned
        result = solve_two_bone_ik(arm, "upper", "fore",
                                   target=(0.2, 0.3, 1.2), pole=(1, 0, 1.5))
        self.assertTrue(result.reached)
        self.assertVec(arm.tail("fore"), (0.2, 0.3, 1.2))

    def test_ik_blend(self):
        arm = arm_chain()
        before = arm.tail("fore")
        result = arm.solve_ik("upper", "fore", target=(0.3, 0, 1.7),
                              pole=(0.3, -1, 1.4), blend=0.0)
        self.assertVec(arm.tail("fore"), before)          # unchanged
        self.assertFalse(result.reached)
        arm.solve_ik("upper", "fore", target=(0.3, 0, 1.7),
                     pole=(0.3, -1, 1.4), blend=0.5)
        mid = arm.tail("fore")
        self.assertLess(math.dist(mid, (0.3, 0, 1.7)),
                        math.dist(before, (0.3, 0, 1.7)))
        self.assertGreater(math.dist(mid, before), 0.01)

    def test_ik_validation(self):
        arm = arm_chain()
        with self.assertRaises(ValueError):      # mid not child of root
            arm.solve_ik("fore", "upper", target=(0, 0, 0))
        arm2 = Armature()
        arm2.add_bone("a", (0, 0, 0), (1, 0, 0))
        arm2.add_bone("b", (2, 0, 0), (3, 0, 0), parent="a")   # disconnected
        with self.assertRaises(ValueError):
            arm2.solve_ik("a", "b", target=(1, 1, 0))
        with self.assertRaises(ValueError):      # blend out of range
            arm.solve_ik("upper", "fore", target=(0, 0, 0), blend=2)


class TestShapeKeys(RigTestCase):
    def setUp(self):
        self.base = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        self.keys = ShapeKeys(self.base)
        self.keys.add("up", [(0, 0, 1), (1, 0, 1), (0, 1, 1)])
        self.keys.add_delta("wide", [(0, 0, 0), (1, 0, 0), (0, 0, 0)])

    def test_blend_values(self):
        self.assertEqual(self.keys.blend({"up": 0}), self.base)
        self.assertVec(self.keys.blend({"up": 1})[0], (0, 0, 1))
        self.assertVec(self.keys.blend({"up": 0.5})[1], (1, 0, 0.5))
        both = self.keys.blend({"up": 1, "wide": 0.5})
        self.assertVec(both[1], (1.5, 0, 1))

    def test_stored_values_and_extrapolation(self):
        self.keys.set("up", 2.0)                 # extrapolates by default
        self.assertVec(self.keys.blend()[0], (0, 0, 2))
        self.assertVec(self.keys.blend(clamp=True)[0], (0, 0, 1))
        self.keys.reset()
        self.assertEqual(self.keys.blend(), self.base)

    def test_validation_and_roundtrip(self):
        with self.assertRaises(ValueError):
            self.keys.add("up", self.base)                       # duplicate
        with self.assertRaises(ValueError):
            self.keys.add("short", [(0, 0, 0)])                  # wrong count
        with self.assertRaises(ValueError):
            self.keys.blend({"nope": 1})                         # unknown key
        clone = ShapeKeys.from_dict(self.keys.to_dict())
        self.assertVec(clone.blend({"wide": 1})[1], (2, 0, 0))
        self.assertVec(blend_shapes(self.base,
                                    {"up": self.keys.target("up")},
                                    {"up": 0.5})[0], (0, 0, 0.5))


class TestSkinning(RigTestCase):
    def test_rest_pose_does_not_move_vertices(self):
        arm = arm_chain()
        verts = [(0.1, 0.05, 1.4), (0.4, -0.02, 1.45)]
        weights = [{"upper": 1}, {"upper": 0.5, "fore": 0.5}]
        for got, want in zip(skin(verts, weights, arm), verts):
            self.assertVec(got, want)

    def test_full_weight_follows_bone(self):
        arm = arm_chain()
        arm.rotate("upper", (0, 1, 0), -90)
        # Vertex at the elbow, fully on upper: lands at posed elbow.
        got = skin([(0.3, 0, 1.4)], ["upper"], arm)[0]
        self.assertVec(got, (0, 0, 1.7))
        # Vertex offset from the bone rotates with it.
        got = skin([(0.3, 0.1, 1.4)], [{"upper": 1}], arm)[0]
        self.assertVec(got, (0, 0.1, 1.7))

    def test_blend_is_weighted_average_and_normalised(self):
        arm = arm_chain()
        arm.rotate("fore", (0, 1, 0), 90)        # forearm points down
        # Wrist vertex: fore-only -> (0.3,0,1.15); upper-only -> rest (0.55,0,1.4)
        got = skin([(0.55, 0, 1.4)], [{"upper": 2, "fore": 2}], arm)[0]
        self.assertVec(got, ((0.55 + 0.3) / 2, 0, (1.4 + 1.15) / 2))

    def test_weight_formats_and_zero(self):
        arm = arm_chain()
        verts = [(0.3, 0, 1.4)] * 4
        arm.rotate("upper", (0, 1, 0), -90)
        weights = ["upper", ("upper", 3), [("upper", 1)], {}]
        out = skin(verts, weights, arm)
        for got in out[:3]:
            self.assertVec(got, (0, 0, 1.7))
        self.assertVec(out[3], (0.3, 0, 1.4))    # zero weights: stays put
        with self.assertRaises(ValueError):
            skin(verts, weights, arm, on_zero="error")
        with self.assertRaises(ValueError):      # unknown bone
            skin([(0, 0, 0)], [{"nope": 1}], arm)
        with self.assertRaises(ValueError):      # count mismatch
            skin(verts, weights[:2], arm)

    def test_skin_with_matrices_dict(self):
        arm = arm_chain()
        arm.rotate("upper", (0, 1, 0), -90)
        got = skin([(0.3, 0, 1.4)], ["upper"], arm.skin_matrices())[0]
        self.assertVec(got, (0, 0, 1.7))

    def test_auto_weights(self):
        arm = arm_chain()
        weights = auto_weights([(0.05, 0, 1.4), (0.5, 0, 1.4),
                                (0.3, 0, 1.4)], arm, max_bones=2)
        for w in weights:
            self.assertAlmostEqual(sum(w.values()), 1.0)
            self.assertLessEqual(len(w), 2)
        self.assertGreater(weights[0]["upper"], 0.8)    # near shoulder
        self.assertGreater(weights[1]["fore"], 0.8)     # near wrist
        # At the elbow joint both bones share the vertex.
        self.assertIn("upper", weights[2])
        self.assertIn("fore", weights[2])

    def test_groups_normalize_prune(self):
        weights = weights_from_groups({"upper": [0, 1], "fore": {1: 3}}, 2)
        self.assertEqual(weights[0], {"upper": 1.0})
        norm = normalize_weights(weights)
        self.assertAlmostEqual(norm[1]["fore"], 0.75)
        pruned = prune_weights([{"a": 0.6, "b": 0.3, "c": 0.1}], max_bones=2)
        self.assertEqual(set(pruned[0]), {"a", "b"})
        self.assertAlmostEqual(sum(pruned[0].values()), 1.0)
        with self.assertRaises(ValueError):
            weights_from_groups({"upper": [5]}, 2)


class TestPipeline(RigTestCase):
    def test_deform_shape_then_skin(self):
        arm = arm_chain()
        base = [(0.55, 0, 1.4)]                  # wrist vertex
        keys = ShapeKeys(base)
        keys.add_delta("reach", [(0.1, 0, 0)])   # +X in rest space
        arm.rotate("upper", (0, 1, 0), -90)       # arm up: +X becomes +Z
        got = deform(base, ["upper"], arm, shape_keys=keys,
                     shape_weights={"reach": 1})[0]
        self.assertVec(got, (0, 0, 1.4 + 0.65))

    def test_rig_object(self):
        arm = humanoid()
        verts = [arm.head("hand.L"), arm.head("foot.L"), (0, 0, 1.2)]
        rig = Rig(arm, verts)                    # auto weights
        for got, want in zip(rig.deform(), verts):   # rest pose: unchanged
            self.assertVec(got, want)
        rig.solve_ik("upper_arm.L", "forearm.L", target=(0.3, 0.3, 1.2),
                     pole=(0.3, -1, 1.4))
        moved = rig.deform()
        self.assertGreater(math.dist(moved[0], verts[0]), 0.05)
        rig.reset_pose()
        for got, want in zip(rig.deform(), verts):
            self.assertVec(got, want)

    def test_humanoid_preset(self):
        arm = humanoid(height=1.8)
        for name in ("hips", "spine", "chest", "neck", "head",
                     "upper_arm.L", "forearm.R", "hand.L",
                     "thigh.L", "shin.R", "foot.L"):
            self.assertIn(name, arm)
        self.assertVec(arm.tail("head"), (0, 0, 1.8))
        # Symmetric arms/legs, feet near the ground.
        self.assertAlmostEqual(arm.head("upper_arm.L")[0],
                               -arm.head("upper_arm.R")[0])
        self.assertLess(arm.tail("foot.L")[2], 0.05)
        result = arm.solve_ik("thigh.L", "shin.L", target=(0.09, 0.3, 0.5),
                              pole=(0.09, 1, 0.5))
        self.assertTrue(result.reached)

    def test_cheat_sheet_mentions_api(self):
        text = cheat_sheet()
        for word in ("solve_ik", "solve_ik_chain", "solve_spline_ik",
                     "ik_fk_blend", "ShapeKeys", "skin", "dqs", "humanoid",
                     "PoseLibrary", "mirror_weights", "damped_track"):
            self.assertIn(word, text)


def chain4():
    arm = Armature()
    arm.add_chain(["a", "b", "c", "d"],
                  [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (0.9, 0, 0),
                   (1.2, 0, 0)])
    return arm


class TestChainIK(RigTestCase):
    def test_fabrik_reaches_and_preserves_lengths(self):
        arm = chain4()
        r = arm.solve_ik_chain(["a", "b", "c", "d"], (0.5, 0.5, 0.2),
                               pole=(0.5, -1, 0))
        self.assertTrue(r.reached)
        self.assertVec(r.end, (0.5, 0.5, 0.2), places=5)
        self.assertVec(r.joints[0], (0, 0, 0))          # root fixed
        for i in range(4):
            self.assertDist(r.joints[i], r.joints[i + 1], 0.3, places=6)
        self.assertGreater(r.iterations, 0)
        self.assertEqual(r.stretched, 1.0)

    def test_fabrik_pole_side(self):
        for pole, sign in (((0.6, -1, 0), -1), ((0.6, 1, 0), 1)):
            arm = chain4()
            r = arm.solve_ik_chain(["a", "b", "c"], (0.6, 0, 0), pole=pole)
            self.assertTrue(r.reached)
            # Interior joints bend toward the pole side.
            self.assertEqual(math.copysign(1, r.joints[1][1]
                                           + r.joints[2][1]), sign)

    def test_fabrik_unreachable_clamps_and_stretch(self):
        arm = chain4()
        r = arm.solve_ik_chain(["a", "b", "c", "d"], (2, 0, 0))
        self.assertFalse(r.reached)
        self.assertVec(r.end, (1.2, 0, 0))
        arm.reset_pose()
        r = arm.solve_ik_chain(["a", "b", "c", "d"], (1.44, 0, 0),
                               stretch=0.5)
        self.assertTrue(r.reached)                       # 1.2 * 1.2 = 1.44
        self.assertAlmostEqual(r.stretched, 1.2)
        self.assertVec(r.end, (1.44, 0, 0))
        arm.reset_pose()
        r = arm.solve_ik_chain(["a", "b", "c", "d"], (2, 0, 0),
                               stretch=0.5)
        self.assertFalse(r.reached)                      # capped at +50%
        self.assertVec(r.end, (1.8, 0, 0))
        # Reset clears stretch scale.
        arm.reset_pose()
        self.assertVec(arm.tail("d"), (1.2, 0, 0))

    def test_fabrik_blend_and_validation(self):
        arm = chain4()
        r = arm.solve_ik_chain(["a", "b", "c"], (0.3, 0.5, 0), blend=0.0)
        self.assertVec(arm.tail("c"), (0.9, 0, 0))       # unchanged
        self.assertFalse(r.reached)
        with self.assertRaises(ValueError):              # not parent-child
            arm.solve_ik_chain(["a", "c"], (0, 0, 0))
        with self.assertRaises(ValueError):              # duplicate
            arm.solve_ik_chain(["a", "a"], (0, 0, 0))
        with self.assertRaises(ValueError):              # empty
            arm.solve_ik_chain([], (0, 0, 0))

    def test_fabrik_under_scaled_rotated_parent(self):
        arm = Armature()
        arm.add_bone("root", (0, 0, 0), (0, 0, 0.5))
        arm.add_chain(["a", "b", "c"],
                      [(0, 0, 0.5), (0.3, 0, 0.5), (0.6, 0, 0.5),
                       (0.9, 0, 0.5)], parent="root")
        arm.rotate("root", (0, 0, 1), 40)
        arm.set_scale("root", (1, 1.3, 1))
        r = arm.solve_ik_chain(["a", "b", "c"], (0.2, 0.6, 0.9),
                               pole=(0, -1, 0.5))
        self.assertTrue(r.reached)
        self.assertVec(arm.tail("c"), (0.2, 0.6, 0.9), places=5)

    def test_spline_ik_follows_curve(self):
        arm = chain4()
        curve = [(0, 0, 0), (0.4, 0.3, 0), (0.8, 0.3, 0), (1.2, 0, 0)]
        r = arm.solve_spline_ik(["a", "b", "c", "d"], curve)
        self.assertTrue(r.reached)
        self.assertVec(r.end, (1.2, 0, 0))
        self.assertVec(r.joints[0], (0, 0, 0))
        self.assertVec(r.joints[2], (0.6, 0.3, 0))       # arc-length middle
        # Longer curve stretches spacing proportionally.
        arm.reset_pose()
        r = arm.solve_spline_ik(["a", "b", "c", "d"],
                                [(0, 0, 0), (1.2, 1.2, 0)])
        self.assertTrue(r.reached)
        self.assertAlmostEqual(r.stretched, math.sqrt(2), places=6)
        with self.assertRaises(ValueError):
            arm.solve_spline_ik(["a", "b"], [(0, 0, 0)])
        with self.assertRaises(ValueError):
            arm.solve_spline_ik(["a", "b"], [(0, 0, 0), (0, 0, 0)])


class TestPoseDepth(RigTestCase):
    def test_ik_fk_blend(self):
        arm = arm_chain()
        fk_end = arm.tail("fore")
        r = arm.ik_fk_blend("upper", "fore", (0.3, 0, 1.7),
                            pole=(0.3, -1, 1.4), ik_weight=0.0)
        self.assertVec(arm.tail("fore"), fk_end)         # pure FK
        r = arm.ik_fk_blend("upper", "fore", (0.3, 0, 1.7),
                            pole=(0.3, -1, 1.4), ik_weight=1.0)
        self.assertTrue(r.reached)                       # pure IK
        arm.reset_pose()
        arm.ik_fk_blend("upper", "fore", (0.3, 0, 1.7),
                        pole=(0.3, -1, 1.4), ik_weight=0.5)
        mid = arm.tail("fore")
        self.assertLess(math.dist(mid, (0.3, 0, 1.7)),
                        math.dist(fk_end, (0.3, 0, 1.7)))
        self.assertGreater(math.dist(mid, fk_end), 0.01)

    def test_blend_poses_and_library(self):
        arm = arm_chain()
        rest = arm.get_pose()
        arm.rotate("upper", (0, 1, 0), -90)
        up = arm.get_pose()
        lib = PoseLibrary()
        lib.add("up", arm)
        self.assertIn("up", lib)
        arm.blend_poses(rest, up, 0.0)
        self.assertVec(arm.tail("upper"), (0.3, 0, 1.4))
        arm.blend_poses(rest, up, 1.0)
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        arm.blend_poses(rest, up, 0.5)                   # halfway: 45 deg
        tail = arm.tail("upper")
        self.assertAlmostEqual(tail[0], 0.3 * math.cos(math.radians(45)),
                               places=6)
        self.assertAlmostEqual(tail[2], 1.4 + 0.3 * math.sin(
            math.radians(45)), places=6)
        arm.reset_pose()
        lib.apply(arm, "up", blend=1.0)
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        clone = PoseLibrary.from_dict(lib.to_dict())
        arm.reset_pose()
        clone.apply(arm, "up")
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        with self.assertRaises(ValueError):
            lib.apply(arm, "nope")
        with self.assertRaises(ValueError):
            arm.blend_poses(rest, up, 2)

    def test_curl_distributes(self):
        arm = chain4()
        arm.curl(["a", "b", "c", "d"], axis=(0, 0, 1), total_degrees=90)
        # Each bone turns 22.5 deg more than its parent: end direction
        # of last bone is 90 deg from +X, joints form a curling arc.
        head, tail = arm.head("d"), arm.tail("d")
        self.assertAlmostEqual(tail[0] - head[0], 0.0, places=6)
        self.assertAlmostEqual(tail[1] - head[1], 0.3, places=6)
        self.assertGreater(arm.tail("d")[1], 0.5)

    def test_pose_scale_and_roundtrip(self):
        arm = arm_chain()
        arm.set_scale("upper", (1, 2, 1))
        self.assertVec(arm.tail("upper"), (0.6, 0, 1.4))  # stretched
        self.assertVec(arm.head("fore"), (0.6, 0, 1.4))   # child carried
        clone = Armature.from_dict(arm.to_dict())
        self.assertEqual(clone.scale("upper"), (1.0, 2.0, 1.0))
        self.assertVec(clone.tail("fore"), arm.tail("fore"))
        with self.assertRaises(ValueError):
            arm.set_scale("upper", (1, 0, 1))

    def test_retarget(self):
        src, dst = humanoid(1.8), humanoid(0.9)
        src.rotate("upper_arm.L", (0, 1, 0), -45)
        src.move("hips", (0.2, 0, 0))
        copied = retarget_pose(src, dst, location_scale=0.5)
        self.assertIn("upper_arm.L", copied)
        self.assertAlmostEqual(dst.pose_angle("upper_arm.L"),
                               src.pose_angle("upper_arm.L"), places=6)
        # Half-height rig: same pose, joint offsets halved.
        self.assertAlmostEqual(dst.head("hips")[0], 0.1, places=6)
        with self.assertRaises(ValueError):
            retarget_pose(src, dst, {"upper_arm.L": "nope"})
        renamed = Armature()
        renamed.add_bone("arm", (0, 0, 0), (0.3, 0, 0))
        self.assertEqual(retarget_pose(src, renamed,
                                       {"upper_arm.L": "arm"}), ["arm"])


class TestBoneConstraints(RigTestCase):
    def test_copy_rotation_world_and_local(self):
        arm = Armature()
        arm.add_bone("src", (0, 0, 0), (0.3, 0, 0))
        arm.add_bone("dst", (0, 1, 0), (0.3, 1, 0))
        arm.rotate("src", (0, 1, 0), -90)                # src points +Z
        arm.copy_rotation("dst", "src")
        self.assertVec(arm.tail("dst"), (0, 1, 0.3))     # dst points +Z
        self.assertVec(arm.head("dst"), (0, 1, 0))       # head preserved
        arm.reset_pose()
        arm.rotate("src", (0, 1, 0), -90)
        arm.copy_rotation("dst", "src", influence=0.0)
        self.assertVec(arm.tail("dst"), (0.3, 1, 0))     # no influence
        with self.assertRaises(ValueError):
            arm.copy_rotation("dst", "src", space="bogus")

    def test_copy_location(self):
        arm = Armature()
        arm.add_bone("src", (1, 0, 0), (1.3, 0, 0))
        arm.add_bone("dst", (0, 0, 0), (0.3, 0, 0))
        arm.copy_location("dst", "src", influence=0.5)
        self.assertVec(arm.head("dst"), (0.5, 0, 0))
        arm.copy_location("dst", "src")
        self.assertVec(arm.head("dst"), (1, 0, 0))

    def test_damped_track_and_stretch_to(self):
        arm = arm_chain()
        arm.damped_track("upper", (0, 0, 2.0))           # aim straight up
        self.assertVec(arm.tail("upper"), (0, 0, 1.7))
        arm.reset_pose()
        ratio = arm.stretch_to("upper", (0, 0.6, 1.4))   # 0.6 away, len .3
        self.assertAlmostEqual(ratio, 2.0)
        self.assertVec(arm.tail("upper"), (0, 0.6, 1.4))
        with self.assertRaises(ValueError):
            arm.damped_track("upper", arm.head("upper"))

    def test_clamp_and_hinge_rotation(self):
        arm = arm_chain()
        arm.rotate("fore", (0, 0, 1), 50)
        self.assertAlmostEqual(arm.pose_angle("fore"), 50, places=6)
        self.assertAlmostEqual(arm.clamp_rotation("fore", 30), 30, places=6)
        self.assertAlmostEqual(arm.clamp_rotation("fore", 60), 30, places=6)
        # Hinge keeps only local-X twist: a world-Z swing on a +X bone is
        # local-Z, so hinging on local X removes it entirely.
        arm.reset_pose()
        arm.rotate("fore", (0, 0, 1), 50)
        angle = arm.hinge_rotation("fore", axis=(1, 0, 0))
        self.assertAlmostEqual(angle, 0.0, places=6)
        self.assertVec(arm.tail("fore"), (0.55, 0, 1.4))
        # Pure local twist survives the hinge unchanged.
        arm.reset_pose()
        arm.rotate("fore", axis=(1, 0, 0), degrees=40, space="local")
        self.assertAlmostEqual(arm.hinge_rotation("fore", (1, 0, 0)), 40,
                               places=6)


class TestDQS(RigTestCase):
    def twisted(self, degrees=180):
        arm = Armature()
        arm.add_chain(["upper", "fore"],
                      [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0)])
        arm.rotate("fore", axis=(1, 0, 0), degrees=degrees)  # twist about X
        return arm

    def test_dqs_preserves_radius_lbs_collapses(self):
        arm = self.twisted(180)
        ring = [(0.3, 0.1 * math.cos(t), 0.1 * math.sin(t))
                for t in [i * math.pi / 4 for i in range(8)]]
        weights = [{"upper": 0.5, "fore": 0.5}] * len(ring)
        lbs = skin(ring, weights, arm)
        dqs = skin(ring, weights, arm, method="dqs")
        for p in lbs:      # candy wrapper: ring collapses to the axis
            self.assertLess(math.hypot(p[1], p[2]), 1e-6)
        for p in dqs:      # DQS: full radius, rotated 90 degrees
            self.assertAlmostEqual(math.hypot(p[1], p[2]), 0.1, places=6)
            self.assertAlmostEqual(p[0], 0.3, places=6)

    def test_dqs_matches_lbs_for_single_bone_and_rest(self):
        arm = arm_chain()
        verts = [(0.3, 0.1, 1.4), (0.55, 0, 1.4)]
        self.assertEqual(skin_dqs(verts, ["upper", "fore"], arm), verts)
        arm.rotate("upper", (0, 1, 0), -90)
        for a, b in zip(skin(verts, ["upper", "upper"], arm),
                        skin_dqs(verts, ["upper", "upper"], arm)):
            self.assertVec(a, b)

    def test_skin_normals(self):
        arm = self.twisted(180)
        w = [{"upper": 0.5, "fore": 0.5}]
        # DQS normal rotates halfway (90 deg): +Y -> +Z.
        self.assertVec(skin_normals([(0, 1, 0)], w, arm, method="dqs")[0],
                       (0, 0, 1))
        # LBS blend cancels; falls back to a unit normal, never raises.
        n = skin_normals([(0, 1, 0)], w, arm)[0]
        self.assertAlmostEqual(math.sqrt(sum(c * c for c in n)), 1.0)
        arm2 = arm_chain()
        arm2.rotate("upper", (0, 1, 0), -90)
        self.assertVec(skin_normals([(1, 0, 0)], ["upper"], arm2)[0],
                       (0, 0, 1))
        with self.assertRaises(ValueError):
            skin_normals([(0, 0, 0)], ["upper"], arm2)
        with self.assertRaises(ValueError):
            skin([(0, 0, 0)], ["upper"], arm2, method="bogus")


class TestShapeKeyDepth(RigTestCase):
    def setUp(self):
        self.base = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        self.keys = ShapeKeys(self.base)

    def test_slider_range_clamp_and_mute(self):
        self.keys.add("up", [(0, 0, 1), (1, 0, 1), (0, 1, 1)],
                      slider_min=-0.5, slider_max=2.0)
        self.assertEqual(self.keys.slider_range("up"), (-0.5, 2.0))
        self.assertVec(self.keys.blend({"up": 5}, clamp=True)[0], (0, 0, 2))
        self.assertVec(self.keys.blend({"up": -5}, clamp=True)[0],
                       (0, 0, -0.5))
        self.keys.set_muted("up")
        self.assertTrue(self.keys.is_muted("up"))
        self.assertEqual(self.keys.blend({"up": 1}), self.base)
        self.keys.set_muted("up", False)
        self.assertVec(self.keys.blend({"up": 1})[0], (0, 0, 1))
        with self.assertRaises(ValueError):
            self.keys.add("bad", self.base, slider_min=2, slider_max=1)

    def test_mask(self):
        self.keys.add_delta("one", [(0, 0, 1)] * 3, mask={1: 1.0, 2: 0.5})
        out = self.keys.blend({"one": 1})
        self.assertVec(out[0], (0, 0, 0))                # masked out
        self.assertVec(out[1], (1, 0, 1))
        self.assertVec(out[2], (0, 1, 0.5))
        with self.assertRaises(ValueError):
            self.keys.add_delta("bad", [(0, 0, 0)] * 3, mask=[2, 0, 0])
        with self.assertRaises(ValueError):
            self.keys.add_delta("bad2", [(0, 0, 0)] * 3, mask={9: 1})

    def test_relative_to(self):
        self.keys.add("smile", [(0, 0.1, 0), (1, 0.1, 0), (0, 1.1, 0)])
        # "grin" is authored on top of the smile shape.
        self.keys.add("grin", [(0, 0.3, 0), (1, 0.3, 0), (0, 1.3, 0)],
                      relative_to="smile")
        self.assertVec(self.keys.target("grin")[0], (0, 0.3, 0))
        # Blend grin alone: only its delta over smile (+0.2) applies.
        self.assertVec(self.keys.blend({"grin": 1})[0], (0, 0.2, 0))
        self.assertVec(self.keys.blend({"smile": 1, "grin": 1})[0],
                       (0, 0.3, 0))
        with self.assertRaises(ValueError):              # dependent exists
            self.keys.remove("smile")
        self.keys.remove("grin")
        self.keys.remove("smile")
        self.assertEqual(self.keys.names, [])
        # Roundtrip preserves relative/meta.
        self.keys.add("a", [(0, 0, 1)] * 3, muted=True)
        self.keys.add_delta("b", [(0, 1, 0)] * 3, relative_to="a",
                            slider_max=3)
        clone = ShapeKeys.from_dict(self.keys.to_dict())
        self.assertTrue(clone.is_muted("a"))
        self.assertEqual(clone.slider_range("b"), (0.0, 3.0))
        self.assertVec(clone.blend({"b": 1})[0], (0, 1, 0))

    def test_corrective_driver(self):
        self.assertEqual(corrective_value(0, 20, 90), 0.0)
        self.assertEqual(corrective_value(90, 20, 90), 1.0)
        self.assertAlmostEqual(corrective_value(55, 20, 90), 0.5)
        self.assertAlmostEqual(corrective_value(55, 90, 20), 0.5)
        self.keys.add_delta("bulge", [(0, 0, 0.1)] * 3)
        arm = arm_chain()
        arm.rotate("fore", (0, 0, 1), 90)
        value = self.keys.drive("bulge", arm.pose_angle("fore"), 20, 90)
        self.assertAlmostEqual(value, 1.0)
        self.assertVec(self.keys.blend()[0], (0, 0, 0.1))


class TestWeightTools(RigTestCase):
    def test_smooth_weights(self):
        weights = [{"a": 1}, {"a": 1}, {"b": 1}]
        faces = [(0, 1, 2)]
        out = smooth_weights(weights, faces=faces, iterations=1,
                             factor=1.0)
        # factor=1: each vertex takes its neighbours' average (not its own)
        self.assertAlmostEqual(out[0]["a"], 0.5, places=6)
        self.assertAlmostEqual(out[0]["b"], 0.5, places=6)
        self.assertAlmostEqual(out[2]["a"], 1.0, places=6)
        out = smooth_weights(weights, neighbors=[[1], [0, 2], [1]],
                             iterations=1, factor=0.5)
        self.assertAlmostEqual(out[1]["a"], 0.75, places=6)
        self.assertEqual(smooth_weights(weights, faces=faces,
                                        iterations=0),
                         normalize_weights(weights))
        with self.assertRaises(ValueError):
            smooth_weights(weights)
        with self.assertRaises(ValueError):
            smooth_weights(weights, faces=[(0, 9)])

    def test_mirror_and_symmetrize(self):
        self.assertEqual(mirror_bone_name("upper_arm.L"), "upper_arm.R")
        self.assertEqual(mirror_bone_name("thigh_R"), "thigh_L")
        self.assertEqual(mirror_bone_name("hips"), "hips")
        verts = [(0.5, 0, 1), (-0.5, 0, 1), (0, 0, 1)]
        weights = [{"upper_arm.L": 1}, {"upper_arm.R": 0.2, "hips": 0.8},
                   {"hips": 1}]
        mirrored = mirror_weights(weights, verts)
        # Left vertex takes right's weights, name-swapped, and vice versa.
        self.assertAlmostEqual(mirrored[0]["upper_arm.L"], 0.2)
        self.assertAlmostEqual(mirrored[0]["hips"], 0.8)
        self.assertAlmostEqual(mirrored[1]["upper_arm.R"], 1.0)
        self.assertEqual(mirrored[2], {"hips": 1.0})     # on the plane
        sym = symmetrize_weights(weights, verts)
        self.assertAlmostEqual(sym[0]["upper_arm.L"],
                               sym[1]["upper_arm.R"], places=9)
        self.assertAlmostEqual(sym[0]["hips"], sym[1]["hips"], places=9)
        with self.assertRaises(ValueError):
            mirror_weights(weights, verts, axis="w")


if __name__ == "__main__":
    unittest.main(verbosity=2)
