"""Wave25 rigging gap tests: retarget/corrective/skinning/IK-FK wired.
Run: python -m pytest tests/test_wave25_rigging.py (or plain python)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rigging import (Armature, cheat_sheet, BoneIKConstraint, DeformStack, IKFKSwitch,
                     PoseLibrary, Rig, ShapeKeyDriver, ShapeKeys,
                     apply_correctives, assign_bone_collection,
                     bone_shape_geometry, deform_lattice, deform_wave,
                     facial_shape_set, humanoid, mirror_pose,
                     retarget_motion, set_custom_bone_shape, skin,
                     smooth_corrective, viseme_track)


def chain():
    a = Armature()
    a.add_chain(["upper", "fore", "hand"],
                [(0, 0, 1.4), (.3, 0, 1.4), (.55, 0, 1.4), (.7, 0, 1.4)])
    return a


class T(unittest.TestCase):
    def vec(self, got, want, places=6):
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=places)

    # IK/FK switch: fk pose kept
    def test_fk_pose_kept_exact_at_weight0(self):
        a = chain(); a.rotate("upper", (0, 0, 1), 30)
        fk_end = a.tail("fore")
        sw = IKFKSwitch(a, "upper", "fore", target=(.3, .25, 1.1),
                        pole=(.3, -1, 1.4))
        r = sw.set_weight(1.0)
        self.assertTrue(r.reached)
        sw.set_weight(0.0)
        self.vec(a.tail("fore"), fk_end, places=9)
        mid = sw.set_weight(0.5).end
        self.assertGreater(math.dist(mid, fk_end), 0.01)
        self.assertGreater(math.dist(mid, (.3, .25, 1.1)), 0.01)

    def test_ik_fk_snap_both_ways(self):
        a = chain(); a.rotate("fore", (0, 0, 1), 40)
        sw = IKFKSwitch(a, "upper", "fore")
        sw.snap_ik_to_fk()
        self.vec(sw.target, a.tail("fore"), places=9)
        sw.set_weight(1.0, target=(.2, .3, 1.2))
        sw.snap_fk_to_ik()
        sw.set_weight(0.0)
        self.vec(a.tail("fore"), (.2, .3, 1.2), places=6)

    def test_bone_ik_constraint_target_bone_and_influence(self):
        a = humanoid()
        a.add_bone("ctrl", (.4, .3, 1.2), (.4, .3, 1.35), parent="chest",
                   deform=False)
        r = BoneIKConstraint("upper_arm.L", "forearm.L",
                             target_bone="ctrl", pole=(.4, -1, 1.4),
                             influence=1.0).apply(a)
        self.assertTrue(r.reached)
        self.vec(a.tail("forearm.L"), (.4, .3, 1.35), places=6)
        with self.assertRaises(ValueError):
            BoneIKConstraint("upper_arm.L", "forearm.L")

    # Pose library search + thumbnail spec
    def test_pose_library_search_and_thumbnail(self):
        a = humanoid(); lib = PoseLibrary()
        a.rotate("upper_arm.L", (0, 1, 0), -50); lib.add("wave_left", a)
        a.reset_pose(); lib.add("wave_right", a); lib.add("idle", a)
        self.assertEqual(lib.search("wave"), ["wave_left", "wave_right"])
        self.assertEqual(lib.search("LEFT"), ["wave_left"])
        self.assertEqual(lib.search(""), ["idle", "wave_left", "wave_right"])
        spec = lib.thumbnail_spec("wave_left", a, width=96, height=96)
        self.assertEqual(len(spec["bones"]), len(a.names))
        for _n, p, q in spec["bones"]:
            for x, y in (p, q):
                self.assertTrue(-0.01 <= x <= 96.01 and -0.01 <= y <= 96.01)
        self.vec(a.tail("hand.L"), (.9, 0, 1.404), places=3)  # pose restored

    # Humanoid: rig rotate reset + mirror pose + rig solve ik
    def test_rig_rotate_reset_and_mirror(self):
        a = humanoid(); verts = [a.head("hand.L"), a.head("hand.R"),
                                 (0, 0, 1.2)]
        rig = Rig(a, verts)
        rig.rotate("upper_arm.L", (0, 1, 0), -60)
        self.assertGreater(math.dist(rig.deform()[0], verts[0]), 0.1)
        rig.reset_pose()
        for g, w in zip(rig.deform(), verts):
            self.vec(g, w, places=9)
        a.rotate("upper_arm.L", (0, 1, 0), -60)
        left = a.tail("hand.L"); mirror_pose(a)
        right = a.tail("hand.R")
        self.vec(right, (-left[0], left[1], left[2]), places=6)
        r = rig.solve_ik("thigh.L", "shin.L", (.09, .3, .5), pole=(.09, 1, .5))
        self.assertTrue(r.reached)

    # Shape key drivers + limits
    def test_shape_key_driver_and_limits(self):
        a = chain(); base = [(.55, 0, 1.4), (.3, 0, 1.4)]
        keys = ShapeKeys(base)
        keys.add_delta("bulge", [(.05, 0, .05), (0, 0, 0)],
                       slider_min=0.0, slider_max=0.8)
        a.rotate("fore", (0, 1, 0), 90)
        v = ShapeKeyDriver(keys, "bulge", a, "fore", 0, 90).evaluate()
        self.assertAlmostEqual(v, 0.8)          # ramp 1.0 clamped to limit
        self.assertEqual(keys.set_clamped("bulge", 5.0), 0.8)
        self.assertEqual(keys.set_clamped("bulge", -1.0), 0.0)
        out = apply_correctives(a, keys, [("bulge", "fore", 45, 90)])
        self.assertAlmostEqual(out["bulge"], 0.8)

    # Facial / corrective shapes + visemes
    def test_facial_shape_set_and_visemes(self):
        # grid face: mouth row z=1.55, brow z=1.68, eyes z=1.64
        base, regions = [], {"mouth": [], "jaw": [], "brow": [],
                             "eye.L": [], "eye.R": []}
        for name, z, xs in (("mouth", 1.55, (-.05, -.025, 0, .025, .05)),
                            ("jaw", 1.50, (-.04, 0, .04)),
                            ("brow", 1.68, (-.06, -.03, .03, .06)),
                            ("eye.L", 1.64, (.03, .05)),
                            ("eye.R", 1.64, (-.05, -.03))):
            for x in xs:
                regions[name].append(len(base)); base.append((x, .09, z))
        keys = facial_shape_set(base, regions)
        for k in ("smile", "jaw_open", "brow_raise", "brow_lower",
                  "eye_close.L", "eye_close.R", "look_left", "look_up",
                  "viseme_A", "viseme_E", "viseme_I", "viseme_O",
                  "viseme_U", "viseme_M"):
            self.assertIn(k, keys)
        smile = keys.blend({"smile": 1.0})
        corner = regions["mouth"][0]
        self.assertGreater(smile[corner][2], base[corner][2])   # corner lifts
        jaw = keys.blend({"jaw_open": 1.0})
        self.assertLess(jaw[regions["jaw"][0]][2], base[regions["jaw"][0]][2])
        track = viseme_track(keys, [(0.0, "A", 1.0), (0.2, "M", 0.9)])
        self.assertEqual(track[0][1]["viseme_A"], 1.0)
        self.assertEqual(track[0][1]["viseme_M"], 0.0)
        self.assertEqual(track[1][1]["viseme_M"], 0.9)
        with self.assertRaises(ValueError):
            facial_shape_set(base, {"nose": [0]})

    # Deform modifiers + order stack
    def test_deform_modifiers(self):
        verts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1)]
        wave = deform_wave(verts, wavelength=2.0, amplitude=0.1)
        self.assertAlmostEqual(wave[0][1], 0.0, places=9)
        self.assertAlmostEqual(wave[2][1], 1.0, places=9)  # sin(pi)=0 at x=... axis z
        ctrl = [(x, y, z + (0.5 if z else 0.0))
                for z in (0, 1) for y in (0, 1) for x in (0, 1)]
        # reorder to binary (x,y,z) corner order
        ctrl = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
                (0, 0, 1.5), (1, 0, 1.5), (0, 1, 1.5), (1, 1, 1.5)]
        lat = deform_lattice([(0.5, 0.5, 0.5)], ctrl, (0, 0, 0), (1, 1, 1))
        self.vec(lat[0], (0.5, 0.5, 0.75))
        spike = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.33, 0.33, 1.0)]
        faces = [(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)]
        sm = smooth_corrective(spike, faces, iterations=2, factor=0.5,
                               pin=(0,))
        self.assertLess(sm[3][2], 1.0)
        self.vec(sm[0], spike[0], places=9)

    def test_deform_order_stack_matters(self):
        a = chain(); a.rotate("upper", (0, 1, 0), -90)
        verts = [(.3, 0, 1.4)]
        s1 = DeformStack().add_displace((0.1, 0, 0)) \
                          .add_armature(["upper"], a)
        s2 = DeformStack().add_armature(["upper"], a) \
                          .add_displace((0.1, 0, 0))
        self.assertEqual(s1.names, ["displace", "armature"])
        # displace-then-skin: +X becomes +Z; skin-then-displace stays +X
        self.vec(s1.apply(verts)[0], (0, 0, 1.8))
        self.vec(s2.apply(verts)[0], (0.1, 0, 1.7))
        s1.move("armature", 0)
        self.vec(s1.apply(verts)[0], (0.1, 0, 1.7))
        stack = DeformStack().add_wave(wavelength=1.0, amplitude=0.05) \
            .add_lattice([(x, y, z) for z in (0, 2) for y in (0, 1)
                          for x in (0, 1)], (0, 0, 0), (1, 1, 2)) \
            .add_smooth_corrective([(0, 1, 2)], iterations=1)
        self.assertEqual(len(stack.apply([(0, 0, 0), (1, 0, 0),
                                          (0, 1, 0)])), 3)

    # Custom bone shapes + collections
    def test_custom_bone_shapes_and_collections(self):
        a = humanoid()
        spec = set_custom_bone_shape(a, "upper_arm.L", "circle", scale=2.0)
        self.assertEqual(spec["shape"], "circle")
        self.assertEqual(len(spec["points"]), 17)
        self.assertEqual(a.bone("upper_arm.L").custom_shape, "circle")
        self.assertEqual(bone_shape_geometry(a, "head")["shape"], None)
        with self.assertRaises(ValueError):
            set_custom_bone_shape(a, "head", "blob")
        assign_bone_collection(a, "upper_arm.L", "arms")
        assign_bone_collection(a, "forearm.L", "arms")
        self.assertEqual(a.bones_in_collection("arms"),
                         ["upper_arm.L", "forearm.L"])
        a.set_collection_visible("arms", False)
        self.assertNotIn("upper_arm.L", a.visible_bones())
        assign_bone_collection(a, "forearm.L", "arms", remove=True)
        self.assertEqual(a.bones_in_collection("arms"), ["upper_arm.L"])

    # Retargeting: motion scale units / root extract / foot lock
    def _walk_frames(self, src, root_dx=0.0):
        frames = []
        for i in range(6):
            src.reset_pose()
            src.move("hips", (root_dx * i, 0, 0))
            frames.append(src.get_pose())
        return frames

    def test_retarget_motion_scale_units(self):
        src, dst = humanoid(1.8), humanoid(0.9)
        frames = self._walk_frames(src, root_dx=10.0)   # cm units
        out = retarget_motion(frames, src, dst, units="cm",
                              auto_scale=True)
        self.assertAlmostEqual(out["scale"], 0.01 * 0.5)
        dst.set_pose(out["frames"][-1])
        self.assertAlmostEqual(dst.head("hips")[0], 50 * 0.005, places=6)
        out2 = retarget_motion(frames, src, dst, motion_scale=2.0)
        self.assertEqual(out2["scale"], 2.0)

    def test_retarget_root_motion_extract(self):
        src, dst = humanoid(), humanoid()
        frames = self._walk_frames(src, root_dx=0.1)
        out = retarget_motion(frames, src, dst, extract_root=True)
        self.assertAlmostEqual(out["root_motion"][-1][0], 0.5, places=6)
        dst.set_pose(out["frames"][-1])
        self.assertAlmostEqual(dst.head("hips")[0], 0.0, places=9)
        self.assertIn("hips", out["mapped_bones"])

    def test_retarget_foot_lock_no_skate(self):
        src, dst = humanoid(), humanoid()
        frames = []
        for i in range(8):      # root drifts +X slowly, feet planted in src
            src.reset_pose()
            src.move("hips", (0.02 * i, 0, 0))
            frames.append(src.get_pose())
        plain = retarget_motion(frames, src, humanoid())
        locked = retarget_motion(
            frames, src, dst,
            foot_lock={"foot.L": ("thigh.L", "shin.L"),
                       "foot.R": ("thigh.R", "shin.R")})
        self.assertTrue(locked["locked_frames"].get("foot.L"))
        def foot_x(out, arm):
            arm.set_pose(out["frames"][-1]); return arm.tail("foot.L")[0]
        drift_plain = foot_x(plain, humanoid())
        drift_locked = foot_x(locked, dst)
        self.assertLess(abs(drift_locked), abs(drift_plain) - 0.05)

    # Wired: retarget -> IK/FK -> corrective -> skinning
    def test_wired_retarget_ikfk_corrective_skin(self):
        src, dst = humanoid(), humanoid()
        src.rotate("upper_arm.L", (0, 1, 0), -45)
        src.move("hips", (0.2, 0, 0))
        out = retarget_motion([src.get_pose()], src, dst, units="m",
                              extract_root=True)
        dst.set_pose(out["frames"][0])
        sw = IKFKSwitch(dst, "upper_arm.L", "forearm.L",
                        target=(.35, .3, 1.15), pole=(.35, -1, 1.4))
        self.assertTrue(sw.set_weight(1.0).reached)
        base = [dst.rest_head("forearm.L")]
        keys = ShapeKeys(base)
        keys.add_delta("elbow_fix", [(0, 0, .04)], slider_max=1.0)
        vals = apply_correctives(dst, keys,
                                 [("elbow_fix", "forearm.L", 10, 80)])
        self.assertGreater(vals["elbow_fix"], 0.0)
        posed = skin(keys.blend(), [{"forearm.L": 1.0}], dst)
        self.assertGreater(math.dist(posed[0], base[0]), 0.05)

    # API+TEST rows getting inspected proof this wave
    def test_ik_pole_chain_length_rotated_parent(self):
        a = humanoid(); a.rotate("chest", (0, 0, 1), 25)
        r = a.solve_ik("upper_arm.L", "forearm.L", (.35, .3, 1.15),
                       pole=(.35, -1, 1.45))
        self.assertTrue(r.reached)                       # under rotated parent
        self.assertLess(r.elbow[1], 0.05)                # pole side (back)
        self.assertAlmostEqual(
            math.dist(a.head("upper_arm.L"), a.head("forearm.L")),
            a.bone("upper_arm.L").length, places=6)      # chain length kept
        self.assertAlmostEqual(
            math.dist(a.head("forearm.L"), a.tail("forearm.L")),
            a.bone("forearm.L").length, places=6)

    def test_pose_snapshot_blend_partial_and_cheat_sheet(self):
        a = chain(); a.rotate("upper", (0, 0, 1), 40)
        snap = a.get_pose(); end_a = a.tail("fore")
        a.reset_pose(); end_rest = a.tail("fore")
        a.blend_poses(a.get_pose(), snap, 0.5)
        self.assertGreater(math.dist(a.tail("fore"), end_rest), 0.01)
        self.assertGreater(math.dist(a.tail("fore"), end_a), 0.01)
        a.set_pose({"upper": snap["upper"]}, reset_missing=False)
        self.vec(a.tail("fore"), end_a, places=6)        # partial apply
        sheet = cheat_sheet()
        for word in ("IKFKSwitch", "retarget_motion", "facial_shape_set",
                     "DeformStack", "solve_ik"):
            self.assertIn(word, sheet)

    def test_bone_copy_limit_roll(self):
        a = chain(); a.rotate("upper", (0, 0, 1), 30)
        a.copy_rotation("fore", "upper", influence=1.0)
        du = tuple(a.tail("upper")[c] - a.head("upper")[c] for c in range(3))
        df = tuple(a.tail("fore")[c] - a.head("fore")[c] for c in range(3))
        lu = math.sqrt(sum(c * c for c in du)); lf = math.sqrt(sum(c * c for c in df))
        self.vec(tuple(c / lf for c in df), tuple(c / lu for c in du), places=6)
        a.rotate("fore", (0, 0, 1), 30)
        a.clamp_rotation("fore", 10.0)
        self.assertLessEqual(a.pose_angle("fore"), 10.0 + 1e-6)
        b = Armature(); b.add_bone("rolled", (0, 0, 0), (1, 0, 0), roll=90)
        x, y, z = b.bone("rolled").rest_axes()
        self.vec(y, (1, 0, 0), places=9)                 # Y along bone
        self.assertAlmostEqual(abs(x[2]), 1.0, places=6)  # roll 90 twists X to Z


if __name__ == "__main__":
    unittest.main(verbosity=2)
