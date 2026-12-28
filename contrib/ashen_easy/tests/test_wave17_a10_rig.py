"""Wave17 A10: facial shape keys + drivers, IK limits/pole/FK-blend,
constraints, Action/NLA hero take.

Run: python -m pytest tests/test_wave17_a10_rig.py
 or: python tests/test_wave17_a10_rig.py   (unittest)
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rigging import humanoid, skin  # noqa: E402
from wave17_a10_rig import (DURATION17, FACIAL_KEYS, IK_LIMITS,  # noqa: E402
                            PARTS17, SHAPE_KEYS17, build_character17,
                            channel_names17, cheat_sheet, flexion_degrees,
                            make_actions17, make_drivers, make_nla17,
                            solve_ik_limited)

HERO = build_character17()
NLA = make_nla17(HERO)


def tag_mean(frame, tag, axis):
    vals = [v[axis] for v, m in zip(frame["vertices"], HERO.meta)
            if m["tag"] == tag]
    return sum(vals) / len(vals)


def part_mean(frame, part, axis, pred=lambda p, m: True):
    vals = [v[axis] for v, m in zip(frame["vertices"], HERO.meta)
            if m["part"] == part and pred(v, m)]
    return sum(vals) / len(vals)


class TestFacialMeshAndKeys(unittest.TestCase):
    def test_summary(self):
        summary = HERO.summary()
        self.assertEqual(summary["bones"], 17)
        self.assertEqual(summary["shape_keys"], list(SHAPE_KEYS17))
        self.assertEqual(summary["facial_keys"], list(FACIAL_KEYS))
        self.assertEqual(set(summary["parts"]), set(PARTS17))
        self.assertTrue(all(n > 0 for n in summary["parts"].values()))
        self.assertGreater(summary["vertices"], 9000)

    def test_weights_normalised(self):
        for entry in HERO.weights:
            self.assertAlmostEqual(sum(entry.values()), 1.0, places=9)

    def test_jaw_open_drops_jaw_teeth_tongue_not_upper_teeth(self):
        base = HERO.evaluate(channels={})
        jaw = HERO.evaluate(channels={"shape:jaw_open": 1.0})
        for tag in ("teeth_lower", "tongue", "lip_lower"):
            self.assertLess(tag_mean(jaw, tag, 2) - tag_mean(base, tag, 2),
                            -0.025, tag)
        self.assertAlmostEqual(
            tag_mean(jaw, "teeth_upper", 2) - tag_mean(base, "teeth_upper", 2),
            0.0, places=9)
        # mouth opening: lower teeth fall away from upper teeth
        gap0 = tag_mean(base, "teeth_upper", 2) - tag_mean(base,
                                                           "teeth_lower", 2)
        gap1 = tag_mean(jaw, "teeth_upper", 2) - tag_mean(jaw,
                                                          "teeth_lower", 2)
        self.assertGreater(gap1 - gap0, 0.03)

    def test_brow_raise_and_frown_opposite(self):
        base = HERO.evaluate(channels={})
        brow = lambda f: part_mean(f, "hair", 2, lambda p, m: p[1] > 0.09)
        raised = HERO.evaluate(channels={"shape:brow_raise": 1.0})
        frowned = HERO.evaluate(channels={"shape:brow_frown": 1.0})
        self.assertGreater(brow(raised) - brow(base), 0.007)
        self.assertLess(brow(frowned) - brow(base), -0.006)

    def test_cheek_puff_and_lip_pucker(self):
        base = HERO.evaluate(channels={})
        puff = HERO.evaluate(channels={"shape:cheek_puff": 1.0})
        cheek = lambda f: part_mean(
            f, "skin", 0, lambda p, m: p[0] > 0.05 and p[1] > 0.03
            and 1.55 < p[2] < 1.68)
        self.assertGreater(cheek(puff) - cheek(base), 0.002)
        pucker = HERO.evaluate(channels={"shape:lip_pucker": 1.0})
        self.assertGreater(part_mean(pucker, "lips", 1)
                           - part_mean(base, "lips", 1), 0.02)
        lip_idx = [i for i, (v, m) in enumerate(
            zip(base["vertices"], HERO.meta))
            if m["part"] == "lips" and v[0] > 0.02]
        lip_x = lambda f: sum(f["vertices"][i][0] for i in lip_idx) \
            / len(lip_idx)
        self.assertLess(lip_x(pucker), lip_x(base) * 0.7)

    def test_squint_narrows_eyes_less_than_blink(self):
        def eye_height(frame):
            zs = [v[2] for v, m in zip(frame["vertices"], HERO.meta)
                  if m["part"] == "eyes"]
            return max(zs) - min(zs)
        base = eye_height(HERO.evaluate(channels={}))
        squint = eye_height(HERO.evaluate(channels={"shape:squint": 1.0}))
        blink = eye_height(HERO.evaluate(channels={"shape:blink": 1.0}))
        self.assertLess(squint, base * 0.75)
        self.assertLess(blink, squint)

    def test_shape_slider_clamped(self):
        frame = HERO.evaluate(channels={"shape:jaw_open": 5.0})
        full = HERO.evaluate(channels={"shape:jaw_open": 1.5})
        self.assertAlmostEqual(tag_mean(frame, "teeth_lower", 2),
                               tag_mean(full, "teeth_lower", 2), places=9)


class TestDrivers(unittest.TestCase):
    def test_jaw_driver(self):
        self.assertEqual(HERO.evaluate(
            channels={"ctrl:jaw": 0.0})["shapes"]["jaw_open"], 0.0)
        self.assertAlmostEqual(HERO.evaluate(
            channels={"ctrl:jaw": 14.0})["shapes"]["jaw_open"], 0.5)
        self.assertEqual(HERO.evaluate(
            channels={"ctrl:jaw": 90.0})["shapes"]["jaw_open"], 1.0)

    def test_brow_bipolar_driver(self):
        up = HERO.evaluate(channels={"ctrl:brow": 0.8})["shapes"]
        down = HERO.evaluate(channels={"ctrl:brow": -0.8})["shapes"]
        self.assertAlmostEqual(up["brow_raise"], 0.8)
        self.assertEqual(up["brow_frown"], 0.0)
        self.assertAlmostEqual(down["brow_frown"], 0.8)
        self.assertEqual(down["brow_raise"], 0.0)

    def test_smile_chains_to_cheek_and_squint(self):
        shapes = HERO.evaluate(channels={"ctrl:smile": 1.0})["shapes"]
        self.assertEqual(shapes["smile"], 1.0)
        self.assertAlmostEqual(shapes["cheek_puff"], 0.45)
        self.assertAlmostEqual(shapes["squint"], 0.45)
        mild = HERO.evaluate(channels={"ctrl:smile": 0.5})["shapes"]
        self.assertEqual(mild["squint"], 0.0)
        self.assertLess(mild["cheek_puff"], shapes["cheek_puff"])

    def test_elbow_flexion_drives_corrective_flex(self):
        bent = HERO.evaluate(channels={
            "rot:upper_arm.R:y": -68.0, "rot:forearm.R:z": 110.0})
        straight = HERO.evaluate(channels={"rot:upper_arm.R:y": -68.0})
        self.assertGreater(bent["shapes"]["flex"], 0.7)
        self.assertLess(straight["shapes"]["flex"], 0.1)
        off = HERO.evaluate(channels={
            "rot:upper_arm.R:y": -68.0, "rot:forearm.R:z": 110.0},
            corrective=False)
        self.assertEqual(off["shapes"]["flex"], 0.0)

    def test_driver_system_targets_and_cycle_guard(self):
        ds = make_drivers()
        self.assertEqual(len(ds), 7)
        with self.assertRaises(Exception):
            ds.add("Face.props.smile", "1.0")     # duplicate target


class TestIKLimitsPoleBlend(unittest.TestCase):
    def test_overfold_clamped_to_max_flexion(self):
        arm = humanoid(1.8)
        shoulder = arm.rest_head("upper_arm.R")
        result = solve_ik_limited(
            arm, "upper_arm.R", "forearm.R",
            (shoulder[0] - 0.05, 0.10, shoulder[2]),
            pole=(-0.45, -1.0, 0.55), min_flexion=4.0, max_flexion=148.0)
        self.assertTrue(result["limited"])
        self.assertAlmostEqual(result["flexion_deg"], 148.0, places=4)
        self.assertGreater(result["distance"], 0.01)   # honest miss
        self.assertLess(result["distance_constrained"], 1e-6)

    def test_overextend_clamped_to_min_flexion(self):
        arm = humanoid(1.8)
        shoulder = arm.rest_head("upper_arm.R")
        result = solve_ik_limited(
            arm, "upper_arm.R", "forearm.R",
            (shoulder[0] - 2.0, 0.0, shoulder[2]),
            pole=(-0.45, -1.0, 0.55), min_flexion=4.0, max_flexion=148.0)
        self.assertTrue(result["limited"])
        self.assertAlmostEqual(result["flexion_deg"], 4.0, places=4)

    def test_in_range_target_reached_exactly_unlimited(self):
        arm = humanoid(1.8)
        result = solve_ik_limited(
            arm, "upper_arm.R", "forearm.R", (-0.48, 0.16, 1.72),
            pole=(-1.15, -0.55, 0.75), min_flexion=4.0, max_flexion=148.0)
        self.assertFalse(result["limited"])
        self.assertTrue(result["reached"])
        self.assertLess(result["distance"], 1e-6)
        self.assertTrue(4.0 < result["flexion_deg"] < 148.0)

    def test_pole_side_flips_elbow(self):
        elbows = []
        for pole in ((-0.45, -1.0, 0.55), (-0.45, 1.5, 0.55)):
            arm = humanoid(1.8)
            result = solve_ik_limited(
                arm, "upper_arm.R", "forearm.R", (-0.48, 0.16, 1.72),
                pole=pole, min_flexion=4.0, max_flexion=148.0)
            elbows.append(result["elbow"])
        self.assertLess(elbows[0][1], elbows[1][1] - 0.15)

    def test_ik_fk_blend_endpoints_and_midpoint(self):
        fk = {"rot:upper_arm.R:y": -68.0, "rot:forearm.R:x": 20.0}
        target = {"ik:hand.R:x": -0.48, "ik:hand.R:y": 0.16,
                  "ik:hand.R:z": 1.72}
        wrist = lambda f: f["joints"]["forearm.R"]["tail"]
        pure_fk = HERO.evaluate(channels={**fk, **target, "ikw:hand.R": 0.0})
        pure_ik = HERO.evaluate(channels={**fk, **target, "ikw:hand.R": 1.0})
        half = HERO.evaluate(channels={**fk, **target, "ikw:hand.R": 0.5})
        self.assertNotIn("hand.R", pure_fk["ik"])       # weight 0 = pure FK
        self.assertLess(pure_ik["ik"]["hand.R"]["distance"], 1e-6)
        d_fk = math.dist(wrist(half), wrist(pure_fk))
        d_ik = math.dist(wrist(half), wrist(pure_ik))
        self.assertGreater(d_fk, 0.05)
        self.assertGreater(d_ik, 0.05)

    def test_character_ik_respects_anatomical_limits(self):
        # Hand target jammed against the shoulder: elbow must stop at
        # the 148 deg limit instead of folding through.
        frame = HERO.evaluate(channels={
            "ik:hand.R:x": -0.20, "ik:hand.R:y": 0.05, "ik:hand.R:z": 1.40,
            "ikw:hand.R": 1.0})
        info = frame["ik"]["hand.R"]
        self.assertTrue(info["limited"])
        self.assertLessEqual(info["flexion_deg"],
                             IK_LIMITS["hand.R"][1] + 1e-6)
        for t_i in range(25):                            # whole take
            frame = HERO.evaluate(DURATION17 * t_i / 24, NLA)
            for chain, info in frame["ik"].items():
                if info["weight"] >= 0.99:
                    lo, hi = IK_LIMITS[chain]
                    self.assertTrue(lo - 1e-6 <= info["flexion_deg"]
                                    <= hi + 1e-6, (t_i, chain, info))

    def test_fast_ik_matches_reference_solver(self):
        for target, pole, blend in (
                ((-0.48, 0.16, 1.72), (-1.15, -0.55, 0.75), 1.0),
                ((-0.50, 0.38, 1.35), (-0.80, -0.80, 0.60), 0.5)):
            fast = humanoid(1.8)
            fast.rotate("upper_arm.R", (0, 1, 0), -40.0)
            result = solve_ik_limited(
                fast, "upper_arm.R", "forearm.R", target, pole=pole,
                blend=blend, min_flexion=0.0, max_flexion=180.0,
                posed=fast.evaluate())
            ref_arm = humanoid(1.8)
            ref_arm.rotate("upper_arm.R", (0, 1, 0), -40.0)
            ref = ref_arm.solve_ik("upper_arm.R", "forearm.R", target,
                                   pole=pole, blend=blend)
            self.assertLess(math.dist(result["end"], ref.end), 1e-9)
            self.assertLess(math.dist(result["elbow"], ref.elbow), 1e-9)

    def test_bad_limits_raise(self):
        arm = humanoid(1.8)
        with self.assertRaises(ValueError):
            solve_ik_limited(arm, "upper_arm.R", "forearm.R", (0, 0, 1),
                             min_flexion=100.0, max_flexion=50.0)


class TestConstraints(unittest.TestCase):
    def test_head_limit_rotation(self):
        frame = HERO.evaluate(channels={"rot:head:x": 80.0,
                                        "rot:head:z": -90.0})
        self.assertIn("HeadCtrl", frame["constraints"])
        # clamped: head direction stays within the limit cone of rest
        head = frame["joints"]["head"]
        direction = tuple(head["tail"][i] - head["head"][i] for i in range(3))
        tilt = math.degrees(math.acos(
            direction[2] / math.sqrt(sum(c * c for c in direction))))
        self.assertLess(tilt, 60.0)

    def test_gaze_track_to_turns_head_toward_target(self):
        def face_yaw(channels):
            frame = HERO.evaluate(channels=channels)
            # nose verts sit at +Y of head centre; their x offset = yaw
            return part_mean(frame, "skin", 0,
                             lambda p, m: m["tag"] == "nose")
        centre = face_yaw({})
        right = face_yaw({"ctrl:gaze:x": 2.0, "ctrl:gaze:y": 1.2,
                          "ctrl:gaze:z": 1.68, "ctrl:gaze_w": 0.6})
        left = face_yaw({"ctrl:gaze:x": -2.0, "ctrl:gaze:y": 1.2,
                         "ctrl:gaze:z": 1.68, "ctrl:gaze_w": 0.6})
        self.assertGreater(right, centre + 0.01)
        self.assertLess(left, centre - 0.01)

    def test_foot_floor_constraint(self):
        frame = HERO.evaluate(channels={
            "ik:foot.L:x": 0.09, "ik:foot.L:y": 0.0, "ik:foot.L:z": -0.5,
            "ikw:foot.L": 1.0})
        self.assertIn("Target:foot.L", frame["constraints"])
        self.assertGreaterEqual(frame["ik"]["foot.L"]["target"][2], 0.068)
        self.assertGreater(min(v[2] for v in frame["vertices"]), -0.02)

    def test_hand_limit_distance(self):
        frame = HERO.evaluate(channels={
            "ik:hand.R:x": -2.5, "ik:hand.R:y": 0.0, "ik:hand.R:z": 1.4,
            "ikw:hand.R": 1.0})
        self.assertIn("Target:hand.R", frame["constraints"])
        shoulder = HERO.armature.rest_head("upper_arm.R")
        reach = (HERO.armature.bone("upper_arm.R").length
                 + HERO.armature.bone("forearm.R").length)
        self.assertLessEqual(
            math.dist(frame["ik"]["hand.R"]["target"], shoulder),
            reach * 0.995 + 1e-9)

    def test_hips_limit_location(self):
        frame = HERO.evaluate(channels={"loc:hips:z": -0.6,
                                        "loc:hips:x": 0.5})
        self.assertIn("HipsCtrl", frame["constraints"])
        self.assertGreater(min(v[2] for v in frame["vertices"]), -0.15)


class TestActionNLA(unittest.TestCase):
    def test_take_duration_and_layers(self):
        self.assertGreaterEqual(DURATION17, 2.0)
        actions = make_actions17(HERO)
        self.assertEqual(set(actions),
                         {"locomotion", "facial", "arm", "flex"})

    def test_expression_arc(self):
        peak = HERO.evaluate(1.5, NLA)["shapes"]
        self.assertGreater(peak["smile"], 0.9)
        self.assertGreater(peak["jaw_open"], 0.5)
        self.assertGreater(peak["brow_raise"], 0.9)
        frown = HERO.evaluate(2.2, NLA)["shapes"]
        self.assertGreater(frown["brow_frown"], 0.9)
        self.assertLess(frown["smile"], 0.3)
        pucker = HERO.evaluate(2.65, NLA)["shapes"]
        self.assertGreater(pucker["lip_pucker"], 0.9)
        blink = max(HERO.evaluate(t / 100, NLA)["shapes"]["blink"]
                    for t in range(0, 301, 5))
        self.assertGreater(blink, 0.9)

    def test_arm_ik_fk_arc_and_pole_animation(self):
        early = HERO.evaluate(0.3, NLA)
        self.assertNotIn("hand.R", early["ik"])          # FK phase
        overhead = HERO.evaluate(1.5, NLA)
        self.assertLess(overhead["ik"]["hand.R"]["distance"], 1e-6)
        self.assertGreater(overhead["joints"]["forearm.R"]["tail"][2], 1.6)
        blend = HERO.evaluate(2.8, NLA)
        self.assertAlmostEqual(blend["ik"]["hand.R"]["weight"], 0.5,
                               places=6)
        pole_early = NLA.sample(0.3).get("pole:hand.R:x", 0.0)
        pole_mid = NLA.sample(1.5)["pole:hand.R:x"]
        self.assertLess(pole_mid, pole_early - 0.3)      # pole swung out

    def test_feet_planted_and_deterministic(self):
        for t_i in range(31):
            frame = HERO.evaluate(DURATION17 * t_i / 30, NLA)
            for side in ("L", "R"):
                self.assertLess(frame["ik"][f"foot.{side}"]["distance"],
                                1e-6)
            self.assertGreater(min(v[2] for v in frame["vertices"]), -0.01)
        a = HERO.evaluate(1.5, NLA)["vertices"]
        b = HERO.evaluate(1.5, NLA)["vertices"]
        self.assertEqual(a, b)

    def test_unknown_channel_and_shape_raise(self):
        with self.assertRaises(ValueError):
            HERO.evaluate(channels={"ctrl:nope": 1.0})
        with self.assertRaises(ValueError):
            HERO.evaluate(channels={"shape:nope": 1.0})
        with self.assertRaises(ValueError):
            HERO.evaluate(channels={"pole:hand.X:x": 0.0})

    def test_channel_names_and_cheat_sheet(self):
        names = channel_names17(HERO)
        for expected in ("ctrl:jaw", "ctrl:gaze:z", "pole:hand.R:x",
                         "shape:jaw_open", "ikw:foot.L"):
            self.assertIn(expected, names)
        self.assertIn("wave17_a10_rig", cheat_sheet())

    def test_fast_skinning_matches_reference(self):
        frame = HERO.evaluate(1.5, NLA)
        reference = skin(HERO.shape_keys.blend(frame["shapes"], clamp=True),
                         HERO.weights, HERO.armature)
        dev = max(math.dist(a, b)
                  for a, b in zip(frame["vertices"], reference))
        self.assertLess(dev, 1e-9)

    def test_flexion_degrees_geometry(self):
        self.assertAlmostEqual(
            flexion_degrees((0, 0, 0), (1, 0, 0), (2, 0, 0)), 0.0)
        self.assertAlmostEqual(
            flexion_degrees((0, 0, 0), (1, 0, 0), (1, 1, 0)), 90.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
