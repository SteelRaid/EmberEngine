"""Wave16: integrated rigged character (skinning+IK+shape keys+Action/NLA).

Run: python -m pytest tests/test_wave16_rig_character.py
 or: python tests/test_wave16_rig_character.py   (unittest)
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animation import Action, Clip, Layer, Mixer, Strip  # noqa: E402
from rigging import skin, skin_normals  # noqa: E402
from wave16_rig_character import (DURATION, IK_CHAINS, PARTS, SHAPE_KEYS,
                                 build_character, channel_names, cheat_sheet,
                                 make_actions, make_nla)

HERO = build_character()
NLA = make_nla(HERO)


def max_dev(a, b):
    return max(math.dist(x, y) for x, y in zip(a, b))


class TestMeshAndWeights(unittest.TestCase):
    def test_summary_counts(self):
        summary = HERO.summary()
        self.assertEqual(summary["bones"], 17)
        self.assertGreater(summary["vertices"], 5000)
        self.assertGreater(summary["triangles"], 10000)
        self.assertEqual(set(summary["parts"]), set(PARTS))
        self.assertTrue(all(n > 0 for n in summary["parts"].values()))
        self.assertEqual(summary["shape_keys"], list(SHAPE_KEYS))

    def test_weights_normalised_and_known_bones(self):
        bones = set(HERO.bone_names)
        for entry in HERO.weights:
            self.assertAlmostEqual(sum(entry.values()), 1.0, places=9)
            self.assertLessEqual(len(entry), 3)
            self.assertTrue(set(entry) <= bones)

    def test_rest_pose_is_identity(self):
        frame = HERO.evaluate(0.0)
        self.assertLess(max_dev(frame["vertices"], HERO.vertices), 1e-9)
        self.assertLess(max_dev(frame["normals"], HERO.normals), 1e-9)

    def test_height_scales(self):
        small = build_character(0.9)
        self.assertAlmostEqual(max(v[2] for v in small.vertices),
                               max(v[2] for v in HERO.vertices) / 2,
                               delta=0.02)
        with self.assertRaises(ValueError):
            build_character(9.0)

    def test_channel_names_cover_bones_chains_shapes(self):
        names = channel_names(HERO)
        for bone in HERO.bone_names:
            self.assertIn(f"rot:{bone}:x", names)
        for chain in IK_CHAINS:
            self.assertIn(f"ikw:{chain}", names)
        for key in SHAPE_KEYS:
            self.assertIn(f"shape:{key}", names)


class TestShapeKeys(unittest.TestCase):
    def _displacement(self, name):
        posed = HERO.shape_keys.blend({name: 1.0})
        return [math.dist(a, b) for a, b in zip(posed, HERO.vertices)]

    def test_each_key_moves_only_its_region(self):
        flex = self._displacement("flex")
        moved = [HERO.meta[i]["bone"] for i, d in enumerate(flex) if d > 1e-6]
        self.assertTrue(moved)
        self.assertTrue(all(b.startswith(("upper_arm", "forearm"))
                            for b in moved))
        self.assertGreater(max(flex), 0.03)          # visible bulge

        breathe = self._displacement("breathe")
        self.assertGreater(max(breathe), 0.01)
        self.assertTrue(all(HERO.meta[i]["part"] == "shirt"
                            for i, d in enumerate(breathe) if d > 1e-6))

        smile = self._displacement("smile")
        mouth = [d for d, m in zip(smile, HERO.meta) if m["part"] == "mouth"]
        self.assertGreater(max(mouth), 0.015)        # corners lift

        blink = self._displacement("blink")
        self.assertTrue(all(HERO.meta[i]["part"] == "eyes"
                            for i, d in enumerate(blink) if d > 1e-6))
        self.assertGreater(max(blink), 0.01)

    def test_shape_channel_and_clamp(self):
        frame = HERO.evaluate(channels={"shape:smile": 5.0})
        self.assertEqual(frame["shapes"]["smile"], 5.0)
        clamped = HERO.shape_keys.blend({"smile": 5.0}, clamp=True)
        at_max = HERO.shape_keys.blend({"smile": 1.5})
        self.assertLess(max_dev(clamped, at_max), 1e-12)

    def test_corrective_flex_driven_by_elbow(self):
        straight = HERO.evaluate(channels={})
        bent = HERO.evaluate(channels={"rot:forearm.L:x": 110.0})
        self.assertGreater(bent["elbow_deg"], 100.0)
        self.assertGreater(bent["shapes"]["flex"],
                           straight["shapes"]["flex"] + 0.5)
        off = HERO.evaluate(channels={"rot:forearm.L:x": 110.0},
                            corrective=False)
        self.assertEqual(off["shapes"]["flex"], 0.0)


class TestIKAndFK(unittest.TestCase):
    def test_hand_ik_reaches_target(self):
        target = (-0.45, 0.25, 1.55)
        frame = HERO.evaluate(channels={
            "ik:hand.R:x": target[0], "ik:hand.R:y": target[1],
            "ik:hand.R:z": target[2], "ikw:hand.R": 1.0})
        self.assertLess(frame["ik"]["hand.R"]["distance"], 1e-6)
        self.assertTrue(frame["ik"]["hand.R"]["reached"])

    def test_foot_ik_reaches_and_foot_stays_flat(self):
        frame = HERO.evaluate(channels={
            "loc:hips:z": -0.05,
            "ik:foot.L:x": 0.09, "ik:foot.L:y": 0.18, "ik:foot.L:z": 0.07,
            "ikw:foot.L": 1.0, "rot:foot.L:x": 0.0})
        self.assertLess(frame["ik"]["foot.L"]["distance"], 1e-6)
        ankle = frame["joints"]["shin.L"]["tail"]
        toe = frame["joints"]["foot.L"]["tail"]
        self.assertAlmostEqual(toe[2], ankle[2], delta=0.01)  # flat
        self.assertGreater(toe[1], ankle[1] + 0.1)   # toe forward

    def test_ik_weight_zero_is_pure_fk(self):
        fk = {"rot:upper_arm.R:y": -68.0, "rot:forearm.R:x": -30.0}
        plain = HERO.evaluate(channels=fk)
        with_ik = HERO.evaluate(channels={**fk, "ik:hand.R:x": 0.0,
                                          "ik:hand.R:y": 0.5,
                                          "ik:hand.R:z": 1.9,
                                          "ikw:hand.R": 0.0})
        self.assertLess(max_dev(plain["vertices"], with_ik["vertices"]),
                        1e-12)
        self.assertNotIn("hand.R", with_ik["ik"])

    def test_fk_arm_down_and_swing(self):
        down = HERO.evaluate(channels={"rot:upper_arm.L:y": 75.0})
        wrist = down["joints"]["forearm.L"]["tail"]
        self.assertLess(wrist[2], 1.0)               # hand below shoulder
        swung = HERO.evaluate(channels={"rot:upper_arm.L:y": 75.0,
                                        "rot:upper_arm.L:x": 40.0})
        self.assertGreater(swung["joints"]["forearm.L"]["tail"][1],
                           wrist[1] + 0.1)           # swung forward

    def test_unknown_channel_bone_chain_shape_raise(self):
        for bad in ({"rot:nope:x": 1.0}, {"ik:hand.X:x": 0.0},
                    {"shape:nope": 1.0}, {"bogus": 1.0},
                    {"rot:hips:q": 1.0}):
            with self.assertRaises(ValueError, msg=str(bad)):
                HERO.evaluate(channels=bad)

    def test_action_track_suffix_accepted(self):
        # Action.to_clip() names tracks "channel[0]".
        frame = HERO.evaluate(channels={"rot:hips:z[0]": 10.0})
        plain = HERO.evaluate(channels={"rot:hips:z": 10.0})
        self.assertLess(max_dev(frame["vertices"], plain["vertices"]), 1e-12)


class TestSkinning(unittest.TestCase):
    def test_fast_lbs_matches_rigging_reference(self):
        frame = HERO.evaluate(1.2, NLA)
        HERO.apply_channels(frame["channels"])
        reference = skin(HERO.shape_keys.blend(frame["shapes"], clamp=True),
                         HERO.weights, HERO.armature)
        self.assertLess(max_dev(frame["vertices"], reference), 1e-9)
        ref_normals = skin_normals(HERO.normals, HERO.weights, HERO.armature)
        self.assertLess(max_dev(frame["normals"], ref_normals), 1e-9)

    def test_dqs_preserves_forearm_radius_under_twist(self):
        channels = {"rot:forearm.L:y": 160.0}        # twist along bone
        lbs = HERO.evaluate(channels=channels, method="lbs")
        dqs = HERO.evaluate(channels=channels, method="dqs")
        ring = [i for i, m in enumerate(HERO.meta)
                if m["bone"] == "forearm.L" and 0.4 < m["t"] < 0.6]

        def spread(frame):
            pts = [frame["vertices"][i] for i in ring]
            centre = tuple(sum(p[a] for p in pts) / len(pts)
                           for a in range(3))
            return max(math.dist(p, centre) for p in pts)
        self.assertGreater(spread(dqs), spread(lbs))
        with self.assertRaises(ValueError):
            HERO.evaluate(method="bogus")

    def test_posed_meshes_expanded_per_part(self):
        meshes = HERO.posed_meshes(0.9, NLA)
        self.assertEqual(set(meshes), set(PARTS))
        total = 0
        for part, (positions, normals) in meshes.items():
            self.assertEqual(positions.shape, normals.shape)
            self.assertEqual(positions.shape[1], 3)
            self.assertEqual(len(positions) % 3, 0)
            total += len(positions) // 3
        self.assertEqual(total, HERO.triangle_count)


class TestActionAndNLA(unittest.TestCase):
    def test_actions_types_and_channels(self):
        actions = make_actions(HERO)
        self.assertIsInstance(actions["locomotion"], Action)
        self.assertAlmostEqual(actions["locomotion"].duration, 1.2)
        for name in ("wave", "flex", "blink"):
            self.assertIsInstance(actions[name], Clip)
        known = set(channel_names(HERO))
        for curve in actions["locomotion"].fcurves:
            self.assertIn(curve.data_path, known)

    def test_nla_duration_and_layers(self):
        self.assertAlmostEqual(NLA.duration, DURATION)
        self.assertGreaterEqual(DURATION, 2.0)
        self.assertEqual([layer.name for layer in NLA.layers],
                         ["locomotion", "wave", "flex", "blink"])

    def test_locomotion_repeats(self):
        a, b = NLA.sample(0.3), NLA.sample(1.5)
        self.assertAlmostEqual(a["loc:hips:z"], b["loc:hips:z"], places=9)
        self.assertAlmostEqual(a["ik:foot.L:y"], b["ik:foot.L:y"], places=9)

    def test_wave_layer_fades_smile_and_ik(self):
        self.assertEqual(NLA.sample(0.0).get("shape:smile", 0.0), 0.0)
        self.assertGreater(NLA.sample(1.2)["shape:smile"], 0.9)
        self.assertLess(NLA.sample(2.3).get("shape:smile", 0.0), 0.05)
        frame = HERO.evaluate(1.2, NLA)
        self.assertLess(frame["ik"]["hand.R"]["distance"], 1e-6)
        self.assertGreater(frame["joints"]["forearm.R"]["tail"][2], 1.55)

    def test_additive_flex_layer(self):
        # Additive strip adds onto the (zero) locomotion flex channel.
        self.assertGreater(NLA.sample(0.95)["shape:flex"], 0.7)
        self.assertGreater(NLA.sample(1.65)["shape:flex"], 0.7)
        self.assertLess(abs(NLA.sample(0.2)["shape:flex"]), 0.05)

    def test_blink_strip(self):
        self.assertGreater(NLA.sample(0.1)["shape:blink"], 0.9)
        self.assertLess(NLA.sample(0.5)["shape:blink"], 0.05)
        self.assertGreater(NLA.sample(1.3)["shape:blink"], 0.9)  # repeat

    def test_feet_ik_exact_and_above_floor_through_take(self):
        for i in range(24):
            frame = HERO.evaluate(i * 0.1, NLA)
            for side in ("L", "R"):
                self.assertLess(frame["ik"][f"foot.{side}"]["distance"],
                                1e-6, msg=f"t={i * 0.1} foot.{side}")
            self.assertGreater(min(v[2] for v in frame["vertices"]), -0.01)

    def test_motion_actually_moves(self):
        frames = [HERO.evaluate(t, NLA) for t in (0.0, 0.6, 1.2, 1.8)]
        wrists = [f["joints"]["forearm.R"]["tail"] for f in frames]
        self.assertGreater(max(math.dist(wrists[0], w) for w in wrists), 0.5)
        ankles = [HERO.evaluate(t, NLA)["joints"]["shin.L"]["tail"]
                  for t in (0.3, 0.9, 1.5, 2.1)]
        self.assertGreater(max(a[1] for a in ankles)
                           - min(a[1] for a in ankles), 0.25)

    def test_evaluate_deterministic_order_independent(self):
        first = HERO.evaluate(1.2, NLA)
        HERO.evaluate(0.3, NLA)
        HERO.evaluate(channels={"rot:hips:x": 30.0})
        again = HERO.evaluate(1.2, NLA)
        self.assertLess(max_dev(first["vertices"], again["vertices"]), 1e-12)

    def test_custom_mixer_round_trip(self):
        clip = Clip("nod")
        clip.key("rot:head:x", 0.0, 0.0)
        clip.key("rot:head:x", 0.5, -25.0)
        mixer = Mixer([Layer("only", [Strip(clip, start=0.0)])])
        frame = HERO.evaluate(0.5, mixer)
        self.assertGreater(frame["joints"]["head"]["tail"][1], 0.05)

    def test_mixer_and_channels_conflict(self):
        with self.assertRaises(ValueError):
            HERO.evaluate(0.0, NLA, channels={})

    def test_cheat_sheet_mentions_api(self):
        sheet = cheat_sheet()
        for word in ("build_character", "make_nla", "evaluate", "ikw:"):
            self.assertIn(word, sheet)


if __name__ == "__main__":
    unittest.main(verbosity=2)
