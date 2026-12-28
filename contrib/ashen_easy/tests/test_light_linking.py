"""Proof tests for contrib/ashen_easy/light_linking.py.

Light linking / shadow linking / light groups (Cycles semantics).
Run: python -m pytest this file, or plain: python this file (unittest).
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from light_linking import (UNGROUPED, Collections, LightGroup, LinkedRig,
                           LinkRule, LinkSet, cheat_sheet)
from lights import LightRig, PointLight, SunLight, light_rig

OBJECTS = ["body", "face", "hat", "backdrop", "wall", "prop_chair",
           "prop_table"]


def make_rig():
    """key (warm point, hero only), fill (cool point, all but backdrop),
    sun (unlinked).  Wall casts no key shadow."""
    rig = LinkedRig(LightRig("proof", lights=[
        PointLight("key", power=40, position=(-2, -2, 3), kelvin=3200),
        PointLight("fill", power=20, position=(3, -1, 2), kelvin=6500),
        SunLight("sun", power=2.0),
    ]))
    rig.collection("hero", ["body", "face", "hat"])
    rig.collection("props", ["prop_chair", "prop_table"])
    rig.collection("set", ["@props", "backdrop", "wall"])
    rig.link("key", "@hero")
    rig.link("fill", "backdrop", "exclude")
    rig.shadow_link("key", "wall", "exclude")
    rig.group("warm", ["key"])
    rig.group("cool", ["fill"])
    return rig


class TestLightLinking(unittest.TestCase):
    def test_default_light_affects_everything(self):
        rig = make_rig()
        self.assertTrue(all(rig.affects("sun", o) for o in OBJECTS))
        self.assertEqual(rig.receivers_for("sun", OBJECTS), OBJECTS)

    def test_include_switches_to_only_these(self):
        rig = make_rig()
        self.assertEqual(rig.receivers_for("key", OBJECTS),
                         ["body", "face", "hat"])
        self.assertFalse(rig.affects("key", "backdrop"))
        self.assertFalse(rig.affects("key", "never_heard_of_it"))

    def test_exclude_only_keeps_everything_else(self):
        rig = make_rig()
        self.assertFalse(rig.affects("fill", "backdrop"))
        self.assertTrue(all(rig.affects("fill", o)
                            for o in OBJECTS if o != "backdrop"))

    def test_lights_for_receiver(self):
        rig = make_rig()
        self.assertEqual(rig.lights_for("body"), ["key", "fill", "sun"])
        self.assertEqual(rig.lights_for("backdrop"), ["sun"])
        self.assertEqual(rig.lights_for("wall"), ["fill", "sun"])

    def test_exact_beats_collection_beats_pattern(self):
        rig = make_rig()
        rig.link("sun", "prop_*", "exclude")       # pattern exclude
        rig.link("sun", "@props", "include")       # collection wins...
        self.assertTrue(rig.affects("sun", "prop_chair"))
        rig.link("sun", "prop_chair", "exclude")   # ...exact wins overall
        self.assertFalse(rig.affects("sun", "prop_chair"))
        self.assertTrue(rig.affects("sun", "prop_table"))
        # exact include re-admits one object into an only-these light
        rig.link("key", "backdrop", "include")
        self.assertTrue(rig.affects("key", "backdrop"))
        rig.link("key", "face", "exclude")         # exact exclude carves
        self.assertFalse(rig.affects("key", "face"))
        self.assertTrue(rig.affects("key", "body"))

    def test_tie_exclude_wins_and_relink_replaces(self):
        s = LinkSet()
        s.add("prop_*", "include").add("prop_?", "exclude")
        cols = Collections()
        self.assertFalse(s.resolve("prop_a", cols))   # same spec: exclude
        s.add("prop_?", "include")                    # replace same target
        self.assertTrue(s.resolve("prop_a", cols))

    def test_nested_collections_and_cycle(self):
        rig = make_rig()
        self.assertEqual(rig.collections.expand("set"),
                         {"prop_chair", "prop_table", "backdrop", "wall"})
        rig.link("sun", "@set")   # include nested collection -> only set
        self.assertEqual(rig.receivers_for("sun", OBJECTS),
                         ["backdrop", "wall", "prop_chair", "prop_table"])
        with self.assertRaises(ValueError):
            rig.collection("loop", ["@loop"])
        with self.assertRaises(ValueError):
            rig.link("sun", "@nope")
        with self.assertRaises(ValueError):
            rig.collection("bad", ["@missing"])

    def test_unlink_restores_default(self):
        rig = make_rig()
        rig.unlink("key", "@hero")
        self.assertTrue(rig.affects("key", "backdrop"))  # no rules left
        rig.link("key", "@hero")
        rig.unlink("key")                                # clear all
        self.assertTrue(all(rig.affects("key", o) for o in OBJECTS))

    def test_disabled_light_affects_nobody(self):
        rig = LinkedRig([PointLight("off", enabled=False),
                         PointLight("on")])
        self.assertFalse(rig.affects("off", "body"))
        self.assertEqual(rig.lights_for("body"), ["on"])

    def test_unknown_light_and_bad_state_raise(self):
        rig = make_rig()
        with self.assertRaises(ValueError):
            rig.link("nope", "body")
        with self.assertRaises(ValueError):
            rig.link("key", "body", "maybe")
        with self.assertRaises(ValueError):   # duplicate names un-linkable
            LinkedRig([PointLight("a"), PointLight("a")])


class TestShadowLinking(unittest.TestCase):
    def test_shadow_exclude_is_independent_of_light_link(self):
        rig = make_rig()
        self.assertFalse(rig.casts_shadow_for("key", "wall"))
        self.assertTrue(rig.casts_shadow_for("key", "body"))
        self.assertTrue(rig.casts_shadow_for("fill", "wall"))
        # wall still RECEIVES fill/sun; only its key shadow is gone
        self.assertEqual(rig.shadow_casters_for("key", OBJECTS),
                         [o for o in OBJECTS if o != "wall"])

    def test_shadow_include_only_these_blockers(self):
        rig = make_rig()
        rig.shadow_link("sun", "@hero")       # only hero casts sun shadow
        self.assertEqual(rig.shadow_casters_for("sun", OBJECTS),
                         ["body", "face", "hat"])
        rig.shadow_link("sun", "hat", "exclude")
        self.assertEqual(rig.shadow_casters_for("sun", OBJECTS),
                         ["body", "face"])

    def test_shadow_factor_and_irradiance_proof(self):
        rig = make_rig()
        point, normal = (0, 0, 1), (0, 0, 1)
        lit = rig.irradiance_at(point, normal, receiver="body",
                                relight=False)
        # wall between body and key: unlinked blocker -> NO key shadow
        self.assertEqual(rig.shadow_factor("key", ["wall"]), 1.0)
        self.assertEqual(
            rig.irradiance_at(point, normal, receiver="body",
                              occluders={"key": ["wall"]}, relight=False),
            lit)
        # a linked blocker DOES shadow: key contribution vanishes exactly
        self.assertEqual(rig.shadow_factor("key", ["hat"]), 0.0)
        shadowed = rig.irradiance_by_light(
            point, normal, receiver="body", occluders={"key": ["hat"]})
        self.assertEqual(shadowed["key"], (0.0, 0.0, 0.0))
        self.assertGreater(sum(lit), sum(
            rig.irradiance_at(point, normal, receiver="body",
                              occluders={"key": ["hat"]}, relight=False)))

    def test_no_shadow_light_casts_for_nobody(self):
        rig = LinkedRig([PointLight("soft", cast_shadow=False),
                         PointLight("hard")])
        self.assertFalse(rig.casts_shadow_for("soft", "wall"))
        self.assertEqual(rig.shadow_factor("soft", ["wall"]), 1.0)
        self.assertEqual(rig.shadow_factor("hard", ["wall"]), 0.0)


class TestLightGroups(unittest.TestCase):
    def test_group_split_sums_to_linked_total(self):
        rig = make_rig()
        point, normal = (0, 0, 1), (0, 0, 1)
        for receiver in ("body", "backdrop", "wall", None):
            by_group = rig.irradiance_by_group(point, normal, receiver)
            total = rig.irradiance_at(point, normal, receiver,
                                      relight=False)
            summed = tuple(sum(g[i] for g in by_group.values())
                           for i in range(3))
            for a, b in zip(summed, total):
                self.assertAlmostEqual(a, b, places=12)
        # backdrop: key unlinked, fill excluded -> only ungrouped sun
        self.assertEqual(set(rig.irradiance_by_group(
            point, normal, "backdrop")), {UNGROUPED})
        self.assertEqual(set(rig.irradiance_by_group(
            point, normal, "body")), {"warm", "cool", UNGROUPED})

    def test_linked_irradiance_differs_per_receiver(self):
        rig = make_rig()
        body = rig.irradiance_at((0, 0, 1), (0, 0, 1), "body",
                                 relight=False)
        backdrop = rig.irradiance_at((0, 0, 1), (0, 0, 1), "backdrop",
                                     relight=False)
        self.assertGreater(sum(body), sum(backdrop))
        # backdrop total is exactly the sun alone
        sun_only = rig.rig.by_name("sun").irradiance_at((0, 0, 1),
                                                        (0, 0, 1))
        for a, b in zip(backdrop, sun_only):
            self.assertAlmostEqual(a, b, places=12)

    def test_relight_intensity_and_tint(self):
        rig = make_rig()
        point, normal = (0, 0, 1), (0, 0, 1)
        raw = rig.irradiance_by_group(point, normal, "body")
        rig.set_group_intensity("warm", 2.0)
        rig.set_group_tint("cool", (1.0, 0.5, 0.0))
        expected = tuple(2 * raw["warm"][i]
                         + raw["cool"][i] * (1.0, 0.5, 0.0)[i]
                         + raw[UNGROUPED][i] for i in range(3))
        got = rig.irradiance_at(point, normal, "body")  # relight default
        for a, b in zip(got, expected):
            self.assertAlmostEqual(a, b, places=12)
        # relight() over stored passes == same maths (compositor step)
        for a, b in zip(rig.relight(raw), expected):
            self.assertAlmostEqual(a, b, places=12)
        # intensity 0 kills the group, raw split untouched
        rig.set_group_intensity("warm", 0.0)
        self.assertEqual(rig.irradiance_by_group(point, normal, "body"),
                         raw)

    def test_one_group_per_light_and_validation(self):
        rig = make_rig()
        with self.assertRaises(ValueError):
            rig.group("other", ["key"])          # key already in warm
        with self.assertRaises(ValueError):
            rig.group("bad", ["nope"])
        with self.assertRaises(ValueError):
            LightGroup("neg", ["key"], intensity=-1)
        with self.assertRaises(ValueError):
            rig.set_group_intensity("warm", -0.5)
        with self.assertRaises(ValueError):
            rig.set_group_intensity("nope", 1.0)
        rig.ungroup("warm")
        rig.group("other", ["key"])              # now free to move
        self.assertEqual(rig.group_of("key"), "other")
        self.assertIsNone(rig.group_of("sun"))

    def test_pass_names(self):
        rig = make_rig()
        self.assertEqual(rig.pass_names(),
                         ["lightgroup.cool", "lightgroup.warm",
                          "lightgroup.ungrouped"])
        rig.group("sky", ["sun"])
        self.assertEqual(rig.pass_names(),
                         ["lightgroup.cool", "lightgroup.sky",
                          "lightgroup.warm"])


class TestCompileAndSerialise(unittest.TestCase):
    def test_compile_masks_match_affects(self):
        rig = make_rig()
        compiled = rig.compile(OBJECTS)
        self.assertEqual(compiled["groups"], ["cool", "warm"])
        by_name = {l["name"]: l for l in compiled["lights"]}
        for name, entry in by_name.items():
            for i, obj in enumerate(OBJECTS):
                self.assertEqual(bool(entry["receiver_mask"] >> i & 1),
                                 rig.affects(name, obj), (name, obj))
                self.assertEqual(bool(entry["shadow_mask"] >> i & 1),
                                 rig.casts_shadow_for(name, obj),
                                 (name, obj))
        self.assertEqual(by_name["key"]["group"], "warm")
        self.assertEqual(by_name["key"]["group_index"], 1)
        self.assertEqual(by_name["sun"]["group_index"], -1)
        # key receiver mask = exactly body|face|hat bits
        self.assertEqual(by_name["key"]["receiver_mask"], 0b0000111)
        with self.assertRaises(ValueError):
            rig.compile([f"o{i}" for i in range(65)])
        with self.assertRaises(ValueError):
            rig.compile(["a", "a"])

    def test_json_round_trip_preserves_everything(self):
        rig = make_rig()
        rig.set_group_intensity("warm", 1.5)
        rig.link("sun", "prop_*", "exclude")
        data = json.loads(json.dumps(rig.to_dict()))
        back = LinkedRig.from_dict(data)
        for light in ("key", "fill", "sun"):
            for obj in OBJECTS:
                self.assertEqual(back.affects(light, obj),
                                 rig.affects(light, obj))
                self.assertEqual(back.casts_shadow_for(light, obj),
                                 rig.casts_shadow_for(light, obj))
        self.assertEqual(back.irradiance_at((0, 0, 1), (0, 0, 1), "body"),
                         rig.irradiance_at((0, 0, 1), (0, 0, 1), "body"))
        self.assertEqual(back.pass_names(), rig.pass_names())
        self.assertEqual(back.to_dict(), rig.to_dict())

    def test_three_point_rig_end_to_end(self):
        rig = LinkedRig(light_rig("three_point", target=(0, 0, 1)))
        rig.collection("subject", ["hero"])
        rig.link("key", "@subject")
        rig.shadow_link("rim", "hero", "exclude")
        rig.group("key_group", ["key"], intensity=1.25)
        self.assertEqual(rig.lights_for("hero"), ["key", "fill", "rim"])
        self.assertEqual(rig.lights_for("floor"), ["fill", "rim"])
        self.assertFalse(rig.casts_shadow_for("rim", "hero"))
        self.assertIn("key", rig.describe())
        self.assertIn("light linking", cheat_sheet())

    def test_rule_kinds(self):
        self.assertEqual(LinkRule("body").kind, "object")
        self.assertEqual(LinkRule("@hero").kind, "collection")
        self.assertEqual(LinkRule("collection:hero").collection_name,
                         "hero")
        self.assertEqual(LinkRule("prop_*").kind, "pattern")
        self.assertEqual(LinkRule("body", "out").state, "exclude")


if __name__ == "__main__":
    unittest.main(verbosity=2)
