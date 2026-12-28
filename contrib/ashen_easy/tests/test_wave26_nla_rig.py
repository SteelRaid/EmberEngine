"""Wave26 areas 9/10 (+Drivers parent): the last unclaimed frozen rows.

fixed sync callable | constraint validation | child-of parent switch |
maintain offset | pose dict roundtrip | driver error report.
"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy import constraints as C
from ashen_easy import drivers as D
from ashen_easy.animation import fly
from ashen_easy.rigging import PoseLibrary, humanoid


def state():
    return {"Hero": {"location": (1, 2, 3), "rotation": (0, 0, 90),
                     "scale": (1, 1, 1)},
            "Prop": {"location": (4, 2, 3), "rotation": (0, 0, 0),
                     "scale": (2, 1, 1)},
            "Other": {"location": (-2, 5, 1), "rotation": (0, 0, -45),
                      "scale": (1, 1, 1)}}


class Wave26Tests(unittest.TestCase):
    def test_wave26_fixed_sync_callable(self):
        fixed = fly([(0, 0, 2), (10, 0, 2)], look_at=(5, 5, 1),
                    duration=2, easing="linear")
        for t in (0, 1, 2):
            self.assertEqual(fixed.sample(t).target, (5.0, 5.0, 1.0))
        sync = fly([(0, 0, 2), (10, 0, 2)],
                   look_at=[(0, 10, 0), (10, 10, 0)],
                   duration=2, easing="linear", smooth=False)
        self.assertEqual(sync.sample(0).target, (0.0, 10.0, 0.0))
        self.assertEqual(sync.sample(1).target, (5.0, 10.0, 0.0))
        self.assertEqual(sync.sample(2).target, (10.0, 10.0, 0.0))
        fn = fly([(0, 0, 2), (10, 0, 2)], look_at=lambda t: (t * t, 9, 0),
                 duration=2, easing="linear")
        self.assertEqual(fn.sample(1).target, (1.0, 9.0, 0.0))
        self.assertEqual(fn.sample(2).target, (4.0, 9.0, 0.0))

    def test_wave26_constraint_validation(self):
        s = state()
        good = C.ConstraintStack([C.CopyLocation("Hero"),
                                  C.LimitLocation(z=(0, 5))])
        self.assertEqual(good.validate(s, "Prop"),
                         {"ok": True, "checked": 2, "errors": []})
        bad = C.ConstraintStack([
            C.CopyLocation("Ghost", name="a"),
            C.CopyLocation("Prop", name="a"),
            C.ChildOf("Prop", name="self")])
        rep = bad.validate(s, "Prop")
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["checked"], 3)
        msgs = [e["error"] for e in rep["errors"]]
        self.assertTrue(any("Ghost" in m for m in msgs))
        self.assertTrue(any("duplicate" in m for m in msgs))
        self.assertTrue(any("owner itself" in m for m in msgs))
        # constructor-level validation still raises
        with self.assertRaises(D.DriverError):
            C.ChildOf("")
        with self.assertRaises(D.DriverError):
            C.FollowPath([(0, 0, 0), (1, 0, 0)], duration=0)
        with self.assertRaises(D.DriverError):
            C.ConstraintStack().add("not a constraint")
        with self.assertRaises(D.DriverError):
            C.CopyLocation("Hero", influence=2.0)

    def test_wave26_child_of_parent_switch(self):
        s = state()
        ch = C.ChildOf("Hero")
        ch.set_inverse(s, "Prop")
        rep = ch.switch_parent(s, "Prop", "Other")
        self.assertEqual((rep["from"], rep["to"]), ("Hero", "Other"))
        for a, b in zip(rep["world_before"]["location"],
                        rep["world_after"]["location"]):
            self.assertAlmostEqual(a, b, places=9)
        self.assertEqual(rep["world_after"]["rotation"], (0.0, 0.0, 0.0))
        out = C.ConstraintStack([ch]).evaluate(s, "Prop")["Prop"]
        self.assertAlmostEqual(out["location"][0], 4.0, places=9)
        # parent then moves: prop follows the NEW parent, keeping offset
        s2 = state(); s2["Other"]["location"] = (-2, 6, 1)
        moved = C.ConstraintStack([ch]).evaluate(s2, "Prop")["Prop"]
        self.assertAlmostEqual(moved["location"][1], 3.0, places=9)
        # keep_transform=False keeps stored offset -> owner jumps
        ch2 = C.ChildOf("Hero", offset=(0, 2, 1))
        rep2 = ch2.switch_parent(s, "Prop", "Other", keep_transform=False)
        self.assertNotAlmostEqual(rep2["world_after"]["location"][0], 4.0)
        with self.assertRaises(D.DriverError):
            ch.switch_parent(s, "Prop", "Prop")
        with self.assertRaises(D.DriverError):
            ch.switch_parent(s, "Prop", "Ghost")
        # switched constraint dict-roundtrips
        clone = C.constraint_from_dict(ch.to_dict())
        self.assertEqual(clone.target, "Other")
        self.assertEqual(clone.offset, ch.offset)

    def test_wave26_maintain_offset(self):
        s = state()
        jump = C.CopyLocation("Hero")
        jumped = C.ConstraintStack([jump]).evaluate(s, "Prop")["Prop"]
        self.assertEqual(jumped["location"], (1.0, 2.0, 3.0))  # snaps
        keep = C.CopyLocation("Hero")
        self.assertEqual(keep.maintain_offset(s, "Prop"), (3.0, 0.0, 0.0))
        kept = C.ConstraintStack([keep]).evaluate(s, "Prop")["Prop"]
        self.assertEqual(kept["location"], (4.0, 2.0, 3.0))  # no jump
        # then follows target movement 1:1, offset preserved
        s2 = state(); s2["Hero"]["location"] = (2, 2, 4)
        followed = C.ConstraintStack([keep]).evaluate(s2, "Prop")["Prop"]
        self.assertEqual(followed["location"], (5.0, 2.0, 4.0))
        # rotation + scale maintain too
        rot = C.CopyRotation("Hero")
        rot.maintain_offset(s, "Prop")
        self.assertEqual(
            C.ConstraintStack([rot]).evaluate(s, "Prop")["Prop"]["rotation"],
            (0.0, 0.0, 0.0))
        scale = C.CopyScale("Hero")
        self.assertEqual(scale.maintain_offset(s, "Prop"), (2.0, 1.0, 1.0))
        self.assertEqual(
            C.ConstraintStack([scale]).evaluate(s, "Prop")["Prop"]["scale"],
            (2.0, 1.0, 1.0))
        with self.assertRaises(D.DriverError):
            C.CopyLocation("Ghost").maintain_offset(s, "Prop")

    def test_wave26_pose_dict_roundtrip(self):
        arm = humanoid(1.8)
        arm.rotate("upper_arm.L", (0, 0, 1), 35)
        arm.rotate("head", (1, 0, 0), -12)
        lib = PoseLibrary(); lib.add("wave", arm)
        arm.reset_pose(); lib.add("rest", arm)
        data = json.loads(json.dumps(lib.to_dict()))  # real JSON roundtrip
        clone = PoseLibrary.from_dict(data)
        self.assertEqual(sorted(clone.names), ["rest", "wave"])
        clone.apply(arm, "wave")
        tail = arm.tail("hand.L")
        lib.apply(arm, "rest"); lib.apply(arm, "wave")
        for a, b in zip(tail, arm.tail("hand.L")):
            self.assertAlmostEqual(a, b, places=9)
        self.assertEqual(clone.to_dict(), lib.to_dict())
        with self.assertRaises(ValueError):
            PoseLibrary.from_dict({"bad": {"hips": {"quaternion": [0, 0, 0],
                                                    "location": [0, 0, 0]}}})
        with self.assertRaises(ValueError):
            PoseLibrary.from_dict({"bad": {"hips": {
                "quaternion": [0, 0, 0, float("inf")],
                "location": [0, 0, 0]}}})

    def test_wave26_driver_error_report(self):
        s = state()
        ds = D.DriverSystem()
        ds.add("Prop.location.z", "a*2", variables={"a": "Hero.location.z"})
        ds.add("Prop.location.x", "1/(a-3)",
               variables={"a": "Hero.location.z"})
        ds.add("Prop.location.y", "b+1",
               variables={"b": "Prop.location.z"})
        rep = ds.report(s, frame=12)
        self.assertFalse(rep["ok"]); self.assertEqual(rep["errors"], 1)
        by = {d["target"]: d for d in rep["drivers"]}
        self.assertEqual(by["Prop.location.z"]["value"], 6.0)
        self.assertFalse(by["Prop.location.x"]["ok"])
        self.assertIn("division by zero", by["Prop.location.x"]["error"])
        self.assertEqual(by["Prop.location.y"]["value"], 7.0)  # dependent ok
        # broken channel unchanged, good channels applied, input untouched
        self.assertEqual(rep["state"]["Prop"]["location"], (4, 7.0, 6.0))
        self.assertEqual(s["Prop"]["location"], (4, 2, 3))
        # cycle reported, not raised
        cyc = D.DriverSystem()
        cyc.add("Prop.location.x", "a", variables={"a": "Prop.location.y"})
        cyc.add("Prop.location.y", "a", variables={"a": "Prop.location.x"})
        crep = cyc.report(s)
        self.assertEqual(crep["errors"], 2)
        self.assertIn("cycle", crep["drivers"][0]["error"])
        # single-driver report + muted driver
        one = D.Driver("Prop.location.z", "a+1",
                       variables={"a": "Hero.location.z"})
        self.assertEqual(one.report(s)["value"], 4.0)
        muted = D.Driver("Prop.location.z", "1/0", mute=True)
        self.assertTrue(muted.report(s)["ok"])


if __name__ == "__main__":
    unittest.main()
