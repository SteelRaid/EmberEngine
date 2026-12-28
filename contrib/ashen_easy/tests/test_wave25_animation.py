"""Wave25 animation: action-editor / bake-export / F-curve / NLA rows.

18 frozen CHECKLIST-FINAL rows (areas 8+9), each absent from every
proof/*.json rows list before wave25. Run:
  python3 -m unittest tests.test_wave25_animation  (from contrib/ashen_easy)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ashen_easy import animation as a
from ashen_easy import constraints as con


def hero_action():
    act = a.Action("hero")
    act.add_fcurve("location", 2, [(0, 0), (24, 3)], group="Loc")
    act.add_fcurve("rotation", 2, [(0, 0), (24, 90)], group="Rot")
    return act


class TestWave25ActionEditor(unittest.TestCase):
    def test_wave25_action_channels_list(self):
        chans = hero_action().channels()
        self.assertEqual([(c["data_path"], c["array_index"], c["group"],
                           c["keys"]) for c in chans],
                         [("location", 2, "Loc", 2),
                          ("rotation", 2, "Rot", 2)])
        self.assertEqual(chans[0]["key_frames"], [0.0, 24.0])
        self.assertEqual(chans[0]["frame_range"], (0.0, 24.0))
        self.assertFalse(chans[0]["mute"] or chans[0]["lock"])

    def test_wave25_keyframe_insert_delete(self):
        act = a.Action("x")
        act.keyframe_insert("location", 0, 0, 1.0, "linear")
        act.keyframe_insert("location", 0, 10, 11.0, "linear")
        self.assertEqual(act.evaluate(5), {("location", 0): 6.0})
        act.keyframe_delete("location", 0, 10)
        self.assertEqual(act.evaluate(10), {("location", 0): 1.0})
        with self.assertRaises(ValueError):
            act.keyframe_delete("location", 0, 10)

    def test_wave25_keyframe_move_scale(self):
        act = hero_action()
        act.move_keyframes(dframe=24, channels=[("location", 2)])
        self.assertEqual(act.fcurve("location", 2).frame_range, (24.0, 48.0))
        # values move with their keys (no frame-collision swap)
        self.assertEqual(act.evaluate(24)[("location", 2)], 0.0)
        self.assertEqual(act.evaluate(48)[("location", 2)], 3.0)
        self.assertEqual(act.fcurve("rotation", 2).frame_range, (0.0, 24.0))
        act.scale_keyframes(time_factor=2.0, value_factor=0.5,
                            channels=[("rotation", 2)])
        self.assertEqual(act.fcurve("rotation", 2).frame_range, (0.0, 48.0))
        self.assertEqual(act.evaluate(48)[("rotation", 2)], 45.0)

    def test_wave25_channel_mute_lock(self):
        act = hero_action()
        act.set_channel_mute("rotation", 2)
        self.assertEqual(set(act.evaluate(12)), {("location", 2)})
        act.set_channel_mute("rotation", 2, False)
        act.set_channel_lock("location", 2)
        with self.assertRaises(ValueError):
            act.keyframe_insert("location", 2, 12, 9.0)
        with self.assertRaises(ValueError):   # atomic: rotation unmoved
            act.move_keyframes(dframe=1)
        self.assertEqual(act.fcurve("rotation", 2).frame_range, (0.0, 24.0))
        act.set_channel_lock("location", 2, False)
        act.keyframe_insert("location", 2, 12, 9.0, "linear")
        self.assertEqual(act.evaluate(12)[("location", 2)], 9.0)

    def test_wave25_group_channels(self):
        act = hero_action()
        self.assertEqual(sorted(act.groups), ["Loc", "Rot"])
        act.set_group("rotation", 2, "Loc")
        self.assertEqual([c.data_path for c in act.groups["Loc"]],
                         ["location", "rotation"])
        self.assertNotIn("Rot", act.groups)

    def test_wave25_action_strip_from_action(self):
        strip = hero_action().to_strip(start=2.0)
        mix = a.Mixer([a.Layer("nla", [strip])])
        self.assertEqual(mix.sample(2.0)["location[2]"], 0.0)
        self.assertAlmostEqual(mix.sample(14.0)["location[2]"], 1.5)
        self.assertEqual(mix.sample(1.0), {})   # before strip: absent


class TestWave25FCurve(unittest.TestCase):
    def test_wave25_limits_modifier(self):
        curve = a.FCurve("location", 2, [(0, 0, "linear"), (10, 100, "linear")], modifiers=[
            a.LimitsModifier(min_y=10, max_y=40, max_x=8)])
        self.assertEqual([curve.evaluate(x) for x in (0, 3, 10)],
                         [10.0, 30.0, 40.0])   # x clamped to 8 -> y 80 -> 40

    def test_wave25_stepped_modifier(self):
        curve = a.FCurve("location", 0, [(0, 0, "linear"), (12, 12, "linear")], modifiers=[
            a.SteppedModifier(step=4)])
        self.assertEqual([curve.evaluate(x) for x in (0, 1, 3.9, 4, 7, 11)],
                         [0.0, 0.0, 0.0, 4.0, 4.0, 8.0])

    def test_wave25_generator_polynomial(self):
        curve = a.FCurve("location", 0, [(0, 100)], modifiers=[
            a.GeneratorModifier((1, 2, 0.5))])       # 1 + 2x + x^2/2
        self.assertEqual([curve.evaluate(x) for x in (0, 2, 4)],
                         [1.0, 7.0, 17.0])
        additive = a.FCurve("location", 0, [(0, 100), (4, 100)], modifiers=[
            a.GeneratorModifier((0, 1), additive=True)])
        self.assertEqual(additive.evaluate(4), 104.0)

    def test_wave25_modifier_stack_order(self):
        gen = lambda: a.GeneratorModifier((0, 1))     # noqa: E731
        cap = lambda: a.LimitsModifier(max_y=5)       # noqa: E731
        capped = a.FCurve("v", 0, [(0, 0), (10, 100)], modifiers=[gen(), cap()])
        replaced = a.FCurve("v", 0, [(0, 0), (10, 100)],
                            modifiers=[cap(), gen()])
        self.assertEqual(capped.evaluate(10), 5.0)    # limits last: caps
        self.assertEqual(replaced.evaluate(10), 10.0)  # generator last: wins
        self.assertEqual(capped.move_modifier(1, -1), 0)   # reorder live
        self.assertEqual(capped.evaluate(10), 10.0)


class TestWave25BakeExport(unittest.TestCase):
    def test_wave25_bake_frames_list(self):
        frames = a.bake_frames(hero_action(), 0, 24, step=12)
        self.assertEqual([f for f, _ in frames], [0.0, 12.0, 24.0])
        self.assertEqual(frames[1][1][("location", 2)], 1.5)
        odd = a.bake_frames(lambda f: {"x": f}, 0, 10, step=4)
        self.assertEqual([f for f, _ in odd], [0.0, 4.0, 8.0, 10.0])

    def test_wave25_sample_many_times(self):
        vals = a.sample_many(hero_action(), [24, 0, 12])
        self.assertEqual([v[("rotation", 2)] for v in vals],
                         [90.0, 0.0, 45.0])           # order preserved

    def test_wave25_frames_iterator(self):
        it = a.iter_frames(lambda f: {"x": f * 2}, 0, 6, step=2)
        self.assertEqual(next(it), (0.0, {"x": 0.0}))  # lazy, one at a time
        self.assertEqual(list(it),
                         [(2.0, {"x": 4.0}), (4.0, {"x": 8.0}),
                          (6.0, {"x": 12.0})])

    def test_wave25_to_clip_conversion(self):
        clip = hero_action().to_clip()
        self.assertEqual(sorted(clip.tracks), ["location[2]", "rotation[2]"])
        self.assertAlmostEqual(clip.sample(12)["location[2]"], 1.5)
        baked = a.bake_to_clip(lambda f: {"x": f}, 0, 10, step=5)
        self.assertEqual(baked.sample(10), {"x[0]": 10.0})
        self.assertEqual(baked.duration, 10.0)

    def test_wave25_bake_constraints(self):
        stack = con.ConstraintStack([
            con.CopyLocation("Hero", offset=(0, 0, 2)),
            con.LimitLocation(z=(0.5, 3.0))])
        state = lambda f: {                            # noqa: E731
            "Hero": {"location": (f, 4, 5), "rotation": (0, 0, 0),
                     "scale": (1, 1, 1), "props": {}},
            "Cam": {"location": (0, 0, 0), "rotation": (0, 0, 0),
                    "scale": (1, 1, 1), "props": {}}}
        baked = a.bake_constraints(stack, state, "Cam", [0, 2, 4])
        self.assertEqual(baked.evaluate(2)[("location", 0)], 2.0)
        self.assertEqual(baked.evaluate(4)[("location", 2)], 3.0)  # capped
        self.assertEqual(baked.evaluate(0)[("location", 1)], 4.0)

    def test_wave25_bake_physics_cache(self):
        cache = {2: {"ball": (2, 0, 1)}, 0: {"ball": (0, 0, 3)},
                 1: {"ball": (1, 0, 2)}}
        baked = a.bake_physics_cache(cache)
        self.assertEqual(baked.frame_range, (0.0, 2.0))   # sorted
        self.assertEqual(baked.evaluate(1)[("ball", 2)], 2.0)
        listed = a.bake_physics_cache([{"x": 0}, {"x": 5}])
        self.assertEqual(listed.evaluate(1), {("x", 0): 5.0})
        with self.assertRaises(ValueError):
            a.bake_physics_cache({})


class TestWave25NLA(unittest.TestCase):
    def test_wave25_inactive_absent(self):
        mix = a.Mixer([
            a.Layer("low", [a.Strip(a.Clip("c", {"x": [(0, 1), (2, 1)]}))]),
            a.Layer("high", [a.Strip(a.Clip("d", {"x": [(0, 9), (2, 9)]}),
                                     start=5)])])
        self.assertEqual(mix.sample(1), {"x": 1.0})
        self.assertEqual(mix.sample(3), {})        # gap: channel absent
        self.assertEqual(mix.sample(6), {"x": 9.0})

    def test_wave25_layer_order(self):
        low = a.Layer("low", [a.Strip(a.Clip("c", {"x": [(0, 1), (2, 1)]}))])
        high = a.Layer("high",
                       [a.Strip(a.Clip("d", {"x": [(0, 9), (2, 9)]}))])
        mix = a.Mixer([low, high])
        self.assertEqual(mix.layer_names, ["low", "high"])
        self.assertEqual(mix.sample(1), {"x": 9.0})   # top wins replace
        self.assertEqual(mix.move_layer("high", -1), 0)
        self.assertEqual(mix.sample(1), {"x": 1.0})   # order flipped result
        with self.assertRaises(ValueError):
            mix.move_layer("nope", 1)


if __name__ == "__main__":
    unittest.main()
