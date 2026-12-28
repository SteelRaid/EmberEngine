"""Wave26 EXTRA: persistent project state + reproducible agent ops.

Extra features, counted separately from breadth/advanced rows.
Run: python3 -m unittest ashen_easy.tests.test_wave26_state (from contrib/)
"""
import copy
import json
import os
import tempfile
import unittest

from ashen_easy.animation import Clip
from ashen_easy.materials import MaterialSpec
from ashen_easy.project_state import (CURRENT_VERSION, OPERATIONS, Project,
                                      ProjectError, canonicalize, migrate,
                                      state_hash)
from ashen_easy.scene_easy import EasyScene


def demo_project():
    p = Project(name="demo", seed=42, settings={"fps": 24, "aspect": "16:9"})
    p.apply("add_object", item={"shape": "sphere", "radius": 0.6,
                                "at": [0, 0, 1], "color": "gold",
                                "name": "Hero"})
    p.apply("add_object", item={"shape": "column", "at": [2, 0, 0],
                                "color": "stone", "name": "Pillar"})
    p.apply("set_lighting", preset="sunset")
    p.apply("set_material", name="hero_mat",
            material={"color": "#ff0000", "roughness": 0.2, "metallic": 0.5})
    p.apply("assign_material", object="Hero", material="hero_mat")
    p.add_keyframe("wave", "arm", 0, 0)
    p.add_keyframe("wave", "arm", 1, 90, "ease_out")
    p.add_keyframe("wave", "pos", 0, (0, 0, 0))
    p.add_keyframe("wave", "pos", 1, (1, 2, 3), "ease_in_out")
    p.apply("set_camera", view="hero", target=[0, 0, 1], distance=8, fov=35)
    p.apply("set_film", move="orbit", seconds=2, fps=12)
    return p


class TestRoundTrip(unittest.TestCase):
    def test_full_state_round_trip(self):
        p = demo_project()
        q = Project.loads(p.dumps())
        self.assertEqual(q.hash(), p.hash())
        self.assertEqual(q.scene.names, ["Hero", "Pillar"])
        self.assertEqual(q.scene.describe()["lighting"], "sunset")
        self.assertEqual(q.clips["wave"].sample(0.5)["pos"], (0.5, 1.0, 1.5))
        self.assertEqual(q.materials["hero_mat"].roughness, 0.2)
        self.assertEqual(q.settings, {"fps": 24, "aspect": "16:9"})
        self.assertEqual(q.seed, 42)
        self.assertTrue(q.verify()["ok"])

    def test_deterministic_bytes(self):
        p, q = demo_project(), demo_project()
        self.assertEqual(p.dumps(), q.dumps())  # no timestamps, sorted keys
        self.assertEqual(Project.loads(p.dumps()).dumps(), p.dumps())

    def test_save_load_file_atomic(self):
        p = demo_project()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "film.ember.json")
            p.save(path)
            self.assertEqual(Project.load(path).hash(), p.hash())
            self.assertEqual(os.listdir(os.path.dirname(path)),
                             ["film.ember.json"])  # no temp left behind

    def test_sun_override_ground_camera_eye(self):
        p = demo_project()
        p.apply("set_lighting", direction=[-1, -0.4, 0.7], power=2.5)
        p.apply("set_ground", color="sand", size=30, shadow_catcher=True)
        p.apply("set_camera", eye=[4, -7, 3], target=[0, 0, 1], fov=35)
        q = Project.loads(p.dumps())
        self.assertEqual(q.hash(), p.hash())
        self.assertTrue(q.scene.describe()["shadow_catcher_ground"])
        self.assertEqual(q.scene.camera_pose()["eye"], [4.0, -7.0, 3.0])
        scene, _cam = q.scene.build()  # restored scene really builds
        self.assertGreater(len(scene.objects), 2)

    def test_no_ground_and_infinite_ground(self):
        p = Project()
        p.apply("set_ground", enabled=False)
        self.assertFalse(Project.loads(p.dumps()).scene.has_ground)
        p.apply("set_ground", color="sage", infinite=True)
        q = Project.loads(p.dumps())
        self.assertTrue(q.scene.ground_infinite)
        self.assertEqual(q.hash(), p.hash())

    def test_constructor_objects(self):
        scene = EasyScene(lighting="studio", ground="sand")
        scene.add("box", name="Crate", material="wood")
        clip = Clip("spin", {"yaw": [(0, 0), (2, 360, "linear")]})
        p = Project(scene=scene, clips={"spin": clip},
                    materials={"m": MaterialSpec("m", "#123456")})
        q = Project.loads(p.dumps())
        self.assertEqual(q.hash(), p.hash())
        self.assertEqual(q.clips["spin"].sample(1)["yaw"], 180.0)


class TestHistoryUndoRedo(unittest.TestCase):
    def test_undo_redo_and_branch_truncation(self):
        p = Project(seed=7)
        p.add_object({"shape": "box", "name": "A"})
        p.add_object({"shape": "sphere", "name": "B"})
        self.assertTrue(p.undo())
        self.assertEqual(p.scene.names, ["A"])
        self.assertTrue(p.can_redo)
        p.add_object({"shape": "cone", "name": "C"})  # truncates redo (B)
        self.assertFalse(p.can_redo)
        self.assertEqual(p.scene.names, ["A", "C"])
        self.assertTrue(p.undo() and p.undo())
        self.assertFalse(p.undo())
        self.assertTrue(p.redo() and p.redo())
        self.assertFalse(p.redo())
        self.assertEqual(p.scene.names, ["A", "C"])
        self.assertTrue(p.verify()["ok"])

    def test_undo_survives_save_load(self):
        p = demo_project()
        p.undo()
        q = Project.loads(p.dumps())
        self.assertTrue(q.can_redo)
        self.assertTrue(q.redo())
        self.assertEqual(q.hash(), demo_project().hash())

    def test_direct_mutation_becomes_checkpoint(self):
        p = demo_project()
        p.scene.add("cone", name="Direct")
        p.settings["note"] = "edited by hand"
        entry = p.checkpoint("manual tweak")
        self.assertEqual(entry["op"], "checkpoint")
        self.assertTrue(p.verify()["ok"])
        self.assertTrue(p.undo())
        self.assertNotIn("Direct", p.scene.names)

    def test_failed_operation_is_atomic(self):
        p = demo_project()
        before = p.hash()
        with self.assertRaises(Exception):
            p.apply("delete_object", name="Nope")
        with self.assertRaises(Exception):
            p.apply("add_object", item={"shape": "sphere", "radius": -1})
        self.assertEqual(p.hash(), before)
        self.assertEqual(p.history_info()["operations"], 11)

    def test_history_limit_compacts(self):
        p = Project(history_limit=3)
        for i in range(6):
            p.set_setting("i", i)
        info = p.history_info()
        self.assertEqual(info["operations"], 3)
        self.assertEqual(p.settings["i"], 5)
        self.assertTrue(p.verify()["ok"])
        self.assertTrue(p.undo() and p.undo() and p.undo())
        self.assertFalse(p.undo())
        self.assertEqual(p.settings["i"], 2)


class TestReplayDeterminism(unittest.TestCase):
    def test_replay_from_initial_and_log(self):
        p = demo_project()
        p.apply("scatter_objects",
                item={"shape": "box", "size": [0.3, 0.3, 0.3],
                      "color": "sage"}, count=6)
        replayed = Project.replay(p.to_dict()["history"]["initial"],
                                  p.operation_log())
        self.assertEqual(replayed.hash(), p.hash())

    def test_scatter_seed_reproducible_across_projects(self):
        def scatter(seed):
            p = Project(seed=seed)
            p.apply("scatter_objects", item={"shape": "box"}, count=8)
            return p.hash()
        self.assertEqual(scatter(42), scatter(42))
        self.assertNotEqual(scatter(42), scatter(43))

    def test_tampered_log_rejected(self):
        p = demo_project()
        ops = p.operation_log()
        ops[0]["args"]["item"]["radius"] = 9.9
        with self.assertRaises(ProjectError):
            Project.replay(p.to_dict()["history"]["initial"], ops)

    def test_derived_rng_stable(self):
        a, b = Project(seed="film-1"), Project(seed="film-1")
        self.assertEqual([a.rng("x").random() for _ in range(3)],
                         [b.rng("x").random() for _ in range(3)])
        self.assertNotEqual(a.derived_seed("x", 1), a.derived_seed("y", 1))

    def test_operation_log_jsonl(self):
        p = demo_project()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ops.jsonl")
            p.save_operation_log(path)
            with open(path) as fh:
                lines = fh.read().strip().split("\n")
        self.assertEqual(len(lines), 11)
        self.assertEqual(json.loads(lines[0])["op"], "add_object")


class TestOperations(unittest.TestCase):
    def test_all_operations_dispatch(self):
        p = Project(seed=3)
        p.apply("add_object", item={"shape": "box", "name": "A",
                                    "at": [0, 0, 0]})
        p.apply("duplicate_object", name="A", new_name="B",
                at_offset=[2, 0, 0])
        p.apply("move_object", name="B", at=[3, 1, 0])
        p.apply("rotate_object", name="B", rotate=[0, 0, 45])
        p.apply("scale_object", name="B", scale=2)
        spec = p.state["scene"]["items"][1]["spec"]
        self.assertEqual((spec["at"], spec["rotate"], spec["scale"]),
                         ([3, 1, 0], [0, 0, 45], 2))
        p.apply("set_clip", clip={"name": "c", "duration": 4, "tracks": {
            "x": {"keys": [{"time": 0, "value": 0},
                           {"time": 4, "value": 8}]}}})
        self.assertEqual(p.clips["c"].duration, 4)
        p.apply("delete_keyframe", clip="c", track="x", time=4)
        p.apply("delete_clip", name="c")
        p.apply("set_material", name="m", material={"color": "#00ff00"})
        p.apply("assign_material", object="A", material="m")
        p.apply("delete_material", name="m")
        p.apply("set_setting", key="k", value=[1, 2])
        p.apply("delete_setting", key="k")
        p.apply("set_seed", seed=99)
        p.apply("rename_project", name="renamed")
        p.apply("delete_object", name="B")
        p.apply("clear_objects")
        self.assertEqual((p.name, p.seed, p.scene.names), ("renamed", 99, []))
        self.assertTrue(p.verify()["ok"])
        used = {e["op"] for e in p.operation_log()}
        self.assertTrue(used <= set(OPERATIONS))

    def test_unknown_operation_and_bad_data(self):
        p = Project()
        with self.assertRaises(ProjectError):
            p.apply("explode")
        with self.assertRaises(ProjectError):
            p.set_setting("bad", {"a", "set"})
        with self.assertRaises(ProjectError):
            canonicalize({"x": float("nan")})
        with self.assertRaises(ProjectError):
            Project(seed=1.5)


class TestMigrationAndIntegrity(unittest.TestCase):
    def test_v0_golden_spec(self):
        spec = {"lighting": "sunset", "items": [
            {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1],
             "color": "gold", "name": "Hero"}]}
        p = Project.from_dict(spec)
        self.assertEqual(p.scene.names, ["Hero"])
        self.assertEqual(p.to_dict()["version"], CURRENT_VERSION)

    def test_v1_migration(self):
        v1 = {"version": 1, "name": "old", "seed": 5, "lighting": "noon",
              "items": [{"shape": "box", "name": "A"}],
              "materials": {"m": {"color": "#123456", "roughness": 0.3}},
              "clips": {"wave": {"arm": [[0, 0], [1, 90, "ease_out"]]}},
              "settings": {"fps": 12}}
        p = Project.from_dict(v1)
        self.assertEqual(p.clips["wave"].sample(1)["arm"], 90)
        self.assertEqual(p.materials["m"].roughness, 0.3)
        self.assertEqual(p.settings["fps"], 12)
        p.add_object({"shape": "cone", "name": "B"})  # history continues
        self.assertTrue(p.verify()["ok"])

    def test_v2_migration(self):
        state = demo_project().state
        v2 = {"format": "ember-project", "version": 2, "state": state}
        p = Project.from_dict(v2)
        self.assertEqual(p.hash(), state_hash(state))
        self.assertFalse(p.can_undo)

    def test_future_version_and_corruption_rejected(self):
        data = demo_project().to_dict()
        future = copy.deepcopy(data)
        future["version"] = CURRENT_VERSION + 1
        with self.assertRaises(ProjectError):
            Project.from_dict(future)
        corrupt = copy.deepcopy(data)
        corrupt["state"]["settings"]["fps"] = 999  # checksum now stale
        with self.assertRaises(ProjectError):
            Project.from_dict(corrupt)
        broken = copy.deepcopy(data)
        broken["history"]["ops"] = broken["history"]["ops"][:-1]
        broken["checksum"] = state_hash(
            {k: broken[k] for k in ("format", "version", "state", "history")})
        with self.assertRaises(ProjectError):
            Project.from_dict(broken)
        with self.assertRaises(ProjectError):
            Project.loads("{not json")
        self.assertEqual(migrate(data)["version"], CURRENT_VERSION)


if __name__ == "__main__":
    unittest.main()
