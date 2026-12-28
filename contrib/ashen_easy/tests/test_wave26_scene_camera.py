"""Wave26 AREA 1 Scene&Objects + 2 Camera: the 34 frozen rows left
after reconstructing PASS (checklist 29 + wave20 12 + wave21 16 +
wave22 3 + wave23 12 + wave25 scene6/shot-framing6/cheat+preview2
= 86/120 in areas 1-2). One named test per row."""
import json
import math
import unittest

from ashen_easy.animation import (CameraPose, FollowConstraint,
                                  LookAtConstraint, Shot, apply_constraints,
                                  dolly, orbit)
from ashen_easy.examples_easy import (check_examples, describe_example,
                                      example_scene, example_spec,
                                      example_spec_json,
                                      load_example_spec_json)
from ashen_easy.scene_easy import VIEW_PRESETS, EasyScene, make_camera
from ashen_easy.timeline import Timeline


def built(shape, **kw):
    sc = EasyScene(ground=None)
    h = sc.add(shape, **kw)
    scene, _cam = sc.build()
    return h, scene.objects[0]


def extent(obj):
    pos = obj.mesh.positions
    return [float(pos[:, i].max() - pos[:, i].min()) for i in range(3)]


class TestWave26Scene(unittest.TestCase):
    def test_wave26_box_and_cube(self):
        h, o = built("box", size=(2, 3, 4))
        self.assertEqual((h, extent(o)), (4.0, [2.0, 3.0, 4.0]))
        h, o = built("cube", size=2)
        self.assertEqual((h, extent(o)), (2.0, [2.0, 2.0, 2.0]))

    def test_wave26_cylinder_and_cone(self):
        for shape in ("cylinder", "cone"):
            h, o = built(shape, radius=1, height=3)
            self.assertEqual(h, 3.0)
            self.assertAlmostEqual(extent(o)[0], 2.0, places=5)
            self.assertAlmostEqual(extent(o)[2], 3.0, places=5)
        # cone tapers: top ring narrower than cylinder top ring
        _h, cone = built("cone", radius=1, height=3)
        top = cone.mesh.positions[cone.mesh.positions[:, 2] > 2.9]
        self.assertLess(float(abs(top[:, 0]).max()), 0.2)

    def test_wave26_sphere_and_ball(self):
        for shape in ("sphere", "ball"):
            h, o = built(shape, radius=1.5)
            self.assertEqual(h, 3.0)
            for e in extent(o):
                self.assertAlmostEqual(e, 3.0, places=4)

    def test_wave26_scale_xyz(self):
        sc = EasyScene(ground=None)
        h = sc.add("box", size=(1, 1, 1), scale=(2, 3, 4), at=(1, 2, 0))
        scene, _ = sc.build()
        self.assertEqual(h, 4.0)
        diag = [float(scene.objects[0].transform[i][i]) for i in range(3)]
        self.assertEqual(diag, [2.0, 3.0, 4.0])
        self.assertEqual(sc.spec()["items"][0]["scale"], [2.0, 3.0, 4.0])

    def test_wave26_bounds_report(self):
        sc = EasyScene(ground=None).box(size=(2, 2, 2), at=(-3, 0, 0))
        sc.sphere(radius=1, at=(3, 1, 0))
        rep = sc.bounds_report()
        self.assertEqual(rep["objects"], 2)
        self.assertEqual(rep["bounds"]["min"], [-4.0, -1.0, 0.0])
        self.assertEqual(rep["bounds"]["max"], [4.0, 2.0, 2.0])
        self.assertEqual(rep["size"], [8.0, 3.0, 2.0])
        self.assertEqual([p["name"] for p in rep["per_object"]],
                         ["box", "sphere"])
        self.assertIsNone(EasyScene(ground=None).bounds_report()["bounds"])

    def test_wave26_ground_color(self):
        sc = EasyScene()
        sc.ground("terracotta")
        scene, _ = sc.build()
        self.assertEqual(sc.describe()["ground_color"], "terracotta")
        self.assertEqual(scene.objects[0].material.color, "#bc552c")
        sc.ground("teal")
        scene2, _ = sc.build()
        self.assertNotEqual(scene2.objects[0].material.color, "#bc552c")

    def test_wave26_ground_material(self):
        sc = EasyScene()
        sc.ground("stone", material="glossy")
        scene, _ = sc.build()
        self.assertEqual(sc.describe()["ground_material"], "glossy")
        self.assertAlmostEqual(scene.objects[0].material.roughness, 0.15)
        sc.ground("stone", material="matte")
        scene2, _ = sc.build()
        self.assertGreater(scene2.objects[0].material.roughness, 0.15)

    def test_wave26_infinite_ground_horizon(self):
        sc = EasyScene().infinite_ground("sand")
        d = sc.describe()
        self.assertTrue(d["ground_infinite"])
        self.assertEqual(d["ground_size"], 2000.0)
        self.assertEqual(d["horizon_distance"], 1000.0)
        scene, _ = sc.build()
        self.assertAlmostEqual(extent(scene.objects[0])[0], 2000.0, places=3)
        self.assertEqual(float(scene.objects[0].position[2]), -0.2)
        self.assertTrue(sc.spec()["ground_infinite"])
        self.assertFalse(EasyScene().describe()["ground_infinite"])

    def _example(self, name):
        info = describe_example(name)
        scene, cam = example_scene(name).build()
        self.assertEqual(info["name"], name)
        self.assertGreater(info["objects"], 0)
        self.assertEqual(len(scene.objects), info["mesh_parts"])
        self.assertGreater(math.dist(cam.eye, cam.target), 0.5)
        return info

    def test_wave26_map_short_example(self):
        info = self._example("map_short")
        self.assertEqual(info["render"]["width"], 1080)
        self.assertLess(info["render"]["width"], info["render"]["height"])

    def test_wave26_film_shot_example(self):
        info = self._example("film_shot")
        self.assertEqual(info["camera"], "low")

    def test_wave26_product_example(self):
        info = self._example("product")
        self.assertEqual(info["lighting"], "studio")

    def test_wave26_city_example(self):
        info = self._example("city")
        self.assertGreaterEqual(info["objects"], 20)

    def test_wave26_example_spec_json(self):
        text = example_spec_json("city")
        self.assertEqual(json.loads(text), example_spec("city"))
        loaded = load_example_spec_json(text)
        self.assertEqual(loaded.describe()["objects"],
                         describe_example("city")["objects"])
        self.assertEqual(loaded.describe()["labels"],
                         describe_example("city")["labels"])
        with self.assertRaises(Exception):
            load_example_spec_json("{not json")

    def test_wave26_check_all_examples(self):
        report = check_examples()
        self.assertTrue(report["ok"], report)
        self.assertEqual(sorted(report["examples"]),
                         ["city", "film_shot", "map_short", "product"])
        for r in report["examples"].values():
            self.assertTrue(all(r["checks"].values()), r)


class TestWave26Camera(unittest.TestCase):
    def test_wave26_look_at_target(self):
        cam = make_camera("hero", target=(1, 2, 3))
        self.assertEqual(tuple(cam.target), (1.0, 2.0, 3.0))
        sc = EasyScene().look_at((0, 0, 2))
        self.assertEqual(sc.camera_pose()["target"], [0.0, 0.0, 2.0])
        _scene, built_cam = sc.build()
        self.assertEqual(tuple(built_cam.target), (0.0, 0.0, 2.0))

    def test_wave26_custom_eye_override(self):
        cam = make_camera("top", eye=(4, -7, 3), target=(0, 0, 0.5))
        self.assertEqual(tuple(cam.eye), (4.0, -7.0, 3.0))
        sc = EasyScene().camera(eye=(5, -5, 2), target=(0, 0, 1))
        self.assertEqual(sc.camera_pose()["eye"], [5.0, -5.0, 2.0])
        self.assertEqual(sc.spec()["camera"]["eye"], [5, -5, 2])

    def test_wave26_default_hero_view(self):
        pose = EasyScene().camera_pose()
        self.assertEqual(pose["view"], "hero")
        self.assertEqual(pose["fov"], 40.0)
        self.assertEqual(pose["eye"],
                         [float(v) for v in make_camera("hero").eye])

    def test_wave26_hero_view(self):
        cam = make_camera("hero", distance=9)
        self.assertEqual(cam.fov, VIEW_PRESETS["hero"]["fov"])
        self.assertAlmostEqual(math.dist(cam.eye, cam.target), 9.0, places=6)
        self.assertGreater(cam.eye[0], 0)   # three-quarter, not front
        self.assertLess(cam.eye[1], 0)
        self.assertGreater(cam.eye[2], cam.target[2])

    def test_wave26_camera_views_differ(self):
        eyes = {name: tuple(round(v, 3) for v in make_camera(name).eye)
                for name in VIEW_PRESETS}
        self.assertEqual(len(set(eyes.values())), len(eyes), eyes)

    def test_wave26_portrait_map_view(self):
        cam = make_camera("portrait_map", target=(0, 0, 0), distance=10)
        self.assertEqual(VIEW_PRESETS["portrait"]["aspect"], "9:16")
        self.assertEqual(cam.eye[0], 0.0)            # north-up: no x offset
        self.assertLess(cam.eye[1], 0)               # eye south of target
        self.assertGreater(cam.eye[2], 9.0)          # mostly overhead
        self.assertEqual(cam.fov, 38)

    def test_wave26_low_dramatic_wide(self):
        cam = make_camera("low_dramatic_wide", target=(0, 0, 0.7),
                          distance=9)
        hero = make_camera("hero", target=(0, 0, 0.7), distance=9)
        self.assertEqual(cam.fov, 55)                # wide
        self.assertLess(cam.eye[2], hero.eye[2])     # low
        self.assertLess(cam.eye[2], 1.5)

    def test_wave26_orbit_path(self):
        path = orbit((0, 0, 1), radius=10, azimuth=(0, 90), elevation=0,
                     duration=4, easing="linear")
        a, b = path.sample(0), path.sample(4)
        self.assertAlmostEqual(a.eye[0], 10.0, places=6)
        self.assertAlmostEqual(b.eye[1], 10.0, places=6)
        for t in (0, 1, 2, 3, 4):
            self.assertAlmostEqual(path.sample(t).distance, 10.0, places=6)

    def test_wave26_dolly_path(self):
        path = dolly((0, 0, 1), distance=(12, 6), duration=4,
                     easing="linear", fov=40)
        dists = [path.sample(t).distance for t in (0, 2, 4)]
        self.assertEqual([round(d, 6) for d in dists], [12.0, 9.0, 6.0])
        self.assertTrue(all(path.sample(t).fov == 40 for t in (0, 2, 4)))
        back = dolly((0, 0, 1), eye_start=(0, -6, 1), eye_end=(0, -12, 1),
                     duration=2, easing="linear")
        self.assertAlmostEqual(back.sample(2).distance, 12.0, places=6)
        with self.assertRaises(ValueError):
            dolly((0, 0, 0), distance=(0, 6))

    def test_wave26_path_sample_frames(self):
        path = orbit((0, 0, 1), radius=8, duration=2, easing="linear")
        frames = path.sample_frames(fps=24)
        self.assertEqual(len(frames), 49)
        self.assertEqual(frames[0][:2], (0, 0.0))
        self.assertEqual(frames[-1][0], 48)
        self.assertAlmostEqual(frames[-1][1], 2.0)
        self.assertIsInstance(frames[24][2], CameraPose)

    def test_wave26_look_at_constraint(self):
        pose = CameraPose((0, -10, 2), (5, 5, 5), 40)
        out = LookAtConstraint((0, 0, 1)).apply(pose)
        self.assertEqual(out.eye, pose.eye)
        self.assertEqual(out.target, (0.0, 0.0, 1.0))

    def test_wave26_follow_constraint(self):
        pose = CameraPose((0, -10, 2), (0, 0, 1), 40)
        out = FollowConstraint((10, 0, 0), offset=(0, -6, 2)).apply(pose)
        self.assertEqual(out.eye, (10.0, -6.0, 2.0))
        self.assertEqual(out.target, (10.0, 0.0, 0.0))

    def test_wave26_influence_weight(self):
        pose = CameraPose((0, -10, 2), (0, 0, 0), 40)
        half = LookAtConstraint((0, 0, 2), influence=0.5).apply(pose)
        self.assertEqual(half.target, (0.0, 0.0, 1.0))
        none = LookAtConstraint((0, 0, 2), influence=0.0).apply(pose)
        self.assertEqual(none.target, pose.target)
        with self.assertRaises(ValueError):
            LookAtConstraint((0, 0, 2), influence=1.5)

    def test_wave26_constraint_stack_order(self):
        pose = CameraPose((0, -10, 2), (0, 0, 0), 40)
        follow = FollowConstraint((10, 0, 0), offset=(0, -6, 2))
        look = LookAtConstraint((10, 0, 3))
        a = apply_constraints(pose, [follow, look])
        b = apply_constraints(pose, [look, follow])
        self.assertEqual(a.target, (10.0, 0.0, 3.0))  # look last wins aim
        self.assertEqual(b.target, (10.0, 0.0, 0.0))  # follow last re-aims
        self.assertEqual(a.eye, b.eye)

    def test_wave26_moving_target_track(self):
        moving = lambda t: (t * 2.0, 0.0, 1.0)  # noqa: E731
        shot = Shot(camera=orbit((0, 0, 1), radius=9, duration=4,
                                 easing="linear"),
                    constraints=[LookAtConstraint(moving)])
        self.assertEqual(shot.sample(0).target, (0.0, 0.0, 1.0))
        self.assertEqual(shot.sample(2).target, (4.0, 0.0, 1.0))
        self.assertEqual(shot.sample(4).target, (8.0, 0.0, 1.0))

    def test_wave26_aim_offset(self):
        pose = CameraPose((0, -10, 2), (0, 0, 0), 40)
        out = LookAtConstraint((1, 0, 0), offset=(0, 0, 1.6)).apply(pose)
        self.assertEqual(out.target, (1.0, 0.0, 1.6))
        follow = FollowConstraint((0, 0, 0), offset=(0, -6, 2),
                                  aim_offset=(0, 0, 1.6)).apply(pose)
        self.assertEqual(follow.target, (0.0, 0.0, 1.6))

    def _timeline(self):
        t = Timeline(fps=24)
        t.add_camera("Wide", eye=(6, -9, 4), target=(0, 0, 1), fov=40)
        t.add_camera("Close", eye=(2, -3, 1.5), target=(0, 0, 1), fov=32)
        t.scene("shot1", seconds=2, name="a")
        t.scene("shot2", seconds=2, name="b")
        return t

    def test_wave26_multiple_cameras(self):
        t = self._timeline()
        self.assertEqual(sorted(t.cameras), ["Close", "Wide"])
        self.assertEqual(t.cameras["Close"]["fov"], 32.0)
        with self.assertRaises(Exception):
            t.add_camera("Wide")
        restored = Timeline.from_dict(t.to_dict())
        self.assertEqual(sorted(restored.cameras), ["Close", "Wide"])

    def test_wave26_camera_switch_at_marker(self):
        t = self._timeline()
        t.marker("Cut", at_seconds=2)
        t.bind_camera("Cut", "Close")
        self.assertIsNone(t.camera_at(0))
        self.assertEqual(t.camera_at(47), None)
        self.assertEqual(t.camera_at(48), "Close")
        self.assertEqual(t.resolve_camera(60), "Close")

    def test_wave26_active_camera_select(self):
        t = self._timeline()
        self.assertEqual(t.active_camera, "Wide")  # first added
        t.set_active_camera("Close")
        self.assertEqual(t.active_camera, "Close")
        self.assertEqual(t.resolve_camera(0), "Close")
        with self.assertRaises(Exception):
            t.set_active_camera("Nope")
        self.assertEqual(Timeline.from_dict(t.to_dict()).active_camera,
                         "Close")

    def test_wave26_camera_per_strip(self):
        t = self._timeline()
        t.set_strip_camera("a", "Wide")
        t.set_strip_camera("b", "Close")
        self.assertEqual(t.camera_for_strip("a"), "Wide")
        self.assertEqual(t.resolve_camera(0), "Wide")
        self.assertEqual(t.resolve_camera(60), "Close")
        restored = Timeline.from_dict(t.to_dict())
        self.assertEqual(restored.camera_for_strip("b"), "Close")
        self.assertEqual(restored.resolve_camera(60), "Close")


if __name__ == "__main__":
    unittest.main()
