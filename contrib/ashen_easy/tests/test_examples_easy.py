"""Tests for contrib/ashen_easy/examples_easy.py. Run from the repo root:

    python -m unittest discover -s contrib/ashen_easy/tests -v
    # or: python contrib/ashen_easy/tests/test_examples_easy.py

No GPU/renderer needed: examples are verified by building the real
Scene/Camera and by describe()/check(), never by rendering.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy import EasyError, EasyScene, make_scene  # noqa: E402
from ashen_easy.examples_easy import (  # noqa: E402
    EXAMPLE_NAMES, build_example, check_example, check_examples,
    city_scene, describe_example, describe_examples, example_scene,
    example_spec, film_shot_scene, list_examples, map_short_scene,
    product_scene,
)

EXPECTED = ["map_short", "film_shot", "product", "city"]


def labels(name):
    return [item["name"] for item in example_spec(name)["items"]]


class TestRegistry(unittest.TestCase):
    def test_four_examples_in_order(self):
        self.assertEqual(list_examples(), EXPECTED)
        self.assertEqual(list(EXAMPLE_NAMES), EXPECTED)

    def test_aliases_and_case_insensitive(self):
        self.assertEqual(example_spec("map")["name"], "map_short")
        self.assertEqual(example_spec("Map-Short")["name"], "map_short")
        self.assertEqual(example_spec("FILM")["name"], "film_shot")
        self.assertEqual(example_spec("product shot")["name"], "product")
        self.assertEqual(example_spec("cityscape")["name"], "city")

    def test_unknown_example_suggests_fix(self):
        with self.assertRaises(EasyError) as ctx:
            example_spec("ctiy")
        msg = str(ctx.exception)
        self.assertIn("Unknown example", msg)
        self.assertIn("city", msg)
        self.assertIn("map_short", msg)
        with self.assertRaises(EasyError):
            check_example("castle")

    def test_named_scene_functions(self):
        for fn, name in ((map_short_scene, "map_short"),
                         (film_shot_scene, "film_shot"),
                         (product_scene, "product"),
                         (city_scene, "city")):
            with self.subTest(example=name):
                shot = fn()
                self.assertIsInstance(shot, EasyScene)
                self.assertEqual(shot.describe()["objects"],
                                 len(example_spec(name)["items"]))


class TestSpecsArePlainDicts(unittest.TestCase):
    def test_spec_shape_and_json_serialisable(self):
        for name in EXPECTED:
            with self.subTest(example=name):
                spec = example_spec(name)
                self.assertEqual(spec["name"], name)
                for key in ("title", "purpose", "render", "scene", "items"):
                    self.assertIn(key, spec)
                # Plain data only: a spec must survive a JSON round trip
                # unchanged, so it can be saved/shared/edited as a file.
                self.assertEqual(json.loads(json.dumps(spec)), spec)
                for item in spec["items"]:
                    self.assertIsInstance(item, dict)
                    self.assertIn("shape", item)
                    self.assertIn("name", item)

    def test_spec_is_a_fresh_copy(self):
        spec = example_spec("city")
        spec["items"][0]["name"] = "mutated"
        spec["scene"]["lighting"] = "sunset"
        spec["items"].clear()
        fresh = example_spec("city")
        self.assertNotEqual(fresh["items"][0]["name"], "mutated")
        self.assertEqual(fresh["scene"]["lighting"], "morning")
        self.assertGreater(len(fresh["items"]), 0)

    def test_names_unique_and_centres_on_ground(self):
        for name in EXPECTED:
            with self.subTest(example=name):
                spec = example_spec(name)
                names = labels(name)
                self.assertEqual(len(set(names)), len(names))
                half = spec["scene"]["ground_size"] / 2
                for item in spec["items"]:
                    x, y, _z = item.get("at", (0, 0, 0))
                    self.assertLessEqual(abs(x), half, item["name"])
                    self.assertLessEqual(abs(y), half, item["name"])

    def test_spec_feeds_make_scene_directly(self):
        # The dicts are the easy API: no example-only magic needed.
        for name in EXPECTED:
            with self.subTest(example=name):
                spec = example_spec(name)
                scene, camera = make_scene(spec["items"], **spec["scene"])
                self.assertEqual(type(scene).__name__, "Scene")
                self.assertEqual(type(camera).__name__, "Camera")


class TestBuildDescribeCheck(unittest.TestCase):
    def test_every_example_builds_real_scene(self):
        for name in EXPECTED:
            with self.subTest(example=name):
                scene, camera = build_example(name)
                self.assertEqual(type(scene).__name__, "Scene")
                self.assertEqual(type(camera).__name__, "Camera")
                # ground + at least one mesh part per item
                self.assertGreater(len(scene.objects),
                                   len(example_spec(name)["items"]))
                self.assertFalse(scene.objects[0].casts_shadow)  # ground

    def test_builds_are_independent(self):
        scene_a, _ = build_example("product")
        scene_b, _ = build_example("product")
        self.assertIsNot(scene_a, scene_b)
        self.assertEqual(len(scene_a.objects), len(scene_b.objects))

    def test_describe_matches_spec(self):
        for name in EXPECTED:
            with self.subTest(example=name):
                spec, info = example_spec(name), describe_example(name)
                self.assertEqual(info["name"], name)
                self.assertEqual(info["objects"], len(spec["items"]))
                self.assertEqual(info["labels"], labels(name))
                self.assertTrue(info["ground"])
                self.assertEqual(info["lighting"], spec["scene"]["lighting"])
                self.assertEqual(info["camera"], spec["scene"]["camera"])
                self.assertEqual(info["render"], spec["render"])
                self.assertEqual(sum(info["shapes"].values()),
                                 len(spec["items"]))
                self.assertGreater(info["approx_top_z"], 0)
                json.dumps(info)  # describe output is plain data too

    def test_describe_examples_covers_all(self):
        all_info = describe_examples()
        self.assertEqual(list(all_info), EXPECTED)
        self.assertTrue(all(d["objects"] > 0 for d in all_info.values()))

    def test_check_example_ok_for_all(self):
        for name in EXPECTED:
            with self.subTest(example=name):
                report = check_example(name)
                self.assertTrue(report["ok"], report["issues"])
                self.assertEqual(report["issues"], [])
                self.assertTrue(all(report["checks"].values()),
                                report["checks"])
                self.assertEqual(report["objects"],
                                 len(example_spec(name)["items"]))
                scene, _ = build_example(name)
                self.assertEqual(report["mesh_parts"], len(scene.objects))

    def test_check_examples_aggregate(self):
        report = check_examples()
        self.assertTrue(report["ok"])
        self.assertEqual(list(report["examples"]), EXPECTED)

    def test_example_scene_is_extendable(self):
        # Returned EasyScene is live: users can add their own dicts.
        shot = example_scene("product")
        before = len(shot)
        shot.add_item({"shape": "sphere", "radius": 0.3,
                       "at": [0, -2.2, 0], "color": "red", "name": "extra"})
        self.assertEqual(len(shot), before + 1)
        self.assertEqual(shot.describe()["labels"][-1], "extra")


class TestSceneSignatures(unittest.TestCase):
    """Each example is the scene its name promises, not a generic pile."""

    def test_map_short_is_portrait_top_down_route(self):
        spec, info = example_spec("map_short"), describe_example("map_short")
        self.assertEqual((spec["render"]["width"], spec["render"]["height"]),
                         (1080, 1920))  # 9:16 Short
        self.assertEqual(info["camera"], "top")
        names = labels("map_short")
        for needle in ("map_board", "highlight_land", "river_north",
                       "start_pin_head", "destination_pin_head",
                       "compass_ring"):
            self.assertIn(needle, names)
        route = [n for n in names if n.startswith("route_dot_")]
        self.assertGreaterEqual(len(route), 5)
        # Board is taller (Y) than wide (X) to fill a portrait frame.
        board = next(i for i in spec["items"] if i["name"] == "map_board")
        self.assertGreater(board["size"][1], board["size"][0])

    def test_film_shot_is_low_dramatic_wide(self):
        spec, info = example_spec("film_shot"), describe_example("film_shot")
        self.assertGreater(spec["render"]["width"], spec["render"]["height"])
        self.assertEqual(info["lighting"], "dramatic")
        self.assertEqual(info["camera"], "low")
        names = labels("film_shot")
        for needle in ("hero_orb", "hero_plinth", "foreground_lintel",
                       "obelisk_west", "obelisk_east", "sun_disc"):
            self.assertIn(needle, names)
        columns = [n for n in names if n.startswith("foreground_column_")]
        self.assertEqual(len(columns), 4)
        # Columns are 3 mesh parts each, so parts >> objects.
        self.assertGreater(info["mesh_parts"], info["objects"] + 5)

    def test_product_is_studio_close_hero(self):
        info = describe_example("product")
        self.assertEqual(info["lighting"], "studio")
        self.assertEqual(info["camera"], "close")
        names = labels("product")
        for needle in ("pedestal", "hero_ring", "hero_gem", "backdrop"):
            self.assertIn(needle, names)
        # Hero ring stands upright (rotated), not lying flat.
        ring = next(i for i in example_spec("product")["items"]
                    if i["name"] == "hero_ring")
        self.assertEqual(ring["rotate"], [90, 0, 0])
        self.assertEqual(ring["material"], "copper")

    def test_city_has_buildings_roads_park_tower(self):
        info = describe_example("city")
        names = labels("city")
        buildings = [n for n in names
                     if n.startswith("building_") and "_roof" not in n
                     and "_antenna" not in n]
        self.assertGreaterEqual(len(buildings), 10)
        trees = [n for n in names if n.startswith("tree_canopy_")]
        self.assertGreaterEqual(len(trees), 5)
        for needle in ("road_east_west", "road_north_south", "park_lawn",
                       "park_fountain_basin", "landmark_tower",
                       "landmark_beacon"):
            self.assertIn(needle, names)
        # Tower is the tallest thing in the city.
        self.assertGreater(info["approx_top_z"], 10)
        # Deterministic: same spec on every call (no randomness).
        self.assertEqual(example_spec("city"), example_spec("city"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
