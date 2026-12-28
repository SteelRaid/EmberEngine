"""Wave26 AI SIM/TWIN: prompt->physics params + digital twin sync.
Run: python3 -m pytest tests/test_wave26_twin.py
"""
import json
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_twin import (DigitalTwin, apply_prompt_to_world, build_world,
                     diff_states, parse_prompt, simulate,
                     temperature_colour)
from physics import World
from scene_easy import EasyScene


class TestPromptToPhysics(unittest.TestCase):
    def test_planet_gravity_and_material(self):
        p = parse_prompt("very bouncy rubber ball dropped from 5 metres "
                         "on the moon")
        self.assertEqual(p.gravity, (0.0, 0.0, -1.62))
        self.assertEqual(p.bodies[0].bounciness, 0.95)
        self.assertEqual(p.bodies[0].drop_height, 5.0)
        self.assertEqual(p.confidence, 1.0)
        self.assertTrue(any("moon" in t["effect"] for t in p.trace))

    def test_explicit_numbers_win_over_planet(self):
        p = parse_prompt("steel crate on mars, gravity 3.5, wind 12 m/s "
                         "from the west")
        self.assertEqual(p.gravity[2], -3.5)
        self.assertEqual(p.wind, (12.0, 0.0, 0.0))  # from west -> +x
        self.assertEqual(p.bodies[0].mass, 12.0)

    def test_zero_g_no_bounce_underwater_slowmo(self):
        self.assertEqual(parse_prompt("ball in space").gravity, (0, 0, 0))
        self.assertEqual(parse_prompt("no bounce brick").bodies[0].bounciness,
                         0.02)
        uw = parse_prompt("ball underwater")
        self.assertAlmostEqual(uw.gravity[2], -9.81 * 0.35)
        self.assertGreater(uw.bodies[0].drag, 1.0)
        self.assertEqual(parse_prompt("ball in slow motion").timescale, 0.25)

    def test_count_and_launch_velocity(self):
        p = parse_prompt("five steel crates")
        self.assertEqual(p.bodies[0].count, 5)
        world, _ = build_world(p)
        self.assertEqual(len(world.bodies), 5)
        p = parse_prompt("ball thrown upward at 8 m/s")
        self.assertEqual(p.bodies[0].velocity, (0.0, 0.0, 8.0))

    def test_unparsed_words_lower_confidence_no_invention(self):
        p = parse_prompt("quantum banana smoothie")
        self.assertEqual(p.bodies, [])
        self.assertEqual(p.confidence, 0.0)
        self.assertIn("banana", p.unparsed)

    def test_moon_falls_slower_than_earth(self):
        moon = simulate("rubber ball dropped from 5 metres on the moon",
                        seconds=3)["metrics"]["ball"]
        earth = simulate("rubber ball dropped from 5 metres",
                         seconds=3)["metrics"]["ball"]
        self.assertGreater(moon["first_impact_t"], earth["first_impact_t"] * 2)
        # analytic: sqrt(2h/g) earth 1.01s (minus radius), moon 2.48s
        self.assertAlmostEqual(earth["first_impact_t"], 0.98, delta=0.05)

    def test_bouncy_bounces_more_and_wind_drifts_feather(self):
        bouncy = simulate("very bouncy rubber ball dropped from 4 metres",
                          seconds=4)["metrics"]["ball"]
        dead = simulate("no bounce brick dropped from 4 metres",
                        seconds=4)["metrics"]["brick"]
        self.assertGreater(bouncy["bounces"], dead["bounces"])
        feather = simulate("feather dropped from 4 metres, strong wind "
                           "from the west", seconds=3)["metrics"]["feather"]
        steel = simulate("steel ball dropped from 4 metres, strong wind "
                         "from the west", seconds=3)["metrics"]["ball"]
        self.assertGreater(feather["drift_x"], steel["drift_x"] * 5)

    def test_relative_tweak_applies_to_live_world(self):
        world = World()
        world.ball((0, 0, 3), name="ball", bounciness=0.4, mass=1.0)
        diff = apply_prompt_to_world(world, "make it bouncier and heavier "
                                            "on mars")
        self.assertEqual(world.gravity[2], -3.71)
        self.assertAlmostEqual(world.bodies[0].bounciness, 0.5)
        self.assertEqual(world.bodies[0].mass, 2.0)
        self.assertIn("ball", diff["bodies"])

    def test_bad_prompt_rejected(self):
        with self.assertRaises(ValueError):
            parse_prompt("  ")


def moving_twin(**kw):
    scene, world = EasyScene(), World()
    twin = DigitalTwin(scene=scene, world=world, **kw)
    twin.add_entity("drone", at=(0, 0, 2))
    return twin, scene, world


class TestDigitalTwin(unittest.TestCase):
    def test_stream_syncs_scene_and_body(self):
        twin, scene, world = moving_twin()
        n = twin.ingest_stream(
            {"t": i / 20, "entity": "drone",
             "position": [i / 20, 0, 2 - 0.3 * i / 20],
             "sensors": {"temperature": 20 + i}} for i in range(60))
        self.assertEqual(n, 60)
        self.assertAlmostEqual(twin.entities["drone"]["position"][0], 2.95,
                               delta=0.05)
        spec = [s for s in scene._specs if s["name"] == "drone"][0]
        self.assertAlmostEqual(spec["at"][0], 2.95, delta=0.05)
        self.assertAlmostEqual(world.bodies[0].position[0], 2.95, delta=0.05)
        self.assertGreater(scene.bounds()["center"][0], 2.5)
        item = twin.scene_spec["items"][0]
        self.assertIn("color", item)  # temperature drove scene colour

    def test_filter_beats_raw_on_noisy_sensor(self):
        rng = random.Random(7)
        twin = DigitalTwin(alpha=0.4, beta=0.1, max_jump=None)
        twin.add_entity("tag", at=(0, 0, 1))
        raw_err = filt_err = 0.0
        for i in range(200):
            t, truth = i * 0.05, i * 0.05  # 1 m/s along x
            noisy = truth + rng.gauss(0, 0.15)
            twin.ingest({"t": t, "entity": "tag",
                         "position": [noisy, rng.gauss(0, 0.15), 1]})
            if i > 20:
                raw_err += (noisy - truth) ** 2
                filt_err += (twin.entities["tag"]["position"][0] - truth) ** 2
        self.assertLess(math.sqrt(filt_err), math.sqrt(raw_err) * 0.8)

    def test_outlier_rejected_sustained_teleport_accepted(self):
        twin, _, _ = moving_twin()
        for i in range(10):
            twin.ingest({"t": i * 0.1, "entity": "drone",
                         "position": [i * 0.1, 0, 2]})
        r = twin.ingest({"t": 1.0, "entity": "drone",
                         "position": [50, 50, 2]})     # lone spike
        self.assertEqual(r["rejected"], {"drone": "outlier_jump"})
        self.assertLess(twin.entities["drone"]["position"][0], 2)
        for k in range(3):                               # sustained move
            twin.ingest({"t": 1.1 + k * 0.1, "entity": "drone",
                         "position": [50 + k * 0.1, 50, 2]})
        self.assertGreater(twin.entities["drone"]["position"][0], 49)
        self.assertEqual(twin.counters["teleports"], 1)

    def test_order_duplicate_and_stale(self):
        twin, _, _ = moving_twin()
        twin.ingest({"t": 1.0, "entity": "drone", "position": [1, 0, 2]})
        self.assertEqual(twin.ingest({"t": 0.5, "entity": "drone",
                                      "position": [0, 0, 2]})["rejected"],
                         {"drone": "out_of_order"})
        self.assertEqual(twin.ingest({"t": 1.0, "entity": "drone",
                                      "position": [1, 0, 2]})["rejected"],
                         {"drone": "duplicate_t"})
        self.assertEqual(twin.stale_entities(now=100), ["drone"])

    def test_diff_snapshot(self):
        twin, _, _ = moving_twin(alpha=1.0, beta=0.0)  # raw passthrough
        twin.ingest({"t": 0, "entity": "drone", "position": [0, 0, 2],
                     "sensors": {"temperature": 20}})
        snap = twin.snapshot()
        twin.ingest({"t": 1, "entity": "drone", "position": [1, 0, 2],
                     "sensors": {"temperature": 40}})
        d = twin.diff_since(snap)
        self.assertAlmostEqual(
            d["changed"]["drone"]["position"]["distance"], 1.0, delta=0.05)
        self.assertIn("sensor.temperature", d["changed"]["drone"])
        self.assertEqual(diff_states(snap, snap)["n_changed"], 0)

    def test_predict_physics_matches_future_sim(self):
        twin, _, world = moving_twin()
        twin.ingest({"t": 0, "entity": "drone", "position": [0, 0, 3],
                     "velocity": [1.0, 0, 0]})
        pred = twin.predict(1.2)["entities"]["drone"]
        self.assertEqual(pred["method"], "physics_clone")
        for _ in range(72):                     # actually run 1.2 s
            world.step(1.2 / 72, substeps=2)
        actual = world.bodies[0].position
        self.assertLess(math.dist(pred["position"], actual), 0.05)
        self.assertGreater(twin.predict(3)["entities"]["drone"]
                           ["uncertainty_m"], pred["uncertainty_m"])

    def test_anomaly_and_temperature_alarm(self):
        twin = DigitalTwin(max_jump=10)
        twin.add_entity("oven", at=(0, 0, 1))
        for i in range(20):
            twin.ingest({"t": i * 0.1, "entity": "oven",
                         "position": [i * 0.01, 0, 1]})
        twin.ingest({"t": 2.0, "entity": "oven", "position": [1.5, 0, 1],
                     "sensors": {"temperature": 80}})
        kinds = [a["kind"] for a in twin.alarms]
        self.assertIn("residual_anomaly", kinds)
        self.assertIn("temperature_high", kinds)

    def test_jsonl_csv_and_roundtrip(self):
        twin = DigitalTwin()
        twin.ingest_jsonl("\n".join(json.dumps(
            {"t": i * 0.1, "entity": "a", "position": [i * 0.1, 0, 1]})
            for i in range(10)))
        twin.ingest_csv("t,entity,x,y,z,temperature\n"
                        "0,b,0,0,1,20\n0.1,b,0.1,0,1,25\n")
        self.assertEqual(set(twin.entities), {"a", "b"})
        back = DigitalTwin.from_dict(json.loads(json.dumps(twin.to_dict())))
        self.assertEqual(back.snapshot(), twin.snapshot())
        self.assertEqual(back.counters, twin.counters)
        mid = twin.interpolate(0.45)["entities"]["a"]["position"][0]
        self.assertAlmostEqual(mid, 0.45, delta=0.05)
        self.assertTrue(twin.interpolate(99)["extrapolated"])

    def test_temperature_colour_ramp(self):
        cold, hot = temperature_colour(0), temperature_colour(60)
        self.assertGreater(cold[2], cold[0])   # blue-dominant
        self.assertGreater(hot[0], hot[2])     # red-dominant


if __name__ == "__main__":
    unittest.main()
