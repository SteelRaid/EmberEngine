"""Wave19 A09: NLA + drivers + constraints compose (not just coexist)."""
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from ashen_easy.wave19_a09_hero_motion import (BEACON_PATH, HeroMotion)


class ComposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = HeroMotion()
        cls.frames = {t: cls.h.evaluate(t)
                      for t in (0.0, 0.5, 1.0, 1.9, 2.3, 2.8, 3.5, 4.0)}

    def test_nla_layers_repeat_meta_additive_muted(self):
        ch = {t: f[0] for t, f in self.frames.items()}
        # stride repeats: leg swing flips sign across the cycle
        self.assertGreater(ch[0.0]["legL_swing"], 20)
        self.assertLess(ch[0.5]["legL_swing"], -20)
        # meta leap: crouch then airborne, charge peaks at leap apex
        self.assertLess(ch[1.9]["root_z"], -0.2)
        self.assertGreater(ch[2.3]["root_z"], 0.8)
        self.assertAlmostEqual(ch[2.3]["charge"], 1.0, places=6)
        # muted spike strip (root_z=9) never leaks through
        self.assertTrue(all(c["root_z"] < 1.1 for c in ch.values()))
        # additive breath is small but present on top of replace layers
        self.assertNotAlmostEqual(ch[0.5]["chest_breath"], 0.0, places=3)

    def test_drivers_read_nla_channels(self):
        _, st, _ = self.frames[2.3]
        self.assertAlmostEqual(st["Orb"]["props"]["glow"], 2.95, places=6)
        self.assertAlmostEqual(st["Hero"]["props"]["jet"], 1.95, places=6)
        # average-type driver = (charge + breath) / 2
        ch = self.frames[2.3][0]
        self.assertAlmostEqual(
            st["Antenna"]["props"]["signal"],
            (ch["charge"] + ch["chest_breath"]) / 2, places=6)
        # drone orbit is driven around the moving hero
        xs = [self.frames[t][1]["Drone"]["location"][0]
              for t in (0.0, 2.3, 4.0)]
        self.assertGreater(max(xs) - min(xs), 0.5)

    def test_constraints_act_on_driven_state(self):
        for t, (ch, st, j) in self.frames.items():
            # Orb CopyLocation: exactly hand + offset (floor inactive)
            orb, hand = st["Orb"]["location"], j["handR"]
            self.assertAlmostEqual(orb[0], hand[0], places=9, msg=t)
            self.assertAlmostEqual(orb[1], hand[1] + 0.10, places=9, msg=t)
            self.assertAlmostEqual(orb[2], hand[2] + 0.06, places=9, msg=t)
            # Drone: altitude floor is last in the stack, so it holds
            # exactly; the leash (earlier) can end <=0.17 over when the
            # floor pushes the drone up -- single-pass stack semantics.
            d = math.dist(st["Drone"]["location"], st["Hero"]["location"])
            self.assertLessEqual(d, 2.22, msg=t)
            self.assertTrue(1.85 - 1e-9 <= st["Drone"]["location"][2]
                            <= 2.65 + 1e-9, msg=t)
            # Transformation: charge -> ArmR.rotation.z exactly
            self.assertAlmostEqual(st["ArmR"]["rotation"][2],
                                   -34.0 * ch["charge"], places=6, msg=t)
            # Hero floor/limits
            self.assertGreaterEqual(st["Hero"]["location"][2], -0.22 - 1e-9)
            # Beacon sits on its FollowPath polyline
            self.assertLess(_dist_to_path(st["Beacon"]["location"]),
                            1e-6, msg=t)
            # Tether StretchTo scale.y == chest->drone distance
            self.assertAlmostEqual(
                st["Tether"]["scale"][1],
                math.dist(j["chest"], st["Drone"]["location"]),
                places=6, msg=t)

    def test_head_tracks_beacon_after_influence_ramps(self):
        _, st, _ = self.frames[3.5]
        head, beacon = st["Head"]["location"], st["Beacon"]["location"]
        ideal_yaw = math.degrees(math.atan2(beacon[0] - head[0],
                                            beacon[1] - head[1]))
        self.assertLess(abs(st["Head"]["rotation"][2] - ideal_yaw), 12.0)
        # at t=0 influence curve is 0: head keeps NLA rotation
        _, st0, _ = self.frames[0.0]
        self.assertLess(abs(st0["Head"]["rotation"][2]), 3.0)

    def test_antenna_action_constraint(self):
        _, st, _ = self.frames[2.3]  # charge=1 -> action end frame
        self.assertAlmostEqual(st["Antenna"]["rotation"][0], -12.0,
                               places=4)
        self.assertAlmostEqual(st["Antenna"]["props"]["signal_boost"], 1.0,
                               places=6)

    def test_ablations_change_result(self):
        full = self.h.evaluate(2.3)
        for kw in ({"use_nla": False}, {"use_drivers": False},
                   {"use_constraints": False}):
            _, st, j = self.h.evaluate(2.3, **kw)
            moved = math.dist(j["handR"], full[2]["handR"]) + \
                math.dist(st["Drone"]["location"],
                          full[1]["Drone"]["location"]) + \
                abs(st["Orb"]["props"]["glow"]
                    - full[1]["Orb"]["props"]["glow"])
            self.assertGreater(moved, 0.1, msg=str(kw))

    def test_deterministic_and_serializable(self):
        a = self.h.evaluate(2.3)
        b = self.h.evaluate(2.3)
        self.assertEqual(a[1], b[1])
        summary = self.h.summary()
        self.assertEqual(summary["constraint_count"], 15)
        self.assertEqual(len(summary["drivers"]), 10)
        # driver/constraint stacks round-trip through dicts
        from ashen_easy.constraints import ConstraintStack
        from ashen_easy.drivers import DriverSystem
        ds = DriverSystem.from_dict(self.h.drivers.to_dict())
        self.assertEqual(ds.targets, self.h.drivers.targets)
        for stack in self.h.stacks.values():
            rt = ConstraintStack.from_dict(stack.to_dict())
            self.assertEqual(rt.names, stack.names)


def _dist_to_path(p):
    best = 1e9
    for a, b in zip(BEACON_PATH, BEACON_PATH[1:]):
        ab = tuple(b[i] - a[i] for i in range(3))
        denom = sum(v * v for v in ab)
        t = max(0.0, min(1.0, sum((p[i] - a[i]) * ab[i]
                                  for i in range(3)) / denom))
        cand = tuple(a[i] + t * ab[i] for i in range(3))
        best = min(best, math.dist(p, cand))
    return best


if __name__ == "__main__":
    unittest.main()
