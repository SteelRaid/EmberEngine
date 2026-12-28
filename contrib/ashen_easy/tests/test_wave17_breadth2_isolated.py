"""Wave17 breadth2 isolated rows: animation/rig/physics/output.

One test per CHECKLIST-FINAL API+TEST-no-proof row claimed by
proof_wave17_breadth2_isolated.py; each isolates one switch/mode.
All 12 differ from wave16 breadth1/breadth2 rows.
"""
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import Clip, Layer, Mixer, Strip, Track, ease, steps  # noqa: E402
from ashen_easy.physics import World, rain, sparks  # noqa: E402
from ashen_easy.rigging import Armature, ShapeKeys  # noqa: E402


def arm():
    a = Armature()
    a.add_chain(["upper", "fore", "hand"],
                [(0, 0, 1.4), (0.3, 0, 1.4), (0.55, 0, 1.4), (0.7, 0, 1.4)])
    return a


class TestWave17Animation(unittest.TestCase):
    def test_a1_steps_easing_staircase(self):
        fn = steps(4)
        self.assertEqual([fn(t) for t in (0, 0.24, 0.25, 0.99, 1)],
                         [0.0, 0.0, 0.25, 0.75, 1.0])
        self.assertEqual(len({fn(i / 400) for i in range(400)}), 4)
        self.assertNotEqual(fn(0.4), ease("linear", 0.4))

    def test_a2_hold_jumps_at_next_key(self):
        hold = Track("x", [(0, 1, "hold"), (2, 9)])
        self.assertEqual(hold.sample(1.999), 1.0)
        self.assertEqual(hold.sample(2), 9.0)
        self.assertEqual(Track("x", [(0, 1), (2, 9)]).sample(1), 5.0)

    def test_a3_angle_shortest_arc(self):
        tr = Track("az", [(0, 350), (2, 10)], angle=True)
        self.assertAlmostEqual(tr.sample(1) % 360, 0.0, places=9)
        self.assertEqual(Track("az", [(0, 350), (2, 10)]).sample(1), 180.0)
        swept = [tr.sample(i * 0.02) % 360 for i in range(101)]
        self.assertTrue(all(min(v, 360 - v) <= 10.0001 for v in swept))

    def test_a4_nla_add_multiply_modes(self):
        add = Clip("a", {"x": [(0, 10), (1, 10)]})
        mul = Clip("m", {"x": [(0, 3), (1, 3)]})
        rep = Mixer([Layer("l", [Strip(add)])], base={"x": 2})
        added = Mixer([Layer("l", [Strip(add, mode="add")])], base={"x": 2})
        both = Mixer([Layer("l", [Strip(add, mode="add"),
                                  Strip(mul, mode="multiply")])],
                     base={"x": 2})
        self.assertEqual(rep.sample(0.5)["x"], 10.0)
        self.assertEqual(added.sample(0.5)["x"], 12.0)
        self.assertEqual(both.sample(0.5)["x"], 36.0)


class TestWave17Rigging(unittest.TestCase):
    def test_r1_ik_unreachable_clamps(self):
        far = arm().solve_ik("upper", "fore", target=(2, 0, 1.4))
        self.assertFalse(far.reached)
        for got, want in zip(far.end, (0.55, 0, 1.4)):
            self.assertAlmostEqual(got, want, places=9)
        self.assertAlmostEqual(far.distance, 1.45, places=9)
        near = arm().solve_ik("upper", "fore", target=(0.4, 0, 1.4),
                              pole=(0.3, 0, 2.4))
        self.assertTrue(near.reached)

    def test_r2_shape_blend_values(self):
        base = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
        keys = ShapeKeys(base)
        keys.add("up", [(x, y, 1) for x, y, _z in base])
        keys.add_delta("wide", [(0, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0)])
        self.assertEqual(keys.blend({"up": 0}), base)
        self.assertEqual(keys.blend({"up": 0.5})[1], (1, 0, 0.5))
        self.assertEqual(keys.blend({"up": 1, "wide": 0.5})[1], (1.5, 0, 1))


class TestWave17Physics(unittest.TestCase):
    def test_p1_static_sphere_deflects(self):
        def run(sphere):
            w = World(ground_z=None, gravity=(0, 0, 0))
            if sphere:
                w.add_static_sphere((2, 0, 0), radius=1)
            b = w.ball((0, 0.3, 0), radius=0.5, velocity=(3, 0, 0),
                       bounciness=1, friction=0)
            for _ in range(36):
                w.step(1 / 24, substeps=4)
            return b
        b, free = run(True), run(False)
        self.assertGreater(abs(b.velocity[1]), 0.5)
        self.assertAlmostEqual(free.position[1], 0.3, places=9)
        self.assertAlmostEqual(math.hypot(*b.velocity[:2]), 3.0, delta=0.05)

    def test_p2_rain_falls_dies_at_ground(self):
        e = rain(center=(0, 0, 5), size=(10, 6), rate=240, seed=3)
        e.prewarm(1.0)
        self.assertGreater(len(e), 50)
        self.assertTrue(all(p.velocity[2] < -5 for p in e.particles))
        self.assertTrue(all(p.position[2] > 0 for p in e.particles))
        e.rate = 0
        for _ in range(120):
            e.step(1 / 60)
        self.assertEqual(len(e), 0)

    def test_p3_alpha_fades_snapshot(self):
        e = sparks(rate=0, seed=0)
        e.burst(3)
        self.assertEqual(sorted(e.snapshot()[0]),
                         ["alpha", "color", "position", "size", "stretch",
                          "velocity"])
        p = e.particles[0]
        for frac, want in ((0.0, 0.0), (0.5, 1.0), (1.0, 0.0)):
            p.age = p.lifetime * frac
            self.assertEqual(e.snapshot()[0]["alpha"], want)
        p.age = p.lifetime * 0.9
        self.assertLess(e.snapshot()[0]["alpha"], 0.5)


class TestWave17Output(unittest.TestCase):
    def test_o1_film_16x9_exact(self):
        f = out.get_preset("film")
        self.assertEqual((f.width, f.height, f.fps), (1920, 1080, 24))
        self.assertEqual(f.aspect_label, "16:9")
        self.assertAlmostEqual(f.width / f.height, 16 / 9, places=12)
        k = out.get_preset("film_4k")
        self.assertEqual((k.width, k.height), (3840, 2160))

    def test_o2_broadcast_areas(self):
        title = out.safe_area("film", "title")
        action = out.safe_area("film", "action")
        self.assertEqual((title.rect.x, title.rect.y), (96, 54))
        self.assertLess(action.margins["left"], title.margins["left"])
        self.assertTrue(action.contains_rect(title.rect))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
    def test_o3_fit_modes_real_ffmpeg(self):
        from PIL import Image, ImageDraw
        preset = out.custom_preset(320, 180, fps=24)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.png"
            im = Image.new("RGB", (180, 320), (40, 90, 160))
            ImageDraw.Draw(im).ellipse([40, 110, 140, 210],
                                       fill=(255, 240, 200))
            im.save(src)
            stats = {}
            for fit in ("pad", "crop", "stretch"):
                dst = Path(td) / f"{fit}.png"
                proc = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-y", "-i", str(src),
                     "-filter_complex",
                     out.filter_complex(preset, out.get_look("clean"), fit=fit),
                     "-map", "[vout]", "-frames:v", "1", str(dst)],
                    capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
                panel = Image.open(dst).convert("RGB")
                self.assertEqual(panel.size, (320, 180))
                px = panel.load()
                bright = [(x, y) for y in range(180) for x in range(320)
                          if sum(px[x, y]) > 600]
                stats[fit] = {
                    "w": max(x for x, _ in bright) - min(x for x, _ in bright) + 1,
                    "h": max(y for _, y in bright) - min(y for _, y in bright) + 1,
                    "corner": sum(px[2, 2]) / 3}
            self.assertLess(stats["pad"]["corner"], 20)
            self.assertGreater(stats["crop"]["corner"], 40)
            self.assertLessEqual(abs(stats["pad"]["w"] - stats["pad"]["h"]), 3)
            self.assertGreater(stats["stretch"]["w"], stats["stretch"]["h"] * 2)


if __name__ == "__main__":
    unittest.main()
