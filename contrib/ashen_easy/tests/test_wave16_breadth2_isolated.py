"""Wave16 breadth2 isolated rows: 4 animation, 4 physics, 4 output.

One test per CHECKLIST-FINAL API+TEST-no-proof row claimed by
proof_wave16_breadth2_isolated.py; each isolates one switch/mode.
"""
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashen_easy import output as out  # noqa: E402
from ashen_easy.animation import Clip, Layer, Mixer, Strip, Track, ease  # noqa: E402
from ashen_easy.physics import Emitter, World, snow  # noqa: E402
from ashen_easy.rigging import Armature  # noqa: E402


class TestWave16Animation(unittest.TestCase):
    def test_a1_back_elastic_overshoot_vs_linear(self):
        ts = [i / 200 for i in range(201)]
        self.assertGreater(max(ease("back_out", t) for t in ts), 1.09)
        self.assertGreater(max(ease("elastic_out", t) for t in ts), 1.3)
        self.assertEqual(max(ease("linear", t) for t in ts), 1.0)

    def test_a2_extrapolation_modes(self):
        keys = [(0, 0), (2, 10)]
        self.assertEqual(Track("x", keys).sample(99), 10.0)
        self.assertEqual(Track("x", keys, extrapolation="loop").sample(4), 0.0)
        self.assertEqual(
            Track("x", keys, extrapolation="pingpong").sample(6), 10.0)
        self.assertEqual(
            Track("x", keys, extrapolation="extend").sample(4), 20.0)

    def test_a3_nla_strip_speed_repeat_reverse(self):
        clip = Clip("c", {"x": [(0, 0), (1, 10)]})
        fast = Mixer([Layer("l", [Strip(clip, speed=2)])])
        rep = Mixer([Layer("l", [Strip(clip, repeat=2)])])
        rev = Mixer([Layer("l", [Strip(clip, reverse=True)])])
        self.assertEqual((fast.sample(0.25)["x"], fast.duration), (5.0, 0.5))
        self.assertEqual((rep.sample(1.5)["x"], rep.sample(2.0)["x"]),
                         (5.0, 10.0))
        self.assertEqual(rev.sample(0.25)["x"], 7.5)

    def test_a4_ik_pole_elbow_side(self):
        for pole, sign in (((0.3, -1, 1.4), -1), ((0.3, 1, 1.4), 1)):
            arm = Armature()
            arm.add_chain(["upper", "fore", "hand"],
                          [(0, 0, 1.4), (0.3, 0, 1.4),
                           (0.55, 0, 1.4), (0.7, 0, 1.4)])
            r = arm.solve_ik("upper", "fore", target=(0.4, 0, 1.4), pole=pole)
            self.assertTrue(r.reached)
            self.assertEqual(math.copysign(1, r.elbow[1]), sign)
            self.assertAlmostEqual(math.dist((0, 0, 1.4), r.elbow), 0.3,
                                   places=6)
            self.assertAlmostEqual(math.dist(r.elbow, r.end), 0.25, places=6)


class TestWave16Physics(unittest.TestCase):
    def test_p1_wall_plane_bounce_vs_control(self):
        def run(wall):
            w = World(ground_z=None, gravity=(0, 0, 0))
            if wall:
                w.add_plane(normal=(-1, 0, 0), offset=-2, name="wall")
            b = w.ball((0, 0, 0), radius=0.5, velocity=(3, 0, 0),
                       bounciness=1, friction=0)
            peak, events = 0.0, []
            for _ in range(24):
                events += w.step(1 / 24)
                peak = max(peak, b.position[0])
            return b, peak, events
        b, peak, events = run(True)
        free, _peak, _e = run(False)
        self.assertLess(b.velocity[0], 0)
        self.assertLessEqual(peak, 1.5 + 1e-9)
        self.assertTrue(any(e.other == "wall" for e in events))
        self.assertGreater(free.position[0], 2.9)

    def test_p2_heavy_pushes_light_momentum(self):
        w = World(ground_z=None, gravity=(0, 0, 0))
        heavy = w.ball((-2, 0, 0), radius=0.5, velocity=(2, 0, 0), mass=10,
                       bounciness=1, friction=0)
        light = w.ball((0, 0, 0), radius=0.5, mass=1, bounciness=1,
                       friction=0)
        for _ in range(48):
            w.step(1 / 24, substeps=2)
        self.assertGreater(light.velocity[0], heavy.velocity[0])
        self.assertGreater(heavy.velocity[0], 0)
        self.assertAlmostEqual(10 * heavy.velocity[0] + light.velocity[0],
                               20.0, places=6)

    def test_p3_wind_pushes_every_particle(self):
        def run(wind):
            e = Emitter(rate=0, lifetime=10, gravity=(0, 0, 0), wind=wind,
                        ground_z=None, speed=1.0, seed=3)
            e.burst(40)
            for _ in range(10):
                e.step(0.1)
            return e.positions()
        calm, windy = run((0, 0, 0)), run((2, 0, 0))
        for c, wpos in zip(calm, windy):
            self.assertAlmostEqual(wpos[0] - c[0], 2.0, places=9)

    def test_p4_snow_settles_slow(self):
        e = snow(center=(0, 0, 2), size=(8, 8), rate=60, seed=2)
        e.prewarm(2.0)
        airborne = [abs(p.velocity[2]) for p in e.particles
                    if p.position[2] > 0]
        self.assertTrue(airborne and all(s < 3 for s in airborne))
        settled0 = sum(1 for p in e.particles if p.position[2] == 0.0)
        e.rate = 0
        for _ in range(60 * 6):
            e.step(1 / 60)
        settled1 = sum(1 for p in e.particles if p.position[2] == 0.0)
        self.assertGreater(settled1, settled0)


class TestWave16Output(unittest.TestCase):
    def test_o1_shorts_9x16_exact(self):
        p = out.get_preset("shorts")
        self.assertEqual((p.width, p.height, p.fps), (1080, 1920, 60))
        self.assertEqual(p.aspect_label, "9:16")
        self.assertAlmostEqual(p.width / p.height, 9 / 16, places=12)

    def test_o2_caption_clear_of_shorts_ui(self):
        cap = out.caption_area("shorts")
        ui = out.safe_area("shorts", "shorts_ui")
        self.assertTrue(ui.contains_rect(cap.rect))
        self.assertLessEqual(cap.rect.right, ui.rect.right)
        self.assertLess(cap.rect.bottom, 1920)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
    def test_o3_filter_complex_glow_real_ffmpeg(self):
        from PIL import Image, ImageDraw
        preset = out.custom_preset(270, 480, fps=30)
        glow = out.Look(name="glow_only", glow_strength=0.55,
                        glow_radius_px=36, glow_threshold=0.30)
        graph = out.filter_complex(preset, glow)
        for token in ("split=2", "gblur=sigma=9",
                      "blend=all_mode=screen", "[vout]"):
            self.assertIn(token, graph)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.png"
            im = Image.new("RGB", (270, 480), (8, 8, 12))
            ImageDraw.Draw(im).ellipse([95, 200, 175, 280],
                                       fill=(255, 240, 200))
            im.save(src)
            means = {}
            for look in ("clean", "glow"):
                dst = Path(td) / f"{look}.png"
                proc = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-y", "-i", str(src),
                     "-filter_complex", out.filter_complex(preset, out.get_look("clean")
                                       if look == "clean" else glow),
                     "-map", "[vout]", "-frames:v", "1", str(dst)],
                    capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
                px = Image.open(dst).convert("RGB").load()
                vals = [sum(px[x, y]) / 3 for y in range(480)
                        for x in range(270)
                        if 43 <= math.hypot(x - 135, y - 240) <= 62]
                means[look] = sum(vals) / len(vals)
            self.assertGreater(means["glow"], means["clean"] + 5)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                         "ffmpeg/ffprobe not on PATH")
    def test_o4_mux_shorts_sequence_with_audio(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for i in range(18):
                Image.new("RGB", (270, 480), (20, 30, 70)).save(
                    td / f"{i + 1:06d}.png")
            wav_path = td / "tone.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1), wf.setsampwidth(2), wf.setframerate(48000)
                wf.writeframes(b"".join(
                    struct.pack("<h", int(12000 * math.sin(
                        2 * math.pi * 440 * t / 48000)))
                    for t in range(14400)))
            result = out.run_mux(frames=str(td / "%06d.png"),
                                 audio=str(wav_path), out=str(td / "s.mp4"),
                                 preset="shorts", look="clean",
                                 overwrite=True, timeout_s=180)
            self.assertTrue(result["ok"], result.get("error"))
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "stream=codec_type,codec_name,width,height", "-of", "json",
                 str(td / "s.mp4")], capture_output=True, text=True,
                timeout=60)
            streams = json.loads(probe.stdout)["streams"]
            vid = [s for s in streams if s["codec_type"] == "video"][0]
            aud = [s for s in streams if s["codec_type"] == "audio"][0]
            self.assertEqual((vid["width"], vid["height"]), (1080, 1920))
            self.assertEqual(aud["codec_name"], "aac")


if __name__ == "__main__":
    unittest.main()
