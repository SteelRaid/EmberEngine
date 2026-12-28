"""Wave30 A20-5: film_one_call composes the real engine systems.

Regression for the wave29 rejection (hardcoded scene, spec ignored,
hand-rolled scatter/cloth/motes/fog/grade/audio): these tests prove
the spec drives the film and every system ablation moves pixels.
Tiny renders (128x72, 3 frames) keep the suite fast; the full proof
is proof_wave30_a20_5.py -> proof/wave30_a20_5.json.
"""
import os
import subprocess
import tempfile
import unittest

import numpy as np

from ashen_easy.wave27_easyapi import film_one_call

SPEC = {
    "name": "test hero",
    "lighting": "sunset",
    "ground": "sage",
    "distance": 9.5,
    "film": {"move": "orbit"},
    "items": [
        {"shape": "sphere", "radius": 0.72, "at": [0, 0, 0.55],
         "material": "gold"},
        {"shape": "box", "size": [2.2, 2.2, 0.55], "at": [0, 0, 0],
         "color": "terracotta"},
        {"shape": "column", "radius": 0.3, "height": 2.9,
         "at": [-2.6, 1.1, 0], "material": "stone"},
    ],
    "systems": {
        "scatter": {"count": 70},
        "cloth": {"color": "red", "at": [-3.2, 0.2, 2.0]},
        "particles": {"preset": "sparks", "rate": 100},
        "physics": {"at": [2.2, 0.7, 3.2], "velocity": [-0.75, -0.1, 0],
                    "color": "teal"},
        "fog": {"density": 0.06},
        "title": {"text": "test hero"},
    },
}
KW = dict(seconds=0.375, fps=8, width=128, height=72, return_frames=True)


def _diff(a, b):
    return float(np.mean([np.abs(x.astype(float) - y.astype(float)).mean()
                          for x, y in zip(a, b)]))


class TestFilmOneCallComposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.base = film_one_call(
            SPEC, os.path.join(cls.td.name, "base.mp4"), **KW)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def _off(self, name):
        return film_one_call(
            SPEC, os.path.join(self.td.name, f"no_{name}.mp4"),
            systems={name: False}, **KW)

    def test_report_names_real_systems(self):
        s = self.base["systems"]
        self.assertEqual([i["shape"] for i in s["scene_items"]],
                         ["sphere", "box", "column"])
        self.assertEqual(s["scatter"]["instances"], 70)
        self.assertGreater(s["cloth"]["particles"], 0)
        self.assertGreater(s["particles"]["peak_alive"], 0)
        self.assertEqual(len(s["physics_ball"]["trail"]), 3)
        # ball actually falls under physics.World gravity
        z = [p[2] for p in s["physics_ball"]["trail"]]
        self.assertGreater(z[0], z[-1])
        self.assertTrue(all(0 < t < 1
                            for t in s["fog"]["mean_transmittance"]))
        for key in ("scatter", "cloth", "particles", "physics_ball",
                    "animation", "fog", "grade", "audio", "encoder",
                    "camera"):
            self.assertIn("module", s[key], key)

    def test_ablations_move_pixels(self):
        thresholds = {"scatter": 0.05, "cloth": 0.05, "particles": 0.05,
                      "physics": 0.02, "animation": 0.02, "fog": 0.5,
                      "grade": 0.5, "title": 0.5}
        for name, floor in thresholds.items():
            with self.subTest(system=name):
                off = self._off(name)
                self.assertGreater(
                    _diff(self.base["frame_arrays"],
                          off["frame_arrays"]), floor)

    def test_spec_drives_scene_not_hardcoded(self):
        other = dict(SPEC, lighting="morning", ground="sand", items=[
            {"shape": "cone", "radius": 0.85, "height": 2.3, "sides": 24,
             "at": [-0.9, 0, 0], "color": "teal", "material": "glossy"},
            {"shape": "torus", "radius": 0.75, "tube": 0.22,
             "at": [1.5, 0.3, 0.25], "material": "copper"}])
        film = film_one_call(other, os.path.join(self.td.name, "b.mp4"),
                             **KW)
        self.assertEqual([i["shape"] for i in film["systems"]["scene_items"]],
                         ["cone", "torus"])
        self.assertGreater(_diff(self.base["frame_arrays"],
                                 film["frame_arrays"]), 5.0)

    def test_system_config_drives_output(self):
        dense = dict(SPEC, systems=dict(
            SPEC["systems"], scatter={"count": 0},
            fog={"density": 0.25}))
        film = film_one_call(dense, os.path.join(self.td.name, "c.mp4"),
                             **KW)
        self.assertEqual(film["systems"]["scatter"]["instances"], 0)
        self.assertLess(film["systems"]["fog"]["mean_transmittance"][0],
                        self.base["systems"]["fog"]
                        ["mean_transmittance"][0])
        self.assertGreater(_diff(self.base["frame_arrays"],
                                 film["frame_arrays"]), 0.5)

    def test_audio_toggle_streams(self):
        def codecs(path):
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "stream=codec_name", "-of", "csv=p=0", path],
                capture_output=True, text=True)
            return out.stdout.split()
        self.assertIn("aac", codecs(self.base["out"]))
        self.assertTrue(os.path.exists(self.base["systems"]["audio_wav"]))
        off = self._off("audio")
        self.assertNotIn("aac", codecs(off["out"]))
        self.assertIsNone(off["systems"]["audio_wav"])

    def test_unknown_system_and_bad_spec_raise(self):
        with self.assertRaises(ValueError):
            film_one_call(SPEC, os.path.join(self.td.name, "x.mp4"),
                          systems={"nope": True}, **KW)
        with self.assertRaises(ValueError):
            film_one_call({"items": []},
                          os.path.join(self.td.name, "y.mp4"), **KW)
        with self.assertRaises(ValueError):
            film_one_call({"items": [{"shape": "sphere"}],
                           "lighting": "bogus"},
                          os.path.join(self.td.name, "z.mp4"), **KW)


if __name__ == "__main__":
    unittest.main()
