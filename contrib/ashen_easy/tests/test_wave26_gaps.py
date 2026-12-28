"""Wave26 gaps: object animation, video alpha/metadata, formats verify.

Run: python3 -m unittest tests.test_wave26_gaps (from contrib/ashen_easy)
"""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ashen_easy import formats as F
from ashen_easy.object_animation import (ObjectAnimation,
                                        euler_to_quaternion,
                                        quaternion_slerp,
                                        quaternion_to_euler)
from ashen_easy.timeline import Timeline
from ashen_easy.video_render import (VideoRenderError,
                                     build_video_filter_complex,
                                     render_timeline_video)


class TestObjectAnimationGaps(unittest.TestCase):
    def test_delta_composes_on_base(self):
        a = ObjectAnimation("H")
        a.key_location(0, (0, 0, 0)).key_location(2, (4, 0, 1))
        a.key_delta_location(0, (0, 0, 0.5))
        a.key_scale(0, 2).key_delta_scale(0, (1, 0.5, 1))
        s = a.sample(1.0)
        self.assertEqual(s["location"], (2.0, 0.0, 1.0))
        self.assertEqual(s["scale"], (2.0, 1.0, 2.0))
        self.assertEqual(s["base"]["location"], (2.0, 0.0, 0.5))

    def test_quaternion_slerp_shortest_no_flip(self):
        a = ObjectAnimation("H", rotation_mode="quaternion")
        a.key_rotation_quaternion(0, (1, 0, 0, 0))
        # Same rotation as +90z but negated quaternion: must not spin.
        a.key_rotation_quaternion(
            2, (-math.cos(math.pi / 4), 0, 0, -math.sin(math.pi / 4)))
        self.assertAlmostEqual(a.sample(1.0)["rotation_euler"][2], 45.0,
                               places=5)
        q = quaternion_slerp((1, 0, 0, 0), (-1, 0, 0, 0), 0.5)
        self.assertAlmostEqual(abs(q[0]), 1.0, places=6)

    def test_axis_angle_and_euler_roundtrip(self):
        a = ObjectAnimation("H", rotation_mode="axis_angle")
        a.key_rotation_axis_angle(0, (0, 0, 1), 350)
        a.key_rotation_axis_angle(2, (0, 0, 1), 10)
        self.assertAlmostEqual(a.sample(1.0)["rotation_euler"][2], 0.0,
                               places=5)
        e = (20.0, -30.0, 40.0)
        back = quaternion_to_euler(euler_to_quaternion(e))
        for got, want in zip(back, e):
            self.assertAlmostEqual(got, want, places=5)

    def test_hide_stepped_and_custom(self):
        a = ObjectAnimation("H")
        a.key_hide_render(1.0, True).key_hide_render(2.0, False)
        a.key_custom("charge", 0, 0, easing="ease_in")
        a.key_custom("charge", 2, 10)
        self.assertFalse(a.sample(0.99)["hide_render"])
        self.assertTrue(a.sample(1.0)["hide_render"])
        self.assertTrue(a.sample(1.99)["hide_render"])
        self.assertFalse(a.sample(2.0)["hide_render"])
        self.assertLess(a.sample(1.0)["custom"]["charge"], 5.0)

    def test_matrix_basis_and_world(self):
        a = ObjectAnimation("H")
        a.key_location(0, (1, 2, 3))
        a.key_rotation_euler(0, (0, 0, 90))
        a.key_scale(0, (2, 1, 1))
        m = a.matrix_basis(0)
        # Local +X (scaled 2) rotates to world +Y.
        self.assertAlmostEqual(m[0][0], 0.0, places=6)
        self.assertAlmostEqual(m[1][0], 2.0, places=6)
        self.assertEqual((m[0][3], m[1][3], m[2][3]), (1, 2, 3))
        parent = ((1, 0, 0, 10), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
        self.assertEqual(a.matrix_world(0, parent)[0][3], 11)

    def test_serialization_exact_and_apply(self):
        a = ObjectAnimation("H", rotation_mode="quaternion")
        a.key_location(0, (0, 0, 0), easing="ease_out")
        a.key_location(2, (4, 0, 1))
        a.key_rotation_quaternion(2, (0.70710678, 0, 0, 0.70710678))
        a.key_hide_viewport(1.0, True)
        a.key_custom("charge", 0, 3)
        b = ObjectAnimation.from_dict(json.loads(json.dumps(a.to_dict())))
        self.assertEqual(a.sample(1.3), b.sample(1.3))

        class Obj(dict):
            pass
        obj = Obj()
        a.apply(obj, 2.0)
        self.assertEqual(obj.location, (4.0, 0.0, 1.0))
        self.assertTrue(obj.hide_viewport)
        self.assertEqual(obj["charge"], 3.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            ObjectAnimation("H", rotation_mode="xyz")
        a = ObjectAnimation("H")
        with self.assertRaises(ValueError):
            a.key_rotation_quaternion(0, (0, 0, 0, 0))
        with self.assertRaises(ValueError):
            a.key_delta_scale(0, (1, 0, 1))


class TestVideoGaps(unittest.TestCase):
    def _tl(self):
        return Timeline(fps=10, width=160, height=90).color(
            "#ff0000", seconds=0.5, scale=0.5)

    def test_alpha_plan_skips_background(self):
        plan = build_video_filter_complex(self._tl(),
                                          transparent_background=True)
        self.assertIn("format=yuva420p[vout]", plan["filter_complex"])
        self.assertNotIn("[bg]", plan["filter_complex"])

    def test_alpha_prores_corner_transparent(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "a.mov"
            r = render_timeline_video(
                self._tl(), out, codec="prores",
                transparent_background=True,
                metadata={"title": "Wave26 Alpha"})
            self.assertTrue(r["has_alpha"])
            self.assertEqual(r["metadata"].get("title"), "Wave26 Alpha")
            png = Path(d) / "a.png"
            subprocess.run(["ffmpeg", "-y", "-hide_banner",
                            "-loglevel", "error", "-i", str(out),
                            "-frames:v", "1", str(png)], check=True)
            from PIL import Image
            im = Image.open(png).convert("RGBA")
            self.assertEqual(im.getpixel((2, 2))[3], 0)
            self.assertEqual(im.getpixel((80, 45))[3], 255)

    def test_alpha_vp9_alpha_mode(self):
        with tempfile.TemporaryDirectory() as d:
            r = render_timeline_video(
                self._tl(), Path(d) / "a.webm", codec="vp9",
                transparent_background=True)
            self.assertTrue(r["has_alpha"])   # alpha_mode=1 side data

    def test_metadata_and_bt709_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            tl = Timeline(fps=10, width=160, height=90).color(
                "#204060", seconds=0.5)
            r = render_timeline_video(
                tl, Path(d) / "m.mp4",
                metadata={"title": "Wave26 Hero"})
            self.assertEqual(r["color_space"], "bt709")
            self.assertEqual(r["metadata"].get("title"), "Wave26 Hero")
            with self.assertRaises(VideoRenderError):
                render_timeline_video(tl, Path(d) / "x.mp4",
                                      transparent_background=True)
            with self.assertRaises(VideoRenderError):
                render_timeline_video(tl, Path(d) / "x.mp4",
                                      preset="ludicrous")
            with self.assertRaises(VideoRenderError):
                render_timeline_video(tl, Path(d) / "x.mp4",
                                      audio_bitrate="loud")


class TestFormatsVerify(unittest.TestCase):
    CUBE = ("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\n"
            "v 1 1 1\nv 0 1 1\nf 1 2 3 4\nf 5 8 7 6\nf 1 5 6 2\n"
            "f 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n")

    def test_fbx_binary_ascii_usda_usdz_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "cube.obj"
            src.write_text(self.CUBE)
            model = F.load_model(src)
            for name in ("cube.fbx", "cube.usda", "cube.usdz"):
                p = Path(d) / name
                F.save_model(model, p)
                back = F.load_model(p)
                self.assertEqual((len(back.vertices), len(back.faces)),
                                 (8, 12), name)
            from ashen_easy.fbx_io import read_fbx, write_fbx
            scene = read_fbx(Path(d) / "cube.fbx")
            ascii_p = Path(d) / "cube_ascii.fbx"
            write_fbx(scene, ascii_p, ascii=True)
            self.assertTrue(ascii_p.read_bytes().startswith(b"; FBX"))
            self.assertEqual(len(read_fbx(ascii_p)["vertices"]), 8)

    def test_blend_usdc_honest_external(self):
        # Wave34: both stay "external" (real Blender/pxr, not native)
        # but import AND export are claimed via those libraries.
        # Corrupt file: ValueError naming Blender/pxr when the
        # library is present (never raw RuntimeError/ErrorException),
        # FormatUnavailable + hint when absent -- never fake-load.
        # Export: real file verified by loading it back, or refusal.
        cube = F.Model(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
             (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
            [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
             (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)], name="cube")
        for ext, blob in (("blend", b"BLENDER-v405" + b"\0" * 512),
                          ("usdc", b"PXR-USDC" + b"\0" * 64)):
            info = F.format_info(ext)
            self.assertEqual(info.status, "external", ext)
            self.assertTrue(info.can_import, ext)
            self.assertTrue(info.can_export, ext)
            self.assertTrue(info.install_hint, ext)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / f"x.{ext}"
                p.write_bytes(blob)
                self.assertEqual(F.detect_format(p), ext)
                with self.assertRaises(
                        (ValueError, F.FormatUnavailable)):
                    F.load_model(p)
                out = Path(d) / f"cube.{ext}"
                try:
                    F.save_model(cube, out)
                except F.FormatUnavailable:
                    continue
                self.assertGreater(out.stat().st_size, 0, ext)
                back = F.load_model(out)
                self.assertEqual((back.format, back.face_count),
                                 (ext, 12), ext)
                lo, hi = back.bounds()
                for i in range(3):
                    self.assertAlmostEqual(hi[i] - lo[i], 1.0,
                                           places=5, msg=ext)


if __name__ == "__main__":
    unittest.main()
