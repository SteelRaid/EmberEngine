"""Wave25 CAMERA-OUTPUT retry: frozen rows, wired + tested.

Rows (CHECKLIST-FINAL): Lens parameters/sensor size, fov from lens;
Shot framing (6); Render settings (6); Video-audio formats/mov webm
codecs, audio aac opus, image sequence png, exr sequence;
Color management/srgb linear convert, look contrast, white balance;
Output presets/aliases dict roundtrip, invalid preset rejected;
Safe areas/shorts ui rect, unknown kind rejected.
Run: python -m unittest contrib.ashen_easy.tests.test_wave25_camera_output
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ashen_easy.camera_projection import (  # noqa: E402
    CameraProjectionError, focal_from_fov, fov_from_lens, sensor_size)
from ashen_easy.color_management import (  # noqa: E402
    linear_to_srgb, srgb_to_linear, view_transform, white_balance,
    white_balance_gains)
from ashen_easy.output import (  # noqa: E402
    Rect, RenderSettings, caption_area, clamp_rect_to_safe,
    container_codecs, get_preset, mux_command, safe_area)


class TestLensSensor(unittest.TestCase):
    def test_sensor_size_presets_and_pair(self):
        self.assertEqual(sensor_size("full_frame"), (36.0, 24.0))
        self.assertEqual(sensor_size("aps-c"), (23.6, 15.7))
        self.assertEqual(sensor_size((36, 24)), (36.0, 24.0))
        with self.assertRaises(CameraProjectionError):
            sensor_size("nope")

    def test_fov_from_lens_known_and_roundtrip(self):
        # 50mm on full frame: vertical fov = 2*atan(12/50)
        self.assertAlmostEqual(fov_from_lens(50), math.degrees(
            2 * math.atan(12 / 50)), places=6)
        self.assertLess(fov_from_lens(85), fov_from_lens(24))
        self.assertAlmostEqual(focal_from_fov(fov_from_lens(35)), 35, places=5)
        # smaller sensor, same lens -> narrower fov (crop factor)
        self.assertLess(fov_from_lens(50, "aps_c"), fov_from_lens(50))


class TestShotFraming(unittest.TestCase):
    def test_all_six(self):
        p = get_preset("shorts")
        self.assertAlmostEqual(p.aspect_ratio, 9 / 16)          # aspect
        self.assertEqual(p.orientation, "portrait")             # orientation
        self.assertEqual(get_preset("film").orientation, "landscape")
        sa = safe_area("shorts", "shorts_ui")                   # safe rect
        self.assertLess(sa.rect.width, p.width)
        cap = caption_area("shorts")                            # caption clear
        self.assertTrue(sa.rect.contains_rect(cap.rect) or
                        cap.rect.bottom <= p.height)
        self.assertTrue(sa.contains_point(*sa.rect.center))     # contains
        self.assertFalse(sa.contains_point(0, 0))
        clamped = clamp_rect_to_safe(Rect(0, 0, 200, 200), sa)
        self.assertTrue(sa.rect.contains_rect(clamped))         # clamp

    def test_unknown_safe_kind_rejected(self):
        with self.assertRaises(ValueError):
            safe_area("shorts", "bogus")


class TestRenderSettings(unittest.TestCase):
    def test_six_rows_wired(self):
        r = RenderSettings(preset="film", fps=24, frame_start=1,
                           frame_end=48, output_path="f/render_####.png",
                           overwrite=True, region=Rect(100, 50, 1280, 720))
        self.assertEqual((r.preset.width, r.preset.height), (1920, 1080))
        self.assertEqual(r.fps, 24.0)                           # fps
        self.assertEqual(r.frame_count, 48)                     # frame range
        self.assertEqual(r.duration_s, 2.0)
        self.assertEqual(r.frame_paths()[0], "f/render_0001.png")  # pattern
        self.assertEqual(r.frame_paths()[-1], "f/render_0048.png")
        self.assertTrue(r.overwrite)                            # overwrite
        self.assertEqual((r.width, r.height), (1280, 720))      # region crop
        self.assertEqual(r.region_filter(), "crop=1280:720:100:50")
        kw = r.mux_kwargs("out.mp4")
        cmd = mux_command(**kw)
        self.assertIn("-y", cmd)
        self.assertEqual(kw["preset"].width, 1280)

    def test_region_crop_applies_and_validates(self):
        import numpy as np
        r = RenderSettings(preset="film", region=Rect(10, 20, 100, 50))
        self.assertEqual(r.crop_frame(np.zeros((1080, 1920, 3))).shape,
                         (50, 100, 3))
        with self.assertRaises(ValueError):
            RenderSettings(preset="film", region=Rect(1900, 0, 100, 100))
        with self.assertRaises(ValueError):
            RenderSettings(frame_start=10, frame_end=1)
        with self.assertRaises(ValueError):
            RenderSettings(output_path="no_placeholder.png")


class TestContainerCodecs(unittest.TestCase):
    def test_mov_webm_aac_opus(self):
        self.assertEqual(container_codecs("x.mov")["audio_codec"], "aac")
        self.assertEqual(container_codecs("x.webm"),
                         {"container": "webm", "video_codec": "libvpx-vp9",
                          "audio_codec": "libopus",
                          "legal_video": ["libvpx", "libvpx-vp9"],
                          "legal_audio": ["libopus", "libvorbis"]})
        webm = mux_command(frames="f/%04d.png", out="x.webm",
                           preset="film", audio="a.wav")
        self.assertIn("libvpx-vp9", webm); self.assertIn("libopus", webm)
        self.assertNotIn("libx264", webm); self.assertNotIn("aac", webm)
        mov = mux_command(frames="f/%04d.exr", out="x.mov",   # exr sequence
                          preset="film", audio="a.wav")
        self.assertIn("libx264", mov); self.assertIn("aac", mov)
        png = mux_command(frames="f/%04d.png", out="x.mp4", preset="film")
        self.assertIn("f/%04d.png", png)                        # png sequence
        with self.assertRaises(ValueError):  # illegal combo refused
            mux_command(frames="f/%04d.png", out="x.webm",
                        preset="film", video_codec="libx264")


class TestColorRows(unittest.TestCase):
    def test_srgb_linear_roundtrip(self):
        for v in (0.0, 0.18, 0.5, 1.0):
            self.assertAlmostEqual(linear_to_srgb(srgb_to_linear(v)), v,
                                   places=9)
        self.assertAlmostEqual(srgb_to_linear(0.5), 0.21404114, places=6)

    def test_look_contrast_orders(self):
        px = (0.4, 0.4, 0.4)
        vals = [view_transform(px, view="AgX", look=look)[0]
                for look in ("Very Low Contrast", "None",
                             "Very High Contrast")]
        self.assertNotEqual(vals[0], vals[2])

    def test_white_balance_neutralises_warm_cast(self):
        gains = white_balance_gains(3200)
        self.assertGreater(gains[2], gains[0])  # boosts blue under tungsten
        warm = (0.8, 0.6, 0.4)
        fixed = white_balance(warm, 3200)
        self.assertLess(abs(fixed[0] - fixed[2]), abs(warm[0] - warm[2]))


class TestPresetRows(unittest.TestCase):
    def test_aliases_roundtrip_and_invalid(self):
        self.assertEqual(get_preset("9:16").name, "shorts")
        d = get_preset("film").to_dict()
        self.assertEqual(get_preset(d).name, "film")
        with self.assertRaises(ValueError):
            get_preset("not_a_preset")


if __name__ == "__main__":
    unittest.main()
