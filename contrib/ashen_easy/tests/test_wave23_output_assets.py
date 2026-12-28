"""Wave23: 12 Output/VSE+Assets rows (mirror of proof asserts)."""
import shutil, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import output as o
from ashen_easy import assets as A
from ashen_easy.timeline import Timeline, TimelineError, audio_strip

class Wave23(unittest.TestCase):
    def test_01_named_looks_overrides(self):
        self.assertEqual(o.get_look("glow", glow_strength=0.1).glow_strength, 0.1)
        self.assertEqual(o.get_look("glow").glow_strength, 0.55)
        self.assertTrue(o.get_look("clean").is_identity)
    def test_02_look_dict_roundtrip(self):
        look = o.get_look({"glow_strength": 0.5, "vignette_strength": 0.3})
        self.assertEqual(o.get_look(look.to_dict()), look)
    def test_03_glow_radius_scales(self):
        self.assertIn("gblur=sigma=36", o.filter_complex("shorts", "glow"))
        self.assertIn("gblur=sigma=72", o.filter_complex("shorts_4k", "glow"))
    def test_04_clean_simple_graph(self):
        g = o.filter_complex("film", "clean")
        self.assertNotIn("split", g); self.assertIn("scale=1920:1080", g)
    def test_05_film_no_audio(self):
        j = " ".join(o.mux_command(frames="render.mov", out="film.mp4", preset="film"))
        self.assertNotIn("1:a:0", j); self.assertIn("-r 24", j)
    def test_06_still_needs_duration(self):
        with self.assertRaises(ValueError):
            o.mux_command(frames="poster.png", out="x.mp4")
        self.assertIn("-loop", o.mux_command(frames="poster.png", out="x.mp4", duration_s=5))
    def test_07_normalize_overwrite(self):
        cmd = o.mux_command(frames="f/%04d.png", audio="a.wav", out="x.mp4",
                            overwrite=True, normalize_audio=True)
        self.assertIn("-y", cmd)
        self.assertTrue(any("loudnorm=I=-14" in p for p in cmd))
    def test_08_command_quoted(self):
        t = o.mux_command_str(frames="my frames/%06d.png", out="my short.mp4")
        self.assertIn("'my short.mp4'", t)
    def test_09_queued_transition(self):
        with self.assertRaises(TimelineError):
            Timeline().crossfade(seconds=0.5).video("a.mp4", seconds=2)
        tl = Timeline(fps=30).video("a.mp4", seconds=2).crossfade(seconds=0.5).video("b.mp4", seconds=2)
        self.assertEqual(tl.validate(), [])
    def test_10_fade_audio(self):
        f = audio_strip("music", fade_in_frames=30, fade_out_frames=60
                        ).ffmpeg_filters(fps=30, duration_frames=300)
        self.assertIn("afade=t=in:st=0:d=1", f)
        self.assertIn("afade=t=out:st=8:d=2", f)
    def test_11_fix_missing_saves(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "assets"; (root / "audio").mkdir(parents=True)
            (root / "audio" / "rain_loop.wav").write_bytes(b"RIFF rain")
            A.catalog(root, hash_files=True).save()
            true = Path(d) / "true"; true.mkdir()
            shutil.copy(root / "audio" / "rain_loop.wav", true / "rain_loop.wav")
            (root / "audio" / "rain_loop.wav").unlink()
            rep = A.fix_missing(root / A.CATALOG_FILENAME, search_in=[true])
            self.assertEqual(rep["relinked"][0]["how"], "sha256")
            self.assertTrue(rep["saved"])
    def test_12_bare_paths_relink(self):
        with tempfile.TemporaryDirectory() as d:
            tex = Path(d) / "textures"; tex.mkdir()
            (tex / "wood.png").write_bytes(b"wood")
            r = A.relink_references(["old/wood.png", "old/ghost.png"], [tex])
            self.assertEqual(r["mapping"]["old/wood.png"], str(tex / "wood.png"))
            self.assertEqual(r["still_missing"], ["old/ghost.png"])

if __name__ == "__main__":
    unittest.main()
