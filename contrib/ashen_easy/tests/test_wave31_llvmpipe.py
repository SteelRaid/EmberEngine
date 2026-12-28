"""Wave31 llvmpipe row: REAL engine scene on llvmpipe, not a cube.

Ties the breadth row to (a) source guard: llvmpipe_render must go
through golden.make_scene + ashen_core Renderer, with no standalone
moderngl context/shader of its own; (b) live render in a subprocess
with LIBGL_ALWAYS_SOFTWARE=1 (xvfb-run when no DISPLAY), asserting
the GL_RENDERER reported by the rendering context is llvmpipe, the
scene is a multi-object engine scene, and moving/recolouring an
object changes the pixels (scene-driven, not static).

Run: PYTHONPATH=contrib python3 -m unittest \
  contrib.ashen_easy.tests.test_wave31_llvmpipe
Skips (never fakes) when moderngl/xvfb are unavailable.
"""
import inspect, json, os, shutil, subprocess, sys, tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EASY, ".."))
from ashen_easy import wave27_easyapi as W  # noqa: E402


class TestLlvmpipeSourceGuard(unittest.TestCase):
    def test_no_standalone_cube_engine_path(self):
        src = inspect.getsource(W.llvmpipe_render)
        self.assertNotIn("create_standalone_context", src)
        self.assertNotIn("vertex_shader", src)
        self.assertIn("golden.make_scene", src)
        self.assertIn("ashen_core.renderer", src)
        self.assertIn("renderer.device", src)
        self.assertIn("LIBGL_ALWAYS_SOFTWARE", src)


_CHILD = r"""
import copy, json, os, sys
sys.path.insert(0, sys.argv[1])
from ashen_easy.wave27_easyapi import llvmpipe_render
out_dir = sys.argv[2]
main = llvmpipe_render(os.path.join(out_dir, "main.png"),
                       width=320, height=180)
spec = copy.deepcopy(main["spec"])
spec["items"][0]["color"] = "lapis"
spec["items"][0]["at"] = [-1.8, 0, 0.85]
var = llvmpipe_render(os.path.join(out_dir, "var.png"),
                      width=320, height=180, spec=spec)
from PIL import Image
import numpy as np
a = np.asarray(Image.open(main["png"])).astype(int)
b = np.asarray(Image.open(var["png"])).astype(int)
main["variant_pixels_differing_pct"] = round(
    float((np.abs(a-b).max(axis=2) > 8).mean()) * 100, 3)
print(json.dumps(main))
"""


class TestLlvmpipeEngineRender(unittest.TestCase):
    def test_engine_scene_on_llvmpipe(self):
        contrib = os.path.join(EASY, "..")
        env = dict(os.environ, LIBGL_ALWAYS_SOFTWARE="1",
                   LP_NUM_THREADS="2")
        # moderngl may live in ~/.local site-packages (not on the
        # bare python3 path on this box).
        extra = os.path.expanduser(
            "~/.local/lib/python3.12/site-packages")
        env["PYTHONPATH"] = os.pathsep.join(
            [contrib, extra, env.get("PYTHONPATH", "")])
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, "-c", _CHILD, contrib, td]
            if not env.get("DISPLAY"):
                if not shutil.which("xvfb-run"):
                    self.skipTest("no DISPLAY and no xvfb-run")
                cmd = ["xvfb-run", "-a"] + cmd
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=300, env=env)
            if p.returncode != 0 and "moderngl" in (
                    p.stdout + p.stderr):
                self.skipTest("moderngl unavailable: "
                              + (p.stderr or p.stdout)[-300:])
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            r = json.loads(p.stdout.strip().splitlines()[-1])
            self.assertTrue(os.path.getsize(
                os.path.join(td, "main.png")) > 1000)
        self.assertTrue(r["engine_scene"])
        self.assertEqual(r["renderer_class"],
                         "ashen_core.renderer.Renderer")
        self.assertEqual(r["libgl_always_software"], "1")
        self.assertIn("llvmpipe", r["gl_renderer"].lower())
        self.assertTrue(r["is_llvmpipe"])
        self.assertGreaterEqual(r["scene_objects"], 5)
        self.assertGreater(r["scene_triangles"], 1000)
        self.assertGreater(r["unique_colors_sampled_step7"], 200)
        self.assertGreater(r["nonblack_pct"], 90)
        self.assertGreater(r["variant_pixels_differing_pct"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
