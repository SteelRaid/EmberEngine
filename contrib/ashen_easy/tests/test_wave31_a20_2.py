"""Wave31 A20-2: lazy surface/plain_nomirror + evict-on-miss.

Run: PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:\
Ashen Core/src" xvfb-run -a python3 -m pytest \
  contrib/ashen_easy/tests/test_wave31_a20_2.py -q
(or plain unittest; GL tests skip without a display/moderngl.)
"""
import hashlib
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "..", "Ashen Core", "src"))
_local = os.path.expanduser("~/.local/lib/python3.12/site-packages")
if os.path.isdir(_local):
    sys.path.insert(0, _local)


def _plain_scene(shift=0.0):
    from ashen_core import Camera, Material, Scene, Sun, box, cylinder
    scene = Scene(sun=Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)),
                  ambient=0.3, fog=0.012, horizon=(0.95, 0.62, 0.42),
                  zenith=(0.18, 0.22, 0.42))
    scene.add(box(24, 24, 0.2), Material("#8a9a8b", roughness=0.9),
              (0, 0, -0.2), casts_shadow=False)
    scene.add(box(3, 3, 0.4), Material("#bc552c", roughness=0.9),
              (shift, 0, 0.2))
    scene.add(cylinder(0.45, 1.8, 48), Material("#448380", roughness=0.9),
              (1.3, 0.4, 0.4))
    return scene, Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40)


def _sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


@unittest.skipUnless(os.environ.get("DISPLAY"), "needs DISPLAY (xvfb)")
class TestLazyPrograms(unittest.TestCase):
    def test_plain_scene_never_compiles_surface(self):
        from ashen_core import Renderer
        with Renderer(320, 180, 512, samples=2) as renderer:
            self.assertNotIn("surface", renderer.__dict__)
            self.assertNotIn("plain_nomirror", renderer.__dict__)
            image = renderer.render(*_plain_scene())
            self.assertNotIn("surface", renderer.__dict__)
            self.assertIn("plain_nomirror", renderer.__dict__)
            self.assertGreater(renderer.stats["plain_draws"], 0)
            # Accessing .surface compiles the stock program; the
            # same scene then renders pixel-identically.
            stock = renderer.surface
            self.assertIs(renderer.__dict__["_stock_surface"], stock)
            image2 = renderer.render(*_plain_scene())
            self.assertEqual(_sha(image), _sha(image2))

    def test_textured_scene_compiles_surface_not_plain_nomirror(self):
        from ashen_core import Material, Renderer, Texture
        scene, camera = _plain_scene()
        tex = Texture(2, 2, bytes([255, 0, 0, 0, 255, 0,
                                   0, 0, 255, 255, 255, 0]), 3)
        scene.objects[1].material = Material(
            "#ffffff", roughness=0.8, texture=tex)
        with Renderer(320, 180, 512, samples=1) as renderer:
            renderer.render(scene, camera)
            self.assertIn("surface", renderer.__dict__)
            # Ground group is plain, so plain_nomirror also compiles;
            # a fully non-plain scene is covered by pixel_compat.
            self.assertIn("plain_nomirror", renderer.__dict__)

    def test_pixel_compat_never_compiles_plain_nomirror(self):
        from ashen_core import Renderer
        with Renderer(320, 180, 512, samples=2,
                      pixel_compat=True) as renderer:
            renderer.render(*_plain_scene())
            self.assertIn("surface", renderer.__dict__)
            self.assertNotIn("plain_nomirror", renderer.__dict__)

    def test_swapped_surface_forces_plain_off(self):
        from ashen_core import Renderer
        with Renderer(320, 180, 512, samples=1) as renderer:
            stock = renderer.surface  # compile stock first
            saved_u = renderer._u_surface
            # Swap in a second stock-identical program object: plain
            # must turn off (contrib uniforms would be ignored).
            from importlib.resources import files
            shaders = files("ashen_core").joinpath("shaders")
            renderer.surface = renderer.ctx.program(
                vertex_shader=shaders.joinpath("surface.vert").read_text(),
                fragment_shader=shaders.joinpath(
                    "surface.frag").read_text())
            try:
                before = renderer.stats["plain_draws"]
                renderer.render(*_plain_scene(0.1))
                self.assertEqual(renderer.stats["plain_draws"], before)
            finally:
                renderer.surface.release()
                renderer.surface = stock
                renderer._u_surface = saved_u
            renderer.render(*_plain_scene(0.2))
            self.assertGreater(renderer.stats["plain_draws"], before)

    def test_geometry_miss_evicts_old_pack(self):
        from ashen_core import Renderer
        with Renderer(320, 180, 512, samples=1) as renderer:
            renderer.render(*_plain_scene())
            first = renderer._geometry_cache["value"]
            renderer.render(*_plain_scene(0.3))  # moved: miss
            second = renderer._geometry_cache["value"]
            self.assertIsNot(first, second)
            # GPU entry refs pin only the current result.
            refs = [e["refs"] for e in renderer._gpu_cache.values()]
            self.assertTrue(all(r is second or r is None for r in refs))
            # Camera-only repeat still hits and is identical.
            scene, camera = _plain_scene(0.3)
            a = renderer.render(scene, camera)
            b = renderer.render(scene, camera)
            self.assertEqual(_sha(a), _sha(b))


class TestGoldenLazyCli(unittest.TestCase):
    def test_cli_easy_not_loaded_at_golden_import(self):
        # Fresh interpreter: importing golden must not load cli_easy;
        # check() loads it (cached) and still validates.
        import subprocess
        root = os.path.join(os.path.dirname(__file__), "..", "..", "..")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = os.pathsep.join([
            os.path.join(root, "contrib"),
            os.path.join(root, "Ashen Core", "src")])
        code = (
            "import sys\n"
            "from ashen_easy import golden\n"
            "assert 'ashen_easy.cli_easy' not in sys.modules, 'eager'\n"
            "r = golden.check({'items': [{'shape': 'sphere'}]})\n"
            "assert r['ok'], r\n"
            "assert 'ashen_easy.cli_easy' in sys.modules\n"
            "scene, cam = golden.make_scene("
            "{'items': [{'shape': 'box'}]})\n"
            "assert len(scene.objects) >= 1\n"
            "print('ok')\n")
        proc = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, env=env,
                              timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("ok", proc.stdout)


if __name__ == "__main__":
    unittest.main()
