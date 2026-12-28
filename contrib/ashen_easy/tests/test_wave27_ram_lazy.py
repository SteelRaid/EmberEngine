"""Wave27 RAM: lazy package inits -- no feature removed, light import.

Subprocess legs assert a fresh interpreter importing ashen_easy /
ashen_core loads no numpy/moderngl/Pillow/submodule, and that every
__all__ name still resolves to the real object.  In-process legs
assert identity with the owning submodule's object.
  PYTHONPATH=contrib:"Ashen Core/src" python3 -m unittest \
      ashen_easy.tests.test_wave27_ram_lazy
"""
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EASY))
sys.path.insert(0, os.path.join(EASY, ".."))
sys.path.insert(0, os.path.join(ROOT, "Ashen Core", "src"))

import ashen_easy  # noqa: E402
import ashen_core  # noqa: E402


def fresh(code):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        os.path.join(EASY, ".."), os.path.join(ROOT, "Ashen Core", "src"),
        os.path.expanduser("~/.local/lib/python3.12/site-packages")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=env, timeout=300)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


class TestLazyImport(unittest.TestCase):
    def test_import_easy_loads_nothing_heavy(self):
        out = fresh(
            "import json,sys; import ashen_easy;"
            "print(json.dumps({'heavy':[m for m in ('numpy','moderngl','PIL',"
            "'ashen_core','ashen_easy.golden','ashen_easy.scene_easy',"
            "'ashen_easy.text3d','ashen_easy.mesh_ops') if m in sys.modules],"
            "'modules':len(sys.modules)}))")
        self.assertEqual(out["heavy"], [])
        self.assertLess(out["modules"], 90)

    def test_import_core_loads_nothing_heavy(self):
        out = fresh(
            "import json,sys; import ashen_core;"
            "print(json.dumps({'heavy':[m for m in ('numpy','moderngl','PIL',"
            "'ashen_core.scene','ashen_core.renderer','ashen_core.output',"
            "'ashen_core.geometry') if m in sys.modules]}))")
        self.assertEqual(out["heavy"], [])

    def test_check_stays_light(self):
        out = fresh(
            "import json,sys; from ashen_easy import check;"
            "ok=check({'items':[{'shape':'sphere','radius':0.6,"
            "'at':[0,0,1],'color':'gold'}]})['ok'];"
            "print(json.dumps({'ok':ok,'numpy':'numpy' in sys.modules,"
            "'moderngl':'moderngl' in sys.modules}))")
        self.assertTrue(out["ok"])
        self.assertFalse(out["numpy"])
        self.assertFalse(out["moderngl"])

    def test_scene_only_skips_renderer_and_pil(self):
        out = fresh(
            "import json,sys; from ashen_core import Scene;"
            "print(json.dumps({'scene':Scene.__name__,"
            "'renderer':'ashen_core.renderer' in sys.modules,"
            "'pil':'PIL' in sys.modules,'moderngl':'moderngl' in sys.modules}))")
        self.assertEqual(out["scene"], "Scene")
        self.assertFalse(out["renderer"] or out["pil"] or out["moderngl"])


class TestSurfaceIntact(unittest.TestCase):
    def test_every_easy_all_name_resolves(self):
        for name in ashen_easy.__all__:
            self.assertIsNotNone(getattr(ashen_easy, name), name)
        self.assertEqual(sorted(ashen_easy.__dir__()),
                         sorted(set(ashen_easy.__dir__())))
        for name in ashen_easy.__all__:
            self.assertIn(name, ashen_easy.__dir__())

    def test_every_core_all_name_resolves(self):
        for name in ashen_core.__all__:
            self.assertIsNotNone(getattr(ashen_core, name), name)

    def test_identity_with_owning_submodule(self):
        from ashen_easy import golden, scene_easy, text3d
        self.assertIs(ashen_easy.make_scene, golden.make_scene)
        self.assertIs(ashen_easy.COLORS, scene_easy.COLORS)
        self.assertIs(ashen_easy.text_object, text3d.text_object)
        from ashen_core import renderer, scene
        self.assertIs(ashen_core.Renderer, renderer.Renderer)
        self.assertIs(ashen_core.Scene, scene.Scene)

    def test_unknown_attribute_raises(self):
        with self.assertRaises(AttributeError):
            getattr(ashen_easy, "no_such_name_wave27")
        with self.assertRaises(AttributeError):
            getattr(ashen_core, "no_such_name_wave27")

    def test_ai_native_lazy_module_resolves(self):
        # In __all__ but missing from the old lazy set (wave27 fix).
        self.assertTrue(hasattr(ashen_easy.ai_native, "__name__"))

    def test_golden_path_still_builds(self):
        spec = {"lighting": "sunset", "items": [
            {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1],
             "color": "gold"}]}
        self.assertTrue(ashen_easy.check(spec)["ok"])
        scene, camera = ashen_easy.make_scene(spec)
        self.assertGreaterEqual(len(scene.objects), 2)
        self.assertIsNotNone(camera)

    def test_api_snapshot_fingerprints_lazy_surface(self):
        from ashen_easy import api_stability as api
        entries = api.snapshot()["entries"]
        self.assertEqual(set(entries), set(ashen_easy.__all__))
        self.assertTrue(entries["make_scene"]["fingerprint"])
        self.assertEqual(entries["make_scene"]["kind"], "function")


class TestRendererRam(unittest.TestCase):
    """GL legs: run under xvfb-run; skipped without a GL context."""

    def _renderer(self):
        from ashen_core import Renderer
        try:
            return Renderer(320, 240, 256, samples=2)
        except Exception as exc:  # no GL in this environment
            self.skipTest(f"no GL context: {exc}")

    def _scene(self, reflection_z=None):
        from ashen_core import Camera, Material, Scene, box
        scene = Scene(fog=0, reflection_z=reflection_z)
        scene.add(box(2, 2, 1), Material("#b0603c", grain=0.4))
        scene.add(box(6, 6, 0.2), Material("#768d89"),
                  position=(0, 0, -0.6))
        return scene, Camera.look_at((0, -6, 2), (0, 0, 0.5))

    def test_lazy_programs_compile_on_need_only(self):
        renderer = self._renderer()
        try:
            for name in ("plain", "minpass", "prepass", "prepass_plain"):
                self.assertNotIn(name, renderer.__dict__, name)
            self.assertIs(renderer.caster_depth, renderer.shadow)
            scene, cam = self._scene()
            first = renderer.render(scene, cam)
            self.assertNotIn("plain", renderer.__dict__)
            self.assertNotIn("prepass", renderer.__dict__)
            # Reflection frame compiles the mirror plain program.
            renderer.render(*self._scene(reflection_z=0.0))
            self.assertIn("plain", renderer.__dict__)
            # Frame memo: repeat hits while caller holds the image,
            # and a mutated returned image is never served stale.
            again = renderer.render(scene, cam)
            hits = renderer.stats["frame_hits"]
            third = renderer.render(scene, cam)
            self.assertEqual(renderer.stats["frame_hits"], hits + 1)
            self.assertTrue((again == third).all())
            third[:] = 0
            fourth = renderer.render(scene, cam)
            self.assertTrue((fourth == first).all())
        finally:
            renderer.close()

    def test_rust_pack_threshold(self):
        from ashen_core import renderer as renderer_mod
        if renderer_mod._RUST_PACK_LIB is not None:
            self.skipTest("rust pack already loaded in this process")
        self.assertIsNone(renderer_mod._rust_pack_lib(100))
        self.assertFalse(renderer_mod._RUST_PACK_TRIED)


if __name__ == "__main__":
    unittest.main()
