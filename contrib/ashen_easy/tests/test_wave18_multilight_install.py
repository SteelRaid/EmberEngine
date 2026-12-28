"""Wave18: multilight _STOCK_BLOCK vs real surface.frag + install toggle.

Regression: core moved to shadow_grad visibility + wave16 ndh/exp2
shine, multilight still anchored on shadow_plane + pow, so
install_multilight(renderer, rig) raised on the stock shader and the
toggle was dead. Also _SURFACE_UNIFORMS missed the caster/shadow-grad
uniforms, so a swapped-in program never received them.

No-GL tests pin the anchors to the real files on disk (drift fails
here, not at install time). The GL test does the real toggle on a
real Renderer: stock -> install -> set_lights([]) -> set_lights(rig)
-> restore -> install again -> restore, exact-pixel where the
contract says exact (empty rig = stock fallback, restore = stock).

Run (real GL, headless):
  xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
    /tmp/ashen-venv/bin/python -m unittest \
    contrib.ashen_easy.tests.test_wave18_multilight_install -v
Without moderngl/ashen_core the GL test skips; anchor tests still run.
"""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (ROOT / "contrib", ROOT / "Ashen Core" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ashen_easy import multilight as ml  # noqa: E402

FRAG = ROOT / "Ashen Core" / "src" / "ashen_core" / "shaders" / "surface.frag"
RENDERER = ROOT / "Ashen Core" / "src" / "ashen_core" / "renderer.py"


class TestStockBlockVsRealFrag(unittest.TestCase):
    def test_stock_block_matches_real_surface_frag_once(self):
        frag = FRAG.read_text()
        self.assertEqual(frag.count(ml._STOCK_BLOCK), 1,
                         "_STOCK_BLOCK stale vs surface.frag")
        self.assertNotIn("shadow_plane", ml._STOCK_BLOCK)
        self.assertIn("visibility(shadow_uv, shadow_grad)", ml._STOCK_BLOCK)

    def test_patch_real_frag_keeps_stock_fallback_verbatim(self):
        patched = ml.patch_surface_fragment(FRAG.read_text())
        self.assertIn("if (ml_count > 0)", patched)
        self.assertIn("ashen_multilight(world_pos, n, v, base", patched)
        self.assertIn("else if (nl > 0.0 && power > 0.0)", patched)
        # wave16 shine + shadow_grad survive in the ml_count==0 branch
        self.assertIn("exp2(log2(ndh)", patched)
        self.assertEqual(patched.count("visibility(shadow_uv, shadow_grad)"), 1)
        self.assertNotIn("shadow_plane", patched)
        with self.assertRaises(ValueError):
            ml.patch_surface_fragment(patched)

    def test_surface_uniforms_cover_renderer_list(self):
        tree = ast.parse(RENDERER.read_text())
        tuples = {}
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            name = getattr(node.targets[0], "id", None)
            if name in ("_PLAIN_UNIFORMS", "_SURFACE_UNIFORMS"):
                tuples[name] = node.value

        def strings(node):
            if isinstance(node, ast.Tuple):
                return [elt.value for elt in node.elts]
            if isinstance(node, ast.BinOp):  # _PLAIN_UNIFORMS + (...)
                return strings(node.left) + strings(node.right)
            if isinstance(node, ast.Name):
                return strings(tuples[node.id])
            raise AssertionError(f"unexpected uniforms expr: {ast.dump(node)}")

        core = strings(tuples["_SURFACE_UNIFORMS"])
        missing = [n for n in core if n not in ml._SURFACE_UNIFORMS]
        self.assertEqual(missing, [],
                         "multilight _u_surface cache misses core uniforms")


class TestRealInstallToggle(unittest.TestCase):
    def test_install_set_lights_restore_toggle_real_gl(self):
        try:
            import numpy as np
            from ashen_core.renderer import Renderer
            from ashen_easy.scene_easy import EasyScene
        except Exception as exc:  # no GL stack in this interpreter
            self.skipTest(f"real GL unavailable: {exc}")

        easy = EasyScene(lighting="dramatic", ground="grey", ground_size=30,
                         camera="hero", target=(0, 0, 0.7), distance=9.5)
        easy.sphere(radius=0.85, at=(-1.5, 0, 0), color="grey",
                    material="glossy")
        easy.sphere(radius=0.65, at=(0.1, 0.9, 0), color="grey",
                    material="matte")
        easy.sphere(radius=0.75, at=(1.6, -0.2, 0), color="grey",
                    material="glossy")
        easy.box(size=(0.9, 0.9, 1.6), at=(0.2, 2.2, 0), color="grey")
        scene, camera = easy.build()
        scene.ambient = 0.05
        scene.fog = 0.0
        lights = ml.proof_lights()

        def maxdiff(a, b):
            return int(np.abs(a.astype(int) - b.astype(int)).max())

        def meandiff(a, b):
            return float(np.abs(a.astype(int) - b.astype(int)).mean())

        try:
            renderer_ctx = Renderer(width=320, height=180, shadow_size=512)
        except Exception as exc:
            self.skipTest(f"real GL context unavailable: {exc}")
        with renderer_ctx as renderer:
            stock_program = renderer.surface
            stock_u = renderer._u_surface
            stock = renderer.render(scene, camera)

            handle = ml.install_multilight(renderer, lights)
            self.assertIsNot(renderer.surface, stock_program)
            for name in ("caster_depth_map", "shadow_grad_k",
                         "shadow_unscale", "shadow_size_f"):
                self.assertIn(name, renderer._u_surface)
            multi = renderer.render(scene, camera)
            self.assertGreater(meandiff(multi, stock), 5.0)
            img = multi.astype(int)
            magenta = float((img[:, :160, 0] > img[:, :160, 2] + 30).mean())
            cyan = float((img[:, 160:, 2] > img[:, 160:, 0] + 40).mean())
            self.assertGreater(magenta, 0.03)
            self.assertGreater(cyan, 0.03)

            handle.set_lights([])  # ml_count==0: stock sun fallback
            self.assertEqual(maxdiff(renderer.render(scene, camera),
                                     stock), 0)
            handle.set_lights(lights)  # toggle back on, same frame
            self.assertEqual(maxdiff(renderer.render(scene, camera),
                                     multi), 0)
            handle.restore()
            self.assertIs(renderer.surface, stock_program)
            self.assertIs(renderer._u_surface, stock_u)
            self.assertEqual(maxdiff(renderer.render(scene, camera),
                                     stock), 0)

            # Second install (fresh program) reproduces multi exactly:
            # no stale VAO / plain-flag / frame-memo state from round 1.
            with ml.install_multilight(renderer, lights, shadows=True):
                shadowed = renderer.render(scene, camera)
            self.assertGreater(meandiff(shadowed, stock), 5.0)
            self.assertIs(renderer.surface, stock_program)
            self.assertEqual(maxdiff(renderer.render(scene, camera),
                                     stock), 0)
            with ml.install_multilight(renderer, lights):
                self.assertEqual(maxdiff(renderer.render(scene, camera),
                                         multi), 0)
            self.assertEqual(maxdiff(renderer.render(scene, camera),
                                     stock), 0)


if __name__ == "__main__":
    unittest.main()
