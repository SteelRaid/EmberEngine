"""Wave18: whole-frame memo key vs contrib toggles + plain bypass.

Contrib (multilight ml_*, IBL w16_*, volume w17_*) swaps patched
surface/sky programs into the Renderer and toggles non-core
uniforms between frames. Wave17's memo key ignored all of that
(stale frame on toggle) and _gpu_geometry preferred the geometry
cache's plain flags over the contrib _plain_flags override (plain
groups ignored the swapped surface entirely). These tests mimic
that contract with patched stock shaders: no toggle -> memo hit,
pixel-identical; toggle -> miss, new pixels; toggle back ->
pixel-identical to the first frame.
"""
import os
import unittest
from importlib.resources import files

import numpy as np

from ashen_core import Camera, Material, Renderer, Scene, box
from ashen_core.renderer import _SKY_UNIFORMS, _SURFACE_UNIFORMS, _freeze_key

CAM = Camera.look_at((0, -6, 2), (0, 0, 0.5))


def plain_scene():
    # No maps/emissive/AO: every opaque group is plain-eligible.
    scene = Scene(fog=0)
    scene.add(box(2, 2, 1), Material("#b0603c"))
    scene.add(box(6, 6, 0.2), Material("#768d89"), position=(0, 0, -0.6))
    return scene


def _shader(name):
    return files("ashen_core").joinpath("shaders", name).read_text()


def _uniform_cache(program, names):
    cache = {}
    for name in names:
        try:
            cache[name] = program[name]
        except KeyError:
            pass
    return cache


def patched_surface(renderer):
    """Stock surface + contrib-style extra uniforms (tint toggle)."""
    frag = _shader("surface.frag")
    frag = frag.replace(
        "out vec4 out_color;",
        "uniform float w18_tint;\nuniform vec3 w18_tint_color;\n"
        "out vec4 out_color;", 1)
    frag = frag.replace(
        "out_color = vec4(rgb,out_alpha);",
        "out_color = vec4(mix(rgb, w18_tint_color, w18_tint),"
        " out_alpha);", 1)
    assert "w18_tint" in frag
    return renderer.ctx.program(
        vertex_shader=_shader("surface.vert"), fragment_shader=frag)


def patched_sky(renderer):
    frag = _shader("sky.frag")
    frag = frag.replace(
        "out vec4 out_color;",
        "uniform float w18_sky;\nout vec4 out_color;", 1)
    frag = frag.replace(
        "out_color = vec4(sky,1.0);",
        "out_color = vec4(mix(sky, vec3(1.0, 0.0, 1.0), w18_sky),"
        " 1.0);", 1)
    assert "w18_sky" in frag
    return renderer.ctx.program(
        vertex_shader=_shader("sky.vert"), fragment_shader=frag)


class Wave18MemoTests(unittest.TestCase):
    def test_wave18_memo_stock_repeat_pixel_identical(self):
        with Renderer(160, 120, 256, samples=1) as renderer:
            scene = plain_scene()
            first = renderer.render(scene, CAM)
            for _ in range(2):
                again = renderer.render(scene, CAM)
                np.testing.assert_array_equal(first, again)
            self.assertEqual(renderer.stats["frame_hits"], 2)
            self.assertGreater(renderer.stats["plain_draws"], 0)
            # No toggle: unmemoized render is pixel-identical too.
            os.environ["ASHEN_FRAME_CACHE"] = "0"
            try:
                unmemoized = renderer.render(scene, CAM)
            finally:
                os.environ.pop("ASHEN_FRAME_CACHE", None)
            np.testing.assert_array_equal(first, unmemoized)

    def test_wave18_memo_contrib_uniform_toggle(self):
        with Renderer(160, 120, 256, samples=1) as renderer:
            scene = plain_scene()
            stock = renderer.render(scene, CAM)
            plain_draws = renderer.stats["plain_draws"]
            self.assertGreater(plain_draws, 0)

            program = patched_surface(renderer)
            saved = (renderer.surface, renderer._u_surface)
            renderer.surface = program
            renderer._u_surface = _uniform_cache(
                program, _SURFACE_UNIFORMS)
            try:
                program["w18_tint"].value = 0.0
                program["w18_tint_color"].value = (1.0, 0.0, 0.0)
                tint_off = renderer.render(scene, CAM)
                # Swapped surface bypasses plain even without an
                # explicit _plain_flags override.
                self.assertEqual(renderer.stats["plain_draws"],
                                 plain_draws)
                hits = renderer.stats["frame_hits"]
                repeat = renderer.render(scene, CAM)
                np.testing.assert_array_equal(tint_off, repeat)
                self.assertEqual(renderer.stats["frame_hits"],
                                 hits + 1)
                # Toggle the contrib uniform: must miss, must change.
                program["w18_tint"].value = 0.85
                tint_on = renderer.render(scene, CAM)
                self.assertEqual(renderer.stats["frame_hits"],
                                 hits + 1)
                changed = int((np.abs(tint_on.astype(int)
                                       - tint_off.astype(int))
                               .max(axis=2) > 8).sum())
                self.assertGreater(changed, 1000)
                self.assertEqual(renderer.stats["plain_draws"],
                                 plain_draws)
                repeat_on = renderer.render(scene, CAM)
                np.testing.assert_array_equal(tint_on, repeat_on)
                # Toggle back: pixel-identical to the first frame.
                program["w18_tint"].value = 0.0
                back = renderer.render(scene, CAM)
                np.testing.assert_array_equal(tint_off, back)
            finally:
                renderer.surface, renderer._u_surface = saved
                program.release()
            restored = renderer.render(scene, CAM)
            np.testing.assert_array_equal(stock, restored)
            self.assertGreater(renderer.stats["plain_draws"],
                               plain_draws)

    def test_wave18_memo_plain_override_bypass(self):
        # The multilight contract: instance _plain_flags override
        # must win over the geometry cache's material plain flags
        # (no _NoPlainCache-style wrapper needed any more).
        with Renderer(160, 120, 256, samples=1) as renderer:
            scene = plain_scene()
            stock = renderer.render(scene, CAM)
            plain_draws = renderer.stats["plain_draws"]
            hits = renderer.stats["frame_hits"]
            renderer._plain_flags = lambda opaque: [False] * len(opaque)
            try:
                forced = renderer.render(scene, CAM)
                self.assertEqual(renderer.stats["frame_hits"], hits)
                self.assertEqual(renderer.stats["plain_draws"],
                                 plain_draws)
                diff = np.abs(forced.astype(int) - stock.astype(int))
                self.assertLessEqual(int(diff.max()), 1)
                repeat = renderer.render(scene, CAM)
                np.testing.assert_array_equal(forced, repeat)
                self.assertEqual(renderer.stats["frame_hits"],
                                 hits + 1)
            finally:
                del renderer._plain_flags
            back = renderer.render(scene, CAM)
            np.testing.assert_array_equal(stock, back)
            self.assertGreater(renderer.stats["plain_draws"],
                               plain_draws)

    def test_wave18_memo_sky_uniform_and_attr_env_toggles(self):
        with Renderer(160, 120, 256, samples=1) as renderer:
            scene = plain_scene()
            stock = renderer.render(scene, CAM)

            program = patched_sky(renderer)
            saved = (renderer.sky, renderer._u_sky,
                     renderer.background)
            renderer.sky = program
            renderer._u_sky = _uniform_cache(program, _SKY_UNIFORMS)
            renderer.background = renderer.ctx.vertex_array(program, [])
            try:
                program["w18_sky"].value = 0.0
                sky_off = renderer.render(scene, CAM)
                hits = renderer.stats["frame_hits"]
                program["w18_sky"].value = 1.0
                sky_on = renderer.render(scene, CAM)
                self.assertEqual(renderer.stats["frame_hits"], hits)
                self.assertFalse(np.array_equal(sky_off, sky_on))
                program["w18_sky"].value = 0.0
                np.testing.assert_array_equal(
                    sky_off, renderer.render(scene, CAM))
            finally:
                renderer.background.release()
                (renderer.sky, renderer._u_sky,
                 renderer.background) = saved
                program.release()
            np.testing.assert_array_equal(
                stock, renderer.render(scene, CAM))

            # Extra scene/renderer attributes and any ASHEN_* env
            # toggle are key state: change -> miss (same pixels,
            # core itself ignores them), repeat -> hit.
            for toggle in ("scene", "renderer", "env"):
                hits = renderer.stats["frame_hits"]
                if toggle == "scene":
                    scene.w18_volume_on = True
                elif toggle == "renderer":
                    renderer.w18_ibl_on = True
                else:
                    os.environ["ASHEN_W18_VOLUME"] = "1"
                try:
                    frame = renderer.render(scene, CAM)
                    np.testing.assert_array_equal(stock, frame)
                    self.assertEqual(renderer.stats["frame_hits"],
                                     hits, toggle)
                    renderer.render(scene, CAM)
                    self.assertEqual(renderer.stats["frame_hits"],
                                     hits + 1, toggle)
                finally:
                    if toggle == "scene":
                        del scene.w18_volume_on
                    elif toggle == "renderer":
                        del renderer.w18_ibl_on
                    else:
                        os.environ.pop("ASHEN_W18_VOLUME", None)
                renderer.render(scene, CAM)  # toggle-off frame


class Wave18FreezeKeyTests(unittest.TestCase):
    def test_wave18_memo_freeze_key(self):
        self.assertEqual(_freeze_key({"a": [1, 2.0]}),
                         _freeze_key({"a": (1, 2.0)}))
        self.assertNotEqual(_freeze_key(True), _freeze_key(1))
        self.assertNotEqual(
            _freeze_key(np.array([1.0, 2.0])),
            _freeze_key(np.array([1.0, 3.0])))
        self.assertEqual(
            _freeze_key(np.array([1.0, 2.0])),
            _freeze_key(np.array([1.0, 2.0])))


if __name__ == "__main__":
    unittest.main()
