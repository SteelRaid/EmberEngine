"""PIXEL compat: Renderer(pixel_compat=True) is pixel-identical to
upstream Ashen (git HEAD); default off still differs (wave30).

ABBA blocks (upstream, compat, compat, upstream), fresh Renderer per
block, identical Scene/Camera objects, hostile ASHEN_* speed toggles
forced on -- the flag must override parity/early-out/shader-resolve/
prepass/cull/caches/Rust. PASS rule: pixdiff max 0, else fail.

Run: PYTHONPATH=contrib:$HOME/.local/lib/python3.12/site-packages \\
    xvfb-run -a python3 -m unittest \\
    contrib.ashen_easy.tests.test_pixel_compat
Proof: contrib/ashen_easy/proof_pixel_compat.py ->
    proof/pixel_compat_abba.json/.md
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
EASY = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EASY))
sys.path.insert(0, os.path.join(EASY, ".."))
sys.path.insert(0, os.path.join(ROOT, "Ashen Core", "src"))

HOSTILE_ENV = {
    "ASHEN_SHADOW_PARITY": "1",
    "ASHEN_SHADOW_EARLYOUT": "1",
    "ASHEN_SHADER_RESOLVE": "1",
    "ASHEN_DEPTH_PREPASS": "1",
    "ASHEN_BACKFACE_CULL": "1",
    "ASHEN_FRAME_CACHE": "1",
    "ASHEN_GEOMETRY_CACHE": "1",
    "ASHEN_GPU_CACHE": "1",
    "ASHEN_SHADOW_CACHE": "1",
    "ASHEN_SHADOW_REGION": "1",
    "ASHEN_SHADOW_SCISSOR": "1",
    "ASHEN_RUST_PACK": "1",
    "ASHEN_LIT_FASTPATH": "1",
}


def _gl_available():
    try:
        import moderngl  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("DISPLAY"))


@unittest.skipUnless(_gl_available(),
                     "needs moderngl + DISPLAY (xvfb-run)")
class TestPixelCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved_env = {k: os.environ.get(k) for k in HOSTILE_ENV}
        os.environ.update(HOSTILE_ENV)
        import ashen_core as fork
        from ashen_core.examples import SCENES
        from ashen_easy import benchmark_abba
        cls.fork = fork
        cls.scenes = SCENES
        cls.upstream = benchmark_abba.load_upstream()

    @classmethod
    def tearDownClass(cls):
        for key, value in cls._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _block(self, module, frames, compat, width=320, height=180,
               shadow=1024, samples=4, shadows=True):
        kwargs = {"pixel_compat": True} if compat else {}
        images = []
        with module.Renderer(width, height, shadow, samples=samples,
                             **kwargs) as renderer:
            for scene, camera in frames:
                images.append(renderer.render(scene, camera,
                                              shadows=shadows))
            stats = getattr(renderer, "stats", None)
        return images, stats

    def _assert_abba_max0(self, frames, **kwargs):
        import numpy as np
        arms = {}
        stats = None
        for name, module, compat in (
                ("upstream", self.upstream, False),
                ("compat", self.fork, True),
                ("compat", self.fork, True),
                ("upstream", self.upstream, False)):
            images, block_stats = self._block(module, frames, compat,
                                              **kwargs)
            arms.setdefault(name, []).append(images)
            if compat:
                stats = block_stats
        for rep in range(2):
            for i in range(len(frames)):
                diff = np.abs(arms["upstream"][rep][i].astype(int)
                              - arms["compat"][rep][i].astype(int))
                self.assertEqual(int(diff.max()), 0)
                self.assertEqual(int((diff.max(axis=2) > 0).sum()), 0)
        return stats

    def test_builtin_scenes_max0(self):
        for name in ("colonnade", "courtyard", "mobile", "meridian"):
            with self.subTest(scene=name):
                frames = [self.scenes[name](2.5),
                          self.scenes[name](2.5 + 1 / 24)]
                stats = self._assert_abba_max0(frames)
                # No early-out/caches/plain/prepass in compat measure.
                self.assertEqual(stats["frame_hits"], 0)
                self.assertEqual(stats["shadow_hits"], 0)
                self.assertEqual(stats["gpu_hits"], 0)
                self.assertEqual(stats["plain_draws"], 0)
                self.assertEqual(stats["prepass_draws"], 0)
                self.assertEqual(stats["shadow_min_builds"], 0)
                self.assertEqual(stats["shadow_region_draws"], 0)
                self.assertEqual(stats["shadow_draws"], len(frames))

    def test_colonnade_samples_and_shadows_off_max0(self):
        frames = [self.scenes["colonnade"](2.5)]
        self._assert_abba_max0(frames, samples=1)
        self._assert_abba_max0(frames, samples=2)
        self._assert_abba_max0(frames, shadows=False)

    def test_sky_only_max0(self):
        from ashen_core import Camera, Scene
        frames = [(Scene(), Camera.look_at((0, -5, 2), (0, 0, 1), 43))]
        self._assert_abba_max0(frames)

    def test_default_off_still_differs(self):
        import numpy as np
        scene, camera = self.scenes["colonnade"](2.5)
        up, _ = self._block(self.upstream, [(scene, camera)], False)
        with self.fork.Renderer(320, 180, 1024, samples=4) as renderer:
            self.assertIs(renderer.pixel_compat, False)
            default = renderer.render(scene, camera)
        diff = np.abs(up[0].astype(int) - default.astype(int))
        self.assertGreater(int(diff.max()), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
