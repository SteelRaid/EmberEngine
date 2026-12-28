"""Wave16 A16 tests: linear shader patches, AgX parity, graph/budget,
matte+AOV linear grade, alignment, and a small real GL linear render
(skipped only if no GL context can be created in this environment).
Run: xvfb-run -a python3 -m unittest tests.test_wave16_a16_linear_graph
(from contrib/ashen_easy) or python3 tests/test_wave16_a16_linear_graph.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE.parent))

import color_management as cm  # noqa: E402
import wave16_a16_linear_graph as w  # noqa: E402

SURFACE_SNIPPET = """
void main() {
    vec3 radiance = vec3(2.0, 0.5, 0.1);
    vec3 tonemapped = 1.0-exp(-max(radiance,vec3(0)));
    // x^(1/2.2) approximation comment
    vec3 ts = sqrt(tonemapped);
    vec3 rgb = ts*(1.259852+ts*(-0.629925+ts*(0.591581-0.222326*ts)));
    if (fog_density != 0.0)
        rgb = mix(horizon,rgb,exp(-fog_density*eye_dist));
    vec3 behind = textureLod(scene_map,uv,1.0).rgb;
    vec3 tint = pow(mix(vec3(1.0),attenuation_v,
                        1.0-exp(-pbr_b_v.w*1.5)),vec3(1.0/2.2));
    vec3 reflected = texture(mirror_map,uv).rgb;
    out_color = vec4(rgb,1.0);
}
"""


class TestWave16A16(unittest.TestCase):
    def test_surface_patch_linear_all_legs(self):
        out = w.patch_surface_linear(SURFACE_SNIPPET)
        self.assertIn("vec3 rgb = max(radiance, vec3(0.0));", out)
        self.assertNotIn("1.0-exp(-max(radiance", out)
        self.assertNotIn("vec3(1.0/2.2)", out)  # transmission tint linear
        self.assertIn("vec3 tint = mix(vec3(1.0),attenuation_v,", out)
        self.assertNotIn("pow(mix(", out)
        self.assertIn("mix(horizon,rgb,exp(-fog_density*eye_dist))", out)
        self.assertIn("textureLod(scene_map", out)   # transmission capture
        self.assertIn("texture(mirror_map", out)     # mirror capture
        with self.assertRaises(w.GraphError):
            w.patch_surface_linear(out)              # double patch fails
        with self.assertRaises(w.GraphError):
            w.patch_surface_linear("void main() {}")  # anchor moved: loud

    def test_real_shaders_both_mains_linear(self):
        # Regression (wave37): surface.frag/plain.frag carry TWO mains
        # (fast + ASHEN_PIXEL_COMPAT #else, upstream pow tonemap).  The
        # patcher stripped only the fast block (surface:516/plain:351)
        # and its own post-check then raised on the compat line, so
        # LinearCoreRenderer could never start.  Patch the real files.
        shaders = (HERE.parents[2] / "Ashen Core" / "src"
                   / "ashen_core" / "shaders")
        for name, fn in (("surface.frag", w.patch_surface_linear),
                         ("plain.frag", w.patch_plain_linear)):
            out = fn((shaders / name).read_text())
            self.assertNotIn("1.0-exp(-max(radiance", out, name)
            self.assertNotIn("vec3(1.0/2.2)", out, name)
            self.assertNotIn("1.259852", out, name)
            # One linear rgb per main: fast and compat both stripped.
            self.assertEqual(
                out.count("vec3 rgb = max(radiance, vec3(0.0));"), 2, name)
            with self.assertRaises(w.GraphError):
                fn(out)  # double patch still fails
        sky = w.patch_sky_linear((shaders / "sky.frag").read_text())
        self.assertEqual(sky.count("vec3(6.0,5.0,3.5)"), 2)  # both mains
        self.assertNotIn("vec3(.6,.51,.32)", sky)
        # Compat-only (old upstream) form is stripped too, not skipped.
        compat_only = ("void main() {\n    vec3 radiance = vec3(2.0);\n"
                       "    vec3 rgb = pow(1.0-exp(-max(radiance,"
                       "vec3(0))), vec3(1.0/2.2));\n"
                       "    rgb = mix(horizon,rgb,"
                       "exp(-fog_density*eye_dist));\n}\n")
        out = w.patch_plain_linear(compat_only)
        self.assertIn("vec3 rgb = max(radiance, vec3(0.0));", out)
        self.assertNotIn("1.0-exp(-max(radiance", out)

    def test_sky_patch_hdr_disc(self):
        src = ("void main() {\n    sky += vec3(.25,.17,.08)*(s8*s8*s8)\n"
               "             + vec3(.6,.51,.32)"
               "*smoothstep(.9994,.99983,sun);\n}")
        self.assertIn("vec3(6.0,5.0,3.5)", w.patch_sky_linear(src))
        with self.assertRaises(w.GraphError):
            w.patch_sky_linear("void main() {}")

    def test_agx_array_matches_color_management(self):
        samples = [(0.18, 0.18, 0.18), (4.0, 0.2, 0.05), (0.01, 0.3, 2.0),
                   (8.0, 0.5, 0.1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]
        img = np.array([[list(s) for s in samples]], dtype=float)
        got = w.agx_array(img)[0]
        for px, g in zip(samples, got):
            self.assertTrue(np.allclose(g, cm.agx(px), atol=1e-9),
                            (px, g, cm.agx(px)))
        self.assertLess(abs(got[0][0] - 0.497), 0.01)  # mid grey
        self.assertGreater(got[3].min(), 0.5)  # HDR highlight desaturates
        self.assertLess(got[3].max() - got[3].min(), 0.4)
        with self.assertRaises(w.GraphError):
            w.agx_array(np.zeros((4, 4)))

    def test_graph_order_cycle_missing_budget(self):
        g = w.Graph(w.Budget(wall_s=10, rss_mib=100000, buffer_mib=10))
        g.add("a", [], lambda i: np.ones((4, 4), np.float32))
        g.add("b", ["a"], lambda i: i["a"] * 2)
        out = g.execute(["b"])
        self.assertEqual(g.report["order"], ["a", "b"])
        self.assertEqual(out["b"].max(), 2.0)
        self.assertTrue(g.report["budget_checks"]["buffer_within_budget"])
        cyc = w.Graph()
        cyc.add("x", ["y"], lambda i: 1)
        cyc.add("y", ["x"], lambda i: 1)
        with self.assertRaisesRegex(w.GraphError, "cycle"):
            cyc.execute(["x"])
        with self.assertRaisesRegex(w.GraphError, "no node"):
            g.execute(["nope"])
        tight = w.Graph(w.Budget(wall_s=10, rss_mib=100000,
                                 buffer_mib=0.001))
        tight.add("big", [], lambda i: np.ones((512, 512), np.float32))
        with self.assertRaises(w.BudgetError):
            tight.execute(["big"])

    def test_matte_aov_grade_only_inside(self):
        img = np.full((6, 6, 3), 0.4)
        matte = np.zeros((6, 6), np.float32)
        matte[2:4, 2:4] = 1.0
        heat = np.zeros((6, 6), np.float32)
        heat[0, 0] = 1.0
        out = w.matte_aov_grade(img, matte, heat_aov=heat)
        self.assertTrue(np.array_equal(out[5, 5], img[5, 5]))  # untouched
        self.assertGreater(out[3, 3].mean(), img[3, 3].mean())
        self.assertGreater(out[0, 0, 0], img[0, 0, 0] + 0.29)  # heat lift
        with self.assertRaises(w.GraphError):
            w.matte_aov_grade(img, np.ones((3, 3)))

    def test_bloom_threshold_is_hdr_only(self):
        dim = np.full((32, 32, 3), 0.9)
        self.assertTrue(np.allclose(w.bloom_linear(dim, radius=4), dim))
        hdr = dim.copy()
        hdr[16, 16] = (8.0, 4.0, 1.0)
        out = w.bloom_linear(hdr, radius=4)
        self.assertGreater(out[16, 20, 0], dim[16, 20, 0])  # glow spreads
        self.assertAlmostEqual(out[0, 0, 0], dim[0, 0, 0], places=9)

    def test_validate_alignment_synthetic(self):
        linear = np.zeros((4, 4, 3), np.float32)
        linear[1:3, 1:3] = (3.0, 1.0, 0.5)
        oid = np.zeros((4, 4), np.int32)
        oid[1:3, 1:3] = 1
        heat = np.where(oid == 1, 0.8, 0.0).astype(np.float32)
        rep = w.validate_alignment(linear, oid, ["hero"], {"heat": heat},
                                   {"hero": (oid == 1).astype(np.float32)})
        self.assertTrue(rep["all_checks_pass"], rep)
        bad = heat.copy()
        bad[0, 0] = 0.5  # AOV leaks onto sky
        rep2 = w.validate_alignment(linear, oid, ["hero"], {"heat": bad}, {})
        self.assertFalse(rep2["checks"]["aov_heat_zero_on_sky"])

    def test_gl_linear_core_small(self):
        scene, camera, *_ = w.hero_scene()
        try:
            with w.LinearCoreRenderer(320, 180, shadow_size=512) as lin:
                frame = lin.render_linear(scene, camera)
        except Exception as exc:  # no display/GL in this environment
            if "GLSL" in str(exc) or "shader" in str(exc).lower():
                raise  # shader bugs must fail, not skip
            self.skipTest(f"GL unavailable: {exc}")
        beauty = frame["beauty"]
        self.assertEqual(beauty.shape, (180, 320, 4))
        self.assertTrue(np.isfinite(beauty).all())
        self.assertGreater(beauty[..., :3].max(), 1.0)  # HDR survives FB
        self.assertGreater((beauty[..., :3] > 1).any(axis=2).sum(), 50)
        self.assertEqual(frame["mirror_capture"].shape, (90, 160, 4))
        self.assertEqual(frame["scene_capture"].shape, (180, 320, 4))
        self.assertGreater(frame["mirror_capture"][..., :3].max(), 0.05)
        display = w.agx_array(beauty[..., :3].astype(float))
        self.assertGreaterEqual(display.min(), 0.0)
        self.assertLessEqual(display.max(), 1.0)
        self.assertGreater(len(np.unique(
            (display * 255).astype(np.uint8).reshape(-1, 3), axis=0)), 1000)


if __name__ == "__main__":
    unittest.main()
