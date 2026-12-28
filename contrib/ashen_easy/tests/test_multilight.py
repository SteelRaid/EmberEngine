"""Tests for contrib/ashen_easy/multilight.py (standalone, stdlib only).

Loads the module by file path so no package __init__ / Ashen Core code runs:
    python3 -m unittest contrib/ashen_easy/tests/test_multilight.py
"""
import importlib.util
import math
import os
import struct
import sys
import tempfile
import types
import unittest
import zlib

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "multilight", os.path.join(_HERE, "..", "multilight.py"))
ml = importlib.util.module_from_spec(_SPEC)
sys.modules["multilight"] = ml
_SPEC.loader.exec_module(ml)

SUN = {"type": "sun", "name": "sun", "direction": (0, 0, 1),
       "power": 2.0, "color": (1.0, 0.8, 0.6)}
POINT = {"type": "point", "name": "bulb", "position": (0, 0, 2),
         "power": 8.0, "color": (1.0, 0.0, 0.0), "radius": 0.0}
SPOT = {"type": "spot", "name": "spot", "position": (0, -3, 3),
        "target": (0, 0, 0), "cone_deg": 40, "blend": 0.5,
        "power": 60.0, "color": (0.0, 0.0, 1.0)}
AREA = {"type": "area", "name": "softbox", "position": (0, 0, 3),
        "target": (0, 0, 0), "width": 2.0, "height": 1.0,
        "power": 30.0, "color": (0.0, 1.0, 0.0)}


class Packing(unittest.TestCase):
    def test_all_four_kinds_pack_with_types(self):
        packed = ml.pack_lights([SUN, POINT, SPOT, AREA])
        self.assertEqual(packed.count, 4)
        self.assertEqual([p[0] for p in packed.params[:4]], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(packed.names, ("sun", "bulb", "spot", "softbox"))
        self.assertEqual(len(packed.pos_radius), ml.MAX_LIGHTS)

    def test_disabled_lights_dropped(self):
        packed = ml.pack_lights([SUN, {**POINT, "enabled": False}])
        self.assertEqual(packed.count, 1)

    def test_rig_duck_type_and_single_light(self):
        rig = types.SimpleNamespace(enabled_lights=[SUN, POINT])
        self.assertEqual(ml.pack_lights(rig).count, 2)
        self.assertEqual(ml.pack_lights(POINT).count, 1)
        self.assertEqual(ml.pack_lights({"lights": [SUN, SPOT]}).count, 2)
        self.assertEqual(ml.pack_lights(None).count, 0)

    def test_easy_object_duck_type(self):
        # Shape of lights.PointLight without importing it.
        lamp = types.SimpleNamespace(kind="point", name="lamp", power=10.0,
                                     rgb=(0.2, 0.4, 1.0), enabled=True,
                                     position=(1, 2, 3), radius=0.2,
                                     range=None, decay=2.0)
        packed = ml.pack_lights([lamp])
        self.assertEqual(packed.color_power[0], (0.2, 0.4, 1.0, 10.0))
        self.assertEqual(packed.pos_radius[0], (1.0, 2.0, 3.0, 0.2))

    def test_over_limit_raises_and_truncate_keeps_strongest(self):
        many = [{**POINT, "name": f"p{i}", "power": float(i)} for i in range(20)]
        with self.assertRaises(ValueError):
            ml.pack_lights(many)
        packed = ml.pack_lights(many, truncate=True)
        self.assertEqual(packed.count, ml.MAX_LIGHTS)
        self.assertIn("p19", packed.names)
        self.assertNotIn("p0", packed.names)

    def test_bad_inputs_raise_with_fix(self):
        with self.assertRaises(ValueError):
            ml.pack_lights([{"type": "laser"}])
        with self.assertRaises(ValueError):
            ml.pack_lights([{**SUN, "direction": (0, 0, 0)}])
        with self.assertRaises(ValueError):
            ml.pack_lights([{**POINT, "color": "octarine"}])

    def test_hex_and_kelvin_dict_colors(self):
        packed = ml.pack_lights([{**POINT, "color": "#ff0000"},
                                 {**POINT, "name": "k", "color": None,
                                  "kelvin": 3200}])
        self.assertAlmostEqual(packed.color_power[0][0], 1.0, places=5)
        warm = packed.color_power[1]
        self.assertGreater(warm[0], warm[2])  # tungsten is warm


class Shading(unittest.TestCase):
    def shade(self, lights, point=(0, 0, 0), normal=(0, 0, 1), **kw):
        return ml.shade_point(point, normal, (0, -1, 0.4), (0.8, 0.8, 0.8),
                              lights, roughness=1.0, **kw)

    def test_two_colored_lights_sum(self):
        red = self.shade([{**POINT, "color": (1, 0, 0)}])
        blue = self.shade([{**POINT, "color": (0, 0, 1)}])
        both = self.shade([{**POINT, "color": (1, 0, 0)},
                           {**POINT, "color": (0, 0, 1)}])
        self.assertGreater(red[0], 0)
        self.assertEqual(red[2], 0.0)
        self.assertGreater(blue[2], 0)
        for k in range(3):
            self.assertAlmostEqual(both[k], red[k] + blue[k], places=9)

    def test_point_inverse_square(self):
        near = self.shade([POINT])[0]                       # d=2, power 8
        far = self.shade([{**POINT, "position": (0, 0, 4)}])[0]
        self.assertAlmostEqual(near / far, 4.0, places=6)

    def test_sun_direction_and_backface(self):
        self.assertGreater(self.shade([SUN])[0], 0)
        self.assertEqual(self.shade([SUN], normal=(0, 0, -1)), (0.0, 0.0, 0.0))

    def test_spot_cone_excludes_outside(self):
        inside = self.shade([SPOT])[2]
        outside = self.shade([SPOT], point=(6, 0, 0))[2]
        self.assertGreater(inside, 0)
        self.assertEqual(outside, 0.0)

    def test_area_backface_is_dark(self):
        self.assertGreater(self.shade([AREA])[1], 0)
        behind = self.shade([{**AREA, "target": (0, 0, 6)}])[1]
        self.assertEqual(behind, 0.0)

    def test_range_cutoff(self):
        ranged = {**POINT, "range": 1.5}   # light is 2m away: fully cut
        self.assertEqual(self.shade([ranged]), (0.0, 0.0, 0.0))

    def test_normalized_lights_round_trip_unchanged(self):
        # Regression: re-normalizing must not drop colour/cone to defaults.
        lights = [SUN, POINT, SPOT, AREA]
        once = ml.normalize_lights(lights)
        self.assertEqual(ml.normalize_lights(once), once)
        self.assertEqual(self.shade(once), self.shade(lights))
        self.assertEqual(ml.pack_lights(once).color_power,
                         ml.pack_lights(lights).color_power)

    def test_visibility_factor(self):
        full = self.shade([SUN, POINT])
        sun_shadowed = self.shade([SUN, POINT], visibility=[0.0, 1.0])
        self.assertLess(sun_shadowed[0], full[0])
        self.assertGreater(sun_shadowed[0], 0)  # point still lights it


STOCK_FRAG = """#version 330
uniform vec3 light_dir, light_color, eye, horizon;
uniform float power, ambient, fog_density;
out vec4 out_color;
void main() {
    vec3 n = vec3(0.0, 0.0, 1.0);
    vec3 v = vec3(0.0, -1.0, 0.0);
    vec3 base = vec3(0.8);
    vec3 sky = vec3(0.5);
    float lit = 1.0;
    float nl = max(dot(n,light_dir),0.0);
    vec3 spec = vec3(0.0);
    vec3 radiance = ambient*sky*base + lit*power*light_color*(base*nl+spec*nl*2.8);
    out_color = vec4(radiance, 1.0);
}
"""


class ShaderPatch(unittest.TestCase):
    def test_patch_inserts_uniforms_and_replaces_radiance(self):
        patched = ml.patch_surface_fragment(STOCK_FRAG)
        for token in ("ml_count", "ml_pos_radius[16]", "ashen_multilight(",
                      "smoothstep", "sun_vis"):
            self.assertIn(token, patched)
        # Stock sun term kept as ml_count==0 fallback: without it the GLSL
        # compiler strips light_dir/light_color/power and Renderer.render()
        # KeyErrors on real GL (caught in proof/multilight_gl_proof.py).
        self.assertIn("ml_count > 0 ?", patched)
        self.assertIn("lit*power*light_color", patched)
        self.assertIn("ambient*sky*base", patched)  # ambient preserved

    def test_patch_current_core_split_radiance_block(self):
        # Current core surface.frag: ambient and sun term are separate
        # statements, lit/spec inside `if (nl > 0 && power > 0)`.
        frag = STOCK_FRAG.replace(
            "    vec3 radiance = ambient*sky*base + "
            "lit*power*light_color*(base*nl+spec*nl*2.8);",
            "    vec3 radiance = ao*ambient*sky*base;\n"
            "    if (nl > 0.0 && power > 0.0) {\n"
            "        float lit = shadows_on ? "
            "visibility(shadow_uv, shadow_plane) : 1.0;\n"
            "        vec3 half_angle = normalize(light_dir+v);\n"
            "        float shine = pow(max(dot(n,half_angle),0.0), "
            "mix(170.0,5.0,material.x*material.x));\n"
            "        vec3 spec = mix(vec3(.055),base,material.y) * "
            "(1.0-.72*material.x) * shine;\n"
            "        radiance += "
            "lit*power*light_color*(base*nl+spec*nl*2.8);\n"
            "    }")
        patched = ml.patch_surface_fragment(frag)
        self.assertIn("if (ml_count > 0)", patched)
        self.assertIn("ashen_multilight(world_pos, n, v, base", patched)
        self.assertIn("ao*ambient*sky*base", patched)
        # stock sun fallback kept (uniforms stay alive at ml_count==0)
        self.assertIn("else if (nl > 0.0 && power > 0.0)", patched)
        self.assertIn("lit*power*light_color", patched)

    def test_patch_rejects_double_and_unknown(self):
        patched = ml.patch_surface_fragment(STOCK_FRAG)
        with self.assertRaises(ValueError):
            ml.patch_surface_fragment(patched)
        with self.assertRaises(ValueError):
            ml.patch_surface_fragment("#version 330\nvoid main() {}")

    def test_glsl_covers_all_types(self):
        for token in ("type < 0.5", "type > 2.5", "type > 1.5"):
            self.assertIn(token, ml.GLSL_DECLARATIONS)


class FakeUniform:
    def __init__(self):
        self.data = None

    def write(self, data):
        self.data = data


class FakeProgram:
    def __init__(self, vertex_shader=None, fragment_shader=None):
        self.vertex_shader = vertex_shader
        self.fragment_shader = fragment_shader
        self.uniforms = {name: FakeUniform() for name in
                         ("ml_count", "ml_pos_radius", "ml_dir_range",
                          "ml_color_power", "ml_params")}
        self.released = False

    def __getitem__(self, name):
        return self.uniforms[name]

    def release(self):
        self.released = True


class Bridge(unittest.TestCase):
    def test_apply_uniforms_writes_arrays(self):
        program = FakeProgram()
        done = ml.apply_uniforms(program, ml.pack_lights([SUN, POINT]))
        self.assertEqual(len(done), 5)
        self.assertEqual(struct.unpack("<i", program.uniforms["ml_count"].data),
                         (2,))
        flat = struct.unpack("<64f", program.uniforms["ml_color_power"].data)
        self.assertEqual(flat[:4], (1.0, 0.800000011920929, 0.6000000238418579, 2.0))

    def test_install_swap_set_lights_restore(self):
        stock = FakeProgram()
        renderer = types.SimpleNamespace(
            surface=stock,
            ctx=types.SimpleNamespace(
                program=lambda vertex_shader, fragment_shader:
                FakeProgram(vertex_shader, fragment_shader)))
        handle = ml.install_multilight(renderer, [SUN, POINT, SPOT, AREA],
                                       "vert", STOCK_FRAG)
        self.assertIsNot(renderer.surface, stock)
        self.assertIn("ashen_multilight", renderer.surface.fragment_shader)
        self.assertEqual(handle.packed.count, 4)
        handle.set_lights([POINT])
        self.assertEqual(handle.packed.count, 1)
        new_program = renderer.surface
        handle.restore()
        self.assertIs(renderer.surface, stock)
        self.assertTrue(new_program.released)

    def test_install_clears_gpu_cache_and_disables_plain(self):
        # Current core: VAOs cached bound to stock program, _u_surface
        # uniform cache, plain one-sun program for no-map groups.
        # Swapping renderer.surface alone must not be a no-op.
        stock = FakeProgram()
        released = []
        entry = {"vaos": [types.SimpleNamespace(
                     release=lambda: released.append("vao"))],
                 "buffers": [types.SimpleNamespace(
                     release=lambda: released.append("buf"))]}
        renderer = types.SimpleNamespace(
            surface=stock, _u_surface={"power": "stock-uniform"},
            _gpu_cache={1: entry},
            _plain_flags=lambda opaque: [True] * len(opaque),
            ctx=types.SimpleNamespace(
                program=lambda vertex_shader, fragment_shader:
                FakeProgram(vertex_shader, fragment_shader)))
        handle = ml.install_multilight(renderer, [SUN, POINT],
                                       "vert", STOCK_FRAG)
        self.assertEqual(renderer._gpu_cache, {})
        self.assertEqual(sorted(released), ["buf", "vao"])
        self.assertEqual(renderer._plain_flags([1, 2]), [False, False])
        self.assertNotEqual(renderer._u_surface,
                            {"power": "stock-uniform"})
        handle.restore()
        self.assertIs(renderer.surface, stock)
        self.assertEqual(renderer._u_surface, {"power": "stock-uniform"})
        self.assertEqual(renderer._plain_flags([1]), [True])

    def test_apply_uniforms_rejects_stock_program(self):
        class Stock:
            def __getitem__(self, name):
                raise KeyError(name)
        with self.assertRaises(ValueError):
            ml.apply_uniforms(Stock(), ml.pack_lights([SUN]))


class Proof(unittest.TestCase):
    def test_proof_png_colors_and_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "proof.png")
            stats = ml.render_proof_png(path, width=160, height=90)
            with open(path, "rb") as fh:
                data = fh.read()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", data[16:24])
        self.assertEqual((width, height), (160, 90))
        self.assertEqual(stats["lights"],
                         ["sun", "magenta_point", "cyan_spot", "violet_area"])
        # Magenta point owns the left (red > blue), cyan spot the right.
        self.assertGreater(stats["left_mean_rgb"][0], stats["left_mean_rgb"][2])
        self.assertGreater(stats["right_mean_rgb"][2], stats["right_mean_rgb"][0])
        # IDAT really decodes to height rows of filter byte + RGB pixels.
        idat = data[data.index(b"IDAT") + 4:]
        raw = zlib.decompress(idat[:struct.unpack(
            ">I", data[data.index(b"IDAT") - 4:data.index(b"IDAT")])[0]])
        self.assertEqual(len(raw), height * (1 + width * 3))

    def test_proof_size_cap(self):
        with self.assertRaises(ValueError):
            ml.render_proof_png("x.png", width=1920, height=1080)


if __name__ == "__main__":
    unittest.main(verbosity=2)
