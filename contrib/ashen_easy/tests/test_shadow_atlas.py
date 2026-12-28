"""Tests for contrib/ashen_easy/shadow_atlas.py (wave-5 shadow atlas).

Standalone like test_multilight.py: modules loaded by file path, fake GL
objects exercise install/wrap/restore without a GPU:
    python3 -m unittest contrib/ashen_easy/tests/test_shadow_atlas.py
Real-GL proof lives in proof/wave5_shadow_atlas_proof.py.
"""
import importlib.util
import math
import os
import struct
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    # Reuse an already-loaded copy of the same file: other test modules
    # load these by path too, and a second copy breaks isinstance.
    path = os.path.abspath(os.path.join(_HERE, "..", name + ".py"))
    existing = sys.modules.get(name)
    if existing is not None and os.path.abspath(
            getattr(existing, "__file__", "")) == path:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ml = _load("multilight")
sa = _load("shadow_atlas")

SUN = {"type": "sun", "name": "sun", "direction": (0, 0, 1), "power": 1.0}
POINT = {"type": "point", "name": "bulb", "position": (0, 0, 3),
         "power": 30.0, "color": (1, 0, 0)}
SPOT = {"type": "spot", "name": "spot", "position": (0, -4, 4),
        "target": (0, 0, 0), "cone_deg": 40, "power": 80.0,
        "color": (0, 0, 1)}
AREA = {"type": "area", "name": "softbox", "position": (0, 0, 4),
        "target": (0, 0, 0), "power": 40.0}


def project(matrix, point):
    clip = sa.transform_point(matrix, point)
    return tuple(c / clip[3] * 0.5 + 0.5 for c in clip[:3]), clip[3]


class Plan(unittest.TestCase):
    def test_point_six_tiles_spot_area_one_sun_none(self):
        # Wave 6: area lights cast PCSS shadows from one tile.
        plan = sa.plan_atlas([SUN, POINT, SPOT, AREA])
        self.assertEqual(plan.base, (-1, 0, 6, 7))
        self.assertEqual(len(plan.tiles), 8)
        self.assertEqual(plan.shadow_lights, ("bulb", "spot", "softbox"))
        self.assertEqual(plan.dropped, ())
        self.assertEqual([t[1] for t in plan.tiles[:6]], list(range(6)))
        self.assertEqual(plan.tiles[6][1], -1)          # spot face marker
        self.assertEqual(plan.tiles[7][1], -1)          # area face marker
        # Tiles are distinct, inside the atlas, row-major from bottom-left.
        rects = {(t[2], t[3]) for t in plan.tiles}
        self.assertEqual(len(rects), 8)
        self.assertIn((0, 0), rects)
        self.assertTrue(all(0 <= t[2] < 2048 and 0 <= t[3] < 2048
                            for t in plan.tiles))

    def test_cast_shadow_false_and_disabled_opt_out(self):
        plan = sa.plan_atlas([{**POINT, "cast_shadow": False},
                              {**SPOT, "shadow": {"enabled": False}},
                              {**SPOT, "name": "off", "enabled": False}])
        self.assertEqual(plan.base, (-1, -1))
        self.assertEqual(plan.tiles, ())

    def test_overflow_drops_and_reports_but_smaller_light_fits(self):
        lights = [{**POINT, "name": f"p{i}"} for i in range(3)] + [SPOT]
        plan = sa.plan_atlas(lights)                    # 6+6+6 > 16
        self.assertEqual(plan.dropped, ("p2",))
        self.assertEqual(plan.base[2], -1)
        self.assertEqual(plan.base[3], 12)              # spot still fits
        self.assertEqual(len(plan.tiles), 13)

    def test_overflow_raise_names_light_and_fix(self):
        lights = [{**POINT, "name": f"p{i}"} for i in range(3)]
        with self.assertRaisesRegex(ValueError, "p2.*cast_shadow"):
            sa.plan_atlas(lights, on_overflow="raise")

    def test_tile_geometry_caps_at_sixteen(self):
        plan = sa.plan_atlas([SPOT] * 20, atlas_size=1024, tile_size=256)
        self.assertEqual(plan.capacity, 16)
        self.assertEqual(len(plan.tiles), 16)
        self.assertEqual(len(plan.dropped), 4)
        big = sa.plan_atlas([POINT], atlas_size=2048, tile_size=1024)
        self.assertEqual(big.capacity, 4)
        self.assertEqual(big.dropped, ("bulb",))        # 6 faces > 4 tiles

    def test_bad_geometry_raises(self):
        for kwargs in ({"atlas_size": 128}, {"tile_size": 300},
                       {"tile_size": 4096}, {"on_overflow": "shrink"}):
            with self.assertRaises(ValueError):
                sa.plan_atlas([SPOT], **kwargs)

    def test_tile_rect_uv(self):
        plan = sa.plan_atlas([POINT, SPOT])
        self.assertEqual(plan.tile_rect_uv(0), (0.0, 0.0, 0.25, 0.25))
        self.assertEqual(plan.tile_rect_uv(6), (0.5, 0.25, 0.25, 0.25))


class Matrices(unittest.TestCase):
    def norm(self, light):
        return ml.normalize_lights([light])[0]

    def test_spot_target_projects_to_tile_centre(self):
        [(face, matrix, near, far)] = sa.light_matrices(
            self.norm(SPOT), bounds=((-2, -2, 0), (2, 2, 2)))
        self.assertEqual(face, -1)
        uvw, w = project(matrix, (0, 0, 0))
        self.assertGreater(w, 0)
        self.assertAlmostEqual(uvw[0], 0.5, places=6)
        self.assertAlmostEqual(uvw[1], 0.5, places=6)
        self.assertTrue(0 < uvw[2] < 1)
        # Behind the light: w negative -> shader treats as lit.
        _, w_behind = project(matrix, (0, -8, 8))
        self.assertLess(w_behind, 0)
        # Far outside the cone: uv outside the tile.
        uvw_out, _ = project(matrix, (10, 0, 0))
        self.assertTrue(uvw_out[0] > 1 or uvw_out[0] < 0)

    def test_point_faces_cover_all_directions(self):
        faces = sa.light_matrices(self.norm(POINT))
        self.assertEqual([f for f, *_ in faces], list(range(6)))
        # A point 2m along each face forward lands near that tile centre,
        # and the shader's major-axis rule picks the same face.
        for face, matrix, _near, _far in faces:
            fwd, _up = sa.POINT_FACES[face]
            point = tuple(3 * (k == 2) + 2 * fwd[k] for k in range(3))
            uvw, w = project(matrix, point)
            self.assertGreater(w, 0)
            self.assertAlmostEqual(uvw[0], 0.5, places=5)
            self.assertAlmostEqual(uvw[1], 0.5, places=5)
        # Ground below a point light is the -Z face (5).
        d = (0.3, -0.2, -3.0)
        axis = max(range(3), key=lambda k: abs(d[k]))
        self.assertEqual((axis, d[axis] >= 0), (2, False))

    def test_sun_and_opt_out_have_no_matrices_area_has_one(self):
        for light in (SUN, {**POINT, "cast_shadow": False},
                      {**AREA, "cast_shadow": False}):
            self.assertEqual(sa.light_matrices(self.norm(light)), [])
        entries = sa.light_matrices(self.norm(AREA))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0][0], -1)

    def test_near_far_autofit_and_range_cap(self):
        light = self.norm({**POINT, "position": (0, 0, 10)})
        near, far = sa.near_far(light, bounds=((-1, -1, 0), (1, 1, 1)))
        self.assertLess(far, 20)                        # not the 100 cap
        self.assertGreater(far, 10)
        self.assertLessEqual(near, 0.1)
        ranged = self.norm({**POINT, "position": (0, 0, 10), "range": 6})
        self.assertEqual(sa.near_far(ranged, ((-1, -1, 0), (1, 1, 1)))[1], 6)
        # No bounds: ShadowParams caps verbatim.
        self.assertEqual(sa.near_far(light), (0.1, 100.0))

    def test_shadow_params_flow_from_dict_and_object(self):
        light = self.norm({**SPOT, "shadow": {"bias": 0.002,
                                              "normal_bias": 0.05,
                                              "radius": 2.5}})
        self.assertEqual((light["shadow_bias"], light["shadow_normal_bias"],
                          light["shadow_radius"]), (0.002, 0.05, 2.5))
        params = types.SimpleNamespace(enabled=True, bias=0.001,
                                       normal_bias=0.04, radius=1.5,
                                       near=0.2, far=50.0)
        lamp = types.SimpleNamespace(
            kind="point", name="lamp", power=10.0, rgb=(1, 1, 1),
            enabled=True, cast_shadow=True, shadow=params,
            position=(0, 0, 3), radius=0.1, range=None, decay=2.0)
        norm = ml.normalize_lights([lamp])[0]
        self.assertEqual((norm["shadow_bias"], norm["shadow_near"],
                          norm["shadow_far"]), (0.001, 0.2, 50.0))
        self.assertTrue(norm["cast_shadow"])


class ShaderContract(unittest.TestCase):
    def test_glsl_has_atlas_sampling_and_guards(self):
        for token in ("ml_shadow_on", "ml_shadow_map", "ml_shadow_mat[16]",
                      "ml_shadow_tile[16]", "ml_shadow_info[16]",
                      "ashen_shadow_vis", "texelFetch(ml_shadow_map",
                      "type > 0.5 && type < 1.5"):
            self.assertIn(token, ml.GLSL_DECLARATIONS)
        # Point/spot/area branch multiplies visibility; sun keeps sun_vis.
        self.assertIn("atten *= ashen_shadow_vis(i, type, p, n)",
                      ml.GLSL_DECLARATIONS)
        self.assertIn("atten = power * sun_vis", ml.GLSL_DECLARATIONS)

    def test_apply_shadow_uniforms_payload(self):
        program = FakeProgram()
        lights = [SUN, POINT, SPOT]
        plan = sa.plan_atlas(lights)
        matrices = [sa.light_matrices(ml.normalize_lights([l])[0])[0][1]
                    if l is SPOT else None for l in lights]
        tile_matrices = []
        for index, _face, _x, _y in plan.tiles:
            entries = sa.light_matrices(ml.normalize_lights([lights[index]])[0])
            tile_matrices.append(entries[_face if _face >= 0 else 0][1])
        done = sa.apply_shadow_uniforms(program, plan, lights, tile_matrices)
        self.assertEqual(len(done), 7)
        self.assertIs(program.uniforms["ml_shadow_on"].value, True)
        self.assertEqual(program.uniforms["ml_shadow_map"].value, 11)  # wave12: clear of core PBR units 0-8
        info = struct.unpack("<64f", program.uniforms["ml_shadow_info"].data)
        self.assertEqual(info[0], -1.0)                 # sun: stock map
        self.assertEqual(info[4:6], (0.0, 6.0))         # point base/count
        self.assertEqual(info[8:10], (6.0, 1.0))        # spot base/count
        mats = struct.unpack("<256f", program.uniforms["ml_shadow_mat"].data)
        self.assertEqual(len(mats), 256)
        # Padding tiles are identity (column-major diagonal).
        self.assertEqual(mats[15 * 16], 1.0)
        self.assertEqual(mats[15 * 16 + 5], 1.0)


# ---------------------------------------------------------------- fake GL
class FakeUniform:
    def __init__(self):
        self.data = None
        self._value = None

    def write(self, data):
        self.data = data

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        self._value = v


class FakeProgram:
    def __init__(self, vertex_shader=None, fragment_shader=None):
        self.vertex_shader = vertex_shader
        self.fragment_shader = fragment_shader
        self.uniforms = {}
        self.released = False

    def __getitem__(self, name):
        return self.uniforms.setdefault(name, FakeUniform())

    def release(self):
        self.released = True


class FakeTexture:
    def __init__(self, size):
        self.size = size
        self.compare_func = None
        self.filter = None
        self.repeat_x = self.repeat_y = True
        self.used_at = []
        self.released = False

    def use(self, location=0):
        self.used_at.append(location)

    def release(self):
        self.released = True


class FakeFramebuffer:
    def __init__(self, depth_attachment=None):
        self.depth_attachment = depth_attachment
        self.clears = []
        self.released = False

    def use(self):
        pass

    def clear(self, depth=None, **kw):
        self.clears.append(depth)

    def release(self):
        self.released = True


class FakeBuffer:
    def __init__(self, data):
        self.data = data
        self.released = False

    def release(self):
        self.released = True


class FakeVAO:
    def __init__(self, program, content):
        self.program, self.content = program, content
        self.renders = 0
        self.released = False

    def render(self):
        self.renders += 1

    def release(self):
        self.released = True


class FakeCtx:
    def __init__(self):
        self.viewport = None
        self.scissor = "unset"
        self.enabled = None
        self.vaos = []
        self.programs = []

    def depth_texture(self, size):
        return FakeTexture(size)

    def framebuffer(self, color_attachments=None, depth_attachment=None):
        return FakeFramebuffer(depth_attachment)

    def program(self, vertex_shader, fragment_shader):
        program = FakeProgram(vertex_shader, fragment_shader)
        self.programs.append(program)
        return program

    def buffer(self, data):
        return FakeBuffer(data)

    def vertex_array(self, program, content):
        vao = FakeVAO(program, content)
        self.vaos.append(vao)
        return vao

    def enable_only(self, flags):
        self.enabled = flags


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


class FakeRenderer:
    """Class-level render like Core Renderer, so wrap/restore is real."""

    def __init__(self):
        self.ctx = FakeCtx()
        self.surface = FakeProgram()
        self.calls = []

    def render(self, scene, camera, shadows=True):
        self.calls.append((scene, camera, shadows))
        return "frame"


class Bridge(unittest.TestCase):
    def install(self, renderer, lights):
        return sa.install_shadow_multilight(
            renderer, lights, vertex_shader="vert",
            fragment_shader=STOCK_FRAG)

    def test_install_wrap_render_restore(self):
        renderer = FakeRenderer()
        stock = renderer.surface
        handle = self.install(renderer, [SUN, POINT, SPOT])
        self.assertIsNot(renderer.surface, stock)
        self.assertIn("ashen_shadow_vis", renderer.surface.fragment_shader)
        self.assertEqual(handle.stats["tiles_used"], 7)
        self.assertEqual(handle.atlas.texture.used_at, [11])
        # Empty scene: atlas cleared, no caster draw, frame still renders.
        self.assertEqual(renderer.render(types.SimpleNamespace(objects=[]),
                                         "cam"), "frame")
        self.assertEqual(handle.stats["caster_vertices"], 0)
        self.assertEqual(renderer.ctx.vaos, [])
        # shadows=False disables atlas for that frame, restores after.
        renderer.render(types.SimpleNamespace(objects=[]), "cam",
                        shadows=False)
        self.assertIs(handle.program.uniforms["ml_shadow_on"].value, True)
        handle.restore()
        self.assertNotIn("render", renderer.__dict__)   # class method back
        self.assertIs(renderer.surface, stock)
        self.assertTrue(handle.atlas.texture.released)
        handle.restore()                                # idempotent

    def test_render_draws_casters_once_per_tile(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")
        renderer = FakeRenderer()
        handle = self.install(renderer, [POINT, SPOT])
        mesh = types.SimpleNamespace(positions=np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 1]], dtype="f4"))
        item = types.SimpleNamespace(mesh=mesh, transform=np.eye(3),
                                     position=np.zeros(3),
                                     casts_shadow=True)
        hidden = types.SimpleNamespace(mesh=mesh, transform=np.eye(3),
                                       position=np.zeros(3),
                                       casts_shadow=False)
        scene = types.SimpleNamespace(objects=[item, hidden])
        renderer.render(scene, "cam")
        self.assertEqual(handle.stats["caster_vertices"], 3)
        self.assertEqual(len(renderer.ctx.vaos), 1)
        self.assertEqual(renderer.ctx.vaos[0].renders, 7)   # 6 point + 1 spot
        self.assertEqual(renderer.ctx.viewport, (0, 0, 2048, 2048))
        handle.restore()

    def test_set_lights_replans_and_double_install_raises(self):
        renderer = FakeRenderer()
        handle = self.install(renderer, [SPOT])
        self.assertEqual(handle.stats["tiles_used"], 1)
        with self.assertRaisesRegex(ValueError, "already installed"):
            self.install(renderer, [SPOT])
        handle.set_lights([POINT, SPOT])
        self.assertEqual(handle.atlas.plan.base, (0, 6))
        info = struct.unpack(
            "<64f", handle.program.uniforms["ml_shadow_info"].data)
        self.assertEqual(info[0:2], (0.0, 6.0))
        handle.restore()
        # After restore a fresh install works again.
        self.install(renderer, [SPOT]).restore()

    def test_multilight_shadows_kwarg_delegates(self):
        renderer = FakeRenderer()
        handle = ml.install_multilight(renderer, [POINT], "vert", STOCK_FRAG,
                                       shadows=True, tile_size=256,
                                       atlas_size=1024)
        self.assertIsInstance(handle, sa.ShadowMultiLightHandle)
        self.assertEqual(handle.atlas.atlas_size, 1024)
        handle.restore()
        with self.assertRaisesRegex(ValueError, "shadows=True"):
            ml.install_multilight(renderer, [POINT], "vert", STOCK_FRAG,
                                  tile_size=256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
