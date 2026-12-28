"""Multi-light rendering for Ashen Easy: sun + point + spot + area, together.

Ashen Core renders exactly one ``Sun`` (see ``lights.py`` honest limits).
This module removes that limit from the contrib side, without editing any
upstream file:

    from multilight import install_multilight
    from lights import light_rig

    rig = light_rig("three_point", target=(0, 0, 1))
    handle = install_multilight(renderer, rig)  # shaders auto-read
    frame = renderer.render(scene, camera)   # all rig lights now shade
    handle.restore()                          # back to stock one-sun program
    # or one frame: render_with_lights(renderer, scene, camera, rig)
    # point/spot shadows too: install_multilight(renderer, rig, shadows=True)
    # (shadow atlas, see shadow_atlas.py; sun keeps the stock shadow map)

How it works: ``Renderer.render()`` only writes the uniforms it knows, so a
patched copy of the surface fragment shader (uniform arrays ``ml_*``, up to
16 lights) can be swapped into ``renderer.surface`` and the extra uniforms
persist across renders. The stock sun shadow map still applies, to sun-type
lights only. ``patch_surface_fragment()`` does the textual patch and fails
loudly if the upstream shader shape changes, instead of silently no-oping.

``shade_point()`` is a CPU reference implementation of the exact same maths
as the GLSL, used for tests and for ``render_proof_png()`` (a small analytic
raycast proof scene, stdlib only, <=720p). If CPU and GLSL ever disagree,
that is a bug in one of them; keep the formulas in lock-step.

Input lights are duck-typed: easy-layer light objects (``kind``/``rgb``/
``power``/...), dicts in ``lights.py`` ``to_dict()`` shape, a ``LightRig``
(anything with ``enabled_lights``), or any iterable of those. Nothing here
imports Ashen Core, so this file is safe to load standalone.

Honest limits:
- Max 16 lights per frame (uniform array size); more raises, or pass
  ``truncate=True`` to keep the 16 strongest.
- Shadows: sun lights use the stock Core shadow map. Point/spot/area
  lights cast real shadows only with ``shadows=True`` (shadow atlas in
  ``shadow_atlas.py``: spot/area = 1 atlas tile, point = 6 cube-face
  tiles, 16 tiles total by default, overflow lights stay unshadowed and
  are reported). Area shadows are PCSS: penumbra width from light size
  and blocker/receiver depth, hardening at contact. Without
  ``shadows=True`` point/spot/area are unshadowed. The CPU proof
  renderer does analytic sphere shadows for every light -- do not read
  it as GL proof.
- Area lights shade via LTC (``area_ltc.py``, Heitz et al. 2016):
  analytic diffuse polygon integral + GGX specular from a fitted
  16x16 matrix table (textures on units 12/13, bound at install).
  ``power`` is total power (radiance = power/area), so far-field
  diffuse matches the old Lambertian approximation exactly; shape,
  elongated highlights and horizon clipping are new. One-sided:
  receivers behind the light plane get nothing.
- IES/gobo/spread/portal/disk are wired in GL too (wave25): IES candela
  baked per light into a 64x16 texture (vertical angle, phi=0 slice;
  CPU shade_point keeps full horizontal variation), gobo into a
  512x32 tile atlas, area spread/portal/two-sided via ml_extra, disk
  via its area-matched octagon corners. Portal area lights guide
  sampling only and emit nothing (Blender/Cycles semantics).
- Sky, fog, mirror and ambient behaviour are untouched upstream code.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
import struct
import sys
import zlib
from dataclasses import dataclass

__all__ = [
    "MAX_LIGHTS", "PackedLights", "pack_lights", "normalize_lights",
    "GLSL_DECLARATIONS", "patch_surface_fragment",
    "apply_uniforms", "install_multilight", "MultiLightHandle",
    "stock_shaders", "render_with_lights",
    "shade_point", "render_proof_png", "proof_lights", "cheat_sheet",
    "estimate_contribution", "cull_lights", "cluster_lights",
    "select_lights_importance", "shade_point_grouped", "factor_texture_bytes",
    "IES_TEX_UNIT", "GOBO_TEX_UNIT",
]


def _sibling(name):
    """Import a sibling module (area_ltc/shadow_atlas) in every load mode.

    Package import (``ashen_easy.multilight``) uses the relative import;
    flat import (this dir on sys.path) uses the plain name; loading this
    file by path (tests do ``spec_from_file_location("multilight", ...)``
    with no package and this dir NOT on sys.path) falls back to loading
    the sibling file next to this one. That third mode is what broke
    test_multilight/test_shadow_atlas (``No module named 'area_ltc'``).
    """
    if __package__:
        try:
            return importlib.import_module(f".{name}", __package__)
        except ImportError:
            pass
    # Reuse an already-loaded copy from the same file (tests load these
    # modules by path under the flat name, proofs as ashen_easy.<name>;
    # a second copy would break isinstance/handle identity).
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        name + ".py")
    for loaded in list(sys.modules.values()):
        loaded_file = getattr(loaded, "__file__", None)
        if loaded_file and os.path.abspath(loaded_file) == path:
            sys.modules.setdefault(name, loaded)
            return loaded
    try:
        return importlib.import_module(name)
    except ImportError:
        pass
    if name == "shadow_atlas":
        # shadow_atlas imports multilight at top level; make sure the
        # already-loaded copy (this module) is findable under that name.
        sys.modules.setdefault("multilight", sys.modules[__name__])
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MAX_LIGHTS = 16
IES_TEX_UNIT = 14   # LTC 12/13, shadow atlas 11, core 0-9
GOBO_TEX_UNIT = 15
IES_SAMPLES = 64    # vertical-angle samples 0..180 per light
GOBO_TILE = 32      # gobo tile px per light (atlas 512x32)
_TYPE = {"sun": 0.0, "directional": 0.0, "point": 1.0, "bulb": 1.0,
         "spot": 2.0, "spotlight": 2.0, "area": 3.0, "softbox": 3.0,
         "rect": 3.0}


# ------------------------------------------------------------------ helpers
def _vec(value, name):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {value!r}. "
                         f"Example: {name}=(0, 0, 3).") from None
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return (x, y, z)


def _unit(a, name="direction"):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if n < 1e-12:
        raise ValueError(f"{name} must have nonzero length, got {a!r}. "
                         "Fix: give a real direction, e.g. (-1, -0.4, 0.7).")
    return (a[0] / n, a[1] / n, a[2] / n)


def _get(light, name, default=None):
    if isinstance(light, dict):
        return light.get(name, default)
    return getattr(light, name, default)


_NAMED = {"white": (1, 1, 1), "red": (1, .1, .05), "orange": (1, .45, .1),
          "amber": (1, .65, .2), "green": (.2, 1, .35), "teal": (.1, .8, .75),
          "blue": (.2, .45, 1), "purple": (.6, .3, 1), "pink": (1, .45, .65)}


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _kelvin_linear(kelvin):
    k = float(kelvin) / 100.0
    r = 255.0 if k <= 66 else 329.698727446 * (k - 60) ** -0.1332047592
    g = (99.4708025861 * math.log(k) - 161.1195681661) if k <= 66 \
        else 288.1221695283 * (k - 60) ** -0.0755148492
    b = 255.0 if k >= 66 else (0.0 if k <= 19 else
                               138.5177312231 * math.log(k - 10) - 305.0447927307)
    return tuple(_srgb_to_linear(min(255.0, max(0.0, v)) / 255.0)
                 for v in (r, g, b))


def _resolve_rgb(light):
    rgb = _get(light, "rgb")            # easy-layer objects resolve for us
    if rgb is not None:
        return _vec(rgb, "light color")
    color = _get(light, "color")
    if color is None:
        kelvin = _get(light, "kelvin")
        return _kelvin_linear(kelvin) if isinstance(kelvin, (int, float)) \
            else (1.0, 1.0, 1.0)
    if isinstance(color, str):
        key = color.strip().lower()
        if key in _NAMED:
            return tuple(float(v) for v in _NAMED[key])
        hexpart = key.removeprefix("#")
        if len(hexpart) == 6 and all(c in "0123456789abcdef" for c in hexpart):
            return tuple(_srgb_to_linear(int(hexpart[i:i + 2], 16) / 255)
                         for i in (0, 2, 4))
        raise ValueError(f"Unknown light color {color!r}. Use a name "
                         f"({', '.join(sorted(_NAMED))}), '#rrggbb', a linear "
                         "(r, g, b) tuple, or kelvin=3200.")
    rgb = _vec(color, "light color")
    if any(v < 0 for v in rgb):
        raise ValueError(f"light color channels must be >= 0, got {color!r}.")
    return rgb


# ------------------------------------------------------------- normalisation
def _normalize_one(light):
    if isinstance(light, dict) and "rgb" in light and "cos_outer" in light:
        return dict(light)              # already normalized; keep cone/radius
    kind = str(_get(light, "kind", None) or _get(light, "type", "sun")).lower()
    if kind not in _TYPE:
        raise ValueError(f"Unknown light kind {kind!r}. Valid: sun, point, "
                         "spot, area. Fix: use lights.sun()/point()/spot()/area().")
    power = float(_get(light, "power", 1.0)) * \
        (2.0 ** float(_get(light, "exposure", 0.0) or 0.0))
    if not math.isfinite(power) or power < 0:
        raise ValueError(f"light power must be finite and >= 0, got {power!r}.")
    # Shadow spec (shadow_atlas.py): cast_shadow + ShadowParams-shaped
    # bias/normal_bias/radius/near/far, from attribute, dict, or defaults.
    shadow = _get(light, "shadow")
    def _sh(name, default):
        value = _get(shadow, name) if shadow is not None else None
        return float(value) if isinstance(value, (int, float)) else default
    cast = _get(light, "cast_shadow", True)
    if shadow is not None and _get(shadow, "enabled", True) is False:
        cast = False
    out = {"kind": kind, "name": str(_get(light, "name", kind)),
           "power": power, "rgb": _resolve_rgb(light),
           "enabled": bool(_get(light, "enabled", True)),
           "position": (0.0, 0.0, 0.0), "direction": (0.0, 0.0, 1.0),
           "radius": 0.1, "range": 0.0, "decay": 2.0,
           "cos_outer": -1.0, "cos_inner": 1.0,
           "cast_shadow": bool(cast),
           "shadow_bias": _sh("bias", 0.0008),
           "shadow_normal_bias": _sh("normal_bias", 0.03),
           "shadow_radius": _sh("radius", 1.0),
           "shadow_near": _sh("near", 0.1),
           "shadow_far": _sh("far", 100.0),
           "shadow_strength": min(1.0, max(0.0, _sh("strength", 1.0))),
           "diffuse_factor": float(_get(light, "diffuse_factor", 1.0)),
           "glossy_factor": float(_get(light, "glossy_factor",
                                        _get(light, "specular_factor", 1.0))),
           "transmission_factor": float(_get(light, "transmission_factor", 1.0)),
           "volume_factor": float(_get(light, "volume_factor", 1.0)),
           "light_group": _get(light, "light_group"),
           "multiple_importance": bool(_get(light, "multiple_importance", True)),
           "ies": _get(light, "ies"), "gobo": _get(light, "gobo")}
    if kind in ("sun", "directional"):
        # Core convention: direction points *toward* the sun.
        out["direction"] = _unit(_vec(_get(light, "direction",
                                           (-0.55, -0.55, 0.8)), "sun direction"),
                                 "sun direction")
        out["position"] = out["direction"]
        return out
    out["position"] = _vec(_get(light, "position", (0, 0, 3)), f"{kind} position")
    rng = _get(light, "range")
    out["range"] = float(rng) if rng else 0.0
    if out["range"] < 0:
        raise ValueError(f"{kind} range must be >= 0, got {rng!r}.")
    if kind in ("point", "bulb"):
        out["radius"] = max(0.0, float(_get(light, "radius", 0.1)))
        out["decay"] = float(_get(light, "decay", 2.0))
        return out
    # spot / area: emission direction, from direction= or position->target
    direction = _get(light, "direction")
    if direction is None:
        target = _vec(_get(light, "target", (0, 0, 0)), f"{kind} target")
        delta = tuple(t - p for t, p in zip(target, out["position"]))
        direction = _unit(delta, f"{kind} aim (target minus position)")
    out["direction"] = _unit(_vec(direction, f"{kind} direction"),
                             f"{kind} direction")
    if kind in ("spot", "spotlight"):
        cone = float(_get(light, "cone_deg", 45.0))
        blend = min(1.0, max(0.0, float(_get(light, "blend", 0.4))))
        if not 1.0 <= cone <= 179.0:
            raise ValueError(f"spot cone_deg must be 1..179, got {cone!r}.")
        out["radius"] = max(0.0, float(_get(light, "radius", 0.1)))
        out["decay"] = float(_get(light, "decay", 2.0))
        out["cos_outer"] = math.cos(math.radians(cone / 2))
        out["cos_inner"] = math.cos(math.radians(cone / 2 * (1 - blend)))
        # GLSL smoothstep is undefined for equal edges (blend=0).
        if out["cos_inner"] <= out["cos_outer"]:
            out["cos_inner"] = min(1.0, out["cos_outer"] + 1e-4)
    else:  # area: LTC polygon corners; radius = sqrt(area/pi) so the
        # shader recovers area = pi*r^2 and radiance = power/area.
        width = float(_get(light, "width", 2.0))
        height = float(_get(light, "height", 1.0))
        if not (width > 0 and height > 0):
            raise ValueError(f"area width/height must be > 0, got "
                             f"{width}x{height}.")
        shape = str(_get(light, "shape", "rect")).lower()
        shape = {"rectangle": "rect", "circle": "disk"}.get(shape, shape)
        if shape not in ("rect", "square", "disk", "ellipse"):
            raise ValueError(f"area shape must be rect/square/disk/ellipse, "
                             f"got {shape!r}.")
        if shape == "square":
            height = width
        area = (math.pi * (width / 2) ** 2 if shape == "disk" else
                math.pi * width / 2 * height / 2 if shape == "ellipse"
                else width * height)
        out.update(spread_deg=float(_get(light, "spread_deg", 180.0) or 180.0),
                   two_sided=bool(_get(light, "two_sided", False)),
                   is_portal=bool(_get(light, "is_portal", False)),
                   barn_door=_get(light, "barn_door"),
                   grid_angle_deg=_get(light, "grid_angle_deg"))
        out["radius"] = math.sqrt(max(area, 0.0) / math.pi)
        out["width"], out["height"], out["shape"] = width, height, shape
        out["area_m2"] = area
        # params.y for area = tan(half shadow FOV), read by PCSS in GLSL
        out["cos_outer"] = math.tan(math.radians(60.0))  # 120deg tile
        _ltc = _sibling("area_ltc")
        out["corners"] = _ltc.area_corners(out)
    return out


def normalize_lights(lights):
    """Any accepted input -> list of plain dicts (enabled lights only)."""
    if lights is None:
        return []
    if hasattr(lights, "enabled_lights"):
        lights = list(lights.enabled_lights)
    elif isinstance(lights, dict) and "lights" in lights:
        lights = list(lights["lights"])
    elif hasattr(lights, "kind") or isinstance(lights, dict):
        lights = [lights]
    else:
        lights = list(lights)
    return [n for n in (_normalize_one(l) for l in lights) if n["enabled"]]


# ------------------------------------------------------------------- packing
@dataclass(frozen=True)
class PackedLights:
    """Uniform-array payload. Each field is MAX_LIGHTS vec4 tuples."""
    count: int
    pos_radius: tuple    # xyz position (sun: toward-sun dir), w soft radius
    dir_range: tuple     # xyz emission dir (sun: toward sun), w range, 0=inf
    color_power: tuple   # rgb linear colour, w power
    params: tuple        # x type, y cos_outer (area: tan half shadow
                         # FOV), z cos_inner, w decay
    names: tuple = ()
    area_pts: tuple = ()  # 8 polygon corners per light (vec4, w unused),
                          # rect repeats its last corner; 128 vec4 total
    extra: tuple = ()     # per light: spread cos outer/inner, portal, 2-sided
    ies_data: bytes = b""   # float32 64x16 IES factor rows (1.0 = none)
    gobo_data: bytes = b""  # float32 512x32 gobo tiles (1.0 = none)

    def flat(self, field):
        return tuple(v for vec in getattr(self, field) for v in vec)


def _extra_for(n):
    """ml_extra vec4: (spread cos outer, spread cos inner, portal, two_sided)."""
    if n["kind"] in ("area", "softbox", "rect"):
        spread = float(n.get("spread_deg", 180.0) or 180.0)
        if spread < 180.0:
            half = math.radians(spread / 2)
            outer, inner = math.cos(half), math.cos(half * 0.9)
        else:
            outer, inner = -1.0, -0.9   # smoothstep == 1 for cos >= 0
        return (outer, inner, 1.0 if n.get("is_portal") else 0.0,
                1.0 if n.get("two_sided") else 0.0)
    return (-1.0, -0.9, 0.0, 0.0)


def factor_texture_bytes(norm):
    """Bake per-light IES/gobo factors for the GL textures.

    Returns (ies_bytes, gobo_bytes) float32: IES 64 wide x 16 rows
    (row = light, x = vertical angle 0..180, phi=0 slice), gobo
    512x32 (32px tile per light, u/v in -1..1). Lights without
    IES/gobo bake 1.0, so the shader factor is a no-op for them.
    """
    ies = [1.0] * (IES_SAMPLES * MAX_LIGHTS)
    gobo = [1.0] * (GOBO_TILE * MAX_LIGHTS * GOBO_TILE)
    lights_mod = None
    for i, n in enumerate(norm[:MAX_LIGHTS]):
        if n.get("ies") is not None or n.get("gobo") is not None:
            lights_mod = lights_mod or _sibling("lights")
        if n.get("ies") is not None:
            profile = lights_mod.IESProfile.from_dict(n["ies"])
            for j in range(IES_SAMPLES):
                ies[i * IES_SAMPLES + j] = profile.factor_at(
                    180.0 * j / (IES_SAMPLES - 1))
        if n.get("gobo") is not None and n["kind"] in ("spot", "spotlight"):
            pattern = lights_mod.GoboPattern.from_dict(n["gobo"])
            for y in range(GOBO_TILE):
                v = 2.0 * (y + 0.5) / GOBO_TILE - 1.0
                for x in range(GOBO_TILE):
                    u = 2.0 * (x + 0.5) / GOBO_TILE - 1.0
                    gobo[y * GOBO_TILE * MAX_LIGHTS + i * GOBO_TILE + x] = \
                        pattern.factor(u, v)
    return (struct.pack(f"<{len(ies)}f", *ies),
            struct.pack(f"<{len(gobo)}f", *gobo))


def pack_lights(lights, truncate=False):
    """Pack <=16 lights into uniform arrays. >16 raises unless truncate."""
    norm = normalize_lights(lights)
    if len(norm) > MAX_LIGHTS:
        if not truncate:
            raise ValueError(
                f"{len(norm)} lights given, max is {MAX_LIGHTS} per frame. "
                "Fix: disable the weakest lights, or pass truncate=True to "
                f"keep the {MAX_LIGHTS} strongest automatically.")
        norm = sorted(norm, key=lambda n: n["power"], reverse=True)[:MAX_LIGHTS]
    pad = [(0.0, 0.0, 0.0, 0.0)] * (MAX_LIGHTS - len(norm))
    ies_data, gobo_data = factor_texture_bytes(norm)
    area_pts = []
    for n in norm:
        corners = [tuple(c) for c in n.get("corners", [])]
        corners = (corners + [corners[-1]] * 8)[:8] if corners \
            else [(0.0, 0.0, 0.0)] * 8
        area_pts.extend((*c, 0.0) for c in corners)
    area_pts.extend([(0.0, 0.0, 0.0, 0.0)] * (MAX_LIGHTS * 8 - len(area_pts)))
    return PackedLights(
        count=len(norm),
        pos_radius=tuple([(*n["position"], n["radius"]) for n in norm] + pad),
        dir_range=tuple([(*n["direction"], n["range"]) for n in norm] + pad),
        color_power=tuple([(*n["rgb"], n["power"]) for n in norm] + pad),
        params=tuple([(_TYPE[n["kind"]], n["cos_outer"], n["cos_inner"],
                       n["decay"]) for n in norm] + pad),
        names=tuple(n["name"] for n in norm),
        area_pts=tuple(area_pts),
        extra=tuple([_extra_for(n) for n in norm] + pad),
        ies_data=ies_data, gobo_data=gobo_data,
    )


# ---------------------------------------------------------------------- GLSL
GLSL_DECLARATIONS = """\
// --- ashen_easy multilight (contrib; upstream shader text unchanged) ---
uniform int ml_count;
uniform vec4 ml_pos_radius[16];
uniform vec4 ml_dir_range[16];
uniform vec4 ml_color_power[16];
uniform vec4 ml_params[16];
uniform vec4 ml_area_pts[128];  // 8 LTC polygon corners per light
uniform vec4 ml_extra[16];  // spread cos outer/inner, portal, two-sided
uniform sampler2D ml_ies;   // 64x16 baked IES factor (row per light)
uniform sampler2D ml_gobo;  // 512x32 baked gobo tiles (32px per light)
// LTC lookup (area_ltc.py): mat texel (a,b,c,d) of Minv, amp texel
// (A,C) GGX amplitudes; axes: x view angle, y roughness (sqrt scale).
uniform sampler2D ml_ltc_mat;
uniform sampler2D ml_ltc_amp;
// Shadow atlas (shadow_atlas.py). ml_shadow_on defaults false and every
// ml_shadow_info defaults to tile -1 via the guard below, so plain
// multilight (no atlas installed) is exactly the unshadowed path.
uniform bool ml_shadow_on;
uniform sampler2D ml_shadow_map;
uniform vec2 ml_shadow_texel;
uniform mat4 ml_shadow_mat[16];
uniform vec4 ml_shadow_tile[16];  // tile rect in atlas UV: offset.xy, scale.xy
uniform vec4 ml_shadow_info[16];  // base tile, tile count, depth bias, normal offset
uniform vec4 ml_shadow_soft[16];  // PCF radius (texels), strength, near, far
const vec2 ASHEN_POISSON[16] = vec2[16](
    vec2(-0.94, -0.40), vec2(0.94, 0.40), vec2(-0.09, -0.94),
    vec2(0.09, 0.94), vec2(-0.85, 0.53), vec2(0.85, -0.53),
    vec2(-0.53, -0.85), vec2(0.53, 0.85), vec2(-0.40, 0.09),
    vec2(0.40, -0.09), vec2(-0.09, 0.40), vec2(0.09, -0.40),
    vec2(-0.65, -0.20), vec2(0.65, 0.20), vec2(-0.20, 0.65),
    vec2(0.20, -0.65));
float ashen_linear_depth(float z, float near_p, float far_p) {
    return near_p * far_p / max(far_p - z * (far_p - near_p), 1e-6);
}
float ashen_shadow_vis(int i, float type, vec3 p, vec3 n) {
    if (!ml_shadow_on) return 1.0;
    vec4 info = ml_shadow_info[i];
    if (info.x < 0.0) return 1.0;
    int tile = int(info.x + 0.5);
    if (type > 0.5 && type < 1.5) {   // point: cube face by major axis
        vec3 d = p - ml_pos_radius[i].xyz;
        vec3 a = abs(d);
        int face;
        if (a.x >= a.y && a.x >= a.z) face = d.x >= 0.0 ? 0 : 1;
        else if (a.y >= a.z) face = d.y >= 0.0 ? 2 : 3;
        else face = d.z >= 0.0 ? 4 : 5;
        tile += face;
    }
    vec4 clip = ml_shadow_mat[tile] * vec4(p + n * info.w, 1.0);
    if (clip.w <= 1e-6) return 1.0;
    vec3 uvw = clip.xyz / clip.w * 0.5 + 0.5;
    if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0))))
        return 1.0;
    vec4 rect = ml_shadow_tile[tile];
    vec2 centre = rect.xy + uvw.xy * rect.zw;
    vec2 lo = rect.xy + 0.5 * ml_shadow_texel;
    vec2 hi = rect.xy + rect.zw - 0.5 * ml_shadow_texel;
    if (type > 2.5 && ml_shadow_soft[i].z > 0.0) {
        // Area light PCSS: blocker search, penumbra from light size and
        // blocker/receiver depths, then PCF at that radius. Penumbra
        // widens with light size + occluder distance, hardens at contact.
        float near_p = ml_shadow_soft[i].z;
        float far_p = ml_shadow_soft[i].w;
        float tile_px = rect.z / ml_shadow_texel.x;
        float tan_half = max(ml_params[i].y, 0.1);
        float light_r = ml_pos_radius[i].w;
        float d_r = ashen_linear_depth(uvw.z, near_p, far_p);
        float search = clamp(light_r / max(d_r * tan_half, 1e-4) * tile_px,
                             2.0, 28.0);
        float blocker_sum = 0.0;
        int blockers = 0;
        for (int j = 0; j < 16; ++j) {
            vec2 uv = clamp(centre + ASHEN_POISSON[j] * search
                            * ml_shadow_texel, lo, hi);
            float depth = texelFetch(ml_shadow_map,
                                     ivec2(uv / ml_shadow_texel), 0).r;
            if (depth < uvw.z - info.z) {
                blocker_sum += depth;
                blockers++;
            }
        }
        if (blockers == 0) return 1.0;
        float d_b = ashen_linear_depth(blocker_sum / float(blockers),
                                       near_p, far_p);
        float penumbra = 2.0 * light_r * max(d_r - d_b, 0.0)
                         / max(d_b, 1e-4);
        float radius = clamp(penumbra / max(2.0 * d_r * tan_half, 1e-4)
                             * tile_px,
                             max(ml_shadow_soft[i].x, 0.75), 32.0);
        float sum = 0.0;
        for (int j = 0; j < 16; ++j) {
            // two rings (outer + rotated inner) = 32 taps, less mottling
            vec2 off = ASHEN_POISSON[j];
            vec2 uv = clamp(centre + off * radius * ml_shadow_texel,
                            lo, hi);
            sum += step(uvw.z - info.z,
                        texelFetch(ml_shadow_map,
                                   ivec2(uv / ml_shadow_texel), 0).r);
            uv = clamp(centre + vec2(-off.y, off.x) * radius * 0.55
                       * ml_shadow_texel, lo, hi);
            sum += step(uvw.z - info.z,
                        texelFetch(ml_shadow_map,
                                   ivec2(uv / ml_shadow_texel), 0).r);
        }
        return mix(1.0, sum / 32.0, clamp(ml_shadow_soft[i].y, 0.0, 1.0));
    }
    float step_texels = max(ml_shadow_soft[i].x, 0.0);
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int k = -1; k <= 1; ++k) {
            vec2 uv = clamp(centre + vec2(float(k), float(j))
                            * step_texels * ml_shadow_texel, lo, hi);
            ivec2 texel = ivec2(uv / ml_shadow_texel);
            sum += step(uvw.z - info.z,
                        texelFetch(ml_shadow_map, texel, 0).r);
        }
    }
    return mix(1.0, sum / 9.0, clamp(ml_shadow_soft[i].y, 0.0, 1.0));
}
float ashen_ltc_integral(vec3 pts[8], mat3 minv) {
    // Analytic clamped-cosine integral over the transformed polygon,
    // normalised so a hemisphere = 1. Horizon-clipped edge integral.
    vec3 poly[8];
    for (int j = 0; j < 8; ++j) poly[j] = minv * pts[j];
    vec3 clipped[10];
    int count = 0;
    for (int j = 0; j < 8; ++j) {
        vec3 a = poly[(j + 7) % 8];
        vec3 b = poly[j];
        bool a_in = a.z >= 0.0;
        bool b_in = b.z >= 0.0;
        if (b_in) {
            if (!a_in) clipped[count++] = mix(a, b, a.z / (a.z - b.z));
            clipped[count++] = b;
        } else if (a_in) {
            clipped[count++] = mix(a, b, a.z / (a.z - b.z));
        }
    }
    if (count < 3) return 0.0;
    float total = 0.0;
    for (int j = 0; j < count; ++j) {
        vec3 a = normalize(clipped[j]);
        vec3 b = normalize(clipped[(j + 1) % count]);
        float theta = acos(clamp(dot(a, b), -1.0, 1.0));
        if (theta > 1e-4) total += theta * cross(a, b).z / sin(theta);
    }
    return abs(total) / (2.0 * 3.14159265);
}
float ashen_ies_gobo(int i, float type, vec3 p, vec3 l) {
    // IES: spot angle from emission axis, point angle from nadir (-Z emit
    // => cos = l.z). Gobo: spot cone uv, same frame as CPU cone_uv.
    float f = 1.0;
    float cosang = type > 1.5 ? dot(-l, ml_dir_range[i].xyz) : l.z;
    float theta = acos(clamp(cosang, -1.0, 1.0)) / 3.14159265;
    f *= texture(ml_ies, vec2(theta, (float(i) + 0.5) / 16.0)).r;
    if (type > 1.5) {
        vec3 dir = ml_dir_range[i].xyz;
        vec3 helper = abs(dir.z) < 0.9 ? vec3(0.0, 0.0, 1.0)
                                       : vec3(0.0, 1.0, 0.0);
        vec3 right = normalize(cross(dir, helper));
        vec3 up = cross(right, dir);
        vec3 delta = p - ml_pos_radius[i].xyz;
        float axial = max(dot(delta, dir), 1e-9);
        float cos_outer = ml_params[i].y;
        float tan_half = cos_outer > 0.0
            ? sqrt(max(1.0 - cos_outer * cos_outer, 1e-9)) / cos_outer : 1.0;
        vec2 uv = vec2(dot(delta, right), dot(delta, up))
                  / (axial * tan_half);
        if (abs(uv.x) <= 1.0 && abs(uv.y) <= 1.0)
            f *= texture(ml_gobo, vec2((float(i) + uv.x * 0.5 + 0.5) / 16.0,
                                       uv.y * 0.5 + 0.5)).r;
        else
            f = 0.0;
    }
    return f;
}
vec3 ashen_multilight(vec3 p, vec3 n, vec3 v, vec3 base,
                      float roughness, float metallic, float sun_vis) {
    vec3 total = vec3(0.0);
    for (int i = 0; i < 16; ++i) {
        if (i >= ml_count) break;
        float type = ml_params[i].x;
        vec3 color = ml_color_power[i].rgb;
        float power = ml_color_power[i].w;
        if (type > 2.5) {               // area: LTC diffuse + GGX specular
            vec3 centre = ml_pos_radius[i].xyz;
            if (ml_extra[i].z > 0.5) continue;  // portal: guides, no emit
            float facing = dot(ml_dir_range[i].xyz, p - centre);
            if (facing <= 0.0 && ml_extra[i].w < 0.5) continue;
            vec3 t = v - n * dot(v, n);
            vec3 tangent = length(t) > 1e-4 ? normalize(t)
                : normalize(cross(abs(n.z) < 0.9 ? vec3(0.0, 0.0, 1.0)
                                                 : vec3(0.0, 1.0, 0.0), n));
            vec3 bitangent = cross(n, tangent);
            vec3 pts[8];
            for (int j = 0; j < 8; ++j) {
                vec3 d = ml_area_pts[i * 8 + j].xyz - p;
                pts[j] = vec3(dot(d, tangent), dot(d, bitangent),
                              dot(d, n));
            }
            float diffuse = ashen_ltc_integral(pts, mat3(1.0));
            float cos_v = clamp(dot(n, v), 0.02, 1.0);
            vec2 ltc_uv = vec2(0.03125 + acos(cos_v) / 1.550794 * 0.9375,
                               0.03125 + sqrt(clamp((roughness - 0.05)
                                                    / 0.95, 0.0, 1.0))
                                         * 0.9375);
            vec4 m = texture(ml_ltc_mat, ltc_uv);
            vec4 amp = texture(ml_ltc_amp, ltc_uv);
            mat3 minv = mat3(m.x, 0.0, m.w, 0.0, m.z, 0.0, m.y, 0.0, 1.0);
            float specular = ashen_ltc_integral(pts, minv);
            float r = ml_pos_radius[i].w;
            float radiance = power / max(3.14159265 * r * r, 1e-9);
            float range = ml_dir_range[i].w;
            if (range > 0.0) {
                float d = length(centre - p);
                radiance *= pow(max(0.0, 1.0 - pow(d / range, 4.0)), 2.0);
            }
            float spread_cos = dot(ml_dir_range[i].xyz,
                                   normalize(p - centre));
            if (ml_extra[i].w > 0.5) spread_cos = abs(spread_cos);
            radiance *= smoothstep(ml_extra[i].x, ml_extra[i].y, spread_cos);
            float vis = ashen_shadow_vis(i, type, p, n);
            vec3 f0 = mix(vec3(0.04), base, metallic);
            total += radiance * color * vis
                     * (base * diffuse
                        + (f0 * amp.x + (1.0 - f0) * amp.y) * specular);
            continue;
        }
        vec3 l;
        float atten;
        if (type < 0.5) {                       // sun: pos = toward-sun dir
            l = normalize(ml_pos_radius[i].xyz);
            atten = power * sun_vis;            // stock shadow map, sun only
        } else {
            vec3 delta = ml_pos_radius[i].xyz - p;
            float d = length(delta);
            l = delta / max(d, 1e-6);
            float r = ml_pos_radius[i].w;
            float d_eff = sqrt(d * d + r * r);
            float range = ml_dir_range[i].w;
            float cutoff = range > 0.0
                ? pow(max(0.0, 1.0 - pow(d / range, 4.0)), 2.0) : 1.0;
            atten = power / pow(d_eff, ml_params[i].w) * cutoff;
            if (type > 1.5) {                   // spot cone
                float cosang = dot(-l, ml_dir_range[i].xyz);
                atten *= smoothstep(ml_params[i].y, ml_params[i].z, cosang);
            }
            atten *= ashen_ies_gobo(i, type, p, l);
        }
        float nl = max(dot(n, l), 0.0);
        if (nl <= 0.0 || atten <= 0.0) continue;
        if (type >= 0.5) atten *= ashen_shadow_vis(i, type, p, n);
        vec3 h = normalize(l + v);
        float shine = pow(max(dot(n, h), 0.0),
                          mix(170.0, 5.0, roughness * roughness));
        vec3 spec = mix(vec3(0.055), base, metallic) * (1.0 - 0.72 * roughness) * shine;
        total += atten * color * (base * nl + spec * nl * 2.8);
    }
    return total;
}
// --- end ashen_easy multilight ---
"""

# Core PBR wave12: ambient term gained the AO factor (ao*ambient*...).
# Accept both stock shapes; whichever ambient prefix the shader has is
# preserved verbatim in the patched line.
_STOCK_RADIANCES = (
    "vec3 radiance = ao*ambient*sky*base + "
    "lit*power*light_color*(base*nl+spec*nl*2.8);",
    "vec3 radiance = ambient*sky*base + "
    "lit*power*light_color*(base*nl+spec*nl*2.8);",
)
_STOCK_RADIANCE = _STOCK_RADIANCES[0]
# Current core shape (wave18, verified against surface.frag on disk):
# ambient and the sun term are separate statements, sun visibility uses
# the analytic shadow gradient (shadow_grad, not the old shadow_plane),
# and shine is the wave16 ndh/exp2 form. Multilight needs sun
# visibility whenever ANY light shades (sun-type lights in the rig use
# it), even on fragments facing away from the stock sun, so the patched
# block hoists `lit` and branches on ml_count. The ml_count==0 fallback
# body is the stock body verbatim, so an empty rig is pixel-identical
# to stock. _STOCK_BLOCK must match surface.frag byte for byte;
# tests/test_wave18_multilight_install.py asserts that against the
# real file, so core drift fails there instead of at install time.
_STOCK_BLOCK = """    vec3 radiance = ao*ambient*sky*base;
    if (nl > 0.0 && power > 0.0) {
        float lit = shadows_on ? visibility(shadow_uv, shadow_grad) : 1.0;
        vec3 hv = light_dir+v;
        vec3 half_angle = hv*inversesqrt(dot(hv,hv));
        float ndh = max(dot(n,half_angle),0.0);
        // ndh<=0.05: shine <= 0.05^5 ~ 3e-7 (roughest exponent),
        // far below 1 LSB; skip exp2/log2 there (wave16).
        float shine = ndh > 0.05 ? exp2(log2(ndh)
            * mix(170.0,5.0,rough*rough)) : 0.0;
        vec3 spec = mix(vec3(.055),base,metal) * (1.0-.72*rough) * shine;
        radiance += lit*power*light_color*(base*nl+spec*nl*2.8);
    }"""
_PATCHED_BLOCK = """    vec3 radiance = ao*ambient*sky*base;
    float lit = 1.0;
    if (shadows_on && (ml_count > 0 || (nl > 0.0 && power > 0.0)))
        lit = visibility(shadow_uv, shadow_grad);
    if (ml_count > 0) {
        radiance += ashen_multilight(world_pos, n, v, base, rough,
                                     metal, lit);
    } else if (nl > 0.0 && power > 0.0) {
        vec3 hv = light_dir+v;
        vec3 half_angle = hv*inversesqrt(dot(hv,hv));
        float ndh = max(dot(n,half_angle),0.0);
        // ndh<=0.05: shine <= 0.05^5 ~ 3e-7 (roughest exponent),
        // far below 1 LSB; skip exp2/log2 there (wave16).
        float shine = ndh > 0.05 ? exp2(log2(ndh)
            * mix(170.0,5.0,rough*rough)) : 0.0;
        vec3 spec = mix(vec3(.055),base,metal) * (1.0-.72*rough) * shine;
        radiance += lit*power*light_color*(base*nl+spec*nl*2.8);
    }"""
# Pre-wave16 split-block shape (shadow_plane + pow shine), kept so
# older stock shader texts / fixtures still patch; current core first.
_LEGACY_STOCK_BLOCK = """    vec3 radiance = ao*ambient*sky*base;
    if (nl > 0.0 && power > 0.0) {
        float lit = shadows_on ? visibility(shadow_uv, shadow_plane) : 1.0;
        vec3 half_angle = normalize(light_dir+v);
        float shine = pow(max(dot(n,half_angle),0.0), mix(170.0,5.0,material.x*material.x));
        vec3 spec = mix(vec3(.055),base,material.y) * (1.0-.72*material.x) * shine;
        radiance += lit*power*light_color*(base*nl+spec*nl*2.8);
    }"""
_LEGACY_PATCHED_BLOCK = """    vec3 radiance = ao*ambient*sky*base;
    float lit = 1.0;
    if (shadows_on && (ml_count > 0 || (nl > 0.0 && power > 0.0)))
        lit = visibility(shadow_uv, shadow_plane);
    if (ml_count > 0) {
        radiance += ashen_multilight(world_pos, n, v, base, material.x,
                                     material.y, lit);
    } else if (nl > 0.0 && power > 0.0) {
        vec3 half_angle = normalize(light_dir+v);
        float shine = pow(max(dot(n,half_angle),0.0), mix(170.0,5.0,material.x*material.x));
        vec3 spec = mix(vec3(.055),base,material.y) * (1.0-.72*material.x) * shine;
        radiance += lit*power*light_color*(base*nl+spec*nl*2.8);
    }"""
_STOCK_BLOCKS = ((_STOCK_BLOCK, _PATCHED_BLOCK),
                 (_LEGACY_STOCK_BLOCK, _LEGACY_PATCHED_BLOCK))
# ml_count==0 falls back to the stock sun term. This is also load-bearing:
# without it the GLSL compiler strips light_dir/light_color/power as dead
# uniforms and Renderer.render() KeyErrors writing them (caught on real GL).
def _patched_radiance(stock):
    prefix = stock.split(" + lit*power")[0]
    return (prefix + " + (ml_count > 0 ? "
            "ashen_multilight(world_pos, n, v, base, material.x, "
            "material.y, lit) : "
            "lit*power*light_color*(base*nl+spec*nl*2.8));")


def patch_surface_fragment(source):
    """Return upstream surface.frag text patched for multi-light.

    Pure text transform; the upstream file is never modified. Raises if the
    shader shape is not the one this was written against, so an upstream
    change fails loudly instead of silently rendering one sun.
    """
    if "ashen_multilight" in source:
        raise ValueError("fragment shader already patched for multilight; "
                         "patch the stock upstream text, not a patched copy.")
    if "void main()" not in source:
        raise ValueError("no void main() in fragment shader; cannot patch.")
    patched = source.replace("void main()",
                             GLSL_DECLARATIONS + "\nvoid main()", 1)
    for stock_block, patched_block in _STOCK_BLOCKS:
        if stock_block in patched:
            return patched.replace(stock_block, patched_block, 1)
    stock = next((s for s in _STOCK_RADIANCES if s in patched), None)
    if stock is None:
        raise ValueError("stock radiance line/block not found in fragment "
                         "shader; upstream surface.frag changed. Fix: update "
                         "_STOCK_BLOCK/_STOCK_RADIANCES in multilight.py.")
    return patched.replace(stock, _patched_radiance(stock), 1)


# -------------------------------------------------------------- GL bridging
_UNIFORMS = (("ml_pos_radius", "pos_radius"), ("ml_dir_range", "dir_range"),
             ("ml_color_power", "color_power"), ("ml_params", "params"))


def apply_uniforms(program, packed):
    """Write packed lights into a moderngl-like program. Returns set names.

    Uses ``uniform.write(bytes)`` (exact for vec4 arrays) with a ``.value``
    fallback, so fake programs in tests exercise the same path.
    """
    done = []
    try:
        count_u = program["ml_count"]
    except Exception:
        raise ValueError("program has no ml_count uniform; was it built "
                         "from patch_surface_fragment() output?") from None
    if hasattr(count_u, "write"):
        count_u.write(struct.pack("<i", packed.count))
    else:
        count_u.value = packed.count
    done.append("ml_count")
    for uniform_name, field in _UNIFORMS:
        uniform = program[uniform_name]
        flat = packed.flat(field)
        if hasattr(uniform, "write"):
            uniform.write(struct.pack(f"<{len(flat)}f", *flat))
        else:
            uniform.value = getattr(packed, field)
        done.append(uniform_name)
    # LTC polygon corners (absent on pre-wave6 fake programs: skip then)
    try:
        uniform = program["ml_area_pts"]
    except Exception:
        return done
    flat = packed.flat("area_pts") if packed.area_pts else (0.0,) * 512
    if hasattr(uniform, "write"):
        uniform.write(struct.pack(f"<{len(flat)}f", *flat))
    else:
        uniform.value = packed.area_pts
    done.append("ml_area_pts")
    try:
        uniform = program["ml_extra"]
    except Exception:
        return done
    flat = packed.flat("extra") if packed.extra else (0.0,) * 64
    if hasattr(uniform, "write"):
        uniform.write(struct.pack(f"<{len(flat)}f", *flat))
    else:
        uniform.value = packed.extra
    done.append("ml_extra")
    return done


# Core renderer uniform names cached in renderer._u_surface (renderer.py
# _SURFACE_UNIFORMS, wave18). A swapped-in program needs its own cache
# or render() keeps writing uniforms into the stock program -- and a
# name missing here is never written into the patched program at all
# (caster_depth_map/shadow_grad_* were missing: sun shadows in the
# multilight program read default-zero uniforms). Keep in lock-step
# with renderer.py; test_wave18_multilight_install.py compares the two
# lists against the real renderer source.
_SURFACE_UNIFORMS = (
    "sun_matrix", "camera_matrix", "light_dir", "light_color", "horizon",
    "power", "ambient", "fog_density", "shadows_on", "shadow_map",
    "mirror_map", "mirror_enabled", "surface_time", "plane_z",
    "viewport_px", "caster_slope_map", "eye", "cam_right", "cam_up",
    "mirror_pass", "transmission_on", "albedo_map", "emissive_map",
    "normal_map", "ao_map", "alpha_map", "scene_map", "textured",
    "albedo_srgb", "shadow_min_map", "shadow_earlyout", "has_emissive_map",
    "emissive_srgb", "has_normal_map", "has_ao_map", "has_alpha_map",
    "alpha_mode", "wrap_mode",
    # wave15/16 shadow path: caster depth/slope gathers + analytic
    # receiver-depth gradient basis (vertex-shader uniforms).
    "caster_depth_map", "shadow_size_f", "shadow_unscale",
    "shadow_valid_range", "shadow_inv_size", "shadow_grad_u",
    "shadow_grad_v", "shadow_grad_w", "shadow_grad_k",
    "roughness_map", "metallic_map", "has_roughness_map",
    "has_metallic_map", "triplanar_on", "triplanar_scale",
    "triplanar_blend", "proc_on", "proc_kind", "proc_detail",
    "proc_scale", "proc_distortion", "proc_bump", "proc_offset",
    "proc_color_a", "proc_color_b", "proc_rough", "proc_metal")


def _clear_gpu_cache(renderer):
    cache = getattr(renderer, "_gpu_cache", None)
    if not cache:
        return
    release_entry = getattr(renderer, "_release_gpu_entry", None)
    for entry in list(cache.values()):
        if callable(release_entry):
            release_entry(entry)
        else:
            for vao in entry.get("vaos", ()):
                vao.release()
            for buf in entry.get("buffers", ()):
                buf.release()
    cache.clear()


def _swap_renderer_program(renderer, new_program):
    """Point a Core Renderer at ``new_program``; return saved state.

    Current core caches VAOs bound to the program that was current at
    first render, caches surface uniform objects in ``_u_surface``, and
    draws opaque no-map groups with a slim one-sun ``plain`` program.
    Swapping ``renderer.surface`` alone therefore changes no pixels
    (caught by proof_a03: LOO all zero, AgX diff exactly 0). So: clear
    the GPU cache (VAOs rebuild against the new program), refresh the
    uniform cache, and force plain flags off while installed.
    Duck-typed: fake renderers without these attributes are untouched.
    """
    saved = {"surface": renderer.surface}
    if hasattr(renderer, "_u_surface"):
        saved["_u_surface"] = renderer._u_surface
        uniforms = {}
        for name in _SURFACE_UNIFORMS:
            try:
                uniforms[name] = new_program[name]
            except Exception:
                pass            # uniform optimised out of this program
        renderer._u_surface = uniforms
    if hasattr(renderer, "_plain_flags"):
        saved["_plain_flags"] = renderer.__dict__.get("_plain_flags")
        renderer._plain_flags = lambda opaque: [False] * len(opaque)
    renderer.surface = new_program
    _clear_gpu_cache(renderer)
    return saved


def _restore_renderer_program(renderer, saved):
    if saved is None:
        return
    renderer.surface = saved["surface"]
    if "_u_surface" in saved:
        renderer._u_surface = saved["_u_surface"]
    if "_plain_flags" in saved:
        if saved["_plain_flags"] is None:
            renderer.__dict__.pop("_plain_flags", None)
        else:
            renderer._plain_flags = saved["_plain_flags"]
    _clear_gpu_cache(renderer)


def _create_factor_textures(ctx, packed):
    """IES/gobo factor textures (units 14/15); None on fake ctx."""
    make = getattr(ctx, "texture", None)
    if make is None or not packed.ies_data:
        return None
    textures = []
    for size, data in (((IES_SAMPLES, MAX_LIGHTS), packed.ies_data),
                       ((GOBO_TILE * MAX_LIGHTS, GOBO_TILE),
                        packed.gobo_data)):
        tex = make(size, 1, data=data, dtype="f4")
        try:
            import moderngl as gl
            tex.filter = (gl.LINEAR, gl.LINEAR)
        except Exception:
            pass
        tex.repeat_x = tex.repeat_y = False
        textures.append(tex)
    return tuple(textures)


def _bind_factor_textures(program, textures):
    if not textures:
        return []
    done = []
    for name, unit, tex in (("ml_ies", IES_TEX_UNIT, textures[0]),
                            ("ml_gobo", GOBO_TEX_UNIT, textures[1])):
        tex.use(unit)
        try:
            uniform = program[name]
        except Exception:
            continue
        if hasattr(uniform, "value"):
            uniform.value = unit
        else:
            uniform.write(struct.pack("<i", unit))
        done.append(name)
    return done


class MultiLightHandle:
    """Owns the swapped-in program; restore() puts the stock one back."""

    def __init__(self, renderer, old_program, new_program, packed,
                 ltc_textures=None, saved_state=None, factor_textures=None):
        self.renderer, self.old = renderer, old_program
        self.program, self.packed = new_program, packed
        self.ltc_textures = ltc_textures
        self.factor_textures = factor_textures
        self._saved_state = saved_state

    def set_lights(self, lights, truncate=False):
        self.packed = pack_lights(lights, truncate=truncate)
        apply_uniforms(self.program, self.packed)
        self._bind_ltc()
        if self.factor_textures:  # rebake IES/gobo for the new rig
            for tex, data in zip(self.factor_textures,
                                 (self.packed.ies_data,
                                  self.packed.gobo_data)):
                write = getattr(tex, "write", None)
                if callable(write):
                    write(data)
            _bind_factor_textures(self.program, self.factor_textures)
        return self.packed

    def _bind_ltc(self):
        if self.ltc_textures:
            _ltc = _sibling("area_ltc")
            _ltc.bind_ltc_textures(self.program, self.ltc_textures)

    def restore(self):
        if self.renderer.surface is self.program:
            if self._saved_state is not None:
                _restore_renderer_program(self.renderer, self._saved_state)
                self._saved_state = None
            else:
                self.renderer.surface = self.old
        release = getattr(self.program, "release", None)
        if callable(release):
            release()
        for tex in (self.ltc_textures or ()) + (self.factor_textures or ()):
            release = getattr(tex, "release", None)
            if callable(release):
                release()
        self.ltc_textures = None
        self.factor_textures = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()


def stock_shaders():
    """(vertex, fragment) stock surface shader texts from ashen_core."""
    from importlib.resources import files
    shaders = files("ashen_core").joinpath("shaders")
    return (shaders.joinpath("surface.vert").read_text(),
            shaders.joinpath("surface.frag").read_text())


def install_multilight(renderer, lights, vertex_shader=None,
                       fragment_shader=None, truncate=False, shadows=False,
                       **shadow_kwargs):
    """Swap a multi-light surface program into a Core Renderer (duck-typed).

    One call: ``install_multilight(renderer, rig)`` -- shader texts are
    read from the installed ``ashen_core`` package (never modified);
    pass ``vertex_shader``/``fragment_shader`` only to override.
    ``renderer.render()`` then shades with every light in ``lights``; call
    ``handle.set_lights(...)`` between frames to change the rig, and
    ``handle.restore()`` to return to the stock one-sun program.

    ``shadows=True`` also installs the point/spot/area shadow atlas
    (``shadow_atlas.py``; extra kwargs ``atlas_size``/``tile_size``/
    ``on_overflow`` go there) and returns its handle -- same
    set_lights/restore/render pattern, plus ``handle.stats``.
    """
    if shadows:
        install_shadow_multilight = _sibling(
            "shadow_atlas").install_shadow_multilight
        return install_shadow_multilight(
            renderer, lights, vertex_shader=vertex_shader,
            fragment_shader=fragment_shader, truncate=truncate,
            **shadow_kwargs)
    if shadow_kwargs:
        raise ValueError(f"shadow options {sorted(shadow_kwargs)} need "
                         "shadows=True.")
    if vertex_shader is None or fragment_shader is None:
        stock_vert, stock_frag = stock_shaders()
        vertex_shader = stock_vert if vertex_shader is None else vertex_shader
        fragment_shader = stock_frag if fragment_shader is None else fragment_shader
    packed = pack_lights(lights, truncate=truncate)
    patched = patch_surface_fragment(fragment_shader)
    program = renderer.ctx.program(vertex_shader=vertex_shader,
                                   fragment_shader=patched)
    apply_uniforms(program, packed)
    # LTC lookup textures (units 12/13); None on fake ctx in unit tests.
    _ltc = _sibling("area_ltc")
    ltc_textures = _ltc.create_ltc_textures(renderer.ctx)
    if ltc_textures:
        _ltc.bind_ltc_textures(program, ltc_textures)
    factor_textures = _create_factor_textures(renderer.ctx, packed)
    if factor_textures:
        _bind_factor_textures(program, factor_textures)
    old = renderer.surface
    saved_state = _swap_renderer_program(renderer, program)
    return MultiLightHandle(renderer, old, program, packed, ltc_textures,
                            saved_state=saved_state,
                            factor_textures=factor_textures)


def render_with_lights(renderer, scene, camera, lights, truncate=False,
                       shadows=False, **render_kwargs):
    """Render one frame with ``lights``, then restore the stock program.

    ``rgb = render_with_lights(renderer, scene, camera, light_rig(...))``
    Returns whatever ``renderer.render`` returns (HxWx3 uint8 for Core).
    ``shadows=True`` adds point/spot/area shadow-atlas shadows.
    """
    with install_multilight(renderer, lights, truncate=truncate,
                            shadows=shadows):
        return renderer.render(scene, camera, **render_kwargs)



# --------------------------------- IES/gobo CPU factor, culling, light tree
def _ies_gobo_factor(light, point):
    """IES candela + gobo cookie factor for point/spot CPU shading.
    Specs may be lights.IESProfile/GoboPattern objects, preset names or
    dicts. GL path bakes the same factors into textures at pack time
    (IES phi=0 slice; CPU keeps full horizontal variation)."""
    factor = 1.0
    ies, gobo = light.get("ies"), light.get("gobo")
    if ies is None and gobo is None:
        return 1.0
    lights_mod = _sibling("lights")
    delta = tuple(point[k] - light["position"][k] for k in range(3))
    d = math.sqrt(sum(c * c for c in delta))
    if d < 1e-12:
        return 1.0
    emit = tuple(c / d for c in delta)
    if ies is not None:
        profile = lights_mod.IESProfile.from_dict(ies)
        if light["kind"] in ("spot", "spotlight"):
            cosang = min(1.0, max(-1.0, sum(emit[k] * light["direction"][k]
                                            for k in range(3))))
            factor *= profile.factor_at(math.degrees(math.acos(cosang)))
        else:  # point: IES nadir = straight down
            factor *= profile.factor_at(
                math.degrees(math.acos(min(1.0, max(-1.0, -emit[2])))),
                math.degrees(math.atan2(emit[1], emit[0])) % 360)
    if gobo is not None and light["kind"] in ("spot", "spotlight"):
        pattern = lights_mod.GoboPattern.from_dict(gobo)
        direction = light["direction"]
        helper = (0.0, 0.0, 1.0) if abs(direction[2]) < 0.9 else (0.0, 1.0, 0.0)
        right = _unit((direction[1] * helper[2] - direction[2] * helper[1],
                       direction[2] * helper[0] - direction[0] * helper[2],
                       direction[0] * helper[1] - direction[1] * helper[0]),
                      "gobo right")
        up = (right[1] * direction[2] - right[2] * direction[1],
              right[2] * direction[0] - right[0] * direction[2],
              right[0] * direction[1] - right[1] * direction[0])
        axial = max(sum(delta[k] * direction[k] for k in range(3)), 1e-9)
        cos_outer = light.get("cos_outer", -1.0)
        tan_half = math.sqrt(max(1 - cos_outer ** 2, 1e-9)) / max(cos_outer, 1e-9) \
            if cos_outer > 0 else 1.0
        u = sum(delta[k] * right[k] for k in range(3)) / (axial * tan_half)
        v = sum(delta[k] * up[k] for k in range(3)) / (axial * tan_half)
        factor *= pattern.factor(u, v) if abs(u) <= 1 and abs(v) <= 1 else 0.0
    return factor


def estimate_contribution(light, point, normal=None):
    """Cheap upper-bound contribution of one light at a point (for
    culling / light-tree weights): power falloff x cone x NdotL x
    luminance, area lights via solid-angle approximation."""
    norm = _normalize_one(light) if not (isinstance(light, dict)
                                         and "cos_outer" in light) else light
    if not norm["enabled"] or norm["power"] <= 0:
        return 0.0
    p = _vec(point, "point")
    lum = 0.2126 * norm["rgb"][0] + 0.7152 * norm["rgb"][1] + 0.0722 * norm["rgb"][2]
    if norm["kind"] in ("sun", "directional"):
        atten, l = norm["power"], norm["direction"]
    else:
        delta = tuple(norm["position"][k] - p[k] for k in range(3))
        d = math.sqrt(sum(c * c for c in delta))
        l = tuple(c / max(d, 1e-9) for c in delta)
        if norm["range"] > 0 and d >= norm["range"]:
            return 0.0
        if norm["kind"] in ("area", "softbox", "rect"):
            if norm.get("is_portal"):
                return 0.0            # portal guides sampling, no emit
            cos_emit = -sum(norm["direction"][k] * l[k] for k in range(3))
            if norm.get("two_sided"):
                cos_emit = abs(cos_emit)
            cos_emit = max(0.0, cos_emit)
            spread = float(norm.get("spread_deg", 180.0) or 180.0)
            if spread < 180.0:
                half = math.radians(spread / 2)
                t = min(1.0, max(0.0, (cos_emit - math.cos(half))
                                 / max(math.cos(half * 0.9)
                                       - math.cos(half), 1e-9)))
                cos_emit *= t * t * (3 - 2 * t)
            atten = norm["power"] * cos_emit / (math.pi * max(d, 0.05) ** 2)
        else:
            atten = norm["power"] / math.sqrt(d * d + norm["radius"] ** 2) ** norm["decay"]
            if norm["kind"] in ("spot", "spotlight"):
                cosang = -sum(l[k] * norm["direction"][k] for k in range(3))
                if cosang <= norm["cos_outer"]:
                    return 0.0
        atten *= _ies_gobo_factor(norm, p)
    if normal is not None:
        n = _unit(_vec(normal, "normal"), "normal")
        atten *= max(0.0, sum(n[k] * l[k] for k in range(3)))
    return atten * lum * norm.get("diffuse_factor", 1.0)


def cull_lights(lights, point, normal=None, max_lights=MAX_LIGHTS,
                min_contribution=0.0):
    """Keep the strongest lights at a point (tiled/clustered forward
    culling): returns (kept_normalized, dropped_names) sorted by
    estimated contribution descending."""
    norm = normalize_lights(lights)
    scored = sorted(((estimate_contribution(n, point, normal), n)
                     for n in norm), key=lambda t: -t[0])
    kept = [n for score, n in scored
            if score > min_contribution][:int(max_lights)]
    kept_ids = {id(n) for n in kept}
    return kept, [n["name"] for _, n in scored if id(n) not in kept_ids]


def cluster_lights(lights, bounds, resolution=(4, 4, 4), max_per_cluster=MAX_LIGHTS):
    """Clustered-forward assignment: {(i,j,k): [light names]} for grid
    cells over bounds; a light joins cells within its range (sun/area
    with no range join all), capped per cluster by contribution at the
    cell centre."""
    lo, hi = _vec(bounds[0], "bounds lo"), _vec(bounds[1], "bounds hi")
    res = tuple(int(r) for r in resolution)
    if len(res) != 3 or min(res) < 1 or any(hi[i] <= lo[i] for i in range(3)):
        raise ValueError(f"bad cluster bounds/resolution {bounds!r} {resolution!r}.")
    norm = normalize_lights(lights)
    out = {}
    for idx in [(i, j, k) for i in range(res[0]) for j in range(res[1])
                for k in range(res[2])]:
        centre = tuple(lo[a] + (idx[a] + 0.5) / res[a] * (hi[a] - lo[a])
                       for a in range(3))
        cell_r = 0.5 * math.sqrt(sum(((hi[a] - lo[a]) / res[a]) ** 2
                                     for a in range(3)))
        members = []
        for n in norm:
            if n["kind"] in ("sun", "directional") or not n["range"]:
                members.append(n)
            else:
                d = math.sqrt(sum((n["position"][a] - centre[a]) ** 2
                                  for a in range(3)))
                if d <= n["range"] + cell_r:
                    members.append(n)
        members.sort(key=lambda n: -estimate_contribution(n, centre))
        out[idx] = [n["name"] for n in members[:int(max_per_cluster)]]
    return out


def select_lights_importance(lights, point, normal=None, count=4, seed=0):
    """Light-tree style stochastic selection (Cycles light tree subset):
    sample ``count`` lights with probability proportional to estimated
    contribution (deterministic given seed, systematic resampling).
    Returns [(normalized_light, pdf, weight)] where weight=1/(count*pdf)
    so sum(weight * contribution) is an unbiased estimator."""
    import random as _random
    norm = normalize_lights(lights)
    scores = [estimate_contribution(n, point, normal) for n in norm]
    total = sum(scores)
    if total <= 0 or not norm:
        return []
    count = max(1, int(count))
    rng = _random.Random(seed)
    start = rng.random() / count
    picks, cumulative, j = [], 0.0, 0
    for i in range(count):
        target = (start + i / count) * total
        while j < len(norm) - 1 and cumulative + scores[j] < target:
            cumulative += scores[j]; j += 1
        pdf = scores[j] / total
        if pdf > 0:
            picks.append((norm[j], pdf, 1.0 / (count * pdf)))
    return picks


def shade_point_grouped(point, normal, view_dir, albedo, lights,
                        roughness=0.7, metallic=0.0):
    """Light-group passes: {group: linear RGB} summing to shade_point
    (ungrouped under None)."""
    norm = normalize_lights(lights)
    groups = {}
    for n in norm:
        groups.setdefault(n.get("light_group"), []).append(n)
    return {g: shade_point(point, normal, view_dir, albedo, members,
                           roughness, metallic)
            for g, members in groups.items()}


# ------------------------------------------------------------ CPU reference
def shade_point(point, normal, view_dir, albedo, lights, roughness=0.7,
                metallic=0.0, visibility=None):
    """Linear radiance at a point; same maths as the GLSL above.

    ``visibility`` optionally gives a per-light shadow factor 0..1 (same
    order as the enabled lights). In the GL path only suns get a real
    factor (the stock shadow map); the rest are 1.0.
    """
    p = _vec(point, "point")
    n = _unit(_vec(normal, "normal"), "normal")
    v = _unit(_vec(view_dir, "view_dir"), "view_dir")
    base = _vec(albedo, "albedo")
    norm = normalize_lights(lights)
    total = [0.0, 0.0, 0.0]
    for i, light in enumerate(norm):
        vis = 1.0 if visibility is None else float(visibility[i])
        if vis <= 0.0:
            continue
        if light["kind"] in ("area", "softbox", "rect"):
            if light.get("is_portal"):
                continue              # portal guides sampling, no emit
            _ltc = _sibling("area_ltc")
            # diffuse/glossy contribution split via two LTC evaluations
            # (metallic=1, albedo=white isolates specular approximately
            # only when factors differ; exact path is factor==1).
            rgb = _ltc.ltc_shade(p, n, v, base, light,
                                 roughness=roughness, metallic=metallic,
                                 visibility=vis)
            df, gf = light.get("diffuse_factor", 1.0), light.get("glossy_factor", 1.0)
            if df != 1.0 or gf != 1.0:
                comp = _ltc.ltc_components(p, n, v, light, roughness)
                amp_a, amp_c = comp["amp"]
                rgb = tuple(comp["radiance"] * comp["rgb"][k] * vis * (
                    base[k] * comp["diffuse"] * df +
                    ((0.04 + (base[k] - 0.04) * metallic) * amp_a +
                     (1 - (0.04 + (base[k] - 0.04) * metallic)) * amp_c)
                    * comp["specular"] * gf) for k in range(3))
            for k in range(3):
                total[k] += rgb[k]
            continue
        if light["kind"] in ("sun", "directional"):
            l = light["direction"]
            atten = light["power"] * vis
        else:
            delta = tuple(light["position"][k] - p[k] for k in range(3))
            d = math.sqrt(sum(c * c for c in delta))
            l = tuple(c / max(d, 1e-6) for c in delta)
            d_eff = math.sqrt(d * d + light["radius"] ** 2)
            cutoff = 1.0
            if light["range"] > 0:
                cutoff = max(0.0, 1.0 - (d / light["range"]) ** 4) ** 2
            if light["kind"] in ("area", "softbox", "rect"):
                cos_emit = max(0.0, -sum(light["direction"][k] * l[k]
                                         for k in range(3)))
                atten = (light["power"] * cos_emit
                         / (math.pi * d_eff * d_eff) * cutoff)
            else:
                atten = light["power"] / d_eff ** light["decay"] * cutoff
                if light["kind"] in ("spot", "spotlight"):
                    cosang = -sum(l[k] * light["direction"][k] for k in range(3))
                    t = min(1.0, max(0.0, (cosang - light["cos_outer"])
                                     / (light["cos_inner"] - light["cos_outer"])))
                    atten *= t * t * (3 - 2 * t)
            atten *= vis * _ies_gobo_factor(light, p)
        nl = max(0.0, sum(n[k] * l[k] for k in range(3)))
        if nl <= 0.0 or atten <= 0.0:
            continue
        h = _unit(tuple(l[k] + v[k] for k in range(3)), "half vector")
        shine = max(0.0, sum(n[k] * h[k] for k in range(3))) ** \
            (170.0 + (5.0 - 170.0) * roughness * roughness)
        for k in range(3):
            spec = (0.055 + (base[k] - 0.055) * metallic) \
                * (1.0 - 0.72 * roughness) * shine
            total[k] += atten * light["rgb"][k] * (
                base[k] * nl * light.get("diffuse_factor", 1.0)
                + spec * nl * 2.8 * light.get("glossy_factor", 1.0))
    return tuple(total)


# ---------------------------------------------------------------- proof PNG
def proof_lights():
    """The proof rig: warm sun + magenta point + cyan spot + violet area."""
    return [
        {"type": "sun", "name": "sun", "direction": (-0.45, -0.25, 0.86),
         "power": 0.22, "color": (1.0, 0.78, 0.52)},
        {"type": "point", "name": "magenta_point", "position": (-3.0, -1.6, 2.1),
         "power": 10.0, "color": (1.0, 0.10, 0.38), "radius": 0.15},
        {"type": "spot", "name": "cyan_spot", "position": (4.0, -1.6, 3.4),
         "target": (1.7, 0.1, 0.2), "cone_deg": 48, "blend": 0.55,
         "power": 78.0, "color": (0.04, 0.58, 1.0), "radius": 0.12},
        {"type": "area", "name": "violet_area", "position": (0.0, 2.6, 3.2),
         "target": (0.0, 0.0, 0.5), "width": 3.0, "height": 1.6,
         "power": 16.0, "color": (0.52, 0.28, 1.0)},
    ]


_SPHERES = [(-1.15, 0.0, 0.78, 0.78, (0.72, 0.72, 0.72)),
            (1.18, 0.25, 0.62, 0.62, (0.72, 0.72, 0.72)),
            (0.05, 1.25, 0.46, 0.46, (0.72, 0.72, 0.72))]


def _hit(origin, direction):
    """Nearest (t, normal, albedo) against ground plane + spheres, or None."""
    best = None
    if direction[2] < -1e-9:
        t = -origin[2] / direction[2]
        if t > 1e-6:
            x, y = origin[0] + direction[0] * t, origin[1] + direction[1] * t
            checker = 0.46 if (int(math.floor(x)) + int(math.floor(y))) % 2 else 0.36
            best = (t, (0.0, 0.0, 1.0), (checker, checker, checker))
    for cx, cy, cz, r, albedo in _SPHERES:
        oc = (origin[0] - cx, origin[1] - cy, origin[2] - cz)
        b = sum(oc[k] * direction[k] for k in range(3))
        c = sum(v * v for v in oc) - r * r
        disc = b * b - c
        if disc < 0:
            continue
        t = -b - math.sqrt(disc)
        if t > 1e-6 and (best is None or t < best[0]):
            p = tuple(origin[k] + direction[k] * t for k in range(3))
            normal = tuple((p[k] - (cx, cy, cz)[k]) / r for k in range(3))
            best = (t, normal, albedo)
    return best


def _occluded(origin, direction, max_t):
    for cx, cy, cz, r, _ in _SPHERES:
        oc = (origin[0] - cx, origin[1] - cy, origin[2] - cz)
        b = sum(oc[k] * direction[k] for k in range(3))
        c = sum(v * v for v in oc) - r * r
        disc = b * b - c
        if disc >= 0 and 1e-4 < -b - math.sqrt(disc) < max_t:
            return True
    return False


def _png_bytes(width, height, rows):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + row for row in rows)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def render_proof_png(path, width=640, height=360, lights=None):
    """Analytic CPU proof: grey spheres/ground, coloured lights do the work.

    Same shading maths as the GLSL (plus analytic shadows for every light,
    which the GL path does not have yet for non-sun lights). Returns stats
    including left/right colour means so tests can assert the magenta point
    really owns the left of frame and the cyan spot the right.
    """
    if not (16 <= width <= 1280 and 16 <= height <= 720):
        raise ValueError(f"proof size must be within 1280x720, got {width}x{height}.")
    lights = proof_lights() if lights is None else lights
    norm = normalize_lights(lights)
    eye = (0.0, -6.6, 3.1)
    target = (0.0, 0.1, 0.65)
    fwd = _unit(tuple(target[k] - eye[k] for k in range(3)), "camera forward")
    right = _unit((fwd[1], -fwd[0], 0.0), "camera right")
    up = tuple(right[(k + 1) % 3] * fwd[(k + 2) % 3]
               - right[(k + 2) % 3] * fwd[(k + 1) % 3] for k in range(3))
    tan_half = math.tan(math.radians(21.0))
    aspect = width / height
    rows, left, right_sum, counts = [], [0.0] * 3, [0.0] * 3, [0, 0]
    for py in range(height):
        row = bytearray()
        v = (1.0 - 2.0 * (py + 0.5) / height) * tan_half
        for px in range(width):
            u = (2.0 * (px + 0.5) / width - 1.0) * tan_half * aspect
            direction = _unit(tuple(fwd[k] + right[k] * u + up[k] * v
                                    for k in range(3)), "ray")
            hit = _hit(eye, direction)
            if hit is None:
                sky = 0.5 + 0.5 * direction[2]
                radiance = (0.015 + 0.03 * sky, 0.025 + 0.045 * sky,
                            0.05 + 0.08 * sky)
            else:
                t, normal, albedo = hit
                p = tuple(eye[k] + direction[k] * t for k in range(3))
                vis = []
                for light in norm:
                    if light["kind"] in ("sun", "directional"):
                        sdir, max_t = light["direction"], 1e9
                    else:
                        delta = tuple(light["position"][k] - p[k] for k in range(3))
                        max_t = math.sqrt(sum(c * c for c in delta))
                        sdir = tuple(c / max(max_t, 1e-9) for c in delta)
                    origin = tuple(p[k] + normal[k] * 1e-3 for k in range(3))
                    vis.append(0.0 if _occluded(origin, sdir, max_t - 1e-3) else 1.0)
                view = tuple(-direction[k] for k in range(3))
                lit = shade_point(p, normal, view, albedo, norm,
                                  roughness=0.55, visibility=vis)
                radiance = tuple(0.035 * albedo[k] + lit[k] for k in range(3))
            rgb = [round(255 * min(1.0, max(0.0,
                       (1.0 - math.exp(-max(radiance[k], 0.0))) ** (1 / 2.2))))
                   for k in range(3)]
            row.extend(rgb)
            # Colour means over the lower 2/3 (where the light pools are);
            # the top strip is distant checker/sky and would dilute them.
            side = -1 if py < height // 3 else (
                0 if px < width // 3 else (1 if px >= 2 * width // 3 else -1))
            if side >= 0:
                acc = left if side == 0 else right_sum
                for k in range(3):
                    acc[k] += rgb[k]
                counts[side] += 1
        rows.append(bytes(row))
    data = _png_bytes(width, height, rows)
    with open(path, "wb") as fh:
        fh.write(data)
    return {"path": str(path), "width": width, "height": height,
            "bytes": len(data), "lights": [n["name"] for n in norm],
            "left_mean_rgb": tuple(round(left[k] / max(counts[0], 1), 1)
                                   for k in range(3)),
            "right_mean_rgb": tuple(round(right_sum[k] / max(counts[1], 1), 1)
                                    for k in range(3))}


def cheat_sheet():
    return ("multilight: install_multilight(renderer, rig) "
            "-> render() with sun+point+spot+area (max 16); area lights "
            "shade via LTC (area_ltc.py); shadows=True adds point/spot/"
            "area shadow atlas (area = PCSS soft shadows); "
            "handle.set_lights(rig2); handle.restore(). "
            "pack_lights(lights) / shade_point(...) CPU reference; "
            "render_proof_png(path) coloured-light proof.")


if __name__ == "__main__":
    import json
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "multilight_proof.png"
    print(json.dumps(render_proof_png(out), indent=1))
