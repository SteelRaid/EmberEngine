"""Shadow atlas for Ashen Easy multi-light: point + spot + area shadows.

Wave-5. Ashen Core has one shadow map (the sun's). ``multilight.py`` shades
sun+point+spot+area but only suns were shadowed. This module adds a second
depth texture -- an atlas -- rendered from every shadow-casting point/spot
light each frame, sampled in the multilight fragment shader:

    from multilight import install_multilight
    handle = install_multilight(renderer, rig, shadows=True)
    frame = renderer.render(scene, camera)   # point/spot shadows included
    print(handle.stats)                      # tiles used / dropped lights
    handle.restore()
    # or standalone: install_shadow_multilight(renderer, rig)
    # or one frame: render_with_shadow_lights(renderer, scene, camera, rig)

How it works, without editing any upstream file: the multilight surface
shader already carries ``ml_shadow_*`` uniforms (inert until
``ml_shadow_on``). Installing wraps ``renderer.render`` on the instance:
before each frame it extracts shadow casters from ``scene.objects``
(same world-position maths as Core's ``_geometry``), renders them into
atlas tiles from each light, writes tile matrices/rects, binds the atlas
on texture unit 11 (Core PBR uses 0 shadow, 1 mirror, 2 caster slope,
3-7 maps, 8 scene), then calls the original ``render``. ``restore()`` unwraps and
returns the stock program. ``render(..., shadows=False)`` disables the
atlas for that frame too, matching Core's sun flag.

Atlas layout: one depth texture (default 2048x2048) split into square
tiles (default 512px, 4x4 = 16 tiles, the uniform-array cap).
- spot  = 1 tile, perspective frustum fitted to its cone (+4 deg pad).
- point = 6 tiles, cube faces (+X,-X,+Y,-Y,+Z,-Z, 92 deg FOV so faces
  overlap slightly at seams); the shader picks the face by major axis.
- area  = 1 tile, 120 deg frustum from the light centre along its
  emission direction, sampled with PCSS in the shader (blocker search
  -> penumbra from light size and blocker/receiver depths -> PCF), so
  softbox shadows widen with light size and occluder distance and
  harden at contact. Receivers beyond the 120 deg frustum (grazing
  angles where LTC light is weak) stay unshadowed.
- sun   = stock Core shadow map, untouched.
Allocation is in rig order; a light that does not fit stays unshadowed
and is named in ``handle.stats["dropped"]`` (or pass
``on_overflow="raise"``). Bigger tiles = sharper shadows, fewer lights:
``atlas_size=2048, tile_size=1024`` gives 4 tiles; ``tile_size=256``
gives 16 tiles of 256px in a 1024 atlas (same cap, less memory).

Per-light shadow spec comes from ``lights.py``: ``cast_shadow=False``
opts out; ``shadow=ShadowParams(bias=, normal_bias=, radius=, near=,
far=)`` tunes depth bias, normal-offset (metres), PCF radius (texels)
and clip planes. Near/far auto-fit to the caster bounds (far is also
capped by the light's ``range``), so the ShadowParams defaults
(0.1/100) give tight depth precision without tuning. Sampling is 3x3
PCF with UV clamped inside the tile, so neighbours never bleed in.

Honest limits:
- 16 tiles max: e.g. 2 points + 4 spots, or 16 spots/areas, or
  1 point + 10 spots/areas. Overflow lights render unshadowed and are
  reported, never silently half-shadowed.
- Area PCSS uses one centre depth map: a very large light very close
  to an occluder can leak at grazing angles (the CPU ground truth is
  ``area_ltc.area_visibility``, stratified samples over the face).
  Sun keeps the stock map; multiple suns still share that one map
  (multilight limit).
- Casters are ``scene.objects`` with ``casts_shadow=True``; the ground
  plane from EasyScene does not cast (Core convention), so it receives
  but never occludes. Alpha-tested/transparent casters cast solid.
- One atlas re-render per frame (no caching across frames): cost is
  casters x tiles vertex work. ``handle.stats["atlas_ms"]`` measures it.
- Point/spot PCF radius is in texels, not world units: softness varies
  with distance to the light. Area lights get true PCSS contact
  hardening (above); point/spot do not yet.
"""
from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass

try:
    from . import multilight as _ml
except ImportError:  # standalone load (tests / contrib on sys.path)
    import multilight as _ml

__all__ = [
    "MAX_TILES", "POINT_FACES", "AREA_FOV", "AtlasPlan", "plan_atlas",
    "light_matrices", "near_far", "extract_casters",
    "apply_shadow_uniforms", "ShadowAtlas",
    "install_shadow_multilight", "ShadowMultiLightHandle",
    "render_with_shadow_lights", "cheat_sheet",
    "cascade_splits", "cascade_weights", "cascade_matrices",
    "snap_ortho_center", "vsm_visibility", "esm_visibility",
    "slope_scaled_bias", "normal_offset_position", "pcf_offsets",
    "plan_atlas_variable", "shadow_catcher_factor", "depth_precision",
]

MAX_TILES = 16          # ml_shadow_mat[16] in the multilight shader
TEXTURE_UNIT = 11       # Core binds 0-9 (8 scene, 9 shadow_min), LTC 12/13
# Cube faces in shader order: (forward, up). Selection is by major axis
# of (receiver - light), so forward must match the face index exactly.
POINT_FACES = (
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),    # 0 +X
    ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),   # 1 -X
    ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),    # 2 +Y
    ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),   # 3 -Y
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),    # 4 +Z
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),   # 5 -Z
)
_POINT_FOV = 92.0       # 90 + overlap so PCF/seams do not leak at edges
_SPOT_PAD_DEG = 4.0
AREA_FOV = 120.0        # area tile frustum; tan(60) packed in params.y

_DEPTH_VERT = """#version 330
in vec3 point;
uniform mat4 shadow_matrix;
void main() { gl_Position = shadow_matrix * vec4(point, 1.0); }
"""
_DEPTH_FRAG = """#version 330
out vec4 out_color;
void main() { out_color = vec4(1.0); }
"""


# ------------------------------------------------------------------- maths
def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _unit(a):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if n < 1e-12:
        raise ValueError(f"direction must have nonzero length, got {a!r}.")
    return (a[0] / n, a[1] / n, a[2] / n)


def _look_at(eye, target, up):
    """View matrix rows (right, up, -ahead), Core view_matrix convention."""
    ahead = _unit(_sub(target, eye))
    right = _unit(_cross(ahead, up))
    true_up = _cross(right, ahead)
    axes = (right, true_up, (-ahead[0], -ahead[1], -ahead[2]))
    return tuple(
        tuple(axes[r][c] for c in range(3))
        + (-sum(axes[r][c] * eye[c] for c in range(3)),)
        for r in range(3)) + ((0.0, 0.0, 0.0, 1.0),)


def _perspective(fov_deg, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    return ((f, 0.0, 0.0, 0.0),
            (0.0, f, 0.0, 0.0),
            (0.0, 0.0, -(far + near) / (far - near),
             -2.0 * far * near / (far - near)),
            (0.0, 0.0, -1.0, 0.0))


def _mat_mul(a, b):
    return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(4))
                       for c in range(4)) for r in range(4))


def transform_point(matrix, point):
    """Row-major 4x4 x (x,y,z,1) -> clip-space (x,y,z,w)."""
    x, y, z = point
    return tuple(matrix[r][0] * x + matrix[r][1] * y + matrix[r][2] * z
                 + matrix[r][3] for r in range(4))


def near_far(light, bounds=None):
    """Clip planes for one normalized light, auto-fit to caster bounds.

    ``bounds`` is ((lo_x,lo_y,lo_z),(hi_x,hi_y,hi_z)) or None. The
    ShadowParams near/far act as caps, not exact values, unless tighter
    than the scene: far never exceeds the farthest caster corner (or the
    light range), near never sits beyond half the nearest caster.
    """
    near_cap = max(0.01, float(light.get("shadow_near", 0.1)))
    far_cap = float(light.get("shadow_far", 100.0))
    pos = light["position"]
    if bounds is None:
        near, far = near_cap, far_cap
    else:
        lo, hi = bounds
        corners = [(x, y, z) for x in (lo[0], hi[0])
                   for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        d_max = max(math.dist(pos, c) for c in corners)
        clamped = tuple(min(max(pos[k], lo[k]), hi[k]) for k in range(3))
        d_min = math.dist(pos, clamped)
        far = min(far_cap, d_max * 1.02 + 0.1)
        near = min(near_cap, d_min * 0.5) if d_min > 0.05 else 0.05
        near = max(0.02, near)
    rng = float(light.get("range", 0.0))
    if rng > 0:
        far = min(far, rng)
    if far <= near * 1.1:
        far = near + 1.0
    return near, far


def light_matrices(light, bounds=None):
    """[(face_index, matrix, near, far)] for one normalized point/spot.

    Spot/area: one entry, face -1 (area = AREA_FOV frustum along its
    emission direction, for PCSS). Point: six entries, faces 0..5 in
    POINT_FACES order. Sun/cast_shadow=False: empty list.
    """
    kind = light["kind"]
    if kind not in ("point", "bulb", "spot", "spotlight",
                    "area", "softbox", "rect") \
            or not light.get("cast_shadow", True):
        return []
    pos = light["position"]
    near, far = near_far(light, bounds)
    if kind in ("point", "bulb"):
        proj = _perspective(_POINT_FOV, near, far)
        return [(face, _mat_mul(proj, _look_at(
            pos, tuple(pos[k] + fwd[k] for k in range(3)), up)), near, far)
            for face, (fwd, up) in enumerate(POINT_FACES)]
    direction = light["direction"]
    if kind in ("area", "softbox", "rect"):
        fov = AREA_FOV
    else:
        cone_deg = math.degrees(2.0 * math.acos(
            min(1.0, max(-1.0, light["cos_outer"]))))
        fov = min(175.0, cone_deg + _SPOT_PAD_DEG)
    up = (0.0, 0.0, 1.0) if abs(direction[2]) < 0.99 else (0.0, 1.0, 0.0)
    view = _look_at(pos, tuple(pos[k] + direction[k] for k in range(3)), up)
    return [(-1, _mat_mul(_perspective(fov, near, far), view), near, far)]


# ------------------------------------------------------------------- plan
@dataclass(frozen=True)
class AtlasPlan:
    """Tile allocation for one rig. ``base[i]`` = first tile of light i
    (index into the enabled-lights list) or -1 when unshadowed."""
    atlas_size: int
    tile_size: int
    cols: int
    capacity: int
    base: tuple
    tiles: tuple        # (light_index, face, x_px, y_px) per used tile
    shadow_lights: tuple
    dropped: tuple      # names that wanted shadows but did not fit

    def tile_rect_uv(self, tile):
        """(offset_x, offset_y, scale_x, scale_y) in atlas UV, GL origin
        bottom-left (tile row 0 is the bottom row)."""
        _, _, x, y = self.tiles[tile]
        s = self.tile_size / self.atlas_size
        return (x / self.atlas_size, y / self.atlas_size, s, s)

    def describe(self):
        return (f"shadow atlas {self.atlas_size}px, {self.tile_size}px "
                f"tiles, {len(self.tiles)}/{self.capacity} used, "
                f"shadow lights: {', '.join(self.shadow_lights) or '(none)'}"
                + (f", dropped (unshadowed): {', '.join(self.dropped)}"
                   if self.dropped else ""))


def plan_atlas(lights, atlas_size=2048, tile_size=512, on_overflow="drop"):
    """Allocate atlas tiles: point=6, spot/area=1, sun=0 (stock map)."""
    if not isinstance(atlas_size, int) or not 256 <= atlas_size <= 8192:
        raise ValueError(f"atlas_size must be an int 256..8192, got "
                         f"{atlas_size!r}. Typical: 2048.")
    if not isinstance(tile_size, int) or not 64 <= tile_size <= atlas_size \
            or atlas_size % tile_size:
        raise ValueError(f"tile_size must divide atlas_size ({atlas_size}) "
                         f"and be >= 64, got {tile_size!r}. Typical: 512 "
                         f"(16 tiles) or 1024 (4 sharper tiles).")
    if on_overflow not in ("drop", "raise"):
        raise ValueError(f"on_overflow must be 'drop' or 'raise', got "
                         f"{on_overflow!r}.")
    cols = atlas_size // tile_size
    capacity = min(MAX_TILES, cols * cols)
    norm = _ml.normalize_lights(lights)
    base, tiles, shadow_names, dropped = [], [], [], []
    for index, light in enumerate(norm):
        kind = light["kind"]
        need = 6 if kind in ("point", "bulb") else \
            1 if kind in ("spot", "spotlight", "area", "softbox",
                          "rect") else 0
        if need == 0 or not light.get("cast_shadow", True):
            base.append(-1)
            continue
        if len(tiles) + need > capacity:
            if on_overflow == "raise":
                raise ValueError(
                    f"shadow atlas full: light '{light['name']}' ({kind}) "
                    f"needs {need} tile(s), {capacity - len(tiles)} of "
                    f"{capacity} free. Fix: fewer shadow lights, "
                    f"cast_shadow=False on some, or smaller tile_size.")
            base.append(-1)
            dropped.append(light["name"])
            continue
        base.append(len(tiles))
        shadow_names.append(light["name"])
        for face in range(need):
            slot = len(tiles)
            tiles.append((index, face if need == 6 else -1,
                          (slot % cols) * tile_size,
                          (slot // cols) * tile_size))
    return AtlasPlan(atlas_size, tile_size, cols, capacity, tuple(base),
                     tuple(tiles), tuple(shadow_names), tuple(dropped))



# ------------------------------- CSM / VSM / ESM / bias / variable atlas
def cascade_splits(near, far, cascades=4, split_lambda=0.5):
    """CSM split distances (Blender/Eevee cascaded shadow maps):
    practical split scheme blending logarithmic and uniform by
    split_lambda (0=uniform, 1=log). Returns cascades+1 boundaries."""
    near, far = float(near), float(far)
    if not 0 < near < far:
        raise ValueError(f"cascade near/far must satisfy 0<near<far, got {near}/{far}.")
    if not isinstance(cascades, int) or not 1 <= cascades <= 8:
        raise ValueError(f"cascades must be an int 1..8, got {cascades!r}.")
    lam = min(1.0, max(0.0, float(split_lambda)))
    splits = []
    for i in range(cascades + 1):
        f = i / cascades
        log = near * (far / near) ** f
        uni = near + (far - near) * f
        splits.append(lam * log + (1 - lam) * uni)
    splits[0], splits[-1] = near, far
    return tuple(splits)


def cascade_weights(distance, splits, fade=0.1):
    """Blend weights per cascade at a view distance: 1 inside one
    cascade, cross-fading across ``fade`` fraction of the cascade span
    near its far edge (Eevee cascade fading). Sums to 1 in range."""
    d = float(distance)
    n = len(splits) - 1
    if d <= splits[0]:
        return (1.0,) + (0.0,) * (n - 1)
    if d >= splits[-1]:
        return (0.0,) * (n - 1) + (1.0,)
    weights = [0.0] * n
    for i in range(n):
        if splits[i] <= d < splits[i + 1]:
            span = splits[i + 1] - splits[i]
            band = max(fade, 0.0) * span
            if band > 0 and d > splits[i + 1] - band and i + 1 < n:
                t = (d - (splits[i + 1] - band)) / band
                weights[i], weights[i + 1] = 1 - t, t
            else:
                weights[i] = 1.0
            break
    return tuple(weights)


def _ortho(left, right, bottom, top, near, far):
    return ((2 / (right - left), 0.0, 0.0, -(right + left) / (right - left)),
            (0.0, 2 / (top - bottom), 0.0, -(top + bottom) / (top - bottom)),
            (0.0, 0.0, -2 / (far - near), -(far + near) / (far - near)),
            (0.0, 0.0, 0.0, 1.0))


def snap_ortho_center(center, radius, map_size):
    """Texel-snapped ortho centre (shadow-map stabilisation): quantise
    the light-space centre to whole texels so shadows do not swim as
    the camera moves. Returns snapped (x, y) in light space."""
    if map_size <= 0 or radius <= 0:
        raise ValueError("snap radius/map_size must be > 0.")
    texel = 2 * radius / map_size
    return tuple(round(c / texel) * texel for c in center[:2])


def cascade_matrices(sun_direction, camera_position, camera_forward,
                     splits, radius_scale=1.0, map_size=2048,
                     snap=True):
    """Orthographic light matrices per cascade, fitted to spheres
    centred along the camera forward at each split midpoint (radius =
    half split span * radius_scale, texel-snapped). ``sun_direction``
    points toward the sun. Returns [(matrix, centre, radius), ...]."""
    to_sun = _unit(tuple(float(c) for c in sun_direction))
    fwd = _unit(tuple(float(c) for c in camera_forward))
    cam = tuple(float(c) for c in camera_position)
    up = (0.0, 0.0, 1.0) if abs(to_sun[2]) < 0.99 else (0.0, 1.0, 0.0)
    out = []
    for i in range(len(splits) - 1):
        mid = 0.5 * (splits[i] + splits[i + 1])
        radius = max(0.5 * (splits[i + 1] - splits[i]) * radius_scale, 0.1)
        centre = tuple(cam[k] + fwd[k] * mid for k in range(3))
        eye = tuple(centre[k] + to_sun[k] * (radius * 2 + 10) for k in range(3))
        view = _look_at(eye, centre, up)
        if snap:
            # Snap centre in light XY: shift eye+centre by the residual.
            local = transform_point(view, centre)
            snapped = snap_ortho_center(local, radius, map_size)
            dx, dy = snapped[0] - local[0], snapped[1] - local[1]
            right = (view[0][0], view[0][1], view[0][2])
            true_up = (view[1][0], view[1][1], view[1][2])
            shift = tuple(right[k] * dx + true_up[k] * dy for k in range(3))
            centre = tuple(centre[k] + shift[k] for k in range(3))
            eye = tuple(eye[k] + shift[k] for k in range(3))
            view = _look_at(eye, centre, up)
        proj = _ortho(-radius, radius, -radius, radius, 0.1,
                      radius * 4 + 20)
        out.append((_mat_mul(proj, view), centre, radius))
    return out


def vsm_visibility(mean, mean_sq, depth, bleed_reduction=0.2):
    """Variance shadow map visibility (Chebyshev upper bound) with
    light-bleeding reduction remap. mean/mean_sq are filtered moments
    of occluder depth, depth is receiver depth (same units)."""
    if depth <= mean:
        return 1.0
    var = max(mean_sq - mean * mean, 1e-8)
    p = var / (var + (depth - mean) ** 2)
    bleed = min(0.99, max(0.0, float(bleed_reduction)))
    return min(1.0, max(0.0, (p - bleed) / (1 - bleed)))


def esm_visibility(exp_mean, depth, exponent=80.0):
    """Exponential shadow map visibility: clamp(exp(k*(mean-depth)))
    where exp_mean = filtered exp(k*occluder_depth)."""
    k = float(exponent)
    if k <= 0:
        raise ValueError("ESM exponent must be > 0.")
    import math as _m
    val = _m.exp(min(60.0, _m.log(max(exp_mean, 1e-30)) - k * depth)) \
        if exp_mean > 0 else 0.0
    return min(1.0, max(0.0, val))


def slope_scaled_bias(ndotl, base_bias=0.0005, max_bias=0.01):
    """Depth bias scaled by surface slope (acne on grazing surfaces
    without peter-panning head-on ones): base + tan(acos(ndotl)) term,
    clamped."""
    c = min(1.0, max(0.0, float(ndotl)))
    slope = math.sqrt(max(1 - c * c, 0.0)) / max(c, 0.05)
    return min(float(max_bias), float(base_bias) * (1.0 + slope))


def normal_offset_position(point, normal, texel_world_size, scale=1.0):
    """Receiver position offset along its normal by ~1 shadow texel
    (normal-offset bias), the acne fix that keeps contact shadows."""
    n = _unit(tuple(float(c) for c in normal))
    d = float(texel_world_size) * float(scale)
    return tuple(float(point[k]) + n[k] * d for k in range(3))


def pcf_offsets(samples=16, radius_texels=1.0, rotation_deg=0.0):
    """Deterministic Poisson-disk-ish PCF tap offsets (texels),
    optionally rotated per-pixel (rotated-grid PCF)."""
    if samples < 1:
        raise ValueError("pcf samples must be >= 1.")
    golden = math.pi * (3 - math.sqrt(5))
    rot = math.radians(rotation_deg)
    out = []
    for i in range(samples):
        r = radius_texels * math.sqrt((i + 0.5) / samples)
        a = i * golden + rot
        out.append((r * math.cos(a), r * math.sin(a)))
    return tuple(out)


def plan_atlas_variable(requests, atlas_size=2048, padding=2):
    """Shelf-pack variable-size shadow tiles (importance-sized maps:
    hero light 1024, fill 256). ``requests`` = [(name, size_px), ...]
    powers of two; returns ([(name,x,y,size)], dropped_names)."""
    if atlas_size <= 0:
        raise ValueError("atlas_size must be > 0.")
    placed, dropped = [], []
    x = y = shelf_h = 0
    for name, size in sorted(requests, key=lambda r: -r[1]):
        size = int(size)
        if size <= 0 or size & (size - 1) or size > atlas_size:
            raise ValueError(f"tile size for {name!r} must be a power of "
                             f"two <= {atlas_size}, got {size}.")
        if x + size > atlas_size:
            x, y, shelf_h = 0, y + shelf_h + padding, 0
        if y + size > atlas_size:
            dropped.append(name)
            continue
        placed.append((name, x, y, size))
        x += size + padding
        shelf_h = max(shelf_h, size)
    return placed, dropped


def shadow_catcher_factor(visibility, strength=1.0):
    """Shadow-catcher material alpha (Blender shadow catcher): 0 where
    fully lit, strength in umbra, for compositing shadows onto footage."""
    v = min(1.0, max(0.0, float(visibility)))
    return (1.0 - v) * min(1.0, max(0.0, float(strength)))


def depth_precision(near, far, bits=24):
    """Smallest resolvable depth step at the far plane for a
    perspective depth buffer (why tight near/far matters)."""
    if not 0 < near < far:
        raise ValueError("depth near/far must satisfy 0<near<far.")
    # dz/dd at d=far for z = far/(far-near) * (1 - near/d)
    dz_dd = far * near / (far - near) / (far * far)
    return (1.0 / (2 ** bits - 1)) / dz_dd


# --------------------------------------------------------------- casters
def extract_casters(scene):
    """(Nx3 float32 world positions or None, bounds or None) for casters.

    Mirrors Core ``renderer._geometry``: ``positions @ transform.T +
    position`` for every ``scene.objects`` item with casts_shadow.
    """
    objects = getattr(scene, "objects", None)
    if not objects:
        return None, None
    import numpy as np
    chunks = []
    for item in objects:
        if not getattr(item, "casts_shadow", True):
            continue
        pos = item.mesh.positions @ item.transform.T + item.position
        chunks.append(np.asarray(pos, dtype="f4"))
    if not chunks:
        return None, None
    verts = np.concatenate(chunks)
    bounds = (tuple(float(v) for v in verts.min(axis=0)),
              tuple(float(v) for v in verts.max(axis=0)))
    return verts, bounds


# --------------------------------------------------------------- uniforms
def _write(program, name, flat_floats):
    uniform = program[name]
    if hasattr(uniform, "write"):
        uniform.write(struct.pack(f"<{len(flat_floats)}f", *flat_floats))
    else:
        uniform.value = tuple(flat_floats)


def _set(program, name, value):
    uniform = program[name]
    if hasattr(uniform, "value"):
        uniform.value = value
    elif isinstance(value, bool):
        uniform.write(struct.pack("<i", int(value)))
    elif isinstance(value, int):
        uniform.write(struct.pack("<i", value))
    else:
        uniform.write(struct.pack(f"<{len(value)}f", *value))


def apply_shadow_uniforms(program, plan, lights, matrices,
                          texture_unit=TEXTURE_UNIT, near_fars=None):
    """Write ml_shadow_* uniforms. ``matrices`` is per used tile, in plan
    tile order; ``lights`` is the normalized enabled-lights list.
    ``near_fars`` (optional, aligned with ``lights``) fills the PCSS
    near/far slots of ml_shadow_soft; area lights need it for depth
    linearisation, point/spot ignore it."""
    norm = _ml.normalize_lights(lights)
    _set(program, "ml_shadow_on", True)
    _set(program, "ml_shadow_map", int(texture_unit))
    _set(program, "ml_shadow_texel",
         (1.0 / plan.atlas_size, 1.0 / plan.atlas_size))
    identity = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    flat_mat = []
    for tile in range(MAX_TILES):
        if tile < len(matrices):
            m = matrices[tile]      # row-major -> column-major for GL
            flat_mat.extend(m[r][c] for c in range(4) for r in range(4))
        else:
            flat_mat.extend(identity)
    _write(program, "ml_shadow_mat", flat_mat)
    flat_tile = []
    for tile in range(MAX_TILES):
        flat_tile.extend(plan.tile_rect_uv(tile) if tile < len(plan.tiles)
                         else (0.0, 0.0, 0.0, 0.0))
    _write(program, "ml_shadow_tile", flat_tile)
    flat_info, flat_soft = [], []
    for index in range(_ml.MAX_LIGHTS):
        if index < len(norm) and plan.base[index] >= 0:
            light = norm[index]
            count = 6 if light["kind"] in ("point", "bulb") else 1
            flat_info.extend((float(plan.base[index]), float(count),
                              float(light.get("shadow_bias", 0.0008)),
                              float(light.get("shadow_normal_bias", 0.03))))
            near, far = (near_fars[index]
                         if near_fars and index < len(near_fars)
                         else (0.0, 0.0))
            flat_soft.extend((float(light.get("shadow_radius", 1.0)),
                              float(light.get("shadow_strength", 1.0)),
                              float(near), float(far)))
        else:
            flat_info.extend((-1.0, 0.0, 0.0, 0.0))
            flat_soft.extend((0.0, 0.0, 0.0, 0.0))
    _write(program, "ml_shadow_info", flat_info)
    _write(program, "ml_shadow_soft", flat_soft)
    return ["ml_shadow_on", "ml_shadow_map", "ml_shadow_texel",
            "ml_shadow_mat", "ml_shadow_tile", "ml_shadow_info",
            "ml_shadow_soft"]


# ------------------------------------------------------------------- GL
class ShadowAtlas:
    """Owns the atlas depth texture + depth program for one rig."""

    def __init__(self, ctx, lights, atlas_size=2048, tile_size=512,
                 on_overflow="drop", texture_unit=TEXTURE_UNIT):
        self.ctx = ctx
        self.texture_unit = int(texture_unit)
        self.on_overflow = on_overflow
        self.plan = plan_atlas(lights, atlas_size, tile_size, on_overflow)
        self.lights = _ml.normalize_lights(lights)
        self.atlas_size, self.tile_size = atlas_size, tile_size
        self.texture = ctx.depth_texture((atlas_size, atlas_size))
        self.texture.compare_func = ""
        try:
            import moderngl as gl
            self.texture.filter = gl.NEAREST, gl.NEAREST
            self._depth_test = gl.DEPTH_TEST
        except ImportError:            # fake ctx in unit tests
            self._depth_test = 0x0B71
        self.texture.repeat_x = self.texture.repeat_y = False
        self.framebuffer = ctx.framebuffer(depth_attachment=self.texture)
        self.depth_program = ctx.program(vertex_shader=_DEPTH_VERT,
                                         fragment_shader=_DEPTH_FRAG)
        self.last_stats = {"tiles_used": len(self.plan.tiles),
                           "capacity": self.plan.capacity,
                           "shadow_lights": list(self.plan.shadow_lights),
                           "dropped": list(self.plan.dropped),
                           "caster_vertices": 0, "atlas_ms": 0.0}

    def set_lights(self, lights):
        self.plan = plan_atlas(lights, self.atlas_size, self.tile_size,
                               self.on_overflow)
        self.lights = _ml.normalize_lights(lights)
        return self.plan

    def near_fars(self, bounds=None):
        """(near, far) per normalized light, for PCSS depth maths."""
        out = []
        for light in self.lights:
            entries = light_matrices(light, bounds)
            out.append((entries[0][2], entries[0][3]) if entries
                       else (0.0, 0.0))
        return out

    def matrices(self, bounds=None):
        """Per-tile light matrices in plan order for the current rig."""
        per_light = {}
        out = [None] * len(self.plan.tiles)
        for tile, (index, face, _x, _y) in enumerate(self.plan.tiles):
            if index not in per_light:
                per_light[index] = {f: m for f, m, _n, _fa in
                                    light_matrices(self.lights[index],
                                                   bounds)}
            out[tile] = per_light[index][face]
        return out

    def update(self, program, casters, bounds=None):
        """Render casters into the atlas, write uniforms, bind texture.

        ``casters`` is an Nx3 float32 array (extract_casters) or None.
        Returns the stats dict (also ``self.last_stats``).
        """
        started = time.perf_counter()
        matrices = self.matrices(bounds)
        ctx = self.ctx
        self.framebuffer.use()
        if hasattr(ctx, "scissor"):
            ctx.scissor = None
        self.framebuffer.clear(depth=1.0)
        if casters is not None and len(self.plan.tiles):
            ctx.enable_only(self._depth_test)
            buffer = ctx.buffer(casters.tobytes())
            vao = ctx.vertex_array(self.depth_program,
                                   [(buffer, "3f", "point")])
            try:
                for tile, (_index, _face, x, y) in enumerate(self.plan.tiles):
                    ctx.viewport = (x, y, self.tile_size, self.tile_size)
                    m = matrices[tile]
                    self.depth_program["shadow_matrix"].write(struct.pack(
                        "<16f", *(m[r][c] for c in range(4)
                                  for r in range(4))))
                    vao.render()
            finally:
                vao.release()
                buffer.release()
        ctx.viewport = (0, 0, self.atlas_size, self.atlas_size)
        apply_shadow_uniforms(program, self.plan, self.lights, matrices,
                              self.texture_unit,
                              near_fars=self.near_fars(bounds))
        self.texture.use(self.texture_unit)
        self.last_stats = {
            "atlas_size": self.atlas_size, "tile_size": self.tile_size,
            "tiles_used": len(self.plan.tiles),
            "capacity": self.plan.capacity,
            "shadow_lights": list(self.plan.shadow_lights),
            "dropped": list(self.plan.dropped),
            "caster_vertices": 0 if casters is None else int(len(casters)),
            "atlas_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        return self.last_stats

    def read_depth(self):
        """Atlas depth as (size, size) float array, row 0 = top (for
        proof/debug images). Tile row 0 is at the bottom, GL-style."""
        import numpy as np
        data = np.frombuffer(self.texture.read(), dtype="f4")
        return data.reshape(self.atlas_size, self.atlas_size)[::-1].copy()

    def release(self):
        for resource in (self.depth_program, self.framebuffer,
                         self.texture):
            release = getattr(resource, "release", None)
            if callable(release):
                release()


class ShadowMultiLightHandle:
    """Multilight handle + shadow atlas + wrapped ``renderer.render``."""

    def __init__(self, renderer, ml_handle, atlas):
        self.renderer = renderer
        self.ml_handle = ml_handle
        self.atlas = atlas
        self.program = ml_handle.program
        self._original_render = renderer.render
        self._restored = False

        def render(scene, camera, **kwargs):
            if kwargs.get("shadows", True):
                casters, bounds = extract_casters(scene)
                atlas.update(self.program, casters, bounds)
            else:
                _set(self.program, "ml_shadow_on", False)
                try:
                    return self._original_render(scene, camera, **kwargs)
                finally:
                    _set(self.program, "ml_shadow_on", True)
            return self._original_render(scene, camera, **kwargs)

        self._wrapped_render = render
        renderer.render = render
        renderer._ashen_shadow_handle = self

    @property
    def packed(self):
        return self.ml_handle.packed

    @property
    def stats(self):
        return self.atlas.last_stats

    def set_lights(self, lights, truncate=False):
        packed = self.ml_handle.set_lights(lights, truncate=truncate)
        self.atlas.set_lights(lights)
        # Uniforms refresh on the next render (matrices need scene
        # bounds); write tile info now so a bare program inspection and
        # any direct draw see the new allocation, not the old one.
        apply_shadow_uniforms(self.program, self.atlas.plan,
                              self.atlas.lights, self.atlas.matrices(),
                              self.atlas.texture_unit,
                              near_fars=self.atlas.near_fars())
        self.atlas.texture.use(self.atlas.texture_unit)
        return packed

    def render(self, scene, camera, **kwargs):
        return self.renderer.render(scene, camera, **kwargs)

    def restore(self):
        if self._restored:
            return
        self._restored = True
        if getattr(self.renderer, "render", None) is self._wrapped_render:
            del self.renderer.render      # unshadow the class method
        if getattr(self.renderer, "_ashen_shadow_handle", None) is self:
            del self.renderer._ashen_shadow_handle
        self.ml_handle.restore()
        self.atlas.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()


def install_shadow_multilight(renderer, lights, atlas_size=2048,
                              tile_size=512, on_overflow="drop",
                              texture_unit=TEXTURE_UNIT, **multilight_kwargs):
    """Multi-light + point/spot/area shadow atlas in one call.

    ``handle = install_shadow_multilight(renderer, rig)`` then
    ``renderer.render(scene, camera)`` as usual; ``handle.set_lights``,
    ``handle.stats``, ``handle.restore()``. Extra kwargs go to
    ``multilight.install_multilight`` (vertex/fragment shader, truncate).
    """
    if getattr(renderer, "_ashen_shadow_handle", None) is not None:
        raise ValueError("a shadow atlas is already installed on this "
                         "renderer; call handle.restore() first.")
    # Plan first: an overflow 'raise' must fail before swapping programs.
    plan_atlas(lights, atlas_size, tile_size, on_overflow)
    ml_handle = _ml.install_multilight(renderer, lights, **multilight_kwargs)
    try:
        atlas = ShadowAtlas(renderer.ctx, lights, atlas_size, tile_size,
                            on_overflow, texture_unit)
        apply_shadow_uniforms(ml_handle.program, atlas.plan, atlas.lights,
                              atlas.matrices(), atlas.texture_unit,
                              near_fars=atlas.near_fars())
        atlas.texture.use(atlas.texture_unit)
    except BaseException:
        ml_handle.restore()
        raise
    return ShadowMultiLightHandle(renderer, ml_handle, atlas)


def render_with_shadow_lights(renderer, scene, camera, lights, **kwargs):
    """One frame with multi-light + point/spot/area shadows, then restore.

    ``render_kwargs`` dict is passed to ``renderer.render``; other kwargs
    go to ``install_shadow_multilight``.
    """
    render_kwargs = kwargs.pop("render_kwargs", {})
    with install_shadow_multilight(renderer, lights, **kwargs):
        return renderer.render(scene, camera, **render_kwargs)


def cheat_sheet():
    return ("shadow_atlas: install_multilight(renderer, rig, shadows=True) "
            "-> point (6 tiles) + spot (1 tile) + area (1 tile, PCSS soft "
            "shadows) in a 2048px atlas (16x512px tiles); handle.stats "
            "shows tiles/dropped; cast_shadow=False opts a light out; "
            "sun keeps stock map. plan_atlas(rig) previews allocation.")
