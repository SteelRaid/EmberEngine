"""Speed renderer: instancing + draw batching + persistent buffers.

Main (``ashen_core/renderer.py``) rebuilds and re-uploads the whole
scene every frame: ``_geometry`` expands every instance into 30
floats/vertex on CPU, fresh GL buffers/VAOs are created, ~all bytes
are uploaded, and every triangle is drawn in the shadow, mirror and
main passes whether or not the camera can see it. (Core does merge
opaque vertices per texture-map set into one draw, but pays the full
CPU expand + upload for it every frame.)

This module is the fork-side replacement renderer (core untouched),
integrated with the current core surface contract -- PBR material
rows (emissive/alpha/transmission/ior/attenuation/occlusion), mesh
UVs, texture maps, alpha modes, sorted transparent instances and the
screen-space transmission capture pass:

* **Instancing** -- opaque instances are grouped by (mesh, texture
  maps, alpha mode). The mesh's local positions+normals+UVs are
  uploaded once; each instance is one 36-float row (transform rows,
  material, PBR) consumed with a ``/i`` divisor attribute. A
  36-vertex box instance drops from 36*30=1080 floats/frame in main
  to 36 floats, shared geometry aside. The surface/depth *fragment*
  shaders are core's, verbatim; only the vertex shaders are new and
  emit the identical varyings. Transparent instances (blend or
  transmission) keep core's semantics: drawn after opaque, sorted
  back-to-front (within their group; groups ordered by centroid),
  depth-write off, never shadow casters, excluded from the mirror
  pass, with the transmission scene capture when needed.
* **Draw batching** -- opaque groups with fewer than
  ``batch_threshold`` instances (the many-unique-meshes case, where
  instancing still costs one draw per mesh per pass) are merged
  into spatial chunks: Morton-sorted by centre, capped by instance
  and vertex count, baked once into persistent 30-float vertex
  buffers in core's exact vertex layout (drawn with core's own
  surface vertex shader). One draw per chunk per pass; shadow
  casters get their own position-only chunks. Chunk bounding
  spheres keep frustum culling conservative.
* **Frustum culling** -- per-instance bounding spheres (exact local
  sphere, radius scaled by the transform's largest singular value)
  tested vectorised against the 6 Gribb-Hartmann planes of each
  pass: camera frustum for the main pass, mirrored frustum for the
  reflection pass, and for the shadow pass the light frustum plus a
  conservative shadow-relevance test (off-camera casters whose
  shadows can land in frame are always kept -- plain camera culling
  of casters would be wrong). Batched chunks cull by chunk sphere.
* **Persistent buffers** -- vertex buffers are cached per
  (mesh, maps); instance buffers/VAOs persist per group/pass with
  capacity doubling; batch chunks persist until the compiled scene
  changes. A camera-only move with an unchanged visible set uploads
  **zero bytes and allocates zero buffers** (transparent re-sorts
  re-upload only the reordered rows); a changed visible set uploads
  only the compacted visible rows. Scene recompilation is keyed on
  mesh/material/transform/position/shadow-flag, and a same-structure
  edit rewrites only the changed instance rows (batch chunks are
  rebuilt then -- they are the static-geometry path).

Contract matches ``ashen_core.Renderer``: ``render(scene, camera,
shadows=True)`` -> top-down RGB8 ``uint8`` array. One honest
difference: main transforms vertices in float64 on CPU then casts;
instancing transforms in float32 in the vertex shader, so pixels
can differ by ~1 LSB at silhouettes/shadow edges. The proof script
measures and reports the actual diff instead of claiming identity.

Easy use::

    from ashen_easy.instancing import InstancedRenderer
    with InstancedRenderer(1280, 720) as r:
        rgb = r.render(scene, camera)      # same scene/camera as core
        print(r.last_stats)                # culled, uploads, draw calls

CPU-only pieces (``compile_scene``, ``plan_batches``,
``frustum_planes``, ``visible_mask``) need only numpy; moderngl is
imported lazily.
"""
from __future__ import annotations

import itertools
import os
import sys
import time
from contextlib import ExitStack
from itertools import product

import numpy as np

__all__ = [
    "INSTANCE_FLOATS", "BATCH_VERTEX_FLOATS", "CompiledGroup",
    "CompiledScene", "compile_scene", "BatchChunk", "plan_batches",
    "frustum_planes", "visible_mask", "shadow_relevant_mask",
    "occlusion_mask", "lod_level", "lod_levels",
    "sun_matrix_from_bounds", "InstancedRenderer", "render_fast",
]

# Instance row layout (36 floats). First 20 keep the wave-4 layout:
# i_t0,i_t1,i_t2 (vec4: transform row + position component),
# i_mat0 (vec4: pigment + roughness), i_mat1 (vec4: metallic, grain,
# reflection, 1/det(transform)) -- the normal matrix is the cofactor
# matrix / det, rebuilt in-shader from the transform rows.
# Then PBR: i_pbr0 (emissive rgb + alpha), i_pbr1 (transmission,
# emissive_strength, alpha_cutoff, ior), i_pbr2 (normal_strength,
# ao_strength, thickness, occlusion), i_pbr3 (attenuation rgb, pad).
INSTANCE_FLOATS = 36
_SURFACE_INSTANCE_FORMAT = "4f 4f 4f 4f 4f 4f 4f 4f 4f /i"
_DEPTH_INSTANCE_FORMAT = "4f 4f 4f 96x /i"  # 24 floats padding, in bytes

# Batched chunks use core renderer's exact 30-float vertex layout.
BATCH_VERTEX_FLOATS = 30
_BATCH_FORMAT = "3f 3f 3f 3f 1f 2f 3f 4f 4f 3f 1f"
_BATCH_ATTRS = ("point", "normal", "pigment", "finish", "mirror", "uv",
                "emissive_in", "pbr_a", "pbr_b", "attenuation_in",
                "occlusion_in")
_ALPHA_MODE = {"opaque": 0, "mask": 1, "blend": 2}
_WRAP_MODE = {"clamp": 0.0, "repeat": 1.0, "mirrored": 2.0}

_SURFACE_VERT = """#version 330
in vec3 point;
in vec3 normal;
in vec2 uv;
in vec4 i_t0; in vec4 i_t1; in vec4 i_t2;
in vec4 i_mat0; in vec4 i_mat1;
in vec4 i_pbr0; in vec4 i_pbr1; in vec4 i_pbr2; in vec4 i_pbr3;
out vec2 tex_uv;
flat out float reflectivity;
uniform mat4 camera_matrix;
uniform mat4 sun_matrix;
out vec3 world_pos;
out vec3 world_normal;
flat out vec3 albedo;
flat out vec3 material;
flat out vec3 emissive_v;
flat out vec4 pbr_a_v;
flat out vec4 pbr_b_v;
flat out vec3 attenuation_v;
flat out float occlusion_v;
centroid out vec3 light_clip;
uniform vec3 shadow_grad_u, shadow_grad_v;
uniform vec4 shadow_grad_w;
uniform float shadow_grad_k;
out vec2 shadow_grad;
void main() {
    world_pos = vec3(dot(i_t0.xyz, point) + i_t0.w,
                     dot(i_t1.xyz, point) + i_t1.w,
                     dot(i_t2.xyz, point) + i_t2.w);
    // Normal matrix = cofactor(transform) / det(transform).
    vec3 n0 = cross(i_t1.xyz, i_t2.xyz);
    vec3 n1 = cross(i_t2.xyz, i_t0.xyz);
    vec3 n2 = cross(i_t0.xyz, i_t1.xyz);
    world_normal = normalize(vec3(dot(n0, normal), dot(n1, normal),
                                  dot(n2, normal)) * i_mat1.w);
    albedo = i_mat0.xyz;
    material = vec3(i_mat0.w, i_mat1.x, i_mat1.y);
    reflectivity = i_mat1.z;
    tex_uv = uv;
    emissive_v = i_pbr0.xyz;
    pbr_a_v = vec4(i_pbr0.w, i_pbr1.x, i_pbr1.y, i_pbr1.z);
    pbr_b_v = vec4(i_pbr1.w, i_pbr2.x, i_pbr2.y, i_pbr2.z);
    attenuation_v = i_pbr3.xyz;
    occlusion_v = i_pbr2.w;
    light_clip = (sun_matrix * vec4(world_pos, 1.0)).xyz;
    float grad_t = dot(world_normal, shadow_grad_w.xyz);
    shadow_grad = abs(grad_t) > shadow_grad_w.w
        ? vec2(dot(world_normal, shadow_grad_u),
               dot(world_normal, shadow_grad_v))
              * (shadow_grad_k / grad_t)
        : vec2(0.0);
    gl_Position = camera_matrix * vec4(world_pos, 1.0);
}
"""

_DEPTH_VERT = """#version 330
in vec3 point;
in vec4 i_t0; in vec4 i_t1; in vec4 i_t2;
uniform mat4 sun_matrix;
void main() {
    vec3 world_pos = vec3(dot(i_t0.xyz, point) + i_t0.w,
                          dot(i_t1.xyz, point) + i_t1.w,
                          dot(i_t2.xyz, point) + i_t2.w);
    gl_Position = sun_matrix * vec4(world_pos, 1.0);
}
"""


# --------------------------------------------------------------------------
# Scene compilation (CPU, numpy only)
# --------------------------------------------------------------------------
def _material_maps(mat):
    maps = getattr(mat, "maps", None)
    return (None,) * 7 if maps is None else tuple(maps)


def _material_params(mat):
    """Triplanar/procedural per-draw state (wave19 A05 core)."""
    return getattr(mat, "surface_params", ("uv", 1.0, 4.0, None))


def _material_alpha_mode(mat):
    return str(getattr(mat, "alpha_mode", "opaque")).lower()


def _material_transparent(mat):
    flag = getattr(mat, "is_transparent", None)
    if flag is not None:
        return bool(flag)
    return (_material_alpha_mode(mat) == "blend"
            or float(getattr(mat, "transmission", 0.0)) > 0)


_GROUP_KEY_CACHE = {}


def _group_key(item):
    """Instances share a draw iff mesh, texture maps, alpha mode and
    transparency class match (material values ride in the row).

    Cached per (mesh, material) identity -- this runs per object per
    frame in the scene key (6,679 objects: ~8 ms uncached). Core
    materials are frozen; like the scene-key material comparison,
    this assumes materials are not mutated in place after use.
    Strong refs in the cache prevent id() reuse false hits.
    """
    cache_key = (id(item.mesh), id(item.material))
    entry = _GROUP_KEY_CACHE.get(cache_key)
    if entry is not None and entry[0] is item.mesh \
            and entry[1] is item.material:
        return entry[2]
    if len(_GROUP_KEY_CACHE) >= 8192:
        _GROUP_KEY_CACHE.clear()
    gkey = (id(item.mesh),
            tuple(id(m) for m in _material_maps(item.material)),
            _material_alpha_mode(item.material),
            _material_transparent(item.material),
            _material_params(item.material))
    _GROUP_KEY_CACHE[cache_key] = (item.mesh, item.material, gkey)
    return gkey


def _material_attrs(mat):
    """24 floats for row[12:36] except row[19] (1/det, filled later).

    Duck-typed: materials without the PBR fields (older fakes) get
    core Material's defaults, so they render as core would.
    """
    emissive = (mat.emissive_rgb() if hasattr(mat, "emissive_rgb")
                else np.zeros(3))
    attenuation = (mat.attenuation_rgb()
                   if hasattr(mat, "attenuation_rgb") else np.ones(3))
    return np.array([
        *mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain,
        mat.reflection, 0.0,                       # 12..19 (19 = 1/det)
        *emissive, getattr(mat, "alpha", 1.0),     # 20..23
        getattr(mat, "transmission", 0.0),         # 24
        getattr(mat, "emissive_strength", 1.0),    # 25
        getattr(mat, "alpha_cutoff", 0.5),         # 26
        getattr(mat, "ior", 1.5),                  # 27
        getattr(mat, "normal_strength", 1.0),      # 28
        getattr(mat, "ao_strength", 1.0),          # 29
        getattr(mat, "thickness", 0.5),            # 30
        *attenuation, getattr(mat, "occlusion", 1.0), 0.0,  # 31..35
    ], dtype="f8")


class CompiledGroup:
    """All instances sharing (mesh, maps, alpha mode), packed to draw."""

    __slots__ = ("mesh", "rows", "centres", "radii", "casts", "version",
                 "maps", "alpha_mode", "transparent", "params")

    def __init__(self, mesh, rows, centres, radii, casts,
                 maps=(None,) * 7, alpha_mode="opaque", transparent=False,
                 params=("uv", 1.0, 4.0, None)):
        self.mesh = mesh                # strong ref: id() stays valid
        self.rows = rows                # (N, 36) float32 instance rows
        self.centres = centres          # (N, 3) float64 world sphere centres
        self.radii = radii              # (N,) float64 world sphere radii
        self.casts = casts              # (N,) bool casts_shadow (raw)
        self.version = 0                # bumped when rows change in place
        self.maps = maps                # texture maps tuple (refs held)
        self.alpha_mode = alpha_mode
        self.transparent = transparent
        self.params = params            # triplanar/procedural state

    def __len__(self):
        return len(self.rows)


_GENERATIONS = itertools.count(1)


class CompiledScene:
    __slots__ = ("groups", "caster_low", "caster_high", "objects",
                 "vertices", "key", "structure", "all_centres",
                 "all_radii", "all_casts", "group_slices", "generation")

    def __init__(self, groups, caster_low, caster_high, key, structure):
        self.groups = groups
        self.caster_low = caster_low    # exact world AABB of casters, or None
        self.caster_high = caster_high
        self.objects = sum(len(g) for g in groups)
        self.vertices = sum(len(g) * len(g.mesh.positions) for g in groups)
        self.key = key
        self.structure = structure
        # Fresh compiles get a new generation so persistent-buffer
        # upload keys can never hit stale rows; in-place updates keep
        # it and bump per-group versions instead.
        self.generation = next(_GENERATIONS)
        self.refresh_flat()

    def refresh_flat(self):
        """Concatenated spheres so each pass culls in one vectorised test
        instead of one numpy call per group. ``all_casts`` is effective
        casters: transparent never casts, matching core."""
        if self.groups:
            self.all_centres = np.concatenate([g.centres for g in self.groups])
            self.all_radii = np.concatenate([g.radii for g in self.groups])
            self.all_casts = np.concatenate([
                g.casts & (not g.transparent) for g in self.groups])
        else:
            self.all_centres = np.zeros((0, 3))
            self.all_radii = np.zeros(0)
            self.all_casts = np.zeros(0, dtype=bool)
        slices, offset = [], 0
        for group in self.groups:
            slices.append(slice(offset, offset + len(group)))
            offset += len(group)
        self.group_slices = slices


def _scene_key(scene):
    """Stacked-array key: one numpy stack per array instead of a
    per-object tobytes() tuple (748 objects: ~5 ms -> <1 ms/frame)."""
    objects = scene.objects
    if not objects:
        return ((), (), None, None, ())
    return (tuple(_group_key(o) for o in objects),
            tuple(o.material for o in objects),
            np.stack([o.transform for o in objects]).astype("f8"),
            np.stack([o.position for o in objects]).astype("f8"),
            tuple(bool(o.casts_shadow) for o in objects))


def _keys_equal(a, b):
    return (a[0] == b[0] and a[1] == b[1] and a[4] == b[4]
            and (a[2] is None) == (b[2] is None)
            and (a[2] is None or (np.array_equal(a[2], b[2])
                                  and np.array_equal(a[3], b[3]))))


def _structure_key(scene):
    return tuple((_group_key(o), bool(o.casts_shadow))
                 for o in scene.objects)


def _local_sphere(mesh):
    """Exact-ish bounding sphere of local vertices (AABB centre, max dist)."""
    pos = mesh.positions.astype("f8")
    centre = (pos.min(axis=0) + pos.max(axis=0)) / 2.0
    radius = float(np.linalg.norm(pos - centre, axis=1).max())
    return centre, radius


def _pack_instances(items, local_centre, local_radius):
    """Pack one mesh-group's instances -> rows, centres, radii."""
    # np.array(list) over np.stack: same result, ~5x faster at 100k.
    transforms = np.array([o.transform for o in items], dtype="f8")
    positions = np.array([o.position for o in items], dtype="f8")
    # Rust fast path (rust_scatter.pack36): same 36-float rows/centres/
    # radii, Jacobi largest-singular instead of NumPy inv+det+svd per
    # instance. Falls back to the NumPy path below when unbuilt or
    # ASHEN_RUST_SCATTER=0; small groups keep NumPy (call overhead).
    if len(items) >= 512:
        try:
            try:
                from . import rust_scatter as _rs
            except ImportError:
                import rust_scatter as _rs
        except ImportError:
            _rs = None
        if _rs is not None and _rs.available():
            attr_cache, attr_rows = {}, []
            for item in items:
                attrs = attr_cache.get(item.material)
                if attrs is None:
                    attrs = _material_attrs(item.material)
                    attr_cache[item.material] = attrs
                attr_rows.append(attrs)
            attrs = (attr_rows[0] if len(attr_cache) == 1
                     else np.stack(attr_rows))
            return _rs.pack36(transforms, positions, attrs,
                              local_centre, local_radius)
    try:
        np.linalg.inv(transforms)  # singularity check only
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular instance transform") from exc
    rows = np.empty((len(items), INSTANCE_FLOATS), dtype="f8")
    rows[:, 0:3], rows[:, 3] = transforms[:, 0], positions[:, 0]
    rows[:, 4:7], rows[:, 7] = transforms[:, 1], positions[:, 1]
    rows[:, 8:11], rows[:, 11] = transforms[:, 2], positions[:, 2]
    attr_cache = {}
    for i, item in enumerate(items):
        attrs = attr_cache.get(item.material)
        if attrs is None:
            attrs = _material_attrs(item.material)
            attr_cache[item.material] = attrs
        rows[i, 12:] = attrs
    rows[:, 19] = 1.0 / np.linalg.det(transforms)
    centres = np.einsum("j,nij->ni", local_centre, transforms) + positions
    # Largest singular value = exact worst-case radius scale.
    radii = local_radius * np.linalg.svd(transforms, compute_uv=False)[:, 0]
    return rows.astype("f4"), centres, radii


def _caster_bounds(groups):
    """Exact world AABB over caster vertices (matches main's _geometry).

    Chunked batched matmul at compile time only; the result feeds the
    same sun-matrix fit main uses, so shadow texel alignment matches.
    Transparent instances never cast (core semantics).
    """
    low = high = None
    for group in groups:
        if group.transparent:
            continue
        idx = np.flatnonzero(group.casts)
        if not len(idx):
            continue
        pos = group.mesh.positions.astype("f8")
        rows = group.rows[idx].astype("f8")
        for start in range(0, len(idx), 256):
            chunk = rows[start:start + 256]
            transforms = np.stack([chunk[:, 0:3], chunk[:, 4:7],
                                   chunk[:, 8:11]], axis=1)  # (n,3,3)
            offsets = chunk[:, [3, 7, 11]]
            world = (np.matmul(pos, np.swapaxes(transforms, 1, 2))
                     + offsets[:, None, :])
            c_low = world.reshape(-1, 3).min(axis=0)
            c_high = world.reshape(-1, 3).max(axis=0)
            low = c_low if low is None else np.minimum(low, c_low)
            high = c_high if high is None else np.maximum(high, c_high)
    return low, high


def compile_scene(scene, previous=None):
    """Compile ``scene`` into instanced groups.

    With ``previous`` of identical structure (same meshes/maps/order/
    shadow flags), only changed instance rows are repacked in place
    and the group's ``version`` is bumped so persistent buffers
    re-upload.
    """
    key = _scene_key(scene)
    structure = tuple(zip(key[0], key[4]))
    if previous is not None and _keys_equal(previous.key, key):
        return previous
    if (previous is not None and previous.structure == structure
            and scene.objects):
        return _update_in_place(scene, previous, key)
    grouped, order = {}, []
    for item in scene.objects:
        gkey = _group_key(item)
        if gkey not in grouped:
            grouped[gkey] = []
            order.append(gkey)
        grouped[gkey].append(item)
    groups = []
    for gkey in order:
        items = grouped[gkey]
        centre, radius = _local_sphere(items[0].mesh)
        rows, centres, radii = _pack_instances(items, centre, radius)
        groups.append(CompiledGroup(
            items[0].mesh, rows, centres, radii,
            np.array([o.casts_shadow for o in items], dtype=bool),
            maps=_material_maps(items[0].material),
            alpha_mode=_material_alpha_mode(items[0].material),
            transparent=_material_transparent(items[0].material),
            params=_material_params(items[0].material)))
    low, high = _caster_bounds(groups)
    return CompiledScene(groups, low, high, key, structure)


def _update_in_place(scene, previous, key):
    slots, counters = [], {}
    group_of_key = {}
    for group in previous.groups:
        gkey = (id(group.mesh), tuple(id(m) for m in group.maps),
                group.alpha_mode, group.transparent, group.params)
        group_of_key[gkey] = group
    for item in scene.objects:
        gkey = _group_key(item)
        counters[gkey] = counters.get(gkey, 0) + 1
        slots.append((group_of_key[gkey], counters[gkey] - 1))
    changed_casters = False
    _keys, old_mats, old_transforms, old_positions, _casts = previous.key
    for i, (item, (group, row)) in enumerate(zip(scene.objects, slots)):
        if (item.material == old_mats[i]
                and np.array_equal(item.transform, old_transforms[i])
                and np.array_equal(item.position, old_positions[i])):
            continue
        centre, radius = _local_sphere(item.mesh)
        rows, centres, radii = _pack_instances([item], centre, radius)
        group.rows[row] = rows[0]
        group.centres[row] = centres[0]
        group.radii[row] = radii[0]
        group.version += 1
        changed_casters = changed_casters or (
            item.casts_shadow and not group.transparent)
    if changed_casters:
        previous.caster_low, previous.caster_high = _caster_bounds(
            previous.groups)
    previous.refresh_flat()
    previous.key = key
    return previous


# --------------------------------------------------------------------------
# Draw batching (CPU, numpy only): small opaque groups -> spatial chunks
# --------------------------------------------------------------------------
class BatchChunk:
    """Baked static geometry for many small-group instances, one draw.

    ``vertices`` is float32 in core's 30-float layout (surface) or
    3-float positions (depth). ``centre``/``radius`` conservatively
    bound every instance sphere in the chunk.
    """

    __slots__ = ("vertices", "centre", "radius", "instances", "maps",
                 "alpha_mode", "depth", "params")

    def __init__(self, vertices, centre, radius, instances, maps,
                 alpha_mode, depth, params=("uv", 1.0, 4.0, None)):
        self.vertices = vertices
        self.centre = centre
        self.radius = radius
        self.instances = instances
        self.maps = maps
        self.alpha_mode = alpha_mode
        self.depth = depth
        self.params = params

    @property
    def vertex_count(self):
        return len(self.vertices)


def _mesh_uvs(mesh, maps):
    """Mesh UVs with the first map's UV transform baked, as core does."""
    uvs = getattr(mesh, "uvs", None)
    if uvs is None:
        uvs = np.zeros((len(mesh.positions), 2), dtype="f4")
    else:
        uvs = np.asarray(uvs, dtype="f4")
    first = next((m for m in maps if m is not None), None)
    if first is not None and hasattr(first, "transform_uvs"):
        uvs = np.asarray(first.transform_uvs(uvs), dtype="f4")
    return uvs


def _bake_entry(group, row_index, depth=False):
    """One instance expanded to core-layout vertices (float64 -> f4)."""
    row = group.rows[row_index].astype("f8")
    transform = np.stack([row[0:3], row[4:7], row[8:11]])
    offset = row[[3, 7, 11]]
    pos = group.mesh.positions.astype("f8") @ transform.T + offset
    if depth:
        return pos.astype("f4")
    # Normal matrix = cofactor(transform) / det; row[19] is 1/det.
    cofactor = np.stack([np.cross(transform[1], transform[2]),
                         np.cross(transform[2], transform[0]),
                         np.cross(transform[0], transform[1])])
    normals = group.mesh.normals.astype("f8") @ (cofactor * row[19]).T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    n = len(pos)
    attrs = np.empty((n, BATCH_VERTEX_FLOATS), dtype="f8")
    attrs[:, 0:3] = pos
    attrs[:, 3:6] = normals
    attrs[:, 6:9] = row[12:15]          # pigment
    attrs[:, 9:12] = row[15:18]         # finish: roughness/metallic/grain
    attrs[:, 12] = row[18]              # mirror/reflection
    attrs[:, 13:15] = _mesh_uvs(group.mesh, group.maps)
    attrs[:, 15:18] = row[20:23]        # emissive
    attrs[:, 18:22] = [row[23], row[24], row[25], row[26]]   # pbr_a
    attrs[:, 22:26] = [row[27], row[28], row[29], row[30]]   # pbr_b
    attrs[:, 26:29] = row[31:34]        # attenuation
    attrs[:, 29] = row[34]              # occlusion
    return attrs.astype("f4")


_WAVE21_RUST = None


def _wave21_rust():
    global _WAVE21_RUST
    if _WAVE21_RUST is None:
        try:
            try:
                from . import wave21_rust_hot as _w
            except ImportError:
                import wave21_rust_hot as _w
            _WAVE21_RUST = _w if _w.available() else False
        except Exception:
            _WAVE21_RUST = False
    return _WAVE21_RUST or None


def _morton_order(centres):
    """Spatial sort: interleave 10 bits/axis of normalised centres."""
    if not len(centres):
        return np.zeros(0, dtype=int)
    _w = _wave21_rust()
    if (_w is not None and len(centres) >= _w.MIN_MORTON
            and np.shape(centres)[1:] == (3,)):
        try:
            _c = np.ascontiguousarray(centres, dtype="f8")
            return np.frombuffer(
                _w.morton_order(_c.tobytes()), dtype="i8").copy()
        except Exception:
            pass  # NumPy path below: identical order/errors
    low = centres.min(axis=0)
    span = np.maximum(centres.max(axis=0) - low, 1e-9)
    q = np.minimum(((centres - low) / span * 1023).astype(np.int64), 1023)

    def spread(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    codes = spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2)
    return np.argsort(codes, kind="stable")


def _chunk_entries(entries, max_instances, max_vertices, depth):
    """entries: [(group, row)] one (maps, alpha_mode) class, spatially
    sorted. Returns [BatchChunk]. A single oversized instance still
    gets its own chunk (never dropped)."""
    chunks, current, current_verts = [], [], 0

    def flush():
        nonlocal current, current_verts
        if not current:
            return
        vertices = np.concatenate(
            [_bake_entry(g, r, depth=depth) for g, r in current])
        centres = np.stack([g.centres[r] for g, r in current])
        radii = np.array([g.radii[r] for g, r in current])
        low = (centres - radii[:, None]).min(axis=0)
        high = (centres + radii[:, None]).max(axis=0)
        centre = (low + high) / 2.0
        radius = float(np.max(
            np.linalg.norm(centres - centre, axis=1) + radii))
        first = current[0][0]
        chunks.append(BatchChunk(vertices, centre, radius, len(current),
                                 first.maps, first.alpha_mode, depth,
                                 first.params))
        current, current_verts = [], 0

    for group, row in entries:
        verts = len(group.mesh.positions)
        if current and (len(current) >= max_instances
                        or current_verts + verts > max_vertices):
            flush()
        current.append((group, row))
        current_verts += verts
    flush()
    return chunks


def plan_batches(compiled, threshold=8, max_instances=256,
                 max_vertices=49152):
    """Split compiled groups into instanced vs batched drawing.

    Returns ``(surface_chunks, depth_chunks, batched_groups,
    batched_instances)``: opaque groups with ``len < threshold`` are
    batched (their group ids are in ``batched_groups`` so the
    renderer skips instanced draws for them); transparent groups are
    never batched (they need per-instance sorting). Depth chunks
    contain only effective shadow casters.
    """
    if threshold <= 1:
        return [], [], set(), 0
    by_class, batched_groups, batched_instances = {}, set(), 0
    for group in compiled.groups:
        if group.transparent or len(group) >= threshold:
            continue
        batched_groups.add(id(group))
        batched_instances += len(group)
        key = (tuple(id(m) for m in group.maps), group.alpha_mode,
               group.params)
        by_class.setdefault(key, []).extend(
            (group, r) for r in range(len(group)))
    surface_chunks, depth_chunks = [], []
    for entries in by_class.values():
        centres = np.stack([g.centres[r] for g, r in entries])
        entries = [entries[i] for i in _morton_order(centres)]
        surface_chunks.extend(_chunk_entries(
            entries, max_instances, max_vertices, depth=False))
        casters = [(g, r) for g, r in entries if g.casts[r]]
        if casters:
            depth_chunks.extend(_chunk_entries(
                casters, max_instances, max_vertices, depth=True))
    return surface_chunks, depth_chunks, batched_groups, batched_instances

# --------------------------------------------------------------------------
# Frustum culling (CPU, numpy only)
# --------------------------------------------------------------------------
def frustum_planes(matrix):
    """6 normalized planes (a,b,c,d), inside where a.x+b.y+c.z+d >= 0.

    Gribb-Hartmann on a row-major view-projection matrix (OpenGL clip
    space, -w <= x,y,z <= w). Works for perspective, ortho (sun) and
    mirrored matrices alike.
    """
    m = np.asarray(matrix, dtype="f8")
    planes = np.stack([m[3] + m[0], m[3] - m[0],
                       m[3] + m[1], m[3] - m[1],
                       m[3] + m[2], m[3] - m[2]])
    planes /= np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    return planes


_RUST_SCATTER = None
# Wave21: rust_scatter.visible_mask existed but instancing never
# called it (NumPy only). Measured crossover is well under this.
_RUST_MASK_MIN = 4096


def _rust_scatter():
    global _RUST_SCATTER
    if _RUST_SCATTER is None:
        try:
            try:
                from . import rust_scatter as _rs
            except ImportError:
                import rust_scatter as _rs
            _RUST_SCATTER = _rs if _rs.available() else False
        except Exception:
            _RUST_SCATTER = False
    return _RUST_SCATTER or None


def visible_mask(centres, radii, planes):
    """Conservative sphere/frustum test: True = may be visible, draw it."""
    if not len(centres):
        return np.zeros(0, dtype=bool)
    if (len(centres) >= _RUST_MASK_MIN
            and np.shape(planes) == (6, 4)
            and np.shape(centres)[1:] == (3,)
            and len(radii) == len(centres)):
        _rs = _rust_scatter()
        if _rs is not None:
            try:
                return _rs.visible_mask(centres, radii, planes)
            except Exception:
                pass  # NumPy path below: identical mask/errors
    distances = centres @ planes[:, :3].T + planes[:, 3]
    return np.all(distances >= -radii[:, None], axis=1)


def shadow_relevant_mask(centres, radii, planes, sun_direction):
    """Conservative: could this caster's shadow land in the frustum?

    A shadow lands at ``centre - t*sun_direction`` for t >= 0 (light
    travels away from the sun). For a frustum plane with normal n, the
    signed distance along that ray is ``d - t*(n.sun)``: if ``n.sun``
    is positive the best case is t=0, so failing that plane at t=0
    proves the shadow can never enter; other planes cannot rule it
    out. Per-plane independence keeps this conservative (extra casters
    drawn, never a needed one culled). This is what makes shadow-pass
    culling by the *camera* valid -- plain camera-frustum culling of
    casters would drop off-camera casters whose shadows are visible.
    """
    if not len(centres):
        return np.zeros(0, dtype=bool)
    sun = np.asarray(sun_direction, dtype="f8")
    sun = sun / np.linalg.norm(sun)
    binding = planes[:, :3] @ sun > 0
    if not binding.any():
        return np.ones(len(centres), dtype=bool)
    if (len(centres) >= _RUST_MASK_MIN
            and np.shape(centres)[1:] == (3,)
            and len(radii) == len(centres)):
        _rs = _rust_scatter()
        if _rs is not None:
            try:
                # Same test over binding planes only; pad to the
                # kernel's 6 planes by repeating the first binding
                # plane (a duplicate test changes nothing).
                _bp = planes[binding]
                if len(_bp) < 6:
                    _bp = np.concatenate(
                        [_bp, np.repeat(_bp[:1], 6 - len(_bp), axis=0)])
                return _rs.visible_mask(centres, radii, _bp)
            except Exception:
                pass  # NumPy path below: identical mask/errors
    distances = centres @ planes[binding, :3].T + planes[binding, 3]
    return np.all(distances >= -radii[:, None], axis=1)


def occlusion_mask(centres, radii, eye, occluder_centres=None,
                   occluder_radii=None):
    """Conservative occlusion culling: True = may be visible, draw it.

    A target sphere is culled only when one occluder sphere is wholly
    in front of it (nearer to ``eye``, not touching it) AND fully
    covers its angular disc as seen from ``eye`` -- so a partially
    covered instance is always kept, never wrongly culled. With no
    occluders given the instances occlude each other (an instance
    never occludes itself). CPU-only; pair with ``visible_mask``::

        keep = visible_mask(c, r, planes) & occlusion_mask(c, r, eye)
    """
    centres = np.asarray(centres, dtype="f8").reshape(-1, 3)
    radii = np.asarray(radii, dtype="f8").reshape(-1)
    eye = np.asarray(eye, dtype="f8").reshape(3)
    if len(radii) != len(centres):
        raise ValueError(f"occlusion_mask: {len(centres)} centres but "
                         f"{len(radii)} radii; pass one radius per centre.")
    if occluder_centres is None:
        occ_c, occ_r, self_occlude = centres, radii, True
    else:
        occ_c = np.asarray(occluder_centres, dtype="f8").reshape(-1, 3)
        occ_r = np.asarray(occluder_radii, dtype="f8").reshape(-1)
        self_occlude = False
        if len(occ_r) != len(occ_c):
            raise ValueError(f"occlusion_mask: {len(occ_c)} occluder "
                             f"centres but {len(occ_r)} occluder radii.")
    keep = np.ones(len(centres), dtype=bool)
    if not len(centres) or not len(occ_c):
        return keep
    to_t = centres - eye
    dist_t = np.linalg.norm(to_t, axis=1)
    to_o = occ_c - eye
    dist_o = np.linalg.norm(to_o, axis=1)
    # Angular radius of each sphere from the eye; eye inside -> pi (kept).
    ang_t = np.arcsin(np.minimum(1.0, radii / np.maximum(dist_t, 1e-12)))
    ang_t = np.where(dist_t <= radii, np.pi, ang_t)
    ang_o = np.arcsin(np.minimum(1.0, occ_r / np.maximum(dist_o, 1e-12)))
    unit_t = to_t / np.maximum(dist_t, 1e-12)[:, None]
    unit_o = to_o / np.maximum(dist_o, 1e-12)[:, None]
    cosang = np.clip(unit_t @ unit_o.T, -1.0, 1.0)
    separation = np.arccos(cosang)                       # (targets, occ)
    in_front = (dist_o[None, :] + occ_r[None, :]
                < dist_t[:, None] - radii[:, None])
    covers = separation + ang_t[:, None] <= ang_o[None, :] + 1e-12
    hidden = in_front & covers
    if self_occlude:
        np.fill_diagonal(hidden, False)
    return ~hidden.any(axis=1)


def _lod_thresholds(distances):
    th = tuple(float(d) for d in distances)
    if not th or any(d <= 0 for d in th) or list(th) != sorted(set(th)):
        raise ValueError(f"LOD distances must be increasing and > 0, got "
                         f"{distances!r}. Example: distances=(10, 25, 60) "
                         "-> levels 0,1,2,3.")
    return th


def lod_level(distance, distances=(10.0, 25.0, 60.0), previous=None,
              hysteresis=0.0):
    """LOD index for one distance: 0 = nearest/full detail.

    ``distances`` are the switch thresholds, so the result is in
    ``0..len(distances)``. With ``previous`` + ``hysteresis`` (a
    fraction, e.g. 0.1) the level only switches after the distance
    crosses a threshold by that fraction, so an object hovering on a
    boundary does not flicker between levels frame to frame.
    """
    th = _lod_thresholds(distances)
    d = float(distance)
    if d < 0:
        raise ValueError(f"LOD distance must be >= 0, got {distance!r}.")
    level = sum(d >= t for t in th)
    if previous is None or not hysteresis:
        return level
    if not 0.0 <= hysteresis < 1.0:
        raise ValueError(f"hysteresis must be in [0, 1), got {hysteresis!r}. "
                         "Example: hysteresis=0.1.")
    prev = min(max(int(previous), 0), len(th))
    while prev < len(th) and d >= th[prev] * (1.0 + hysteresis):
        prev += 1
    while prev > 0 and d < th[prev - 1] * (1.0 - hysteresis):
        prev -= 1
    return prev


def lod_levels(centres, eye, distances=(10.0, 25.0, 60.0)):
    """Vectorised ``lod_level`` for instance centres seen from ``eye``."""
    th = np.array(_lod_thresholds(distances))
    centres = np.asarray(centres, dtype="f8").reshape(-1, 3)
    eye = np.asarray(eye, dtype="f8").reshape(3)
    if not len(centres):
        return np.zeros(0, dtype=int)
    dist = np.linalg.norm(centres - eye, axis=1)
    return np.searchsorted(th, dist, side="right").astype(int)


def sun_matrix_from_bounds(low, high, direction):
    """Main's ``_sun_matrix`` fit, from precomputed caster bounds."""
    # Local import keeps this module numpy-only until a render happens;
    # fall back to a vendored view_matrix if core is not on sys.path.
    try:
        from ashen_core.scene import view_matrix
    except ImportError:
        view_matrix = _view_matrix_fallback
    if low is None:
        return np.eye(4)
    centre = (low + high) / 2
    span = max(float(np.linalg.norm(high - low)), 1.0)
    view = view_matrix(centre + direction * (span + 1), centre)
    corners = np.array(list(product(*zip(low, high))))
    light_space = corners @ view[:3, :3].T + view[:3, 3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = max(.12, span * .025)
    lower -= pad
    upper += pad
    proj = np.eye(4)
    proj[0, 0], proj[1, 1], proj[2, 2] = np.array([2., 2., -2.]) / (upper - lower)
    proj[:3, 3] = -(upper + lower) / (upper - lower) * np.array([1, 1, -1])
    return proj @ view


def _view_matrix_fallback(eye, target):
    eye = np.asarray(eye, dtype=float)
    ahead = np.asarray(target, dtype=float) - eye
    ahead /= np.linalg.norm(ahead)
    up = (0, 1, 0) if abs(ahead[2]) > 0.999 else (0, 0, 1)
    right = np.cross(ahead, up)
    right /= np.linalg.norm(right)
    axes = np.array([right, np.cross(right, ahead), -ahead])
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = axes, -axes @ eye
    return result


# --------------------------------------------------------------------------
# Persistent-buffer instanced renderer
# --------------------------------------------------------------------------
def _load_core():
    try:
        import ashen_core  # noqa: F401
    except ImportError:
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        sys.path.insert(0, os.path.join(root, "Ashen Core", "src"))
    import ashen_core
    from ashen_core.scene import unit, vector
    return ashen_core, unit, vector


def _shader_text(stem, ext):
    from importlib.resources import files
    return files("ashen_core").joinpath("shaders", stem + ext).read_text()


def _set_uniform(program, name, value):
    try:
        program[name].value = value
    except KeyError:
        pass  # uniform optimised out / older core shader


class _PersistentSlot:
    """One (group class, pass) instance buffer + VAO, capacity-doubling."""

    __slots__ = ("buffer", "capacity", "vao", "vao_vertex_buffer", "last_key")

    def __init__(self):
        self.buffer = None
        self.capacity = 0
        self.vao = None
        self.vao_vertex_buffer = None
        self.last_key = None


class InstancedRenderer:
    """Drop-in faster ``ashen_core.Renderer``; see module docstring."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4,
                 culling=True, batching=True, batch_threshold=8,
                 batch_max_instances=256, batch_max_vertices=49152):
        if not all(isinstance(x, int) and x > 0
                   for x in (width, height, shadow_size)) \
                or samples not in (1, 2, 4):
            raise ValueError("positive integer dimensions and samples of "
                             "1, 2 or 4 required")
        if batch_threshold < 1 or batch_max_instances < 1 \
                or batch_max_vertices < 3:
            raise ValueError("batch limits must be positive")
        import moderngl as gl
        self._gl = gl
        _load_core()
        self.width, self.height = width, height
        self.culling = bool(culling)
        self.batching = bool(batching)
        self.batch_threshold = int(batch_threshold) if batching else 1
        self.batch_max_instances = int(batch_max_instances)
        self.batch_max_vertices = int(batch_max_vertices)
        self._resources = ExitStack()
        self._vertex_buffers = {}   # (id(mesh), maps_key) -> (mesh, maps, buf)
        self._slots = {}            # (group class, pass) -> _PersistentSlot
        self._texture_cache = {}    # id(texture) -> (texture, gl texture)
        self._compiled = None
        self._batch_key = None
        self._batch_surface = []    # [(chunk, vao, buffer)]
        self._batch_depth = []
        self._batched_groups = set()
        self._batched_instances = 0
        self.last_stats = {}
        self.totals = {"allocations": 0, "upload_bytes": 0, "draw_calls": 0,
                       "renders": 0}
        try:
            self.ctx = self._keep(gl.create_standalone_context(require=330))
            ctx = self.ctx
            if max(width, height, shadow_size) > ctx.info["GL_MAX_TEXTURE_SIZE"] \
                    or samples > ctx.max_samples and samples != 1:
                raise ValueError("target exceeds device limits; reduce "
                                 "dimensions, samples or shadow size")
            surface_frag = _shader_text("surface", ".frag")
            head, sep, body = surface_frag.partition("#version 330\n")
            # Mirror core's shadow-tolerance raise on Mesa < 25.2
            # (renderer._old_mesa), else instanced shadows acne where
            # main's do not and the paths stop pixel-matching there.
            extra = "#define ASHEN_FULL_RANGE\n"
            try:
                from ashen_core.renderer import _old_mesa
                if _old_mesa(ctx.info):
                    extra += "#define ASHEN_SHADOW_TOLERANCE 0.002\n"
            except Exception:
                pass
            def surface_program(vertex):
                # Gather visibility (GLSL 400) with 330 loop fallback,
                # full-range shadow depths like core's default.
                try:
                    return self._keep(ctx.program(
                        vertex_shader=vertex,
                        fragment_shader=head + "#version 400\n"
                        + "#define ASHEN_GATHER\n" + extra + body))
                except Exception:
                    return self._keep(ctx.program(
                        vertex_shader=vertex,
                        fragment_shader=head + sep + extra + body))
            self.surface = surface_program(_SURFACE_VERT)
            self.batch_surface = surface_program(
                _shader_text("surface", ".vert"))
            self.depth = self._keep(ctx.program(
                vertex_shader=_DEPTH_VERT,
                fragment_shader=_shader_text("depth", ".frag")))
            # Batched depth chunks need core's plain depth vertex shader:
            # sharing the instanced program would leave i_t* attributes
            # unbound, and GL's default (0,0,0,1) collapses every
            # shadow vertex to one point (empty shadow map).
            self.batch_depth = self._keep(ctx.program(
                vertex_shader=_shader_text("depth", ".vert"),
                fragment_shader=_shader_text("depth", ".frag")))
            self.sky = self._keep(ctx.program(
                vertex_shader=_shader_text("sky", ".vert"),
                fragment_shader=_shader_text("sky", ".frag")))
            self.background = self._keep(ctx.vertex_array(self.sky, []))
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ''
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.shadow.repeat_x = self.shadow.repeat_y = False
            # Core wave27 layout: depth.frag's only output is the
            # caster slope (location 0); caster depth is read back
            # from the shadow depth texture itself. The old
            # [caster_depth, caster_slope] target put slope.x into
            # caster_depth_map and left the slope map empty, so
            # visibility() compared receiver depth against slope
            # and shadowed almost everything (wave37 diff 85).
            self.caster_depth = self.shadow
            self.caster_slope = self._keep(
                ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.caster_slope.filter = gl.NEAREST, gl.NEAREST
            self.caster_slope.repeat_x = self.caster_slope.repeat_y = False
            self.shadow_target = self._keep(ctx.framebuffer(
                [self.caster_slope], self.shadow))
            self.resolved = self._keep(
                ctx.simple_framebuffer((width, height), components=4))
            self.target = self.resolved if samples == 1 else self._keep(
                ctx.simple_framebuffer((width, height), components=4,
                                       samples=samples))
            self.fallback_texture = self._keep(ctx.texture((1, 1), 3, bytes(3)))
            self.mirror_target = None
            self.scene_target = None
        except BaseException:
            self.close()
            raise

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _release_batches(self):
        for _chunk, vao, buffer in self._batch_surface + self._batch_depth:
            vao.release()
            buffer.release()
        self._batch_surface, self._batch_depth = [], []
        self._batch_key = None
        self._batched_groups, self._batched_instances = set(), 0

    def close(self):
        for _mesh, _maps, buffer in self._vertex_buffers.values():
            buffer.release()
        self._vertex_buffers.clear()
        for slot in self._slots.values():
            if slot.vao is not None:
                slot.vao.release()
            if slot.buffer is not None:
                slot.buffer.release()
        self._slots.clear()
        self._release_batches()
        self._texture_cache.clear()
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def device(self):
        return {key: self.ctx.info[key] for key in
                ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                 "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")}

    # -- textures (core semantics, cached persistently) ---------------------
    def _gl_texture(self, texture, stats):
        cached = self._texture_cache.get(id(texture))
        if cached is not None and cached[0] is texture:
            return cached[1]
        if max(texture.width, texture.height) > \
                self.ctx.info["GL_MAX_TEXTURE_SIZE"]:
            raise ValueError("texture exceeds device limits; reduce its size")
        pixels = np.frombuffer(texture.data, dtype="u1").reshape(
            texture.height, texture.width, texture.channels)[::-1]
        if texture.channels == 1:
            pixels = np.repeat(pixels, 3, axis=2)
        if texture.channels != 4:
            pixels = np.dstack((pixels, np.full(pixels.shape[:2], 255,
                                                dtype="u1")))
        gl_texture = self._keep(self.ctx.texture(
            (texture.width, texture.height), 4,
            np.ascontiguousarray(pixels).tobytes()))
        stats["allocations"] += 1
        stats["upload_bytes"] += pixels.nbytes
        wrap_u, wrap_v = texture.wrap_modes
        gl_texture.repeat_x = wrap_u != "clamp"
        gl_texture.repeat_y = wrap_v != "clamp"
        gl = self._gl
        if texture.filter == "nearest":
            gl_texture.filter = gl.NEAREST, gl.NEAREST
        elif texture.mipmaps and max(texture.width, texture.height) > 1:
            gl_texture.build_mipmaps()
            gl_texture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        else:
            gl_texture.filter = gl.LINEAR, gl.LINEAR
        try:
            gl_texture.anisotropy = float(texture.anisotropy)
        except Exception:
            pass
        self._texture_cache[id(texture)] = (texture, gl_texture)
        return gl_texture

    def _bind_maps(self, program, maps, alpha_mode, stats, params=None):
        # units: 3 albedo, 4 emissive, 5 normal, 6 ao, 7 alpha,
        # 11 roughness, 12 metallic (core wave19 A05; 8/9/10 reserved)
        maps = tuple(maps) + (None,) * (7 - len(maps))
        if params is None:
            params = ("uv", 1.0, 4.0, None)
        for unit, tex in zip((3, 4, 5, 6, 7, 11, 12), maps):
            (self._gl_texture(tex, stats) if tex is not None
             else self.fallback_texture).use(unit)
        first = next((m for m in maps if m is not None), None)
        mapping, tri_scale, tri_blend, proc = params
        if proc is None:
            proc = (0, 1.0, 1, 0.0, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0),
                    (1.0, 1.0, 1.0), (-1.0, -1.0), (-1.0, -1.0), 0.0)
        for name, value in (
                ("albedo_map", 3), ("emissive_map", 4), ("normal_map", 5),
                ("ao_map", 6), ("alpha_map", 7), ("scene_map", 8),
                ("roughness_map", 11), ("metallic_map", 12),
                ("textured", maps[0] is not None),
                ("albedo_srgb", bool(maps[0]
                                     and maps[0].color_space == "srgb")),
                ("has_emissive_map", maps[1] is not None),
                ("emissive_srgb", bool(maps[1]
                                       and maps[1].color_space == "srgb")),
                ("has_normal_map", maps[2] is not None),
                ("has_ao_map", maps[3] is not None),
                ("has_alpha_map", maps[4] is not None),
                ("has_roughness_map", maps[5] is not None),
                ("has_metallic_map", maps[6] is not None),
                ("triplanar_on", mapping == "triplanar"),
                ("triplanar_scale", float(tri_scale)),
                ("triplanar_blend", float(tri_blend)),
                ("proc_on", params[3] is not None),
                ("proc_kind", int(proc[0])), ("proc_scale", float(proc[1])),
                ("proc_detail", int(proc[2])),
                ("proc_distortion", float(proc[3])),
                ("proc_offset", tuple(proc[4])),
                ("proc_color_a", tuple(proc[5])),
                ("proc_color_b", tuple(proc[6])),
                ("proc_rough", tuple(proc[7])),
                ("proc_metal", tuple(proc[8])),
                ("proc_bump", float(proc[9])),
                ("alpha_mode", _ALPHA_MODE[alpha_mode]),
                ("wrap_mode", tuple(_WRAP_MODE[m] for m in first.wrap_modes)
                 if first else (0.0, 0.0))):
            _set_uniform(program, name, value)

    # -- persistent buffers -------------------------------------------------
    def _vertex_buffer(self, group, stats):
        maps_key = tuple(id(m) for m in group.maps)
        key = (id(group.mesh), maps_key)
        entry = self._vertex_buffers.pop(key, None)
        if entry is not None and entry[0] is group.mesh:
            self._vertex_buffers[key] = entry  # LRU: mark recent
            return entry[2]
        # Bound the cache with LRU eviction (drop-all thrashes
        # many-unique-mesh scenes: thousands of reallocs per frame).
        while len(self._vertex_buffers) >= 4096:
            _old_key, (_m, _maps, buf) = next(
                iter(self._vertex_buffers.items()))
            del self._vertex_buffers[_old_key]
            for slot in self._slots.values():
                if slot.vao_vertex_buffer is buf and slot.vao is not None:
                    slot.vao.release()
                    slot.vao = None
                    slot.last_key = None
            buf.release()
        mesh = group.mesh
        data = np.column_stack(
            (mesh.positions, mesh.normals,
             _mesh_uvs(mesh, group.maps))).astype("f4")
        buffer = self.ctx.buffer(data.tobytes())
        stats["allocations"] += 1
        stats["upload_bytes"] += data.nbytes
        self._vertex_buffers[key] = (mesh, group.maps, buffer)
        return buffer

    def _draw_group(self, group, pass_name, program, instance_format,
                    visible_idx, stats, generation):
        """Upload (only if changed) + instanced-draw one group."""
        if not len(visible_idx):
            return 0
        ctx = self.ctx
        vertex_buffer = self._vertex_buffer(group, stats)
        slot_key = (id(group.mesh), tuple(id(m) for m in group.maps),
                    group.alpha_mode, group.transparent, pass_name)
        slot = self._slots.setdefault(slot_key, _PersistentSlot())
        need = len(visible_idx)
        if slot.buffer is None or need > slot.capacity:
            capacity = max(64, slot.capacity)
            while capacity < need:
                capacity *= 2
            if slot.vao is not None:
                slot.vao.release()
                slot.vao = None
            if slot.buffer is not None:
                slot.buffer.release()
            slot.buffer = ctx.buffer(
                reserve=capacity * INSTANCE_FLOATS * 4, dynamic=True)
            slot.capacity = capacity
            slot.last_key = None
            stats["allocations"] += 1
        if slot.vao is None or slot.vao_vertex_buffer is not vertex_buffer:
            if slot.vao is not None:
                slot.vao.release()
            if pass_name == "depth":
                content = [(vertex_buffer, "3f 20x", "point"),
                           (slot.buffer, instance_format,
                            "i_t0", "i_t1", "i_t2")]
            else:
                content = [(vertex_buffer, "3f 3f 2f",
                            "point", "normal", "uv"),
                           (slot.buffer, instance_format,
                            "i_t0", "i_t1", "i_t2", "i_mat0", "i_mat1",
                            "i_pbr0", "i_pbr1", "i_pbr2", "i_pbr3")]
            slot.vao = ctx.vertex_array(program, content)
            slot.vao_vertex_buffer = vertex_buffer
            stats["allocations"] += 1
        upload_key = (generation, group.version, visible_idx.tobytes())
        if slot.last_key != upload_key:
            data = np.ascontiguousarray(group.rows[visible_idx])
            slot.buffer.write(data.tobytes())
            stats["upload_bytes"] += data.nbytes
            slot.last_key = upload_key
        if pass_name != "depth":
            self._bind_maps(program, group.maps, group.alpha_mode, stats,
                            group.params)
        slot.vao.render(instances=need)
        stats["draw_calls"] += 1
        stats["instances_drawn"] += need
        stats["vertices_drawn"] += need * len(group.mesh.positions)
        return need

    def _ensure_batches(self, compiled, stats):
        """(Re)build persistent batch chunks iff the compiled scene
        changed. Camera-only moves reuse them: zero upload/alloc."""
        key = (compiled.generation,
               tuple(g.version for g in compiled.groups),
               self.batch_threshold, self.batch_max_instances,
               self.batch_max_vertices)
        if key == self._batch_key:
            return
        self._release_batches()
        started = time.perf_counter()
        surface, depth, batched_groups, batched_instances = plan_batches(
            compiled, self.batch_threshold, self.batch_max_instances,
            self.batch_max_vertices)
        for chunk in surface:
            buffer = self.ctx.buffer(chunk.vertices.tobytes())
            vao = self.ctx.vertex_array(
                self.batch_surface, [(buffer, _BATCH_FORMAT, *_BATCH_ATTRS)])
            self._batch_surface.append((chunk, vao, buffer))
            stats["allocations"] += 2
            stats["upload_bytes"] += chunk.vertices.nbytes
        for chunk in depth:
            buffer = self.ctx.buffer(chunk.vertices.tobytes())
            vao = self.ctx.vertex_array(
                self.batch_depth, [(buffer, "3f", "point")])
            self._batch_depth.append((chunk, vao, buffer))
            stats["allocations"] += 2
            stats["upload_bytes"] += chunk.vertices.nbytes
        self._batched_groups = batched_groups
        self._batched_instances = batched_instances
        self._batch_key = key
        stats["batch_build_ms"] = (time.perf_counter() - started) * 1000

    def _draw_chunks(self, chunk_gl, mask, stats, program=None):
        drawn = 0
        for (chunk, vao, _buffer), visible in zip(chunk_gl, mask):
            if not visible:
                continue
            if program is not None:
                self._bind_maps(program, chunk.maps, chunk.alpha_mode, stats,
                                chunk.params)
            vao.render()
            stats["draw_calls"] += 1
            stats["batch_draw_calls"] += 1
            stats["instances_drawn"] += chunk.instances
            stats["vertices_drawn"] += chunk.vertex_count
            drawn += chunk.instances
        return drawn

    @staticmethod
    def _chunk_spheres(chunk_gl):
        if not chunk_gl:
            return np.zeros((0, 3)), np.zeros(0)
        return (np.stack([c.centre for c, _v, _b in chunk_gl]),
                np.array([c.radius for c, _v, _b in chunk_gl]))

    def _mask(self, compiled, planes):
        if self.culling:
            return visible_mask(compiled.all_centres, compiled.all_radii,
                                planes)
        return np.ones(compiled.objects, dtype=bool)

    def _chunk_mask(self, chunk_gl, planes):
        centres, radii = self._chunk_spheres(chunk_gl)
        if self.culling:
            return visible_mask(centres, radii, planes)
        return np.ones(len(chunk_gl), dtype=bool)

    # -- render -------------------------------------------------------------
    def render(self, scene, camera, *, shadows=True):
        """Return top-down RGB8. Buffers persist across calls."""
        _core, unit, vector = _load_core()
        gl = self._gl
        started = time.perf_counter()
        stats = {"allocations": 0, "upload_bytes": 0, "draw_calls": 0,
                 "batch_draw_calls": 0, "instances_drawn": 0,
                 "vertices_drawn": 0, "instances_total": 0,
                 "culled_main": 0, "culled_shadow": 0, "culled_mirror": 0,
                 "batch_build_ms": 0.0}
        if not np.isfinite([scene.ambient, scene.fog]).all() \
                or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        vp = camera.matrix(self.width / self.height)
        direction = unit(scene.sun.direction, "sun direction")
        compile_started = time.perf_counter()
        self._compiled = compile_scene(scene, self._compiled)
        compiled = self._compiled
        stats["compile_ms"] = (time.perf_counter() - compile_started) * 1000
        stats["instances_total"] = compiled.objects
        stats["groups"] = len(compiled.groups)
        self._ensure_batches(compiled, stats)
        stats["batches"] = len(self._batch_surface)
        stats["depth_batches"] = len(self._batch_depth)
        stats["batched_instances"] = self._batched_instances
        stats["instanced_groups"] = sum(
            1 for g in compiled.groups if id(g) not in self._batched_groups)
        stats["transparent_instances"] = sum(
            len(g) for g in compiled.groups if g.transparent)
        light = sun_matrix_from_bounds(compiled.caster_low,
                                       compiled.caster_high, direction)
        ctx = self.ctx
        programs = (self.surface, self.batch_surface)
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        mirror_matrix = None
        if reflection:
            mirror = np.diag([1., 1., -1., 1.])
            mirror[2, 3] = 2 * plane
            mirror_matrix = vp @ mirror

        # Shadow pass: effective casters only (transparent never casts),
        # culled by light frustum AND shadow relevance to camera/mirror.
        self.shadow_target.use()
        # Slope 0 / depth 1, as core clears (the old colour 1.0 was
        # the removed R32F caster-depth target's far value).
        self.shadow_target.clear(color=(0.0, 0.0, 0.0, 1.0), depth=1)
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.disable(gl.BLEND)
        casters = int(compiled.all_casts.sum())
        if shadows and casters:
            _matrix(self.depth, "sun_matrix", light)
            _matrix(self.batch_depth, "sun_matrix", light)
            if self.culling:
                mask = compiled.all_casts & self._mask(
                    compiled, frustum_planes(light))
                relevant = shadow_relevant_mask(
                    compiled.all_centres, compiled.all_radii,
                    frustum_planes(vp), direction)
                if mirror_matrix is not None:
                    relevant |= shadow_relevant_mask(
                        compiled.all_centres, compiled.all_radii,
                        frustum_planes(mirror_matrix), direction)
                mask &= relevant
            else:
                mask = compiled.all_casts.copy()
            drawn_casters = 0
            for group, group_slice in zip(compiled.groups,
                                          compiled.group_slices):
                if id(group) in self._batched_groups or group.transparent:
                    continue
                idx = np.flatnonzero(mask[group_slice])
                drawn_casters += self._draw_group(
                    group, "depth", self.depth, _DEPTH_INSTANCE_FORMAT,
                    idx, stats, compiled.generation)
            if self._batch_depth:
                centres, radii = self._chunk_spheres(self._batch_depth)
                if self.culling:
                    chunk_mask = visible_mask(
                        centres, radii, frustum_planes(light))
                    chunk_relevant = shadow_relevant_mask(
                        centres, radii, frustum_planes(vp), direction)
                    if mirror_matrix is not None:
                        chunk_relevant |= shadow_relevant_mask(
                            centres, radii, frustum_planes(mirror_matrix),
                            direction)
                    chunk_mask &= chunk_relevant
                else:
                    chunk_mask = np.ones(len(self._batch_depth), dtype=bool)
                drawn_casters += self._draw_chunks(
                    self._batch_depth, chunk_mask, stats)
            stats["culled_shadow"] = casters - drawn_casters
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        for program in programs:
            _matrix(program, "sun_matrix", light)
            for name, value in (("light_dir", direction),
                                ("light_color", scene.sun.color),
                                ("horizon", horizon)):
                _set_uniform(program, name, tuple(value))
            for name, value in (("power", scene.sun.power),
                                ("ambient", scene.ambient),
                                ("fog_density", scene.fog),
                                ("shadows_on", bool(shadows and casters)),
                                ("shadow_map", 0), ("mirror_map", 1),
                                ("mirror_enabled", reflection),
                                ("surface_time", scene.surface_time),
                                ("plane_z", plane),
                                ("viewport_px", (self.width, self.height)),
                                ("transmission_on", False)):
                _set_uniform(program, name, value)
        self.shadow.use(0)
        self.caster_depth.use(2)
        self.caster_slope.use(10)
        grad_a, grad_b, grad_d = light[0, :3], light[1, :3], light[2, :3]
        grad_w = np.cross(grad_a, grad_b)
        shadow_size = self.shadow.size[0]
        for program in programs:
            for name, value in (
                    ("caster_depth_map", 2), ("caster_slope_map", 10),
                    ("shadow_size_f", (float(shadow_size),) * 2),
                    ("shadow_inv_size", (1.0 / shadow_size,) * 2),
                    ("shadow_unscale", (0.0, 1.0, 1.0, 1.0)),
                    ("shadow_valid_range", (-1.0, 2.0)),
                    ("shadow_grad_u", tuple(np.cross(grad_d, grad_b))),
                    ("shadow_grad_v", tuple(np.cross(grad_a, grad_d))),
                    ("shadow_grad_w",
                     (*grad_w, 1e-6 * float(np.linalg.norm(grad_w)))),
                    ("shadow_grad_k", 1.0 / shadow_size)):
                _set_uniform(program, name, value)

        def draw_view(target, matrix, eye, mirrored, pass_name,
                      with_transparent=True):
            target.depth_mask = True
            target.color_mask = (True, True, True, True)
            target.use()  # moderngl applies masks on use()
            target.clear(depth=1)
            ctx.disable(gl.DEPTH_TEST)
            ctx.disable(gl.BLEND)
            _matrix(self.sky, "inverse_camera", np.linalg.inv(matrix))
            for name, value in (("eye", eye), ("light_dir", direction),
                                ("zenith", zenith), ("horizon", horizon)):
                self.sky[name].value = tuple(value)
            _set_uniform(self.sky, "sun_disc_on", True)
            self.background.render(vertices=3)
            stats["draw_calls"] += 1
            drawn = 0
            if compiled.objects:
                ctx.enable(gl.DEPTH_TEST)
                inv = np.linalg.inv(matrix)
                for program in programs:
                    _matrix(program, "camera_matrix", matrix)
                    _set_uniform(program, "eye", tuple(eye))
                    _set_uniform(program, "mirror_pass", mirrored)
                    for name, col in (("cam_right", 0), ("cam_up", 1)):
                        axis = inv[:3, col]
                        _set_uniform(program, name,
                                     tuple(axis / np.linalg.norm(axis)))
                planes = frustum_planes(matrix)
                mask = self._mask(compiled, planes)
                # Match core: backface-cull opaque groups (mirrored
                # view flips winding); mask/transparent unculled.
                def set_cull(enabled):
                    if enabled:
                        ctx.enable(gl.CULL_FACE)
                        ctx.cull_face = "front" if mirrored else "back"
                    else:
                        ctx.disable(gl.CULL_FACE)
                for group, group_slice in zip(compiled.groups,
                                              compiled.group_slices):
                    if id(group) in self._batched_groups \
                            or group.transparent:
                        continue
                    set_cull(group.alpha_mode == "opaque")
                    idx = np.flatnonzero(mask[group_slice])
                    drawn += self._draw_group(
                        group, pass_name, self.surface,
                        _SURFACE_INSTANCE_FORMAT, idx, stats,
                        compiled.generation)
                if self._batch_surface:
                    set_cull(all(chunk.alpha_mode == "opaque"
                                 for chunk, _vao, _buf
                                 in self._batch_surface))
                    drawn += self._draw_chunks(
                        self._batch_surface,
                        self._chunk_mask(self._batch_surface, planes),
                        stats, program=self.batch_surface)
                set_cull(False)
                if with_transparent:
                    drawn += draw_transparent(target, mask, eye, pass_name)
            return drawn

        def draw_transparent(target, mask, eye, pass_name):
            # Core semantics: after opaque, back-to-front, blend,
            # depth-write off, with a colour-off depth prepass so only
            # the front-most transparent surface per pixel shades (a
            # closed glass shape must not blend its own back faces).
            # Sorted within group; groups ordered by centroid.
            eye_arr = np.asarray(eye, dtype=float)
            entries = []
            for group, group_slice in zip(compiled.groups,
                                          compiled.group_slices):
                if not group.transparent:
                    continue
                idx = np.flatnonzero(mask[group_slice])
                if not len(idx):
                    continue
                dist = np.linalg.norm(group.centres[idx] - eye_arr, axis=1)
                order = idx[np.argsort(-dist, kind="stable")]
                entries.append((float(dist.mean()), group, order))
            if not entries:
                return 0
            entries.sort(key=lambda e: -e[0])
            # Depth prepass: colour off, depth write on.
            target.color_mask = (False, False, False, False)
            target.depth_mask = True
            target.use()
            for _dist, group, order in entries:
                self._draw_group(group, pass_name, self.surface,
                                 _SURFACE_INSTANCE_FORMAT, order, stats,
                                 compiled.generation)
            target.color_mask = (True, True, True, True)
            target.depth_mask = False
            target.use()
            ctx.enable(gl.BLEND)
            ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
            ctx.depth_func = "<="
            drawn = 0
            try:
                for _dist, group, order in entries:
                    drawn += self._draw_group(
                        group, pass_name, self.surface,
                        _SURFACE_INSTANCE_FORMAT, order, stats,
                        compiled.generation)
            finally:
                ctx.depth_func = "<"
                target.depth_mask = True
                target.use()
                ctx.disable(gl.BLEND)
            return drawn

        self.fallback_texture.use(1)
        self.fallback_texture.use(8)
        if reflection:
            if self.mirror_target is None:
                size = (max(1, self.width // 2), max(1, self.height // 2))
                self.mirror_texture = self._keep(ctx.texture(size, 3))
                self.mirror_texture.repeat_x = self.mirror_texture.repeat_y = False
                depth_buffer = self._keep(ctx.depth_renderbuffer(size))
                self.mirror_target = self._keep(
                    ctx.framebuffer([self.mirror_texture], depth_buffer))
            reflected_eye = np.array(camera.eye, dtype=float)
            reflected_eye[2] = 2 * plane - reflected_eye[2]
            drawn = draw_view(self.mirror_target, mirror_matrix,
                              reflected_eye, True, "mirror",
                              with_transparent=False)
            stats["culled_mirror"] = compiled.objects - drawn
            self.mirror_texture.use(1)
        needs_transmission = any(
            g.transparent and len(g) and float(g.rows[:, 24].max()) > 0
            for g in compiled.groups)
        if needs_transmission:
            # Screen-space transmission capture: sky+opaque (core).
            if self.scene_target is None:
                size = (self.width, self.height)
                self.scene_texture = self._keep(ctx.texture(size, 3))
                self.scene_texture.repeat_x = self.scene_texture.repeat_y = False
                self.scene_texture.filter = (gl.LINEAR_MIPMAP_LINEAR,
                                             gl.LINEAR)
                depth_buffer = self._keep(ctx.depth_renderbuffer(size))
                self.scene_target = self._keep(
                    ctx.framebuffer([self.scene_texture], depth_buffer))
            draw_view(self.scene_target, vp, camera.eye, False, "surface",
                      with_transparent=False)
            self.scene_texture.build_mipmaps()
            self.scene_texture.use(8)
            for program in programs:
                _set_uniform(program, "transmission_on", True)
        drawn = draw_view(self.target, vp, camera.eye, False, "surface")
        stats["culled_main"] = compiled.objects - drawn
        if self.target is not self.resolved:
            ctx.copy_framebuffer(self.resolved, self.target)
        rgb = self.resolved.read(components=3, alignment=1)
        stats["render_ms"] = (time.perf_counter() - started) * 1000
        self.last_stats = stats
        for key in ("allocations", "upload_bytes", "draw_calls"):
            self.totals[key] += stats[key]
        self.totals["renders"] += 1
        return np.frombuffer(rgb, dtype="u1").reshape(
            self.height, self.width, 3)[::-1].copy()


def _matrix(program, name, value):
    program[name].write(np.asarray(value.T, dtype="f4").tobytes())


def render_fast(scene, camera, width=1280, height=720, **kwargs):
    """One-call render (creates a renderer; reuse the class for speed)."""
    with InstancedRenderer(width, height, **kwargs) as renderer:
        return renderer.render(scene, camera)


# ================================================================ breadth
import math  # noqa: E402  (breadth section; module had none)
# Planning breadth (CPU, numpy): matrices, cull/LOD selection, cascades,
# spatial chunks, draw/memory estimates.  No GL needed for any of it.

def _arr3(v, what):
    a = np.asarray(v, dtype="f8")
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{what} must be 3 finite numbers, got {v!r}")
    return a


def _centres_radii(centres, radii):
    c = np.asarray(centres, dtype="f8").reshape(-1, 3)
    r = np.asarray(radii, dtype="f8").reshape(-1)
    if len(c) != len(r):
        raise ValueError(f"{len(c)} centres but {len(r)} radii; one per centre")
    if np.any(r < 0) or not np.all(np.isfinite(c)):
        raise ValueError("centres must be finite and radii >= 0")
    return c, r


def look_at_matrix(eye, target, up=(0, 0, 1)):
    """Row-major view matrix (Z-up world, camera looks down -Z view)."""
    eye, target, up = _arr3(eye, "eye"), _arr3(target, "target"), _arr3(up, "up")
    fwd = target - eye
    if np.linalg.norm(fwd) < 1e-12:
        raise ValueError("look_at eye and target coincide; move one")
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("look_at up is parallel to view direction; pick another up")
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = right, true_up, -fwd
    m[:3, 3] = -(m[:3, :3] @ eye)
    return m


def perspective_matrix(fov_degrees=60.0, aspect=16 / 9, near=0.1, far=500.0):
    """OpenGL-style perspective projection (row-major, clip -w..w)."""
    if not 0 < fov_degrees < 180 or aspect <= 0 or not 0 < near < far:
        raise ValueError("perspective needs 0<fov<180, aspect>0, 0<near<far; "
                         f"got fov={fov_degrees}, aspect={aspect}, "
                         f"near={near}, far={far}")
    f = 1.0 / math.tan(math.radians(fov_degrees) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect; m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def ortho_matrix(left, right, bottom, top, near=0.1, far=500.0):
    """OpenGL-style orthographic projection (shadow cameras, minimaps)."""
    if right == left or top == bottom or far == near:
        raise ValueError("ortho box must have non-zero width/height/depth")
    m = np.eye(4)
    m[0, 0] = 2 / (right - left); m[0, 3] = -(right + left) / (right - left)
    m[1, 1] = 2 / (top - bottom); m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 2] = -2 / (far - near); m[2, 3] = -(far + near) / (far - near)
    return m


def view_projection_matrix(eye, target, fov_degrees=60.0, aspect=16 / 9,
                           near=0.1, far=500.0, up=(0, 0, 1)):
    """Projection @ view, ready for frustum_planes()."""
    return perspective_matrix(fov_degrees, aspect, near, far) @ \
        look_at_matrix(eye, target, up)


def frustum_corners(matrix):
    """8 world-space frustum corners from a view-projection matrix."""
    m = np.asarray(matrix, dtype="f8")
    if m.shape != (4, 4):
        raise ValueError(f"frustum_corners needs a 4x4 matrix, got {m.shape}")
    inv = np.linalg.inv(m)
    corners = []
    for x, y, z in product((-1, 1), repeat=3):
        p = inv @ np.array([x, y, z, 1.0])
        corners.append(p[:3] / p[3])
    return np.array(corners)


def sphere_in_frustum(centre, radius, planes):
    """Scalar conservative sphere/frustum test (one instance)."""
    c = _arr3(centre, "centre")
    planes = np.asarray(planes, dtype="f8")
    return bool(np.all(planes[:, :3] @ c + planes[:, 3] >= -abs(radius)))


def aabb_in_frustum(low, high, planes):
    """Conservative AABB/frustum test (p-vertex method)."""
    lo, hi = _arr3(low, "low"), _arr3(high, "high")
    planes = np.asarray(planes, dtype="f8")
    for n, d in zip(planes[:, :3], planes[:, 3]):
        p = np.where(n >= 0, hi, lo)
        if n @ p + d < 0:
            return False
    return True


def distance_cull_mask(centres, eye, max_distance):
    """True where centre is within max_distance of eye (draw distance)."""
    c = np.asarray(centres, dtype="f8").reshape(-1, 3)
    if max_distance <= 0:
        raise ValueError(f"max_distance must be > 0, got {max_distance!r}")
    return np.linalg.norm(c - _arr3(eye, "eye"), axis=1) <= max_distance


def screen_size_mask(centres, radii, eye, min_fraction=0.002,
                     fov_degrees=60.0):
    """True where a sphere covers >= min_fraction of screen height.

    The classic small-object cull: sub-pixel instances cost a draw for
    nothing.  Fraction is angular diameter / vertical fov.
    """
    c, r = _centres_radii(centres, radii)
    dist = np.maximum(np.linalg.norm(c - _arr3(eye, "eye"), axis=1), 1e-9)
    frac = 2 * np.arctan2(r, dist) / math.radians(fov_degrees)
    return frac >= min_fraction


def sort_by_depth(centres, eye, front_to_back=True):
    """Instance order indices by distance (opaque: front-to-back for
    early-z; transparent: back-to-front for correct blending)."""
    c = np.asarray(centres, dtype="f8").reshape(-1, 3)
    d = np.linalg.norm(c - _arr3(eye, "eye"), axis=1)
    order = np.argsort(d, kind="stable")
    return order if front_to_back else order[::-1]


def lod_histogram(centres, eye, distances=(10.0, 25.0, 60.0)):
    """{lod_level: instance_count} for a centre set from ``eye``."""
    levels = lod_levels(np.asarray(centres, dtype="f8").reshape(-1, 3),
                        _arr3(eye, "eye"), distances)
    return {int(k): int((levels == k).sum())
            for k in range(len(tuple(distances)) + 1)}


def select_instances(centres, radii, eye=None, planes=None,
                    max_distance=None, min_screen_fraction=None,
                    fov_degrees=60.0, occlude=False):
    """Combined cull: frustum + distance + screen-size (+ occlusion).

    Returns (keep_mask, stats dict with per-stage survivor counts) so a
    caller can see which stage culled what -- no silent disappearing.
    """
    c, r = _centres_radii(centres, radii)
    keep = np.ones(len(c), dtype=bool)
    stats = {"total": int(len(c))}
    if planes is not None:
        keep &= visible_mask(c, r, planes)
        stats["after_frustum"] = int(keep.sum())
    if max_distance is not None:
        if eye is None:
            raise ValueError("max_distance culling needs eye=")
        keep &= distance_cull_mask(c, eye, max_distance)
        stats["after_distance"] = int(keep.sum())
    if min_screen_fraction is not None:
        if eye is None:
            raise ValueError("screen-size culling needs eye=")
        keep &= screen_size_mask(c, r, eye, min_screen_fraction, fov_degrees)
        stats["after_screen_size"] = int(keep.sum())
    if occlude:
        if eye is None:
            raise ValueError("occlusion culling needs eye=")
        keep &= occlusion_mask(c, r, eye)
        stats["after_occlusion"] = int(keep.sum())
    stats["kept"] = int(keep.sum())
    stats["culled"] = int(len(c) - keep.sum())
    return keep, stats


def spatial_chunks(centres, cell_size=10.0):
    """Grid-partition instance indices: {cell_tuple: index_array}.

    The unit of streaming/culling for big worlds: cull or load whole
    cells.  Cell size ~ view distance / 4 is a sane start.
    """
    c = np.asarray(centres, dtype="f8").reshape(-1, 3)
    if cell_size <= 0:
        raise ValueError(f"cell_size must be > 0, got {cell_size!r}")
    cells = {}
    for i, p in enumerate(c):
        key = tuple(np.floor(p / cell_size).astype(int))
        cells.setdefault(key, []).append(i)
    return {k: np.array(v) for k, v in sorted(cells.items())}


def chunk_bounds(centres, radii, indices):
    """(low, high, centre, radius) bounding a subset of instances."""
    c, r = _centres_radii(centres, radii)
    idx = np.asarray(indices, dtype=int)
    if not len(idx):
        raise ValueError("chunk_bounds needs at least one index")
    lo = (c[idx] - r[idx][:, None]).min(axis=0)
    hi = (c[idx] + r[idx][:, None]).max(axis=0)
    centre = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2)
    return lo, hi, centre, radius


def cascade_splits(near=0.5, far=200.0, count=4, blend=0.5):
    """Shadow cascade split distances (practical scheme: log/uniform mix).

    ``blend`` 0 = uniform, 1 = logarithmic, 0.5 = the usual compromise.
    Returns count+1 boundaries from near to far.
    """
    if not 0 < near < far or not isinstance(count, int) or count < 1 \
            or not 0 <= blend <= 1:
        raise ValueError("cascade_splits needs 0<near<far, count>=1, "
                         f"blend in [0,1]; got near={near}, far={far}, "
                         f"count={count}, blend={blend}")
    out = [float(near)]
    for i in range(1, count):
        f = i / count
        uniform = near + (far - near) * f
        log = near * (far / near) ** f
        out.append(uniform * (1 - blend) + log * blend)
    out.append(float(far))
    return out


def compose_matrix(translate=(0, 0, 0), rotation_degrees=(0, 0, 0),
                   scale=1.0):
    """TRS -> 4x4 row-major matrix (XYZ Euler degrees, Z-up)."""
    t = _arr3(translate, "translate")
    sc = np.array([scale] * 3, dtype="f8") if np.isscalar(scale) \
        else _arr3(scale, "scale")
    rx, ry, rz = (math.radians(a) for a in _arr3(rotation_degrees, "rotation"))
    cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                              math.sin(ry), math.cos(rz), math.sin(rz))
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rot_z @ rot_y @ rot_x @ np.diag(sc)
    m[:3, 3] = t
    return m


def decompose_matrix(matrix):
    """4x4 -> {translate, scale, rotation_degrees} (XYZ Euler).

    Exact for TRS matrices without shear; mirrored (negative det)
    matrices report the mirror on X scale.
    """
    m = np.asarray(matrix, dtype="f8")
    if m.shape != (4, 4):
        raise ValueError(f"decompose_matrix needs 4x4, got {m.shape}")
    basis = m[:3, :3]
    scale = np.linalg.norm(basis, axis=0)
    if np.linalg.det(basis) < 0:
        scale[0] = -scale[0]
    rot = basis / np.where(scale == 0, 1, scale)
    ry = math.asin(max(-1.0, min(1.0, -rot[2, 0])))
    if abs(math.cos(ry)) > 1e-9:
        rx = math.atan2(rot[2, 1], rot[2, 2])
        rz = math.atan2(rot[1, 0], rot[0, 0])
    else:
        rx, rz = math.atan2(-rot[1, 2], rot[1, 1]), 0.0
    return {"translate": tuple(m[:3, 3]), "scale": tuple(scale),
            "rotation_degrees": tuple(math.degrees(a) for a in (rx, ry, rz))}


def billboard_matrix(position, eye, up=(0, 0, 1), scale=1.0,
                     cylindrical=True):
    """Matrix orienting a quad at ``position`` to face ``eye``.

    Cylindrical (default) keeps Z-up -- trees/signs; spherical faces
    fully -- particles/glows.  Local +X right, +Z up-ish, -Y toward eye
    (matching the text3d/prism front-face convention).
    """
    pos, eye = _arr3(position, "position"), _arr3(eye, "eye")
    to_eye = eye - pos
    if np.linalg.norm(to_eye) < 1e-12:
        raise ValueError("billboard eye coincides with position")
    if cylindrical:
        to_eye[2] = 0.0
        if np.linalg.norm(to_eye) < 1e-12:
            to_eye = np.array([0.0, -1.0, 0.0])
    fwd = to_eye / np.linalg.norm(to_eye)          # toward eye = local -Y
    upv = _arr3(up, "up")
    right = np.cross(upv, -fwd)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    true_up = np.cross(-fwd, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = right * scale, -fwd * scale, true_up * scale
    m[:3, 3] = pos
    return m


def instance_memory_estimate(instances, vertices_per_instance=36,
                             batched_fraction=0.0):
    """GPU byte estimate: instanced rows vs baked batch vertices.

    Instanced: shared geometry once + INSTANCE_FLOATS per instance.
    Batched fraction pays BATCH_VERTEX_FLOATS per vertex instead.
    """
    if instances < 0 or vertices_per_instance < 0 \
            or not 0 <= batched_fraction <= 1:
        raise ValueError("estimate needs instances>=0, vertices>=0, "
                         "batched_fraction in [0,1]")
    instanced = int(instances * (1 - batched_fraction))
    batched = instances - instanced
    row_bytes = instanced * INSTANCE_FLOATS * 4
    batch_bytes = batched * vertices_per_instance * BATCH_VERTEX_FLOATS * 4
    naive_bytes = instances * vertices_per_instance * BATCH_VERTEX_FLOATS * 4
    return {"instances": int(instances), "instance_row_bytes": row_bytes,
            "batch_vertex_bytes": batch_bytes,
            "total_bytes": row_bytes + batch_bytes,
            "naive_expanded_bytes": naive_bytes,
            "saving_vs_naive": (1 - (row_bytes + batch_bytes) / naive_bytes)
            if naive_bytes else 0.0}


def draw_call_estimate(groups, chunks=0, passes=("shadow", "main")):
    """Draw calls per pass: one per group + one per batch chunk.

    ``groups``: iterable of instance counts (or an int group count).
    Transparent groups should be counted in main only by the caller.
    """
    n_groups = groups if isinstance(groups, int) else len(list(groups))
    per_pass = n_groups + int(chunks)
    return {"per_pass": per_pass, "passes": list(passes),
            "total": per_pass * len(tuple(passes))}


def batch_plan_summary(compiled, threshold=8, max_instances=256,
                       max_vertices=49152):
    """plan_batches() distilled to counts (what will actually draw)."""
    surface, depth, batched_groups, batched_instances = plan_batches(
        compiled, threshold, max_instances, max_vertices)
    return {"groups": len(compiled.groups),
            "objects": compiled.objects,
            "instanced_groups": len(compiled.groups) - len(batched_groups),
            "batched_groups": len(batched_groups),
            "batched_instances": int(batched_instances),
            "surface_chunks": len(surface), "depth_chunks": len(depth),
            "surface_chunk_vertices": int(sum(c.vertex_count
                                              for c in surface))}


def breadth_selftest():
    """Embedded proof: matrices/culling/LOD/cascades/estimates."""
    checks = []
    def ok(name, cond):
        checks.append(name)
        if not cond:
            raise ValueError(f"breadth_selftest failed: {name}")
    vp = view_projection_matrix((0, -10, 2), (0, 0, 1))
    planes = frustum_planes(vp)
    ok("sphere_in", sphere_in_frustum((0, 0, 1), 0.5, planes))
    ok("sphere_out", not sphere_in_frustum((0, -30, 1), 0.5, planes))
    ok("aabb", aabb_in_frustum((-1, -1, 0), (1, 1, 2), planes)
       and not aabb_in_frustum((50, -50, 0), (51, -49, 1), planes))
    corners = frustum_corners(vp)
    ok("corners", corners.shape == (8, 3) and np.all(np.isfinite(corners)))
    centres = np.array([[0, 0, 1], [0, 50, 1], [30, 0, 1], [0, 5, 1]], float)
    radii = np.ones(4)
    keep, stats = select_instances(centres, radii, eye=(0, -10, 2),
                                   planes=planes, max_distance=30)
    ok("select", stats["total"] == 4 and stats["kept"] == int(keep.sum())
       and keep[0])
    ok("distance", distance_cull_mask(centres, (0, 0, 0), 10).tolist()
       == [True, False, False, True])
    ok("screen_size", screen_size_mask([[0, 0, 0], [0, 1000, 0]],
                                       [1, 1], (0, -10, 0))[0])
    ok("sort", sort_by_depth(centres, (0, -10, 0))[0] == 0
       and sort_by_depth(centres, (0, -10, 0), False)[0] != 0)
    hist = lod_histogram(centres, (0, 0, 0), distances=(10, 60))
    ok("lod_hist", sum(hist.values()) == 4 and hist[0] >= 2)
    cells = spatial_chunks(np.random.default_rng(1).uniform(-20, 20, (500, 3)),
                           cell_size=10)
    ok("chunks", sum(len(v) for v in cells.values()) == 500)
    lo, hi, c, r = chunk_bounds(centres, radii, [0, 3])
    ok("chunk_bounds", lo[1] <= 0 and hi[1] >= 5 and r > 0)
    splits = cascade_splits(0.5, 200, 4)
    ok("cascades", len(splits) == 5 and splits[0] == 0.5
       and splits[-1] == 200 and splits == sorted(splits))
    m = compose_matrix((1, 2, 3), (10, 20, 30), scale=(2, 1, 1))
    d = decompose_matrix(m)
    ok("compose_decompose", np.allclose(d["translate"], (1, 2, 3))
       and np.allclose(d["scale"], (2, 1, 1), atol=1e-9)
       and np.allclose(compose_matrix(d["translate"],
                                       d["rotation_degrees"], d["scale"]),
                       m, atol=1e-9))
    bb = billboard_matrix((0, 0, 1), (0, -10, 1))
    ok("billboard", np.allclose(bb[:3, 3], (0, 0, 1))
       and bb[1, 1] > 0)          # local -Y (= -column1) faces eye at -Y
    est = instance_memory_estimate(10000, 36)
    ok("memory", est["saving_vs_naive"] > 0.9)
    ok("draw_calls", draw_call_estimate([10, 5, 1], chunks=2)["total"] == 10)
    ok("ortho", frustum_planes(ortho_matrix(-5, 5, -5, 5)).shape == (6, 4))
    return {"module": "instancing", "checks": len(checks), "passed": checks}


__all__ += ["look_at_matrix", "perspective_matrix", "ortho_matrix",
            "view_projection_matrix", "frustum_corners", "sphere_in_frustum",
            "aabb_in_frustum", "distance_cull_mask", "screen_size_mask",
            "sort_by_depth", "lod_histogram", "select_instances",
            "spatial_chunks", "chunk_bounds", "cascade_splits",
            "compose_matrix", "decompose_matrix", "billboard_matrix",
            "instance_memory_estimate", "draw_call_estimate",
            "batch_plan_summary", "breadth_selftest"]


def lod_groups(centres, eye, distances=(10.0, 25.0, 60.0), keep=None):
    """LOD switching wired: {level: index array} for kept instances.

    Level 0 = full detail (nearest). Feed each group its own mesh
    variant when packing; ``keep`` (e.g. occlusion_mask result) drops
    culled instances before grouping, so occlusion+LOD compose.
    """
    c = np.asarray(centres, dtype="f8").reshape(-1, 3)
    levels = lod_levels(c, eye, distances)
    idx = np.arange(len(c))
    if keep is not None:
        keep = np.asarray(keep, dtype=bool).reshape(-1)
        if len(keep) != len(c):
            raise ValueError(f"lod_groups keep has {len(keep)} entries for {len(c)} centres.")
        idx = idx[keep]
    return {int(lv): idx[levels[idx] == lv]
            for lv in range(len(_lod_thresholds(distances)) + 1)}


__all__ += ["lod_groups"]
