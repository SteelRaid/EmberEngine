"""Offscreen OpenGL pipeline. All targets belong to one Renderer."""
import ctypes
import hashlib
import math
from contextlib import ExitStack
from importlib.resources import files
from itertools import product
import os
import weakref
from pathlib import Path

import moderngl as gl
import numpy as np

from .scene import Camera, Scene, unit, vector, view_matrix


def _matrix(program, name, value):
    program[name].write(np.asarray(value.T, dtype='f4').tobytes())


_WRAP_MODE = {"clamp": 0.0, "repeat": 1.0, "mirrored": 2.0}


_ALPHA_MODE = {"opaque": 0, "mask": 1, "blend": 2}
_VERTEX_FORMAT = "3f 3f 3f 3f 1f 2f 3f 4f 4f 3f 1f"
_VERTEX_ATTRS = ("point","normal","pigment","finish","mirror","uv",
                 "emissive_in","pbr_a","pbr_b","attenuation_in","occlusion_in")


# --- Fast geometry packing -------------------------------------------------
# Per-instance packing (world transform + normal transform + broadcast
# material constants into Nx30 f32) is the CPU hot path every frame.
# Two accelerations, both optional and output-identical:
# 1. Rust `ashen_pack30_transformed` from contrib/ashen_easy/rust_pack
#    (ctypes, zero-copy in, writes straight into preallocated group /
#    caster slices). Auto-detected next to this repo checkout or via
#    ASHEN_RUST_PACK_LIB; ASHEN_RUST_PACK=0 forces NumPy, =1 requires
#    Rust. Unbuilt/absent library silently keeps the NumPy path.
# 2. Whole-scene cache (fast_geometry prototype, now in core): when
#    nothing moved -- camera-only animation -- the packed arrays are
#    reused as-is. Keys cover mesh/material identity, transform and
#    position bytes and the shadow flag, and pin the objects so ids
#    cannot be recycled. Meshes/materials are treated as immutable
#    once rendered: replace the Mesh (or its arrays) to change shape,
#    in-place array edits are not detected. ASHEN_GEOMETRY_CACHE=0
#    disables. Cached arrays are read-only for callers.
_GEOMETRY_STATS = {"rust_chunks": 0, "numpy_chunks": 0,
                   "cache_hits": 0, "cache_misses": 0}
_RUST_PACK_LIB = None
_RUST_PACK_TRIED = False


# Wave27 RAM: loading the Rust pack library costs ~5 MiB RSS, which
# only pays back on large scenes.  In auto mode it loads lazily once
# a scene reaches this many vertices (built-in scenes are 8.6k+;
# a small hero scene stays on the NumPy path, same output).
_RUST_PACK_MIN_VERTS = 4096


def _rust_pack_lib(total_verts=None):
    global _RUST_PACK_LIB, _RUST_PACK_TRIED
    mode = os.environ.get("ASHEN_RUST_PACK", "auto")
    if mode == "0":
        return None
    if (mode != "1" and _RUST_PACK_LIB is None
            and total_verts is not None
            and total_verts < _RUST_PACK_MIN_VERTS):
        return None
    if not _RUST_PACK_TRIED:
        _RUST_PACK_TRIED = True
        here = Path(__file__).resolve()
        names = ("libashen_rust_pack.so", "libashen_rust_pack.dylib",
                 "ashen_rust_pack.dll")
        env_lib = os.environ.get("ASHEN_RUST_PACK_LIB", "")
        if env_lib:
            candidates = [Path(env_lib)]
        else:
            roots = [here.parent,
                     here.parents[3] / "contrib" / "ashen_easy" / "rust_pack"
                     / "target" / "release"]
            candidates = [root / name for root in roots for name in names]
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(cand))
                fn = lib.ashen_pack30_transformed
            except (OSError, AttributeError):
                continue
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_size_t] \
                + [ctypes.c_void_p] * 3
            _RUST_PACK_LIB = lib
            break
    if _RUST_PACK_LIB is None and mode == "1":
        raise RuntimeError(
            "ASHEN_RUST_PACK=1 but libashen_rust_pack with "
            "ashen_pack30_transformed not found; build it with "
            "cargo build --release in contrib/ashen_easy/rust_pack "
            "or set ASHEN_RUST_PACK_LIB")
    return _RUST_PACK_LIB


def _material_consts(mat, cache):
    """22 broadcast floats (attrs7 + pbr15): (f8, f4, f4 pointer).

    Cached per material; the pointer is cached too because
    ``ndarray.ctypes.data`` costs ~1us and scenes have 100s of items.
    """
    entry = cache.get(id(mat))
    if entry is not None and entry[0] is mat:
        return entry[1], entry[2], entry[3]
    # np.empty + slice assigns, not np.r_ (wave37 cold-pack: np.r_
    # dispatch cost ~12us per fresh material on the cache=None path;
    # values bit-identical to the np.r_ build).
    consts = np.empty(22)
    consts[0:3] = mat.linear_rgb()
    consts[3] = mat.roughness
    consts[4] = mat.metallic
    consts[5] = mat.grain
    consts[6] = mat.reflection
    consts[7:10] = mat.emissive_rgb()
    consts[10] = mat.alpha
    consts[11] = mat.transmission
    consts[12] = mat.emissive_strength
    consts[13] = mat.alpha_cutoff
    consts[14] = mat.ior
    consts[15] = mat.normal_strength
    consts[16] = mat.ao_strength
    consts[17] = mat.thickness
    consts[18:21] = mat.attenuation_rgb()
    consts[21] = mat.occlusion
    if len(cache) >= 4096:
        cache.clear()
    consts_f4 = consts.astype('f4')
    cache[id(mat)] = (mat, consts, consts_f4, consts_f4.ctypes.data)
    return consts, consts_f4, cache[id(mat)][3]


def _mesh_ptrs(mesh, cache):
    """(positions, normals, uvs|None) data pointers for the Rust packer.

    Cached per mesh (validated against the array objects, which the
    entry pins); non-contiguous/wrong-dtype arrays are converted once
    and the copies pinned in the entry.
    """
    entry = cache.get(id(mesh))
    if entry is not None and entry[0] is mesh \
            and entry[1] is mesh.positions and entry[2] is mesh.normals \
            and entry[3] is mesh.uvs:
        return entry[4], entry[5], entry[6]
    pos = np.ascontiguousarray(mesh.positions, dtype='f4')
    normals = np.ascontiguousarray(mesh.normals, dtype='f4')
    uvs = np.ascontiguousarray(mesh.uvs, dtype='f4') \
        if mesh.uvs is not None else None
    if len(cache) >= 4096:
        cache.clear()
    cache[id(mesh)] = (mesh, mesh.positions, mesh.normals, mesh.uvs,
                       pos.ctypes.data, normals.ctypes.data,
                       uvs.ctypes.data if uvs is not None else None,
                       pos, normals, uvs)
    entry = cache[id(mesh)]
    return entry[4], entry[5], entry[6]


def _mesh_key(mesh, cache):
    """Content hash of a mesh, cached per mesh object in ``cache``.

    Scenes are commonly rebuilt per frame (render_sequence calls
    frame_scene(t) each frame), producing new Mesh objects with
    identical data; identity keys would miss every cache. Hashing is
    blake2b over the exact array bytes, once per mesh object.
    """
    entry = cache.get(id(mesh))
    if entry is not None and entry[0] is mesh:
        return entry[1]
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(mesh.positions, dtype='f4').tobytes())
    digest.update(np.ascontiguousarray(mesh.normals, dtype='f4').tobytes())
    if mesh.uvs is not None:
        digest.update(np.ascontiguousarray(mesh.uvs, dtype='f4').tobytes())
    key = (len(mesh.positions), mesh.uvs is not None, digest.digest())
    if len(cache) >= 8192:
        cache.clear()
    cache[id(mesh)] = (mesh, key)
    return key


def _texture_key(texture, cache):
    if texture is None:
        return None
    entry = cache.get(id(texture))
    if entry is not None and entry[0] is texture:
        return entry[1]
    digest = hashlib.blake2b(texture.data, digest_size=16).digest()
    key = (texture.width, texture.height, texture.channels,
           texture.color_space, texture.wrap_modes, texture.filter,
           texture.anisotropy, texture.mipmaps, texture.uv_scale,
           texture.uv_offset, texture.uv_rotation, texture.uv_center,
           digest)
    if len(cache) >= 4096:
        cache.clear()
    cache[id(texture)] = (texture, key)
    return key


def _surface_params(mat):
    """Per-draw triplanar/procedural state (wave19 A05); duck-typed
    materials without it shade as plain UV, no procedural node."""
    return getattr(mat, "surface_params", ("uv", 1.0, 4.0, None))


def _material_key(material, cache, texture_cache):
    entry = cache.get(id(material))
    if entry is not None and entry[0] is material:
        return entry[1]
    mat = material
    key = (mat.color, mat.roughness, mat.metallic, mat.grain,
           mat.reflection, mat.emissive, mat.emissive_strength, mat.alpha,
           mat.alpha_mode, mat.alpha_cutoff, mat.transmission, mat.ior,
           mat.thickness, mat.attenuation_color, mat.normal_strength,
           mat.ao_strength, mat.occlusion, mat.double_sided,
           tuple(_texture_key(m, texture_cache) for m in mat.maps),
           _surface_params(mat))
    if len(cache) >= 8192:
        cache.clear()
    cache[id(material)] = (material, key)
    return key


def _scene_key(scene, cache=None):
    # Content keys (mesh/material hashes) + one stacked transform/
    # position blob: identical rebuilt scenes hit, any real change
    # misses. Key build/equality runs every frame (748 objects in
    # meridian), so per-object work is two dict lookups.
    objects = scene.objects
    if cache is None:
        cache = {}
    mesh_cache = cache.setdefault("mesh_keys", {})
    material_cache = cache.setdefault("material_keys", {})
    texture_cache = cache.setdefault("texture_keys", {})
    ids = tuple(
        (_mesh_key(item.mesh, mesh_cache),
         _material_key(item.material, material_cache, texture_cache),
         bool(item.casts_shadow))
        for item in objects)
    if not objects:
        return (ids, b"", b"")
    # Bytes join beats np.stack here (no array construction); the
    # arrays are f8 by construction (Scene.add / vector()).
    transforms = b"".join(
        np.ascontiguousarray(item.transform, dtype='f8').tobytes()
        for item in objects)
    positions = b"".join(
        np.ascontiguousarray(item.position, dtype='f8').tobytes()
        for item in objects)
    return (ids, transforms, positions)


class _Casters(np.ndarray):
    """Caster positions; first ``cull_count`` rows are backface-cull
    eligible in the shadow pass (opaque, not double-sided)."""
    def __new__(cls, array, cull_count):
        obj = np.asarray(array, dtype='f4').view(cls)
        obj.cull_count = cull_count
        return obj


def _geometry(scene, cache=None, key=None, pixel_compat=False):
    """Split expanded vertices into opaque groups and transparent chunks.

    Returns (opaque, transparent, shadow casters). Opaque/mask vertices
    merge per (maps, alpha_mode) into one draw; blend/transmission
    chunks stay per-instance so the renderer can sort them back-to-front.
    Each entry is (maps, alpha_mode, Nx30 vertices, surface_params)
    for opaque groups, (maps, alpha_mode, vertices, centroid,
    surface_params) for transparent chunks. UVs are
    baked through the first present map's transform. Transparent and
    transmissive instances do not cast (solid) shadows; mask does.

    Packing runs through the Rust pack30 path when available (see
    above), else NumPy into the same preallocated slices. With a
    Renderer-owned ``cache`` dict, an unchanged scene returns the
    previous arrays untouched.

    ``pixel_compat`` (Renderer(pixel_compat=True)): upstream scene
    order, one opaque entry per instance (no grouping, no transparent
    sort/blend, mask/double-sided/transmission/maps ignored exactly
    as upstream ignores them), every casts_shadow instance casts,
    NumPy packing only, no cache -- the packed arrays then match
    upstream _geometry value for value.
    """
    use_cache = cache is not None and not pixel_compat \
        and os.environ.get("ASHEN_GEOMETRY_CACHE", "1") != "0"
    if use_cache:
        if key is None:
            key = _scene_key(scene, cache)
        if key == cache.get("key"):
            _GEOMETRY_STATS["cache_hits"] += 1
            return cache["value"]
        _GEOMETRY_STATS["cache_misses"] += 1
        # Wave31 A20-2 RAM: a miss means the old packed result will
        # never be served again (single-entry cache); drop its pins
        # BEFORE allocating the new pack so old+new packed arrays do
        # not coexist at peak.  Renderer.render likewise unpins the
        # GPU entry's result ref (buffers stay for reuse).  If
        # packing raises, the cache is simply empty next frame.
        cache.pop("value", None)
        cache.pop("plain", None)
        cache.pop("refs", None)
        cache.pop("key", None)
    # Pass 1: group sizes / caster total, so pass 2 writes directly
    # into final arrays (no per-instance chunk + concatenate copies).
    groups, order, transparent_plan = {}, [], []
    group_params = {}
    caster_total = 0
    caster_cull_total = 0
    total_verts = 0
    for index, item in enumerate(scene.objects):
        mat, n = item.material, len(item.mesh.positions)
        total_verts += n
        casts = item.casts_shadow and (pixel_compat
                                        or not mat.is_transparent)
        if casts and not pixel_compat \
                and mat.alpha_mode == "opaque" and not mat.double_sided:
            caster_cull_total += n
        # surface_params once per item (wave37): carried in the plan
        # so the transparent append in pass 2 does not recompute it.
        params = _surface_params(mat)
        if mat.is_transparent and not pixel_compat:
            transparent_plan.append((item, casts, None, params))
        else:
            maps = mat.maps
            # All-None maps shortcut (wave37): one shared gkey head
            # instead of a tuple of ids; all-None maps draw the same
            # however many slots the material carries.
            gkey = ("pixel_compat", index) if pixel_compat else \
                ((None,) if maps.count(None) == len(maps)
                 else tuple(id(m) for m in maps)) + (mat.alpha_mode,
                                                     mat.double_sided,
                                                     params)
            if gkey not in groups:
                mode = "opaque" if pixel_compat else \
                    mat.alpha_mode + ("_ds" if mat.double_sided else "")
                groups[gkey] = [maps, mode, 0, 0, True]
                group_params[gkey] = params
                order.append(gkey)
            # Plain-group flag from materials (wave17), equivalent
            # to Renderer._plain_flags' per-vertex scan in the safe
            # direction: material-plain implies scan-plain exactly
            # (occlusion 1, emissive radiance zero, no maps, opaque
            # mode); a material the scan would pass only through
            # f32 rounding simply takes the surface path.
            if groups[gkey][4] and not (
                    mat.alpha_mode == "opaque"
                    and maps.count(None) == len(maps)
                    and params[3] is None
                    and mat.occlusion == 1.0
                    and (mat.emissive_strength == 0.0
                         or mat.emissive.lower().lstrip("#") == "000000")):
                groups[gkey][4] = False
            groups[gkey][2] += n
            transparent_plan.append((item, casts, gkey, params))
        if casts:
            caster_total += n
    for gkey in order:
        array = np.empty((groups[gkey][2], 30), dtype='f4')
        groups[gkey].extend((array, array.ctypes.data))  # [5], [6]
    casters = _Casters(np.empty((caster_total, 3), dtype='f4'),
                       caster_cull_total) if caster_total else None
    casters_ptr = casters.ctypes.data if casters is not None else 0
    # Cull-eligible casters first, then the rest (see _Casters).
    caster_cursors = [0, caster_cull_total]
    transparent = []
    lib = None if pixel_compat else _rust_pack_lib(total_verts)
    consts_cache = cache.setdefault("consts", {}) if cache is not None else {}
    mesh_cache = cache.setdefault("mesh_ptrs", {}) if cache is not None else {}
    transforms = positions = None
    if lib is not None and scene.objects:
        # One stacked copy beats 2 pointer extractions per item;
        # per-item pointers are then plain integer arithmetic.
        transforms = np.stack([np.asarray(item.transform, dtype='f8')
                               for item in scene.objects])
        positions = np.stack([np.asarray(item.position, dtype='f8')
                              for item in scene.objects])
        if transforms.shape[1:] != (3, 3) or positions.shape[1:] != (3,):
            raise ValueError("instance transform must be 3x3, position 3")
    transforms_ptr = transforms.ctypes.data if transforms is not None else 0
    positions_ptr = positions.ctypes.data if positions is not None else 0
    for index, plan in enumerate(transparent_plan):
        item, casts = plan[0], plan[1]
        mat, mesh = item.material, item.mesh
        n = len(mesh.positions)
        if mat.is_transparent and not pixel_compat:
            out = np.empty((n, 30), dtype='f4')
            out_ptr = out.ctypes.data
        else:
            group = groups[plan[2]]
            out = group[5][group[3]:group[3] + n]
            out_ptr = group[6] + group[3] * 120  # 30 f32 per vertex
            group[3] += n
        caster_slice = None
        caster_ptr = None
        if casts:
            slot = 0 if (pixel_compat or (mat.alpha_mode == "opaque"
                         and not mat.double_sided)) else 1
            caster_offset = caster_cursors[slot]
            caster_cursors[slot] += n
            caster_slice = casters[caster_offset:caster_offset + n]
            caster_ptr = casters_ptr + caster_offset * 12  # 3 f32
        consts, consts_f4, consts_ptr = _material_consts(mat, consts_cache)
        first_map = None if pixel_compat else next(
            (m for m in mat.maps if m is not None), None)
        if first_map is not None:
            uvs = first_map.transform_uvs(
                mesh.uvs if mesh.uvs is not None
                else np.zeros((n, 2), dtype='f4'))
        else:
            uvs = mesh.uvs
        centroid = None
        if lib is not None:
            cent = np.empty(3, dtype='f8') \
                if mat.is_transparent and not pixel_compat else None
            pos_ptr, normals_ptr, mesh_uv_ptr = _mesh_ptrs(mesh, mesh_cache)
            if first_map is not None:
                uv_ptr = np.ascontiguousarray(uvs, dtype='f4').ctypes.data
            else:
                uv_ptr = mesh_uv_ptr
            rc = lib.ashen_pack30_transformed(
                pos_ptr, normals_ptr, uv_ptr, consts_ptr,
                transforms_ptr + index * 72,   # 3x3 f64
                positions_ptr + index * 24,    # 3 f64
                n, out_ptr, caster_ptr,
                cent.ctypes.data if cent is not None else None)
            if rc == -3:
                raise np.linalg.LinAlgError("Singular matrix")
            if rc != 0:
                raise ValueError(f"ashen_pack30_transformed error {rc}")
            _GEOMETRY_STATS["rust_chunks"] += 1
            centroid = cent
        else:
            pos = mesh.positions @ item.transform.T + item.position
            normals = mesh.normals @ np.linalg.inv(item.transform)
            if pixel_compat:
                # Upstream form verbatim: packed arrays must match
                # upstream value for value.
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            else:
                # Wave37: einsum length, bit-identical packed output
                # on the measured scenes (proof wave37_coldpack).
                normals /= np.sqrt(np.einsum(
                    'ij,ij->i', normals, normals))[:, None]
            out[:, :3] = pos
            out[:, 3:6] = normals
            out[:, 6:13] = consts[:7]
            out[:, 13:15] = uvs if uvs is not None else 0.0
            out[:, 15:] = consts[7:]
            if caster_slice is not None:
                caster_slice[:] = pos
            _GEOMETRY_STATS["numpy_chunks"] += 1
            if mat.is_transparent and not pixel_compat:
                centroid = pos.mean(axis=0)
        if mat.is_transparent and not pixel_compat:
            transparent.append((mat.maps, mat.alpha_mode, out, centroid,
                                plan[3]))
    # Opaque entries: (maps, mode, vertices, surface_params).
    opaque = [(groups[k][0], groups[k][1], groups[k][5],
               group_params[k]) for k in order]
    result = (opaque, transparent, casters)
    if cache is not None and not pixel_compat:
        # Plain flags for _gpu_geometry, keyed by result identity
        # (the ref pins the result so the id cannot be recycled).
        cache["plain"] = (result, [groups[k][4] for k in order])
    if use_cache:
        cache["key"] = key
        cache["value"] = result
        cache["refs"] = tuple((item.mesh, item.material)
                               for item in scene.objects)
    return result


def _set_uniform(program, name, value):
    try:
        program[name].value = value
    except KeyError:
        pass  # swapped-in older program without UV uniforms: untextured


# Depth-only prepass for opaque groups: fills the depth buffer with a
# trivial fragment shader so the expensive surface shader only runs
# on front-most samples (depth func EQUAL). Same vertex transform as
# surface.vert, so depths match bit for bit. Inline source: no new
# packaged shader files. ASHEN_DEPTH_PREPASS=0 disables.
_PREPASS_FRAG = """#version 330
void main() {}
"""

# Plain-material groups (no maps/emissive/AO) draw through the slim
# plain program: same 120-byte stride, only the first 13 floats read.
_PLAIN_FORMAT = "3f 3f 3f 3f 1f"  # compact: first 13 floats only
_PLAIN_ATTRS = ("point", "normal", "pigment", "finish", "mirror")


def _vertex_array(ctx, program, buf, fmt, attrs):
    """VAO binding only attributes the linked program actually kept.

    Some GLSL compilers (Debian 13 Mesa 25.0.7) optimize out inputs the
    fragment stage does not use -- e.g. ``mirror`` in the ASHEN_NO_MIRROR
    plain variant, or most inputs in the empty-fragment depth prepass --
    and moderngl then raises KeyError for the missing attribute. Pad
    those slots in the format instead of binding them; stride and the
    surviving attributes are unchanged, so pixels are identical.
    """
    tokens = fmt.split()
    slots = [i for i, tok in enumerate(tokens) if not tok.endswith("x")]
    if len(slots) == len(attrs):
        kept = []
        for tok_i, name in zip(slots, attrs):
            if name in program:
                kept.append(name)
            else:
                tokens[tok_i] = f"{4 * int(tokens[tok_i][:-1])}x"
        return ctx.vertex_array(program, [(buf, " ".join(tokens), *kept)])
    return ctx.vertex_array(program, [(buf, fmt, *attrs)])


def _old_mesa(info):
    """True on Mesa < 25.2 (Debian 13 ships 25.0.7): its llvmpipe
    centroid interpolation under MSAA is inconsistent enough to cause
    shadow acne at the default shadow tolerance (see plain.frag).
    The renderer raises ASHEN_SHADOW_TOLERANCE only there; Mesa
    25.2.8, samples=1 and non-Mesa drivers are unaffected."""
    version = str(info.get("GL_VERSION", ""))
    marker = version.rfind("Mesa ")
    if marker < 0:
        return False
    parts = version[marker + 5:].split(".")
    try:
        return (int(parts[0]), int(parts[1])) < (25, 2)
    except (IndexError, ValueError):
        return False

# Shadow bounds precompute for the plane-aware exact visibility
# early-out (see visibility() in the surface shaders): per 4x4 block
# of shadow texels (+1 halo, covering every receiver's 3x3 taps in
# the block), min/max of e = caster_depth - slope.(texel-origin),
# max caster depth, and the slope range. RGBA32F at quarter
# resolution: min_e exact f32, the rest half-float pairs widened
# before packing so decoded bounds never shrink and the early-out
# stays exact. Built once after the shadow map proves static
# (2 cache hits), never on the moving-scene path.
_MINPASS_VERT = """#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    gl_Position = vec4(p, 0, 1);
}
"""
_MINPASS_FRAG = """#version 330
uniform sampler2D caster_depth_map;
uniform sampler2D caster_slope_map;
uniform float shadow_parity;
out vec4 shadow_bounds;
vec2 unpack_half_pair(float packed_value) {
    uint bits = floatBitsToUint(packed_value);
    uvec2 half_bits = uvec2(bits & 0xffffu, bits >> 16u);
    vec2 value = uintBitsToFloat(((half_bits & 0x7fffu) << 13u) + 0x38000000u);
    return value * (1.0 - 2.0 * vec2(half_bits >> 15u));
}
float pack_half_pair(vec2 value) {
    uvec2 bits = floatBitsToUint(value);
    uvec2 exp_bits = (bits >> 23u) & 0xffu;
    uvec2 rounded = bits + 0x1000u;
    uvec2 half_bits = ((rounded >> 16u) & 0x8000u)
        | ((((rounded >> 23u) & 0xffu) - 112u) << 10u)
        | ((rounded >> 13u) & 0x3ffu);
    uvec2 subnormal = uvec2(round(abs(value) * 16777216.0))
        | ((bits >> 16u) & 0x8000u);
    uvec2 normal_mask = uvec2(greaterThanEqual(exp_bits, uvec2(113u)));
    half_bits = half_bits * normal_mask + subnormal * (1u - normal_mask);
    return uintBitsToFloat(half_bits.x | (half_bits.y << 16u));
}
void main() {
    ivec2 origin = ivec2(gl_FragCoord.xy) * 4;
    ivec2 size = textureSize(caster_depth_map, 0);
    float min_e = 10.0;
    float max_e = -10.0;
    float max_depth = 0.0;
    vec2 slope_min = vec2(1.0);
    vec2 slope_max = vec2(-1.0);
    bool border = false;
    for (int j = -1; j <= 4; ++j)
        for (int i = -1; i <= 4; ++i) {
            ivec2 texel = origin + ivec2(i, j);
            if (all(greaterThanEqual(texel, ivec2(0)))
                    && all(lessThan(texel, size))) {
                vec2 caster = vec2(
                    texelFetch(caster_depth_map, texel, 0).x, 0.0);
                vec2 slope = texelFetch(caster_slope_map, texel, 0).xy;
                if (shadow_parity >= 0.0) {
                    if ((caster.x > 0.5) != (shadow_parity > 0.5)) {
                        caster.x = 1.0;  // stale texel: no caster
                        slope = vec2(0.0);
                    } else if (shadow_parity > 0.5) {
                        caster.x = (1.0 - caster.x) * 2.0;
                        slope *= -2.0;
                    } else {
                        caster.x *= 2.0;
                        slope *= 2.0;
                    }
                }
                float e = caster.x - dot(slope, vec2(i, j));
                min_e = min(min_e, e);
                max_e = max(max_e, e);
                max_depth = max(max_depth, caster.x);
                slope_min = min(slope_min, slope);
                slope_max = max(slope_max, slope);
            } else {
                border = true;  // out-of-range taps always pass
            }
        }
    if (border)
        max_depth = 1.0;  // disables the fully-shadowed early-out
    // Widen before half packing so decoded bounds never shrink.
    max_e += abs(max_e) * 0.002 + 0.0002;
    max_depth = max_depth * 1.002 + 0.0002;
    slope_min -= abs(slope_min) * 0.004 + 0.000002;
    slope_max += abs(slope_max) * 0.004 + 0.000002;
    shadow_bounds = vec4(min_e,
        pack_half_pair(vec2(max_e, max_depth)),
        pack_half_pair(vec2(slope_min.x, slope_max.x) * 256.0),
        pack_half_pair(vec2(slope_min.y, slope_max.y) * 256.0));
}
"""


# MSAA resolve in a fragment shader instead of a blit: llvmpipe's
# glBlitFramebuffer resolve costs ~15 ms at 720p4x, the shader
# resolve ~7 ms less and fuses the vertical flip readback needs.
# Sample averaging matches the blit to within 1 LSB (byte samples
# averaged in float, rounded on write). ASHEN_SHADER_RESOLVE=0
# restores the blit; compile failure also falls back to it.
def _resolve_frag(samples):
    # Unrolled vec3 fetch+average (wave16): alpha is never read
    # back, so don't fetch/add/write a fourth channel per sample.
    fetches = "\n".join(
        f"    sum += texelFetch(ms_map, xy, {i}).rgb;"
        for i in range(samples))
    return f"""#version 400
uniform sampler2DMS ms_map;
uniform int height_px;
out vec4 resolved;
void main() {{
    ivec2 xy = ivec2(gl_FragCoord.x,
                     float(height_px) - 1.0 - floor(gl_FragCoord.y));
    vec3 sum = vec3(0.0);
{fetches}
    resolved = vec4(sum * {1.0 / samples!r}, 1.0);
}}
"""


def _uniforms(program, names):
    """Cache uniform objects: program[name] dict lookup per draw adds up."""
    found = {}
    for name in names:
        try:
            found[name] = program[name]
        except KeyError:
            pass  # older swapped-in program: uniform simply absent
    return found


# Last value written per uniform object (wave16): most frame
# uniforms (sun, viewport, shadow constants, texture units) are
# unchanged across frames, and moderngl's value setter is a direct
# glUniform call. Keyed by id with a strong ref to the uniform so
# ids cannot be recycled; a swapped-in program has fresh uniform
# objects and simply misses. Program uniform state persists in GL,
# so skipping an identical rewrite is exact.
_UNIFORM_LAST = {}


def _set(cache, name, value):
    uniform = cache.get(name)
    if uniform is not None:
        last = _UNIFORM_LAST.get(id(uniform))
        if last is None or last[0] is not uniform or last[1] != value:
            uniform.value = value
            if len(_UNIFORM_LAST) >= 1024:
                _UNIFORM_LAST.clear()
            _UNIFORM_LAST[id(uniform)] = (uniform, value)


def _write_matrix(uniform, value):
    if uniform is not None:
        data = np.asarray(value.T, dtype='f4').tobytes()
        last = _UNIFORM_LAST.get(id(uniform))
        if last is None or last[0] is not uniform or last[1] != data:
            uniform.write(data)
            if len(_UNIFORM_LAST) >= 1024:
                _UNIFORM_LAST.clear()
            _UNIFORM_LAST[id(uniform)] = (uniform, data)


# Core-owned uniform names per program (wave18). Anything else
# active on a program is a contrib uniform (multilight ml_*,
# IBL w16_*, volume w17_*, ...): core never writes it, so the
# whole-frame memo must snapshot its value itself or a toggle
# between frames would serve the stale frame. These tuples are
# also the _u_* cache lists in Renderer.__init__ -- one source.
_PLAIN_UNIFORMS = (
    "sun_matrix", "camera_matrix", "light_dir", "light_color",
    "horizon", "power", "ambient", "fog_density", "shadows_on",
    "shadow_map", "mirror_map", "mirror_enabled", "surface_time",
    "plane_z", "viewport_px", "caster_slope_map", "eye",
    "mirror_pass", "shadow_min_map", "shadow_earlyout",
    "caster_depth_map", "shadow_size_f", "shadow_unscale",
    "shadow_valid_range", "shadow_inv_size", "shadow_grad_u",
    "shadow_grad_v", "shadow_grad_w", "shadow_grad_k")
_SURFACE_UNIFORMS = _PLAIN_UNIFORMS + (
    "cam_right", "cam_up", "transmission_on",
    "albedo_map", "emissive_map", "normal_map", "ao_map",
    "alpha_map", "scene_map", "textured", "albedo_srgb",
    "has_emissive_map", "emissive_srgb", "has_normal_map",
    "has_ao_map", "has_alpha_map", "alpha_mode", "wrap_mode",
    "roughness_map", "metallic_map", "has_roughness_map",
    "has_metallic_map", "triplanar_on", "triplanar_scale",
    "triplanar_blend", "proc_on", "proc_kind", "proc_detail",
    "proc_scale", "proc_distortion", "proc_bump", "proc_offset",
    "proc_color_a", "proc_color_b", "proc_rough", "proc_metal")
_SKY_UNIFORMS = ("inverse_camera", "eye", "light_dir", "zenith",
                 "horizon", "sun_disc_on")
_KNOWN_SCENE_ATTRS = frozenset((
    "sun", "ambient", "fog", "horizon", "zenith", "reflection_z",
    "surface_time", "objects"))
_KNOWN_RENDERER_ATTRS = frozenset((
    "width", "height", "ctx", "surface", "depth", "sky", "plain",
    "plain_nomirror", "minpass", "background", "shadow",
    "caster_depth", "caster_slope", "shadow_target", "resolved",
    "target", "fallback_texture", "mirror_target", "scene_target",
    "shadow_min", "shadow_min_target", "mirror_texture",
    "scene_texture", "pixel_compat"))


def _freeze_key(value):
    """Hashable snapshot of a contrib toggle value for the memo key.

    Primitives/containers/arrays snapshot by value; anything else
    keys by identity (the object itself, pinned by the key)."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value).__name__, value)
    if isinstance(value, (tuple, list)):
        return ("seq", tuple(_freeze_key(v) for v in value))
    if isinstance(value, dict):
        return ("dict", tuple(sorted(
            ((_freeze_key(k), _freeze_key(v))
             for k, v in value.items()), key=repr)))
    if isinstance(value, (set, frozenset)):
        return ("set", frozenset(_freeze_key(v) for v in value))
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, value.dtype.str,
                np.ascontiguousarray(value).tobytes())
    return ("obj", value)


def _extra_uniform_state(program, known, cache):
    """((name, raw bytes), ...) for non-core uniforms on ``program``.

    Stock programs have none: the cached empty tuple costs one dict
    lookup per frame and no GL reads. Returns None when the program
    cannot be introspected/read -- the caller then bypasses the
    frame memo rather than risk serving a stale contrib frame.
    Sampler uniforms snapshot their texture unit; rebinding a
    different texture to the same unit in place is not detected
    (same documented limit as in-place mesh array edits)."""
    if program is None:
        return ()
    entry = cache.get(id(program))
    if entry is None or entry[0] is not program:
        members = getattr(program, "_members", None)
        if not isinstance(members, dict):
            return None
        known_set = frozenset(known)
        # _members also holds vertex Attributes; uniforms only.
        extras = tuple((name, members[name]) for name in sorted(members)
                       if name not in known_set
                       and isinstance(members[name], gl.Uniform))
        if len(cache) >= 16:
            cache.clear()
        entry = cache[id(program)] = (program, extras)
    try:
        return tuple((name, uniform.read())
                     for name, uniform in entry[1])
    except Exception:
        return None


def _col_bounds(array):
    """Per-column (min, max). NumPy's axis=0 reduction over a
    tall Nx2/Nx3 array is pathologically slow here (wave17:
    4.6 ms for 34,560x2, 1.2 ms for 18,444x3) while per-column
    reductions over the same data take ~0.05-0.09 ms and return
    bit-identical values."""
    cols = [array[:, i] for i in range(array.shape[1])]
    return (np.array([c.min() for c in cols]),
            np.array([c.max() for c in cols]))


def _sun_matrix(positions, direction, low=None, high=None):
    if positions is None:
        return np.eye(4)
    if low is None:
        low, high = _col_bounds(np.asarray(positions))
    centre = (low+high)/2
    span = max(float(np.linalg.norm(high-low)),1.0)
    view = view_matrix(centre+direction*(span+1),centre)
    corners = np.array(list(product(*zip(low,high))))
    light_space = corners @ view[:3,:3].T + view[:3,3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = max(.12,span*.025)
    lower -= pad
    upper += pad
    proj = np.eye(4)
    proj[0,0],proj[1,1],proj[2,2] = np.array([2.,2.,-2.])/(upper-lower)
    proj[:3,3] = -(upper+lower)/(upper-lower)*np.array([1,1,-1])
    return proj @ view


def _unit_compat(value, name):
    """Upstream unit(): np.linalg.norm, not the fork's math.sqrt form
    (the two can differ by 1 ulp, which can flip a shadow texel)."""
    result = vector(value, name)
    length = np.linalg.norm(result)
    if length < 1e-9:
        raise ValueError(f"{name} must have nonzero length")
    return result / length


def _view_matrix_compat(eye, target):
    """Upstream view_matrix verbatim (np.cross / axes @ eye); the
    fork's pure-math form can differ by ulps in the sun matrix."""
    eye = vector(eye, "eye")
    ahead = _unit_compat(vector(target, "target") - eye, "view direction")
    up = (0, 1, 0) if abs(ahead[2]) > 0.999 else (0, 0, 1)
    right = _unit_compat(np.cross(ahead, up), "camera right")
    axes = np.array([right, np.cross(right, ahead), -ahead])
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = axes, -axes @ eye
    return result


def _sun_matrix_compat(positions, direction):
    """Upstream _sun_matrix verbatim for pixel_compat renders."""
    if positions is None:
        return np.eye(4)
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre = (low + high) / 2
    span = max(float(np.linalg.norm(high - low)), 1.0)
    view = _view_matrix_compat(centre + direction * (span + 1), centre)
    corners = np.array(list(product(*zip(low, high))))
    light_space = corners @ view[:3, :3].T + view[:3, 3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = max(.12, span * .025)
    lower -= pad
    upper += pad
    proj = np.eye(4)
    proj[0, 0], proj[1, 1], proj[2, 2] = \
        np.array([2., 2., -2.]) / (upper - lower)
    proj[:3, 3] = -(upper + lower) / (upper - lower) * np.array([1, 1, -1])
    return proj @ view


def _parity_matrix(light, parity):
    """Sun matrix with depth remapped to a parity half-range.

    Even frames store caster depth d/2 in [0, .5] (depth func LESS),
    odd frames store 1-d/2 in [.5, 1] (GREATER). Stale texels from
    the previous frame sit in the opposite half and always lose the
    depth test, so the 1536^2 shadow colour+depth clear (28 MB of
    writes) is only needed once. Visibility/minpass unscale depths
    and treat wrong-half texels as no-caster. ASHEN_SHADOW_PARITY=0
    restores clear-every-draw full-range depths.
    """
    result = light.copy()
    if parity:
        result[2] = -result[2] * 0.5
        result[2, 3] += 0.5
    else:
        result[2] = result[2] * 0.5
        result[2, 3] -= 0.5
    return result


class Renderer:
    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4,
                 pixel_compat=False):
        """Offscreen renderer.

        ``pixel_compat=True`` (default off) renders pixel-identically
        to upstream Ashen (git HEAD) for upstream-expressible scenes:
        exact pow tonemap/shine/rim, upstream grain hash, 3x3 box PCF
        with derivative receiver gradient, exact sky, blit MSAA
        resolve into RGBA targets, full-range shadow depths, scene
        draw order, and no early-out / plain fastpath / depth prepass
        / backface culling / Rust packing / frame, geometry, GPU,
        shadow, light or uniform caches. Fork-only material features
        (maps, emissive, AO, alpha modes, transmission, procedural)
        are ignored in this mode, exactly as upstream ignores them.
        It is slower than the default path; set it at construction
        (shaders and targets are built for it). ASHEN_* speed toggles
        do not override it. A contrib-swapped surface/sky program
        voids the guarantee.
        """
        if not all(isinstance(x,int) and x>0 for x in (width,height,shadow_size)) or samples not in (1,2,4):
            raise ValueError("positive integer dimensions and samples of 1, 2 or 4 required")
        self.width, self.height = width, height
        self.pixel_compat = bool(pixel_compat)
        self._resources = ExitStack()
        try:
            self.ctx = self._keep(gl.create_standalone_context(require=330))
            ctx = self.ctx
            if max(width,height,shadow_size) > ctx.info["GL_MAX_TEXTURE_SIZE"] or samples > ctx.max_samples and samples != 1:
                raise ValueError("target exceeds device limits; reduce dimensions, samples or shadow size")
            shaders = files("ashen_core").joinpath("shaders")
            # Early-out bounds are opt-in (wave15: net-negative on
            # llvmpipe, +4 ms courtyard, neutral elsewhere).
            self._earlyout = not self.pixel_compat and os.environ.get(
                "ASHEN_SHADOW_EARLYOUT", "0") == "1"
            self._old_mesa = not self.pixel_compat and _old_mesa(ctx.info)
            def program(stem, defines=()):
                vertex = shaders.joinpath(stem + '.vert').read_text()
                frag = shaders.joinpath(stem + '.frag').read_text()
                head, sep, body = frag.partition("#version 330\n")
                vhead, vsep, vbody = vertex.partition("#version 330\n")
                extra = "".join(f"#define {d}\n" for d in defines)
                if self.pixel_compat:
                    extra += "#define ASHEN_PIXEL_COMPAT\n"
                if self._earlyout:
                    extra += "#define ASHEN_EARLYOUT\n"
                if self.pixel_compat or os.environ.get(
                        "ASHEN_SHADOW_PARITY", "0") != "1":
                    extra += "#define ASHEN_FULL_RANGE\n"
                if os.environ.get("ASHEN_LIT_FASTPATH", "1") == "0":
                    extra += "#define ASHEN_NO_LIT_FASTPATH\n"
                if self._old_mesa:
                    extra += "#define ASHEN_SHADOW_TOLERANCE 0.002\n"
                vertex = vhead + vsep + extra + vbody
                if self.pixel_compat:
                    # Upstream is GLSL 330; a 400 program can codegen
                    # differently and break bit-exactness.
                    return self._keep(ctx.program(
                        vertex_shader=vertex,
                        fragment_shader=head + sep + extra + body))
                # Gather visibility needs GLSL 400; fall back to
                # the 330 loop form where that fails to compile.
                try:
                    return self._keep(ctx.program(
                        vertex_shader=vertex,
                        fragment_shader=head + "#version 400\n"
                        + "#define ASHEN_GATHER\n" + extra + body))
                except Exception:
                    return self._keep(ctx.program(
                        vertex_shader=vertex,
                        fragment_shader=head + sep + extra + body))
            # Wave31 A20-2 RAM: surface/plain_nomirror compile lazily
            # (Renderer.__getattr__), like plain/minpass/prepass.  An
            # all-plain scene draws only plain_nomirror and never
            # pays the surface program; an all-textured/transparent
            # or pixel_compat scene draws only surface.  Accessing
            # renderer.surface still compiles+returns the stock
            # program, and assigning one still wins (contrib swap).
            if self.pixel_compat:
                self.depth = program('depth')
                self.sky = program('sky')
            else:
                self.depth = self._keep(ctx.program(
                    vertex_shader=shaders.joinpath('depth.vert').read_text(),
                    fragment_shader=shaders.joinpath('depth.frag').read_text()))
                self.sky = self._keep(ctx.program(
                    vertex_shader=shaders.joinpath('sky.vert').read_text(),
                    fragment_shader=shaders.joinpath('sky.frag').read_text()))
            # Wave27 RAM: plain (mirror variant), minpass and the
            # depth-prepass programs compile lazily on first access
            # (Renderer.__getattr__) -- a scene with no reflection
            # plane, no early-out and no depth prepass never pays
            # their ~1 MiB-each llvmpipe program cost.  Contrib code
            # assigning renderer.plain etc. still wins: __getattr__
            # only fires when the attribute is absent.
            self._make_program = program
            self._shaders = shaders
            # No-mirror plain variant: without the mirror discard,
            # llvmpipe/GPUs can depth-test before shading (early-z),
            # so occluded fragments skip the surface shader. Used
            # whenever the scene has no reflection plane.
            # plain_nomirror: lazy too (see above); _gpu_geometry
            # compiles it only for a frame with plain groups drawn
            # without a reflection plane.
            # Shader MSAA resolve (see _RESOLVE_FRAG); None = blit.
            self._resolve = None
            self._resolve_vao = None
            self._u_resolve = {}
            if samples > 1 and not self.pixel_compat and os.environ.get(
                    "ASHEN_SHADER_RESOLVE", "1") != "0":
                try:
                    self._resolve = self._keep(ctx.program(
                        vertex_shader=_MINPASS_VERT,
                        fragment_shader=_resolve_frag(samples)))
                    self._resolve_vao = self._keep(
                        ctx.vertex_array(self._resolve, []))
                    self._u_resolve = _uniforms(
                        self._resolve, ("ms_map", "height_px"))
                except Exception:
                    self._resolve = None
            self.shadow_min = None
            self.shadow_min_target = None
            self._shadow_min_valid = False
            self._shadow_hit_streak = 0
            # Depth-prepass programs: lazy (see above).  Same vertex
            # shaders as surface/plain: gl_Position (hence depth)
            # must match bit for bit for the EQUAL depth test.
            # _u_surface/_u_plain_nomirror: lazy with their programs.
            self._u_sky = _uniforms(self.sky, _SKY_UNIFORMS)
            self._u_depth = _uniforms(self.depth, ("sun_matrix",))
            self.background = self._keep(ctx.vertex_array(self.sky, []))
            self.shadow = self._keep(ctx.depth_texture((shadow_size,shadow_size)))
            self.shadow.compare_func = ''
            self.shadow.filter = gl.NEAREST,gl.NEAREST
            self.shadow.repeat_x = self.shadow.repeat_y = False
            # Per-texel caster slope of the triangle that won the
            # depth test (RG16F, 4 bytes/texel).  Wave27 RAM: the
            # caster depth itself is read back from the shadow
            # depth texture (caster_depth aliases it, compare off)
            # instead of a duplicate R32F target -- 4 MiB saved at
            # shadow 1024, 9 MiB at the 1536 default.  Depth24
            # quantization (~6e-8) is far below the 2e-6 shadow
            # tolerance; hero pixel hash is unchanged (wave27 proof).
            self.caster_depth = self.shadow
            self.caster_slope = self._keep(ctx.texture(
                (shadow_size, shadow_size), 2, dtype="f2"))
            self.caster_slope.filter = gl.NEAREST, gl.NEAREST
            self.caster_slope.repeat_x = self.caster_slope.repeat_y = False
            self.shadow_target = self._keep(ctx.framebuffer(
                [self.caster_slope], self.shadow))
            # RGB targets: alpha is never read back, and RGB readback
            # avoids a per-pixel RGBA->RGB conversion in glReadPixels.
            # pixel_compat uses upstream's RGBA targets + blit resolve.
            components = 4 if self.pixel_compat else 3
            self.resolved = self._keep(ctx.simple_framebuffer(
                (width, height), components=components))
            if samples == 1:
                self.target = self.resolved
                self._ms_texture = None
            elif self._resolve is not None:
                # Multisample texture so the resolve shader can
                # texelFetch individual samples.
                self._ms_texture = self._keep(
                    ctx.texture((width, height), 3, samples=samples))
                ms_depth = self._keep(
                    ctx.depth_renderbuffer((width, height), samples=samples))
                self.target = self._keep(
                    ctx.framebuffer([self._ms_texture], ms_depth))
            else:
                self._ms_texture = None
                self.target = self._keep(ctx.simple_framebuffer(
                    (width, height), components=components, samples=samples))
            self.fallback_texture = self._keep(ctx.texture((1,1),3,bytes(3)))
            self.mirror_target = None
            self.scene_target = None
            self._texture_cache = {}
            self._texture_content_cache = {}
            self._geometry_cache = {}
            # Persistent GPU buffers/VAOs keyed by the packed-geometry
            # result identity (geometry cache hit => same arrays =>
            # zero re-upload). Changed geometry with the same shapes
            # reuses the allocations and only rewrites the data.
            # ASHEN_GPU_CACHE=0 restores create/upload/release per frame.
            self._gpu_cache = {}       # id(result) -> entry
            self._gpu_clock = 0
            # Static shadow map + sun matrix: reused while casters and
            # sun direction are unchanged (camera-only animation).
            # ASHEN_SHADOW_CACHE=0 redraws every frame.
            self._shadow_key = None
            self._shadow_refs = None
            self._shadow_content_key = None
            self._shadow_bounds = None  # last caster texel bounds
            self._shadow_parity = 0
            self._shadow_parity_mode = False
            self._shadow_initialized = False
            self._prev_casters = None
            self._prev_light = None
            self._prev_full_range = False
            self._animated_shadow = False
            self._light_cache = {}
            # Whole-frame memo (wave17): identical scene content +
            # camera + scene parameters return a copy of the last
            # frame. ASHEN_FRAME_CACHE=0 disables.  Wave27 RAM: no
            # stored copy (2.7 MiB at 720p) -- a weakref to the
            # returned image plus its hash; a hit copies from the
            # caller's still-live image after verifying it was not
            # mutated, otherwise it simply re-renders.
            self._frame_key = None
            self._frame_image = None  # compat: external code clears it
            self._frame_ref = None
            self._frame_hash = None
            # Stock surface program identity (wave18): a swapped-in
            # contrib surface (IBL/lights/volume) must bypass the
            # plain fastpath, whose shader has none of its uniforms.
            # None until the stock surface first compiles (lazy);
            # a surface assigned before that is a contrib swap.
            self._stock_surface = None
            self._extra_uniform_cache = {}
            self._stats = {"gpu_hits": 0, "gpu_uploads": 0,
                           "gpu_reallocs": 0, "shadow_hits": 0,
                           "shadow_draws": 0, "prepass_draws": 0,
                           "plain_draws": 0, "shadow_min_builds": 0,
                           "shadow_region_draws": 0, "frames": 0,
                           "frame_hits": 0}
        except BaseException:
            self.close()
            raise

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def __getattr__(self, name):
        # Lazy programs (wave27 RAM): compile + cache on first access.
        make = self.__dict__.get("_make_program")
        shaders = self.__dict__.get("_shaders")
        ctx = self.__dict__.get("ctx")
        if make is None or ctx is None:
            raise AttributeError(name)
        if name == "surface":
            value = make('surface')
            self.__dict__["_stock_surface"] = value
        elif name == "plain_nomirror":
            value = make('plain', ("ASHEN_NO_MIRROR",))
        elif name == "_u_surface":
            value = _uniforms(self.surface, _SURFACE_UNIFORMS)
        elif name == "_u_plain_nomirror":
            value = _uniforms(self.plain_nomirror, _PLAIN_UNIFORMS)
        elif name == "plain":
            value = make('plain')
        elif name == "minpass":
            value = self._keep(ctx.program(
                vertex_shader=_MINPASS_VERT, fragment_shader=_MINPASS_FRAG))
        elif name == "_minpass_vao":
            value = self._keep(ctx.vertex_array(self.minpass, []))
        elif name == "_u_minpass":
            value = _uniforms(self.minpass, ("caster_depth_map",
                              "caster_slope_map", "shadow_parity"))
        elif name == "_u_plain":
            value = _uniforms(self.plain, _PLAIN_UNIFORMS)
        elif name == "prepass":
            value = self._keep(ctx.program(
                vertex_shader=shaders.joinpath('surface.vert').read_text(),
                fragment_shader=_PREPASS_FRAG))
        elif name == "prepass_plain":
            value = self._keep(ctx.program(
                vertex_shader=shaders.joinpath('plain.vert').read_text(),
                fragment_shader=_PREPASS_FRAG))
        elif name == "_u_prepass":
            value = _uniforms(self.prepass, ("camera_matrix",))
        elif name == "_u_prepass_plain":
            value = _uniforms(self.prepass_plain, ("camera_matrix",))
        else:
            raise AttributeError(name)
        self.__dict__[name] = value
        if name in ("surface", "plain_nomirror", "plain", "prepass",
                    "prepass_plain", "minpass"):
            # Stock identity for the frame-memo key: uncompiled and
            # compiled-stock are the same logical state, so a lazy
            # compile between frames must not bust the memo.
            self.__dict__.setdefault("_stock_programs", {})[name] = value
        return value

    @property
    def stats(self):
        """Per-renderer cache/pass counters (proof, not estimates)."""
        return dict(getattr(self, "_stats", {}))

    def _release_gpu_entry(self, entry):
        for vao in entry["vaos"]:
            vao.release()
        for buf in entry["buffers"]:
            buf.release()
        entry["vaos"], entry["buffers"] = [], []

    def close(self):
        for entry in getattr(self, "_gpu_cache", {}).values():
            self._release_gpu_entry(entry)
        if hasattr(self, "_gpu_cache"):
            self._gpu_cache.clear()
        self._resources.close()
        cache = getattr(self, "_geometry_cache", None)
        if cache is not None:
            cache.clear()
        if hasattr(self, "_light_cache"):
            self._light_cache.clear()
        self._frame_key = self._frame_image = None
        self._frame_ref = self._frame_hash = None
        if hasattr(self, "_extra_uniform_cache"):
            self._extra_uniform_cache.clear()
        self._shadow_key = self._shadow_refs = None
        self._shadow_content_key = None
        self._shadow_bounds = None
        self._shadow_initialized = False
        self._prev_casters = None
        self._prev_light = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def device(self):
        return {key:self.ctx.info[key] for key in ("GL_VENDOR","GL_RENDERER","GL_VERSION","GL_MAX_TEXTURE_SIZE","GL_MAX_SAMPLES")}

    def _gl_texture(self, texture):
        """Upload (once per Texture object) and return the GL texture.

        Image rows are top-first in the API, bottom-first in GL, so flip.
        Uploaded RGBA: grey expands to RGB, missing alpha becomes 255,
        a real 4th channel is material alpha for mask/blend materials.
        """
        cached = self._texture_cache.get(id(texture))
        if cached is not None and cached[0] is texture:
            return cached[1]
        # Rebuilt identical texture: reuse the GL upload by content.
        content_key = _texture_key(
            texture, self._geometry_cache.setdefault("texture_keys", {}))
        cached = self._texture_content_cache.get(content_key)
        if cached is not None:
            self._texture_cache[id(texture)] = (texture, cached)
            return cached
        if max(texture.width, texture.height) > self.ctx.info["GL_MAX_TEXTURE_SIZE"]:
            raise ValueError("texture exceeds device limits; reduce its size")
        pixels = np.frombuffer(texture.data, dtype='u1').reshape(
            texture.height, texture.width, texture.channels)[::-1]
        if texture.channels == 1:
            pixels = np.repeat(pixels, 3, axis=2)
        if texture.channels != 4:
            pixels = np.dstack((pixels, np.full(pixels.shape[:2], 255, dtype='u1')))
        gl_texture = self._keep(self.ctx.texture(
            (texture.width, texture.height), 4,
            np.ascontiguousarray(pixels).tobytes()))
        wrap_u, wrap_v = texture.wrap_modes
        gl_texture.repeat_x = wrap_u != "clamp"
        gl_texture.repeat_y = wrap_v != "clamp"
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
        self._texture_content_cache[content_key] = gl_texture
        return gl_texture

    @staticmethod
    def _plain_flags(opaque):
        """Per opaque group: slim plain program is pixel-identical.

        Plain = opaque, no maps, occlusion 1 everywhere, and emissive
        radiance zero (emissive colour or strength zero). Scanned
        once per packed result and cached in the GPU entry.
        """
        flags = []
        for maps, mode, v, *rest in opaque:
            plain = mode in ("opaque", "opaque_ds") \
                and all(m is None for m in maps) \
                and (not rest or rest[0][3] is None) \
                and not (v[:, 29] != 1.0).any() \
                and (not v[:, 15:18].any() or not v[:, 20].any())
            flags.append(bool(plain))
        return flags

    def _build_shadow_min(self):
        """Precompute 3x3 min caster depth for the early-out."""
        ctx = self.ctx
        if self.shadow_min is None:
            size = tuple(max(1, (s + 3) // 4) for s in self.shadow.size)
            self.shadow_min = self._keep(ctx.texture(size, 4, dtype="f4"))
            self.shadow_min.filter = gl.NEAREST, gl.NEAREST
            self.shadow_min.repeat_x = self.shadow_min.repeat_y = False
            self.shadow_min_target = self._keep(
                ctx.framebuffer([self.shadow_min]))
        target = self.shadow_min_target
        target.depth_mask = False
        target.color_mask = (True, True, True, True)
        target.use()
        ctx.disable(gl.DEPTH_TEST)
        ctx.disable(gl.BLEND)
        self.caster_depth.use(2)
        self.caster_slope.use(10)
        _set(self._u_minpass, "caster_depth_map", 2)
        _set(self._u_minpass, "caster_slope_map", 10)
        _set(self._u_minpass, "shadow_parity",
             float(self._shadow_parity)
             if self._shadow_parity_mode else -1.0)
        self._minpass_vao.render(vertices=3)
        self._shadow_min_valid = True
        self._stats["shadow_min_builds"] += 1

    def _desired_plain_flags(self, result, opaque):
        """Plain-fastpath flags for this frame (wave18).

        Precedence: an instance ``_plain_flags`` override (the
        contrib multilight contract) wins over the geometry
        cache's material-derived flags -- wave17 preferred the
        cache, silently bypassing the override. A swapped-in
        (non-stock) surface program also forces plain off: the
        plain shader has none of the contrib IBL/light/volume
        uniforms, so plain groups would ignore them. Stock
        surface, no override: material flags, pixel-identical
        to wave17."""
        if getattr(self, "pixel_compat", False):
            return [False] * len(opaque)
        override = self.__dict__.get("_plain_flags")
        if override is not None:
            return [bool(flag) for flag in override(opaque)]
        # Lazy surface: absent = stock not compiled yet (plain ok);
        # present but not the stock program = contrib swap.
        surface = self.__dict__.get("surface")
        if surface is not None and surface is not self.__dict__.get(
                "_stock_surface"):
            return [False] * len(opaque)
        cached_plain = self._geometry_cache.get("plain")
        if cached_plain is not None and cached_plain[0] is result \
                and len(cached_plain[1]) == len(opaque):
            return list(cached_plain[1])
        return self._plain_flags(opaque)

    def _contrib_frame_state(self, scene):
        """Pixel-affecting state outside scene/camera/sun (wave18).

        Program identities (contrib swaps surface/sky), every
        non-core uniform value on those programs (ml_*/w16_*/
        w17_* IBL/light/volume toggles), the plain override, and
        extra attributes contrib attached to scene/renderer.
        None = a program cannot be introspected; bypass memo."""
        cache = self.__dict__.setdefault("_extra_uniform_cache", {})
        # Lazy programs read via __dict__: introspecting state must
        # not compile them (wave27/31 RAM).  Uncompiled-stock and
        # compiled-stock map to one stable token (wave31: a lazy
        # compile between frames is not a state change and must
        # not bust the frame memo); a swapped-in program keeps its
        # identity, and extra-uniform values are keyed either way.
        d = self.__dict__
        stock = d.get("_stock_programs", {})
        lazy_names = ("surface", "plain", "plain_nomirror",
                      "prepass", "prepass_plain", "minpass")
        def token(name):
            program = d.get(name)
            if program is None or stock.get(name) is program:
                return ("stock", name)
            return program
        programs = (d.get("surface"), self.sky, d.get("plain"),
                    d.get("plain_nomirror"), self.depth, d.get("prepass"),
                    d.get("prepass_plain"), d.get("minpass"),
                    getattr(self, "_resolve", None))
        program_keys = (token("surface"), self.sky, token("plain"),
                        token("plain_nomirror"), self.depth,
                        token("prepass"), token("prepass_plain"),
                        token("minpass"),
                        getattr(self, "_resolve", None))
        known = (_SURFACE_UNIFORMS, _SKY_UNIFORMS, _PLAIN_UNIFORMS,
                 _PLAIN_UNIFORMS, ("sun_matrix",),
                 ("camera_matrix", "sun_matrix", "shadow_grad_u",
                  "shadow_grad_v", "shadow_grad_w", "shadow_grad_k"),
                 ("camera_matrix", "sun_matrix", "shadow_grad_u",
                  "shadow_grad_v", "shadow_grad_w", "shadow_grad_k"),
                 ("caster_depth_map", "caster_slope_map",
                  "shadow_parity"),
                 ("ms_map", "height_px"))
        extras = []
        for program, names in zip(programs, known):
            if program is None:  # lazy stock, not compiled: no extras
                extras.append(())
                continue
            state = _extra_uniform_state(program, names, cache)
            if state is None:
                return None
            extras.append(state)
        scene_extra = tuple(sorted(
            ((name, _freeze_key(value))
             for name, value in vars(scene).items()
             if name not in _KNOWN_SCENE_ATTRS), key=lambda kv: kv[0]))
        renderer_extra = tuple(sorted(
            ((name, _freeze_key(value))
             for name, value in vars(self).items()
             if not name.startswith("_")
             and name not in _KNOWN_RENDERER_ATTRS),
            key=lambda kv: kv[0]))
        return (program_keys, self.background,
                "_plain_flags" in self.__dict__, tuple(extras),
                scene_extra, renderer_extra)

    def _gpu_geometry(self, result, opaque, transparent, casters,
                      need_plain=False, need_prepass=False):
        """Persistent buffers/VAOs for one packed-geometry result.

        Hit (same result object from the geometry cache): zero upload,
        zero allocation. Miss with the same shapes as a cached entry:
        reuse its buffers/VAOs, rewrite only the data (no tobytes()
        copy; moderngl accepts the ndarray directly). Otherwise
        allocate. Cache holds at most 2 entries / 128 MiB, LRU-evicted
        (wave27 RAM bound; a render sequence reuses one entry).
        Returns (entry, cached_bool).
        """
        self._gpu_clock += 1
        use_cache = not getattr(self, "pixel_compat", False) \
            and os.environ.get("ASHEN_GPU_CACHE", "1") != "0"
        # VAOs are bound to the programs current at build time and
        # plain groups get a compact buffer with no surface VAO:
        # a hit/reuse is only valid for the same programs and the
        # same plain flags (wave18; a contrib install/restore or
        # plain override toggle must rebuild, not draw stale VAOs).
        plain_flags = self._desired_plain_flags(result, opaque)
        # Compile lazy variants only when this frame needs them
        # (reflection -> plain mirror program; depth prepass opt-in;
        # surface only for non-plain/transparent groups;
        # plain_nomirror only for plain groups without reflection).
        if need_plain:
            _ = self.plain
        if need_prepass:
            _ = self.prepass, self.prepass_plain
        if transparent or not all(plain_flags):
            _ = self.surface
        if any(plain_flags) and not need_plain:
            _ = self.plain_nomirror
        d = self.__dict__
        programs = (d.get("surface"), d.get("plain"),
                    d.get("plain_nomirror"),
                    d.get("prepass"), d.get("prepass_plain"), self.depth)
        if use_cache:
            entry = self._gpu_cache.get(id(result))
            if entry is not None and entry["refs"] is result \
                    and entry["plain"] == plain_flags \
                    and entry.get("programs") == programs:
                entry["used"] = self._gpu_clock
                self._stats["gpu_hits"] += 1
                return entry, True
        signature = (tuple(len(v) for _, _, v, *_ in opaque),
                     tuple(len(v) for _, _, v, *_ in transparent),
                     0 if casters is None else len(casters),
                     tuple(plain_flags))
        if use_cache:
            # Allocation reuse: same shapes, new data.
            for key, entry in list(self._gpu_cache.items()):
                if entry["signature"] == signature \
                        and entry.get("programs") == programs:
                    arrays = [np.ascontiguousarray(v[:, :13])
                              if plain else v
                              for (_, _, v, *_), plain
                              in zip(opaque, plain_flags)] \
                        + [v for _, _, v, *_ in transparent] \
                        + ([] if casters is None else [casters])
                    for buf, array in zip(entry["buffers"], arrays):
                        buf.write(array)
                    del self._gpu_cache[key]
                    replaced = self._gpu_cache.get(id(result))
                    if replaced is not None and replaced is not entry:
                        self._release_gpu_entry(replaced)
                    entry["refs"] = result
                    entry["plain"] = plain_flags
                    entry["used"] = self._gpu_clock
                    self._gpu_cache[id(result)] = entry
                    self._stats["gpu_uploads"] += 1
                    return entry, True
        ctx = self.ctx
        buffers, vaos = [], []
        def make_buffer(array):
            buf = ctx.buffer(array)
            buffers.append(buf)
            return buf
        opaque_vaos, prepass_vaos, plain_vaos = [], [], []
        plain_nomirror_vaos = []
        for (_, _, vertices, *_), is_plain in zip(opaque, plain_flags):
            fmt = _PLAIN_FORMAT if is_plain else _PLAIN_FORMAT + " 68x"
            if is_plain:
                # Compact 52-byte stride (vs 120): less upload and
                # vertex fetch; plain groups never draw via surface.
                buf = make_buffer(np.ascontiguousarray(vertices[:, :13]))
                # Reflection frames draw plain groups through the
                # mirror plain program; do not compile plain_nomirror
                # just to build a VAO they will not use (programs
                # identity change rebuilds the entry if a later
                # non-reflection frame needs it).
                plain_nomirror = (
                    _vertex_array(ctx, self.__dict__["plain_nomirror"],
                                  buf, fmt, _PLAIN_ATTRS)
                    if "plain_nomirror" in self.__dict__ else None)
                vao = plain_nomirror
            else:
                buf = make_buffer(vertices)
                vao = ctx.vertex_array(
                    self.surface, [(buf, _VERTEX_FORMAT, *_VERTEX_ATTRS)])
                # Plain-nomirror VAO only when that program is
                # compiled (a plain group this frame); non-plain
                # groups never draw through it.  If a later frame
                # needs it, the programs identity changes and the
                # cached entry rebuilds.
                plain_nomirror = (
                    _vertex_array(ctx, self.__dict__["plain_nomirror"],
                                  buf, fmt, _PLAIN_ATTRS)
                    if "plain_nomirror" in self.__dict__ else None)
            # Variant VAOs only for compiled/needed lazy programs;
            # None placeholders are never drawn (reflection/prepass
            # frames compile the program first, changing the
            # programs identity so cached entries rebuild).
            plain = (_vertex_array(ctx, self.plain, buf, fmt, _PLAIN_ATTRS)
                     if "plain" in self.__dict__ else None)
            pre_prog = (self.__dict__.get("prepass_plain") if is_plain
                        else self.__dict__.get("prepass"))
            pre = (_vertex_array(
                       ctx, pre_prog, buf,
                       fmt if is_plain else _VERTEX_FORMAT,
                       _PLAIN_ATTRS if is_plain else _VERTEX_ATTRS)
                   if pre_prog is not None else None)
            opaque_vaos.append(vao)
            prepass_vaos.append(pre)
            plain_vaos.append(plain)
            plain_nomirror_vaos.append(plain_nomirror)
            vaos.extend(v for v in (vao, pre, plain, plain_nomirror)
                        if v is not None)
        transparent_vaos = []
        for _, _, vertices, *_ in transparent:
            buf = make_buffer(vertices)
            vao = ctx.vertex_array(
                self.surface, [(buf, _VERTEX_FORMAT, *_VERTEX_ATTRS)])
            transparent_vaos.append(vao)
            vaos.append(vao)
        caster_vao = None
        if casters is not None:
            buf = make_buffer(casters)
            caster_vao = ctx.vertex_array(self.depth, [(buf, "3f", "point")])
            vaos.append(caster_vao)
        entry = {"signature": signature, "refs": result,
                 "buffers": buffers, "vaos": vaos,
                 "opaque_vaos": opaque_vaos, "prepass_vaos": prepass_vaos,
                 "plain_vaos": plain_vaos,
                 "plain_nomirror_vaos": plain_nomirror_vaos,
                 "plain": plain_flags, "programs": programs,
                 "transparent_vaos": transparent_vaos,
                 "caster_vao": caster_vao,
                 "nbytes": sum(buf.size for buf in buffers),
                 "used": self._gpu_clock}
        self._stats["gpu_uploads"] += 1
        self._stats["gpu_reallocs"] += 1
        if not use_cache:
            return entry, False
        replaced = self._gpu_cache.get(id(result))
        if replaced is not None and replaced is not entry:
            self._release_gpu_entry(replaced)
        self._gpu_cache[id(result)] = entry
        while len(self._gpu_cache) > 2 or \
                sum(e["nbytes"] for e in self._gpu_cache.values()) > 128 << 20:
            oldest = min((e for e in self._gpu_cache.values()
                          if e is not entry),
                         key=lambda e: e["used"], default=None)
            if oldest is None:
                break
            for key, e in list(self._gpu_cache.items()):
                if e is oldest:
                    del self._gpu_cache[key]
            self._release_gpu_entry(oldest)
        return entry, True

    def _light_matrix(self, casters, direction):
        """Sun matrix, cached: min/max over all casters is per-frame CPU
        work that only depends on casters + sun direction. The caster
        AABB is cached alongside for the shadow scissor bounds."""
        if casters is None:
            self._caster_aabb = None
            return _sun_matrix(None, direction)
        key = (id(casters), direction.tobytes())
        hit = self._light_cache.get(key)
        if hit is not None and hit[0] is casters:
            self._caster_aabb = hit[2]
            return hit[1]
        low, high = _col_bounds(np.asarray(casters))
        # Snap the AABB outward to a span/32 grid: animated casters
        # then keep an identical sun matrix across frames (enabling
        # region shadow redraw) instead of rescaling the shadow map
        # every frame. Texel size grows by ~3% on average.
        if getattr(self, "_animated_shadow", False):
            grid = max(float(np.linalg.norm(high - low)), 1.0) / 32.0
            low = np.floor(low / grid) * grid
            high = np.ceil(high / grid) * grid
        light = _sun_matrix(casters, direction, low, high)
        if len(self._light_cache) >= 2:  # wave31: bound caster pins
            self._light_cache.clear()
        self._light_cache[key] = (casters, light, (low, high))
        self._caster_aabb = (low, high)
        return light

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        """Return top-down RGB8.

        Unchanged geometry reuses persistent GPU buffers/VAOs and the
        shadow map (camera-only animation uploads and redraws
        nothing static); changed geometry rewrites reused allocations.
        """
        if not (math.isfinite(scene.ambient) and math.isfinite(scene.fog)) or min(scene.ambient,scene.fog)<0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon, zenith = vector(scene.horizon,"horizon"), vector(scene.zenith,"zenith")
        vp = camera.matrix(self.width/self.height)
        compat = getattr(self, "pixel_compat", False)
        if compat:
            # No uniform-value cache in compat measure mode either.
            _UNIFORM_LAST.clear()
        direction = (_unit_compat(scene.sun.direction, "sun direction")
                     if compat else unit(scene.sun.direction, "sun direction"))
        # Whole-frame memo (wave17): when scene content (the same
        # content key the geometry cache uses), camera, sun and
        # every scene parameter are identical to the last frame,
        # the deterministic render is identical too -- return a
        # copy instead of re-shading. This is the static-scene /
        # paused-camera case (courtyard's builder ignores time,
        # so its sequence is one frame repeated). Same documented
        # limit as the geometry cache: in-place mesh array edits
        # are not detected; replace the Mesh to change shape.
        # Pixel-affecting env toggles are in the key so flipping
        # one between frames can never serve a stale frame.
        # Wave18: contrib state is in the key too -- swapped
        # programs, their non-core uniform values (IBL/light/
        # volume toggles), plain override, extra scene/renderer
        # attributes, and every ASHEN_* env var (not a fixed
        # list a new toggle could slip past). No toggle: the
        # extra state is constant, hits/pixels unchanged.
        frame_key = None
        scene_key = None
        if not compat and os.environ.get("ASHEN_FRAME_CACHE", "1") != "0":
            if not (math.isfinite(float(scene.surface_time)) and (
                    scene.reflection_z is None
                    or math.isfinite(float(scene.reflection_z)))):
                raise ValueError(
                    "reflection_z and surface_time must be finite")
            scene_key = _scene_key(scene, self._geometry_cache)
            contrib_state = self._contrib_frame_state(scene)
            if contrib_state is not None:
                frame_key = (
                    scene_key, vp.tobytes(),
                    tuple(float(x) for x in camera.eye),
                    direction.tobytes(), tuple(scene.sun.color),
                    scene.sun.power, scene.ambient, scene.fog,
                    horizon.tobytes(), zenith.tobytes(),
                    scene.reflection_z, scene.surface_time,
                    bool(shadows), contrib_state,
                    tuple(sorted(
                        (name, value) for name, value
                        in os.environ.items()
                        if name.startswith("ASHEN_"))))
            if frame_key is not None and frame_key == self._frame_key:
                cached = (self._frame_ref() if self._frame_ref
                          else self._frame_image)
                if cached is not None and hashlib.blake2b(
                        cached.tobytes(), digest_size=16).digest() \
                        == self._frame_hash:
                    self._stats["frames"] += 1
                    self._stats["frame_hits"] += 1
                    image = cached.copy()
                    self._frame_ref = weakref.ref(image)
                    return image
        if scene_key is not None and not compat and scene_key != \
                self._geometry_cache.get("key"):
            # Known geometry miss: unpin the old packed result from
            # GPU entries before packing the new one (buffers/VAOs
            # stay for signature reuse; only the result ref drops,
            # so old+new packed arrays do not coexist at peak).
            for _entry in self._gpu_cache.values():
                _entry["refs"] = None
        result = _geometry(scene, None if compat else self._geometry_cache,
                           key=scene_key, pixel_compat=compat)
        opaque, transparent, casters = result
        changed_mask = None
        if casters is not None and self._prev_casters is not None \
                and casters is not self._shadow_refs \
                and self._prev_casters.shape == casters.shape:
            # Per-column != + or (wave17): np.any(axis=1) over an
            # Nx3 bool is ~4x slower than three column compares
            # (0.17 -> 0.04 ms at 18k casters), same mask exactly.
            now, prev_c = np.asarray(casters), self._prev_casters
            changed_mask = (now[:, 0] != prev_c[:, 0]) \
                | (now[:, 1] != prev_c[:, 1]) \
                | (now[:, 2] != prev_c[:, 2])
            if changed_mask.any():
                self._animated_shadow = True
        if compat:
            light = _sun_matrix_compat(casters, direction)
            self._caster_aabb = None if casters is None else (
                casters.min(axis=0), casters.max(axis=0))
        else:
            light = self._light_matrix(casters, direction)
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not (math.isfinite(plane) and math.isfinite(scene.surface_time)):
            raise ValueError("reflection_z and surface_time must be finite")
        needs_transmission = any(
            float(v[0, 19]) > 0 for _, _, v, *_ in transparent)
        ctx = self.ctx
        self._stats["frames"] += 1
        entry, gpu_cached = self._gpu_geometry(
            result, opaque, transparent, casters,
            need_plain=reflection and not compat,
            need_prepass=not compat
            and os.environ.get("ASHEN_DEPTH_PREPASS", "0") == "1")
        with ExitStack() as temporary:
            if not gpu_cached:
                temporary.callback(self._release_gpu_entry, entry)
            plain_vao_set = entry["plain_vaos"] if reflection \
                else entry["plain_nomirror_vaos"]
            opaque_vaos = [(maps, mode, vao, pre, plain_vao, is_plain,
                            params)
                           for (maps, mode, _, params), vao, pre, plain_vao,
                           is_plain
                           in zip(opaque, entry["opaque_vaos"],
                                  entry["prepass_vaos"],
                                  plain_vao_set, entry["plain"])]
            transparent_vaos = [(maps, mode, vao, centre, params)
                                for (maps, mode, _, centre, params), vao
                                in zip(
                                    transparent,
                                    entry["transparent_vaos"])]
            # Shadow pass, skipped while casters + sun are unchanged.
            # Default full-range depths with region redraw (below);
            # parity half-ranges are opt-in (ASHEN_SHADOW_PARITY=1,
            # wave15: neutral on llvmpipe and blocks region redraw).
            # No static-switch redraw: transition frames polluted
            # short-sequence medians for no steady-state gain.
            parity_on = False
            if shadows and casters is not None:
                shadow_key = (id(casters), len(casters),
                               direction.tobytes())
                # Content fallback: identical casters in a new array
                # (rebuilt scene / material-only change) still reuse
                # the shadow map. Hash only on identity miss.
                if shadow_key != self._shadow_key \
                        and self._shadow_content_key is not None \
                        and os.environ.get("ASHEN_SHADOW_CACHE", "1") != "0":
                    content = (hashlib.blake2b(
                        np.ascontiguousarray(casters).tobytes(),
                        digest_size=16).digest(), direction.tobytes())
                    if content == self._shadow_content_key:
                        shadow_key = self._shadow_key
                        self._shadow_refs = casters
                parity_wanted = not compat and os.environ.get(
                    "ASHEN_SHADOW_PARITY", "0") == "1"
                shadow_hit = not compat \
                    and os.environ.get("ASHEN_SHADOW_CACHE", "1") != "0" \
                    and shadow_key == self._shadow_key \
                    and self._shadow_refs is casters \
                    and parity_wanted == self._shadow_parity_mode
                if shadow_hit:
                    self._stats["shadow_hits"] += 1
                    self._shadow_hit_streak += 1
                    if self._earlyout and self._shadow_hit_streak >= 1 \
                            and not self._shadow_min_valid:
                        self._build_shadow_min()
                else:
                    if parity_wanted and not self._shadow_parity_mode:
                        self._shadow_parity_mode = True
                        self._shadow_parity = 0
                        self._shadow_initialized = False
                    elif parity_wanted and self._shadow_initialized:
                        self._shadow_parity ^= 1
                    elif not parity_wanted:
                        self._shadow_parity_mode = False
                    parity_on = self._shadow_parity_mode
                    target = self.shadow_target
                    target.depth_mask = True
                    target.use()
                    size = self.shadow.size[0]
                    low, high = self._caster_aabb
                    # Exact light-space AABB of the caster box:
                    # centre +- sum |row| * half-extents (wave16;
                    # replaces an 8-corner array build per draw).
                    centre = (low + high) * 0.5
                    half = (high - low) * 0.5
                    clip_c = light[:2, :3] @ centre + light[:2, 3]
                    clip_h = np.abs(light[:2, :3]) @ half
                    uv_lo = (clip_c - clip_h) * 0.5 + 0.5
                    uv_hi = (clip_c + clip_h) * 0.5 + 0.5
                    bounds = (max(int(uv_lo[0] * size - 2), 0),
                              max(int(uv_lo[1] * size - 2), 0),
                              min(int(uv_hi[0] * size + 3), size),
                              min(int(uv_hi[1] * size + 3), size))
                    # Region redraw: when only some casters moved and
                    # the sun matrix is unchanged, texels outside the
                    # moved triangles' old+new light-space bounds
                    # still hold correct depths. Scissor-clear and
                    # redraw only that region (all casters, clipped).
                    region = None
                    prev = self._prev_casters
                    if not compat and not parity_on and prev is not None \
                            and self._prev_full_range \
                            and prev.shape == casters.shape \
                            and self._prev_light is not None \
                            and np.array_equal(self._prev_light, light) \
                            and os.environ.get(
                                "ASHEN_SHADOW_REGION", "1") != "0":
                        changed = changed_mask if changed_mask is not None \
                            else np.any(np.asarray(casters) != prev, axis=1)
                        if changed.any() \
                                and len(changed) % 3 == 0:
                            tri = changed.reshape(-1, 3).any(axis=1)
                            mask = np.repeat(tri, 3)
                            verts = np.concatenate(
                                (prev[mask], np.asarray(casters)[mask]))
                            vclip = verts @ light[:3, :3].T + light[:3, 3]
                            vuv = vclip[:, :2] * 0.5 + 0.5
                            uv_lo, uv_hi = _col_bounds(vuv)
                            vlo = np.maximum(
                                (uv_lo * size - 3).astype(int), 0)
                            vhi = np.minimum(
                                (uv_hi * size + 4).astype(int), size)
                            if (vhi[0] - vlo[0]) * (vhi[1] - vlo[1]) \
                                    < 0.7 * size * size:
                                region = (int(vlo[0]), int(vlo[1]),
                                          int(vhi[0]), int(vhi[1]))
                    scissor_on = not compat and os.environ.get(
                        "ASHEN_SHADOW_SCISSOR", "1") != "0"
                    if parity_on:
                        if not self._shadow_initialized:
                            ctx.scissor = None
                            target.clear(color=(0.0, 0.0, 0.0, 1.0),
                                         depth=0.5)
                            self._shadow_initialized = True
                        draw_bounds = bounds
                    elif region is not None:
                        draw_bounds = region
                        if scissor_on:
                            ctx.scissor = (region[0], region[1],
                                           region[2] - region[0],
                                           region[3] - region[1])
                        target.clear(color=(0.0, 0.0, 0.0, 1.0), depth=1)
                        self._stats["shadow_region_draws"] += 1
                    elif compat:
                        # Upstream clear, verbatim.
                        ctx.scissor = None
                        target.clear(depth=1)
                        draw_bounds = bounds
                    else:
                        ctx.scissor = None
                        target.clear(color=(0.0, 0.0, 0.0, 1.0), depth=1)
                        draw_bounds = bounds
                    if scissor_on:
                        ctx.scissor = (draw_bounds[0], draw_bounds[1],
                                       draw_bounds[2] - draw_bounds[0],
                                       draw_bounds[3] - draw_bounds[1])
                    ctx.enable_only(gl.DEPTH_TEST)
                    ctx.depth_func = ">" if (parity_on
                                             and self._shadow_parity) else "<"
                    draw_light = _parity_matrix(
                        light, self._shadow_parity) if parity_on else light
                    _write_matrix(self._u_depth.get("sun_matrix"), draw_light)
                    cull_count = getattr(casters, "cull_count", 0)
                    if cull_count and not compat and os.environ.get(
                            "ASHEN_BACKFACE_CULL", "1") != "0":
                        ctx.enable(gl.CULL_FACE)
                        ctx.cull_face = "back"
                        entry["caster_vao"].render(vertices=cull_count)
                        ctx.disable(gl.CULL_FACE)
                        if cull_count < len(casters):
                            entry["caster_vao"].render(
                                vertices=len(casters) - cull_count,
                                first=cull_count)
                    else:
                        entry["caster_vao"].render()
                    ctx.scissor = None
                    self._shadow_bounds = draw_bounds
                    self._shadow_key = shadow_key
                    self._shadow_refs = casters
                    # Content hash only when casters are not known
                    # to be animating (it exists for rebuilt-identical
                    # scene reuse; animated frames would hash in vain).
                    self._shadow_content_key = None \
                        if compat or (changed_mask is not None
                                      and changed_mask.any()) \
                        else (hashlib.blake2b(
                            np.ascontiguousarray(casters).tobytes(),
                            digest_size=16).digest(), direction.tobytes())
                    self._shadow_min_valid = False
                    self._shadow_hit_streak = 0
                    if compat:
                        self._prev_casters = None
                    elif self._prev_casters is None \
                            or self._prev_casters.shape != casters.shape:
                        self._prev_casters = np.array(
                            casters, dtype='f4', copy=True)
                    else:
                        np.copyto(self._prev_casters, casters)
                    self._prev_light = light.copy()
                    self._prev_full_range = not parity_on
                    self._stats["shadow_draws"] += 1
                parity_on = self._shadow_parity_mode
            elif compat:
                # Upstream clears the shadow target every frame, even
                # with shadows off / no casters (and draws nothing).
                self.shadow_target.use()
                self.shadow_target.clear(depth=1)
                ctx.enable_only(gl.DEPTH_TEST)
            if shadows and casters is not None and parity_on:
                light = _parity_matrix(light, self._shadow_parity)
            # Uniform caches only for variants this frame draws, so
            # an all-plain frame never compiles surface (and vice
            # versa).  entry["plain"] is this frame's plain flags.
            _plain_flags_now = entry["plain"]
            u = self._u_surface if (compat or transparent
                                    or not all(_plain_flags_now)) else {}
            up = (self._u_plain if reflection
                  else self._u_plain_nomirror) \
                if any(_plain_flags_now) and not compat else {}
            uniform_caches = tuple(c for c in (u, up) if c)
            earlyout = bool(not compat and self._shadow_min_valid
                            and shadows and casters is not None)
            # Analytic receiver-depth gradient basis (see
            # visibility()): rows a/b/d of the sun matrix.
            # Plain-float cross products (wave16): np.cross/norm
            # allocated several small arrays per frame.
            (ax, ay, az), (bx, by, bz), (dx, dy, dz) = (
                light[0, :3], light[1, :3], light[2, :3])
            grad_u = (dy * bz - dz * by, dz * bx - dx * bz,
                      dx * by - dy * bx)
            grad_v = (ay * dz - az * dy, az * dx - ax * dz,
                      ax * dy - ay * dx)
            grad_w = (ay * bz - az * by, az * bx - ax * bz,
                      ax * by - ay * bx)
            grad_w4 = (*grad_w, 1e-6 * math.sqrt(
                grad_w[0] ** 2 + grad_w[1] ** 2 + grad_w[2] ** 2))
            if parity_on and shadows and casters is not None:
                z_scale = -2.0 if self._shadow_parity else 2.0
                unscale = (float(self._shadow_parity), 2.0, z_scale,
                           z_scale)
                valid_range = (0.5, 2.0) if self._shadow_parity \
                    else (-1.0, 0.5)
            else:
                unscale = (0.0, 1.0, 1.0, 1.0)
                valid_range = (-1.0, 2.0)
            for cache in uniform_caches:
                _write_matrix(cache.get("sun_matrix"), light)
                for name, value in (("light_dir", direction),
                                    ("light_color", scene.sun.color),
                                    ("horizon", horizon)):
                    _set(cache, name, tuple(value))
                for name, value in (
                        ("power", scene.sun.power),
                        ("ambient", scene.ambient),
                        ("fog_density", scene.fog),
                        ("shadows_on", bool(shadows and casters is not None)),
                        ("shadow_map", 0), ("mirror_map", 1),
                        ("mirror_enabled", reflection),
                        ("surface_time", scene.surface_time),
                        ("plane_z", plane),
                        ("viewport_px", (self.width, self.height)),
                        ("caster_depth_map", 2),
                        ("caster_slope_map", 2 if compat else 10),
                        ("shadow_min_map", 9),
                        ("shadow_size_f",
                         (float(self.shadow.size[0]),
                          float(self.shadow.size[1]))),
                        ("shadow_inv_size",
                         (1.0 / self.shadow.size[0],
                          1.0 / self.shadow.size[1])),
                        ("shadow_unscale", unscale),
                        ("shadow_valid_range", valid_range),
                        ("shadow_grad_u", tuple(grad_u)),
                        ("shadow_grad_v", tuple(grad_v)),
                        ("shadow_grad_w", grad_w4),
                        ("shadow_grad_k",
                         unscale[2] / self.shadow.size[0]),
                        ("shadow_earlyout", earlyout)):
                    _set(cache, name, value)
            _set(u, "transmission_on", False)
            self.shadow.use(0)
            if compat:
                self.caster_slope.use(2)
                self.fallback_texture.use(1)
            else:
                self.caster_depth.use(2)
                self.caster_slope.use(10)
                self.fallback_texture.use(1)
                self.fallback_texture.use(8)
                (self.shadow_min if self.shadow_min is not None
                 else self.fallback_texture).use(9)
            bound_group = {}  # plain? -> (map ids, mode) currently bound
            def draw_group(maps, mode, vao, plain=False, params=None):
                if compat:
                    vao.render()
                    return
                if plain:
                    self._stats["plain_draws"] += 1
                    vao.render()
                    return
                # units: 3 albedo, 4 emissive, 5 normal, 6 ao, 7 alpha,
                # 11 roughness, 12 metallic (8 scene, 9/10 shadow).
                # Consecutive draws of the same group (reflection then
                # main, transparent prepass then blend) skip re-binding
                # textures and re-setting uniforms. Old 5-map tuples
                # (contrib-built groups) pad to no rough/metal map.
                maps = tuple(maps) + (None,) * (7 - len(maps))
                if params is None:
                    params = ("uv", 1.0, 4.0, None)
                key = (tuple(id(m) for m in maps), mode, params)
                if key != bound_group.get(False):
                    bound_group[False] = key
                    for unit, tex in zip((3, 4, 5, 6, 7, 11, 12), maps):
                        (self._gl_texture(tex) if tex is not None
                         else self.fallback_texture).use(unit)
                    first = next((m for m in maps if m is not None), None)
                    mapping, tri_scale, tri_blend, proc = params
                    if proc is None:
                        proc = (0, 1.0, 1, 0.0, (0.0, 0.0, 0.0),
                                (1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
                                (-1.0, -1.0), (-1.0, -1.0), 0.0)
                    for name, value in (
                            ("albedo_map", 3), ("emissive_map", 4),
                            ("normal_map", 5), ("ao_map", 6),
                            ("alpha_map", 7), ("scene_map", 8),
                            ("roughness_map", 11), ("metallic_map", 12),
                            ("textured", maps[0] is not None),
                            ("albedo_srgb", bool(maps[0] and maps[0].color_space == "srgb")),
                            ("has_emissive_map", maps[1] is not None),
                            ("emissive_srgb", bool(maps[1] and maps[1].color_space == "srgb")),
                            ("has_normal_map", maps[2] is not None),
                            ("has_ao_map", maps[3] is not None),
                            ("has_alpha_map", maps[4] is not None),
                            ("has_roughness_map", maps[5] is not None),
                            ("has_metallic_map", maps[6] is not None),
                            ("triplanar_on", mapping == "triplanar"),
                            ("triplanar_scale", float(tri_scale)),
                            ("triplanar_blend", float(tri_blend)),
                            ("proc_on", params[3] is not None),
                            ("proc_kind", int(proc[0])),
                            ("proc_scale", float(proc[1])),
                            ("proc_detail", int(proc[2])),
                            ("proc_distortion", float(proc[3])),
                            ("proc_offset", tuple(proc[4])),
                            ("proc_color_a", tuple(proc[5])),
                            ("proc_color_b", tuple(proc[6])),
                            ("proc_rough", tuple(proc[7])),
                            ("proc_metal", tuple(proc[8])),
                            ("proc_bump", float(proc[9])),
                            ("alpha_mode",
                             _ALPHA_MODE[mode.removesuffix("_ds")]),
                            ("wrap_mode", tuple(_WRAP_MODE[m] for m in first.wrap_modes)
                             if first else (0.0, 0.0))):
                        _set(u, name, value)
                vao.render()
            # Opt-in: neutral on llvmpipe and shifts centroid shadow
            # samples at multi-surface edges (see benchmark notes).
            prepass_on = not compat \
                and os.environ.get("ASHEN_DEPTH_PREPASS", "0") == "1"
            def draw_view(target, matrix, eye, mirrored,
                          with_transparent=True):
                if compat:
                    # Upstream draw_view order, verbatim in effect:
                    # clear, sky with depth test off, then every
                    # instance in scene order with depth test on.
                    # (Compat geometry has no transparent/masked
                    # entries; with_transparent is moot.)
                    target.depth_mask = True
                    target.color_mask = (True, True, True, True)
                    target.use()
                    target.clear(depth=1)
                    ctx.disable(gl.BLEND)
                    ctx.disable(gl.DEPTH_TEST)
                    _write_matrix(self._u_sky.get("inverse_camera"),
                                  np.linalg.inv(matrix))
                    for name, value in (("eye", eye),
                                        ("light_dir", direction),
                                        ("zenith", zenith),
                                        ("horizon", horizon)):
                        _set(self._u_sky, name, tuple(value))
                    self.background.render(vertices=3)
                    if opaque_vaos:
                        ctx.enable(gl.DEPTH_TEST)
                        ctx.depth_func = "<"
                        ctx.disable(gl.CULL_FACE)
                        _write_matrix(u.get("camera_matrix"), matrix)
                        _set(u, "eye", tuple(eye))
                        _set(u, "mirror_pass", mirrored)
                        for maps, mode, vao, *_ in opaque_vaos:
                            draw_group(maps, mode, vao)
                    return
                # Depth-only clear; sky is drawn after opaque with
                # depth EQUAL so it shades only uncovered samples
                # (pass fusion: no fullscreen sky under the scene, no
                # colour clear). Opaque+sky cover every sample, then
                # transparent blends over both.
                target.depth_mask = True
                target.color_mask = (False, False, False, False)
                target.use()  # moderngl applies masks on use()
                target.clear(depth=1)
                target.color_mask = (True, True, True, True)
                target.use()
                ctx.disable(gl.BLEND)
                ctx.enable(gl.DEPTH_TEST)
                ctx.depth_func = "<"
                inv = np.linalg.inv(matrix)
                if opaque_vaos or (with_transparent and transparent_vaos):
                    for cache in uniform_caches:
                        _write_matrix(cache.get("camera_matrix"), matrix)
                        _set(cache, "eye", tuple(eye))
                        _set(cache, "mirror_pass", mirrored)
                    if needs_transmission:
                        for name, col in (("cam_right", 0), ("cam_up", 1)):
                            axis = inv[:3, col]
                            _set(u, name,
                                 tuple(axis / np.linalg.norm(axis)))
                    plain = [(m, mode, vao, pre, pvao, is_plain, params)
                             for m, mode, vao, pre, pvao, is_plain, params
                             in opaque_vaos
                             if mode in ("opaque", "opaque_ds")]
                    masked = [(m, mode, vao, params)
                              for m, mode, vao, _, _, _, params
                              in opaque_vaos
                              if mode not in ("opaque", "opaque_ds")]
                    # Backface culling for opaque closed geometry:
                    # roughly half the raster/fragment work on
                    # llvmpipe. The mirrored reflection view flips
                    # winding, so it culls the opposite face.
                    # double_sided and mask groups draw unculled.
                    cull_on = not compat and os.environ.get(
                        "ASHEN_BACKFACE_CULL", "1") != "0"
                    def set_cull(enabled):
                        if enabled and cull_on:
                            ctx.enable(gl.CULL_FACE)
                            ctx.cull_face = "front" if mirrored else "back"
                        else:
                            ctx.disable(gl.CULL_FACE)
                    if prepass_on and plain and not mirrored:
                        # Depth prepass (colour off, trivial shader),
                        # then surface shading only where depth EQUALs
                        # the front-most surface: occluded fragments
                        # never run the expensive shader. Mask groups
                        # keep the normal path (discard semantics);
                        # the mirror pass too (reflective/below-plane
                        # discards must not write depth).
                        _write_matrix(self._u_prepass.get("camera_matrix"),
                                      matrix)
                        _write_matrix(
                            self._u_prepass_plain.get("camera_matrix"),
                            matrix)
                        target.color_mask = (False, False, False, False)
                        target.use()
                        for _, mode, _, pre, _, _, _ in plain:
                            set_cull(mode == "opaque")
                            pre.render()
                        self._stats["prepass_draws"] += len(plain)
                        target.color_mask = (True, True, True, True)
                        target.depth_mask = False
                        target.use()
                        ctx.depth_func = "=="
                        for maps, mode, vao, _, pvao, is_plain, params in plain:
                            set_cull(mode == "opaque")
                            draw_group(maps, mode,
                                       pvao if is_plain else vao, is_plain,
                                       params)
                        ctx.depth_func = "<"
                        target.depth_mask = True
                        target.use()
                    else:
                        for maps, mode, vao, _, pvao, is_plain, params in plain:
                            set_cull(mode == "opaque")
                            draw_group(maps, mode,
                                       pvao if is_plain else vao, is_plain,
                                       params)
                    set_cull(False)
                    for maps, mode, vao, params in masked:
                        draw_group(maps, mode, vao, params=params)
                # Sky: only samples no opaque surface covered.
                _write_matrix(self._u_sky.get("inverse_camera"), inv)
                # Sun disc/glow only when a frustum corner ray can
                # reach dot(ray, light) > 0.7 (uniform branch).
                corners = np.array([[-1, -1, 1, 1], [1, -1, 1, 1],
                                    [-1, 1, 1, 1], [1, 1, 1, 1]],
                                   dtype=float)
                far = corners @ inv.T
                rays = far[:, :3] / far[:, 3:] - np.asarray(eye, float)
                rays /= np.linalg.norm(rays, axis=1, keepdims=True)
                sun_disc = bool((rays @ direction).max() > 0.7)
                for name, value in (("eye", eye), ("light_dir", direction),
                                    ("zenith", zenith),
                                    ("horizon", horizon)):
                    _set(self._u_sky, name, tuple(value))
                _set(self._u_sky, "sun_disc_on", sun_disc)
                target.depth_mask = False
                target.use()
                ctx.depth_func = "=="
                self.background.render(vertices=3)
                ctx.depth_func = "<"
                target.depth_mask = True
                target.use()
                if with_transparent and transparent_vaos:
                    eye_arr = np.asarray(eye, dtype=float)
                    ordered = sorted(
                        transparent_vaos,
                        key=lambda e: -float(np.linalg.norm(e[3] - eye_arr)))
                    # Depth prepass (colour off): only the front-most
                    # transparent surface per pixel shades, so a closed
                    # glass/blend shape does not blend its own back faces.
                    target.color_mask = (False, False, False, False)
                    target.use()
                    for maps, mode, vao, _centre, params in ordered:
                        draw_group(maps, mode, vao, params=params)
                    target.color_mask = (True, True, True, True)
                    target.depth_mask = False
                    target.use()
                    ctx.enable(gl.BLEND)
                    ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
                    ctx.depth_func = "<="
                    for maps, mode, vao, _centre, params in ordered:
                        draw_group(maps, mode, vao, params=params)
                    ctx.depth_func = "<"
                    target.depth_mask = True
                    target.use()
                    ctx.disable(gl.BLEND)
            if reflection:
                if self.mirror_target is None:
                    size = (max(1,self.width//2),max(1,self.height//2))
                    self.mirror_texture = self._keep(ctx.texture(size,3))
                    self.mirror_texture.repeat_x = self.mirror_texture.repeat_y = False
                    depth_buffer = self._keep(ctx.depth_renderbuffer(size))
                    self.mirror_target = self._keep(ctx.framebuffer([self.mirror_texture],depth_buffer))
                mirror = np.diag([1.,1.,-1.,1.])
                mirror[2,3] = 2*plane
                reflected_eye = np.array(camera.eye,dtype=float)
                reflected_eye[2] = 2*plane-reflected_eye[2]
                draw_view(self.mirror_target,vp @ mirror,reflected_eye,True,with_transparent=False)
                self.mirror_texture.use(1)
            if needs_transmission:
                # Screen-space transmission: capture sky+opaque first,
                # transmissive fragments refract-sample this capture.
                if self.scene_target is None:
                    size = (self.width, self.height)
                    self.scene_texture = self._keep(ctx.texture(size,3))
                    self.scene_texture.repeat_x = self.scene_texture.repeat_y = False
                    self.scene_texture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
                    depth_buffer = self._keep(ctx.depth_renderbuffer(size))
                    self.scene_target = self._keep(ctx.framebuffer([self.scene_texture],depth_buffer))
                draw_view(self.scene_target,vp,camera.eye,False,with_transparent=False)
                self.scene_texture.build_mipmaps()
                self.scene_texture.use(8)
                _set(u, "transmission_on", True)
            draw_view(self.target,vp,camera.eye,False)
            flipped = False
            if self.target is not self.resolved:
                if self._resolve is not None:
                    # Shader resolve + vertical flip (see
                    # _RESOLVE_FRAG); readback is then top-down.
                    self.resolved.depth_mask = False
                    self.resolved.color_mask = (True, True, True, True)
                    self.resolved.use()
                    ctx.disable(gl.DEPTH_TEST)
                    ctx.disable(gl.BLEND)
                    self._ms_texture.use(0)
                    _set(self._u_resolve, "ms_map", 0)
                    _set(self._u_resolve, "height_px", self.height)
                    self._resolve_vao.render(vertices=3)
                    flipped = True
                else:
                    ctx.copy_framebuffer(self.resolved, self.target)
            image = np.empty((self.height, self.width, 3), dtype='u1')
            if flipped:
                # Shader resolve already flipped: read straight
                # into the returned array (wave17; saves the
                # intermediate buffer + 2.7 MB copy at 720p).
                self.resolved.read_into(image, components=3,
                                        alignment=1)
            else:
                buffer = getattr(self, "_readback", None)
                if buffer is None:
                    buffer = self._readback = bytearray(
                        self.width * self.height * 3)
                self.resolved.read_into(buffer, components=3,
                                        alignment=1)
                rows = np.frombuffer(buffer, dtype='u1').reshape(
                    self.height, self.width, 3)
                np.copyto(image, rows[::-1])
            if frame_key is not None:
                self._frame_key = frame_key
                self._frame_image = None
                self._frame_ref = weakref.ref(image)
                self._frame_hash = hashlib.blake2b(
                    image.tobytes(), digest_size=16).digest()
            return image
