"""Scene data and coordinate conventions for Ashen Core."""
from dataclasses import dataclass, field
import math

import numpy as np


def vector(value, name):
    # Pure-math fast path (this runs several times per frame);
    # numpy fallback keeps the exact validation for array inputs.
    try:
        x, y, z = value
        x, y, z = float(x), float(y), float(z)
    except (TypeError, ValueError):
        result = np.asarray(value, dtype=float)
        if result.shape != (3,) or not np.isfinite(result).all():
            raise ValueError(f"{name} requires three finite numbers")
        return result
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{name} requires three finite numbers")
    return np.array([x, y, z])


def unit(value, name):
    result = vector(value, name)
    x, y, z = float(result[0]), float(result[1]), float(result[2])
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-9:
        raise ValueError(f"{name} must have nonzero length")
    return result / length


@dataclass(eq=False)
class Mesh:
    """Local triangle vertices/normals (+ optional UVs), expanded in draw order.

    uvs is N×2, one (u, v) per expanded corner; u right, v up (v=1 is the
    top of the image). None means untextured (renderer uses (0, 0)).
    """
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray | None = None

    def __post_init__(self):
        p = np.asarray(self.positions, dtype='f4')
        n = np.asarray(self.normals, dtype='f4')
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0 or len(p) % 3 or p.shape != n.shape:
            raise ValueError("Mesh needs N×3 positions and normals with N divisible by three")
        # Squared column norms instead of np.linalg.norm(axis=1): same
        # reject set (zero/tiny/NaN rows; inf rows fail isfinite, huge
        # finite rows overflow to inf and pass, as norm did) at a
        # fraction of the dispatch cost. Threshold is (1e-8)^2.
        if not (np.isfinite(p).all() and np.isfinite(n).all()) \
                or (n[:, 0] * n[:, 0] + n[:, 1] * n[:, 1]
                    + n[:, 2] * n[:, 2]).min() < 1e-16:
            raise ValueError("Mesh vertices and normals must be finite with nonzero normals")
        self.positions, self.normals = p, n
        if self.uvs is not None:
            uv = np.asarray(self.uvs, dtype='f4')
            if uv.shape != (len(p), 2) or not np.isfinite(uv).all():
                raise ValueError("Mesh uvs must be finite N×2, one (u, v) per corner")
            self.uvs = uv


@dataclass(frozen=True, eq=False)
class Texture:
    """8-bit albedo image for Material.texture. Row 0 is the TOP row.

    data is row-major bytes, len == width*height*channels (1, 3 or 4;
    a 4th channel is material alpha, used when alpha_mode is not
    'opaque'). color_space 'srgb' decodes
    to linear light in the shader; 'linear'/'non-color' samples raw.
    wrap: repeat|mirrored|clamp (per axis via wrap_u/wrap_v); filter:
    linear|nearest. uv_scale/uv_offset/uv_rotation (degrees, about the
    (0.5, 0.5) centre, then offset) transform mesh UVs before sampling.
    """
    width: int
    height: int
    data: bytes
    channels: int = 3
    color_space: str = "srgb"
    wrap: str = "repeat"
    wrap_u: str | None = None
    wrap_v: str | None = None
    filter: str = "linear"
    anisotropy: float = 1.0
    mipmaps: bool = True
    uv_scale: tuple = (1.0, 1.0)
    uv_offset: tuple = (0.0, 0.0)
    uv_rotation: float = 0.0
    uv_center: tuple = (0.5, 0.5)

    def __post_init__(self):
        if not (isinstance(self.width, int) and isinstance(self.height, int)
                and 1 <= self.width <= 16384 and 1 <= self.height <= 16384):
            raise ValueError("texture width/height must be integers in 1..16384")
        if self.channels not in (1, 3, 4):
            raise ValueError("texture channels must be 1, 3 or 4")
        object.__setattr__(self, "data", bytes(self.data))
        if len(self.data) != self.width * self.height * self.channels:
            raise ValueError(f"texture data is {len(self.data)} bytes, need "
                             f"{self.width * self.height * self.channels}")
        space = str(self.color_space).lower().replace("_", "-")
        if space not in ("srgb", "linear", "non-color"):
            raise ValueError("color_space must be 'srgb', 'linear' or 'non-color'")
        object.__setattr__(self, "color_space", space)
        for name in ("wrap", "wrap_u", "wrap_v"):
            value = getattr(self, name)
            if value is None:
                continue
            value = str(value).lower()
            if value not in ("repeat", "mirrored", "clamp"):
                raise ValueError(f"{name} must be repeat, mirrored or clamp")
            object.__setattr__(self, name, value)
        if str(self.filter).lower() not in ("linear", "nearest"):
            raise ValueError("filter must be 'linear' or 'nearest'")
        object.__setattr__(self, "filter", str(self.filter).lower())
        if not 1 <= self.anisotropy <= 16:  # bounded: excludes nan/inf
            raise ValueError("anisotropy must lie between 1 and 16")
        for name in ("uv_scale", "uv_offset", "uv_center"):
            value = getattr(self, name)
            pair = (float(value), float(value)) if np.isscalar(value) else tuple(float(v) for v in value)
            if len(pair) != 2 or not np.isfinite(pair).all():
                raise ValueError(f"{name} must be a number or finite (u, v) pair")
            object.__setattr__(self, name, pair)
        if self.uv_scale[0] == 0 or self.uv_scale[1] == 0:
            raise ValueError("uv_scale components must be nonzero")
        if not np.isfinite(self.uv_rotation):
            raise ValueError("uv_rotation must be finite degrees")

    @property
    def wrap_modes(self):
        return (self.wrap_u or self.wrap, self.wrap_v or self.wrap)

    def transform_uvs(self, uvs):
        """Apply scale/rotation-about-centre/offset to an N×2 array."""
        # Wave34: large arrays go through the Rust kernel (same f64
        # math, f32 out). Size-gated so small scenes never load the
        # library (wave33 RAM leg); NumPy path below otherwise.
        raw = np.asarray(uvs)
        if raw.ndim == 2 and raw.shape[1] == 2 and len(raw) >= 8192 \
                and raw.dtype in (np.float32, np.float64):
            from . import _rustpack
            lib = _rustpack.lib()
            if lib is not None:
                if self.uv_rotation:
                    r = np.radians(self.uv_rotation)
                    c, s = np.cos(r), np.sin(r)
                else:
                    c, s = 1.0, 0.0
                params = np.array([
                    self.uv_scale[0], self.uv_scale[1],
                    self.uv_center[0], self.uv_center[1],
                    self.uv_offset[0], self.uv_offset[1], c, s])
                raw = np.ascontiguousarray(raw)
                out = np.empty(raw.shape, dtype='f4')
                fn = lib.ashen_transform_uvs_f32 \
                    if raw.dtype == np.float32 else lib.ashen_transform_uvs
                rc = fn(raw.ctypes.data, len(raw), params.ctypes.data,
                        1 if self.uv_rotation else 0, out.ctypes.data)
                if rc != 0:
                    raise ValueError(f"ashen_transform_uvs error {rc}")
                return out
        uv = np.asarray(uvs, dtype=float)
        xy = (uv - self.uv_center) * self.uv_scale
        if self.uv_rotation:
            r = np.radians(self.uv_rotation)
            c, s = np.cos(r), np.sin(r)
            xy = xy @ np.array([[c, s], [-s, c]])
        return (xy + self.uv_center + self.uv_offset).astype('f4')


# Hex colours repeat constantly (every Material validates three and
# linear_rgb() re-parses per draw), so parsed linear RGB is cached by
# the exact input string. Bounded: cleared wholesale past the cap.
_HEX_CACHE = {}
_HEX_CHANNEL = None  # lazy 256-entry sRGB->linear table (wave34)


def _hex_cached(value, name):
    """Cached linear RGB array for a hex colour. Internal: callers
    must not mutate the returned array (see _hex_linear)."""
    key = value if type(value) is str else str(value)
    cached = _HEX_CACHE.get(key)
    if cached is not None:
        return cached
    text = key.removeprefix("#")
    if len(text) != 6:
        raise ValueError(f"{name} must be an RGB hex triplet such as #cb7545")
    try:
        packed = int(text, 16)
    except ValueError:
        raise ValueError(
            f"{name} must be an RGB hex triplet such as #cb7545") from None
    # int() also accepts signs, spaces, underscores and 0x prefixes;
    # only a plain six-digit triplet reformats to itself.
    if packed < 0 or f"{packed:06x}" != text.lower():
        raise ValueError(f"{name} must be an RGB hex triplet such as #cb7545")
    # Per-channel table with the identical NumPy formula, built once
    # on the first cache miss: a cold colour then costs one small
    # array build instead of np.where + power over 3 elements
    # (wave34: cold-colour construct was ~0.99x upstream).
    global _HEX_CHANNEL
    if _HEX_CHANNEL is None:
        rgb = np.arange(256) / 255
        _HEX_CHANNEL = np.where(rgb <= 0.04045, rgb / 12.92,
                                ((rgb + 0.055) / 1.055) ** 2.4)
    table = _HEX_CHANNEL
    result = np.array([table[packed >> 16 & 255],
                       table[packed >> 8 & 255],
                       table[packed & 255]])
    if len(_HEX_CACHE) >= 4096:
        _HEX_CACHE.clear()
    _HEX_CACHE[key] = result
    return result


def _hex_linear(value, name):
    # Copy: each caller gets its own mutable array, as before caching.
    return _hex_cached(value, name).copy()


def _grain_np(p):
    """CPU twin of the surface shader's value-noise grain()."""
    cell = np.floor(p)
    f = p - cell
    f = f * f * (3.0 - 2.0 * f)
    b = np.mod(cell * np.array([.1031, .11369, .13787]), 1.0)
    b2 = b + np.array([.1031, .11369, .13787])
    b2 = b2 - (b2 >= 1.0)

    def corner(s, xy, z):
        d = xy + z * s + 19.19 * (s + z)
        return np.mod((s + 2.0 * d) * (z + d), 1.0)

    s = [b[:, 0] + b[:, 1], b2[:, 0] + b[:, 1],
         b[:, 0] + b2[:, 1], b2[:, 0] + b2[:, 1]]
    xy = [b[:, 0] * b[:, 1], b2[:, 0] * b[:, 1],
          b[:, 0] * b2[:, 1], b2[:, 0] * b2[:, 1]]
    c = [corner(s[i], xy[i], b[:, 2]) for i in range(4)] + \
        [corner(s[i], xy[i], b2[:, 2]) for i in range(4)]
    lo = (c[0] * (1 - f[:, 0]) + c[1] * f[:, 0]) * (1 - f[:, 1]) + \
         (c[2] * (1 - f[:, 0]) + c[3] * f[:, 0]) * f[:, 1]
    hi = (c[4] * (1 - f[:, 0]) + c[5] * f[:, 0]) * (1 - f[:, 1]) + \
         (c[6] * (1 - f[:, 0]) + c[7] * f[:, 0]) * f[:, 1]
    return lo * (1 - f[:, 2]) + hi * f[:, 2]


@dataclass(frozen=True)
class ProceduralNode:
    """World-space procedural texture node (wave19 A05), evaluated in
    the surface shader -- no UVs needed, seamless on any geometry.

    kind: 'noise' (fbm value noise, detail octaves), 'checker' (3D
    cells), 'wave' (bands along +X), 'voronoi' (cell-edge distance,
    dark borders). scale is features per world unit; distortion warps
    the domain with noise first; offset shifts the pattern in world
    units. The node factor f in [0,1] drives, in the shader:
    albedo x mix(color_a, color_b, f), roughness/metallic =
    mix(roughness_a, roughness_b, f) / mix(metallic_a, metallic_b, f)
    when both ends are set (else the scalar/map value stands), and a
    bump perturbation of the shading normal when bump != 0.
    factor(points) is the CPU twin (same formulas) for tests/tools.
    """
    kind: str = "noise"
    scale: float = 1.0
    detail: int = 4
    distortion: float = 0.0
    offset: tuple = (0.0, 0.0, 0.0)
    color_a: str = "#ffffff"
    color_b: str = "#ffffff"
    roughness_a: float | None = None
    roughness_b: float | None = None
    metallic_a: float | None = None
    metallic_b: float | None = None
    bump: float = 0.0

    KINDS = ("noise", "checker", "wave", "voronoi")

    def __post_init__(self):
        kind = str(self.kind).lower()
        if kind not in self.KINDS:
            raise ValueError(f"procedural kind must be one of {self.KINDS}")
        object.__setattr__(self, "kind", kind)
        if not 0 < self.scale <= 1000:
            raise ValueError("procedural scale must lie in (0, 1000]")
        if not isinstance(self.detail, int) or not 1 <= self.detail <= 8:
            raise ValueError("procedural detail must be an int in 1..8")
        if not 0 <= self.distortion <= 10:
            raise ValueError("procedural distortion must lie in [0, 10]")
        object.__setattr__(self, "offset",
                           tuple(float(v) for v in vector(self.offset,
                                                          "procedural offset")))
        _hex_linear(self.color_a, "color_a")
        _hex_linear(self.color_b, "color_b")
        for name in ("roughness_a", "roughness_b", "metallic_a", "metallic_b"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must lie between 0 and 1 or be None")
        if not -4 <= self.bump <= 4:
            raise ValueError("procedural bump must lie in [-4, 4]")

    @property
    def params(self):
        """Hashable shader-parameter tuple (grouping/uniform key)."""
        def pair(a, b):
            return (-1.0, -1.0) if a is None or b is None else (float(a), float(b))
        return (self.KINDS.index(self.kind), float(self.scale), self.detail,
                float(self.distortion), self.offset,
                tuple(_hex_cached(self.color_a, "color_a")),
                tuple(_hex_cached(self.color_b, "color_b")),
                pair(self.roughness_a, self.roughness_b),
                pair(self.metallic_a, self.metallic_b), float(self.bump))

    def factor(self, points):
        """Node factor f in [0,1] at Nx3 world points (CPU twin)."""
        p = (np.asarray(points, dtype=float).reshape(-1, 3)
             + np.asarray(self.offset)) * self.scale
        if self.distortion:
            warp = np.stack([_grain_np(p + s)
                             for s in (11.3, 27.7, 43.1)], axis=1) - 0.5
            p = p + self.distortion * warp
        if self.kind == "noise":
            total, amp, norm, q = np.zeros(len(p)), 0.5, 0.0, p
            for _ in range(self.detail):
                total += amp * _grain_np(q)
                norm += amp
                amp *= 0.5
                q = q * 2.0
            return np.clip(total / norm, 0.0, 1.0)
        if self.kind == "checker":
            return np.mod(np.floor(p).sum(axis=1), 2.0)
        if self.kind == "wave":
            return 0.5 - 0.5 * np.cos(2.0 * np.pi * p[:, 0])
        # voronoi: F2-F1 edge distance to jittered cell points
        cell = np.floor(p)
        f1 = np.full(len(p), 1e9)
        f2 = np.full(len(p), 1e9)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    c = cell + (dx, dy, dz)
                    h = np.stack([
                        c @ (127.1, 311.7, 74.7), c @ (269.5, 183.3, 246.1),
                        c @ (113.5, 271.9, 124.6)], axis=1)
                    point = c + np.mod(np.sin(h) * 43758.5453, 1.0)
                    d = np.linalg.norm(point - p, axis=1)
                    f2 = np.minimum(f2, np.maximum(f1, d))
                    f1 = np.minimum(f1, d)
        return np.clip((f2 - f1) * 1.5, 0.0, 1.0)


# Canonical Material defaults. The custom __init__ below compares
# arguments by identity against these objects: an argument still
# holding its canonical default is not stored on the instance at all
# (the class attribute supplies it), and when every field past
# `reflection` is canonical, validation is the upstream five-field
# check only. Anything explicitly passed -- even a value equal to a
# default, e.g. alpha=1 or double_sided=0 -- is a different object,
# so it is stored and fully validated exactly as before.
_MAT_ROUGHNESS = 0.7
_MAT_METALLIC = 0.0
_MAT_GRAIN = 0.0
_MAT_REFLECTION = 0.0
_MAT_EMISSIVE = "#000000"
_MAT_EMISSIVE_STRENGTH = 1.0
_MAT_ALPHA = 1.0
_MAT_ALPHA_MODE = "opaque"
_MAT_ALPHA_CUTOFF = 0.5
_MAT_TRANSMISSION = 0.0
_MAT_IOR = 1.5
_MAT_THICKNESS = 0.5
_MAT_ATTENUATION = "#ffffff"
_MAT_NORMAL_STRENGTH = 1.0
_MAT_AO_STRENGTH = 1.0
_MAT_OCCLUSION = 1.0
_MAT_TRIPLANAR_SCALE = 1.0
_MAT_TRIPLANAR_BLEND = 4.0
_MAT_MAPPING = "uv"
# Fields after `reflection`, in declaration order, at their defaults.
_MAT_EXTRA_DEFAULTS = (None, _MAT_EMISSIVE, _MAT_EMISSIVE_STRENGTH, None,
                       _MAT_ALPHA, _MAT_ALPHA_MODE, _MAT_ALPHA_CUTOFF, None,
                       _MAT_TRANSMISSION, _MAT_IOR, _MAT_THICKNESS,
                       _MAT_ATTENUATION, None, _MAT_NORMAL_STRENGTH, None,
                       _MAT_AO_STRENGTH, _MAT_OCCLUSION, False, None, None,
                       _MAT_MAPPING, _MAT_TRIPLANAR_SCALE,
                       _MAT_TRIPLANAR_BLEND, None)


@dataclass(frozen=True, init=False)
class Material:
    """PBR surface. All maps share the mesh UVs (one UV transform, taken
    from the first map present in albedo/emissive/normal/ao/alpha/
    roughness/metallic order), unless mapping='triplanar': then every
    map is sampled from the three world-axis planes (world_pos x
    triplanar_scale), blended by |normal|^triplanar_blend -- no UVs
    needed and no stretching on any face. Normal maps blend with the
    whiteout method in triplanar mode.

    emissive/emissive_strength/emissive_map: added radiance, unlit.
    alpha (x albedo-map alpha x alpha_map.r) with alpha_mode
    'opaque'|'mask' (discard below alpha_cutoff)|'blend' (sorted,
    depth-write off). transmission 0..1 refracts the already-drawn
    opaque scene (screen-space) with ior, thickness (refraction offset
    + attenuation depth) and attenuation_color. normal_map is tangent-
    space (OpenGL green-up), scaled by normal_strength. ao_map.r x
    occlusion, scaled by ao_strength, dims indirect (ambient/sky)
    light only, never the direct sun. roughness_map/metallic_map use
    the glTF ORM channels: roughness x map.g, metallic x map.b (a
    1-channel map reads the same value in every channel, so a plain
    grey roughness map works; set the scalar to 1 for raw map values).
    procedural is a ProceduralNode evaluated in-shader (see its docs).
    """
    color: str
    roughness: float = _MAT_ROUGHNESS
    metallic: float = _MAT_METALLIC
    grain: float = _MAT_GRAIN
    reflection: float = _MAT_REFLECTION
    texture: Texture | None = None
    emissive: str = _MAT_EMISSIVE
    emissive_strength: float = _MAT_EMISSIVE_STRENGTH
    emissive_map: Texture | None = None
    alpha: float = _MAT_ALPHA
    alpha_mode: str = _MAT_ALPHA_MODE
    alpha_cutoff: float = _MAT_ALPHA_CUTOFF
    alpha_map: Texture | None = None
    transmission: float = _MAT_TRANSMISSION
    ior: float = _MAT_IOR
    thickness: float = _MAT_THICKNESS
    attenuation_color: str = _MAT_ATTENUATION
    normal_map: Texture | None = None
    normal_strength: float = _MAT_NORMAL_STRENGTH
    ao_map: Texture | None = None
    ao_strength: float = _MAT_AO_STRENGTH
    occlusion: float = _MAT_OCCLUSION
    # Back faces are culled for opaque materials (closed-mesh fast
    # path); set True for open/single-surface geometry (cards,
    # sheets) that must render from both sides. Mask/blend materials
    # are never culled.
    double_sided: bool = False
    roughness_map: Texture | None = None
    metallic_map: Texture | None = None
    mapping: str = _MAT_MAPPING  # 'uv' | 'triplanar' (wave19 A05)
    triplanar_scale: float = _MAT_TRIPLANAR_SCALE
    triplanar_blend: float = _MAT_TRIPLANAR_BLEND
    procedural: ProceduralNode | None = None

    def __init__(self, color, roughness=_MAT_ROUGHNESS,
                 metallic=_MAT_METALLIC, grain=_MAT_GRAIN,
                 reflection=_MAT_REFLECTION, texture=None,
                 emissive=_MAT_EMISSIVE,
                 emissive_strength=_MAT_EMISSIVE_STRENGTH, emissive_map=None,
                 alpha=_MAT_ALPHA, alpha_mode=_MAT_ALPHA_MODE,
                 alpha_cutoff=_MAT_ALPHA_CUTOFF, alpha_map=None,
                 transmission=_MAT_TRANSMISSION, ior=_MAT_IOR,
                 thickness=_MAT_THICKNESS,
                 attenuation_color=_MAT_ATTENUATION, normal_map=None,
                 normal_strength=_MAT_NORMAL_STRENGTH, ao_map=None,
                 ao_strength=_MAT_AO_STRENGTH, occlusion=_MAT_OCCLUSION,
                 double_sided=False, roughness_map=None, metallic_map=None,
                 mapping=_MAT_MAPPING,
                 triplanar_scale=_MAT_TRIPLANAR_SCALE,
                 triplanar_blend=_MAT_TRIPLANAR_BLEND, procedural=None):
        # Only non-default fields are stored; the rest read through
        # to the class defaults above. Equality, hash, repr,
        # dataclasses.replace/asdict and pickling all go through
        # getattr, so they see the full field set either way.
        # Wave26: identity chain, no extras tuple / map(id, ...) --
        # that allocation cost kept the canonical-default construct
        # at 0.959x upstream (wave25). Identity (not equality) is the
        # test, so any explicitly passed value, even one equal to a
        # default, still takes the full-validation path below.
        if (texture is None and emissive is _MAT_EMISSIVE
                and emissive_strength is _MAT_EMISSIVE_STRENGTH
                and emissive_map is None and alpha is _MAT_ALPHA
                and alpha_mode is _MAT_ALPHA_MODE
                and alpha_cutoff is _MAT_ALPHA_CUTOFF
                and alpha_map is None
                and transmission is _MAT_TRANSMISSION
                and ior is _MAT_IOR and thickness is _MAT_THICKNESS
                and attenuation_color is _MAT_ATTENUATION
                and normal_map is None
                and normal_strength is _MAT_NORMAL_STRENGTH
                and ao_map is None and ao_strength is _MAT_AO_STRENGTH
                and occlusion is _MAT_OCCLUSION
                and double_sided is False and roughness_map is None
                and metallic_map is None and mapping is _MAT_MAPPING
                and triplanar_scale is _MAT_TRIPLANAR_SCALE
                and triplanar_blend is _MAT_TRIPLANAR_BLEND
                and procedural is None):
            # Upstream-equivalent validation: every other field is a
            # known-valid canonical default.
            if type(color) is not str or color not in _HEX_CACHE:
                _hex_cached(color, "color")
            if not (0 <= roughness <= 1 and 0 <= metallic <= 1
                    and 0 <= grain <= 1 and 0 <= reflection <= 1):
                raise ValueError("roughness, metallic, grain, reflection, alpha, alpha_cutoff, "
                                 "transmission, ao_strength and occlusion must lie between 0 and 1")
            set_attr = object.__setattr__
            set_attr(self, "color", color)
            if roughness is not _MAT_ROUGHNESS:
                set_attr(self, "roughness", roughness)
            if metallic is not _MAT_METALLIC:
                set_attr(self, "metallic", metallic)
            if grain is not _MAT_GRAIN:
                set_attr(self, "grain", grain)
            if reflection is not _MAT_REFLECTION:
                set_attr(self, "reflection", reflection)
            return
        set_attr = object.__setattr__
        set_attr(self, "color", color)
        if roughness is not _MAT_ROUGHNESS:
            set_attr(self, "roughness", roughness)
        if metallic is not _MAT_METALLIC:
            set_attr(self, "metallic", metallic)
        if grain is not _MAT_GRAIN:
            set_attr(self, "grain", grain)
        if reflection is not _MAT_REFLECTION:
            set_attr(self, "reflection", reflection)
        extras = (texture, emissive, emissive_strength, emissive_map,
                  alpha, alpha_mode, alpha_cutoff, alpha_map, transmission,
                  ior, thickness, attenuation_color, normal_map,
                  normal_strength, ao_map, ao_strength, occlusion,
                  double_sided, roughness_map, metallic_map, mapping,
                  triplanar_scale, triplanar_blend, procedural)
        for name, value, default in zip(
                ("texture", "emissive", "emissive_strength", "emissive_map",
                 "alpha", "alpha_mode", "alpha_cutoff", "alpha_map",
                 "transmission", "ior", "thickness", "attenuation_color",
                 "normal_map", "normal_strength", "ao_map", "ao_strength",
                 "occlusion", "double_sided", "roughness_map",
                 "metallic_map", "mapping", "triplanar_scale",
                 "triplanar_blend", "procedural"),
                extras, _MAT_EXTRA_DEFAULTS):
            if value is not default:
                set_attr(self, name, value)
        self.__post_init__()

    def __post_init__(self):
        # Full validation (any non-default field past `reflection`).
        # Order and messages are the pre-wave25 ones; bounded range
        # checks need no isfinite, as nan/inf fail them.
        _hex_cached(self.color, "color")
        _hex_cached(self.emissive, "emissive")
        _hex_cached(self.attenuation_color, "attenuation_color")
        if not (0 <= self.roughness <= 1 and 0 <= self.metallic <= 1
                and 0 <= self.grain <= 1 and 0 <= self.reflection <= 1
                and 0 <= self.alpha <= 1 and 0 <= self.alpha_cutoff <= 1
                and 0 <= self.transmission <= 1
                and 0 <= self.ao_strength <= 1
                and 0 <= self.occlusion <= 1):
            raise ValueError("roughness, metallic, grain, reflection, alpha, alpha_cutoff, "
                             "transmission, ao_strength and occlusion must lie between 0 and 1")
        if not 0 <= self.emissive_strength <= 100:
            raise ValueError("emissive_strength must lie between 0 and 100")
        if not 1.0 <= self.ior <= 2.5:
            raise ValueError("ior must lie between 1.0 and 2.5")
        if not 0 <= self.thickness <= 10:
            raise ValueError("thickness must lie between 0 and 10")
        if not 0 <= self.normal_strength <= 4:
            raise ValueError("normal_strength must lie between 0 and 4")
        if not isinstance(self.double_sided, bool):
            raise ValueError("double_sided must be a bool")
        if type(self.alpha_mode) is not str or self.alpha_mode not in ("opaque", "mask", "blend"):
            mode = str(self.alpha_mode).lower()
            if mode not in ("opaque", "mask", "blend"):
                raise ValueError("alpha_mode must be 'opaque', 'mask' or 'blend'")
            object.__setattr__(self, "alpha_mode", mode)
        for name in ("texture", "emissive_map", "alpha_map", "normal_map",
                     "ao_map", "roughness_map", "metallic_map"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Texture):
                raise ValueError(f"{name} must be an ashen_core Texture or None; "
                                 "colour multiplies the texel, so use #ffffff for the raw image")
        if type(self.mapping) is not str or self.mapping not in ("uv", "triplanar"):
            mapping = str(self.mapping).lower()
            if mapping not in ("uv", "triplanar"):
                raise ValueError("mapping must be 'uv' or 'triplanar'")
            object.__setattr__(self, "mapping", mapping)
        if not 0 < self.triplanar_scale <= 1000:
            raise ValueError("triplanar_scale must lie in (0, 1000]")
        if not 1 <= self.triplanar_blend <= 32:
            raise ValueError("triplanar_blend must lie in [1, 32]")
        if self.procedural is not None \
                and not isinstance(self.procedural, ProceduralNode):
            raise ValueError("procedural must be an ashen_core ProceduralNode or None")

    @property
    def maps(self):
        """(albedo, emissive, normal, ao, alpha, roughness, metallic)
        textures, any may be None."""
        return (self.texture, self.emissive_map, self.normal_map,
                self.ao_map, self.alpha_map, self.roughness_map,
                self.metallic_map)

    @property
    def surface_params(self):
        """Hashable per-draw surface state beyond the packed vertices:
        (mapping, triplanar_scale, triplanar_blend, procedural params).
        The renderer groups/uniforms by this, so two materials sharing
        maps but differing here never merge into one draw."""
        return (self.mapping, float(self.triplanar_scale),
                float(self.triplanar_blend),
                self.procedural.params if self.procedural else None)

    @property
    def is_transparent(self):
        return self.alpha_mode == "blend" or self.transmission > 0

    def linear_rgb(self):
        return _hex_linear(self.color, "color")

    def emissive_rgb(self):
        return _hex_linear(self.emissive, "emissive")

    def attenuation_rgb(self):
        return _hex_linear(self.attenuation_color, "attenuation_color")


@dataclass(frozen=True, slots=True, init=False)  # wave34: speed + RAM
class Camera:
    eye: tuple
    target: tuple
    fov: float = 45
    near: float = 0.08
    far: float = 250

    def __init__(self, eye, target, fov=45, near=0.08, far=250):
        # Hand-written (dataclass-generated was ~0.95x upstream's
        # identical generated init on this VM); same signature,
        # fields, equality/hash/repr/replace/pickle via dataclass.
        set_attr = object.__setattr__
        set_attr(self, "eye", eye)
        set_attr(self, "target", target)
        set_attr(self, "fov", fov)
        set_attr(self, "near", near)
        set_attr(self, "far", far)

    @classmethod
    def look_at(cls, eye, target, fov=45, near=0.08, far=250):
        # Wave35: slowest comparable op vs upstream (1.146x paired).
        # Exact-class fast path sets the slots directly, skipping the
        # __init__ call; identical values/eq/hash/repr. Subclasses
        # keep the cls(...) path, so an overridden __init__ or extra
        # fields behave exactly as before.
        if cls is not Camera:
            return cls(eye if type(eye) is tuple else tuple(eye),
                       target if type(target) is tuple else tuple(target),
                       fov, near, far)
        obj = object.__new__(cls)
        set_attr = object.__setattr__
        set_attr(obj, "eye", eye if type(eye) is tuple else tuple(eye))
        set_attr(obj, "target",
                 target if type(target) is tuple else tuple(target))
        set_attr(obj, "fov", fov)
        set_attr(obj, "near", near)
        set_attr(obj, "far", far)
        return obj

    @classmethod
    def orbit(cls, target, radius, azimuth, elevation, fov=45):
        if type(radius) not in (int, float, bool) \
                or not math.isfinite(radius) or radius <= 0:
            # Non-plain-number radius: original check, original error.
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("orbit radius must be positive")
        try:
            a = math.radians(float(azimuth))
            e = math.radians(float(elevation))
        except (TypeError, ValueError):
            a, e = np.radians([azimuth, elevation])  # original error
            a, e = float(a), float(e)
        centre = vector(target, "target")
        offset = (radius * math.cos(a) * math.cos(e),
                  radius * math.sin(a) * math.cos(e),
                  radius * math.sin(e))
        eye = (float(centre[0]) + offset[0], float(centre[1]) + offset[1],
               float(centre[2]) + offset[2])
        return cls.look_at(eye, target, fov)

    def matrix(self, aspect):
        if not 0 < self.near < self.far or not 1 < self.fov < 175 or not np.isfinite(self.far):
            raise ValueError("camera needs 0 < near < far and a vertical FOV in (1,175)")
        view = view_matrix(self.eye, self.target)
        focal = 1 / math.tan(math.radians(self.fov) / 2)
        n, f = self.near, self.far
        proj = np.array([[focal/aspect,0,0,0],[0,focal,0,0],[0,0,-(f+n)/(f-n),-2*f*n/(f-n)],[0,0,-1,0]])
        return proj @ view


def view_matrix(eye, target):
    eye = vector(eye, "eye")
    ahead = unit(vector(target, "target") - eye, "view direction")
    up = (0, 1, 0) if abs(ahead[2]) > 0.999 else (0, 0, 1)
    # Cross products in pure math: numpy small-array ops dominate
    # the per-frame CPU cost otherwise.
    ax, ay, az = (float(ahead[0]), float(ahead[1]), float(ahead[2]))
    ux, uy, uz = up
    rx, ry, rz = ay * uz - az * uy, az * ux - ax * uz, ax * uy - ay * ux
    rl = math.sqrt(rx * rx + ry * ry + rz * rz)
    if rl < 1e-9:
        raise ValueError("camera right must have nonzero length")
    rx, ry, rz = rx / rl, ry / rl, rz / rl
    # second axis = cross(right, ahead)
    sx, sy, sz = ry * az - rz * ay, rz * ax - rx * az, rx * ay - ry * ax
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    return np.array([
        [rx, ry, rz, -(rx * ex + ry * ey + rz * ez)],
        [sx, sy, sz, -(sx * ex + sy * ey + sz * ez)],
        [-ax, -ay, -az, ax * ex + ay * ey + az * ez],
        [0.0, 0.0, 0.0, 1.0]])


@dataclass(frozen=True, slots=True)  # wave34: construct speed + RAM
class Sun:
    direction: tuple = (-0.55, -0.55, 0.8)
    power: float = 2.0
    color: tuple = (1.0, 0.86, 0.67)

    def __post_init__(self):
        # Plain-number fast path; anything else takes the original
        # vector()/np.isfinite route so its errors are unchanged.
        if type(self.direction) in (tuple, list) \
                and type(self.color) in (tuple, list) \
                and type(self.power) in (int, float, bool):
            try:
                dx, dy, dz = (float(v) for v in self.direction)
            except (TypeError, ValueError):
                pass
            else:
                if not (math.isfinite(dx) and math.isfinite(dy)
                        and math.isfinite(dz)):
                    raise ValueError(
                        "sun direction requires three finite numbers")
                if math.sqrt(dx * dx + dy * dy + dz * dz) < 1e-9:
                    raise ValueError(
                        "sun direction must have nonzero length")
                if not math.isfinite(self.power) or self.power < 0:
                    raise ValueError("sun intensity and linear color "
                                     "must be nonnegative")
                try:
                    cx, cy, cz = (float(v) for v in self.color)
                except (TypeError, ValueError):
                    pass
                else:
                    if not (math.isfinite(cx) and math.isfinite(cy)
                            and math.isfinite(cz)):
                        raise ValueError(
                            "sun color requires three finite numbers")
                    if cx < 0 or cy < 0 or cz < 0:
                        raise ValueError("sun intensity and linear color "
                                         "must be nonnegative")
                    return
        unit(self.direction, "sun direction")
        if not np.isfinite(self.power) or self.power < 0 or (vector(self.color, "sun color") < 0).any():
            raise ValueError("sun intensity and linear color must be nonnegative")


@dataclass(slots=True)  # wave38: construct speed + RAM (was ~0.99x upstream)
class Instance:
    mesh: Mesh
    material: Material
    position: np.ndarray
    transform: np.ndarray
    casts_shadow: bool


@dataclass
class Scene:
    sun: Sun = field(default_factory=Sun)
    ambient: float = 0.39
    fog: float = 0.009
    horizon: tuple = (0.62, 0.69, 0.68)
    zenith: tuple = (0.10, 0.23, 0.36)
    reflection_z: float | None = None
    surface_time: float = 0.0
    objects: list = field(default_factory=list, init=False)

    def add(self, mesh, material, position=(0,0,0), rotation=(0,0,0), scale=(1,1,1), casts_shadow=True):
        if not isinstance(mesh, Mesh) or not isinstance(material, Material):
            raise TypeError("add requires a Mesh and Material")
        # Plain tuple/list fast path: analytic Rz@Ry@Rx@diag(scale)
        # in pure math instead of four small matrix builds + three
        # matmuls. Validation order (rotation, scale, position) and
        # messages match the original route below, which still
        # handles every other input type (arrays, scalars-as-strings,
        # generators, ...) with its original errors.
        if type(position) in (tuple, list) and type(rotation) in (tuple, list) \
                and (type(scale) in (tuple, list, int, float, bool)):
            try:
                ax, ay, az = (float(v) for v in rotation)
                if type(scale) in (tuple, list):
                    sx, sy, sz = (float(v) for v in scale)
                else:
                    sx = sy = sz = float(scale)
                px, py, pz = (float(v) for v in position)
            except (TypeError, ValueError):
                pass
            else:
                if not (math.isfinite(ax) and math.isfinite(ay)
                        and math.isfinite(az)):
                    raise ValueError(
                        "rotation requires three finite numbers")
                if not (math.isfinite(sx) and math.isfinite(sy)
                        and math.isfinite(sz)) or sx <= 0 or sy <= 0 \
                        or sz <= 0:
                    raise ValueError("scale must be finite and positive")
                if not (math.isfinite(px) and math.isfinite(py)
                        and math.isfinite(pz)):
                    raise ValueError(
                        "position requires three finite numbers")
                if ax == 0.0 and ay == 0.0 and az == 0.0:
                    transform = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0],
                                          [0.0, 0.0, sz]])
                else:
                    rx, ry, rz = (math.radians(ax), math.radians(ay),
                                  math.radians(az))
                    cx, cy, cz = math.cos(rx), math.cos(ry), math.cos(rz)
                    nx, ny, nz = math.sin(rx), math.sin(ry), math.sin(rz)
                    transform = np.array([
                        [(cz * cy) * sx,
                         (cz * ny * nx - nz * cx) * sy,
                         (cz * ny * cx + nz * nx) * sz],
                        [(nz * cy) * sx,
                         (nz * ny * nx + cz * cx) * sy,
                         (nz * ny * cx - cz * nx) * sz],
                        [-ny * sx, (cy * nx) * sy, (cy * cx) * sz]])
                instance = Instance(mesh, material,
                                    np.array((px, py, pz)), transform,
                                    bool(casts_shadow))
                self.objects.append(instance)
                return instance
        angles = np.radians(vector(rotation, "rotation"))
        sx, sy, sz = np.sin(angles)
        cx, cy, cz = np.cos(angles)
        rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
        sizes = np.full(3, scale, dtype=float) if np.isscalar(scale) else vector(scale, "scale")
        if not np.isfinite(sizes).all() or np.any(sizes <= 0):
            raise ValueError("scale must be finite and positive")
        instance = Instance(mesh, material, vector(position, "position"), rz @ ry @ rx @ np.diag(sizes), bool(casts_shadow))
        self.objects.append(instance)
        return instance
