"""pbr_raster: advanced raster PBR for AI agents (CPU, numpy only).

A deferred rasterizer with the full modern PBR stack, no GPU needed:

    from pbr_raster import (Scene, Camera, PBRMaterial, sphere, plane, box,
                            DirectionalLight, Environment, render)
    scene = Scene(env=Environment.procedural_sky(sun_dir=(0.4, 0.6, 0.3)))
    scene.add(sphere(0.5), PBRMaterial("#c9973f", roughness=0.25, metallic=1.0),
              position=(0, 0.5, 0))
    scene.add(plane(20), PBRMaterial("#22262c", roughness=0.18), position=(0, 0, 0))
    scene.light = DirectionalLight(direction=(0.4, 0.6, 0.3), intensity=3.0)
    out = render(scene, Camera(position=(0, 1.6, 4.5), look_at=(0, 0.5, 0)),
                 width=960, height=540)
    out["image"]   # uint8 sRGB beauty
    out["passes"]  # albedo / normal / depth / ssao / ssr / bloom / hdr ...

Pipeline (each stage is a real implementation, not a fake):
  1. G-buffer rasterization: perspective-correct interpolation, depth test,
     backface culling. Buffers: albedo, normal, roughness, metallic,
     emissive, world pos, view pos, linear depth.
  2. Cook-Torrance GGX direct lighting: Trowbridge-Reitz D, Smith geometry
     (Schlick-GGX), Schlick Fresnel. Directional light with a PCF shadow
     map + any number of point lights (inverse-square falloff).
  3. Image-based lighting, split-sum (Karis 2013): GGX importance-sampled
     prefiltered environment mip chain + integrated BRDF LUT (scale/bias)
     + cosine-convolved irradiance map for diffuse.
  4. SSAO: hemisphere kernel in tangent space, range check, blur.
  5. SSR: view-space ray marching against the depth buffer with binary
     refinement, thickness test, edge/distance/fresnel fading.
  6. Bloom: soft-knee threshold, progressive downsample chain, tent
     upsample composite.
  7. ACES filmic tonemapping (Narkowicz fit) + exposure + sRGB output.
     Reinhard / linear also available for comparison.

Conventions: metres, Y-up, linear HDR internally, sRGB hex albedo in.
glTF 2.0 geometry in as-is: CCW front faces (winding agrees with
vertex normals), UV origin top-left with v growing downward, REPEAT
texture wrap by default (PBRMaterial.texture_wrap="clamp" to pin).
Honest limits: CPU rasterizer (keep scenes < ~200k tris, res <= 1280x720
for interactive-ish times); SSR only reflects what is on screen; SSAO is
screen-space (halos possible at depth edges); transmission is
screen-space refraction (Eevee class: refracts only on-screen content);
TAA via render_taa (Halton jitter + reprojection + neighbourhood clamp);
probes/light cache via bake_light_cache (one-bounce SH grid, static bake).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "PBRMaterial", "Mesh", "sphere", "plane", "box", "cylinder",
    "Camera", "DirectionalLight", "PointLight", "Environment", "Scene",
    "render", "render_taa", "TAAAccumulator", "bake_light_cache",
    "contact_shadow_pass", "point_contact_shadow",
    "transmission_pass", "light_shafts_pass", "render_png",
    "preview_render",
    "aces_tonemap", "srgb_to_linear", "linear_to_srgb",
    "ggx_d", "smith_g", "fresnel_schlick", "brdf_lut", "save_png",
]

# ---------------------------------------------------------------- colour

def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _hex_linear(h):
    h = h.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"colour must be 6 hex digits, got {h!r}")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0
    return srgb_to_linear(rgb)


def aces_tonemap(x):
    """ACES filmic approximation (Krzysztof Narkowicz). x: linear HDR."""
    x = np.clip(x, 0.0, None)
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
                   0.0, 1.0)


# ---------------------------------------------------------------- BRDF

def ggx_d(ndoth, roughness):
    a = roughness * roughness
    a2 = a * a
    d = ndoth * ndoth * (a2 - 1.0) + 1.0
    return a2 / (math.pi * d * d)


def _schlick_ggx(ndotx, roughness):
    k = (roughness + 1.0) ** 2 / 8.0          # direct-light remap
    return ndotx / (ndotx * (1.0 - k) + k)


def smith_g(ndotv, ndotl, roughness):
    return _schlick_ggx(ndotv, roughness) * _schlick_ggx(ndotl, roughness)


def fresnel_schlick(cos_theta, f0):
    return f0 + (1.0 - f0) * np.power(1.0 - np.clip(cos_theta, 0, 1), 5.0)


def _fresnel_roughness(cos_theta, f0, roughness):
    fmax = np.maximum(1.0 - roughness, f0)
    return f0 + (fmax - f0) * np.power(1.0 - np.clip(cos_theta, 0, 1), 5.0)


# ---------------------------------------------------------------- meshes

def _finite_rows(name, value, cols, rows=None):
    """Coerce ``value`` to an (n, cols) float array, failing cleanly.

    NaN/Inf must be rejected here, at the API boundary: left in, they
    surface deep in the rasterizer as a cryptic ``cannot convert float
    NaN to integer`` (audit MED-3)."""
    if value is None:
        raise ValueError(
            f"Mesh.{name} is required, got None; fix: pass an "
            f"(n,{cols}) array of finite numbers")
    try:
        arr = np.asarray(value)
        if arr.dtype == object or np.iscomplexobj(arr):
            raise TypeError("not a real numeric array")
        arr = arr.astype(float, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Mesh.{name} must be an (n,{cols}) array of finite "
            f"numbers, got {type(value).__name__}: {exc}") from None
    if arr.ndim != 2 or arr.shape[1] != cols:
        raise ValueError(
            f"Mesh.{name} must have shape (n,{cols}), got {arr.shape}")
    if rows is not None and arr.shape[0] != rows:
        raise ValueError(
            f"Mesh.{name} must have one row per vertex ({rows}), "
            f"got {arr.shape[0]}")
    bad = ~np.isfinite(arr)
    if bad.any():
        first = int(np.argmax(bad.any(axis=1)))
        raise ValueError(
            f"Mesh.{name} contains NaN or infinite values "
            f"({int(bad.sum())} bad component(s), first at vertex "
            f"{first}: {arr[first].tolist()}); fix: replace or drop "
            f"the non-finite vertices before rendering")
    return arr


def _compute_normals(positions, indices):
    """Area-weighted vertex normals from triangle winding.

    Degenerate triangles contribute nothing; vertices left with a
    zero normal (unreferenced or only in degenerate faces) get +Y so
    shading stays finite instead of dividing by zero."""
    normals = np.zeros_like(positions, dtype=float)
    if len(indices):
        tris = positions[indices]                    # (m,3,3)
        face = np.cross(tris[:, 1] - tris[:, 0],
                        tris[:, 2] - tris[:, 0])     # 2*area weighted
        for corner in range(3):
            np.add.at(normals, indices[:, corner], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    ok = length[:, 0] > 0
    normals[ok] /= length[ok]
    normals[~ok] = (0.0, 1.0, 0.0)
    return normals


def _validate_mesh(mesh):
    """Validate/normalise a mesh in place; return it.

    Runs in ``Mesh.__post_init__`` and again at the top of
    ``render()``, so a mesh mutated after construction (or a
    duck-typed mesh placed in ``scene._items`` directly) still fails
    with a clean ValueError instead of a rasterizer crash, and
    ``normals=None`` auto-computes (audit MED-2/MED-3)."""
    positions = _finite_rows("positions", getattr(mesh, "positions", None), 3)
    mesh.positions = positions
    n = len(positions)
    indices = getattr(mesh, "indices", None)
    if indices is None:                              # triangle soup
        if n % 3:
            raise ValueError(
                f"Mesh.indices is None and positions is not a triangle "
                f"soup ({n} vertices is not a multiple of 3); fix: "
                f"pass indices=(m,3) or one vertex per triangle corner")
        indices = np.arange(n, dtype=np.int64).reshape(-1, 3)
    else:
        try:
            raw = np.asarray(indices)
            if raw.size == 0:
                raw = raw.reshape(0, 3)
            if raw.ndim != 2 or raw.shape[1] != 3:
                raise ValueError(
                    f"Mesh.indices must have shape (m,3), got {raw.shape}")
            if not np.issubdtype(raw.dtype, np.integer):
                as_float = raw.astype(float)
                if not np.isfinite(as_float).all() or \
                        not (as_float == np.floor(as_float)).all():
                    raise ValueError(
                        "Mesh.indices must contain finite integers, "
                        "got non-integer or NaN/infinite values")
                raw = as_float.astype(np.int64)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and \
                    str(exc).startswith("Mesh.indices"):
                raise
            raise ValueError(
                f"Mesh.indices must be an (m,3) array of vertex "
                f"indices: {exc}") from None
        indices = raw
        if len(indices) and (indices.min() < 0 or indices.max() >= n):
            raise ValueError(
                f"Mesh.indices out of range for {n} vertices: "
                f"min={int(indices.min())}, max={int(indices.max())}; "
                f"fix: indices must satisfy 0 <= i < {n}")
    mesh.indices = indices
    normals = getattr(mesh, "normals", None)
    mesh.normals = (_compute_normals(positions, indices)
                    if normals is None
                    else _finite_rows("normals", normals, 3, rows=n))
    uvs = getattr(mesh, "uvs", None)
    mesh.uvs = None if uvs is None else _finite_rows("uvs", uvs, 2, rows=n)
    return mesh


@dataclass
class Mesh:
    positions: np.ndarray          # (n,3) float, finite
    normals: np.ndarray = None     # (n,3); None = auto-compute from faces
    indices: np.ndarray = None     # (m,3) int; None = triangle soup
    uvs: np.ndarray = None         # optional (n,2) glTF TEXCOORD_0

    def __post_init__(self):
        _validate_mesh(self)

    def transformed(self, position=(0, 0, 0), scale=1.0, rotate_y=0.0):
        p = self.positions * np.asarray(scale, float)
        n = self.normals.copy()
        if rotate_y:
            c, s = math.cos(rotate_y), math.sin(rotate_y)
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            p, n = p @ R.T, n @ R.T
        return Mesh(p + np.asarray(position, float), n, self.indices,
                    None if self.uvs is None else self.uvs)


def sphere(radius=0.5, segments=48, rings=32):
    pos, nor, idx = [], [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(segments + 1):
            th = 2 * math.pi * s / segments
            d = np.array([math.sin(phi) * math.cos(th), math.cos(phi),
                          math.sin(phi) * math.sin(th)])
            pos.append(d * radius); nor.append(d)
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s; b = a + segments + 1
            # glTF CCW front face: winding agrees with outward normals
            idx += [(a, a + 1, b), (b, a + 1, b + 1)]
    return Mesh(np.array(pos), np.array(nor), np.array(idx))


def plane(size=10.0):
    h = size / 2
    pos = np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h], [-h, 0, h]], float)
    nor = np.tile([0, 1, 0], (4, 1)).astype(float)
    return Mesh(pos, nor, np.array([(0, 2, 1), (0, 3, 2)]))


def box(size=(1, 1, 1)):
    sx, sy, sz = [v / 2 for v in size]
    faces = [  # normal, 4 corners (CCW from outside)
        ((0, 0, 1), [(-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]),
        ((0, 0, -1), [(sx, -sy, -sz), (-sx, -sy, -sz), (-sx, sy, -sz), (sx, sy, -sz)]),
        ((1, 0, 0), [(sx, -sy, sz), (sx, -sy, -sz), (sx, sy, -sz), (sx, sy, sz)]),
        ((-1, 0, 0), [(-sx, -sy, -sz), (-sx, -sy, sz), (-sx, sy, sz), (-sx, sy, -sz)]),
        ((0, 1, 0), [(-sx, sy, sz), (sx, sy, sz), (sx, sy, -sz), (-sx, sy, -sz)]),
        ((0, -1, 0), [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, -sy, sz), (-sx, -sy, sz)]),
    ]
    pos, nor, idx = [], [], []
    for n, corners in faces:
        base = len(pos)
        pos += corners; nor += [n] * 4
        idx += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return Mesh(np.array(pos, float), np.array(nor, float), np.array(idx))


def cylinder(radius=0.5, height=1.0, segments=40):
    pos, nor, idx = [], [], []
    hh = height / 2
    for s in range(segments + 1):
        th = 2 * math.pi * s / segments
        d = np.array([math.cos(th), 0, math.sin(th)])
        pos += [d * radius + [0, -hh, 0], d * radius + [0, hh, 0]]
        nor += [d, d]
    for s in range(segments):
        a = 2 * s
        idx += [(a, a + 1, a + 2), (a + 1, a + 3, a + 2)]
    for sign, y in ((1, hh), (-1, -hh)):                    # caps
        base = len(pos)
        pos.append([0, y, 0]); nor.append([0, sign, 0])
        for s in range(segments + 1):
            th = 2 * math.pi * s / segments
            pos.append([radius * math.cos(th), y, radius * math.sin(th)])
            nor.append([0, sign, 0])
        for s in range(segments):
            tri = (base, base + 1 + s, base + 2 + s)
            # ring runs x->z, so the raw fan faces -Y: reverse for +Y cap
            idx.append(tri[::-1] if sign > 0 else tri)
    return Mesh(np.array(pos, float), np.array(nor, float), np.array(idx))


# ---------------------------------------------------------------- scene

@dataclass
class PBRMaterial:
    color: str = "#ffffff"          # sRGB hex albedo (tint if textured)
    roughness: float = 0.5
    metallic: float = 0.0
    emissive: str = "#000000"
    emissive_strength: float = 0.0
    # Optional glTF-style maps, uint8 (H,W,3), row 0 = v 0 (top):
    # base colour is sRGB; metallic-roughness is linear data
    # (G=roughness, B=metallic, R ignored); normal is tangent-space
    # OpenGL convention.  Mesh.uvs required when any map is set.
    base_color_texture: np.ndarray = None
    metallic_roughness_texture: np.ndarray = None
    normal_texture: np.ndarray = None
    normal_scale: float = 1.0
    double_sided: bool = False     # glTF doubleSided: render backfaces
    texture_wrap: str = "repeat"   # glTF sampler default; or "clamp"
    # KHR_materials_transmission / _ior / _volume (wave26, A14-1):
    # transmission 1 = glass-like screen-space refraction in render();
    # thickness (m) scales the refraction offset + attenuation tint.
    transmission: float = 0.0
    ior: float = 1.5
    thickness: float = 0.5

    def __post_init__(self):
        for name in ("roughness", "metallic", "transmission"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0,1], got {v}")
        for name in ("base_color_texture", "metallic_roughness_texture",
                     "normal_texture"):
            tex = getattr(self, name)
            if tex is not None:
                tex = np.asarray(tex)
                if tex.ndim != 3 or tex.shape[2] < 3 or min(tex.shape[:2]) < 1:
                    raise ValueError(
                        f"{name} must be (H,W,3+), got {tex.shape}; "
                        f"fix: pass an RGB image array")
                setattr(self, name, np.ascontiguousarray(tex[..., :3]))
        if self.texture_wrap not in ("repeat", "clamp"):
            raise ValueError(
                f"texture_wrap must be 'repeat' or 'clamp', "
                f"got {self.texture_wrap!r}")
        if not 1.0 <= self.ior <= 2.5:
            raise ValueError(f"ior must be in [1,2.5], got {self.ior}")
        if self.thickness < 0:
            raise ValueError(f"thickness must be >= 0, got {self.thickness}")
        self.albedo = _hex_linear(self.color)
        self.emissive_rgb = _hex_linear(self.emissive) * self.emissive_strength

    @property
    def textured(self):
        return any(t is not None for t in (
            self.base_color_texture, self.metallic_roughness_texture,
            self.normal_texture))


def _sample_texture(tex, uv, wrap="repeat"):
    """Bilinear sample; uv (...,2) -> float RGB in [0,1].

    glTF UV origin is top-left, matching image row order, so v=0 is
    the top row (row 0) and v grows downward -- no V flip.  The glTF
    sampler default is REPEAT on both axes, so UVs outside [0,1]
    (tiled assets, negative UVs) wrap; ``wrap="clamp"`` instead pins
    to the edge texels (no opposite-edge bleed at v=0/1)."""
    h, w = tex.shape[:2]
    if wrap == "clamp":
        x = np.clip(uv[..., 0], 0.0, 1.0) * w - 0.5
        y = np.clip(uv[..., 1], 0.0, 1.0) * h - 0.5
        x = np.clip(x, 0.0, w - 1.0)
        y = np.clip(y, 0.0, h - 1.0)
    else:
        x = (uv[..., 0] % 1.0) * w - 0.5
        y = (uv[..., 1] % 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0m, x1m, y0m, y1m = x0 % w, (x0 + 1) % w, y0 % h, (y0 + 1) % h
    # convert only the sampled texels, never the whole map (this runs
    # per triangle; a 1K map converted per call dominated render time)
    scale = 1.0 / 255.0 if tex.dtype == np.uint8 else 1.0
    top = tex[y0m, x0m].astype(np.float64) * (1 - fx) \
        + tex[y0m, x1m].astype(np.float64) * fx
    bot = tex[y1m, x0m].astype(np.float64) * (1 - fx) \
        + tex[y1m, x1m].astype(np.float64) * fx
    return np.clip((top * (1 - fy) + bot * fy) * scale, 0.0, 1.0)


@dataclass
class Camera:
    position: tuple = (0, 1.6, 4.5)
    look_at: tuple = (0, 0.5, 0)
    fov_deg: float = 45.0
    jitter: tuple = (0.0, 0.0)   # sub-pixel projection offset (TAA)

    def basis(self):
        eye = np.asarray(self.position, float)
        fwd = np.asarray(self.look_at, float) - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return eye, right, up, fwd


@dataclass
class DirectionalLight:
    direction: tuple = (0.4, 0.6, 0.3)   # toward the light
    color: tuple = (1.0, 0.95, 0.88)
    intensity: float = 3.0
    shadows: bool = True


@dataclass
class PointLight:
    position: tuple = (0, 2, 0)
    color: tuple = (1.0, 1.0, 1.0)
    intensity: float = 10.0              # candela-ish; /d^2 falloff


# ---------------------------------------------------------------- environment

def _dir_to_uv(d):
    """Directions (...,3) -> equirect uv in [0,1]."""
    u = 0.5 + np.arctan2(d[..., 2], d[..., 0]) / (2 * math.pi)
    v = np.arccos(np.clip(d[..., 1], -1, 1)) / math.pi
    return u, v


def _sample_equirect(img, dirs):
    h, w = img.shape[:2]
    u, v = _dir_to_uv(dirs)
    x = u * w - 0.5                       # u in [0,1]: wrap by hand
    x = np.where(x < 0, x + w, x)
    y = np.clip(v * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(int) % w, np.floor(y).astype(int)
    x1, y1 = (x0 + 1) % w, np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) +
            (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def _hammersley(n):
    bits = np.arange(n, dtype=np.uint32)
    bits = (bits << 16) | (bits >> 16)
    bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
    bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
    bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F) >> 4)
    bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)
    return np.stack([np.arange(n) / n, bits / 2 ** 32], axis=1)


def _tangent_frame(n):
    """n (...,3) -> tangent, bitangent (...,3)."""
    up = np.where(np.abs(n[..., 1:2]) < 0.999, [0, 1, 0], [1, 0, 0]).astype(float)
    t = np.cross(up, n); t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
    return t, np.cross(n, t)


# Split-sum IBL data is expensive to build (~seconds) and depends only
# on the environment image, so it is cached across Environment
# instances keyed by image content: a fresh Scene/Environment per
# frame (the usual video loop) must not rebuild it every frame.
# Bounded: a handful of environments, images up to 32 MiB.
_IBL_CACHE = {}
_DEFAULT_ENV_CACHE = {}


def _env_cache_key(img):
    if img.nbytes > 32 * 1024 * 1024:
        return None
    import hashlib
    return (img.shape,
            hashlib.blake2b(np.ascontiguousarray(img),
                            digest_size=16).digest())


def _ibl_cache_get(kind, img, params):
    key = _env_cache_key(img)
    if key is None:
        return None, None
    full = (kind, params, key)
    return full, _IBL_CACHE.get(full)


def _ibl_cache_put(full, value):
    if full is None:
        return
    if len(_IBL_CACHE) >= 8:
        _IBL_CACHE.clear()
    _IBL_CACHE[full] = value


def _default_environment(sun_dir):
    """Cached procedural sky for render()'s env=None default, keyed by
    sun direction -- rebuilding it (and its IBL) per fresh Scene was
    the ~seconds-per-frame fixed overhead."""
    key = tuple(round(float(v), 6) for v in sun_dir)
    env = _DEFAULT_ENV_CACHE.get(key)
    if env is None:
        if len(_DEFAULT_ENV_CACHE) >= 4:
            _DEFAULT_ENV_CACHE.clear()
        env = Environment.procedural_sky(sun_dir=sun_dir)
        _DEFAULT_ENV_CACHE[key] = env
    return env


class Environment:
    """HDR equirect environment + split-sum IBL data (built lazily,
    cached across instances with identical image content)."""

    def __init__(self, equirect):
        self.img = np.asarray(equirect, dtype=np.float64)
        self._prefiltered = None
        self._irradiance = None

    @classmethod
    def procedural_sky(cls, sun_dir=(0.4, 0.6, 0.3), sun_intensity=18.0,
                       zenith=(0.07, 0.17, 0.45), horizon=(0.52, 0.60, 0.72),
                       ground=(0.045, 0.04, 0.035), width=512):
        h, w = width // 2, width
        v = (np.arange(h) + 0.5) / h
        u = (np.arange(w) + 0.5) / w
        phi, theta = v * math.pi, (u - 0.5) * 2 * math.pi
        d = np.stack([np.sin(phi)[:, None] * np.cos(theta)[None, :],
                      np.cos(phi)[:, None] * np.ones((1, w)),
                      np.sin(phi)[:, None] * np.sin(theta)[None, :]], axis=-1)
        t = np.clip(d[..., 1:2], 0, 1) ** 0.55
        sky = np.array(horizon) * (1 - t) + np.array(zenith) * t
        gnd = np.array(ground) * (0.7 + 0.3 * np.clip(-d[..., 1:2], 0, 1))
        img = np.where(d[..., 1:2] > 0, sky, gnd)
        sun = np.asarray(sun_dir, float); sun /= np.linalg.norm(sun)
        cosang = d @ sun
        img += (np.clip(cosang, 0, 1) ** 900)[..., None] * sun_intensity \
            * np.array([1.0, 0.92, 0.80])
        img += (np.clip(cosang, 0, 1) ** 8)[..., None] * 0.35 \
            * np.array([1.0, 0.85, 0.65])          # warm halo
        return cls(img)

    # -- split-sum part 1: GGX-prefiltered mip chain ---------------------
    def prefiltered(self, levels=6, samples=256):
        if self._prefiltered is not None:
            return self._prefiltered
        cache_key, cached = _ibl_cache_get(
            "prefiltered", self.img, (levels, samples))
        if cached is not None:
            self._prefiltered = cached
            return cached
        mips = [self.img]
        for level in range(1, levels):
            # Broader lobes converge with far fewer samples (and the
            # wrap-blur below removes the rest): taper per level
            # instead of paying `samples` at every mip.  Default:
            # 128/64/32/32/32 instead of 256 x5 (~half the build).
            n_samp = max(32, (samples // 2) >> (level - 1))
            xi = _hammersley(n_samp)
            rough = level / (levels - 1)
            h_mip = max(8, self.img.shape[0] >> level)
            w_mip = h_mip * 2
            v = (np.arange(h_mip) + 0.5) / h_mip
            u = (np.arange(w_mip) + 0.5) / w_mip
            phi, theta = v * math.pi, (u - 0.5) * 2 * math.pi
            N = np.stack([np.sin(phi)[:, None] * np.cos(theta)[None, :],
                          np.cos(phi)[:, None] * np.ones((1, w_mip)),
                          np.sin(phi)[:, None] * np.sin(theta)[None, :]], axis=-1)
            T, B = _tangent_frame(N)
            a = rough * rough
            phi_s = 2 * math.pi * xi[:, 0]
            cos_t = np.sqrt((1 - xi[:, 1]) / (1 + (a * a - 1) * xi[:, 1]))
            sin_t = np.sqrt(1 - cos_t ** 2)
            hx = (np.cos(phi_s) * sin_t).astype(np.float32)
            hy = (np.sin(phi_s) * sin_t).astype(np.float32)
            hz = cos_t.astype(np.float32)
            mip = np.zeros((h_mip, w_mip, 3))
            for r0 in range(0, h_mip, 8):          # row chunks: bounded RAM
                Nc = N[r0:r0 + 8].astype(np.float32)
                Tc, Bc = T[r0:r0 + 8].astype(np.float32), B[r0:r0 + 8].astype(np.float32)
                H = hx[None, None, :, None] * Tc[:, :, None, :] \
                    + hy[None, None, :, None] * Bc[:, :, None, :] \
                    + hz[None, None, :, None] * Nc[:, :, None, :]
                L = 2 * (Nc[:, :, None, :] * H).sum(-1, keepdims=True) * H \
                    - Nc[:, :, None, :]
                ndotl = np.clip((Nc[:, :, None, :] * L).sum(-1), 0, None)
                cols = _sample_equirect(self.img, L.reshape(-1, 3)).reshape(
                    Nc.shape[0], w_mip, n_samp, 3)
                mip[r0:r0 + 8] = (cols * ndotl[..., None]).sum(2) \
                    / np.maximum(ndotl.sum(2, keepdims=True), 1e-6)
            for _ in range(2):               # wrap-blur kills sample noise
                mip = (mip + np.roll(mip, 1, 1) + np.roll(mip, -1, 1)
                       + np.roll(mip, 1, 0) + np.roll(mip, -1, 0)) / 5.0
            mips.append(mip)
        self._prefiltered = mips
        _ibl_cache_put(cache_key, mips)
        return mips

    def sample_prefiltered(self, dirs, roughness):
        mips = self.prefiltered()
        level = np.clip(roughness, 0, 1) * (len(mips) - 1)
        lo = np.floor(level).astype(int)
        frac = (level - lo)[..., None]
        out = np.zeros(dirs.shape)
        # Group by the mip levels actually present (often one) and
        # sample lo/hi per group: 2 equirect samples per pixel, no
        # full-frame mask scan per level.
        for lv in np.unique(lo):
            m = lo == lv
            f = frac[m]
            s = _sample_equirect(mips[lv], dirs[m]) * (1 - f)
            if lv + 1 < len(mips) and f.any():
                s = s + _sample_equirect(mips[lv + 1], dirs[m]) * f
            out[m] = s
        return out

    # -- diffuse irradiance (cosine convolution) --------------------------
    def irradiance(self, samples=256):
        if self._irradiance is not None:
            return self._irradiance
        cache_key, cached = _ibl_cache_get(
            "irradiance", self.img, (samples,))
        if cached is not None:
            self._irradiance = cached
            return cached
        h, w = 32, 64
        v = (np.arange(h) + 0.5) / h
        u = (np.arange(w) + 0.5) / w
        phi, theta = v * math.pi, (u - 0.5) * 2 * math.pi
        N = np.stack([np.sin(phi)[:, None] * np.cos(theta)[None, :],
                      np.cos(phi)[:, None] * np.ones((1, w)),
                      np.sin(phi)[:, None] * np.sin(theta)[None, :]], axis=-1)
        T, B = _tangent_frame(N)
        xi = _hammersley(samples)
        phi_s = 2 * math.pi * xi[:, 0]
        cos_t = np.sqrt(1 - xi[:, 1]); sin_t = np.sqrt(xi[:, 1])
        L = (np.cos(phi_s) * sin_t)[:, None] * T[:, :, None, :] \
            + (np.sin(phi_s) * sin_t)[:, None] * B[:, :, None, :] \
            + cos_t[:, None] * N[:, :, None, :]
        cols = _sample_equirect(self.img, L.reshape(-1, 3)).reshape(h, w, samples, 3)
        self._irradiance = cols.mean(2) * math.pi   # E = pi * mean(L) for cosine pdf
        _ibl_cache_put(cache_key, self._irradiance)
        return self._irradiance

    def sample_irradiance(self, normals):
        return _sample_equirect(self.irradiance(), normals)

    def background(self, dirs):
        return _sample_equirect(self.img, dirs)


_LUT = None


def brdf_lut(size=128, samples=512):
    """Split-sum part 2: integrated BRDF scale/bias, indexed [rough, ndotv]."""
    global _LUT
    if _LUT is not None and _LUT.shape[0] == size:
        return _LUT
    xi = _hammersley(samples)
    ndotv = (np.arange(size) + 0.5) / size
    rough = (np.arange(size) + 0.5) / size
    V = np.stack([np.sqrt(1 - ndotv ** 2), np.zeros(size), ndotv], axis=1)
    lut = np.zeros((size, size, 2))
    for ri, r in enumerate(rough):
        a = r * r
        phi = 2 * math.pi * xi[:, 0]
        cos_t = np.sqrt((1 - xi[:, 1]) / (1 + (a * a - 1) * xi[:, 1]))
        sin_t = np.sqrt(1 - cos_t ** 2)
        H = np.stack([np.cos(phi) * sin_t, np.sin(phi) * sin_t, cos_t], axis=1)
        L = 2 * (V[:, None, :] * H[None]).sum(-1, keepdims=True) * H[None] - V[:, None, :]
        ndotl = np.clip(L[..., 2], 0, None)
        ndoth = np.clip(H[None, :, 2], 0, None)
        vdoth = np.clip((V[:, None, :] * H[None]).sum(-1), 0, None)
        k = a / 2.0                                   # IBL geometry remap
        g = (ndotv[:, None] / (ndotv[:, None] * (1 - k) + k)) * \
            (ndotl / np.maximum(ndotl * (1 - k) + k, 1e-9))
        g_vis = g * vdoth / np.maximum(ndoth * ndotv[:, None], 1e-9)
        fc = (1 - vdoth) ** 5
        valid = ndotl > 0
        lut[ri, :, 0] = np.where(valid, (1 - fc) * g_vis, 0).sum(1) / samples
        lut[ri, :, 1] = np.where(valid, fc * g_vis, 0).sum(1) / samples
    _LUT = lut
    return lut


def _sample_lut(ndotv, roughness):
    lut = brdf_lut()
    size = lut.shape[0]
    x = np.clip(ndotv, 0, 1) * (size - 1)
    y = np.clip(roughness, 0, 1) * (size - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, size - 1), np.minimum(y0 + 1, size - 1)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    return ((lut[y0, x0] * (1 - fx) + lut[y0, x1] * fx) * (1 - fy) +
            (lut[y1, x0] * (1 - fx) + lut[y1, x1] * fx) * fy)


# ---------------------------------------------------------------- scene container

@dataclass
class Scene:
    env: Environment = None
    light: DirectionalLight = field(default_factory=DirectionalLight)
    point_lights: list = field(default_factory=list)
    ibl_intensity: float = 1.0
    _items: list = field(default_factory=list)

    def add(self, mesh, material, position=(0, 0, 0), scale=1.0, rotate_y=0.0):
        self._items.append((mesh.transformed(position, scale, rotate_y), material))
        return self


# ---------------------------------------------------------------- rasterizer

def _rasterize(items, camera, width, height):
    eye, right, up, fwd = camera.basis()
    tan_half = math.tan(math.radians(camera.fov_deg) / 2)
    aspect = width / height
    depth = np.full((height, width), np.inf)
    albedo = np.zeros((height, width, 3))
    normal = np.zeros((height, width, 3))
    rough = np.ones((height, width))
    metal = np.zeros((height, width))
    emissive = np.zeros((height, width, 3))
    wpos = np.zeros((height, width, 3))
    vpos = np.zeros((height, width, 3))
    transmiss = np.zeros((height, width))
    ior_buf = np.full((height, width), 1.5)
    thick_buf = np.zeros((height, width))
    jitter = getattr(camera, "jitter", (0.0, 0.0))

    for mesh, mat in items:
        if mat.textured and mesh.uvs is None:
            raise ValueError(
                "textured PBRMaterial needs Mesh.uvs; fix: pass "
                "uvs=(n,2) TEXCOORD_0 or drop the texture maps")
        rel = mesh.positions - eye
        vx, vy, vz = rel @ right, rel @ up, rel @ fwd     # view space, +z fwd
        uvs = mesh.uvs if mesh.uvs is not None else \
            np.zeros((len(mesh.positions), 2))
        for tri in mesh.indices:
            # Sutherland near-plane clip (z >= 0.05), attrs lerped;
            # vertex = [vx, vy, vz, world_pos(3), normal(3), uv(2)]
            poly = [np.concatenate([[vx[i], vy[i], vz[i]],
                                    mesh.positions[i], mesh.normals[i],
                                    uvs[i]])
                    for i in tri]
            clipped = []
            for a, b in zip(poly, poly[1:] + poly[:1]):
                for cur, nxt in ((a, b),):
                    if cur[2] >= 0.05:
                        clipped.append(cur)
                    if (cur[2] >= 0.05) != (nxt[2] >= 0.05):
                        t = (0.05 - cur[2]) / (nxt[2] - cur[2])
                        clipped.append(cur + (nxt - cur) * t)
            for k in range(1, len(clipped) - 1):
                verts = [clipped[0], clipped[k], clipped[k + 1]]
                _raster_tri(verts, mat, width, height, tan_half, aspect,
                            depth, albedo, normal, rough, metal, emissive,
                            wpos, vpos, transmiss, ior_buf, thick_buf,
                            jitter)
    return dict(depth=depth, albedo=albedo, normal=normal, roughness=rough,
                metallic=metal, emissive=emissive, world_pos=wpos, view_pos=vpos,
                transmission=transmiss, ior=ior_buf, thickness=thick_buf,
                eye=eye, right=right, up=up, fwd=fwd, tan_half=tan_half)


def _raster_tri(verts, mat, width, height, tan_half, aspect, depth, albedo,
                normal, rough, metal, emissive, wpos, vpos,
                transmiss=None, ior_buf=None, thick_buf=None,
                jitter=(0.0, 0.0)):
            vx = np.array([v[0] for v in verts])
            vy = np.array([v[1] for v in verts])
            z = np.array([v[2] for v in verts])
            tri_pos = np.stack([v[3:6] for v in verts])
            tri_nor = np.stack([v[6:9] for v in verts])
            sx = (vx / (z * tan_half * aspect) * 0.5 + 0.5) * width + jitter[0]
            sy = (0.5 - vy / (z * tan_half) * 0.5) * height + jitter[1]
            area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0])
            # glTF 2.0 front faces are CCW in right-handed Y-up space.
            # Screen y grows downward (sy flips view y), so a CCW front
            # face has NEGATIVE signed screen area; positive = backface.
            # (Keeping area > 0 culled every standard glTF front face
            # and rendered meshes inside-out.)
            if area > 0 and getattr(mat, "double_sided", False):
                # backface of a double-sided material: swap winding and
                # flip normals so it shades as the side facing camera
                flipped = [verts[0].copy(), verts[2].copy(),
                           verts[1].copy()]
                for v in flipped:
                    v[6:9] *= -1.0
                return _raster_tri(flipped, mat, width, height, tan_half,
                                   aspect, depth, albedo, normal, rough,
                                   metal, emissive, wpos, vpos,
                                   transmiss, ior_buf, thick_buf, jitter)
            if area >= 0:                                  # backface / degenerate
                return
            x0, x1 = max(0, int(sx.min())), min(width - 1, int(sx.max()) + 1)
            y0, y1 = max(0, int(sy.min())), min(height - 1, int(sy.max()) + 1)
            if x1 < x0 or y1 < y0:
                return
            gx = (np.arange(x0, x1 + 1) + 0.5)[None, :]
            gy = (np.arange(y0, y1 + 1) + 0.5)[:, None]
            w0 = ((sx[1] - gx) * (sy[2] - gy) - (sx[2] - gx) * (sy[1] - gy)) / area
            w1 = ((sx[2] - gx) * (sy[0] - gy) - (sx[0] - gx) * (sy[2] - gy)) / area
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                return
            inv_z = w0 / z[0] + w1 / z[1] + w2 / z[2]      # perspective-correct
            frag_z = 1.0 / np.maximum(inv_z, 1e-9)
            sub_depth = depth[y0:y1 + 1, x0:x1 + 1]
            hit = inside & (frag_z < sub_depth)
            if not hit.any():
                return
            # Interpolate attributes at hit pixels only, not the
            # whole bounding box (big triangles: most of the box).
            bary = np.stack([(w0 / z[0])[hit], (w1 / z[1])[hit],
                             (w2 / z[2])[hit]], axis=-1) \
                * frag_z[hit][:, None]
            P = bary @ tri_pos
            nrm = bary @ tri_nor
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True),
                              1e-9)
            VP = np.stack([bary @ vx, bary @ vy, frag_z[hit]], axis=-1)
            ys, xs = np.nonzero(hit)
            gyi, gxi = ys + y0, xs + x0
            depth[gyi, gxi] = frag_z[hit]
            alb = np.broadcast_to(mat.albedo, (len(ys), 3)).copy()
            rgh = np.full(len(ys), mat.roughness)
            met = np.full(len(ys), mat.metallic)
            if mat.textured:
                tri_uv = np.stack([v[9:11] for v in verts])
                uv = bary @ tri_uv
                wrap = getattr(mat, "texture_wrap", "repeat")
                if mat.base_color_texture is not None:
                    alb = alb * srgb_to_linear(
                        _sample_texture(mat.base_color_texture, uv, wrap))
                if mat.metallic_roughness_texture is not None:
                    mr = _sample_texture(
                        mat.metallic_roughness_texture, uv, wrap)
                    rgh = rgh * mr[:, 1]      # glTF: G=roughness
                    met = met * mr[:, 2]      # glTF: B=metallic
                if mat.normal_texture is not None:
                    # per-face tangent from position/UV edges
                    e1, e2 = tri_pos[1] - tri_pos[0], tri_pos[2] - tri_pos[0]
                    d1, d2 = tri_uv[1] - tri_uv[0], tri_uv[2] - tri_uv[0]
                    det = d1[0] * d2[1] - d2[0] * d1[1]
                    if abs(det) > 1e-12:
                        tan = (e1 * d2[1] - e2 * d1[1]) / det
                        tan = tan - nrm * (nrm @ tan)[:, None]
                        ln = np.linalg.norm(tan, axis=1, keepdims=True)
                        ok = ln[:, 0] > 1e-9
                        if ok.any():
                            tan = tan / np.maximum(ln, 1e-9)
                            bit = np.cross(nrm, tan) * np.sign(det)
                            ts = _sample_texture(mat.normal_texture, uv,
                                                 wrap) * 2.0 - 1.0
                            ts[:, :2] *= mat.normal_scale
                            pert = tan * ts[:, 0:1] + bit * ts[:, 1:2] \
                                + nrm * ts[:, 2:3]
                            pert /= np.maximum(
                                np.linalg.norm(pert, axis=1, keepdims=True),
                                1e-9)
                            nrm = np.where(ok[:, None], pert, nrm)
            albedo[gyi, gxi] = alb
            normal[gyi, gxi] = nrm
            rough[gyi, gxi] = rgh
            metal[gyi, gxi] = met
            emissive[gyi, gxi] = mat.emissive_rgb
            if transmiss is not None:
                transmiss[gyi, gxi] = getattr(mat, "transmission", 0.0)
                ior_buf[gyi, gxi] = getattr(mat, "ior", 1.5)
                thick_buf[gyi, gxi] = getattr(mat, "thickness", 0.0)
            wpos[gyi, gxi] = P
            vpos[gyi, gxi] = VP


_SHADOW_CACHE = {}


def _shadow_map(items, light_dir, size=640):
    """Orthographic depth from the light; returns (depth, basis, extent).

    Cached by geometry content + light + size: a static scene under a
    moving camera (the video case) reuses the map instead of
    re-rasterizing every triangle in Python each frame.  Animated
    geometry hashes differently and rebuilds -- never stale.  The
    returned depth array is shared; treat it as read-only."""
    import hashlib
    total = sum(np.asarray(m.positions).nbytes
                + np.asarray(m.indices).nbytes for m, _ in items)
    cache_key = None
    if total <= 64 * 1024 * 1024:
        parts = []
        for m, _ in items:
            for arr in (m.positions, m.indices):
                a = np.ascontiguousarray(arr)
                parts.append((a.shape, a.dtype.str,
                              hashlib.blake2b(a, digest_size=16).digest()))
        cache_key = (size, tuple(round(float(v), 6) for v in light_dir),
                     tuple(parts))
        cached = _SHADOW_CACHE.get(cache_key)
        if cached is not None:
            return cached
    L = np.asarray(light_dir, float); L /= np.linalg.norm(L)
    right = np.cross(L, [0, 1, 0])
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(L, [1, 0, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, L)
    pts = np.concatenate([m.positions for m, _ in items])
    extent = min(max(np.abs(pts @ right).max(), np.abs(pts @ up).max(), 1.0) * 1.05, 8.0)
    depth = np.full((size, size), -np.inf)      # store height along L
    for mesh, _ in items:
        px, py, pz = mesh.positions @ right, mesh.positions @ up, mesh.positions @ L
        for tri in mesh.indices:
            sx = (px[tri] / extent * 0.5 + 0.5) * size
            sy = (0.5 - py[tri] / extent * 0.5) * size
            area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0])
            if abs(area) < 1e-9:
                continue
            x0, x1 = max(0, int(sx.min())), min(size - 1, int(sx.max()) + 1)
            y0, y1 = max(0, int(sy.min())), min(size - 1, int(sy.max()) + 1)
            if x1 < x0 or y1 < y0:
                continue
            gx = (np.arange(x0, x1 + 1) + 0.5)[None, :]
            gy = (np.arange(y0, y1 + 1) + 0.5)[:, None]
            w0 = ((sx[1] - gx) * (sy[2] - gy) - (sx[2] - gx) * (sy[1] - gy)) / area
            w1 = ((sx[2] - gx) * (sy[0] - gy) - (sx[0] - gx) * (sy[2] - gy)) / area
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            hgt = w0 * pz[tri][0] + w1 * pz[tri][1] + w2 * pz[tri][2]
            sub = depth[y0:y1 + 1, x0:x1 + 1]
            upd = inside & (hgt > sub)
            sub[upd] = hgt[upd]
    result = (depth, right, up, L, extent)
    if cache_key is not None:
        if len(_SHADOW_CACHE) >= 4:
            _SHADOW_CACHE.clear()
        _SHADOW_CACHE[cache_key] = result
    return result


def _shadow_factor(smap, wpos, normal, light_dir, softness=1):
    """PCF shadow factor; ``softness`` is the PCF radius in shadow-map
    texels: 0 = hard (1 tap, binary), 1 = 3x3 (default), 2 = 5x5,
    3 = 7x7 -- larger radius, wider penumbra (more intermediate values)."""
    radius = int(softness)
    if radius != softness or not 0 <= radius <= 4:
        raise ValueError(f"shadow_softness must be an int 0..4, got {softness!r}")
    depth, right, up, L, extent = smap
    size = depth.shape[0]
    biased = wpos + normal * 0.04
    px, py, pz = biased @ right, biased @ up, biased @ L
    sx = (px / extent * 0.5 + 0.5) * size
    sy = (0.5 - py / extent * 0.5) * size
    lit = np.zeros(px.shape)
    ix0 = np.floor(sx).astype(int)
    iy0 = np.floor(sy).astype(int)
    taps = range(-radius, radius + 1)
    for dx in taps:
        ix = np.clip(ix0 + dx, 0, size - 1)
        for dy in taps:
            iy = np.clip(iy0 + dy, 0, size - 1)
            lit += (pz >= depth[iy, ix] - 0.02)
    lit /= float((2 * radius + 1) ** 2)
    # outside the shadow camera there is no occluder data: lit, not
    # clamped-edge shadow (dark band on large ground planes)
    outside = (np.abs(px) > extent) | (np.abs(py) > extent)
    return np.where(outside, 1.0, lit)


# ---------------------------------------------------------------- post passes

def _box_blur(img, radius):
    if radius < 1:
        return img
    k = 2 * radius + 1
    pad = np.pad(img, ((radius, radius), (radius, radius)) +
                 ((0, 0),) * (img.ndim - 2), mode="edge")
    c = np.cumsum(np.cumsum(pad, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)) + ((0, 0),) * (img.ndim - 2))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _downsample(img):
    h, w = img.shape[:2]
    img = img[:h // 2 * 2, :w // 2 * 2]
    return img.reshape(h // 2, 2, w // 2, 2, -1).mean(axis=(1, 3))


def _upsample(img, shape):
    h, w = shape[:2]
    ys = (np.arange(h) + 0.5) / h * img.shape[0] - 0.5
    xs = (np.arange(w) + 0.5) / w * img.shape[1] - 0.5
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    y0c, x0c = np.clip(y0, 0, img.shape[0] - 1), np.clip(x0, 0, img.shape[1] - 1)
    y1c, x1c = np.clip(y0 + 1, 0, img.shape[0] - 1), np.clip(x0 + 1, 0, img.shape[1] - 1)
    return ((img[y0c][:, x0c] * (1 - fx) + img[y0c][:, x1c] * fx) * (1 - fy) +
            (img[y1c][:, x0c] * (1 - fx) + img[y1c][:, x1c] * fx) * fy)


def bloom_pass(hdr, threshold=1.0, strength=0.6, levels=5):
    """Soft-knee threshold + mip chain bloom. Returns bloom-only buffer."""
    lum = hdr @ np.array([0.2126, 0.7152, 0.0722])
    knee = threshold * 0.5
    soft = np.clip(lum - threshold + knee, 0, 2 * knee)
    soft = soft * soft / (4 * knee + 1e-6)
    weight = np.maximum(soft, lum - threshold) / np.maximum(lum, 1e-6)
    bright = hdr * np.clip(weight, 0, 1)[..., None]
    chain = [bright]
    for _ in range(levels):
        if min(chain[-1].shape[:2]) < 4:
            break
        chain.append(_box_blur(_downsample(chain[-1]), 1))
    acc = chain[-1]
    for lvl in reversed(chain[:-1]):
        acc = _upsample(acc, lvl.shape) + lvl
    return acc * strength


def ssao_pass(g, samples=32, radius=0.35, bias=0.015, strength=1.0, seed=7):
    """Screen-space AO from view pos + world normal. Returns AO in [0,1]."""
    depth, vpos, normal = g["depth"], g["view_pos"], g["normal"]
    h, w = depth.shape
    rng = np.random.default_rng(seed)
    kernel = rng.normal(size=(samples, 3))
    kernel[:, 2] = np.abs(kernel[:, 2])
    kernel /= np.linalg.norm(kernel, axis=1, keepdims=True)
    scale = np.linspace(0.1, 1.0, samples) ** 2
    kernel *= (0.1 + 0.9 * scale)[:, None]
    # view-space normal: world normal projected on camera basis
    vn = np.stack([normal @ g["right"], normal @ g["up"], normal @ g["fwd"]], -1)
    tangent = np.where(np.abs(vn[..., 1:2]) < 0.999, [0, 1, 0], [1, 0, 0]).astype(float)
    t = tangent - vn * (tangent * vn).sum(-1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
    b = np.cross(vn, t)
    yy, xx = np.mgrid[0:h, 0:w]              # per-pixel kernel rotation
    ang = ((xx * 73856093) ^ (yy * 19349663)) % 628 / 100.0
    ca, sa = np.cos(ang)[..., None], np.sin(ang)[..., None]
    t, b = t * ca + b * sa, b * ca - t * sa
    tan_half, aspect = g["tan_half"], w / h
    occlusion = np.zeros((h, w))
    safe_vpos = np.where(np.isfinite(depth)[..., None], vpos, [0, 0, 10.0])
    for k in kernel:
        sp = safe_vpos + (t * k[0] + b * k[1] + vn * k[2]) * radius
        sx = (sp[..., 0] / (sp[..., 2] * tan_half * aspect) * 0.5 + 0.5) * w
        sy = (0.5 - sp[..., 1] / (sp[..., 2] * tan_half) * 0.5) * h
        ix = np.clip(sx.astype(int), 0, w - 1)
        iy = np.clip(sy.astype(int), 0, h - 1)
        sample_depth = depth[iy, ix]
        in_frame = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h) & (sp[..., 2] > 0)
        range_check = np.abs(vpos[..., 2] - sample_depth) < radius * 2.5
        occ_dir = vpos[iy, ix] - safe_vpos
        occ_dir /= np.maximum(np.linalg.norm(occ_dir, axis=-1, keepdims=True), 1e-9)
        facing = (occ_dir * vn).sum(-1) > 0.02   # kills grazing-floor self-AO
        occluded = in_frame & range_check & facing \
            & (sample_depth < sp[..., 2] - bias)
        occlusion += occluded
    ao = 1.0 - strength * occlusion / samples
    ao = np.where(np.isfinite(depth), ao, 1.0)
    return np.clip(_box_blur(ao, 2), 0, 1)


def ssr_pass(g, hdr, steps=56, max_dist=14.0, thickness=0.35):
    """Screen-space reflections. Returns (reflection_rgb, weight)."""
    depth, vpos, normal = g["depth"], g["view_pos"], g["normal"]
    h, w = depth.shape
    vn = np.stack([normal @ g["right"], normal @ g["up"], normal @ g["fwd"]], -1)
    view_dir = vpos / np.maximum(np.linalg.norm(vpos, axis=-1, keepdims=True), 1e-9)
    refl = view_dir - 2 * (view_dir * vn).sum(-1, keepdims=True) * vn
    rough = g["roughness"]
    active = np.isfinite(depth) & (rough < 0.65) & (refl[..., 2] > -0.05)
    refl_rgb = np.zeros((h, w, 3))
    weight = np.zeros((h, w))
    if not active.any():
        return refl_rgb, weight
    ys, xs = np.nonzero(active)
    pos = vpos[ys, xs].copy()
    direction = refl[ys, xs]
    step = 0.06 + rough[ys, xs] * 0.05
    travelled = np.zeros(len(ys))
    alive = np.ones(len(ys), bool)
    hit_uv = np.zeros((len(ys), 2))
    hit_dist = np.full(len(ys), np.inf)
    tan_half, aspect = g["tan_half"], w / h
    prev = pos.copy()
    for _ in range(steps):
        if not alive.any():
            break
        prev[alive] = pos[alive]
        pos[alive] += direction[alive] * step[alive, None]
        travelled[alive] += step[alive]
        step[alive] *= 1.12
        p = pos[alive]
        sx = (p[:, 0] / (p[:, 2] * tan_half * aspect) * 0.5 + 0.5) * w
        sy = (0.5 - p[:, 1] / (p[:, 2] * tan_half) * 0.5) * h
        ix = np.clip(sx.astype(int), 0, w - 1)
        iy = np.clip(sy.astype(int), 0, h - 1)
        scene_z = depth[iy, ix]
        crossed = (p[:, 2] > scene_z) & (p[:, 2] - scene_z < thickness) \
            & np.isfinite(scene_z) & (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        idx = np.nonzero(alive)[0][crossed]
        if len(idx):
            # binary refinement between prev and pos
            lo, hi = prev[idx].copy(), pos[idx].copy()
            for _ in range(5):
                mid = (lo + hi) / 2
                mx = (mid[:, 0] / (mid[:, 2] * tan_half * aspect) * 0.5 + 0.5) * w
                my = (0.5 - mid[:, 1] / (mid[:, 2] * tan_half) * 0.5) * h
                mz = depth[np.clip(my.astype(int), 0, h - 1),
                           np.clip(mx.astype(int), 0, w - 1)]
                behind = mid[:, 2] > mz
                hi[behind] = mid[behind]
                lo[~behind] = mid[~behind]
            fx = (hi[:, 0] / (hi[:, 2] * tan_half * aspect) * 0.5 + 0.5) * w
            fy = (0.5 - hi[:, 1] / (hi[:, 2] * tan_half) * 0.5) * h
            hit_uv[idx] = np.stack([fx, fy], 1)
            hit_dist[idx] = travelled[idx]
            alive[idx] = False
        alive[np.nonzero(alive)[0][travelled[alive] > max_dist]] = False
    hit = np.isfinite(hit_dist)
    if hit.any():
        hx = np.clip(hit_uv[hit, 0].astype(int), 0, w - 1)
        hy = np.clip(hit_uv[hit, 1].astype(int), 0, h - 1)
        # roughness blur: sample a blurred copy for rough reflectors
        blurred = _box_blur(hdr, 3)
        mixr = np.clip(rough[ys[hit], xs[hit]] * 2.2, 0, 1)[:, None]
        col = hdr[hy, hx] * (1 - mixr) + blurred[hy, hx] * mixr
        edge = np.clip(np.minimum(np.minimum(hit_uv[hit, 0], w - hit_uv[hit, 0]),
                                  np.minimum(hit_uv[hit, 1], h - hit_uv[hit, 1]))
                       / (0.12 * w), 0, 1)
        fade = edge * np.clip(1 - hit_dist[hit] / max_dist, 0, 1)
        ndotv = np.clip(-(view_dir[ys[hit], xs[hit]] * vn[ys[hit], xs[hit]]).sum(-1), 0, 1)
        fres = 0.04 + 0.96 * (1 - ndotv) ** 5
        wgt = fade * (1 - rough[ys[hit], xs[hit]]) ** 1.5 \
            * np.clip(fres * 2.2, 0.08, 1.0)
        refl_rgb[ys[hit], xs[hit]] = col
        weight[ys[hit], xs[hit]] = wgt
    return refl_rgb, weight



def contact_shadow_pass(g, light_dir, steps=24, max_dist=1.2,
                        thickness=0.25, strength=0.85):
    """Screen-space contact shadows (Eevee-style): march each pixel
    toward the directional light in view space; an occluder crossing
    the ray darkens it. Returns factor in [1-strength, 1]. Catches
    the short-range grounding shadow maps miss (feet, props)."""
    depth, vpos, normal = g["depth"], g["view_pos"], g["normal"]
    h, w = depth.shape
    L = np.asarray(light_dir, float); L /= np.linalg.norm(L)
    lv = np.array([L @ g["right"], L @ g["up"], L @ g["fwd"]])
    ndotl = np.clip(normal @ L, 0, 1)
    active = np.isfinite(depth) & (ndotl > 0.02) & (lv[2] > -0.9)
    factor = np.ones((h, w))
    if not active.any():
        return factor
    ys, xs = np.nonzero(active)
    pos = vpos[ys, xs] + np.stack([normal[ys, xs] @ g["right"],
                                   normal[ys, xs] @ g["up"],
                                   normal[ys, xs] @ g["fwd"]], -1) * 0.02
    tan_half, aspect = g["tan_half"], w / h
    occluded = np.zeros(len(ys), bool)
    travelled = np.zeros(len(ys))
    step = np.full(len(ys), max_dist / steps)
    for _ in range(steps):
        alive = ~occluded & (travelled < max_dist)
        if not alive.any():
            break
        pos[alive] += lv * step[alive, None]
        travelled[alive] += step[alive]
        step[alive] *= 1.08
        q = pos[alive]
        sx = (q[:, 0] / (np.maximum(q[:, 2], 0.05) * tan_half * aspect)
              * 0.5 + 0.5) * w
        sy = (0.5 - q[:, 1] / (np.maximum(q[:, 2], 0.05) * tan_half)
              * 0.5) * h
        ix = np.clip(sx.astype(int), 0, w - 1)
        iy = np.clip(sy.astype(int), 0, h - 1)
        scene_z = depth[iy, ix]
        crossed = (q[:, 2] > scene_z + 0.015) \
            & (q[:, 2] - scene_z < thickness) & np.isfinite(scene_z) \
            & (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h) & (q[:, 2] > 0)
        idx = np.nonzero(alive)[0][crossed]
        occluded[idx] = True
    fade = np.clip(1.0 - travelled / max_dist, 0.25, 1.0)
    factor[ys, xs] = 1.0 - strength * occluded * fade
    return factor


def point_contact_shadow(g, light_pos, steps=28, thickness=0.12,
                         strength=0.92):
    """Screen-space shadow toward a point light (march to the light
    in view space). Gives lamp-shade-style occlusion point lights
    otherwise lack. Returns factor in [1-strength, 1]."""
    depth, vpos, normal = g["depth"], g["view_pos"], g["normal"]
    h, w = depth.shape
    rel = np.asarray(light_pos, float) - g["eye"]
    lv = np.array([rel @ g["right"], rel @ g["up"], rel @ g["fwd"]])
    to_l = np.asarray(light_pos, float) - g["world_pos"]
    dist_l = np.linalg.norm(to_l, axis=-1)
    ndotl = np.clip((normal * to_l).sum(-1)
                    / np.maximum(dist_l, 1e-9), 0, 1)
    active = np.isfinite(depth) & (ndotl > 0.02) & (dist_l > 0.03)
    factor = np.ones((h, w))
    if not active.any():
        return factor
    ys, xs = np.nonzero(active)
    tan_half, aspect = g["tan_half"], w / h
    for c0 in range(0, len(ys), 120000):       # bounded RAM chunks
        cy, cx = ys[c0:c0 + 120000], xs[c0:c0 + 120000]
        start = vpos[cy, cx] + np.stack(
            [normal[cy, cx] @ g["right"], normal[cy, cx] @ g["up"],
             normal[cy, cx] @ g["fwd"]], -1) * 0.015
        delta = lv - start
        occluded = np.zeros(len(cy), bool)
        for k in range(1, steps):
            frac = (k / steps) ** 1.4
            q = start + delta * frac
            sx = (q[:, 0] / (np.maximum(q[:, 2], 0.05) * tan_half
                             * aspect) * 0.5 + 0.5) * w
            sy = (0.5 - q[:, 1] / (np.maximum(q[:, 2], 0.05)
                                   * tan_half) * 0.5) * h
            ix = np.clip(sx.astype(int), 0, w - 1)
            iy = np.clip(sy.astype(int), 0, h - 1)
            scene_z = depth[iy, ix]
            occluded |= (q[:, 2] > scene_z + 0.01) \
                & (q[:, 2] - scene_z < thickness) \
                & np.isfinite(scene_z) & (sx >= 0) & (sx < w) \
                & (sy >= 0) & (sy < h) & (q[:, 2] > 0)
        factor[cy, cx] = 1.0 - strength * occluded
    return factor

def transmission_pass(g, hdr, opaque_hdr=None):
    """Screen-space transmission/refraction (Eevee class, wave26).

    For pixels whose material transmission > 0: refract the view ray
    (Snell, eta=1/ior), offset the sample point in the opaque HDR
    buffer by thickness, tint by attenuation, blend by
    transmission*(1-Fresnel). Roughness mixes toward a blurred copy
    (frosted glass). Returns (hdr_out, weight, transmitted_rgb).
    Limit stated: refracts only what is on screen (like Eevee)."""
    trans = g.get("transmission")
    if trans is None or not (trans > 0).any():
        return hdr, np.zeros(hdr.shape[:2]), np.zeros_like(hdr)
    h, w = trans.shape
    N, wpos, depth = g["normal"], g["world_pos"], g["depth"]
    eye = g["eye"]
    I = wpos - eye
    I /= np.maximum(np.linalg.norm(I, axis=-1, keepdims=True), 1e-9)
    eta = 1.0 / np.maximum(g["ior"], 1.0)
    cosi = np.clip(-(I * N).sum(-1), 0, 1)
    k = np.maximum(1.0 - eta ** 2 * (1.0 - cosi ** 2), 0.0)
    T = eta[..., None] * I + (eta * cosi - np.sqrt(k))[..., None] * N
    tv = np.stack([T @ g["right"], T @ g["up"], T @ g["fwd"]], -1)
    # pixels-per-metre at the surface depth -> refraction offset
    ppm = h / (2.0 * g["tan_half"] * np.maximum(depth, 0.1))
    off = tv[..., :2] / np.maximum(tv[..., 2:3], 0.2) \
        * g["thickness"][..., None] * ppm[..., None] * 0.35
    off = np.clip(off, -0.25 * w, 0.25 * w)
    yy, xx = np.mgrid[0:h, 0:w]
    sx = np.clip(xx + off[..., 0], 0, w - 1)
    sy = np.clip(yy - off[..., 1], 0, h - 1)
    # opaque buffer: scene rendered WITHOUT transmissive items
    # (Eevee transmission framebuffer), so glass refracts what is
    # actually behind it; fallback replaces glass with blurred HDR
    if opaque_hdr is not None:
        opaque = opaque_hdr if opaque_hdr.shape == hdr.shape \
            else _upsample(opaque_hdr, hdr.shape)
    else:
        opaque = np.where((trans > 0.05)[..., None],
                          _box_blur(hdr, 4), hdr)
    x0, y0 = sx.astype(int), sy.astype(int)
    x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    sampled = (opaque[y0, x0] * (1 - fx) + opaque[y0, x1] * fx) * (1 - fy) \
        + (opaque[y1, x0] * (1 - fx) + opaque[y1, x1] * fx) * fy
    rough_mix = np.clip(g["roughness"] * 1.6, 0, 1)[..., None]
    sampled = sampled * (1 - rough_mix) + _box_blur(opaque, 6) * rough_mix
    atten = np.exp(-(1.0 - np.clip(g["albedo"], 0, 1))
                   * g["thickness"][..., None] * 1.5)
    transmitted = sampled * atten
    f0 = ((g["ior"] - 1.0) / (g["ior"] + 1.0)) ** 2
    fres = f0 + (1 - f0) * (1 - cosi) ** 5
    weight = np.clip(trans * (1.0 - fres), 0, 1) * np.isfinite(depth)
    out = hdr * (1 - weight[..., None]) + transmitted * weight[..., None]
    return out, weight, transmitted


def _scene_triangles(scene):
    """Flatten scene items to triangle arrays for probe baking."""
    pos, nor, alb, emi, uvs, tex_id, textures = [], [], [], [], [], [], []
    for mesh, mat in scene._items:
        idx = np.asarray(mesh.indices)
        p = np.asarray(mesh.positions, float)[idx]
        n = np.asarray(mesh.normals, float)[idx]
        pos.append(p); nor.append(n)
        alb.append(np.broadcast_to(mat.albedo, (len(idx), 3)).copy())
        emi.append(np.broadcast_to(mat.emissive_rgb, (len(idx), 3)).copy())
        if mat.base_color_texture is not None and mesh.uvs is not None:
            uvs.append(np.asarray(mesh.uvs, float)[idx])
            tex_id.append(np.full(len(idx), len(textures)))
            textures.append(mat.base_color_texture)
        else:
            uvs.append(np.zeros((len(idx), 3, 2)))
            tex_id.append(np.full(len(idx), -1))
    return (np.concatenate(pos), np.concatenate(nor),
            np.concatenate(alb), np.concatenate(emi),
            np.concatenate(uvs), np.concatenate(tex_id), textures)


def _raycast(tris, origins, dirs):
    """Moller-Trumbore, batched rays x triangle chunks.
    Returns (t, tri_index, bary_uv) nearest hit per ray (inf = miss)."""
    pos = tris[0]
    e1 = pos[:, 1] - pos[:, 0]
    e2 = pos[:, 2] - pos[:, 0]
    best_t = np.full(len(origins), np.inf)
    best_i = np.full(len(origins), -1)
    best_b = np.zeros((len(origins), 2))
    for c0 in range(0, len(pos), 4096):
        sl = slice(c0, min(c0 + 4096, len(pos)))
        pv = np.cross(dirs[:, None, :], e2[None, sl])       # R x T x 3
        det = np.einsum("tj,rtj->rt", e1[sl], pv)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = origins[:, None, :] - pos[None, sl, 0]
        u = np.einsum("rtj,rtj->rt", tv, pv) * inv
        qv = np.cross(tv, e1[None, sl])
        v = np.einsum("rj,rtj->rt", dirs, qv) * inv
        t = np.einsum("tj,rtj->rt", e2[sl], qv) * inv
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) \
            & (t > 1e-4)
        t = np.where(hit, t, np.inf)
        j = np.argmin(t, axis=1)
        tj = t[np.arange(len(origins)), j]
        better = tj < best_t
        if better.any():
            r = np.nonzero(better)[0]
            best_t[r] = tj[r]
            best_i[r] = c0 + j[r]
            best_b[r] = np.stack([u[r, j[r]], v[r, j[r]]], 1)
    return best_t, best_i, best_b


def bake_light_cache(scene, bounds, resolution=(4, 3, 3), samples=64,
                     seed=7):
    """Eevee-class irradiance probe grid / light cache (wave26 A14-3).

    One-bounce raycast bake from the actual raster scene meshes:
    each probe casts `samples` Fibonacci rays; hit radiance =
    albedo/pi * (sun with shadow ray + env irradiance) + emissive,
    miss = environment. SH L2 + DDGI distance moments, validity +
    fill. Static bake: re-bake or ProbeGrid.update_probe after scene
    edits (stated, like Eevee light cache). Returns ProbeGrid;
    grid.stats() + save()/load() are the cache file path."""
    try:
        from .lightprobes import ProbeGrid, fibonacci_sphere, sh_basis
    except ImportError:  # direct module import (tests/proofs)
        from lightprobes import ProbeGrid, fibonacci_sphere, sh_basis
    if scene.env is None:
        scene.env = _default_environment(scene.light.direction)
    tris = _scene_triangles(scene)
    pos, nor, alb, emi, tri_uv, tex_id, textures = tris
    dirs = fibonacci_sphere(samples)
    basis = sh_basis(dirs)
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    res = tuple(int(r) for r in resolution)
    L = np.asarray(scene.light.direction, float)
    L = L / np.linalg.norm(L)
    sun = np.array(scene.light.color) * scene.light.intensity
    coeffs = np.zeros(res + (9, 3))
    dist_coeffs = np.zeros(res + (9, 2))
    validity = np.ones(res, bool)
    cap = float(np.linalg.norm(hi - lo)) * 2.0
    for idx in np.ndindex(res):
        frac = np.array([idx[a] / max(res[a] - 1, 1) for a in range(3)])
        point = lo + frac * (hi - lo)
        origins = np.broadcast_to(point, (samples, 3)).copy()
        t, ti, bary = _raycast(tris, origins, dirs)
        hit = np.isfinite(t)
        rad = scene.env.background(dirs)
        if hit.any():
            hidx = ti[hit]
            w0 = 1 - bary[hit, 0] - bary[hit, 1]
            hn = (nor[hidx, 0] * w0[:, None] + nor[hidx, 1]
                  * bary[hit, 0:1] + nor[hidx, 2] * bary[hit, 1:2])
            hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True),
                             1e-9)
            flip = (hn * dirs[hit]).sum(1) > 0
            hn[flip] *= -1
            halbedo = alb[hidx].copy()
            for tex_i, tex in enumerate(textures):
                sel = tex_id[hidx] == tex_i
                if sel.any():
                    uv = (tri_uv[hidx[sel], 0] * w0[sel, None]
                          + tri_uv[hidx[sel], 1] * bary[hit][sel, 0:1]
                          + tri_uv[hidx[sel], 2] * bary[hit][sel, 1:2])
                    halbedo[sel] *= srgb_to_linear(
                        _sample_texture(tex, uv))
            hit_pos = point + dirs[hit] * t[hit, None]
            # shadow ray toward the sun (real occlusion in the bake)
            st, _, _ = _raycast(
                tris, hit_pos + hn * 0.02,
                np.broadcast_to(L, (hit.sum(), 3)).copy())
            lit = np.where(np.isfinite(st), 0.0, 1.0)
            ndotl = np.clip(hn @ L, 0, 1)
            env_irr = scene.env.sample_irradiance(hn)
            rad[hit] = (halbedo / math.pi
                        * (sun * ndotl[:, None] * lit[:, None]
                           + env_irr * scene.ibl_intensity)
                        + emi[hidx])
        coeffs[idx] = basis.T @ rad * (4 * math.pi / samples)
        dist = np.minimum(np.where(hit, t, cap), cap)
        dist_coeffs[idx] = basis.T @ np.stack([dist, dist ** 2], 1) \
            * (4 * math.pi / samples)
        validity[idx] = float((t < 0.05).mean()) < 0.5
    grid = ProbeGrid(bounds, res, coeffs, distance_coeffs=dist_coeffs,
                     validity=validity)
    if not validity.all() and validity.any():
        grid.fill_invalid()
    return grid


class TAAAccumulator:
    """Temporal anti-aliasing with reprojection (wave26 A14-1).

    Feed jittered frames (Camera.jitter, Halton sequence in
    render_taa); history is reprojected through the previous camera
    using current world positions, depth-disocclusion rejected, and
    neighbourhood-clamped against ghosting. alpha = current weight.
    """

    def __init__(self, alpha=0.12):
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0,1], got {alpha}")
        self.alpha = alpha
        self.history = None
        self.prev = None      # (eye, right, up, fwd, tan_half, depth)
        self.frames = 0
        self.last_valid_frac = 0.0

    def reset(self):
        self.history = None
        self.prev = None
        self.frames = 0

    def process(self, hdr, passes, camera):
        depth = passes["depth"]
        h, w = depth.shape
        eye, right, up, fwd = camera.basis()
        tan_half = math.tan(math.radians(camera.fov_deg) / 2)
        if self.history is None or self.history.shape != hdr.shape:
            self.history = hdr.copy()
            self.last_valid_frac = 0.0
        else:
            p_eye, p_right, p_up, p_fwd, p_tan, p_depth = self.prev
            rel = passes["world_pos"] - p_eye
            vx, vy, vz = rel @ p_right, rel @ p_up, rel @ p_fwd
            sx = (vx / (np.maximum(vz, 0.05) * p_tan * w / h)
                  * 0.5 + 0.5) * w - 0.5
            sy = (0.5 - vy / (np.maximum(vz, 0.05) * p_tan) * 0.5) * h - 0.5
            x0 = np.clip(np.floor(sx).astype(int), 0, w - 1)
            y0 = np.clip(np.floor(sy).astype(int), 0, h - 1)
            x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
            fx = np.clip(sx - np.floor(sx), 0, 1)[..., None]
            fy = np.clip(sy - np.floor(sy), 0, 1)[..., None]
            hist = (self.history[y0, x0] * (1 - fx)
                    + self.history[y0, x1] * fx) * (1 - fy) \
                + (self.history[y1, x0] * (1 - fx)
                   + self.history[y1, x1] * fx) * fy
            prev_z = p_depth[y0, x0]
            valid = np.isfinite(depth) & (vz > 0.05) \
                & (sx >= 0) & (sx < w - 1) & (sy >= 0) & (sy < h - 1) \
                & (np.abs(vz - prev_z) < 0.06 * vz + 0.03)
            # neighbourhood clamp (anti-ghosting)
            lo = np.minimum(np.minimum(hdr, np.roll(hdr, 1, 0)),
                            np.roll(hdr, -1, 0))
            hi = np.maximum(np.maximum(hdr, np.roll(hdr, 1, 0)),
                            np.roll(hdr, -1, 0))
            lo = np.minimum(np.minimum(lo, np.roll(lo, 1, 1)),
                            np.roll(lo, -1, 1))
            hi = np.maximum(np.maximum(hi, np.roll(hi, 1, 1)),
                            np.roll(hi, -1, 1))
            hist = np.clip(hist, lo, hi)
            a = np.where(valid, self.alpha, 1.0)[..., None]
            self.history = hdr * a + hist * (1 - a)
            self.last_valid_frac = float(valid.mean())
        self.prev = (eye, right, up, fwd, tan_half, depth.copy())
        self.frames += 1
        return self.history


def _halton(index, base):
    f, r = 1.0, 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def _finish_image(hdr, exposure=1.0, tonemap="aces", bloom=True,
                  bloom_strength=0.55, bloom_threshold=1.0):
    bloom_buf = bloom_pass(hdr, bloom_threshold, bloom_strength) \
        if bloom else np.zeros_like(hdr)
    final = hdr + bloom_buf
    exposed = final * exposure
    if tonemap == "aces":
        ldr = aces_tonemap(exposed)
    elif tonemap == "reinhard":
        ldr = exposed / (1 + exposed)
    elif tonemap == "none":
        ldr = np.clip(exposed, 0, 1)
    else:
        raise ValueError(f"tonemap must be aces/reinhard/none, got {tonemap!r}")
    return (linear_to_srgb(ldr) * 255 + 0.5).astype(np.uint8), final, bloom_buf


def render_taa(scene, camera, width=1280, height=720, frames=16,
               alpha=0.12, scene_fn=None, camera_fn=None, **kw):
    """Render `frames` Halton-jittered frames through TAAAccumulator.

    scene_fn(i)/camera_fn(i) supply animated scene/camera per frame
    (motion reprojection); otherwise the static scene converges.
    Returns render()-shaped dict + taa stats (edge energy raw vs
    accumulated, history-valid fraction)."""
    if frames < 2:
        raise ValueError(f"frames must be >= 2, got {frames}")
    from dataclasses import replace as _replace
    exposure = kw.pop("exposure", 1.0)
    tonemap = kw.pop("tonemap", "aces")
    bloom = kw.pop("bloom", True)
    bloom_strength = kw.pop("bloom_strength", 0.55)
    bloom_threshold = kw.pop("bloom_threshold", 1.0)
    kw["bloom"] = False
    acc = TAAAccumulator(alpha=alpha)
    raw_hdr = out = None
    for i in range(frames):
        sc = scene_fn(i) if scene_fn else scene
        cam = camera_fn(i) if camera_fn else camera
        jitter = (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5)
        cam = _replace(cam, jitter=jitter)
        out = render(sc, cam, width=width, height=height,
                     exposure=1.0, tonemap="none", **kw)
        raw_hdr = out["passes"]["hdr_pre_bloom"]
        acc_hdr = acc.process(raw_hdr, out["passes"], cam)
    image, final, bloom_buf = _finish_image(
        acc_hdr, exposure, tonemap, bloom, bloom_strength, bloom_threshold)
    raw_image, _, _ = _finish_image(
        raw_hdr, exposure, tonemap, bloom, bloom_strength, bloom_threshold)

    def edge_energy(img):
        g = img.astype(float).mean(2)
        return float(np.abs(np.diff(g, axis=1)).mean()
                     + np.abs(np.diff(g, axis=0)).mean())
    out = dict(out)
    out["image"] = image
    out["hdr"] = final
    out["passes"] = dict(out["passes"], bloom=bloom_buf,
                         taa_history=acc_hdr, taa_raw_image=raw_image)
    out["taa"] = {"frames": frames, "alpha": alpha,
                  "history_valid_frac": round(acc.last_valid_frac, 4),
                  "edge_energy_raw": round(edge_energy(raw_image), 3),
                  "edge_energy_taa": round(edge_energy(image), 3)}
    return out


# ---------------------------------------------------------------- render

def render(scene, camera, width=960, height=540, exposure=1.0,
           tonemap="aces", bloom=True, bloom_strength=0.55, bloom_threshold=1.0,
           ssao=True, ssao_strength=1.0, ssao_radius=0.35, ssr=True, background=True,
           fog_density=0.0, contact_shadows=False, transmission=True,
           ssao_samples=32, ssr_steps=56, contact_steps=24,
           shadow_size=640,
           probes=None, probe_blend=1.0, probe_strength=1.0,
           seed=7, transparent=False, shadow_softness=1,
           light_shafts=0.0):
    """Render -> dict(image uint8, hdr, passes{...}).

    ``seed`` drives the SSAO kernel (same seed = identical image).
    ``transparent=True`` returns an RGBA image (alpha 0 where no
    geometry was hit, sky not composited) plus passes["alpha"].
    ``shadow_softness`` is the PCF radius 0..4 (0 hard, 1 default).
    ``light_shafts`` > 0 adds screen-space volumetric god rays
    toward the directional light (strength scale)."""
    if (isinstance(width, bool) or isinstance(height, bool)
            or int(width) != width or int(height) != height
            or not 8 <= width <= 4096 or not 8 <= height <= 4096):
        raise ValueError(
            f"width/height must be ints 8..4096, got {width}x{height}")
    width, height = int(width), int(height)
    # Re-validate at the render boundary: meshes mutated after
    # construction (NaN positions/normals/uvs, normals set to None)
    # fail cleanly here instead of deep in the rasterizer.
    for _mesh, _mat in scene._items:
        _validate_mesh(_mesh)
    if scene.env is None:
        scene.env = _default_environment(scene.light.direction)
    g = _rasterize(scene._items, camera, width, height)
    depth, N, albedo = g["depth"], g["normal"], g["albedo"]
    rough = np.clip(g["roughness"], 0.03, 1.0)
    metal = g["metallic"]
    hit = np.isfinite(depth)
    env = scene.env
    ao = ssao_pass(g, samples=ssao_samples, strength=ssao_strength, radius=ssao_radius, seed=seed) if ssao else np.ones_like(depth)

    # Shade hit pixels only.  Direct + IBL lighting used to run over
    # the full frame in float64 (background pixels included, then
    # discarded) -- a large slice of the fixed per-frame overhead at
    # any triangle count.  Values at hit pixels are unchanged.
    hdr = np.zeros((height, width, 3))
    L = np.asarray(scene.light.direction, float); L /= np.linalg.norm(L)
    shadow = np.ones_like(depth)
    if scene.light.shadows and scene._items:
        # Full-frame: passes["shadow"] semantics (and Rust parity)
        # cover background pixels too; lighting below uses [hit].
        smap = _shadow_map(scene._items, L, size=shadow_size)
        shadow = _shadow_factor(smap, g["world_pos"], N, L,
                                softness=shadow_softness)
    contact = contact_shadow_pass(g, L, steps=contact_steps) if contact_shadows \
        else np.ones_like(depth)
    probe_irr = None
    if probes is not None:
        flat_pos = g["world_pos"].reshape(-1, 3)
        flat_n = N.reshape(-1, 3)
        norms = np.linalg.norm(flat_n, axis=1, keepdims=True)
        flat_n = np.where(norms > 1e-9, flat_n / np.maximum(norms, 1e-9),
                          np.array([0.0, 1.0, 0.0]))
        probe_flat = np.empty((len(flat_pos), 3))
        for c0 in range(0, len(flat_pos), 100000):
            probe_flat[c0:c0 + 100000] = probes.irradiance_batch(
                flat_pos[c0:c0 + 100000], flat_n[c0:c0 + 100000])
        probe_irr = probe_flat.reshape(height, width, 3) \
            * probe_strength
    if hit.any():
        Nh, albedoh = N[hit], albedo[hit]
        roughh, metalh = rough[hit], metal[hit]
        wposh = g["world_pos"][hit]
        V = g["eye"] - wposh
        V /= np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-9)
        ndotv = np.clip((Nh * V).sum(-1), 0, 1)
        f0 = 0.04 * (1 - metalh[:, None]) + albedoh * metalh[:, None]

        # ---- direct lighting (GGX) ----
        lights = [(L, np.array(scene.light.color)
                   * scene.light.intensity,
                   shadow[hit] * contact[hit])]
        for pl in scene.point_lights:
            to_l = np.asarray(pl.position, float) - wposh
            dist = np.linalg.norm(to_l, axis=-1, keepdims=True)
            atten = point_contact_shadow(g, pl.position)[hit] \
                if contact_shadows else np.ones(len(wposh))
            lights.append((to_l / np.maximum(dist, 1e-6),
                           np.array(pl.color) * pl.intensity
                           / np.maximum(dist[:, 0] ** 2, 0.01)[:, None],
                           atten))
        hdr_hit = np.zeros((len(wposh), 3))
        for Ldir, radiance, atten in lights:
            H = Ldir + V
            H /= np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-9)
            ndotl = np.clip((Nh * Ldir).sum(-1), 0, 1)
            ndoth = np.clip((Nh * H).sum(-1), 0, 1)
            vdoth = np.clip((V * H).sum(-1), 0, 1)
            D = ggx_d(ndoth, roughh)
            G = smith_g(ndotv, ndotl, roughh)
            F = fresnel_schlick(vdoth[:, None], f0)
            spec = np.minimum(D[:, None] * G[:, None] * F
                              / np.maximum(4 * ndotv * ndotl, 1e-3)[:, None],
                              40.0)   # clamp mirror-glint fireflies
            kd = (1 - F) * (1 - metalh[:, None])
            diffuse = kd * albedoh / math.pi
            hdr_hit += (diffuse + spec) * radiance \
                * ndotl[:, None] * atten[:, None]

        # ---- IBL split-sum ----
        refl_dir = 2 * (Nh * V).sum(-1, keepdims=True) * Nh - V
        prefiltered = env.sample_prefiltered(refl_dir, roughh)
        lut = _sample_lut(ndotv, roughh)
        F_ibl = _fresnel_roughness(ndotv[:, None], f0, roughh[:, None])
        spec_ibl = prefiltered * (F_ibl * lut[:, 0:1] + lut[:, 1:2])
        irradiance = env.sample_irradiance(Nh)
        if probe_irr is not None:
            irradiance = irradiance * (1 - probe_blend) \
                + probe_irr[hit] * probe_blend
        kd_ibl = (1 - F_ibl) * (1 - metalh[:, None])
        diffuse_ibl = kd_ibl * albedoh * irradiance / math.pi \
            * (0.35 + 0.65 * contact[hit])[:, None]
        hdr_hit += (diffuse_ibl + spec_ibl) * scene.ibl_intensity \
            * ao[hit][:, None]
        hdr[hit] = hdr_hit + g["emissive"][hit]

    # ---- background from environment (non-hit pixels only) ----
    if background and not hit.all():
        ys, xs = np.nonzero(~hit)
        ndc_x = (xs + 0.5) / width * 2 - 1
        ndc_y = 1 - (ys + 0.5) / height * 2
        dirs = (g["right"] * (ndc_x * g["tan_half"] * width / height)[:, None]
                + g["up"] * (ndc_y * g["tan_half"])[:, None] + g["fwd"])
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        hdr[~hit] = env.background(dirs)

    # ---- transmission composite (refract opaque buffer) ----
    trans_weight = np.zeros_like(depth)
    trans_rgb = np.zeros_like(hdr)
    if transmission and (g["transmission"] > 0).any():
        # half-res opaque transmission buffer (Eevee-style)
        opaque_scene = Scene(env=scene.env, light=scene.light,
                             point_lights=scene.point_lights,
                             ibl_intensity=scene.ibl_intensity)
        opaque_scene._items = [(m, mt) for m, mt in scene._items
                               if getattr(mt, "transmission", 0) <= 0]
        opaque_out = render(opaque_scene, camera,
                            width=max(width // 2, 8),
                            height=max(height // 2, 8),
                            tonemap="none", bloom=False, ssao=ssao,
                            ssao_strength=ssao_strength,
                            ssao_radius=ssao_radius, ssr=False,
                            background=background,
                            contact_shadows=contact_shadows,
                            ssao_samples=ssao_samples,
                            contact_steps=contact_steps, shadow_size=shadow_size,
                            seed=seed, shadow_softness=shadow_softness,
                            transmission=False, probes=probes,
                            probe_blend=probe_blend,
                            probe_strength=probe_strength)
        hdr, trans_weight, trans_rgb = transmission_pass(
            g, hdr, opaque_hdr=opaque_out["passes"]["hdr_pre_bloom"])

    # ---- SSR composite (replaces part of IBL specular where it hits) ----
    ssr_rgb, ssr_w = (ssr_pass(g, hdr, steps=ssr_steps) if ssr
                      else (np.zeros_like(hdr), np.zeros_like(depth)))
    if ssr:
        hdr = hdr * (1 - ssr_w[..., None] * 0.85) + ssr_rgb * ssr_w[..., None]

    if fog_density > 0:                      # exp fog toward horizon colour
        fog_col = env.background(np.array([[1.0, 0.02, 0.0]]))[0]
        f = 1 - np.exp(-fog_density * np.where(hit, depth, 60.0))
        hdr = hdr * (1 - f[..., None]) + fog_col * f[..., None]

    shafts = np.zeros_like(hdr)
    if light_shafts:
        shafts = light_shafts_pass(g, hdr, L, strength=float(light_shafts))
        hdr = hdr + shafts

    alpha = np.where(hit, 1.0, 0.0)
    if transparent:
        hdr = np.where(hit[..., None], hdr, 0.0)
    image, final_hdr, bloom_buf = _finish_image(
        hdr, exposure, tonemap, bloom, bloom_strength, bloom_threshold)
    if transparent:
        rgba = np.zeros((height, width, 4), np.uint8)
        rgba[..., :3] = np.where(hit[..., None], image, 0)
        rgba[..., 3] = (alpha * 255).astype(np.uint8)
        image = rgba

    return {
        "image": image, "hdr": final_hdr,
        "passes": {
            "albedo": albedo, "normal": N, "depth": depth,
            "roughness": rough, "metallic": metal, "ssao": ao,
            "ssr": ssr_rgb, "ssr_weight": ssr_w, "bloom": bloom_buf,
            "shadow": shadow, "hdr_pre_bloom": hdr,
            "contact_shadow": contact, "transmission_weight": trans_weight,
            "transmitted": trans_rgb, "world_pos": g["world_pos"],
            "probe_irradiance": probe_irr, "alpha": alpha,
            "light_shafts": shafts,
        },
    }


def save_png(image_uint8, path):
    from PIL import Image
    Image.fromarray(np.asarray(image_uint8, np.uint8)).save(path)
    return path


# ================================================================ wave27
# Area 14 remaining rows: volumetric light shafts, render_png input
# forms / resolution / transparent / seed, fast preview spp.
def _bilinear(img, xs, ys):
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx = np.clip(xs - x0, 0, 1)[..., None]
    fy = np.clip(ys - y0, 0, 1)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
            + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def light_shafts_pass(g, hdr, light_dir, strength=1.0, samples=48,
                      decay=0.94, density=0.9):
    """Screen-space volumetric light shafts (god rays, Eevee-style).

    Radial-blur march from each pixel toward the directional light's
    screen position, accumulating only sky (unoccluded) brightness:
    lines of sight to the sun blocked by geometry accumulate less, so
    shafts appear through gaps and around occluders.  Returns an HDR
    additive buffer (zeros when the sun is behind the camera).
    Limit stated: screen-space -- shafts need the sun/gaps on screen.
    """
    if strength < 0:
        raise ValueError(f"light_shafts strength must be >= 0, got {strength}")
    h, w = hdr.shape[:2]
    if strength == 0:
        return np.zeros_like(hdr)
    L = np.asarray(light_dir, float)
    L = L / max(np.linalg.norm(L), 1e-9)
    lv = np.array([L @ g["right"], L @ g["up"], L @ g["fwd"]])
    if lv[2] <= 0.05:                      # sun behind camera: no shafts
        return np.zeros_like(hdr)
    tan_half, aspect = g["tan_half"], w / h
    sun_x = (lv[0] / (lv[2] * tan_half * aspect) * 0.5 + 0.5) * w
    sun_y = (0.5 - lv[1] / (lv[2] * tan_half) * 0.5) * h
    sky = ~np.isfinite(g["depth"])
    # source = sky brightness only; geometry pixels emit nothing, which
    # is what carves the shafts around occluders
    source = np.where(sky[..., None], np.clip(hdr, 0.0, 4.0), 0.0)
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    acc = np.zeros_like(hdr)
    weight = 0.0
    for i in range(1, samples + 1):
        frac = density * i / samples
        sx = xs + (sun_x - xs) * frac
        sy = ys + (sun_y - ys) * frac
        wgt = decay ** i
        acc += _bilinear(source, sx, sy) * wgt
        weight += wgt
    return acc / max(weight, 1e-9) * float(strength) * 0.35


def _scene_from_dict(spec):
    """Dict spec -> (Scene, Camera): items/camera/light plain dicts."""
    if not isinstance(spec, dict) or "items" not in spec:
        raise ValueError(
            "dict input must be {'items': [...], 'camera': {...}, "
            "'light': {...}} or {'scene': Scene, 'camera': Camera}")
    scene = Scene()
    builders = {"sphere": lambda it: sphere(it.get("radius", 0.5)),
                "box": lambda it: box(tuple(it.get("size", (1, 1, 1)))),
                "plane": lambda it: plane(it.get("size", 10.0)),
                "cylinder": lambda it: cylinder(it.get("radius", 0.5),
                                                it.get("height", 1.0))}
    for item in spec["items"]:
        shape = str(item.get("shape", "sphere")).lower()
        if shape not in builders:
            raise ValueError(f"unknown shape {shape!r}; "
                             f"choose from {sorted(builders)}")
        mat = PBRMaterial(item.get("color", "#b8bcc2"),
                          roughness=item.get("roughness", 0.5),
                          metallic=item.get("metallic", 0.0))
        scene.add(builders[shape](item), mat,
                  position=tuple(item.get("position", (0, 0.5, 0))),
                  scale=item.get("scale", 1.0),
                  rotate_y=item.get("rotate_y", 0.0))
    light = spec.get("light") or {}
    if light:
        scene.light = DirectionalLight(
            direction=tuple(light.get("direction", (0.4, 0.6, 0.3))),
            intensity=light.get("intensity", 3.0))
    cam = spec.get("camera") or {}
    camera = Camera(position=tuple(cam.get("position", (0, 1.6, 4.5))),
                    look_at=tuple(cam.get("look_at", (0, 0.5, 0))),
                    fov_deg=cam.get("fov_deg", 45.0))
    return scene, camera


def _coerce_scene_camera(source, camera=None):
    """Accepted render inputs: (Scene, Camera) tuple/list, a bare
    Scene (+ camera= or default camera), {'scene':, 'camera':}, or a
    dict spec {'items': [...]}.  Anything else raises with the forms."""
    if isinstance(source, Scene):
        return source, camera or Camera()
    if isinstance(source, (tuple, list)) and len(source) == 2 \
            and isinstance(source[0], Scene) \
            and isinstance(source[1], Camera):
        return source[0], camera or source[1]
    if isinstance(source, dict) and "scene" in source:
        return _coerce_scene_camera(source["scene"],
                                    camera or source.get("camera"))
    if isinstance(source, dict) and "items" in source:
        scene, cam = _scene_from_dict(source)
        return scene, camera or cam
    raise ValueError(
        "render input must be (Scene, Camera), a Scene, "
        "{'scene': Scene, 'camera': Camera} or {'items': [...]} dict "
        f"spec; got {type(source).__name__}")


def render_png(source, path, width=960, height=540, camera=None, **kw):
    """Raster-render any accepted input form to a PNG file.

    Forms: ``(scene, camera)``, bare ``scene`` (+ ``camera=``),
    ``{"scene":..., "camera":...}``, ``{"items":[...]}`` dict spec.
    ``width``/``height`` set the resolution; ``transparent=True``
    writes RGBA with a clear background; ``seed=`` makes the SSAO
    kernel reproducible.  Extra kwargs pass to :func:`render`.
    Returns the path written."""
    if not str(path).lower().endswith(".png"):
        raise ValueError(f"output path must end in .png, got {path!r}")
    scene, cam = _coerce_scene_camera(source, camera)
    out = render(scene, cam, width=width, height=height, **kw)
    save_png(out["image"], path)
    return path


def preview_render(source, camera=None, width=320, height=180, spp=1,
                   seed=7, **kw):
    """Fast preview render at ``spp`` samples per pixel (SSAA).

    spp must be a perfect square (1, 4, 9, 16): the scene renders at
    sqrt(spp)x resolution with SSAO/SSR/bloom/contact shadows off and
    box-downsamples, so spp=1 is the fastest look and spp=4/16 trade
    time for clean edges.  Returns dict(image, spp, scale,
    render_width, render_height, elapsed_ms)."""
    import time
    scale = int(round(math.sqrt(spp))) if isinstance(spp, (int, float)) \
        and spp >= 1 else 0
    if scale < 1 or scale * scale != spp or spp > 16:
        raise ValueError(f"spp must be one of 1, 4, 9, 16, got {spp!r}")
    scene, cam = _coerce_scene_camera(source, camera)
    kw.setdefault("ssao", False)
    kw.setdefault("ssr", False)
    kw.setdefault("bloom", False)
    kw.setdefault("contact_shadows", False)
    t0 = time.perf_counter()
    out = render(scene, cam, width=width * scale, height=height * scale,
                 seed=seed, **kw)
    img = out["image"]
    if scale > 1:
        img = img.reshape(height, scale, width, scale, -1) \
            .mean(axis=(1, 3)).round().astype(np.uint8)
    return {"image": img, "spp": int(spp), "scale": scale,
            "width": width, "height": height,
            "render_width": width * scale, "render_height": height * scale,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
