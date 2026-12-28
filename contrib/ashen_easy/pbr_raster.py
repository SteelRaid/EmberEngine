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
Honest limits: CPU rasterizer (keep scenes < ~200k tris, res <= 1280x720
for interactive-ish times); SSR only reflects what is on screen; SSAO is
screen-space (halos possible at depth edges); no transparency/refraction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "PBRMaterial", "Mesh", "sphere", "plane", "box", "cylinder",
    "Camera", "DirectionalLight", "PointLight", "Environment", "Scene",
    "render", "aces_tonemap", "srgb_to_linear", "linear_to_srgb",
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

@dataclass
class Mesh:
    positions: np.ndarray          # (n,3) float
    normals: np.ndarray            # (n,3)
    indices: np.ndarray            # (m,3) int
    uvs: np.ndarray = None         # optional (n,2) glTF TEXCOORD_0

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
            idx += [(a, b, a + 1), (b, b + 1, a + 1)]
    return Mesh(np.array(pos), np.array(nor), np.array(idx))


def plane(size=10.0):
    h = size / 2
    pos = np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h], [-h, 0, h]], float)
    nor = np.tile([0, 1, 0], (4, 1)).astype(float)
    return Mesh(pos, nor, np.array([(0, 1, 2), (0, 2, 3)]))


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
        idx += [(base, base + 2, base + 1), (base, base + 3, base + 2)]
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
        idx += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
    for sign, y in ((1, hh), (-1, -hh)):                    # caps
        base = len(pos)
        pos.append([0, y, 0]); nor.append([0, sign, 0])
        for s in range(segments + 1):
            th = 2 * math.pi * s / segments
            pos.append([radius * math.cos(th), y, radius * math.sin(th)])
            nor.append([0, sign, 0])
        for s in range(segments):
            tri = (base, base + 1 + s, base + 2 + s)
            idx.append(tri if sign > 0 else tri[::-1])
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

    def __post_init__(self):
        for name in ("roughness", "metallic"):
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
        self.albedo = _hex_linear(self.color)
        self.emissive_rgb = _hex_linear(self.emissive) * self.emissive_strength

    @property
    def textured(self):
        return any(t is not None for t in (
            self.base_color_texture, self.metallic_roughness_texture,
            self.normal_texture))


def _sample_texture(tex, uv):
    """Bilinear repeat-wrap sample; uv (...,2) -> float RGB in [0,1].

    glTF UV origin is top-left, matching image row order, so v=0 is
    row 0 (no flip)."""
    h, w = tex.shape[:2]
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
    x = (u * w - 0.5) % w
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


class Environment:
    """HDR equirect environment + split-sum IBL data (built lazily)."""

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
        xi = _hammersley(samples)
        mips = [self.img]
        for level in range(1, levels):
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
                    Nc.shape[0], w_mip, samples, 3)
                mip[r0:r0 + 8] = (cols * ndotl[..., None]).sum(2) \
                    / np.maximum(ndotl.sum(2, keepdims=True), 1e-6)
            for _ in range(2):               # wrap-blur kills sample noise
                mip = (mip + np.roll(mip, 1, 1) + np.roll(mip, -1, 1)
                       + np.roll(mip, 1, 0) + np.roll(mip, -1, 0)) / 5.0
            mips.append(mip)
        self._prefiltered = mips
        return mips

    def sample_prefiltered(self, dirs, roughness):
        mips = self.prefiltered()
        level = np.clip(roughness, 0, 1) * (len(mips) - 1)
        lo = np.floor(level).astype(int)
        hi = np.minimum(lo + 1, len(mips) - 1)
        frac = (level - lo)[..., None]
        out = np.zeros(dirs.shape)
        for lv in range(len(mips)):
            m = (lo == lv) | (hi == lv)
            if not m.any():
                continue
            s = _sample_equirect(mips[lv], dirs[m])
            f = frac[..., 0][m][:, None]
            wgt = np.where((lo[m] == lv)[:, None], 1 - f, f)
            out[m] += s * wgt
        return out

    # -- diffuse irradiance (cosine convolution) --------------------------
    def irradiance(self, samples=256):
        if self._irradiance is not None:
            return self._irradiance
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
                            wpos, vpos)
    return dict(depth=depth, albedo=albedo, normal=normal, roughness=rough,
                metallic=metal, emissive=emissive, world_pos=wpos, view_pos=vpos,
                eye=eye, right=right, up=up, fwd=fwd, tan_half=tan_half)


def _raster_tri(verts, mat, width, height, tan_half, aspect, depth, albedo,
                normal, rough, metal, emissive, wpos, vpos):
            vx = np.array([v[0] for v in verts])
            vy = np.array([v[1] for v in verts])
            z = np.array([v[2] for v in verts])
            tri_pos = np.stack([v[3:6] for v in verts])
            tri_nor = np.stack([v[6:9] for v in verts])
            sx = (vx / (z * tan_half * aspect) * 0.5 + 0.5) * width
            sy = (0.5 - vy / (z * tan_half) * 0.5) * height
            area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0])
            if area < 0 and getattr(mat, "double_sided", False):
                # backface of a double-sided material: swap winding and
                # flip normals so it shades as the side facing camera
                flipped = [verts[0].copy(), verts[2].copy(),
                           verts[1].copy()]
                for v in flipped:
                    v[6:9] *= -1.0
                return _raster_tri(flipped, mat, width, height, tan_half,
                                   aspect, depth, albedo, normal, rough,
                                   metal, emissive, wpos, vpos)
            if area <= 0:                                  # backface / degenerate
                return
            x0, x1 = max(0, int(sx.min())), min(width - 1, int(sx.max()) + 1)
            y0, y1 = max(0, int(sy.min())), min(height - 1, int(sy.max()) + 1)
            if x1 < x0 or y1 < y0:
                return
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                                 np.arange(y0, y1 + 1) + 0.5)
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
            bary = np.stack([w0 / z[0], w1 / z[1], w2 / z[2]], axis=-1) \
                * frag_z[..., None]
            P = bary @ tri_pos
            N = bary @ tri_nor
            N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
            VP = np.stack([bary @ vx, bary @ vy, frag_z], axis=-1)
            ys, xs = np.nonzero(hit)
            gyi, gxi = ys + y0, xs + x0
            depth[gyi, gxi] = frag_z[hit]
            alb = np.broadcast_to(mat.albedo, (len(ys), 3)).copy()
            rgh = np.full(len(ys), mat.roughness)
            met = np.full(len(ys), mat.metallic)
            nrm = N[hit]
            if mat.textured:
                tri_uv = np.stack([v[9:11] for v in verts])
                uv = (bary @ tri_uv)[hit]
                if mat.base_color_texture is not None:
                    alb = alb * srgb_to_linear(
                        _sample_texture(mat.base_color_texture, uv))
                if mat.metallic_roughness_texture is not None:
                    mr = _sample_texture(
                        mat.metallic_roughness_texture, uv)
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
                            ts = _sample_texture(mat.normal_texture, uv) \
                                * 2.0 - 1.0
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
            wpos[gyi, gxi] = P[hit]
            vpos[gyi, gxi] = VP[hit]


def _shadow_map(items, light_dir, size=640):
    """Orthographic depth from the light; returns (depth, basis, extent)."""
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
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                                 np.arange(y0, y1 + 1) + 0.5)
            w0 = ((sx[1] - gx) * (sy[2] - gy) - (sx[2] - gx) * (sy[1] - gy)) / area
            w1 = ((sx[2] - gx) * (sy[0] - gy) - (sx[0] - gx) * (sy[2] - gy)) / area
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            hgt = w0 * pz[tri][0] + w1 * pz[tri][1] + w2 * pz[tri][2]
            sub = depth[y0:y1 + 1, x0:x1 + 1]
            upd = inside & (hgt > sub)
            sub[upd] = hgt[upd]
    return depth, right, up, L, extent


def _shadow_factor(smap, wpos, normal, light_dir):
    depth, right, up, L, extent = smap
    size = depth.shape[0]
    biased = wpos + normal * 0.04
    px, py, pz = biased @ right, biased @ up, biased @ L
    sx = (px / extent * 0.5 + 0.5) * size
    sy = (0.5 - py / extent * 0.5) * size
    lit = np.zeros(px.shape)
    for dx in (-1, 0, 1):                        # 3x3 PCF
        for dy in (-1, 0, 1):
            ix = np.clip((sx + dx).astype(int), 0, size - 1)
            iy = np.clip((sy + dy).astype(int), 0, size - 1)
            lit += (pz >= depth[iy, ix] - 0.02)
    lit /= 9.0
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


# ---------------------------------------------------------------- render

def render(scene, camera, width=960, height=540, exposure=1.0,
           tonemap="aces", bloom=True, bloom_strength=0.55, bloom_threshold=1.0,
           ssao=True, ssao_strength=1.0, ssao_radius=0.35, ssr=True, background=True,
           fog_density=0.0):
    """Render -> dict(image uint8, hdr, passes{...})."""
    if scene.env is None:
        scene.env = Environment.procedural_sky(
            sun_dir=scene.light.direction)
    g = _rasterize(scene._items, camera, width, height)
    depth, N, albedo = g["depth"], g["normal"], g["albedo"]
    rough = np.clip(g["roughness"], 0.03, 1.0)
    metal = g["metallic"]
    hit = np.isfinite(depth)
    V = g["eye"] - g["world_pos"]
    V /= np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-9)
    ndotv = np.clip((N * V).sum(-1), 0, 1)
    f0 = 0.04 * (1 - metal[..., None]) + albedo * metal[..., None]

    ao = ssao_pass(g, strength=ssao_strength, radius=ssao_radius) if ssao else np.ones_like(depth)

    # ---- direct lighting (GGX) ----
    hdr = np.zeros((height, width, 3))
    lights = []
    L = np.asarray(scene.light.direction, float); L /= np.linalg.norm(L)
    shadow = np.ones_like(depth)
    if scene.light.shadows and scene._items:
        smap = _shadow_map(scene._items, L)
        shadow = _shadow_factor(smap, g["world_pos"], N, L)
    lights.append((np.broadcast_to(L, N.shape),
                   np.array(scene.light.color) * scene.light.intensity, shadow))
    for pl in scene.point_lights:
        to_l = np.asarray(pl.position, float) - g["world_pos"]
        dist = np.linalg.norm(to_l, axis=-1, keepdims=True)
        lights.append((to_l / np.maximum(dist, 1e-6),
                       np.array(pl.color) * pl.intensity
                       / np.maximum(dist[..., 0] ** 2, 0.01)[..., None],
                       np.ones_like(depth)))
    for Ldir, radiance, atten in lights:
        H = Ldir + V
        H /= np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-9)
        ndotl = np.clip((N * Ldir).sum(-1), 0, 1)
        ndoth = np.clip((N * H).sum(-1), 0, 1)
        vdoth = np.clip((V * H).sum(-1), 0, 1)
        D = ggx_d(ndoth, rough)
        G = smith_g(ndotv, ndotl, rough)
        F = fresnel_schlick(vdoth[..., None], f0)
        spec = np.minimum(D[..., None] * G[..., None] * F
                          / np.maximum(4 * ndotv * ndotl, 1e-3)[..., None],
                          40.0)   # clamp mirror-glint fireflies
        kd = (1 - F) * (1 - metal[..., None])
        diffuse = kd * albedo / math.pi
        hdr += (diffuse + spec) * radiance * ndotl[..., None] * atten[..., None]

    # ---- IBL split-sum ----
    env = scene.env
    refl_dir = 2 * (N * V).sum(-1, keepdims=True) * N - V
    prefiltered = env.sample_prefiltered(refl_dir, rough)
    lut = _sample_lut(ndotv, rough)
    F_ibl = _fresnel_roughness(ndotv[..., None], f0, rough[..., None])
    spec_ibl = prefiltered * (F_ibl * lut[..., 0:1] + lut[..., 1:2])
    irradiance = env.sample_irradiance(N)
    kd_ibl = (1 - F_ibl) * (1 - metal[..., None])
    diffuse_ibl = kd_ibl * albedo * irradiance / math.pi
    hdr += (diffuse_ibl + spec_ibl) * scene.ibl_intensity * ao[..., None]

    hdr += g["emissive"]
    hdr = np.where(hit[..., None], hdr, 0.0)

    # ---- background from environment ----
    if background:
        ys, xs = np.mgrid[0:height, 0:width]
        ndc_x = (xs + 0.5) / width * 2 - 1
        ndc_y = 1 - (ys + 0.5) / height * 2
        dirs = (g["right"] * (ndc_x * g["tan_half"] * width / height)[..., None]
                + g["up"] * (ndc_y * g["tan_half"])[..., None] + g["fwd"])
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        hdr = np.where(hit[..., None], hdr, env.background(dirs))

    # ---- SSR composite (replaces part of IBL specular where it hits) ----
    ssr_rgb, ssr_w = (ssr_pass(g, hdr) if ssr
                      else (np.zeros_like(hdr), np.zeros_like(depth)))
    if ssr:
        hdr = hdr * (1 - ssr_w[..., None] * 0.85) + ssr_rgb * ssr_w[..., None]

    if fog_density > 0:                      # exp fog toward horizon colour
        fog_col = env.background(np.array([[1.0, 0.02, 0.0]]))[0]
        f = 1 - np.exp(-fog_density * np.where(hit, depth, 60.0))
        hdr = hdr * (1 - f[..., None]) + fog_col * f[..., None]

    # ---- bloom + tonemap ----
    bloom_buf = bloom_pass(hdr, bloom_threshold, bloom_strength) \
        if bloom else np.zeros_like(hdr)
    final_hdr = hdr + bloom_buf
    exposed = final_hdr * exposure
    if tonemap == "aces":
        ldr = aces_tonemap(exposed)
    elif tonemap == "reinhard":
        ldr = exposed / (1 + exposed)
    elif tonemap == "none":
        ldr = np.clip(exposed, 0, 1)
    else:
        raise ValueError(f"tonemap must be aces/reinhard/none, got {tonemap!r}")
    image = (linear_to_srgb(ldr) * 255 + 0.5).astype(np.uint8)

    return {
        "image": image, "hdr": final_hdr,
        "passes": {
            "albedo": albedo, "normal": N, "depth": depth,
            "roughness": rough, "metallic": metal, "ssao": ao,
            "ssr": ssr_rgb, "ssr_weight": ssr_w, "bloom": bloom_buf,
            "shadow": shadow, "hdr_pre_bloom": hdr,
        },
    }


def save_png(image_uint8, path):
    from PIL import Image
    Image.fromarray(np.asarray(image_uint8, np.uint8)).save(path)
    return path
