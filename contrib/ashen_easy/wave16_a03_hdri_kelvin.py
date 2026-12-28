"""Wave16 A03: HDRI image-based lighting + Kelvin / watt-power lights.

Blender-parity slice (World HDRI + light temperature/power), easy API:

    from wave16_a03_hdri_kelvin import hdri_world, kelvin_light, install

    world = hdri_world("studio.hdr", strength=1.0, rotation_deg=30)
    # or: hdri_world("studio") / hdri_world("sunset") / make_hdri(emitters)
    lights = [
        kelvin_light("sun",   kelvin=5600, power=3.0),          # W/m^2
        kelvin_light("point", kelvin=2700, power=60, at=(-3,-2,3)),   # W
        kelvin_light("spot",  kelvin=3200, power=120, at=(4,-3,5),
                     target=(0,0,1), cone_deg=45),              # W
        kelvin_light("area",  kelvin=4500, power=180, at=(0,-4,4),
                     target=(0,0,1), size=(2.4,1.2)),           # W
    ]
    with install(renderer, world, lights, shadows=True) as handle:
        frame = renderer.render(scene, camera)   # IBL + lights + HDRI sky
        handle.set_ibl(False)                    # on/off proof toggles
        handle.set_lights_enabled(False)

What is real here (not data-only):
  * HDRI equirect (.hdr Radiance via textures.load_environment, LDR
    png/jpg sRGB-decoded, or a float array / procedural env) baked to
    L2 spherical-harmonics irradiance (9 RGB coeffs, solid-angle exact)
    + a GGX-prefiltered specular mip chain (Hammersley importance
    sampling, Karis split-sum, N=V=R) packed in one atlas texture.
  * GLSL injection into the *current* Ashen Core surface.frag: diffuse
    IBL replaces the stock ambient-sky term, specular IBL uses the
    prefilter atlas by roughness, HDRI also draws as the background
    (sky.frag swap) with its own background_strength (Blender's
    Light-Path background trick, approximated by one knob).
  * Multi-light shading reuses multilight.py's GLSL + packing + LTC
    area lights + shadow_atlas.py shadows, but with a patch written
    against the current core shader (this module also rewrites the
    ambient term for IBL, so it carries its own patch; multilight's
    own patch was re-synced to surface.frag in wave18).
  * Kelvin = Planckian locus (Kim et al. CIE xy -> XYZ -> linear sRGB,
    max-channel normalised so power keeps its meaning), 1000..20000 K.
  * Power = Blender units: sun W/m^2 (irradiance as-is), point W
    (intensity P/4pi), spot W (P / cone solid angle), area W
    (Lambertian radiance P/(pi*A); multilight power = P/pi).

Honest limits: IBL has no occlusion/probes (one world env, AO only via
the material ao term); prefilter is equirect-atlas, not cubemap (pole
pinching, seam clamp); background is not ray-traced (no refraction of
the HDRI); EXR env files still unsupported (textures.py limit, raises);
multiple suns share the stock shadow map (multilight limit); Kelvin
colour is max-normalised, not absolute spectral radiance.
Metres, Z-up, linear RGB. numpy required; GL only inside install().
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "kelvin_to_linear_rgb", "kelvin_to_srgb", "kelvin_to_hex",
    "KELVIN_PRESETS", "mired", "kelvin_from_mired", "white_balance_gains",
    "blender_power_to_multilight", "kelvin_light", "power_report",
    "HDRIWorld", "hdri_world", "make_hdri", "BakedIBL", "bake_ibl",
    "sh_basis", "patch_fragment", "patch_sky_fragment",
    "install", "InstallHandle", "cheat_sheet",
]

KELVIN_PRESETS = {
    "candle": 1900, "warm_home": 2700, "tungsten": 3200, "halogen": 3400,
    "morning": 4300, "daylight": 5600, "noon": 6500, "overcast": 7000,
    "shade": 7500, "blue_sky": 10000,
}


def _sibling(name):
    try:
        return __import__(name)
    except ImportError:
        from importlib import import_module
        return import_module(f".{name}", __package__)


def _num(v, name, lo=None, hi=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {v!r}.") from None
    if not math.isfinite(v) or (lo is not None and v < lo) \
            or (hi is not None and v > hi):
        raise ValueError(f"{name} must be finite"
                         + (f" >= {lo}" if lo is not None else "")
                         + (f" <= {hi}" if hi is not None else "")
                         + f", got {v!r}.")
    return v


def _vec3(v, name):
    try:
        x, y, z = (float(a) for a in v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {v!r}.") from None
    if not all(math.isfinite(a) for a in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {v!r}.")
    return (x, y, z)


# ------------------------------------------------------------------- Kelvin
def _planckian_xy(kelvin):
    """CIE 1931 xy of a blackbody (Kim et al. approximation)."""
    t = kelvin
    if t <= 4000:
        x = (-0.2661239 * (1000.0 / t) ** 3 - 0.2343589 * (1000.0 / t) ** 2
             + 0.8776956 * (1000.0 / t) + 0.179910)
    else:
        x = (-3.0258469 * (1000.0 / t) ** 3 + 2.1070379 * (1000.0 / t) ** 2
             + 0.2226347 * (1000.0 / t) + 0.240390)
    if t <= 2222:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    elif t <= 4000:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    return x, y


def kelvin_to_linear_rgb(kelvin):
    """Colour temperature -> linear sRGB, max channel = 1.

    Planckian locus via CIE xy (valid ~1667..25000 K; below that the
    locus is extrapolated and clamped, still monotonic warm). Accepts a
    preset name ('tungsten', 'daylight', ...). 6500 K ~= (1, 1, 1).
    """
    if isinstance(kelvin, str):
        key = kelvin.strip().lower()
        if key not in KELVIN_PRESETS:
            raise ValueError(f"Unknown Kelvin preset {kelvin!r}. Valid: "
                             f"{', '.join(sorted(KELVIN_PRESETS))}, or 1000..20000.")
        kelvin = KELVIN_PRESETS[key]
    k = _num(kelvin, "kelvin", 1000, 20000)
    if k < 1667:
        # Planckian xy fit starts at 1667 K; below that use the Tanner
        # Helland sRGB fit (same as lights.py), decoded + normalised.
        t = k / 100.0
        srgb = (1.0,
                min(255.0, max(0.0, 99.4708025861 * math.log(t)
                               - 161.1195681661)) / 255.0,
                0.0 if t <= 19 else min(255.0, max(
                    0.0, 138.5177312231 * math.log(t - 10)
                    - 305.0447927307)) / 255.0)
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
               for c in srgb]
        peak = max(lin) or 1.0
        return tuple(c / peak for c in lin)
    x, y = _planckian_xy(k)
    if y <= 1e-6:
        raise ValueError(f"kelvin {k} gives a degenerate chromaticity.")
    xyz = (x / y, 1.0, (1.0 - x - y) / y)
    # XYZ (D65) -> linear sRGB
    m = ((3.2406, -1.5372, -0.4986), (-0.9689, 1.8758, 0.0415),
         (0.0557, -0.2040, 1.0570))
    rgb = [max(0.0, sum(m[i][j] * xyz[j] for j in range(3))) for i in range(3)]
    peak = max(rgb) or 1.0
    return tuple(c / peak for c in rgb)


def kelvin_to_srgb(kelvin):
    def enc(c):
        return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return tuple(min(1.0, enc(c)) for c in kelvin_to_linear_rgb(kelvin))


def kelvin_to_hex(kelvin):
    return "#" + "".join(f"{round(c * 255):02x}" for c in kelvin_to_srgb(kelvin))


def mired(kelvin):
    """Micro reciprocal degrees (photography colour-shift unit)."""
    return 1e6 / _num(kelvin, "kelvin", 1000, 20000)


def kelvin_from_mired(value):
    return 1e6 / _num(value, "mired", 50, 1000)


def white_balance_gains(kelvin):
    """Per-channel gains that neutralise a light of this temperature
    (divide by its colour, green kept at 1)."""
    r, g, b = kelvin_to_linear_rgb(kelvin)
    return (g / max(r, 1e-6), 1.0, g / max(b, 1e-6))


# ------------------------------------------------------------- watt -> rig
def blender_power_to_multilight(kind, power, cone_deg=45.0, size=None,
                                shape="rect"):
    """Blender power -> multilight.py power (see module docstring).

    sun: W/m^2 as-is. point: W -> P/(4pi) candela-ish intensity.
    spot: W -> P / (2pi(1-cos(cone/2))). area: W -> P/pi (the shader
    divides by area, giving Lambertian radiance P/(pi*A)).
    """
    kind = str(kind).strip().lower()
    p = _num(power, f"{kind} power", 0)
    if kind in ("sun", "directional"):
        return p
    if kind in ("point", "bulb"):
        return p / (4.0 * math.pi)
    if kind in ("spot", "spotlight"):
        cone = _num(cone_deg, "cone_deg", 1, 179)
        omega = 2.0 * math.pi * (1.0 - math.cos(math.radians(cone / 2)))
        return p / max(omega, 1e-9)
    if kind in ("area", "softbox", "rect"):
        return p / math.pi
    raise ValueError(f"Unknown light kind {kind!r}. Valid: sun, point, spot, area.")


def kelvin_light(kind="point", kelvin=5600, power=60.0, name=None,
                 exposure_scale=1.0, **kw):
    """One Blender-style light as a multilight-ready dict.

    kelvin_light("area", kelvin=2700, power=180, at=(0,-4,4),
                 target=(0,0,1), size=(2.4,1.2))
    Extras pass through: at/position, target, direction, cone_deg,
    blend, radius, range, decay, cast_shadow, shadow, enabled.
    The Blender spec is kept under "_blender" for reporting/round-trip.
    """
    kind = str(kind).strip().lower()
    if kind not in ("sun", "point", "spot", "area"):
        raise ValueError(f"Unknown light kind {kind!r}. Valid: sun, point, spot, area.")
    scale = _num(exposure_scale, "exposure_scale", 0)
    cone = kw.get("cone_deg", kw.get("cone", 45.0))
    ml_power = blender_power_to_multilight(kind, power, cone_deg=cone) * scale
    rgb = kelvin_to_linear_rgb(kelvin)
    out = {"type": kind, "name": name or f"{kind}_{int(float(kelvin))}k"
           if not isinstance(kelvin, str) else (name or f"{kind}_{kelvin}"),
           "power": ml_power, "rgb": rgb, "kelvin": kelvin}
    if "at" in kw:
        kw["position"] = kw.pop("at")
    if "cone" in kw:
        kw["cone_deg"] = kw.pop("cone")
    if kind == "area" and "size" in kw:
        size = kw.pop("size")
        if isinstance(size, (list, tuple)):
            kw.setdefault("width", float(size[0]))
            kw.setdefault("height", float(size[1]))
        else:
            kw.setdefault("width", float(size))
            kw.setdefault("height", float(size))
    out.update(kw)
    out["_blender"] = {"kind": kind, "kelvin": kelvin, "power_w": float(power),
                       "unit": "W/m2" if kind == "sun" else "W",
                       "exposure_scale": scale,
                       "multilight_power": ml_power, "rgb_linear": list(rgb),
                       "hex_srgb": kelvin_to_hex(kelvin)}
    return out


def power_report(lights):
    """Rows of (name, kind, kelvin, blender power, multilight power)."""
    rows = []
    for light in lights:
        b = light.get("_blender", {}) if isinstance(light, dict) else {}
        rows.append({"name": light.get("name", "?"), "kind": light.get("type"),
                     "kelvin": b.get("kelvin", light.get("kelvin")),
                     "power_blender": b.get("power_w"),
                     "unit": b.get("unit"),
                     "power_multilight": round(float(light.get("power", 0)), 4),
                     "hex_srgb": b.get("hex_srgb")})
    return rows


# -------------------------------------------------------------------- HDRI
def _dirs_for_grid(w, h):
    """Unit directions (h,w,3), row 0 = zenith, +X at u=0.5 (textures.py)."""
    u = (np.arange(w) + 0.5) / w
    v = 1.0 - (np.arange(h) + 0.5) / h
    phi = (u - 0.5) * 2 * np.pi
    lat = (v - 0.5) * np.pi
    cos_lat = np.cos(lat)[:, None]
    return np.stack([cos_lat * np.cos(phi)[None, :],
                     cos_lat * np.sin(phi)[None, :],
                     np.sin(lat)[:, None] * np.ones((1, w))], axis=2)


def _solid_angles(w, h):
    theta = (np.arange(h) + 0.5) / h * np.pi        # from zenith
    return (np.sin(theta) * (np.pi / h) * (2 * np.pi / w))[:, None] \
        * np.ones((1, w))


def sh_basis(dirs):
    """Real SH L2 basis (...,9), z-up convention shared CPU/GLSL."""
    d = np.asarray(dirs, dtype=np.float64)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([
        np.full_like(x, 0.2820947918),
        0.4886025119 * y, 0.4886025119 * z, 0.4886025119 * x,
        1.0925484306 * x * y, 1.0925484306 * y * z,
        0.3153915653 * (3 * z * z - 1), 1.0925484306 * x * z,
        0.5462742153 * (x * x - y * y)], axis=-1)


_SH_A = np.array([np.pi] + [2 * np.pi / 3] * 3 + [np.pi / 4] * 5)


@dataclass
class BakedIBL:
    sh_coeffs: np.ndarray          # (9,3) radiance SH, strength applied
    atlas: np.ndarray              # (atlas_h, atlas_w, 3) float32 prefilter
    levels: list                   # [(y0, w, h, roughness), ...] image rows
    stats: dict = field(default_factory=dict)

    def irradiance(self, normal):
        """E(n) = integral L(w) max(n.w,0) dw  (linear RGB tuple)."""
        n = np.asarray(_vec3(normal, "normal"), float)
        n /= max(np.linalg.norm(n), 1e-12)
        e = (_SH_A * sh_basis(n)) @ self.sh_coeffs
        return tuple(float(c) for c in np.maximum(e, 0))

    def specular(self, reflect_dir, roughness):
        """Prefiltered radiance toward reflect_dir at roughness (CPU twin
        of the GLSL atlas sample, bilinear, level-blended)."""
        d = np.asarray(_vec3(reflect_dir, "reflect_dir"), float)
        d /= max(np.linalg.norm(d), 1e-12)
        u = 0.5 + math.atan2(d[1], d[0]) / (2 * math.pi)
        v = 0.5 + math.asin(max(-1.0, min(1.0, d[2]))) / math.pi
        lod = min(1.0, max(0.0, float(roughness))) * (len(self.levels) - 1)
        lo, hi = int(math.floor(lod)), min(int(math.ceil(lod)),
                                           len(self.levels) - 1)
        frac = lod - lo
        return tuple(float(c) for c in
                     (1 - frac) * self._sample_level(lo, u, v)
                     + frac * self._sample_level(hi, u, v))

    def _sample_level(self, level, u, v):
        y0, w, h, _rough = self.levels[level]
        x = min(max(u * w - 0.5, 0.0), w - 1.0)
        y = min(max((1 - v) * h - 0.5, 0.0), h - 1.0)
        x0, y0i = int(math.floor(x)), int(math.floor(y))
        x1, y1i = min(x0 + 1, w - 1), min(y0i + 1, h - 1)
        fx, fy = x - x0, y - y0i
        a = self.atlas
        return ((a[y0 + y0i, x0] * (1 - fx) + a[y0 + y0i, x1] * fx) * (1 - fy)
                + (a[y0 + y1i, x0] * (1 - fx) + a[y0 + y1i, x1] * fx) * fy)

    def shade(self, normal, view_dir, albedo=(0.7, 0.7, 0.7), roughness=0.5,
              metallic=0.0, ao=1.0, diffuse_strength=1.0,
              specular_strength=1.0):
        """Split-sum IBL outgoing radiance at a point (CPU reference)."""
        n = np.asarray(_vec3(normal, "normal"), float)
        n /= max(np.linalg.norm(n), 1e-12)
        v = np.asarray(_vec3(view_dir, "view_dir"), float)
        v /= max(np.linalg.norm(v), 1e-12)
        alb = np.asarray(_vec3(albedo, "albedo"), float)
        rough = min(1.0, max(0.0, float(roughness)))
        metal = min(1.0, max(0.0, float(metallic)))
        ndv = max(float(n @ v), 0.0)
        refl = 2 * ndv * n - v
        diffuse = alb * (1 - metal) / np.pi \
            * np.array(self.irradiance(n)) * diffuse_strength
        f0 = 0.04 * (1 - metal) + alb * metal
        # Karis analytic BRDF approx (split-sum second term).
        r = rough
        a = np.array([-1.0, -0.0275, -0.572, 0.022])
        b = np.array([1.0, 0.0425, 1.04, -0.04])
        c = r * a + b
        a004 = min(c[0] * c[0], np.exp2(-9.28 * ndv))
        brdf = (-1.04 * a004 + c[2], 1.04 * a004 + c[3])
        spec = np.array(self.specular(refl, rough)) \
            * (f0 * brdf[0] + brdf[1]) * specular_strength
        return tuple(float(c) for c in ao * (diffuse + spec))


def _sample_env(env, dirs):
    """Bilinear equirect sample of env (h,w,3) at dirs (...,3)."""
    h, w = env.shape[:2]
    d = dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
    u = (0.5 + np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi)) % 1.0
    v = 0.5 + np.arcsin(np.clip(d[..., 2], -1, 1)) / np.pi
    x = u * w - 0.5
    y = (1 - v) * h - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0m, x1m = x0 % w, (x0 + 1) % w
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    return ((env[y0c, x0m] * (1 - fx) + env[y0c, x1m] * fx) * (1 - fy)
            + (env[y1c, x0m] * (1 - fx) + env[y1c, x1m] * fx) * fy)


def _hammersley(n):
    i = np.arange(n, dtype=np.float64)
    bits = np.zeros(n, dtype=np.uint64)
    v = i.astype(np.uint64)
    for k in range(32):
        bits |= ((v >> np.uint64(k)) & np.uint64(1)) << np.uint64(31 - k)
    return np.stack([i / n, bits.astype(np.float64) / 2**32], axis=1)


def _prefilter_level(env, w, h, roughness, samples):
    dirs = _dirs_for_grid(w, h).reshape(-1, 3)          # R = N = V
    if roughness <= 0.001:
        return _sample_env(env, dirs).reshape(h, w, 3)
    xi = _hammersley(samples)
    a = roughness * roughness
    phi = 2 * np.pi * xi[:, 0]
    cos_t = np.sqrt((1 - xi[:, 1]) / (1 + (a * a - 1) * xi[:, 1]))
    sin_t = np.sqrt(np.maximum(0.0, 1 - cos_t ** 2))
    half_local = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi),
                           cos_t], axis=1)              # (S,3) tangent space
    up = np.where(np.abs(dirs[:, 2:3]) < 0.999,
                  np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    tangent = np.cross(up, dirs)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    bitangent = np.cross(dirs, tangent)
    half = (tangent[:, None, :] * half_local[None, :, 0:1]
            + bitangent[:, None, :] * half_local[None, :, 1:2]
            + dirs[:, None, :] * half_local[None, :, 2:3])   # (P,S,3)
    light = 2 * np.sum(dirs[:, None, :] * half, axis=2, keepdims=True) * half \
        - dirs[:, None, :]
    ndl = np.sum(dirs[:, None, :] * light, axis=2)           # (P,S)
    valid = ndl > 0
    rad = _sample_env(env, light.reshape(-1, 3)).reshape(len(dirs), samples, 3)
    weight = np.where(valid, ndl, 0.0)
    out = np.sum(rad * weight[:, :, None], axis=1) \
        / np.maximum(np.sum(weight, axis=1, keepdims=True), 1e-12)
    return out.reshape(h, w, 3)


def bake_ibl(env, strength=1.0, rotation_deg=0.0, tint=(1.0, 1.0, 1.0),
             levels=6, base_size=(256, 128), samples=64):
    """Equirect float env (h,w,3) -> BakedIBL (SH + GGX prefilter atlas).

    Rotation/tint/strength are baked in, so the shader stays trivial
    and CPU/GL agree. Deterministic (Hammersley, no RNG).
    """
    env = np.asarray(env, dtype=np.float64)
    if env.ndim != 3 or env.shape[2] != 3 or min(env.shape[:2]) < 4:
        raise ValueError(f"env must be (h,w,3) with h,w>=4, got {env.shape}.")
    if not np.all(np.isfinite(env)) or (env < 0).any():
        raise ValueError("env radiance must be finite and >= 0.")
    strength = _num(strength, "strength", 0)
    tint = np.asarray(_vec3(tint, "tint"), float)
    if (tint < 0).any():
        raise ValueError(f"tint channels must be >= 0, got {tint}.")
    # Resample to base size with rotation about Z (u shift).
    bw, bh = int(base_size[0]), int(base_size[1])
    dirs = _dirs_for_grid(bw, bh)
    if rotation_deg:
        r = math.radians(-float(rotation_deg))
        c, s = math.cos(r), math.sin(r)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        dirs = dirs @ rot.T
    base = _sample_env(env, dirs) * strength * tint
    # SH irradiance coeffs from the baked base (solid-angle weighted).
    omega = _solid_angles(bw, bh)
    basis = sh_basis(_dirs_for_grid(bw, bh))                  # (h,w,9)
    coeffs = np.einsum("hwi,hwc,hw->ic", basis, base, omega)
    # Prefilter atlas: levels stacked vertically, left-aligned.
    level_rows, y0 = [], 0
    for level in range(levels):
        w, h = max(8, bw >> level), max(4, bh >> level)
        rough = level / max(levels - 1, 1)
        img = _prefilter_level(base, w, h, rough,
                               samples if level else 1)
        level_rows.append((y0, w, h, rough, img))
        y0 += h
    atlas = np.zeros((y0, bw, 3), dtype=np.float32)
    for y0l, w, h, _r, img in level_rows:
        atlas[y0l:y0l + h, :w] = img.astype(np.float32)
    lum = base @ np.array([0.2126, 0.7152, 0.0722])
    peak = np.unravel_index(np.argmax(lum), lum.shape)
    stats = {
        "env_size": [int(env.shape[1]), int(env.shape[0])],
        "base_size": [bw, bh], "levels": levels, "samples_per_texel": samples,
        "strength": strength, "rotation_deg": float(rotation_deg) % 360,
        "mean_radiance": [round(float(c), 4) for c in base.mean(axis=(0, 1))],
        "peak_radiance": round(float(lum.max()), 3),
        "dominant_direction": [round(float(c), 3) for c in
                               _dirs_for_grid(bw, bh)[peak]],
        "irradiance_up": [round(c, 4) for c in
                          BakedIBL(coeffs, atlas, []).irradiance((0, 0, 1))],
        "irradiance_down": [round(c, 4) for c in
                            BakedIBL(coeffs, atlas, []).irradiance((0, 0, -1))],
        "atlas_size": [int(atlas.shape[1]), int(atlas.shape[0])],
        "atlas_bytes": int(atlas.nbytes),
    }
    return BakedIBL(coeffs, atlas,
                    [(y, w, h, r) for y, w, h, r, _i in level_rows], stats)


@dataclass
class HDRIWorld:
    """Blender World: HDRI env + strength/rotation/tint + background."""
    env: np.ndarray
    name: str = "world"
    source: str = ""
    strength: float = 1.0
    rotation_deg: float = 0.0
    kelvin: object = None            # tint temperature (multiplies env)
    tint: object = None              # linear rgb, wins over kelvin
    background_strength: object = None   # None = strength
    diffuse_strength: float = 1.0
    specular_strength: float = 1.0
    _baked: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.env = np.asarray(self.env, dtype=np.float64)
        if self.env.ndim != 3 or self.env.shape[2] != 3:
            raise ValueError(f"env must be (h,w,3), got {self.env.shape}.")
        self.strength = _num(self.strength, "world strength", 0)
        self.rotation_deg = _num(self.rotation_deg, "rotation_deg") % 360
        self.diffuse_strength = _num(self.diffuse_strength, "diffuse_strength", 0)
        self.specular_strength = _num(self.specular_strength,
                                      "specular_strength", 0)
        if self.background_strength is not None:
            self.background_strength = _num(self.background_strength,
                                            "background_strength", 0)
        _ = self.tint_rgb            # validate eagerly

    @property
    def tint_rgb(self):
        if self.tint is not None:
            return _vec3(self.tint, "tint")
        if self.kelvin is not None:
            return kelvin_to_linear_rgb(self.kelvin)
        return (1.0, 1.0, 1.0)

    @property
    def bg_strength(self):
        return self.strength if self.background_strength is None \
            else self.background_strength

    def bake(self, **kw):
        if self._baked is None or kw:
            baked = bake_ibl(self.env, strength=self.strength,
                             rotation_deg=self.rotation_deg,
                             tint=self.tint_rgb, **kw)
            if not kw:
                self._baked = baked
            return baked
        return self._baked

    def background_rgb(self, direction):
        """Linear HDRI radiance seen looking along direction (CPU)."""
        d = np.asarray(_vec3(direction, "direction"), float)
        if self.rotation_deg:
            r = math.radians(-self.rotation_deg)
            c, s = math.cos(r), math.sin(r)
            d = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]])
        rgb = _sample_env(self.env, d[None, :])[0]
        return tuple(float(c) for c in
                     rgb * self.bg_strength * np.array(self.tint_rgb))

    def to_dict(self):
        return {"name": self.name, "source": self.source,
                "strength": self.strength, "rotation_deg": self.rotation_deg,
                "kelvin": self.kelvin, "tint": self.tint,
                "background_strength": self.background_strength,
                "diffuse_strength": self.diffuse_strength,
                "specular_strength": self.specular_strength,
                "env_size": [int(self.env.shape[1]), int(self.env.shape[0])]}


def hdri_world(source="studio", **kw):
    """World from a .hdr/.png path, 'studio'/'sunset'/'sky' preset, an
    EnvironmentTexture, or a float (h,w,3) array. Kwargs: strength,
    rotation_deg, kelvin, tint, background_strength, diffuse_strength,
    specular_strength, name."""
    if isinstance(source, HDRIWorld):
        if kw:
            raise ValueError("hdri_world(world, ...) overrides not supported; "
                             "set fields on the HDRIWorld instead.")
        return source
    if isinstance(source, np.ndarray):
        return HDRIWorld(source, name=kw.pop("name", "array"),
                         source="array", **kw)
    if hasattr(source, "pixels") and hasattr(source, "width"):
        env = np.asarray(source.pixels, float).reshape(
            source.height, source.width, 3)
        return HDRIWorld(env, name=kw.pop("name", getattr(source, "name", "env")),
                         source=getattr(source, "source", "environment"), **kw)
    text = str(source)
    if text.lower() in ("studio", "sunset", "sky"):
        tex = _sibling("textures")
        env_tex = tex.procedural_environment(text.lower(), size=(512, 256))
        env = np.asarray(env_tex.pixels, float).reshape(256, 512, 3)
        return HDRIWorld(env, name=kw.pop("name", text.lower()),
                         source=f"procedural:{text.lower()}", **kw)
    tex = _sibling("textures")
    env_tex = tex.load_environment(text)     # .hdr real HDR; LDR decoded
    env = np.asarray(env_tex.pixels, float).reshape(
        env_tex.height, env_tex.width, 3)
    return HDRIWorld(env, name=kw.pop("name", text.rsplit("/", 1)[-1]),
                     source=text, **kw)


def make_hdri(emitters=(), sky=(0.10, 0.16, 0.28), horizon=(0.55, 0.50, 0.42),
              ground=(0.16, 0.13, 0.10), size=(512, 256), name="custom",
              **kw):
    """Procedural HDRI from a gradient + softbox/sun emitters.

    emitters: dicts {direction=(x,y,z) or azimuth_deg/elevation_deg,
    kelvin= or color=linear rgb, power=radiance, angle_deg=disc radius,
    softness=0..1}. Returns an HDRIWorld with real HDR range.
    """
    w, h = int(size[0]), int(size[1])
    dirs = _dirs_for_grid(w, h)
    z = dirs[..., 2]
    sky_c, hor_c, gnd_c = (np.asarray(_vec3(c, n), float)
                           for c, n in ((sky, "sky"), (horizon, "horizon"),
                                        (ground, "ground")))
    t_up = np.clip(z, 0, 1)[..., None] ** 0.6
    t_dn = np.clip(-z, 0, 1)[..., None] ** 0.7
    env = np.where(z[..., None] >= 0,
                   hor_c * (1 - t_up) + sky_c * t_up,
                   hor_c * (1 - t_dn) + gnd_c * t_dn)
    for e in emitters:
        e = dict(e)
        if "direction" in e:
            d = np.asarray(_vec3(e.pop("direction"), "emitter direction"), float)
        else:
            az = math.radians(e.pop("azimuth_deg", 225.0))
            el = math.radians(e.pop("elevation_deg", 40.0))
            d = np.array([math.cos(az) * math.cos(el),
                          math.sin(az) * math.cos(el), math.sin(el)])
        d = d / max(np.linalg.norm(d), 1e-12)
        power = _num(e.pop("power", 10.0), "emitter power", 0)
        angle = _num(e.pop("angle_deg", 12.0), "emitter angle_deg", 0.1, 90)
        soft = _num(e.pop("softness", 0.5), "emitter softness", 0, 1)
        kelvin = e.pop("kelvin", None)
        color = np.asarray(_vec3(e.pop("color"), "emitter color"), float) \
            if "color" in e else np.array(
                kelvin_to_linear_rgb(kelvin) if kelvin is not None
                else (1.0, 1.0, 1.0))
        if e:
            raise ValueError(f"Unknown emitter options {sorted(e)}. Valid: "
                             "direction/azimuth_deg/elevation_deg, kelvin, "
                             "color, power, angle_deg, softness.")
        cosang = dirs @ d
        cos_edge = math.cos(math.radians(angle))
        cos_core = math.cos(math.radians(angle * (1 - soft)))
        f = np.clip((cosang - cos_edge) / max(cos_core - cos_edge, 1e-9), 0, 1)
        f = f * f * (3 - 2 * f)
        env = env + f[..., None] * (power * color)
    return HDRIWorld(env, name=name, source="procedural:make_hdri", **kw)


# --------------------------------------------------------------------- GLSL
_IBL_GLSL = """\
// --- wave16 A03 HDRI IBL (SH diffuse + GGX prefilter atlas) ---
uniform vec3 w16_sh[9];
uniform sampler2D w16_prefilter;
uniform vec4 w16_levels[6];   // y0, w, h, roughness (atlas image rows)
uniform vec2 w16_atlas_size;
uniform float w16_ibl_mix;     // 0 = stock ambient sky, 1 = IBL
uniform vec2 w16_ibl_strength; // diffuse, specular
uniform bool w16_multilight_on;
vec3 w16_sh_irradiance(vec3 n) {
    float b[9];
    b[0] = 0.2820947918;
    b[1] = 0.4886025119 * n.y; b[2] = 0.4886025119 * n.z;
    b[3] = 0.4886025119 * n.x;
    b[4] = 1.0925484306 * n.x * n.y; b[5] = 1.0925484306 * n.y * n.z;
    b[6] = 0.3153915653 * (3.0 * n.z * n.z - 1.0);
    b[7] = 1.0925484306 * n.x * n.z;
    b[8] = 0.5462742153 * (n.x * n.x - n.y * n.y);
    vec3 e = w16_sh[0] * b[0];
    e += 0.6666667 * (w16_sh[1] * b[1] + w16_sh[2] * b[2] + w16_sh[3] * b[3]);
    e += 0.25 * (w16_sh[4] * b[4] + w16_sh[5] * b[5] + w16_sh[6] * b[6]
                 + w16_sh[7] * b[7] + w16_sh[8] * b[8]);
    return max(e, vec3(0.0));   // E/pi: diffuse = albedo * this
}
vec3 w16_prefilter_level(int level, vec2 equirect_uv) {
    vec4 lv = w16_levels[level];
    float x = clamp(equirect_uv.x * lv.y, 0.5, lv.y - 0.5);
    float y = lv.x + clamp((1.0 - equirect_uv.y) * lv.z, 0.5, lv.z - 0.5);
    vec2 uv = vec2(x / w16_atlas_size.x, 1.0 - y / w16_atlas_size.y);
    return textureLod(w16_prefilter, uv, 0.0).rgb;
}
vec3 w16_prefiltered(vec3 dir, float roughness) {
    vec2 euv = vec2(0.5 + atan(dir.y, dir.x) / 6.28318530718,
                    0.5 + asin(clamp(dir.z, -1.0, 1.0)) / 3.14159265359);
    float lod = clamp(roughness, 0.0, 1.0) * 5.0;
    int lo = int(floor(lod));
    int hi = min(lo + 1, 5);
    return mix(w16_prefilter_level(lo, euv), w16_prefilter_level(hi, euv),
               lod - float(lo));
}
vec3 w16_ibl(vec3 n, vec3 v, vec3 base, float roughness, float metallic) {
    float ndv = max(dot(n, v), 0.0);
    vec3 diffuse = base * (1.0 - metallic) * w16_sh_irradiance(n)
                   * w16_ibl_strength.x;
    vec3 refl = 2.0 * ndv * n - v;
    vec3 f0 = mix(vec3(0.04), base, metallic);
    float r = clamp(roughness, 0.0, 1.0);
    vec4 c = r * vec4(-1.0, -0.0275, -0.572, 0.022)
             + vec4(1.0, 0.0425, 1.04, -0.04);
    float a004 = min(c.x * c.x, exp2(-9.28 * ndv));
    vec2 brdf = vec2(-1.04 * a004 + c.z, 1.04 * a004 + c.w);
    vec3 specular = w16_prefiltered(refl, r)
                    * (f0 * brdf.x + brdf.y) * w16_ibl_strength.y;
    return diffuse + specular;
}
// --- end wave16 A03 IBL ---
"""

# Current-core anchors (surface.frag, verified 2026-12-28). If core
# changes again these fail loudly instead of silently dropping IBL.
_ANCHOR_RADIANCE = "    vec3 radiance = ao*ambient*sky*base;\n"
_ANCHOR_METAL = """    if (metal != 0.0) {
        float ndv = 1.0-max(dot(n,v),0.0);
        radiance += ao*metal * (.08+.28*ndv*ndv*ndv)*sky*base;
    }"""
_ANCHOR_SUN_BLOCK = """    if (nl > 0.0 && power > 0.0) {
        float lit = shadows_on ? visibility(shadow_uv, shadow_grad) : 1.0;"""
_PATCHED_SUN_HEAD = """    float lit = 1.0;
    if (shadows_on && (w16_multilight_on || (nl > 0.0 && power > 0.0)))
        lit = visibility(shadow_uv, shadow_grad);
    if (w16_multilight_on) {
        radiance += ashen_multilight(world_pos, n, v, base, rough,
                                     metal, lit);
    } else if (nl > 0.0 && power > 0.0) {"""


def patch_fragment(source, multilight=True):
    """Stock surface.frag -> IBL (+ multilight) patched text.

    Pure text transform; upstream file never modified. Raises with the
    missing anchor named if the core shader shape changed.
    """
    if "w16_ibl" in source:
        raise ValueError("fragment already wave16-patched; patch stock text.")
    if "void main()" not in source:
        raise ValueError("no void main() in fragment shader; cannot patch.")
    decl = _IBL_GLSL
    if multilight:
        decl = _sibling("multilight").GLSL_DECLARATIONS + "\n" + decl
    out = source.replace("void main()", decl + "\nvoid main()", 1)
    if _ANCHOR_RADIANCE not in out:
        raise ValueError("radiance anchor not found in surface.frag; core "
                         "shader changed -- update _ANCHOR_RADIANCE in "
                         "wave16_a03_hdri_kelvin.py.")
    out = out.replace(
        _ANCHOR_RADIANCE,
        "    vec3 radiance = ao * mix(ambient*sky*base,\n"
        "        w16_ibl(n, v, base, rough, metal), w16_ibl_mix);\n",
        1)
    if _ANCHOR_METAL in out:
        out = out.replace(
            _ANCHOR_METAL,
            _ANCHOR_METAL.replace(
                "radiance += ao*metal",
                "radiance += (1.0 - w16_ibl_mix) * ao*metal"),
            1)
    if multilight:
        if _ANCHOR_SUN_BLOCK not in out:
            raise ValueError("sun-block anchor not found in surface.frag; "
                             "core shader changed -- update "
                             "_ANCHOR_SUN_BLOCK in wave16_a03_hdri_kelvin.py "
                             "(check multilight.py _STOCK_BLOCK too).")
        out = out.replace(_ANCHOR_SUN_BLOCK, _PATCHED_SUN_HEAD, 1)
        # The stock block declared its own `lit`; the patched head hoists
        # it, and the remaining stock lines are the else-branch body.
    return out


def patch_sky_fragment(source):
    """Stock sky.frag -> HDRI background (same uniforms + env sampler).

    Background radiance is tonemapped like the surface shader
    (1-exp(-x), gamma ~1/2.2) so HDRI and objects agree. w16_bg_mix=0
    returns the exact stock sky (on/off proof)."""
    anchor = "    out_color = vec4(sky,1.0);"
    if anchor not in source:
        raise ValueError("sky anchor not found in sky.frag; core changed.")
    decl = """
uniform sampler2D w16_prefilter;
uniform vec4 w16_levels[6];
uniform vec2 w16_atlas_size;
uniform float w16_bg_mix;
uniform float w16_bg_strength;
vec3 w16_bg_sample(vec3 dir) {
    vec4 lv = w16_levels[0];
    vec2 euv = vec2(0.5 + atan(dir.y, dir.x) / 6.28318530718,
                    0.5 + asin(clamp(dir.z, -1.0, 1.0)) / 3.14159265359);
    float x = clamp(euv.x * lv.y, 0.5, lv.y - 0.5);
    float y = lv.x + clamp((1.0 - euv.y) * lv.z, 0.5, lv.z - 0.5);
    vec2 uv = vec2(x / w16_atlas_size.x, 1.0 - y / w16_atlas_size.y);
    return textureLod(w16_prefilter, uv, 0.0).rgb;
}
"""
    out = source.replace("out vec4 out_color;",
                         "out vec4 out_color;\n" + decl, 1)
    out = out.replace(anchor, """    if (w16_levels[5].x < -1.0) sky += vec3(0.0);  // keep array whole
    vec3 hdri = w16_bg_sample(ray) * w16_bg_strength;
    vec3 tonemapped = 1.0 - exp(-max(hdri, vec3(0.0)));
    vec3 bg = pow(tonemapped, vec3(1.0 / 2.2));
    out_color = vec4(mix(sky, bg, w16_bg_mix), 1.0);""", 1)
    return out


# ------------------------------------------------------------------ install
def _set(program, name, value):
    try:
        uniform = program[name]
    except Exception:
        return False
    uniform.value = value
    return True


def _write_vec3_array(program, name, rows):
    flat = [float(c) for row in rows for c in row]
    uniform = program[name]
    if hasattr(uniform, "write"):
        uniform.write(struct.pack(f"<{len(flat)}f", *flat))
    else:
        uniform.value = [tuple(r) for r in rows]


def _write_vec4_array(program, name, rows):
    flat = [float(c) for row in rows for c in row]
    uniform = program[name]
    if hasattr(uniform, "write"):
        # GLSL compilers may strip trailing array elements that are
        # never indexed (sky shader uses only level 0): write the
        # active length when moderngl reports a shorter array.
        active = getattr(uniform, "array_length", None)
        if active and 0 < active < len(rows):
            flat = flat[:active * 4]
        try:
            uniform.write(struct.pack(f"<{len(flat)}f", *flat))
        except Exception:
            uniform.write(struct.pack("<4f", *flat[:4]))
    else:
        uniform.value = [tuple(r) for r in rows]


class InstallHandle:
    """Owns swapped programs/textures; restore() returns stock state."""

    def __init__(self, renderer, world, baked, lights, shadows=True,
                 background=True, texture_unit=14):
        self.renderer, self.world, self.baked = renderer, world, baked
        self.lights = list(lights)
        self.texture_unit = int(texture_unit)
        self._ibl_on = True
        self._lights_on = True
        self._restored = False
        ml = _sibling("multilight")
        vert, frag = ml.stock_shaders()
        program = renderer.ctx.program(
            vertex_shader=vert, fragment_shader=patch_fragment(frag))
        self.program = program
        self.packed = ml.pack_lights(self.lights)
        ml.apply_uniforms(program, self.packed)
        # IBL uniforms + atlas texture (float32 RGB).
        atlas = np.ascontiguousarray(baked.atlas[::-1])   # GL v=0 bottom
        tex = renderer.ctx.texture(
            (baked.atlas.shape[1], baked.atlas.shape[0]), 3,
            atlas.tobytes(), dtype="f4")
        tex.filter = (renderer.ctx.LINEAR, renderer.ctx.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        self.texture = tex
        levels = [(float(y), float(w), float(h), float(r))
                  for y, w, h, r in baked.levels]
        levels += [(0.0, 8.0, 4.0, 1.0)] * (6 - len(levels))
        for prog in (program,):
            _write_vec3_array(prog, "w16_sh", baked.sh_coeffs.tolist())
            _write_vec4_array(prog, "w16_levels", levels[:6])
            _set(prog, "w16_atlas_size",
                 (float(baked.atlas.shape[1]), float(baked.atlas.shape[0])))
            _set(prog, "w16_prefilter", self.texture_unit)
            _set(prog, "w16_ibl_mix", 1.0)
            _set(prog, "w16_ibl_strength",
                 (world.diffuse_strength, world.specular_strength))
            _set(prog, "w16_multilight_on", True)
        tex.use(self.texture_unit)
        # LTC area-light tables (units 12/13, as multilight does).
        ltc = _sibling("area_ltc")
        self.ltc_textures = ltc.create_ltc_textures(renderer.ctx)
        if self.ltc_textures:
            ltc.bind_ltc_textures(program, self.ltc_textures)
        self._saved_surface = ml._swap_renderer_program(renderer, program)
        # HDRI background sky swap.
        self._saved_sky = None
        if background and hasattr(renderer, "sky"):
            from importlib.resources import files
            shaders = files("ashen_core").joinpath("shaders")
            sky_prog = renderer.ctx.program(
                vertex_shader=shaders.joinpath("sky.vert").read_text(),
                fragment_shader=patch_sky_fragment(
                    shaders.joinpath("sky.frag").read_text()))
            _write_vec4_array(sky_prog, "w16_levels", levels[:6])
            _set(sky_prog, "w16_atlas_size",
                 (float(baked.atlas.shape[1]), float(baked.atlas.shape[0])))
            _set(sky_prog, "w16_prefilter", self.texture_unit)
            _set(sky_prog, "w16_bg_mix", 1.0)
            # Atlas already carries world.strength; bg knob is relative.
            _set(sky_prog, "w16_bg_strength",
                 world.bg_strength / world.strength if world.strength else 0.0)
            self.sky_program = sky_prog
            self._saved_sky = (renderer.sky, renderer._u_sky,
                               renderer.background)
            renderer.sky = sky_prog
            renderer._u_sky = {}
            for uname in ("inverse_camera", "eye", "light_dir", "zenith",
                          "horizon", "sun_disc_on"):
                try:
                    renderer._u_sky[uname] = sky_prog[uname]
                except Exception:
                    pass
            renderer.background = renderer.ctx.vertex_array(sky_prog, [])
        # Shadow atlas (point/spot/area) reusing shadow_atlas machinery.
        self.shadow_handle = None
        self.stats = {}
        if shadows:
            sa = _sibling("shadow_atlas")
            atlas_obj = sa.ShadowAtlas(renderer.ctx, self.lights,
                                       2048, 512, "drop", 11)
            sa.apply_shadow_uniforms(program, atlas_obj.plan,
                                     atlas_obj.lights, atlas_obj.matrices(),
                                     atlas_obj.texture_unit,
                                     near_fars=atlas_obj.near_fars())
            atlas_obj.texture.use(atlas_obj.texture_unit)
            tex.use(self.texture_unit)      # rebind after atlas bind
            outer = self

            class _MLShim:
                program = outer.program

                @property
                def packed(self):
                    return outer.packed

                def set_lights(self, lights, truncate=False):
                    return outer.set_lights(lights, truncate=truncate)

                def restore(self):
                    pass        # outer.restore owns program lifetime

            self.shadow_handle = sa.ShadowMultiLightHandle(
                renderer, _MLShim(), atlas_obj)
            self.stats = dict(atlas_obj.last_stats)

    # -- toggles (on/off proof + interactive use) -------------------------
    def set_ibl(self, on=True):
        self._ibl_on = bool(on)
        _set(self.program, "w16_ibl_mix", 1.0 if on else 0.0)
        if getattr(self, "sky_program", None) is not None:
            _set(self.sky_program, "w16_bg_mix", 1.0 if on else 0.0)
        return self

    def set_lights_enabled(self, on=True):
        self._lights_on = bool(on)
        _set(self.program, "w16_multilight_on", bool(on))
        return self

    def set_lights(self, lights, truncate=False):
        ml = _sibling("multilight")
        self.lights = list(lights)
        self.packed = ml.pack_lights(self.lights, truncate=truncate)
        ml.apply_uniforms(self.program, self.packed)
        if self.ltc_textures:
            _sibling("area_ltc").bind_ltc_textures(self.program,
                                                   self.ltc_textures)
        self.texture.use(self.texture_unit)
        if self.shadow_handle is not None:
            self.shadow_handle.atlas.set_lights(self.lights)
            sa = _sibling("shadow_atlas")
            atlas_obj = self.shadow_handle.atlas
            sa.apply_shadow_uniforms(self.program, atlas_obj.plan,
                                     atlas_obj.lights, atlas_obj.matrices(),
                                     atlas_obj.texture_unit,
                                     near_fars=atlas_obj.near_fars())
            atlas_obj.texture.use(atlas_obj.texture_unit)
            self.texture.use(self.texture_unit)
            self.stats = dict(atlas_obj.last_stats)
        return self.packed

    def render(self, scene, camera, **kwargs):
        frame = self.renderer.render(scene, camera, **kwargs)
        if self.shadow_handle is not None:
            self.stats = dict(self.shadow_handle.atlas.last_stats)
        return frame

    def restore(self):
        if self._restored:
            return
        self._restored = True
        if self.shadow_handle is not None:
            # Unwrap renderer.render + release atlas; shim restore is no-op.
            self.shadow_handle.restore()
            self.shadow_handle = None
        if self._saved_sky is not None:
            sky, u_sky, background = self._saved_sky
            try:
                self.renderer.background.release()
            except Exception:
                pass
            self.renderer.sky, self.renderer._u_sky = sky, u_sky
            self.renderer.background = background
            self._saved_sky = None
            try:
                self.sky_program.release()
            except Exception:
                pass
        ml = _sibling("multilight")
        ml._restore_renderer_program(self.renderer, self._saved_surface)
        for resource in [self.program, self.texture] \
                + list(self.ltc_textures or ()):
            release = getattr(resource, "release", None)
            if callable(release):
                release()
        self.ltc_textures = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()


def install(renderer, world, lights, shadows=True, background=True,
            texture_unit=14, bake_kwargs=None):
    """Install HDRI IBL + Kelvin lights (+ shadows, HDRI background).

    world: HDRIWorld or anything hdri_world() accepts. lights: list of
    kelvin_light() dicts (or any multilight-accepted lights, <=16).
    Returns InstallHandle (context manager)."""
    world = hdri_world(world) if not isinstance(world, HDRIWorld) else world
    baked = world.bake(**(bake_kwargs or {}))
    return InstallHandle(renderer, world, baked, lights, shadows=shadows,
                         background=background, texture_unit=texture_unit)


def cheat_sheet():
    return (
        "wave16 A03 HDRI IBL + Kelvin/power lights\n"
        "  world = hdri_world('studio.hdr'|'studio'|'sunset'|array, strength=1,\n"
        "                     rotation_deg=0, kelvin=None, background_strength=None)\n"
        "  world = make_hdri(emitters=[{azimuth_deg, elevation_deg, kelvin,\n"
        "                     power, angle_deg, softness}], sky=, horizon=, ground=)\n"
        "  lights = [kelvin_light('sun'|'point'|'spot'|'area', kelvin=5600,\n"
        "            power=<Blender W, sun W/m2>, at=, target=, cone_deg=, size=)]\n"
        "  with install(renderer, world, lights, shadows=True) as h:\n"
        "      frame = renderer.render(scene, camera)\n"
        "      h.set_ibl(False); h.set_lights_enabled(False); h.set_lights([...])\n"
        "  kelvin_to_linear_rgb/kelvin_to_hex(3200); presets: "
        + ", ".join(sorted(KELVIN_PRESETS)) + "\n"
        "  CPU: world.bake().irradiance(n) / .specular(refl, rough) / .shade(...)\n"
        "  Limits: one world env (no probes/occlusion), equirect prefilter\n"
        "  (pole pinch, seam clamp), no EXR env, background not ray-traced."
    )
