"""Wave17 A03 sub2: area-light shadows + volumetrics in the GL hero path.

Blender-flavoured, built for an AI directing a shot (no GUI, no 2D)::

    from ashen_easy.wave16_a03_hdri_kelvin import hdri_world, kelvin_light
    from ashen_easy.wave17_a03vol import Volume, install

    world = hdri_world("studio", strength=0.5)
    lights = [
        kelvin_light("area", kelvin=3200, power=260, at=(-5, 4, 5),
                     target=(0, 0, 1), size=(3.2, 1.8)),   # softbox key
        kelvin_light("point", kelvin=6500, power=40, at=(4, -2, 3)),
    ]
    vol = Volume(density=0.055, height=2.4, anisotropy=0.6,
                 bounds=((-8, -5, 0), (8, 6, 5)))
    with install(renderer, world, lights, volume=vol) as h:
        frame = h.render(scene, camera)     # area PCSS shadows + shafts
        h.set_volume(False)                 # on/off, same program
        h.set_shadows(False)                # volume without caster occlusion
        h.set_density(0.11); h.set_anisotropy(-0.4)

What this adds over wave16 (HDRI IBL + Kelvin lights + shadow atlas,
where the area key already cast a PCSS shadow but no volume was in
frame) and over ``volumetrics.py`` (a CPU ray marcher with its own
sphere/box occluders that never touched the GL scene):

* A bounded principled-volume-style medium (density, height falloff,
  patchy value-noise, per-channel scattering colour + absorption,
  dual-lobe Henyey-Greenstein phase, ambient in-scatter, emission)
  ray-marched in the *surface and sky fragment shaders*, so it
  composites against the real scene depth (eye -> world_pos segment)
  and the real background, in linear radiance before the stock
  tonemap. Set ``scene.fog = 0``: this replaces the stock fog.
* In-scattering from every multilight light (sun / point / spot /
  area). Area irradiance uses the same power/area convention as the
  LTC surface term; spot cone, point decay/range and area emission
  hemisphere are honoured.
* Volumetric shadow: each march sample (every ``shadow_every`` steps,
  reused between) queries the same shadow atlas the surface uses
  (``ashen_shadow_vis`` -- area PCSS with contact hardening), so
  columns occlude the softbox in the fog exactly where they occlude
  it on the ground: light shafts and surface shadows agree.
* Toggles on one installed program: volume on/off, shadows on/off,
  density, anisotropy, lights, IBL -- the on/off proof needs no
  recompile and no scene change.

CPU reference (``phase_hg`` / ``density_at`` / ``march_cpu``) mirrors
the GLSL formulas for tests and look-dev; it is exact for
``noise_amount=0`` and approximate with noise (different hash).

Honest limits: single scattering + ambient multiple-scattering term
(no Monte-Carlo volume path tracing); the medium does not shadow
itself (density does not occlude light reaching deeper samples --
casters do, via the atlas); sun in-scatter is unshadowed in the
volume (the stock sun map has no fragment-space matrix here; sun
surface shadows still work); area in-scatter is centre-sampled with
PCSS visibility, not integrated over the rect; one bounded volume
box, no VDB grid in the GL path (``volumetrics.py`` GridField is CPU
only); sky background is linearised approximately before marching.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace


def _sibling(name):
    try:
        from . import wave16_a03_hdri_kelvin  # noqa: F401
        import importlib
        return importlib.import_module(f".{name}", __package__)
    except Exception:
        import importlib
        return importlib.import_module(name)


__all__ = [
    "Volume", "mist", "fog_bank", "smoke_haze",
    "phase_hg", "phase_dual", "density_at", "march_cpu",
    "patch_volume_fragment", "patch_volume_sky",
    "install", "InstallHandle", "cheat_sheet", "_invalidate_frame_memo",
    "_NoPlainCache",
]


# ------------------------------------------------------------------ helpers
def _num(value, name, lo=None, hi=None):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and v < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value!r}")
    return v


def _v3(value, name, hi=None):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {value!r}") from None
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{name} must be three finite numbers, got {value!r}")
    if any(v < 0.0 for v in items):
        raise ValueError(f"{name} channels must be >= 0, got {value!r}")
    if hi is not None and any(v > hi for v in items):
        raise ValueError(f"{name} channels must be <= {hi}, got {value!r}")
    return items


# ------------------------------------------------------------------- volume
@dataclass(frozen=True)
class Volume:
    """One bounded scattering medium (Blender Principled Volume-ish).

    ``density`` is sigma scale in 1/metres at the bounds floor;
    ``height`` is the exponential falloff scale in metres (0 = uniform
    with height); ``color``/``absorption`` are per-channel sigma_s /
    sigma_a weights (sigma_t = density_at * (color + absorption));
    ``anisotropy`` is the forward HG g (fog ~0.5-0.8, smoke ~0.3),
    ``back_anisotropy``/``back_weight`` the second lobe;
    ``noise_amount`` 0..1 patchiness at ``noise_scale`` (1/metres);
    ``ambient`` is isotropic in-scatter radiance (multiple-scattering
    stand-in); ``emission`` is emitted radiance per unit density.
    ``steps`` march samples per ray; shadow visibility is refreshed
    every ``shadow_every`` steps.
    """
    density: float = 0.05
    height: float = 2.5
    color: tuple = (0.92, 0.95, 1.0)
    absorption: tuple = (0.02, 0.02, 0.02)
    anisotropy: float = 0.55
    back_anisotropy: float = -0.35
    back_weight: float = 0.18
    noise_amount: float = 0.55
    noise_scale: float = 0.32
    bounds: tuple = ((-8.0, -5.0, 0.0), (8.0, 6.0, 5.0))
    ambient: tuple = (0.05, 0.07, 0.11)
    emission: tuple = (0.0, 0.0, 0.0)
    steps: int = 24
    shadow_every: int = 2

    def __post_init__(self):
        object.__setattr__(self, "density", _num(self.density, "density", lo=0.0))
        object.__setattr__(self, "height", _num(self.height, "height", lo=0.0))
        object.__setattr__(self, "color", _v3(self.color, "color", hi=4.0))
        object.__setattr__(self, "absorption",
                           _v3(self.absorption, "absorption", hi=4.0))
        object.__setattr__(self, "anisotropy",
                           _num(self.anisotropy, "anisotropy", lo=-0.95, hi=0.95))
        object.__setattr__(self, "back_anisotropy", _num(
            self.back_anisotropy, "back_anisotropy", lo=-0.95, hi=0.95))
        object.__setattr__(self, "back_weight",
                           _num(self.back_weight, "back_weight", lo=0.0, hi=1.0))
        object.__setattr__(self, "noise_amount",
                           _num(self.noise_amount, "noise_amount", lo=0.0, hi=1.0))
        object.__setattr__(self, "noise_scale",
                           _num(self.noise_scale, "noise_scale", lo=1e-4, hi=20.0))
        lo = tuple(float(v) for v in self.bounds[0])
        hi = tuple(float(v) for v in self.bounds[1])
        if len(lo) != 3 or len(hi) != 3 or any(hi[a] <= lo[a] for a in range(3)):
            raise ValueError(f"bounds max must exceed min per axis, got {self.bounds!r}")
        object.__setattr__(self, "bounds", (lo, hi))
        object.__setattr__(self, "ambient", _v3(self.ambient, "ambient", hi=8.0))
        object.__setattr__(self, "emission", _v3(self.emission, "emission", hi=64.0))
        steps = int(self.steps)
        if not 4 <= steps <= 128:
            raise ValueError(f"steps must be 4..128, got {self.steps!r}")
        object.__setattr__(self, "steps", steps)
        every = int(self.shadow_every)
        if not 1 <= every <= 16:
            raise ValueError(f"shadow_every must be 1..16, got {self.shadow_every!r}")
        object.__setattr__(self, "shadow_every", every)

    def with_(self, **overrides):
        return replace(self, **overrides)

    def to_dict(self):
        return {
            "density": self.density, "height": self.height,
            "color": list(self.color), "absorption": list(self.absorption),
            "anisotropy": self.anisotropy,
            "back_anisotropy": self.back_anisotropy,
            "back_weight": self.back_weight,
            "noise_amount": self.noise_amount,
            "noise_scale": self.noise_scale,
            "bounds": [list(self.bounds[0]), list(self.bounds[1])],
            "ambient": list(self.ambient), "emission": list(self.emission),
            "steps": self.steps, "shadow_every": self.shadow_every,
        }


def mist(**overrides):
    """Thin dawn mist: pale, forward-scattering, low layer."""
    base = Volume(density=0.035, height=1.8, anisotropy=0.65,
                  noise_amount=0.45, ambient=(0.06, 0.08, 0.12))
    return base.with_(**overrides) if overrides else base


def fog_bank(**overrides):
    """Dense ground fog: near-conservative, strong height falloff."""
    base = Volume(density=0.11, height=1.4, anisotropy=0.7,
                  color=(0.95, 0.97, 1.0), absorption=(0.01, 0.01, 0.01),
                  noise_amount=0.6, ambient=(0.08, 0.10, 0.14))
    return base.with_(**overrides) if overrides else base


def smoke_haze(**overrides):
    """Grey absorbing haze (stage smoke / dust in a shaft)."""
    base = Volume(density=0.07, height=3.5, anisotropy=0.35,
                  color=(0.55, 0.54, 0.52), absorption=(0.30, 0.30, 0.30),
                  noise_amount=0.7, ambient=(0.03, 0.03, 0.035))
    return base.with_(**overrides) if overrides else base


# ------------------------------------------------------------- CPU reference
def phase_hg(cos_theta, anisotropy):
    """Henyey-Greenstein phase per steradian; integrates to 1."""
    g = _num(anisotropy, "anisotropy", lo=-0.999, hi=0.999)
    c = _num(cos_theta, "cos_theta", lo=-1.0, hi=1.0)
    return (1.0 - g * g) / (4.0 * math.pi * (1.0 + g * g - 2.0 * g * c) ** 1.5)


def phase_dual(cos_theta, g_forward=0.55, g_back=-0.35, back_weight=0.18):
    w = _num(back_weight, "back_weight", lo=0.0, hi=1.0)
    return (1.0 - w) * phase_hg(cos_theta, g_forward) \
        + w * phase_hg(cos_theta, g_back)


def _cpu_noise(p):
    """Deterministic value noise in [0,1] (CPU reference hash)."""
    def hash3(ix, iy, iz):
        h = (ix * 374761393 + iy * 668265263 + iz * 2147483647) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0x1000000)
    base = [math.floor(v) for v in p]
    frac = [p[a] - base[a] for a in range(3)]
    smooth = [f * f * (3.0 - 2.0 * f) for f in frac]
    out = 0.0
    for dz in (0, 1):
        wz = smooth[2] if dz else 1.0 - smooth[2]
        for dy in (0, 1):
            wy = (smooth[1] if dy else 1.0 - smooth[1]) * wz
            for dx in (0, 1):
                w = wy * (smooth[0] if dx else 1.0 - smooth[0])
                out += w * hash3(base[0] + dx, base[1] + dy, base[2] + dz)
    return out


def density_at(volume, point):
    """Effective density (1/m scale) at a world point; 0 outside bounds.

    Mirrors the GLSL: height falloff, patchy noise, soft bounds edge.
    Exact vs GLSL when ``noise_amount == 0``.
    """
    p = tuple(float(v) for v in point)
    lo, hi = volume.bounds
    if any(p[a] < lo[a] or p[a] > hi[a] for a in range(3)):
        return 0.0
    d = volume.density
    if volume.height > 0:
        d *= math.exp(-max(p[2] - lo[2], 0.0) / volume.height)
    if volume.noise_amount > 0:
        q = tuple(p[a] * volume.noise_scale for a in range(3))
        n = 0.65 * _cpu_noise(q) + 0.35 * _cpu_noise(
            tuple(v * 2.17 + 5.3 for v in q))
        d *= (1.0 - volume.noise_amount) + volume.noise_amount * 2.0 * n
    edge = min(min(p[a] - lo[a], hi[a] - p[a]) for a in range(3))
    t = min(max(edge / 0.6, 0.0), 1.0)
    return d * (t * t * (3.0 - 2.0 * t))


def march_cpu(volume, origin, direction, distance, background=(0.0, 0.0, 0.0),
              lights=(), steps=None):
    """CPU march mirroring the GLSL segment integration.

    ``lights``: dicts ``{"direction": toward-light unit vec,
    "irradiance": rgb, "visibility": 0..1}`` (directional form; the
    GLSL resolves point/spot/area to this per sample). Returns dict
    with color / transmittance / scattering / opacity.
    """
    o = tuple(float(v) for v in origin)
    d = tuple(float(v) for v in direction)
    norm = math.sqrt(sum(v * v for v in d)) or 1.0
    d = tuple(v / norm for v in d)
    distance = _num(distance, "distance", lo=0.0)
    steps = int(steps or volume.steps)
    bg = _v3(background, "background", hi=64.0)
    # Ray vs bounds box.
    lo, hi = volume.bounds
    t0, t1 = 0.0, distance
    for a in range(3):
        if abs(d[a]) < 1e-12:
            if o[a] < lo[a] or o[a] > hi[a]:
                t1 = t0
            continue
        ta = (lo[a] - o[a]) / d[a]
        tb = (hi[a] - o[a]) / d[a]
        t0 = max(t0, min(ta, tb))
        t1 = min(t1, max(ta, tb))
    trans = [1.0, 1.0, 1.0]
    scatter = [0.0, 0.0, 0.0]
    if t1 > t0 and steps > 0:
        ds = (t1 - t0) / steps
        for i in range(steps):
            t = t0 + (i + 0.5) * ds
            p = tuple(o[a] + d[a] * t for a in range(3))
            dens = density_at(volume, p)
            if dens <= 1e-9:
                continue
            in_scatter = list(volume.ambient)
            for light in lights:
                ldir = light["direction"]
                ln = math.sqrt(sum(v * v for v in ldir)) or 1.0
                cos_t = sum(d[a] * ldir[a] / ln for a in range(3))
                gain = 4.0 * math.pi * phase_dual(
                    cos_t, volume.anisotropy, volume.back_anisotropy,
                    volume.back_weight) * float(light.get("visibility", 1.0))
                irr = light["irradiance"]
                for c in range(3):
                    in_scatter[c] += irr[c] * gain
            for c in range(3):
                sigma_s = dens * volume.color[c]
                sigma_t = dens * (volume.color[c] + volume.absorption[c])
                if sigma_t <= 0:
                    continue
                seg = math.exp(-sigma_t * ds)
                source = sigma_s * in_scatter[c] + dens * volume.emission[c]
                scatter[c] += trans[c] * (1.0 - seg) / sigma_t * source
                trans[c] *= seg
    color = tuple(bg[c] * trans[c] + scatter[c] for c in range(3))
    return {"color": color, "transmittance": tuple(trans),
            "scattering": tuple(scatter),
            "opacity": 1.0 - sum(trans) / 3.0}


# --------------------------------------------------------------------- GLSL
_VOLUME_GLSL = """\
// --- wave17 A03 volumetrics (area shadows + volume in final pixels) ---
uniform float w17_mix;          // 0 = off (exact wave16 frame), 1 = on
uniform float w17_density;
uniform float w17_height;
uniform vec3 w17_color;         // sigma_s weights
uniform vec3 w17_absorption;    // sigma_a weights
uniform vec3 w17_phase;         // g_forward, g_back, back_weight
uniform vec2 w17_noise;         // amount, scale
uniform vec3 w17_bounds_min;
uniform vec3 w17_bounds_max;
uniform vec3 w17_ambient;
uniform vec3 w17_emission;
uniform ivec2 w17_steps;        // march steps, shadow refresh every N
uniform bool w17_lights_on;
float w17_hash(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
float w17_noise3(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = w17_hash(cell);
    float b = w17_hash(cell + vec3(1, 0, 0));
    float c = w17_hash(cell + vec3(0, 1, 0));
    float d = w17_hash(cell + vec3(1, 1, 0));
    float e = w17_hash(cell + vec3(0, 0, 1));
    float g = w17_hash(cell + vec3(1, 0, 1));
    float h = w17_hash(cell + vec3(0, 1, 1));
    float k = w17_hash(cell + vec3(1, 1, 1));
    return mix(mix(mix(a, b, f.x), mix(c, d, f.x), f.y),
               mix(mix(e, g, f.x), mix(h, k, f.x), f.y), f.z);
}
float w17_density_at(vec3 p) {
    if (any(lessThan(p, w17_bounds_min))
            || any(greaterThan(p, w17_bounds_max)))
        return 0.0;
    float d = w17_density;
    if (w17_height > 0.0)
        d *= exp(-max(p.z - w17_bounds_min.z, 0.0) / w17_height);
    if (w17_noise.x > 0.0) {
        vec3 q = p * w17_noise.y;
        float n = 0.65 * w17_noise3(q)
                + 0.35 * w17_noise3(q * 2.17 + 5.3);
        d *= (1.0 - w17_noise.x) + w17_noise.x * 2.0 * n;
    }
    vec3 edge3 = min(p - w17_bounds_min, w17_bounds_max - p);
    float edge = min(min(edge3.x, edge3.y), edge3.z);
    float t = clamp(edge / 0.6, 0.0, 1.0);
    return d * (t * t * (3.0 - 2.0 * t));
}
float w17_phase_hg(float cos_t, float g) {
    float denom = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (12.566370614 * denom * sqrt(max(denom, 1e-6)));
}
float w17_phase_fn(float cos_t) {
    return (1.0 - w17_phase.z) * w17_phase_hg(cos_t, w17_phase.x)
         + w17_phase.z * w17_phase_hg(cos_t, w17_phase.y);
}
// In-scatter radiance factor at sample p for a ray travelling along
// ray_dir (eye -> scene). Shadow visibility comes from the same atlas
// as the surface term, so shafts agree with surface shadows.
vec3 w17_in_scatter(vec3 p, vec3 ray_dir, bool refresh_vis,
                    inout float vis_cache[16]) {
    vec3 total = w17_ambient;
    if (!w17_lights_on) return total;
    for (int i = 0; i < 16; ++i) {
        if (i >= ml_count) break;
        float type = ml_params[i].x;
        vec3 color = ml_color_power[i].rgb;
        float power = ml_color_power[i].w;
        if (power <= 0.0) continue;
        vec3 l;
        float irr;
        if (type < 0.5) {                       // sun (unshadowed here)
            l = normalize(ml_pos_radius[i].xyz);
            irr = power;
            vis_cache[i] = 1.0;
        } else {
            vec3 delta = ml_pos_radius[i].xyz - p;
            float dist = length(delta);
            l = delta / max(dist, 1e-6);
            float r = ml_pos_radius[i].w;
            float range = ml_dir_range[i].w;
            float cutoff = range > 0.0
                ? pow(max(0.0, 1.0 - pow(dist / range, 4.0)), 2.0) : 1.0;
            if (type > 2.5) {                   // area softbox
                float cos_emit = dot(ml_dir_range[i].xyz, -l);
                if (cos_emit <= 0.0) continue;
                // power/(pi r^2) radiance x projected solid angle,
                // centre-sampled: irr ~ power*cos / max(d^2, r^2).
                irr = power * cos_emit / max(dist * dist, r * r) * cutoff;
            } else {                            // point / spot
                float d_eff = sqrt(dist * dist + r * r);
                irr = power / pow(d_eff, ml_params[i].w) * cutoff;
                if (type > 1.5) {
                    float cosang = dot(-l, ml_dir_range[i].xyz);
                    irr *= smoothstep(ml_params[i].y, ml_params[i].z, cosang);
                }
            }
            if (irr <= 0.002) continue;
            if (refresh_vis)
                vis_cache[i] = ashen_shadow_vis(i, type, p, l);
        }
        if (irr <= 1e-6) continue;
        float gain = 12.566370614 * w17_phase_fn(dot(ray_dir, l))
                   * vis_cache[i];
        total += color * (irr * gain);
    }
    return total;
}
vec3 w17_march(vec3 background, vec3 origin, vec3 ray_dir, float max_dist) {
    if (w17_mix < 0.001 || w17_density <= 0.0) return background;
    vec3 inv = 1.0 / ray_dir;
    vec3 ta = (w17_bounds_min - origin) * inv;
    vec3 tb = (w17_bounds_max - origin) * inv;
    vec3 tmin3 = min(ta, tb);
    vec3 tmax3 = max(ta, tb);
    float t0 = max(max(max(tmin3.x, tmin3.y), tmin3.z), 0.0);
    float t1 = min(min(min(tmax3.x, tmax3.y), tmax3.z), max_dist);
    if (t1 <= t0) return background;
    int steps = w17_steps.x;
    float ds = (t1 - t0) / float(steps);
    // Per-pixel jitter hides step banding at low step counts.
    float jitter = w17_hash(vec3(gl_FragCoord.xy, 7.0));
    vec3 trans = vec3(1.0);
    vec3 scatter = vec3(0.0);
    float vis_cache[16];
    for (int i = 0; i < 16; ++i) vis_cache[i] = 1.0;
    for (int s = 0; s < 128; ++s) {
        if (s >= steps) break;
        float t = t0 + (float(s) + jitter) * ds;
        vec3 p = origin + ray_dir * t;
        float dens = w17_density_at(p);
        if (dens <= 1e-7) continue;
        bool refresh = (s % w17_steps.y) == 0;
        vec3 in_scatter = w17_in_scatter(p, ray_dir, refresh, vis_cache);
        vec3 sigma_s = dens * w17_color;
        vec3 sigma_t = dens * (w17_color + w17_absorption);
        vec3 seg = exp(-sigma_t * ds);
        vec3 source = sigma_s * in_scatter + dens * w17_emission;
        scatter += trans * (vec3(1.0) - seg) / max(sigma_t, vec3(1e-9))
                 * source;
        trans *= seg;
        if (max(trans.x, max(trans.y, trans.z)) < 0.004) break;
    }
    vec3 result = background * trans + scatter;
    return mix(background, result, w17_mix);
}
// --- end wave17 A03 volumetrics ---
"""

_SURFACE_ANCHOR = "    vec3 tonemapped = 1.0-exp(-max(radiance,vec3(0)));\n"
_SKY_ANCHOR = "    out_color = vec4(mix(sky, bg, w16_bg_mix), 1.0);"


def patch_volume_fragment(source):
    """wave16-patched surface.frag -> + volumetric march before tonemap.

    Pure text transform; raises naming the missing anchor if the core /
    wave16 shader shape changed."""
    if "w17_march" in source:
        raise ValueError("fragment already wave17-patched; patch wave16 text.")
    if "ashen_shadow_vis" not in source:
        raise ValueError("no ashen_shadow_vis in fragment; patch the "
                         "wave16 (multilight) fragment, not stock.")
    if _SURFACE_ANCHOR not in source:
        raise ValueError("tonemap anchor not found in surface.frag; core "
                         "shader changed -- update _SURFACE_ANCHOR in "
                         "wave17_a03vol.py.")
    out = source.replace("void main()", _VOLUME_GLSL + "\nvoid main()", 1)
    out = out.replace(
        _SURFACE_ANCHOR,
        "    radiance = w17_march(radiance, eye, -v, eye_dist);\n"
        + _SURFACE_ANCHOR, 1)
    return out


def patch_volume_sky(source):
    """wave16-patched sky.frag -> + volumetric march over the background.

    The sky shader gains the multilight declarations (for in-scatter +
    shadow visibility) and the volume march; background rgb is
    linearised approximately, marched, and tonemapped like the surface.
    """
    if "w17_march" in source:
        raise ValueError("sky fragment already wave17-patched.")
    if _SKY_ANCHOR not in source:
        raise ValueError("sky anchor not found; patch the wave16 sky "
                         "fragment (patch_sky_fragment output) first.")
    ml = _sibling("multilight")
    decl = ("uniform vec3 eye;\n" + ml.GLSL_DECLARATIONS + "\n"
            + _VOLUME_GLSL)
    out = source.replace("out vec4 out_color;",
                         "out vec4 out_color;\n" + decl, 1)
    out = out.replace(_SKY_ANCHOR, """    vec3 w17_base = mix(sky, bg, w16_bg_mix);
    vec3 w17_lin = pow(clamp(w17_base, vec3(0.0), vec3(0.999)),
                       vec3(2.2));
    vec3 w17_rad = -log(max(vec3(1.0) - w17_lin, vec3(1e-4)));
    w17_rad = w17_march(w17_rad, eye, ray, 60.0);
    vec3 w17_tone = 1.0 - exp(-max(w17_rad, vec3(0.0)));
    vec3 w17_ts = sqrt(w17_tone);
    vec3 w17_rgb = w17_ts * (1.259852 + w17_ts
        * (-0.629925 + w17_ts * (0.591581 - 0.222326 * w17_ts)));
    out_color = vec4(mix(w17_base, w17_rgb, w17_mix), 1.0);""", 1)
    return out


def _volume_uniforms(volume, mix=1.0, lights_on=True):
    return {
        "w17_mix": float(mix),
        "w17_density": volume.density,
        "w17_height": volume.height,
        "w17_color": volume.color,
        "w17_absorption": volume.absorption,
        "w17_phase": (volume.anisotropy, volume.back_anisotropy,
                      volume.back_weight),
        "w17_noise": (volume.noise_amount, volume.noise_scale),
        "w17_bounds_min": volume.bounds[0],
        "w17_bounds_max": volume.bounds[1],
        "w17_ambient": volume.ambient,
        "w17_emission": volume.emission,
        "w17_steps": (volume.steps, volume.shadow_every),
        "w17_lights_on": bool(lights_on),
    }


def _apply_volume(program, volume, mix=1.0, lights_on=True):
    w16 = _sibling("wave16_a03_hdri_kelvin")
    for name, value in _volume_uniforms(volume, mix, lights_on).items():
        if name == "w17_steps":
            try:
                program[name].write(struct.pack("<2i", *value))
            except Exception:
                w16._set(program, name, value)
        else:
            w16._set(program, name, value)


class _NoPlainCache(dict):
    """Geometry cache that refuses the core "plain" fastpath flags.

    Core wave17 caches per-group plain flags in the geometry cache and
    _gpu_geometry prefers them over Renderer._plain_flags, so the
    multilight swap's plain-off override (multilight.py) is bypassed
    and opaque no-map groups draw through the slim plain program --
    no multilight, no IBL, no volume on most of the frame (caught by
    this proof: floor identical with volume on/off). Refusing the
    "plain" key makes _gpu_geometry fall back to the overridden
    _plain_flags (all False while installed)."""
    def __setitem__(self, key, value):
        if key == "plain":
            return
        super().__setitem__(key, value)


def _invalidate_frame_memo(renderer):
    """Drop the core whole-frame memo before rendering.

    The core memo key (wave17) covers scene/camera/sun/env toggles but
    not contrib uniforms (ml_*/w16_*/w17_*), so a volume/light/IBL
    toggle between frames would otherwise serve the stale frame
    (caught by this proof: hero == volume-off, 0 px changed). While a
    wave17 handle is installed every render re-shades; the memo is
    for the stock path."""
    if hasattr(renderer, "_frame_key"):
        renderer._frame_key = None
    if hasattr(renderer, "_frame_image"):
        renderer._frame_image = None


# ------------------------------------------------------------------ install
class InstallHandle:
    """wave16 IBL/lights/shadow-atlas + wave17 volume, one program pair.

    Owns swapped programs/textures; ``restore()`` returns stock state.
    Install logic mirrors wave16_a03_hdri_kelvin.InstallHandle with the
    volume patch + sky light/shadow uniforms added; wave16's file is
    untouched so its proofs/tests keep their exact shader text.
    """

    def __init__(self, renderer, world, baked, lights, volume=None,
                 shadows=True, background=True, texture_unit=14):
        w16 = _sibling("wave16_a03_hdri_kelvin")
        ml = _sibling("multilight")
        self.renderer, self.world, self.baked = renderer, world, baked
        self.lights = list(lights)
        self.volume = volume if volume is not None else Volume()
        self.texture_unit = int(texture_unit)
        self._ibl_on = True
        self._lights_on = True
        self._volume_on = True
        self._shadows_on = bool(shadows)
        self._restored = False
        vert, frag = ml.stock_shaders()
        program = renderer.ctx.program(
            vertex_shader=vert,
            fragment_shader=patch_volume_fragment(w16.patch_fragment(frag)))
        self.program = program
        self.packed = ml.pack_lights(self.lights)
        ml.apply_uniforms(program, self.packed)
        atlas = _contiguous_flip(baked.atlas)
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
            w16._write_vec3_array(prog, "w16_sh", baked.sh_coeffs.tolist())
            w16._write_vec4_array(prog, "w16_levels", levels[:6])
            w16._set(prog, "w16_atlas_size",
                     (float(baked.atlas.shape[1]),
                      float(baked.atlas.shape[0])))
            w16._set(prog, "w16_prefilter", self.texture_unit)
            w16._set(prog, "w16_ibl_mix", 1.0)
            w16._set(prog, "w16_ibl_strength",
                     (world.diffuse_strength, world.specular_strength))
            w16._set(prog, "w16_multilight_on", True)
        _apply_volume(program, self.volume)
        tex.use(self.texture_unit)
        ltc = _sibling("area_ltc")
        self.ltc_textures = ltc.create_ltc_textures(renderer.ctx)
        if self.ltc_textures:
            ltc.bind_ltc_textures(program, self.ltc_textures)
        self._saved_surface = ml._swap_renderer_program(renderer, program)
        self._saved_geometry_cache = getattr(renderer, "_geometry_cache",
                                             None)
        if isinstance(self._saved_geometry_cache, dict):
            wrapped = _NoPlainCache(self._saved_geometry_cache)
            wrapped.pop("plain", None)
            renderer._geometry_cache = wrapped
            ml._clear_gpu_cache(renderer)
        # Sky: HDRI background + volume march (needs light/shadow uniforms).
        self._saved_sky = None
        self.sky_program = None
        if background and hasattr(renderer, "sky"):
            from importlib.resources import files
            shaders = files("ashen_core").joinpath("shaders")
            sky_prog = renderer.ctx.program(
                vertex_shader=shaders.joinpath("sky.vert").read_text(),
                fragment_shader=patch_volume_sky(
                    w16.patch_sky_fragment(
                        shaders.joinpath("sky.frag").read_text())))
            w16._write_vec4_array(sky_prog, "w16_levels", levels[:6])
            w16._set(sky_prog, "w16_atlas_size",
                     (float(baked.atlas.shape[1]),
                      float(baked.atlas.shape[0])))
            w16._set(sky_prog, "w16_prefilter", self.texture_unit)
            w16._set(sky_prog, "w16_bg_mix", 1.0)
            w16._set(sky_prog, "w16_bg_strength",
                     world.bg_strength / world.strength
                     if world.strength else 0.0)
            ml.apply_uniforms(sky_prog, self.packed)
            _apply_volume(sky_prog, self.volume)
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
        # Shadow atlas (point/spot/area), shared by surface + sky volume.
        self.shadow_handle = None
        self.stats = {}
        if shadows:
            sa = _sibling("shadow_atlas")
            atlas_obj = sa.ShadowAtlas(renderer.ctx, self.lights,
                                       2048, 512, "drop", 11)
            for prog in self._programs():
                sa.apply_shadow_uniforms(
                    prog, atlas_obj.plan, atlas_obj.lights,
                    atlas_obj.matrices(), atlas_obj.texture_unit,
                    near_fars=atlas_obj.near_fars())
            atlas_obj.texture.use(atlas_obj.texture_unit)
            tex.use(self.texture_unit)
            outer = self

            class _MLShim:
                program = outer.program

                @property
                def packed(self):
                    return outer.packed

                def set_lights(self, lights, truncate=False):
                    return outer.set_lights(lights, truncate=truncate)

                def restore(self):
                    pass

            self.shadow_handle = sa.ShadowMultiLightHandle(
                renderer, _MLShim(), atlas_obj)
            self.stats = dict(atlas_obj.last_stats)

    def _programs(self):
        return [p for p in (self.program, self.sky_program) if p is not None]

    # -- toggles ----------------------------------------------------------
    def set_volume(self, on=True):
        self._volume_on = bool(on)
        for prog in self._programs():
            _sibling("wave16_a03_hdri_kelvin")._set(
                prog, "w17_mix", 1.0 if on else 0.0)
        return self

    def set_shadows(self, on=True):
        """Atlas shadows on/off (surface PCSS + volumetric occlusion)."""
        self._shadows_on = bool(on)
        return self

    def set_density(self, density):
        self.volume = self.volume.with_(density=_num(density, "density", lo=0.0))
        for prog in self._programs():
            _apply_volume(prog, self.volume,
                          mix=1.0 if self._volume_on else 0.0,
                          lights_on=self._lights_on)
        return self

    def set_anisotropy(self, anisotropy):
        self.volume = self.volume.with_(anisotropy=anisotropy)
        for prog in self._programs():
            _apply_volume(prog, self.volume,
                          mix=1.0 if self._volume_on else 0.0,
                          lights_on=self._lights_on)
        return self

    def set_volume_params(self, volume):
        self.volume = volume
        for prog in self._programs():
            _apply_volume(prog, self.volume,
                          mix=1.0 if self._volume_on else 0.0,
                          lights_on=self._lights_on)
        return self

    def set_ibl(self, on=True):
        w16 = _sibling("wave16_a03_hdri_kelvin")
        self._ibl_on = bool(on)
        w16._set(self.program, "w16_ibl_mix", 1.0 if on else 0.0)
        if self.sky_program is not None:
            w16._set(self.sky_program, "w16_bg_mix", 1.0 if on else 0.0)
        return self

    def set_lights_enabled(self, on=True):
        w16 = _sibling("wave16_a03_hdri_kelvin")
        self._lights_on = bool(on)
        w16._set(self.program, "w16_multilight_on", bool(on))
        for prog in self._programs():
            w16._set(prog, "w17_lights_on", bool(on))
        return self

    def set_lights(self, lights, truncate=False):
        ml = _sibling("multilight")
        self.lights = list(lights)
        self.packed = ml.pack_lights(self.lights, truncate=truncate)
        for prog in self._programs():
            ml.apply_uniforms(prog, self.packed)
        if self.ltc_textures:
            _sibling("area_ltc").bind_ltc_textures(self.program,
                                                   self.ltc_textures)
        self.texture.use(self.texture_unit)
        if self.shadow_handle is not None:
            self.shadow_handle.atlas.set_lights(self.lights)
            sa = _sibling("shadow_atlas")
            atlas_obj = self.shadow_handle.atlas
            for prog in self._programs():
                sa.apply_shadow_uniforms(
                    prog, atlas_obj.plan, atlas_obj.lights,
                    atlas_obj.matrices(), atlas_obj.texture_unit,
                    near_fars=atlas_obj.near_fars())
            atlas_obj.texture.use(atlas_obj.texture_unit)
            self.texture.use(self.texture_unit)
            self.stats = dict(atlas_obj.last_stats)
        return self.packed

    def render(self, scene, camera, **kwargs):
        # Sky volume needs the same shadow matrices the atlas wrapper
        # writes into the surface program (scene-bounds fitted).
        if self.shadow_handle is not None and self.sky_program is not None:
            sa = _sibling("shadow_atlas")
            atlas_obj = self.shadow_handle.atlas
            if self._shadows_on:
                _casters, bounds = sa.extract_casters(scene)
                sa.apply_shadow_uniforms(
                    self.sky_program, atlas_obj.plan, atlas_obj.lights,
                    atlas_obj.matrices(bounds), atlas_obj.texture_unit,
                    near_fars=atlas_obj.near_fars(bounds))
            else:
                _sibling("wave16_a03_hdri_kelvin")._set(
                    self.sky_program, "ml_shadow_on", False)
        if self.shadow_handle is not None:
            kwargs.setdefault("shadows", self._shadows_on)
        _invalidate_frame_memo(self.renderer)
        frame = self.renderer.render(scene, camera, **kwargs)
        if self.shadow_handle is not None:
            self.stats = dict(self.shadow_handle.atlas.last_stats)
        return frame

    def restore(self):
        if self._restored:
            return
        self._restored = True
        if self.shadow_handle is not None:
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
            if self.sky_program is not None:
                try:
                    self.sky_program.release()
                except Exception:
                    pass
                self.sky_program = None
        if getattr(self, "_saved_geometry_cache", None) is not None:
            self.renderer._geometry_cache = self._saved_geometry_cache
            self._saved_geometry_cache = None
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


def _contiguous_flip(atlas):
    import numpy as np
    return np.ascontiguousarray(atlas[::-1])


def install(renderer, world, lights, volume=None, shadows=True,
            background=True, texture_unit=14, bake_kwargs=None):
    """Install HDRI IBL + Kelvin lights + shadow atlas + volumetrics.

    ``world``: HDRIWorld or anything ``hdri_world()`` accepts.
    ``lights``: kelvin_light() dicts (<=16); area lights cast PCSS
    shadows on surfaces and occlude the volume. ``volume``: Volume
    (default mist-ish Volume()). Returns InstallHandle."""
    w16 = _sibling("wave16_a03_hdri_kelvin")
    world = w16.hdri_world(world) \
        if not isinstance(world, w16.HDRIWorld) else world
    baked = world.bake(**(bake_kwargs or {}))
    return InstallHandle(renderer, world, baked, lights, volume=volume,
                         shadows=shadows, background=background,
                         texture_unit=texture_unit)


def cheat_sheet():
    return (
        "wave17 A03 area shadows + volumetrics\n"
        "  vol = Volume(density=0.05, height=2.5, anisotropy=0.55,\n"
        "               bounds=((-8,-5,0),(8,6,5)), steps=24)\n"
        "  presets: mist() / fog_bank() / smoke_haze()\n"
        "  with install(renderer, world, kelvin_lights, volume=vol) as h:\n"
        "      frame = h.render(scene, camera)  # scene.fog must be 0\n"
        "      h.set_volume(False); h.set_shadows(False)\n"
        "      h.set_density(0.1); h.set_anisotropy(-0.4); h.set_lights([...])\n"
        "  CPU: density_at(vol, p); march_cpu(vol, eye, dir, dist, bg, lights)\n"
        "  Limits: single scattering + ambient, no volume self-shadow,\n"
        "  sun in-scatter unshadowed, area centre-sampled + PCSS vis,\n"
        "  one bounded box (no VDB in GL), sky linearised approximately."
    )
