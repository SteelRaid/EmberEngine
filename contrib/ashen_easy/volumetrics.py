"""Advanced volumetrics for Ashen: smoke / fire / fog density, phase, emission.

Blender/Cycles-flavoured, built for an AI directing a shot (no GUI, no 2D)::

    from ashen_easy.volumetrics import fire_field, fire_material, Camera, render

    field = fire_field(height=2.2, time=0.8)          # density + temperature
    img = render(field, fire_material(),
                 Camera((0, -6, 2.0), look_at=(0, 0, 1.4)),
                 width=480, height=600,
                 sun_dir=(-0.5, 0.6, 0.35), sun_color=(1.0, 0.75, 0.5))
    img.save_ppm("fire.ppm")   # or img.image: float (h, w, 3) linear RGB

What is here that ``volumes.py`` / ``sss_volume.py`` do not have:

* Procedural animated density fields -- :func:`smoke_field` (rising,
  wind-bent, noise-eroded plume), :func:`fire_field` (teardrop flame body
  with a temperature attribute, cooling into a soot plume above) and
  :func:`fog_field` (height-falloff, patchy, drifting) -- each returning
  density *and* temperature per point, plus uniform/sphere/box fields,
  :class:`GridField` (bake any field, or adapt a ``volumes.Volume`` grid
  via ``GridField.from_flat``) and :class:`CompositeField`.
* Phase functions: Henyey-Greenstein (:func:`phase_hg`) and a dual-lobe
  HG (:func:`phase_dual`, forward + back lobe -- the cloud/smoke look),
  both normalized to integrate to 1 over the sphere.
* A material (:class:`VolumeMaterial`) with per-channel
  sigma_s / sigma_a / sigma_t, density remap, dual-lobe anisotropy,
  emission colour/strength, and blackbody emission driven by the
  field's temperature attribute (hot core glows, cooled soot does not).
* A ray marcher (:func:`march_ray`, and vectorised :func:`render`) with
  exact per-segment integration, directional-light in-scattering through
  the phase function, self-shadowing by a secondary light-transmittance
  march (no callback needed), an isotropic multiple-scattering ambient
  term, ground plane + sphere/box occluders, and AOVs (transmittance,
  emission-only, scattering-only, mean depth).

Honest limits: single-scattering + an ambient multiple-scattering
approximation (not a Monte-Carlo path tracer), no pressure solver --
fields are analytic shot dressing, deterministic for a given ``time``.
``render`` needs numpy; phase/material/blackbody helpers are pure stdlib.
Units: metres, kelvin, linear RGB, Z up.  Exported lazily from the
package (``from ashen_easy import volumetrics``), loaded only on first
access; names stay module-scoped (``volumetrics.Camera``
etc.) because several collide with golden-path exports.
"""
from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass, field as _dc_field

try:
    import numpy as _np
except ImportError:  # pragma: no cover - renderer needs numpy
    _np = None

__all__ = [
    "phase_hg", "phase_dual", "phase_isotropic",
    "blackbody_color", "blackbody_emission",
    "VolumeMaterial", "smoke_material", "fire_material", "fog_material",
    "cloud_material", "MATERIAL_PRESETS", "make_material",
    "DensityField", "UniformField", "SphereField", "BoxField",
    "FogField", "SmokeField", "FireField", "GridField", "CompositeField",
    "BooleanField", "boolean_field",
    "fog_field", "smoke_field", "fire_field", "bake_field",
    "MarchResult", "march_ray",
    "Camera", "Sphere", "Box", "RenderResult", "render", "HAS_NUMPY",
]

HAS_NUMPY = _np is not None
AMBIENT_K = 293.15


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


def _v3(value, name):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {value!r}") from None
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{name} must be three finite numbers, got {value!r}")
    return items


def _color(value, name, hi=1.0):
    c = _v3(value, name)
    if any(v < 0.0 or v > hi for v in c):
        raise ValueError(f"{name} channels must be in [0, {hi}], got {value!r}")
    return c


def _norm(v, name="vector"):
    v = _v3(v, name)
    n = math.sqrt(sum(x * x for x in v))
    if n < 1e-12:
        raise ValueError(f"{name} must be non-zero, got {v!r}")
    return tuple(x / n for x in v)


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _require_numpy():
    if _np is None:
        raise RuntimeError("volumetrics fields/render need numpy")
    return _np


# ------------------------------------------------------------ phase functions
def phase_isotropic():
    """Isotropic phase p = 1/(4 pi) per steradian."""
    return 1.0 / (4.0 * math.pi)


def phase_hg(cos_theta, anisotropy):
    """Henyey-Greenstein phase p(cos) per steradian; integrates to 1.

    ``cos_theta`` is the cosine of the scattering angle (1 = light keeps
    going straight, i.e. looking toward the light through the volume).
    ``anisotropy`` g in (-1, 1): >0 forward (fog/cloud/smoke, ~0.3-0.85),
    <0 back-scattering, 0 isotropic.
    """
    g = _num(anisotropy, "anisotropy", lo=-0.999, hi=0.999)
    cos_theta = _num(cos_theta, "cos_theta", lo=-1.0, hi=1.0)
    denom = 1.0 + g * g - 2.0 * g * cos_theta
    return (1.0 - g * g) / (4.0 * math.pi * denom ** 1.5)


def phase_dual(cos_theta, g_forward=0.7, g_back=-0.4, back_weight=0.25):
    """Dual-lobe HG: forward peak plus a weaker back-scatter lobe.

    Real clouds/smoke scatter strongly forward *and* have a back lobe;
    a single HG misses the second.  ``back_weight`` in [0, 1] mixes the
    lobes; the result still integrates to 1 over the sphere.
    """
    w = _num(back_weight, "back_weight", lo=0.0, hi=1.0)
    return ((1.0 - w) * phase_hg(cos_theta, g_forward)
            + w * phase_hg(cos_theta, g_back))


# ----------------------------------------------------------------- blackbody
def blackbody_color(temperature):
    """Normalized Planckian-locus RGB (linear, peak channel 1) for kelvin.

    Colour only; :func:`blackbody_emission` adds the intensity falloff.
    """
    t = _num(temperature, "temperature", lo=100.0, hi=40000.0) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60.0) ** -0.1332047592
        g = 288.1221695283 * (t - 60.0) ** -0.0755148492
        b = 255.0
    lin = tuple((_clamp(v, 0.0, 255.0) / 255.0) ** 2.2 for v in (r, g, b))
    peak = max(lin) or 1.0
    return tuple(c / peak for c in lin)


def blackbody_emission(temperature, intensity=1.0, tint=(1.0, 1.0, 1.0)):
    """Emitted RGB radiance scale for a hot cell.

    Zero below ~700 K (dull-red threshold), then grows roughly with the
    Stefan-Boltzmann T^4 law relative to 1500 K, capped so a 3000 K core
    does not blow out a shot by itself.  Multiply by density for a
    per-metre emission coefficient.
    """
    temperature = _num(temperature, "temperature", lo=0.0)
    intensity = _num(intensity, "intensity", lo=0.0)
    tint = _color(tint, "tint")
    if temperature <= 700.0 or intensity == 0.0:
        return (0.0, 0.0, 0.0)
    gate = _clamp((temperature - 700.0) / 250.0, 0.0, 1.0)
    gate = gate * gate * (3.0 - 2.0 * gate)
    scale = intensity * gate * min(6.0, (temperature / 1500.0) ** 4)
    color = blackbody_color(temperature)
    return tuple(color[c] * tint[c] * scale for c in range(3))


# ------------------------------------------------------------------ material
@dataclass(frozen=True)
class VolumeMaterial:
    """Principled-Volume-style material with dual-lobe phase + emission.

    ``density`` scales the field's density attribute; ``density_power``
    remaps it (``d ** power`` -- >1 thins wisps, <1 fattens them) and
    ``density_offset`` subtracts before the remap (Blender density
    attribute tricks).  Coefficients follow Cycles: ``sigma_s = density *
    color``, ``sigma_a = density * (1 - absorption_color)``.
    ``anisotropy`` is the forward HG g, ``back_anisotropy`` /
    ``back_weight`` the second lobe.  ``multiple_scattering`` (0..1)
    adds an isotropic ambient in-scatter term proportional to albedo --
    the cheap stand-in for light bouncing inside a cloud/fog bank.
    Emission is ``emission_color * emission_strength`` plus blackbody
    from the field temperature, both per unit density.
    """
    color: tuple = (1.0, 1.0, 1.0)
    density: float = 1.0
    anisotropy: float = 0.3
    back_anisotropy: float = -0.4
    back_weight: float = 0.2
    absorption_color: tuple = (1.0, 1.0, 1.0)
    emission_color: tuple = (0.0, 0.0, 0.0)
    emission_strength: float = 0.0
    blackbody_intensity: float = 0.0
    blackbody_tint: tuple = (1.0, 1.0, 1.0)
    density_power: float = 1.0
    density_offset: float = 0.0
    multiple_scattering: float = 0.35

    def __post_init__(self):
        for name in ("color", "absorption_color", "emission_color",
                     "blackbody_tint"):
            object.__setattr__(self, name, _color(getattr(self, name), name))
        object.__setattr__(self, "density", _num(self.density, "density", lo=0.0))
        object.__setattr__(self, "anisotropy",
                           _num(self.anisotropy, "anisotropy", lo=-0.999, hi=0.999))
        object.__setattr__(self, "back_anisotropy", _num(
            self.back_anisotropy, "back_anisotropy", lo=-0.999, hi=0.999))
        object.__setattr__(self, "back_weight",
                           _num(self.back_weight, "back_weight", lo=0.0, hi=1.0))
        object.__setattr__(self, "emission_strength",
                           _num(self.emission_strength, "emission_strength", lo=0.0))
        object.__setattr__(self, "blackbody_intensity", _num(
            self.blackbody_intensity, "blackbody_intensity", lo=0.0))
        object.__setattr__(self, "density_power",
                           _num(self.density_power, "density_power", lo=0.05, hi=8.0))
        object.__setattr__(self, "density_offset",
                           _num(self.density_offset, "density_offset", lo=0.0))
        object.__setattr__(self, "multiple_scattering", _num(
            self.multiple_scattering, "multiple_scattering", lo=0.0, hi=1.0))

    def remap_density(self, field_density):
        """Field density attribute -> effective density (scalar)."""
        d = max(0.0, float(field_density) - self.density_offset)
        return self.density * (d ** self.density_power)

    def coefficients(self, field_density=1.0):
        """(sigma_s, sigma_a, sigma_t) RGB in 1/metres at a field density."""
        d = self.remap_density(field_density)
        sigma_s = tuple(d * self.color[c] for c in range(3))
        sigma_a = tuple(d * (1.0 - self.absorption_color[c]) for c in range(3))
        return sigma_s, sigma_a, tuple(sigma_s[c] + sigma_a[c] for c in range(3))

    def albedo(self):
        sigma_s, _, sigma_t = self.coefficients(1.0)
        return tuple(sigma_s[c] / sigma_t[c] if sigma_t[c] > 0 else 0.0
                     for c in range(3))

    def phase(self, cos_theta):
        return phase_dual(cos_theta, self.anisotropy, self.back_anisotropy,
                          self.back_weight)

    def emission(self, field_density=1.0, temperature=AMBIENT_K):
        """Emitted radiance RGB per metre at a density/temperature."""
        d = self.remap_density(field_density)
        if d <= 0.0:
            return (0.0, 0.0, 0.0)
        bb = blackbody_emission(temperature, self.blackbody_intensity,
                                self.blackbody_tint)
        return tuple(d * (self.emission_color[c] * self.emission_strength
                          + bb[c]) for c in range(3))

    def to_dict(self):
        return {"color": list(self.color), "density": self.density,
                "anisotropy": self.anisotropy,
                "back_anisotropy": self.back_anisotropy,
                "back_weight": self.back_weight,
                "absorption_color": list(self.absorption_color),
                "emission_color": list(self.emission_color),
                "emission_strength": self.emission_strength,
                "blackbody_intensity": self.blackbody_intensity,
                "blackbody_tint": list(self.blackbody_tint),
                "density_power": self.density_power,
                "density_offset": self.density_offset,
                "multiple_scattering": self.multiple_scattering}

    @classmethod
    def from_dict(cls, data):
        kw = dict(data)
        for name in ("color", "absorption_color", "emission_color",
                     "blackbody_tint"):
            if name in kw:
                kw[name] = tuple(kw[name])
        return cls(**kw)


def smoke_material(**overrides):
    """Grey, absorbing, forward-scattering smoke."""
    base = VolumeMaterial(color=(0.42, 0.42, 0.45), density=1.15,
                          anisotropy=0.45, back_weight=0.25,
                          absorption_color=(0.62, 0.62, 0.64),
                          multiple_scattering=0.3)
    return _override(base, overrides)


def fire_material(**overrides):
    """Dark soot body; the glow comes from the temperature attribute."""
    base = VolumeMaterial(color=(0.16, 0.13, 0.11), density=1.5,
                          anisotropy=0.15, back_weight=0.15,
                          absorption_color=(0.45, 0.36, 0.30),
                          blackbody_intensity=2.6,
                          multiple_scattering=0.15)
    return _override(base, overrides)


def fog_material(**overrides):
    """Pale, near-conservative, strongly forward-scattering fog."""
    base = VolumeMaterial(color=(0.92, 0.95, 1.0), density=0.32,
                          anisotropy=0.65, back_weight=0.18,
                          absorption_color=(0.99, 0.99, 1.0),
                          multiple_scattering=0.55)
    return _override(base, overrides)


def cloud_material(**overrides):
    base = VolumeMaterial(color=(1.0, 1.0, 1.0), density=1.4,
                          anisotropy=0.8, back_anisotropy=-0.5,
                          back_weight=0.3, multiple_scattering=0.7)
    return _override(base, overrides)


def _override(base, overrides):
    if not overrides:
        return base
    data = base.to_dict()
    data.update(overrides)
    return VolumeMaterial.from_dict(data)


MATERIAL_PRESETS = {"smoke": smoke_material, "fire": fire_material,
                    "fog": fog_material, "cloud": cloud_material}


def make_material(preset="smoke", **overrides):
    if preset not in MATERIAL_PRESETS:
        raise ValueError(f"unknown material preset {preset!r}; "
                         f"choose from {sorted(MATERIAL_PRESETS)}")
    return MATERIAL_PRESETS[preset](**overrides)


# --------------------------------------------------------------------- noise
def _hash3(ix, iy, iz, seed):
    """Deterministic uint64 lattice hash -> float in [0, 1) (numpy arrays)."""
    np = _np
    h = (ix.astype(np.uint64) * np.uint64(374761393)
         + iy.astype(np.uint64) * np.uint64(668265263)
         + iz.astype(np.uint64) * np.uint64(2147483647)
         + np.uint64(int(seed) & 0xFFFFFFFF) * np.uint64(974634211))
    h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
    h = h ^ (h >> np.uint64(16))
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x1000000)


def _value_noise(points, seed):
    """Trilinear smoothstep value noise at (N, 3) points, in [0, 1]."""
    np = _np
    base = np.floor(points)
    frac = points - base
    smooth = frac * frac * (3.0 - 2.0 * frac)
    ix = base[:, 0].astype(np.int64)
    iy = base[:, 1].astype(np.int64)
    iz = base[:, 2].astype(np.int64)
    out = np.zeros(len(points))
    for dz in (0, 1):
        wz = smooth[:, 2] if dz else 1.0 - smooth[:, 2]
        for dy in (0, 1):
            wy = (smooth[:, 1] if dy else 1.0 - smooth[:, 1]) * wz
            for dx in (0, 1):
                w = wy * (smooth[:, 0] if dx else 1.0 - smooth[:, 0])
                out += w * _hash3(ix + dx, iy + dy, iz + dz, seed)
    return out


def _fbm(points, seed=0, octaves=4):
    """Fractal value noise in [0, 1] at (N, 3) points."""
    total, amp, norm = None, 0.5, 0.0
    p = points
    for octave in range(octaves):
        v = _value_noise(p, seed + octave * 101)
        total = amp * v if total is None else total + amp * v
        norm += amp
        amp *= 0.5
        p = p * 2.03 + 11.7
    return total / norm


def _smoothstep_np(x):
    x = _np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# --------------------------------------------------------------------- fields
class DensityField:
    """Base: ``sample(points) -> (density, temperature)`` numpy arrays.

    ``points`` is (N, 3) world space (Z up); ``bounds`` is
    ``(min_corner, max_corner)`` outside which density is 0.
    """
    bounds = ((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))

    def sample(self, points):  # pragma: no cover - overridden
        raise NotImplementedError

    def sample_one(self, point):
        np = _require_numpy()
        density, temperature = self.sample(
            np.asarray([_v3(point, "point")], dtype=np.float64))
        return float(density[0]), float(temperature[0])

    def stats(self, resolution=(24, 24, 24)):
        grid = bake_field(self, resolution=resolution)
        d = grid.density
        return {"max_density": float(d.max()), "mean_density": float(d.mean()),
                "filled_fraction": float((d > 0.01).mean()),
                "max_temperature": float(grid.temperature.max())}


def _check_bounds(bounds):
    lo, hi = _v3(bounds[0], "bounds min"), _v3(bounds[1], "bounds max")
    if any(hi[a] <= lo[a] for a in range(3)):
        raise ValueError(f"bounds max must exceed min, got {bounds!r}")
    return lo, hi


class UniformField(DensityField):
    """Constant density/temperature in a box (analytic-test workhorse)."""

    def __init__(self, bounds=((-1, -1, 0), (1, 1, 2)), density=1.0,
                 temperature=AMBIENT_K):
        self.bounds = _check_bounds(bounds)
        self.density = _num(density, "density", lo=0.0)
        self.temperature = _num(temperature, "temperature", lo=0.0)

    def sample(self, points):
        np = _require_numpy()
        lo, hi = self.bounds
        inside = np.all((points >= lo) & (points <= hi), axis=1)
        return (np.where(inside, self.density, 0.0),
                np.where(inside, self.temperature, AMBIENT_K))


class SphereField(DensityField):
    """Soft-edged sphere of density (a puff / blast core)."""

    def __init__(self, center=(0, 0, 1), radius=1.0, density=1.0,
                 temperature=AMBIENT_K, softness=0.45):
        self.center = _v3(center, "center")
        self.radius = _num(radius, "radius", lo=1e-6)
        self.density = _num(density, "density", lo=0.0)
        self.temperature = _num(temperature, "temperature", lo=0.0)
        self.softness = _num(softness, "softness", lo=0.0, hi=1.0)
        r = self.radius
        self.bounds = (tuple(self.center[a] - r for a in range(3)),
                       tuple(self.center[a] + r for a in range(3)))

    def sample(self, points):
        np = _require_numpy()
        dist = np.linalg.norm(points - self.center, axis=1) / self.radius
        edge = 1.0 - self.softness
        fall = _smoothstep_np((1.0 - dist) / max(1e-6, 1.0 - edge)) \
            if self.softness > 0 else (dist <= 1.0).astype(np.float64)
        density = self.density * fall
        temperature = AMBIENT_K + (self.temperature - AMBIENT_K) * fall
        return density, temperature


class BoxField(DensityField):
    """Soft-edged box of density."""

    def __init__(self, bounds=((-1, -1, 0), (1, 1, 2)), density=1.0,
                 temperature=AMBIENT_K, softness=0.25):
        self.bounds = _check_bounds(bounds)
        self.density = _num(density, "density", lo=0.0)
        self.temperature = _num(temperature, "temperature", lo=0.0)
        self.softness = _num(softness, "softness", lo=0.0, hi=0.49)

    def sample(self, points):
        np = _require_numpy()
        lo = np.asarray(self.bounds[0])
        hi = np.asarray(self.bounds[1])
        size = hi - lo
        u = (points - lo) / size                      # 0..1 inside
        edge = np.minimum(u, 1.0 - u) / max(self.softness, 1e-6)
        fall = _smoothstep_np(edge.min(axis=1))
        fall = np.where(np.all((u >= 0) & (u <= 1), axis=1), fall, 0.0)
        return (self.density * fall,
                AMBIENT_K + (self.temperature - AMBIENT_K) * fall)


class FogField(DensityField):
    """Ground fog: exponential height falloff, patchy fBm, wind drift."""

    def __init__(self, bounds=((-14, -6, 0), (14, 22, 7)), density=1.0,
                 height=1.6, patchiness=0.65, noise_scale=0.16,
                 wind=(0.25, 0.0, 0.0), time=0.0, seed=0):
        self.bounds = _check_bounds(bounds)
        self.density = _num(density, "density", lo=0.0)
        self.height = _num(height, "height", lo=1e-6)
        self.patchiness = _num(patchiness, "patchiness", lo=0.0, hi=1.0)
        self.noise_scale = _num(noise_scale, "noise_scale", lo=1e-6)
        self.wind = _v3(wind, "wind")
        self.time = _num(time, "time")
        self.seed = int(seed)

    def sample(self, points):
        np = _require_numpy()
        lo, hi = self.bounds
        inside = np.all((points >= lo) & (points <= hi), axis=1)
        drift = np.asarray(self.wind) * self.time
        q = (points - drift) * self.noise_scale
        q = q + np.stack([np.zeros(len(points)), np.zeros(len(points)),
                          points[:, 2] * 0.35], axis=1)
        n = _fbm(q, self.seed, 4)
        patch = (1.0 - self.patchiness) + self.patchiness * 2.0 * n
        layer = np.exp(-np.maximum(points[:, 2] - lo[2], 0.0) / self.height)
        top = _smoothstep_np((hi[2] - points[:, 2]) / max(0.5, self.height))
        density = self.density * layer * patch * top
        density = np.where(inside & (points[:, 2] >= lo[2]), density, 0.0)
        return density, np.full(len(points), AMBIENT_K)


class SmokeField(DensityField):
    """Rising smoke plume: widening column, wind bend, scrolling erosion."""

    def __init__(self, origin=(0, 0, 0), height=5.0, radius=0.55, density=1.4,
                 wind=(0.45, 0.0, 0.0), turbulence=0.55, rise_speed=0.55,
                 source_temperature=620.0, time=0.0, seed=0):
        self.origin = _v3(origin, "origin")
        self.height = _num(height, "height", lo=1e-6)
        self.radius = _num(radius, "radius", lo=1e-6)
        self.density = _num(density, "density", lo=0.0)
        self.wind = _v3(wind, "wind")
        self.turbulence = _num(turbulence, "turbulence", lo=0.0, hi=2.0)
        self.rise_speed = _num(rise_speed, "rise_speed", lo=0.0)
        self.source_temperature = _num(
            source_temperature, "source_temperature", lo=0.0)
        self.time = _num(time, "time")
        self.seed = int(seed)
        bend = abs(self.wind[0]) * self.height * 0.55 + self.radius * 3.2
        self.bounds = ((self.origin[0] - bend, self.origin[1] - self.radius * 3.2,
                        self.origin[2]),
                       (self.origin[0] + bend, self.origin[1] + self.radius * 3.2,
                        self.origin[2] + self.height))

    def sample(self, points):
        np = _require_numpy()
        h = (points[:, 2] - self.origin[2]) / self.height
        valid = (h >= 0.0) & (h <= 1.0)
        hc = np.clip(h, 0.0, 1.0)
        sway = 0.16 * self.radius * np.sin(
            2.4 * hc * math.tau - self.time * 1.7 + self.seed)
        cx = self.origin[0] + self.wind[0] * self.height * 0.55 * hc ** 1.6 + sway
        cy = self.origin[1] + self.wind[1] * self.height * 0.55 * hc ** 1.6
        r = self.radius * (0.55 + 1.9 * hc)
        radial = np.hypot(points[:, 0] - cx, points[:, 1] - cy) / r
        core = _smoothstep_np((1.15 - radial) / 0.85)
        # Noise scrolls upward (sample lower as time passes) and erodes.
        q = points.copy()
        q[:, 2] -= self.time * self.rise_speed * self.height * 0.35
        n = _fbm(q * (1.15 / self.radius) * 0.55, self.seed, 4)
        erode = np.clip(0.48 + self.turbulence * 1.9 * (n - 0.32), 0.0, 1.6)
        vertical = _smoothstep_np(hc / 0.05) * (1.0 - hc) ** 0.55
        density = self.density * core * erode * vertical
        density = np.where(valid, density, 0.0)
        temperature = AMBIENT_K + (self.source_temperature - AMBIENT_K) \
            * np.exp(-3.2 * hc) * core
        return density, np.where(valid, temperature, AMBIENT_K)


class FireField(DensityField):
    """Flame body + soot plume: temperature attribute drives blackbody.

    The flame is a noise-eroded teardrop (wide low, pointed tip, swaying
    more with height); above it a cooler smoke plume continues so one
    field + :func:`fire_material` reads as fire turning into smoke.
    """

    def __init__(self, origin=(0, 0, 0), height=2.1, radius=0.62, density=1.5,
                 wind=(0.12, 0.0, 0.0), turbulence=0.6,
                 peak_temperature=1750.0, smoke_amount=0.55,
                 smoke_height=2.6, time=0.0, seed=0):
        self.origin = _v3(origin, "origin")
        self.height = _num(height, "height", lo=1e-6)
        self.radius = _num(radius, "radius", lo=1e-6)
        self.density = _num(density, "density", lo=0.0)
        self.wind = _v3(wind, "wind")
        self.turbulence = _num(turbulence, "turbulence", lo=0.0, hi=2.0)
        self.peak_temperature = _num(peak_temperature, "peak_temperature", lo=0.0)
        self.smoke_amount = _num(smoke_amount, "smoke_amount", lo=0.0)
        self.smoke_height = _num(smoke_height, "smoke_height", lo=0.0)
        self.time = _num(time, "time")
        self.seed = int(seed)
        total_h = self.height + self.smoke_height
        bend = abs(self.wind[0]) * total_h * 0.5 + self.radius * 3.4
        self.bounds = ((self.origin[0] - bend, self.origin[1] - self.radius * 3.4,
                        self.origin[2]),
                       (self.origin[0] + bend, self.origin[1] + self.radius * 3.4,
                        self.origin[2] + total_h))

    def sample(self, points):
        np = _require_numpy()
        h = (points[:, 2] - self.origin[2]) / self.height
        hc = np.clip(h, 0.0, 1.0)
        flicker = 1.0 + 0.10 * math.sin(self.time * 11.0 + self.seed) \
            + 0.06 * math.sin(self.time * 23.7)
        sway = self.radius * 0.38 * hc ** 1.7 * np.sin(
            3.1 * hc * math.tau - self.time * 6.5 + self.seed)
        cx = self.origin[0] + self.wind[0] * self.height * hc ** 1.7 + sway
        cy = self.origin[1] + self.wind[1] * self.height * hc ** 1.7 \
            + self.radius * 0.22 * hc ** 1.7 * np.cos(
                2.6 * hc * math.tau - self.time * 5.3)
        # Teardrop radius profile: fat at the base, pointed tip.
        profile = self.radius * flicker * np.maximum(
            0.04, np.sin(math.pi * np.minimum(0.16 + 0.84 * hc, 1.0)) ** 0.55) \
            * (1.0 - 0.45 * hc)
        radial = np.hypot(points[:, 0] - cx, points[:, 1] - cy) \
            / np.maximum(profile, 1e-6)
        core = _smoothstep_np((1.12 - radial) / 0.8)
        q = points.copy()
        q[:, 2] -= self.time * self.height * 0.85      # fast upward scroll
        n = _fbm(q * (1.5 / self.radius) * 0.6, self.seed + 7, 4)
        erode = np.clip(0.3 + self.turbulence * 2.0 * (n - 0.30), 0.0, 1.7)
        flame = self.density * core * erode \
            * _smoothstep_np(hc / 0.04) * (1.0 - 0.35 * hc)
        flame = np.where((h >= 0.0) & (h <= 1.0), flame, 0.0)
        heat = np.clip(core * (1.0 - hc) ** 0.8
                       * (0.78 + 0.62 * n), 0.0, 1.0)
        temperature = AMBIENT_K + (self.peak_temperature - AMBIENT_K) * heat
        temperature = np.where((h >= 0.0) & (h <= 1.0), temperature, AMBIENT_K)
        if self.smoke_amount > 0 and self.smoke_height > 0:
            smoke = SmokeField(
                origin=(self.origin[0], self.origin[1],
                        self.origin[2] + self.height * 0.72),
                height=self.smoke_height, radius=self.radius * 0.85,
                density=self.density * self.smoke_amount, wind=self.wind,
                turbulence=0.6, rise_speed=0.4, source_temperature=560.0,
                time=self.time, seed=self.seed + 31)
            s_density, s_temp = smoke.sample(points)
            total = flame + s_density
            temperature = np.where(
                total > 1e-9,
                (temperature * flame + s_temp * s_density)
                / np.maximum(total, 1e-9), AMBIENT_K)
            return total, temperature
        return flame, temperature


class GridField(DensityField):
    """Voxel density + temperature grid, trilinear sampling.

    ``density``/``temperature`` are (nz, ny, nx) arrays over ``bounds``.
    Bake an analytic field with :func:`bake_field` for fast marching, or
    adapt a simulated ``volumes.Volume`` with :meth:`from_flat`.
    """

    def __init__(self, density, bounds, temperature=None):
        np = _require_numpy()
        self.bounds = _check_bounds(bounds)
        self.density = np.asarray(density, dtype=np.float64)
        if self.density.ndim != 3 or min(self.density.shape) < 2:
            raise ValueError(f"density grid must be (nz, ny, nx) >= 2 each, "
                             f"got shape {self.density.shape}")
        if not np.all(np.isfinite(self.density)):
            raise ValueError("density grid must be finite")
        self.density = np.clip(self.density, 0.0, None)
        if temperature is None:
            self.temperature = np.full(self.density.shape, AMBIENT_K)
        else:
            self.temperature = np.asarray(temperature, dtype=np.float64)
            if self.temperature.shape != self.density.shape:
                raise ValueError("temperature grid shape must match density")

    @classmethod
    def from_flat(cls, density, resolution, size, origin=(-0.0, -0.0, 0.0),
                  temperature=None):
        """Adapt flat lists like ``volumes.Volume.density`` (x fastest)."""
        np = _require_numpy()
        nx, ny, nz = (int(r) for r in resolution)
        flat = np.asarray(density, dtype=np.float64)
        if flat.size != nx * ny * nz:
            raise ValueError(f"flat density has {flat.size} cells, "
                             f"resolution needs {nx * ny * nz}")
        origin = _v3(origin, "origin")
        size = _v3(size, "size")
        bounds = (origin, tuple(origin[a] + size[a] for a in range(3)))
        temp = None
        if temperature is not None:
            temp = np.asarray(temperature, dtype=np.float64).reshape(nz, ny, nx)
        return cls(flat.reshape(nz, ny, nx), bounds, temp)

    def sample(self, points):
        np = _require_numpy()
        lo = np.asarray(self.bounds[0])
        hi = np.asarray(self.bounds[1])
        nz, ny, nx = self.density.shape
        u = (points - lo) / (hi - lo)                  # 0..1 in bounds
        inside = np.all((u >= 0.0) & (u <= 1.0), axis=1)
        g = np.clip(u, 0.0, 1.0) * np.array([nx - 1, ny - 1, nz - 1])
        base = np.minimum(np.floor(g).astype(np.int64),
                          np.array([nx - 2, ny - 2, nz - 2]))
        frac = np.clip(g - base, 0.0, 1.0)
        ix, iy, iz = base[:, 0], base[:, 1], base[:, 2]
        density = np.zeros(len(points))
        temperature = np.zeros(len(points))
        for dz in (0, 1):
            wz = frac[:, 2] if dz else 1.0 - frac[:, 2]
            for dy in (0, 1):
                wy = (frac[:, 1] if dy else 1.0 - frac[:, 1]) * wz
                for dx in (0, 1):
                    w = wy * (frac[:, 0] if dx else 1.0 - frac[:, 0])
                    density += w * self.density[iz + dz, iy + dy, ix + dx]
                    temperature += w * self.temperature[iz + dz, iy + dy, ix + dx]
        return (np.where(inside, density, 0.0),
                np.where(inside, temperature, AMBIENT_K))


class CompositeField(DensityField):
    """Sum of fields; temperature is density-weighted."""

    def __init__(self, fields):
        self.fields = list(fields)
        if not self.fields:
            raise ValueError("CompositeField needs at least one field")
        lo = tuple(min(f.bounds[0][a] for f in self.fields) for a in range(3))
        hi = tuple(max(f.bounds[1][a] for f in self.fields) for a in range(3))
        self.bounds = (lo, hi)

    def sample(self, points):
        np = _require_numpy()
        density = np.zeros(len(points))
        weighted_temp = np.zeros(len(points))
        for f in self.fields:
            d, t = f.sample(points)
            density += d
            weighted_temp += d * t
        temperature = np.where(density > 1e-9,
                               weighted_temp / np.maximum(density, 1e-9),
                               AMBIENT_K)
        return density, temperature


class BooleanField(DensityField):
    """Volume boolean of two fields: union=max, intersection=min,
    difference=max(0,a-b), xor=|a-b| density; temperature follows
    the winning/limiting side (ambient where result density is 0).
    Same semantics as volumes.Volume.boolean, for analytic fields."""

    def __init__(self, a, b, op="union"):
        if op not in ("union", "intersection", "difference", "xor"):
            raise ValueError(
                f"op must be union/intersection/difference/xor, got {op!r}")
        self.a, self.b, self.op = a, b, op
        if op == "intersection":
            lo = tuple(max(a.bounds[0][i], b.bounds[0][i]) for i in range(3))
            hi = tuple(min(a.bounds[1][i], b.bounds[1][i]) for i in range(3))
            hi = tuple(max(hi[i], lo[i]) for i in range(3))
        elif op == "difference":
            lo, hi = a.bounds
        else:
            lo = tuple(min(a.bounds[0][i], b.bounds[0][i]) for i in range(3))
            hi = tuple(max(a.bounds[1][i], b.bounds[1][i]) for i in range(3))
        self.bounds = (lo, hi)

    def sample(self, points):
        np = _require_numpy()
        da, ta = self.a.sample(points)
        db, tb = self.b.sample(points)
        if self.op == "union":
            density = np.maximum(da, db)
            temperature = np.where(da >= db, ta, tb)
        elif self.op == "intersection":
            density = np.minimum(da, db)
            temperature = np.where(da <= db, ta, tb)
        elif self.op == "difference":
            density, temperature = np.maximum(0.0, da - db), ta
        else:
            density = np.abs(da - db)
            temperature = np.where(da >= db, ta, tb)
        return density, np.where(density > 0, temperature, AMBIENT_K)


def boolean_field(a, b, op="union"):
    return BooleanField(a, b, op)


def fog_field(**kw):
    return FogField(**kw)


def smoke_field(**kw):
    return SmokeField(**kw)


def fire_field(**kw):
    return FireField(**kw)


def bake_field(field, bounds=None, resolution=(48, 48, 64)):
    """Sample ``field`` onto a voxel grid (fast marching / stats)."""
    np = _require_numpy()
    bounds = _check_bounds(bounds or field.bounds)
    nx, ny, nz = (int(r) for r in resolution)
    if min(nx, ny, nz) < 2 or nx * ny * nz > 4_000_000:
        raise ValueError(f"resolution {resolution} unreasonable (cap 4M cells)")
    lo, hi = bounds
    axes = [np.linspace(lo[a], hi[a], (nx, ny, nz)[a]) for a in range(3)]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    density, temperature = field.sample(points)
    return GridField(density.reshape(nz, ny, nx), bounds,
                     temperature.reshape(nz, ny, nx))


# --------------------------------------------------------------- scalar march
@dataclass(frozen=True)
class MarchResult:
    color: tuple           # composited linear RGB (background included)
    transmittance: tuple   # RGB surviving background fraction
    opacity: float
    emission: tuple        # emission-only AOV (no background)
    scattering: tuple      # scattering-only AOV (no background)
    mean_depth: float      # transmittance-weighted mean hit distance
    distance: float

    def to_dict(self):
        return {"color": list(self.color),
                "transmittance": list(self.transmittance),
                "opacity": self.opacity, "emission": list(self.emission),
                "scattering": list(self.scattering),
                "mean_depth": self.mean_depth, "distance": self.distance}


def _light_transmittance(field, material, point, sun_dir, distance, steps):
    """Mean-channel transmittance from ``point`` toward the sun."""
    if steps <= 0 or distance <= 0:
        return 1.0
    np = _require_numpy()
    ts = (np.arange(steps) + 0.5) * (distance / steps)
    points = np.asarray(point) + np.outer(ts, np.asarray(sun_dir))
    density, _ = field.sample(points)
    sigma_t = np.array([material.coefficients(float(d))[2] for d in density])
    optical = sigma_t.mean(axis=1).sum() * (distance / steps)
    return float(math.exp(-optical))


def march_ray(field, material, origin, direction, distance,
              background=(0.0, 0.0, 0.0), ambient=(0.0, 0.0, 0.0),
              sun_dir=None, sun_color=(0.0, 0.0, 0.0), steps=96,
              shadow_steps=16, shadow_distance=12.0):
    """March one ray through ``field`` with ``material``.

    Exact segment integration: per step, source ``S = sigma_s * (ambient
    + sun * 4pi * phase(cos) * light_transmittance + ms * ambient) +
    emission`` contributes ``T * S / sigma_t * (1 - exp(-sigma_t ds))``.
    ``sun_dir`` points *toward* the sun.  Agrees with Beer-Lambert /
    analytic emission for a uniform field.
    """
    origin = _v3(origin, "origin")
    direction = _norm(direction, "direction")
    distance = _num(distance, "distance", lo=0.0)
    steps = int(_num(steps, "steps", lo=1, hi=100000))
    bg, amb, sun = (_v3(background, "background"), _v3(ambient, "ambient"),
                    _v3(sun_color, "sun_color"))
    if sun_dir is not None:
        sun_dir = _norm(sun_dir, "sun_dir")
        cos_light = sum(direction[a] * sun_dir[a] for a in range(3))
    else:
        cos_light = 0.0
    phase_gain = 4.0 * math.pi * material.phase(cos_light)
    albedo = material.albedo()
    step = distance / steps if distance else 0.0
    trans = [1.0, 1.0, 1.0]
    emission_aov = [0.0, 0.0, 0.0]
    scatter_aov = [0.0, 0.0, 0.0]
    depth_weight = depth_sum = 0.0
    for i in range(steps):
        t = (i + 0.5) * step
        pos = tuple(origin[a] + direction[a] * t for a in range(3))
        density, temperature = field.sample_one(pos)
        if density <= 1e-9:
            continue
        sigma_s, _, sigma_t = material.coefficients(density)
        emit = material.emission(density, temperature)
        light_t = 1.0
        if sun_dir is not None and any(sun) and shadow_steps > 0:
            light_t = _light_transmittance(
                field, material, pos, sun_dir, shadow_distance, shadow_steps)
        mean_t_before = sum(trans) / 3.0
        for c in range(3):
            if sigma_t[c] <= 0:
                continue
            seg_t = math.exp(-sigma_t[c] * step)
            scatter_src = sigma_s[c] * (
                amb[c] * (1.0 + material.multiple_scattering * albedo[c])
                + sun[c] * phase_gain * light_t)
            gain = trans[c] * (1.0 - seg_t) / sigma_t[c]
            scatter_aov[c] += gain * scatter_src
            emission_aov[c] += gain * emit[c]
            trans[c] *= seg_t
        absorbed = mean_t_before - sum(trans) / 3.0
        depth_weight += absorbed
        depth_sum += absorbed * t
        if sum(trans) / 3.0 < 0.002:
            break
    color = tuple(bg[c] * trans[c] + scatter_aov[c] + emission_aov[c]
                  for c in range(3))
    return MarchResult(
        color=color, transmittance=tuple(trans),
        opacity=1.0 - sum(trans) / 3.0, emission=tuple(emission_aov),
        scattering=tuple(scatter_aov),
        mean_depth=depth_sum / depth_weight if depth_weight > 1e-9 else distance,
        distance=distance)


# -------------------------------------------------------------------- render
@dataclass(frozen=True)
class Camera:
    position: tuple = (0.0, -6.0, 2.0)
    look_at: tuple = (0.0, 0.0, 1.4)
    up: tuple = (0.0, 0.0, 1.0)
    fov_deg: float = 42.0

    def __post_init__(self):
        object.__setattr__(self, "position", _v3(self.position, "position"))
        object.__setattr__(self, "look_at", _v3(self.look_at, "look_at"))
        object.__setattr__(self, "up", _norm(self.up, "up"))
        object.__setattr__(self, "fov_deg",
                           _num(self.fov_deg, "fov_deg", lo=5.0, hi=150.0))


@dataclass(frozen=True)
class Sphere:
    center: tuple
    radius: float
    color: tuple = (0.4, 0.4, 0.42)

    def __post_init__(self):
        object.__setattr__(self, "center", _v3(self.center, "center"))
        object.__setattr__(self, "radius", _num(self.radius, "radius", lo=1e-6))
        object.__setattr__(self, "color", _color(self.color, "color"))


@dataclass(frozen=True)
class Box:
    min_corner: tuple
    max_corner: tuple
    color: tuple = (0.4, 0.35, 0.3)

    def __post_init__(self):
        lo, hi = _check_bounds((self.min_corner, self.max_corner))
        object.__setattr__(self, "min_corner", lo)
        object.__setattr__(self, "max_corner", hi)
        object.__setattr__(self, "color", _color(self.color, "color"))


@dataclass
class RenderResult:
    image: object            # (h, w, 3) float linear RGB
    transmittance: object    # (h, w, 3)
    emission: object         # (h, w, 3) AOV
    scattering: object       # (h, w, 3) AOV
    depth: object            # (h, w) mean volume depth / hit distance
    stats: dict = _dc_field(default_factory=dict)

    def to_uint8(self, exposure=1.0):
        """ACES-ish filmic + gamma -> (h, w, 3) uint8 for display."""
        np = _require_numpy()
        x = np.clip(self.image * _num(exposure, "exposure", lo=0.0), 0.0, None)
        filmic = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
                         0.0, 1.0)
        return (filmic ** (1.0 / 2.2) * 255.0 + 0.5).astype(np.uint8)

    def save_ppm(self, path, exposure=1.0):
        img = self.to_uint8(exposure)
        h, w = img.shape[:2]
        with open(path, "wb") as fh:
            fh.write(f"P6\n{w} {h}\n255\n".encode())
            fh.write(img.tobytes())
        return path


def _ray_bounds(origin, dirs, bounds):
    """Slab intersection: (t_enter, t_exit) arrays, inf where missed."""
    np = _np
    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - origin) / dirs
        t2 = (hi - origin) / dirs
    t_near = np.max(np.minimum(t1, t2), axis=1)
    t_far = np.min(np.maximum(t1, t2), axis=1)
    return t_near, t_far


def render(field, material, camera, width=320, height=400,
           sun_dir=(-0.45, 0.55, 0.4), sun_color=(1.0, 0.8, 0.55),
           ambient=(0.16, 0.19, 0.26),
           background_top=(0.05, 0.09, 0.18),
           background_bottom=(0.42, 0.36, 0.30),
           ground_color=(0.16, 0.15, 0.13), ground_checker=0.0,
           occluders=(), steps=48, shadow_steps=8, shadow_distance=14.0,
           bake_resolution=(56, 56, 72), seed=0):
    """Vectorised volumetric render with AOVs.

    The field is baked to a voxel grid first (``bake_resolution=None``
    marches the analytic field directly -- slower, sharper).  Ground is
    the z=0 plane (``ground_color=None`` disables), occluders are
    :class:`Sphere`/:class:`Box` lambert solids; volume is marched only
    in front of the nearest solid, and the ground receives a volume
    shadow from the same light-transmittance march.
    """
    np = _require_numpy()
    started = _time.perf_counter()
    width, height = int(width), int(height)
    if width < 8 or height < 8 or width * height > 4_000_000:
        raise ValueError(f"width/height unreasonable: {width}x{height}")
    steps = int(_num(steps, "steps", lo=4, hi=512))
    shadow_steps = int(_num(shadow_steps, "shadow_steps", lo=0, hi=64))
    sun_dir = _norm(sun_dir, "sun_dir")
    sun = np.asarray(_v3(sun_color, "sun_color"))
    amb = np.asarray(_v3(ambient, "ambient"))
    top = np.asarray(_v3(background_top, "background_top"))
    bottom = np.asarray(_v3(background_bottom, "background_bottom"))

    grid = bake_field(field, resolution=bake_resolution) \
        if bake_resolution else field

    # Camera rays (Z up).
    forward = np.asarray(_norm(tuple(
        camera.look_at[a] - camera.position[a] for a in range(3)), "view"))
    right = np.cross(forward, np.asarray(camera.up))
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    tan_half = math.tan(math.radians(camera.fov_deg) / 2.0)
    aspect = width / height
    xs = (np.arange(width) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height) + 0.5) / height * 2.0
    gx, gy = np.meshgrid(xs * aspect * tan_half, ys * tan_half)
    dirs = (forward[None, None, :] + gx[:, :, None] * right[None, None, :]
            + gy[:, :, None] * true_up[None, None, :])
    dirs = dirs.reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    origin = np.asarray(camera.position, dtype=np.float64)
    n = len(dirs)

    # Background gradient + ground + occluders -> hit distance / colour.
    horizon = np.clip(dirs[:, 2] * 1.6 + 0.32, 0.0, 1.0)[:, None]
    hit_color = bottom[None, :] * (1.0 - horizon) + top[None, :] * horizon
    hit_dist = np.full(n, 1e9)
    ground_mask = np.zeros(n, dtype=bool)
    if ground_color is not None:
        gcol = np.asarray(_color(ground_color, "ground_color"))
        with np.errstate(divide="ignore", invalid="ignore"):
            t_ground = np.where(dirs[:, 2] < -1e-9,
                                -origin[2] / dirs[:, 2], np.inf)
        ground_mask = np.isfinite(t_ground) & (t_ground > 0)
        if ground_mask.any():
            pts = origin + dirs[ground_mask] * t_ground[ground_mask][:, None]
            shade = 0.35 + 0.65 * max(0.0, sun_dir[2])
            colors = np.tile(gcol * (amb + sun * shade), (ground_mask.sum(), 1))
            if ground_checker > 0:
                cell = (np.floor(pts[:, 0] / ground_checker)
                        + np.floor(pts[:, 1] / ground_checker)) % 2
                colors *= np.where(cell > 0, 1.18, 0.82)[:, None]
            # Volume shadow on the ground: march toward the sun.
            if shadow_steps > 0 and sun.any():
                ds = shadow_distance / shadow_steps
                optical = np.zeros(len(pts))
                for s in range(shadow_steps):
                    sample_pts = pts + np.asarray(sun_dir) * ((s + 0.5) * ds)
                    dens, _ = grid.sample(sample_pts)
                    eff = material.density * np.maximum(
                        dens - material.density_offset, 0.0) \
                        ** material.density_power
                    optical += eff * ds
                shadow = np.exp(-optical)[:, None]
                colors = gcol[None, :] * (amb[None, :]
                                          + sun[None, :] * shade * shadow)
                if ground_checker > 0:
                    colors *= np.where(cell > 0, 1.18, 0.82)[:, None]
            hit_color[ground_mask] = colors
            hit_dist[ground_mask] = t_ground[ground_mask]
    for occ in occluders:
        if isinstance(occ, Sphere):
            oc = origin - np.asarray(occ.center)
            b = dirs @ oc
            disc = b * b - (oc @ oc - occ.radius ** 2)
            valid = disc > 0
            t = np.where(valid, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            closer = valid & (t > 1e-6) & (t < hit_dist)
            if closer.any():
                pts = origin + dirs[closer] * t[closer][:, None]
                normals = (pts - np.asarray(occ.center)) / occ.radius
                lambert = np.clip(normals @ np.asarray(sun_dir), 0.0, 1.0)
                hit_color[closer] = np.asarray(occ.color)[None, :] * (
                    amb[None, :] + sun[None, :] * lambert[:, None])
                hit_dist[closer] = t[closer]
        elif isinstance(occ, Box):
            t_near, t_far = _ray_bounds(origin, dirs,
                                        (occ.min_corner, occ.max_corner))
            t = np.maximum(t_near, 0.0)
            closer = (t_far > t) & (t > 1e-6) & (t < hit_dist)
            if closer.any():
                pts = origin + dirs[closer] * t[closer][:, None]
                lo = np.asarray(occ.min_corner)
                hi = np.asarray(occ.max_corner)
                # Normal = axis whose face the hit point sits on.
                face_dist = np.minimum(np.abs(pts - lo), np.abs(pts - hi))
                axis = np.argmin(face_dist, axis=1)
                normals = np.zeros_like(pts)
                normals[np.arange(len(pts)), axis] = np.where(
                    np.abs(pts[np.arange(len(pts)), axis] - lo[axis])
                    < np.abs(pts[np.arange(len(pts)), axis] - hi[axis]),
                    -1.0, 1.0)
                lambert = np.clip(normals @ np.asarray(sun_dir), 0.0, 1.0)
                hit_color[closer] = np.asarray(occ.color)[None, :] * (
                    amb[None, :] + sun[None, :] * lambert[:, None])
                hit_dist[closer] = t[closer]
        else:
            raise ValueError(f"occluder must be Sphere/Box, got {type(occ)}")

    # Volume march over rays that cross the field bounds.
    trans = np.ones((n, 3))
    emission_aov = np.zeros((n, 3))
    scatter_aov = np.zeros((n, 3))
    depth_weight = np.zeros(n)
    depth_sum = np.zeros(n)
    t_enter, t_exit = _ray_bounds(origin, dirs, grid.bounds)
    t0 = np.maximum(t_enter, 0.0)
    t1 = np.minimum(t_exit, hit_dist)
    active = np.where(t1 > t0 + 1e-6)[0]
    cos_light = dirs @ np.asarray(sun_dir)
    phase_gain = 4.0 * math.pi * np.array(
        [material.phase(float(c)) for c in cos_light[active]]) \
        if len(active) else np.zeros(0)
    albedo = np.asarray(material.albedo())
    rng = np.random.default_rng(int(seed))
    jitter = rng.random(n)
    light_t = np.ones(len(active))
    if len(active):
        seg = (t1[active] - t0[active]) / steps
        cur_t = t0[active] + seg * jitter[active]
        cur_trans = np.ones((len(active), 3))
        for step_i in range(steps):
            if not len(active):
                break
            pts = origin[None, :] + dirs[active] * cur_t[:, None]
            density, temperature = grid.sample(pts)
            eff = material.density * np.maximum(
                density - material.density_offset, 0.0) \
                ** material.density_power
            sigma_s = eff[:, None] * np.asarray(material.color)[None, :]
            sigma_a = eff[:, None] * (
                1.0 - np.asarray(material.absorption_color))[None, :]
            sigma_t = sigma_s + sigma_a
            # Self-shadow: secondary march, refreshed every other step.
            if shadow_steps > 0 and sun.any() and step_i % 2 == 0:
                ds = shadow_distance / shadow_steps
                optical = np.zeros(len(active))
                for s in range(shadow_steps):
                    sample_pts = pts + np.asarray(sun_dir) * ((s + 0.5) * ds)
                    dens_s, _ = grid.sample(sample_pts)
                    eff_s = material.density * np.maximum(
                        dens_s - material.density_offset, 0.0) \
                        ** material.density_power
                    optical += eff_s * ds
                light_t = np.exp(-optical)
            emit = np.zeros((len(active), 3))
            if material.emission_strength > 0:
                emit += eff[:, None] * (
                    np.asarray(material.emission_color)
                    * material.emission_strength)[None, :]
            if material.blackbody_intensity > 0:
                hot = temperature > 700.0
                if hot.any():
                    temps = temperature[hot]
                    gate = np.clip((temps - 700.0) / 250.0, 0.0, 1.0)
                    gate = gate * gate * (3.0 - 2.0 * gate)
                    scale = material.blackbody_intensity * gate * np.minimum(
                        6.0, (temps / 1500.0) ** 4)
                    colors = np.array([blackbody_color(float(t))
                                       for t in temps])
                    emit[hot] += eff[hot][:, None] * colors * scale[:, None] \
                        * np.asarray(material.blackbody_tint)[None, :]
            scatter_src = sigma_s * (
                (amb * (1.0 + material.multiple_scattering * albedo))[None, :]
                + sun[None, :] * (phase_gain * light_t)[:, None])
            safe_t = np.maximum(sigma_t, 1e-12)
            seg_trans = np.exp(-sigma_t * seg[:, None])
            gain = cur_trans * (1.0 - seg_trans) / safe_t
            gain = np.where(sigma_t > 1e-12, gain, 0.0)
            scatter_aov[active] += gain * scatter_src
            emission_aov[active] += gain * emit
            before = cur_trans.mean(axis=1)
            cur_trans = cur_trans * seg_trans
            absorbed = before - cur_trans.mean(axis=1)
            depth_weight[active] += absorbed
            depth_sum[active] += absorbed * cur_t
            trans[active] = cur_trans
            cur_t = cur_t + seg
            keep = cur_trans.mean(axis=1) > 0.004
            if not keep.all():
                active = active[keep]
                seg, cur_t = seg[keep], cur_t[keep]
                cur_trans, phase_gain = cur_trans[keep], phase_gain[keep]
                light_t = light_t[keep]
    image = hit_color * trans + scatter_aov + emission_aov
    depth = np.where(depth_weight > 1e-9,
                     depth_sum / np.maximum(depth_weight, 1e-9),
                     np.minimum(hit_dist, 1e6))
    shape = (height, width)
    stats = {
        "width": width, "height": height, "steps": steps,
        "shadow_steps": shadow_steps,
        "mean_transmittance": float(trans.mean()),
        "mean_opacity": float(1.0 - trans.mean()),
        "max_emission": float(emission_aov.max()),
        "mean_emission": float(emission_aov.mean()),
        "mean_scattering": float(scatter_aov.mean()),
        "max_image": float(image.max()),
        "render_seconds": _time.perf_counter() - started,
    }
    return RenderResult(
        image=image.reshape(shape + (3,)),
        transmittance=trans.reshape(shape + (3,)),
        emission=emission_aov.reshape(shape + (3,)),
        scattering=scatter_aov.reshape(shape + (3,)),
        depth=depth.reshape(shape), stats=stats)
