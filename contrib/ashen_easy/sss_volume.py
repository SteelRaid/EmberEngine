"""Wave 9: SSS random walk + Principled Volume for Ashen (easy API).

Two Blender/Cycles features the earlier waves only approximated:

* ``materials.subsurface_scattering`` is wrap lighting -- it says so.
  Here :func:`random_walk_slab` / :func:`random_walk_sphere` run a real
  Monte-Carlo random walk (the Cycles "Random Walk" SSS method): photons
  refract in through a Fresnel boundary, take exponential free-path steps
  ``-ln(1-xi)/sigma_t``, scatter with a Henyey-Greenstein phase function,
  lose weight to absorption (implicit capture, ``weight *= sigma_s/sigma_t``),
  reflect internally off the boundary by Fresnel, and exit as reflectance
  or transmittance.  Per-channel ``sigma_s``/``sigma_a`` are derived from
  the artist controls (diffuse albedo + mean-free-path ``radius``) by
  inverting Jensen's dipole profile (disc integral = albedo,
  Fresnel trapping included), so red really does travel
  further than blue in skin/wax.  The analytic dipole profile
  (:func:`dipole_profile`) and Burley normalized profile
  (:func:`burley_profile`) are included for comparison / cheap shading.

* :class:`PrincipledVolume` is Blender's Principled Volume node as data:
  ``color``, ``density``, ``anisotropy``, ``absorption_color``,
  ``emission_strength``/``emission_color`` and
  ``blackbody_intensity``/``blackbody_tint``/``temperature``.
  Coefficients follow the Cycles mapping ``sigma_s = density * color``,
  ``sigma_a = density * (1 - absorption_color)`` (white absorption colour
  = no absorption, the Blender default).  :meth:`PrincipledVolume.
  march_homogeneous` is the exact analytic solution for a uniform segment;
  :meth:`PrincipledVolume.march_ray` quadratures a heterogeneous density
  callable (e.g. ``Volume.sample`` from ``volumes.py``) with HG phase
  in-scattering from a directional light.  Blackbody emission is a
  normalized Planckian-locus RGB (not physical watts), stated plainly.

Easy use::

    from sss_volume import skin_sss, random_walk_slab, principled_volume
    r = random_walk_slab(skin_sss(), thickness=0.02, samples=4000, seed=1)
    print(r.reflectance, r.transmittance, r.mean_exit_radius)
    cloud = principled_volume("cloud")
    print(cloud.march_homogeneous(2.0, background=(0.2, 0.4, 0.8)))

Deterministic for a fixed ``seed``.  Pure stdlib; no numpy needed.
Units: metres for geometry/radius, kelvin for temperature, linear RGB.
"""
from __future__ import annotations

import functools
import math
import random
from dataclasses import dataclass, field

__all__ = [
    "SSSParams", "RandomWalkResult", "random_walk_slab", "random_walk_sphere",
    "sss_coefficients", "dipole_profile", "burley_profile",
    "skin_sss", "wax_sss", "marble_sss", "jade_sss", "SSS_PRESETS",
    "PrincipledVolume", "VolumeMarchResult", "principled_volume",
    "VOLUME_PRESETS", "henyey_greenstein", "sample_hg_direction",
    "fresnel_dielectric", "blackbody_rgb",
]

# ------------------------------------------------------------------ helpers

def _v3(value, label):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be three numbers, got {value!r}") from None
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{label} must be three finite numbers, got {value!r}")
    return items


def _color(value, label):
    c = _v3(value, label)
    if any(v < 0.0 or v > 1.0 for v in c):
        raise ValueError(f"{label} channels must be in [0, 1], got {value!r}")
    return c


def _num(value, label, lo=None, hi=None):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if lo is not None and v < lo:
        raise ValueError(f"{label} must be >= {lo}, got {value!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{label} must be <= {hi}, got {value!r}")
    return v


def _norm(v, label="vector"):
    v = _v3(v, label)
    n = math.sqrt(sum(x * x for x in v))
    if n < 1e-12:
        raise ValueError(f"{label} must be non-zero, got {v!r}")
    return tuple(x / n for x in v)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


# ------------------------------------------------------------- phase / fresnel

def henyey_greenstein(cos_theta, anisotropy):
    """HG phase function p(cos) per steradian; integrates to 1 over sphere.

    ``anisotropy`` g in (-1, 1): >0 forward-scattering (clouds, skin),
    <0 back-scattering, 0 isotropic (p = 1/4pi).
    """
    g = _num(anisotropy, "anisotropy", lo=-0.999, hi=0.999)
    cos_theta = _num(cos_theta, "cos_theta", lo=-1.0, hi=1.0)
    denom = 1.0 + g * g - 2.0 * g * cos_theta
    return (1.0 - g * g) / (4.0 * math.pi * denom ** 1.5)


def sample_hg_direction(direction, anisotropy, rng):
    """Sample a scattered direction from the HG phase function."""
    g = _num(anisotropy, "anisotropy", lo=-0.999, hi=0.999)
    d = _norm(direction, "direction")
    xi = rng.random()
    if abs(g) < 1e-6:
        cos_t = 1.0 - 2.0 * xi
    else:
        s = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi)
        cos_t = (1.0 + g * g - s * s) / (2.0 * g)
    cos_t = max(-1.0, min(1.0, cos_t))
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * math.pi * rng.random()
    # Orthonormal basis around d.
    helper = (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)
    t = _norm((d[1] * helper[2] - d[2] * helper[1],
               d[2] * helper[0] - d[0] * helper[2],
               d[0] * helper[1] - d[1] * helper[0]), "tangent")
    b = (d[1] * t[2] - d[2] * t[1], d[2] * t[0] - d[0] * t[2],
         d[0] * t[1] - d[1] * t[0])
    return tuple(d[i] * cos_t + sin_t * (math.cos(phi) * t[i]
                                          + math.sin(phi) * b[i])
                 for i in range(3))


def fresnel_dielectric(cos_i, ior_from, ior_to):
    """Exact unpolarized Fresnel reflectance; 1.0 on total internal refl."""
    cos_i = _num(cos_i, "cos_i", lo=0.0, hi=1.0)
    eta = _num(ior_from, "ior_from", lo=1e-6) / _num(ior_to, "ior_to", lo=1e-6)
    sin2_t = eta * eta * (1.0 - cos_i * cos_i)
    if sin2_t >= 1.0:
        return 1.0
    cos_t = math.sqrt(1.0 - sin2_t)
    rs = (ior_from * cos_i - ior_to * cos_t) / (ior_from * cos_i + ior_to * cos_t)
    rp = (ior_to * cos_i - ior_from * cos_t) / (ior_to * cos_i + ior_from * cos_t)
    return 0.5 * (rs * rs + rp * rp)


def blackbody_rgb(temperature):
    """Normalized Planckian-locus RGB (linear, max channel = 1) for kelvin.

    Tanner Helland's fit in sRGB, linearized.  Colour only -- multiply by
    an intensity for emission strength; this is not physical radiance.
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
    srgb = tuple(max(0.0, min(255.0, v)) / 255.0 for v in (r, g, b))
    lin = tuple(c ** 2.2 for c in srgb)
    peak = max(lin) or 1.0
    return tuple(c / peak for c in lin)


# --------------------------------------------------------------------- SSS

@dataclass(frozen=True)
class SSSParams:
    """Artist SSS controls (Blender Principled subsurface, random walk).

    ``albedo`` is the diffuse colour the walk should reproduce on a thick
    slab; ``radius`` is the per-channel mean free path in metres at
    ``scale=1`` (red largest for skin/wax); ``ior`` the surface boundary;
    ``anisotropy`` the HG g of the internal scattering.
    """
    albedo: tuple = (0.85, 0.45, 0.35)
    radius: tuple = (0.012, 0.0045, 0.0025)
    scale: float = 1.0
    ior: float = 1.4
    anisotropy: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "albedo", _color(self.albedo, "albedo"))
        radius = _v3(self.radius, "radius")
        if any(r <= 0.0 for r in radius):
            raise ValueError(f"radius channels must be > 0, got {self.radius!r}")
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "scale", _num(self.scale, "scale", lo=1e-9))
        object.__setattr__(self, "ior", _num(self.ior, "ior", lo=1.0, hi=3.0))
        object.__setattr__(self, "anisotropy",
                           _num(self.anisotropy, "anisotropy", lo=-0.999, hi=0.999))

    def to_dict(self):
        return {"albedo": list(self.albedo), "radius": list(self.radius),
                "scale": self.scale, "ior": self.ior,
                "anisotropy": self.anisotropy}

    @classmethod
    def from_dict(cls, data):
        return cls(albedo=tuple(data["albedo"]), radius=tuple(data["radius"]),
                   scale=data.get("scale", 1.0), ior=data.get("ior", 1.4),
                   anisotropy=data.get("anisotropy", 0.0))


def _dipole_total(alpha_r, ior):
    """Disc integral of the dipole profile at unit sigma_t' (scale-free).

    This is the reflectance a thick slab actually returns, Fresnel
    trapping at the mismatched boundary included -- it sits well below
    the matched-boundary Jensen A(alpha') formula, which is why the
    inversion below targets this integral, not A(alpha').
    """
    if alpha_r <= 0.0:
        return 0.0
    eta = ior
    f_dr = -1.440 / eta ** 2 + 0.710 / eta + 0.668 + 0.0636 * eta
    a_factor = (1.0 + f_dr) / (1.0 - f_dr)
    sigma_tr = math.sqrt(3.0 * (1.0 - alpha_r))
    z_r, z_v = 1.0, 1.0 + 4.0 * a_factor / 3.0
    # Simpson on r = u/(1-u), u in [0, 1]: handles the long tail.
    n, total = 400, 0.0
    for i in range(n + 1):
        u = i / n
        if u >= 1.0:
            continue
        r = u / (1.0 - u)
        d_r = math.sqrt(r * r + z_r * z_r)
        d_v = math.sqrt(r * r + z_v * z_v)
        rd = alpha_r / (4.0 * math.pi) * (
            z_r * (sigma_tr + 1.0 / d_r) * math.exp(-sigma_tr * d_r) / d_r ** 2
            + z_v * (sigma_tr + 1.0 / d_v) * math.exp(-sigma_tr * d_v) / d_v ** 2)
        w = 1.0 if i in (0, n) else (4.0 if i % 2 else 2.0)
        total += w * 2.0 * math.pi * r * rd / (1.0 - u) ** 2
    return total / (3.0 * n)


@functools.lru_cache(maxsize=256)
def _reduced_albedo(albedo, ior=1.4):
    """alpha' whose dipole disc integral equals ``albedo`` (bisection)."""
    if albedo <= 0.0:
        return 0.0
    if albedo >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _dipole_total(mid, ior) < albedo:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@functools.lru_cache(maxsize=256)
def sss_coefficients(params):
    """Per-channel (sigma_s, sigma_a, sigma_t) in 1/metres for the walk.

    Mean free path ``l = radius * scale`` gives reduced extinction
    ``sigma_t' = 1/l``; reduced albedo from the dipole inversion splits it
    into ``sigma_s'``/``sigma_a``; similarity relation un-reduces
    scattering: ``sigma_s = sigma_s' / (1 - g)``.
    """
    if not isinstance(params, SSSParams):
        raise ValueError(f"params must be SSSParams, got {type(params).__name__}")
    sigma_s, sigma_a, sigma_t = [], [], []
    for c in range(3):
        alpha_r = _reduced_albedo(params.albedo[c], params.ior)
        sigma_t_r = 1.0 / (params.radius[c] * params.scale)
        s = alpha_r * sigma_t_r / (1.0 - params.anisotropy)
        a = (1.0 - alpha_r) * sigma_t_r
        sigma_s.append(s)
        sigma_a.append(a)
        sigma_t.append(s + a)
    return tuple(sigma_s), tuple(sigma_a), tuple(sigma_t)


def dipole_profile(r, params):
    """Jensen dipole diffusion profile Rd(r) per channel (1/m^2).

    Integrates (over the disc, 2*pi*r*Rd dr) to roughly the albedo for a
    semi-infinite medium -- the analytic yardstick for the random walk's
    exit-radius distribution.
    """
    r = _num(r, "r", lo=0.0)
    sigma_s, sigma_a, _ = sss_coefficients(params)
    eta = params.ior
    f_dr = -1.440 / eta ** 2 + 0.710 / eta + 0.668 + 0.0636 * eta
    a_factor = (1.0 + f_dr) / (1.0 - f_dr)
    out = []
    for c in range(3):
        sigma_s_r = sigma_s[c] * (1.0 - params.anisotropy)
        sigma_t_r = sigma_s_r + sigma_a[c]
        alpha_r = sigma_s_r / sigma_t_r if sigma_t_r > 0 else 0.0
        diffusion = 1.0 / (3.0 * sigma_t_r)
        sigma_tr = math.sqrt(3.0 * sigma_a[c] * sigma_t_r)
        z_r = 1.0 / sigma_t_r
        z_v = z_r + 4.0 * a_factor * diffusion
        d_r = math.sqrt(r * r + z_r * z_r)
        d_v = math.sqrt(r * r + z_v * z_v)
        out.append(alpha_r / (4.0 * math.pi) * (
            z_r * (sigma_tr + 1.0 / d_r) * math.exp(-sigma_tr * d_r) / d_r ** 2
            + z_v * (sigma_tr + 1.0 / d_v) * math.exp(-sigma_tr * d_v) / d_v ** 2))
    return tuple(out)


def burley_profile(r, params):
    """Burley normalized diffusion profile per channel (1/m^2).

    ``R(r) = (exp(-r/d) + exp(-r/(3d))) / (8*pi*d*r)`` with
    ``d = radius*scale``; integrates to exactly 1 over the disc, so scale
    by albedo for reflectance.  Singular at r=0 (returns inf there, as
    the formula does -- clamp r when shading).
    """
    r = _num(r, "r", lo=0.0)
    if r == 0.0:
        return (math.inf, math.inf, math.inf)
    out = []
    for c in range(3):
        d = params.radius[c] * params.scale
        out.append((math.exp(-r / d) + math.exp(-r / (3.0 * d)))
                   / (8.0 * math.pi * d * r))
    return tuple(out)


@dataclass(frozen=True)
class RandomWalkResult:
    reflectance: tuple       # RGB fraction exiting the entry side
    transmittance: tuple     # RGB fraction exiting the far side
    absorbed: tuple          # RGB: 1 - R - T (incl. roulette/unresolved)
    mean_exit_radius: tuple  # RGB metres, lateral spread of reflected exits
    mean_bounces: float
    mean_path_length: float  # metres inside the medium
    unresolved: float        # weight fraction killed by bounce cap (want ~0)
    samples: int             # walks per channel
    geometry: str
    exit_points: tuple = field(default=(), repr=False)  # (x, y, channel, w)

    def to_dict(self):
        return {"reflectance": list(self.reflectance),
                "transmittance": list(self.transmittance),
                "absorbed": list(self.absorbed),
                "mean_exit_radius": list(self.mean_exit_radius),
                "mean_bounces": self.mean_bounces,
                "mean_path_length": self.mean_path_length,
                "unresolved": self.unresolved, "samples": self.samples,
                "geometry": self.geometry}


def _walk(params, geometry, size, samples, seed, max_bounces, collect):
    sigma_s, sigma_a, sigma_t = sss_coefficients(params)
    rng = random.Random(seed)
    refl, trans, radius_sum, radius_w = [0.0] * 3, [0.0] * 3, [0.0] * 3, [0.0] * 3
    bounces = path = unresolved = 0.0
    exits = []
    entry_f = fresnel_dielectric(1.0, 1.0, params.ior)  # normal incidence
    for c in range(3):
        albedo_c = sigma_s[c] / sigma_t[c] if sigma_t[c] > 0 else 0.0
        for _ in range(samples):
            # Entry Fresnel reflection never enters: counts as reflectance.
            refl[c] += entry_f
            weight = 1.0 - entry_f
            if geometry == "slab":
                pos = [0.0, 0.0, 0.0]
            else:
                pos = [0.0, 0.0, -size]
            direction = (0.0, 0.0, 1.0)
            for _bounce in range(max_bounces):
                step = -math.log(1.0 - rng.random()) / sigma_t[c]
                # Distance to the boundary along direction.
                if geometry == "slab":
                    if abs(direction[2]) < 1e-12:
                        t_bound = math.inf
                    elif direction[2] > 0:
                        t_bound = (size - pos[2]) / direction[2]
                    else:
                        t_bound = -pos[2] / direction[2]
                else:
                    b = _dot(pos, direction)
                    disc = b * b - (_dot(pos, pos) - size * size)
                    t_bound = -b + math.sqrt(max(disc, 0.0))
                if step < t_bound:
                    for i in range(3):
                        pos[i] += direction[i] * step
                    path += step
                    weight *= albedo_c          # implicit capture
                    bounces += 1
                    if weight < 0.05:           # Russian roulette
                        if rng.random() < 0.1:
                            weight /= 0.1
                        else:
                            weight = 0.0
                            break
                    direction = sample_hg_direction(
                        direction, params.anisotropy, rng)
                    continue
                # Reach the boundary: Fresnel reflect back in, or exit.
                path += t_bound
                for i in range(3):
                    pos[i] += direction[i] * t_bound
                if geometry == "slab":
                    normal = (0.0, 0.0, 1.0 if direction[2] > 0 else -1.0)
                else:
                    normal = _norm(pos, "exit normal")
                cos_i = abs(_dot(direction, normal))
                if rng.random() < fresnel_dielectric(cos_i, params.ior, 1.0):
                    direction = tuple(direction[i] - 2.0 * _dot(direction, normal)
                                      * normal[i] for i in range(3))
                    # Nudge inside so the next boundary distance is > 0.
                    for i in range(3):
                        pos[i] -= normal[i] * 1e-9
                    continue
                lateral = math.hypot(pos[0], pos[1])
                far_side = (pos[2] >= size - 1e-9) if geometry == "slab" \
                    else (pos[2] > 0.0)
                if far_side:
                    trans[c] += weight
                else:
                    refl[c] += weight
                    radius_sum[c] += weight * lateral
                    radius_w[c] += weight
                if collect and len(exits) < 6000:
                    exits.append((pos[0], pos[1], c, weight))
                weight = 0.0
                break
            else:
                unresolved += weight
            if weight > 0.0 and _bounce >= max_bounces - 1:
                pass  # counted in unresolved via for/else when loop exhausts
    n = float(samples)
    reflectance = tuple(v / n for v in refl)
    transmittance = tuple(v / n for v in trans)
    return RandomWalkResult(
        reflectance=reflectance, transmittance=transmittance,
        absorbed=tuple(1.0 - reflectance[c] - transmittance[c] for c in range(3)),
        mean_exit_radius=tuple(radius_sum[c] / radius_w[c] if radius_w[c] > 0
                               else 0.0 for c in range(3)),
        mean_bounces=bounces / (3.0 * n), mean_path_length=path / (3.0 * n),
        unresolved=unresolved / (3.0 * n), samples=samples,
        geometry=geometry, exit_points=tuple(exits))


def random_walk_slab(params, thickness=0.02, samples=4000, seed=1,
                     max_bounces=1000, collect_exits=False):
    """Random-walk SSS through a slab of ``thickness`` metres.

    Normal-incidence entry at the origin; reflectance exits the entry
    face, transmittance the far face.  Thin slab + backlight = the wax /
    ear glow; thick slab reflectance approaches ``params.albedo``.
    """
    thickness = _num(thickness, "thickness", lo=1e-9)
    samples = int(_num(samples, "samples", lo=1))
    return _walk(params, "slab", thickness, samples, seed,
                 int(_num(max_bounces, "max_bounces", lo=1)), collect_exits)


def random_walk_sphere(params, radius=0.05, samples=4000, seed=1,
                       max_bounces=1000, collect_exits=False):
    """Random-walk SSS in a sphere (entry at the south pole, heading +Z).

    Reflectance exits the entry hemisphere, transmittance the far one --
    the marble / jade / wax-ball case.
    """
    radius = _num(radius, "radius", lo=1e-9)
    samples = int(_num(samples, "samples", lo=1))
    return _walk(params, "sphere", radius, samples, seed,
                 int(_num(max_bounces, "max_bounces", lo=1)), collect_exits)


def skin_sss():
    return SSSParams(albedo=(0.80, 0.45, 0.35), radius=(0.0012, 0.00045, 0.00025),
                     ior=1.4, anisotropy=0.0)


def wax_sss():
    return SSSParams(albedo=(0.95, 0.75, 0.45), radius=(0.004, 0.002, 0.001),
                     ior=1.45, anisotropy=0.0)


def marble_sss():
    return SSSParams(albedo=(0.90, 0.90, 0.88), radius=(0.0025, 0.0025, 0.0025),
                     ior=1.5, anisotropy=0.0)


def jade_sss():
    return SSSParams(albedo=(0.25, 0.65, 0.40), radius=(0.0008, 0.0018, 0.0011),
                     ior=1.55, anisotropy=0.0)


SSS_PRESETS = {"skin": skin_sss, "wax": wax_sss, "marble": marble_sss,
               "jade": jade_sss}


# ---------------------------------------------------------- Principled Volume

@dataclass(frozen=True)
class VolumeMarchResult:
    color: tuple          # composited linear RGB (background included)
    transmittance: tuple  # RGB fraction of background light surviving
    opacity: float        # 1 - mean transmittance
    distance: float

    def to_dict(self):
        return {"color": list(self.color),
                "transmittance": list(self.transmittance),
                "opacity": self.opacity, "distance": self.distance}


@dataclass(frozen=True)
class PrincipledVolume:
    """Blender Principled Volume node as validated data (linear RGB)."""
    color: tuple = (1.0, 1.0, 1.0)
    density: float = 1.0
    anisotropy: float = 0.0
    absorption_color: tuple = (1.0, 1.0, 1.0)
    emission_strength: float = 0.0
    emission_color: tuple = (0.0, 0.0, 0.0)
    blackbody_intensity: float = 0.0
    blackbody_tint: tuple = (1.0, 1.0, 1.0)
    temperature: float = 1000.0

    def __post_init__(self):
        for name in ("color", "absorption_color", "emission_color",
                     "blackbody_tint"):
            object.__setattr__(self, name, _color(getattr(self, name), name))
        object.__setattr__(self, "density", _num(self.density, "density", lo=0.0))
        object.__setattr__(self, "anisotropy",
                           _num(self.anisotropy, "anisotropy", lo=-0.999, hi=0.999))
        object.__setattr__(self, "emission_strength",
                           _num(self.emission_strength, "emission_strength", lo=0.0))
        object.__setattr__(self, "blackbody_intensity",
                           _num(self.blackbody_intensity, "blackbody_intensity", lo=0.0))
        object.__setattr__(self, "temperature",
                           _num(self.temperature, "temperature", lo=100.0, hi=40000.0))

    # -- coefficients -------------------------------------------------------
    def coefficients(self, density_scale=1.0):
        """(sigma_s, sigma_a, sigma_t) RGB in 1/metres at a density scale."""
        d = self.density * _num(density_scale, "density_scale", lo=0.0)
        sigma_s = tuple(d * self.color[c] for c in range(3))
        sigma_a = tuple(d * (1.0 - self.absorption_color[c]) for c in range(3))
        return sigma_s, sigma_a, tuple(sigma_s[c] + sigma_a[c] for c in range(3))

    def albedo(self):
        sigma_s, _, sigma_t = self.coefficients()
        return tuple(sigma_s[c] / sigma_t[c] if sigma_t[c] > 0 else 0.0
                     for c in range(3))

    def emission(self, density_scale=1.0):
        """Emitted radiance RGB per metre (emission + blackbody terms)."""
        d = self.density * _num(density_scale, "density_scale", lo=0.0)
        bb = blackbody_rgb(self.temperature)
        return tuple(d * (self.emission_color[c] * self.emission_strength
                          + bb[c] * self.blackbody_tint[c]
                          * self.blackbody_intensity) for c in range(3))

    def transmittance(self, distance, density_scale=1.0):
        """Beer-Lambert RGB transmittance over a uniform segment."""
        distance = _num(distance, "distance", lo=0.0)
        _, _, sigma_t = self.coefficients(density_scale)
        return tuple(math.exp(-sigma_t[c] * distance) for c in range(3))

    def phase(self, cos_theta):
        return henyey_greenstein(cos_theta, self.anisotropy)

    # -- marching -----------------------------------------------------------
    def march_homogeneous(self, distance, background=(0.0, 0.0, 0.0),
                          ambient=(0.0, 0.0, 0.0), light_color=(0.0, 0.0, 0.0),
                          cos_light=0.0):
        """Exact uniform-segment solution, composited over ``background``.

        Source per channel ``S = sigma_s*(ambient + light*4pi*p(cos)) +
        emission``; result ``bg*T + S/sigma_t * (1 - T)`` (the 4pi makes
        isotropic phase reproduce ``light_color`` as in-scattered radiance
        scale).  Zero density returns the background untouched.
        """
        distance = _num(distance, "distance", lo=0.0)
        bg, amb, light = (_v3(background, "background"), _v3(ambient, "ambient"),
                          _v3(light_color, "light_color"))
        sigma_s, _, sigma_t = self.coefficients()
        emit = self.emission()
        phase_gain = 4.0 * math.pi * self.phase(cos_light)
        trans = self.transmittance(distance)
        color = []
        for c in range(3):
            source = sigma_s[c] * (amb[c] + light[c] * phase_gain) + emit[c]
            inscatter = (source / sigma_t[c] * (1.0 - trans[c])
                         if sigma_t[c] > 0 else source * distance)
            color.append(bg[c] * trans[c] + inscatter)
        return VolumeMarchResult(
            color=tuple(color), transmittance=trans,
            opacity=1.0 - sum(trans) / 3.0, distance=distance)

    def march_ray(self, origin, direction, distance, density_at=None,
                  background=(0.0, 0.0, 0.0), ambient=(0.0, 0.0, 0.0),
                  light_dir=None, light_color=(0.0, 0.0, 0.0),
                  shadow_at=None, steps=64):
        """Quadrature march through heterogeneous density.

        ``density_at(pos)`` returns a density multiplier (1 = node density;
        pass ``lambda p: vol.sample(p)`` for a ``volumes.Volume`` field).
        ``shadow_at(pos)`` optionally returns 0..1 light visibility.
        Front-to-back compositing; agrees with :meth:`march_homogeneous`
        when ``density_at`` is constant 1.
        """
        origin = _v3(origin, "origin")
        direction = _norm(direction, "direction")
        distance = _num(distance, "distance", lo=0.0)
        steps = int(_num(steps, "steps", lo=1, hi=100000))
        bg, amb, light = (_v3(background, "background"), _v3(ambient, "ambient"),
                          _v3(light_color, "light_color"))
        if light_dir is not None:
            # cos between view ray and direction *toward* the light: HG is
            # evaluated on the scattering angle between incoming light
            # direction (-light_dir) and outgoing (-direction)... using
            # dot(direction, light_dir) gives forward peak looking at light.
            cos_light = _dot(direction, _norm(light_dir, "light_dir"))
        else:
            cos_light = 0.0
        phase_gain = 4.0 * math.pi * self.phase(cos_light)
        step = distance / steps if steps else 0.0
        trans = [1.0, 1.0, 1.0]
        color = [0.0, 0.0, 0.0]
        for i in range(steps):
            t = (i + 0.5) * step
            pos = tuple(origin[a] + direction[a] * t for a in range(3))
            scale = 1.0 if density_at is None else max(0.0, float(density_at(pos)))
            if scale <= 0.0 or self.density == 0.0:
                continue
            sigma_s, _, sigma_t = self.coefficients(scale)
            emit = self.emission(scale)
            shadow = 1.0 if shadow_at is None else max(
                0.0, min(1.0, float(shadow_at(pos))))
            for c in range(3):
                if sigma_t[c] <= 0:
                    continue
                seg_t = math.exp(-sigma_t[c] * step)
                source = (sigma_s[c] * (amb[c] + light[c] * phase_gain * shadow)
                          + emit[c])
                color[c] += trans[c] * source / sigma_t[c] * (1.0 - seg_t)
                trans[c] *= seg_t
        for c in range(3):
            color[c] += bg[c] * trans[c]
        return VolumeMarchResult(
            color=tuple(color), transmittance=tuple(trans),
            opacity=1.0 - sum(trans) / 3.0, distance=distance)

    def to_dict(self):
        return {"color": list(self.color), "density": self.density,
                "anisotropy": self.anisotropy,
                "absorption_color": list(self.absorption_color),
                "emission_strength": self.emission_strength,
                "emission_color": list(self.emission_color),
                "blackbody_intensity": self.blackbody_intensity,
                "blackbody_tint": list(self.blackbody_tint),
                "temperature": self.temperature}

    @classmethod
    def from_dict(cls, data):
        kw = dict(data)
        for name in ("color", "absorption_color", "emission_color",
                     "blackbody_tint"):
            if name in kw:
                kw[name] = tuple(kw[name])
        return cls(**kw)


def _cloud():
    return PrincipledVolume(color=(1.0, 1.0, 1.0), density=1.2, anisotropy=0.6)


def _fog_volume():
    return PrincipledVolume(color=(0.9, 0.93, 1.0), density=0.08, anisotropy=0.3)


def _smoke_volume():
    return PrincipledVolume(color=(0.35, 0.35, 0.37), density=0.8,
                            anisotropy=0.2, absorption_color=(0.55, 0.55, 0.55))


def _fire_volume():
    return PrincipledVolume(color=(0.2, 0.15, 0.12), density=0.6,
                            anisotropy=0.0, absorption_color=(0.4, 0.3, 0.25),
                            emission_strength=0.5,
                            emission_color=(1.0, 0.35, 0.05),
                            blackbody_intensity=2.0, temperature=1800.0)


def _milk_volume():
    # Dense, near-white, strongly forward: SSS-in-a-glass look.
    return PrincipledVolume(color=(0.98, 0.95, 0.90), density=6.0,
                            anisotropy=0.7, absorption_color=(0.98, 0.92, 0.85))


VOLUME_PRESETS = {"cloud": _cloud, "fog": _fog_volume, "smoke": _smoke_volume,
                  "fire": _fire_volume, "milk": _milk_volume}


def principled_volume(preset="cloud", **overrides):
    """One-liner: ``principled_volume("fire", density=1.0)``."""
    if preset not in VOLUME_PRESETS:
        raise ValueError(f"unknown volume preset {preset!r}; "
                         f"choose from {sorted(VOLUME_PRESETS)}")
    data = VOLUME_PRESETS[preset]().to_dict()
    data.update(overrides)
    return PrincipledVolume.from_dict(data)
