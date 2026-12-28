"""Advanced hair BSDF + curve-strand shading/rendering for Ashen.

Marschner (2003) / Chiang et al. (2016) style fibre scattering -- the
model behind Blender Cycles' Principled Hair BSDF -- as an easy API::

    from hair_bsdf import hair_material, shade_hair, hair_lobes

    brown = hair_material("brown")            # or melanin=0.55, redness=0.2
    rgb = shade_hair(brown, tangent=(0, 0, -1),
                     view=(0, -1, 0.3), light_dir=(-0.5, -0.6, 0.8))
    lobes = hair_lobes(brown, tangent, view, light_dir)
    # {'R': (..), 'TT': (..), 'TRT': (..), 'residual': (..),
    #  'multiple_scattering': (..), 'total': (..)}

    # Shade + render real curve strands (soft_hair guides/children,
    # Bezier curls, or any list of point lists):
    from hair_bsdf import cap_strands, render_curves
    strands = cap_strands(guides=70, children_per_guide=4)

    # Groom modifiers (Blender clump/frizz/kink) + per-strand melanin
    # variation, applied to any strand list before shading/rendering:
    from hair_bsdf import apply_groom_modifiers
    strands = apply_groom_modifiers(strands, clump=0.55, frizz=0.02,
                                     kink=0.03, kink_type="curl", seed=1)
    varied = hair_material("brown", melanin_variation=0.6)  # per strand
    img = render_curves(strands, brown, width=640, height=360,
                        light_dir=(-0.5, -0.6, 0.8),
                        scalp=((0, 0, 1.6), 0.55, "#c89878"))
    img.save_png("hair.png"); print(img.stats())

The three physical lobes, per fibre tangent ``T`` (root -> tip):

* ``R``   reflection off the cuticle surface.  Narrow longitudinal
  highlight cone (theta_h ~ -2*cuticle), azimuthal peak on the light
  side (phi ~ 0), untinted Fresnel -- the white-ish shine band.
* ``TT``  transmission straight through the fibre (refract in, refract
  out).  Azimuthal peak opposite the light (phi ~ pi): the coloured
  glow you see backlit.  Attenuated by melanin absorption.
* ``TRT`` transmit, reflect internally, transmit: the secondary
  coloured glint, shifted furthest longitudinally (theta_h ~ 4*cuticle)
  and peaking at a caustic azimuth.  Absorption applied twice.
* ``residual`` higher-order paths, folded into one weak broad lobe,
  plus an optional ``multiple_scattering`` term (light bouncing
  between fibres in a groom, Chiang's approximation spirit).

Longitudinal scattering ``M_p`` is Chiang's Gaussian in
``theta_h = (theta_i + theta_o)/2`` with per-lobe roughness
(R: beta, TT: beta/2, TRT: 2*beta) and cuticle shifts
(-2a, +a, +4a).  Azimuthal ``N_p`` is an analytic Gaussian around each
lobe's peak azimuth whose width follows ``radial_roughness`` (the full
model integrates over the fibre cross-section offset h; this closed
form keeps the peaks, widths and energy behaviour and is exactly
reciprocal, which the tests pin down).  Absorption comes from melanin
(eumelanin/pheomelanin coefficients, Chiang) or, for dyed hair, from a
direct ``color=``.  Stdlib only; soft_hair/curves imported lazily.
"""
from __future__ import annotations

import math
import random
import struct
import zlib
from dataclasses import dataclass, replace

__all__ = [
    "HairBSDFError", "HairParams", "hair_material", "list_hair_materials",
    "hair_lobes", "shade_hair", "sample_hair", "absorption",
    "strand_hair_params", "varied_hair_params",
    "shade_strand", "shade_strands", "cap_strands", "curl_strands",
    "clump_strands", "frizz_strands", "kink_strands",
    "apply_groom_modifiers", "groom_stats",
    "render_curves", "HairImage", "cheat_sheet",
]


class HairBSDFError(ValueError):
    """A mistake with the fix written into the message."""


# ---------------------------------------------------------------- helpers
def _num(value, name, lo=None, hi=None):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise HairBSDFError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise HairBSDFError(f"{name} must be finite, got {value!r}")
    if lo is not None and value < lo:
        raise HairBSDFError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise HairBSDFError(f"{name} must be <= {hi}, got {value}")
    return value


def _vec(value, name="vector"):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise HairBSDFError(f"{name} must be three numbers, got {value!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise HairBSDFError(f"{name} must be finite, got {value!r}")
    return (x, y, z)


def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)


def _unit(a, name="direction"):
    n = math.sqrt(_dot(a, a))
    if n < 1e-12:
        raise HairBSDFError(f"{name} must be non-zero, got {a!r}")
    return _mul(a, 1.0 / n)


def _clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x


def _hex_linear(color):
    if not isinstance(color, str):
        raise HairBSDFError(f"color must be '#rrggbb', got {color!r}")
    text = color.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(c * 2 for c in text)
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise HairBSDFError(f"color must be '#rrggbb', got {color!r}")
    return tuple((int(text[i:i + 2], 16) / 255.0) ** 2.2 for i in (0, 2, 4))


# ---------------------------------------------------------------- params
# Chiang et al. absorption coefficients (per unit melanin concentration).
_EUMELANIN = (0.419, 0.697, 1.370)     # brown/black pigment: eats blue
_PHEOMELANIN = (0.187, 0.400, 1.050)   # red pigment: eats blue+green


@dataclass(frozen=True)
class HairParams:
    """Principled-hair parameters (Blender/Cycles names where possible).

    Either physical pigment (``melanin`` 0..1 concentration,
    ``redness`` 0..1 pheomelanin fraction) or a direct dye ``color``
    ('#rrggbb', overrides pigment).  ``roughness`` is longitudinal
    (highlight cone width), ``radial_roughness`` azimuthal spread,
    ``cuticle_angle_deg`` the scale tilt that shifts the lobes apart,
    ``ior`` the fibre index (~1.55), ``multiple_scattering`` the
    inter-fibre bounce fill (0 = single-fibre only).
    ``melanin_variation`` (0..1) spreads pigment per strand when a
    whole groom is shaded/rendered (Blender Random Color spirit;
    ``shade_hair`` on one fibre is unchanged), seeded by
    ``variation_seed`` -- see ``varied_hair_params``."""
    name: str = "hair"
    melanin: float = 0.5
    redness: float = 0.15
    color: str = None
    roughness: float = 0.3
    radial_roughness: float = 0.3
    cuticle_angle_deg: float = 3.0
    ior: float = 1.55
    multiple_scattering: float = 0.45
    melanin_variation: float = 0.0
    variation_seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, "melanin", _num(self.melanin, "melanin", 0, 1))
        object.__setattr__(self, "redness", _num(self.redness, "redness", 0, 1))
        object.__setattr__(self, "roughness",
                           _num(self.roughness, "roughness", 0.01, 1))
        object.__setattr__(self, "radial_roughness",
                           _num(self.radial_roughness, "radial_roughness",
                                0.01, 1))
        object.__setattr__(self, "cuticle_angle_deg",
                           _num(self.cuticle_angle_deg, "cuticle_angle_deg",
                                -10, 10))
        object.__setattr__(self, "ior", _num(self.ior, "ior", 1.0, 3.0))
        object.__setattr__(self, "multiple_scattering",
                           _num(self.multiple_scattering,
                                "multiple_scattering", 0, 1))
        object.__setattr__(self, "melanin_variation",
                           _num(self.melanin_variation,
                                "melanin_variation", 0, 1))
        if isinstance(self.variation_seed, bool) or \
                not isinstance(self.variation_seed, int):
            raise HairBSDFError(
                f"variation_seed must be an integer, "
                f"got {self.variation_seed!r}")
        if self.color is not None:
            _hex_linear(self.color)  # validate

    def replace(self, **changes):
        unknown = set(changes) - set(self.__dataclass_fields__)
        if unknown:
            raise HairBSDFError(
                f"unknown hair field(s): {', '.join(sorted(unknown))}; "
                f"fields: {', '.join(self.__dataclass_fields__)}")
        return replace(self, **changes)

    def as_dict(self):
        return {f: getattr(self, f) for f in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data):
        return cls(**dict(data))


_PRESETS = {
    "black":    dict(melanin=0.95, redness=0.05, roughness=0.28),
    "brown":    dict(melanin=0.55, redness=0.18, roughness=0.30),
    "chestnut": dict(melanin=0.42, redness=0.45, roughness=0.30),
    "blonde":   dict(melanin=0.14, redness=0.25, roughness=0.34),
    "platinum": dict(melanin=0.035, redness=0.10, roughness=0.38),
    "red":      dict(melanin=0.30, redness=0.95, roughness=0.32),
    "grey":     dict(melanin=0.10, redness=0.05, roughness=0.45,
                     radial_roughness=0.45),
    "white":    dict(melanin=0.012, redness=0.0, roughness=0.42),
    "blue_dyed": dict(color="#2456c8", roughness=0.26),
    "pink_dyed": dict(color="#e86aa8", roughness=0.28),
}
_ALIASES = {"dark_brown": "brown", "ginger": "red", "gray": "grey",
            "silver": "grey", "bleached": "platinum", "blue": "blue_dyed",
            "pink": "pink_dyed"}


def list_hair_materials():
    return sorted(_PRESETS)


def hair_material(name="brown", **overrides):
    """Preset hair: black/brown/chestnut/blonde/platinum/red/grey/white/
    blue_dyed/pink_dyed.  Overrides replace any HairParams field, e.g.
    ``hair_material("blonde", roughness=0.15)`` for a sharp shine band."""
    if not isinstance(name, str) or not name.strip():
        raise HairBSDFError(f"hair material name must be text, got {name!r}")
    key = "_".join(name.strip().lower().replace("-", " ").split())
    key = _ALIASES.get(key, key)
    if key not in _PRESETS:
        raise HairBSDFError(
            f"unknown hair material {name!r}. Available: "
            f"{', '.join(list_hair_materials())}")
    params = HairParams(name=key, **_PRESETS[key])
    return params.replace(**overrides) if overrides else params


def absorption(params):
    """Absorption coefficient sigma_a (linear RGB, per fibre diameter).

    Melanin mode: Chiang eumelanin/pheomelanin mix.  Colour mode:
    sigma_a chosen so one pass through the fibre returns ~the dye
    colour (sigma_a = -ln(colour)/2, two crossings in TRT)."""
    if params.color is not None:
        return tuple(-0.5 * math.log(max(c, 1e-4))
                     for c in _hex_linear(params.color))
    eu = params.melanin * (1.0 - params.redness)
    ph = params.melanin * params.redness
    return tuple(eu * _EUMELANIN[c] + ph * _PHEOMELANIN[c] for c in range(3))


def strand_hair_params(params, index, seed=None):
    """The per-strand variant of ``params`` for strand ``index``.

    Melanin is scaled log-normally (median preserved):
    ``(melanin + 0.04) * exp(0.55 * variation * g) - 0.04`` with
    ``g`` a seeded, clamped Gaussian -- so variation=0.6 on brown
    (0.55) mostly lands in ~0.38..0.78, platinum still varies a
    little in absolute terms, and black can only lighten.  Dyed
    hair (``color=``) varies dye strength instead: the linear colour
    is raised to the same scale power (darker when g > 0).
    Deterministic in (seed, index); the result has
    ``melanin_variation=0`` so it never re-varies."""
    if not isinstance(params, HairParams):
        params = HairParams.from_dict(params)
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise HairBSDFError(f"strand index must be an integer >= 0, "
                            f"got {index!r}")
    if seed is None:
        seed = params.variation_seed
    if params.melanin_variation <= 0:
        return params
    rng = random.Random(f"ashen-hair:{seed}:{index}")
    g = _clamp(rng.gauss(0.0, 1.0), -2.5, 2.5)
    scale = math.exp(0.55 * params.melanin_variation * g)
    if params.color is not None:
        linear = _hex_linear(params.color)
        varied = tuple(_clamp(c ** scale, 0.0, 1.0) for c in linear)
        color = "#" + "".join(
            f"{round(255 * _clamp(c, 0, 1) ** (1 / 2.2)):02x}"
            for c in varied)
        return params.replace(color=color, melanin_variation=0.0)
    melanin = _clamp((params.melanin + 0.04) * scale - 0.04, 0.0, 1.0)
    return params.replace(melanin=melanin, melanin_variation=0.0)


def varied_hair_params(params, count, seed=None):
    """``count`` per-strand variants of ``params`` (see
    ``strand_hair_params``); all identical when variation is 0."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise HairBSDFError(f"count must be an integer >= 0, got {count!r}")
    return [strand_hair_params(params, i, seed) for i in range(count)]


# ---------------------------------------------------------------- BSDF
def _longitudinal(theta_h, alpha, beta):
    """Chiang M_p: Gaussian in theta_h, variance from lobe roughness."""
    v = (0.726 * beta + 0.812 * beta * beta + 3.7 * beta ** 20) ** 2
    v = max(v, 1e-6)
    d = theta_h - alpha
    return math.exp(-d * d / (2.0 * v)) / math.sqrt(2.0 * math.pi * v)


def _azimuthal(phi, centre, sigma):
    """Gaussian N_p around a peak azimuth (wrapped), peak-normalised
    to 1/(2pi) scale so lobe products stay energy-plausible."""
    d = abs((phi - centre + math.pi) % (2.0 * math.pi) - math.pi)
    return math.exp(-d * d / (2.0 * sigma * sigma)) \
        / (math.sqrt(2.0 * math.pi) * sigma) * 0.5


def _fresnel(cos_theta, eta):
    """Dielectric Fresnel (unpolarised), cos_theta vs surface normal."""
    cos_theta = _clamp(cos_theta, 0.0, 1.0)
    sin2_t = (1.0 - cos_theta * cos_theta) / (eta * eta)
    if sin2_t >= 1.0:
        return 1.0
    cos_t = math.sqrt(1.0 - sin2_t)
    rs = (cos_theta - eta * cos_t) / (cos_theta + eta * cos_t)
    rp = (eta * cos_theta - cos_t) / (eta * cos_theta + cos_t)
    return 0.5 * (rs * rs + rp * rp)


def _geometry(tangent, view, light_dir):
    """Longitudinal/azimuthal angles.  theta: from plane perp to T
    (sin theta = dir.T); phi: azimuth between light/view projections
    (0 = same side, pi = light behind the fibre from the viewer)."""
    t = _unit(_vec(tangent, "tangent"), "tangent")
    wo = _unit(_vec(view, "view"), "view")
    wi = _unit(_vec(light_dir, "light_dir"), "light_dir")
    sin_o, sin_i = _clamp(_dot(wo, t), -1, 1), _clamp(_dot(wi, t), -1, 1)
    theta_o, theta_i = math.asin(sin_o), math.asin(sin_i)
    cos_o, cos_i = math.cos(theta_o), math.cos(theta_i)
    if cos_o < 1e-6 or cos_i < 1e-6:
        phi = 0.0
    else:
        cos_phi = (_dot(wi, wo) - sin_i * sin_o) / (cos_i * cos_o)
        phi = math.acos(_clamp(cos_phi, -1, 1))
    return t, wo, wi, theta_i, theta_o, phi


def hair_lobes(params, tangent, view, light_dir):
    """Per-lobe linear RGB for one fibre direction.

    ``view``/``light_dir`` point from the fibre toward viewer/light.
    Returns R/TT/TRT/residual/multiple_scattering/total; multiply by
    light colour/intensity for radiance (``shade_hair`` does)."""
    if not isinstance(params, HairParams):
        params = HairParams.from_dict(params)
    _, _, _, theta_i, theta_o, phi = _geometry(tangent, view, light_dir)
    theta_h = 0.5 * (theta_i + theta_o)
    theta_d = 0.5 * (theta_o - theta_i)
    cos_d = max(math.cos(theta_d), 0.05)

    # Effective IOR in the cross-section plane (Bravais) + Fresnel at a
    # representative incidence gamma from the azimuth (symmetric in
    # wi/wo, so the BSDF is exactly reciprocal).
    eta = params.ior
    eta_p = math.sqrt(max(eta * eta - math.sin(theta_d) ** 2, 1.0)) / cos_d
    gamma = 0.5 * phi if phi <= math.pi / 2 else 0.5 * (math.pi - phi) \
        + 0.35
    fres = _fresnel(math.cos(_clamp(gamma, 0.0, 1.45)) * cos_d, eta_p)
    fres = _clamp(fres, 0.0, 0.95)

    sigma_a = absorption(params)
    # Effective chord through the fibre (diameter units, incl. the
    # longitudinal path lengthening) for TT; TRT crosses twice.
    trans = tuple(math.exp(-3.0 * s) for s in sigma_a)
    atten = {
        "R": (fres, fres, fres),
        "TT": tuple((1 - fres) ** 2 * trans[c] for c in range(3)),
        "TRT": tuple((1 - fres) ** 2 * fres * trans[c] ** 2
                     for c in range(3)),
        "residual": tuple((1 - fres) ** 2 * fres * trans[c] ** 3
                          for c in range(3)),
    }
    cut = math.radians(params.cuticle_angle_deg)
    beta = params.roughness
    radial = 0.18 + 1.15 * params.radial_roughness   # azimuthal sigma, rad
    lobes_spec = (   # name, alpha shift, beta_p, phi centre, phi sigma
        ("R", -2.0 * cut, beta, 0.0, radial * 0.85),
        ("TT", cut, beta * 0.5, math.pi, radial * 1.25),
        ("TRT", 4.0 * cut, beta * 2.0, 2.55, radial * 0.95),
        ("residual", 6.0 * cut, beta * 2.6, math.pi, radial * 1.8),
    )
    out = {}
    for name, alpha, beta_p, phi_c, phi_s in lobes_spec:
        m = _longitudinal(theta_h, alpha, min(beta_p, 1.0))
        n = _azimuthal(phi, phi_c, phi_s)
        k = m * n / (cos_d * cos_d)
        out[name] = tuple(atten[name][c] * k for c in range(3))

    # Multiple scattering between fibres: broad, pigment-coloured fill
    # strongest when light is behind/around the groom (forward-ish).
    # Retuned so it stays a fill, not the main lobe: two extra fibre
    # crossings of absorption (exp(-6 sigma_a), so black hair gets
    # almost none and blonde a soft glow) and a small coefficient --
    # at the default 0.45, blonde front MS ~ the R shine, brown front
    # MS ~ 1/4 of R, backlit MS < 10% of the TT glow.  (The previous
    # exp(-3.2 sigma_a) * 0.72 made MS 5x the R lobe on blonde and
    # washed every preset to the same render luminance.)
    ms = params.multiple_scattering
    if ms > 0:
        albedo = tuple(math.exp(-6.0 * s) for s in sigma_a)
        forward = 0.55 + 0.45 * (0.5 - 0.5 * math.cos(phi))
        longi = math.exp(-theta_h * theta_h / 0.9)
        k = ms * 0.18 * forward * (0.5 + 0.5 * longi)
        out["multiple_scattering"] = tuple(albedo[c] * k for c in range(3))
    else:
        out["multiple_scattering"] = (0.0, 0.0, 0.0)
    out["total"] = tuple(sum(out[name][c] for name in
                             ("R", "TT", "TRT", "residual",
                              "multiple_scattering")) for c in range(3))
    return out


def shade_hair(params, tangent, view, light_dir,
               light_color=(1.0, 1.0, 1.0)):
    """Direct-light radiance (linear RGB) for one fibre point."""
    light = _vec(light_color, "light_color")
    total = hair_lobes(params, tangent, view, light_dir)["total"]
    return tuple(total[c] * light[c] for c in range(3))


def sample_hair(params, tangent, view, rng=None):
    """Importance-sample a light direction for path tracing.

    Picks a lobe by approximate weight, samples theta_h / phi from the
    same Gaussians ``hair_lobes`` evaluates, and returns
    ``(wi, pdf, value)`` with ``value = f(wi)`` (linear RGB).  pdf is
    the mixture density in solid angle (approximate Jacobian), > 0."""
    if not isinstance(params, HairParams):
        params = HairParams.from_dict(params)
    rng = rng or random.Random()
    t, wo, _, _, theta_o, _ = _geometry(tangent, view, view)
    sigma_a = absorption(params)
    trans = sum(math.exp(-3.0 * s) for s in sigma_a) / 3.0
    weights = {"R": 0.35, "TT": 0.45 * trans + 0.05,
               "TRT": 0.30 * trans * trans + 0.02, "residual": 0.05}
    total_w = sum(weights.values())
    pick, lobe = rng.random() * total_w, "R"
    for name, w in weights.items():
        pick -= w
        if pick <= 0:
            lobe = name
            break
    cut = math.radians(params.cuticle_angle_deg)
    beta = params.roughness
    radial = 0.18 + 1.15 * params.radial_roughness
    spec = {"R": (-2 * cut, beta, 0.0, radial * 0.85),
            "TT": (cut, beta * 0.5, math.pi, radial * 1.25),
            "TRT": (4 * cut, beta * 2.0, 2.55, radial * 0.95),
            "residual": (6 * cut, beta * 2.6, math.pi, radial * 1.8)}[lobe]
    alpha, beta_p, phi_c, phi_s = spec
    v = max((0.726 * beta_p + 0.812 * beta_p ** 2
             + 3.7 * min(beta_p, 1.0) ** 20) ** 2, 1e-6)
    theta_h = alpha + rng.gauss(0.0, math.sqrt(v))
    phi = phi_c + rng.gauss(0.0, phi_s) * (1 if rng.random() < 0.5 else -1)
    theta_i = _clamp(2.0 * theta_h - theta_o, -1.45, 1.45)
    # Basis around T with N1 = view azimuth direction.
    perp = _sub(wo, _mul(t, _dot(wo, t)))
    n1 = _unit(perp, "view azimuth") if _dot(perp, perp) > 1e-9 \
        else _unit(_cross(t, (1, 0, 0)) if abs(t[0]) < 0.9
                   else _cross(t, (0, 1, 0)))
    n2 = _cross(t, n1)
    az = _add(_mul(n1, math.cos(phi)), _mul(n2, math.sin(phi)))
    wi = _unit(_add(_mul(t, math.sin(theta_i)),
                    _mul(az, math.cos(theta_i))), "sampled direction")
    # Mixture pdf (solid angle): sum over lobes of w * M * N * Jacobian.
    _, _, _, _, _, phi_real = _geometry(t, wo, wi)
    theta_h_real = 0.5 * (theta_i + theta_o)
    pdf = 0.0
    for name, w in weights.items():
        a2, b2, c2, s2 = {"R": (-2 * cut, beta, 0.0, radial * 0.85),
                          "TT": (cut, beta * 0.5, math.pi, radial * 1.25),
                          "TRT": (4 * cut, beta * 2.0, 2.55, radial * 0.95),
                          "residual": (6 * cut, beta * 2.6, math.pi,
                                       radial * 1.8)}[name]
        pdf += (w / total_w) * _longitudinal(theta_h_real, a2, min(b2, 1.0)) \
            * _azimuthal(phi_real, c2, s2) * 2.0
    pdf += params.multiple_scattering * 0.04  # broad MS lobe density
    return wi, max(pdf, 1e-6), shade_hair(params, t, wo, wi)


# ---------------------------------------------------------------- strands
def _tangents(points):
    out = []
    for k, p in enumerate(points):
        a = points[max(k - 1, 0)]
        b = points[min(k + 1, len(points) - 1)]
        d = _sub(b, a)
        out.append(_unit(d, "strand tangent") if _dot(d, d) > 1e-18
                   else (0.0, 0.0, -1.0))
    return out


def shade_strand(points, params, camera, light_dir,
                 light_color=(1.0, 1.0, 1.0)):
    """Per-point linear RGB along one curve strand (root -> tip)."""
    pts = [_vec(p, "strand point") for p in points]
    if len(pts) < 2:
        raise HairBSDFError("a strand needs at least 2 points")
    cam = _vec(camera, "camera")
    return [shade_hair(params, tan, _sub(cam, p), light_dir, light_color)
            for p, tan in zip(pts, _tangents(pts))]


def shade_strands(strands, params, camera, light_dir,
                  light_color=(1.0, 1.0, 1.0)):
    """``shade_strand`` for a whole groom: list of per-strand RGB lists.
    ``params`` may be one HairParams or one per strand.  A params with
    ``melanin_variation > 0`` is varied per strand (seeded by strand
    index, see ``strand_hair_params``) -- this is also how
    ``render_curves`` gets its variation."""
    strands = list(strands)
    if isinstance(params, (list, tuple)):
        if len(params) != len(strands):
            raise HairBSDFError(
                f"params list has {len(params)} entries for "
                f"{len(strands)} strands")
        per_strand = [strand_hair_params(p, i)
                      for i, p in enumerate(params)]
    else:
        per_strand = varied_hair_params(params, len(strands))
    return [shade_strand(s, p, camera, light_dir, light_color)
            for s, p in zip(strands, per_strand)]


def cap_strands(guides=70, children_per_guide=4, length=1.15, seed=0,
                wind=(0.6, 0.0, 0.0), steps=30, center=(0, 0, 1.6),
                radius=0.55):
    """Real groom strands from soft_hair: simulated guide chains plus
    interpolated children (the curves the proof renders)."""
    try:
        from .soft_hair import hair_cap
    except ImportError:
        from soft_hair import hair_cap
    hair = hair_cap(center=center, radius=radius, guides=guides,
                    length=length, wind=wind, seed=seed, segments=14)
    for _ in range(steps):
        hair.step(1 / 24, substeps=8)
    return hair.all_strands(children_per_guide=children_per_guide)


def curl_strands(count=120, seed=0, center=(0, 0, 1.6), radius=0.55,
                 length=1.0):
    """Bezier curl strands (curves.cubic_bezier) hanging from a scalp:
    each strand is a sampled cubic with a sideways curl handle."""
    try:
        from .curves import cubic_bezier
    except ImportError:
        from curves import cubic_bezier
    rng = random.Random(seed)
    center = _vec(center, "center")
    strands = []
    for _ in range(count):
        theta = rng.uniform(0, 2 * math.pi)
        z = rng.uniform(0.05, 1.0) ** 0.7
        r = math.sqrt(max(0.0, 1 - z * z))
        normal = (r * math.cos(theta), r * math.sin(theta), z)
        root = _add(center, _mul(normal, radius))
        side = (-math.sin(theta), math.cos(theta), 0.0)
        curl = rng.uniform(-0.35, 0.35)
        drop = length * rng.uniform(0.8, 1.15)
        h1 = _add(root, _add(_mul(normal, 0.35), _mul(side, curl)))
        tip = _add(root, (normal[0] * 0.25 - side[0] * curl * 0.5,
                          normal[1] * 0.25 - side[1] * curl * 0.5, -drop))
        h2 = _add(tip, (0, 0, drop * 0.45))
        strands.append(cubic_bezier(root, h1, h2, tip).sample(15))
    return strands



# ---------------------------------------------------------------- groom
# Blender-style groom modifiers on strand lists (each strand a list of
# >= 2 points, root -> tip; lengths may differ between strands).
# Every modifier returns new strands, leaves the input untouched,
# keeps roots planted, and is deterministic for a given seed.
def _validate_strands(strands):
    out = [[_vec(p, "strand point") for p in strand]
           for strand in strands]
    if any(len(strand) < 2 for strand in out):
        raise HairBSDFError("every strand needs at least 2 points")
    return out


def _point_at(strand, t):
    """Point at parameter t (0 root .. 1 tip) by index fraction."""
    pos = _clamp(t, 0.0, 1.0) * (len(strand) - 1)
    lo = min(int(pos), len(strand) - 2)
    f = pos - lo
    return tuple(strand[lo][c] + (strand[lo + 1][c] - strand[lo][c]) * f
                 for c in range(3))


def _shape_profile(t, shape):
    """Modifier envelope: 0 at the root, 1 at the tip.  ``shape``
    -1..1 (Blender clump/frizz shape): -1 acts already near the
    root, +1 only near the tip, 0 grows linearly."""
    return t ** (2.0 ** (2.0 * shape)) if t > 0 else 0.0


def _seed_int(seed, name="seed"):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise HairBSDFError(f"{name} must be an integer, got {seed!r}")
    return seed


def clump_strands(strands, factor=0.5, clumps=None, shape=0.0, seed=0):
    """Pull strands toward clump-centre strands (Blender Clump).

    Centres are real strands picked by farthest-point sampling over
    the roots (first centre from ``seed``); each strand blends
    toward its nearest centre's curve with weight
    ``factor * profile(t, shape)`` -- roots stay planted, centre
    strands are unchanged.  ``clumps`` defaults to about sqrt(count).
    ``factor=1, shape=0`` collapses tips onto the centre tips."""
    strands = _validate_strands(strands)
    factor = _num(factor, "clump factor", 0, 1)
    shape = _num(shape, "clump shape", -1, 1)
    _seed_int(seed)
    if not strands or factor == 0:
        return strands
    n = len(strands)
    if clumps is None:
        clumps = max(1, round(math.sqrt(n)))
    if isinstance(clumps, bool) or not isinstance(clumps, int) \
            or not 1 <= clumps <= n:
        raise HairBSDFError(
            f"clumps must be an integer in 1..{n}, got {clumps!r}")
    roots = [strand[0] for strand in strands]
    centres = [random.Random(seed).randrange(n)]
    while len(centres) < clumps:
        far = max(range(n), key=lambda i: min(
            _dot(_sub(roots[i], roots[c]), _sub(roots[i], roots[c]))
            for c in centres))
        if far in centres:
            break
        centres.append(far)
    out = []
    for strand in strands:
        centre = strands[min(centres, key=lambda c: _dot(
            _sub(strand[0], roots[c]), _sub(strand[0], roots[c])))]
        pts = []
        for k, point in enumerate(strand):
            t = k / (len(strand) - 1)
            w = factor * _shape_profile(t, shape)
            target = _point_at(centre, t)
            pts.append(tuple(point[c] + (target[c] - point[c]) * w
                             for c in range(3)))
        out.append(pts)
    return out


def frizz_strands(strands, amount=0.03, shape=0.0, seed=0, cycles=1.8):
    """Smooth random breakup (Blender Frizz): each strand gets a
    seeded sum-of-sines offset, roughly ``amount`` world units RMS
    at the tip,
    enveloped by ``profile(t, shape)`` so roots stay planted and
    neighbouring points move together (frizz, not jitter)."""
    strands = _validate_strands(strands)
    amount = _num(amount, "frizz amount", 0)
    shape = _num(shape, "frizz shape", -1, 1)
    cycles = _num(cycles, "frizz cycles", 0.1, 20)
    _seed_int(seed)
    if amount == 0:
        return strands
    out = []
    segments = max(2, round(cycles) + 1)
    for i, strand in enumerate(strands):
        rng = random.Random(f"ashen-frizz:{seed}:{i}")
        # Random control offsets (first = root, planted), smoothstep
        # interpolated: correlated along the strand, never jitter.
        # Per-axis sigma amount/sqrt(3) => tip offset RMS ~ amount.
        controls = [(0.0, 0.0, 0.0)] + [
            tuple(rng.gauss(0.0, amount / math.sqrt(3.0)) for _ in range(3))
            for _ in range(segments)]
        pts = []
        for k, point in enumerate(strand):
            t = k / (len(strand) - 1)
            pos = min(t * segments, segments - 1e-9)
            lo = int(pos)
            f = pos - lo
            f = f * f * (3.0 - 2.0 * f)          # smoothstep
            offset = tuple(controls[lo][c]
                           + (controls[lo + 1][c] - controls[lo][c]) * f
                           for c in range(3))
            pts.append(_add(point, _mul(offset,
                                        _shape_profile(t, shape))))
        out.append(pts)
    return out

_KINK_ALIASES = {"helix": "curl", "spiral": "curl"}


def kink_strands(strands, kink_type="curl", amplitude=0.03,
                 frequency=3.0, seed=0, phase_variation=1.0):
    """Periodic kink along each strand (Blender Kink).

    ``kink_type``: ``curl`` helical offset around the strand,
    ``wave`` planar sine, ``radial`` pulsating outward from the
    root->tip chord.  ``amplitude`` world units, ``frequency``
    cycles per strand; per-strand phase is seeded and scaled by
    ``phase_variation`` (0 = every strand in phase).  Roots stay
    planted; the offset frame is parallel-transported along the
    strand so curved guides kink cleanly."""
    strands = _validate_strands(strands)
    if not isinstance(kink_type, str):
        raise HairBSDFError(f"kink_type must be text, got {kink_type!r}")
    kind = _KINK_ALIASES.get(kink_type.strip().lower(),
                             kink_type.strip().lower())
    if kind not in ("curl", "wave", "radial"):
        raise HairBSDFError(
            f"unknown kink_type {kink_type!r}; use 'curl', 'wave' "
            f"or 'radial'")
    amplitude = _num(amplitude, "kink amplitude", 0)
    frequency = _num(frequency, "kink frequency", 0, 50)
    phase_variation = _num(phase_variation, "phase_variation", 0, 1)
    _seed_int(seed)
    if amplitude == 0 or frequency == 0:
        return strands
    out = []
    for i, strand in enumerate(strands):
        rng = random.Random(f"ashen-kink:{seed}:{i}")
        phase = rng.uniform(0, 6.283185307) * phase_variation
        tangents = _tangents(strand)
        normal = None
        chord = _sub(strand[-1], strand[0])
        chord_len = math.sqrt(_dot(chord, chord))
        pts = []
        for k, point in enumerate(strand):
            t = k / (len(strand) - 1)
            tangent = tangents[k]
            if normal is None or abs(_dot(normal, tangent)) > 0.95:
                seed_vec = (1, 0, 0) if abs(tangent[0]) < 0.9 else (0, 1, 0)
                normal = _unit(_sub(seed_vec,
                                    _mul(tangent, _dot(seed_vec, tangent))),
                               "kink normal")
            else:  # parallel-transport: keep normal perp to tangent
                normal = _unit(_sub(normal,
                                    _mul(tangent, _dot(normal, tangent))),
                               "kink normal")
            binormal = _cross(tangent, normal)
            env = amplitude * t ** 0.7
            angle = 6.283185307 * frequency * t + phase
            if kind == "curl":
                offset = _add(_mul(normal, env * math.cos(angle)),
                              _mul(binormal, env * math.sin(angle)))
            elif kind == "wave":
                offset = _mul(normal, env * math.sin(angle))
            else:  # radial: outward from the chord, always >= 0
                if chord_len > 1e-9:
                    axis = _mul(chord, 1.0 / chord_len)
                    closest = _add(strand[0],
                                    _mul(axis, _dot(_sub(point, strand[0]),
                                                    axis)))
                    outward = _sub(point, closest)
                    direction = (_unit(outward, "radial direction")
                                 if _dot(outward, outward) > 1e-12
                                 else normal)
                else:
                    direction = normal
                offset = _mul(direction,
                              env * (0.5 + 0.5 * math.sin(angle)))
            # Root planted: scale the whole offset in from t=0.
            pts.append(_add(point, _mul(offset, min(t * 4.0, 1.0))))
        out.append(pts)
    return out


def apply_groom_modifiers(strands, clump=0.0, clump_shape=0.0,
                          clumps=None, frizz=0.0, frizz_shape=0.0,
                          kink=0.0, kink_type="curl", kink_frequency=3.0,
                          seed=0):
    """Kink, then clump, then frizz (shape the strand, gather it
    into clumps, break the clumps up).  All amounts 0 = identity.
    ``clump`` is a 0..1 factor; ``frizz``/``kink`` are world-unit
    amounts (see the individual modifiers)."""
    strands = _validate_strands(strands)
    strands = kink_strands(strands, kink_type=kink_type, amplitude=kink,
                           frequency=kink_frequency, seed=seed)
    strands = clump_strands(strands, factor=clump, clumps=clumps,
                            shape=clump_shape, seed=seed)
    strands = frizz_strands(strands, amount=frizz, shape=frizz_shape,
                            seed=seed)
    return strands


def groom_stats(strands):
    """Measured groom numbers: strand/point counts, mean strand
    length, mean root->tip distance, tip spread (mean distance of
    tips from their centroid) -- for comparing modifiers."""
    strands = _validate_strands(strands)
    if not strands:
        return {"strands": 0, "points": 0, "mean_length": 0.0,
                "mean_root_tip": 0.0, "tip_spread": 0.0}
    lengths = [sum(math.dist(s[k], s[k - 1]) for k in range(1, len(s)))
               for s in strands]
    tips = [s[-1] for s in strands]
    centroid = tuple(sum(t[c] for t in tips) / len(tips) for c in range(3))
    return {
        "strands": len(strands),
        "points": sum(len(s) for s in strands),
        "mean_length": round(sum(lengths) / len(lengths), 4),
        "mean_root_tip": round(
            sum(math.dist(s[0], s[-1]) for s in strands) / len(strands), 4),
        "tip_spread": round(
            sum(math.dist(t, centroid) for t in tips) / len(tips), 4),
    }


# ---------------------------------------------------------------- render
@dataclass
class HairImage:
    """Rendered RGB frame: ``pixels`` bytes, row-major, top row first."""
    width: int
    height: int
    pixels: bytes
    strand_count: int = 0
    segment_count: int = 0

    def stats(self):
        n = self.width * self.height
        lum = [0.2126 * self.pixels[i] + 0.7152 * self.pixels[i + 1]
               + 0.0722 * self.pixels[i + 2] for i in range(0, 3 * n, 3)]
        return {"width": self.width, "height": self.height,
                "strands": self.strand_count,
                "segments": self.segment_count,
                "mean_luminance": round(sum(lum) / n / 255.0, 4),
                "highlight_fraction": round(
                    sum(1 for v in lum if v > 200) / n, 4),
                "dark_fraction": round(
                    sum(1 for v in lum if v < 25) / n, 4)}

    def save_ppm(self, path):
        with open(path, "wb") as fh:
            fh.write(f"P6\n{self.width} {self.height}\n255\n".encode())
            fh.write(self.pixels)
        return path

    def save_png(self, path):
        def chunk(kind, data):
            body = kind + data
            return (struct.pack(">I", len(data)) + body
                    + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))
        raw = b"".join(b"\x00" + self.pixels[y * self.width * 3:
                                             (y + 1) * self.width * 3]
                       for y in range(self.height))
        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.width,
                                            self.height, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 6))
               + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)
        return path


def render_curves(strands, params, width=480, height=270,
                  eye=(0, -5.4, 1.75), target=(0, 0, 1.35),
                  light_dir=(-0.5, -0.6, 0.8), light_color=(2.6, 2.5, 2.3),
                  background=((0.10, 0.13, 0.20), (0.03, 0.04, 0.07)),
                  scalp=None, strand_radius_px=1.5, exposure=1.0):
    """CPU curve renderer: tapered, depth-tested strand segments shaded
    per-point by the hair BSDF, over a gradient background and an
    optional scalp sphere ``scalp=(center, radius, '#rrggbb')``.

    This is the proof renderer (the BSDF itself is renderer-agnostic:
    ``shade_hair``/``sample_hair`` drop into pathtrace per hit)."""
    strands = [[_vec(p, "strand point") for p in s] for s in strands]
    if not strands or any(len(s) < 2 for s in strands):
        raise HairBSDFError("render_curves needs strands of >= 2 points")
    width, height = int(width), int(height)
    if width < 8 or height < 8:
        raise HairBSDFError(f"render size too small: {width}x{height}")
    eye, target = _vec(eye, "eye"), _vec(target, "target")
    forward = _unit(_sub(target, eye), "camera forward")
    right = _unit(_cross(forward, (0, 0, 1)), "camera right")
    up = _cross(right, forward)
    focal = 0.5 * height / math.tan(math.radians(24.0))

    def project(p):
        d = _sub(p, eye)
        z = _dot(d, forward)
        if z < 0.05:
            return None
        return (width / 2 + focal * _dot(d, right) / z,
                height / 2 - focal * _dot(d, up) / z, z)

    top, bottom = background
    frame = [[0.0, 0.0, 0.0] for _ in range(width * height)]
    depth = [1e9] * (width * height)
    for y in range(height):
        f = y / max(height - 1, 1)
        row = [top[c] + (bottom[c] - top[c]) * f for c in range(3)]
        for x in range(width):
            frame[y * width + x] = list(row)

    light = _unit(_vec(light_dir, "light_dir"), "light_dir")
    if scalp is not None:
        center, radius, color = scalp
        center = _vec(center, "scalp center")
        albedo = _hex_linear(color)
        # Ray-sphere per pixel (small proof sizes; exact silhouette).
        for y in range(height):
            for x in range(width):
                ray = _unit(_add(forward, _add(
                    _mul(right, (x - width / 2) / focal),
                    _mul(up, (height / 2 - y) / focal))), "ray")
                oc = _sub(eye, center)
                b = _dot(oc, ray)
                disc = b * b - (_dot(oc, oc) - radius * radius)
                if disc < 0:
                    continue
                t_hit = -b - math.sqrt(disc)
                if t_hit <= 0:
                    continue
                p = _add(eye, _mul(ray, t_hit))
                n = _unit(_sub(p, center), "scalp normal")
                diff = max(0.0, _dot(n, light))
                view = _mul(ray, -1.0)
                spec = max(0.0, _dot(_unit(_add(view, light), "half"),
                                     n)) ** 48 * 0.25
                idx = y * width + x
                depth[idx] = t_hit
                frame[idx] = [albedo[c] * (0.18 + 0.85 * diff)
                              * light_color[c] * 0.55 + spec
                              for c in range(3)]

    colours = shade_strands(strands, params, eye, light, light_color)
    segments = 0
    for strand, cols in zip(strands, colours):
        proj = [project(p) for p in strand]
        for k in range(len(strand) - 1):
            a, b = proj[k], proj[k + 1]
            if a is None or b is None:
                continue
            segments += 1
            steps = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) * 1.6))
            for s in range(steps + 1):
                f = s / steps
                along = (k + f) / (len(strand) - 1)
                radius_px = strand_radius_px * (1.0 - 0.72 * along)
                cx, cy = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
                z = a[2] + (b[2] - a[2]) * f
                col = [cols[k][c] + (cols[k + 1][c] - cols[k][c]) * f
                       for c in range(3)]
                r = max(radius_px, 0.45)
                x0, x1 = int(cx - r), int(cx + r + 1)
                y0, y1 = int(cy - r), int(cy + r + 1)
                for yy in range(max(y0, 0), min(y1, height)):
                    for xx in range(max(x0, 0), min(x1, width)):
                        if (xx - cx) ** 2 + (yy - cy) ** 2 > r * r:
                            continue
                        idx = yy * width + xx
                        if z < depth[idx]:
                            depth[idx] = z
                            frame[idx] = list(col)
    pixels = bytearray(width * height * 3)
    for i, rgb in enumerate(frame):
        for c in range(3):
            v = 1.0 - math.exp(-max(rgb[c], 0.0) * exposure)
            pixels[3 * i + c] = int(255 * _clamp(v, 0, 1) ** (1 / 2.2))
    return HairImage(width, height, bytes(pixels),
                     strand_count=len(strands), segment_count=segments)


def cheat_sheet():
    return (
        "ashen_easy hair_bsdf cheat sheet (Marschner/Chiang, Z-up)\n"
        "  hair_material('black|brown|chestnut|blonde|platinum|red|grey|'\n"
        "                'white|blue_dyed|pink_dyed', roughness=, melanin=,\n"
        "                redness=, radial_roughness=, cuticle_angle_deg=)\n"
        "  shade_hair(params, tangent, view, light_dir) -> linear RGB\n"
        "  hair_lobes(...) -> R / TT / TRT / residual / multiple_scattering\n"
        "  sample_hair(params, tangent, view, rng) -> (wi, pdf, value)\n"
        "  cap_strands(guides, children_per_guide)  curl_strands(count)\n"
        "  apply_groom_modifiers(strands, clump=0..1, frizz=, kink=,\n"
        "                kink_type='curl|wave|radial', seed=)\n"
        "  clump_strands / frizz_strands / kink_strands / groom_stats\n"
        "  hair_material(..., melanin_variation=0..1, variation_seed=)\n"
        "  varied_hair_params(params, count)  strand_hair_params(p, i)\n"
        "  shade_strands(strands, params, camera, light_dir)\n"
        "  render_curves(strands, params, width, height, light_dir=,\n"
        "                scalp=(center, radius, color)) -> HairImage\n"
        "                .save_png(path) .stats()"
    )
