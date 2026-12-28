"""Advanced SSS for Ashen Easy: Blender/Cycles-style controls, easy API.

Builds on ``sss_volume.py`` (real Monte-Carlo random walk, dipole/Burley
profiles, HG phase, Fresnel) without modifying it.  This layer adds the
artist-facing surface an AI agent actually drives, mirroring Blender's
Principled BSDF subsurface block:

* methods: ``random_walk``, ``random_walk_fixed_radius``, ``burley``,
  ``christensen_burley`` (dipole), ``separable`` (screen-space, EEVEE-like)
* per-channel ``radius`` (metres) x ``scale``, ``weight``, ``ior``,
  ``anisotropy`` (HG g), optional ``base_color`` blend
* a random walk with *oblique entry* and fixed-radius coefficients,
  plus a closed-form reflectance/transmittance approximation for agents
  that need an instant answer (error vs the walk is measured in the proof)
* BSSRDF evaluation, irradiance gather, backlit-thickness transmission,
  wrap+transmission raster shading, separable screen-space blur kernel
* exit-radius CDF/quantiles/mean, importance sampling of exit offsets
* radius/albedo spatial fields, parameter blending, layered profiles
* radius/anisotropy sweeps, quality tiers, method recommendation
* Blender Principled dict import/export, JSON round-trip, Rust struct emit

Honesty notes: profile/BSSRDF/shading terms are the standard diffusion
approximations (Jensen dipole, Burley normalized diffusion), not a full
volumetric path trace.  ``random_walk_fixed_radius`` here means the mean
free path is exactly ``radius*scale`` and single-scatter albedo is the
artist albedo, so thick-slab reflectance lands *below* albedo (Fresnel
trapping) -- unlike ``random_walk``, whose coefficients are inverted so
thick reflectance reproduces albedo.  Anisotropy follows the similarity
relation in ``random_walk`` (transport roughly g-invariant, bounce count
grows as 1/(1-g)); it bites directionally in thin/backlit transmission.

Easy use::

    from ashen_easy.sss_advanced import advanced_sss, shade_sss, walk_advanced
    skin = advanced_sss("skin", anisotropy=0.3)
    print(skin.approx_reflectance_transmittance(thickness=0.004))
    print(walk_advanced(skin, thickness=0.004, samples=2000, seed=1))
    print(shade_sss((0,0,1), (0,0,1), (0,0,-1), skin, thickness=0.003))

Units: metres, linear RGB, angles in degrees where named ``_deg``.
Pure stdlib.  Deterministic for a fixed ``seed``.
"""
from __future__ import annotations

import functools
import json
import math
import random
from dataclasses import dataclass, field, replace

try:  # package import (ashen_easy.sss_advanced)
    from .sss_volume import (SSSParams, burley_profile, dipole_profile,
                             fresnel_dielectric, henyey_greenstein,
                             sample_hg_direction, sss_coefficients)
except ImportError:  # flat import (tests/proofs put this dir on sys.path)
    from sss_volume import (SSSParams, burley_profile, dipole_profile,
                            fresnel_dielectric, henyey_greenstein,
                            sample_hg_direction, sss_coefficients)

__all__ = [
    "AdvancedSSSParams", "AdvancedWalkResult", "SSS_METHODS",
    "ADVANCED_PRESETS", "advanced_sss", "walk_advanced",
    "blend_params", "layered_profile", "separable_kernel_1d",
    "separable_blur_rgb", "shade_sss", "transmission_shade",
    "bssrdf", "gather_irradiance", "QUALITY_TIERS", "recommend_method",
    "SUBFEATURES", "subfeature_count",
]

SSS_METHODS = ("random_walk", "random_walk_fixed_radius", "burley",
               "christensen_burley", "separable")

# Every entry is implemented below and exercised in tests/test_sss_advanced.py.
SUBFEATURES = (
    "method selection (5 Blender-style SSS methods)",
    "per-channel radius RGB + global scale",
    "subsurface weight + base-color blend",
    "IOR boundary (exact Fresnel entry/exit)",
    "anisotropy HG g (phase, sampling, transport report)",
    "random-walk Monte Carlo slab (implicit capture + roulette)",
    "random-walk oblique incidence entry angle",
    "fixed-radius coefficient mode (mean free path = radius)",
    "albedo-calibrated random-walk coefficients (dipole inversion)",
    "closed-form reflectance/transmittance approximation",
    "dipole (Christensen-Burley) diffusion profile",
    "Burley normalized diffusion profile",
    "separable/Gaussian screen-space profile",
    "BSSRDF S(xi,xo) with Fresnel entry/exit factors",
    "irradiance gather over light samples (profile convolution)",
    "backlit thickness transmission (ear/wax glow)",
    "wrap + transmission raster shading term",
    "exit-radius CDF, quantiles and mean",
    "importance sampling of exit offsets (+ pdf)",
    "separable 1D blur kernel per channel (Jimenez-style)",
    "separable screen-space RGB blur (edge-clamped)",
    "spatial radius/albedo fields (params_at)",
    "parameter blending (log-radius interpolation)",
    "layered two-material profile",
    "radius sweep table",
    "anisotropy sweep table",
    "quality tiers + method recommendation",
    "12 material presets (skin..leaf)",
    "Blender Principled dict import/export",
    "JSON round-trip",
    "Rust struct code emission",
    "energy/normalization self-check",
    "coefficient report (sigma_s/a/t, diffusion length, transport mfp)",
)
def subfeature_count():
    return len(SUBFEATURES)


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


def _lerp3(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


# ------------------------------------------------------------------- params

@dataclass(frozen=True)
class AdvancedSSSParams:
    """Blender Principled subsurface block as validated data."""
    albedo: tuple = (0.80, 0.45, 0.35)          # subsurface colour
    radius: tuple = (0.0012, 0.00045, 0.00025)  # metres per channel
    scale: float = 1.0
    weight: float = 1.0
    ior: float = 1.4
    anisotropy: float = 0.0
    method: str = "random_walk"
    base_color: tuple | None = None

    def __post_init__(self):
        object.__setattr__(self, "albedo", _color(self.albedo, "albedo"))
        radius = _v3(self.radius, "radius")
        if any(r <= 0.0 for r in radius):
            raise ValueError(f"radius channels must be > 0, got {self.radius!r}")
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "scale", _num(self.scale, "scale", lo=1e-9))
        object.__setattr__(self, "weight", _num(self.weight, "weight", lo=0.0, hi=1.0))
        object.__setattr__(self, "ior", _num(self.ior, "ior", lo=1.0, hi=3.0))
        object.__setattr__(self, "anisotropy",
                           _num(self.anisotropy, "anisotropy", lo=-0.999, hi=0.999))
        if self.method not in SSS_METHODS:
            raise ValueError(f"method must be one of {SSS_METHODS}, got {self.method!r}")
        if self.base_color is not None:
            object.__setattr__(self, "base_color",
                               _color(self.base_color, "base_color"))

    # -- derived ------------------------------------------------------------
    def effective_albedo(self):
        """Subsurface colour blended over base colour by weight."""
        if self.base_color is None:
            return self.albedo
        return _lerp3(self.base_color, self.albedo, self.weight)

    def effective_radius(self):
        return tuple(r * self.scale for r in self.radius)

    def with_radius_mm(self, radius_mm):
        """Copy with radius given in millimetres (artist-friendly)."""
        r = _v3(radius_mm, "radius_mm")
        return replace(self, radius=tuple(v / 1000.0 for v in r))

    def to_sss_params(self):
        return SSSParams(albedo=self.effective_albedo(), radius=self.radius,
                         scale=self.scale, ior=self.ior,
                         anisotropy=self.anisotropy)

    def coefficients(self):
        """(sigma_s, sigma_a, sigma_t) RGB in 1/metres for this method."""
        if self.method == "random_walk_fixed_radius":
            alb = self.effective_albedo()
            sigma_t = tuple(1.0 / r for r in self.effective_radius())
            sigma_s = tuple(alb[c] * sigma_t[c] for c in range(3))
            sigma_a = tuple((1.0 - alb[c]) * sigma_t[c] for c in range(3))
            return sigma_s, sigma_a, sigma_t
        return sss_coefficients(self.to_sss_params())

    def coefficient_report(self):
        sigma_s, sigma_a, sigma_t = self.coefficients()
        g = self.anisotropy
        report = {"method": self.method, "anisotropy": g,
                  "effective_albedo": list(self.effective_albedo()),
                  "effective_radius_m": list(self.effective_radius()),
                  "sigma_s": list(sigma_s), "sigma_a": list(sigma_a),
                  "sigma_t": list(sigma_t), "channels": []}
        for c in range(3):
            sigma_s_r = sigma_s[c] * (1.0 - g)
            sigma_t_r = sigma_s_r + sigma_a[c]
            report["channels"].append({
                "mean_free_path_m": 1.0 / sigma_t[c] if sigma_t[c] else math.inf,
                "transport_mfp_m": 1.0 / sigma_t_r if sigma_t_r else math.inf,
                "diffusion_length_m": (1.0 / math.sqrt(3.0 * sigma_a[c] * sigma_t_r)
                                       if sigma_a[c] > 0 and sigma_t_r > 0
                                       else math.inf),
                "single_scatter_albedo": (sigma_s[c] / sigma_t[c]
                                          if sigma_t[c] else 0.0),
            })
        return report

    # -- profiles -------------------------------------------------------------
    def profile(self, r):
        """Diffusion profile Rd(r) RGB (1/m^2); disc integral ~= albedo."""
        r = _num(r, "r", lo=0.0)
        alb = self.effective_albedo()
        if self.method == "burley":
            base = burley_profile(max(r, 1e-9), self.to_sss_params())
            return tuple(alb[c] * base[c] for c in range(3))
        if self.method == "separable":
            out = []
            for c in range(3):
                d = self.effective_radius()[c]
                out.append(alb[c] * math.exp(-(r * r) / (2.0 * d * d))
                           / (2.0 * math.pi * d * d))
            return tuple(out)
        if self.method == "random_walk_fixed_radius":
            # Burley shape at the fixed radius (walk itself is the truth).
            base = burley_profile(max(r, 1e-9), self.to_sss_params())
            return tuple(alb[c] * base[c] for c in range(3))
        # random_walk / christensen_burley: dipole is the analytic approx.
        return dipole_profile(r, self.to_sss_params())

    def profile_integral(self, r_max=0.5, steps=1500):
        """Numeric disc integral of profile() per channel (~albedo)."""
        total = [0.0] * 3
        # Log-spaced radii resolve the sharp peak near r=0.
        edges = [0.0] + [r_max * (i / steps) ** 2 for i in range(1, steps + 1)]
        for i in range(steps):
            r0, r1 = edges[i], edges[i + 1]
            rm = 0.5 * (r0 + r1)
            prof = self.profile(rm)
            for c in range(3):
                total[c] += 2.0 * math.pi * rm * prof[c] * (r1 - r0)
        return tuple(total)

    def energy_check(self):
        integral = self.profile_integral()
        alb = self.effective_albedo()
        return {"profile_integral": list(integral), "albedo": list(alb),
                "max_abs_error": max(abs(integral[c] - alb[c]) for c in range(3)),
                "energy_ok": all(integral[c] <= alb[c] + 0.03 for c in range(3))}

    # -- exit-radius distribution --------------------------------------------
    def _radial_moment(self, power, channel, r_max=None):
        d = self.effective_radius()[channel]
        r_max = r_max or max(0.05, 60.0 * d)
        steps, total = 1200, 0.0
        edges = [0.0] + [r_max * (i / steps) ** 2 for i in range(1, steps + 1)]
        for i in range(steps):
            r0, r1 = edges[i], edges[i + 1]
            rm = 0.5 * (r0 + r1)
            total += (rm ** power) * 2.0 * math.pi * rm \
                * self.profile(rm)[channel] * (r1 - r0)
        return total

    def mean_exit_radius(self):
        alb = self.effective_albedo()
        return tuple(self._radial_moment(1, c) / alb[c] if alb[c] > 0 else 0.0
                     for c in range(3))

    def exit_cdf(self, r, channel=0):
        """Fraction of reflected energy exiting within radius r."""
        r = _num(r, "r", lo=0.0)
        channel = int(_num(channel, "channel", lo=0, hi=2))
        alb = self.effective_albedo()[channel]
        if alb <= 0:
            return 0.0
        steps, total = 600, 0.0
        edges = [0.0] + [r * (i / steps) ** 2 for i in range(1, steps + 1)] \
            if r > 0 else [0.0]
        for i in range(len(edges) - 1):
            rm = 0.5 * (edges[i] + edges[i + 1])
            total += 2.0 * math.pi * rm * self.profile(rm)[channel] \
                * (edges[i + 1] - edges[i])
        return max(0.0, min(1.0, total / alb))

    def exit_quantile(self, q, channel=0):
        """Radius containing fraction q of reflected energy (bisection)."""
        q = _num(q, "q", lo=0.0, hi=1.0)
        if q == 0.0:
            return 0.0
        lo, hi = 0.0, max(0.05, 80.0 * self.effective_radius()[channel])
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if self.exit_cdf(mid, channel) < q:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def sample_exit_offset(self, rng, channel=0):
        """Importance-sample an exit offset (x, y) + pdf (1/m^2)."""
        r = self.exit_quantile(rng.random(), channel)
        phi = 2.0 * math.pi * rng.random()
        alb = self.effective_albedo()[channel]
        pdf = self.profile(r)[channel] / alb if alb > 0 else 0.0
        return (r * math.cos(phi), r * math.sin(phi)), pdf

    # -- closed-form R/T approximation ----------------------------------------
    def approx_reflectance_transmittance(self, thickness):
        """Instant R/T estimate for a slab; walk_advanced is ground truth.

        Thin limit: R -> entry Fresnel, T -> 1-F.  Thick: R -> albedo
        (fixed-radius: below albedo), T -> 0 with diffusion attenuation
        attenuation length ~(0.5+4*albedo)*radius, fitted to the walk.
        """
        t = _num(thickness, "thickness", lo=0.0)
        alb = self.effective_albedo()
        f_entry = fresnel_dielectric(1.0, 1.0, self.ior)
        g = self.anisotropy
        refl, trans = [], []
        for c in range(3):
            d = self.effective_radius()[c]
            if self.method == "random_walk_fixed_radius":
                # Jensen total diffuse reflectance at alpha'=albedo.
                eta = self.ior
                f_dr = -1.440 / eta ** 2 + 0.710 / eta + 0.668 + 0.0636 * eta
                a_fac = (1.0 + f_dr) / (1.0 - f_dr)
                root = math.sqrt(3.0 * max(0.0, 1.0 - alb[c]))
                thick_r = alb[c] / 2.0 * (1.0 + math.exp(-4.0 / 3.0 * a_fac * root)) \
                    * math.exp(-root)
            else:
                thick_r = alb[c]
            grow = 1.0 - math.exp(-t / ((0.8 + 3.2 * alb[c] ** 3) * d
                                        * (1.0 + 0.15 * g)))
            r_c = f_entry + (thick_r - f_entry) * grow
            # Diffusion-length attenuation fitted against the walk
            # (proof reports MAE); forward anisotropy lengthens it a little.
            k_t = (0.5 + 4.0 * alb[c]) * (1.0 + 0.15 * g)
            t_c = (1.0 - f_entry) * math.exp(-t / (k_t * d)) if t > 0 \
                else 1.0 - f_entry
            # Keep energy sane: never let R+T exceed 1.
            if r_c + t_c > 1.0:
                t_c = max(0.0, 1.0 - r_c)
            refl.append(r_c)
            trans.append(t_c)
        return tuple(refl), tuple(trans)

    # -- spatial fields / sweeps ----------------------------------------------
    def params_at(self, point, radius_field=None, albedo_field=None):
        """Copy modulated by spatial fields: field(point)->scalar|RGB mult."""
        p = _v3(point, "point")
        out = self
        if radius_field is not None:
            m = radius_field(p)
            mult = _v3(m, "radius_field result") if isinstance(m, (tuple, list)) \
                else (float(m),) * 3
            if any(v <= 0 for v in mult):
                raise ValueError("radius_field multipliers must be > 0")
            out = replace(out, radius=tuple(out.radius[c] * mult[c]
                                            for c in range(3)))
        if albedo_field is not None:
            m = albedo_field(p)
            mult = _v3(m, "albedo_field result") if isinstance(m, (tuple, list)) \
                else (float(m),) * 3
            out = replace(out, albedo=tuple(
                max(0.0, min(1.0, out.albedo[c] * mult[c])) for c in range(3)))
        return out

    def sweep_radius(self, scales=(0.25, 0.5, 1.0, 2.0, 4.0), thickness=0.004):
        rows = []
        for s in scales:
            p = replace(self, scale=self.scale * _num(s, "scale", lo=1e-9))
            r, t = p.approx_reflectance_transmittance(thickness)
            rows.append({"radius_scale": s, "reflectance": list(r),
                         "transmittance": list(t),
                         "mean_exit_radius_m": list(p.mean_exit_radius())})
        return rows

    def sweep_anisotropy(self, gs=(-0.7, -0.3, 0.0, 0.3, 0.6, 0.85),
                         thickness=0.004):
        rows = []
        for g in gs:
            p = replace(self, anisotropy=_num(g, "g", lo=-0.999, hi=0.999))
            r, t = p.approx_reflectance_transmittance(thickness)
            rows.append({"anisotropy": g, "reflectance": list(r),
                         "transmittance": list(t),
                         "hg_forward": henyey_greenstein(1.0, g),
                         "hg_back": henyey_greenstein(-1.0, g),
                         "relative_bounces": 1.0 / (1.0 - g)})
        return rows

    # -- serialisation ----------------------------------------------------------
    def to_dict(self):
        return {"albedo": list(self.albedo), "radius": list(self.radius),
                "scale": self.scale, "weight": self.weight, "ior": self.ior,
                "anisotropy": self.anisotropy, "method": self.method,
                "base_color": list(self.base_color) if self.base_color else None}

    @classmethod
    def from_dict(cls, data):
        kw = dict(data)
        for name in ("albedo", "radius", "base_color"):
            if kw.get(name) is not None:
                kw[name] = tuple(kw[name])
        return cls(**kw)

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))

    _BLENDER_METHOD = {"random_walk": "RANDOM_WALK",
                       "random_walk_fixed_radius": "RANDOM_WALK_FIXED_RADIUS",
                       "burley": "BURLEY",
                       "christensen_burley": "CHRISTENSEN_BURLEY",
                       "separable": "SEPARABLE"}

    def to_blender_principled(self):
        """Dict shaped like Blender Principled BSDF subsurface inputs."""
        return {"Subsurface Weight": self.weight,
                "Subsurface Radius": list(self.radius),
                "Subsurface Scale": self.scale,
                "Subsurface IOR": self.ior,
                "Subsurface Anisotropy": self.anisotropy,
                "Subsurface Color": list(self.albedo),
                "Base Color": list(self.base_color or self.albedo),
                "subsurface_method": self._BLENDER_METHOD[self.method]}

    @classmethod
    def from_blender_principled(cls, data):
        rev = {v: k for k, v in cls._BLENDER_METHOD.items()}
        method = data.get("subsurface_method", "RANDOM_WALK")
        if method not in rev:
            raise ValueError(f"unknown Blender subsurface_method {method!r}")
        return cls(albedo=tuple(data.get("Subsurface Color", (0.8, 0.45, 0.35))),
                   radius=tuple(data.get("Subsurface Radius",
                                         (0.0012, 0.00045, 0.00025))),
                   scale=data.get("Subsurface Scale", 1.0),
                   weight=data.get("Subsurface Weight", 1.0),
                   ior=data.get("Subsurface IOR", 1.4),
                   anisotropy=data.get("Subsurface Anisotropy", 0.0),
                   method=rev[method],
                   base_color=tuple(data["Base Color"]) if "Base Color" in data
                   else None)

    def to_rust(self, name="SSS"):
        a, r = self.effective_albedo(), self.effective_radius()
        return (f"pub const {name}: AdvancedSss = AdvancedSss {{\n"
                f"    albedo: [{a[0]:.6f}, {a[1]:.6f}, {a[2]:.6f}],\n"
                f"    radius_m: [{r[0]:.6f}, {r[1]:.6f}, {r[2]:.6f}],\n"
                f"    weight: {self.weight:.4f}, ior: {self.ior:.4f},\n"
                f"    anisotropy: {self.anisotropy:.4f},\n"
                f"    method: SssMethod::{self.method},\n}};\n")


# ------------------------------------------------------------------- presets
# Artistic starting points (radius = mean-free-path scale, metres).
ADVANCED_PRESETS = {
    "skin":      dict(albedo=(0.80, 0.45, 0.35), radius=(0.0012, 0.00045, 0.00025), ior=1.4),
    "skin_deep": dict(albedo=(0.55, 0.32, 0.24), radius=(0.0010, 0.00040, 0.00022), ior=1.4),
    "wax":       dict(albedo=(0.95, 0.75, 0.45), radius=(0.004, 0.002, 0.001), ior=1.45),
    "candle":    dict(albedo=(0.98, 0.85, 0.60), radius=(0.006, 0.003, 0.0015), ior=1.45),
    "marble":    dict(albedo=(0.90, 0.90, 0.88), radius=(0.0025, 0.0025, 0.0025), ior=1.5),
    "alabaster": dict(albedo=(0.95, 0.90, 0.82), radius=(0.004, 0.0035, 0.003), ior=1.5),
    "jade":      dict(albedo=(0.25, 0.65, 0.40), radius=(0.0008, 0.0018, 0.0011), ior=1.55),
    "milk":      dict(albedo=(0.98, 0.95, 0.90), radius=(0.0015, 0.0014, 0.0013),
                      ior=1.35, anisotropy=0.6),
    "soap":      dict(albedo=(0.92, 0.88, 0.80), radius=(0.003, 0.0025, 0.002), ior=1.45),
    "grape":     dict(albedo=(0.45, 0.55, 0.30), radius=(0.002, 0.0025, 0.0015), ior=1.4),
    "leaf":      dict(albedo=(0.30, 0.60, 0.25), radius=(0.0006, 0.0012, 0.0005), ior=1.42),
    "teeth":     dict(albedo=(0.92, 0.88, 0.78), radius=(0.0012, 0.0010, 0.0008), ior=1.6),
}


def advanced_sss(preset="skin", **overrides):
    """One-liner: ``advanced_sss("wax", anisotropy=0.4, scale=2.0)``."""
    if preset not in ADVANCED_PRESETS:
        raise ValueError(f"unknown SSS preset {preset!r}; "
                         f"choose from {sorted(ADVANCED_PRESETS)}")
    data = dict(ADVANCED_PRESETS[preset])
    data.update(overrides)
    return AdvancedSSSParams(**data)


def blend_params(a, b, t):
    """Interpolate two materials; radius in log space (perceptual)."""
    t = _num(t, "t", lo=0.0, hi=1.0)
    if a.method != b.method:
        raise ValueError("blend_params needs matching methods")
    return AdvancedSSSParams(
        albedo=_lerp3(a.albedo, b.albedo, t),
        radius=tuple(math.exp(math.log(a.radius[c]) * (1 - t)
                              + math.log(b.radius[c]) * t) for c in range(3)),
        scale=a.scale + (b.scale - a.scale) * t,
        weight=a.weight + (b.weight - a.weight) * t,
        ior=a.ior + (b.ior - a.ior) * t,
        anisotropy=a.anisotropy + (b.anisotropy - a.anisotropy) * t,
        method=a.method)


def layered_profile(r, layers):
    """Weighted sum of layer profiles: [(params, weight), ...]."""
    if not layers:
        raise ValueError("layers must be non-empty")
    out = [0.0] * 3
    for params, w in layers:
        w = _num(w, "layer weight", lo=0.0)
        prof = params.profile(r)
        for c in range(3):
            out[c] += w * prof[c]
    return tuple(out)


# -------------------------------------------------------------- random walk

@dataclass(frozen=True)
class AdvancedWalkResult:
    reflectance: tuple
    transmittance: tuple
    absorbed: tuple
    mean_exit_radius: tuple
    mean_bounces: float
    mean_path_length: float
    unresolved: float
    samples: int
    method: str
    incidence_deg: float
    exit_points: tuple = field(default=(), repr=False)

    def to_dict(self):
        return {"reflectance": list(self.reflectance),
                "transmittance": list(self.transmittance),
                "absorbed": list(self.absorbed),
                "mean_exit_radius": list(self.mean_exit_radius),
                "mean_bounces": self.mean_bounces,
                "mean_path_length": self.mean_path_length,
                "unresolved": self.unresolved, "samples": self.samples,
                "method": self.method, "incidence_deg": self.incidence_deg}


def walk_advanced(params, thickness=0.004, samples=2000, seed=1,
                  incidence_deg=0.0, max_bounces=1000, collect_exits=False):
    """Monte-Carlo random walk through a slab, oblique entry allowed.

    Photons refract in (Snell + Fresnel), step exponentially, scatter by
    HG(anisotropy), lose weight to absorption (implicit capture), reflect
    internally by Fresnel, exit as reflectance/transmittance.  Works for
    every method's coefficients; fixed-radius mode uses its own sigma.
    """
    if not isinstance(params, AdvancedSSSParams):
        raise ValueError("params must be AdvancedSSSParams")
    thickness = _num(thickness, "thickness", lo=1e-9)
    samples = int(_num(samples, "samples", lo=1))
    max_bounces = int(_num(max_bounces, "max_bounces", lo=1))
    theta = math.radians(_num(incidence_deg, "incidence_deg", lo=0.0, hi=89.0))
    sigma_s, _, sigma_t = params.coefficients()
    rng = random.Random(seed)
    # Entry: Fresnel at incidence, Snell refraction into the slab (+Z down).
    cos_i = math.cos(theta)
    f_entry = fresnel_dielectric(cos_i, 1.0, params.ior)
    sin_t = math.sin(theta) / params.ior
    entry_dir = (sin_t, 0.0, math.sqrt(max(0.0, 1.0 - sin_t * sin_t)))
    refl, trans = [0.0] * 3, [0.0] * 3
    radius_sum, radius_w = [0.0] * 3, [0.0] * 3
    bounces = path = unresolved = 0.0
    exits = []
    for c in range(3):
        albedo_c = sigma_s[c] / sigma_t[c] if sigma_t[c] > 0 else 0.0
        for _ in range(samples):
            refl[c] += f_entry
            weight = 1.0 - f_entry
            pos = [0.0, 0.0, 0.0]
            direction = entry_dir
            for _b in range(max_bounces):
                step = -math.log(1.0 - rng.random()) / sigma_t[c]
                if abs(direction[2]) < 1e-12:
                    t_bound = math.inf
                elif direction[2] > 0:
                    t_bound = (thickness - pos[2]) / direction[2]
                else:
                    t_bound = -pos[2] / direction[2]
                if step < t_bound:
                    for i in range(3):
                        pos[i] += direction[i] * step
                    path += step
                    weight *= albedo_c
                    bounces += 1
                    if weight < 0.05:  # Russian roulette
                        if rng.random() < 0.1:
                            weight /= 0.1
                        else:
                            weight = 0.0
                            break
                    direction = sample_hg_direction(direction,
                                                    params.anisotropy, rng)
                    continue
                path += t_bound
                for i in range(3):
                    pos[i] += direction[i] * t_bound
                normal = (0.0, 0.0, 1.0 if direction[2] > 0 else -1.0)
                if rng.random() < fresnel_dielectric(abs(direction[2]),
                                                     params.ior, 1.0):
                    direction = (direction[0], direction[1], -direction[2])
                    pos[2] -= normal[2] * 1e-9
                    continue
                if pos[2] >= thickness - 1e-9:
                    trans[c] += weight
                else:
                    refl[c] += weight
                    lateral = math.hypot(pos[0], pos[1])
                    radius_sum[c] += weight * lateral
                    radius_w[c] += weight
                if collect_exits and len(exits) < 6000:
                    exits.append((pos[0], pos[1], c, weight))
                weight = 0.0
                break
            else:
                unresolved += weight
    n = float(samples)
    reflectance = tuple(v / n for v in refl)
    transmittance = tuple(v / n for v in trans)
    return AdvancedWalkResult(
        reflectance=reflectance, transmittance=transmittance,
        absorbed=tuple(1.0 - reflectance[c] - transmittance[c] for c in range(3)),
        mean_exit_radius=tuple(radius_sum[c] / radius_w[c] if radius_w[c] > 0
                               else 0.0 for c in range(3)),
        mean_bounces=bounces / (3.0 * n), mean_path_length=path / (3.0 * n),
        unresolved=unresolved / (3.0 * n), samples=samples,
        method=params.method, incidence_deg=float(incidence_deg),
        exit_points=tuple(exits))


# ------------------------------------------------------------------- shading

def bssrdf(params, r, cos_i=1.0, cos_o=1.0):
    """Jensen BSSRDF S = Ft(wi) * Rd(r) * Ft(wo) / pi  (1/m^2, RGB)."""
    cos_i = _num(cos_i, "cos_i", lo=0.0, hi=1.0)
    cos_o = _num(cos_o, "cos_o", lo=0.0, hi=1.0)
    ft_i = 1.0 - fresnel_dielectric(cos_i, 1.0, params.ior)
    ft_o = 1.0 - fresnel_dielectric(cos_o, 1.0, params.ior)
    prof = params.profile(r)
    return tuple(params.weight * ft_i * ft_o * prof[c] / math.pi
                 for c in range(3))


def gather_irradiance(params, samples):
    """Profile-convolve light samples: [(offset_m, irradiance_rgb, area_m2)].

    Returns outgoing RGB = sum Rd(|offset|) * E * area (diffusion approx).
    """
    out = [0.0] * 3
    for offset, irradiance, area in samples:
        r = math.hypot(offset[0], offset[1]) if isinstance(offset, (tuple, list)) \
            else abs(float(offset))
        irr = _v3(irradiance, "irradiance")
        area = _num(area, "area", lo=0.0)
        prof = params.profile(r)
        for c in range(3):
            out[c] += prof[c] * irr[c] * area
    return tuple(params.weight * v for v in out)


def transmission_shade(normal, view, light_dir, params, thickness,
                       light_color=(1.0, 1.0, 1.0)):
    """Backlit glow: light behind a thin slab, seen through it.

    ``light_dir`` points *toward* the light.  Strength = approx
    transmittance(thickness) x HG phase toward the viewer x alignment of
    light behind the surface; anisotropy forward-scatter brightens it.
    """
    n, v, l = _norm(normal, "normal"), _norm(view, "view"), _norm(light_dir, "light_dir")
    thickness = _num(thickness, "thickness", lo=0.0)
    light = _v3(light_color, "light_color")
    _, trans = params.approx_reflectance_transmittance(thickness)
    behind = max(0.0, -_dot(n, l))            # light on far side
    cos_scatter = max(-1.0, min(1.0, _dot(tuple(-x for x in l), v)))
    phase_gain = min(4.0, 4.0 * math.pi
                     * henyey_greenstein(cos_scatter, params.anisotropy))
    return tuple(params.weight * trans[c] * behind * phase_gain * light[c]
                 for c in range(3))


def shade_sss(normal, view, light_dir, params, thickness=0.004,
              light_color=(1.0, 1.0, 1.0)):
    """Raster SSS term: radius-wrapped diffuse gain + backlit transmission.

    Only the SSS *gain* over plain Lambert is returned, so agents can add
    it to their diffuse lobe without double-counting.
    """
    n, v, l = _norm(normal, "normal"), _norm(view, "view"), _norm(light_dir, "light_dir")
    light = _v3(light_color, "light_color")
    alb = params.effective_albedo()
    cos_nl = _dot(n, l)
    out = []
    trans = transmission_shade(n, v, l, params, thickness, light)
    for c in range(3):
        d = params.effective_radius()[c]
        wrap = d / (d + thickness) * 0.9      # wider radius -> wider wrap
        wrapped = max(0.0, (cos_nl + wrap) / (1.0 + wrap))
        gain = max(0.0, wrapped - max(0.0, cos_nl))
        out.append(params.weight * alb[c] * gain * light[c] + trans[c])
    return tuple(out)


# ------------------------------------------------------- separable screen SSS

def separable_kernel_1d(params, radius_px=(8.0, 4.0, 2.0), taps=17):
    """Per-channel normalized 1D blur kernel (list of RGB weights).

    Kernel shape follows the Burley profile falloff at pixel scale, so
    red blurs wider than blue for skin-like radii.  ``radius_px`` is the
    red-channel-equivalent width per channel in pixels.
    """
    taps = int(_num(taps, "taps", lo=3, hi=129))
    if taps % 2 == 0:
        raise ValueError("taps must be odd")
    widths = _v3(radius_px, "radius_px")
    if any(w <= 0 for w in widths):
        raise ValueError("radius_px channels must be > 0")
    half = taps // 2
    kernel = []
    for i in range(-half, half + 1):
        row = []
        for c in range(3):
            x = abs(i) / widths[c]
            row.append((math.exp(-x) + math.exp(-x / 3.0)) if i != 0 else 2.0)
        kernel.append(row)
    for c in range(3):
        total = sum(row[c] for row in kernel)
        for row in kernel:
            row[c] /= total
    return [tuple(row) for row in kernel]


def separable_blur_rgb(image, params, radius_px=(8.0, 4.0, 2.0), taps=17):
    """Two-pass separable blur of an HxWx3 nested-list image (edge clamp)."""
    if not image or not image[0]:
        raise ValueError("image must be non-empty HxWx3")
    h, w = len(image), len(image[0])
    kernel = separable_kernel_1d(params, radius_px, taps)
    half = taps // 2

    def blur_pass(src, horizontal):
        dst = [[[0.0] * 3 for _ in range(w)] for _ in range(h)]
        for y in range(h):
            for x in range(w):
                acc = [0.0] * 3
                for k, weights in enumerate(kernel):
                    off = k - half
                    sx = min(w - 1, max(0, x + off)) if horizontal else x
                    sy = y if horizontal else min(h - 1, max(0, y + off))
                    px = src[sy][sx]
                    for c in range(3):
                        acc[c] += weights[c] * px[c]
                dst[y][x] = acc
        return dst

    blurred = blur_pass(blur_pass(image, True), False)
    return [[tuple(px) for px in row] for row in blurred]


# ------------------------------------------------------------------- quality

QUALITY_TIERS = {
    "draft":   {"method": "separable", "samples": 0, "taps": 9},
    "preview": {"method": "burley", "samples": 0, "taps": 17},
    "final":   {"method": "random_walk", "samples": 4000, "taps": 25},
    "hero":    {"method": "random_walk", "samples": 20000, "taps": 33},
}


def recommend_method(thickness, radius_m, realtime=False):
    """Pick a method from thickness/radius ratio and realtime need."""
    thickness = _num(thickness, "thickness", lo=0.0)
    radius_m = _num(radius_m, "radius_m", lo=1e-9)
    ratio = thickness / radius_m
    if realtime:
        return {"method": "separable", "reason": "realtime screen-space blur",
                "thickness_over_radius": ratio}
    if ratio < 0.5:
        return {"method": "random_walk",
                "reason": "thin/backlit: diffusion profiles leak, walk it",
                "thickness_over_radius": ratio}
    if ratio > 8.0:
        return {"method": "burley",
                "reason": "thick: profile gather is accurate and cheap",
                "thickness_over_radius": ratio}
    return {"method": "random_walk_fixed_radius",
            "reason": "mid thickness: fixed radius keeps scale predictable",
            "thickness_over_radius": ratio}
