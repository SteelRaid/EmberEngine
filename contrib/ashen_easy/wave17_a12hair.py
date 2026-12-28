"""Wave17 A12 sub1: production strand shading on top of ``hair_bsdf``.

The existing module evaluates one fibre at a time (Marschner/Chiang
R/TT/TRT/residual/multiple-scattering).  A groom in a video needs the
same physics for tens of thousands of strand points per frame, plus
the art-direction terms a single-fibre BSDF cannot express.  This
module adds exactly that layer, as an easy API::

    from wave17_a12hair import shade_groom, strand_occlusion

    rgb = shade_groom(strands, "brown", camera=(0, -6.6, 2.65),
                      lights=[((-0.45, -0.55, 0.75), (2.6, 2.4, 2.15)),
                              ((0.6, 0.8, 0.4), (0.5, 0.65, 0.9))],
                      root_shadow=0.55, tip_lighten=0.35,
                      grey_fraction=0.06, wetness=0.0)
    # rgb: float array (strands, points, 3), linear HDR

What is new here (not in ``hair_bsdf``):

* **Vectorised Marschner** -- the identical R/TT/TRT/residual/MS
  formulas evaluated for a whole groom at once (numpy).  With every
  extra term at zero and one unit light it reproduces
  ``hair_bsdf.shade_strands`` to float precision; the tests pin that.
* **Multiple lights** (sun + rim/fill/back) in one call.
* **Along-strand art direction** -- root shadowing (ambient occlusion
  that fades root->tip), a melanin gradient (darker roots, lighter
  tips), and tip lightening.
* **Per-strand variation** -- melanin spread (seeded) and a grey
  fraction: a deterministic subset of strands goes grey (low melanin,
  higher roughness), like real salt-and-pepper hair.
* **Wet look** -- wetness darkens absorption, tightens longitudinal
  and radial roughness (sharper, clumpier shine) in one knob.
* **Kajiya-Kay anisotropic bands** -- two shifted specular bands
  (untinted primary, pigment-tinted secondary) layered over the
  Marschner lobes, the classic game-hair highlight pair.
* **Rim / translucency** -- forward-scatter glow when a light sits
  behind the groom, plus a hemisphere ambient term.
* **Density occlusion** -- ``strand_occlusion`` measures local strand
  density on a voxel grid and returns a per-point occlusion factor
  (dense roots/underlayers darker), feedable back into ``shade_groom``.
* **Taper alpha** -- ``strand_alpha`` for rasterising tapered strands.

Honest limits: still a direct-lighting strand model -- no strand
self-shadowing maps, no volumetric multiple scattering between
strands (the MS lobe + density occlusion approximate it), children
strands are shaded as real strands but only guides are simulated
upstream.  Z-up world, tangents root->tip, light/view directions
point *toward* light/camera, matching ``hair_bsdf``.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from .hair_bsdf import HairParams, absorption, hair_material
except ImportError:  # flat import, like the other ashen_easy modules
    from hair_bsdf import HairParams, absorption, hair_material

__all__ = [
    "Wave17HairError", "StrandShading", "shade_groom", "strand_occlusion",
    "strand_alpha", "WAVE17_A12HAIR_LIMITS", "cheat_sheet",
]

WAVE17_A12HAIR_LIMITS = (
    "direct-lighting strand model: no strand shadow maps",
    "multiple scattering is the Chiang-style fill lobe + density "
    "occlusion, not volumetric inter-strand transport",
    "Kajiya-Kay bands are an art-direction layer over Marschner, "
    "not part of the physical BSDF",
    "only guide strands are simulated upstream; children are "
    "interpolated geometry shaded as real strands",
)

_EUMELANIN = np.array([0.419, 0.697, 1.370])
_PHEOMELANIN = np.array([0.187, 0.400, 1.050])


class Wave17HairError(ValueError):
    """A mistake with the fix written into the message."""


def _num(value, name, lo=None, hi=None):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise Wave17HairError(
            f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(value):
        raise Wave17HairError(f"{name} must be finite, got {value!r}")
    if lo is not None and value < lo:
        raise Wave17HairError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise Wave17HairError(f"{name} must be <= {hi}, got {value}")
    return value


class StrandShading:
    """Art-direction knobs for ``shade_groom`` (all optional).

    Defaults are a groom-ready look; set every field to 0 for the
    pure physical BSDF.  ``seed`` fixes melanin variation and which
    strands go grey, so a video groom does not flicker frame to frame.
    """

    FIELDS = ("root_shadow", "tip_lighten", "melanin_gradient",
              "melanin_variation", "grey_fraction", "wetness",
              "kajiya_kay", "rim", "ambient", "seed")

    def __init__(self, root_shadow=0.55, tip_lighten=0.30,
                 melanin_gradient=0.35, melanin_variation=0.30,
                 grey_fraction=0.0, wetness=0.0, kajiya_kay=0.35,
                 rim=0.25, ambient=0.10, seed=7):
        self.root_shadow = _num(root_shadow, "root_shadow", 0, 1)
        self.tip_lighten = _num(tip_lighten, "tip_lighten", 0, 1)
        self.melanin_gradient = _num(
            melanin_gradient, "melanin_gradient", 0, 1)
        self.melanin_variation = _num(
            melanin_variation, "melanin_variation", 0, 1)
        self.grey_fraction = _num(grey_fraction, "grey_fraction", 0, 1)
        self.wetness = _num(wetness, "wetness", 0, 1)
        self.kajiya_kay = _num(kajiya_kay, "kajiya_kay", 0, 2)
        self.rim = _num(rim, "rim", 0, 2)
        self.ambient = _num(ambient, "ambient", 0, 2)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise Wave17HairError(f"seed must be an integer, got {seed!r}")
        self.seed = seed

    def as_dict(self):
        return {f: getattr(self, f) for f in self.FIELDS}

    def replace(self, **changes):
        unknown = set(changes) - set(self.FIELDS)
        if unknown:
            raise Wave17HairError(
                f"unknown StrandShading field(s): "
                f"{', '.join(sorted(unknown))}; fields: "
                f"{', '.join(self.FIELDS)}")
        data = self.as_dict()
        data.update(changes)
        return StrandShading(**data)


def _as_strand_array(strands):
    """List of point-lists (equal length) or (S, P, 3) array -> array."""
    arr = np.asarray(strands, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[1] < 2 \
            or arr.shape[0] < 1:
        raise Wave17HairError(
            "strands must be a list of equal-length point lists or an "
            f"(S, P>=2, 3) array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise Wave17HairError("strands contain non-finite points")
    return arr


def _tangents(pts):
    tan = np.empty_like(pts)
    tan[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    tan[:, 0] = pts[:, 1] - pts[:, 0]
    tan[:, -1] = pts[:, -1] - pts[:, -2]
    n = np.linalg.norm(tan, axis=2, keepdims=True)
    bad = (n[..., 0] < 1e-12)
    tan = tan / np.maximum(n, 1e-12)
    if bad.any():                      # degenerate segment: hang down
        tan[bad] = (0.0, 0.0, -1.0)
    return tan


def _longitudinal(theta_h, alpha, beta):
    v = (0.726 * beta + 0.812 * beta ** 2 + 3.7 * beta ** 20) ** 2
    v = np.maximum(v, 1e-6)
    d = theta_h - alpha
    return np.exp(-d * d / (2.0 * v)) / np.sqrt(2.0 * np.pi * v)


def _azimuthal(phi, centre, sigma):
    d = np.abs((phi - centre + np.pi) % (2.0 * np.pi) - np.pi)
    return np.exp(-d * d / (2.0 * sigma * sigma)) \
        / (np.sqrt(2.0 * np.pi) * sigma) * 0.5


def _fresnel(cos_theta, eta):
    cos_theta = np.clip(cos_theta, 0.0, 1.0)
    sin2_t = (1.0 - cos_theta ** 2) / (eta * eta)
    cos_t = np.sqrt(np.maximum(1.0 - sin2_t, 0.0))
    rs = (cos_theta - eta * cos_t) / (cos_theta + eta * cos_t)
    rp = (eta * cos_theta - cos_t) / (eta * cos_theta + cos_t)
    return np.where(sin2_t >= 1.0, 1.0, 0.5 * (rs * rs + rp * rp))


def _parse_lights(lights):
    if lights is None:
        return [((0.0, -1.0, 0.4), (1.0, 1.0, 1.0))]
    out = []
    for item in lights:
        if isinstance(item, dict):
            direction, color = item["direction"], item.get(
                "color", (1.0, 1.0, 1.0))
        else:
            direction, color = item
        d = np.asarray(direction, dtype=float).reshape(3)
        c = np.asarray(color, dtype=float).reshape(3)
        if not (np.all(np.isfinite(d)) and np.all(np.isfinite(c))):
            raise Wave17HairError(f"light must be finite, got {item!r}")
        n = np.linalg.norm(d)
        if n < 1e-12:
            raise Wave17HairError("light direction must be non-zero")
        if (c < 0).any():
            raise Wave17HairError("light color must be >= 0")
        out.append((d / n, c))
    if not out:
        raise Wave17HairError("lights must contain at least one light")
    return out


def shade_groom(strands, material="brown", camera=(0.0, -6.0, 2.0),
                lights=None, shading=None, occlusion=None,
                return_lobes=False, **shading_overrides):
    """Shade a whole groom: (S, P, 3) linear HDR RGB per strand point.

    ``material`` is a ``hair_bsdf`` preset name or ``HairParams``.
    ``lights`` is a list of ``(direction_toward_light, linear_color)``
    (or dicts).  ``shading`` is a ``StrandShading``; keyword overrides
    (``wetness=0.8`` etc.) replace its fields.  ``occlusion`` is an
    optional (S, P) factor from ``strand_occlusion``.
    """
    pts = _as_strand_array(strands)
    s_count, p_count, _ = pts.shape
    if isinstance(material, str):
        params = hair_material(material)
    elif isinstance(material, HairParams):
        params = material
    elif isinstance(material, dict):
        params = HairParams.from_dict(material)
    else:
        raise Wave17HairError(
            f"material must be a preset name or HairParams, "
            f"got {material!r}")
    look = shading if shading is not None else StrandShading()
    if not isinstance(look, StrandShading):
        raise Wave17HairError(
            f"shading must be StrandShading, got {type(look).__name__}")
    if shading_overrides:
        look = look.replace(**shading_overrides)
    cam = np.asarray(camera, dtype=float).reshape(3)
    if not np.all(np.isfinite(cam)):
        raise Wave17HairError(f"camera must be finite, got {camera!r}")
    light_list = _parse_lights(lights)

    tan = _tangents(pts)                                   # (S,P,3)
    view = cam[None, None, :] - pts
    view /= np.maximum(np.linalg.norm(view, axis=2, keepdims=True),
                       1e-12)
    along = np.linspace(0.0, 1.0, p_count)[None, :]        # (1,P)

    # ---- per-strand pigment: variation + grey subset (seeded) ----
    rng = np.random.default_rng(look.seed)
    melanin = np.full(s_count, params.melanin)
    redness = np.full(s_count, params.redness)
    rough = np.full(s_count, params.roughness)
    radial_r = np.full(s_count, params.radial_roughness)
    variation = max(look.melanin_variation, params.melanin_variation)
    if variation > 0:
        g = np.clip(rng.normal(0.0, 1.0, s_count), -2.5, 2.5)
        melanin = np.clip(
            (melanin + 0.04) * np.exp(0.55 * variation * g) - 0.04,
            0.0, 1.0)
    grey = np.zeros(s_count, bool)
    if look.grey_fraction > 0:
        grey = rng.random(s_count) < look.grey_fraction
        melanin = np.where(grey, np.minimum(melanin, 0.10), melanin)
        redness = np.where(grey, 0.05, redness)
        rough = np.where(grey, np.minimum(rough + 0.15, 1.0), rough)
        radial_r = np.where(grey, np.minimum(radial_r + 0.15, 1.0),
                            radial_r)

    # ---- per-point absorption: gradient + tip lighten + wetness ----
    grad = (1.0 + 0.5 * look.melanin_gradient) \
        - look.melanin_gradient * along                    # (1,P)
    melanin_pt = np.clip(melanin[:, None] * grad, 0.0, 1.0)  # (S,P)
    if params.color is not None:
        sigma = np.broadcast_to(
            np.asarray(absorption(params)), (s_count, p_count, 3)).copy()
        # gradient/tip lighten scale dye strength; grey strands fade
        # toward a neutral grey absorption.
        scale = grad * (1.0 - 0.55 * look.tip_lighten * along)
        sigma = sigma * scale[:, :, None]
        if grey.any():
            sigma[grey] = sigma[grey] * 0.25 + 0.10
    else:
        eu = melanin_pt * (1.0 - redness[:, None])
        ph = melanin_pt * redness[:, None]
        sigma = eu[:, :, None] * _EUMELANIN \
            + ph[:, :, None] * _PHEOMELANIN
        sigma = sigma * (1.0 - 0.45 * look.tip_lighten * along)[:, :, None]
    sigma = sigma * (1.0 + 0.9 * look.wetness)
    trans = np.exp(-3.0 * sigma)                           # (S,P,3)

    rough_pt = np.clip(rough[:, None]
                       * (1.0 - 0.55 * look.wetness), 0.01, 1.0)
    radial_pt = np.clip(radial_r[:, None]
                        * (1.0 - 0.30 * look.wetness), 0.01, 1.0)
    radial_sigma = 0.18 + 1.15 * radial_pt

    # root AO + density occlusion: hits diffuse-ish lobes hardest,
    # the cuticle R glint only partially (shine survives in shadow).
    ao = 1.0 - look.root_shadow * np.exp(-along / 0.18)    # (1,P)
    if occlusion is not None:
        occ = np.asarray(occlusion, dtype=float)
        if occ.shape != (s_count, p_count):
            raise Wave17HairError(
                f"occlusion must have shape {(s_count, p_count)}, "
                f"got {occ.shape}")
        ao = ao * np.clip(occ, 0.0, 1.0)
    ao_soft = 1.0 - 0.35 * (1.0 - ao)                      # for R/TRT

    cut = math.radians(params.cuticle_angle_deg)
    sin_o = np.clip(np.sum(view * tan, axis=2), -1.0, 1.0)
    theta_o = np.arcsin(sin_o)
    cos_o = np.cos(theta_o)

    lobes = {name: np.zeros((s_count, p_count, 3))
             for name in ("R", "TT", "TRT", "residual",
                          "multiple_scattering", "kajiya_kay", "rim")}
    for light_dir, light_color in light_list:
        wi = np.broadcast_to(light_dir, (s_count, p_count, 3))
        sin_i = np.clip(np.sum(wi * tan, axis=2), -1.0, 1.0)
        theta_i = np.arcsin(sin_i)
        cos_i = np.cos(theta_i)
        denom = np.maximum(cos_i * cos_o, 1e-9)
        cos_phi = np.clip(
            (np.sum(wi * view, axis=2) - sin_i * sin_o) / denom,
            -1.0, 1.0)
        phi = np.where((cos_o < 1e-6) | (cos_i < 1e-6), 0.0,
                       np.arccos(cos_phi))
        theta_h = 0.5 * (theta_i + theta_o)
        theta_d = 0.5 * (theta_o - theta_i)
        cos_d = np.maximum(np.cos(theta_d), 0.05)
        eta_p = np.sqrt(np.maximum(
            params.ior ** 2 - np.sin(theta_d) ** 2, 1.0)) / cos_d
        gamma = np.where(phi <= np.pi / 2, 0.5 * phi,
                         0.5 * (np.pi - phi) + 0.35)
        fres = np.clip(_fresnel(
            np.cos(np.clip(gamma, 0.0, 1.45)) * cos_d, eta_p),
            0.0, 0.95)                                     # (S,P)

        atten = {
            "R": np.repeat(fres[:, :, None], 3, axis=2),
            "TT": (1 - fres)[:, :, None] ** 2 * trans,
            "TRT": (1 - fres)[:, :, None] ** 2 * fres[:, :, None]
                   * trans ** 2,
            "residual": (1 - fres)[:, :, None] ** 2 * fres[:, :, None]
                        * trans ** 3,
        }
        spec = (("R", -2.0 * cut, rough_pt, 0.0, radial_sigma * 0.85),
                ("TT", cut, rough_pt * 0.5, np.pi, radial_sigma * 1.25),
                ("TRT", 4.0 * cut, rough_pt * 2.0, 2.55,
                 radial_sigma * 0.95),
                ("residual", 6.0 * cut, rough_pt * 2.6, np.pi,
                 radial_sigma * 1.8))
        for name, alpha, beta, phi_c, phi_s in spec:
            k = _longitudinal(theta_h, alpha,
                              np.minimum(beta, 1.0)) \
                * _azimuthal(phi, phi_c, phi_s) / (cos_d * cos_d)
            factor = ao_soft if name in ("R", "TRT") else ao
            lobes[name] += atten[name] * (k * factor)[:, :, None] \
                * light_color

        if params.multiple_scattering > 0:
            albedo = np.exp(-6.0 * sigma)
            forward = 0.55 + 0.45 * (0.5 - 0.5 * np.cos(phi))
            longi = np.exp(-theta_h ** 2 / 0.9)
            k = params.multiple_scattering * 0.18 * forward \
                * (0.5 + 0.5 * longi)
            lobes["multiple_scattering"] += albedo \
                * (k * ao)[:, :, None] * light_color

        if look.kajiya_kay > 0:
            # Two shifted anisotropic bands.  Shift direction: the
            # strand "normal" facing the viewer (perp to tangent).
            normal = view - tan * sin_o[:, :, None]
            normal /= np.maximum(
                np.linalg.norm(normal, axis=2, keepdims=True), 1e-12)
            half = view + wi
            half /= np.maximum(
                np.linalg.norm(half, axis=2, keepdims=True), 1e-12)
            power = np.clip(90.0 * (1.0 - rough_pt) ** 2 + 8.0, 8, 120)
            kk = np.zeros((s_count, p_count, 3))
            for shift, tint, weight in ((-0.10, None, 1.0),
                                        (0.16, trans, 0.55)):
                shifted = tan + shift * normal
                shifted /= np.maximum(
                    np.linalg.norm(shifted, axis=2, keepdims=True),
                    1e-12)
                sin_th = np.clip(np.sum(shifted * half, axis=2),
                                 -1.0, 1.0)
                band = np.sqrt(np.maximum(1.0 - sin_th ** 2, 0.0)) \
                    ** power
                band = band * np.maximum(np.sum(normal * wi, axis=2),
                                         0.0) ** 0.5
                colour = np.ones((s_count, p_count, 3)) if tint is None \
                    else tint
                kk += colour * (band * weight)[:, :, None]
            lobes["kajiya_kay"] += kk * (0.16 * look.kajiya_kay
                                         * ao_soft)[:, :, None] \
                * light_color

        if look.rim > 0:
            # Forward scatter: light behind the groom, viewer in front.
            forward = np.maximum(-np.sum(wi * view, axis=2), 0.0) ** 3
            edge = np.sqrt(np.maximum(1.0 - sin_o ** 2, 0.0))
            lobes["rim"] += trans * (forward * edge * 0.55 * look.rim
                                     * ao)[:, :, None] * light_color

    if look.ambient > 0:
        # Hemisphere ambient on the viewer-facing strand normal.
        normal = view - tan * sin_o[:, :, None]
        normal /= np.maximum(
            np.linalg.norm(normal, axis=2, keepdims=True), 1e-12)
        hemi = 0.5 + 0.5 * normal[:, :, 2]
        sky = np.array([0.55, 0.65, 0.85])
        ground = np.array([0.30, 0.27, 0.23])
        amb_colour = ground + (sky - ground) * hemi[:, :, None]
        albedo = np.exp(-4.0 * sigma)
        lobes["multiple_scattering"] += albedo * amb_colour \
            * (look.ambient * 0.35 * ao)[:, :, None]

    total = sum(lobes.values())
    total = np.maximum(total, 0.0)
    if return_lobes:
        lobes["total"] = total
        lobes["grey_strands"] = grey
        lobes["ao"] = np.broadcast_to(ao, (s_count, p_count)).copy()
        return total, lobes
    return total


def strand_occlusion(strands, cell=0.12, strength=0.55):
    """Per-point occlusion from local strand density, in (0, 1].

    Points are binned on a voxel grid of ``cell`` metres; a point
    surrounded by many other strand points (roots, underlayers) gets
    a lower factor.  Feed the result to ``shade_groom(occlusion=...)``.
    """
    pts = _as_strand_array(strands)
    cell = _num(cell, "cell", lo=1e-4)
    strength = _num(strength, "strength", 0, 4)
    flat = pts.reshape(-1, 3)
    keys = np.floor(flat / cell).astype(np.int64)
    # Pack voxel coords into one int64 key (offsets keep it positive).
    span = keys.max(axis=0) - keys.min(axis=0) + 3
    if np.prod(span) > 2 ** 62:
        raise Wave17HairError("strands span too large for occlusion grid")
    shifted = keys - keys.min(axis=0) + 1
    packed = (shifted[:, 0] * span[1] + shifted[:, 1]) * span[2] \
        + shifted[:, 2]
    _, inverse, counts = np.unique(packed, return_inverse=True,
                                   return_counts=True)
    density = counts[inverse].astype(float)
    occ = 1.0 / (1.0 + strength * np.log1p(np.maximum(density - 1, 0)))
    return occ.reshape(pts.shape[:2])


def strand_alpha(along, taper=0.55, root_alpha=1.0):
    """Raster alpha along a strand: full at root, tapered at tip."""
    taper = _num(taper, "taper", 0, 1)
    root_alpha = _num(root_alpha, "root_alpha", 0, 1)
    t = np.clip(np.asarray(along, dtype=float), 0.0, 1.0)
    return root_alpha * (1.0 - taper * t ** 1.5)


def cheat_sheet():
    return (
        "ashen_easy wave17_a12hair cheat sheet (Z-up, root->tip)\n"
        "  shade_groom(strands, 'brown', camera=, lights=[(dir, rgb)],\n"
        "              root_shadow=, tip_lighten=, melanin_gradient=,\n"
        "              melanin_variation=, grey_fraction=, wetness=,\n"
        "              kajiya_kay=, rim=, ambient=, seed=)\n"
        "      -> (S,P,3) linear HDR; return_lobes=True for breakdown\n"
        "  StrandShading(...)  same knobs as an object, .replace(...)\n"
        "  strand_occlusion(strands, cell=, strength=) -> (S,P) in (0,1]\n"
        "  strand_alpha(along, taper=) -> root->tip raster alpha\n"
        "  extras all zero + one unit light == hair_bsdf.shade_strands"
    )
