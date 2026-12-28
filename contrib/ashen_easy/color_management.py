"""ashen_easy.color_management -- OCIO-style colour management math.

Stdlib only. This closes the audit gap "no OCIO / AgX / Filmic / exposure
at all" with analytic math an AI agent can call with plain tuples::

    from contrib.ashen_easy.color_management import view_transform, convert

    view_transform((0.18, 0.18, 0.18))                 # AgX, sRGB display
    view_transform((4.0, 0.2, 0.05), "Filmic", exposure=1.0, look="Punchy")
    convert((0.5, 0.2, 0.1), "ACEScg", "sRGB")         # primaries+transfer
    convert((1.0, 0.0, 0.0), "Linear Rec.2020", "Linear Rec.709")

Pipeline (Blender Color Management panel order): scene-linear pixel ->
exposure (stops, in linear) -> view transform (AgX / Filmic / Standard /
ACES / Reinhard / False Color / Raw) -> look -> gamma -> display encode
(sRGB / Rec.709 / Display P3 / Rec.2020 PQ / XYZ / None).

Honest scope: this is *not* PyOpenColorIO and does not load Blender's
OCIO LUTs, so results are not bit-identical to Blender. AgX uses the
published AgX inset/outset matrices, log2 encoding range and sigmoid
polynomial approximation; Filmic uses the same log encoding with a
calibrated logistic contrast curve (mid-grey 0.18 -> 0.50 display).
:func:`export_ocio_config` writes an OCIO v2 ``config.ocio`` plus
generated ``.spi1d`` LUTs expressing those transforms (colour-space
transfers included, all displays/looks as view variants); it is
verified to load in real PyOpenColorIO 2.6 and to match this module's
math when that package is available (see proof script), but this
module itself stays stdlib-only. :func:`parse_ocio_config` reads back
the names/views/roles of a config (a documented subset parser, not a
full OCIO implementation). ``.spi1d``/``.cube`` LUTs can be parsed and
applied with :func:`parse_lut`/:func:`apply_lut`, and
:func:`inverse_view_transform` inverts the display views back to
scene-linear. Transfer
functions (sRGB, Rec.709, PQ/ST 2084, HLG, ACEScct, ARRI LogC3 EI800,
Filmic Log) and primaries/white-point conversion (Bradford chromatic
adaptation) are the standard formulas. HLG is per-channel OETF only --
the scene-referred HLG OOTF (luminance-dependent) is not applied.
"""

from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional, Sequence

__all__ = [
    "ColorSpace", "ColorManagementSettings", "CDL",
    "COLOR_SPACES", "VIEWS", "LOOKS", "DISPLAYS",
    "list_color_spaces", "get_color_space", "convert", "convert_color",
    "rgb_to_xyz_matrix", "conversion_matrix",
    "chromatic_adaptation_matrix",
    "srgb_to_linear", "linear_to_srgb",
    "rec709_to_linear", "linear_to_rec709",
    "pq_to_linear", "linear_to_pq", "hlg_to_linear", "linear_to_hlg",
    "filmic_log_encode", "filmic_log_decode",
    "logc3_encode", "logc3_decode", "acescct_encode", "acescct_decode",
    "apply_exposure", "camera_exposure_gain", "apply_gamma",
    "white_balance", "white_balance_gains",
    "agx", "filmic", "aces_filmic", "reinhard", "false_color",
    "agx_glsl", "patch_agx_fragment",
    "view_transform", "tonemap", "apply_to_image",
    "cdl_apply", "cdl_to_cc", "cdl_from_cc", "cdls_to_ccc", "cdls_from_ccc",
    "export_ocio_config", "parse_ocio_config", "save_as_plan", "describe",
    "parse_lut", "apply_lut", "cube_lut_text", "inverse_view_transform",
]

# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(float(v))


def _pixel(px, name="pixel"):
    if isinstance(px, (str, bytes)) or not isinstance(px, Sequence):
        raise ValueError(
            f"{name} must be an (r, g, b) or (r, g, b, a) sequence, "
            f"got {px!r}. Example: {name}=(0.18, 0.18, 0.18).")
    vals = tuple(px)
    if len(vals) not in (3, 4) or not all(_is_num(v) for v in vals):
        raise ValueError(
            f"{name} must be 3 or 4 finite numbers, got {px!r}. "
            f"Example: {name}=(0.18, 0.18, 0.18).")
    return tuple(float(v) for v in vals)


def _scalar_or_pixel(v, fn, name):
    if _is_num(v):
        return fn(float(v))
    px = _pixel(v, name)
    return tuple(fn(c) for c in px[:3]) + px[3:]


def _signed_pow(c, e):
    return math.copysign(abs(c) ** e, c)


def _clamp01(v):
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def _norm_key(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _mat_vec(m, v):
    return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))


def _mat_mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


def _mat_inv(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-15:
        raise ValueError(f"singular 3x3 matrix {m!r}.")
    return tuple(tuple(x / det for x in row) for row in (
        (e * i - f * h, c * h - b * i, b * f - c * e),
        (f * g - d * i, a * i - c * g, c * d - a * f),
        (d * h - e * g, b * g - a * h, a * e - b * d)))


# --------------------------------------------------------------------------
# transfer functions (scalar or pixel; alpha passes through)
# --------------------------------------------------------------------------

def srgb_to_linear(v):
    """Exact sRGB EOTF: display sRGB -> linear. 0.5 -> 0.21404114.

    Negative (out-of-gamut) values extend the linear segment instead
    of clamping, matching OCIO ExponentWithLinearTransform, so
    colour-space round-trips preserve out-of-gamut colours.
    """
    def f(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return _scalar_or_pixel(v, f, "srgb")


def linear_to_srgb(v):
    """Exact sRGB OETF: linear -> display sRGB. 0.18 -> ~0.4614."""
    def f(c):
        if c == 1.0:
            return 1.0
        return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return _scalar_or_pixel(v, f, "linear")


def rec709_to_linear(v):
    """Rec.709 OETF inverse (display Rec.709 -> linear)."""
    def f(c):
        return c / 4.5 if c < 0.081 else ((c + 0.099) / 1.099) ** (1 / 0.45)
    return _scalar_or_pixel(v, f, "rec709")


def linear_to_rec709(v):
    """Rec.709 OETF: linear -> display Rec.709."""
    def f(c):
        return 4.5 * c if c < 0.018 else 1.099 * c ** 0.45 - 0.099
    return _scalar_or_pixel(v, f, "linear")


_PQ_M1, _PQ_M2 = 2610 / 16384, 2523 / 4096 * 128
_PQ_C1, _PQ_C2, _PQ_C3 = 3424 / 4096, 2413 / 128, 2392 / 128


def linear_to_pq(v, peak_nits=10000.0):
    """ST 2084 PQ encode. Input 1.0 == ``peak_nits`` (default 10000).

    So linear 0.1 at the default peak is 1000 nits -> PQ ~0.7518.
    """
    if not _is_num(peak_nits) or peak_nits <= 0:
        raise ValueError(f"peak_nits must be > 0, got {peak_nits!r}.")
    scale = float(peak_nits) / 10000.0

    def f(c):  # negatives mirror (out-of-gamut), like OCIO's builtin
        y = (abs(c) * scale) ** _PQ_M1
        return math.copysign(
            ((_PQ_C1 + _PQ_C2 * y) / (1 + _PQ_C3 * y)) ** _PQ_M2, c)
    return _scalar_or_pixel(v, f, "linear")


def pq_to_linear(v, peak_nits=10000.0):
    """ST 2084 PQ decode; inverse of :func:`linear_to_pq`."""
    if not _is_num(peak_nits) or peak_nits <= 0:
        raise ValueError(f"peak_nits must be > 0, got {peak_nits!r}.")
    scale = 10000.0 / float(peak_nits)

    def f(c):
        n = min(1.0, abs(c)) ** (1 / _PQ_M2)
        num = max(0.0, n - _PQ_C1)
        den = _PQ_C2 - _PQ_C3 * n
        out = (num / den) ** (1 / _PQ_M1) * scale if den > 0 else scale
        return math.copysign(out, c)
    return _scalar_or_pixel(v, f, "pq")


_HLG_A = 0.17883277
_HLG_B = 1 - 4 * _HLG_A
_HLG_C = 0.5 - _HLG_A * math.log(4 * _HLG_A)


def linear_to_hlg(v):
    """HLG OETF per channel (no OOTF; see module docstring)."""
    def f(c):
        a = abs(c)
        out = math.sqrt(3 * a) if a <= 1 / 12 \
            else _HLG_A * math.log(12 * a - _HLG_B) + _HLG_C
        return math.copysign(out, c)
    return _scalar_or_pixel(v, f, "linear")


def hlg_to_linear(v):
    """HLG inverse OETF per channel."""
    def f(c):
        a = abs(c)
        out = a * a / 3 if a <= 0.5 \
            else (math.exp((a - _HLG_C) / _HLG_A) + _HLG_B) / 12
        return math.copysign(out, c)
    return _scalar_or_pixel(v, f, "hlg")


# AgX / Filmic log encoding: 16.5 stops, -12.47393 .. +4.02607 EV.
LOG_MIN_EV, LOG_MAX_EV = -12.47393, 4.026069
LOG_RANGE = LOG_MAX_EV - LOG_MIN_EV  # 16.5


def filmic_log_encode(v):
    """Scene linear -> Filmic/AgX log code value 0..1 (0.18 -> ~0.606)."""
    def f(c):
        if c <= 0:
            return 0.0
        return _clamp01((math.log2(c) - LOG_MIN_EV) / LOG_RANGE)
    return _scalar_or_pixel(v, f, "linear")


def filmic_log_decode(v):
    """Filmic/AgX log code value -> scene linear."""
    def f(c):
        return 2.0 ** (_clamp01(c) * LOG_RANGE + LOG_MIN_EV)
    return _scalar_or_pixel(v, f, "log")


def logc3_encode(v):
    """ARRI LogC3 (EI 800) encode, linear -> log code value."""
    a, b, c_, d, e, f_ = 5.555556, 0.052272, 0.247190, 0.385537, \
        5.367655, 0.092809
    cut = 0.010591

    def fn(x):
        return e * x + f_ if x <= cut else c_ * math.log10(a * x + b) + d
    return _scalar_or_pixel(v, fn, "linear")


def logc3_decode(v):
    """ARRI LogC3 (EI 800) decode, log code value -> linear."""
    a, b, c_, d, e, f_ = 5.555556, 0.052272, 0.247190, 0.385537, \
        5.367655, 0.092809
    cut_code = e * 0.010591 + f_

    def fn(x):
        return (x - f_) / e if x <= cut_code \
            else (10 ** ((x - d) / c_) - b) / a
    return _scalar_or_pixel(v, fn, "logc3")


def acescct_encode(v):
    """ACEScct encode (AP1 linear -> ACEScct code value)."""
    def f(c):
        if c <= 0.0078125:
            return 10.5402377416545 * c + 0.0729055341958355
        return (math.log2(c) + 9.72) / 17.52
    return _scalar_or_pixel(v, f, "linear")


def acescct_decode(v):
    """ACEScct decode (code value -> AP1 linear)."""
    def f(c):
        if c <= 0.155251141552511:
            return (c - 0.0729055341958355) / 10.5402377416545
        return 2.0 ** (c * 17.52 - 9.72)
    return _scalar_or_pixel(v, f, "acescct")


_TRANSFERS = {  # name -> (decode_to_linear, encode_from_linear)
    "linear": (lambda v: v, lambda v: v),
    "non-color": (lambda v: v, lambda v: v),
    "srgb": (srgb_to_linear, linear_to_srgb),
    "rec709": (rec709_to_linear, linear_to_rec709),
    "pq": (pq_to_linear, linear_to_pq),
    "hlg": (hlg_to_linear, linear_to_hlg),
    "filmic-log": (filmic_log_decode, filmic_log_encode),
    "logc3": (logc3_decode, logc3_encode),
    "acescct": (acescct_decode, acescct_encode),
    "gamma2.2": (lambda v: _scalar_or_pixel(
        v, lambda c: _signed_pow(c, 2.2), "gamma"),
        lambda v: _scalar_or_pixel(
            v, lambda c: _signed_pow(c, 1 / 2.2), "linear")),
    "gamma2.4": (lambda v: _scalar_or_pixel(
        v, lambda c: _signed_pow(c, 2.4), "gamma"),
        lambda v: _scalar_or_pixel(
            v, lambda c: _signed_pow(c, 1 / 2.4), "linear")),
}

# --------------------------------------------------------------------------
# colour spaces: primaries + white + transfer
# --------------------------------------------------------------------------

_D65 = (0.3127, 0.3290)
_ACES_WHITE = (0.32168, 0.33767)  # ~D60
_REC709_P = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))
_REC2020_P = ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046))
_P3_P = ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060))
_AP0_P = ((0.7347, 0.2653), (0.0, 1.0), (0.0001, -0.0770))
_AP1_P = ((0.713, 0.293), (0.165, 0.830), (0.128, 0.044))
_AWG3_P = ((0.684, 0.313), (0.221, 0.848), (0.0861, -0.102))


@dataclass(frozen=True)
class ColorSpace:
    """One named colour space: primaries (CIE xy), white xy, transfer."""

    name: str
    primaries: Optional[tuple] = None   # ((rx,ry),(gx,gy),(bx,by)) or None
    white: tuple = _D65
    transfer: str = "linear"
    aliases: tuple = ()
    description: str = ""

    @property
    def is_data(self):
        return self.transfer == "non-color"


_SPACES = [
    ColorSpace("Linear Rec.709", _REC709_P, _D65, "linear",
               ("linear", "scene linear", "linear srgb", "rec709 linear"),
               "Scene-linear working space (Blender default)."),
    ColorSpace("sRGB", _REC709_P, _D65, "srgb",
               ("srgb texture", "sRGB - Texture"),
               "Display/texture sRGB (exact piecewise transfer)."),
    ColorSpace("Rec.709", _REC709_P, _D65, "rec709",
               ("rec709 display", "bt709"),
               "Rec.709 primaries with Rec.709 OETF."),
    ColorSpace("Linear Rec.2020", _REC2020_P, _D65, "linear",
               ("rec2020 linear", "bt2020 linear"), "Wide-gamut linear."),
    ColorSpace("Rec.2020 PQ", _REC2020_P, _D65, "pq",
               ("bt2020 pq", "rec2020 pq", "hdr10"),
               "Rec.2020 primaries, ST 2084 PQ (1.0 = 10000 nits)."),
    ColorSpace("Rec.2020 HLG", _REC2020_P, _D65, "hlg",
               ("bt2020 hlg", "rec2020 hlg"), "Rec.2020 primaries, HLG OETF."),
    ColorSpace("Display P3", _P3_P, _D65, "srgb",
               ("p3-d65", "display-p3"), "Display P3 (sRGB transfer)."),
    ColorSpace("Linear P3", _P3_P, _D65, "linear",
               ("p3 linear", "linear p3-d65"), "Linear P3-D65."),
    ColorSpace("ACEScg", _AP1_P, _ACES_WHITE, "linear",
               ("ap1", "aces cg"), "ACEScg: AP1 primaries, linear."),
    ColorSpace("ACES2065-1", _AP0_P, _ACES_WHITE, "linear",
               ("ap0", "aces", "aces2065"), "ACES2065-1: AP0 primaries."),
    ColorSpace("ACEScct", _AP1_P, _ACES_WHITE, "acescct",
               ("aces cct",), "ACEScct: AP1 primaries, log transfer."),
    ColorSpace("XYZ", None, _D65, "linear",
               ("cie xyz", "ciexyz"), "CIE XYZ (Y = luminance)."),
    ColorSpace("Filmic Log", _REC709_P, _D65, "filmic-log",
               ("filmic log encoding",), "Blender Filmic log encoding."),
    ColorSpace("AgX Log", _REC709_P, _D65, "filmic-log",
               ("agx log encoding",),
               "AgX log encoding (after inset in the view transform)."),
    ColorSpace("ARRI LogC3", _AWG3_P, _D65, "logc3",
               ("logc3", "arri logc", "alexa logc3"),
               "ARRI LogC3 EI800, Alexa Wide Gamut primaries."),
    ColorSpace("Gamma 2.2", _REC709_P, _D65, "gamma2.2",
               ("gamma22",), "Rec.709 primaries, plain 2.2 gamma."),
    ColorSpace("Rec.1886", _REC709_P, _D65, "gamma2.4",
               ("rec1886", "bt1886"),
               "Rec.1886 display: Rec.709 primaries, 2.4 gamma EOTF."),
    ColorSpace("Linear CIE-XYZ E", None, (1 / 3, 1 / 3), "linear",
               ("xyz-e", "cie xyz e"),
               "CIE XYZ with equal-energy (E) white; Bradford-adapted "
               "when converting to/from D65 spaces."),
    ColorSpace("Non-Color", None, _D65, "non-color",
               ("raw", "noncolor", "none"),
               "Data pass-through: no transform, ever."),
]
COLOR_SPACES = tuple(s.name for s in _SPACES)
_SPACE_BY_KEY = {}
for _s in _SPACES:
    for _k in (_s.name,) + _s.aliases:
        _SPACE_BY_KEY[_norm_key(_k)] = _s


def list_color_spaces():
    """All colour-space names, e.g. ``['Linear Rec.709', 'sRGB', ...]``."""
    return list(COLOR_SPACES)


def get_color_space(name):
    """Resolve a name/alias (case/punctuation-insensitive) to ColorSpace."""
    if isinstance(name, ColorSpace):
        return name
    space = _SPACE_BY_KEY.get(_norm_key(name))
    if space is None:
        raise ValueError(
            f"unknown colour space {name!r}. Available: "
            f"{', '.join(COLOR_SPACES)}. Example: 'ACEScg'.")
    return space


def _xy_to_xyz(xy):
    x, y = xy
    if y == 0:
        raise ValueError(f"chromaticity y must be non-zero, got {xy!r}.")
    return (x / y, 1.0, (1 - x - y) / y)


def rgb_to_xyz_matrix(space):
    """3x3 matrix: linear RGB in ``space`` primaries -> CIE XYZ.

    Derived from the primaries/white xy, so white (1,1,1) maps to the
    white point XYZ with Y=1 exactly (to float precision).
    """
    space = get_color_space(space)
    if space.primaries is None:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    cols = [_xy_to_xyz(p) for p in space.primaries]
    prim = tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))
    white = _xy_to_xyz(space.white)
    scale = _mat_vec(_mat_inv(prim), white)
    return tuple(tuple(prim[i][j] * scale[j] for j in range(3))
                 for i in range(3))


_BRADFORD = ((0.8951, 0.2664, -0.1614),
             (-0.7502, 1.7135, 0.0367),
             (0.0389, -0.0685, 1.0296))
_VON_KRIES = ((0.40024, 0.7076, -0.08081),
              (-0.22630, 1.16532, 0.04570),
              (0.0, 0.0, 0.91822))
_CAT02 = ((0.7328, 0.4296, -0.1624),
          (-0.7036, 1.6975, 0.0061),
          (0.0030, 0.0136, 0.9834))
_CAT_METHODS = {"bradford": _BRADFORD, "von-kries": _VON_KRIES,
                "vonkries": _VON_KRIES, "cat02": _CAT02}


def chromatic_adaptation_matrix(src_white_xy, dst_white_xy,
                                method="bradford"):
    """XYZ adaptation matrix from one white point to another.

    ``method``: 'bradford' (default), 'von-kries' or 'cat02'. Identity
    (exactly) when the whites match.
    """
    if tuple(src_white_xy) == tuple(dst_white_xy):
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    cat = _CAT_METHODS.get(str(method).lower())
    if cat is None:
        raise ValueError(
            f"unknown adaptation method {method!r}; use 'bradford', "
            f"'von-kries' or 'cat02'.")
    src = _mat_vec(cat, _xy_to_xyz(src_white_xy))
    dst = _mat_vec(cat, _xy_to_xyz(dst_white_xy))
    diag = tuple(tuple(dst[i] / src[i] if i == j else 0.0
                       for j in range(3)) for i in range(3))
    return _mat_mul(_mat_inv(cat), _mat_mul(diag, cat))


def conversion_matrix(src, dst):
    """3x3 matrix converting *linear* RGB from ``src`` to ``dst``.

    Goes through XYZ with Bradford adaptation when white points differ
    (e.g. ACES AP1 ~D60 -> Rec.709 D65), so neutral grey stays neutral.
    Transfers are not included; see :func:`convert` for the full path.
    """
    s, d = get_color_space(src), get_color_space(dst)
    adapt = chromatic_adaptation_matrix(s.white, d.white)
    return _mat_mul(_mat_inv(rgb_to_xyz_matrix(d)),
                    _mat_mul(adapt, rgb_to_xyz_matrix(s)))


def convert(pixel, src, dst):
    """Convert a pixel between colour spaces (transfer + primaries).

    ``convert((0.5, 0.2, 0.1), "sRGB", "Linear Rec.709")`` decodes the
    sRGB transfer; ``convert(px, "ACEScg", "sRGB")`` also converts
    primaries with chromatic adaptation. Alpha passes through. Values
    are *not* clamped: out-of-gamut colours keep negative channels in
    linear destinations, which is the correct scene-referred result.
    Non-Color on either side is an identity pass-through.
    """
    px = _pixel(pixel)
    s, d = get_color_space(src), get_color_space(dst)
    if s.is_data or d.is_data or s.name == d.name:
        return px
    linear = _TRANSFERS[s.transfer][0](px[:3])
    if s.primaries != d.primaries or s.white != d.white:
        linear = _mat_vec(conversion_matrix(s, d), linear)
    out = _TRANSFERS[d.transfer][1](linear)
    return tuple(out) + px[3:]


convert_color = convert

# --------------------------------------------------------------------------
# exposure / gamma (Blender scene colour-management settings)
# --------------------------------------------------------------------------

def apply_exposure(pixel, exposure=0.0):
    """Multiply scene-linear pixel by ``2 ** exposure`` stops.

    +1 stop doubles the light, -1 halves it. Applied *before* the view
    transform, exactly like Blender's Exposure setting.
    """
    if not _is_num(exposure):
        raise ValueError(f"exposure must be a number of stops, "
                         f"got {exposure!r}. Example: exposure=1.0.")
    px = _pixel(pixel)
    gain = 2.0 ** float(exposure)
    return tuple(c * gain for c in px[:3]) + px[3:]


def camera_exposure_gain(aperture=2.8, shutter_s=1 / 50, iso=100,
                         ref_aperture=2.8, ref_shutter_s=1 / 50,
                         ref_iso=100):
    """Exposure gain of a camera setup relative to a reference setup.

    Doubling shutter time or ISO doubles the gain (+1 stop); going from
    f/2.8 to f/4 halves it (-1 stop). Feed ``log2(gain)`` to
    :func:`apply_exposure` / ``view_transform(exposure=...)``.
    """
    for name, v in (("aperture", aperture), ("shutter_s", shutter_s),
                    ("iso", iso), ("ref_aperture", ref_aperture),
                    ("ref_shutter_s", ref_shutter_s), ("ref_iso", ref_iso)):
        if not _is_num(v) or v <= 0:
            raise ValueError(f"{name} must be > 0, got {v!r}.")
    return (float(shutter_s) / ref_shutter_s) \
        * (float(ref_aperture) / aperture) ** 2 \
        * (float(iso) / ref_iso)


def _blackbody_rgb(kelvin):
    """Planckian-locus RGB (Tanner Helland fit), sRGB-ish 0..1."""
    k = float(kelvin) / 100.0
    r = 255.0 if k <= 66 else 329.698727446 * (k - 60) ** -0.1332047592
    g = (99.4708025861 * math.log(k) - 161.1195681661) if k <= 66 \
        else 288.1221695283 * (k - 60) ** -0.0755148492
    if k >= 66:
        b = 255.0
    elif k <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * math.log(k - 10) - 305.0447927307
    return tuple(min(255.0, max(0.0, v)) / 255.0 for v in (r, g, b))


def white_balance_gains(temperature_k=6500.0, tint=0.0):
    """Per-channel gains that neutralise a ``temperature_k`` illuminant
    (1000..20000 K) relative to D65-ish 6500 K, green-magenta ``tint``
    -1..1 (positive = magenta correction, i.e. green cut). Gains are
    normalised so green stays 1.0 before tint; 6500 K / tint 0 is the
    identity (1, 1, 1)."""
    if not _is_num(temperature_k) or not 1000 <= temperature_k <= 20000:
        raise ValueError(f"temperature_k must be 1000..20000, got "
                         f"{temperature_k!r}. Example: 3200 (tungsten), "
                         f"6500 (daylight).")
    if not _is_num(tint) or not -1 <= tint <= 1:
        raise ValueError(f"tint must be -1..1, got {tint!r}.")
    src = _blackbody_rgb(temperature_k)
    ref = _blackbody_rgb(6500.0)
    gains = [ (ref[i] / src[i]) if src[i] > 1e-6 else 1.0
              for i in range(3)]
    gains = [g / gains[1] for g in gains]
    gains[1] *= 1.0 - 0.25 * float(tint)
    return tuple(gains)


def white_balance(pixel, temperature_k=6500.0, tint=0.0):
    """White-balance a scene-linear pixel shot under ``temperature_k``
    light: warm (3200 K) footage gets blue boosted / red cut, cool
    shade the reverse. Alpha (4th channel) passes through."""
    px = _pixel(pixel)
    gains = white_balance_gains(temperature_k, tint)
    return tuple(c * gains[i] for i, c in enumerate(px[:3])) + px[3:]


def apply_gamma(pixel, gamma=1.0):
    """Display-referred gamma: ``c ** (1/gamma)`` per channel.

    Blender applies its Gamma setting *after* the view transform;
    gamma > 1 brightens mid-tones. Negative channels clamp to 0.
    """
    if not _is_num(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma!r}. "
                         f"Example: gamma=1.2.")
    px = _pixel(pixel)
    inv = 1.0 / float(gamma)
    return tuple(max(0.0, c) ** inv for c in px[:3]) + px[3:]


# --------------------------------------------------------------------------
# view transforms. Each returns display-encoded (sRGB-like) RGB 0..1,
# except Raw (unchanged) -- the AgX/Filmic sigmoid output already lives
# in display-encoded space (mid-grey 0.18 -> ~0.50), so the sRGB display
# encode for those views is identity; other displays decode first.
# --------------------------------------------------------------------------

_AGX_INSET = ((0.842479062253094, 0.0784335999999992, 0.0792237451477643),
              (0.0423282422610123, 0.878468636469772, 0.0791661274605434),
              (0.0423756549057051, 0.0784336, 0.879142973793104))
_AGX_OUTSET = ((1.19687900512017, -0.0980208811401368, -0.0990297440797205),
               (-0.0528968517574562, 1.15190312990417, -0.0989611768448433),
               (-0.0529716355144438, -0.0980434501171241, 1.15107367264116))

LOOKS = ("None", "Very Low Contrast", "Low Contrast", "Medium Low Contrast",
         "Base Contrast", "Medium High Contrast", "High Contrast",
         "Very High Contrast", "Punchy", "Greyscale")
_CONTRAST = {  # look -> (AgX log-domain slope, Filmic logistic k)
    "Very Low Contrast": (0.82, 3.6), "Low Contrast": (0.88, 4.3),
    "Medium Low Contrast": (0.94, 5.0), "Base Contrast": (1.0, 5.6),
    "Medium High Contrast": (1.07, 6.4), "High Contrast": (1.14, 7.4),
    "Very High Contrast": (1.22, 8.6),
}
_LOOK_BY_KEY = {_norm_key(k): k for k in LOOKS}
_LOOK_BY_KEY.update({_norm_key("medium contrast"): "Base Contrast",
                     _norm_key("grayscale"): "Greyscale",
                     _norm_key("grey"): "Greyscale"})


def _resolve_look(look):
    if look is None:
        return "None"
    resolved = _LOOK_BY_KEY.get(_norm_key(look))
    if resolved is None:
        raise ValueError(f"unknown look {look!r}. Available: "
                         f"{', '.join(LOOKS)}. Example: look='Punchy'.")
    return resolved


def _agx_sigmoid(x):
    x2, x4 = x * x, x * x * x * x
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 \
        - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232


_FILMIC_CENTRE_CACHE = {}


def _filmic_centre(k):
    """Logistic centre solved (once per k, cached) so mid-grey maps
    to 0.50. Solving per pixel made Filmic ~100x slower than AgX."""
    centre = _FILMIC_CENTRE_CACHE.get(k)
    if centre is not None:
        return centre
    mid = filmic_log_encode(0.18)
    lo_c, hi_c = 0.3, 0.9
    for _ in range(60):
        centre = (lo_c + hi_c) / 2
        lo = 1 / (1 + math.exp(k * centre))
        hi = 1 / (1 + math.exp(-k * (1 - centre)))
        val = (1 / (1 + math.exp(-k * (mid - centre))) - lo) / (hi - lo)
        if val > 0.5:
            lo_c = centre
        else:
            hi_c = centre
    centre = (lo_c + hi_c) / 2
    _FILMIC_CENTRE_CACHE[k] = centre
    return centre


def _filmic_sigmoid(x, k):
    # Logistic renormalised to f(0)=0, f(1)=1 (see _filmic_centre).
    centre = _filmic_centre(k)
    lo = 1 / (1 + math.exp(k * centre))
    hi = 1 / (1 + math.exp(-k * (1 - centre)))
    return (1 / (1 + math.exp(-k * (x - centre))) - lo) / (hi - lo)


def _apply_look(rgb, look, contrast=False):
    """Punchy / Greyscale on display-encoded RGB. Contrast looks are
    handled inside AgX/Filmic; pass ``contrast=True`` for other views
    to apply a pivot-0.5 contrast slope here instead."""
    if contrast and look in _CONTRAST:
        slope = _CONTRAST[look][0]
        rgb = tuple(_clamp01(0.5 + (c - 0.5) * slope) for c in rgb)
    if look == "Greyscale":
        y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        return (y, y, y)
    if look == "Punchy":
        y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        return tuple(_clamp01(y + (c - y) * 1.35) for c in rgb)
    return rgb


def agx(pixel, look="None"):
    """AgX view transform: scene-linear Rec.709 -> display-encoded RGB.

    Inset matrix -> log2 encode (16.5 stops) -> sigmoid -> outset
    matrix. Highlights desaturate towards white instead of clipping to
    a hue, which is the whole point of AgX. 0.18 grey -> ~0.497.
    """
    px = _pixel(pixel)
    look = _resolve_look(look)
    slope = _CONTRAST.get(look, (1.0,))[0]
    mid = filmic_log_encode(0.18)
    inset = _mat_vec(_AGX_INSET, tuple(max(0.0, c) for c in px[:3]))
    coded = []
    for c in inset:
        x = filmic_log_encode(c)
        x = _clamp01(mid + (x - mid) * slope)
        coded.append(_clamp01(_agx_sigmoid(x)))
    out = _mat_vec(_AGX_OUTSET, tuple(coded))
    rgb = tuple(_clamp01(c) for c in out)
    return _apply_look(rgb, look) + px[3:]


def agx_glsl(exposure=0.0):
    """GLSL twin of :func:`agx` (look="None") for the Core surface shader.

    Constants are generated from the same Python matrices / log range /
    sigmoid coefficients above, so CPU and GPU cannot drift apart.
    ``exposure`` is in stops, applied in linear before AgX.
    """
    def mat(m):  # GLSL mat3 is column-major: emit columns
        cols = [[m[r][c] for r in range(3)] for c in range(3)]
        return "mat3(" + ", ".join(
            "vec3(" + ", ".join(repr(float(v)) for v in col) + ")"
            for col in cols) + ")"
    gain = 2.0 ** float(exposure)
    return f"""// --- ashen_easy AgX view transform (contrib; twin of color_management.agx) ---
vec3 ashen_agx(vec3 radiance) {{
    vec3 inset = {mat(_AGX_INSET)} * max(radiance, vec3(0.0)) * {gain!r};
    vec3 x = clamp((log2(max(inset, vec3(1e-10))) - ({LOG_MIN_EV!r}))
                   / {LOG_RANGE!r}, 0.0, 1.0);
    x = mix(vec3(0.0), x, step(vec3(0.0), inset));
    vec3 x2 = x * x, x4 = x2 * x2;
    vec3 coded = clamp(15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4
                       - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
                       - 0.00232, 0.0, 1.0);
    return clamp({mat(_AGX_OUTSET)} * coded, 0.0, 1.0);
}}
// --- end ashen_easy AgX ---
"""


_STOCK_TONEMAP = ("vec3 rgb = pow(1.0-exp(-max(radiance,vec3(0))), "
                  "vec3(1.0/2.2));")
# Fast main (surface.frag/plain.frag, no ASHEN_PIXEL_COMPAT): the same
# exp tonemap + gamma, gamma approximated as sqrt(x)*cubic(sqrt(x)).
# _STOCK_TONEMAP above is the compat (#else) main's one-line form.
# Both branches must be swapped, or the compiled branch keeps the
# stock display transform and AgX never runs on it.
_FAST_TONEMAP = re.compile(
    r"vec3 tonemapped = 1\.0-exp\(-max\(radiance,vec3\(0\)\)\);\n"
    r"(?:[ \t]*//[^\n]*\n)*"
    r"[ \t]*vec3 ts = sqrt\(tonemapped\);\n"
    r"[ \t]*vec3 rgb = ts\*\(1\.259852\+ts\*\(-0\.629925\+ts\*"
    r"\(0\.591581-0\.222326\*ts\)\)\);")


def patch_agx_fragment(source, exposure=0.0):
    """Swap Core's baked exp/gamma tonemap for AgX, in shader text only.

    Pure text transform (upstream file untouched); fails loudly if the
    stock tonemap line moved. Compose with multilight either order:
    ``install_multilight(renderer, rig, fragment_shader=
    patch_agx_fragment(stock_frag))``. Honest limit: fog / transmission /
    mirror blending after this line, and the separate sky shader, stay
    display-referred exactly as stock -- AgX covers surface radiance.
    """
    if "ashen_agx" in source:
        raise ValueError("fragment shader already patched for AgX; patch "
                         "the stock upstream text, not a patched copy.")
    if "void main()" not in source:
        raise ValueError("no void main() in fragment shader; cannot patch.")
    patched, n_fast = _FAST_TONEMAP.subn(
        "vec3 rgb = ashen_agx(radiance);", source)
    n_compat = patched.count(_STOCK_TONEMAP)
    patched = patched.replace(_STOCK_TONEMAP,
                              "vec3 rgb = ashen_agx(radiance);")
    if n_fast > 1 or n_compat > 1 or n_fast + n_compat == 0:
        raise ValueError(
            "stock tonemap not found in fragment shader "
            f"({n_fast} fast + {n_compat} compat matches); upstream "
            "surface.frag changed. Fix: update _FAST_TONEMAP/"
            "_STOCK_TONEMAP in color_management.py.")
    for bad in ("1.0-exp(-max(radiance", "1.259852"):
        if bad in patched:
            raise ValueError(f"fragment shader still contains stock "
                             f"display transform {bad!r} after AgX patch.")
    # Define ashen_agx outside the ASHEN_PIXEL_COMPAT conditional so
    # both mains can call it; plain shaders get it before main.
    anchor = "#ifndef ASHEN_PIXEL_COMPAT\nvoid main()"
    if anchor in patched:
        return patched.replace(anchor, agx_glsl(exposure) + "\n" + anchor, 1)
    return patched.replace("void main()",
                           agx_glsl(exposure) + "\nvoid main()", 1)


def filmic(pixel, look="None"):
    """Filmic view transform: scene-linear Rec.709 -> display RGB.

    Log encode + logistic contrast sigmoid per channel (analytic
    approximation of Blender Filmic; not its OCIO LUT). Contrast looks
    change the sigmoid steepness while mid-grey stays at 0.50.
    """
    px = _pixel(pixel)
    look = _resolve_look(look)
    k = _CONTRAST.get(look, (1.0, 5.6))[1]
    rgb = tuple(_clamp01(_filmic_sigmoid(filmic_log_encode(max(0.0, c)), k))
                for c in px[:3])
    return _apply_look(rgb, look) + px[3:]


def aces_filmic(pixel):
    """ACES filmic approximation (Narkowicz) -> display-encoded sRGB."""
    px = _pixel(pixel)

    def f(c):
        c = max(0.0, c)
        return _clamp01((c * (2.51 * c + 0.03))
                        / (c * (2.43 * c + 0.59) + 0.14))
    return linear_to_srgb(tuple(f(c) for c in px[:3])) + px[3:]


def reinhard(pixel):
    """Reinhard ``c/(1+c)`` -> display-encoded sRGB (simple, clips hue)."""
    px = _pixel(pixel)
    mapped = tuple(max(0.0, c) / (1 + max(0.0, c)) for c in px[:3])
    return linear_to_srgb(mapped) + px[3:]


# False-colour stops: (EV relative to 0.18 grey, display RGB). Below the
# first stop is black, above the last is white -- Blender-style exposure
# check: green ~ middle grey, red/magenta = clipping, blue = crushed.
_FALSE_COLOR_STOPS = (
    (-6.0, (0.0, 0.0, 0.5)), (-4.0, (0.0, 0.0, 1.0)),
    (-2.5, (0.0, 0.7, 1.0)), (-1.0, (0.0, 0.8, 0.2)),
    (0.0, (0.2, 0.9, 0.2)), (1.0, (0.9, 0.9, 0.0)),
    (2.0, (1.0, 0.5, 0.0)), (3.0, (1.0, 0.0, 0.0)),
    (4.0, (1.0, 0.0, 1.0)),
)


def false_color(pixel):
    """False-colour exposure view from scene-linear luminance."""
    px = _pixel(pixel)
    lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]
    if lum <= 0:
        return (0.0, 0.0, 0.0) + px[3:]
    ev = math.log2(lum / 0.18)
    stops = _FALSE_COLOR_STOPS
    if ev <= stops[0][0]:
        return stops[0][1] + px[3:]
    if ev >= stops[-1][0]:
        return (1.0, 1.0, 1.0) + px[3:]
    for (e0, c0), (e1, c1) in zip(stops, stops[1:]):
        if e0 <= ev <= e1:
            t = (ev - e0) / (e1 - e0)
            return tuple(c0[i] + (c1[i] - c0[i]) * t
                         for i in range(3)) + px[3:]
    return stops[-1][1] + px[3:]  # pragma: no cover


VIEWS = ("AgX", "Filmic", "Standard", "ACES", "Reinhard",
         "False Color", "Raw")
_VIEW_BY_KEY = {_norm_key(v): v for v in VIEWS}
_VIEW_BY_KEY.update({_norm_key("aces filmic"): "ACES",
                     _norm_key("falsecolor"): "False Color",
                     _norm_key("none"): "Raw"})

DISPLAYS = ("sRGB", "Rec.709", "Display P3", "Rec.2020 PQ", "XYZ", "None")
_DISPLAY_BY_KEY = {_norm_key(d): d for d in DISPLAYS}
_DISPLAY_BY_KEY.update({_norm_key("rec2020 pq"): "Rec.2020 PQ",
                        _norm_key("p3"): "Display P3",
                        _norm_key("raw"): "None"})


def _resolve_view(view):
    resolved = _VIEW_BY_KEY.get(_norm_key(view))
    if resolved is None:
        raise ValueError(f"unknown view transform {view!r}. Available: "
                         f"{', '.join(VIEWS)}. Example: view='AgX'.")
    return resolved


def _resolve_display(display):
    resolved = _DISPLAY_BY_KEY.get(_norm_key(display))
    if resolved is None:
        raise ValueError(f"unknown display {display!r}. Available: "
                         f"{', '.join(DISPLAYS)}. Example: display='sRGB'.")
    return resolved


def view_transform(pixel, view="AgX", display="sRGB", exposure=0.0,
                   gamma=1.0, look="None", input_space="Linear Rec.709"):
    """Full Blender-style colour-management pipeline for one pixel.

    ``pixel`` is scene-linear in ``input_space`` (default Linear
    Rec.709; pass e.g. ``"ACEScg"`` for an ACEScg working space).
    Exposure applies in linear before the view, gamma after it, then
    the result is encoded for ``display``. ``view="Raw"`` with
    ``display="None"`` is an exact pass-through (EXR-style output).
    """
    px = _pixel(pixel)
    view = _resolve_view(view)
    display = _resolve_display(display)
    look = _resolve_look(look)
    if view == "Raw" and display == "None" and not exposure \
            and gamma == 1.0 and look == "None":
        return px
    src = get_color_space(input_space)
    if src.name != "Linear Rec.709":
        px = convert(px, src, "Linear Rec.709")
    if exposure:
        px = apply_exposure(px, exposure)
    if view == "AgX":
        out = agx(px, look)
    elif view == "Filmic":
        out = filmic(px, look)
    elif view == "Standard":
        out = linear_to_srgb(tuple(_clamp01(c) for c in px[:3])) + px[3:]
        out = _apply_look(out[:3], look, contrast=True) + px[3:]
    elif view == "ACES":
        out = _apply_look(aces_filmic(px)[:3], look, contrast=True) + px[3:]
    elif view == "Reinhard":
        out = _apply_look(reinhard(px)[:3], look, contrast=True) + px[3:]
    elif view == "False Color":
        out = false_color(px)
    else:  # Raw
        out = px
    if gamma != 1.0:
        out = apply_gamma(out, gamma)
    if display == "sRGB" or view == "False Color":
        return out
    if display == "None":
        return out
    # Other displays: decode the sRGB-like encoding to linear Rec.709,
    # then convert primaries/transfer to the display space. AgX/Filmic
    # sigmoid output is gamma-ish, hence the 2.2 decode for those views
    # (same convention three.js uses after its AgX curve).
    if view in ("AgX", "Filmic"):
        linear = tuple(max(0.0, c) ** 2.2 for c in out[:3])
    elif view == "Raw":
        linear = out[:3]  # already scene-linear; no sRGB decode
    else:
        linear = srgb_to_linear(out[:3])
    return convert(tuple(linear) + out[3:], "Linear Rec.709", display)


def tonemap(pixel, view="AgX", exposure=0.0, **kw):
    """One-call alias: ``tonemap((4, 0.2, 0.05), exposure=-1)``."""
    return view_transform(pixel, view=view, exposure=exposure, **kw)


def apply_to_image(image, view="AgX", **kw):
    """Apply :func:`view_transform` to nested rows of pixels.

    Input is not mutated; alpha is preserved. Example:
    ``apply_to_image([[(0.18, 0.18, 0.18)]], "Filmic", exposure=1)``.
    """
    if isinstance(image, (str, bytes)) or not isinstance(image, Sequence):
        raise ValueError(f"image must be rows of pixels, got {image!r}.")
    return [[view_transform(px, view=view, **kw) for px in row]
            for row in image]

# --------------------------------------------------------------------------
# LUTs (.spi1d / .cube) and inverse view transforms
# --------------------------------------------------------------------------

def parse_lut(text_or_path):
    """Parse a ``.spi1d`` or ``.cube`` LUT (text or path) into a dict.

    Returns ``{"kind": "1d"|"3d", "size": n, "domain_min": (r,g,b),
    "domain_max": (r,g,b), "values": [...]}`` where 1D values are
    scalars (or RGB triples for a 3-component .cube 1D LUT) and 3D
    values are RGB triples in .cube order (red fastest). ``.spi3d``
    and ``.3dl`` are not supported (stated, not silently misread).
    """
    text = _read_maybe_path(text_or_path)
    lines = [ln.strip() for ln in str(text).splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise ValueError("empty LUT.")
    if lines[0].lower().startswith("version"):
        return _parse_spi1d(lines)
    return _parse_cube(lines)


def _parse_spi1d(lines):
    length, lo, hi, comps = None, 0.0, 1.0, 1
    body, in_body = [], False
    for ln in lines:
        low = ln.lower()
        if in_body:
            if ln == "}":
                break
            body.extend(float(x) for x in ln.split())
        elif low.startswith("from"):
            parts = ln.split()
            lo, hi = float(parts[1]), float(parts[2])
        elif low.startswith("length"):
            length = int(ln.split()[1])
        elif low.startswith("components"):
            comps = int(ln.split()[1])
        elif ln == "{":
            in_body = True
    if length is None or len(body) != length * comps:
        raise ValueError(
            f"spi1d LUT: expected Length x Components values, got "
            f"length={length} components={comps} values={len(body)}.")
    if comps == 1:
        values = body
    elif comps == 3:
        values = [tuple(body[i:i + 3]) for i in range(0, len(body), 3)]
    else:
        raise ValueError(f"spi1d Components must be 1 or 3, got {comps}.")
    return {"kind": "1d", "size": length, "domain_min": (lo,) * 3,
            "domain_max": (hi,) * 3, "values": values}


def _parse_cube(lines):
    size1d = size3d = None
    dmin, dmax = (0.0,) * 3, (1.0,) * 3
    rows = []
    for ln in lines:
        parts = ln.split()
        key = parts[0].upper()
        if key == "LUT_1D_SIZE":
            size1d = int(parts[1])
        elif key == "LUT_3D_SIZE":
            size3d = int(parts[1])
        elif key == "DOMAIN_MIN":
            dmin = tuple(float(x) for x in parts[1:4])
        elif key == "DOMAIN_MAX":
            dmax = tuple(float(x) for x in parts[1:4])
        elif key in ("TITLE", "LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"):
            continue
        else:
            try:
                rows.append(tuple(float(x) for x in parts[:3]))
            except ValueError:
                raise ValueError(f"unrecognised .cube line {ln!r}.") \
                    from None
    if size3d is not None:
        if len(rows) != size3d ** 3:
            raise ValueError(f"cube 3D LUT size {size3d} needs "
                             f"{size3d ** 3} rows, got {len(rows)}.")
        return {"kind": "3d", "size": size3d, "domain_min": dmin,
                "domain_max": dmax, "values": rows}
    if size1d is not None:
        if len(rows) != size1d:
            raise ValueError(f"cube 1D LUT size {size1d} needs "
                             f"{size1d} rows, got {len(rows)}.")
        return {"kind": "1d", "size": size1d, "domain_min": dmin,
                "domain_max": dmax, "values": rows}
    raise ValueError("not a .cube LUT (no LUT_1D_SIZE/LUT_3D_SIZE) "
                     "and not .spi1d (no Version header).")


def _lut_axis(v, lo, hi, size):
    t = 0.0 if hi == lo else (v - lo) / (hi - lo)
    t = _clamp01(t) * (size - 1)
    i = min(int(t), size - 2) if size > 1 else 0
    return i, t - i


def apply_lut(pixel, lut):
    """Apply a parsed LUT (linear for 1D, trilinear for 3D).

    Input is clamped to the LUT domain (OCIO FileTransform default
    for .spi1d/.cube); alpha passes through.
    """
    px = _pixel(pixel)
    if not isinstance(lut, dict) or lut.get("kind") not in ("1d", "3d"):
        raise ValueError(f"lut must come from parse_lut(), got {lut!r}.")
    size, values = lut["size"], lut["values"]
    dmin, dmax = lut["domain_min"], lut["domain_max"]
    if lut["kind"] == "1d":
        out = []
        for ch in range(3):
            i, f = _lut_axis(px[ch], dmin[ch], dmax[ch], size)
            a, b = values[i], values[min(i + 1, size - 1)]
            if isinstance(a, (tuple, list)):
                out.append(a[ch] + (b[ch] - a[ch]) * f)
            else:
                out.append(a + (b - a) * f)
        return tuple(out) + px[3:]
    axes = [_lut_axis(px[ch], dmin[ch], dmax[ch], size) for ch in range(3)]

    def corner(dr, dg, db):
        r = min(axes[0][0] + dr, size - 1)
        g = min(axes[1][0] + dg, size - 1)
        b = min(axes[2][0] + db, size - 1)
        return values[(b * size + g) * size + r]  # red fastest

    out = []
    for ch in range(3):
        total = 0.0
        for dr in (0, 1):
            for dg in (0, 1):
                for db in (0, 1):
                    w = ((axes[0][1] if dr else 1 - axes[0][1])
                         * (axes[1][1] if dg else 1 - axes[1][1])
                         * (axes[2][1] if db else 1 - axes[2][1]))
                    total += w * corner(dr, dg, db)[ch]
        out.append(total)
    return tuple(out) + px[3:]


def cube_lut_text(view="AgX", size=17, domain_max=4.0, exposure=0.0,
                  look="None"):
    """Bake a view transform into ``.cube`` 3D LUT text.

    Domain is scene-linear ``0..domain_max`` per channel (values above
    clamp when applied, like any LUT). Linear-domain LUTs are coarse
    in shadows: measured error vs analytic AgX is ~0.023 (size 33 /
    domain 4, mild colours) up to ~0.082 on saturated HDR patches,
    ~0.0015 at size 33 / domain 1 -- prefer the analytic transform
    or the OCIO config when accuracy matters.
    """
    if not isinstance(size, int) or isinstance(size, bool) \
            or not 2 <= size <= 64:
        raise ValueError(f"size must be an int 2..64, got {size!r}.")
    if not _is_num(domain_max) or domain_max <= 0:
        raise ValueError(f"domain_max must be > 0, got {domain_max!r}.")
    view = _resolve_view(view)
    lines = [f'TITLE "ashen_easy {view} look={look} '
             f'exposure={exposure}"',
             f"LUT_3D_SIZE {size}",
             "DOMAIN_MIN 0.0 0.0 0.0",
             f"DOMAIN_MAX {float(domain_max):.6g} "
             f"{float(domain_max):.6g} {float(domain_max):.6g}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                px = tuple(domain_max * i / (size - 1)
                           for i in (r, g, b))
                out = view_transform(px, view, exposure=exposure,
                                     look=look)
                lines.append(" ".join(f"{c:.6f}" for c in out[:3]))
    return "\n".join(lines) + "\n"


def inverse_view_transform(pixel, view="AgX", exposure=0.0, look="None"):
    """Display-encoded (sRGB) pixel -> scene-linear, inverting a view.

    Standard/ACES/Reinhard are analytic; Filmic inverts per channel by
    bisection; AgX inverts by damped Newton iteration on the full
    inset/outset coupling. Contrast looks invert; Punchy/Greyscale/
    False Color are not invertible and raise. Inputs at/above the
    display clip point (1.0) invert to the finite value that first
    reaches it, not infinity -- clipped highlights stay clipped.
    """
    px = _pixel(pixel)
    view = _resolve_view(view)
    look = _resolve_look(look)
    if look in ("Punchy", "Greyscale") or view == "False Color":
        raise ValueError(
            f"{view} with look={look} is not invertible "
            f"(saturation/luma information is discarded).")
    if not _is_num(exposure):
        raise ValueError(f"exposure must be stops, got {exposure!r}.")
    rgb = tuple(_clamp01(c) for c in px[:3])
    if view == "Raw":
        linear = rgb
    elif view == "Standard":
        if look in _CONTRAST:  # undo pivot-0.5 slope first
            slope = _CONTRAST[look][0]
            rgb = tuple(_clamp01(0.5 + (c - 0.5) / slope) for c in rgb)
        linear = srgb_to_linear(rgb)
    elif view in ("ACES", "Reinhard"):
        if look in _CONTRAST:
            slope = _CONTRAST[look][0]
            rgb = tuple(_clamp01(0.5 + (c - 0.5) / slope) for c in rgb)
        y = srgb_to_linear(rgb)
        if view == "Reinhard":
            linear = tuple(c / max(1e-9, 1 - c) if c < 1 else 1e6
                           for c in y)
        else:  # invert Narkowicz quadratic, positive root
            out = []
            for c in y:
                a = 2.51 - 2.43 * c
                b = 0.03 - 0.59 * c
                cc = -0.14 * c
                disc = max(0.0, b * b - 4 * a * cc)
                out.append((-b + math.sqrt(disc)) / (2 * a)
                           if a != 0 else 1e6)
            linear = tuple(max(0.0, c) for c in out)
    elif view == "Filmic":
        linear = tuple(_invert_monotonic(
            lambda v: filmic((v, v, v), look)[0], c) for c in rgb)
    else:  # AgX: Newton on the coupled 3-channel transform
        linear = _invert_agx(rgb, look)
    gain = 2.0 ** float(exposure)
    return tuple(c / gain for c in linear) + px[3:]


def _invert_monotonic(fn, target, hi=2.0 ** 14):
    if target <= fn(0.0):
        return 0.0
    lo = 0.0
    for _ in range(80):
        mid = math.sqrt(max(lo, 1e-12) * hi) if lo > 0 else hi / 2
        if fn(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-9 * max(1.0, hi):
            break
    return (lo + hi) / 2


def _invert_agx(rgb, look):
    # Start from the grey inverse of the mean, then Newton with a
    # numeric Jacobian; AgX is smooth/monotonic so this converges in
    # a handful of iterations for in-gamut display colours.
    guess = _invert_monotonic(lambda v: agx((v, v, v), look)[0],
                              sum(rgb) / 3)
    x = [max(guess, 1e-9)] * 3
    for _ in range(60):
        f = agx(tuple(x), look)
        err = [rgb[i] - f[i] for i in range(3)]
        if max(abs(e) for e in err) < 1e-10:
            break
        jac = [[0.0] * 3 for _ in range(3)]
        for j in range(3):
            step = max(x[j] * 1e-6, 1e-9)
            xp = list(x)
            xp[j] += step
            fp = agx(tuple(xp), look)
            for i in range(3):
                jac[i][j] = (fp[i] - f[i]) / step
        try:
            delta = _mat_vec(_mat_inv(tuple(tuple(r) for r in jac)),
                             tuple(err))
        except ValueError:
            break
        scale = 1.0
        while scale > 1e-4 and any(x[i] + scale * delta[i] < 0
                                   for i in range(3)):
            scale /= 2
        x = [max(0.0, x[i] + scale * delta[i]) for i in range(3)]
    return tuple(x)


# --------------------------------------------------------------------------
# ASC CDL (.cc / .ccc) -- slope/offset/power + saturation
# --------------------------------------------------------------------------

def _triple(name, v, lo=None):
    if _is_num(v):
        vals = (float(v),) * 3
    else:
        vals = _pixel(v, name)[:3] if isinstance(v, Sequence) else None
        if vals is None:
            raise ValueError(f"{name} must be a number or (r, g, b), "
                             f"got {v!r}.")
    if lo is not None and any(c < lo for c in vals):
        raise ValueError(f"{name} values must be >= {lo}, got {v!r}.")
    return vals


@dataclass(frozen=True)
class CDL:
    """ASC Color Decision List grade: ``(in*slope + offset) ** power``,
    then saturation around Rec.709 luma. ``CDL(slope=1.1)`` etc."""

    slope: tuple = (1.0, 1.0, 1.0)
    offset: tuple = (0.0, 0.0, 0.0)
    power: tuple = (1.0, 1.0, 1.0)
    saturation: float = 1.0
    id: str = "ashen_cdl"

    def __post_init__(self):
        object.__setattr__(self, "slope", _triple("slope", self.slope, 0))
        object.__setattr__(self, "offset", _triple("offset", self.offset))
        object.__setattr__(self, "power", _triple("power", self.power, 0))
        if not _is_num(self.saturation) or self.saturation < 0:
            raise ValueError(f"saturation must be >= 0, "
                             f"got {self.saturation!r}.")

    def apply(self, pixel):
        return cdl_apply(pixel, self)

    def to_dict(self):
        return {"id": self.id, "slope": list(self.slope),
                "offset": list(self.offset), "power": list(self.power),
                "saturation": self.saturation}


def cdl_apply(pixel, cdl):
    """Apply an ASC CDL grade (clamps to 0 before the power, per spec)."""
    if not isinstance(cdl, CDL):
        raise ValueError(f"cdl must be a CDL, got {cdl!r}. "
                         f"Example: CDL(slope=1.1, saturation=0.9).")
    px = _pixel(pixel)
    rgb = tuple(max(0.0, px[i] * cdl.slope[i] + cdl.offset[i])
                ** cdl.power[i] for i in range(3))
    if cdl.saturation != 1.0:
        y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        rgb = tuple(y + (c - y) * cdl.saturation for c in rgb)
    return rgb + px[3:]


def _cdl_element(cdl):
    def fmt(vals):
        return " ".join(f"{v:.6g}" for v in vals)
    return (f'<ColorCorrection id="{_xml_escape(cdl.id)}">'
            f"<SOPNode><Slope>{fmt(cdl.slope)}</Slope>"
            f"<Offset>{fmt(cdl.offset)}</Offset>"
            f"<Power>{fmt(cdl.power)}</Power></SOPNode>"
            f"<SatNode><Saturation>{cdl.saturation:.6g}</Saturation>"
            f"</SatNode></ColorCorrection>")


def _xml_escape(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def cdl_to_cc(cdl):
    """Serialise one CDL as ASC ``.cc`` XML text."""
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            + _cdl_element(cdl) + "\n")


def cdls_to_ccc(cdls):
    """Serialise several CDLs as ASC ``.ccc`` XML text."""
    items = list(cdls)
    if not items or not all(isinstance(c, CDL) for c in items):
        raise ValueError(f"cdls must be a non-empty list of CDL, "
                         f"got {cdls!r}.")
    body = "\n".join(_cdl_element(c) for c in items)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            "<ColorCorrectionCollection>\n" + body
            + "\n</ColorCorrectionCollection>\n")


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _parse_cdls(text):
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"not valid CDL XML: {exc}.") from None
    nodes = [el for el in root.iter()
             if _local(el.tag) == "ColorCorrection"]
    if not nodes:
        raise ValueError("no <ColorCorrection> element in CDL XML.")
    out = []
    for node in nodes:
        fields = {}
        for el in node.iter():
            name = _local(el.tag)
            if name in ("Slope", "Offset", "Power", "Saturation") \
                    and el.text:
                fields[name] = [float(x) for x in el.text.split()]
        out.append(CDL(
            slope=tuple(fields.get("Slope", (1, 1, 1))),
            offset=tuple(fields.get("Offset", (0, 0, 0))),
            power=tuple(fields.get("Power", (1, 1, 1))),
            saturation=fields.get("Saturation", [1.0])[0],
            id=node.get("id", "ashen_cdl")))
    return out


def cdl_from_cc(text):
    """Parse ASC ``.cc`` XML text (or a path to one) into a CDL."""
    return _parse_cdls(_read_maybe_path(text))[0]


def cdls_from_ccc(text):
    """Parse ASC ``.ccc`` XML text (or a path) into a list of CDL."""
    return _parse_cdls(_read_maybe_path(text))


def _read_maybe_path(text):
    if isinstance(text, (str, os.PathLike)) \
            and not str(text).lstrip().startswith("<") \
            and os.path.isfile(text):
        with open(text, encoding="utf-8") as fh:
            return fh.read()
    return str(text)


# --------------------------------------------------------------------------
# scene settings + save-as plan
# --------------------------------------------------------------------------

@dataclass
class ColorManagementSettings:
    """Blender's Color Management panel as one object.

    ``ColorManagementSettings(view="Filmic", look="Punchy",
    exposure=0.5).apply(pixel)``; ``.apply_image(rows)`` for frames.
    """

    view: str = "AgX"
    look: str = "None"
    exposure: float = 0.0
    gamma: float = 1.0
    display: str = "sRGB"
    working_space: str = "Linear Rec.709"

    def __post_init__(self):
        self.view = _resolve_view(self.view)
        self.look = _resolve_look(self.look)
        self.display = _resolve_display(self.display)
        self.working_space = get_color_space(self.working_space).name
        if not _is_num(self.exposure):
            raise ValueError(f"exposure must be stops, got {self.exposure!r}.")
        if not _is_num(self.gamma) or self.gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {self.gamma!r}.")

    def apply(self, pixel):
        return view_transform(pixel, view=self.view, display=self.display,
                              exposure=self.exposure, gamma=self.gamma,
                              look=self.look,
                              input_space=self.working_space)

    def apply_image(self, image):
        if isinstance(image, (str, bytes)) \
                or not isinstance(image, Sequence):
            raise ValueError(f"image must be rows of pixels, got {image!r}.")
        return [[self.apply(px) for px in row] for row in image]

    def to_dict(self):
        return {"view": self.view, "look": self.look,
                "exposure": self.exposure, "gamma": self.gamma,
                "display": self.display,
                "working_space": self.working_space}


def save_as_plan(file_format, settings=None):
    """What colour management a saved file should get (Blender rules).

    EXR/HDR keep scene-linear working space with *no* view transform;
    PNG/JPEG/TIFF get the display transform baked in. Returns a dict
    an exporter can act on directly.
    """
    fmt = str(file_format).lower().lstrip(".")
    settings = settings or ColorManagementSettings()
    if fmt in ("exr", "openexr", "hdr"):
        return {"format": fmt, "color_space": settings.working_space,
                "view_transform": "Raw", "display": "None",
                "bake_display_transform": False,
                "note": "Scene-linear; view transform applied on display, "
                        "not baked into the file."}
    if fmt in ("png", "jpg", "jpeg", "tif", "tiff", "webp", "bmp"):
        return {"format": fmt, "color_space": settings.display,
                "view_transform": settings.view,
                "display": settings.display,
                "bake_display_transform": True,
                "note": "Display-referred; view transform + display "
                        "encode baked in."}
    raise ValueError(f"unknown file format {file_format!r}. Use 'exr', "
                     f"'png', 'jpg', 'tiff', 'webp' or 'hdr'.")


# --------------------------------------------------------------------------
# OCIO config export / subset parse
# --------------------------------------------------------------------------

def _spi1d(fn, length=1024):
    return _spi1d_values([fn(i / (length - 1)) for i in range(length)])


def _spi1d_values(values):
    lines = ["Version 1", "From 0.000000 1.000000",
             f"Length {len(values)}", "Components 1", "{"]
    lines += [f"{v:.8f}" for v in values]
    lines.append("}")
    return "\n".join(lines) + "\n"


def _matrix16(m):
    flat = [m[i][j] for i in range(3) for j in range(3)]
    return ("[" + ", ".join(f"{v:.8g}" for v in
            flat[:3] + [0, flat[3]] + flat[4:6] + [0, flat[6]]
            + flat[7:9] + [0, 0, 0, 0, 1]) + "]")


def _is_identity(m):
    return all(abs(m[i][j] - (1.0 if i == j else 0.0)) < 1e-12
               for i in range(3) for j in range(3))


def _mat_child(m):
    return f"!<MatrixTransform> {{matrix: {_matrix16(m)}}}"


def _scale_child(s):
    return _mat_child(((s, 0, 0), (0, s, 0), (0, 0, s)))


_RANGE_MIN0 = ("!<RangeTransform> {min_in_value: 0, min_out_value: 0}")
_RANGE_01 = ("!<RangeTransform> {min_in_value: 0, max_in_value: 1, "
             "min_out_value: 0, max_out_value: 1}")
_LOG_ENCODE = (
    "!<LogAffineTransform> {base: 2, "
    f"log_side_slope: {1.0 / LOG_RANGE:.10g}, "
    f"log_side_offset: {-LOG_MIN_EV / LOG_RANGE:.10g}, "
    "lin_side_slope: 1, lin_side_offset: 1e-10}")
_LOG_DECODE = _LOG_ENCODE[:-1] + ", direction: inverse}"
# Wider log range for ACES/Reinhard curve LUTs so highlights beyond
# the AgX/Filmic 16.5-stop window (linear > ~16) do not saturate.
_WIDE_MIN_EV, _WIDE_RANGE = LOG_MIN_EV, 22.47393  # up to +10 EV
_LOG_ENCODE_WIDE = (
    "!<LogAffineTransform> {base: 2, "
    f"log_side_slope: {1.0 / _WIDE_RANGE:.10g}, "
    f"log_side_offset: {-_WIDE_MIN_EV / _WIDE_RANGE:.10g}, "
    "lin_side_slope: 1, lin_side_offset: 1e-10}")
_SRGB_DECODE = "!<ExponentWithLinearTransform> {gamma: 2.4, offset: 0.055}"
_SRGB_ENCODE = _SRGB_DECODE[:-1] + ", direction: inverse}"


def _file_child(src, inverse=False):
    extra = ", direction: inverse" if inverse else ""
    return (f"!<FileTransform> {{src: {src}, interpolation: linear"
            f"{extra}}}")


def _group_yaml(children, indent):
    """GroupTransform YAML block, or a single transform inline."""
    pad = " " * indent
    if len(children) == 1:
        return children[0]
    lines = ["!<GroupTransform>", f"{pad}  children:"]
    lines += [f"{pad}    - {c}" for c in children]
    return "\n".join(lines)


def _transfer_decode_children(transfer):
    """OCIO transforms decoding a transfer to linear (to-scene leg)."""
    return {
        "linear": [], "non-color": [],
        "srgb": [_SRGB_DECODE],
        "rec709": [_file_child("rec709_decode.spi1d")],
        "hlg": [_file_child("hlg_decode.spi1d")],
        "logc3": [_file_child("logc3_decode.spi1d")],
        # ST-2084 builtin outputs nits/100; our linear 1.0 = 10000 nits.
        "pq": ["!<BuiltinTransform> {style: CURVE - ST-2084_to_LINEAR}",
               _scale_child(0.01)],
        "filmic-log": [_LOG_DECODE],
        "acescct": ["!<BuiltinTransform> "
                    "{style: CURVE - ACEScct-LOG_to_LINEAR}"],
        "gamma2.2": ["!<ExponentTransform> {value: [2.2, 2.2, 2.2, 1]}"],
        "gamma2.4": ["!<ExponentTransform> {value: [2.4, 2.4, 2.4, 1]}"],
    }[transfer]


def _saturation_matrix(s):
    luma = (0.2126, 0.7152, 0.0722)
    return tuple(tuple((s if i == j else 0.0) + (1 - s) * luma[j]
                       for j in range(3)) for i in range(3))


def export_ocio_config(directory):
    """Write a loadable OCIO v2 config + ``.spi1d`` LUTs to ``directory``.

    Scene reference is Linear Rec.709. Colour spaces carry their real
    transfer decode (exact sRGB/PQ/ACEScct/log via OCIO builtin or
    analytic transforms; Rec.709/HLG/LogC3 via generated 4096-entry
    decode LUTs) plus primaries matrix, so converting between spaces
    in OCIO matches :func:`convert`. Displays sRGB / Rec.709 /
    Display P3 / Rec.2020 PQ / XYZ each offer AgX, Filmic, Standard,
    ACES, Reinhard and Raw views matching :func:`view_transform`
    (non-sRGB displays use linear-output view variants feeding a
    display colour space, mirroring the Python pipeline); contrast,
    Punchy and Greyscale looks are extra views on the sRGB display.
    Exposure/gamma are scene settings and are not baked in. Verified
    against real PyOpenColorIO in the proof script when available;
    this module does not depend on it. Returns a dict of paths.
    """
    directory = str(directory)
    lut_dir = os.path.join(directory, "luts")
    os.makedirs(lut_dir, exist_ok=True)
    luts = {}

    def write_lut(name, text):
        path = os.path.join(lut_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        luts[name] = path
        return path

    def slug(look):
        return look.lower().replace(" ", "_")

    agx_lut = write_lut("agx_contrast.spi1d",
                        _spi1d(lambda x: _clamp01(_agx_sigmoid(x))))
    filmic_lut = write_lut(
        "filmic_contrast.spi1d",
        _spi1d(lambda x: _clamp01(_filmic_sigmoid(x, 5.6))))
    for look, (slope, k) in _CONTRAST.items():
        mid = filmic_log_encode(0.18)
        write_lut(f"agx_{slug(look)}.spi1d", _spi1d(
            lambda x, s=slope: _clamp01(_agx_sigmoid(
                _clamp01(mid + (x - mid) * s)))))
        write_lut(f"filmic_{slug(look)}.spi1d", _spi1d(
            lambda x, kk=k: _clamp01(_filmic_sigmoid(x, kk))))
    for name, fn in (("aces_curve.spi1d", aces_filmic),
                     ("reinhard_curve.spi1d", reinhard)):
        values = [fn((2.0 ** (i / 8191 * _WIDE_RANGE + _WIDE_MIN_EV),)
                     * 3)[0] for i in range(8192)]
        values[0] = 0.0  # exact black; log decode(0) is 2**-12.47
        write_lut(name, _spi1d_values(values))
    write_lut("rec709_decode.spi1d", _spi1d(rec709_to_linear, 4096))
    write_lut("hlg_decode.spi1d", _spi1d(hlg_to_linear, 4096))
    write_lut("logc3_decode.spi1d", _spi1d(logc3_decode, 4096))

    def agx_children(lut="agx_contrast.spi1d", extra=()):
        return [_RANGE_MIN0, _mat_child(_AGX_INSET), _RANGE_MIN0,
                _LOG_ENCODE, _RANGE_01, _file_child(lut),
                _mat_child(_AGX_OUTSET), _RANGE_01, *extra]

    def filmic_children(lut="filmic_contrast.spi1d", extra=()):
        return [_RANGE_MIN0, _LOG_ENCODE, _RANGE_01, _file_child(lut),
                _RANGE_01, *extra]

    def curve_children(lut, extra=()):
        return [_RANGE_MIN0, _LOG_ENCODE_WIDE, _RANGE_01,
                _file_child(lut), _RANGE_01, *extra]

    gamma22 = "!<ExponentTransform> {value: [2.2, 2.2, 2.2, 1]}"
    view_transforms = [
        ("AgX", agx_children()), ("Filmic", filmic_children()),
        ("Standard", [_RANGE_01, _SRGB_ENCODE]),
        ("ACES", curve_children("aces_curve.spi1d")),
        ("Reinhard", curve_children("reinhard_curve.spi1d")),
        ("Raw", [_mat_child(((1, 0, 0), (0, 1, 0), (0, 0, 1)))]),
        # Linear-output variants feeding non-sRGB display spaces.
        ("AgX (linear out)", agx_children(extra=[gamma22])),
        ("Filmic (linear out)", filmic_children(extra=[gamma22])),
        ("Standard (linear out)", [_RANGE_01]),
        ("ACES (linear out)",
         curve_children("aces_curve.spi1d", [_SRGB_DECODE])),
        ("Reinhard (linear out)",
         curve_children("reinhard_curve.spi1d", [_SRGB_DECODE])),
    ]
    for look in _CONTRAST:
        view_transforms.append(
            (f"AgX ({look})", agx_children(f"agx_{slug(look)}.spi1d")))
        view_transforms.append(
            (f"Filmic ({look})",
             filmic_children(f"filmic_{slug(look)}.spi1d")))
    for base, builder in (("AgX", agx_children),
                          ("Filmic", filmic_children)):
        view_transforms.append((f"{base} (Punchy)", builder(extra=[
            _mat_child(_saturation_matrix(1.35)), _RANGE_01])))
        view_transforms.append((f"{base} (Greyscale)", builder(extra=[
            _mat_child(_saturation_matrix(0.0))])))

    display_spaces = [
        ("sRGB Display", []),
        ("Rec.709 Display",
         [_file_child("rec709_decode.spi1d", inverse=True)]),
        ("Display P3 Display",
         [_mat_child(conversion_matrix("Linear Rec.709", "Linear P3")),
          _SRGB_ENCODE]),
        ("Rec.2020 PQ Display",
         [_mat_child(conversion_matrix("Linear Rec.709",
                                       "Linear Rec.2020")),
          _scale_child(100.0),
          "!<BuiltinTransform> {style: CURVE - LINEAR_to_ST-2084}"]),
        ("XYZ Display",
         [_mat_child(conversion_matrix("Linear Rec.709", "XYZ"))]),
    ]
    base_views = ["AgX", "Filmic", "Standard", "ACES", "Reinhard", "Raw"]
    displays = {"sRGB": [(v, v, "sRGB Display") for v in base_views]
                + [(name, name, "sRGB Display")
                   for name, _ in view_transforms
                   if name.startswith(("AgX (", "Filmic ("))
                   and "linear out" not in name]}
    for display in ("Rec.709", "Display P3", "Rec.2020 PQ", "XYZ"):
        displays[display] = [
            (v, v if v == "Raw" else f"{v} (linear out)",
             f"{display} Display") for v in base_views]

    def view_lines(entries):
        return "\n".join(
            f"    - !<View> {{name: {name}, view_transform: {vt}, "
            f"display_colorspace: {dcs}}}"
            for name, vt, dcs in entries)

    spaces_yaml = []
    for space in _SPACES:
        entry = [f"  - !<ColorSpace>", f"    name: {space.name}"]
        if space.aliases:
            entry.append(f"    aliases: [{', '.join(space.aliases)}]")
        entry += [f"    family: {space.transfer}", "    bitdepth: 32f",
                  f"    isdata: {str(space.is_data).lower()}"]
        if not space.is_data and space.name != "Linear Rec.709":
            children = _transfer_decode_children(space.transfer)
            matrix = conversion_matrix(space, "Linear Rec.709")
            if not _is_identity(matrix):
                children = children + [_mat_child(matrix)]
            if children:
                entry.append("    to_scene_reference: "
                             + _group_yaml(children, 4))
        spaces_yaml.append("\n".join(entry))
    display_yaml = []
    for name, children in display_spaces:
        entry = ["  - !<ColorSpace>", f"    name: {name}",
                 "    family: display", "    bitdepth: 32f",
                 "    isdata: false"]
        if children:
            entry.append("    from_display_reference: "
                         + _group_yaml(children, 4))
        display_yaml.append("\n".join(entry))
    vt_yaml = []
    for name, children in view_transforms:
        vt_yaml.append(
            f"  - !<ViewTransform>\n    name: {name}\n"
            f"    family: {name.split(' ')[0]}\n"
            f"    from_scene_reference: {_group_yaml(children, 4)}")

    config = f"""# Generated by ashen_easy.color_management -- analytic AgX/Filmic
# approximation, NOT Blender's OCIO config. Scene reference is
# Linear Rec.709; non-sRGB display colour spaces convert from linear
# Rec.709 (the linear-output view variants), mirroring the Python
# view_transform(display=...) pipeline rather than an XYZ connection.
ocio_profile_version: 2.1
name: ashen_easy
search_path: luts
strictparsing: true
luma: [0.2126, 0.7152, 0.0722]
roles:
  default: Linear Rec.709
  scene_linear: Linear Rec.709
  compositing_log: Filmic Log
  color_picking: sRGB
  texture_paint: sRGB
  default_byte: sRGB
  default_float: Linear Rec.709
  default_sequencer: sRGB
  data: Non-Color
  aces_interchange: ACES2065-1
  cie_xyz_d65_interchange: XYZ
  color_timing: ACEScct
file_rules:
  - !<Rule> {{name: EXR, colorspace: Linear Rec.709, pattern: "*", extension: "exr"}}
  - !<Rule> {{name: HDR, colorspace: Linear Rec.709, pattern: "*", extension: "hdr"}}
  - !<Rule> {{name: PNG, colorspace: sRGB, pattern: "*", extension: "png"}}
  - !<Rule> {{name: JPEG, colorspace: sRGB, pattern: "*", extension: "jpg"}}
  - !<Rule> {{name: Default, colorspace: Linear Rec.709}}
displays:
{chr(10).join(f"  {d}:" + chr(10) + view_lines(v) for d, v in displays.items())}
active_displays: [{", ".join(displays)}]
active_views: [{", ".join(name for name, _, _ in displays["sRGB"])}]
default_view_transform: AgX
view_transforms:
{chr(10).join(vt_yaml)}
display_colorspaces:
{chr(10).join(display_yaml)}
colorspaces:
{chr(10).join(spaces_yaml)}
"""
    config_path = os.path.join(directory, "config.ocio")
    with open(config_path, "w", encoding="utf-8") as fh:
        fh.write(config)
    return {"config": config_path, "agx_lut": agx_lut,
            "filmic_lut": filmic_lut, "luts": sorted(luts.values()),
            "displays": list(displays), "views": base_views,
            "note": "Analytic AgX/Filmic approximation; loadable by "
                    "PyOpenColorIO (verified in proof when available), "
                    "not Blender's config."}


def parse_ocio_config(text_or_path):
    """Subset-parse an OCIO config: colour-space, view-transform,
    display and view names, plus roles. Not a full OCIO loader --
    transforms are reported by name only, never executed."""
    text = _read_maybe_path(text_or_path)
    if "ocio_profile_version" not in text and "colorspaces" not in text:
        raise ValueError("does not look like an OCIO config "
                         "(no ocio_profile_version/colorspaces).")
    spaces = re.findall(
        r"!<ColorSpace>\s*\n\s*name:\s*(.+)", text)
    view_transforms = re.findall(
        r"!<ViewTransform>\s*\n\s*name:\s*(.+)", text)
    views = re.findall(r"!<View>\s*\{name:\s*([^,}]+)", text)
    displays = []
    in_displays = False
    for line in text.splitlines():
        if re.match(r"^displays:\s*$", line):
            in_displays = True
            continue
        if in_displays:
            m = re.match(r"^  ([^ ].*):\s*$", line)
            if m:
                displays.append(m.group(1).strip())
            elif re.match(r"^\S", line):
                in_displays = False
    roles = {}
    in_roles = False
    for line in text.splitlines():
        if re.match(r"^roles:\s*$", line):
            in_roles = True
            continue
        if in_roles:
            m = re.match(r"^  ([\w_]+):\s*(.+)$", line)
            if m:
                roles[m.group(1)] = m.group(2).strip()
            elif re.match(r"^\S", line):
                in_roles = False
    version = re.search(r"ocio_profile_version:\s*([\d.]+)", text)
    looks = re.findall(r"!<Look>\s*\n\s*name:\s*(.+)", text)
    file_rules = re.findall(r"!<Rule>\s*\{name:\s*([^,}]+)", text)
    return {"version": version.group(1) if version else None,
            "looks": [v.strip() for v in looks],
            "file_rules": [v.strip() for v in file_rules],
            "colorspaces": [s.strip() for s in spaces],
            "view_transforms": [v.strip() for v in view_transforms],
            "displays": displays,
            "views": [v.strip() for v in views],
            "roles": roles}


def describe():
    """JSON-serialisable catalogue of spaces, views, looks, displays."""
    return {
        "color_spaces": [
            {"name": s.name, "transfer": s.transfer,
             "white": list(s.white), "aliases": list(s.aliases),
             "description": s.description} for s in _SPACES],
        "views": list(VIEWS), "looks": list(LOOKS),
        "displays": list(DISPLAYS),
        "default_settings": ColorManagementSettings().to_dict(),
        "log_encoding": {"min_ev": LOG_MIN_EV, "max_ev": LOG_MAX_EV,
                         "range_stops": LOG_RANGE},
        "honest_limits": [
            "Analytic AgX/Filmic approximation, not Blender OCIO LUTs; "
            "not bit-identical to Blender.",
            "No PyOpenColorIO dependency; export_ocio_config writes a "
            "loadable config + .spi1d LUTs (verified with real "
            "PyOpenColorIO in proof when available), "
            "parse_ocio_config is a subset parser.",
            "HLG is per-channel OETF only (no OOTF).",
            "No ICC profiles, .spi3d/.3dl LUTs, or camera log spaces "
            "beyond ARRI LogC3 EI800; .spi1d/.cube LUTs are supported.",
            "OCIO looks are exported as sRGB-display view variants; "
            "exposure/gamma are not baked into the config.",
        ],
    }
