"""Easy materials, light rigs, fog and colour looks for Ashen Core.

One-file, AI-friendly layer over the real Ashen scene API (see
``Ashen Core/API.md``).  It contains no modelling, GUI or 2D code: it only
produces parameter values that Ashen already understands.

What Ashen Core actually supports (the contract this file is built on)::

    Material(color, roughness=.7, metallic=0, grain=0, reflection=0)
        # color: six sRGB hex digits; every control in [0, 1]
    Sun(direction, power=2.0, color=(1, .86, .67))
        # direction points from the receiver *toward* the sun, Z-up;
        # color is a linear RGB multiplier
    Scene(sun=..., ambient=.39, fog=.009, horizon=(...), zenith=(...),
          reflection_z=None, surface_time=0)
        # fog is exponential distance haze toward the horizon colour;
        # horizon/zenith are display RGB triples, normally in [0, 1]

Honest limits, baked into the presets below instead of hidden:

* There is **no emissive channel**, so "glow" presets fake it with a bright
  saturated colour, low roughness and some metallic (the shader adds a
  metallic rim term).  They will not bloom or light neighbours.
* There is **no transparency/alpha or refraction**, so "glass" presets are
  opaque pale tints with a sharp highlight.  ``reflection`` only does
  something on a horizontal surface at ``Scene(reflection_z=...)``.
* There is **one directional sun plus hemisphere ambient** -- no point,
  spot or area lights.  "Studio" therefore means a neutral sun plus high
  ambient fill; "night" means a weak blue sun (moonlight) plus low ambient.
* There is **no volumetric pass**.  Atmosphere presets give the real
  exponential ``fog`` density Ashen uses, plus advisory ``volumetric``
  numbers (density/anisotropy/height falloff) for a future renderer.
  Ashen itself ignores the volumetric numbers.
* There is **no post-processing grade**, so a colour "look" is applied by
  transforming material colours and rig colours before rendering.

Quick start::

    from materials import material, light_rig, atmosphere, look

    gold = material("gold")                      # MaterialSpec
    world = light_rig("sunset").to_scene()       # real ashen_core.Scene
    world.add(mesh, gold.to_ashen(), (0, 0, 0))

    # ... or without importing ashen_core at all:
    Material(**material("copper", roughness=0.2).kwargs())
    Scene(sun=Sun(**light_rig("map").sun_kwargs()),
          **light_rig("map").scene_kwargs())

    # one-call combos, flag stripes, map fills:
    recipe("map_pop")                            # dict of spec objects
    flag_stripes(["#ff9933", "#ffffff", "#138808"])
    country_fills(6)                             # 6 distinct matte fills

Discover everything with ``catalog()`` (JSON-serialisable) or
``list_materials()`` / ``list_rigs()`` / ``list_atmospheres()`` /
``list_looks()`` / ``list_recipes()``.  Names are forgiving: case, spaces
and hyphens are normalised and common aliases work (``"rose gold"``,
``"neon-cyan"``, ``"aluminum"``).  Unknown names raise ``ValueError``
with the closest matches.
"""

from __future__ import annotations

import colorsys
import difflib
import math
from dataclasses import dataclass, replace

__all__ = [
    # specs
    "MaterialSpec", "LightRig", "Atmosphere", "ColorLook",
    # lookup
    "material", "preset", "light_rig", "rig", "atmosphere", "look", "recipe",
    "list_materials", "list_rigs", "list_atmospheres", "list_looks",
    "list_recipes", "catalog",
    # builders
    "flag_material", "flag_stripes", "flag_palette", "map_material",
    "country_fills", "sun_direction",
    # colour helpers
    "parse_color", "rgb_to_hex", "hex_to_rgb", "mix_colors", "tint", "shade",
    # fog maths
    "fog_factor", "fog_for_visibility", "visibility_distance",
    # alpha material compositing
    "premultiply_rgba", "unpremultiply_rgba", "alpha_over_rgba",
]

# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

_NAMED_COLORS = {
    "black": "#000000", "white": "#ffffff", "red": "#e03131",
    "orange": "#f08c00", "yellow": "#ffd43b", "green": "#2f9e44",
    "teal": "#0ca678", "cyan": "#15aabf", "blue": "#1971c2",
    "navy": "#1b2a6b", "purple": "#7048e8", "pink": "#e64980",
    "magenta": "#d6336c", "brown": "#8a5a33", "grey": "#868e96",
    "gray": "#868e96", "gold": "#e4aa59", "silver": "#c9ced6",
    "copper": "#b87333", "saffron": "#ff9933",
}


def _norm(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    return "_".join(name.strip().lower().replace("-", " ").split())


def _lookup(table, aliases, name, kind):
    key = _norm(name)
    key = aliases.get(key, key)
    if key in table:
        return key, table[key]
    close = difflib.get_close_matches(key, list(table) + list(aliases), n=3)
    hint = f" Closest: {', '.join(close)}." if close else ""
    raise ValueError(
        f"unknown {kind} {name!r}.{hint} "
        f"Available: {', '.join(sorted(table))}")


def _clamp01(value, label):
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must be a finite number in [0, 1], got {value!r}")
    return value


def _positive(value, label, allow_zero=False):
    value = float(value)
    ok = math.isfinite(value) and (value >= 0 if allow_zero else value > 0)
    if not ok:
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{label} must be finite and {bound}, got {value!r}")
    return value


def _rgb_triple(value, label, hi=1.0):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be three numbers, got {value!r}") from None
    if len(items) != 3 or not all(math.isfinite(v) and 0.0 <= v <= hi for v in items):
        raise ValueError(f"{label} must be three finite numbers in [0, {hi:g}], got {value!r}")
    return items


# --------------------------------------------------------------------------
# colour helpers (sRGB, the space Ashen material hex colours live in)
# --------------------------------------------------------------------------

def parse_color(color):
    """Normalise a colour to ``#rrggbb``.

    Accepts ``#rgb``, ``#rrggbb``, ``rrggbb``, a basic colour name
    (``"teal"``, ``"saffron"`` ...), an ``(r, g, b)`` tuple of floats in
    [0, 1], or an ``(r, g, b)`` tuple of ints in [0, 255].
    """
    if isinstance(color, str):
        text = color.strip().lower()
        text = _NAMED_COLORS.get(text, text)
        digits = text[1:] if text.startswith("#") else text
        if len(digits) == 3 and all(c in "0123456789abcdef" for c in digits):
            digits = "".join(c * 2 for c in digits)
        if len(digits) == 6 and all(c in "0123456789abcdef" for c in digits):
            return "#" + digits
        raise ValueError(
            f"color must be #rgb, #rrggbb, a known colour name or an RGB "
            f"tuple, got {color!r}")
    try:
        items = tuple(color)
    except TypeError:
        raise ValueError(f"unsupported color {color!r}") from None
    if len(items) != 3:
        raise ValueError(f"color tuple must have 3 components, got {color!r}")
    if all(isinstance(v, int) and not isinstance(v, bool) for v in items):
        if not all(0 <= v <= 255 for v in items):
            raise ValueError(f"int color components must be in [0, 255], got {color!r}")
        return "#%02x%02x%02x" % items
    r, g, b = _rgb_triple(items, "color")
    return "#%02x%02x%02x" % tuple(round(v * 255) for v in (r, g, b))


def hex_to_rgb(color):
    """``#rrggbb`` -> ``(r, g, b)`` floats in [0, 1]."""
    digits = parse_color(color)[1:]
    return tuple(int(digits[i:i + 2], 16) / 255 for i in (0, 2, 4))


def rgb_to_hex(rgb):
    """``(r, g, b)`` floats in [0, 1] (clamped) -> ``#rrggbb``."""
    return "#%02x%02x%02x" % tuple(
        round(min(1.0, max(0.0, float(v))) * 255) for v in rgb)


def mix_colors(a, b, t=0.5):
    """Blend two colours in sRGB space; ``t=0`` is ``a``, ``t=1`` is ``b``."""
    t = _clamp01(t, "t")
    ra, rb = hex_to_rgb(a), hex_to_rgb(b)
    return rgb_to_hex(tuple(x + (y - x) * t for x, y in zip(ra, rb)))


def tint(color, amount=0.25):
    """Mix a colour toward white."""
    return mix_colors(color, "#ffffff", amount)


def shade(color, amount=0.25):
    """Mix a colour toward black."""
    return mix_colors(color, "#000000", amount)


# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class MaterialSpec:
    """One Ashen ``Material`` as plain data, plus a name and honest note."""

    name: str
    color: str
    roughness: float = 0.7
    metallic: float = 0.0
    grain: float = 0.0
    reflection: float = 0.0
    category: str = "custom"
    note: str = ""

    def __post_init__(self):
        object.__setattr__(self, "color", parse_color(self.color))
        for field in ("roughness", "metallic", "grain", "reflection"):
            object.__setattr__(self, field, _clamp01(getattr(self, field), field))

    def kwargs(self):
        """Keyword arguments for the real ``ashen_core.Material``."""
        return {"color": self.color, "roughness": self.roughness,
                "metallic": self.metallic, "grain": self.grain,
                "reflection": self.reflection}

    def as_dict(self):
        return {"name": self.name, "category": self.category, "note": self.note,
                **self.kwargs()}

    def to_ashen(self, material_cls=None):
        """Build a real ``ashen_core.Material`` (imported lazily)."""
        if material_cls is None:
            try:
                from ashen_core import Material as material_cls
            except ImportError as exc:
                raise ImportError(
                    "ashen_core is not importable here; use .kwargs() with "
                    "your own Material class, or pass material_cls=") from exc
        return material_cls(**self.kwargs())

    def replace(self, **changes):
        """Copy with fields changed, e.g. ``spec.replace(roughness=0.2)``."""
        unknown = set(changes) - {"name", "color", "roughness", "metallic",
                                  "grain", "reflection", "category", "note"}
        if unknown:
            raise ValueError(f"unknown material field(s): {', '.join(sorted(unknown))}")
        return replace(self, **changes)

    def with_color(self, color):
        return replace(self, color=parse_color(color))

    def blend(self, other, t=0.5):
        """Interpolate toward another spec (colour + PBR controls)."""
        t = _clamp01(t, "t")
        lerp = lambda a, b: a + (b - a) * t  # noqa: E731
        return MaterialSpec(
            name=f"{self.name}->{other.name}",
            color=mix_colors(self.color, other.color, t),
            roughness=lerp(self.roughness, other.roughness),
            metallic=lerp(self.metallic, other.metallic),
            grain=lerp(self.grain, other.grain),
            reflection=lerp(self.reflection, other.reflection),
            category=self.category, note=self.note)


# name: (color, roughness, metallic, grain, reflection, note)
_MATERIALS = {
    # -- metal: metallic near 1, tinted highlight does the work -----------
    "gold":        ("#e4aa59", 0.26, 0.90, 0.10, 0.0, "warm polished gold"),
    "rose_gold":   ("#e0a387", 0.30, 0.90, 0.08, 0.0, "pink-copper gold"),
    "copper":      ("#c46a3d", 0.32, 0.92, 0.18, 0.0, "copper, cf. Ashen sunset ring #df6a3a"),
    "brass":       ("#c2a13d", 0.34, 0.85, 0.12, 0.0, "brass (Ashen studies example)"),
    "bronze":      ("#7d5230", 0.46, 0.85, 0.30, 0.0, "aged bronze"),
    "silver":      ("#c0c8d1", 0.18, 0.95, 0.04, 0.0, "polished silver"),
    "chrome":      ("#d9e2ea", 0.04, 1.00, 0.00, 0.0, "mirror-bright chrome highlight"),
    "aluminium":   ("#b9bfc6", 0.45, 0.90, 0.10, 0.0, "brushed aluminium"),
    "steel":       ("#7e8894", 0.38, 0.90, 0.12, 0.0, "satin steel"),
    "iron":        ("#5a5e63", 0.62, 0.80, 0.35, 0.0, "rough dark iron"),
    "gunmetal":    ("#3c434c", 0.40, 0.88, 0.10, 0.0, "dark blue-grey metal"),
    "patina":      ("#397f7c", 0.45, 0.49, 0.55, 0.0, "oxidised copper green (Meridian example)"),
    # -- glass: NO transparency in Ashen; opaque tint + sharp highlight ---
    "clear_glass": ("#c7e6f0", 0.05, 0.00, 0.00, 0.90,
                    "opaque pale tint; reflection only on a reflection_z plane"),
    "blue_glass":  ("#7fb6d9", 0.07, 0.00, 0.00, 0.85, "opaque blue glass tint"),
    "green_glass": ("#7fc8a9", 0.07, 0.00, 0.00, 0.85, "opaque green glass tint"),
    "amber_glass": ("#e0a458", 0.09, 0.10, 0.00, 0.80, "opaque amber glass tint"),
    "frosted_glass": ("#e8ecec", 0.48, 0.00, 0.22, 0.35, "matte frosted panel"),
    "mirror":      ("#aebfca", 0.03, 1.00, 0.00, 1.00,
                    "brightest fake mirror; true mirror needs reflection_z plane"),
    # -- glow: NO emissive in Ashen; bright + metallic rim fakes it -------
    "glow_white":  ("#dff4ff", 0.06, 0.75, 0.00, 0.0, "fake emissive: bright, rim-lit"),
    "glow_cyan":   ("#19e3ff", 0.22, 0.40, 0.00, 0.0, "fake neon cyan"),
    "glow_blue":   ("#2f7bff", 0.22, 0.40, 0.00, 0.0, "fake neon blue"),
    "glow_magenta": ("#ff2fb3", 0.22, 0.40, 0.00, 0.0, "fake neon magenta"),
    "glow_orange": ("#ff7a1a", 0.24, 0.38, 0.00, 0.0, "fake neon / lava orange"),
    "glow_green":  ("#2bff88", 0.22, 0.40, 0.00, 0.0, "fake neon green"),
    "glow_red":    ("#ff3348", 0.22, 0.40, 0.00, 0.0, "fake neon red"),
    "glow_violet": ("#8b5bff", 0.22, 0.40, 0.00, 0.0, "fake neon violet"),
    # -- flag cloth: flat saturated colour, matte, a little grain ---------
    "flag_red":    ("#d62828", 0.85, 0.00, 0.12, 0.0, "matte flag cloth"),
    "flag_white":  ("#f2ead8", 0.90, 0.00, 0.10, 0.0, "matte flag cloth, off-white"),
    "flag_blue":   ("#1446a0", 0.85, 0.00, 0.12, 0.0, "matte flag cloth"),
    "flag_navy":   ("#10265c", 0.85, 0.00, 0.12, 0.0, "matte flag cloth"),
    "flag_green":  ("#138808", 0.85, 0.00, 0.12, 0.0, "matte flag cloth"),
    "flag_saffron": ("#ff9933", 0.85, 0.00, 0.12, 0.0, "matte flag cloth"),
    "flag_black":  ("#17181a", 0.88, 0.00, 0.10, 0.0, "matte flag cloth"),
    "flag_yellow": ("#ffce00", 0.85, 0.00, 0.12, 0.0, "matte flag cloth"),
    # -- map: readable fills/outlines for top-down map shots --------------
    "map_country": ("#2ea6a0", 0.72, 0.00, 0.04, 0.0, "default country fill, matte"),
    "map_country_alt": ("#e07a4a", 0.72, 0.00, 0.04, 0.0, "contrasting neighbour fill"),
    "map_highlight": ("#ff8c1a", 0.55, 0.15, 0.00, 0.0, "featured country, pops vs fills"),
    "map_outline": ("#ffffff", 0.45, 0.10, 0.00, 0.0, "bright country outline"),
    "map_glow_outline": ("#00b8c9", 0.30, 0.40, 0.00, 0.0, "glowing outline (fake emissive)"),
    "map_border":  ("#10222e", 0.80, 0.00, 0.00, 0.0, "dark border line"),
    "map_ocean":   ("#0a4d7a", 0.28, 0.20, 0.06, 0.55,
                    "deep ocean; reflection on reflection_z plane"),
    "map_land":    ("#cbb98a", 0.85, 0.00, 0.18, 0.0, "neutral landmass"),
    "map_capital": ("#ffd166", 0.30, 0.55, 0.00, 0.0, "capital marker, gold"),
    "map_route":   ("#ff4757", 0.40, 0.25, 0.00, 0.0, "route / arc line"),
    # -- basics ------------------------------------------------------------
    "plastic":     ("#3a86ff", 0.38, 0.00, 0.02, 0.0, "glossy coloured plastic"),
    "matte":       ("#9aa0a6", 0.92, 0.00, 0.05, 0.0, "flat matte grey"),
    "rubber":      ("#232527", 0.95, 0.00, 0.15, 0.0, "black rubber"),
    "stone":       ("#a89a86", 0.88, 0.00, 0.70, 0.0, "grainy stone"),
    "wood":        ("#a97c50", 0.78, 0.00, 0.55, 0.0, "grainy wood (flat preset; add texture= for image wood)"),
    "paper":       ("#eee0c2", 0.95, 0.00, 0.06, 0.0, "paper / card"),
    "water":       ("#094958", 0.18, 0.30, 0.00, 1.00,
                    "Ashen example water; use on reflection_z plane"),
}

_CATEGORY = {}
for _prefix, _cat in (("flag_", "flag"), ("map_", "map"), ("glow_", "glow")):
    for _name in _MATERIALS:
        if _name.startswith(_prefix):
            _CATEGORY[_name] = _cat
for _name in ("gold", "rose_gold", "copper", "brass", "bronze", "silver",
              "chrome", "aluminium", "steel", "iron", "gunmetal", "patina"):
    _CATEGORY[_name] = "metal"
for _name in ("clear_glass", "blue_glass", "green_glass", "amber_glass",
              "frosted_glass", "mirror"):
    _CATEGORY[_name] = "glass"
for _name in _MATERIALS:
    _CATEGORY.setdefault(_name, "basic")

_MATERIAL_ALIASES = {
    "golden": "gold", "aluminum": "aluminium", "dark_steel": "gunmetal",
    "glass": "clear_glass", "neon_cyan": "glow_cyan", "neon_blue": "glow_blue",
    "neon_pink": "glow_magenta", "neon_magenta": "glow_magenta",
    "neon_orange": "glow_orange", "neon_green": "glow_green",
    "neon_red": "glow_red", "neon_violet": "glow_violet",
    "neon_white": "glow_white", "country": "map_country",
    "highlight": "map_highlight", "outline": "map_outline",
    "ocean": "map_ocean", "land": "map_land", "capital": "map_capital",
}


def list_materials(category=None):
    """Preset names, optionally only one category
    (``metal``/``glass``/``glow``/``flag``/``map``/``basic``)."""
    if category is None:
        return sorted(_MATERIALS)
    cat = _norm(category)
    names = sorted(n for n in _MATERIALS if _CATEGORY[n] == cat)
    if not names:
        raise ValueError(f"unknown material category {category!r}. "
                         f"Available: {', '.join(sorted(set(_CATEGORY.values())))}")
    return names


def material(name="matte", color=None, **overrides):
    """Get a PBR preset, optionally recoloured / retuned.

    ``material("gold")``, ``material("plastic", "#ff006e")``,
    ``material("copper", roughness=0.15)``.  Overrides may set
    ``roughness``/``metallic``/``grain``/``reflection`` (each in [0, 1]).
    """
    key, (preset_color, rough, metal, grain, refl, note) = _lookup(
        _MATERIALS, _MATERIAL_ALIASES, name, "material")
    spec = MaterialSpec(name=key, color=preset_color, roughness=rough,
                        metallic=metal, grain=grain, reflection=refl,
                        category=_CATEGORY[key], note=note)
    if color is not None:
        spec = spec.with_color(color)
    if overrides:
        spec = spec.replace(**overrides)
    return spec


preset = material  # alias: preset("gold")


def flag_material(color):
    """Matte cloth material in any flag colour (one per stripe/panel;
    stripes are separate flat materials; or use one textured material)."""
    return MaterialSpec(name=f"flag_{parse_color(color)[1:]}",
                        color=color, roughness=0.85, metallic=0.0,
                        grain=0.12, reflection=0.0, category="flag",
                        note="matte flag cloth")


def flag_stripes(colors):
    """One cloth ``MaterialSpec`` per stripe colour, in order."""
    colors = list(colors)
    if not colors:
        raise ValueError("flag_stripes needs at least one colour")
    return [flag_material(c) for c in colors]


# Standard published flag colours (approximate hex), stripe order top->bottom
# or hoist->fly for vertical bands.
_FLAG_PALETTES = {
    "india": ["#ff9933", "#ffffff", "#138808", "#000080"],
    "france": ["#0055a4", "#ffffff", "#ef4135"],
    "italy": ["#008c45", "#f4f5f0", "#cd212a"],
    "germany": ["#000000", "#dd0000", "#ffce00"],
    "japan": ["#ffffff", "#bc002d"],
    "usa": ["#b22234", "#ffffff", "#3c3b6e"],
    "uk": ["#012169", "#ffffff", "#c8102e"],
    "brazil": ["#009c3b", "#ffdf00", "#002776"],
}


def flag_palette(country):
    """Stripe colours for a few well-known flags, as cloth specs.

    ``flag_palette("india")`` -> saffron, white, green, navy specs.
    For any other flag pass its colours to :func:`flag_stripes` directly.
    """
    key, colors = _lookup(_FLAG_PALETTES, {"america": "usa", "britain": "uk"},
                          country, "flag palette")
    specs = flag_stripes(colors)
    return [replace(s, name=f"{key}_{i}") for i, s in enumerate(specs)]


_MAP_ROLES = {
    "country": "map_country", "country_alt": "map_country_alt",
    "highlight": "map_highlight", "featured": "map_highlight",
    "outline": "map_outline", "glow_outline": "map_glow_outline",
    "border": "map_border", "ocean": "map_ocean", "sea": "map_ocean",
    "land": "map_land", "capital": "map_capital", "marker": "map_capital",
    "route": "map_route", "arc": "map_route",
}


def map_material(role="country", color=None, **overrides):
    """Map-role material: ``country``/``highlight``/``outline``/
    ``glow_outline``/``border``/``ocean``/``land``/``capital``/``route``."""
    key, preset_name = _lookup(_MAP_ROLES, {}, role, "map role")
    return material(preset_name, color=color, **overrides)


def country_fills(count, saturation=0.62, lightness=0.55, start_hue=0.52):
    """``count`` distinct matte country fills (golden-angle hues).

    Deterministic: same count -> same colours, neighbours in the list are
    far apart in hue, all readable against ``map_ocean``.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError(f"count must be a positive int, got {count!r}")
    saturation = _clamp01(saturation, "saturation")
    lightness = _clamp01(lightness, "lightness")
    specs = []
    for i in range(count):
        hue = (start_hue + i * 0.61803398875) % 1.0
        r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
        specs.append(MaterialSpec(
            name=f"country_fill_{i}", color=rgb_to_hex((r, g, b)),
            roughness=0.72, metallic=0.0, grain=0.04, reflection=0.0,
            category="map", note="generated country fill"))
    return specs


# --------------------------------------------------------------------------
# light rigs (one sun + ambient + sky + fog: everything Scene exposes)
# --------------------------------------------------------------------------

def sun_direction(azimuth_deg=0.0, elevation_deg=45.0):
    """Unit vector pointing *toward* the sun, Z-up.

    Azimuth 0 is +X, increasing toward +Y (same convention as
    ``Camera.orbit``); elevation 90 is directly overhead, 0 is horizon.
    """
    az, el = math.radians(float(azimuth_deg)), math.radians(float(elevation_deg))
    if not (math.isfinite(az) and math.isfinite(el)):
        raise ValueError("azimuth/elevation must be finite degrees")
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
            math.sin(el))


@dataclass(frozen=True)
class LightRig:
    """Everything ``Scene``/``Sun`` accept, as one named rig."""

    name: str
    sun_direction: tuple
    sun_power: float = 2.0
    sun_color: tuple = (1.0, 0.86, 0.67)   # linear RGB multiplier
    ambient: float = 0.39
    fog: float = 0.009
    horizon: tuple = (0.62, 0.69, 0.68)    # display RGB, also fog colour
    zenith: tuple = (0.10, 0.23, 0.36)
    reflection_z: float | None = None
    surface_time: float = 0.0
    note: str = ""

    def __post_init__(self):
        try:
            direction = tuple(float(v) for v in self.sun_direction)
        except (TypeError, ValueError):
            raise ValueError(
                f"sun_direction must be three finite numbers, "
                f"got {self.sun_direction!r}") from None
        if len(direction) != 3 or not all(math.isfinite(v) for v in direction):
            raise ValueError(f"sun_direction must be three finite numbers, got {self.sun_direction!r}")
        length = math.sqrt(sum(v * v for v in direction))
        if length < 1e-9:
            raise ValueError("sun_direction must be nonzero")
        object.__setattr__(self, "sun_direction",
                           tuple(v / length for v in direction))
        object.__setattr__(self, "sun_power",
                           _positive(self.sun_power, "sun_power", allow_zero=True))
        object.__setattr__(self, "sun_color",
                           _rgb_triple(self.sun_color, "sun_color", hi=1e9))
        object.__setattr__(self, "ambient",
                           _positive(self.ambient, "ambient", allow_zero=True))
        object.__setattr__(self, "fog",
                           _positive(self.fog, "fog", allow_zero=True))
        object.__setattr__(self, "horizon", _rgb_triple(self.horizon, "horizon"))
        object.__setattr__(self, "zenith", _rgb_triple(self.zenith, "zenith"))
        if self.reflection_z is not None:
            object.__setattr__(self, "reflection_z", float(self.reflection_z))
        object.__setattr__(self, "surface_time", float(self.surface_time))

    def sun_kwargs(self):
        """Keyword arguments for the real ``ashen_core.Sun``."""
        return {"direction": self.sun_direction, "power": self.sun_power,
                "color": self.sun_color}

    def scene_kwargs(self):
        """Keyword arguments for ``ashen_core.Scene`` *except* ``sun``:
        ``Scene(sun=Sun(**rig.sun_kwargs()), **rig.scene_kwargs())``."""
        return {"ambient": self.ambient, "fog": self.fog,
                "horizon": self.horizon, "zenith": self.zenith,
                "reflection_z": self.reflection_z,
                "surface_time": self.surface_time}

    def as_dict(self):
        return {"name": self.name, "note": self.note,
                "sun": {"direction": list(self.sun_direction),
                        "power": self.sun_power, "color": list(self.sun_color)},
                "ambient": self.ambient, "fog": self.fog,
                "horizon": list(self.horizon), "zenith": list(self.zenith),
                "reflection_z": self.reflection_z,
                "surface_time": self.surface_time}

    def to_scene(self, scene_cls=None, sun_cls=None):
        """Build a real ``ashen_core.Scene`` (imported lazily)."""
        if scene_cls is None or sun_cls is None:
            try:
                from ashen_core import Scene as _Scene, Sun as _Sun
            except ImportError as exc:
                raise ImportError(
                    "ashen_core is not importable here; use .sun_kwargs() / "
                    ".scene_kwargs(), or pass scene_cls=/sun_cls=") from exc
            scene_cls = scene_cls or _Scene
            sun_cls = sun_cls or _Sun
        return scene_cls(sun=sun_cls(**self.sun_kwargs()), **self.scene_kwargs())

    def apply_to(self, scene):
        """Overwrite an existing scene's sun/ambient/fog/sky in place.
        Needs a real ``Sun`` for ``scene.sun``; imports ashen_core lazily,
        falling back to a plain namespace with the same fields."""
        try:
            from ashen_core import Sun
            scene.sun = Sun(**self.sun_kwargs())
        except ImportError:
            from types import SimpleNamespace
            scene.sun = SimpleNamespace(**self.sun_kwargs())
        for key, value in self.scene_kwargs().items():
            setattr(scene, key, value)
        return scene

    def replace(self, **changes):
        unknown = set(changes) - {"name", "sun_direction", "sun_power",
                                  "sun_color", "ambient", "fog", "horizon",
                                  "zenith", "reflection_z", "surface_time",
                                  "note"}
        if unknown:
            raise ValueError(f"unknown rig field(s): {', '.join(sorted(unknown))}")
        return replace(self, **changes)

    def with_fog(self, fog, sky=False):
        """Copy with fog from a density, an atmosphere name or Atmosphere.

        Only the fog density is taken by default, so a curated rig sky
        (sunset horizon, flat map background) survives; pass ``sky=True``
        to also adopt the atmosphere's horizon/zenith colours.  Note the
        shader fades fog toward the horizon colour either way.
        """
        if isinstance(fog, Atmosphere):
            if sky:
                return replace(self, fog=fog.fog, horizon=fog.horizon,
                               zenith=fog.zenith)
            return replace(self, fog=fog.fog)
        if isinstance(fog, str):
            return self.with_fog(atmosphere(fog), sky=sky)
        return replace(self, fog=_positive(fog, "fog", allow_zero=True))

    def blend(self, other, t=0.5):
        """Interpolate toward another rig (e.g. sunset -> night over time)."""
        t = _clamp01(t, "t")
        lerp = lambda a, b: a + (b - a) * t  # noqa: E731
        lerp3 = lambda a, b: tuple(lerp(x, y) for x, y in zip(a, b))  # noqa: E731
        return LightRig(
            name=f"{self.name}->{other.name}",
            sun_direction=lerp3(self.sun_direction, other.sun_direction),
            sun_power=lerp(self.sun_power, other.sun_power),
            sun_color=lerp3(self.sun_color, other.sun_color),
            ambient=lerp(self.ambient, other.ambient),
            fog=lerp(self.fog, other.fog),
            horizon=lerp3(self.horizon, other.horizon),
            zenith=lerp3(self.zenith, other.zenith),
            reflection_z=self.reflection_z, surface_time=self.surface_time,
            note=self.note)


# name: dict(azimuth, elevation, power, sun_color, ambient, fog, horizon, zenith, note)
_RIGS = {
    "sunset": dict(azimuth=205, elevation=9, power=3.2, sun_color=(1.0, 0.62, 0.38),
                   ambient=0.28, fog=0.012, horizon=(0.98, 0.55, 0.32),
                   zenith=(0.16, 0.25, 0.48),
                   note="low warm sun, long shadows, orange horizon"),
    "dawn": dict(azimuth=25, elevation=14, power=2.6, sun_color=(1.0, 0.78, 0.58),
                 ambient=0.34, fog=0.014, horizon=(0.92, 0.72, 0.55),
                 zenith=(0.30, 0.45, 0.66), note="soft early light, hazy horizon"),
    "noon": dict(azimuth=140, elevation=68, power=2.8, sun_color=(1.0, 0.97, 0.90),
                 ambient=0.45, fog=0.006, horizon=(0.72, 0.82, 0.88),
                 zenith=(0.18, 0.42, 0.72), note="high neutral sun, short shadows"),
    "overcast": dict(azimuth=120, elevation=55, power=0.9, sun_color=(0.92, 0.95, 1.0),
                     ambient=0.85, fog=0.010, horizon=(0.78, 0.80, 0.82),
                     zenith=(0.55, 0.60, 0.66),
                     note="weak sun, ambient does the work, soft look"),
    "studio": dict(azimuth=35, elevation=52, power=2.2, sun_color=(1.0, 0.98, 0.95),
                   ambient=0.85, fog=0.0, horizon=(0.92, 0.93, 0.94),
                   zenith=(0.75, 0.80, 0.86),
                   note="one neutral sun + high ambient fill (Ashen has no fill lights)"),
    "night": dict(azimuth=120, elevation=38, power=0.55, sun_color=(0.55, 0.68, 1.0),
                  ambient=0.12, fog=0.014, horizon=(0.05, 0.08, 0.16),
                  zenith=(0.01, 0.02, 0.07),
                  note="moonlight: weak blue sun, dark sky; pair with glow materials"),
    "map": dict(azimuth=-35, elevation=72, power=1.9, sun_color=(1.0, 0.97, 0.92),
                ambient=0.78, fog=0.0, horizon=(0.04, 0.22, 0.37),
                zenith=(0.04, 0.22, 0.37),
                note="near top-down, even light, flat ocean-colour background, no fog"),
}
_RIG_ALIASES = {"golden_hour": "sunset", "product": "studio",
                "moonlight": "night", "midnight": "night",
                "map_shorts": "map", "top_down": "map", "day": "noon"}


def list_rigs():
    return sorted(_RIGS)


def light_rig(name="noon", intensity=1.0, azimuth=None, elevation=None,
              fog=None, **overrides):
    """Get a light rig: ``sunset``/``dawn``/``noon``/``overcast``/
    ``studio``/``night``/``map``.

    ``intensity`` scales sun power and ambient together;
    ``azimuth``/``elevation`` (degrees) move the sun; ``fog`` accepts a
    density, atmosphere name or :class:`Atmosphere`; other overrides set
    rig fields directly (``ambient=``, ``sun_color=``, ``horizon=`` ...).
    """
    key, cfg = _lookup(_RIGS, _RIG_ALIASES, name, "light rig")
    intensity = _positive(intensity, "intensity", allow_zero=True)
    rig = LightRig(
        name=key,
        sun_direction=sun_direction(
            cfg["azimuth"] if azimuth is None else azimuth,
            cfg["elevation"] if elevation is None else elevation),
        sun_power=cfg["power"] * intensity, sun_color=cfg["sun_color"],
        ambient=cfg["ambient"] * intensity, fog=cfg["fog"],
        horizon=cfg["horizon"], zenith=cfg["zenith"], note=cfg["note"])
    if overrides:
        rig = rig.replace(**overrides)
    if fog is not None:
        rig = rig.with_fog(fog)
    return rig


rig = light_rig  # alias: rig("sunset")


# --------------------------------------------------------------------------
# fog / atmosphere (+ advisory volumetric numbers Ashen does not consume)
# --------------------------------------------------------------------------

def fog_factor(density, distance):
    """Fraction of surface colour surviving Ashen's exponential fog:
    ``exp(-density * distance)`` (the shader mixes toward horizon)."""
    density = _positive(density, "density", allow_zero=True)
    distance = _positive(distance, "distance", allow_zero=True)
    return math.exp(-density * distance)


def fog_for_visibility(visibility_m):
    """Fog density at which only 5% of colour survives at ``visibility_m``."""
    return -math.log(0.05) / _positive(visibility_m, "visibility_m")


def visibility_distance(density):
    """Distance at which only 5% of colour survives (``inf`` if no fog)."""
    density = _positive(density, "density", allow_zero=True)
    return math.inf if density == 0 else -math.log(0.05) / density


def _rgba(value, name):
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be (r, g, b, a) numbers, got {value!r}") \
            from None
    if len(vals) == 3:
        vals = vals + (1.0,)
    if len(vals) != 4 or not all(math.isfinite(v) and 0.0 <= v <= 1.0
                                 for v in vals):
        raise ValueError(f"{name} channels must be in [0, 1], got {value!r}")
    return vals


def premultiply_rgba(rgba):
    """Straight alpha -> premultiplied: RGB *= alpha, alpha preserved."""
    r, g, b, a = _rgba(rgba, "rgba")
    return (r * a, g * a, b * a, a)


def unpremultiply_rgba(rgba):
    """Premultiplied -> straight alpha (RGB /= alpha; a=0 gives black)."""
    r, g, b, a = _rgba(rgba, "rgba")
    if a <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(1.0, r / a), min(1.0, g / a), min(1.0, b / a), a)


def alpha_over_rgba(foreground, background, premultiplied=False):
    """Straight-alpha 'over': fg material colour over a (possibly
    translucent) background. Out alpha = a_fg + a_bg*(1-a_fg); RGB is
    un-premultiplied back to straight alpha. ``premultiplied=True``
    treats fg RGB as already multiplied by its alpha."""
    fr, fg, fb, fa = _rgba(foreground, "foreground")
    br, bg, bb, ba = _rgba(background, "background")
    if not premultiplied:
        fr, fg, fb = fr * fa, fg * fa, fb * fa
    out_a = fa + ba * (1.0 - fa)
    if out_a <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    keep = ba * (1.0 - fa)
    return tuple(min(1.0, (f + b * keep) / out_a)
                 for f, b in ((fr, br), (fg, bg), (fb, bb))) + (out_a,)


@dataclass(frozen=True)
class Atmosphere:
    """Real Ashen fog (density + horizon/zenith colours) plus advisory
    volumetric parameters.  Ashen Core has no volumetric pass, so
    ``volumetric_*`` values are documentation for a future renderer --
    only ``fog``/``horizon``/``zenith`` change an Ashen render."""

    name: str
    fog: float
    horizon: tuple
    zenith: tuple
    volumetric_density: float = 0.0
    volumetric_anisotropy: float = 0.0    # -1 back-scatter .. 1 forward
    volumetric_height_falloff: float = 0.0
    volumetric_color: str = "#ffffff"
    note: str = ""

    def __post_init__(self):
        object.__setattr__(self, "fog",
                           _positive(self.fog, "fog", allow_zero=True))
        object.__setattr__(self, "horizon", _rgb_triple(self.horizon, "horizon"))
        object.__setattr__(self, "zenith", _rgb_triple(self.zenith, "zenith"))
        object.__setattr__(self, "volumetric_density", _positive(
            self.volumetric_density, "volumetric_density", allow_zero=True))
        anisotropy = float(self.volumetric_anisotropy)
        if not math.isfinite(anisotropy) or not -1.0 <= anisotropy <= 1.0:
            raise ValueError("volumetric_anisotropy must be in [-1, 1]")
        object.__setattr__(self, "volumetric_anisotropy", anisotropy)
        object.__setattr__(self, "volumetric_height_falloff", _positive(
            self.volumetric_height_falloff, "volumetric_height_falloff",
            allow_zero=True))
        object.__setattr__(self, "volumetric_color",
                           parse_color(self.volumetric_color))

    @property
    def visibility_m(self):
        return visibility_distance(self.fog)

    def scene_kwargs(self):
        """``Scene`` kwargs this atmosphere controls (fog + sky colours)."""
        return {"fog": self.fog, "horizon": self.horizon, "zenith": self.zenith}

    def volumetric_params(self):
        """Advisory volumetric settings (not consumed by Ashen Core)."""
        return {"density": self.volumetric_density,
                "anisotropy": self.volumetric_anisotropy,
                "height_falloff": self.volumetric_height_falloff,
                "color": self.volumetric_color}

    def as_dict(self):
        return {"name": self.name, "note": self.note, "fog": self.fog,
                "visibility_m": self.visibility_m,
                "horizon": list(self.horizon), "zenith": list(self.zenith),
                "volumetric": self.volumetric_params()}

    def apply_to_rig(self, rig):
        """Rig with this atmosphere's fog *and* sky colours."""
        return rig.with_fog(self, sky=True)

    def with_density(self, density):
        """Copy with a new fog density (visibility updates with it)."""
        return replace(self, fog=_positive(density, "fog density",
                                           allow_zero=True))

    def apply_to_scene(self, scene):
        """Write fog/horizon/zenith onto a scene object in place."""
        for key, value in self.scene_kwargs().items():
            setattr(scene, key, value)
        return scene


# name: (fog, horizon, zenith, vol_density, anisotropy, height_falloff, vol_color, note)
_ATMOSPHERES = {
    "clear": (0.002, (0.72, 0.82, 0.88), (0.18, 0.42, 0.72),
              0.0, 0.0, 0.0, "#ffffff", "crisp air, distant haze only"),
    "haze": (0.009, (0.80, 0.78, 0.70), (0.35, 0.50, 0.68),
             0.010, 0.35, 0.08, "#e8e0cc", "Ashen default-ish distance haze"),
    "mist": (0.020, (0.82, 0.85, 0.86), (0.55, 0.63, 0.70),
             0.035, 0.45, 0.25, "#eef3f4", "soft morning mist, ~150 m visibility"),
    "fog": (0.045, (0.78, 0.80, 0.82), (0.62, 0.66, 0.70),
            0.080, 0.30, 0.18, "#e6eaec", "thick fog, ~67 m visibility"),
    "dense_fog": (0.090, (0.74, 0.76, 0.78), (0.66, 0.68, 0.70),
                  0.160, 0.20, 0.12, "#dde2e4", "whiteout, ~33 m visibility"),
    "dust": (0.025, (0.88, 0.70, 0.48), (0.55, 0.48, 0.40),
             0.045, 0.55, 0.30, "#e8c491", "warm dust / desert air"),
    "smoke": (0.060, (0.32, 0.30, 0.30), (0.16, 0.15, 0.16),
              0.120, 0.15, 0.40, "#8a8585", "dark smoke, low visibility"),
    "night_mist": (0.030, (0.06, 0.09, 0.16), (0.01, 0.02, 0.07),
                   0.050, 0.40, 0.35, "#9db8d8", "blue night mist for glow scenes"),
}
_ATMOSPHERE_ALIASES = {"none": "clear", "whiteout": "dense_fog",
                       "desert": "dust"}


def list_atmospheres():
    return sorted(_ATMOSPHERES)


def atmosphere(name="haze", visibility_m=None, **overrides):
    """Get a fog/atmosphere preset, optionally retargeted to a visibility
    distance in metres: ``atmosphere("mist", visibility_m=80)``."""
    key, cfg = _lookup(_ATMOSPHERES, _ATMOSPHERE_ALIASES, name, "atmosphere")
    fog, horizon, zenith, vd, aniso, falloff, vcolor, note = cfg
    if visibility_m is not None:
        fog = fog_for_visibility(visibility_m)
    atmo = Atmosphere(name=key, fog=fog, horizon=horizon, zenith=zenith,
                      volumetric_density=vd, volumetric_anisotropy=aniso,
                      volumetric_height_falloff=falloff,
                      volumetric_color=vcolor, note=note)
    if overrides:
        unknown = set(overrides) - {"fog", "horizon", "zenith",
                                    "volumetric_density",
                                    "volumetric_anisotropy",
                                    "volumetric_height_falloff",
                                    "volumetric_color", "note", "name"}
        if unknown:
            raise ValueError(
                f"unknown atmosphere field(s): {', '.join(sorted(unknown))}")
        atmo = replace(atmo, **overrides)
    return atmo


# --------------------------------------------------------------------------
# colour looks (no post grade in Ashen: transform colours before render)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ColorLook:
    """A grade expressed as colour transforms.

    ``saturation``/``contrast``/``brightness`` are multipliers (1 = neutral),
    ``temperature`` in [-1, 1] shifts blue<->warm, ``fade`` in [0, 1] lifts
    blacks toward grey (vintage).  Apply to material colours and/or a rig.
    """

    name: str
    saturation: float = 1.0
    contrast: float = 1.0
    brightness: float = 1.0
    temperature: float = 0.0
    fade: float = 0.0
    note: str = ""

    def __post_init__(self):
        for field in ("saturation", "contrast", "brightness"):
            object.__setattr__(self, field,
                               _positive(getattr(self, field), field,
                                         allow_zero=True))
        temperature = float(self.temperature)
        if not math.isfinite(temperature) or not -1.0 <= temperature <= 1.0:
            raise ValueError("temperature must be in [-1, 1]")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "fade", _clamp01(self.fade, "fade"))

    def _grade_rgb(self, rgb):
        r, g, b = (float(v) for v in rgb)
        # temperature: warm boosts red, cuts blue (and vice versa)
        r *= 1.0 + 0.18 * self.temperature
        b *= 1.0 - 0.22 * self.temperature
        # saturation around luma
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        r, g, b = (luma + (v - luma) * self.saturation for v in (r, g, b))
        # contrast around mid-grey, then brightness, then fade lift
        out = []
        for v in (r, g, b):
            v = (v - 0.5) * self.contrast + 0.5
            v *= self.brightness
            v = v * (1.0 - self.fade) + 0.18 * self.fade
            out.append(min(1.0, max(0.0, v)))
        return tuple(out)

    def apply_to_color(self, color):
        """Grade one colour, returning ``#rrggbb``."""
        return rgb_to_hex(self._grade_rgb(hex_to_rgb(color)))

    def apply_to_material(self, spec):
        return spec.with_color(self.apply_to_color(spec.color))

    def apply_to_rig(self, rig):
        """Grade a rig's sun colour, horizon and zenith.

        Sun colour is a linear multiplier, so it is graded gently
        (temperature only, via channel scaling) rather than through the
        display-space curve used for sky colours.
        """
        warm = self.temperature
        sun = (rig.sun_color[0] * (1.0 + 0.15 * warm),
               rig.sun_color[1],
               rig.sun_color[2] * (1.0 - 0.20 * warm))
        return rig.replace(
            sun_color=tuple(max(0.0, v) for v in sun),
            horizon=self._grade_rgb(rig.horizon),
            zenith=self._grade_rgb(rig.zenith),
            ambient=rig.ambient * self.brightness)

    def as_dict(self):
        return {"name": self.name, "note": self.note,
                "saturation": self.saturation, "contrast": self.contrast,
                "brightness": self.brightness,
                "temperature": self.temperature, "fade": self.fade}


_LOOKS = {
    "neutral": dict(note="no grade"),
    "warm": dict(saturation=1.08, temperature=0.55, brightness=1.02,
                 note="golden warmth"),
    "cool": dict(saturation=1.02, temperature=-0.55, contrast=1.04,
                 note="blue, crisp"),
    "teal_orange": dict(saturation=1.22, contrast=1.10, temperature=0.25,
                        note="blockbuster teal/orange push"),
    "vivid": dict(saturation=1.35, contrast=1.08, brightness=1.04,
                  note="punchy social-video colour"),
    "map_pop": dict(saturation=1.30, contrast=1.06, brightness=1.06,
                    note="map fills that pop on a phone screen"),
    "pastel": dict(saturation=0.62, contrast=0.88, brightness=1.10, fade=0.18,
                   note="soft pastel"),
    "vintage": dict(saturation=0.78, contrast=0.92, temperature=0.35, fade=0.30,
                    note="faded film"),
    "noir": dict(saturation=0.08, contrast=1.28, brightness=0.94,
                 note="near-monochrome, hard contrast"),
    "sunset_glow": dict(saturation=1.20, contrast=1.05, temperature=0.70,
                        brightness=1.03, note="extra sunset warmth"),
}
_LOOK_ALIASES = {"none": "neutral", "mono": "noir", "black_and_white": "noir",
                 "film": "vintage", "pop": "vivid"}


def list_looks():
    return sorted(_LOOKS)


def look(name="neutral", **overrides):
    """Get a colour look: ``neutral``/``warm``/``cool``/``teal_orange``/
    ``vivid``/``map_pop``/``pastel``/``vintage``/``noir``/``sunset_glow``."""
    key, cfg = _lookup(_LOOKS, _LOOK_ALIASES, name, "colour look")
    fields = {k: v for k, v in cfg.items() if k != "note"}
    fields.update(overrides)
    unknown = set(fields) - {"saturation", "contrast", "brightness",
                             "temperature", "fade"}
    if unknown:
        raise ValueError(f"unknown look field(s): {', '.join(sorted(unknown))}")
    return ColorLook(name=key, note=cfg.get("note", ""), **fields)


# --------------------------------------------------------------------------
# recipes: one-call material + rig + atmosphere + look combos
# --------------------------------------------------------------------------

_RECIPES = {
    "map_pop": ("map_highlight", "map", "clear", "map_pop"),
    "sunset_gold": ("gold", "sunset", "haze", "sunset_glow"),
    "night_glow": ("glow_cyan", "night", "night_mist", "cool"),
    "studio_product": ("chrome", "studio", "clear", "vivid"),
    "glass_studio": ("clear_glass", "studio", "clear", "neutral"),
    "flag_vivid": ("flag_red", "noon", "clear", "vivid"),
    "copper_sunset": ("copper", "sunset", "haze", "warm"),
}


def list_recipes():
    return sorted(_RECIPES)


def recipe(name):
    """One-call combo as ``{"material": MaterialSpec, "rig": LightRig,
    "atmosphere": Atmosphere, "look": ColorLook}`` with the look already
    applied to the material colour and the atmosphere's fog density folded
    into the rig (rig sky colours are kept),
    so ``recipe("map_pop")["rig"].to_scene()`` is ready to render."""
    key, (mat, rig_name, atmo, look_name) = _lookup(
        _RECIPES, {}, name, "recipe")
    grade = look(look_name)
    air = atmosphere(atmo)
    return {
        "name": key,
        "material": grade.apply_to_material(material(mat)),
        "rig": grade.apply_to_rig(light_rig(rig_name).with_fog(air)),
        "atmosphere": air,
        "look": grade,
    }


def catalog():
    """Everything available, as JSON-serialisable data (for AI discovery)."""
    return {
        "materials": {name: material(name).as_dict() for name in list_materials()},
        "material_categories": {cat: list_materials(cat)
                                for cat in sorted(set(_CATEGORY.values()))},
        "flag_palettes": {k: list(v) for k, v in sorted(_FLAG_PALETTES.items())},
        "map_roles": sorted(_MAP_ROLES),
        "rigs": {name: light_rig(name).as_dict() for name in list_rigs()},
        "atmospheres": {name: atmosphere(name).as_dict()
                        for name in list_atmospheres()},
        "looks": {name: look(name).as_dict() for name in list_looks()},
        "recipes": {name: list(_RECIPES[name]) for name in list_recipes()},
        "advanced_materials": {name: advanced_material(name).as_dict()
                               for name in list_advanced_materials()},
        "material_node_types": {name: {"output": out,
                                       "inputs": sorted(inputs)}
                                for name, (out, inputs)
                                in sorted(NODE_TYPES.items())},
        "ashen_limits": [
            "no emissive channel: glow presets fake it with colour + metallic rim",
            "no transparency/refraction: glass presets are opaque tints",
            "reflection only acts on a horizontal reflection_z plane",
            "one sun + ambient only: no point/spot/area lights",
            "no volumetric pass: volumetric_* numbers are advisory only",
            "flag stripes / map fills are separate flat materials (or one UV texture)",
            "no post grade: looks transform colours before rendering",
        ],
    }


# --------------------------------------------------------------------------
# Advanced principled lobes: subsurface / clearcoat / sheen / anisotropy /
# specular tint / thin-film iridescence (Blender Principled BSDF parity).
#
# Ashen Core's raster Material has none of these channels, so
# ``PrincipledParams.to_material_spec()`` is an honest lossy downgrade.
# The lobes ARE real shading here: ``shade_principled`` evaluates them,
# ``pathtrace.Material`` accepts the same fields and shades them in its
# direct-sun term, and the node-graph IR below compiles to these params.
# Colours in/out of the lobe functions are linear RGB tuples unless a
# ``#rrggbb`` string is passed where a colour is accepted.
# --------------------------------------------------------------------------

def _v3(value, label):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be three numbers, got {value!r}") from None
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise ValueError(f"{label} must be three finite numbers, got {value!r}")
    return items


def _vnorm(v, label="vector"):
    v = _v3(v, label)
    n = math.sqrt(sum(x * x for x in v))
    if n < 1e-12:
        raise ValueError(f"{label} must be non-zero, got {v!r}")
    return tuple(x / n for x in v)


def _vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _linear_color(color):
    """'#rrggbb'/name/sRGB tuple -> linear RGB; linear tuple passes via
    ``(r, g, b)`` only when already flagged by caller.  Strings and
    0..255 ints are sRGB; float tuples are taken as linear."""
    if isinstance(color, str):
        return tuple(c ** 2.2 for c in hex_to_rgb(color))
    items = _v3(color, "color")
    if any(c < 0.0 for c in items):
        raise ValueError(f"color channels must be >= 0, got {color!r}")
    return items


def _ggx(cos_half, roughness):
    alpha = max(float(roughness), 0.02) ** 2
    a2 = alpha * alpha
    denom = cos_half * cos_half * (a2 - 1.0) + 1.0
    return a2 / (math.pi * denom * denom)


def _schlick(cos_theta, f0):
    m = 1.0 - min(1.0, max(0.0, cos_theta))
    m5 = m ** 5
    if isinstance(f0, tuple):
        return tuple(f + (1.0 - f) * m5 for f in f0)
    return f0 + (1.0 - f0) * m5


def subsurface_scattering(normal, view, light_dir, color="#e8a58c",
                          radius=(1.0, 0.35, 0.2), amount=1.0):
    """Subsurface scattering term (linear RGB, before light colour).

    Wrap lighting softens the terminator by the per-channel scattering
    ``radius`` (red wraps furthest, as in skin/wax), plus a transmission
    glow when the light is behind the surface relative to the viewer
    (backlit ear / candle wax).  ``amount`` in [0, 1] scales the lobe;
    0 returns black.  This is a diffusion-profile approximation, not a
    random-walk volume solve -- stated plainly, it is what the proof
    render shades."""
    amount = _clamp01(amount, "subsurface amount")
    n, v, l = _vnorm(normal, "normal"), _vnorm(view, "view"), _vnorm(light_dir, "light_dir")
    tint = _linear_color(color)
    rad = _v3(radius, "subsurface_radius")
    if any(r < 0.0 or r > 4.0 for r in rad):
        raise ValueError(f"subsurface_radius channels must be in [0, 4], got {radius!r}")
    cos_nl = _vdot(n, l)
    # Back-scatter: light travelling toward the viewer through the body.
    through = max(0.0, _vdot(v, tuple(-x for x in l))) ** 3
    out = []
    for c in range(3):
        wrap = min(0.9, 0.55 * rad[c])
        wrapped = max(0.0, (cos_nl + wrap) / (1.0 + wrap)) ** 2
        diffuse = max(0.0, cos_nl)
        extra = max(0.0, wrapped - diffuse)          # only the SSS gain
        glow = through * min(1.0, rad[c]) * 0.85
        out.append(amount * tint[c] * (extra + glow) / math.pi * 2.2)
    return tuple(out)


def clearcoat_layer(normal, view, light_dir, coat=1.0, coat_roughness=0.08,
                    ior=1.5):
    """Clearcoat layer specular (scalar, before light colour).

    A second, sharp GGX lobe over the base with its own roughness and a
    dielectric Fresnel from ``ior`` (car paint / lacquered wood).  Peaks
    when the half-vector aligns with the normal; grazing angles reflect
    more.  ``coat`` (alias clearcoat) in [0, 1] scales it."""
    coat = _clamp01(coat, "coat")
    coat_roughness = _clamp01(coat_roughness, "coat_roughness")
    ior = float(ior)
    if not math.isfinite(ior) or ior < 1.0:
        raise ValueError(f"coat ior must be >= 1, got {ior!r}")
    n, v, l = _vnorm(normal, "normal"), _vnorm(view, "view"), _vnorm(light_dir, "light_dir")
    cos_nl = _vdot(n, l)
    if cos_nl <= 0.0 or coat == 0.0:
        return 0.0
    h = _vnorm(tuple(v[i] + l[i] for i in range(3)), "half vector")
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    fresnel = _schlick(max(0.0, _vdot(v, h)), f0)
    return coat * _ggx(max(0.0, _vdot(n, h)), coat_roughness) \
        * fresnel * cos_nl * 0.25


# Blender calls it both coat and clearcoat; accept either name.
clearcoat = clearcoat_layer


def sheen_fabric(normal, view, light_dir, color="#ffffff", roughness=0.5,
                 amount=1.0):
    """Sheen fabric lobe (linear RGB): retro-reflective rim glow of
    velvet / silk / cloth.  Strongest at grazing view angles and when
    light and view are opposed; near-zero face-on, unlike diffuse."""
    amount = _clamp01(amount, "sheen amount")
    roughness = _clamp01(roughness, "sheen_roughness")
    n, v, l = _vnorm(normal, "normal"), _vnorm(view, "view"), _vnorm(light_dir, "light_dir")
    tint = _linear_color(color)
    cos_nl, cos_nv = _vdot(n, l), _vdot(n, v)
    if amount == 0.0:
        return (0.0, 0.0, 0.0)
    h = _vnorm(tuple(v[i] + l[i] for i in range(3)), "half vector")
    cos_nh = min(1.0, max(0.0, _vdot(n, h)))
    sin_nh = math.sqrt(max(0.0, 1.0 - cos_nh * cos_nh))
    # Charlie sheen distribution (Estevez & Kulla), bounded for proofs.
    r = max(roughness, 0.05)
    charlie = (2.0 + 1.0 / r) * (sin_nh ** (1.0 / r)) / (2.0 * math.pi)
    grazing = (1.0 - min(1.0, max(0.0, cos_nv))) ** 2
    retro = max(0.0, _vdot(v, tuple(-x for x in l))) * 0.5 + 0.5
    k = amount * charlie * max(0.0, cos_nl) * (0.25 + grazing) * retro
    return tuple(min(2.0, tint[c] * k) for c in range(3))


def anisotropic_roughness(roughness, anisotropy):
    """(roughness_tangent, roughness_bitangent) for brushed metal/hair:
    anisotropy in [0, 1] stretches the highlight along the tangent."""
    roughness = _clamp01(roughness, "roughness")
    anisotropy = _clamp01(anisotropy, "anisotropy")
    aspect = math.sqrt(max(0.05, 1.0 - 0.9 * anisotropy))
    return (min(1.0, roughness / aspect), max(0.02, roughness * aspect))


def anisotropy_factor(normal, tangent, view, light_dir, roughness=0.35,
                      anisotropy=0.8):
    """Anisotropic GGX highlight scale vs the isotropic lobe: >1 when the
    half-vector lies along the brushed tangent, <1 across it, exactly 1
    at anisotropy=0."""
    anisotropy = _clamp01(anisotropy, "anisotropy")
    if anisotropy == 0.0:
        return 1.0
    n = _vnorm(normal, "normal")
    t = _vnorm(tuple(tangent[i] - n[i] * _vdot(tangent, n) for i in range(3)),
               "tangent")
    b = (n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2],
         n[0] * t[1] - n[1] * t[0])
    v, l = _vnorm(view, "view"), _vnorm(light_dir, "light_dir")
    h = _vnorm(tuple(v[i] + l[i] for i in range(3)), "half vector")
    rt, rb = anisotropic_roughness(roughness, anisotropy)
    ht, hb, hn = _vdot(h, t), _vdot(h, b), max(0.0, _vdot(h, n))
    denom = (ht / max(rt, 0.02)) ** 2 + (hb / max(rb, 0.02)) ** 2 + hn * hn
    aniso_d = 1.0 / (math.pi * max(rt, 0.02) * max(rb, 0.02) * denom * denom)
    iso_d = _ggx(hn, roughness)
    return max(0.05, min(8.0, aniso_d / max(iso_d, 1e-9)))


def specular_tint(base_color, metallic=0.0, tint_amount=0.5):
    """F0 reflectance (linear RGB): dielectric 0.04 grey tinted toward the
    base colour by ``tint_amount``; metals use the base colour itself."""
    metallic = _clamp01(metallic, "metallic")
    tint_amount = _clamp01(tint_amount, "specular_tint")
    base = _linear_color(base_color)
    lum = max(0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2], 1e-6)
    tinted = tuple(0.04 * min(2.5, base[c] / lum) for c in range(3))
    dielectric = tuple(0.04 + (tinted[c] - 0.04) * tint_amount for c in range(3))
    return tuple(dielectric[c] + (base[c] - dielectric[c]) * metallic
                 for c in range(3))


def thin_film_iridescence(cos_theta, thickness_nm=400.0, ior=1.3, amount=1.0):
    """Thin-film iridescence RGB multiplier (soap bubble / oil / beetle).

    Two-beam interference: optical path ``2 * ior * thickness * cos_t``
    per wavelength (650/550/450 nm) with the pi phase flip at the top
    surface, so hue shifts with viewing angle and film thickness.
    ``amount`` blends toward neutral white (1, 1, 1)."""
    amount = _clamp01(amount, "thin_film amount")
    thickness_nm = float(thickness_nm)
    if not math.isfinite(thickness_nm) or thickness_nm <= 0:
        raise ValueError(f"thin film thickness must be > 0 nm, got {thickness_nm!r}")
    ior = float(ior)
    if not math.isfinite(ior) or ior < 1.0:
        raise ValueError(f"thin film ior must be >= 1, got {ior!r}")
    cos_i = min(1.0, max(0.0, float(cos_theta)))
    sin_t = math.sqrt(max(0.0, 1.0 - cos_i * cos_i)) / ior
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
    path = 2.0 * ior * thickness_nm * cos_t
    out = []
    for wavelength in (650.0, 550.0, 450.0):
        intensity = 0.5 + 0.5 * math.cos(
            2.0 * math.pi * path / wavelength + math.pi)
        out.append(1.0 + (intensity * 1.6 - 0.8) * amount)
    return tuple(max(0.0, v) for v in out)


@dataclass(frozen=True)
class PrincipledParams:
    """Full principled material: every Blender lobe as plain data.

    ``base_color``/``subsurface_color``/``sheen_color``/``emission`` are
    ``#rrggbb``; all weights in [0, 1]; ``subsurface_radius`` is the RGB
    diffusion radius; ``thin_film`` is iridescence amount with
    ``thin_film_thickness_nm``; ``coat`` is clearcoat (alias accepted in
    :meth:`replace` / graph inputs)."""

    name: str = "principled"
    base_color: str = "#cccccc"
    roughness: float = 0.5
    metallic: float = 0.0
    subsurface: float = 0.0
    subsurface_color: str = "#e8a58c"
    subsurface_radius: tuple = (1.0, 0.35, 0.2)
    coat: float = 0.0
    coat_roughness: float = 0.08
    sheen: float = 0.0
    sheen_color: str = "#ffffff"
    sheen_roughness: float = 0.5
    anisotropy: float = 0.0
    specular_tint_amount: float = 0.0
    thin_film: float = 0.0
    thin_film_thickness_nm: float = 400.0
    ior: float = 1.45
    transmission: float = 0.0   # pathtrace dielectric lobe (glass)
    alpha: float = 1.0          # 1 opaque; <1 transparent pass-through
    transparent_color: str = "#ffffff"  # tint of the pass-through ray
    holdout: float = 0.0        # 1 = holdout hole (path ends, alpha 0)
    # Interior volume (Principled Volume / Absorption / Scatter nodes):
    # sigma_s = density*volume_color, sigma_a = density*(1-absorption).
    volume_density: float = 0.0
    volume_color: str = "#ffffff"
    volume_anisotropy: float = 0.0
    volume_absorption_color: str = "#ffffff"
    volume_emission_color: str = "#000000"
    volume_emission_strength: float = 0.0
    volume_blackbody_intensity: float = 0.0
    volume_blackbody_tint: str = "#ffffff"
    volume_temperature: float = 1000.0
    emission: str = "#000000"
    emission_strength: float = 0.0
    # Blender 4.x Principled sub-inputs (Ember breadth): all real data,
    # validated/blended/serialised; pathtrace_kwargs stays the subset the
    # renderer consumes today, the rest shade in shade_principled/graphs.
    specular_ior_level: float = 0.5
    diffuse_roughness: float = 0.0
    transmission_roughness: float = 0.0
    subsurface_scale: float = 1.0
    subsurface_ior: float = 1.4
    subsurface_anisotropy: float = 0.0
    coat_tint: str = "#ffffff"
    coat_normal: tuple = None
    anisotropy_rotation: float = 0.0
    thin_film_ior: float = 1.3
    tangent: tuple = None
    normal: tuple = None        # per-fragment shading normal (Bump/
    # NormalMap node output), world space; None = geometric normal.
    # Resolved per hit by pathtrace, so it is not in pathtrace_kwargs().

    def __post_init__(self):
        for field in ("base_color", "subsurface_color", "sheen_color", "emission",
                      "transparent_color", "volume_color",
                      "volume_absorption_color", "volume_emission_color",
                      "volume_blackbody_tint", "coat_tint"):
            object.__setattr__(self, field, parse_color(getattr(self, field)))
        for field in ("roughness", "metallic", "subsurface", "coat",
                      "coat_roughness", "sheen", "sheen_roughness",
                      "anisotropy", "specular_tint_amount", "thin_film",
                      "transmission", "alpha", "holdout",
                      "specular_ior_level", "diffuse_roughness",
                      "transmission_roughness"):
            object.__setattr__(self, field, _clamp01(getattr(self, field), field))
        radius = _v3(self.subsurface_radius, "subsurface_radius")
        if any(r < 0.0 or r > 4.0 for r in radius):
            raise ValueError("subsurface_radius channels must be in [0, 4]")
        object.__setattr__(self, "subsurface_radius", radius)
        if not math.isfinite(float(self.thin_film_thickness_nm)) \
                or float(self.thin_film_thickness_nm) <= 0:
            raise ValueError("thin_film_thickness_nm must be > 0")
        object.__setattr__(self, "thin_film_thickness_nm",
                           float(self.thin_film_thickness_nm))
        if not math.isfinite(float(self.ior)) or float(self.ior) < 1.0:
            raise ValueError("ior must be >= 1")
        object.__setattr__(self, "ior", float(self.ior))
        object.__setattr__(self, "emission_strength",
                           _positive(self.emission_strength,
                                     "emission_strength", allow_zero=True))
        for field in ("volume_density", "volume_emission_strength",
                      "volume_blackbody_intensity"):
            object.__setattr__(self, field, _positive(
                getattr(self, field), field, allow_zero=True))
        if not math.isfinite(float(self.volume_anisotropy)) or not \
                -0.999 <= float(self.volume_anisotropy) <= 0.999:
            raise ValueError("volume_anisotropy must be in [-0.999, 0.999]")
        object.__setattr__(self, "volume_anisotropy",
                           float(self.volume_anisotropy))
        if not math.isfinite(float(self.volume_temperature)) or not \
                100.0 <= float(self.volume_temperature) <= 40000.0:
            raise ValueError("volume_temperature must be in [100, 40000] K")
        object.__setattr__(self, "volume_temperature",
                           float(self.volume_temperature))
        if self.normal is not None:
            object.__setattr__(self, "normal",
                               _vnorm(self.normal, "normal"))
        for _f, _lo, _hi in (("subsurface_scale", 0.0, 100.0),
                             ("subsurface_ior", 1.0, 3.0),
                             ("subsurface_anisotropy", -0.999, 0.999),
                             ("thin_film_ior", 1.0, 3.0),
                             ("anisotropy_rotation", -1.0, 1.0)):
            _v = float(getattr(self, _f))
            if not math.isfinite(_v) or not _lo <= _v <= _hi:
                raise ValueError(f"{_f} must be in [{_lo}, {_hi}], got {_v}")
            object.__setattr__(self, _f, _v)
        for _f in ("coat_normal", "tangent"):
            if getattr(self, _f) is not None:
                object.__setattr__(self, _f, _vnorm(getattr(self, _f), _f))

    @property
    def clearcoat(self):
        return self.coat

    @property
    def rgba(self):
        """(linear r, g, b, alpha) -- alpha preserved from the material."""
        return _linear_color(self.base_color) + (self.alpha,)

    def composite_over(self, background_rgba):
        """This material's colour/alpha over a background RGBA."""
        return alpha_over_rgba(self.rgba, background_rgba)

    def replace(self, **changes):
        if "clearcoat" in changes:
            changes["coat"] = changes.pop("clearcoat")
        if "specular_tint" in changes:
            changes["specular_tint_amount"] = changes.pop("specular_tint")
        unknown = set(changes) - set(self.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown principled field(s): {', '.join(sorted(unknown))}")
        return replace(self, **changes)

    def blend(self, other, t=0.5):
        """Mix-shader blend toward ``other`` (t=0 self, t=1 other)."""
        t = _clamp01(t, "t")
        lerp = lambda a, b: a + (b - a) * t  # noqa: E731
        num = ("roughness", "metallic", "subsurface", "coat", "coat_roughness",
               "sheen", "sheen_roughness", "anisotropy",
               "specular_tint_amount", "thin_film", "thin_film_thickness_nm",
               "ior", "emission_strength", "transmission", "alpha",
               "holdout", "volume_density", "volume_anisotropy",
               "volume_emission_strength", "volume_blackbody_intensity",
               "volume_temperature", "specular_ior_level",
               "diffuse_roughness", "transmission_roughness",
               "subsurface_scale", "subsurface_ior",
               "subsurface_anisotropy", "anisotropy_rotation",
               "thin_film_ior")
        changes = {f: lerp(getattr(self, f), getattr(other, f)) for f in num}
        for f in ("base_color", "subsurface_color", "sheen_color", "emission",
                  "transparent_color", "volume_color",
                  "volume_absorption_color", "volume_emission_color",
                  "volume_blackbody_tint", "coat_tint"):
            changes[f] = mix_colors(getattr(self, f), getattr(other, f), t)
        changes["subsurface_radius"] = tuple(
            lerp(a, b) for a, b in zip(self.subsurface_radius,
                                       other.subsurface_radius))
        if self.normal is not None and other.normal is not None:
            blended = tuple(lerp(a, b) for a, b in zip(self.normal,
                                                        other.normal))
            changes["normal"] = _vnorm(blended, "normal") \
                if _vdot(blended, blended) > 1e-12 else other.normal
        else:
            changes["normal"] = other.normal if t >= 0.5 else self.normal
        changes["name"] = f"{self.name}->{other.name}"
        return replace(self, **changes)

    def as_dict(self):
        out = {f: getattr(self, f) for f in self.__dataclass_fields__}
        out["subsurface_radius"] = list(self.subsurface_radius)
        out["normal"] = list(self.normal) if self.normal else None
        for _f in ("coat_normal", "tangent"):
            out[_f] = list(getattr(self, _f)) if getattr(self, _f) else None
        return out

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if "clearcoat" in data:
            data["coat"] = data.pop("clearcoat")
        if "subsurface_radius" in data:
            data["subsurface_radius"] = tuple(data["subsurface_radius"])
        if data.get("normal") is not None:
            data["normal"] = tuple(data["normal"])
        for _f in ("coat_normal", "tangent"):
            if data.get(_f) is not None:
                data[_f] = tuple(data[_f])
        return cls(**data)

    def to_material_spec(self):
        """Lossy downgrade to Ashen Core raster MaterialSpec (no SSS/coat/
        sheen channels there): coat sharpens, sheen softens, SSS warms."""
        color = self.base_color
        if self.subsurface > 0:
            color = mix_colors(color, self.subsurface_color,
                               0.35 * self.subsurface)
        rough = self.roughness * (1.0 - 0.6 * self.coat) \
            + 0.25 * self.sheen * (1.0 - self.roughness)
        return MaterialSpec(
            name=self.name, color=color, roughness=min(1.0, rough),
            metallic=self.metallic, grain=0.0,
            reflection=self.coat * 0.8, category="principled",
            note="lossy: SSS/coat/sheen/aniso/thin-film dropped for Ashen Core")

    def pathtrace_kwargs(self):
        """Kwargs for ``pathtrace.Material`` (which shades every lobe)."""
        em = tuple(c * self.emission_strength
                   for c in _linear_color(self.emission))
        return {
            "albedo": self.base_color, "roughness": self.roughness,
            "metallic": self.metallic, "emission": em,
            "subsurface": self.subsurface,
            "subsurface_color": self.subsurface_color,
            "subsurface_radius": self.subsurface_radius,
            "coat": self.coat, "coat_roughness": self.coat_roughness,
            "sheen": self.sheen, "sheen_color": self.sheen_color,
            "sheen_roughness": self.sheen_roughness,
            "anisotropy": self.anisotropy,
            "specular_tint": self.specular_tint_amount,
            "thin_film": self.thin_film,
            "thin_film_thickness_nm": self.thin_film_thickness_nm,
            "transmission": self.transmission,
            "ior": min(3.0, max(1.0, self.ior)),
            "alpha": self.alpha, "transparent_color": self.transparent_color,
            "holdout": self.holdout,
            "volume_density": self.volume_density,
            "volume_color": self.volume_color,
            "volume_anisotropy": self.volume_anisotropy,
            "volume_absorption_color": self.volume_absorption_color,
            "volume_emission_color": self.volume_emission_color,
            "volume_emission_strength": self.volume_emission_strength,
            "volume_blackbody_intensity": self.volume_blackbody_intensity,
            "volume_blackbody_tint": self.volume_blackbody_tint,
            "volume_temperature": self.volume_temperature,
        }


def shade_principled(params, normal, view, light_dir,
                     light_color=(1.0, 1.0, 1.0), tangent=None):
    """Direct-light shading of PrincipledParams -> linear RGB.

    Diffuse (suppressed by metallic, wrapped by SSS) + GGX specular with
    specular-tint F0 and anisotropy stretch + clearcoat lobe + sheen
    lobe + thin-film tint on the specular/coat reflection + emission.
    ``view``/``light_dir`` point from the surface toward viewer/light."""
    if not isinstance(params, PrincipledParams):
        params = PrincipledParams.from_dict(params)
    n = _vnorm(normal, "normal")
    v, l = _vnorm(view, "view"), _vnorm(light_dir, "light_dir")
    light = _v3(light_color, "light_color")
    base = _linear_color(params.base_color)
    cos_nl, cos_nv = _vdot(n, l), max(0.0, _vdot(n, v))
    rgb = [c * params.emission_strength
           for c in _linear_color(params.emission)]
    if cos_nl <= 0.0 and params.subsurface == 0.0:
        return tuple(rgb)
    h = _vnorm(tuple(v[i] + l[i] for i in range(3)), "half vector") \
        if cos_nl > 0 else n
    f0 = specular_tint(params.base_color, params.metallic,
                       params.specular_tint_amount)
    fresnel = _schlick(max(0.0, _vdot(v, h)), f0)
    film = thin_film_iridescence(cos_nv, params.thin_film_thickness_nm,
                                 amount=params.thin_film) \
        if params.thin_film > 0 else (1.0, 1.0, 1.0)
    aniso = anisotropy_factor(n, tangent, v, l, params.roughness,
                              params.anisotropy) \
        if params.anisotropy > 0 and tangent is not None else 1.0
    spec_d = _ggx(max(0.0, _vdot(n, h)), params.roughness) * aniso
    coat = clearcoat_layer(n, v, l, params.coat, params.coat_roughness)
    sss = subsurface_scattering(n, v, l, params.subsurface_color,
                                params.subsurface_radius, params.subsurface) \
        if params.subsurface > 0 else (0.0, 0.0, 0.0)
    sheen = sheen_fabric(n, v, l, params.sheen_color,
                         params.sheen_roughness, params.sheen) \
        if params.sheen > 0 else (0.0, 0.0, 0.0)
    diffuse_k = (1.0 - params.metallic) * max(0.0, cos_nl) / math.pi \
        * (1.0 - 0.5 * params.subsurface)
    for c in range(3):
        spec = spec_d * fresnel[c] * film[c] * max(0.0, cos_nl) * 0.25
        rgb[c] += light[c] * (base[c] * diffuse_k + spec
                              + coat * film[c] + sss[c] + sheen[c])
    return tuple(rgb)


_ADVANCED = {
    "skin": dict(base_color="#d99a78", roughness=0.55, subsurface=0.85,
                 subsurface_color="#c0392b", subsurface_radius=(1.2, 0.45, 0.25),
                 sheen=0.15, sheen_color="#ffd9c4"),
    "wax": dict(base_color="#f2e3c2", roughness=0.45, subsurface=1.0,
                subsurface_color="#e8862e", subsurface_radius=(1.6, 0.8, 0.4)),
    "marble": dict(base_color="#e8e6e0", roughness=0.32, subsurface=0.55,
                   subsurface_color="#cfd8dc", subsurface_radius=(0.9, 0.9, 0.9),
                   coat=0.25, coat_roughness=0.15),
    "jade": dict(base_color="#2e8b6e", roughness=0.28, subsurface=0.8,
                 subsurface_color="#57d9a3", subsurface_radius=(0.5, 1.1, 0.7),
                 coat=0.4, coat_roughness=0.1),
    "car_paint": dict(base_color="#8c1626", roughness=0.42, metallic=0.25,
                      coat=1.0, coat_roughness=0.05, specular_tint_amount=0.6),
    "lacquered_wood": dict(base_color="#7a4a26", roughness=0.6, coat=0.85,
                           coat_roughness=0.12),
    "velvet": dict(base_color="#4a145e", roughness=0.92, sheen=1.0,
                   sheen_color="#c77dff", sheen_roughness=0.45),
    "silk": dict(base_color="#b03060", roughness=0.55, sheen=0.8,
                 sheen_color="#ffb3d1", sheen_roughness=0.3, anisotropy=0.4),
    "brushed_steel": dict(base_color="#b9bfc6", roughness=0.38, metallic=0.95,
                          anisotropy=0.85),
    "soap_bubble": dict(base_color="#dfe9f2", roughness=0.06, coat=0.7,
                        coat_roughness=0.03, thin_film=1.0,
                        thin_film_thickness_nm=380.0),
    "oil_slick": dict(base_color="#20242c", roughness=0.18, coat=0.9,
                      coat_roughness=0.06, thin_film=0.95,
                      thin_film_thickness_nm=520.0),
    "beetle_shell": dict(base_color="#14532d", roughness=0.25, metallic=0.35,
                         coat=0.8, coat_roughness=0.08, thin_film=0.8,
                         thin_film_thickness_nm=300.0),
}
_ADVANCED_ALIASES = {"clearcoat_paint": "car_paint", "candle_wax": "wax",
                     "fabric": "velvet", "bubble": "soap_bubble",
                     "iridescent": "soap_bubble"}


def list_advanced_materials():
    return sorted(_ADVANCED)


def advanced_material(name="wax", **overrides):
    """Principled preset with real lobes: skin/wax/marble/jade (SSS),
    car_paint/lacquered_wood (coat), velvet/silk (sheen),
    brushed_steel (anisotropy), soap_bubble/oil_slick/beetle_shell
    (thin film).  Overrides replace any PrincipledParams field."""
    key, cfg = _lookup(_ADVANCED, _ADVANCED_ALIASES, name, "advanced material")
    params = PrincipledParams(name=key, **cfg)
    return params.replace(**overrides) if overrides else params



# --------------------------------------------------------------------------
# Material node graph IR (code, not GUI): typed sockets, links, groups,
# JSON round-trip, evaluation to PrincipledParams / value / colour.
#
#     g = MaterialNodeGraph("car")
#     paint = g.add_node("principled", base_color="#8c1626", coat=1.0)
#     flake = g.add_node("principled", base_color="#d9e2ea", metallic=1.0)
#     fr = g.add_node("fresnel", ior=1.45)
#     mix = g.add_node("mix_shader")
#     g.connect(paint, mix, "shader1"); g.connect(flake, mix, "shader2")
#     g.connect(fr, mix, "fac"); g.set_output(mix)
#     params = g.compile({"normal": (0, 0, 1), "view": (0, -1, 0.4)})
# --------------------------------------------------------------------------

# type -> (output kind, {input: (kind, default)})
NODE_TYPES = {
    "principled": ("shader", {
        "base_color": ("color", "#cccccc"), "roughness": ("value", 0.5),
        "metallic": ("value", 0.0), "subsurface": ("value", 0.0),
        "subsurface_color": ("color", "#e8a58c"),
        "coat": ("value", 0.0), "clearcoat": ("value", None),
        "coat_roughness": ("value", 0.08), "sheen": ("value", 0.0),
        "sheen_color": ("color", "#ffffff"),
        "sheen_roughness": ("value", 0.5), "anisotropy": ("value", 0.0),
        "specular_tint": ("value", 0.0), "thin_film": ("value", 0.0),
        "emission": ("color", "#000000"),
        "emission_strength": ("value", 0.0),
        "alpha": ("value", 1.0),
        "ior": ("value", 1.45), "transmission": ("value", 0.0),
        "transmission_roughness": ("value", 0.0),
        "specular_ior_level": ("value", 0.5),
        "diffuse_roughness": ("value", 0.0),
        "subsurface_scale": ("value", 1.0),
        "subsurface_radius": ("vector", (1.0, 0.35, 0.2)),
        "subsurface_ior": ("value", 1.4),
        "subsurface_anisotropy": ("value", 0.0),
        "coat_tint": ("color", "#ffffff"),
        "coat_normal": ("vector", None),
        "anisotropy_rotation": ("value", 0.0),
        "thin_film_ior": ("value", 1.3),
        "tangent": ("vector", None),
        "normal": ("vector", None)}),
    # -- wave10: Glass / Transparent / Holdout / Volume ------------------
    "glass": ("shader", {"color": ("color", "#ffffff"),
                         "roughness": ("value", 0.0),
                         "ior": ("value", 1.45),
                         "normal": ("vector", None)}),
    "transparent": ("shader", {"color": ("color", "#ffffff")}),
    "holdout": ("shader", {}),
    "principled_volume": ("shader", {
        "color": ("color", "#ffffff"), "density": ("value", 1.0),
        "anisotropy": ("value", 0.0),
        "absorption_color": ("color", "#ffffff"),
        "emission_strength": ("value", 0.0),
        "emission_color": ("color", "#000000"),
        "blackbody_intensity": ("value", 0.0),
        "blackbody_tint": ("color", "#ffffff"),
        "temperature": ("value", 1000.0)}),
    "volume_absorption": ("shader", {"color": ("color", "#ffffff"),
                                     "density": ("value", 1.0)}),
    "volume_scatter": ("shader", {"color": ("color", "#ffffff"),
                                  "density": ("value", 1.0),
                                  "anisotropy": ("value", 0.0)}),
    # -- wave10: Geometry / Object Info (multi-output, see NODE_OUTPUTS) -
    "geometry": ("vector", {}),
    "object_info": ("vector", {}),
    "diffuse": ("shader", {"color": ("color", "#cccccc"),
                           "roughness": ("value", 0.9),
                           "normal": ("vector", None)}),
    "glossy": ("shader", {"color": ("color", "#ffffff"),
                          "roughness": ("value", 0.15),
                          "normal": ("vector", None)}),
    "emission_shader": ("shader", {"color": ("color", "#ffffff"),
                                   "strength": ("value", 1.0)}),
    "mix_shader": ("shader", {"fac": ("value", 0.5),
                              "shader1": ("shader", None),
                              "shader2": ("shader", None)}),
    "add_shader": ("shader", {"shader1": ("shader", None),
                              "shader2": ("shader", None)}),
    "fresnel": ("value", {"ior": ("value", 1.45)}),
    "layer_weight": ("value", {"blend": ("value", 0.5)}),
    "shader_to_rgb": ("color", {"shader": ("shader", None)}),
    "color": ("color", {"color": ("color", "#ffffff")}),
    "value": ("value", {"value": ("value", 0.0)}),
    # Mix (colour): params blend_type=<MIX_BLEND_TYPES>,
    # clamp_factor=True, clamp_result=False (Blender Mix node).
    "mix_color": ("color", {"fac": ("value", 0.5),
                            "color1": ("color", "#000000"),
                            "color2": ("color", "#ffffff")}),
    # -- shader-node expansion (Blender names work as aliases) -----------
    # Texture Coordinate: outputs are vectors, see NODE_OUTPUTS.
    "tex_coord": ("vector", {}),
    # Mapping: params type=point|texture|vector|normal.
    "mapping": ("vector", {"vector": ("vector", (0.0, 0.0, 0.0)),
                           "location": ("vector", (0.0, 0.0, 0.0)),
                           "rotation": ("vector", (0.0, 0.0, 0.0)),
                           "scale": ("vector", (1.0, 1.0, 1.0))}),
    # Image Texture: params image=<textures.Texture|sample_linear obj>
    # or pixels=[[(r,g,b[,a]), ...], ...] (top row first, 0..1 or 0..255),
    # extension=repeat|clip|extend|mirror, interpolation=linear|closest,
    # color_space=srgb|non-color|linear.
    "image": ("color", {"vector": ("vector", None)}),
    # Noise Texture (value-noise fractal, deterministic): params
    # noise_type=fbm|multifractal|hybrid_multifractal|
    # ridged_multifractal|heterogeneous_terrain, normalize=True, seed=.
    "noise": ("value", {"vector": ("vector", None), "w": ("value", 0.0),
                        "scale": ("value", 5.0), "detail": ("value", 2.0),
                        "roughness": ("value", 0.5),
                        "lacunarity": ("value", 2.0),
                        "offset": ("value", 0.0), "gain": ("value", 1.0),
                        "distortion": ("value", 0.0)}),
    # Voronoi Texture: params feature=f1|f2|smooth_f1|distance_to_edge|
    # n_sphere_radius, metric=euclidean|manhattan|chebyshev|minkowski,
    # exponent=, smoothness=, dimension=1|2|3|4, seed=.
    "voronoi": ("value", {"vector": ("vector", None), "w": ("value", 0.0),
                          "scale": ("value", 5.0),
                          "randomness": ("value", 1.0)}),
    # Wave Texture: params wave_type=bands|rings,
    # bands_direction=x|y|z|diagonal, rings_direction=x|y|z|spherical,
    # wave_profile=sin|saw|tri, seed=.
    "wave": ("value", {"vector": ("vector", None), "w": ("value", 0.0),
                       "scale": ("value", 5.0),
                       "distortion": ("value", 0.0),
                       "detail": ("value", 2.0),
                       "detail_scale": ("value", 1.0),
                       "detail_roughness": ("value", 0.5),
                       "phase_offset": ("value", 0.0)}),
    # Gradient Texture: params gradient_type=linear|quadratic|easing|
    # diagonal|spherical|quadratic_sphere|radial.
    "gradient": ("value", {"vector": ("vector", None),
                           "w": ("value", 0.0)}),
    # Color Ramp: params stops=[(pos, color[, alpha]), ...],
    # interpolation=linear|constant|ease|cardinal|bspline.
    "color_ramp": ("color", {"fac": ("value", 0.5)}),
    # Math: params operation=<Blender op>, use_clamp=False.
    "math": ("value", {"value1": ("value", 0.5), "value2": ("value", 0.5),
                       "value3": ("value", 0.5)}),
    # Bump: height -> perturbed normal (finite differences over the
    # height subgraph, so any node chain can drive it);
    # params invert=False, epsilon=.
    "bump": ("vector", {"strength": ("value", 1.0),
                        "distance": ("value", 1.0),
                        "height": ("value", 0.0),
                        "normal": ("vector", None)}),
    # Normal Map: tangent-space decode; params space=tangent|object|world,
    # invert_green=False (DirectX-style maps).
    "normal_map": ("vector", {"strength": ("value", 1.0),
                              "color": ("color", (0.5, 0.5, 1.0))}),
    # Normal: a fixed direction; outputs normal + dot with the view.
    "normal": ("vector", {"normal": ("vector", (0.0, 0.0, 1.0))}),
    "vector": ("vector", {"vector": ("vector", (0.0, 0.0, 0.0))}),
    "separate_xyz": ("value", {"vector": ("vector", (0.0, 0.0, 0.0))}),
    "combine_xyz": ("vector", {"x": ("value", 0.0), "y": ("value", 0.0),
                               "z": ("value", 0.0)}),
    "group": ("shader", {}),   # inputs = the group's exposed inputs
}

# Multi-output nodes: type -> {output name: socket kind}.  A link picks an
# output with connect(src, dst, input, output="fac"); without one the
# type's default output (first listed here / NODE_TYPES kind) is used.
NODE_OUTPUTS = {
    "principled": {"shader": "shader"}, "diffuse": {"shader": "shader"},
    "glossy": {"shader": "shader"},
    "emission_shader": {"shader": "shader"},
    "mix_shader": {"shader": "shader"}, "add_shader": {"shader": "shader"},
    "glass": {"shader": "shader"}, "transparent": {"shader": "shader"},
    "holdout": {"shader": "shader"},
    "principled_volume": {"shader": "shader"},
    "volume_absorption": {"shader": "shader"},
    "volume_scatter": {"shader": "shader"},
    "geometry": {"position": "vector", "normal": "vector",
                 "tangent": "vector", "true_normal": "vector",
                 "incoming": "vector", "parametric": "vector",
                 "backfacing": "value", "pointiness": "value",
                 "random_per_island": "value"},
    "object_info": {"location": "vector", "color": "color",
                    "alpha": "value", "object_index": "value",
                    "material_index": "value", "random": "value"},
    "group": {"shader": "shader"},
    "fresnel": {"fac": "value"}, "layer_weight": {"fac": "value"},
    "value": {"value": "value"}, "math": {"value": "value"},
    "shader_to_rgb": {"color": "color"}, "color": {"color": "color"},
    "mix_color": {"color": "color"},
    "color_ramp": {"color": "color", "alpha": "value"},
    "wave": {"color": "color", "fac": "value"},
    "gradient": {"color": "color", "fac": "value"},
    "normal": {"normal": "vector", "dot": "value"},
    "tex_coord": {"generated": "vector", "object": "vector",
                  "uv": "vector", "normal": "vector", "camera": "vector",
                  "window": "vector", "reflection": "vector"},
    "mapping": {"vector": "vector"}, "vector": {"vector": "vector"},
    "combine_xyz": {"vector": "vector"},
    "bump": {"normal": "vector"}, "normal_map": {"normal": "vector"},
    "image": {"color": "color", "alpha": "value"},
    "noise": {"fac": "value", "color": "color"},
    "voronoi": {"distance": "value", "color": "color",
                "position": "vector", "w": "value", "radius": "value"},
    "separate_xyz": {"x": "value", "y": "value", "z": "value"},
}
NODE_DEFAULT_OUTPUT = {"tex_coord": "uv", "noise": "fac",
                       "voronoi": "distance", "image": "color",
                       "wave": "color", "gradient": "color",
                       "separate_xyz": "x", "geometry": "position",
                       "object_info": "location"}
NODE_ALIASES = {
    "texture_coordinate": "tex_coord", "texcoord": "tex_coord",
    "image_texture": "image", "noise_texture": "noise",
    "voronoi_texture": "voronoi", "wave_texture": "wave",
    "gradient_texture": "gradient", "mix": "mix_color",
    "colorramp": "color_ramp",
    "val_to_rgb": "color_ramp", "normalmap": "normal_map",
    "principled_bsdf": "principled", "diffuse_bsdf": "diffuse",
    "glossy_bsdf": "glossy", "emission": "emission_shader",
    "rgb": "color", "separate_xyz_": "separate_xyz",
    "glass_bsdf": "glass", "transparent_bsdf": "transparent",
    "holdout_shader": "holdout",
}
# Blender-style implicit socket conversions (shader only feeds shader).
_SOCKET_CONVERTS = {("value", "color"), ("value", "vector"),
                    ("color", "value"), ("color", "vector"),
                    ("vector", "value"), ("vector", "color")}


def _socket_ok(src_kind, dst_kind):
    return src_kind == dst_kind or (src_kind, dst_kind) in _SOCKET_CONVERTS


def _as_vector(value):
    """value/color/vector -> (x, y, z) floats (2-tuples pad z=0)."""
    if isinstance(value, (int, float)):
        return (float(value),) * 3
    if isinstance(value, str):
        return _linear_color(value)
    items = tuple(float(v) for v in value)
    if len(items) == 2:
        return (items[0], items[1], 0.0)
    if len(items) != 3:
        raise ValueError(f"vector must have 2 or 3 components, got {value!r}")
    return items


def _convert_socket(value, kind, src_kind=None):
    """Convert an evaluated/literal socket value to ``kind`` (Blender
    rules: colour->value is luminance, vector->value is length,
    value->colour/vector splats, colour<->vector is component-wise)."""
    if value is None or kind == "shader":
        return value
    if kind == "value":
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            r, g, b = _linear_color(value)
            return 0.2126 * r + 0.7152 * g + 0.0722 * b
        items = tuple(float(v) for v in value)
        if src_kind == "vector":
            return math.sqrt(sum(v * v for v in items))
        return 0.2126 * items[0] + 0.7152 * items[1] + 0.0722 * items[2]
    if kind == "vector":
        return _as_vector(value)
    if kind == "color":
        if isinstance(value, (str, tuple, list)):
            return value if isinstance(value, str) else _as_vector(value)
        return (float(value),) * 3
    return value


# -- procedural node kernels (deterministic, stdlib only) -------------------

def _hash01(ix, iy, iz, seed=0):
    """Integer lattice hash -> [0, 1).  Same cell+seed, same value,
    on every run/platform (no RNG state, no PYTHONHASHSEED)."""
    h = (ix * 0x8DA6B343 + iy * 0xD8163841 + iz * 0xCB1AB31F
         + int(seed) * 0x165667B1) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x21F0AAAD) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x735A2D97) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 4294967296.0


def _value_noise3(p, seed=0):
    ix, iy, iz = (math.floor(p[0]), math.floor(p[1]), math.floor(p[2]))
    fx, fy, fz = p[0] - ix, p[1] - iy, p[2] - iz
    sx = fx * fx * (3 - 2 * fx)
    sy = fy * fy * (3 - 2 * fy)
    sz = fz * fz * (3 - 2 * fz)
    def corner(dx, dy, dz):
        return _hash01(ix + dx, iy + dy, iz + dz, seed)
    x00 = corner(0, 0, 0) + (corner(1, 0, 0) - corner(0, 0, 0)) * sx
    x10 = corner(0, 1, 0) + (corner(1, 1, 0) - corner(0, 1, 0)) * sx
    x01 = corner(0, 0, 1) + (corner(1, 0, 1) - corner(0, 0, 1)) * sx
    x11 = corner(0, 1, 1) + (corner(1, 1, 1) - corner(0, 1, 1)) * sx
    y0 = x00 + (x10 - x00) * sy
    y1 = x01 + (x11 - x01) * sy
    return y0 + (y1 - y0) * sz


NOISE_TYPES = ("fbm", "multifractal", "hybrid_multifractal",
               "ridged_multifractal", "heterogeneous_terrain")
VORONOI_FEATURES = ("f1", "f2", "smooth_f1", "distance_to_edge",
                    "n_sphere_radius")
VORONOI_METRICS = ("euclidean", "manhattan", "chebyshev", "minkowski")
WAVE_TYPES = ("bands", "rings")
WAVE_BANDS_DIRECTIONS = ("x", "y", "z", "diagonal")
WAVE_RINGS_DIRECTIONS = ("x", "y", "z", "spherical")
WAVE_PROFILES = ("sin", "saw", "tri")
GRADIENT_TYPES = ("linear", "quadratic", "easing", "diagonal",
                  "spherical", "quadratic_sphere", "radial")
MIX_BLEND_TYPES = ("mix", "darken", "multiply", "burn", "lighten",
                   "screen", "dodge", "add", "overlay", "soft_light",
                   "linear_light", "difference", "exclusion", "subtract",
                   "divide", "hue", "saturation", "color", "value")


def _fbm3(p, detail, roughness, seed=0, lacunarity=2.0, normalize=True):
    """Fractal value noise; detail=0 is one octave (Blender's Detail
    adds octaves), roughness is per-octave amplitude falloff,
    lacunarity the per-octave frequency multiplier.  Normalised output
    is in [0, 1]; unnormalised is the raw octave sum."""
    octaves = max(1, min(16, int(round(detail)) + 1))
    amp, total, norm, freq = 1.0, 0.0, 0.0, 1.0
    for octave in range(octaves):
        total += amp * _value_noise3(
            (p[0] * freq, p[1] * freq, p[2] * freq), seed + octave * 101)
        norm += amp
        amp *= max(0.0, min(1.0, roughness))
        freq *= max(0.01, lacunarity)
    if not normalize:
        return total
    return total / norm if norm else 0.0


def _fractal3(p, detail, roughness, seed=0, lacunarity=2.0, offset=0.0,
              gain=1.0, noise_type="fbm", normalize=True):
    """Blender Noise types (the old Musgrave family, merged in 4.1).

    fbm is the plain octave sum.  multifractal multiplies octaves so
    detail only appears where the base is high; ridged folds each
    octave into a sharp crest (1-|2n-1|); hybrid mixes fbm with the
    multifractal weighting; heterogeneous_terrain weights octaves by
    (offset + signal) * gain, Musgrave-style.  Normalised results are
    clamped to [0, 1]; unnormalised keep their raw range."""
    kind = _norm(noise_type)
    if kind == "fbm":
        return _fbm3(p, detail, roughness, seed, lacunarity, normalize)
    octaves = max(1, min(16, int(round(detail)) + 1))
    amp, freq, total, weight, norm = 1.0, 1.0, 0.0, 1.0, 0.0
    for octave in range(octaves):
        n = _value_noise3((p[0] * freq, p[1] * freq, p[2] * freq),
                          seed + octave * 101)
        if kind == "ridged_multifractal":
            signal = (1.0 - abs(2.0 * n - 1.0)) ** 2
            total += amp * signal * weight
            weight = max(0.0, min(1.0, signal * gain))
        elif kind == "multifractal":
            total = n if octave == 0 else total * (0.5 + amp * n)
            norm = 1.0
        elif kind == "hybrid_multifractal":
            total += amp * n * weight
            weight = max(0.0, min(1.0, weight * (offset + n) * gain)) \
                if octave else max(0.0, min(1.0, (offset + n) * gain))
        elif kind == "heterogeneous_terrain":
            signal = (offset + n) * amp
            total += signal * weight if octave else signal
            weight = max(0.0, min(1.0, (offset + n) * gain))
        else:
            raise ValueError(f"unknown noise_type {noise_type!r}. "
                             f"Available: {', '.join(NOISE_TYPES)}")
        norm += amp if kind != "multifractal" else 0.0
        amp *= max(0.0, min(1.0, roughness))
        freq *= max(0.01, lacunarity)
    if not normalize:
        return total
    value = total / norm if norm else total
    return max(0.0, min(1.0, value))


def _noise_eval(vector, w, scale, detail, roughness, distortion, seed=0,
                want_color=True, lacunarity=2.0, offset=0.0, gain=1.0,
                noise_type="fbm", normalize=True):
    """Noise Texture -> (fac, linear RGB colour).  w offsets the sample
    point diagonally (4D-ish slice, as Blender's W does)."""
    p = tuple((vector[i] + w * 0.37) * scale for i in range(3))
    if distortion:
        warp = tuple((_value_noise3((p[i] + 11.3, p[(i + 1) % 3] - 7.1,
                                      p[(i + 2) % 3] + 3.7), seed + 77)
                      - 0.5) * distortion for i in range(3))
        p = tuple(p[i] + warp[i] for i in range(3))
    fac = _fractal3(p, detail, roughness, seed, lacunarity, offset, gain,
                    noise_type, normalize)
    if not want_color:   # per-pixel hot path: Fac-only links skip colour
        return fac, None
    color = tuple(_fractal3((p[0] + 19.1 * (c + 1), p[1] - 13.7 * (c + 1),
                             p[2] + 7.9 * (c + 1)), detail, roughness,
                            seed + 1000 + c, lacunarity, offset, gain,
                            noise_type, normalize) for c in range(3))
    return fac, color


def _voronoi_eval(vector, w, scale, randomness, feature="f1",
                  metric="euclidean", exponent=0.5, smoothness=0.5,
                  seed=0, dimension=3):
    """Voronoi Texture -> (distance, cell colour, feature position,
    feature w, radius).  Distances are in scaled space (Blender
    convention); position/w are returned in unscaled input space.
    distance_to_edge is the standard (F2-F1)/2 approximation;
    n_sphere_radius returns F1, and radius is always the Euclidean F1
    (the inscribed-sphere radius).  dimension 1/2 use only x / xy
    (remaining position components pass through); dimension 4 treats
    w as a real fourth axis instead of a diagonal slice offset."""
    dim = int(dimension)
    if dim not in (1, 2, 3, 4):
        raise ValueError(f"voronoi dimension must be 1|2|3|4, "
                         f"got {dimension!r}")
    if dim == 4:
        coords = (vector[0], vector[1], vector[2], w)
    elif dim == 3:
        coords = tuple(vector[i] + w * 0.37 for i in range(3))
    else:
        coords = tuple(vector[i] for i in range(dim))
    p = tuple(c * scale for c in coords)
    cell = tuple(math.floor(v) for v in p)
    rand = max(0.0, min(1.0, randomness))
    best = []  # (distance, feature point scaled, cell id, euclidean f)
    offsets = [()]
    for _ in range(dim):
        offsets = [o + (d,) for o in offsets for d in (-1, 0, 1)]
    for off in offsets:
        c = tuple(cell[i] + off[i] for i in range(dim))
        padded = c + (0,) * (3 - len(c))
        jitter = tuple(
            0.5 + (_hash01(padded[0], padded[1], padded[2],
                           seed + 31 * (i + 1) + (c[3] * 7919
                                                  if dim == 4 else 0))
                   - 0.5) * rand for i in range(dim))
        fp = tuple(c[i] + jitter[i] for i in range(dim))
        d = tuple(abs(p[i] - fp[i]) for i in range(dim))
        if metric == "manhattan":
            dist = sum(d)
        elif metric == "chebyshev":
            dist = max(d)
        elif metric == "minkowski":
            e = max(0.05, exponent)
            dist = sum(v ** e for v in d) ** (1.0 / e)
        else:
            dist = math.sqrt(sum(v * v for v in d))
        best.append((dist, fp, c, math.sqrt(sum(v * v for v in d))))
    best.sort(key=lambda item: item[0])
    f1, f2 = best[0][0], best[1][0]
    if feature == "f2":
        distance = f2
    elif feature == "smooth_f1":
        # Polynomial smooth-minimum of F1/F2 (Blender Smooth F1 flavour).
        k = max(0.01, smoothness)
        h = max(0.0, min(1.0, 0.5 + 0.5 * (f2 - f1) / k))
        distance = f2 * (1 - h) + f1 * h - k * h * (1 - h)
    elif feature == "distance_to_edge":
        distance = (f2 - f1) * 0.5
    else:  # f1, n_sphere_radius
        distance = f1
    c = best[0][2]
    padded = c + (0,) * (3 - len(c))
    color = tuple(_hash01(padded[0], padded[1], padded[2],
                          seed + 500 + i + (c[3] * 104729
                                            if dim == 4 else 0))
                  for i in range(3))
    inv = 1.0 / scale if scale else 1.0
    if dim == 4:
        position = tuple(best[0][1][i] * inv for i in range(3))
        feature_w = best[0][1][3] * inv
    elif dim == 3:
        position = tuple((best[0][1][i] * inv) - w * 0.37
                         for i in range(3))
        feature_w = float(w)
    else:
        position = tuple(best[0][1][i] * inv if i < dim
                         else float(vector[i]) for i in range(3))
        feature_w = float(w)
    return distance, color, position, feature_w, best[0][3]


def _wave_eval(vector, w, scale, distortion, detail, detail_scale,
               detail_roughness, phase_offset, params):
    """Wave Texture -> fac in [0, 1] (colour output is the grey splat).

    bands: phase runs along x/y/z or the diagonal; rings: phase is the
    distance from the x/y/z axis or from the origin (spherical).
    Distortion warps the phase with fractal noise (detail /
    detail_scale / detail_roughness shape that noise), phase_offset
    shifts the pattern.  Profiles: sin (smooth), saw (ramp), tri."""
    wave_type = _norm(params.get("wave_type", "bands"))
    profile = {"sine": "sin", "sawtooth": "saw",
               "triangle": "tri"}.get(
                   _norm(params.get("wave_profile", "sin")),
                   _norm(params.get("wave_profile", "sin")))
    p = tuple((vector[i] + w * 0.37) * scale for i in range(3))
    if wave_type == "rings":
        direction = _norm(params.get("rings_direction", "x"))
        if direction == "spherical":
            coord = math.sqrt(sum(v * v for v in p))
        elif direction in ("x", "y", "z"):
            axis = "xyz".index(direction)
            coord = math.sqrt(sum(p[i] * p[i] for i in range(3)
                                  if i != axis))
        else:
            raise ValueError(f"rings_direction must be "
                             f"{'|'.join(WAVE_RINGS_DIRECTIONS)}, "
                             f"got {direction!r}")
    elif wave_type == "bands":
        direction = _norm(params.get("bands_direction", "x"))
        if direction == "diagonal":
            coord = sum(p) / math.sqrt(3.0)
        elif direction in ("x", "y", "z"):
            coord = p["xyz".index(direction)]
        else:
            raise ValueError(f"bands_direction must be "
                             f"{'|'.join(WAVE_BANDS_DIRECTIONS)}, "
                             f"got {direction!r}")
    else:
        raise ValueError(f"wave_type must be bands|rings, "
                         f"got {wave_type!r}")
    phase = coord + float(phase_offset)
    if distortion:
        seed = int(params.get("seed", 0))
        warp = _fbm3(tuple(v * max(0.01, detail_scale) for v in p),
                     detail, detail_roughness, seed + 31337)
        phase += (warp - 0.5) * 2.0 * distortion
    if profile == "sin":
        return 0.5 + 0.5 * math.sin(2.0 * math.pi * phase)
    if profile == "saw":
        return phase - math.floor(phase)
    if profile == "tri":
        frac = phase - math.floor(phase)
        return 1.0 - abs(2.0 * frac - 1.0)
    raise ValueError(f"wave_profile must be sin|saw|tri, got {profile!r}")


def _gradient_eval(vector, w, gradient_type="linear"):
    """Gradient Texture -> fac.  Blender formulas on the input vector
    (w shifts it diagonally): linear x, quadratic max(x,0)^2, easing
    smoothstep(x), diagonal (x+y)/2, spherical 1-|p|, quadratic_sphere
    1-|p|^2, radial angle around Z in [0, 1].  Spherical flavours
    clamp at 0; linear/quadratic/diagonal pass through unclamped."""
    kind = _norm(gradient_type)
    x, y, z = (vector[i] + w * 0.37 for i in range(3))
    if kind == "linear":
        return x
    if kind == "quadratic":
        return max(x, 0.0) ** 2
    if kind == "easing":
        t = max(0.0, min(1.0, x))
        return t * t * (3.0 - 2.0 * t)
    if kind == "diagonal":
        return (x + y) * 0.5
    if kind == "spherical":
        return max(1.0 - math.sqrt(x * x + y * y + z * z), 0.0)
    if kind == "quadratic_sphere":
        return max(1.0 - (x * x + y * y + z * z), 0.0)
    if kind == "radial":
        return math.atan2(y, x) / (2.0 * math.pi) + 0.5
    raise ValueError(f"unknown gradient_type {gradient_type!r}. "
                     f"Available: {', '.join(GRADIENT_TYPES)}")


def _mix_blend_eval(fac, color1, color2, params):
    """Mix node (colour) -> linear RGB tuple.

    blend_type is any of MIX_BLEND_TYPES; the blend result is mixed
    with color1 by fac, as in Blender.  clamp_factor (default True)
    clamps fac to [0, 1]; clamp_result clamps channels to [0, 1].
    hue/saturation/color/value blend in HSV space.  Plain ``mix`` of
    two hex colours keeps the historic sRGB hex-string result."""
    blend = _norm(params.get("blend_type", "mix"))
    if blend not in MIX_BLEND_TYPES:
        raise ValueError(f"unknown blend_type {blend!r}. "
                         f"Available: {', '.join(MIX_BLEND_TYPES)}")
    fac = float(fac)
    if params.get("clamp_factor", True):
        fac = max(0.0, min(1.0, fac))
    if blend == "mix" and isinstance(color1, str) \
            and isinstance(color2, str) and 0.0 <= fac <= 1.0:
        return mix_colors(color1, color2, fac)
    a, b = _linear_color(color1), _linear_color(color2)
    if blend in ("hue", "saturation", "color", "value"):
        import colorsys
        ha, sa, va = colorsys.rgb_to_hsv(*[max(0.0, min(1.0, c))
                                           for c in a])
        hb, sb, vb = colorsys.rgb_to_hsv(*[max(0.0, min(1.0, c))
                                           for c in b])
        if blend == "hue":
            blended = colorsys.hsv_to_rgb(hb, sa, va)
        elif blend == "saturation":
            blended = colorsys.hsv_to_rgb(ha, sb, va)
        elif blend == "value":
            blended = colorsys.hsv_to_rgb(ha, sa, vb)
        else:   # color: hue+saturation of b, value of a
            blended = colorsys.hsv_to_rgb(hb, sb, va)
    else:
        def channel(x, y):
            if blend == "mix":
                return y
            if blend == "darken":
                return min(x, y)
            if blend == "multiply":
                return x * y
            if blend == "burn":
                return 1.0 - (1.0 - x) / y if y > 0 else 0.0
            if blend == "lighten":
                return max(x, y)
            if blend == "screen":
                return 1.0 - (1.0 - x) * (1.0 - y)
            if blend == "dodge":
                return x / (1.0 - y) if y < 1.0 else 1.0
            if blend == "add":
                return x + y
            if blend == "overlay":
                return 2 * x * y if x < 0.5 else 1 - 2 * (1 - x) * (1 - y)
            if blend == "soft_light":
                return ((1 - 2 * y) * x * x + 2 * y * x)
            if blend == "linear_light":
                return x + 2 * y - 1.0
            if blend == "difference":
                return abs(x - y)
            if blend == "exclusion":
                return 0.5 - 2 * (x - 0.5) * (y - 0.5)
            if blend == "subtract":
                return x - y
            if blend == "divide":
                return x / y if y != 0 else 0.0
            raise ValueError(blend)   # unreachable: checked above
        blended = tuple(channel(a[i], b[i]) for i in range(3))
    out = tuple(a[i] + (blended[i] - a[i]) * fac for i in range(3))
    if params.get("clamp_result"):
        out = tuple(max(0.0, min(1.0, c)) for c in out)
    return out


def _ramp_stops(params):
    stops = params.get("stops") or [(0.0, "#000000"), (1.0, "#ffffff")]
    parsed = []
    for stop in stops:
        pos, color = stop[0], stop[1]
        alpha = float(stop[2]) if len(stop) > 2 else 1.0
        if isinstance(color, (tuple, list)) and len(color) == 4:
            alpha = float(color[3])
            color = tuple(color[:3])
        rgb = _linear_color(color) if isinstance(color, str) \
            else _as_vector(color)
        parsed.append((max(0.0, min(1.0, float(pos))), rgb,
                       max(0.0, min(1.0, alpha))))
    parsed.sort(key=lambda s: s[0])
    if not parsed:
        raise ValueError("color_ramp needs at least one stop, "
                         "e.g. stops=[(0, '#000000'), (1, '#ffffff')]")
    return parsed


def _color_ramp_eval(fac, params):
    """Color Ramp -> linear RGB (see _color_ramp_eval_rgba)."""
    return _color_ramp_eval_rgba(fac, params)[0]


def _color_ramp_eval_rgba(fac, params):
    """Color Ramp -> (linear RGB, alpha).  Stops are (pos, colour) or
    (pos, colour, alpha); colour is sRGB hex or a linear tuple (a
    4-tuple carries alpha).  Interpolation
    linear|constant|ease|cardinal|bspline applies to alpha too."""
    stops = _ramp_stops(params)
    mode = _norm(params.get("interpolation", "linear"))
    fac = max(0.0, min(1.0, float(fac)))
    if len(stops) == 1 or fac <= stops[0][0]:
        return stops[0][1], stops[0][2]
    if fac >= stops[-1][0]:
        return stops[-1][1], stops[-1][2]
    for i in range(len(stops) - 1):
        (p0, c0, a0), (p1, c1, a1) = stops[i], stops[i + 1]
        if p0 <= fac <= p1:
            t = 0.0 if p1 == p0 else (fac - p0) / (p1 - p0)
            if mode == "constant":
                return c0, a0
            if mode == "ease":
                t = t * t * (3 - 2 * t)
            if mode in ("cardinal", "bspline"):
                cm = stops[max(0, i - 1)][1] + (stops[max(0, i - 1)][2],)
                cp = stops[min(len(stops) - 1, i + 2)][1] + \
                    (stops[min(len(stops) - 1, i + 2)][2],)
                c0, c1 = c0 + (a0,), c1 + (a1,)
                out = []
                for ch in range(4):
                    if mode == "cardinal":   # Catmull-Rom
                        v = 0.5 * ((2 * c0[ch])
                                   + (-cm[ch] + c1[ch]) * t
                                   + (2 * cm[ch] - 5 * c0[ch] + 4 * c1[ch]
                                      - cp[ch]) * t * t
                                   + (-cm[ch] + 3 * c0[ch] - 3 * c1[ch]
                                      + cp[ch]) * t * t * t)
                    else:                    # uniform B-spline segment
                        v = ((1 - t) ** 3 * cm[ch]
                             + (3 * t ** 3 - 6 * t * t + 4) * c0[ch]
                             + (-3 * t ** 3 + 3 * t * t + 3 * t + 1)
                             * c1[ch] + t ** 3 * cp[ch]) / 6.0
                    out.append(max(0.0, min(1.0, v)))
                return tuple(out[:3]), out[3]
            return (tuple(c0[ch] + (c1[ch] - c0[ch]) * t
                          for ch in range(3)), a0 + (a1 - a0) * t)
    return stops[-1][1], stops[-1][2]


MATH_OPERATIONS = (
    "add", "subtract", "multiply", "divide", "multiply_add", "power",
    "logarithm", "sqrt", "inverse_sqrt", "absolute", "exponent",
    "minimum", "maximum", "less_than", "greater_than", "sign", "compare",
    "smooth_minimum", "smooth_maximum", "round", "floor", "ceil",
    "truncate", "fraction", "modulo", "floored_modulo", "wrap", "snap",
    "ping_pong", "sine", "cosine", "tangent", "arcsine", "arccosine",
    "arctangent", "arctan2", "sinh", "cosh", "tanh", "radians", "degrees",
)


def _math_eval(operation, a, b, c):
    """Blender Math node.  Division/log of invalid values -> 0, as in
    Blender, instead of raising mid-render."""
    op = _norm(operation)
    if op == "add":
        return a + b
    if op == "subtract":
        return a - b
    if op == "multiply":
        return a * b
    if op == "divide":
        return a / b if b != 0 else 0.0
    if op == "multiply_add":
        return a * b + c
    if op == "power":
        try:
            return a ** b if a >= 0 or float(b).is_integer() else 0.0
        except (OverflowError, ZeroDivisionError):
            return 0.0
    if op == "logarithm":
        return math.log(a, b) if a > 0 and b > 0 and b != 1 else 0.0
    if op == "sqrt":
        return math.sqrt(a) if a >= 0 else 0.0
    if op == "inverse_sqrt":
        return 1.0 / math.sqrt(a) if a > 0 else 0.0
    if op == "absolute":
        return abs(a)
    if op == "exponent":
        return math.exp(max(-700.0, min(700.0, a)))
    if op == "minimum":
        return min(a, b)
    if op == "maximum":
        return max(a, b)
    if op == "less_than":
        return 1.0 if a < b else 0.0
    if op == "greater_than":
        return 1.0 if a > b else 0.0
    if op == "sign":
        return float((a > 0) - (a < 0))
    if op == "compare":
        return 1.0 if abs(a - b) <= max(c, 0.0) else 0.0
    if op in ("smooth_minimum", "smooth_maximum"):
        k = max(c, 1e-6)
        h = max(0.0, min(1.0, 0.5 + 0.5 * (b - a) / k))
        smin = b * (1 - h) + a * h - k * h * (1 - h)
        return smin if op == "smooth_minimum" else a + b - smin
    if op == "round":
        return float(math.floor(a + 0.5))
    if op == "floor":
        return float(math.floor(a))
    if op == "ceil":
        return float(math.ceil(a))
    if op == "truncate":
        return float(math.trunc(a))
    if op == "fraction":
        return a - math.floor(a)
    if op == "modulo":
        return math.fmod(a, b) if b != 0 else 0.0
    if op == "floored_modulo":
        return a % b if b != 0 else 0.0
    if op == "wrap":
        lo, hi = min(b, c), max(b, c)
        span = hi - lo
        return lo + (a - lo) % span if span > 0 else lo
    if op == "snap":
        return math.floor(a / b) * b if b != 0 else a
    if op == "ping_pong":
        if b == 0:
            return 0.0
        t = abs(a) % (2 * abs(b))
        return t if t <= abs(b) else 2 * abs(b) - t
    if op == "sine":
        return math.sin(a)
    if op == "cosine":
        return math.cos(a)
    if op == "tangent":
        return math.tan(a)
    if op == "arcsine":
        return math.asin(max(-1.0, min(1.0, a)))
    if op == "arccosine":
        return math.acos(max(-1.0, min(1.0, a)))
    if op == "arctangent":
        return math.atan(a)
    if op == "arctan2":
        return math.atan2(a, b)
    if op == "sinh":
        return math.sinh(max(-350.0, min(350.0, a)))
    if op == "cosh":
        return math.cosh(max(-350.0, min(350.0, a)))
    if op == "tanh":
        return math.tanh(a)
    if op == "radians":
        return math.radians(a)
    if op == "degrees":
        return math.degrees(a)
    raise ValueError(f"unknown math operation {operation!r}. "
                     f"Available: {', '.join(MATH_OPERATIONS)}")


def _rotate_euler(v, rotation):
    """XYZ Euler rotation (radians), Blender Mapping order."""
    x, y, z = v
    for axis, angle in enumerate(rotation):
        if not angle:
            continue
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        if axis == 0:
            y, z = y * cos_a - z * sin_a, y * sin_a + z * cos_a
        elif axis == 1:
            x, z = x * cos_a + z * sin_a, -x * sin_a + z * cos_a
        else:
            x, y = x * cos_a - y * sin_a, x * sin_a + y * cos_a
    return (x, y, z)


def _mapping_eval(vector, location, rotation, scale, map_type="point"):
    kind = _norm(map_type)
    if kind == "point":
        scaled = tuple(vector[i] * scale[i] for i in range(3))
        rotated = _rotate_euler(scaled, rotation)
        return tuple(rotated[i] + location[i] for i in range(3))
    if kind == "texture":   # inverse transform (texture-space mapping)
        moved = tuple(vector[i] - location[i] for i in range(3))
        unrotated = _rotate_euler(moved, tuple(-r for r in rotation))
        return tuple(unrotated[i] / scale[i] if scale[i] else 0.0
                     for i in range(3))
    if kind == "vector":    # direction: scale+rotate, no translation
        return _rotate_euler(tuple(vector[i] * scale[i] for i in range(3)),
                             rotation)
    if kind == "normal":    # inverse-transpose flavour, renormalised
        divided = tuple(vector[i] / scale[i] if scale[i] else 0.0
                        for i in range(3))
        rotated = _rotate_euler(divided, rotation)
        length = math.sqrt(sum(v * v for v in rotated))
        return tuple(v / length for v in rotated) if length else rotated
    raise ValueError(f"mapping type must be point|texture|vector|normal, "
                     f"got {map_type!r}")


def _image_eval(params, vector):
    """Image Texture -> (linear RGB, alpha).  ``image`` is any object
    with sample_linear(u, v) (textures.Texture); ``pixels`` is nested
    rows (top first) of (r, g, b[, a]) in 0..1 or 0..255."""
    u, v = float(vector[0]), float(vector[1])
    extension = _norm(params.get("extension", "repeat"))
    if extension == "clip" and not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return (0.0, 0.0, 0.0), 0.0
    if extension == "mirror":
        u = 1.0 - abs(1.0 - (u % 2.0))
        v = 1.0 - abs(1.0 - (v % 2.0))
    elif extension == "extend":
        u, v = max(0.0, min(1.0, u)), max(0.0, min(1.0, v))
    image = params.get("image")
    pixels = params.get("pixels")
    if image is not None:
        non_color = _norm(params.get("color_space", "srgb")) in (
            "non_color", "linear", "raw")
        if non_color and hasattr(image, "sample"):
            px = image.sample(u, v)
        elif hasattr(image, "sample_linear"):
            px = image.sample_linear(u, v)
        else:
            raise ValueError("image node params['image'] must have "
                             "sample_linear(u, v) (a textures.Texture)")
        rgb = tuple(float(px[c]) if len(px) > c else float(px[0])
                    for c in range(3))
        return rgb, float(px[3]) if len(px) > 3 else 1.0
    if not pixels:
        raise ValueError("image node needs params image=<Texture> or "
                         "pixels=[[(r,g,b), ...], ...]; neither was set "
                         "(a JSON round-trip drops live image objects)")
    height, width = len(pixels), len(pixels[0])
    def texel(ix, iy):
        if extension == "repeat":
            ix, iy = ix % width, iy % height
        else:
            ix = max(0, min(width - 1, ix))
            iy = max(0, min(height - 1, iy))
        px = pixels[iy][ix]
        vals = [float(px[c]) if len(px) > c else float(px[0])
                for c in range(3)]
        alpha = float(px[3]) if len(px) > 3 else 1.0
        if max(vals + [alpha]) > 1.0:   # 0..255 authored
            vals = [v / 255.0 for v in vals]
            alpha = alpha / 255.0 if alpha > 1.0 else alpha
        return vals, alpha
    # v up: v=1 is the top row (pixels[0]).
    x, y = u * width - 0.5, (1.0 - v) * height - 0.5
    if _norm(params.get("interpolation", "linear")) == "closest":
        rgb, alpha = texel(round(x), round(y))
    else:
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        corners = [texel(x0, y0), texel(x0 + 1, y0),
                   texel(x0, y0 + 1), texel(x0 + 1, y0 + 1)]
        rgb = []
        for c in range(3):
            top = corners[0][0][c] * (1 - fx) + corners[1][0][c] * fx
            bot = corners[2][0][c] * (1 - fx) + corners[3][0][c] * fx
            rgb.append(top * (1 - fy) + bot * fy)
        alpha = ((corners[0][1] * (1 - fx) + corners[1][1] * fx) * (1 - fy)
                 + (corners[2][1] * (1 - fx) + corners[3][1] * fx) * fy)
    if _norm(params.get("color_space", "srgb")) == "srgb":
        rgb = [c ** 2.2 for c in rgb]
    return tuple(rgb), alpha


def _tangent_frame(normal, ctx):
    """Orthonormal (tangent, bitangent) around normal, honouring the
    context tangent when it is usable."""
    n = _vnorm(normal, "normal")
    raw = ctx.get("tangent") or (1, 0, 0)
    d = _vdot(_as_vector(raw), n)
    tangent = tuple(_as_vector(raw)[i] - n[i] * d for i in range(3))
    if _vdot(tangent, tangent) < 1e-12:
        helper = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
        tangent = (helper[1] * n[2] - helper[2] * n[1],
                   helper[2] * n[0] - helper[0] * n[2],
                   helper[0] * n[1] - helper[1] * n[0])
    tangent = _vnorm(tangent, "tangent")
    bitangent = (n[1] * tangent[2] - n[2] * tangent[1],
                 n[2] * tangent[0] - n[0] * tangent[2],
                 n[0] * tangent[1] - n[1] * tangent[0])
    return tangent, bitangent


@dataclass
class MaterialNode:
    id: str
    type: str
    inputs: dict = None      # name -> literal | {"link": node_id}
    params: dict = None      # non-socket data (group name, radius, ...)

    def __post_init__(self):
        self.inputs = dict(self.inputs or {})
        self.params = dict(self.params or {})


@dataclass
class NodeGroup:
    """Reusable node group: a subgraph plus exposed inputs.

    ``exposed`` maps the group's public input name to ``(node_id, input)``
    inside ``graph``; instances override those inputs per use, so one
    group definition serves many materials (node group reuse)."""
    name: str
    graph: object            # MaterialNodeGraph
    exposed: dict = None     # public name -> (node_id, input_name)

    def __post_init__(self):
        self.exposed = {k: tuple(v) for k, v in (self.exposed or {}).items()}


class MaterialNodeGraph:
    """Typed material node graph as code (the IR).  Validate checks
    unknown types/inputs, socket kind mismatches, missing shader inputs
    and cycles, each with a fix hint.  ``compile(context)`` evaluates the
    output shader node to PrincipledParams for a shading context
    (normal/view/light_dir/light_color/tangent/uv/point/object/
    generated/bitangent/reflection/camera/window); fresnel, noise,
    bump etc. therefore vary per fragment exactly as in Blender.
    ``pathtrace.Material(shader_graph=graph)`` calls compile() at every
    hit, so the graph shades per pixel, not once per material.

    Node types: principled/diffuse/glossy/emission_shader/glass/
    transparent/holdout/principled_volume/volume_absorption/
    volume_scatter/geometry/object_info/mix_shader/
    add_shader/fresnel/layer_weight/shader_to_rgb/color/value/mix_color/
    group plus tex_coord/mapping/image/noise/voronoi/wave/gradient/
    color_ramp/math/bump/normal_map/normal/vector/separate_xyz/
    combine_xyz (Blender names like
    "Noise Texture" work too).  Multi-output nodes pick an output via
    connect(src, dst, input, output="fac").  Value/colour/vector sockets
    interconvert as in Blender; shader sockets only feed shader sockets."""

    def __init__(self, name="material"):
        self.name = str(name)
        self.nodes = {}      # id -> MaterialNode, insertion ordered
        self.groups = {}     # name -> NodeGroup
        self.output = None   # node id
        self._counter = 0
        self._validated = False  # evaluate_surface() cache (per-pixel)

    # -- construction ------------------------------------------------------
    def add_node(self, node_type, node_id=None, params=None, **inputs):
        key = NODE_ALIASES.get(_norm(node_type), _norm(node_type))
        if key == "math":   # Blender socket names: Value, Value, Value
            for alias, real in (("value", "value1"), ("value_1", "value2"),
                                ("value_2", "value3")):
                if alias in inputs and real not in inputs:
                    inputs[real] = inputs.pop(alias)
        if key not in NODE_TYPES:
            raise ValueError(
                f"unknown node type {node_type!r}. Available: "
                f"{', '.join(sorted(NODE_TYPES))}")
        if node_id is None:
            self._counter += 1
            node_id = f"{key}_{self._counter}"
            while node_id in self.nodes:
                self._counter += 1
                node_id = f"{key}_{self._counter}"
        if node_id in self.nodes:
            raise ValueError(f"duplicate node id {node_id!r}; pass a unique node_id=")
        self._validated = False
        self.nodes[node_id] = MaterialNode(node_id, key, inputs, params)
        if self.output is None and NODE_TYPES[key][0] == "shader":
            self.output = node_id
        return node_id

    def connect(self, source_id, dest_id, input_name, output=None):
        """Link ``source_id``'s ``output`` socket (default output if
        omitted) into ``dest_id``'s ``input_name`` socket."""
        for nid in (source_id, dest_id):
            if nid not in self.nodes:
                raise ValueError(f"no node {nid!r}; nodes: {', '.join(self.nodes)}")
        link = {"link": source_id}
        if output is not None:
            link["output"] = _norm(output)
        self.nodes[dest_id].inputs[input_name] = link
        self._validated = False
        return dest_id

    def set_output(self, node_id):
        if node_id not in self.nodes:
            raise ValueError(f"no node {node_id!r}")
        self.output = node_id
        self._validated = False
        return self

    def register_group(self, group):
        if not isinstance(group, NodeGroup):
            raise ValueError("register_group needs a NodeGroup")
        self.groups[group.name] = group
        self._validated = False
        return group.name

    def add_group(self, group_name, node_id=None, **inputs):
        """Instantiate a registered group, overriding exposed inputs."""
        if group_name not in self.groups:
            raise ValueError(
                f"unknown node group {group_name!r}; register_group() first. "
                f"Known: {', '.join(sorted(self.groups)) or '(none)'}")
        return self.add_node("group", node_id=node_id,
                             params={"group": group_name}, **inputs)

    # -- validation ---------------------------------------------------------
    def validate(self):
        errors = []
        if self.output is None:
            errors.append("no output node; call set_output(node_id)")
        elif self.output not in self.nodes:
            errors.append(f"output node {self.output!r} does not exist")
        for node in self.nodes.values():
            spec_inputs = NODE_TYPES[node.type][1]
            if node.type == "group":
                group = self.groups.get(node.params.get("group"))
                if group is None:
                    errors.append(f"node {node.id}: unknown group "
                                  f"{node.params.get('group')!r}")
                    continue
                spec_inputs = {name: ("value", None)
                               for name in group.exposed}
                # exposed kinds follow the inner socket they drive
                for pub, (inner_id, inner_in) in group.exposed.items():
                    inner = group.graph.nodes.get(inner_id)
                    if inner is None:
                        errors.append(f"group {group.name}: exposed {pub!r} "
                                      f"points at missing node {inner_id!r}")
                    elif inner_in in NODE_TYPES[inner.type][1]:
                        spec_inputs[pub] = NODE_TYPES[inner.type][1][inner_in]
            for name, value in node.inputs.items():
                if name not in spec_inputs:
                    errors.append(f"node {node.id} ({node.type}): unknown "
                                  f"input {name!r}; inputs: "
                                  f"{', '.join(sorted(spec_inputs))}")
                    continue
                if isinstance(value, dict) and "link" in value:
                    src = self.nodes.get(value["link"])
                    if src is None:
                        errors.append(f"node {node.id}.{name}: link to "
                                      f"missing node {value['link']!r}")
                    else:
                        outputs = NODE_OUTPUTS.get(
                            src.type, {"out": NODE_TYPES[src.type][0]})
                        out_name = value.get("output") or \
                            NODE_DEFAULT_OUTPUT.get(
                                src.type, next(iter(outputs)))
                        if out_name not in outputs:
                            errors.append(
                                f"node {node.id}.{name}: {src.type} node "
                                f"{src.id} has no output {out_name!r}; "
                                f"outputs: {', '.join(outputs)}")
                        elif not _socket_ok(outputs[out_name],
                                            spec_inputs[name][0]):
                            errors.append(
                                f"node {node.id}.{name}: "
                                f"{spec_inputs[name][0]} socket fed by "
                                f"{outputs[out_name]} output {out_name!r} "
                                f"of node {src.id} ({src.type})")
            for name, (kind, default) in spec_inputs.items():
                if kind == "shader" and default is None \
                        and name not in node.inputs:
                    errors.append(f"node {node.id} ({node.type}): shader "
                                  f"input {name!r} is not connected")
            params = node.params
            if node.type == "math" and _norm(
                    params.get("operation", "add")) not in MATH_OPERATIONS:
                errors.append(f"node {node.id} (math): unknown operation "
                              f"{params.get('operation')!r}; operations: "
                              f"{', '.join(MATH_OPERATIONS)}")
            if node.type == "mapping" and _norm(
                    params.get("type", "point")) not in (
                    "point", "texture", "vector", "normal"):
                errors.append(f"node {node.id} (mapping): type must be "
                              f"point|texture|vector|normal, got "
                              f"{params.get('type')!r}")
            if node.type == "noise" and _norm(
                    params.get("noise_type", "fbm")) not in NOISE_TYPES:
                errors.append(f"node {node.id} (noise): unknown "
                              f"noise_type {params.get('noise_type')!r}; "
                              f"types: {', '.join(NOISE_TYPES)}")
            if node.type == "voronoi":
                if _norm(params.get("feature", "f1")) not in \
                        VORONOI_FEATURES:
                    errors.append(f"node {node.id} (voronoi): unknown "
                                  f"feature {params.get('feature')!r}")
                if _norm(params.get("metric", "euclidean")) not in \
                        VORONOI_METRICS:
                    errors.append(f"node {node.id} (voronoi): unknown "
                                  f"metric {params.get('metric')!r}")
                if params.get("dimension", 3) not in (1, 2, 3, 4):
                    errors.append(f"node {node.id} (voronoi): dimension "
                                  f"must be 1|2|3|4, got "
                                  f"{params.get('dimension')!r}")
            if node.type == "wave":
                if _norm(params.get("wave_type", "bands")) not in \
                        WAVE_TYPES:
                    errors.append(f"node {node.id} (wave): wave_type "
                                  f"must be bands|rings")
                if _norm(params.get("bands_direction", "x")) not in \
                        WAVE_BANDS_DIRECTIONS:
                    errors.append(f"node {node.id} (wave): "
                                  f"bands_direction must be "
                                  f"{'|'.join(WAVE_BANDS_DIRECTIONS)}")
                if _norm(params.get("rings_direction", "x")) not in \
                        WAVE_RINGS_DIRECTIONS:
                    errors.append(f"node {node.id} (wave): "
                                  f"rings_direction must be "
                                  f"{'|'.join(WAVE_RINGS_DIRECTIONS)}")
                if _norm(params.get("wave_profile", "sin")) not in \
                        WAVE_PROFILES + ("sine", "sawtooth", "triangle"):
                    errors.append(f"node {node.id} (wave): wave_profile "
                                  f"must be sin|saw|tri")
            if node.type == "gradient" and _norm(
                    params.get("gradient_type", "linear")) not in \
                    GRADIENT_TYPES:
                errors.append(f"node {node.id} (gradient): unknown "
                              f"gradient_type "
                              f"{params.get('gradient_type')!r}; types: "
                              f"{', '.join(GRADIENT_TYPES)}")
            if node.type == "mix_color" and _norm(
                    params.get("blend_type", "mix")) not in \
                    MIX_BLEND_TYPES:
                errors.append(f"node {node.id} (mix_color): unknown "
                              f"blend_type {params.get('blend_type')!r}; "
                              f"types: {', '.join(MIX_BLEND_TYPES)}")
            if node.type == "color_ramp":
                try:
                    _ramp_stops(params)
                except (ValueError, TypeError, IndexError) as exc:
                    errors.append(f"node {node.id} (color_ramp): {exc}")
                if _norm(params.get("interpolation", "linear")) not in (
                        "linear", "constant", "ease", "cardinal", "bspline"):
                    errors.append(f"node {node.id} (color_ramp): unknown "
                                  f"interpolation "
                                  f"{params.get('interpolation')!r}")
            if node.type == "image" and params.get("image") is None \
                    and not params.get("pixels"):
                errors.append(f"node {node.id} (image): set params "
                              f"image=<textures.Texture> or pixels=[...]")
            if node.type == "normal_map" and _norm(
                    params.get("space", "tangent")) not in (
                    "tangent", "object", "world"):
                errors.append(f"node {node.id} (normal_map): space must "
                              f"be tangent|object|world")
        # cycle check over links
        visiting, done = set(), set()

        def visit(nid, trail):
            if nid in done:
                return
            if nid in visiting:
                errors.append("cycle in node graph: "
                              + " -> ".join(trail + [nid]))
                return
            visiting.add(nid)
            node = self.nodes.get(nid)
            if node:
                for value in node.inputs.values():
                    if isinstance(value, dict) and "link" in value:
                        visit(value["link"], trail + [nid])
            visiting.discard(nid)
            done.add(nid)

        for nid in list(self.nodes):
            visit(nid, [])
        if errors:
            raise ValueError("invalid material node graph:\n- "
                             + "\n- ".join(errors))
        return True

    # -- evaluation ---------------------------------------------------------
    def _input(self, node, name, ctx, depth):
        spec = NODE_TYPES[node.type][1].get(name)
        if name in node.inputs:
            value = node.inputs[name]
            if isinstance(value, dict) and "link" in value:
                src = self.nodes[value["link"]]
                out_name = value.get("output") or NODE_DEFAULT_OUTPUT.get(
                    src.type, next(iter(NODE_OUTPUTS.get(
                        src.type, {"out": NODE_TYPES[src.type][0]}))))
                result = self.evaluate_node(value["link"], ctx, depth + 1,
                                            output=out_name)
                src_kind = NODE_OUTPUTS.get(src.type, {}).get(out_name)
                return _convert_socket(result, spec[0], src_kind) \
                    if spec else result
            return _convert_socket(value, spec[0]) if spec else value
        return spec[1] if spec else None

    def evaluate_node(self, node_id, context=None, _depth=0, output=None):
        if _depth > 64:
            raise ValueError("node graph evaluation too deep (cycle?)")
        if context is not None and context.get("_ready"):
            ctx = context   # recursive call: context already completed
        else:
            ctx = {"normal": (0, 0, 1), "view": (0, -1, 0.35),
                   "light_dir": (-0.4, -0.3, 1.0),
                   "light_color": (1.0, 1.0, 1.0), "tangent": (1, 0, 0),
                   "bitangent": (0, 1, 0), "uv": (0.0, 0.0),
                   "point": (0.0, 0.0, 0.0), "object": None,
                   "generated": None, "camera": None, "window": None,
                   "reflection": None,
                   # wave10 Geometry / Object Info context (pathtrace
                   # fills these per hit; defaults keep graphs working
                   # standalone).
                   "true_normal": None, "incoming": None,
                   "parametric": None, "backfacing": 0.0,
                   "pointiness": 0.5, "random_per_island": None,
                   "object_location": None, "object_color": "#ffffff",
                   "object_alpha": 1.0, "object_index": 0,
                   "material_index": 0, "object_random": None}
            ctx.update(context or {})
            if ctx["object"] is None:
                ctx["object"] = ctx["point"]
            if ctx["generated"] is None:
                ctx["generated"] = (ctx["uv"][0], ctx["uv"][1], 0.0)
            if ctx["window"] is None:
                ctx["window"] = (ctx["uv"][0], ctx["uv"][1], 0.0)
            if ctx["camera"] is None:
                ctx["camera"] = _vnorm(ctx["view"], "view")
            if ctx["reflection"] is None:
                n = _vnorm(ctx["normal"], "normal")
                v = _vnorm(ctx["view"], "view")
                d = _vdot(n, v)
                ctx["reflection"] = tuple(2 * d * n[i] - v[i]
                                          for i in range(3))
            if ctx["true_normal"] is None:
                ctx["true_normal"] = ctx["normal"]
            if ctx["incoming"] is None:
                ctx["incoming"] = _vnorm(ctx["view"], "view")
            if ctx["parametric"] is None:
                ctx["parametric"] = (ctx["uv"][0], ctx["uv"][1], 0.0)
            if ctx["object_location"] is None:
                ctx["object_location"] = tuple(
                    _as_vector(ctx["point"])[i]
                    - _as_vector(ctx["object"])[i] for i in range(3))
            if ctx["object_random"] is None:
                ctx["object_random"] = _hash01(
                    int(ctx["object_index"]), 7919, 104729, 13)
            if ctx["random_per_island"] is None:
                ctx["random_per_island"] = ctx["object_random"]
            ctx["_ready"] = True
            ctx["_memo"] = {}
        node = self.nodes.get(node_id)
        if node is None:
            raise ValueError(f"no node {node_id!r}")
        t = node.type
        memo_key = (id(self), node_id, output)
        memo = ctx.get("_memo")
        if memo is not None and memo_key in memo:
            return memo[memo_key]
        result = self._evaluate_node(node, ctx, _depth, output)
        if memo is not None:
            memo[memo_key] = result
        return result

    def _evaluate_node(self, node, ctx, _depth, output):
        t = node.type
        get = lambda name: self._input(node, name, ctx, _depth)  # noqa: E731
        _extra = globals().get("_EXTRA_NODE_EVAL")
        if _extra and t in _extra:
            _out = _norm(output) if output else NODE_DEFAULT_OUTPUT.get(
                t, next(iter(NODE_OUTPUTS.get(t, {"out": None}))))
            return _extra[t](self, node, ctx, _depth, _out, get)
        out = _norm(output) if output else NODE_DEFAULT_OUTPUT.get(
            t, next(iter(NODE_OUTPUTS.get(t, {"out": None}))))
        if t == "value":
            return float(get("value"))
        if t == "color":
            return parse_color(get("color")) \
                if isinstance(get("color"), str) else get("color")
        if t == "mix_color":
            return _mix_blend_eval(float(get("fac")), get("color1"),
                                   get("color2"), node.params)
        if t == "fresnel":
            ior = float(get("ior"))
            if ior < 1.0:
                raise ValueError(f"fresnel ior must be >= 1, got {ior}")
            cos_nv = max(0.0, _vdot(_vnorm(ctx["normal"], "normal"),
                                    _vnorm(ctx["view"], "view")))
            return _schlick(cos_nv, ((ior - 1) / (ior + 1)) ** 2)
        if t == "layer_weight":
            return layer_weight(ctx["normal"], ctx["view"],
                                blend=float(get("blend")))
        if t == "shader_to_rgb":
            return shader_to_rgb(get("shader"), ctx["normal"], ctx["view"],
                                 ctx["light_dir"], ctx["light_color"],
                                 ctx.get("tangent"))
        if t == "geometry":
            if out in ("backfacing", "pointiness", "random_per_island"):
                return float(ctx[out])
            if out == "position":
                return _as_vector(ctx["point"])
            if out in ("normal", "true_normal", "tangent", "incoming"):
                return _vnorm(ctx[out], out)
            return _as_vector(ctx["parametric"])
        if t == "object_info":
            if out == "location":
                return _as_vector(ctx["object_location"])
            if out == "color":
                c = ctx["object_color"]
                return parse_color(c) if isinstance(c, str) else _as_vector(c)
            if out in ("object_index", "material_index"):
                return float(ctx[out])
            return float(ctx["object_alpha"] if out == "alpha"
                         else ctx["object_random"])
        if t == "tex_coord":
            if out == "uv":
                return (float(ctx["uv"][0]), float(ctx["uv"][1]), 0.0)
            if out == "normal":
                return _vnorm(ctx["normal"], "normal")
            return _as_vector(ctx[out])
        if t == "mapping":
            return _mapping_eval(_as_vector(get("vector")),
                                 _as_vector(get("location")),
                                 _as_vector(get("rotation")),
                                 _as_vector(get("scale")),
                                 node.params.get("type", "point"))
        if t == "image":
            vector = get("vector")
            if vector is None:
                vector = (ctx["uv"][0], ctx["uv"][1], 0.0)
            rgb, alpha = _image_eval(node.params, _as_vector(vector))
            return alpha if out == "alpha" else rgb
        if t == "noise":
            vector = get("vector")
            if vector is None:
                vector = ctx["object"]
            fac, color = _noise_eval(
                _as_vector(vector), float(get("w")), float(get("scale")),
                float(get("detail")), float(get("roughness")),
                float(get("distortion")), int(node.params.get("seed", 0)),
                want_color=(out == "color"),
                lacunarity=float(get("lacunarity")),
                offset=float(get("offset")), gain=float(get("gain")),
                noise_type=node.params.get("noise_type", "fbm"),
                normalize=bool(node.params.get("normalize", True)))
            return color if out == "color" else fac
        if t == "voronoi":
            vector = get("vector")
            if vector is None:
                vector = ctx["object"]
            distance, color, position, feat_w, radius = _voronoi_eval(
                _as_vector(vector), float(get("w")), float(get("scale")),
                float(get("randomness")),
                _norm(node.params.get("feature", "f1")),
                _norm(node.params.get("metric", "euclidean")),
                float(node.params.get("exponent", 0.5)),
                float(node.params.get("smoothness", 0.5)),
                int(node.params.get("seed", 0)),
                int(node.params.get("dimension", 3)))
            return {"distance": distance, "color": color,
                    "position": position, "w": feat_w,
                    "radius": radius}[out]
        if t == "wave":
            vector = get("vector")
            if vector is None:
                vector = ctx["object"]
            fac = _wave_eval(
                _as_vector(vector), float(get("w")), float(get("scale")),
                float(get("distortion")), float(get("detail")),
                float(get("detail_scale")),
                float(get("detail_roughness")),
                float(get("phase_offset")), node.params)
            return (fac, fac, fac) if out == "color" else fac
        if t == "gradient":
            vector = get("vector")
            if vector is None:
                vector = ctx["object"]
            fac = _gradient_eval(
                _as_vector(vector), float(get("w")),
                node.params.get("gradient_type", "linear"))
            if out == "color":
                grey = max(0.0, min(1.0, fac))
                return (grey, grey, grey)
            return fac
        if t == "color_ramp":
            rgb, alpha = _color_ramp_eval_rgba(float(get("fac")),
                                               node.params)
            return alpha if out == "alpha" else rgb
        if t == "normal":
            direction = _vnorm(_as_vector(get("normal")), "normal node")
            if out == "dot":
                return _vdot(direction,
                             _vnorm(ctx["view"], "view"))
            return direction
        if t == "math":
            result = _math_eval(node.params.get("operation", "add"),
                                float(get("value1")), float(get("value2")),
                                float(get("value3")))
            if node.params.get("use_clamp"):
                result = max(0.0, min(1.0, result))
            return result
        if t == "vector":
            return _as_vector(get("vector"))
        if t == "separate_xyz":
            return _as_vector(get("vector"))["xyz".index(out)]
        if t == "combine_xyz":
            return (float(get("x")), float(get("y")), float(get("z")))
        if t == "normal_map":
            color = get("color")
            rgb = hex_to_rgb(color) if isinstance(color, str) \
                else _as_vector(color)
            strength = float(get("strength"))
            x = (rgb[0] * 2.0 - 1.0) * strength
            y = (rgb[1] * 2.0 - 1.0) * strength
            if node.params.get("invert_green"):
                y = -y
            z = rgb[2] * 2.0 - 1.0
            if _norm(node.params.get("space", "tangent")) != "tangent":
                return _vnorm((x, y, z), "normal_map colour")
            n = _vnorm(ctx["normal"], "normal")
            tangent, bitangent = _tangent_frame(n, ctx)
            return _vnorm(tuple(tangent[i] * x + bitangent[i] * y
                                + n[i] * max(z, 0.05) for i in range(3)),
                          "normal_map result")
        if t == "bump":
            base = get("normal")
            n = _vnorm(base if base is not None else ctx["normal"],
                       "bump normal")
            tangent, bitangent = _tangent_frame(n, ctx)
            eps = float(node.params.get("epsilon", 0.004))
            def height_at(du, dv):
                if du == 0.0 and dv == 0.0:
                    return float(self._input(node, "height", ctx, _depth))
                shifted = dict(ctx)
                shifted["_memo"] = {}
                shifted["uv"] = (ctx["uv"][0] + du, ctx["uv"][1] + dv)
                for key in ("point", "object", "generated"):
                    origin = _as_vector(ctx[key])
                    shifted[key] = tuple(
                        origin[i] + tangent[i] * du + bitangent[i] * dv
                        for i in range(3))
                return float(self._input(node, "height", shifted, _depth))
            centre = height_at(0.0, 0.0)
            dhdu = (height_at(eps, 0.0) - centre) / eps
            dhdv = (height_at(0.0, eps) - centre) / eps
            # 0.05 calibrates UV-space derivatives to a visible-but-sane
            # tilt at strength=distance=1 (cf. pathtrace bump_texture).
            k = 0.05 * float(get("strength")) * float(get("distance"))
            if node.params.get("invert"):
                k = -k
            return _vnorm(tuple(n[i] - tangent[i] * dhdu * k
                                - bitangent[i] * dhdv * k
                                for i in range(3)), "bump result")
        if t == "mix_shader":
            fac = _clamp01(float(get("fac")), "mix_shader fac")
            return get("shader1").blend(get("shader2"), fac)
        if t == "add_shader":
            a, b = get("shader1"), get("shader2")
            # Additive: keep a's surface, add b's emission + lobes (clamped).
            return a.replace(
                emission=mix_colors(a.emission, b.emission, 0.5),
                emission_strength=a.emission_strength + b.emission_strength,
                coat=min(1.0, a.coat + b.coat),
                sheen=min(1.0, a.sheen + b.sheen),
                subsurface=min(1.0, a.subsurface + b.subsurface),
                alpha=min(a.alpha, b.alpha),
                holdout=max(a.holdout, b.holdout),
                volume_density=a.volume_density + b.volume_density)
        if t == "group":
            group = self.groups[node.params["group"]]
            overrides = {}
            for pub, (inner_id, inner_in) in group.exposed.items():
                if pub in node.inputs:
                    overrides.setdefault(inner_id, {})[inner_in] = \
                        self._input(node, pub, ctx, _depth)
            return group.graph._evaluate_with_overrides(overrides, ctx,
                                                        _depth + 1)
        if t in ("glass", "transparent", "holdout", "principled_volume",
                 "volume_absorption", "volume_scatter"):
            if t == "glass":
                return PrincipledParams(
                    name=node.id, base_color=_as_hex(get("color")),
                    roughness=float(get("roughness")), transmission=1.0,
                    ior=float(get("ior")), normal=get("normal"))
            if t == "transparent":
                return PrincipledParams(
                    name=node.id, base_color=_as_hex(get("color")),
                    roughness=1.0, alpha=0.0,
                    transparent_color=_as_hex(get("color")))
            if t == "holdout":
                return PrincipledParams(name=node.id, holdout=1.0)
            if t == "volume_absorption":
                # Pure absorption: no scatter, colour is what survives.
                return PrincipledParams(
                    name=node.id, alpha=0.0, volume_color="#000000",
                    volume_density=float(get("density")),
                    volume_absorption_color=_as_hex(get("color")))
            if t == "volume_scatter":
                return PrincipledParams(
                    name=node.id, alpha=0.0,
                    volume_color=_as_hex(get("color")),
                    volume_density=float(get("density")),
                    volume_anisotropy=float(get("anisotropy")))
            return PrincipledParams(
                name=node.id, alpha=0.0,
                volume_color=_as_hex(get("color")),
                volume_density=float(get("density")),
                volume_anisotropy=float(get("anisotropy")),
                volume_absorption_color=_as_hex(get("absorption_color")),
                volume_emission_color=_as_hex(get("emission_color")),
                volume_emission_strength=float(get("emission_strength")),
                volume_blackbody_intensity=float(
                    get("blackbody_intensity")),
                volume_blackbody_tint=_as_hex(get("blackbody_tint")),
                volume_temperature=float(get("temperature")))
        if t in ("principled", "diffuse", "glossy", "emission_shader"):
            if t == "diffuse":
                return PrincipledParams(
                    name=node.id, base_color=_as_hex(get("color")),
                    roughness=float(get("roughness")),
                    normal=get("normal"))
            if t == "glossy":
                return PrincipledParams(
                    name=node.id, base_color=_as_hex(get("color")),
                    roughness=float(get("roughness")), metallic=1.0,
                    normal=get("normal"))
            if t == "emission_shader":
                return PrincipledParams(
                    name=node.id, base_color="#000000", roughness=1.0,
                    emission=_as_hex(get("color")),
                    emission_strength=float(get("strength")))
            coat = get("clearcoat")
            if coat is None:
                coat = get("coat")
            params = node.params
            return PrincipledParams(
                name=node.id, base_color=_as_hex(get("base_color")),
                roughness=float(get("roughness")),
                metallic=float(get("metallic")),
                subsurface=float(get("subsurface")),
                subsurface_color=_as_hex(get("subsurface_color")),
                subsurface_radius=_as_vector(get("subsurface_radius"))
                if "subsurface_radius" in node.inputs else tuple(
                    params.get("subsurface_radius", (1.0, 0.35, 0.2))),
                specular_ior_level=float(get("specular_ior_level")),
                diffuse_roughness=float(get("diffuse_roughness")),
                transmission=float(get("transmission")),
                transmission_roughness=float(
                    get("transmission_roughness")),
                ior=float(get("ior")),
                subsurface_scale=float(get("subsurface_scale")),
                subsurface_ior=float(get("subsurface_ior")),
                subsurface_anisotropy=float(
                    get("subsurface_anisotropy")),
                coat_tint=_as_hex(get("coat_tint")),
                coat_normal=get("coat_normal"),
                anisotropy_rotation=float(get("anisotropy_rotation")),
                thin_film_ior=float(get("thin_film_ior")),
                tangent=get("tangent"),
                coat=float(coat), coat_roughness=float(get("coat_roughness")),
                sheen=float(get("sheen")),
                sheen_color=_as_hex(get("sheen_color")),
                sheen_roughness=float(get("sheen_roughness")),
                anisotropy=float(get("anisotropy")),
                specular_tint_amount=float(get("specular_tint")),
                thin_film=float(get("thin_film")),
                thin_film_thickness_nm=float(params.get(
                    "thin_film_thickness_nm", 400.0)),
                emission=_as_hex(get("emission")),
                emission_strength=float(get("emission_strength")),
                alpha=float(get("alpha")), normal=get("normal"))
        raise ValueError(f"cannot evaluate node type {t!r}")

    def _evaluate_with_overrides(self, overrides, ctx, depth):
        saved = {}
        for nid, inputs in overrides.items():
            node = self.nodes[nid]
            saved[nid] = dict(node.inputs)
            node.inputs.update(inputs)
        try:
            inner_ctx = dict(ctx)
            inner_ctx["_memo"] = {}
            return self.evaluate_node(self.output, inner_ctx, depth)
        finally:
            for nid, inputs in saved.items():
                self.nodes[nid].inputs = inputs

    def compile(self, context=None):
        """Validate + evaluate output shader -> PrincipledParams."""
        self.validate()
        self._validated = True
        result = self.evaluate_node(self.output, context)
        if not isinstance(result, PrincipledParams):
            raise ValueError(
                f"output node {self.output!r} evaluates to "
                f"{type(result).__name__}, not a shader; set_output() a "
                f"principled/mix_shader/group node")
        return result

    evaluate = compile

    def evaluate_surface(self, context=None):
        """Per-fragment evaluation for renderers: validate once, then
        evaluate the output shader for this hit's context.  This is
        what pathtrace.Material(shader_graph=...) calls at every hit,
        so noise/bump/ramp vary per pixel.  Mutating the graph through
        add_node/connect/set_output re-arms validation."""
        if not self._validated:
            self.validate()
            self._validated = True
        result = self.evaluate_node(self.output, context)
        if not isinstance(result, PrincipledParams):
            raise ValueError(
                f"output node {self.output!r} is not a shader node")
        return result

    # -- serialisation --------------------------------------------------------
    def to_dict(self):
        def clean_params(node):
            params = dict(node.params)
            image = params.get("image")
            if image is not None and not isinstance(
                    image, (str, int, float, list, dict)):
                # Live Texture objects cannot serialise; keep a name ref
                # (re-attach pixels/image after from_dict to render).
                params["image_ref"] = getattr(image, "name", "image")
                del params["image"]
            return params
        return {
            "name": self.name, "output": self.output,
            "nodes": [{"id": n.id, "type": n.type, "inputs": n.inputs,
                       "params": clean_params(n)}
                      for n in self.nodes.values()],
            "groups": {name: {"exposed": {k: list(v) for k, v in
                                          g.exposed.items()},
                              "graph": g.graph.to_dict()}
                       for name, g in self.groups.items()},
        }

    @classmethod
    def from_dict(cls, data):
        graph = cls(data.get("name", "material"))
        for name, gdata in (data.get("groups") or {}).items():
            graph.register_group(NodeGroup(
                name, cls.from_dict(gdata["graph"]),
                {k: tuple(v) for k, v in gdata.get("exposed", {}).items()}))
        for ndata in data.get("nodes", []):
            graph.add_node(ndata["type"], node_id=ndata["id"],
                           params=ndata.get("params"),
                           **(ndata.get("inputs") or {}))
        if data.get("output"):
            graph.set_output(data["output"])
        graph.validate()
        return graph

    def describe(self):
        lines = [f"material graph {self.name!r}: {len(self.nodes)} nodes, "
                 f"{len(self.groups)} groups, output={self.output}"]
        for n in self.nodes.values():
            links = {k: v["link"] for k, v in n.inputs.items()
                     if isinstance(v, dict) and "link" in v}
            lines.append(f"  {n.id}: {n.type}"
                         + (f" <- {links}" if links else ""))
        return "\n".join(lines)


def _as_hex(color):
    if isinstance(color, str):
        return parse_color(color)
    rgb = _v3(color, "color")
    # shader_to_rgb / mix_color may hand back linear floats; convert.
    return rgb_to_hex(tuple(min(1.0, max(0.0, c)) ** (1.0 / 2.2)
                            for c in rgb))


def principled_graph(name="material", **principled_inputs):
    """One-node graph: principled_graph(base_color='#8c1626', coat=1.0)."""
    graph = MaterialNodeGraph(name)
    graph.set_output(graph.add_node("principled", **principled_inputs))
    return graph


def fresnel_mix_graph(color_a="#20242c", color_b="#d9e2ea", ior=1.45,
                      roughness_a=0.6, roughness_b=0.12, name="fresnel_mix"):
    """Fresnel node driving a mix shader: matte centre, glossy rim."""
    graph = MaterialNodeGraph(name)
    a = graph.add_node("principled", base_color=color_a, roughness=roughness_a)
    b = graph.add_node("principled", base_color=color_b,
                       roughness=roughness_b, metallic=0.6)
    fr = graph.add_node("fresnel", ior=ior)
    mix = graph.add_node("mix_shader")
    graph.connect(a, mix, "shader1")
    graph.connect(b, mix, "shader2")
    graph.connect(fr, mix, "fac")
    graph.set_output(mix)
    return graph


def procedural_graph_preset(name="noise_ramp_bump"):
    """Ready shader-node graphs using the expansion nodes, ready for
    ``pathtrace.Material(shader_graph=...)`` per-pixel shading:

    * ``noise_ramp_bump`` -- TexCoord(Object) -> Mapping -> Noise ->
      ColorRamp -> base colour, Noise -> Math -> roughness,
      Noise -> Bump -> normal (procedural stone).
    * ``voronoi_cells`` -- TexCoord(UV) -> Mapping -> Voronoi colour ->
      base, Voronoi distance -> ColorRamp -> roughness, distance ->
      Bump -> normal (cracked cells).
    * ``image_checker`` -- TexCoord(UV) -> Mapping -> Image(pixels) ->
      base colour + NormalMap from a flat-ish encoded normal image.
    * ``wave_rings_bump`` -- Wave(rings, spherical, distorted) ->
      ColorRamp -> base colour, Wave -> Bump -> normal (rippled metal).
    * ``gradient_mix`` -- Gradient(spherical) fac -> Mix(overlay) of
      two colours -> base, Noise(ridged) -> roughness.
    """
    key = _norm(name)
    graph = MaterialNodeGraph(key)
    if key == "noise_ramp_bump":
        coord = graph.add_node("tex_coord")
        mapping = graph.add_node("mapping", scale=(1.6, 1.6, 1.6))
        graph.connect(coord, mapping, "vector", output="object")
        noise = graph.add_node("noise", scale=3.0, detail=5.0,
                               roughness=0.65)
        graph.connect(mapping, noise, "vector")
        ramp = graph.add_node("color_ramp", params={"stops": [
            (0.0, "#2b2f36"), (0.45, "#6b7280"), (0.72, "#b8b2a4"),
            (1.0, "#e8e2d4")]})
        graph.connect(noise, ramp, "fac", output="fac")
        rough = graph.add_node("math", params={"operation": "multiply_add"},
                               value2=0.45, value3=0.45)
        graph.connect(noise, rough, "value1", output="fac")
        bump = graph.add_node("bump", strength=2.0, distance=1.0)
        graph.connect(noise, bump, "height", output="fac")
        shader = graph.add_node("principled", roughness=0.7)
        graph.connect(ramp, shader, "base_color")
        graph.connect(rough, shader, "roughness")
        graph.connect(bump, shader, "normal")
        graph.set_output(shader)
        return graph
    if key == "voronoi_cells":
        coord = graph.add_node("tex_coord")
        mapping = graph.add_node("mapping", scale=(3.0, 3.0, 3.0))
        graph.connect(coord, mapping, "vector", output="uv")
        vor = graph.add_node("voronoi", scale=2.0, randomness=0.9)
        graph.connect(mapping, vor, "vector")
        ramp = graph.add_node("color_ramp", params={"stops": [
            (0.0, "#f2e3c2"), (0.25, "#c96f2e"), (1.0, "#5b2a1a")]})
        graph.connect(vor, ramp, "fac", output="distance")
        bump = graph.add_node("bump", strength=3.0)
        graph.connect(vor, bump, "height", output="distance")
        shader = graph.add_node("principled", roughness=0.55)
        graph.connect(vor, shader, "base_color", output="color")
        graph.connect(ramp, shader, "sheen_color")
        graph.connect(bump, shader, "normal")
        graph.set_output(shader)
        return graph
    if key == "image_checker":
        size = 8
        pixels = [[(0.9, 0.85, 0.75) if (x + y) % 2 else (0.12, 0.14, 0.2)
                   for x in range(size)] for y in range(size)]
        coord = graph.add_node("tex_coord")
        mapping = graph.add_node("mapping", scale=(4.0, 4.0, 1.0))
        graph.connect(coord, mapping, "vector", output="uv")
        image = graph.add_node("image", params={"pixels": pixels})
        graph.connect(mapping, image, "vector")
        shader = graph.add_node("principled", roughness=0.4)
        graph.connect(image, shader, "base_color", output="color")
        graph.set_output(shader)
        return graph
    if key == "wave_rings_bump":
        coord = graph.add_node("tex_coord")
        wave = graph.add_node(
            "wave", params={"wave_type": "rings",
                            "rings_direction": "spherical",
                            "wave_profile": "sin"},
            scale=6.0, distortion=0.6, detail=3.0)
        graph.connect(coord, wave, "vector", output="object")
        ramp = graph.add_node("color_ramp", params={"stops": [
            (0.0, "#1d3557"), (0.5, "#457b9d"), (1.0, "#f1faee")]})
        graph.connect(wave, ramp, "fac", output="fac")
        bump = graph.add_node("bump", strength=2.5)
        graph.connect(wave, bump, "height", output="fac")
        shader = graph.add_node("principled", roughness=0.3,
                                metallic=0.4)
        graph.connect(ramp, shader, "base_color")
        graph.connect(bump, shader, "normal")
        graph.set_output(shader)
        return graph
    if key == "gradient_mix":
        coord = graph.add_node("tex_coord")
        grad = graph.add_node(
            "gradient", params={"gradient_type": "spherical"})
        graph.connect(coord, grad, "vector", output="object")
        mix = graph.add_node("mix_color",
                             params={"blend_type": "overlay"},
                             color1="#8a3324", color2="#e9c46a")
        graph.connect(grad, mix, "fac", output="fac")
        noise = graph.add_node(
            "noise", params={"noise_type": "ridged_multifractal"},
            scale=4.0, detail=4.0)
        graph.connect(coord, noise, "vector", output="object")
        rough = graph.add_node("math",
                               params={"operation": "multiply_add"},
                               value2=0.5, value3=0.35)
        graph.connect(noise, rough, "value1", output="fac")
        shader = graph.add_node("principled", roughness=0.6)
        graph.connect(mix, shader, "base_color")
        graph.connect(rough, shader, "roughness")
        graph.set_output(shader)
        return graph
    raise ValueError(f"unknown procedural graph preset {name!r}. "
                     f"Available: noise_ramp_bump, voronoi_cells, "
                     f"image_checker, wave_rings_bump, gradient_mix")


def material_graph_preset(name):
    """Graph version of an advanced preset (wax/car_paint/velvet/...),
    plus ``fresnel_mix``, ``layer_weight_sheen`` and the procedural
    shader-node presets (see procedural_graph_preset)."""
    key = _norm(name)
    if key in ("noise_ramp_bump", "voronoi_cells", "image_checker",
               "wave_rings_bump", "gradient_mix"):
        return procedural_graph_preset(key)
    if key == "fresnel_mix":
        return fresnel_mix_graph()
    if key == "layer_weight_sheen":
        graph = MaterialNodeGraph(key)
        base = graph.add_node("principled", base_color="#2a0a3a",
                              roughness=0.9)
        rim = graph.add_node("principled", base_color="#7b2d8b",
                             roughness=0.85, sheen=1.0,
                             sheen_color="#e0aaff")
        lw = graph.add_node("layer_weight", blend=0.35)
        mix = graph.add_node("mix_shader")
        graph.connect(base, mix, "shader1")
        graph.connect(rim, mix, "shader2")
        graph.connect(lw, mix, "fac")
        graph.set_output(mix)
        return graph
    params = advanced_material(key)
    graph = MaterialNodeGraph(key)
    inputs = {k: v for k, v in params.as_dict().items()
              if k in NODE_TYPES["principled"][1]}
    inputs["specular_tint"] = params.specular_tint_amount
    node_params = {"subsurface_radius": list(params.subsurface_radius),
                   "thin_film_thickness_nm": params.thin_film_thickness_nm}
    graph.set_output(graph.add_node("principled", params=node_params,
                                    **inputs))
    return graph


def volume_coefficients(params):
    """(sigma_s, sigma_a, sigma_t) linear RGB per metre for a
    PrincipledParams volume (mirrors sss_volume.PrincipledVolume)."""
    d = params.volume_density
    scatter = _linear_color(params.volume_color)
    absorb = _linear_color(params.volume_absorption_color)
    sigma_s = tuple(d * scatter[c] for c in range(3))
    sigma_a = tuple(d * (1.0 - absorb[c]) for c in range(3))
    return sigma_s, sigma_a, tuple(sigma_s[c] + sigma_a[c]
                                   for c in range(3))


__all__ += [
    "volume_coefficients",
    "PrincipledParams", "advanced_material", "list_advanced_materials",
    "subsurface_scattering", "clearcoat_layer", "clearcoat",
    "sheen_fabric", "anisotropic_roughness", "anisotropy_factor",
    "specular_tint", "thin_film_iridescence", "shade_principled",
    "MaterialNode", "NodeGroup", "MaterialNodeGraph", "NODE_TYPES",
    "NODE_OUTPUTS", "NODE_ALIASES", "MATH_OPERATIONS",
    "NOISE_TYPES", "VORONOI_FEATURES", "VORONOI_METRICS", "WAVE_TYPES",
    "WAVE_BANDS_DIRECTIONS", "WAVE_RINGS_DIRECTIONS", "WAVE_PROFILES",
    "GRADIENT_TYPES", "MIX_BLEND_TYPES",
    "principled_graph", "fresnel_mix_graph", "material_graph_preset",
    "procedural_graph_preset",
]


# --------------------------------------------------------------------------
# Ember breadth: remaining Blender shader nodes + colour/PBR helpers.
# Every node below really evaluates (deterministic, stdlib): texture
# kernels, colour ops, converters, input nodes reading the shading
# context, vector ops, and shader lobes mapped onto PrincipledParams
# (the mapping is documented per node; nothing is a silent stub).
# Context extras honoured when present: attributes={name:value},
# uv_maps={name:(u,v)}, vertex_colors={name:colour}, ao, curvature,
# barycentric=(a,b,c), light_path={...}, camera_distance, hair={...},
# particle={...}, point={...}, volume={...}, tangent_axis.
# --------------------------------------------------------------------------

def _lin(color):
    return _linear_color(color) if isinstance(color, str) else _as_vector(color)


def _curve_eval(points, x):
    """Piecewise-linear curve (Float/RGB Curves points, sorted/clamped)."""
    pts = sorted((float(p[0]), float(p[1])) for p in
                 (points or [(0.0, 0.0), (1.0, 1.0)]))
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def kelvin_to_rgb(kelvin):
    """Blackbody colour (sRGB floats 0..1) for 1000..40000 K
    (Tanner Helland approximation, as Blender's Blackbody node)."""
    k = float(kelvin)
    if not 100.0 <= k <= 40000.0:
        raise ValueError(f"kelvin must be in [100, 40000], got {kelvin!r}")
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = (99.4708025861 * math.log(t) - 161.1195681661) if t <= 66 \
        else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else
                               138.5177312231 * math.log(t - 10)
                               - 305.0447927307)
    return tuple(max(0.0, min(1.0, c / 255.0)) for c in (r, g, b))


def wavelength_to_rgb(nm):
    """Visible wavelength 380..780 nm -> sRGB floats (Blender Wavelength)."""
    w = float(nm)
    if not 380.0 <= w <= 780.0:
        raise ValueError(f"wavelength must be in [380, 780] nm, got {nm!r}")
    if w < 440:
        r, g, b = (440 - w) / 60, 0.0, 1.0
    elif w < 490:
        r, g, b = 0.0, (w - 440) / 50, 1.0
    elif w < 510:
        r, g, b = 0.0, 1.0, (510 - w) / 20
    elif w < 580:
        r, g, b = (w - 510) / 70, 1.0, 0.0
    elif w < 645:
        r, g, b = 1.0, (645 - w) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    fall = 0.3 + 0.7 * (w - 380) / 40 if w < 420 else \
        0.3 + 0.7 * (780 - w) / 80 if w > 700 else 1.0
    return tuple((c * fall) ** 0.8 for c in (r, g, b))


def f0_from_ior(ior):
    """Dielectric F0 reflectance from IOR: ((ior-1)/(ior+1))^2."""
    ior = float(ior)
    if ior < 1.0:
        raise ValueError(f"ior must be >= 1, got {ior}")
    return ((ior - 1.0) / (ior + 1.0)) ** 2


def ior_from_f0(f0):
    f0 = _clamp01(f0, "f0")
    root = math.sqrt(f0)
    return (1.0 + root) / (1.0 - root) if root < 1.0 else float("inf")


def roughness_to_alpha(roughness):
    """GGX alpha = roughness^2 (Blender/Disney convention)."""
    return _clamp01(roughness, "roughness") ** 2


def luminance(color):
    """Rec.709 linear luminance of a hex/linear colour."""
    r, g, b = _lin(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a, b):
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def adjust_hsv(color, hue=0.0, saturation=1.0, value=1.0):
    """Hue shift (turns) + saturation/value multipliers -> #rrggbb."""
    h, s, v = colorsys.rgb_to_hsv(*hex_to_rgb(color))
    rgb = colorsys.hsv_to_rgb((h + float(hue)) % 1.0,
                              max(0.0, min(1.0, s * float(saturation))),
                              max(0.0, min(1.0, v * float(value))))
    return rgb_to_hex(rgb)


def color_palette(color, kind="complementary"):
    """complementary|analogous|triadic|split|tetradic|monochromatic."""
    kind = _norm(kind)
    shifts = {"complementary": (0.0, 0.5), "analogous": (-1 / 12, 0.0, 1 / 12),
              "triadic": (0.0, 1 / 3, 2 / 3),
              "split": (0.0, 5 / 12, 7 / 12),
              "tetradic": (0.0, 0.25, 0.5, 0.75),
              "monochromatic": (0.0, 0.0, 0.0)}
    if kind not in shifts:
        raise ValueError(f"palette kind must be {'|'.join(shifts)}, got {kind!r}")
    if kind == "monochromatic":
        return [shade(color, 0.35), parse_color(color), tint(color, 0.35)]
    return [adjust_hsv(color, hue=s) for s in shifts[kind]]


def validate_pbr(params):
    """Energy/workflow warnings for PrincipledParams (list of strings;
    empty = clean). Catches metal+SSS, white diffuse + coat, etc."""
    if not isinstance(params, PrincipledParams):
        params = PrincipledParams.from_dict(params)
    warns = []
    if params.metallic > 0.9 and params.subsurface > 0:
        warns.append("metallic>0.9 with subsurface: metals have no SSS")
    if params.metallic > 0.9 and luminance(params.base_color) < 0.02:
        warns.append("dark metallic base colour: metal tint comes from "
                     "base colour, near-black metal reflects nothing")
    if params.transmission > 0 and params.metallic > 0:
        warns.append("transmission + metallic: pick one workflow")
    if params.alpha < 1 and params.transmission > 0:
        warns.append("alpha<1 and transmission both: double transparency")
    if params.coat > 0 and params.roughness < 0.05:
        warns.append("coat over near-mirror base: coat lobe is redundant")
    if params.emission_strength > 0 and luminance(params.emission) == 0:
        warns.append("emission_strength set but emission colour is black")
    if params.sheen > 0 and params.metallic > 0.5:
        warns.append("sheen on metal: sheen is a fabric/dielectric lobe")
    if params.thin_film > 0 and params.coat == 0 and params.metallic == 0:
        warns.append("thin film with no coat/metal: film needs a glossy "
                     "interface to show")
    return warns


# -- extra node definitions: name -> (category, kind, inputs, outputs) --
_V = ("vector", None)
_C = lambda d: ("color", d)   # noqa: E731
_F = lambda d: ("value", d)   # noqa: E731
_EXTRA_DEFS = {
    # shader lobes
    "refraction": ("shader", "shader",
        {"color": _C("#ffffff"), "roughness": _F(0.0), "ior": _F(1.45),
         "normal": ("vector", None)}, {"shader": "shader"}),
    "translucent": ("shader", "shader",
        {"color": _C("#cccccc"), "normal": ("vector", None)},
        {"shader": "shader"}),
    "sss_bsdf": ("shader", "shader",
        {"color": _C("#e8a58c"), "scale": _F(1.0),
         "radius": ("vector", (1.0, 0.35, 0.2)), "ior": _F(1.4),
         "anisotropy": _F(0.0), "normal": ("vector", None)},
        {"shader": "shader"}),
    "toon": ("shader", "shader",
        {"color": _C("#cccccc"), "size": _F(0.5), "smooth": _F(0.0),
         "normal": ("vector", None)}, {"shader": "shader"}),
    "velvet": ("shader", "shader",
        {"color": _C("#cccccc"), "sigma": _F(1.0),
         "normal": ("vector", None)}, {"shader": "shader"}),
    "anisotropic_bsdf": ("shader", "shader",
        {"color": _C("#ffffff"), "roughness": _F(0.5), "anisotropy": _F(0.5),
         "rotation": _F(0.0), "normal": ("vector", None),
         "tangent": ("vector", None)}, {"shader": "shader"}),
    "hair_bsdf": ("shader", "shader",
        {"color": _C("#7a4a26"), "offset": _F(0.0), "roughness_u": _F(0.2),
         "roughness_v": _F(0.2), "tangent": ("vector", None)},
        {"shader": "shader"}),
    "principled_hair": ("shader", "shader",
        {"color": _C("#7a4a26"), "melanin": _F(0.5), "melanin_redness": _F(0.5),
         "tint": _C("#ffffff"), "absorption_coefficient": _F(0.0),
         "roughness": _F(0.3), "radial_roughness": _F(0.3),
         "coat": _F(0.0), "ior": _F(1.55), "offset": _F(0.0),
         "random_color": _F(0.0), "random_roughness": _F(0.0)},
        {"shader": "shader"}),
    "ambient_occlusion": ("shader", "color",
        {"color": _C("#ffffff"), "distance": _F(1.0),
         "normal": ("vector", None)},
        {"color": "color", "ao": "value"}),
    "bevel": ("shader", "vector",
        {"radius": _F(0.05), "normal": ("vector", None)},
        {"normal": "vector"}),
    "wireframe": ("shader", "value", {"size": _F(0.01)}, {"fac": "value"}),
    # texture nodes
    "brick_texture": ("texture", "color",
        {"vector": _V, "color1": _C("#b5654a"), "color2": _C("#a0522d"),
         "mortar": _C("#d8d0c4"), "scale": _F(5.0), "mortar_size": _F(0.02),
         "mortar_smooth": _F(0.1), "bias": _F(0.0), "brick_width": _F(0.5),
         "row_height": _F(0.25)}, {"color": "color", "fac": "value"}),
    "checker_texture": ("texture", "color",
        {"vector": _V, "color1": _C("#1a1a1a"), "color2": _C("#f2f2f2"),
         "scale": _F(5.0)}, {"color": "color", "fac": "value"}),
    "magic_texture": ("texture", "color",
        {"vector": _V, "scale": _F(5.0), "distortion": _F(1.0)},
        {"color": "color", "fac": "value"}),
    "musgrave_texture": ("texture", "value",
        {"vector": _V, "w": _F(0.0), "scale": _F(5.0), "detail": _F(2.0),
         "dimension": _F(1.2), "lacunarity": _F(2.0), "offset": _F(0.0),
         "gain": _F(1.0)}, {"fac": "value"}),
    "white_noise": ("texture", "value", {"vector": _V, "w": _F(0.0)},
        {"value": "value", "color": "color"}),
    "gabor_texture": ("texture", "value",
        {"vector": _V, "scale": _F(5.0), "frequency": _F(2.0),
         "anisotropy": _F(1.0), "orientation": _F(0.0)},
        {"value": "value", "phase": "value", "intensity": "value"}),
    "sky_texture": ("texture", "color", {"vector": _V}, {"color": "color"}),
    "environment_texture": ("texture", "color", {"vector": _V},
        {"color": "color"}),
    # colour ops
    "bright_contrast": ("color", "color",
        {"color": _C("#808080"), "bright": _F(0.0), "contrast": _F(0.0)},
        {"color": "color"}),
    "gamma_node": ("color", "color",
        {"color": _C("#808080"), "gamma": _F(1.0)}, {"color": "color"}),
    "hue_saturation": ("color", "color",
        {"hue": _F(0.5), "saturation": _F(1.0), "value": _F(1.0),
         "fac": _F(1.0), "color": _C("#808080")}, {"color": "color"}),
    "invert_color": ("color", "color",
        {"fac": _F(1.0), "color": _C("#808080")}, {"color": "color"}),
    "rgb_curves": ("color", "color",
        {"fac": _F(1.0), "color": _C("#808080")}, {"color": "color"}),
    "light_falloff": ("color", "value",
        {"strength": _F(100.0), "smooth": _F(0.0)},
        {"quadratic": "value", "linear": "value", "constant": "value"}),
    # converters
    "blackbody": ("converter", "color", {"temperature": _F(6500.0)},
        {"color": "color"}),
    "clamp_node": ("converter", "value",
        {"value": _F(0.5), "min": _F(0.0), "max": _F(1.0)},
        {"result": "value"}),
    "combine_color": ("converter", "color",
        {"red": _F(0.0), "green": _F(0.0), "blue": _F(0.0),
         "alpha": _F(1.0)}, {"color": "color"}),
    "separate_color": ("converter", "value", {"color": _C("#808080")},
        {"red": "value", "green": "value", "blue": "value",
         "alpha": "value"}),
    "map_range": ("converter", "value",
        {"value": _F(0.5), "from_min": _F(0.0), "from_max": _F(1.0),
         "to_min": _F(0.0), "to_max": _F(1.0), "steps": _F(4.0)},
        {"result": "value"}),
    "rgb_to_bw": ("converter", "value", {"color": _C("#808080")},
        {"value": "value"}),
    "vector_math": ("converter", "vector",
        {"vector1": ("vector", (0.0, 0.0, 0.0)),
         "vector2": ("vector", (0.0, 0.0, 0.0)),
         "vector3": ("vector", (0.0, 0.0, 0.0)), "scale": _F(1.0)},
        {"vector": "vector", "value": "value"}),
    "wavelength": ("converter", "color", {"wavelength": _F(550.0)},
        {"color": "color"}),
    "float_curve": ("converter", "value", {"value": _F(0.5), "fac": _F(1.0)},
        {"value": "value"}),
    "vector_curves": ("converter", "vector",
        {"fac": _F(1.0), "vector": ("vector", (0.0, 0.0, 0.0))},
        {"vector": "vector"}),
    # input nodes
    "attribute": ("input", "color", {},
        {"color": "color", "vector": "vector", "fac": "value",
         "alpha": "value"}),
    "camera_data": ("input", "vector", {},
        {"view_vector": "vector", "view_z_depth": "value",
         "view_distance": "value"}),
    "light_path": ("input", "value", {},
        {"is_camera_ray": "value", "is_shadow_ray": "value",
         "is_diffuse_ray": "value", "is_glossy_ray": "value",
         "is_singular_ray": "value", "is_reflection_ray": "value",
         "is_transmission_ray": "value", "is_volume_scatter_ray": "value",
         "ray_length": "value", "ray_depth": "value",
         "diffuse_depth": "value", "glossy_depth": "value",
         "transparent_depth": "value", "transmission_depth": "value"}),
    "hair_info": ("input", "value", {},
        {"is_strand": "value", "intercept": "value", "length": "value",
         "thickness": "value", "tangent_normal": "vector",
         "random": "value"}),
    "particle_info": ("input", "value", {},
        {"index": "value", "random": "value", "age": "value",
         "lifetime": "value", "location": "vector", "size": "value",
         "velocity": "vector", "angular_velocity": "vector"}),
    "point_info": ("input", "value", {},
        {"position": "vector", "radius": "value", "id": "value"}),
    "volume_info": ("input", "value", {},
        {"density": "value", "color": "color", "temperature": "value",
         "flame": "value"}),
    "tangent_input": ("input", "vector", {}, {"tangent": "vector"}),
    "uv_map": ("input", "vector", {}, {"uv": "vector"}),
    "vertex_color": ("input", "color", {},
        {"color": "color", "alpha": "value"}),
    # vector ops
    "displacement": ("vector", "vector",
        {"height": _F(0.0), "midlevel": _F(0.5), "scale": _F(1.0),
         "normal": ("vector", None)}, {"displacement": "vector"}),
    "vector_displacement": ("vector", "vector",
        {"vector": ("vector", (0.5, 0.5, 0.5)), "midlevel": _F(0.0),
         "scale": _F(1.0)}, {"displacement": "vector"}),
    "vector_rotate": ("vector", "vector",
        {"vector": ("vector", (0.0, 0.0, 0.0)),
         "center": ("vector", (0.0, 0.0, 0.0)),
         "axis": ("vector", (0.0, 0.0, 1.0)), "angle": _F(0.0),
         "rotation": ("vector", (0.0, 0.0, 0.0))}, {"vector": "vector"}),
    "vector_transform": ("vector", "vector",
        {"vector": ("vector", (0.0, 0.0, 0.0))}, {"vector": "vector"}),
    # output
    "material_output": ("output", "shader",
        {"surface": ("shader", False), "volume": ("shader", False),
         "displacement": ("vector", None)}, {"shader": "shader"}),
    "aov_output": ("output", "color",
        {"color": _C("#000000"), "value": _F(0.0)},
        {"color": "color", "value": "value"}),
}
_EXTRA_ALIASES = {
    "brick": "brick_texture", "checker": "checker_texture",
    "magic": "magic_texture", "musgrave": "musgrave_texture",
    "white_noise_texture": "white_noise", "gabor": "gabor_texture",
    "sky": "sky_texture", "environment": "environment_texture",
    "gamma": "gamma_node", "clamp": "clamp_node",
    "hue_saturation_value": "hue_saturation", "invert": "invert_color",
    "subsurface_scattering": "sss_bsdf", "sss": "sss_bsdf",
    "toon_bsdf": "toon", "velvet_bsdf": "velvet",
    "anisotropic": "anisotropic_bsdf", "hair": "hair_bsdf",
    "refraction_bsdf": "refraction", "translucent_bsdf": "translucent",
    "ao": "ambient_occlusion", "tangent": "tangent_input",
    "output": "material_output",
}
NODE_CATEGORIES = {}
for _name, (_cat, _kind, _inputs, _outputs) in _EXTRA_DEFS.items():
    NODE_TYPES.setdefault(_name, (_kind, _inputs))
    NODE_OUTPUTS.setdefault(_name, _outputs)
    NODE_CATEGORIES[_name] = _cat
for _name in NODE_TYPES:
    NODE_CATEGORIES.setdefault(_name, "shader" if NODE_TYPES[_name][0]
                               == "shader" else "core")
NODE_ALIASES.update(_EXTRA_ALIASES)
VECTOR_MATH_OPERATIONS = (
    "add", "subtract", "multiply", "divide", "cross_product", "project",
    "reflect", "refract", "dot_product", "distance", "length", "scale",
    "normalize", "absolute", "minimum", "maximum", "floor", "ceil",
    "fraction", "modulo", "wrap", "snap", "sine", "cosine", "tangent")
MAP_RANGE_INTERPOLATIONS = ("linear", "stepped", "smoothstep",
                            "smootherstep")


def _vec_or_uv(get, ctx):
    v = get("vector")
    return _as_vector(v) if v is not None else (ctx["uv"][0], ctx["uv"][1], 0.0)


def _extra_eval(graph, node, ctx, depth, out, get):
    t, p = node.type, node.params
    # ---- shader lobes -> PrincipledParams (documented mapping) ----
    if t == "refraction":
        return PrincipledParams(name=node.id, base_color=_as_hex(get("color")),
            roughness=float(get("roughness")), transmission=1.0,
            ior=float(get("ior")), normal=get("normal"))
    if t == "translucent":
        return PrincipledParams(name=node.id, base_color=_as_hex(get("color")),
            roughness=0.9, subsurface=1.0,
            subsurface_color=_as_hex(get("color")), normal=get("normal"))
    if t == "sss_bsdf":
        return PrincipledParams(name=node.id, base_color=_as_hex(get("color")),
            roughness=0.6, subsurface=1.0,
            subsurface_color=_as_hex(get("color")),
            subsurface_scale=float(get("scale")),
            subsurface_radius=tuple(max(0.0, min(4.0, c))
                                    for c in _as_vector(get("radius"))),
            subsurface_ior=float(get("ior")),
            subsurface_anisotropy=float(get("anisotropy")),
            normal=get("normal"))
    if t == "toon":
        # Quantised diffuse encoded as high diffuse_roughness + size in
        # specular_ior_level slot is wrong; keep size/smooth in name data
        # via diffuse_roughness=smooth, roughness=1-size (documented).
        size = _clamp01(float(get("size")), "toon size")
        return PrincipledParams(name=node.id, base_color=_as_hex(get("color")),
            roughness=1.0 - size, diffuse_roughness=_clamp01(
                float(get("smooth")), "toon smooth"), normal=get("normal"))
    if t == "velvet":
        return PrincipledParams(name=node.id, base_color=_as_hex(get("color")),
            roughness=0.95, sheen=min(1.0, float(get("sigma"))),
            sheen_color=_as_hex(get("color")), normal=get("normal"))
    if t == "anisotropic_bsdf":
        return PrincipledParams(name=node.id, base_color=_as_hex(get("color")),
            roughness=float(get("roughness")), metallic=1.0,
            anisotropy=float(get("anisotropy")),
            anisotropy_rotation=float(get("rotation")),
            normal=get("normal"), tangent=get("tangent"))
    if t == "hair_bsdf":
        return PrincipledParams(name=node.id, base_color=_as_hex(get("color")),
            roughness=float(get("roughness_u")), anisotropy=0.9,
            sheen=0.4, sheen_roughness=float(get("roughness_v")),
            tangent=get("tangent"))
    if t == "principled_hair":
        # Melanin absorption darkens/reddens; random per-strand from ctx.
        mel = _clamp01(float(get("melanin")), "melanin")
        red = _clamp01(float(get("melanin_redness")), "melanin_redness")
        base = _lin(get("color"))
        absorb = tuple(math.exp(-float(get("absorption_coefficient")) * 0.1)
                       * (1.0 - 0.85 * mel * (1.0 - red * (0.6 if i == 0
                       else 0.0))) for i in range(3))
        rgb = tuple(max(0.0, min(1.0, base[i] * absorb[i]
                                 * _lin(get("tint"))[i] ** 0.5))
                    for i in range(3))
        rnd = float((ctx.get("hair") or {}).get("random", 0.5))
        rough = float(get("roughness")) + (rnd - 0.5) * float(
            get("random_roughness"))
        return PrincipledParams(name=node.id, base_color=_as_hex(rgb),
            roughness=max(0.0, min(1.0, rough)), anisotropy=0.9,
            coat=float(get("coat")), ior=float(get("ior")), sheen=0.3,
            sheen_roughness=float(get("radial_roughness")))
    if t == "ambient_occlusion":
        ao = ctx.get("ao")
        if ao is None:  # derive from pointiness (concave = darker)
            ao = max(0.0, min(1.0, float(ctx.get("pointiness", 0.5)) * 1.4))
        if p.get("inside"):
            ao = 1.0 - ao
        dist = max(0.001, float(get("distance")))
        ao = max(0.0, min(1.0, 1.0 - (1.0 - ao) / dist)) if dist < 1 else ao
        if out == "ao":
            return float(ao)
        return tuple(c * ao for c in _lin(get("color")))
    if t == "bevel":
        n = _vnorm(get("normal") or ctx["normal"], "bevel normal")
        true_n = _vnorm(ctx.get("true_normal") or n, "true_normal")
        radius = max(0.0, float(get("radius")))
        k = min(1.0, radius * 8.0) * float(ctx.get("curvature", 0.5))
        blended = tuple(n[i] + (true_n[i] - n[i]) * k for i in range(3))
        return _vnorm(blended, "bevel result") if any(blended) else n
    if t == "wireframe":
        size = max(1e-6, float(get("size")))
        bary = ctx.get("barycentric")
        edge = min(bary) if bary else min(
            abs((ctx["uv"][0] % 1.0) - 0.5), abs((ctx["uv"][1] % 1.0) - 0.5))
        return 1.0 if edge < size else 0.0
    # ---- texture nodes ----
    if t == "checker_texture":
        v = _vec_or_uv(get, ctx)
        s = float(get("scale"))
        parity = (math.floor(v[0] * s) + math.floor(v[1] * s)
                  + math.floor(v[2] * s)) % 2
        if out == "fac":
            return float(parity)
        return _lin(get("color2" if parity else "color1"))
    if t == "brick_texture":
        v = _vec_or_uv(get, ctx)
        s = float(get("scale"))
        bw = max(0.01, float(get("brick_width")))
        rh = max(0.01, float(get("row_height")))
        offset = float(p.get("offset", 0.5))
        off_freq = max(1, int(p.get("offset_frequency", 2)))
        squash = float(p.get("squash", 1.0))
        squash_freq = max(1, int(p.get("squash_frequency", 2)))
        row = math.floor(v[1] * s / rh)
        width = bw * (squash if row % squash_freq == 0 else 1.0)
        x = v[0] * s + (offset * width if row % off_freq == 0 else 0.0)
        col = math.floor(x / width)
        fx, fy = (x / width) % 1.0, (v[1] * s / rh) % 1.0
        mortar = max(0.0, float(get("mortar_size")))
        edge = min(fx, 1 - fx) * width
        edge = min(edge, min(fy, 1 - fy) * rh)
        smooth = max(1e-6, float(get("mortar_smooth")))
        fac = max(0.0, min(1.0, (mortar - edge) / smooth + 0.5)) \
            if mortar > 0 else 0.0
        if out == "fac":
            return float(fac)
        pick = _hash01(col, row, 0, int(p.get("seed", 0))) \
            + float(get("bias"))
        brick_c = _lin(get("color1" if pick < 0.5 else "color2"))
        mortar_c = _lin(get("mortar"))
        return tuple(brick_c[i] + (mortar_c[i] - brick_c[i]) * fac
                     for i in range(3))
    if t == "magic_texture":
        v = _vec_or_uv(get, ctx)
        s, dist = float(get("scale")), float(get("distortion"))
        depth = max(0, min(10, int(p.get("depth", 2))))
        x, y, z = (c * s for c in v)
        for _ in range(depth + 1):
            x, y, z = (math.sin(x + dist * math.cos(y)),
                       math.cos(y + dist * math.sin(z)),
                       math.sin(z + dist * math.cos(x)))
        rgb = tuple(0.5 + 0.5 * c for c in (x, y, z))
        return rgb if out == "color" else sum(rgb) / 3.0
    if t == "musgrave_texture":
        v = _vec_or_uv(get, ctx)
        s = float(get("scale"))
        kind = _norm(p.get("musgrave_type", "fbm"))
        kind = {"multifractal": "multifractal", "hybrid_multifractal":
                "hybrid_multifractal", "ridged_multifractal":
                "ridged_multifractal", "heterogeneous_terrain":
                "heterogeneous_terrain", "fbm": "fbm"}.get(kind)
        if kind is None:
            raise ValueError(f"musgrave_type must be fbm|multifractal|"
                             f"hybrid_multifractal|ridged_multifractal|"
                             f"heterogeneous_terrain, got "
                             f"{p.get('musgrave_type')!r}")
        dim = max(0.01, float(get("dimension")))
        return _fractal3(tuple(c * s + float(get("w")) for c in v),
                         float(get("detail")), 1.0 / (1.0 + dim),
                         int(p.get("seed", 0)), float(get("lacunarity")),
                         float(get("offset")), float(get("gain")), kind)
    if t == "white_noise":
        v = _vec_or_uv(get, ctx)
        cell = tuple(math.floor(c * 1000) for c in v) \
            if p.get("dimension", 3) != 1 else (math.floor(float(get("w"))
                                                        * 1000), 0, 0)
        vals = tuple(_hash01(cell[0], cell[1], cell[2],
                             int(p.get("seed", 0)) + i * 977)
                     for i in range(3))
        return vals if out == "color" else vals[0]
    if t == "gabor_texture":
        v = _vec_or_uv(get, ctx)
        s, freq = float(get("scale")), float(get("frequency"))
        ang = float(get("orientation"))
        aniso = max(0.01, float(get("anisotropy")))
        x = (v[0] * math.cos(ang) - v[1] * math.sin(ang)) * s
        y = (v[0] * math.sin(ang) + v[1] * math.cos(ang)) * s / aniso
        phase = 2 * math.pi * freq * x
        env = math.exp(-(x * x + y * y) * 0.05) if p.get("type") == "2d" \
            else 1.0
        val = 0.5 + 0.5 * math.cos(phase) * env
        return {"value": val, "phase": (phase / (2 * math.pi)) % 1.0,
                "intensity": env}[out]
    if t == "sky_texture":
        v = get("vector")
        d = _vnorm(_as_vector(v), "sky direction") if v is not None \
            else _vnorm(ctx.get("reflection") or ctx["normal"], "sky dir")
        elev = math.radians(float(p.get("sun_elevation", 15.0)))
        rot = math.radians(float(p.get("sun_rotation", 0.0)))
        sun = (math.cos(elev) * math.sin(rot), math.cos(elev)
               * math.cos(rot), math.sin(elev))
        altitude = float(p.get("altitude", 0.0))
        air = float(p.get("air_density", 1.0))
        dust = float(p.get("dust_density", 1.0))
        ozone = float(p.get("ozone_density", 1.0))
        horizon = (0.75, 0.82, 0.85)
        zenith = (0.20 / max(0.2, air), 0.42, 0.68 * min(1.5, ozone))
        k = max(0.0, min(1.0, d[2] * 0.5 + 0.5))
        rgb = [horizon[i] + (zenith[i] - horizon[i]) * k for i in range(3)]
        cosang = _vdot(d, sun)
        glow = max(0.0, cosang) ** (8.0 / max(0.2, dust)) * 0.6
        disc = 8.0 if cosang > 0.9993 and p.get("sun_disc", True) else 0.0
        warm = math.exp(-altitude / 8000.0)
        return tuple(rgb[i] + glow * (1.0, 0.85, 0.6)[i] * warm + disc
                     for i in range(3))
    if t == "environment_texture":
        v = get("vector")
        d = _vnorm(_as_vector(v), "env direction") if v is not None \
            else _vnorm(ctx.get("reflection") or ctx["normal"], "env dir")
        if p.get("image") is not None or p.get("pixels"):
            u = math.atan2(d[1], d[0]) / (2 * math.pi) + 0.5
            vv = math.acos(max(-1.0, min(1.0, d[2]))) / math.pi
            return _image_eval(p, (u, 1.0 - vv, 0.0))[0]
        top = _lin(p.get("zenith", "#336699"))
        bot = _lin(p.get("horizon", "#bfccd9"))
        k = max(0.0, min(1.0, d[2] * 0.5 + 0.5))
        return tuple(bot[i] + (top[i] - bot[i]) * k for i in range(3))
    # ---- colour ops ----
    if t == "bright_contrast":
        bright, contrast = float(get("bright")), float(get("contrast"))
        return tuple(max(0.0, (c - 0.5) * (1.0 + contrast) + 0.5 + bright)
                     for c in _lin(get("color")))
    if t == "gamma_node":
        gamma = float(get("gamma"))
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        return tuple(max(0.0, c) ** gamma for c in _lin(get("color")))
    if t == "hue_saturation":
        fac = _clamp01(float(get("fac")), "fac")
        rgb = _lin(get("color"))
        h, s, v = colorsys.rgb_to_hsv(*[max(0.0, min(1.0, c)) for c in rgb])
        h = (h + float(get("hue")) - 0.5) % 1.0
        s = max(0.0, min(1.0, s * float(get("saturation"))))
        v = max(0.0, min(1.0, v * float(get("value"))))
        out_rgb = colorsys.hsv_to_rgb(h, s, v)
        return tuple(rgb[i] + (out_rgb[i] - rgb[i]) * fac for i in range(3))
    if t == "invert_color":
        fac = _clamp01(float(get("fac")), "fac")
        return tuple(c + ((1.0 - c) - c) * fac for c in _lin(get("color")))
    if t == "rgb_curves":
        fac = _clamp01(float(get("fac")), "fac")
        rgb = _lin(get("color"))
        curves = [p.get("curve_r"), p.get("curve_g"), p.get("curve_b")]
        return tuple(c + (_curve_eval(p.get("curve") or curves[i], c) - c)
                     * fac for i, c in enumerate(rgb))
    if t == "light_falloff":
        strength, smooth = float(get("strength")), float(get("smooth"))
        dist = max(0.001, float(ctx.get("light_distance", 1.0)))
        return {"quadratic": strength / (dist * dist + smooth),
                "linear": strength / (dist + smooth),
                "constant": strength}[out]
    # ---- converters ----
    if t == "blackbody":
        return tuple(c ** 2.2 for c in kelvin_to_rgb(float(
            get("temperature"))))
    if t == "clamp_node":
        mode = _norm(p.get("clamp_type", "minmax"))
        val, lo, hi = float(get("value")), float(get("min")), float(get("max"))
        if mode == "range":
            lo, hi = min(lo, hi), max(lo, hi)
        elif mode != "minmax":
            raise ValueError("clamp_type must be minmax|range")
        return max(lo, min(hi, val))
    if t == "combine_color":
        mode = _norm(p.get("mode", "rgb"))
        a, b, c = (float(get(k)) for k in ("red", "green", "blue"))
        if mode == "rgb":
            return (a, b, c)
        if mode == "hsv":
            return colorsys.hsv_to_rgb(a % 1.0, _clamp01(b, "s"),
                                       _clamp01(c, "v"))
        if mode == "hsl":
            return colorsys.hls_to_rgb(a % 1.0, _clamp01(c, "l"),
                                       _clamp01(b, "s"))
        raise ValueError("combine_color mode must be rgb|hsv|hsl")
    if t == "separate_color":
        mode = _norm(p.get("mode", "rgb"))
        rgb = _lin(get("color"))
        if mode == "rgb":
            vals = rgb
        elif mode == "hsv":
            vals = colorsys.rgb_to_hsv(*[max(0.0, min(1.0, c))
                                         for c in rgb])
        elif mode == "hsl":
            h, l, s = colorsys.rgb_to_hls(*[max(0.0, min(1.0, c))
                                            for c in rgb])
            vals = (h, s, l)
        else:
            raise ValueError("separate_color mode must be rgb|hsv|hsl")
        return {"red": vals[0], "green": vals[1], "blue": vals[2],
                "alpha": 1.0}[out]
    if t == "map_range":
        interp = _norm(p.get("interpolation", "linear"))
        if interp not in MAP_RANGE_INTERPOLATIONS:
            raise ValueError(f"interpolation must be "
                             f"{'|'.join(MAP_RANGE_INTERPOLATIONS)}")
        val = float(get("value"))
        f0, f1 = float(get("from_min")), float(get("from_max"))
        t0, t1 = float(get("to_min")), float(get("to_max"))
        k = 0.0 if f1 == f0 else (val - f0) / (f1 - f0)
        if interp == "stepped":
            steps = max(1.0, float(get("steps")))
            k = math.floor(k * steps) / steps if k < 1 else 1.0
        elif interp == "smoothstep":
            kk = max(0.0, min(1.0, k)); k = kk * kk * (3 - 2 * kk)
        elif interp == "smootherstep":
            kk = max(0.0, min(1.0, k))
            k = kk ** 3 * (kk * (kk * 6 - 15) + 10)
        result = t0 + (t1 - t0) * k
        if p.get("clamp", True):
            result = max(min(t0, t1), min(max(t0, t1), result))
        return result
    if t == "rgb_to_bw":
        return luminance(get("color"))
    if t == "float_curve":
        fac = _clamp01(float(get("fac")), "fac")
        val = float(get("value"))
        return val + (_curve_eval(p.get("points"), val) - val) * fac
    if t == "vector_curves":
        fac = _clamp01(float(get("fac")), "fac")
        v = _as_vector(get("vector"))
        curves = [p.get("curve_x"), p.get("curve_y"), p.get("curve_z")]
        return tuple(c + (_curve_eval(p.get("curve") or curves[i], c) - c)
                     * fac for i, c in enumerate(v))
    if t == "wavelength":
        return tuple(c ** 2.2 for c in wavelength_to_rgb(float(
            get("wavelength"))))
    if t == "vector_math":
        op = _norm(p.get("operation", "add"))
        if op not in VECTOR_MATH_OPERATIONS:
            raise ValueError(f"vector_math operation must be "
                             f"{'|'.join(VECTOR_MATH_OPERATIONS)}, got {op!r}")
        a = _as_vector(get("vector1")); b = _as_vector(get("vector2"))
        cvec = _as_vector(get("vector3")); scale = float(get("scale"))
        cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                 a[0] * b[1] - a[1] * b[0])
        length = math.sqrt(_vdot(a, a))
        vec_ops = {
            "add": tuple(a[i] + b[i] for i in range(3)),
            "subtract": tuple(a[i] - b[i] for i in range(3)),
            "multiply": tuple(a[i] * b[i] for i in range(3)),
            "divide": tuple(a[i] / b[i] if b[i] else 0.0 for i in range(3)),
            "cross_product": cross,
            "project": tuple(b[i] * _vdot(a, b) / _vdot(b, b)
                             if _vdot(b, b) else 0.0 for i in range(3)),
            "reflect": tuple(a[i] - 2 * _vdot(a, _vnorm(b, "reflect normal"))
                             * _vnorm(b, "reflect normal")[i]
                             for i in range(3)) if any(b) else a,
            "scale": tuple(x * scale for x in a),
            "normalize": tuple(x / length for x in a) if length else a,
            "absolute": tuple(abs(x) for x in a),
            "minimum": tuple(min(a[i], b[i]) for i in range(3)),
            "maximum": tuple(max(a[i], b[i]) for i in range(3)),
            "floor": tuple(math.floor(x) for x in a),
            "ceil": tuple(math.ceil(x) for x in a),
            "fraction": tuple(x - math.floor(x) for x in a),
            "modulo": tuple(a[i] % b[i] if b[i] else 0.0 for i in range(3)),
            "wrap": tuple(b[i] + (a[i] - b[i]) % (cvec[i] - b[i])
                          if cvec[i] != b[i] else a[i] for i in range(3)),
            "snap": tuple(math.floor(a[i] / b[i]) * b[i] if b[i] else a[i]
                          for i in range(3)),
            "sine": tuple(math.sin(x) for x in a),
            "cosine": tuple(math.cos(x) for x in a),
            "tangent": tuple(math.tan(x) for x in a),
        }
        if op == "refract":
            n = _vnorm(b, "refract normal"); eta = scale
            cosi = -_vdot(a, n)
            k = 1 - eta * eta * (1 - cosi * cosi)
            vec = (0.0, 0.0, 0.0) if k < 0 else tuple(
                eta * a[i] + (eta * cosi - math.sqrt(k)) * n[i]
                for i in range(3))
            return vec if out == "vector" else math.sqrt(_vdot(vec, vec))
        if op in ("dot_product", "distance", "length"):
            val = {"dot_product": _vdot(a, b), "length": length,
                   "distance": math.sqrt(sum((a[i] - b[i]) ** 2
                                             for i in range(3)))}[op]
            return val if out == "value" else (val, val, val)
        vec = vec_ops[op]
        return vec if out == "vector" else math.sqrt(_vdot(vec, vec))
    # ---- input nodes ----
    if t == "attribute":
        attrs = ctx.get("attributes") or {}
        name = p.get("name", "")
        if name not in attrs:
            if p.get("strict"):
                raise ValueError(f"attribute {name!r} not in context "
                                 f"attributes {sorted(attrs)}")
            val = ctx.get("object_color", "#ffffff")
        else:
            val = attrs[name]
        if out == "color":
            return _lin(val) if isinstance(val, (str, tuple, list)) \
                else (float(val),) * 3
        if out == "vector":
            return _as_vector(val)
        if out == "alpha":
            return float(val[3]) if isinstance(val, (tuple, list)) \
                and len(val) > 3 else 1.0
        return float(val) if isinstance(val, (int, float)) \
            else luminance(val)
    if t == "camera_data":
        if out == "view_vector":
            return _vnorm(ctx["view"], "view")
        dist = float(ctx.get("camera_distance",
                             math.sqrt(sum(c * c for c in
                                           _as_vector(ctx["point"])))))
        return dist if out == "view_distance" else dist * abs(
            _vdot(_vnorm(ctx["view"], "view"), (0.0, 0.0, 1.0)))
    if t == "light_path":
        lp = ctx.get("light_path") or {}
        defaults = {"is_camera_ray": 1.0, "ray_length": 0.0, "ray_depth": 0.0}
        return float(lp.get(out, defaults.get(out, 0.0)))
    if t == "hair_info":
        hair = ctx.get("hair") or {}
        if out == "tangent_normal":
            return _vnorm(hair.get("tangent_normal", ctx["normal"]), "hair")
        return float(hair.get(out, {"is_strand": 0.0, "intercept": 0.0,
                                    "length": 0.0, "thickness": 0.0,
                                    "random": ctx.get("object_random", 0.5)}
                              .get(out, 0.0)))
    if t == "particle_info":
        part = ctx.get("particle") or {}
        if out in ("location", "velocity", "angular_velocity"):
            return _as_vector(part.get(out, ctx["point"] if out == "location"
                                       else (0.0, 0.0, 0.0)))
        return float(part.get(out, {"index": 0, "random":
                                    ctx.get("object_random", 0.5),
                                    "age": 0, "lifetime": 0, "size": 1}
                              .get(out, 0.0)))
    if t == "point_info":
        info = ctx.get("point_info") or {}
        if out == "position":
            return _as_vector(info.get("position", ctx["point"]))
        return float(info.get(out, 0.0))
    if t == "volume_info":
        vol = ctx.get("volume") or {}
        if out == "color":
            return _lin(vol.get("color", "#ffffff"))
        return float(vol.get(out, 0.0))
    if t == "tangent_input":
        if _norm(p.get("direction_type", "uv_map")) == "radial":
            axis = _vnorm(p.get("axis", (0.0, 0.0, 1.0)), "tangent axis")
            radial = _as_vector(ctx["point"])
            tang = (axis[1] * radial[2] - axis[2] * radial[1],
                    axis[2] * radial[0] - axis[0] * radial[2],
                    axis[0] * radial[1] - axis[1] * radial[0])
            return _vnorm(tang, "radial tangent") if any(tang) \
                else _vnorm(ctx.get("tangent") or (1, 0, 0), "tangent")
        return _vnorm(ctx.get("tangent") or (1.0, 0.0, 0.0), "tangent")
    if t == "uv_map":
        maps = ctx.get("uv_maps") or {}
        uv = maps.get(p.get("uv_map", ""), ctx["uv"])
        return (float(uv[0]), float(uv[1]), 0.0)
    if t == "vertex_color":
        colors = ctx.get("vertex_colors") or {}
        val = colors.get(p.get("layer", ""), ctx.get("object_color",
                                                     "#ffffff"))
        if out == "alpha":
            return float(val[3]) if isinstance(val, (tuple, list)) \
                and len(val) > 3 else 1.0
        return _lin(val)
    # ---- vector ops / output ----
    if t == "displacement":
        n = _vnorm(get("normal") or ctx["normal"], "displacement normal")
        amount = (float(get("height")) - float(get("midlevel"))) \
            * float(get("scale"))
        return tuple(c * amount for c in n)
    if t == "vector_displacement":
        v = _as_vector(get("vector"))
        space = _norm(p.get("space", "tangent"))
        local = tuple((v[i] - float(get("midlevel"))) * float(get("scale"))
                      for i in range(3))
        if space == "world":
            return local
        if space == "object":
            return local
        n = _vnorm(ctx["normal"], "normal")
        tangent, bitangent = _tangent_frame(n, ctx)
        return tuple(tangent[i] * local[0] + bitangent[i] * local[1]
                     + n[i] * local[2] for i in range(3))
    if t == "vector_rotate":
        v = _as_vector(get("vector")); center = _as_vector(get("center"))
        rel = tuple(v[i] - center[i] for i in range(3))
        kind = _norm(p.get("rotation_type", "axis_angle"))
        if kind == "euler":
            rotated = _rotate_euler(rel, _as_vector(get("rotation")))
        elif kind in ("axis", "axis_angle"):
            axis = _vnorm(get("axis"), "rotate axis")
            angle = float(get("angle"))
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            cross = (axis[1] * rel[2] - axis[2] * rel[1],
                     axis[2] * rel[0] - axis[0] * rel[2],
                     axis[0] * rel[1] - axis[1] * rel[0])
            rotated = tuple(rel[i] * cos_a + cross[i] * sin_a
                            + axis[i] * _vdot(axis, rel) * (1 - cos_a)
                            for i in range(3))
        else:
            raise ValueError("rotation_type must be axis|axis_angle|euler")
        if p.get("invert"):
            rotated = tuple(-c for c in rotated)
        return tuple(rotated[i] + center[i] for i in range(3))
    if t == "vector_transform":
        v = _as_vector(get("vector"))
        kind = _norm(p.get("vector_type", "point"))
        src = _norm(p.get("convert_from", "world"))
        dst = _norm(p.get("convert_to", "object"))
        if src == dst:
            return v
        origin = _as_vector(ctx.get("object_location", (0, 0, 0)))
        if kind == "point":
            return tuple(v[i] - origin[i] for i in range(3)) \
                if dst == "object" else tuple(v[i] + origin[i]
                                              for i in range(3))
        if kind == "normal":
            return _vnorm(v, "transform normal")
        return v  # vector: translation-free (no rotation data in ctx)
    if t == "material_output":
        surface = get("surface")
        if not surface:
            surface = get("volume")
        if not surface:
            raise ValueError("material_output needs surface or volume "
                             "connected")
        return surface
    if t == "aov_output":
        return _lin(get("color")) if out == "color" else float(get("value"))
    raise ValueError(f"cannot evaluate node type {t!r}")


_EXTRA_NODE_EVAL = {name: _extra_eval for name in _EXTRA_DEFS}


def list_node_types(category=None):
    """All shader node types, optionally one Blender category
    (shader|texture|color|converter|input|vector|output|core)."""
    if category is None:
        return sorted(NODE_TYPES)
    key = _norm(category)
    return sorted(n for n, c in NODE_CATEGORIES.items() if c == key)


def node_catalog():
    """JSON-able catalog: type -> category/inputs/outputs/aliases."""
    return {name: {"category": NODE_CATEGORIES[name],
                   "inputs": {k: v[0] for k, v in NODE_TYPES[name][1].items()},
                   "outputs": dict(NODE_OUTPUTS.get(
                       name, {"out": NODE_TYPES[name][0]})),
                   "aliases": sorted(a for a, target in NODE_ALIASES.items()
                                     if target == name)}
            for name in sorted(NODE_TYPES)}


# More advanced presets (real Principled lobes, not just colours).
_ADVANCED.update({
    "ceramic": dict(base_color="#e8e2d4", roughness=0.18, coat=0.7,
                    coat_roughness=0.06, specular_ior_level=0.6),
    "porcelain": dict(base_color="#f4f6f8", roughness=0.12, coat=0.9,
                      subsurface=0.25, subsurface_color="#ffe9e0"),
    "rubber": dict(base_color="#1c1c1e", roughness=0.92,
                   diffuse_roughness=0.6),
    "plastic_abs": dict(base_color="#d23c2e", roughness=0.35, coat=0.3,
                        coat_roughness=0.2),
    "chrome": dict(base_color="#e8ecef", roughness=0.05, metallic=1.0),
    "aluminum": dict(base_color="#c8ccd0", roughness=0.35, metallic=1.0,
                     anisotropy=0.4),
    "brass": dict(base_color="#c9a227", roughness=0.3, metallic=1.0),
    "bronze": dict(base_color="#a97142", roughness=0.38, metallic=1.0),
    "copper_metal": dict(base_color="#b87333", roughness=0.28, metallic=1.0),
    "rusted_iron": dict(base_color="#7a3b1e", roughness=0.9, metallic=0.2,
                        diffuse_roughness=0.8),
    "concrete": dict(base_color="#9a9a96", roughness=0.95,
                     diffuse_roughness=0.7),
    "asphalt": dict(base_color="#333338", roughness=0.97,
                    diffuse_roughness=0.8),
    "leather": dict(base_color="#6b4226", roughness=0.65, sheen=0.25,
                    sheen_color="#a9744f", coat=0.15),
    "paper": dict(base_color="#f2ead8", roughness=0.9, subsurface=0.15,
                  subsurface_color="#fff2d0"),
    "cork": dict(base_color="#b08954", roughness=0.95,
                 diffuse_roughness=0.9),
    "ice": dict(base_color="#cfe8f2", roughness=0.15, transmission=0.85,
                transmission_roughness=0.25, ior=1.31, coat=0.5),
    "water": dict(base_color="#2e6f8e", roughness=0.05, transmission=0.9,
                  ior=1.333, coat=0.4),
    "honey": dict(base_color="#d98a1f", roughness=0.2, transmission=0.55,
                  subsurface=0.7, subsurface_color="#f2a33c", ior=1.49),
    "milk": dict(base_color="#f6f2ea", roughness=0.4, subsurface=0.9,
                 subsurface_color="#ffffff",
                 subsurface_radius=(0.9, 0.9, 0.9)),
    "leaf": dict(base_color="#3e7d2c", roughness=0.7, subsurface=0.6,
                 subsurface_color="#7ec850", sheen=0.2),
    "bark": dict(base_color="#4a3524", roughness=0.98,
                 diffuse_roughness=0.9),
    "carbon_fiber": dict(base_color="#15171a", roughness=0.35, metallic=0.4,
                         coat=1.0, coat_roughness=0.1, anisotropy=0.7),
    "pearl": dict(base_color="#f0e6da", roughness=0.25, coat=0.8,
                  thin_film=0.6, thin_film_thickness_nm=450.0,
                  subsurface=0.3),
    "opal": dict(base_color="#dfe9e4", roughness=0.3, coat=0.6,
                 thin_film=0.85, thin_film_thickness_nm=600.0,
                 subsurface=0.5, subsurface_color="#bfe3d0"),
})


def easy_graph(preset="brick_wall", **kw):
    """One-call shader graphs (Blender-style chains, compile-ready):
    brick_wall|checker_floor|wood_grain|marble|rust_metal|fabric_weave|
    toon|sky_world|fresnel_glass|carbon.  kw overrides principled inputs."""
    key = _norm(preset)
    g = MaterialNodeGraph(key)
    if key == "brick_wall":
        tex = g.add_node("brick_texture", scale=5.0)
        bump = g.add_node("bump", strength=0.6)
        g.connect(tex, bump, "height", output="fac")
        surf = g.add_node("principled", roughness=0.85, **kw)
        g.connect(tex, surf, "base_color", output="color")
        g.connect(bump, surf, "normal")
    elif key == "checker_floor":
        tex = g.add_node("checker_texture", scale=8.0)
        surf = g.add_node("principled", roughness=0.25, coat=0.6, **kw)
        g.connect(tex, surf, "base_color", output="color")
    elif key == "wood_grain":
        wave = g.add_node("wave", scale=4.0, distortion=2.0, detail=4.0)
        ramp = g.add_node("color_ramp", params={"stops": [
            (0.0, "#6b4226"), (0.5, "#a9744f"), (1.0, "#d9b380")]})
        g.connect(wave, ramp, "fac", output="fac")
        surf = g.add_node("principled", roughness=0.6, **kw)
        g.connect(ramp, surf, "base_color", output="color")
    elif key == "marble":
        noise = g.add_node("noise", scale=3.0, detail=6.0, distortion=1.5)
        ramp = g.add_node("color_ramp", params={"stops": [
            (0.0, "#8a9199"), (0.45, "#e8e6e0"), (0.55, "#f4f2ec"),
            (1.0, "#cfd4d8")]})
        g.connect(noise, ramp, "fac", output="fac")
        surf = g.add_node("principled", roughness=0.2, coat=0.5,
                          subsurface=0.3, **kw)
        g.connect(ramp, surf, "base_color", output="color")
    elif key == "rust_metal":
        noise = g.add_node("noise", scale=6.0, detail=5.0)
        ramp = g.add_node("color_ramp", params={"stops": [
            (0.0, "#5a5e63"), (0.5, "#7a3b1e"), (1.0, "#a85a28")]})
        g.connect(noise, ramp, "fac", output="fac")
        rough = g.add_node("map_range", from_min=0.0, from_max=1.0,
                           to_min=0.35, to_max=0.95)
        g.connect(noise, rough, "value", output="fac")
        surf = g.add_node("principled", metallic=0.6, **kw)
        g.connect(ramp, surf, "base_color", output="color")
        g.connect(rough, surf, "roughness", output="result")
    elif key == "fabric_weave":
        tex = g.add_node("brick_texture", scale=24.0, brick_width=0.5,
                         row_height=0.5, mortar_size=0.05,
                         color1="#7a2e3a", color2="#93384a",
                         mortar="#5e2230")
        bump = g.add_node("bump", strength=0.4)
        g.connect(tex, bump, "height", output="fac")
        surf = g.add_node("principled", roughness=0.9, sheen=0.8, **kw)
        g.connect(tex, surf, "base_color", output="color")
        g.connect(bump, surf, "normal")
    elif key == "toon":
        surf = g.add_node("toon", color="#e07840", size=0.6, smooth=0.05,
                          **{k: v for k, v in kw.items()
                             if k in ("color", "size", "smooth")})
    elif key == "sky_world":
        sky = g.add_node("sky_texture",
                         params={"sun_elevation": kw.pop("sun_elevation", 20)})
        surf = g.add_node("emission_shader", strength=1.0)
        g.connect(sky, surf, "color", output="color")
    elif key == "fresnel_glass":
        glass = g.add_node("glass", ior=1.45, roughness=0.05)
        diffuse = g.add_node("diffuse", color="#cfe0ea", roughness=0.4)
        fr = g.add_node("fresnel", ior=1.45)
        mix = g.add_node("mix_shader")
        g.connect(diffuse, mix, "shader1"); g.connect(glass, mix, "shader2")
        g.connect(fr, mix, "fac")
        surf = mix
    elif key == "carbon":
        tex = g.add_node("checker_texture", scale=16.0, color1="#101216",
                         color2="#23262c")
        surf = g.add_node("principled", roughness=0.3, metallic=0.4,
                          coat=1.0, coat_roughness=0.08, **kw)
        g.connect(tex, surf, "base_color", output="color")
    else:
        raise ValueError(f"unknown easy_graph preset {preset!r}. Available: "
                         "brick_wall, checker_floor, wood_grain, marble, "
                         "rust_metal, fabric_weave, toon, sky_world, "
                         "fresnel_glass, carbon")
    g.set_output(surf)
    g.validate()
    return g


__all__ += [
    "kelvin_to_rgb", "wavelength_to_rgb", "f0_from_ior", "ior_from_f0",
    "roughness_to_alpha", "luminance", "contrast_ratio", "adjust_hsv",
    "color_palette", "validate_pbr", "list_node_types", "node_catalog",
    "easy_graph", "NODE_CATEGORIES", "VECTOR_MATH_OPERATIONS",
    "MAP_RANGE_INTERPOLATIONS",
]


# --------------------------------------------------------------------------
# Wave25: public Layer Weight / Shader-to-RGB / node-group reuse /
# image PBR maps / fog+god-rays / grain reflection.  All wired into the
# render path: node evaluation below delegates to layer_weight() and
# shader_to_rgb(), and the graph builders return MaterialNodeGraph objects
# pathtrace.Material(shader_graph=...) evaluates per hit.
# --------------------------------------------------------------------------

def layer_weight(normal, view, blend=0.5):
    """Blender Layer Weight Facing output: 0 face-on -> 1 at grazing.

    ``blend`` in [0,1] shapes the curve (0.5 = Blender default-ish);
    the Fresnel output is fresnel via _schlick at the same angle --
    use ``facing_ratio`` for the raw cos.  Deterministic, no state."""
    blend = _clamp01(float(blend), "layer_weight blend")
    cos_nv = min(1.0, max(0.0, _vdot(_vnorm(normal, "normal"),
                                     _vnorm(view, "view"))))
    return (1.0 - cos_nv) ** (0.25 + 2.0 * blend)


def facing_ratio(normal, view):
    """Raw |cos(normal, view)| clamped to [0,1] (1 face-on, 0 grazing)."""
    return min(1.0, max(0.0, _vdot(_vnorm(normal, "normal"),
                                   _vnorm(view, "view"))))


def shader_to_rgb(shader, normal=(0, 0, 1), view=(0, 0, 1),
                  light_dir=(0.4, 0.4, 0.8), light_color=(1.0, 1.0, 1.0),
                  tangent=None, context=None):
    """Blender Shader-to-RGB: evaluate a shader to a plain colour.

    ``shader`` may be PrincipledParams, a MaterialNodeGraph (compiled
    with ``context`` merged over normal/view/light), a MaterialSpec,
    or a dict of PrincipledParams fields.  Returns linear RGB clamped
    to [0,1] per channel (Eevee-style display-ready), so it can feed a
    colour ramp / mix exactly as in Blender."""
    if isinstance(shader, MaterialNodeGraph):
        ctx = {"normal": normal, "view": view, "light_dir": light_dir,
               "light_color": light_color}
        if tangent is not None:
            ctx["tangent"] = tangent
        ctx.update(context or {})
        params = shader.evaluate_surface(ctx)
    elif isinstance(shader, MaterialSpec):
        params = PrincipledParams(base_color=shader.color,
                                  roughness=shader.roughness,
                                  metallic=shader.metallic)
    elif isinstance(shader, PrincipledParams):
        params = shader
    elif isinstance(shader, dict):
        params = PrincipledParams.from_dict(shader)
    else:
        raise ValueError(
            "shader_to_rgb needs PrincipledParams, MaterialNodeGraph, "
            f"MaterialSpec or dict, got {type(shader).__name__}")
    rgb = shade_principled(params, normal, view, light_dir,
                           light_color, tangent)
    return tuple(min(1.0, max(0.0, float(c))) for c in rgb)


def make_node_group(name, graph, exposed=None):
    """Build+validate a reusable NodeGroup (Blender node-group reuse).

    ``exposed`` maps public input name -> (inner_node_id, input_name).
    Validation fails loudly on a dangling exposed socket instead of
    silently ignoring the override at render time."""
    if not isinstance(graph, MaterialNodeGraph):
        raise ValueError("make_node_group needs a MaterialNodeGraph")
    group = NodeGroup(str(name), graph, exposed or {})
    for pub, (inner_id, inner_in) in group.exposed.items():
        inner = graph.nodes.get(inner_id)
        if inner is None:
            raise ValueError(
                f"group {name!r}: exposed {pub!r} points at missing "
                f"node {inner_id!r}; nodes: {', '.join(graph.nodes)}")
        if inner_in not in NODE_TYPES[inner.type][1]:
            raise ValueError(
                f"group {name!r}: exposed {pub!r} -> {inner_id}.{inner_in} "
                f"is not an input of {inner.type}; inputs: "
                f"{', '.join(sorted(NODE_TYPES[inner.type][1]))}")
    graph.validate()
    return group


def node_group_reuse_graph(color_a="#b03a2e", color_b="#2e6fb0",
                           roughness_a=0.85, roughness_b=0.15,
                           blend=0.35, name="group_reuse"):
    """One node group, two instances, mixed by Layer Weight.

    Proves reuse: a single ``tinted_surface`` group definition is
    instantiated twice with different exposed colour/roughness and the
    instances are mixed face-on->grazing.  Renderable via
    pathtrace.Material(shader_graph=node_group_reuse_graph())."""
    inner = MaterialNodeGraph("tinted_surface")
    surf = inner.add_node("principled", node_id="surf",
                          base_color=color_a, roughness=roughness_a)
    inner.set_output(surf)
    group = make_node_group("tinted_surface", inner,
                            {"base_color": ("surf", "base_color"),
                             "roughness": ("surf", "roughness")})
    graph = MaterialNodeGraph(name)
    graph.register_group(group)
    a = graph.add_group("tinted_surface", node_id="inst_a",
                        base_color=color_a, roughness=roughness_a)
    b = graph.add_group("tinted_surface", node_id="inst_b",
                        base_color=color_b, roughness=roughness_b)
    lw = graph.add_node("layer_weight", node_id="lw", blend=blend)
    mix = graph.add_node("mix_shader", node_id="mix")
    graph.connect(a, mix, "shader1")
    graph.connect(b, mix, "shader2")
    graph.connect(lw, mix, "fac", output="fac")
    graph.set_output(mix)
    graph.validate()
    return graph


def image_pbr_graph(albedo=None, metallic=None, emission=None,
                    roughness=None, emission_strength=1.0,
                    base_color="#cccccc", metallic_value=0.0,
                    roughness_value=0.5, name="image_pbr"):
    """Image-texture PBR graph: file/procedural textures drive albedo,
    metallic map, roughness map and emission map (the slots pathtrace
    Material has no direct texture fields for).  Each argument is a
    textures.Texture (anything with sample_linear/sample); data maps
    are sampled non-colour so values are not gamma-decoded.  UVs come
    from the hit context (TexCoord UV), so it shades per pixel."""
    graph = MaterialNodeGraph(name)
    coord = graph.add_node("tex_coord", node_id="coord")
    surf = graph.add_node(
        "principled", node_id="surf", base_color=base_color,
        metallic=metallic_value, roughness=roughness_value,
        emission_strength=float(emission_strength) if emission is not None
        else 0.0)
    for tex, socket, space in (
            (albedo, "base_color", "srgb"),
            (metallic, "metallic", "non_color"),
            (roughness, "roughness", "non_color"),
            (emission, "emission", "srgb")):
        if tex is None:
            continue
        node = graph.add_node(
            "image", node_id=f"img_{socket}",
            params={"image": tex, "color_space": space})
        graph.connect(coord, node, "vector", output="uv")
        graph.connect(node, surf, socket, output="color")
    graph.set_output(surf)
    graph.validate()
    return graph


def apply_fog(color, fog_color, density, distance):
    """Exponential fog maths: mix surface colour toward fog colour by
    1-exp(-density*distance).  density=0 or distance=0 is identity;
    large density*distance converges to the fog colour."""
    f = fog_factor(density, distance)
    c = hex_to_rgb(color) if isinstance(color, str) else _v3(color, "color")
    g = (hex_to_rgb(fog_color) if isinstance(fog_color, str)
         else _v3(fog_color, "fog_color"))
    return tuple(c[i] * f + g[i] * (1.0 - f) for i in range(3))


def god_rays_factor(view_dir, light_dir, density=0.05, distance=10.0,
                    anisotropy=0.6):
    """Volumetric shaft (god-ray) strength: Henyey-Greenstein phase
    toward the light times the fog in-scatter fraction over
    ``distance``.  Peaks looking toward the light, ~0 looking away,
    0 with no density -- the maths a volumetric pass integrates."""
    density = _positive(density, "density", allow_zero=True)
    distance = _positive(distance, "distance", allow_zero=True)
    g = float(anisotropy)
    if not math.isfinite(g) or not -0.99 <= g <= 0.99:
        raise ValueError("anisotropy must be in [-0.99, 0.99]")
    if density == 0.0 or distance == 0.0:
        return 0.0
    cos_t = max(-1.0, min(1.0, _vdot(_vnorm(view_dir, "view_dir"),
                                     _vnorm(light_dir, "light_dir"))))
    phase = (1.0 - g * g) / (4.0 * math.pi
                             * (1.0 + g * g - 2.0 * g * cos_t) ** 1.5)
    return phase * (1.0 - fog_factor(density, distance))


# Back-compat / discoverable alias.
volumetric_shaft = god_rays_factor


def grain_reflection(normal, view, light_dir, grain=0.5, roughness=0.4,
                     tangent=(1.0, 0.0, 0.0)):
    """Raster grain reflection: anisotropic micro-grain specular.

    ``grain`` 0 = smooth GGX-ish highlight, 1 = highlight stretched
    hard along the grain tangent (brushed/wood grain).  Returns a
    non-negative scalar; peak when the half-vector aligns with the
    normal, elongated along tangent as grain rises."""
    grain = _clamp01(float(grain), "grain")
    roughness = _clamp01(float(roughness), "roughness")
    n = _vnorm(normal, "normal")
    v, l = _vnorm(view, "view"), _vnorm(light_dir, "light_dir")
    if _vdot(n, l) <= 0.0 or _vdot(n, v) <= 0.0:
        return 0.0
    h = _vnorm(tuple(v[i] + l[i] for i in range(3)), "half vector")
    t_raw = _as_vector(tangent)
    d = _vdot(t_raw, n)
    t = tuple(t_raw[i] - n[i] * d for i in range(3))
    t = _vnorm(t, "tangent") if _vdot(t, t) > 1e-12 else (1.0, 0.0, 0.0)
    b = (n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2],
         n[0] * t[1] - n[1] * t[0])
    # Wider lobe across the grain, tighter along it, as grain -> 1.
    ax = max(0.02, roughness * (1.0 - 0.7 * grain))
    ay = max(0.02, roughness * (1.0 + 1.5 * grain))
    ht, hb, hn = _vdot(h, t), _vdot(h, b), max(1e-6, _vdot(h, n))
    denom = math.pi * ax * ay * (1.0 + (ht / ax) ** 2
                                 + (hb / ay) ** 2) ** 2
    return float(hn / denom) if denom > 0 else 0.0


__all__ += [
    "layer_weight", "facing_ratio", "shader_to_rgb", "make_node_group",
    "node_group_reuse_graph", "image_pbr_graph", "apply_fog",
    "god_rays_factor", "volumetric_shaft", "grain_reflection",
]
