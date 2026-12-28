"""ashen_easy: a very, very easy AI-facing layer over the real Ashen Core API.

One call builds a whole scene; every mistake tells you exactly how to fix it.

    from ashen_easy import make_scene, render_png

    scene, camera = make_scene([
        {"shape": "box",      "size": [2, 2, 1], "color": "terracotta"},
        {"shape": "sphere",   "radius": 0.6, "at": [0, 0, 1], "material": "gold"},
        {"shape": "cylinder", "radius": 0.4, "height": 2, "at": [2.5, 0, 0]},
    ], lighting="sunset", camera="hero")
    render_png((scene, camera), "shot.png")

Or chain it:

    from ashen_easy import EasyScene
    shot = (EasyScene(lighting="morning")
            .box(size=(2, 2, 1), color="sage")
            .sphere(radius=0.6, at=(0, 0, 1), material="glossy", color="red")
            .row({"shape": "column", "height": 3}, count=4, spacing=2)
            .camera("hero", distance=10))
    scene, camera = shot.build()

Conventions (same as Ashen Core): metres, Z-up, ground top at z=0.
``at`` is where the object's *base* sits, for every shape. This module only
wraps/imports ``ashen_core`` -- it copies none of it.
"""
from __future__ import annotations

import difflib
import math
import warnings
import os
import re

__all__ = [
    "EasyError", "DuplicateNameWarning", "EasyScene", "make_scene", "preset_scene", "render_png",
    "make_material", "make_camera", "cheat_sheet",
    "COLORS", "MATERIAL_PRESETS", "LIGHTING_PRESETS", "VIEW_PRESETS", "SHAPES",
    "UNITS", "conventions", "to_metres", "from_metres", "to_degrees",
    "to_radians", "to_seconds", "up_vector", "height_of",
    "y_up_to_z_up", "plain_english_names",
    "ASPECT_RATIOS", "SHOT_SIZES", "CAMERA_MOVES", "EASINGS", "LENSES",
    "aspect_ratio", "resolution_for", "lens_to_fov", "fov_to_lens",
    "ease", "shot_plan", "frame_bounds", "camera_path", "shot_list",
    "thirds_points", "safe_area", "film_help",
]


_UNKNOWN_RE = re.compile(r"[Uu]nknown (\w+(?: \w+)?) '")


def _fix_tail(text):
    """(fix, try_this) mined from an error sentence's own tail.

    Looks for "Did you mean 'x'?", "Fix: ...", "Example: ..." and a
    trailing "Valid ...: a, b, c." list, in that order of usefulness."""
    fix = try_this = ""
    mean = re.search(r"Did you mean '([^']+)'", text)
    if mean:
        try_this = mean.group(1)
        fix = f"use '{mean.group(1)}' instead"
    fix_m = re.search(r"Fix: (.+?)(?:\. Example:|\.$|$)", text)
    if fix_m:
        fix = fix_m.group(1).strip().rstrip(".")
    ex_m = re.search(r"Example: (.+?)\.?$", text)
    if ex_m and not try_this:
        try_this = ex_m.group(1).strip().rstrip(".")
    valid_m = re.search(r"Valid [\w ]*: ([^.]+)\.", text)
    if valid_m and not fix:
        fix = f"use one of: {valid_m.group(1).strip()}"
    if valid_m and not try_this:
        try_this = valid_m.group(1).split(",")[0].strip()
    return fix, try_this


class DuplicateNameWarning(UserWarning):
    """A requested object/collection name was taken; the new one was
    auto-renamed Blender-style (``Cube`` -> ``Cube.001``) instead of
    silently overwriting or shadowing the existing one. Catch it with
    ``warnings.catch_warnings`` / ``simplefilter("error", ...)`` to make
    duplicate names a hard error in your own pipeline."""


def _warn_duplicate(kind, requested, actual):
    warnings.warn(
        f"duplicate {kind} name {requested!r}: already in use, "
        f"renamed to {actual!r} (Blender-style .001 suffix). "
        f"Rename one of them if that was not intended.",
        DuplicateNameWarning, stacklevel=3)
    return actual


def _unique_name(requested, existing):
    if requested not in existing:
        return requested
    i = 1
    while f"{requested}.{i:03d}" in existing:
        i += 1
    return f"{requested}.{i:03d}"


class EasyError(ValueError):
    """A mistake with the fix written into the message.

    Structured fields for agents (all strings): ``code`` (stable id like
    ``"E_UNKNOWN_SHAPE"``), ``what`` (what is wrong), ``where`` (which
    argument/key), ``fix`` (how to fix it) and ``try_this`` (a concrete
    corrected example). ``str(err)`` stays the human sentence; call
    ``err.to_dict()`` for the machine-readable form.
    """

    def __init__(self, message, *, code="E_EASY", what=None, where="",
                 fix="", try_this=""):
        super().__init__(message)
        text = str(message)
        # Structured self-fix contract: EVERY EasyError carries non-empty
        # code/what/where/fix/try_this, even when a raise site only wrote
        # a good human sentence. Missing fields are derived from that
        # sentence (its "Fix:"/"Example:" tail, an "Unknown X" head, a
        # "Did you mean" suggestion) instead of being left blank for the
        # agent to guess at. Explicit fields always win.
        if code == "E_EASY":
            unknown = _UNKNOWN_RE.search(text)
            if unknown:
                code = ("E_UNKNOWN_" + unknown.group(1).upper()
                        .replace(" ", "_"))
            elif "positive" in text:
                code = "E_POSITIVE_VALUE"
            elif "three" in text and "numbers" in text:
                code = "E_VEC3"
        if not where:
            unknown = _UNKNOWN_RE.search(text)
            where = unknown.group(1) if unknown else "spec"
        if not fix or not try_this:
            tail_fix, tail_try = _fix_tail(text)
            fix = fix or tail_fix
            try_this = try_this or tail_try
        self.code = code
        self.what = what or text
        self.where = where
        self.fix = fix or "edit the spec as the message says, then retry"
        self.try_this = try_this or '{"shape": "sphere", "radius": 0.6}'

    def to_dict(self):
        return {"code": self.code, "what": self.what, "where": self.where,
                "fix": self.fix, "try_this": self.try_this,
                "message": str(self)}


# --------------------------------------------------------------------------
# Import the real API. `import ashen_core` also pulls the Renderer (moderngl);
# scene building must not need a GPU stack, so fall back to loading the real
# scene.py / geometry.py files directly (still the real code, never a copy).
# --------------------------------------------------------------------------
def _load_core():
    try:
        from ashen_core.scene import Camera, Material, Mesh, Scene, Sun, Texture
        from ashen_core.geometry import box, cylinder, lathe, prism, ring, triangles
        return dict(Camera=Camera, Material=Material, Mesh=Mesh, Scene=Scene,
                    Sun=Sun, Texture=Texture,
                    box=box, cylinder=cylinder, lathe=lathe, prism=prism, ring=ring,
                    triangles=triangles)
    except Exception:
        pass
    import importlib.util
    import sys
    import types

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if os.environ.get("ASHEN_CORE_SRC"):
        candidates.append(os.environ["ASHEN_CORE_SRC"])
    candidates += [
        os.path.join(here, "..", "..", "Ashen Core", "src", "ashen_core"),
        os.path.join(here, "..", "..", "src", "ashen_core"),
    ]
    for cand in candidates:
        cand = os.path.normpath(cand)
        if os.path.isfile(os.path.join(cand, "scene.py")):
            pkg = types.ModuleType("_ashen_core_real")
            pkg.__path__ = [cand]
            sys.modules.setdefault("_ashen_core_real", pkg)
            mods = {}
            for name in ("scene", "geometry"):
                if f"_ashen_core_real.{name}" in sys.modules:
                    mods[name] = sys.modules[f"_ashen_core_real.{name}"]
                    continue
                spec = importlib.util.spec_from_file_location(
                    f"_ashen_core_real.{name}", os.path.join(cand, name + ".py"))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                mods[name] = mod
            s, g = mods["scene"], mods["geometry"]
            return dict(Camera=s.Camera, Material=s.Material, Mesh=s.Mesh,
                        Scene=s.Scene, Sun=s.Sun, Texture=s.Texture,
                        box=g.box, cylinder=g.cylinder, lathe=g.lathe,
                        prism=g.prism, ring=g.ring, triangles=g.triangles)
    raise EasyError(
        "Could not find the real ashen_core package. Fix one of: "
        "(1) pip install the Ashen Core package, or "
        "(2) set PYTHONPATH to its 'Ashen Core/src' folder, or "
        "(3) set ASHEN_CORE_SRC to the ashen_core folder itself, or "
        "(4) keep this contrib/ashen_easy folder inside the ashen-engine repo.")


_C = _load_core()
Camera, Material, Scene, Sun = _C["Camera"], _C["Material"], _C["Scene"], _C["Sun"]
Mesh, Texture = _C["Mesh"], _C["Texture"]

# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------
COLORS = {
    "red": "#c0392b", "orange": "#e67e22", "terracotta": "#bc552c",
    "gold": "#efb049", "yellow": "#f1c40f", "cream": "#f3e9d2",
    "white": "#f5f5f2", "black": "#1c1c1e", "grey": "#8d9299", "gray": "#8d9299",
    "sage": "#8a9a8b", "green": "#3e7c4f", "teal": "#448380",
    "blue": "#2e5f8a", "sky": "#7fb2d9", "lapis": "#26418f",
    "purple": "#6c4a8a", "pink": "#e5989b", "brown": "#7a4a2b",
    "sand": "#d9c29a", "stone": "#a49a8c", "copper": "#b87333",
    "silver": "#c0c4cc", "charcoal": "#33373d",
}

# name -> Material kwargs (color may be overridden per object)
MATERIAL_PRESETS = {
    "matte":   dict(roughness=0.9, metallic=0.0),
    "plastic": dict(roughness=0.45, metallic=0.0),
    "glossy":  dict(roughness=0.15, metallic=0.0),
    "metal":   dict(roughness=0.3, metallic=0.9),
    "gold":    dict(color="#efb049", roughness=0.25, metallic=0.9),
    "copper":  dict(color="#b87333", roughness=0.35, metallic=0.9),
    "silver":  dict(color="#c0c4cc", roughness=0.2, metallic=0.95),
    "wood":    dict(color="#8a5a33", roughness=0.8, grain=0.6),
    "stone":   dict(color="#a49a8c", roughness=0.95, grain=0.35),
    "clay":    dict(color="#bc552c", roughness=0.85, grain=0.4),
    "mirror":  dict(roughness=0.05, metallic=0.0, reflection=0.9),
}

# name -> sun direction/power/color + scene ambience
LIGHTING_PRESETS = {
    "noon":     dict(direction=(-0.3, -0.3, 1.0), power=2.2, color=(1, 0.97, 0.9),
                     ambient=0.42, fog=0.006, horizon=(0.75, 0.82, 0.85), zenith=(0.2, 0.42, 0.68)),
    "morning":  dict(direction=(-1.0, -0.35, 0.55), power=2.0, color=(1, 0.86, 0.67),
                     ambient=0.39, fog=0.009, horizon=(0.82, 0.78, 0.68), zenith=(0.16, 0.32, 0.52)),
    "sunset":   dict(direction=(-1.0, 0.25, 0.28), power=1.9, color=(1, 0.62, 0.38),
                     ambient=0.3, fog=0.012, horizon=(0.95, 0.62, 0.42), zenith=(0.18, 0.22, 0.42)),
    "overcast": dict(direction=(-0.4, -0.4, 1.0), power=0.9, color=(0.95, 0.97, 1.0),
                     ambient=0.62, fog=0.014, horizon=(0.78, 0.81, 0.82), zenith=(0.45, 0.54, 0.62)),
    "dramatic": dict(direction=(1.0, -0.2, 0.35), power=2.8, color=(1, 0.8, 0.58),
                     ambient=0.16, fog=0.008, horizon=(0.5, 0.48, 0.45), zenith=(0.08, 0.12, 0.22)),
    "studio":   dict(direction=(-0.6, -0.8, 0.9), power=2.0, color=(1, 0.95, 0.88),
                     ambient=0.55, fog=0.0, horizon=(0.88, 0.88, 0.86), zenith=(0.62, 0.68, 0.74)),
}

# name -> eye offset direction (scaled by distance), fov
VIEW_PRESETS = {
    "hero":  dict(offset=(0.62, -1.0, 0.42), fov=40),
    "front": dict(offset=(0.0, -1.0, 0.22), fov=40),
    "side":  dict(offset=(1.0, 0.0, 0.25), fov=40),
    "back":  dict(offset=(0.4, 1.0, 0.4), fov=40),
    "low":   dict(offset=(0.5, -1.0, 0.08), fov=46),
    "top":   dict(offset=(0.25, -0.35, 1.0), fov=42),
    "close": dict(offset=(0.55, -1.0, 0.35), fov=32),
    "wide":  dict(offset=(0.7, -1.0, 0.5), fov=55),
}

SHAPES = ("box", "cube", "cylinder", "cone", "sphere", "ball",
          "torus", "ring", "vase", "column", "prism", "roof", "text")

_ITEM_KEYS = {"shape", "at", "color", "material", "size", "radius", "height",
              "width", "depth", "tube", "rotate", "scale", "shadow", "sides",
              "profile", "name", "texture",
              # text shape (real extruded glyphs, see text3d.py)
              "text", "font", "bevel", "align", "letter_spacing",
              "word_spacing", "line_spacing", "shear", "resolution"}


# --------------------------------------------------------------------------
# Units & conventions -- the one place agents can read them as data.
# Lengths are metres, angles degrees, times seconds, world is Z-up and
# the ground top is z=0 (an item's ``at`` is its base, in metres).
# --------------------------------------------------------------------------
UNITS = {
    "length": "metres",
    "angle": "degrees",
    "time": "seconds",
    "up_axis": "z",
    "ground_z": 0.0,
    "position": "base of the object, [x, y, z] in metres",
    "rotation": "[x, y, z] in degrees",
}

_LENGTH_TO_METRES = {"mm": 0.001, "millimetre": 0.001, "millimetres": 0.001,
                     "cm": 0.01, "centimetre": 0.01, "centimetres": 0.01,
                     "m": 1.0, "metre": 1.0, "metres": 1.0, "meter": 1.0,
                     "meters": 1.0, "km": 1000.0, "kilometre": 1000.0,
                     "kilometres": 1000.0, "in": 0.0254, "inch": 0.0254,
                     "inches": 0.0254, "ft": 0.3048, "foot": 0.3048,
                     "feet": 0.3048}
_TIME_TO_SECONDS = {"ms": 0.001, "millisecond": 0.001, "milliseconds": 0.001,
                    "s": 1.0, "second": 1.0, "seconds": 1.0,
                    "min": 60.0, "minute": 60.0, "minutes": 60.0,
                    "h": 3600.0, "hour": 3600.0, "hours": 3600.0}


def _finite_number(value, what, example):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise EasyError(f"{what} must be a finite number, got {value!r}. "
                        f"Example: {example}.",
                        code="E_BAD_NUMBER", what=f"bad {what}",
                        where=what, fix="pass a finite number",
                        try_this=example)
    return float(value)


def conventions():
    """Units/conventions as a plain dict (a copy; mutating it is safe)."""
    return dict(UNITS)


def to_metres(value, unit="m"):
    """Convert a length to metres: to_metres(250, 'cm') == 2.5."""
    key = str(unit).strip().lower()
    if key not in _LENGTH_TO_METRES:
        raise _unknown("length unit", unit, _LENGTH_TO_METRES)
    return _finite_number(value, "length", "to_metres(2.5, 'm')") \
        * _LENGTH_TO_METRES[key]


def from_metres(value, unit="cm"):
    """Convert metres to another length unit: from_metres(2.5, 'cm') == 250."""
    key = str(unit).strip().lower()
    if key not in _LENGTH_TO_METRES:
        raise _unknown("length unit", unit, _LENGTH_TO_METRES)
    return _finite_number(value, "length in metres", "from_metres(2.5, 'cm')") \
        / _LENGTH_TO_METRES[key]


def to_degrees(value, unit="rad"):
    """Convert an angle to degrees (unit: 'rad', 'deg' or 'turn')."""
    v = _finite_number(value, "angle", "to_degrees(1.57, 'rad')")
    key = str(unit).strip().lower()
    if key in ("deg", "degree", "degrees"):
        return v
    if key in ("rad", "radian", "radians"):
        return math.degrees(v)
    if key in ("turn", "turns", "rev", "revolution", "revolutions"):
        return v * 360.0
    raise _unknown("angle unit", unit, ("deg", "rad", "turn"))


def to_radians(degrees):
    """Convert degrees (the angle unit everywhere here) to radians."""
    return math.radians(_finite_number(degrees, "angle in degrees",
                                       "to_radians(90)"))


def to_seconds(value, unit="s", fps=24.0):
    """Convert a duration to seconds; unit 'frames' needs fps (default 24)."""
    v = _finite_number(value, "duration", "to_seconds(48, 'frames', fps=24)")
    key = str(unit).strip().lower()
    if key in ("frame", "frames", "f"):
        rate = _finite_number(fps, "frames per second", "fps=24")
        if rate <= 0:
            raise EasyError(f"fps must be positive, got {fps!r}. Example: fps=24.",
                            code="E_BAD_FPS", what="bad fps", where="fps",
                            fix="pass a positive frame rate", try_this="fps=24")
        return v / rate
    if key not in _TIME_TO_SECONDS:
        raise _unknown("time unit", unit, tuple(_TIME_TO_SECONDS) + ("frames",))
    return v * _TIME_TO_SECONDS[key]


def up_vector():
    """World up: +Z. Ground top is z=0; bigger z is higher."""
    return (0.0, 0.0, 1.0)


def height_of(point):
    """Height above the ground (z=0) of an [x, y, z] point, in metres."""
    return _vec3(point, "point", "[0, 0, 1.5]")[2]


def y_up_to_z_up(point):
    """Convert a Y-up point (x right, y up, z toward viewer) to Z-up here.

    (x, y, z) -> (x, -z, y): the old up (y) becomes height (z), and the
    old toward-viewer axis becomes -y, so 'forward' stays forward.
    """
    x, y, z = _vec3(point, "Y-up point", "[1, 2, 3]")
    return (x, -z, y)


def plain_english_names():
    """Every plain-English name an agent may use, by category.

    Shapes, colours, materials, lighting and camera views are ordinary
    lowercase words (no codes/abbreviations to memorise); unknown names
    raise a structured EasyError suggesting the closest valid word.
    """
    return {
        "shapes": list(SHAPES),
        "colors": sorted(COLORS),
        "materials": sorted(MATERIAL_PRESETS),
        "lighting": sorted(LIGHTING_PRESETS),
        "cameras": sorted(VIEW_PRESETS),
    }


def _suggest(word, options):
    close = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.5)
    return f" Did you mean '{close[0]}'?" if close else ""


def _unknown(kind, value, options):
    opts = sorted(options)
    close = difflib.get_close_matches(str(value), opts, n=1, cutoff=0.5)
    return EasyError(
        f"Unknown {kind} '{value}'.{_suggest(value, options)} "
        f"Valid {kind}s: {', '.join(opts)}.",
        code="E_UNKNOWN_" + kind.upper().replace(" ", "_"),
        what=f"unknown {kind} {value!r}", where=kind,
        fix=f"use one of: {', '.join(opts)}",
        try_this=close[0] if close else opts[0])


def resolve_color(color):
    """Name ('terracotta') or hex ('#bc552c' / 'bc552c') -> '#rrggbb'."""
    if not isinstance(color, str):
        raise EasyError(f"color must be a name or hex string, got {color!r}. "
                        f"Example: color='red' or color='#c0392b'.",
                        code="E_COLOR", where="color",
                        fix="use a colour name or '#rrggbb' hex",
                        try_this="red")
    key = color.strip().lower()
    if key in COLORS:
        return COLORS[key]
    hexpart = key.removeprefix("#")
    if len(hexpart) == 6 and all(c in "0123456789abcdef" for c in hexpart):
        return "#" + hexpart
    close = difflib.get_close_matches(key, sorted(COLORS), n=1, cutoff=0.5)
    raise EasyError(
        f"Unknown color '{color}'.{_suggest(key, COLORS)} Use a name "
        f"({', '.join(sorted(COLORS))}) or 6-digit hex like '#c0392b'.",
        code="E_UNKNOWN_COLOR", what=f"unknown color {color!r}",
        where="color",
        fix=f"use one of: {', '.join(sorted(COLORS))}, or '#rrggbb'",
        try_this=close[0] if close else "red")


def _core_texture(texture):
    """Easy/core texture -> core Texture, with an easy error otherwise."""
    if texture is None or isinstance(texture, Texture):
        return texture
    to_core = getattr(texture, "to_core", None)
    if callable(to_core):
        try:
            return to_core(Texture)
        except Exception as exc:
            raise EasyError(f"texture rejected ({exc}). Fix: use an albedo "
                            "texture from load_texture()/checker()/brick().") from exc
    raise EasyError(
        f"texture must be from load_texture()/checker()/brick()/noise() or "
        f"ashen_core.Texture, got {type(texture).__name__}. "
        "Example: make_material(texture=checker(squares=8))")


def make_material(material=None, color=None, texture=None, **overrides):
    """Preset name / color name / hex / dict / Material / Texture -> Material.

    make_material("gold"), make_material("glossy", color="red"),
    make_material(color="#123456", roughness=0.2),
    make_material(texture=checker(squares=8))  # white tint = raw image;
    a colour/preset with a texture tints it (colour multiplies texel).
    """
    kwargs = {}
    if hasattr(material, "to_core") and not isinstance(material, Material):
        texture = material if texture is None else texture
        material = None
    if isinstance(material, Material):
        kwargs = dict(color=material.color, roughness=material.roughness,
                      metallic=material.metallic, grain=material.grain,
                      reflection=material.reflection,
                      texture=material.texture)
    elif isinstance(material, dict):
        kwargs = dict(material)
    elif isinstance(material, str):
        key = material.strip().lower()
        if key in MATERIAL_PRESETS:
            kwargs = dict(MATERIAL_PRESETS[key])
        else:  # treat as a color
            kwargs = {"color": resolve_color(material)}
    elif material is not None:
        raise EasyError(f"material must be a preset name, color, dict, Material or Texture, "
                        f"got {material!r}. Presets: {', '.join(sorted(MATERIAL_PRESETS))}.")
    if color is not None:
        kwargs["color"] = resolve_color(color)
    if texture is not None:
        kwargs["texture"] = texture
    kwargs.update(overrides)
    kwargs["texture"] = _core_texture(kwargs.get("texture"))
    kwargs.setdefault("color", "#ffffff" if kwargs["texture"] else "#b8b2a7")
    if isinstance(kwargs["color"], str):
        kwargs["color"] = resolve_color(kwargs["color"])
    bad = set(kwargs) - {"color", "roughness", "metallic", "grain", "reflection", "texture"}
    if bad:
        raise EasyError(f"Unknown material setting(s) {sorted(bad)}. Valid: "
                        "color, roughness, metallic, grain, reflection (each 0..1), texture.")
    for k in ("roughness", "metallic", "grain", "reflection"):
        if k in kwargs and not (isinstance(kwargs[k], (int, float)) and 0 <= kwargs[k] <= 1):
            raise EasyError(f"material {k} must be a number 0..1, got {kwargs[k]!r}. "
                            f"Example: make_material('glossy', {k}=0.2).")
    try:
        return Material(**kwargs)
    except Exception as exc:  # real API rejected it: translate
        raise EasyError(f"Material rejected by Ashen Core ({exc}). Fix: color as "
                        "'#rrggbb' and roughness/metallic/grain/reflection within 0..1.") from exc

def _vec3(value, what, example):
    try:
        items = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise EasyError(f"{what} must be three numbers, got {value!r}. Example: {example}.",
                        code="E_BAD_POSITION", what=f"bad {what}", where=what,
                        fix="pass three finite numbers [x, y, z]",
                        try_this=example) from None
    if len(items) != 3 or not all(math.isfinite(v) for v in items):
        raise EasyError(f"{what} must be three finite numbers, got {value!r}. Example: {example}.",
                        code="E_BAD_POSITION", what=f"bad {what}", where=what,
                        fix="pass three finite numbers [x, y, z]",
                        try_this=example)
    return items


def _positive(value, what, example):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value <= 0:
        raise EasyError(f"{what} must be a positive number, got {value!r}. Example: {example}.",
                        code="E_BAD_SIZE", what=f"bad {what}", where=what,
                        fix="pass a positive number (metres for sizes)",
                        try_this=example)
    return float(value)


def make_camera(view="hero", target=(0, 0, 0.7), distance=9.0, fov=None, eye=None):
    """Named view ('hero', 'front', 'top', ...) -> real Camera."""
    target = _vec3(target, "camera target", "target=(0, 0, 0.7)")
    if eye is not None:
        eye = _vec3(eye, "camera eye", "eye=(4, -7, 3)")
        if eye == target:
            raise EasyError("camera eye and target are the same point. "
                            "Fix: move eye away, e.g. eye=(4, -7, 3), target=(0, 0, 0.7).")
        return Camera.look_at(eye, target, fov or 40)
    if isinstance(view, (list, tuple)):  # explicit eye position
        return make_camera(target=target, fov=fov, eye=view)
    key = str(view).strip().lower()
    if key not in VIEW_PRESETS:
        raise _unknown("camera view", view, VIEW_PRESETS)
    distance = _positive(distance, "camera distance", "distance=9")
    off = VIEW_PRESETS[key]["offset"]
    norm = math.sqrt(sum(v * v for v in off))
    eye = tuple(t + distance * o / norm for t, o in zip(target, off))
    use_fov = fov if fov is not None else VIEW_PRESETS[key]["fov"]
    if not (1 < use_fov < 175):
        raise EasyError(f"fov must be between 1 and 175 degrees, got {use_fov!r}. "
                        "Typical: fov=40 (normal), 55 (wide), 32 (close).")
    return Camera.look_at(eye, target, use_fov)


# --------------------------------------------------------------------------
# Shape factory: returns [(mesh, z_lift, height)] -- composites give several.
# Meshes are cached and reused across placements (real API supports reuse).
# --------------------------------------------------------------------------
_MESH_CACHE = {}


def _cached(key, build):
    if key not in _MESH_CACHE:
        _MESH_CACHE[key] = build()
    return _MESH_CACHE[key]


def _shape_parts(shape, p):
    """p = validated params. Returns list of (mesh, local_z, height)."""
    if shape in ("box", "cube"):
        w, d, h = p["size"]
        return [(_cached((shape, w, d, h), lambda: _C["box"](w, d, h)), 0.0, h)]
    if shape == "cylinder":
        r, h, sides = p["radius"], p["height"], p["sides"]
        return [(_cached((shape, r, h, sides), lambda: _C["cylinder"](r, h, sides)), 0.0, h)]
    if shape == "cone":
        r, h, sides = p["radius"], p["height"], p["sides"]
        mesh = _cached((shape, r, h, sides),
                       lambda: _C["lathe"]([(r, 0.0), (max(r * 0.001, 1e-4), h)], sides))
        return [(mesh, 0.0, h)]
    if shape in ("sphere", "ball"):
        r, sides = p["radius"], max(p["sides"], 12)
        def build():
            rings = 14
            profile = []
            for i in range(rings + 1):
                a = -math.pi / 2 + math.pi * i / rings
                profile.append((max(r * math.cos(a), r * 0.001), r + r * math.sin(a)))
            return _C["lathe"](profile, sides)
        return [(_cached((shape, r, sides), build), 0.0, 2 * r)]
    if shape in ("torus", "ring"):
        r, tube = p["radius"], p["tube"]
        if tube >= r:
            raise EasyError(f"torus tube ({tube}) must be smaller than radius ({r}). "
                            f"Fix: radius={r}, tube={round(r / 3, 3)}.")
        mesh = _cached((shape, r, tube), lambda: _C["ring"](r, tube))
        return [(mesh, tube, 2 * tube)]  # ring is centred; lift so base sits at `at`
    if shape == "vase":
        r, h, sides = p["radius"], p["height"], p["sides"]
        profile = [(0.55 * r, 0.0), (r, 0.25 * h), (0.92 * r, 0.55 * h),
                   (0.45 * r, 0.82 * h), (0.58 * r, h)]
        mesh = _cached((shape, r, h, sides), lambda: _C["lathe"](profile, sides))
        return [(mesh, 0.0, h)]
    if shape == "column":
        r, h, sides = p["radius"], p["height"], p["sides"]
        cap = min(0.18 * h, 0.35)
        base = _cached(("box", 2.6 * r, 2.6 * r, cap), lambda: _C["box"](2.6 * r, 2.6 * r, cap))
        shaft_h = h - 2 * cap
        if shaft_h <= 0:
            raise EasyError(f"column height {h} is too short for its caps. Fix: height>=1.")
        shaft = _cached(("cylinder", r, shaft_h, sides),
                        lambda: _C["cylinder"](r, shaft_h, sides))
        return [(base, 0.0, cap), (shaft, cap, shaft_h), (base, h - cap, cap)]
    if shape in ("prism", "roof"):
        w, d, h = p["size"]
        profile = p.get("profile") or [(-w / 2, 0.0), (w / 2, 0.0), (0.0, h)]
        try:
            mesh = _C["prism"]([tuple(pt) for pt in profile], d)
        except Exception as exc:
            raise EasyError(
                f"prism rejected by Ashen Core ({exc}). Fix: profile must be a convex, "
                "counter-clockwise list of (x, z) points, e.g. "
                "profile=[(-1,0),(1,0),(0,1)], and depth positive.") from exc
        top = max(pt[1] for pt in profile)
        return [(mesh, 0.0, float(top))]
    if shape == "text":
        key = ("text", p["text"], p["size_em"], p["depth"], p["font"],
               p["bevel"], p["align"], p["letter_spacing"],
               p["word_spacing"], p["line_spacing"], p["shear"],
               p["resolution"])
        def build():
            try:
                from .text3d import text_object
            except ImportError:                      # run as loose module
                from text3d import text_object
            obj = text_object(p["text"], size=p["size_em"], depth=p["depth"],
                              font=p["font"], bevel=p["bevel"],
                              align=p["align"],
                              letter_spacing=p["letter_spacing"],
                              word_spacing=p["word_spacing"],
                              line_spacing=p["line_spacing"],
                              shear=p["shear"], resolution=p["resolution"])
            mesh = _C["triangles"](list(obj.mesh.vertices),
                                   list(obj.mesh.faces),
                                   list(obj.mesh.uvs) or None)
            (_x0, _y0, z0), (_x1, _y1, z1) = obj.bounds()
            return mesh, -z0, z1 - z0                # base sits at `at`
        mesh, lift, height = _cached(key, build)
        return [(mesh, lift, height)]
    raise _unknown("shape", shape, SHAPES)


def _validate_item(spec):
    if not isinstance(spec, dict):
        raise EasyError(f"Each item must be a dict, got {spec!r}. Example: "
                        '{"shape": "box", "size": [1, 1, 2], "color": "red", "at": [0, 0, 0]}.')
    bad = set(spec) - _ITEM_KEYS
    if bad:
        hints = "".join(_suggest(k, _ITEM_KEYS) for k in sorted(bad))
        raise EasyError(f"Unknown item key(s) {sorted(bad)}.{hints} "
                        f"Valid keys: {', '.join(sorted(_ITEM_KEYS))}.")
    shape = str(spec.get("shape", "box")).strip().lower()
    if shape not in SHAPES:
        raise _unknown("shape", spec.get("shape"), SHAPES)
    size = spec.get("size")
    if size is None:
        size = (spec.get("width", 1.0), spec.get("depth", 1.0), spec.get("height", 1.0))
    elif isinstance(size, (int, float)):
        size = (float(size),) * 3
    else:
        size = _vec3(size, f"{shape} size", "size=[1, 1, 2]  # width, depth, height")
    size = tuple(_positive(v, f"{shape} size", "size=[1, 1, 2]") for v in size)
    radius = spec.get("radius", size[0] / 2 if shape in ("sphere", "ball") else 0.5)
    height = spec.get("height", size[2])
    sides = spec.get("sides", 48)
    if not isinstance(sides, int) or sides < 3:
        raise EasyError(f"sides must be an integer >= 3, got {sides!r}. Example: sides=24.")
    if shape == "text":
        text = spec.get("text")
        if not isinstance(text, str) or not text.strip():
            raise EasyError("text shape needs text='ASHEN'. Example: "
                            "{'shape': 'text', 'text': 'ASHEN', 'size': 1.4, "
                            "'depth': 0.35, 'color': 'gold', 'at': [0, 0, 1]}.")
        size_em = spec.get("size") if isinstance(spec.get("size"), (int, float)) \
            else spec.get("height", 1.0)
        return shape, {
            "size": size, "radius": radius, "height": height,
            "tube": 0.18, "sides": sides, "profile": None,
            "text": text,
            "size_em": _positive(size_em, "text size",
                                 "size=1.4  # em height, cap ~0.7x"),
            "depth": _positive(spec.get("depth", 0.2), "text depth",
                               "depth=0.35"),
            "font": spec.get("font"),
            "bevel": float(spec.get("bevel", 0.0)),
            "align": spec.get("align", "center"),
            "letter_spacing": float(spec.get("letter_spacing", 0.0)),
            "word_spacing": float(spec.get("word_spacing", 0.0)),
            "line_spacing": float(spec.get("line_spacing", 1.0)),
            "shear": float(spec.get("shear", 0.0)),
            "resolution": float(spec.get("resolution", 36)),
        }
    return shape, {
        "size": size,
        "radius": _positive(radius, f"{shape} radius", "radius=0.5"),
        "height": _positive(height, f"{shape} height", "height=2"),
        "tube": _positive(spec.get("tube", 0.18), "torus tube", "tube=0.18"),
        "sides": sides,
        "profile": spec.get("profile"),
    }


_GROUND_AUTO = object()  # sentinel: caller did not mention ground at all


class EasyScene:
    """Chainable builder. Nothing renders until you call build()/render_png.

    A ground plane (top at z=0) is AUTO-ADDED by default so objects sit
    on something and catch shadows: ``EasyScene()`` / ``make_scene([...])``
    already have one (``describe()["ground_auto_added"]`` is True, and the
    built core Scene carries ``scene.ground_auto_added``). Pass
    ``ground=None`` for no ground, or ``ground="sand"`` to choose it
    yourself (then it is explicit, not auto-added).
    """

    def __init__(self, lighting="noon", ground=_GROUND_AUTO, ground_size=24.0,
                 camera="hero", target=(0, 0, 0.7), distance=9.0, fov=None):
        self._lighting = "noon"
        self._sun_override = None
        self._ground = None
        self._shadow_catcher_ground = False
        self._items = []          # (mesh, material, pos, rotate, scale, shadow)
        self._labels = []
        self._specs = []
        self._part_counts = []    # mesh parts per label (column = 3, ...)
        self._film = {}
        self._ground_auto_added = ground is _GROUND_AUTO
        if self._ground_auto_added:
            ground = "sage"
        self._ground_spec = ground
        self.sun(lighting)
        if ground is not None:
            auto = self._ground_auto_added
            self.ground(ground, ground_size)
            # ground() is also the manual toggle (it clears the flag);
            # restore it: at construction the ground was auto-added.
            self._ground_auto_added = auto
        self._camera = dict(view=camera, target=target, distance=distance, fov=fov)

    # -- environment -------------------------------------------------------
    def sun(self, preset="noon", direction=None, power=None):
        """Lighting preset name, or sun(direction=(-1,-0.4,0.7), power=2)."""
        if direction is not None:
            direction = _vec3(direction, "sun direction", "direction=(-1, -0.4, 0.7)")
            if direction == (0.0, 0.0, 0.0):
                raise EasyError("sun direction cannot be (0,0,0). It points from the "
                                "scene toward the sun, e.g. direction=(-1, -0.4, 0.7).")
            self._sun_override = Sun(direction, power if power is not None else 2.0)
            self._lighting = "custom"
            return self
        key = str(preset).strip().lower()
        if key not in LIGHTING_PRESETS:
            raise _unknown("lighting preset", preset, LIGHTING_PRESETS)
        self._lighting, self._sun_override = key, None
        if power is not None:
            p = LIGHTING_PRESETS[key]
            self._sun_override = Sun(p["direction"], power, p["color"])
        return self

    lighting = sun  # alias: .lighting("sunset") reads naturally too

    def ground(self, color="sage", size=24.0, material="matte", texture=None,
               shadow_catcher=False):
        """Flat ground whose top is z=0. ground(None) removes it.

        ``ground="shadow_catcher"`` (or ``shadow_catcher=True``) makes it
        a Blender-style shadow-catcher ground: passes.render_passes()
        then defaults its shadow_catcher pass to this ground (object 0),
        transparent except where objects shadow it, ready to composite
        over a background photo/plate.
        """
        if color is None:
            self._ground = None
            self._shadow_catcher_ground = False
            self._ground_auto_added = False
            return self
        if isinstance(color, str) and color.strip().lower() in (
                "shadow_catcher", "shadow catcher", "catcher"):
            shadow_catcher, color = True, "white"
        size = _positive(size, "ground size", "ground_size=24")
        self._ground_spec = color if isinstance(color,str) else None
        self._ground_size = size
        self._ground = (make_material(material, color=color, texture=texture), size)
        self._shadow_catcher_ground = bool(shadow_catcher)
        self._ground_auto_added = False  # caller chose/toggled it explicitly
        return self

    @property
    def ground_auto_added(self):
        """True when the ground came from the default (auto-added), not
        from an explicit ground=... / .ground(...) call."""
        return bool(getattr(self, "_ground_auto_added", False)) and \
            self._ground is not None

    @property
    def has_ground(self):
        """True while the ground plane is switched on."""
        return self._ground is not None

    def ground_plane(self, enabled=True, color="sage", size=24.0):
        """Toggle the ground plane: ground_plane(False) removes it,
        ground_plane(True, color='sand', size=30) adds it back (top z=0)."""
        if not isinstance(enabled, bool):
            raise EasyError(f"ground_plane enabled must be True or False, "
                            f"got {enabled!r}. Example: ground_plane(False).",
                            code="E_BAD_TOGGLE", what="bad ground toggle",
                            where="ground_plane", fix="pass True or False",
                            try_this="ground_plane(False)")
        if not enabled:
            return self.ground(None)
        return self.ground(color, size)

    def camera(self, view="hero", target=None, distance=None, fov=None, eye=None):
        if eye is not None:
            self._camera = dict(view="custom", target=target or (0, 0, 0.7),
                                distance=distance or 9.0, fov=fov, eye=eye)
        else:
            if isinstance(view, str) and view.strip().lower() not in VIEW_PRESETS:
                raise _unknown("camera view", view, VIEW_PRESETS)
            self._camera.update(view=view)
            if target is not None:
                self._camera["target"] = target
            if distance is not None:
                self._camera["distance"] = distance
            if fov is not None:
                self._camera["fov"] = fov
            self._camera.pop("eye", None)
        return self

    # -- objects -----------------------------------------------------------
    def add(self, shape="box", at=(0, 0, 0), color=None, material=None,
            rotate=(0, 0, 0), scale=1.0, shadow=True, name=None,
            texture=None, **params):
        """Add one object. Returns its height (handy for stacking)."""
        spec = dict(params, shape=shape)
        shape, p = _validate_item(spec)
        at = _vec3(at, f"{shape} position 'at'", "at=(0, 0, 0)  # x, y, z of the base")
        rotate = _vec3(rotate, "rotate", "rotate=(0, 0, 45)  # degrees about x, y, z")
        if isinstance(scale, (list, tuple)):
            scale = tuple(_positive(v, "scale", "scale=2 or scale=(1,1,2)")
                          for v in _vec3(scale, "scale", "scale=(1, 1, 2)"))
        else:
            scale = _positive(scale, "scale", "scale=2")
        mat = make_material(material, color=color, texture=texture)
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise EasyError(f"object name must be a non-empty string, "
                                f"got {name!r}. Example: name='Hero'.",
                                code="E_BAD_NAME", what="bad object name",
                                where="name", fix="pass e.g. name='Hero'",
                                try_this="name='Hero'")
            name = name.strip()
            unique = _unique_name(name, self._labels)
            if unique != name:
                _warn_duplicate("object", name, unique)
                name = unique
        total_h = 0.0
        parts = _shape_parts(shape, p)
        for mesh, z_lift, h in parts:
            pos = (at[0], at[1], at[2] + z_lift * (scale if not isinstance(scale, tuple) else scale[2]))
            self._items.append((mesh, mat, pos, rotate, scale, bool(shadow)))
            total_h = max(total_h, (z_lift + h))
        self._labels.append(name or shape)
        if not hasattr(self, "_part_counts"):
            self._part_counts = [1] * (len(self._labels) - 1)
        self._part_counts.append(len(parts))
        rec = dict(params, shape=shape, at=list(at), rotate=list(rotate),
                   scale=list(scale) if isinstance(scale, tuple) else scale,
                   shadow=bool(shadow))
        if color is not None: rec["color"] = color
        if material is not None and isinstance(material, (str, dict)): rec["material"] = material
        if name: rec["name"] = name
        if isinstance(texture, str): rec["texture"] = texture
        self._specs.append(rec)
        return total_h * (scale if not isinstance(scale, tuple) else scale[2])

    def add_item(self, spec):
        """Add one dict spec, as in make_scene([...]). Returns its height."""
        shape, _ = _validate_item(spec)  # validate first for a clean error
        kw = {k: v for k, v in spec.items() if k != "shape"}
        return self.add(shape, **kw)

    @property
    def names(self):
        """Object labels in add order (explicit name= or the shape name)."""
        return list(self._labels)

    def _index_of(self, name, verb):
        if name not in self._labels:
            raise EasyError(
                f"cannot {verb} {name!r}: no object with that name. "
                f"Objects: {self._labels or 'none yet'}.",
                code="E_NO_OBJECT", what=f"no object named {name!r}",
                where="name", fix="use a name from scene.names",
                try_this=f"scene.{verb}({(self._labels or ['Hero'])[0]!r})")
        return self._labels.index(name)

    def _part_span(self, index):
        counts = getattr(self, "_part_counts", None)
        if not counts or len(counts) != len(self._labels):
            return index, index + 1  # legacy/hand-built: one part each
        start = sum(counts[:index])
        return start, start + counts[index]

    def delete(self, name):
        """Remove the named object (all its mesh parts). Returns self.

        The auto-added ground is not an object here: use ground(None).
        """
        index = self._index_of(name, "delete")
        start, end = self._part_span(index)
        del self._items[start:end]
        del self._labels[index]
        del self._specs[index]
        if getattr(self, "_part_counts", None) and \
                len(self._part_counts) == len(self._labels) + 1:
            del self._part_counts[index]
        return self

    def duplicate(self, name, new_name=None, at_offset=(2, 0, 0)):
        """Copy the named object (all parts), shifted by at_offset.

        Without new_name the copy is auto-named ``Name.001`` (no warning:
        that is what you asked for). An explicit new_name that is taken
        warns DuplicateNameWarning and auto-renames instead of
        overwriting. Returns the copy's actual name.
        """
        index = self._index_of(name, "duplicate")
        offset = _vec3(at_offset, "at_offset", "at_offset=(2, 0, 0)")
        if new_name is None:
            actual = _unique_name(name, self._labels)
        else:
            if not isinstance(new_name, str) or not new_name.strip():
                raise EasyError(f"new_name must be a non-empty string, "
                                f"got {new_name!r}. Example: new_name='Hero2'.",
                                code="E_BAD_NAME", what="bad object name",
                                where="new_name", fix="pass e.g. new_name='Hero2'",
                                try_this="new_name='Hero2'")
            new_name = new_name.strip()
            actual = _unique_name(new_name, self._labels)
            if actual != new_name:
                _warn_duplicate("object", new_name, actual)
        start, end = self._part_span(index)
        for mesh, mat, pos, rotate, scale, shadow in self._items[start:end]:
            self._items.append((mesh, mat,
                                tuple(pos[i] + offset[i] for i in range(3)),
                                rotate, scale, shadow))
        self._labels.append(actual)
        if getattr(self, "_part_counts", None) and \
                len(self._part_counts) == len(self._labels) - 1:
            self._part_counts.append(end - start)
        rec = dict(self._specs[index])
        rec["name"] = actual
        if "at" in rec:
            rec["at"] = [rec["at"][i] + offset[i] for i in range(3)]
        self._specs.append(rec)
        return actual

    # Named shortcuts: .box(...), .sphere(...), ...
    def box(self, **kw): return self._chain("box", kw)
    def cube(self, **kw): return self._chain("cube", kw)
    def cylinder(self, **kw): return self._chain("cylinder", kw)
    def cone(self, **kw): return self._chain("cone", kw)
    def sphere(self, **kw): return self._chain("sphere", kw)
    def ball(self, **kw): return self._chain("ball", kw)
    def torus(self, **kw): return self._chain("torus", kw)
    def ring(self, **kw): return self._chain("ring", kw)
    def vase(self, **kw): return self._chain("vase", kw)
    def column(self, **kw): return self._chain("column", kw)
    def prism(self, **kw): return self._chain("prism", kw)
    def roof(self, **kw): return self._chain("roof", kw)
    def text(self, text, **kw): return self._chain("text", dict(kw, text=text))

    def _chain(self, shape, kw):
        self.add(shape, **kw)
        return self

    # -- arrangements ------------------------------------------------------
    def stack(self, specs, at=(0, 0, 0)):
        """Place dict specs on top of each other -- no floating, no maths."""
        x, y, z = _vec3(at, "stack position", "at=(0, 0, 0)")
        for spec in specs:
            spec = dict(spec)
            spec["at"] = (x, y, z)
            z += self.add_item(spec)
        return self

    def row(self, spec, count=3, spacing=2.0, at=(0, 0, 0), axis="x"):
        """Repeat one spec in a line, centred on `at`."""
        count = self._count(count, "row")
        if axis not in ("x", "y"):
            raise EasyError(f"row axis must be 'x' or 'y', got {axis!r}.")
        x, y, z = _vec3(at, "row position", "at=(0, 0, 0)")
        for i in range(count):
            off = (i - (count - 1) / 2) * spacing
            item = dict(spec, at=(x + off, y, z) if axis == "x" else (x, y + off, z))
            self.add_item(item)
        return self

    def grid(self, spec, rows=3, cols=3, spacing=2.0, at=(0, 0, 0)):
        x, y, z = _vec3(at, "grid position", "at=(0, 0, 0)")
        for r in range(self._count(rows, "grid rows")):
            for c in range(self._count(cols, "grid cols")):
                self.add_item(dict(spec, at=(x + (c - (cols - 1) / 2) * spacing,
                                             y + (r - (rows - 1) / 2) * spacing, z)))
        return self

    def circle(self, spec, count=8, radius=3.0, at=(0, 0, 0), face_center=True):
        radius = _positive(radius, "circle radius", "radius=3")
        x, y, z = _vec3(at, "circle centre", "at=(0, 0, 0)")
        for i in range(self._count(count, "circle")):
            a = math.tau * i / count
            item = dict(spec, at=(x + radius * math.cos(a), y + radius * math.sin(a), z))
            if face_center and "rotate" not in item:
                item["rotate"] = (0, 0, math.degrees(a) + 90)
            self.add_item(item)
        return self

    @staticmethod
    def _count(value, what):
        if not isinstance(value, int) or value < 1:
            raise EasyError(f"{what} count must be a whole number >= 1, got {value!r}. "
                            "Example: count=4.")
        return value

    # -- output ------------------------------------------------------------
    def __len__(self):
        return len(self._labels)

    def describe(self):
        """Plain dict summary -- verify a scene without rendering it."""
        return {
            "objects": len(self._labels),
            "labels": list(self._labels),
            "ground": self._ground is not None,
            "ground_auto_added": self.ground_auto_added,
            "shadow_catcher_ground": self._shadow_catcher_ground,
            "lighting": self._lighting,
            "camera": self._camera.get("view", "custom"),
            "mesh_parts": len(self._items) + (1 if self._ground else 0),
            "film": dict(self._film), "bounds": self.bounds(),
        }


    # -- film: say the shot, not the maths --------------------------------
    def shot(self, size="medium", subject_height=1.8, subject_width=None,
             aspect="16:9", lens_mm=None, at=(0, 0, 0), view=None):
        """Frame by film words: .shot('close_up', subject_height=1.8).

        Sets camera distance/target/fov so the subject fills the right
        part of frame. Returns self (chainable); plan in describe()['film'].
        """
        plan = shot_plan(size, subject_height=subject_height,
                         subject_width=subject_width, aspect=aspect,
                         lens_mm=lens_mm, at=at, view=view)
        self._film.update(plan)
        self.camera(plan["view"], target=tuple(plan["target"]),
                    distance=plan["distance"], fov=plan["fov"])
        return self

    def film(self, move="push", seconds=4.0, fps=24, aspect="16:9",
             easing="ease_in_out", **kw):
        """Attach a camera-move plan: .film('orbit', seconds=6, fps=24).

        Pure plan (no render): frames/eye/target per frame are in
        describe()['film']['path']; golden.make_video(spec, move=...)
        accepts the same move names.
        """
        if move not in CAMERA_MOVES:
            raise _unknown("camera move", move, CAMERA_MOVES)
        cam = make_camera(view=self._camera.get("view", "hero"),
                          target=self._camera.get("target", (0, 0, 0.7)),
                          distance=self._camera.get("distance", 9.0),
                          fov=self._camera.get("fov"),
                          eye=self._camera.get("eye"))
        path = camera_path(move, eye=tuple(cam.eye),
                           target=tuple(cam.target), seconds=seconds,
                           fps=fps, easing=easing,
                           fov=getattr(cam, "fov", 40) or 40, **kw)
        w, h = resolution_for(aspect, height=720)
        self._film.update(move=move, seconds=float(seconds), fps=fps,
                          aspect=str(aspect), width=w, height=h,
                          frames=len(path), path=path)
        return self

    def lens(self, mm=35):
        """Set lens by millimetres: .lens(24) wide, .lens(85) portrait."""
        self._camera["fov"] = lens_to_fov(mm)
        self._film["lens_mm"] = float(mm)
        return self

    def look_at(self, target=(0, 0, 0.7)):
        self._camera["target"] = _vec3(target, "look_at target",
                                       "look_at((0, 0, 1))")
        return self

    def frame(self, bounds=None, aspect="16:9", lens_mm=35, margin=0.12,
              view="hero"):
        """Fit camera to bounds (default: everything added so far)."""
        plan = frame_bounds(bounds or self.bounds(), aspect=aspect,
                            lens_mm=lens_mm, margin=margin, view=view)
        self._film.update(plan)
        self.camera(view, target=tuple(plan["target"]),
                    distance=plan["distance"], fov=plan["fov"])
        return self

    def bounds(self):
        """Approx {min,max,center,size} of added items (ignores rotate)."""
        if not self._specs:
            return None
        lo = [1e18] * 3; hi = [-1e18] * 3
        for spec in self._specs:
            hx, hy, h = _item_extent(spec)
            at = spec.get("at", [0, 0, 0])
            for i, half in enumerate((hx, hy, 0.0)):
                lo[i] = min(lo[i], at[i] - half); hi[i] = max(hi[i], at[i] + half)
            hi[2] = max(hi[2], at[2] + h)
        return {"min": lo, "max": hi,
                "center": [(lo[i] + hi[i]) / 2 for i in range(3)],
                "size": [hi[i] - lo[i] for i in range(3)]}

    def spec(self):
        """JSON-able spec dict for golden check/preview/make_scene."""
        out = {"lighting": self._lighting, "items": [dict(s) for s in self._specs],
               "camera": {"view": self._camera.get("view", "hero"),
                          "target": list(self._camera.get("target", (0, 0, 0.7))),
                          "distance": self._camera.get("distance", 9.0)}}
        if self._camera.get("fov"): out["camera"]["fov"] = self._camera["fov"]
        if self._camera.get("eye"): out["camera"]["eye"] = list(self._camera["eye"])
        if self._ground is None: out["ground"] = None
        elif getattr(self,"_ground_spec",None): out["ground"]=self._ground_spec; out["ground_size"]=getattr(self,"_ground_size",24.0)
        if self._film:
            out["film"] = {k: v for k, v in self._film.items() if k != "path"}
        return out

    # -- arrangements film sets actually need ------------------------------
    def arc(self, spec, count=5, radius=4.0, at=(0, 0, 0), start=-60,
            end=60, face_center=True):
        """Items along an arc (colonnade / crowd / trees), degrees."""
        x, y, z = _vec3(at, "arc centre", "at=(0, 0, 0)")
        n = self._count(count, "arc")
        for i in range(n):
            a = math.radians(start + (end - start) * (i / max(1, n - 1)))
            item = dict(spec, at=(x + radius * math.sin(a),
                                  y + radius * math.cos(a), z))
            if face_center and "rotate" not in item:
                item["rotate"] = (0, 0, -math.degrees(a))
            self.add_item(item)
        return self

    def line_between(self, spec, start=(0, 0, 0), end=(6, 0, 0), count=5):
        """Evenly spaced items from start to end (fence, lamps, route)."""
        a = _vec3(start, "line start", "start=(-3, 0, 0)")
        b = _vec3(end, "line end", "end=(3, 0, 0)")
        n = self._count(count, "line_between")
        for i in range(n):
            t = i / max(1, n - 1)
            self.add_item(dict(spec, at=tuple(a[j] + (b[j] - a[j]) * t
                                              for j in range(3))))
        return self

    def scatter(self, spec, count=20, area=(10, 6), at=(0, 0, 0), seed=1,
                avoid_radius=1.5, scale_jitter=0.0):
        """Deterministic scatter (same seed = same set, every render)."""
        import random as _random
        rng = _random.Random(seed)
        x, y, z = _vec3(at, "scatter centre", "at=(0, 0, 0)")
        placed, tries = 0, 0
        while placed < self._count(count, "scatter") and tries < count * 50:
            tries += 1
            px = x + rng.uniform(-area[0] / 2, area[0] / 2)
            py = y + rng.uniform(-area[1] / 2, area[1] / 2)
            if math.hypot(px - x, py - y) < avoid_radius:
                continue
            item = dict(spec, at=(px, py, z))
            if scale_jitter:
                item["scale"] = max(0.1, 1 + rng.uniform(-scale_jitter, scale_jitter))
            if "rotate" not in item:
                item["rotate"] = (0, 0, rng.uniform(0, 360))
            self.add_item(item); placed += 1
        return self

    def stairs(self, count=6, width=2.0, rise=0.25, run=0.4, at=(0, 0, 0),
               color="stone", material=None):
        """Solid staircase climbing toward +Y."""
        x, y, z = _vec3(at, "stairs base", "at=(0, 0, 0)")
        for i in range(self._count(count, "stairs")):
            self.add_item({"shape": "box", "size": [width, run, rise * (i + 1)],
                           "at": (x, y + run * i, z), "color": color,
                           **({"material": material} if material else {})})
        return self

    def wall(self, length=8.0, height=3.0, thickness=0.3, at=(0, 0, 0),
             color="cream", material=None, rotate_z=0):
        """Backdrop wall centred at `at` (base z), facing the camera."""
        x, y, z = _vec3(at, "wall base", "at=(0, 3, 0)")
        self.add_item({"shape": "box", "size": [length, thickness, height],
                       "at": (x, y, z), "color": color,
                       "rotate": (0, 0, rotate_z),
                       **({"material": material} if material else {})})
        return self

    def build(self):
        """-> (real ashen_core Scene, real Camera), ready for Renderer."""
        preset = LIGHTING_PRESETS.get(self._lighting, LIGHTING_PRESETS["noon"])
        sun = self._sun_override or Sun(preset["direction"], preset["power"], preset["color"])
        scene = Scene(sun=sun, ambient=preset["ambient"], fog=preset["fog"],
                      horizon=preset["horizon"], zenith=preset["zenith"])
        scene.shadow_catcher_ground = self._shadow_catcher_ground
        scene.ground_auto_added = self.ground_auto_added
        if self._ground:
            mat, size = self._ground
            ground_mesh = _cached(("box", size, size, 0.2),
                                  lambda: _C["box"](size, size, 0.2))
            scene.add(ground_mesh, mat, (0, 0, -0.2), casts_shadow=False)
        for mesh, mat, pos, rotate, scale, shadow in self._items:
            try:
                scene.add(mesh, mat, pos, rotate, scale, casts_shadow=shadow)
            except Exception as exc:
                raise EasyError(f"Ashen Core rejected an object ({exc}). Check its "
                                "at/rotate/scale are finite numbers and scale > 0.") from exc
        cam = make_camera(view=self._camera.get("view", "hero"),
                          target=self._camera.get("target", (0, 0, 0.7)),
                          distance=self._camera.get("distance", 9.0),
                          fov=self._camera.get("fov"),
                          eye=self._camera.get("eye"))
        return scene, cam


def make_scene(items=None, **scene_kwargs):
    """THE one call: list of dicts in, (Scene, Camera) out.

    make_scene([{"shape": "sphere", "radius": 1, "color": "red"}],
               lighting="sunset", camera="hero", ground="sand")
    Scene kwargs: lighting, ground, ground_size, camera, target, distance, fov.
    """
    valid = {"lighting", "ground", "ground_size", "camera", "target", "distance", "fov"}
    bad = set(scene_kwargs) - valid
    if bad:
        hints = "".join(_suggest(k, valid) for k in sorted(bad))
        raise EasyError(f"Unknown make_scene option(s) {sorted(bad)}.{hints} "
                        f"Valid options: {', '.join(sorted(valid))}.")
    builder = EasyScene(**scene_kwargs)
    for spec in items or []:
        builder.add_item(spec)
    return builder.build()


def preset_scene(name="studio"):
    """Ready-made scenes: 'studio', 'sunset', 'colonnade', 'product'."""
    key = str(name).strip().lower()
    if key == "studio":
        return (EasyScene(lighting="studio", ground="cream")
                .box(size=(2.4, 2.4, 0.5), color="stone")
                .sphere(radius=0.85, at=(0, 0, 0.5), material="glossy", color="teal")
                .camera("hero", distance=8)).build()
    if key == "sunset":
        return (EasyScene(lighting="sunset", ground="sand")
                .stack([{"shape": "cylinder", "radius": 1, "height": 1.25,
                         "material": "clay", "color": "terracotta"},
                        {"shape": "cylinder", "radius": 1.04, "height": 0.09,
                         "material": "gold"}])
                .vase(radius=0.5, height=1.4, at=(2.4, 0.6, 0), color="lapis")
                .camera("low", distance=9)).build()
    if key == "colonnade":
        return (EasyScene(lighting="morning", ground="stone")
                .row({"shape": "column", "radius": 0.32, "height": 3.4,
                      "material": "stone"}, count=5, spacing=1.9, at=(0, 1.6, 0))
                .box(size=(9.6, 1.1, 0.45), at=(0, 1.6, 3.4), material="stone")
                .camera("hero", target=(0, 0.8, 1.4), distance=13)).build()
    if key == "product":
        return (EasyScene(lighting="studio", ground="white")
                .cylinder(radius=1.1, height=0.25, color="charcoal")
                .torus(radius=0.7, tube=0.22, at=(0, 0, 0.25), material="copper")
                .camera("close", target=(0, 0, 0.6), distance=6)).build()
    raise _unknown("scene preset", name, ("studio", "sunset", "colonnade", "product"))


def render_png(scene_and_camera, path, width=1280, height=720):
    """Render (Scene, Camera) -- or an EasyScene -- to a PNG. Needs moderngl."""
    if isinstance(scene_and_camera, EasyScene):
        scene_and_camera = scene_and_camera.build()
    try:
        scene, camera = scene_and_camera
    except (TypeError, ValueError):
        raise EasyError("render_png needs (scene, camera) from make_scene()/build(), "
                        "or an EasyScene. Example: render_png(make_scene([...]), 'shot.png').") from None
    if not str(path).lower().endswith(".png"):
        raise EasyError(f"Output path must end in .png, got {path!r}. Example: 'shot.png'.")
    import sys
    if "ashen_core" not in sys.modules:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.environ.get("ASHEN_CORE_SRC"),
                     os.path.join(here, "..", "..", "Ashen Core", "src"),
                     os.path.join(here, "..", "..", "src")):
            if cand and os.path.isfile(os.path.join(
                    cand, "ashen_core", "renderer.py")):
                sys.path.insert(0, os.path.normpath(cand))
                break
    try:
        from ashen_core.renderer import Renderer
        from ashen_core.output import save_png
    except Exception as exc:
        raise EasyError(
            f"Rendering needs the Ashen Core renderer stack ({exc}). Scene building "
            "works without it. Fix: install Ashen Core with its dependencies "
            "(moderngl, Pillow) in this Python, then retry render_png.") from exc
    with Renderer(width=width, height=height) as renderer:
        rgb = renderer.render(scene, camera)
    save_png(path, rgb)
    return path


def cheat_sheet():
    """The whole API on one screen -- hand this to an AI and it can build."""
    return (
        "ashen_easy cheat sheet\n"
        "  make_scene(items, lighting=..., camera=..., ground=...) -> (scene, camera)\n"
        "  item = {'shape':..., 'at':[x,y,z] (base), 'color':name|'#hex',\n"
        "          'material':preset, 'size':[w,d,h], 'radius':r, 'height':h,\n"
        "          'rotate':[x,y,z] degrees, 'scale':n or [x,y,z]}\n"
        f"  shapes:    {', '.join(SHAPES)}\n"
        f"  colors:    {', '.join(sorted(COLORS))} (or '#rrggbb')\n"
        f"  materials: {', '.join(sorted(MATERIAL_PRESETS))}\n"
        f"  lighting:  {', '.join(sorted(LIGHTING_PRESETS))}\n"
        f"  cameras:   {', '.join(sorted(VIEW_PRESETS))} (+ distance=, target=)\n"
        "  item 'texture': checker()/load_texture() albedo (UV-mapped, tint=color)\n"
        "  EasyScene().box(...).sphere(...).stack([...]).row(spec,count,spacing)\n"
        "  ground auto-added (top z=0); ground=None removes it\n"
        "  name='Hero' labels objects; a taken name warns DuplicateNameWarning\n"
        "  and auto-renames Hero.001; .duplicate(name)/.delete(name) by label\n"
        "             .grid(spec,rows,cols,spacing).circle(spec,count,radius)\n"
        "             .sun('sunset').camera('hero').build() / .describe()\n"
        "  preset_scene('studio'|'sunset'|'colonnade'|'product')\n"
        "  text: {'shape':'text','text':'ASHEN','size':1.4,'depth':0.35,"
        "'bevel':0.03,'font':name|path} real glyphs; or scene.text('ASHEN',...)\n"
        "  render_png((scene, camera), 'shot.png', width=1280, height=720)\n"
        "  FILM: scene.shot('close_up', subject_height=1.8).film('orbit', seconds=6)\n"
        "        shot_plan()/camera_path()/shot_list()/lens_to_fov(35) -- film_help()\n"
        "  Units metres, Z-up, ground top z=0. Errors explain their own fix."
    )


# --------------------------------------------------------------------------
# Film layer: shot sizes, lenses, aspects, camera moves, shot lists.
# Pure maths, no renderer, no RAM-heavy state: plans are small dicts an AI
# can read, diff and hand to golden.make_video / cli_easy.
# --------------------------------------------------------------------------
ASPECT_RATIOS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1),
                 "4:5": (4, 5), "4:3": (4, 3), "3:2": (3, 2),
                 "2.39:1": (239, 100), "2.35:1": (235, 100),
                 "1.85:1": (185, 100), "21:9": (21, 9)}
_ASPECT_ALIASES = {"widescreen": "16:9", "vertical": "9:16", "shorts": "9:16",
                   "reels": "9:16", "square": "1:1", "portrait": "4:5",
                   "cinema": "2.39:1", "scope": "2.39:1", "academy": "4:3"}
# fill = fraction of frame height the subject occupies; lens = typical mm
SHOT_SIZES = {
    "extreme_wide": dict(fill=0.18, lens_mm=18, view="wide"),
    "wide":         dict(fill=0.38, lens_mm=24, view="wide"),
    "full":         dict(fill=0.82, lens_mm=35, view="hero"),
    "medium_wide":  dict(fill=1.05, lens_mm=35, view="hero"),
    "medium":       dict(fill=1.45, lens_mm=50, view="hero"),
    "medium_close": dict(fill=2.1, lens_mm=65, view="close"),
    "close_up":     dict(fill=3.2, lens_mm=85, view="close"),
    "extreme_close": dict(fill=5.5, lens_mm=100, view="close"),
    "over_shoulder": dict(fill=1.6, lens_mm=50, view="side"),
    "top_down":     dict(fill=0.9, lens_mm=24, view="top"),
    "low_angle":    dict(fill=1.1, lens_mm=24, view="low"),
    "aerial":       dict(fill=0.25, lens_mm=18, view="top"),
}
_SHOT_ALIASES = {"ews": "extreme_wide", "establishing": "extreme_wide",
                 "ws": "wide", "long": "wide", "fs": "full", "cowboy": "medium_wide",
                 "mws": "medium_wide", "ms": "medium", "mcu": "medium_close",
                 "cu": "close_up", "closeup": "close_up", "ecu": "extreme_close",
                 "ots": "over_shoulder", "over_the_shoulder": "over_shoulder",
                 "birds_eye": "top_down", "hero_shot": "low_angle"}
CAMERA_MOVES = ("still", "push", "pull", "dolly_in", "dolly_out", "orbit",
                "orbit_left", "orbit_right", "arc", "crane_up", "crane_down",
                "rise", "pan_left", "pan_right", "tilt_up", "tilt_down",
                "track_left", "track_right", "zoom_in", "zoom_out",
                "reveal", "flyover", "spiral", "handheld")
EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out", "smooth")
LENSES = {14: "ultra-wide", 18: "wide", 24: "wide", 35: "normal-wide",
          50: "normal", 65: "portrait", 85: "portrait", 100: "tele",
          135: "tele", 200: "long tele"}


def _film_key(value, table, aliases, kind):
    key = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    key = aliases.get(key, key)
    if key not in table:
        raise _unknown(kind, value, table)
    return key


def aspect_ratio(aspect="16:9"):
    """'16:9'|'vertical'|(16,9)|1.78 -> width/height float."""
    if isinstance(aspect, (int, float)) and not isinstance(aspect, bool):
        if aspect <= 0:
            raise EasyError(f"aspect must be positive, got {aspect!r}. Example: aspect='16:9'.")
        return float(aspect)
    if isinstance(aspect, (list, tuple)) and len(aspect) == 2:
        return _positive(aspect[0], "aspect width", "aspect=(16, 9)") / \
            _positive(aspect[1], "aspect height", "aspect=(16, 9)")
    key = str(aspect).strip().lower().replace(" ", "")
    key = _ASPECT_ALIASES.get(key.replace(":", "_"), key)
    key = _ASPECT_ALIASES.get(key, key)
    if key in ASPECT_RATIOS:
        w, h = ASPECT_RATIOS[key]
        return w / h
    if ":" in key:
        a, _, b = key.partition(":")
        try:
            return float(a) / float(b)
        except (ValueError, ZeroDivisionError):
            pass
    raise _unknown("aspect ratio", aspect,
                   list(ASPECT_RATIOS) + sorted(_ASPECT_ALIASES))


def resolution_for(aspect="16:9", width=None, height=720):
    """Even (width, height) for an aspect: resolution_for('9:16', height=1920)."""
    ratio = aspect_ratio(aspect)
    if width is not None:
        w = int(_positive(width, "width", "width=1280"))
        h = int(round(w / ratio))
    else:
        h = int(_positive(height, "height", "height=720"))
        w = int(round(h * ratio))
    return (max(2, w + w % 2), max(2, h + h % 2))  # encoders want even


def lens_to_fov(mm=35, sensor_mm=24.0):
    """Lens mm -> vertical fov degrees (24mm-tall full-frame sensor)."""
    mm = _positive(mm, "lens mm", "lens_to_fov(35)")
    return round(math.degrees(2 * math.atan(sensor_mm / (2 * mm))), 3)


def fov_to_lens(fov=40, sensor_mm=24.0):
    """Vertical fov degrees -> lens mm (inverse of lens_to_fov)."""
    fov = _finite_number(fov, "fov", "fov_to_lens(40)")
    if not 1 < fov < 175:
        raise EasyError(f"fov must be 1..175 degrees, got {fov}. Example: fov=40.")
    return round(sensor_mm / (2 * math.tan(math.radians(fov) / 2)), 2)


def ease(name="ease_in_out", t=0.5):
    """Easing curve at t in [0,1]: linear/ease_in/ease_out/ease_in_out/smooth."""
    key = _film_key(name, {e: 1 for e in EASINGS}, {}, "easing")
    t = min(1.0, max(0.0, _finite_number(t, "t", "ease('smooth', 0.5)")))
    if key == "linear": return t
    if key == "ease_in": return t * t
    if key == "ease_out": return 1 - (1 - t) ** 2
    if key == "smooth": return t * t * (3 - 2 * t)
    return 2 * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 2) / 2


def shot_plan(size="medium", subject_height=1.8, subject_width=None,
              aspect="16:9", lens_mm=None, at=(0, 0, 0), view=None):
    """Film words -> camera numbers. No guessing distance/fov by hand.

        plan = shot_plan("close_up", subject_height=1.8, aspect="9:16")
        scene.camera(plan["view"], target=plan["target"],
                     distance=plan["distance"], fov=plan["fov"])
    """
    key = _film_key(size, SHOT_SIZES, _SHOT_ALIASES, "shot size")
    preset = SHOT_SIZES[key]
    h = _positive(subject_height, "subject_height", "subject_height=1.8")
    lens = float(lens_mm) if lens_mm else float(preset["lens_mm"])
    fov = lens_to_fov(lens)
    ratio = aspect_ratio(aspect)
    # distance so subject fills `fill` of frame height; width can dominate
    dist_h = (h / preset["fill"] / 2) / math.tan(math.radians(fov) / 2)
    dist = dist_h
    if subject_width:
        w = _positive(subject_width, "subject_width", "subject_width=2")
        hfov = 2 * math.atan(math.tan(math.radians(fov) / 2) * ratio)
        dist = max(dist, (w / 0.85 / 2) / math.tan(hfov / 2))
    x, y, z = _vec3(at, "subject base 'at'", "at=(0, 0, 0)")
    width_px, height_px = resolution_for(aspect, height=720)
    return {"shot": key, "view": view or preset["view"], "lens_mm": lens,
            "fov": fov, "distance": round(dist, 3),
            "target": [x, y, round(z + h * 0.55, 3)],
            "aspect": str(aspect), "width": width_px, "height": height_px,
            "fill": preset["fill"], "subject_height": h}


def _item_extent(spec):
    """(half_x, half_y, height) approx for bounds/framing, scale applied."""
    shape = str(spec.get("shape", "box")).lower()
    scale = spec.get("scale", 1.0)
    sx, sy, sz = scale if isinstance(scale, (list, tuple)) else (scale,) * 3
    if shape in ("box", "cube", "prism", "roof"):
        size = spec.get("size", [1, 1, 1])
        if isinstance(size, (int, float)): size = [size] * 3
        return size[0] / 2 * sx, size[1] / 2 * sy, size[2] * sz
    if shape in ("sphere", "ball"):
        r = spec.get("radius", 0.5)
        return r * sx, r * sy, 2 * r * sz
    if shape in ("torus", "ring"):
        r = spec.get("radius", 0.6) + spec.get("tube", 0.2)
        return r * sx, r * sy, 2 * spec.get("tube", 0.2) * sz
    if shape == "text":
        return len(str(spec.get("text", ""))) * 0.35 * sx, 0.2 * sy, \
            float(spec.get("size", 1.0)) * sz
    r = spec.get("radius", 0.5)
    return r * sx, r * sy, float(spec.get("height", 1.0)) * sz


def frame_bounds(bounds, aspect="16:9", lens_mm=35, margin=0.12, view="hero"):
    """Camera plan fitting a bounds dict/{min,max} or (lo, hi) in frame."""
    if not bounds:
        raise EasyError("frame_bounds needs bounds. Example: "
                        "frame_bounds(scene.bounds()) after adding items.")
    if isinstance(bounds, dict):
        lo, hi = bounds["min"], bounds["max"]
    else:
        lo, hi = bounds
    lo = _vec3(lo, "bounds min", "bounds=([0,0,0],[2,2,2])")
    hi = _vec3(hi, "bounds max", "bounds=([0,0,0],[2,2,2])")
    size = [max(0.01, hi[i] - lo[i]) for i in range(3)]
    centre = [(lo[i] + hi[i]) / 2 for i in range(3)]
    fov = lens_to_fov(lens_mm)
    ratio = aspect_ratio(aspect)
    keep = 1.0 - min(0.45, max(0.0, float(margin)))
    dist_h = (size[2] / keep / 2) / math.tan(math.radians(fov) / 2)
    hfov = 2 * math.atan(math.tan(math.radians(fov) / 2) * ratio)
    dist_w = (size[0] / keep / 2) / math.tan(hfov / 2)
    dist = max(dist_h, dist_w, size[1]) + size[1] / 2
    w, h = resolution_for(aspect, height=720)
    return {"view": view, "lens_mm": float(lens_mm), "fov": fov,
            "distance": round(dist, 3), "target": [round(c, 3) for c in centre],
            "aspect": str(aspect), "width": w, "height": h,
            "bounds": {"min": list(lo), "max": list(hi)}}


def camera_path(move="push", eye=(4, -7, 3), target=(0, 0, 0.7),
                seconds=4.0, fps=24, easing="ease_in_out", amount=None,
                fov=40.0):
    """Per-frame camera plan: [{frame,t,eye,target,fov}, ...]. Pure data.

    Moves: still push pull orbit arc crane_up/down pan/tilt track_left/
    right zoom_in/out reveal flyover spiral handheld (+ _left/_right).
    amount = strength (degrees for orbit/pan, fraction for push, m crane).
    """
    key = _film_key(move, {m: 1 for m in CAMERA_MOVES},
                    {"dolly": "push", "push_in": "push", "pull_out": "pull",
                     "crane": "crane_up", "tracking": "track_right",
                     "pan": "pan_right", "tilt": "tilt_up", "zoom": "zoom_in"},
                    "camera move")
    eye = _vec3(eye, "camera eye", "eye=(4, -7, 3)")
    target = _vec3(target, "camera target", "target=(0, 0, 0.7)")
    seconds = _positive(seconds, "seconds", "seconds=4")
    if not isinstance(fps, int) or not 1 <= fps <= 120:
        raise EasyError(f"fps must be a whole number 1..120, got {fps!r}. Example: fps=24.")
    frames = max(1, int(round(seconds * fps)))
    rel = [eye[i] - target[i] for i in range(3)]
    dist = math.sqrt(sum(v * v for v in rel)) or 1.0
    amt = float(amount) if amount is not None else {
        "orbit": 50, "orbit_left": 50, "orbit_right": 50, "arc": 35,
        "spiral": 120, "pan_left": 30, "pan_right": 30,
        "tilt_up": 20, "tilt_down": 20}.get(key, 0.35 if key in
        ("push", "pull", "dolly_in", "dolly_out", "zoom_in", "zoom_out")
        else 2.5)
    path = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        e = ease(easing, t)
        ex, ey, ez = eye; tx, ty, tz = target; fv = float(fov)
        if key in ("push", "dolly_in"):
            s = 1 - amt * e; ex, ey, ez = (target[j] + rel[j] * s for j in range(3))
        elif key in ("pull", "dolly_out", "reveal"):
            s = 1 + amt * e; ex, ey, ez = (target[j] + rel[j] * s for j in range(3))
            if key == "reveal": ez += 2.0 * e
        elif key in ("orbit", "orbit_left", "orbit_right", "arc", "spiral"):
            sign = -1 if key == "orbit_left" else 1
            a = math.radians(sign * amt * (e - 0.5) if key != "spiral"
                             else sign * amt * e)
            ca, sa = math.cos(a), math.sin(a)
            ex = target[0] + rel[0] * ca - rel[1] * sa
            ey = target[1] + rel[0] * sa + rel[1] * ca
            if key == "spiral":
                s = 1 - 0.4 * e
                ex, ey = target[0] + (ex - target[0]) * s, target[1] + (ey - target[1]) * s
                ez = eye[2] + amt / 60.0 * e
        elif key in ("crane_up", "rise"): ez = eye[2] + amt * e
        elif key == "crane_down": ez = eye[2] - amt * e
        elif key in ("pan_left", "pan_right"):
            sign = -1 if key == "pan_left" else 1
            a = math.radians(sign * amt * (e - 0.5))
            fwd = [target[j] - eye[j] for j in range(3)]
            ca, sa = math.cos(a), math.sin(a)
            tx = eye[0] + fwd[0] * ca - fwd[1] * sa
            ty = eye[1] + fwd[0] * sa + fwd[1] * ca
        elif key in ("tilt_up", "tilt_down"):
            tz = target[2] + (amt / 10.0) * (e - 0.5) * (1 if key == "tilt_up" else -1)
        elif key in ("track_left", "track_right"):
            sign = -1 if key == "track_left" else 1
            fwd = [target[j] - eye[j] for j in range(3)]
            side = [-fwd[1], fwd[0], 0.0]
            n = math.hypot(side[0], side[1]) or 1.0
            off = sign * amt * 4 * (e - 0.5)
            ex += side[0] / n * off; ey += side[1] / n * off
            tx += side[0] / n * off; ty += side[1] / n * off
        elif key == "zoom_in": fv = float(fov) * (1 - amt * e)
        elif key == "zoom_out": fv = float(fov) * (1 + amt * e)
        elif key == "flyover":
            ex = eye[0] + (target[0] - eye[0]) * 1.6 * e
            ey = eye[1] + (target[1] - eye[1]) * 1.6 * e
            ez = eye[2] + 3.0 * math.sin(math.pi * e)
        elif key == "handheld":  # deterministic micro-shake, no RNG state
            ex += 0.03 * math.sin(t * 37.0); ey += 0.02 * math.sin(t * 53.0 + 1)
            ez += 0.025 * math.sin(t * 43.0 + 2)
        path.append({"frame": i, "t": round(t, 4),
                     "eye": [round(float(v), 4) for v in (ex, ey, ez)],
                     "target": [round(float(v), 4) for v in (tx, ty, tz)],
                     "fov": round(max(5.0, fv), 3)})
    return path


def shot_list(shots, fps=24):
    """Validate + time a shot list: [{name,shot,move,seconds},...].

    -> {shots:[{...,start,end,start_frame,end_frame}], total_seconds,
        total_frames, fps}. Catches bad shot/move names before rendering.
    """
    if not isinstance(shots, (list, tuple)) or not shots:
        raise EasyError("shot_list needs a non-empty list. Example: "
                        "shot_list([{'name':'open','shot':'wide','move':'push','seconds':4}]).")
    out, cursor = [], 0.0
    for i, shot in enumerate(shots):
        if not isinstance(shot, dict):
            raise EasyError(f"shots[{i}] must be a dict, got {shot!r}. "
                            "Example: {'shot': 'wide', 'move': 'push', 'seconds': 4}.")
        size = _film_key(shot.get("shot", "medium"), SHOT_SIZES,
                         _SHOT_ALIASES, "shot size")
        move = _film_key(shot.get("move", "still"),
                         {m: 1 for m in CAMERA_MOVES}, {}, "camera move")
        secs = _positive(shot.get("seconds", 4), f"shots[{i}].seconds",
                         "seconds=4")
        out.append(dict(shot, name=shot.get("name", f"shot_{i + 1}"),
                        shot=size, move=move, seconds=float(secs),
                        start=round(cursor, 3), end=round(cursor + secs, 3),
                        start_frame=int(round(cursor * fps)),
                        end_frame=int(round((cursor + secs) * fps))))
        cursor += secs
    return {"shots": out, "total_seconds": round(cursor, 3),
            "total_frames": int(round(cursor * fps)), "fps": fps}


def thirds_points(width=1280, height=720):
    """Rule-of-thirds intersections + centre, in pixels."""
    w = _positive(width, "width", "width=1280")
    h = _positive(height, "height", "height=720")
    return {"points": [[round(w * a), round(h * b)]
                       for b in (1 / 3, 2 / 3) for a in (1 / 3, 2 / 3)],
            "center": [round(w / 2), round(h / 2)],
            "verticals": [round(w / 3), round(2 * w / 3)],
            "horizontals": [round(h / 3), round(2 * h / 3)]}


def safe_area(width=1280, height=720, margin=0.05):
    """Title/action-safe rectangle in pixels (margin fraction per side)."""
    m = min(0.4, max(0.0, float(margin)))
    return {"x": round(width * m), "y": round(height * m),
            "width": round(width * (1 - 2 * m)),
            "height": round(height * (1 - 2 * m)), "margin": m}


def film_help():
    """The film layer on one screen."""
    return ("FILM (scene_easy): say the shot, not the maths\n"
            f"  shots: {', '.join(SHOT_SIZES)} (aliases ecu/cu/ms/ws/ots)\n"
            f"  moves: {', '.join(CAMERA_MOVES)}\n"
            f"  aspects: {', '.join(ASPECT_RATIOS)} (+ vertical/shorts/cinema)\n"
            "  shot_plan('close_up', subject_height=1.8, aspect='9:16')\n"
            "  EasyScene().shot('medium').film('orbit', seconds=6).build()\n"
            "  camera_path('push', eye, target, seconds=4, fps=24) -> frames\n"
            "  shot_list([{shot,move,seconds}]) / lens_to_fov(35) / "
            "resolution_for('9:16', height=1920)\n"
            "  scene.arc/scatter/line_between/stairs/wall/bounds/spec()")
