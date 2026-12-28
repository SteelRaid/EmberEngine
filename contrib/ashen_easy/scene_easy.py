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
import os
import re

__all__ = [
    "EasyError", "EasyScene", "make_scene", "preset_scene", "render_png",
    "make_material", "make_camera", "cheat_sheet",
    "COLORS", "MATERIAL_PRESETS", "LIGHTING_PRESETS", "VIEW_PRESETS", "SHAPES",
    "UNITS", "conventions", "to_metres", "from_metres", "to_degrees",
    "to_radians", "to_seconds", "up_vector", "height_of",
    "y_up_to_z_up", "plain_english_names",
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


class EasyScene:
    """Chainable builder. Nothing renders until you call build()/render_png."""

    def __init__(self, lighting="noon", ground="sage", ground_size=24.0,
                 camera="hero", target=(0, 0, 0.7), distance=9.0, fov=None):
        self._lighting = "noon"
        self._sun_override = None
        self._ground = None
        self._shadow_catcher_ground = False
        self._items = []          # (mesh, material, pos, rotate, scale, shadow, label)
        self._labels = []
        self.sun(lighting)
        if ground is not None:
            self.ground(ground, ground_size)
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
            return self
        if isinstance(color, str) and color.strip().lower() in (
                "shadow_catcher", "shadow catcher", "catcher"):
            shadow_catcher, color = True, "white"
        size = _positive(size, "ground size", "ground_size=24")
        self._ground = (make_material(material, color=color, texture=texture), size)
        self._shadow_catcher_ground = bool(shadow_catcher)
        return self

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
        total_h = 0.0
        for mesh, z_lift, h in _shape_parts(shape, p):
            pos = (at[0], at[1], at[2] + z_lift * (scale if not isinstance(scale, tuple) else scale[2]))
            self._items.append((mesh, mat, pos, rotate, scale, bool(shadow)))
            total_h = max(total_h, (z_lift + h))
        self._labels.append(name or shape)
        return total_h * (scale if not isinstance(scale, tuple) else scale[2])

    def add_item(self, spec):
        """Add one dict spec, as in make_scene([...]). Returns its height."""
        shape, _ = _validate_item(spec)  # validate first for a clean error
        kw = {k: v for k, v in spec.items() if k != "shape"}
        return self.add(shape, **kw)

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
            "shadow_catcher_ground": self._shadow_catcher_ground,
            "lighting": self._lighting,
            "camera": self._camera.get("view", "custom"),
            "mesh_parts": len(self._items) + (1 if self._ground else 0),
        }

    def build(self):
        """-> (real ashen_core Scene, real Camera), ready for Renderer."""
        preset = LIGHTING_PRESETS.get(self._lighting, LIGHTING_PRESETS["noon"])
        sun = self._sun_override or Sun(preset["direction"], preset["power"], preset["color"])
        scene = Scene(sun=sun, ambient=preset["ambient"], fog=preset["fog"],
                      horizon=preset["horizon"], zenith=preset["zenith"])
        scene.shadow_catcher_ground = self._shadow_catcher_ground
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
        "             .grid(spec,rows,cols,spacing).circle(spec,count,radius)\n"
        "             .sun('sunset').camera('hero').build() / .describe()\n"
        "  preset_scene('studio'|'sunset'|'colonnade'|'product')\n"
        "  text: {'shape':'text','text':'ASHEN','size':1.4,'depth':0.35,"
        "'bevel':0.03,'font':name|path} real glyphs; or scene.text('ASHEN',...)\n"
        "  render_png((scene, camera), 'shot.png', width=1280, height=720)\n"
        "  Units metres, Z-up, ground top z=0. Errors explain their own fix."
    )
