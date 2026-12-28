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

import math  # difflib: error paths only, imported there (wave27 RAM)
import warnings
import os
import re

__all__ = [
    "EasyError", "DuplicateNameWarning", "EasyScene", "make_scene", "preset_scene", "render_png",
    "make_material", "make_camera", "cheat_sheet",
    "COLORS", "MATERIAL_PRESETS", "LIGHTING_PRESETS", "VIEW_PRESETS", "SHAPES",
    "UNITS", "conventions", "to_metres", "from_metres", "to_degrees",
    "to_radians", "to_seconds", "up_vector", "height_of",
    "y_up_to_z_up", "plain_english_names", "lighting_presets",
    "ASPECT_RATIOS", "SHOT_SIZES", "CAMERA_MOVES", "EASINGS", "LENSES",
    "aspect_ratio", "resolution_for", "lens_to_fov", "fov_to_lens",
    "ease", "shot_plan", "frame_bounds", "camera_path", "shot_list",
    "thirds_points", "safe_area", "film_help",
    "ANIMATE_KEYS", "validate_animate", "animated_item", "animated_items",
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


# Wave27 RAM: the core stack (numpy via scene/geometry) loads on first
# real use, not at import -- importing this module for COLORS/presets/
# validation (golden.check) stays light.  _core() populates the public
# Camera/Material/Scene/Sun/Mesh/Texture globals exactly as the eager
# load did; module __getattr__ serves them before that too.
_C = None
_CORE_NAMES = ("Camera", "Material", "Mesh", "Scene", "Sun", "Texture")


def _core():
    global _C
    if _C is None:
        _C = _load_core()
        for _name in _CORE_NAMES:
            globals()[_name] = _core()[_name]
    return _C


# Wave33 cold-import RAM: units + film/cheat_sheet live in lazy
# sibling modules (scene_units.py / scene_film.py), compiled only on
# first use.  Cold-compiling all 88 KB of the old scene_easy.py on
# top of a live renderer was the hero VmHWM peak; the make_scene
# path now compiles this file alone.  Names re-export unchanged.
_LAZY_SIBLINGS = {}
for _sib, _names in (
        ("scene_units", ("UNITS", "conventions", "to_metres", "from_metres",
                         "to_degrees", "to_radians", "to_seconds",
                         "up_vector", "height_of", "y_up_to_z_up",
                         "lighting_presets", "plain_english_names")),
        ("scene_film", ("ASPECT_RATIOS", "SHOT_SIZES", "CAMERA_MOVES",
                        "EASINGS", "LENSES", "aspect_ratio",
                        "resolution_for", "lens_to_fov", "fov_to_lens",
                        "ease", "shot_plan", "frame_bounds", "camera_path",
                        "shot_list", "thirds_points", "safe_area",
                        "film_help", "cheat_sheet", "_ASPECT_ALIASES",
                        "_SHOT_ALIASES")),
        ("scene_builder_extra", ("preset_scene", "render_png"))):
    for _name in _names:
        _LAZY_SIBLINGS[_name] = _sib
del _sib, _names, _name


def _sibling(module):
    """Import a lazy sibling: package, top-level, or by file path
    (scene_easy loaded via spec_from_file_location, dir not on
    sys.path).  The by-path arm first registers this module under
    its own name so the sibling's ``from scene_easy import ...``
    binds the very same EasyError/etc. objects, not a second copy."""
    import importlib
    import sys
    if __package__:
        return importlib.import_module(f".{module}", __package__)
    if module in sys.modules:
        return sys.modules[module]
    try:
        return importlib.import_module(module)
    except ImportError:
        pass
    import importlib.util
    import types
    if "scene_easy" not in sys.modules:
        parent = types.ModuleType("scene_easy")
        parent.__dict__.update(globals())
        sys.modules["scene_easy"] = parent
        sys.modules.setdefault(__name__, parent)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        module + ".py")
    spec = importlib.util.spec_from_file_location(module, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module] = mod
    spec.loader.exec_module(mod)
    return mod


def __getattr__(name):
    if name in _CORE_NAMES:
        return _core()[name]
    sibling = _LAZY_SIBLINGS.get(name)
    if sibling is not None:
        value = getattr(_sibling(sibling), name)
        globals()[name] = value  # cache: later access skips __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_CORE_NAMES)
                  | set(_LAZY_SIBLINGS))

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
    # Portrait map: high, almost north-up (eye barely south of target),
    # narrow fov for a 9:16 frame. Alias: "portrait_map".
    "portrait": dict(offset=(0.0, -0.18, 1.0), fov=38, aspect="9:16"),
    # Low dramatic wide: near ground level, wide fov. Alias:
    # "low_dramatic" / "low_dramatic_wide".
    "dramatic": dict(offset=(0.45, -1.0, 0.05), fov=55),
}
VIEW_ALIASES = {"portrait_map": "portrait", "map_portrait": "portrait",
                "low_dramatic": "dramatic", "low_dramatic_wide": "dramatic",
                "dramatic_low": "dramatic"}

SHAPES = ("box", "cube", "cylinder", "cone", "sphere", "ball",
          "torus", "ring", "vase", "column", "prism", "roof", "text")

_ITEM_KEYS = {"shape", "at", "color", "material", "size", "radius", "height",
              "width", "depth", "tube", "rotate", "scale", "shadow", "sides",
              "profile", "name", "texture", "animate",
              # text shape (real extruded glyphs, see text3d.py)
              "text", "font", "bevel", "align", "letter_spacing",
              "word_spacing", "line_spacing", "shear", "resolution"}


# Units/conventions helpers live in scene_units.py (wave33
# cold-import RAM), re-exported lazily via __getattr__ below;
# _finite_number stays here (film layer + units both use it).
def _finite_number(value, what, example):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise EasyError(f"{what} must be a finite number, got {value!r}. "
                        f"Example: {example}.",
                        code="E_BAD_NUMBER", what=f"bad {what}",
                        where=what, fix="pass a finite number",
                        try_this=example)
    return float(value)


def _suggest(word, options):
    import difflib
    close = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.5)
    return f" Did you mean '{close[0]}'?" if close else ""


def _unknown(kind, value, options):
    import difflib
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
    import difflib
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
    if texture is None or isinstance(texture, _core()["Texture"]):
        return texture
    to_core = getattr(texture, "to_core", None)
    if callable(to_core):
        try:
            return to_core(_core()["Texture"])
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
    if hasattr(material, "to_core") and not isinstance(material, _core()["Material"]):
        texture = material if texture is None else texture
        material = None
    if isinstance(material, _core()["Material"]):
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
        return _core()["Material"](**kwargs)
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
        return _core()["Camera"].look_at(eye, target, fov or 40)
    if isinstance(view, (list, tuple)):  # explicit eye position
        return make_camera(target=target, fov=fov, eye=view)
    key = str(view).strip().lower()
    key = VIEW_ALIASES.get(key, key)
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
    return _core()["Camera"].look_at(eye, target, use_fov)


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
        return [(_cached((shape, w, d, h), lambda: _core()["box"](w, d, h)), 0.0, h)]
    if shape == "cylinder":
        r, h, sides = p["radius"], p["height"], p["sides"]
        return [(_cached((shape, r, h, sides), lambda: _core()["cylinder"](r, h, sides)), 0.0, h)]
    if shape == "cone":
        r, h, sides = p["radius"], p["height"], p["sides"]
        mesh = _cached((shape, r, h, sides),
                       lambda: _core()["lathe"]([(r, 0.0), (max(r * 0.001, 1e-4), h)], sides))
        return [(mesh, 0.0, h)]
    if shape in ("sphere", "ball"):
        r, sides = p["radius"], max(p["sides"], 12)
        def build():
            rings = 14
            profile = []
            for i in range(rings + 1):
                a = -math.pi / 2 + math.pi * i / rings
                profile.append((max(r * math.cos(a), r * 0.001), r + r * math.sin(a)))
            return _core()["lathe"](profile, sides)
        return [(_cached((shape, r, sides), build), 0.0, 2 * r)]
    if shape in ("torus", "ring"):
        r, tube = p["radius"], p["tube"]
        if tube >= r:
            raise EasyError(f"torus tube ({tube}) must be smaller than radius ({r}). "
                            f"Fix: radius={r}, tube={round(r / 3, 3)}.")
        mesh = _cached((shape, r, tube), lambda: _core()["ring"](r, tube))
        return [(mesh, tube, 2 * tube)]  # ring is centred; lift so base sits at `at`
    if shape == "vase":
        r, h, sides = p["radius"], p["height"], p["sides"]
        profile = [(0.55 * r, 0.0), (r, 0.25 * h), (0.92 * r, 0.55 * h),
                   (0.45 * r, 0.82 * h), (0.58 * r, h)]
        mesh = _cached((shape, r, h, sides), lambda: _core()["lathe"](profile, sides))
        return [(mesh, 0.0, h)]
    if shape == "column":
        r, h, sides = p["radius"], p["height"], p["sides"]
        cap = min(0.18 * h, 0.35)
        base = _cached(("box", 2.6 * r, 2.6 * r, cap), lambda: _core()["box"](2.6 * r, 2.6 * r, cap))
        shaft_h = h - 2 * cap
        if shaft_h <= 0:
            raise EasyError(f"column height {h} is too short for its caps. Fix: height>=1.")
        shaft = _cached(("cylinder", r, shaft_h, sides),
                        lambda: _core()["cylinder"](r, shaft_h, sides))
        return [(base, 0.0, cap), (shaft, cap, shaft_h), (base, h - cap, cap)]
    if shape in ("prism", "roof"):
        w, d, h = p["size"]
        profile = p.get("profile") or [(-w / 2, 0.0), (w / 2, 0.0), (0.0, h)]
        try:
            mesh = _core()["prism"]([tuple(pt) for pt in profile], d)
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
            mesh = _core()["triangles"](list(obj.mesh.vertices),
                                   list(obj.mesh.faces),
                                   list(obj.mesh.uvs) or None)
            (_x0, _y0, z0), (_x1, _y1, z1) = obj.bounds()
            return mesh, -z0, z1 - z0                # base sits at `at`
        mesh, lift, height = _cached(key, build)
        return [(mesh, lift, height)]
    raise _unknown("shape", shape, SHAPES)


# --------------------------------------------------------------------------
# Object animation, the easy way: one "animate" dict on an item.
#
#   {"shape": "box", "at": [-3, 0, 0], "name": "crate",
#    "animate": {"to": [3, 0, 2], "spin": 180, "when": [0.5, 4.5]}}
#   {"shape": "sphere", "at": [0, 0, 1],
#    "animate": {"bob": 0.3, "grow": 1.5}}
#
# to=[x,y,z]  base glides from "at" to there (move=[dx,dy,dz] = relative)
# spin=deg    extra rotation over the window (number = around z,
#             [x, y, z] = per axis), added to "rotate"
# bob=m       sine up/down, amplitude m, "cycles" full bobs (default 2)
# grow=f      scale multiplier glides 1 -> f (0.5 shrinks to half)
# when=[s,e]  start/end seconds inside the video (default: whole video)
# easing=     linear|ease_in|ease_out|ease_in_out|smooth (default
#             ease_in_out; bob is already a sine, easing skips it)
# make_scene/render_png show the t=0 pose; golden.make_video animates.
# --------------------------------------------------------------------------
ANIMATE_KEYS = ("to", "move", "spin", "bob", "cycles", "grow",
                "when", "easing")
_ANIMATE_EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out",
                    "smooth")
_ANIMATE_EXAMPLE = '"animate": {"to": [3, 0, 2], "spin": 180}'


def _animate_err(what, where, fix, try_this=_ANIMATE_EXAMPLE):
    return EasyError(f"animate: {what}. Fix: {fix}. Try: {try_this}",
                     code="E_ANIMATE", what=what, where=where, fix=fix,
                     try_this=try_this)


def validate_animate(value):
    """An item's "animate" value -> normalised dict (raises EasyError)."""
    if not isinstance(value, dict) or not value:
        raise _animate_err(
            f'"animate" must be a non-empty object, got {value!r}',
            "animate", 'give it a motion, e.g. {"to": [3, 0, 2]} '
            'or {"bob": 0.3}')
    bad = sorted(set(value) - set(ANIMATE_KEYS))
    if bad:
        hints = "".join(_suggest(k, ANIMATE_KEYS) for k in bad)
        raise _animate_err(
            f"unknown animate key(s) {bad}.{hints} "
            f"Valid keys: {', '.join(ANIMATE_KEYS)}",
            f"animate.{bad[0]}",
            f"use only {', '.join(ANIMATE_KEYS)}")
    if "to" in value and "move" in value:
        raise _animate_err('"to" (absolute) and "move" (relative) '
                           "cannot both be set", "animate.move",
                           'keep one: "to": [3, 0, 2] or '
                           '"move": [6, 0, 2]')
    if not any(k in value for k in ("to", "move", "spin", "bob", "grow")):
        raise _animate_err(
            '"animate" needs a motion: to, move, spin, bob or grow',
            "animate", 'add one, e.g. {"spin": 360}')
    out = {}
    for key in ("to", "move"):
        if key in value:
            out[key] = list(_vec3(value[key], f"animate {key}",
                                  f'"animate": {{"{key}": [3, 0, 2]}}'))
    if "spin" in value:
        spin = value["spin"]
        if isinstance(spin, (list, tuple)):
            out["spin"] = list(_vec3(spin, "animate spin",
                                     '"animate": {"spin": [0, 0, 180]}'))
        else:
            out["spin"] = [0.0, 0.0, _finite_number(
                spin, "animate spin", '"animate": {"spin": 180}')]
    for key, example in (("bob", '"animate": {"bob": 0.3}'),
                         ("cycles", '"animate": {"bob": 0.3, "cycles": 3}'),
                         ("grow", '"animate": {"grow": 1.5}')):
        if key in value:
            out[key] = _positive(value[key], f"animate {key}", example)
    if "when" in value:
        when = value["when"]
        if (not isinstance(when, (list, tuple)) or len(when) != 2
                or not all(isinstance(v, (int, float))
                           and not isinstance(v, bool)
                           and math.isfinite(v) for v in when)
                or not 0 <= when[0] < when[1]):
            raise _animate_err(
                f'"when" must be [start, end] seconds with '
                f"0 <= start < end, got {when!r}", "animate.when",
                'use e.g. "when": [0.5, 4.5] inside the video',
                '"animate": {"to": [3, 0, 0], "when": [0.5, 4.5]}')
        out["when"] = [float(when[0]), float(when[1])]
    easing = str(value.get("easing", "ease_in_out")).strip().lower() \
        .replace(" ", "_").replace("-", "_")
    if easing not in _ANIMATE_EASINGS:
        raise _animate_err(
            f"unknown easing {value.get('easing')!r}."
            f"{_suggest(easing, _ANIMATE_EASINGS)} "
            f"Valid easings: {', '.join(_ANIMATE_EASINGS)}",
            "animate.easing", f"use one of {', '.join(_ANIMATE_EASINGS)}",
            '"animate": {"to": [3, 0, 0], "easing": "smooth"}')
    out["easing"] = easing
    return out


def _ease_animate(name, t):
    t = min(1.0, max(0.0, t))
    if name == "linear":
        return t
    if name == "ease_in":
        return t * t
    if name == "ease_out":
        return 1 - (1 - t) ** 2
    if name == "smooth":
        return t * t * (3 - 2 * t)
    return 2 * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 2) / 2


def animated_item(item, t, seconds=5.0):
    """Item dict at time t seconds -> plain item dict (no "animate").

    Pure data: feed the result to make_scene, or let make_video do it
    per frame. seconds = video length, used when "when" is omitted."""
    if not isinstance(item, dict) or "animate" not in item:
        return dict(item) if isinstance(item, dict) else item
    anim = validate_animate(item["animate"])
    out = {k: v for k, v in item.items() if k != "animate"}
    start, end = anim.get("when", (0.0, float(seconds)))
    raw = min(1.0, max(0.0, (float(t) - start) / (end - start)))
    p = _ease_animate(anim["easing"], raw)
    at = list(_vec3(out.get("at", (0, 0, 0)), "at", "at=[0, 0, 0]"))
    if "to" in anim:
        at = [a + (b - a) * p for a, b in zip(at, anim["to"])]
    if "move" in anim:
        at = [a + d * p for a, d in zip(at, anim["move"])]
    if "bob" in anim and start <= t <= end:
        at[2] += anim["bob"] * math.sin(
            2 * math.pi * anim.get("cycles", 2.0) * raw)
    out["at"] = at
    if "spin" in anim:
        rotate = list(_vec3(out.get("rotate", (0, 0, 0)), "rotate",
                            "rotate=[0, 0, 45]"))
        out["rotate"] = [r + s * p for r, s in zip(rotate, anim["spin"])]
    if "grow" in anim:
        factor = 1.0 + (anim["grow"] - 1.0) * p
        scale = out.get("scale", 1.0)
        out["scale"] = ([float(s) * factor for s in scale]
                        if isinstance(scale, (list, tuple))
                        else float(scale) * factor)
    return out


def animated_items(items, t, seconds=5.0):
    """Every item at time t (see animated_item)."""
    return [animated_item(item, t, seconds) for item in items]


def _validate_item(spec):
    if not isinstance(spec, dict):
        raise EasyError(f"Each item must be a dict, got {spec!r}. Example: "
                        '{"shape": "box", "size": [1, 1, 2], "color": "red", "at": [0, 0, 0]}.')
    bad = set(spec) - _ITEM_KEYS
    if bad:
        hints = "".join(_suggest(k, _ITEM_KEYS) for k in sorted(bad))
        raise EasyError(f"Unknown item key(s) {sorted(bad)}.{hints} "
                        f"Valid keys: {', '.join(sorted(_ITEM_KEYS))}.")
    if "animate" in spec:
        validate_animate(spec["animate"])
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



# Wave33 cold-import RAM: EasyScene convenience methods (stack/row/
# grid/describe/shot/film/scatter/... ) live in
# scene_builder_extra.py, compiled only on first use and then bound
# onto EasyScene itself.  Hero path (__init__/add_item/build) never
# loads them.
_EASY_LAZY_METHODS = frozenset({
    "ground_plane", "infinite_ground", "ground_infinite",
    "camera_pose", "bounds_report", "names", "_index_of",
    "_part_span", "delete", "duplicate", "stack", "row", "grid",
    "circle", "_count", "describe", "shot", "film", "lens",
    "look_at", "frame", "bounds", "spec", "arc", "line_between",
    "scatter", "stairs", "wall"})


def _load_easy_extra(cls):
    mixin = _sibling("scene_builder_extra")._EasySceneExtra
    for _name in _EASY_LAZY_METHODS:
        # Raw descriptor (staticmethod/property must not degrade
        # into a plain function when bound onto EasyScene).
        setattr(cls, _name, vars(mixin)[_name])


class _EasySceneMeta(type):
    """Class-level lazy access: EasyScene.row etc. load the mixin."""

    def __getattr__(cls, name):
        if name in _EASY_LAZY_METHODS:
            _load_easy_extra(cls)
            return getattr(cls, name)
        raise AttributeError(
            f"type object {cls.__name__!r} has no attribute {name!r}")

    def __dir__(cls):
        return sorted(set(super().__dir__()) | set(_EASY_LAZY_METHODS))


class EasyScene(metaclass=_EasySceneMeta):
    """Chainable builder. Nothing renders until you call build()/render_png.

    A ground plane (top at z=0) is AUTO-ADDED by default so objects sit
    on something and catch shadows: ``EasyScene()`` / ``make_scene([...])``
    already have one (``describe()["ground_auto_added"]`` is True, and the
    built core Scene carries ``scene.ground_auto_added``). Pass
    ``ground=None`` for no ground, or ``ground="sand"`` to choose it
    yourself (then it is explicit, not auto-added).
    """

    def __getattr__(self, name):
        # Only for the lazy convenience methods; anything else is a
        # plain missing attribute (copy/pickle probes stay cheap).
        if name in _EASY_LAZY_METHODS:
            _load_easy_extra(type(self))
            return getattr(self, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}")

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(_EASY_LAZY_METHODS))

    def __init__(self, lighting="noon", ground=_GROUND_AUTO, ground_size=24.0,
                 camera="hero", target=(0, 0, 0.7), distance=9.0, fov=None,
                 sun_direction=None, sun_power=None):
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
        if sun_direction is not None or sun_power is not None:
            # Custom sun override on top of the preset's ambience/sky.
            if sun_direction is not None:
                preset_key = self._lighting
                self.sun(direction=sun_direction, power=sun_power)
                self._lighting = preset_key  # keep preset ambience/sky
            else:
                self.sun(lighting, power=sun_power)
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
            self._sun_override = _core()["Sun"](direction, power if power is not None else 2.0)
            self._lighting = "custom"
            return self
        key = str(preset).strip().lower()
        if key not in LIGHTING_PRESETS:
            raise _unknown("lighting preset", preset, LIGHTING_PRESETS)
        self._lighting, self._sun_override = key, None
        if power is not None:
            p = LIGHTING_PRESETS[key]
            self._sun_override = _core()["Sun"](p["direction"], power, p["color"])
        return self

    lighting = sun  # alias: .lighting("sunset") reads naturally too

    def ground(self, color="sage", size=24.0, material="matte", texture=None,
               shadow_catcher=False, infinite=False):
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
            self._ground_color = self._ground_material = None
            self._ground_infinite = False
            return self
        if isinstance(size, str) and size.strip().lower() in (
                "infinite", "infinity", "horizon"):
            infinite, size = True, 2000.0
        if isinstance(color, str) and color.strip().lower() in (
                "shadow_catcher", "shadow catcher", "catcher"):
            shadow_catcher, color = True, "white"
        size = _positive(size, "ground size", "ground_size=24")
        if infinite and size <= 24.0:
            size = 2000.0  # edge ~1km away: past the fog, reads as horizon
        self._ground_spec = color if isinstance(color,str) else None
        self._ground_color = color
        self._ground_material = material
        self._ground_infinite = bool(infinite)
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

    def camera(self, view="hero", target=None, distance=None, fov=None, eye=None):
        if eye is not None:
            self._camera = dict(view="custom", target=target or (0, 0, 0.7),
                                distance=distance or 9.0, fov=fov, eye=eye)
        else:
            if isinstance(view, str) and VIEW_ALIASES.get(
                    view.strip().lower(), view.strip().lower()) not in VIEW_PRESETS:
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
    def __len__(self):
        return len(self._labels)

    def build(self):
        """-> (real ashen_core Scene, real Camera), ready for Renderer."""
        preset = LIGHTING_PRESETS.get(self._lighting, LIGHTING_PRESETS["noon"])
        sun = self._sun_override or _core()["Sun"](preset["direction"], preset["power"], preset["color"])
        scene = _core()["Scene"](sun=sun, ambient=preset["ambient"], fog=preset["fog"],
                      horizon=preset["horizon"], zenith=preset["zenith"])
        scene.shadow_catcher_ground = self._shadow_catcher_ground
        scene.ground_auto_added = self.ground_auto_added
        if self._ground:
            mat, size = self._ground
            ground_mesh = _cached(("box", size, size, 0.2),
                                  lambda: _core()["box"](size, size, 0.2))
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
    Scene kwargs: lighting, ground, ground_size, camera, target, distance,
    fov, sun_direction, sun_power (custom sun override over the preset).
    """
    valid = {"lighting", "ground", "ground_size", "camera", "target",
             "distance", "fov", "sun_direction", "sun_power"}
    bad = set(scene_kwargs) - valid
    if bad:
        hints = "".join(_suggest(k, valid) for k in sorted(bad))
        raise EasyError(f"Unknown make_scene option(s) {sorted(bad)}.{hints} "
                        f"Valid options: {', '.join(sorted(valid))}.")
    builder = EasyScene(**scene_kwargs)
    for spec in items or []:
        builder.add_item(spec)
    return builder.build()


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


