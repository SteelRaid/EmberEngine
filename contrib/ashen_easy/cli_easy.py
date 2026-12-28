"""cli_easy -- command line for ashen_easy JSON scene specs.

    python contrib/ashen_easy/cli_easy.py check   scene.json
    python contrib/ashen_easy/cli_easy.py preview scene.json [--json]
    python contrib/ashen_easy/cli_easy.py render  scene.json [-o shot.png]
                                                  [--width N] [--height N]
                                                  [--dry-run]
    python contrib/ashen_easy/cli_easy.py presets [scenes|lighting|cameras|
                                                  materials|colors|shapes|
                                                  shots|moves|aspects|easings]
    python contrib/ashen_easy/cli_easy.py film    scene.json [--json]
    python contrib/ashen_easy/cli_easy.py video   scene.json [-o shot.mp4]
                                                  [--seconds 5] [--fps 24]
                                                  [--move orbit] [--dry-run]
    python contrib/ashen_easy/cli_easy.py help [command]

A scene spec is JSON -- an object, or a bare list of items::

    {
      "name": "my shot",                 // optional label
      "lighting": "sunset",              // noon|morning|sunset|overcast|
                                         //   dramatic|studio   (default noon)
      "ground": "sand",                  // colour name / "#rrggbb" / null
      "ground_size": 24,
      "camera": "hero",                  // or {"view": "hero", "distance": 9,
                                         //     "target": [0,0,0.7], "fov": 40}
                                         // or {"eye": [4,-7,3], "target": [...]}
      "width": 1280, "height": 720, "output": "shot.png",
      "items": [
        {"shape": "box",    "size": [2,2,1], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.6, "at": [0,0,1], "material": "gold"}
      ]
    }

    {"preset": "colonnade"}              // studio|sunset|colonnade|product
                                         // (cannot be mixed with items)

Item keys: shape, at ([x,y,z] of the base, metres, Z-up), color, material
(preset name, colour, or {"roughness": 0..1, ...}), size, radius, height,
width, depth, tube, rotate ([x,y,z] degrees), scale (positive number for
uniform scale, or [x,y,z] positive numbers for per-axis scale), shadow,
sides, profile ([[x,z], ...] for prism/roof), name, animate (object
animation for video: {"to": [x,y,z]} / {"move": [dx,dy,dz]} /
{"spin": deg} / {"bob": m} / {"grow": f}, optional "when": [s, e] and
"easing"; a still render shows the t=0 pose).

Design notes
------------
* ``check`` / ``preview`` / ``render --dry-run`` are pure validation: they
  import nothing from Ashen Core, need no GPU/renderer, and write no files.
  That is why the preset vocabularies below are mirrored as plain data
  (kept in sync with scene_easy.py) instead of imported -- importing
  scene_easy loads the real core. Only a real ``render`` imports it, lazily.
* Validation collects *all* errors in one pass (with "did you mean"
  suggestions), so a spec can be fixed in one edit round-trip.
* Exit codes: 0 ok, 1 spec/render error, 2 usage error.
* ``-`` as the spec path reads JSON from stdin.
"""
from __future__ import annotations

import json  # argparse/difflib deferred to CLI/error paths (wave27 RAM)
import math
import os
import sys

__all__ = [
    "PRESETS", "SceneSpecError", "load_spec", "validate_spec", "check_spec",
    "normalize_spec", "preview_spec", "build_parser", "main",
    "SHOTS", "MOVES", "ASPECTS", "EASINGS", "film_plan",
]

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Vocabulary (mirrors scene_easy.py; see module docstring for why not imported)
# ---------------------------------------------------------------------------
SHAPES = ("box", "cube", "cylinder", "cone", "sphere", "ball",
          "torus", "ring", "vase", "column", "prism", "roof", "text")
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
MATERIALS = ("matte", "plastic", "glossy", "metal", "gold", "copper",
             "silver", "wood", "stone", "clay", "mirror")
LIGHTING = ("noon", "morning", "sunset", "overcast", "dramatic", "studio")
CAMERAS = ("hero", "front", "side", "back", "low", "top", "close", "wide")
SCENE_PRESETS = ("studio", "sunset", "colonnade", "product")
# Built object counts of preset_scene() incl. ground (column = 3 parts).
_PRESET_OBJECTS = {"studio": 3, "sunset": 4, "colonnade": 17, "product": 3}

SHOTS = ("extreme_wide", "wide", "full", "medium_wide", "medium",
         "medium_close", "close_up", "extreme_close", "over_shoulder",
         "top_down", "low_angle", "aerial")
MOVES = ("still", "push", "pull", "dolly_in", "dolly_out", "orbit",
         "orbit_left", "orbit_right", "arc", "crane_up", "crane_down",
         "rise", "pan_left", "pan_right", "tilt_up", "tilt_down",
         "track_left", "track_right", "zoom_in", "zoom_out", "reveal",
         "flyover", "spiral", "handheld")
ASPECTS = ("16:9", "9:16", "1:1", "4:5", "4:3", "3:2", "2.39:1", "2.35:1",
           "1.85:1", "21:9", "vertical", "shorts", "reels", "square",
           "portrait", "cinema", "scope", "widescreen", "academy")
EASINGS = ("linear", "ease_in", "ease_out", "ease_in_out", "smooth")
_SHOT_FILL = {"extreme_wide": (.18, 18, "wide"), "wide": (.38, 24, "wide"),
              "full": (.82, 35, "hero"), "medium_wide": (1.05, 35, "hero"),
              "medium": (1.45, 50, "hero"), "medium_close": (2.1, 65, "close"),
              "close_up": (3.2, 85, "close"), "extreme_close": (5.5, 100, "close"),
              "over_shoulder": (1.6, 50, "side"), "top_down": (.9, 24, "top"),
              "low_angle": (1.1, 24, "low"), "aerial": (.25, 18, "top")}
_SHOT_ALIASES = {"ecu": "extreme_close", "cu": "close_up", "mcu": "medium_close",
                 "ms": "medium", "mws": "medium_wide", "ws": "wide",
                 "ews": "extreme_wide", "establishing": "extreme_wide",
                 "ots": "over_shoulder", "fs": "full", "long": "wide",
                 "cowboy": "medium_wide", "closeup": "close_up",
                 "over_the_shoulder": "over_shoulder",
                 "birds_eye": "top_down", "hero_shot": "low_angle"}
_FILM_KEYS = {"shot", "name", "move", "seconds", "fps", "aspect", "lens_mm",
              "subject_height", "subject_width", "easing", "at"}
PRESETS = {
    "shots": list(SHOTS), "moves": list(MOVES), "aspects": list(ASPECTS),
    "easings": list(EASINGS),
    "scenes": list(SCENE_PRESETS),
    "lighting": list(LIGHTING),
    "cameras": list(CAMERAS),
    "materials": list(MATERIALS),
    "colors": sorted(COLORS),
    "shapes": list(SHAPES),
}

_TOP_KEYS = {"name", "preset", "lighting", "ground", "ground_size", "camera",
             "target", "distance", "fov", "width", "height", "output",
             "items", "objects", "video", "film", "shots"}
_ITEM_KEYS = {"shape", "at", "color", "material", "size", "radius", "height",
              "width", "depth", "tube", "rotate", "scale", "shadow", "sides",
              "profile", "name", "texture", "animate",
              "text", "font", "bevel", "align", "letter_spacing",
              "word_spacing", "line_spacing", "shear", "resolution"}
_CAMERA_KEYS = {"view", "target", "distance", "fov", "eye"}
_MATERIAL_KEYS = {"color", "roughness", "metallic", "grain", "reflection"}

_DEFAULTS = {"lighting": "noon", "ground": "sage", "ground_size": 24.0,
             "camera": "hero", "target": [0, 0, 0.7], "distance": 9.0,
             "fov": None, "width": 1280, "height": 720, "output": "ashen.png"}


class SceneSpecError(ValueError):
    """Spec could not be loaded, or failed validation (see .errors)."""

    def __init__(self, message, errors=None):
        super().__init__(message)
        self.errors = list(errors or [message])


# ---------------------------------------------------------------------------
# Small validation helpers -- each appends to `errors` instead of raising,
# so one `check` reports every problem.
# ---------------------------------------------------------------------------
def _suggest(word, options):
    import difflib
    close = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.5)
    return f" Did you mean '{close[0]}'?" if close else ""


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def _unknown_keys(obj, valid, where, errors):
    for key in sorted(set(obj) - valid):
        errors.append(f"{where}: unknown key '{key}'.{_suggest(key, valid)} "
                      f"Valid keys: {', '.join(sorted(valid))}.")


def _check_choice(value, options, what, where, errors):
    """Return the normalised choice, or None (error recorded)."""
    if not isinstance(value, str):
        errors.append(f"{where}: {what} must be a string, got {value!r}. "
                      f"Valid: {', '.join(options)}.")
        return None
    key = value.strip().lower()
    if key not in options:
        errors.append(f"{where}: unknown {what} '{value}'.{_suggest(key, options)} "
                      f"Valid: {', '.join(options)}.")
        return None
    return key


def _check_color(value, where, errors):
    """Colour name or #rrggbb -> resolved '#rrggbb', or None."""
    if not isinstance(value, str):
        errors.append(f"{where}: color must be a name or '#rrggbb', got {value!r}. "
                      f"Example: \"red\" or \"#c0392b\".")
        return None
    key = value.strip().lower()
    if key in COLORS:
        return COLORS[key]
    hexpart = key.removeprefix("#")
    if len(hexpart) == 6 and all(c in "0123456789abcdef" for c in hexpart):
        return "#" + hexpart
    errors.append(f"{where}: unknown color '{value}'.{_suggest(key, COLORS)} "
                  f"Use a name ({', '.join(sorted(COLORS))}) or '#rrggbb'.")
    return None


def _check_vec3(value, what, where, errors, example="[0, 0, 0]"):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or not all(_is_number(v) for v in value)):
        errors.append(f"{where}: {what} must be three finite numbers, "
                      f"got {value!r}. Example: {example}.")
        return None
    return [float(v) for v in value]


def _check_positive(value, what, where, errors, example="1"):
    if not _is_number(value) or value <= 0:
        errors.append(f"{where}: {what} must be a positive number, "
                      f"got {value!r}. Example: {example}.")
        return None
    return float(value)


def _check_scale(value, where, errors):
    """Scale: positive number (uniform) or [x, y, z] positives (per-axis).

    This is the form CHEAT_SHEET.md section 3 documents and the builder
    (scene_easy.EasyScene.add / Ashen Core Scene.add) already accepts;
    the validator must accept it too, or check() rejects a spec that
    make_scene() would happily build."""
    if _is_number(value):
        if value > 0:
            return float(value)
    elif isinstance(value, (list, tuple)) and len(value) == 3 \
            and all(_is_number(v) and v > 0 for v in value):
        return [float(v) for v in value]
    errors.append(
        f"{where}: scale must be a positive number or [x, y, z] positive "
        f"numbers, got {value!r}. Example: \"scale\": 2 or "
        f"\"scale\": [1, 0.15, 1].")
    return None


def _check_material(value, where, errors):
    if isinstance(value, str):
        key = value.strip().lower()
        if key in MATERIALS or key in COLORS:
            return
        hexpart = key.removeprefix("#")
        if len(hexpart) == 6 and all(c in "0123456789abcdef" for c in hexpart):
            return
        errors.append(f"{where}: unknown material '{value}'.{_suggest(key, MATERIALS)} "
                      f"Valid materials: {', '.join(MATERIALS)} "
                      f"(or a colour name / '#rrggbb').")
    elif isinstance(value, dict):
        _unknown_keys(value, _MATERIAL_KEYS, f"{where}.material", errors)
        if "color" in value:
            _check_color(value["color"], f"{where}.material", errors)
        for key in ("roughness", "metallic", "grain", "reflection"):
            if key in value and not (_is_number(value[key]) and 0 <= value[key] <= 1):
                errors.append(f"{where}.material: {key} must be a number 0..1, "
                              f"got {value[key]!r}. Example: \"{key}\": 0.2.")
    else:
        errors.append(f"{where}: material must be a preset name or an object, "
                      f"got {value!r}. Valid materials: {', '.join(MATERIALS)}.")


_ANIMATE_KEYS = {"to", "move", "spin", "bob", "cycles", "grow",
                 "when", "easing"}


def _validate_animate(value, where, errors):
    """Item "animate" object (object animation for make_video/CLI video).

    Messages are shaped so golden._structured() recovers the exact
    field (items[i].animate.to) plus a paste-able fix."""
    awhere = f"{where}.animate"
    example = '"animate": {"to": [3, 0, 2], "spin": 180}'
    if not isinstance(value, dict) or not value:
        errors.append(f"{awhere}: animate must be a non-empty object, "
                      f"got {value!r}. Example: {example}.")
        return
    _unknown_keys(value, _ANIMATE_KEYS, awhere, errors)
    if "to" in value and "move" in value:
        errors.append(f"{awhere}: move cannot be combined with to "
                      f"(absolute vs relative). Fix: keep one. "
                      f"Example: {example}.")
    if not any(k in value for k in ("to", "move", "spin", "bob", "grow")):
        errors.append(f"{awhere}: animate needs a motion (to, move, "
                      f"spin, bob or grow). Example: {example}.")
    for key in ("to", "move"):
        if key in value:
            _check_vec3(value[key], key, awhere, errors, "[3, 0, 2]")
    if "spin" in value and not _is_number(value["spin"]):
        _check_vec3(value["spin"], "spin", awhere, errors, "[0, 0, 180]")
    for key in ("bob", "cycles", "grow"):
        if key in value:
            _check_positive(value[key], key, awhere, errors,
                            f'"{key}": 0.3' if key == "bob"
                            else f'"{key}": 2')
    if "when" in value:
        when = value["when"]
        if (not isinstance(when, (list, tuple)) or len(when) != 2
                or not all(_is_number(v) for v in when)
                or not 0 <= when[0] < when[1]):
            errors.append(f"{awhere}: when must be [start, end] seconds "
                          f"with 0 <= start < end, got {when!r}. "
                          f"Example: \"when\": [0.5, 4.5].")
    if "easing" in value:
        _check_choice(str(value["easing"]).replace(" ", "_")
                      .replace("-", "_"), EASINGS, "easing", awhere, errors)


def _item_geometry(item):
    """(half_x, half_y, height) a validated item occupies, before rotate."""
    shape = item.get("shape", "box")
    size = item.get("size")
    if _is_number(size):
        size = [float(size)] * 3
    elif not (isinstance(size, (list, tuple)) and len(size) == 3):
        size = [item.get("width", 1.0), item.get("depth", 1.0),
                item.get("height", 1.0)]
    radius = item.get("radius", size[0] / 2 if shape in ("sphere", "ball") else 0.5)
    height = item.get("height", size[2])
    if shape in ("box", "cube", "prism", "roof"):
        half = (size[0] / 2, size[1] / 2, size[2])
    elif shape in ("sphere", "ball"):
        half = (radius, radius, 2 * radius)
    elif shape in ("torus", "ring"):
        tube = item.get("tube", 0.18)
        half = (radius + tube, radius + tube, 2 * tube)
    elif shape == "text":
        size_em = size[0] if _is_number(item.get("size")) \
            else item.get("height", 1.0)
        lines = str(item.get("text", "")).split("\n")
        half = (0.36 * size_em * max(len(ln) for ln in lines),
                item.get("depth", 0.2) / 2 + item.get("bevel", 0.0),
                size_em * len(lines))
    else:  # cylinder, cone, vase, column
        half = (radius, radius, height)
    scale = item.get("scale", 1.0)
    if _is_number(scale) and scale > 0:
        half = tuple(v * scale for v in half)
    elif isinstance(scale, (list, tuple)) and len(scale) == 3 \
            and all(_is_number(v) and v > 0 for v in scale):
        # Per-axis: x scales half_x, y scales half_y, z scales height.
        half = tuple(v * float(s) for v, s in zip(half, scale))
    return half


def _validate_item(item, index, errors, warnings):
    where = f"items[{index}]"
    if not isinstance(item, dict):
        errors.append(f"{where}: each item must be an object, got {item!r}. "
                      f"Example: {{\"shape\": \"box\", \"size\": [1, 1, 2], "
                      f"\"color\": \"red\", \"at\": [0, 0, 0]}}.")
        return
    _unknown_keys(item, _ITEM_KEYS, where, errors)
    if "animate" in item:
        _validate_animate(item["animate"], where, errors)
    shape = _check_choice(item.get("shape", "box"), SHAPES, "shape", where, errors)
    if "at" in item:
        at = _check_vec3(item["at"], "at", where, errors)
        if at is not None and at[2] < 0:
            warnings.append(f"{where}: at z={at[2]:g} is below the ground (z=0); "
                            f"the base will be buried.")
    if "rotate" in item:
        _check_vec3(item["rotate"], "rotate", where, errors, "[0, 0, 45]")
    if "color" in item:
        _check_color(item["color"], where, errors)
    if "material" in item:
        _check_material(item["material"], where, errors)
    if "size" in item:
        size = item["size"]
        if _is_number(size):
            _check_positive(size, "size", where, errors, '"size": 1')
        else:
            vec = _check_vec3(size, "size", where, errors, "[1, 1, 2]")
            if vec is not None and any(v <= 0 for v in vec):
                errors.append(f"{where}: size values must all be positive, "
                              f"got {size!r}. Example: \"size\": [1, 1, 2].")
    for key in ("radius", "height", "width", "depth", "tube"):
        if key in item:
            _check_positive(item[key], key, where, errors, f'"{key}": 0.5')
    if "scale" in item:
        _check_scale(item["scale"], where, errors)
    if shape in ("torus", "ring"):
        radius, tube = item.get("radius", 0.5), item.get("tube", 0.18)
        if _is_number(radius) and _is_number(tube) and tube >= radius:
            errors.append(f"{where}: torus tube ({tube:g}) must be smaller than "
                          f"radius ({radius:g}). Fix: \"radius\": {radius:g}, "
                          f"\"tube\": {round(radius / 3, 3):g}.")
    if "sides" in item:
        sides = item["sides"]
        if not isinstance(sides, int) or isinstance(sides, bool) or sides < 3:
            errors.append(f"{where}: sides must be an integer >= 3, "
                          f"got {sides!r}. Example: \"sides\": 24.")
    if "shadow" in item and not isinstance(item["shadow"], bool):
        errors.append(f"{where}: shadow must be true or false, "
                      f"got {item['shadow']!r}.")
    if "name" in item and not isinstance(item["name"], str):
        errors.append(f"{where}: name must be a string, got {item['name']!r}.")
    if shape == "text":
        if not isinstance(item.get("text"), str) or not item["text"].strip():
            errors.append(f"{where}: text shape needs \"text\": \"ASHEN\". "
                          f"Example: {{\"shape\": \"text\", \"text\": \"ASHEN\", "
                          f"\"size\": 1.4, \"depth\": 0.35, \"color\": \"gold\"}}.")
        for key in ("bevel", "letter_spacing", "word_spacing",
                    "line_spacing", "shear", "resolution"):
            if key in item and not _is_number(item[key]):
                errors.append(f"{where}: {key} must be a number, "
                              f"got {item[key]!r}.")
        if item.get("align", "center") not in ("left", "center", "right"):
            errors.append(f"{where}: align must be left|center|right, "
                          f"got {item.get('align')!r}.")
        if "font" in item and not isinstance(item["font"], str):
            errors.append(f"{where}: font must be a name or path string, "
                          f"got {item['font']!r}.")
    if "profile" in item:
        profile = item["profile"]
        ok = (isinstance(profile, list) and len(profile) >= 3 and all(
            isinstance(pt, list) and len(pt) == 2
            and all(_is_number(v) for v in pt) for pt in profile))
        if not ok:
            errors.append(f"{where}: profile must be at least 3 [x, z] points, "
                          f"got {profile!r}. Example: "
                          f"\"profile\": [[-1, 0], [1, 0], [0, 1]].")


def _validate_camera(spec, errors):
    camera = spec.get("camera", _DEFAULTS["camera"])
    cam = {"view": _DEFAULTS["camera"], "target": list(_DEFAULTS["target"]),
           "distance": _DEFAULTS["distance"], "fov": None, "eye": None}
    if isinstance(camera, str):
        cam["view"] = _check_choice(camera, CAMERAS, "camera view", "spec", errors) \
            or cam["view"]
    elif isinstance(camera, dict):
        _unknown_keys(camera, _CAMERA_KEYS, "camera", errors)
        if "view" in camera:
            cam["view"] = _check_choice(camera["view"], CAMERAS, "camera view",
                                        "camera", errors) or cam["view"]
        for key in ("target", "eye"):
            if key in camera:
                vec = _check_vec3(camera[key], key, "camera", errors)
                if vec is not None:
                    cam[key] = vec
        if "distance" in camera:
            dist = _check_positive(camera["distance"], "distance", "camera",
                                   errors, '"distance": 9')
            if dist is not None:
                cam["distance"] = dist
        if "fov" in camera:
            cam["fov"] = camera["fov"]
    else:
        errors.append(f"spec: camera must be a view name or an object, "
                      f"got {camera!r}. Valid views: {', '.join(CAMERAS)}.")
    # Top-level target/distance/fov override the camera object.
    if "target" in spec:
        vec = _check_vec3(spec["target"], "target", "spec", errors, "[0, 0, 0.7]")
        if vec is not None:
            cam["target"] = vec
    if "distance" in spec:
        dist = _check_positive(spec["distance"], "distance", "spec",
                               errors, '"distance": 9')
        if dist is not None:
            cam["distance"] = dist
    if "fov" in spec:
        cam["fov"] = spec["fov"]
    if cam["fov"] is not None and not (_is_number(cam["fov"]) and 1 < cam["fov"] < 175):
        errors.append(f"spec: fov must be between 1 and 175 degrees, "
                      f"got {cam['fov']!r}. Typical: 40 (normal), 55 (wide), 32 (close).")
    if cam["eye"] is not None and cam["eye"] == cam["target"]:
        errors.append("camera: eye and target are the same point. Fix: move eye "
                      "away, e.g. \"eye\": [4, -7, 3], \"target\": [0, 0, 0.7].")
    return cam


def validate_spec(spec):
    """Return (errors, warnings) for a spec dict; empty errors == valid."""
    errors, warnings = [], []
    if isinstance(spec, list):
        spec = {"items": spec}
    if not isinstance(spec, dict):
        return [f"Scene spec must be an object or a list of items, "
                f"got {type(spec).__name__}."], warnings
    _unknown_keys(spec, _TOP_KEYS, "spec", errors)
    if "name" in spec and not isinstance(spec["name"], str):
        errors.append(f"spec: name must be a string, got {spec['name']!r}.")

    items = spec.get("items", spec.get("objects"))
    if "items" in spec and "objects" in spec:
        errors.append("spec: use either \"items\" or \"objects\", not both.")
    if items is not None and not isinstance(items, list):
        errors.append(f"spec: items must be a list of objects, got {items!r}. "
                      f"Example: \"items\": [{{\"shape\": \"box\"}}].")
        items = None

    preset = None
    if "preset" in spec:
        preset = _check_choice(spec["preset"], SCENE_PRESETS, "scene preset",
                               "spec", errors)
        mixed = [k for k in ("items", "objects", "lighting", "ground",
                             "ground_size", "camera", "target", "distance", "fov")
                 if k in spec]
        if mixed:
            errors.append(f"spec: \"preset\" builds a ready-made scene and cannot "
                          f"be combined with {', '.join(mixed)}. Fix: drop the "
                          f"preset and list \"items\" yourself, or drop "
                          f"{', '.join(mixed)}.")
    elif "lighting" in spec:
        _check_choice(spec["lighting"], LIGHTING, "lighting preset", "spec", errors)
    if preset is None:
        if "ground" in spec and spec["ground"] is not None:
            _check_color(spec["ground"], "spec (ground)", errors)
        if "ground_size" in spec:
            _check_positive(spec["ground_size"], "ground_size", "spec",
                            errors, '"ground_size": 24')
        _validate_camera(spec, errors)

    film = spec.get("film")
    if film is not None:
        if not isinstance(film, dict):
            errors.append(f"spec: film must be an object, got {film!r}. "
                          'Example: "film": {"shot": "close_up", "move": "push"}.')
        else:
            _unknown_keys(film, _FILM_KEYS, "film", errors)
            if "shot" in film: _check_choice(_SHOT_ALIASES.get(str(film["shot"]).lower(), film["shot"]), SHOTS, "shot size", "film", errors)
            if "move" in film: _check_choice(film["move"], MOVES, "camera move", "film", errors)
            if "easing" in film: _check_choice(film["easing"], EASINGS, "easing", "film", errors)
            if "aspect" in film and str(film["aspect"]).lower() not in ASPECTS and ":" not in str(film["aspect"]):
                errors.append(f"film: unknown aspect {film['aspect']!r}. Valid aspects: {', '.join(ASPECTS)}.")
            for k in ("seconds", "lens_mm", "subject_height", "subject_width"):
                if k in film: _check_positive(film[k], k, "film", errors, f'"{k}": 2')
            if "fps" in film and not (_is_number(film["fps"]) and 1 <= film["fps"] <= 120):
                errors.append(f"film: fps must be 1..120, got {film['fps']!r}. Example: \"fps\": 24.")
    shots = spec.get("shots")
    if shots is not None:
        if not isinstance(shots, list) or not shots:
            errors.append('spec: shots must be a non-empty list. Example: "shots": [{"shot": "wide", "seconds": 4}].')
        else:
            for i, sh in enumerate(shots):
                if not isinstance(sh, dict):
                    errors.append(f"shots[{i}]: each shot must be an object, got {sh!r}.")
                    continue
                if "shot" in sh: _check_choice(_SHOT_ALIASES.get(str(sh["shot"]).lower(), sh["shot"]), SHOTS, "shot size", f"shots[{i}]", errors)
                if "move" in sh: _check_choice(sh["move"], MOVES, "camera move", f"shots[{i}]", errors)
                if "seconds" in sh: _check_positive(sh["seconds"], "seconds", f"shots[{i}]", errors, '"seconds": 4')
    for key in ("width", "height"):
        if key in spec:
            value = spec[key]
            if (not isinstance(value, int) or isinstance(value, bool)
                    or not 16 <= value <= 8192):
                errors.append(f"spec: {key} must be an integer 16..8192, "
                              f"got {value!r}. Example: \"{key}\": "
                              f"{1280 if key == 'width' else 720}.")
    if "output" in spec:
        output = spec["output"]
        if not isinstance(output, str) or not output.lower().endswith(".png"):
            errors.append(f"spec: output must be a .png path, got {output!r}. "
                          f"Example: \"output\": \"shot.png\".")

    if items:
        names = []
        for i, item in enumerate(items):
            _validate_item(item, i, errors, warnings)
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.append(item["name"])
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            warnings.append(f"spec: duplicate item name(s): {', '.join(dupes)}.")
        if len(items) > 500:
            warnings.append(f"spec: {len(items)} items is a lot; rendering may be slow.")
    elif preset is None and not errors:
        warnings.append("spec: no items and no preset -- this renders an empty "
                        "ground only. Add \"items\": [{\"shape\": \"sphere\"}] "
                        "or \"preset\": \"studio\".")
    return errors, warnings


def normalize_spec(spec):
    """Spec with defaults filled in. Raises SceneSpecError if invalid."""
    if isinstance(spec, list):
        spec = {"items": spec}
    errors, warnings = validate_spec(spec)
    if errors:
        raise SceneSpecError(f"Invalid scene spec ({len(errors)} error(s)):\n"
                             + "\n".join(f"  - {e}" for e in errors), errors)
    items = [dict(item) for item in (spec.get("items", spec.get("objects")) or [])]
    for item in items:
        item["shape"] = str(item.get("shape", "box")).strip().lower()
    camera = _validate_camera(spec, []) if "preset" not in spec else None
    return {
        "name": spec.get("name"),
        "preset": (str(spec["preset"]).strip().lower()
                   if "preset" in spec else None),
        "lighting": str(spec.get("lighting", _DEFAULTS["lighting"])).strip().lower(),
        "ground": spec.get("ground", _DEFAULTS["ground"]),
        "ground_size": float(spec.get("ground_size", _DEFAULTS["ground_size"])),
        "camera": camera,
        "width": spec.get("width", _DEFAULTS["width"]),
        "height": spec.get("height", _DEFAULTS["height"]),
        "output": spec.get("output", _DEFAULTS["output"]),
        "items": items,
        "video": spec.get("video"), "film": spec.get("film"),
        "shots": spec.get("shots"), "warnings": warnings,
    }




# Wave33 cold-import RAM: load_spec/check_spec/preview/film-plan and
# the whole CLI live in cli_extra.py, compiled only on first use.
# golden.make_scene needs only validate_spec/normalize_spec above,
# so a cold hero import never compiles the CLI.  Every name below
# re-exports from cli_easy exactly as before (PEP 562).
_LAZY_EXTRA = frozenset(
    {"load_spec", "_classify", "check_spec", "_preview_plan",
     "preview_spec", "film_plan", "_render_real", "build_parser",
     "_emit", "_fail", "_summary_lines"})


def _extra():
    """Import cli_extra: package, top-level, or by file path
    (cli_easy loaded via spec_from_file_location, dir not on
    sys.path).  The by-path arm first registers this module under
    its own name so cli_extra's ``from cli_easy import ...`` binds
    the very same SceneSpecError/etc. objects, not a second copy.
    Either way cli_extra gets _parent_globals = this module's dict,
    so main() resolves _render_real through here and a caller
    patching cli_easy._render_real is honoured exactly as before."""
    import importlib
    import sys
    if __package__:
        module = importlib.import_module(".cli_extra", __package__)
    elif "cli_extra" in sys.modules:
        module = sys.modules["cli_extra"]
    else:
        try:
            module = importlib.import_module("cli_extra")
        except ImportError:
            import importlib.util
            import types
            if "cli_easy" not in sys.modules:
                parent = types.ModuleType("cli_easy")
                parent.__dict__.update(globals())
                sys.modules["cli_easy"] = parent
                sys.modules.setdefault(__name__, parent)
            path = os.path.join(os.path.dirname(
                os.path.abspath(__file__)), "cli_extra.py")
            spec = importlib.util.spec_from_file_location(
                "cli_extra", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["cli_extra"] = module
            spec.loader.exec_module(module)
    module._parent_globals = globals()
    return module


def __getattr__(name):
    if name in _LAZY_EXTRA:
        value = getattr(_extra(), name)
        globals()[name] = value  # cache: later access skips __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_LAZY_EXTRA))


_VIDEO_USAGE = """usage: ashen-easy video scene.json [-o shot.mp4] [--seconds 5]
                       [--fps 24] [--width 640] [--height 360]
                       [--move orbit] [--dry-run] [--json]

Render a spec to mp4 (camera move + per-item "animate" object
animation). Settings may live in the spec's "video"/"film" object;
flags override them. --dry-run validates and prints the plan only
(no GPU/renderer needed). Exit 0 ok, 1 spec/render error, 2 usage."""


def _video_command(argv):
    import argparse
    parser = argparse.ArgumentParser(prog="ashen-easy video",
                                     description=_VIDEO_USAGE)
    parser.add_argument("spec", help="scene JSON path (or - for stdin)")
    parser.add_argument("-o", "--out", default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--move", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    spec = args.spec
    if spec == "-":
        spec = sys.stdin.read()
    try:
        if __package__:
            from . import golden
        else:  # run as a loose script: contrib/ is this file's parent
            contrib = os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))
            if contrib not in sys.path:
                sys.path.insert(0, contrib)
            from ashen_easy import golden
        result = golden.make_video(
            spec, args.out, seconds=args.seconds, fps=args.fps,
            width=args.width, height=args.height, move=args.move,
            dry_run=args.dry_run)
    except Exception as exc:  # EasyError/SceneSpecError/OSError: one line
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    elif result.get("dry_run"):
        print(f"dry-run: {result['frames']} frames, {result['seconds']}s "
              f"@ {result['fps']}fps, {result['width']}x{result['height']}, "
              f"move={result['move']}, animated items="
              f"{result.get('animated_items', 0)} -> {result['out']}")
    else:
        print(f"wrote {result['out']} ({result['frames']} frames, "
              f"{result['seconds']}s @ {result['fps']}fps, "
              f"{result.get('bytes', 0)} bytes)")
    return 0


def main(argv=None):
    """CLI entry: `video` is handled here, every other command is the
    cli_extra CLI exactly as before."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["video"]:
        return _video_command(argv[1:])
    if argv[:2] == ["help", "video"]:
        print(_VIDEO_USAGE)
        return 0
    return _extra().main(argv)


if __name__ == "__main__":
    sys.exit(main())
