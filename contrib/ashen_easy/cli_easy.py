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
sides, profile ([[x,z], ...] for prism/roof), name.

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

import argparse
import difflib
import json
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
              "profile", "name", "texture",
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


# ---------------------------------------------------------------------------
# Load / validate / normalise / preview
# ---------------------------------------------------------------------------
def load_spec(path):
    """Read a JSON scene spec from `path` ('-' = stdin). Raises SceneSpecError."""
    try:
        if path == "-":
            text = sys.stdin.read()
        else:
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
    except OSError as exc:
        raise SceneSpecError(f"Cannot read scene spec '{path}': {exc.strerror or exc}. "
                             f"Fix: check the path, e.g. `check scene.json`.") from exc
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SceneSpecError(
            f"'{path}' is not valid JSON: {exc.msg} at line {exc.lineno}, "
            f"column {exc.colno}. Fix that spot and re-run `check`.") from exc
    if isinstance(spec, list):
        spec = {"items": spec}
    if not isinstance(spec, dict):
        raise SceneSpecError(
            f"Scene spec must be a JSON object (or a list of items), got "
            f"{type(spec).__name__}. Example: {{\"items\": [{{\"shape\": \"sphere\"}}]}}.")
    return spec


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


def _classify(message):
    """Stable code for a validate_spec message (for structured check)."""
    text = message.lower()
    if "unknown key" in text:
        return "E_UNKNOWN_KEY"
    if "below the ground" in text:
        return "W_BELOW_GROUND"
    if "no items and no preset" in text:
        return "W_EMPTY_SCENE"
    if "size" in text or "radius" in text or "height" in text \
            or "positive number" in text:
        return "E_BAD_SIZE"
    if "must be three" in text or ": at " in text:
        return "E_BAD_POSITION"
    return "E_SPEC"


def check_spec(spec):
    """Structured check(): {ok, errors, warnings} with stable codes.

    Each entry is {code, message, suggestion} where suggestion is the
    'Did you mean ...?' target for unknown keys/names, else None. This is
    validate_spec() with machine-readable codes; messages are unchanged.
    """
    errors, warnings = validate_spec(spec)
    def entries(messages):
        out = []
        for message in messages:
            suggestion = None
            marker = "Did you mean '"
            if marker in message:
                suggestion = message.split(marker, 1)[1].split("'", 1)[0]
            out.append({"code": _classify(message), "message": message,
                        "suggestion": suggestion})
        return out
    return {"ok": not errors, "errors": entries(errors),
            "warnings": entries(warnings)}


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


def preview_spec(spec):
    """Dry-run summary of a spec: counts, approx bounds, render plan.

    Builds nothing, imports no renderer, writes no files.
    Raises SceneSpecError if the spec is invalid.
    """
    norm = normalize_spec(spec)
    items = norm["items"]
    by_shape = {}
    for item in items:
        by_shape[item["shape"]] = by_shape.get(item["shape"], 0) + 1
    if norm["preset"]:
        object_count = _PRESET_OBJECTS[norm["preset"]]
        bounds = None
    else:
        object_count = (0 if norm["ground"] is None else 1) + sum(
            3 if item["shape"] == "column" else 1 for item in items)
        bounds = None
        for item in items:
            at = item.get("at", [0, 0, 0])
            half_x, half_y, height = _item_geometry(item)
            lo = [at[0] - half_x, at[1] - half_y, at[2]]
            hi = [at[0] + half_x, at[1] + half_y, at[2] + height]
            bounds = [lo, hi] if bounds is None else [
                [min(bounds[0][i], lo[i]) for i in range(3)],
                [max(bounds[1][i], hi[i]) for i in range(3)]]
        if bounds is not None:
            bounds = {"min": [round(v, 4) for v in bounds[0]],
                      "max": [round(v, 4) for v in bounds[1]],
                      "note": "approx, ignoring rotate"}
    return {
        "ok": True,
        "name": norm["name"],
        "preset": norm["preset"],
        "lighting": None if norm["preset"] else norm["lighting"],
        "ground": None if norm["preset"] else norm["ground"],
        "camera": norm["camera"],
        "items": len(items),
        "by_shape": by_shape,
        "scene_objects": object_count,
        "bounds": bounds,
        "render": {"output": norm["output"], "width": norm["width"],
                   "height": norm["height"]},
        "warnings": norm["warnings"],
        "film": film_plan(spec) if norm.get("film") else None,
        "shots": ({"count": len(norm["shots"]),
                   "total_seconds": sum(float(x.get("seconds", 4)) for x in norm["shots"])}
                  if norm.get("shots") else None),
    }


def film_plan(spec):
    """Pure film plan from spec['film'] (no core import): camera numbers."""
    film = dict((spec or {}).get("film") or {})
    shot = _SHOT_ALIASES.get(str(film.get("shot", "medium")).strip().lower().replace(" ", "_"), str(film.get("shot", "medium")).strip().lower().replace(" ", "_"))
    fill, lens, view = _SHOT_FILL.get(shot, _SHOT_FILL["medium"])
    lens = float(film.get("lens_mm") or lens)
    fov = round(math.degrees(2 * math.atan(24.0 / (2 * lens))), 3)
    height = float(film.get("subject_height") or 1.8)
    distance = round((height / fill / 2) / math.tan(math.radians(fov) / 2), 3)
    aspect = str(film.get("aspect", "16:9"))
    ratios = {"16:9": 16/9, "9:16": 9/16, "1:1": 1, "4:5": .8, "4:3": 4/3,
              "3:2": 1.5, "2.39:1": 2.39, "2.35:1": 2.35, "1.85:1": 1.85,
              "21:9": 21/9, "vertical": 9/16, "shorts": 9/16, "reels": 9/16,
              "cinema": 2.39, "scope": 2.39, "square": 1, "portrait": .8,
              "widescreen": 16/9, "academy": 4/3}
    ratio = ratios.get(aspect.lower())
    if ratio is None and ":" in aspect:
        a, _, b = aspect.partition(":"); ratio = float(a) / float(b)
    ratio = ratio or 16 / 9
    h = 720; w = int(round(h * ratio)); w += w % 2
    seconds, fps = float(film.get("seconds", 4)), film.get("fps", 24)
    at = film.get("at") or [0, 0, 0]
    return {"shot": shot, "move": film.get("move", "still"), "view": view,
            "lens_mm": lens, "fov": fov, "distance": distance,
            "target": [at[0], at[1], round(at[2] + height * 0.55, 3)],
            "aspect": aspect, "width": w, "height": h,
            "seconds": seconds, "fps": fps,
            "frames": int(round(seconds * fps))}


# ---------------------------------------------------------------------------
# Real render (the only path that imports scene_easy / Ashen Core)
# ---------------------------------------------------------------------------
def _render_real(norm, output, width, height):
    """Build via scene_easy and render to PNG. Returns the output path."""
    try:
        from .scene_easy import make_scene, preset_scene, render_png
    except ImportError:
        # Run as a loose script: put contrib/ on the path and import the package.
        contrib = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if contrib not in sys.path:
            sys.path.insert(0, contrib)
        from ashen_easy.scene_easy import make_scene, preset_scene, render_png
    if norm["preset"]:
        scene_and_camera = preset_scene(norm["preset"])
    else:
        cam = norm["camera"]
        kwargs = {"lighting": norm["lighting"], "ground": norm["ground"],
                  "ground_size": norm["ground_size"], "target": tuple(cam["target"]),
                  "distance": cam["distance"], "fov": cam["fov"]}
        kwargs["camera"] = tuple(cam["eye"]) if cam["eye"] else cam["view"]
        scene_and_camera = make_scene(norm["items"], **kwargs)
    parent = os.path.dirname(os.path.abspath(output))
    os.makedirs(parent, exist_ok=True)
    return render_png(scene_and_camera, output, width=width, height=height)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        prog="ashen-easy",
        description="Check, preview and render ashen_easy JSON scene specs. "
                    "check/preview/render --dry-run never render or write files.")
    parser.add_argument("--version", action="version",
                        version=f"ashen-easy {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    def spec_arg(p):
        p.add_argument("spec", help="JSON scene spec file ('-' reads stdin)")
        p.add_argument("--json", action="store_true",
                       help="machine-readable JSON output")

    p = sub.add_parser("check", help="validate a spec, report every error")
    spec_arg(p)
    p = sub.add_parser("preview", help="dry-run summary: counts, bounds, plan")
    spec_arg(p)
    p = sub.add_parser("render", help="render a spec to PNG (needs Ashen Core)")
    spec_arg(p)
    p.add_argument("-o", "--output", help="output PNG (default: spec output)")
    p.add_argument("--width", type=int, help="image width (default: spec width)")
    p.add_argument("--height", type=int, help="image height (default: spec height)")
    p.add_argument("--dry-run", action="store_true",
                   help="validate and show the plan; write nothing")
    p = sub.add_parser("film", help="film plan (shot/move/lens) for a spec; renders nothing")
    spec_arg(p)
    p = sub.add_parser("presets", help="list preset vocabularies")
    p.add_argument("kind", nargs="?", default="all",
                   choices=["all"] + sorted(PRESETS),
                   help="which list (default: all)")
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p = sub.add_parser("help", help="show help, optionally for one command")
    p.add_argument("topic", nargs="?",
                   choices=["check", "preview", "render", "presets", "film"],
                   help="command to explain")
    return parser


def _emit(payload, as_json, human_lines):
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for line in human_lines:
            print(line)


def _fail(errors, as_json, warnings=()):
    if as_json:
        print(json.dumps({"ok": False, "errors": list(errors),
                          "warnings": list(warnings)}, indent=2))
    else:
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
    return 1


def _summary_lines(preview):
    lines = []
    if preview["preset"]:
        lines.append(f"preset: {preview['preset']}")
    else:
        cam = preview["camera"]
        view = f"eye {cam['eye']}" if cam["eye"] else cam["view"]
        lines += [f"lighting: {preview['lighting']}",
                  f"ground: {preview['ground']}",
                  f"camera: {view} distance={cam['distance']:g} "
                  f"target={cam['target']}"
                  + (f" fov={cam['fov']:g}" if cam["fov"] else "")]
        shapes = ", ".join(f"{k} x{v}" for k, v in sorted(preview["by_shape"].items()))
        lines.append(f"items: {preview['items']}" + (f" ({shapes})" if shapes else ""))
    lines.append(f"scene objects: {preview['scene_objects']} (incl. ground/parts)")
    if preview["bounds"]:
        b = preview["bounds"]
        lines.append(f"bounds (approx): min {b['min']}  max {b['max']}")
    r = preview["render"]
    lines.append(f"render plan: {r['output']}  {r['width']}x{r['height']}")
    lines += [f"warning: {w}" for w in preview["warnings"]]
    return lines


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "help":
        if args.topic:
            # Re-dispatch to the subparser's own --help.
            try:
                parser.parse_args([args.topic, "--help"])
            except SystemExit as exc:
                return int(exc.code or 0)
        parser.print_help()
        return 0
    if args.command == "presets":
        data = PRESETS if args.kind == "all" else {args.kind: PRESETS[args.kind]}
        _emit({"ok": True, "presets": data}, args.json,
              [f"{kind}: {', '.join(names)}" for kind, names in data.items()])
        return 0

    try:
        spec = load_spec(args.spec)
    except SceneSpecError as exc:
        return _fail(exc.errors, args.json)
    errors, warnings = validate_spec(spec)
    if errors:
        return _fail(errors, args.json, warnings)

    if args.command == "check":
        norm = normalize_spec(spec)
        what = (f"preset '{norm['preset']}'" if norm["preset"]
                else f"{len(norm['items'])} item(s)")
        _emit({"ok": True, "spec": args.spec, "items": len(norm["items"]),
               "preset": norm["preset"], "warnings": warnings}, args.json,
              [f"ok: {args.spec} is valid ({what})"]
              + [f"warning: {w}" for w in warnings])
        return 0

    preview = preview_spec(spec)
    if args.command == "film":
        plan = preview["film"] or film_plan(spec)
        _emit({"ok": True, "film": plan, "shots": preview["shots"]}, args.json,
              [f"shot: {plan['shot']}  move: {plan['move']}  lens: {plan['lens_mm']:g}mm"
               f"  fov: {plan['fov']:g}  distance: {plan['distance']:g}m",
               f"camera: {plan['view']} target={plan['target']}  "
               f"{plan['width']}x{plan['height']} ({plan['aspect']})  "
               f"{plan['frames']} frames @ {plan['fps']}fps"])
        return 0
    if args.command == "preview":
        _emit(preview, args.json, _summary_lines(preview))
        return 0

    # render
    norm = normalize_spec(spec)
    output = args.output or norm["output"]
    width = args.width if args.width is not None else norm["width"]
    height = args.height if args.height is not None else norm["height"]
    override_errors = []
    if not str(output).lower().endswith(".png"):
        override_errors.append(f"output must end in .png, got {output!r}. "
                               f"Example: -o shot.png.")
    for key, value in (("width", width), ("height", height)):
        if not 16 <= value <= 8192:
            override_errors.append(f"{key} must be 16..8192, got {value}.")
    if override_errors:
        return _fail(override_errors, args.json, warnings)
    preview["render"] = {"output": output, "width": width, "height": height}
    if args.dry_run:
        preview["dry_run"] = True
        _emit(preview, args.json,
              ["dry-run: valid, nothing rendered or written."]
              + _summary_lines(preview))
        return 0
    try:
        written = _render_real(norm, output, width, height)
    except Exception as exc:  # EasyError / renderer missing / IO: one clear line
        return _fail([f"render failed: {exc}"], args.json, warnings)
    _emit({"ok": True, "output": str(written), "width": width, "height": height,
           "warnings": warnings}, args.json,
          [f"rendered: {written} ({width}x{height})"]
          + [f"warning: {w}" for w in warnings])
    return 0


if __name__ == "__main__":
    sys.exit(main())
