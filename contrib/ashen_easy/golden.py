"""golden: THE one-call AI surface for ashen_easy. Start here.

    from ashen_easy import make_scene, make_video, check, preview, describe, help

    spec = {"lighting": "sunset", "camera": "hero", "items": [
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "material": "gold"}]}
    print(check(spec))            # {"ok": True, "errors": [], ...} never raises
    print(preview(spec))          # dry-run counts/bounds, renders nothing
    scene, camera = make_scene(spec)          # dict, list, JSON str or .json path
    make_video(spec, "shot.mp4", seconds=2, fps=12, move="orbit")

Units: metres, seconds, degrees. Z-up, ground top at z=0, ``at`` is the
object's base. Every error is an ``EasyError`` with ``.code/.what/.where/
.fix/.try_this`` and ``.to_dict()``. Video is capped at 720p (1280x720)
and 900 frames so one call stays light. Full docs: GOLDEN.md next to this
file; ``help()`` returns the same cheat sheet as text.
"""
from __future__ import annotations

import json
import math
import os
import sys
# Wave27 RAM: shutil/subprocess/tempfile import inside make_video
# (their only user) so check/make_scene stay light.

# Wave31 A20-2 RAM: cli_easy (46 KB) loads lazily on first
# check/preview/help/make_scene use, not at golden import; the
# module is cached in globals so later calls skip the import.
# (make_scene still loads it via normalize_spec -- no hero-peak
# claim; import-only and help-free processes stay lighter.)
def _cli():
    module = globals().get("_cli_module")
    if module is None:
        from . import cli_easy as module
        globals()["_cli_module"] = module
    return module

# Wave33 cold-import RAM: film names (camera_path/shot_plan/...)
# are NOT imported here -- they live in scene_film.py and load only
# on film/video/help use (see __getattr__ below), so a cold
# make_scene import never compiles them.
from .scene_easy import (
    COLORS, LIGHTING_PRESETS, MATERIAL_PRESETS, SHAPES,
    VIEW_PRESETS, EasyError, EasyScene, make_camera,
)
from .scene_easy import make_scene as _make_scene_items

__all__ = ["make_scene", "make_video", "check", "preview", "describe",
           "help", "help_easy", "load_spec", "fix_spec", "MOVES",
           "MAX_WIDTH", "MAX_HEIGHT", "MAX_FRAMES",
           "shot_plan", "shot_list", "camera_path", "storyboard",
           "plan_video", "SHOTS"]

MAX_WIDTH, MAX_HEIGHT, MAX_FRAMES = 1280, 720, 900
# MOVES/SHOTS re-export lazily from golden_extra (wave33 RAM).
_VIDEO_KEYS = {"seconds", "fps", "width", "height", "move", "output", "out",
               "aspect", "easing", "amount"}
_SPEC_KEYS = {"name", "preset", "lighting", "ground", "ground_size",
              "camera", "target", "distance", "fov", "width", "height",
              "output", "items", "objects", "video", "film", "shots"}
# Item "texture" may be one of these names (or an image path, or a real
# texture object from textures.py). A bare string used to pass check()
# and then fail the build -- the golden layer resolves it instead.
TEXTURE_NAMES = ("brick", "checker", "gradient", "noise", "solid")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tga")
_TRY = '{"items": [{"shape": "sphere", "radius": 0.6, "color": "red"}]}'


def _err(code, what, where, fix, try_this):
    return EasyError(f"{what}. Fix: {fix}. Try: {try_this}",
                     code=code, what=what, where=where, fix=fix,
                     try_this=try_this)


# --------------------------------------------------------------------------
# Spec loading: dict | list | JSON string | .json path | EasyScene
# --------------------------------------------------------------------------
def load_spec(spec):
    """Any accepted spec form -> plain dict. Raises structured EasyError."""
    if isinstance(spec, EasyScene):
        raise _err("E_SPEC_TYPE", "an EasyScene is already built, not a spec",
                   "spec", "call .build() on it, or pass a dict/list/JSON spec",
                   "make_scene([{'shape': 'sphere'}])")
    if isinstance(spec, (list, tuple)):
        return {"items": [dict(i) if isinstance(i, dict) else i for i in spec]}
    if isinstance(spec, dict):
        out = dict(spec)
        for key in ("items", "objects"):  # tuple of items = list of items
            if isinstance(out.get(key), tuple):
                out[key] = [dict(i) if isinstance(i, dict) else i
                            for i in out[key]]
        return out
    if isinstance(spec, (str, os.PathLike)):
        text = str(spec).strip()
        if text.startswith(("{", "[")):
            try:
                return load_spec(json.loads(text))
            except json.JSONDecodeError as exc:
                raise _err("E_JSON", f"invalid JSON spec ({exc})", "spec",
                           "fix the JSON syntax", _TRY) from exc
        if os.path.isfile(text):
            with open(text, encoding="utf-8") as fh:
                try:
                    return load_spec(json.load(fh))
                except json.JSONDecodeError as exc:
                    raise _err("E_JSON", f"invalid JSON in {text} ({exc})",
                               text, "fix the JSON syntax in that file",
                               _TRY) from exc
        raise _err("E_SPEC_PATH", f"spec path {text!r} does not exist", "spec",
                   "pass a dict, a JSON string, or an existing .json path",
                   "make_scene('scene.json')")
    raise _err("E_SPEC_TYPE",
               f"spec must be a dict, list, JSON string or .json path, "
               f"got {type(spec).__name__}", "spec",
               "pass one of those forms", _TRY)


def _merge_overrides(spec, overrides):
    """spec + keyword overrides -> plain dict (overrides win).

    make_scene(spec, lighting="sunset") works for every spec form, the
    same way make_video arguments override spec["video"]."""
    if not overrides:
        return load_spec(spec)
    bad = sorted(set(overrides) - _SPEC_KEYS)
    if bad:
        import difflib
        near = difflib.get_close_matches(bad[0], sorted(_SPEC_KEYS), n=1)
        raise _err("E_KWARG", f"unknown scene option(s) {bad}",
                   "make_scene",
                   f"use only {sorted(_SPEC_KEYS)}",
                   f"{near[0]}=..." if near else 'lighting="sunset"')
    merged = load_spec(spec)
    merged.update(overrides)
    return merged


def _texture_error(value, where):
    return _err(
        "E_TEXTURE", f"unknown texture {value!r}", where,
        f"use a texture name {list(TEXTURE_NAMES)}, an image path, or a "
        "texture object from ashen_easy.textures",
        '"texture": "brick"').to_dict()


def _item_problems(spec_dict):
    """Golden-layer item checks cli validation cannot see: texture
    strings (resolved at build) and tiny sphere/cone radii, whose
    default tessellation degenerates in the core mesher (raw
    ValueError at build). check() must catch both, never ok-then-fail."""
    problems = []
    items = spec_dict.get("items", spec_dict.get("objects")) or []
    if not isinstance(items, list):
        return problems
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        tex = item.get("texture")
        if isinstance(tex, str):
            name = tex.strip().lower()
            if name not in TEXTURE_NAMES and not (
                    name.endswith(_IMAGE_EXTS) and os.path.isfile(tex)):
                problems.append(_texture_error(tex, f"items[{i}].texture"))
        shape = str(item.get("shape", "")).strip().lower()
        radius = item.get("radius")
        if shape in ("sphere", "ball", "cone") and "sides" not in item \
                and isinstance(radius, (int, float)) \
                and not isinstance(radius, bool) and 0 < radius < 0.22:
            problems.append(_err(
                "E_TINY_SHAPE",
                f"{shape} radius {radius} is too small for its default "
                "tessellation (degenerate triangles at build)",
                f"items[{i}].radius",
                "add sides=16 for a small prop, or use radius >= 0.25",
                '"sides": 16').to_dict())
    return problems


def _resolve_textures(items):
    """Copy items, turning texture name/path strings into real textures."""
    out = []
    for i, item in enumerate(items):
        if isinstance(item, dict) and isinstance(item.get("texture"), str):
            item = dict(item)
            name = item["texture"].strip().lower()
            from . import textures as _tex
            if name in TEXTURE_NAMES:
                item["texture"] = getattr(_tex, name)()
            elif name.endswith(_IMAGE_EXTS) and os.path.isfile(item["texture"]):
                item["texture"] = _tex.load_texture(item["texture"])
            else:
                err = _texture_error(item["texture"], f"items[{i}].texture")
                raise EasyError(err["message"], code=err["code"],
                                what=err["what"], where=err["where"],
                                fix=err["fix"], try_this=err["try_this"])
        out.append(item)
    return out


def _structured(message):
    """One cli_easy validation string -> structured self-fix error dict.

    Every error gets a specific code, a field-precise ``where``
    (``items[0].scale``, ``lighting``, ``camera`` -- never just
    ``items[0]``/``spec`` when the field is known), a concrete ``fix``
    and a paste-able ``try_this`` mined from the message's own
    Did-you-mean / Valid / Fix / Example tail. No generic
    "edit the spec as the message says" placeholders."""
    import re
    where_raw, sep, body = message.partition(": ")
    if not sep:
        where_raw, body = "spec", message
    where_raw, body = where_raw.strip(), body.strip()
    mean_m = re.search(r"Did you mean '([^']+)'", body)
    mean = mean_m.group(1) if mean_m else None
    valid_m = re.search(r"Valid(?: keys)?: ([^.]+)\.", body)
    valid = valid_m.group(1).strip() if valid_m else None
    fix_m = re.search(r"Fix: (.+?)(?:\. Example:|\.$|$)", body)
    ex_m = re.search(r"Example: (.+)$", body)
    example = ex_m.group(1).strip().rstrip(".") if ex_m else None

    def join(field):
        if where_raw == "spec":
            return field
        if where_raw == "spec (ground)":
            return "ground"
        if where_raw == field or where_raw.endswith("." + field):
            return where_raw
        return f"{where_raw}.{field}"

    code, where, fix, try_this = "E_SPEC", where_raw, None, None

    key_m = re.search(r"unknown key '([^']+)'", body)
    unknown_m = re.search(r"unknown (\w+(?: \w+)?) '([^']*)'", body)
    if key_m:
        code, where = "E_UNKNOWN_KEY", join(key_m.group(1))
        fix = (f"rename '{key_m.group(1)}' to '{mean}'"
               if mean else f"remove '{key_m.group(1)}'; valid keys: {valid}")
        try_this = mean or (valid.split(",")[0].strip() if valid else _TRY)
    elif unknown_m:
        kind, value = unknown_m.group(1), unknown_m.group(2)
        code = "E_UNKNOWN_" + kind.upper().replace(" ", "_")
        field = {"lighting preset": "lighting", "camera view": "camera",
                 "scene preset": "preset"}.get(kind, kind)
        where = join(field)
        fix = (f"use '{mean}' instead of '{value}'" if mean
               else f"use one of: {valid}" if valid
               else f"replace '{value}' with a valid {kind}")
        try_this = mean or (valid.split(",")[0].strip() if valid else _TRY)
    elif body.startswith("scale must be"):
        code, where = "E_BAD_SCALE", join("scale")
        fix = ("use a positive number for uniform scale, or "
               "[x, y, z] positive numbers for per-axis scale")
        try_this = '"scale": [1, 0.15, 1]'
    elif "cannot be combined with" in body:
        code, where = "E_PRESET_MIXED", "preset"
        fix = ("drop the preset and list items yourself, or drop the "
               "keys it cannot combine with")
        try_this = '{"preset": "studio"}'
    elif "use either" in body and "not both" in body:
        code, where = "E_ITEMS_ALIAS", "items"
        fix = 'keep only one of "items" / "objects"'
        try_this = '"items": [{"shape": "sphere"}]'
    elif body.startswith("items must be a list"):
        code, where = "E_BAD_ITEMS", "items"
        fix = "make items a list of item objects"
        try_this = example or '"items": [{"shape": "box"}]'
    elif body.startswith("each item must be an object"):
        code, where = "E_BAD_ITEM", where_raw
        fix = "make each item an object with a shape"
        try_this = example or '{"shape": "box", "size": [1, 1, 2]}'
    elif "eye and target are the same point" in body:
        code, where = "E_BAD_CAMERA", "camera.eye"
        fix = "move eye away from target"
        try_this = '"eye": [4, -7, 3], "target": [0, 0, 0.7]'
    elif "tube" in body and "smaller than radius" in body:
        code, where = "E_BAD_TUBE", join("tube")
        fix = fix_m.group(1).strip() if fix_m else \
            "make tube smaller than radius (about radius / 3)"
        try_this = fix
    else:
        field_m = re.match(
            r"(\w+) (?:must be|values must|shape needs)", body)
        if field_m:
            field = field_m.group(1)
            where = join(field)
            if "positive number" in body or "values must all be positive" in body:
                code = "E_BAD_SIZE"
                fix = f"use a positive number for {field}"
            elif "three finite numbers" in body:
                code = "E_BAD_POSITION"
                fix = f"pass {field} as three finite numbers [x, y, z]"
            elif "number 0..1" in body:
                code = "E_BAD_MATERIAL"
                fix = f"keep {field} within 0..1"
            else:
                code = "E_BAD_" + field.upper()
                fix = body.split(". Example:")[0].rstrip(".")
            typical_m = re.search(r"Typical: (\d+)", body)
            try_this = (example or mean
                        or (valid.split(",")[0].strip() if valid else None)
                        or (typical_m.group(1) if typical_m else None)
                        or fix)
        elif body.startswith("Scene spec must be"):
            code, where = "E_SPEC_TYPE", "spec"
            fix = "pass a spec object, or a bare list of items"
            try_this = example or _TRY
    if fix is None:
        fix = (fix_m.group(1).strip().rstrip(".") if fix_m else
               body.split(". Example:")[0].rstrip("."))
    if try_this is None:
        try_this = example or mean or _TRY
    return {"code": code, "what": message, "where": where, "fix": fix,
            "try_this": try_this, "message": message}


# --------------------------------------------------------------------------
# check / preview / describe / help -- no rendering, no GPU
# --------------------------------------------------------------------------
def check(spec, **overrides):
    """Validate a spec. NEVER raises for a bad spec; returns a plain dict.

    {"ok": bool, "errors": [{code, what, where, fix, try_this, message}],
     "warnings": [...], "items": n, "video": {...}|None}
    Keyword overrides merge into the spec first: check(spec, lighting=...).
    """
    if isinstance(spec, EasyScene) and not overrides:
        animated = [str(s.get("name") or s.get("shape", "box"))
                    for s in getattr(spec, "_specs", [])
                    if isinstance(s, dict) and "animate" in s]
        return {"ok": True, "errors": [], "warnings": [],
                "items": len(spec), "animated_items": len(animated),
                "animated": animated, "video": None}
    try:
        spec_dict = _merge_overrides(spec, overrides)
    except EasyError as exc:
        return {"ok": False, "errors": [exc.to_dict()], "warnings": [],
                "items": 0, "video": None}
    errors, warnings = _cli().validate_spec(spec_dict)
    structured = [_structured(e) for e in errors] + _item_problems(spec_dict)
    video = None
    if "video" in spec_dict:
        from .golden_extra import _video_errors, _video_of
        try:
            video = _video_of(spec_dict, {})
            structured += _video_errors(video)
        except EasyError as exc:
            structured.append(exc.to_dict())
    items = spec_dict.get("items", spec_dict.get("objects")) or []
    film = shots = None
    if isinstance(spec_dict.get("film"), dict) and not structured:
        from .scene_film import shot_plan
        f = spec_dict["film"]
        try:
            film = shot_plan(f.get("shot", "medium"),
                             subject_height=f.get("subject_height", 1.8),
                             subject_width=f.get("subject_width"),
                             aspect=f.get("aspect", "16:9"),
                             lens_mm=f.get("lens_mm"), at=f.get("at", (0, 0, 0)))
            film.update(move=f.get("move", "still"),
                        seconds=f.get("seconds", 4), fps=f.get("fps", 24))
        except EasyError as exc:
            structured.append(exc.to_dict())
    if spec_dict.get("shots") and not structured:
        from .scene_film import shot_list
        try:
            shots = shot_list(spec_dict["shots"],
                              fps=(spec_dict.get("film") or {}).get("fps", 24))
        except EasyError as exc:
            structured.append(exc.to_dict())
    animated = [str(i.get("name") or i.get("shape", "box"))
                for i in items if isinstance(i, dict) and "animate" in i] \
        if isinstance(items, list) else []
    return {"ok": not structured, "errors": structured,
            "warnings": list(warnings),
            "items": len(items) if isinstance(items, list) else 0,
            "animated_items": len(animated), "animated": animated,
            "video": video, "film": film, "shots": shots}


# --------------------------------------------------------------------------
# make_scene -- one call, every spec form
# --------------------------------------------------------------------------
def _build(spec_dict):
    """Validated spec dict -> (scene, camera, cam_info)."""
    norm = _cli().normalize_spec(spec_dict)
    if norm["preset"]:
        from .scene_easy import preset_scene  # lazy (wave33 RAM)
        scene, camera = preset_scene(norm["preset"])
        return scene, camera, {"target": (0, 0, 0.7), "eye": tuple(camera.eye),
                               "fov": getattr(camera, "fov", 40) or 40}
    cam = dict(norm["camera"])
    film = spec_dict.get("film")
    if isinstance(film, dict) and film.get("shot"):
        from .scene_film import shot_plan
        plan = shot_plan(film["shot"],
                         subject_height=film.get("subject_height", 1.8),
                         subject_width=film.get("subject_width"),
                         aspect=film.get("aspect", "16:9"),
                         lens_mm=film.get("lens_mm"), at=film.get("at", (0, 0, 0)))
        if "camera" not in spec_dict:
            cam["view"] = plan["view"]
        if "target" not in spec_dict:
            cam["target"] = plan["target"]
        if "distance" not in spec_dict:
            cam["distance"] = plan["distance"]
        if "fov" not in spec_dict:
            cam["fov"] = plan["fov"]
    kwargs = {"lighting": norm["lighting"], "ground": norm["ground"],
              "ground_size": norm["ground_size"],
              "target": tuple(cam["target"]), "distance": cam["distance"],
              "fov": cam["fov"]}
    kwargs["camera"] = tuple(cam["eye"]) if cam["eye"] else cam["view"]
    scene, camera = _make_scene_items(_resolve_textures(norm["items"]),
                                      **kwargs)
    return scene, camera, {"target": tuple(cam["target"]),
                           "eye": tuple(camera.eye),
                           "fov": cam["fov"] or VIEW_PRESETS.get(
                               cam["view"], {}).get("fov", 40)}


def make_scene(spec=None, **scene_kwargs):
    """THE one call: spec in, (real Scene, real Camera) out.

    make_scene([{"shape": "sphere", "color": "red"}], lighting="sunset")
    make_scene({"items": [...], "lighting": "sunset", "camera": "hero"})
    make_scene(spec, camera="low")   # overrides merge into any spec form
    make_scene('scene.json')  /  make_scene('{"items": [...]}')
    """
    if spec is None:
        spec = []
    if isinstance(spec, EasyScene):
        if scene_kwargs:
            raise _err("E_KWARG", "an EasyScene is already configured; "
                       "overrides cannot change it", "make_scene",
                       "set lighting/camera on the EasyScene itself",
                       "shot.camera('low'); make_scene(shot)")
        return spec.build()
    _builder_keys = {"lighting", "camera", "ground", "ground_size",
                     "target", "distance", "fov"}
    if isinstance(spec, (list, tuple)) and (
            set(scene_kwargs) <= _builder_keys
            or set(scene_kwargs) - _builder_keys - _SPEC_KEYS):
        # Direct builder path: richest self-fix errors, no spec wrapping.
        problems = _item_problems({"items": list(spec)})
        if problems:
            first = problems[0]
            raise EasyError(first["message"], code=first["code"],
                            what=first["what"], where=first["where"],
                            fix=first["fix"], try_this=first["try_this"])
        return _make_scene_items(_resolve_textures(list(spec)),
                                 **scene_kwargs)
    result = check(spec, **scene_kwargs)
    if not result["ok"]:
        first = result["errors"][0]
        raise EasyError(
            f"Invalid spec ({len(result['errors'])} error(s)). "
            f"First: {first['message']} (run check(spec) for all of them)",
            code=first["code"], what=first["what"], where=first["where"],
            fix=first["fix"], try_this=first["try_this"])
    scene, camera, _ = _build(_merge_overrides(spec, scene_kwargs))
    return scene, camera




# --------------------------------------------------------------------------
# Object animation + video. A spec item may carry one "animate" dict
# (scene_easy.validate_animate): to/move/spin/bob/grow over an optional
# "when" window. make_scene shows the t=0 pose; make_video below moves
# the objects AND the camera. Specs without "animate" delegate to the
# golden_extra implementation unchanged.
# --------------------------------------------------------------------------
_ANIMATION_HELP = """Object animation: one "animate" dict on an item, then make_video.
  {"shape": "box", "at": [-3, 0, 0], "name": "crate",
   "animate": {"to": [3, 0, 2], "spin": 180, "when": [0.5, 4.5]}}
  {"shape": "sphere", "at": [0, 0, 1], "animate": {"bob": 0.3}}
  to=[x,y,z]   base glides from "at" to there (move=[dx,dy,dz] relative)
  spin=deg     extra rotation (number = around z, [x,y,z] per axis)
  bob=m        sine up/down, amplitude m ("cycles" bobs, default 2)
  grow=f       scale multiplier glides 1 -> f
  when=[s,e]   start/end seconds (default: the whole video)
  easing=      linear|ease_in|ease_out|ease_in_out|smooth
  make_video(spec, "film.mp4", seconds=5, fps=24, move="orbit")
  moves objects + camera together; dry_run=True / plan_video(spec)
  returns the plan (incl. animated_items) and renders nothing.
  CLI: cli_easy.py video scene.json -o film.mp4 --seconds 5
  A still (make_scene/render_png) shows the t=0 pose."""


def help(topic=None):  # noqa: A001 - the easy name is the point
    """Cheat sheet as text; help('animation') = object animation."""
    key = str(topic).strip().lower().replace(" ", "_") if topic else None
    if key in ("animation", "animate", "object_animation", "objects"):
        return _ANIMATION_HELP
    from . import golden_extra
    text = golden_extra.help(topic)
    if key is None:
        text += "\n  help('animation') = per-item object animation"
    elif key in ("video", "videos", "movie"):
        text += ('\n  Objects move too: item "animate": '
                 '{"to": [3, 0, 2], "spin": 180} -- help(\'animation\').')
    return text


help_easy = help


def _animated_names(spec_dict):
    items = spec_dict.get("items", spec_dict.get("objects")) or []
    return [str(i.get("name") or i.get("shape", "box"))
            for i in items if isinstance(i, dict) and "animate" in i]


def make_video(spec, out=None, *, seconds=None, fps=None, width=None,
               height=None, move=None, dry_run=False, keep_frames=False):
    """THE one call for film: spec in, mp4 out (camera + objects move).

    make_video(spec, "film.mp4", seconds=5, fps=24, move="orbit")
    Per-item "animate" dicts (help('animation')) animate the objects;
    settings may live in spec["video"]/spec["film"], arguments win.
    dry_run=True validates and returns the plan, rendering nothing.
    Result: {"ok", "out", "frames", "fps", "seconds", "width",
    "height", "move", "animated_items", "animated", "bytes"}."""
    from . import golden_extra
    if isinstance(spec, EasyScene):
        animated = [str(s.get("name") or s.get("shape", "box"))
                    for s in getattr(spec, "_specs", [])
                    if isinstance(s, dict) and "animate" in s]
        if not animated:
            return golden_extra.make_video(
                spec, out, seconds=seconds, fps=fps, width=width,
                height=height, move=move, dry_run=dry_run,
                keep_frames=keep_frames)
        spec = spec.spec()  # plain dict, "animate" preserved per item
    spec_dict = load_spec(spec)
    animated = _animated_names(spec_dict)
    if not animated:
        return golden_extra.make_video(
            spec_dict, out, seconds=seconds, fps=fps, width=width,
            height=height, move=move, dry_run=dry_run,
            keep_frames=keep_frames)
    result = check(spec_dict)
    if not result["ok"]:
        first = result["errors"][0]
        raise EasyError(
            f"Invalid spec ({len(result['errors'])} error(s)). "
            f"First: {first['message']} (run check(spec) for all of them)",
            code=first["code"], what=first["what"], where=first["where"],
            fix=first["fix"], try_this=first["try_this"])
    video = golden_extra._video_of(
        spec_dict, {"seconds": seconds, "fps": fps, "width": width,
                    "height": height, "move": move, "out": out})
    errs = golden_extra._video_errors(video)
    if errs:
        first = errs[0]
        raise EasyError(first["message"], code=first["code"],
                        what=first["what"], where=first["where"],
                        fix=first["fix"], try_this=first["try_this"])
    frames = max(1, int(round(video["seconds"] * video["fps"])))
    plan = {"ok": True, "out": str(video["out"]), "frames": frames,
            "fps": video["fps"], "seconds": video["seconds"],
            "width": video["width"], "height": video["height"],
            "move": video["move"], "aspect": video.get("aspect"),
            "easing": video.get("easing"),
            "animated_items": len(animated), "animated": animated}
    if dry_run:
        return dict(plan, dry_run=True)
    import shutil
    import subprocess
    import tempfile
    if shutil.which("ffmpeg") is None:
        raise _err("E_FFMPEG", "ffmpeg not found on PATH", "make_video",
                   "install ffmpeg, or use dry_run=True for the plan",
                   "make_video(spec, dry_run=True)")
    golden_extra._ensure_core_on_path()
    try:
        from ashen_core.output import save_png
        from ashen_core.renderer import Renderer
    except Exception as exc:
        raise _err("E_RENDERER",
                   f"Ashen renderer unavailable ({exc})", "make_video",
                   "run in the Python that has Ashen Core's dependencies "
                   "(moderngl, Pillow); check()/preview()/make_scene() "
                   "work without them",
                   "make_video(spec, dry_run=True)") from exc
    from .scene_easy import animated_items
    from .scene_film import camera_path
    _, _, cam_info = _build(spec_dict)
    items = spec_dict.get("items", spec_dict.get("objects")) or []
    out_path = os.path.abspath(str(video["out"]))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    frames_dir = tempfile.mkdtemp(prefix="ashen_easy_frames_")
    try:
        path = camera_path(video["move"], eye=cam_info["eye"],
                           target=cam_info["target"],
                           seconds=video["seconds"], fps=int(video["fps"]),
                           easing=video.get("easing") or "ease_in_out",
                           amount=video.get("amount"), fov=cam_info["fov"])
        with Renderer(width=video["width"],
                      height=video["height"]) as renderer:
            for i in range(frames):
                t = video["seconds"] * i / (frames - 1) if frames > 1 else 0.0
                frame_spec = dict(spec_dict)
                frame_spec["items"] = animated_items(
                    items, t, video["seconds"])
                frame_spec.pop("objects", None)
                scene, _, _ = _build(frame_spec)
                step = path[min(i, len(path) - 1)]
                camera = make_camera(eye=tuple(step["eye"]),
                                     target=tuple(step["target"]),
                                     fov=step["fov"])
                rgb = renderer.render(scene, camera)
                save_png(os.path.join(frames_dir, f"{i:06d}.png"), rgb)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-framerate", str(video["fps"]),
               "-i", os.path.join(frames_dir, "%06d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
               "-movflags", "+faststart", out_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.isfile(out_path):
            raise _err("E_ENCODE",
                       f"ffmpeg failed: {(proc.stderr or '')[-500:]}",
                       "make_video", "check the output path is writable",
                       'make_video(spec, "shot.mp4")')
    finally:
        if not keep_frames:
            shutil.rmtree(frames_dir, ignore_errors=True)
        else:
            plan["frames_dir"] = frames_dir
    return dict(plan, bytes=os.path.getsize(out_path))


def plan_video(spec, out=None, **kw):
    """Dry-run video plan (frames/move/animated items); renders nothing."""
    return make_video(spec, out, dry_run=True, **kw)


# Wave33 cold-import RAM: preview/describe/fix_spec live in
# golden_extra.py, film helpers in scene_film.py; both compile only
# on first use, never on the make_scene hero path.  Every name below
# re-exports from golden exactly as before (PEP 562).
_LAZY_SIBLINGS = {}
for _sib, _names in (
        ("golden_extra", ("fix_spec", "preview", "describe",
                          "storyboard", "MOVES", "SHOTS",
                          "_video_of", "_video_errors")),
        ("scene_film", ("shot_plan", "shot_list", "camera_path"))):
    for _name in _names:
        _LAZY_SIBLINGS[_name] = _sib
del _sib, _names, _name


def __getattr__(name):
    sibling = _LAZY_SIBLINGS.get(name)
    if sibling is not None:
        import importlib
        value = getattr(importlib.import_module(f".{sibling}", __package__),
                        name)
        globals()[name] = value  # cache: later access skips __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SIBLINGS))
