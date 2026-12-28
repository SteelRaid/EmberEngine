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
import shutil
import subprocess
import sys
import tempfile

from . import cli_easy as _cli
from .scene_easy import (
    CAMERA_MOVES, COLORS, LIGHTING_PRESETS, MATERIAL_PRESETS, SHAPES,
    SHOT_SIZES, VIEW_PRESETS, EasyError, EasyScene, camera_path,
    cheat_sheet, film_help, lens_to_fov, make_camera, preset_scene,
    resolution_for, shot_list, shot_plan,
)
from .scene_easy import make_scene as _make_scene_items

__all__ = ["make_scene", "make_video", "check", "preview", "describe",
           "help", "help_easy", "load_spec", "fix_spec", "MOVES",
           "MAX_WIDTH", "MAX_HEIGHT", "MAX_FRAMES",
           "shot_plan", "shot_list", "camera_path", "storyboard",
           "plan_video", "SHOTS"]

MAX_WIDTH, MAX_HEIGHT, MAX_FRAMES = 1280, 720, 900
MOVES = CAMERA_MOVES
SHOTS = tuple(SHOT_SIZES)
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


def _video_of(spec_dict, overrides):
    video = dict(spec_dict.get("video") or {})
    if not isinstance(video, dict):
        raise _err("E_VIDEO", f'"video" must be an object, got {video!r}',
                   "video", "use an object of video settings",
                   '"video": {"seconds": 2, "fps": 12, "move": "orbit"}')
    bad = set(video) - _VIDEO_KEYS
    if bad:
        raise _err("E_VIDEO_KEY", f"unknown video key(s) {sorted(bad)}",
                   "video", f"use only {sorted(_VIDEO_KEYS)}",
                   '"video": {"seconds": 2, "fps": 12}')
    film = spec_dict.get("film") or {}
    if isinstance(film, dict):  # film words feed video defaults
        for k in ("seconds", "fps", "move", "aspect", "easing"):
            if k in film and k not in video:
                video[k] = film[k]
    video.update({k: v for k, v in overrides.items() if v is not None})
    if video.get("aspect") and "width" not in video and "height" not in video:
        try:
            w, h = resolution_for(video["aspect"], height=720)
            video["width"], video["height"] = min(w, MAX_WIDTH), min(h, MAX_HEIGHT)
            video["width"] -= video["width"] % 2; video["height"] -= video["height"] % 2
        except EasyError:
            pass  # _video_errors / check reports it via film validation
    for key in ("width", "height"):  # JSON generators emit 640.0
        if isinstance(video.get(key), float) and video[key].is_integer():
            video[key] = int(video[key])
    return {
        "seconds": video.get("seconds", 2.0),
        "fps": video.get("fps", 12),
        "width": video.get("width", 640),
        "height": video.get("height", 360),
        "move": str(video.get("move", "orbit")).strip().lower().replace(" ", "_"),
        "out": video.get("out") or video.get("output") or "ashen.mp4",
        "aspect": video.get("aspect"), "easing": video.get("easing", "ease_in_out"),
        "amount": video.get("amount"),
    }


def _video_errors(v):
    errs = []

    def add(what, where, fix, try_this):
        errs.append(_err("E_VIDEO", what, where, fix, try_this).to_dict())

    if isinstance(v["seconds"], bool) \
            or not isinstance(v["seconds"], (int, float)) \
            or not 0 < v["seconds"] <= 60:
        add(f"seconds must be a number in (0, 60], got {v['seconds']!r}",
            "video.seconds", "pick a short duration", "seconds=2")
    if isinstance(v["fps"], bool) \
            or not isinstance(v["fps"], (int, float)) \
            or not 1 <= v["fps"] <= 60:
        add(f"fps must be a number in [1, 60], got {v['fps']!r}",
            "video.fps", "pick a frame rate", "fps=12")
    for key, cap in (("width", MAX_WIDTH), ("height", MAX_HEIGHT)):
        if not isinstance(v[key], int) or isinstance(v[key], bool) \
                or not 16 <= v[key] <= cap:
            add(f"{key} must be an integer 16..{cap} (720p cap), "
                f"got {v[key]!r}", f"video.{key}",
                f"stay at or under {cap}", f"{key}={640 if key == 'width' else 360}")
    if v["move"] not in MOVES:
        add(f"unknown camera move {v['move']!r}", "video.move",
            f"use one of {', '.join(MOVES)}", 'move="orbit"')
    if not str(v["out"]).lower().endswith((".mp4", ".mov", ".webm", ".mkv")):
        add(f"video output must end .mp4/.mov/.webm/.mkv, got {v['out']!r}",
            "video.out", "rename the output", 'out="shot.mp4"')
    if not errs:
        frames = int(round(v["seconds"] * v["fps"]))
        if frames > MAX_FRAMES:
            add(f"{frames} frames exceeds the {MAX_FRAMES}-frame light cap",
                "video", "lower seconds or fps", "seconds=2, fps=12")
        if v["width"] % 2 or v["height"] % 2:
            add("width and height must be even for H.264", "video",
                "round both to even numbers", "width=640, height=360")
    return errs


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
        return {"ok": True, "errors": [], "warnings": [],
                "items": len(spec), "video": None}
    try:
        spec_dict = _merge_overrides(spec, overrides)
    except EasyError as exc:
        return {"ok": False, "errors": [exc.to_dict()], "warnings": [],
                "items": 0, "video": None}
    errors, warnings = _cli.validate_spec(spec_dict)
    structured = [_structured(e) for e in errors] + _item_problems(spec_dict)
    video = None
    if "video" in spec_dict:
        try:
            video = _video_of(spec_dict, {})
            structured += _video_errors(video)
        except EasyError as exc:
            structured.append(exc.to_dict())
    items = spec_dict.get("items", spec_dict.get("objects")) or []
    film = shots = None
    if isinstance(spec_dict.get("film"), dict) and not structured:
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
        try:
            shots = shot_list(spec_dict["shots"],
                              fps=(spec_dict.get("film") or {}).get("fps", 24))
        except EasyError as exc:
            structured.append(exc.to_dict())
    return {"ok": not structured, "errors": structured,
            "warnings": list(warnings),
            "items": len(items) if isinstance(items, list) else 0,
            "video": video, "film": film, "shots": shots}


def fix_spec(spec):
    """Apply the unambiguous self-fixes check() suggests. Never guesses.

    Only close "did you mean" typos are repaired (unknown key renamed,
    unknown shape/color/material/lighting/camera/preset value replaced
    -- similarity >= 0.72, so "midnight" lighting is NOT silently
    turned into "morning"). Everything else is left in ``errors`` for
    the agent to decide. The input is not mutated; a bare item list
    comes back as ``{"items": [...]}``.

        fixed = fix_spec({"items": [{"shape": "sphre", "colour": "red"}]})
        assert fixed["ok"] and fixed["applied"]
        scene, camera = make_scene(fixed["spec"])

    Returns {"ok", "spec", "applied": [{code, where, from, to}],
    "errors", "warnings"} -- ``ok`` is check(fixed spec)["ok"]."""
    import copy
    import difflib
    import re
    try:
        current = copy.deepcopy(load_spec(spec))
    except EasyError as exc:
        return {"ok": False, "spec": None, "applied": [],
                "errors": [exc.to_dict()], "warnings": []}

    def parent_of(where):
        """(parent dict, field) for a structured where path, or (None, _)."""
        m = re.fullmatch(r"items\[(\d+)\](?:\.(\w+))?(?:\.(\w+))?", where)
        if m:
            items = current.get("items", current.get("objects")) or []
            idx = int(m.group(1))
            if idx >= len(items) or not isinstance(items[idx], dict):
                return None, None
            node = items[idx]
            if m.group(3):
                node = node.get(m.group(2))
                return (node, m.group(3)) if isinstance(node, dict) \
                    else (None, None)
            return node, m.group(2)
        m = re.fullmatch(r"(\w+)(?:\.(\w+))?", where)
        if m:
            if m.group(2):
                node = current.get(m.group(1))
                return (node, m.group(2)) if isinstance(node, dict) \
                    else (None, None)
            return current, m.group(1)
        return None, None

    applied = []
    for _round in range(8):  # one rename can unmask the next typo
        result = check(current)
        if result["ok"]:
            break
        progress = False
        for err in result["errors"]:
            mean = re.search(r"Did you mean '([^']+)'", err["message"])
            old_m = re.search(r"unknown (?:\w+(?: \w+)?) '([^']*)'",
                              err["message"])
            if not mean or not old_m:
                continue
            old, new = old_m.group(1), mean.group(1)
            if difflib.SequenceMatcher(None, old, new).ratio() < 0.72:
                continue  # a guess, not a typo: leave it for the agent
            parent, field = parent_of(err["where"])
            if parent is None or field is None:
                continue
            if err["code"] == "E_UNKNOWN_KEY":
                if old not in parent or new in parent:
                    continue
                parent[new] = parent.pop(old)
            else:
                if parent.get(field) != old:
                    continue
                parent[field] = new
            applied.append({"code": err["code"], "where": err["where"],
                            "from": old, "to": new})
            progress = True
        if not progress:
            break
    result = check(current)
    return {"ok": result["ok"], "spec": current, "applied": applied,
            "errors": result["errors"], "warnings": result["warnings"]}


def preview(spec, **overrides):
    """Dry-run summary (counts, bounds, render/video plan). Renders nothing.

    Raises structured EasyError if the spec is invalid -- run check() first
    if you want every error at once instead of an exception.
    """
    if isinstance(spec, EasyScene) and not overrides:
        info = describe(spec)
        built, _ = spec.build()  # count real scene objects, like a spec
        return dict(info, ok=True, items=len(spec), video=None,
                    warnings=[], objects=len(built.objects),
                    scene_objects=len(built.objects))
    result = check(spec, **overrides)
    if not result["ok"]:
        first = result["errors"][0]
        raise EasyError(
            f"Invalid spec ({len(result['errors'])} error(s)). "
            f"First: {first['message']}",
            code=first["code"], what=first["what"], where=first["where"],
            fix=first["fix"], try_this=first["try_this"])
    spec_dict = _merge_overrides(spec, overrides)
    summary = _cli.preview_spec(spec_dict)
    summary["objects"] = summary["scene_objects"]  # alias, both spellings
    summary["video"] = result["video"]
    if result["video"]:
        v = result["video"]
        summary["video"] = dict(v, frames=int(round(v["seconds"] * v["fps"])))
    summary["film"] = result.get("film") or summary.get("film")
    summary["shots"] = result.get("shots") or summary.get("shots")
    return summary


def describe(thing, **overrides):
    """Plain-dict summary of a spec, an EasyScene, or a (scene, camera).

    Object count is under both "objects" and "scene_objects" in every
    form, so code written against one form works against the others."""
    if isinstance(thing, EasyScene) and not overrides:
        info = dict(thing.describe(), kind="EasyScene")
        info["scene_objects"] = info["objects"]
        return info
    if isinstance(thing, (tuple, list)) and len(thing) == 2 \
            and hasattr(thing[0], "objects") and hasattr(thing[1], "eye"):
        if overrides:
            raise _err("E_KWARG", "a built (scene, camera) takes no "
                       "overrides", "describe",
                       "describe the spec with overrides instead",
                       "describe(spec, lighting='sunset')")
        scene, camera = thing
        return {"kind": "built", "objects": len(scene.objects),
                "scene_objects": len(scene.objects),
                "camera_eye": list(camera.eye),
                "sun_direction": list(scene.sun.direction),
                "ambient": scene.ambient}
    summary = preview(thing, **overrides)
    spec_dict = _merge_overrides(thing, overrides)
    items = spec_dict.get("items", spec_dict.get("objects")) or []
    summary["kind"] = "spec"
    summary["labels"] = [str(i.get("name") or i.get("shape", "box"))
                         for i in items if isinstance(i, dict)]
    return summary


def help(topic=None):  # noqa: A001 - the easy name is the point
    """Cheat sheet as text. help('video'|'json'|'errors'|'shapes'|...)."""
    topics = {
        "video": ("make_video(spec, 'shot.mp4', seconds=2, fps=12, "
                  "width=640, height=360, move='orbit')  # any move in help('moves')\n"
                  "  Caps: 1280x720, 900 frames. dry_run=True returns the "
                  "plan and renders nothing.\n"
                  "  Or put \"video\": {\"seconds\": 2, \"fps\": 12} in the JSON spec."),
        "json": ("Spec = dict, list of items, JSON string, or .json path:\n"
                 '  {"lighting": "sunset", "ground": "sand", "camera": "hero",\n'
                 '   "items": [{"shape": "sphere", "radius": 0.6, '
                 '"at": [0,0,1], "color": "gold"}],\n'
                 '   "video": {"seconds": 2, "fps": 12, "move": "orbit"}}\n'
                 '  Or {"preset": "studio"|"sunset"|"colonnade"|"product"}.'),
        "errors": ("check(spec) never raises: {'ok', 'errors': [{code, what, "
                   "where, fix, try_this}], 'warnings'} -- where is the "
                   "exact field (items[0].scale), try_this is paste-able.\n"
                   "Raised errors are EasyError with the same fields + "
                   ".to_dict(). fix_spec(spec) applies close did-you-mean "
                   "typos for you and returns {'ok', 'spec', 'applied', "
                   "'errors'}; it never guesses (midnight lighting stays "
                   "an error). Item scale: positive number, or [x, y, z] "
                   "positive numbers for per-axis scale."),
        "shapes": "shapes: " + ", ".join(SHAPES)
                  + " (+ 'text' with \"text\": \"ASHEN\")",
        "colors": "colors: " + ", ".join(sorted(COLORS)) + " (or '#rrggbb')",
        "materials": "materials: " + ", ".join(sorted(MATERIAL_PRESETS)),
        "lighting": "lighting: " + ", ".join(sorted(LIGHTING_PRESETS)),
        "cameras": "cameras: " + ", ".join(sorted(VIEW_PRESETS))
                   + " (or {\"eye\": [x,y,z], \"target\": [x,y,z]})",
        "textures": ("item \"texture\": " + " | ".join(TEXTURE_NAMES)
                     + ", an image path, or a textures.py object; "
                     "color tints it"),
        "render": ("render_png(make_scene(spec), 'shot.png', 1280, 720)\n"
                   "  Needs moderngl + Pillow (headless: xvfb-run -a). "
                   "check/preview/make_scene need neither."),
        "scene": ("make_scene(spec, **overrides) -> (Scene, Camera); "
                  "overrides merge into any spec form, e.g. "
                  "make_scene(spec, lighting='sunset', camera='low').\n"
                  "  check/preview/describe take the same overrides."),
        "presets": "presets: studio | sunset | colonnade | product "
                   "({\"preset\": \"studio\"}, cannot mix with items)",
        "ground": ("\"ground\": color name or '#rrggbb' (None removes it), "
                   "\"ground_size\": metres"),
        "film": film_help() + "\n  In a spec: {\"film\": {\"shot\": \"close_up\", "
                "\"move\": \"push\", \"aspect\": \"9:16\", \"seconds\": 3}} "
                "-- make_scene frames it, make_video moves it.",
        "shots": "shot sizes: " + ", ".join(SHOTS) + " (ecu/cu/ms/ws/ots ok)",
        "moves": "camera moves: " + ", ".join(MOVES),
        "aspects": "aspects: " + ", ".join(_cli.ASPECTS)
                   + " (film aspect / resolution_for)",
        "easings": "easings: " + ", ".join(_cli.EASINGS),
    }
    if topic is None:
        return (cheat_sheet() + "\n"
                "  GOLDEN: make_scene(spec) / make_video(spec, out, ...) /\n"
                "          check(spec) / preview(spec) / describe(x) / help(topic)\n"
                "  spec = dict | item list | JSON string | .json path\n"
                f"  help topics: {', '.join(sorted(topics))}")
    key = str(topic).strip().lower().replace(" ", "_")
    aliases = {"shape": "shapes", "color": "colors", "colour": "colors",
               "colours": "colors", "material": "materials",
               "camera": "cameras", "videos": "video", "movie": "video",
               "texture": "textures", "preset": "presets",
               "spec": "json", "items": "json", "error": "errors",
               "light": "lighting", "lights": "lighting",
               "shot": "shots", "move": "moves", "lens": "film",
               "aspect": "aspects", "easing": "easings", "storyboard": "film",
               "sun": "lighting", "png": "render", "image": "render",
               "text": "shapes"}
    key = aliases.get(key, key)
    if key not in topics:
        import difflib
        near = difflib.get_close_matches(key, sorted(topics), n=1)
        raise _err("E_HELP_TOPIC", f"unknown help topic {topic!r}", "topic",
                   f"use one of {', '.join(sorted(topics))}",
                   f"help('{near[0]}')" if near else "help('video')")
    return topics[key]


help_easy = help


# --------------------------------------------------------------------------
# make_scene -- one call, every spec form
# --------------------------------------------------------------------------
def _build(spec_dict):
    """Validated spec dict -> (scene, camera, cam_info)."""
    norm = _cli.normalize_spec(spec_dict)
    if norm["preset"]:
        scene, camera = preset_scene(norm["preset"])
        return scene, camera, {"target": (0, 0, 0.7), "eye": tuple(camera.eye),
                               "fov": getattr(camera, "fov", 40) or 40}
    cam = dict(norm["camera"])
    film = spec_dict.get("film")
    if isinstance(film, dict) and film.get("shot"):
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
# make_video -- one call, frames -> mp4 (720p cap, light)
# --------------------------------------------------------------------------
def _ensure_core_on_path():
    if "ashen_core" in sys.modules:
        return
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.environ.get("ASHEN_CORE_SRC"),
                 os.path.join(here, "..", "..", "Ashen Core", "src"),
                 os.path.join(here, "..", "..", "src")):
        if cand and os.path.isfile(os.path.join(cand, "ashen_core",
                                                "renderer.py")):
            sys.path.insert(0, os.path.normpath(cand))
            return


def plan_video(spec, out=None, **kw):
    """Dry-run video plan (frames/move/aspect); renders nothing."""
    return make_video(spec, out, dry_run=True, **kw)


def storyboard(spec, shots=None, fps=24):
    """Shot list + scene preview in one dict: plan the film, then render.

        board = storyboard(spec, [{"shot": "wide", "move": "push",
                                   "seconds": 4}, {"shot": "close_up",
                                   "move": "still", "seconds": 2}])
        board["total_seconds"], board["shots"][0]["start_frame"]
    """
    spec_dict = load_spec(spec) if not isinstance(spec, EasyScene) else {}
    shots = shots or spec_dict.get("shots")
    if not shots:
        raise _err("E_SHOTS", "storyboard needs shots", "shots",
                   "pass shots=[{shot, move, seconds}, ...] or put "
                   '"shots" in the spec',
                   'storyboard(spec, [{"shot": "wide", "seconds": 4}])')
    board = shot_list(shots, fps=fps)
    board["scene"] = preview(spec) if not isinstance(spec, EasyScene) else describe(spec)
    return board


def _eye_at(cam_info, move, t):
    """Camera eye at normalised time t in [0, 1] for a named move."""
    target, eye = cam_info["target"], cam_info["eye"]
    rel = [e - g for e, g in zip(eye, target)]
    if move == "still":
        return tuple(eye)
    if move == "push":
        scale = 1.25 - 0.45 * t
        return tuple(g + r * scale for g, r in zip(target, rel))
    if move == "rise":
        return (eye[0], eye[1], eye[2] + 2.5 * t)
    angle = math.radians(-25 + 50 * t)  # orbit: sweep 50 degrees
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return (target[0] + rel[0] * cos_a - rel[1] * sin_a,
            target[1] + rel[0] * sin_a + rel[1] * cos_a,
            eye[2])


def make_video(spec, out=None, *, seconds=None, fps=None, width=None,
               height=None, move=None, dry_run=False, keep_frames=False):
    """THE one call for video: spec in, mp4 out. Returns a result dict.

    make_video(spec, "shot.mp4", seconds=2, fps=12, move="orbit")
    Settings may also live in the spec's "video" object; arguments win.
    dry_run=True validates and returns the plan, rendering nothing.
    Result: {"ok", "out", "frames", "fps", "seconds", "width", "height",
             "move", "bytes"} (bytes/dry_run only when applicable).
    """
    easy_scene = spec if isinstance(spec, EasyScene) else None
    spec_dict = {} if easy_scene is not None else load_spec(spec)
    result = check(spec_dict)
    if easy_scene is None and not result["ok"]:
        first = result["errors"][0]
        raise EasyError(
            f"Invalid spec ({len(result['errors'])} error(s)). "
            f"First: {first['message']} (run check(spec) for all of them)",
            code=first["code"], what=first["what"], where=first["where"],
            fix=first["fix"], try_this=first["try_this"])
    video = _video_of(spec_dict, {"seconds": seconds, "fps": fps,
                                  "width": width, "height": height,
                                  "move": move, "out": out})
    errs = _video_errors(video)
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
            "easing": video.get("easing")}
    if dry_run:
        return dict(plan, dry_run=True)
    if shutil.which("ffmpeg") is None:
        raise _err("E_FFMPEG", "ffmpeg not found on PATH", "make_video",
                   "install ffmpeg, or use dry_run=True for the plan",
                   "make_video(spec, dry_run=True)")
    _ensure_core_on_path()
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
    if easy_scene is not None:
        scene, camera = easy_scene.build()
        cam_info = {"target": tuple(camera.target),
                    "eye": tuple(camera.eye),
                    "fov": getattr(camera, "fov", 40) or 40}
    else:
        scene, _, cam_info = _build(spec_dict)
    out_path = os.path.abspath(str(video["out"]))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    frames_dir = tempfile.mkdtemp(prefix="ashen_easy_frames_")
    try:
        path = camera_path(video["move"], eye=cam_info["eye"],
                           target=cam_info["target"],
                           seconds=video["seconds"], fps=int(video["fps"]),
                           easing=video.get("easing") or "ease_in_out",
                           amount=video.get("amount"), fov=cam_info["fov"])
        with Renderer(width=video["width"], height=video["height"]) as renderer:
            for i in range(frames):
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
