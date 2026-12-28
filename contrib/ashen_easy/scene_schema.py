"""scene_schema -- JSON Schema + agent protocol for ashen_easy specs.

Two published schemas (JSON Schema draft 2020-12, plain dicts, zero deps):

* ``SCENE_SCHEMA`` -- the scene spec accepted by ``check``/``make_scene``
  and by the Rust CLI (``rust_cli/``, which embeds the generated
  ``scene.schema.json`` verbatim via ``include_str!``).
* ``PROTOCOL_SCHEMA`` -- the request envelope an AI agent / tool sends:
  ``{"protocol": "ember/1", "id": ..., "method": "check"|"preview"|
  "film"|"presets"|"schema"|"render", "params": {...}}``.
  ``handle_request(msg)`` validates and dispatches it (pure: ``render``
  is dry-run unless ``params.allow_render`` is true) and always returns
  a response envelope ``{"protocol", "id", "ok", "result"|"error"}`` --
  it never raises for a malformed message.

The schemas are *generated from* ``cli_easy``'s vocabularies, so they
cannot drift from the validator.  Choice fields are canonical lowercase
in the schema; ``validate_scene_schema`` lower-cases known choice fields
on a copy first, matching ``validate_spec``'s case-insensitive choices.

Validation is two layers, reported separately:
``schema_errors`` (structural: types/enums/unknown keys/ranges, each with
a JSON-pointer-style ``path`` like ``$.items[0].shape``) and
``semantic_errors`` (cross-field rules JSON Schema cannot express --
preset+items mixing, torus tube<radius, eye!=target -- from the real
``cli_easy.validate_spec``).  ``ok`` requires both layers clean.
"""
from __future__ import annotations

import copy
import json
import os
import re

from . import cli_easy as _cli

__all__ = [
    "PROTOCOL", "SCENE_SCHEMA", "PROTOCOL_SCHEMA", "METHODS",
    "validate_against_schema", "validate_scene_schema",
    "validate_protocol", "handle_request", "schema_json",
    "write_schema_files",
]

PROTOCOL = "ember/1"
METHODS = ("check", "preview", "film", "presets", "schema", "render")

_COLOR = {"anyOf": [
    {"type": "string", "enum": sorted(_cli.COLORS)},
    {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}]}
_VEC3 = {"type": "array", "items": {"type": "number"},
         "minItems": 3, "maxItems": 3}
_POS = {"type": "number", "exclusiveMinimum": 0}
_UNIT = {"type": "number", "minimum": 0, "maximum": 1}

_ITEM = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "shape": {"type": "string", "enum": list(_cli.SHAPES)},
        "at": _VEC3, "rotate": _VEC3,
        "color": _COLOR,
        "material": {"anyOf": [
            {"type": "string",
             "enum": list(_cli.MATERIALS) + sorted(_cli.COLORS)},
            {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"},
            {"type": "object", "additionalProperties": False,
             "properties": {"color": _COLOR, "roughness": _UNIT,
                            "metallic": _UNIT, "grain": _UNIT,
                            "reflection": _UNIT}}]},
        "size": {"anyOf": [_POS, {"type": "array", "items": _POS,
                                  "minItems": 3, "maxItems": 3}]},
        "radius": _POS, "height": _POS, "width": _POS, "depth": _POS,
        "tube": _POS,
        "scale": {"anyOf": [_POS, {"type": "array", "items": _POS,
                                   "minItems": 3, "maxItems": 3}]},
        "shadow": {"type": "boolean"},
        "sides": {"type": "integer", "minimum": 3},
        "profile": {"type": "array", "minItems": 3,
                    "items": {"type": "array", "items": {"type": "number"},
                              "minItems": 2, "maxItems": 2}},
        "name": {"type": "string"}, "texture": {"type": "string"},
        "text": {"type": "string", "minLength": 1},
        "font": {"type": "string"},
        "bevel": {"type": "number"}, "letter_spacing": {"type": "number"},
        "word_spacing": {"type": "number"},
        "line_spacing": {"type": "number"}, "shear": {"type": "number"},
        "resolution": {"type": "number"},
        "align": {"type": "string", "enum": ["left", "center", "right"]},
    },
    # text shapes must carry their text (conditional requirement)
    "allOf": [{
        "if": {"properties": {"shape": {"const": "text"}},
               "required": ["shape"]},
        "then": {"required": ["text"]}}],
}

_FILM = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "shot": {"type": "string",
                 "enum": list(_cli.SHOTS) + sorted(_cli._SHOT_ALIASES)},
        "name": {"type": "string"},
        "move": {"type": "string", "enum": list(_cli.MOVES)},
        "seconds": _POS, "lens_mm": _POS,
        "subject_height": _POS, "subject_width": _POS,
        "fps": {"type": "number", "minimum": 1, "maximum": 120},
        "aspect": {"anyOf": [
            {"type": "string", "enum": list(_cli.ASPECTS)},
            {"type": "string", "pattern": "^[0-9]+(\\.[0-9]+)?:[0-9]+(\\.[0-9]+)?$"}]},
        "easing": {"type": "string", "enum": list(_cli.EASINGS)},
        "at": _VEC3,
    },
}

SCENE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://emberengine.dev/schemas/scene-1.json",
    "title": "EmberEngine scene spec (ember/1)",
    "description": "Scene spec for ashen_easy check/make_scene and the "
                   "ember Rust CLI. Metres, Z-up, at = object base. "
                   "Choice values are canonical lowercase.",
    "anyOf": [{"$ref": "#/$defs/scene"},
              {"type": "array", "items": {"$ref": "#/$defs/item"}}],
    "$defs": {
        "item": _ITEM,
        "film": _FILM,
        "scene": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "name": {"type": "string"},
                "preset": {"type": "string",
                           "enum": list(_cli.SCENE_PRESETS)},
                "lighting": {"type": "string", "enum": list(_cli.LIGHTING)},
                "ground": {"anyOf": [_COLOR, {"type": "null"}]},
                "ground_size": _POS,
                "camera": {"anyOf": [
                    {"type": "string", "enum": list(_cli.CAMERAS)},
                    {"type": "object", "additionalProperties": False,
                     "properties": {
                         "view": {"type": "string",
                                  "enum": list(_cli.CAMERAS)},
                         "target": _VEC3, "eye": _VEC3,
                         "distance": _POS,
                         "fov": {"type": "number", "exclusiveMinimum": 1,
                                 "exclusiveMaximum": 175}}}]},
                "target": _VEC3, "distance": _POS,
                "fov": {"type": "number", "exclusiveMinimum": 1,
                        "exclusiveMaximum": 175},
                "width": {"type": "integer", "minimum": 16, "maximum": 8192},
                "height": {"type": "integer", "minimum": 16, "maximum": 8192},
                "output": {"type": "string", "pattern": "\\.[pP][nN][gG]$"},
                "items": {"type": "array", "items": {"$ref": "#/$defs/item"}},
                "objects": {"type": "array",
                            "items": {"$ref": "#/$defs/item"}},
                "video": {"type": "object"},
                "film": {"$ref": "#/$defs/film"},
                "shots": {"type": "array", "minItems": 1,
                          "items": {"$ref": "#/$defs/film"}},
            },
        },
    },
}

PROTOCOL_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://emberengine.dev/schemas/protocol-1.json",
    "title": "EmberEngine agent protocol request (ember/1)",
    "type": "object", "additionalProperties": False,
    "required": ["protocol", "method"],
    "properties": {
        "protocol": {"const": PROTOCOL},
        "id": {"type": ["string", "integer", "null"]},
        "method": {"type": "string", "enum": list(METHODS)},
        "params": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "spec": {"$ref": "scene-1.json"},
                "kind": {"type": "string",
                         "enum": ["all"] + sorted(_cli.PRESETS)},
                "name": {"type": "string", "enum": ["scene", "protocol"]},
                "allow_render": {"type": "boolean"},
                "output": {"type": "string"},
                "width": {"type": "integer", "minimum": 16, "maximum": 8192},
                "height": {"type": "integer", "minimum": 16,
                           "maximum": 8192},
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Minimal JSON-Schema validator (subset used above; zero dependencies)
# ---------------------------------------------------------------------------
def _type_ok(value, kind):
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "null": value is None,
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float))
                  and not isinstance(value, bool),
    }[kind]


def _resolve(ref, root):
    if ref == "scene-1.json":
        return SCENE_SCHEMA
    if ref.startswith("#/$defs/"):
        return root["$defs"][ref.rsplit("/", 1)[1]]
    raise ValueError(f"unsupported $ref {ref!r}")


def validate_against_schema(instance, schema, root=None, path="$"):
    """Return [{path, code, message}] for `instance` against `schema`.

    Supports: $ref (local $defs + scene-1.json), type (incl. list),
    enum, const, required, properties, additionalProperties:false,
    items, min/maxItems, minLength, minimum/maximum,
    exclusiveMinimum/Maximum, pattern, anyOf, oneOf, allOf, if/then.
    """
    root = root if root is not None else schema
    errors = []

    def err(code, message, at=path):
        errors.append({"path": at, "code": code, "message": message})

    if "$ref" in schema:
        target = _resolve(schema["$ref"], root)
        # An external document becomes its own root for nested $refs.
        new_root = target if schema["$ref"] == "scene-1.json" else root
        return validate_against_schema(instance, target, new_root, path)
    if "const" in schema and instance != schema["const"]:
        err("E_SCHEMA_CONST",
            f"{path}: must be {schema['const']!r}, got {instance!r}")
        return errors
    if "enum" in schema and instance not in schema["enum"]:
        err("E_SCHEMA_ENUM",
            f"{path}: {instance!r} is not one of {schema['enum']}")
        return errors
    kinds = schema.get("type")
    if kinds:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(_type_ok(instance, k) for k in kinds):
            err("E_SCHEMA_TYPE",
                f"{path}: expected {'|'.join(kinds)}, "
                f"got {type(instance).__name__} {instance!r}")
            return errors
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            err("E_SCHEMA_LENGTH", f"{path}: string too short")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            err("E_SCHEMA_PATTERN",
                f"{path}: {instance!r} does not match {schema['pattern']!r}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        for key, code, bad in (
                ("minimum", "E_SCHEMA_RANGE", instance < schema.get("minimum", instance)),
                ("maximum", "E_SCHEMA_RANGE", instance > schema.get("maximum", instance)),
                ("exclusiveMinimum", "E_SCHEMA_RANGE",
                 instance <= schema.get("exclusiveMinimum", instance - 1)),
                ("exclusiveMaximum", "E_SCHEMA_RANGE",
                 instance >= schema.get("exclusiveMaximum", instance + 1))):
            if key in schema and bad:
                err(code, f"{path}: {instance!r} violates {key}={schema[key]}")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                err("E_SCHEMA_REQUIRED", f"{path}: missing required '{key}'",
                    f"{path}.{key}")
        props = schema.get("properties", {})
        for key, value in instance.items():
            if key in props:
                errors += validate_against_schema(
                    value, props[key], root, f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                err("E_SCHEMA_UNKNOWN_KEY",
                    f"{path}: unknown key '{key}'", f"{path}.{key}")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            err("E_SCHEMA_LENGTH",
                f"{path}: needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            err("E_SCHEMA_LENGTH",
                f"{path}: at most {schema['maxItems']} item(s)")
        if "items" in schema:
            for i, value in enumerate(instance):
                errors += validate_against_schema(
                    value, schema["items"], root, f"{path}[{i}]")
    for key in ("anyOf", "oneOf"):
        if key in schema:
            results = [validate_against_schema(instance, sub, root, path)
                       for sub in schema[key]]
            passed = sum(1 for r in results if not r)
            if (key == "anyOf" and passed == 0) or \
                    (key == "oneOf" and passed != 1):
                # Report the closest branch (fewest errors) for a fixable msg.
                typed = [r for r in results if not (
                    len(r) == 1 and r[0]["code"] == "E_SCHEMA_TYPE"
                    and r[0]["path"] == path)]
                best = min(typed or results, key=len)
                err("E_SCHEMA_ANYOF",
                    f"{path}: matches no allowed form; closest: "
                    + "; ".join(e["message"] for e in best[:3]))
    for sub in schema.get("allOf", []):
        if "if" in sub:
            if not validate_against_schema(instance, sub["if"], root, path):
                errors += validate_against_schema(
                    instance, sub.get("then", {}), root, path)
        else:
            errors += validate_against_schema(instance, sub, root, path)
    return errors


_CHOICE_KEYS = {"shape", "lighting", "preset", "camera", "view", "align",
                "shot", "move", "easing", "aspect"}


def _canonicalise(value, key=None):
    """Lower-case known choice strings on a copy (validate_spec parity)."""
    if isinstance(value, dict):
        return {k: _canonicalise(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_canonicalise(v, key) for v in value]
    if isinstance(value, str) and key in _CHOICE_KEYS:
        return value.strip().lower()
    if isinstance(value, str) and key in ("color", "ground", "material"):
        low = value.strip().lower()
        return low if low in _cli.COLORS or low in _cli.MATERIALS \
            or low.startswith("#") else value
    return value


def validate_scene_schema(spec):
    """Two-layer scene validation: {ok, schema_errors, semantic_errors,
    errors, warnings}.  Never raises for a bad spec value."""
    canon = _canonicalise(copy.deepcopy(spec))
    schema_errors = validate_against_schema(canon, SCENE_SCHEMA)
    sem_errors, warnings = _cli.validate_spec(spec)
    semantic = [{"path": "$", "code": "E_SEMANTIC", "message": m}
                for m in sem_errors]
    return {"ok": not schema_errors and not sem_errors,
            "schema_errors": schema_errors,
            "semantic_errors": semantic,
            "errors": schema_errors + semantic,
            "warnings": warnings}


def validate_protocol(msg):
    """Schema-check a protocol request envelope. {ok, errors}."""
    if isinstance(msg, dict) and isinstance(msg.get("params"), dict) \
            and "spec" in msg["params"]:
        msg = copy.deepcopy(msg)
        msg["params"]["spec"] = _canonicalise(msg["params"]["spec"])
    errors = validate_against_schema(msg, PROTOCOL_SCHEMA)
    if isinstance(msg, dict) and msg.get("method") in (
            "check", "preview", "film", "render"):
        params = msg.get("params") or {}
        if "spec" not in params:
            errors.append({"path": "$.params.spec", "code": "E_SCHEMA_REQUIRED",
                           "message": f"method {msg['method']!r} needs "
                                      f"params.spec"})
    return {"ok": not errors, "errors": errors}


def handle_request(msg):
    """Dispatch one ember/1 request; always returns a response envelope."""
    req_id = msg.get("id") if isinstance(msg, dict) else None

    def fail(code, message, errors=None):
        return {"protocol": PROTOCOL, "id": req_id, "ok": False,
                "error": {"code": code, "message": message,
                          "errors": errors or []}}

    check = validate_protocol(msg)
    if not check["ok"]:
        return fail("E_PROTOCOL", "invalid protocol request", check["errors"])
    method, params = msg["method"], msg.get("params") or {}
    try:
        if method == "presets":
            kind = params.get("kind", "all")
            result = {"presets": _cli.PRESETS if kind == "all"
                      else {kind: _cli.PRESETS[kind]}}
        elif method == "schema":
            result = {"schema": SCENE_SCHEMA
                      if params.get("name", "scene") == "scene"
                      else PROTOCOL_SCHEMA}
        elif method == "check":
            result = validate_scene_schema(params["spec"])
            if not result["ok"]:
                return fail("E_SPEC", "scene spec is invalid",
                            result["errors"])
        elif method == "preview":
            result = _cli.preview_spec(params["spec"])
        elif method == "film":
            result = {"film": _cli.film_plan(params["spec"])}
        elif method == "render":
            if not params.get("allow_render"):
                result = dict(_cli.preview_spec(params["spec"]),
                              dry_run=True)
            else:
                norm = _cli.normalize_spec(params["spec"])
                out = params.get("output") or norm["output"]
                written = _cli._render_real(
                    norm, out, params.get("width") or norm["width"],
                    params.get("height") or norm["height"])
                result = {"output": str(written)}
    except _cli.SceneSpecError as exc:
        return fail("E_SPEC", str(exc),
                    [{"path": "$", "code": "E_SPEC", "message": e}
                     for e in exc.errors])
    except Exception as exc:  # envelope must survive any dispatch error
        return fail("E_INTERNAL", f"{type(exc).__name__}: {exc}")
    return {"protocol": PROTOCOL, "id": req_id, "ok": True,
            "result": result}


def schema_json(name="scene"):
    """Canonical JSON text of a schema ('scene' | 'protocol')."""
    schema = SCENE_SCHEMA if name == "scene" else PROTOCOL_SCHEMA
    return json.dumps(schema, indent=2, sort_keys=False) + "\n"


def write_schema_files(directory):
    """Write scene.schema.json + protocol.schema.json; return paths."""
    os.makedirs(directory, exist_ok=True)
    paths = []
    for name in ("scene", "protocol"):
        path = os.path.join(directory, f"{name}.schema.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(schema_json(name))
        paths.append(path)
    return paths
