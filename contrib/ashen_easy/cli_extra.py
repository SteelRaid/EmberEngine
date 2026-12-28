"""cli_extra -- CLI/preview/film-plan split out of cli_easy.py
(wave33 cold-import RAM).  Loaded lazily via cli_easy.__getattr__
on first use (or by ``python cli_easy.py ...``); every name is
re-exported from cli_easy unchanged.  golden.make_scene uses only
cli_easy.validate_spec/normalize_spec, so the hero path never
compiles this module on a cold import.
"""
from __future__ import annotations

import json
import math
import os
import sys

try:
    from .cli_easy import (PRESETS, SceneSpecError, _PRESET_OBJECTS,
                           _SHOT_ALIASES, _SHOT_FILL, __version__,
                           _item_geometry, normalize_spec,
                           validate_spec)
except ImportError:  # cli_easy run/imported as a top-level module
    from cli_easy import (PRESETS, SceneSpecError, _PRESET_OBJECTS,
                          _SHOT_ALIASES, _SHOT_FILL, __version__,
                          _item_geometry, normalize_spec,
                          validate_spec)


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



def _preview_plan(norm, spp):
    if isinstance(spp, bool) or int(spp) != spp or not 1 <= spp <= 1024:
        raise SceneSpecError(
            f"spp must be an int 1..1024, got {spp!r}",
            [f"spp must be an int 1..1024, got {spp!r}"])
    width, height = norm["width"], norm["height"]
    fast = spp <= 4
    if fast and width > 640:
        height = max(16, round(height * 640 / width))
        width = 640
    return {"spp": int(spp), "fast": fast, "width": width,
            "height": height, "samples": width * height * int(spp)}


def preview_spec(spec, spp=None):
    """Dry-run summary of a spec: counts, approx bounds, render plan.

    Builds nothing, imports no renderer, writes no files.
    Raises SceneSpecError if the spec is invalid.  ``spp`` (samples
    per pixel, 1..1024) adds a fast-preview plan: spp <= 4 counts as
    fast and caps the preview width at 640 (aspect kept), with the
    total sample count stated -- the plan a preview render would use
    (see pbr_raster.preview_render for the raster execution)."""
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
        **({"preview": _preview_plan(norm, spp)} if spp is not None
           else {}),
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
    import argparse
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
    p.add_argument("--spp", type=int,
                   help="preview samples per pixel (<=4 = fast preview)")
    p.add_argument("--fast", action="store_true",
                   help="fast preview plan (spp=4, width capped at 640)")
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
    p = sub.add_parser("schema", help="print the JSON Schema (scene|protocol)")
    p.add_argument("name", nargs="?", default="scene",
                   choices=["scene", "protocol"], help="which schema")
    p = sub.add_parser("protocol",
                       help="ember/1 JSON-lines protocol on stdin/stdout")
    p = sub.add_parser("help", help="show help, optionally for one command")
    p.add_argument("topic", nargs="?",
                   choices=["check", "preview", "render", "presets", "film",
                         "schema", "protocol"],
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
    if preview.get("preview"):
        pv = preview["preview"]
        lines.append(f"preview: spp={pv['spp']} "
                     f"{'fast' if pv['fast'] else 'quality'} "
                     f"{pv['width']}x{pv['height']} "
                     f"({pv['samples']} samples)")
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

    if args.command in ("schema", "protocol"):
        try:
            from . import scene_schema as _schema
        except ImportError:  # loose script: contrib/ on the path
            contrib = os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))
            if contrib not in sys.path:
                sys.path.insert(0, contrib)
            from ashen_easy import scene_schema as _schema
        if args.command == "schema":
            print(_schema.schema_json(args.name), end="")
            return 0
        ok = True  # JSON-lines: one ember/1 request per line in, reply out
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = None
                reply = {"protocol": _schema.PROTOCOL, "id": None,
                         "ok": False, "error": {
                             "code": "E_JSON",
                             "message": f"invalid JSON: {exc}", "errors": []}}
            if msg is not None:
                reply = _schema.handle_request(msg)
            ok = ok and reply["ok"]
            print(json.dumps(reply), flush=True)
        return 0 if ok else 1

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

    spp = None
    if args.command == "preview":
        spp = args.spp if args.spp is not None else (4 if args.fast
                                                     else None)
    try:
        preview = preview_spec(spec, spp=spp)
    except SceneSpecError as exc:
        return _fail(exc.errors, args.json)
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
        # Through cli_easy's namespace (wave33 split): patching
        # cli_easy._render_real must keep working as before.
        render = globals().get("_parent_globals", {}).get(
            "_render_real", _render_real)
        written = render(norm, output, width, height)
    except Exception as exc:  # EasyError / renderer missing / IO: one clear line
        return _fail([f"render failed: {exc}"], args.json, warnings)
    _emit({"ok": True, "output": str(written), "width": width, "height": height,
           "warnings": warnings}, args.json,
          [f"rendered: {written} ({width}x{height})"]
          + [f"warning: {w}" for w in warnings])
    return 0

