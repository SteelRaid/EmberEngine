"""golden_extra -- help/preview/describe/fix_spec/video split out
of golden.py (wave33 cold-import RAM).  Loaded lazily via
golden.__getattr__ on first use (check() loads the video helpers
only for a spec with a "video" key); every name is re-exported
from golden unchanged.  The make_scene hero path never loads
this module, so its source is not compiled on a cold hero import.
"""
from __future__ import annotations

import math
import os
import sys

from .golden import (COLORS, LIGHTING_PRESETS, MATERIAL_PRESETS,
                     MAX_FRAMES, MAX_HEIGHT, MAX_WIDTH, SHAPES,
                     TEXTURE_NAMES, VIEW_PRESETS, EasyError,
                     EasyScene, _VIDEO_KEYS, _build, _cli, _err,
                     _merge_overrides, check, load_spec, make_camera)
from .scene_film import (CAMERA_MOVES, SHOT_SIZES, camera_path,
                         cheat_sheet, film_help, resolution_for,
                         shot_list)

MOVES = CAMERA_MOVES
SHOTS = tuple(SHOT_SIZES)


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
    summary = _cli().preview_spec(spec_dict)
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
        "aspects": "aspects: " + ", ".join(_cli().ASPECTS)
                   + " (film aspect / resolution_for)",
        "easings": "easings: " + ", ".join(_cli().EASINGS),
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
    import shutil
    import subprocess
    import tempfile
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
