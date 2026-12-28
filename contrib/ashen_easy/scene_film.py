"""scene_film -- film layer + cheat_sheet split out of scene_easy
(wave33 cold-import RAM).  Loaded lazily via scene_easy.__getattr__
(and golden's film/video paths) on first use; every name is
re-exported from scene_easy unchanged.  The make_scene hero path
(no film/video/help) never loads this module, so its source is
not compiled on a cold hero import.
"""
from __future__ import annotations

import math

try:
    from .scene_easy import (COLORS, LIGHTING_PRESETS,
                             MATERIAL_PRESETS, SHAPES, VIEW_PRESETS,
                             EasyError, _finite_number, _positive,
                             _unknown, _vec3)
except ImportError:  # scene_easy imported as a top-level module
    from scene_easy import (COLORS, LIGHTING_PRESETS,
                            MATERIAL_PRESETS, SHAPES, VIEW_PRESETS,
                            EasyError, _finite_number, _positive,
                            _unknown, _vec3)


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
