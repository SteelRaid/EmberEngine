"""ashen_easy.wave33_video -- object-animation frame loop, no 720p cap.

The documented gap this closes (CHEAT_SHEET.md / EXAMPLES.md):
``golden.make_video`` moves the **camera only** and caps video at
1280x720 / 900 frames, so object animation was "``animation.py`` +
your frame loop" -- i.e. every caller hand-rolled the loop, the
instance mutation, the encoder pipe and the restore-on-error.

This module is that frame loop, once, on the existing main path:

* Tracks are ``object_animation.ObjectAnimation`` (location / rotation
  euler|quaternion|axis-angle / scale / delta_* / hide_render, eased)
  or any callable ``f(t_seconds) -> dict`` with those keys.
* Each frame the sampled transform is written onto the real Ashen
  Core ``Instance``\\ s in ``scene.objects`` (``position`` +
  ``transform``), the scene is rendered at the requested size with
  Ashen Core ``Renderer``, and the raw frame is piped to ffmpeg via
  ``encoder_pipe.FfmpegPipe``.  Nothing is upscaled; there is **no
  width/height/frame-count cap** here (1080p, 4K, >900 frames are all
  accepted -- ``plan_animated_video`` validates without rendering).
* The camera is **fixed** unless ``camera_at(t)`` is passed, so object
  motion is provably object motion, not a camera move in disguise.
* Scene state (object list, every position/transform) is restored
  afterwards, even on error, so the same scene can be re-rendered.
* Per-frame render seconds, wall time and peak RSS are measured and
  returned; selected frames can be saved as PNG proof stills and the
  first-vs-last captured frame pixel diff is reported.

    from ashen_easy.scene_easy import EasyScene
    from ashen_easy.object_animation import ObjectAnimation
    from ashen_easy.wave33_video import render_animated_video

    shot = (EasyScene(lighting="sunset", ground="sand")
            .box(size=(1, 1, 1), at=(-2.5, 0, 0.6), color="red",
                 material="glossy", name="Hero")
            .camera("hero", distance=10))
    hero = ObjectAnimation("Hero")
    hero.key_location(0, (0, 0, 0)).key_location(2, (5, 0, 1.2))
    hero.key_rotation_euler(0, (0, 0, 0)).key_rotation_euler(2, (0, 0, 180))
    report = render_animated_video(shot, {"Hero": hero}, "film.mp4",
                                   frames=48, fps=24,
                                   width=1920, height=1080)

Semantics (stated, not guessed): keyed ``location`` is an **offset
from the object's rest position** (key ``(0,0,0)`` -> ``(5,0,1)`` to
move +5 m in x, +1 m up), because easy-scene items already sit
somewhere; pass ``absolute_location=True`` for Blender-style absolute
world location of the object origin.  Keyed rotation/scale compose
on top of the rest transform (world axes).  ``hide_render`` removes
the instance(s) for those frames.  Multi-part easy shapes (all mesh
parts of one named object) move together, keeping their rest offsets.

Honest limits: rendering is offline (per-frame seconds are measured
and reported, never claimed realtime); one ``Renderer`` at one size
per call; no audio, no motion blur / sub-frame sampling, no shape-key
or material keying (same limit as ``object_animation``); a track
keyed by raw ``scene.objects`` index is only as stable as that list.
Needs the renderer Python (moderngl + Pillow + numpy) and ffmpeg,
exactly like ``render_png``/``make_video``; headless Linux wants
``xvfb-run -a``.  ``plan_animated_video`` needs none of that.
"""
from __future__ import annotations

import hashlib
import math
import os
import resource
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

__all__ = [
    "Wave33VideoError", "plan_animated_video", "render_animated_video",
    "sample_track", "describe", "cheat_sheet",
]

PathLike = Union[str, os.PathLike]


class Wave33VideoError(ValueError):
    """Bad animated-video request, with the fix in the message."""


def _imports():
    """Sibling imports that work as package and as top-level modules."""
    try:
        from . import encoder_pipe
        from .object_animation import euler_to_quaternion
        from .scene_easy import EasyScene
    except ImportError:  # tests insert ashen_easy/ itself on sys.path
        import encoder_pipe  # type: ignore
        from object_animation import euler_to_quaternion  # type: ignore
        from scene_easy import EasyScene  # type: ignore
    return encoder_pipe, euler_to_quaternion, EasyScene


def _validate(width, height, frames, fps, samples, shadow_size):
    for name, value in (("width", width), ("height", height),
                        ("shadow_size", shadow_size)):
        if not isinstance(value, int) or isinstance(value, bool) \
                or value < 16:
            raise Wave33VideoError(
                f"{name} must be an int >= 16, got {value!r}. "
                "Example: width=1920, height=1080 (no 720p cap here).")
    if width % 2 or height % 2:
        raise Wave33VideoError(
            f"width/height must be even for yuv420p H.264, got "
            f"{width}x{height}. Fix: round to the nearest even number.")
    if not isinstance(frames, int) or isinstance(frames, bool) \
            or frames < 2:
        raise Wave33VideoError(
            f"frames must be an int >= 2, got {frames!r}. "
            "Example: frames=48, fps=24 (2 seconds). No 900-frame cap.")
    if not math.isfinite(fps) or not 1 <= fps <= 240:
        raise Wave33VideoError(
            f"fps must be 1..240, got {fps!r}. Example: fps=24.")
    if samples not in (1, 2, 4):
        raise Wave33VideoError(
            f"samples must be 1, 2 or 4 (Renderer limit), got "
            f"{samples!r}. Fix: samples=4 (main-path default).")


def plan_animated_video(*, width: int = 1920, height: int = 1080,
                        frames: int = 48, fps: float = 24,
                        samples: int = 4,
                        shadow_size: int = 1536) -> dict[str, Any]:
    """Validate + cost an animated render; renders nothing, no GL.

    Deliberately accepts what ``golden.make_video`` rejects
    (>1280x720, >900 frames): the cap is a golden-path lightness
    guard, not a Renderer/encoder limit.
    """
    _validate(width, height, frames, fps, samples, shadow_size)
    px = width * height
    return {
        "ok": True, "width": width, "height": height, "frames": frames,
        "fps": fps, "duration_s": round(frames / fps, 4),
        "samples": samples, "shadow_size": shadow_size,
        "pixels": px, "pixels_vs_720p": round(px / (1280 * 720), 3),
        "raw_rgb_frame_mb": round(px * 3 / (1024 * 1024), 2),
        "raw_sequence_mb": round(px * 3 * frames / (1024 * 1024), 1),
        "golden_make_video_cap": "1280x720, 900 frames, camera-only "
                                 "(golden.py) -- not applied here",
        "exceeds_golden_cap": width > 1280 or height > 720
                              or frames > 900,
        "realtime": "not claimed; render_animated_video measures "
                    "seconds/frame and reports the verdict",
    }


def sample_track(track: Any, t: float) -> dict[str, Any]:
    """Normalise one track at time ``t`` to plain transform values.

    Accepts an ``ObjectAnimation`` (``.sample(t)``) or a callable
    returning a dict with any of location / rotation_euler /
    rotation_quaternion / scale / hide_render.
    """
    if hasattr(track, "sample"):
        s = track.sample(t)
    elif callable(track):
        s = dict(track(t) or {})
    else:
        raise Wave33VideoError(
            f"track must be an ObjectAnimation or callable f(t)->dict, "
            f"got {type(track).__name__}. Example: "
            "ObjectAnimation('Hero').key_location(0, (0,0,0))")
    _, euler_to_quaternion, _ = _imports()
    quat = s.get("rotation_quaternion")
    if quat is None:
        quat = euler_to_quaternion(s.get("rotation_euler", (0, 0, 0)))
    return {
        "location": tuple(float(v) for v in s.get("location", (0, 0, 0))),
        "rotation_quaternion": tuple(float(v) for v in quat),
        "scale": tuple(float(v) for v in s.get("scale", (1, 1, 1))),
        "hide_render": bool(s.get("hide_render", False)),
    }


def _quat_matrix(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        raise Wave33VideoError("zero quaternion is not a rotation")
    w, x, y, z = w / n, x / n, y / n, z / n
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
             2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
             2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w),
             1 - 2 * (x * x + y * y)))


def _resolve(scene, builder, animations):
    """animations {name|index: track} -> [(label, [instances], track)].

    With an EasyScene builder, names resolve through its labels and
    part spans (ground instance offset measured, not assumed); an int
    key is then an easy-object index.  With a bare (scene, camera),
    int keys are raw ``scene.objects`` indices and names are refused
    (core instances carry no names -- guessing would move the wrong
    object silently).
    """
    if not animations:
        raise Wave33VideoError(
            "animations is empty: nothing would move. Example: "
            "{'Hero': ObjectAnimation('Hero').key_location(0, (0,0,0))"
            ".key_location(2, (5,0,1))}")
    resolved = []
    if builder is not None:
        offset = len(scene.objects) - len(builder._items)
        names = builder.names
        for key, track in animations.items():
            if isinstance(key, str):
                if key not in names:
                    raise Wave33VideoError(
                        f"no object named {key!r}. Objects: {names}. "
                        f"Fix: animate one of {names}.")
                index = names.index(key)
            elif isinstance(key, int) and not isinstance(key, bool) \
                    and 0 <= key < len(names):
                index = key
            else:
                raise Wave33VideoError(
                    f"animation key {key!r} is not an object name or "
                    f"index 0..{len(names) - 1}. Objects: {names}.")
            start, end = builder._part_span(index)
            instances = scene.objects[offset + start:offset + end]
            resolved.append((names[index], list(instances), track))
    else:
        for key, track in animations.items():
            if not isinstance(key, int) or isinstance(key, bool) \
                    or not 0 <= key < len(scene.objects):
                raise Wave33VideoError(
                    f"with a bare (scene, camera), animation keys must "
                    f"be scene.objects indices 0.."
                    f"{len(scene.objects) - 1}, got {key!r}. For names, "
                    "pass the EasyScene builder instead.")
            resolved.append((f"objects[{key}]",
                             [scene.objects[key]], track))
    seen = [id(i) for _, insts, _ in resolved for i in insts]
    if len(seen) != len(set(seen)):
        raise Wave33VideoError(
            "two tracks drive the same instance; merge them into one "
            "ObjectAnimation per object.")
    return resolved


def _core_renderer(width, height, samples, shadow_size):
    """Ashen Core Renderer, located the same way render_png locates it."""
    import sys
    if "ashen_core" not in sys.modules:
        here = Path(__file__).resolve().parent
        for cand in (os.environ.get("ASHEN_CORE_SRC"),
                     here / ".." / ".." / "Ashen Core" / "src",
                     here / ".." / ".." / "src"):
            if cand and (Path(cand) / "ashen_core"
                         / "renderer.py").is_file():
                sys.path.insert(0, str(Path(cand).resolve()))
                break
    try:
        from ashen_core.renderer import Renderer
    except Exception as exc:
        raise Wave33VideoError(
            f"Ashen renderer unavailable ({exc}). Run in the Python "
            "that has Ashen Core's dependencies (moderngl, Pillow, "
            "numpy); plan_animated_video() works without them. "
            "Headless Linux: prefix xvfb-run -a.") from exc
    return Renderer(width=width, height=height,
                    shadow_size=shadow_size, samples=samples)


def _rss_mb() -> float:
    # ru_maxrss is KiB on Linux: peak RSS of this process so far.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def render_animated_video(source: Any, animations: Mapping[Any, Any],
                          out: PathLike, *, frames: int = 48,
                          fps: float = 24, width: int = 1920,
                          height: int = 1080, samples: int = 4,
                          shadow_size: int = 1536,
                          absolute_location: bool = False,
                          camera_at: Optional[Callable[[float], Any]]
                          = None,
                          capture_frames: Sequence[int] = (),
                          capture_dir: Optional[PathLike] = None,
                          crf: int = 18, preset: Optional[str] = "medium",
                          threads: Optional[int] = 2) -> dict[str, Any]:
    """Render an object-animated sequence to mp4/mkv. Returns a report.

    ``source`` is an ``EasyScene`` (tracks keyed by object name/index)
    or a built ``(scene, camera)`` (tracks keyed by ``scene.objects``
    index).  Camera fixed unless ``camera_at(t) -> Camera`` is given.
    ``capture_frames`` are frame indices also saved as PNG stills
    (into ``capture_dir``, default beside ``out``); the report carries
    their paths, the sampled object positions, and the pixel diff
    between the first and last captured frame.
    """
    plan = plan_animated_video(width=width, height=height,
                               frames=frames, fps=fps, samples=samples,
                               shadow_size=shadow_size)
    out_path = Path(out)
    if out_path.suffix.lower() not in (".mp4", ".mov", ".m4v", ".mkv"):
        raise Wave33VideoError(
            f"out must end in .mp4/.mkv, got {str(out)!r}.")
    capture = sorted({int(i) for i in capture_frames})
    if capture and (capture[0] < 0 or capture[-1] >= frames):
        raise Wave33VideoError(
            f"capture_frames must be within 0..{frames - 1}, "
            f"got {capture}.")
    encoder_pipe, _, EasyScene = _imports()
    builder = source if isinstance(source, EasyScene) else None
    if builder is not None:
        scene, camera = builder.build()
    else:
        try:
            scene, camera = source
        except (TypeError, ValueError):
            raise Wave33VideoError(
                "source must be an EasyScene or (scene, camera) from "
                "make_scene()/build(). Example: "
                "render_animated_video(shot, {'Hero': hero}, 'f.mp4')") \
                from None
    tracks = _resolve(scene, builder, animations)
    import numpy as np

    original_objects = list(scene.objects)
    rest = {id(i): (np.array(i.position, dtype=float),
                    np.array(i.transform, dtype=float))
            for i in original_objects}
    first_rest = {label: rest[id(insts[0])][0]
                  for label, insts, _ in tracks}
    cap_dir = Path(capture_dir) if capture_dir else out_path.parent
    captured: dict[int, dict[str, Any]] = {}
    first_frame = last_frame = None
    positions: dict[str, list] = {label: [] for label, _, _ in tracks}
    frame_s: list[float] = []
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    try:
        with _core_renderer(width, height, samples,
                            shadow_size) as renderer:
            device = {k: str(v) for k, v in renderer.device.items()}
            with encoder_pipe.FfmpegPipe(
                    str(out_path), width, height, fps=fps, crf=crf,
                    preset=preset, threads=threads) as pipe:
                for i in range(frames):
                    t = i / fps
                    hidden = set()
                    for label, insts, track in tracks:
                        s = sample_track(track, t)
                        if s["hide_render"]:
                            hidden.update(id(x) for x in insts)
                        rot = np.array(_quat_matrix(
                            s["rotation_quaternion"]), dtype=float)
                        comp = rot @ np.diag(s["scale"])
                        loc = np.array(s["location"], dtype=float)
                        for inst in insts:
                            base_pos, base_tr = rest[id(inst)]
                            if absolute_location:
                                inst.position = (base_pos
                                                 - first_rest[label]
                                                 + loc)
                            else:
                                inst.position = base_pos + loc
                            inst.transform = comp @ base_tr
                        positions[label].append(
                            [round(float(v), 4) for v in
                             insts[0].position])
                    scene.objects = [o for o in original_objects
                                     if id(o) not in hidden]
                    cam = camera_at(t) if camera_at else camera
                    ts = time.perf_counter()
                    frame = renderer.render(scene, cam)
                    frame_s.append(time.perf_counter() - ts)
                    if getattr(frame, "shape", None) != (height, width, 3):
                        raise Wave33VideoError(
                            f"renderer returned shape "
                            f"{getattr(frame, 'shape', None)}, need "
                            f"({height}, {width}, 3); not {width}x"
                            f"{height}, refusing to encode a lie.")
                    if i in capture:
                        from PIL import Image
                        cap_dir.mkdir(parents=True, exist_ok=True)
                        png = cap_dir / f"{out_path.stem}_frame{i:04d}.png"
                        Image.fromarray(frame).save(png)
                        captured[i] = {"frame": i, "t_s": round(t, 4),
                                       "path": str(png),
                                       "bytes": png.stat().st_size,
                                       "sha256": _sha256(png)}
                        if first_frame is None:
                            first_frame = frame.copy()
                        last_frame = frame.copy()
                    pipe.write_frame(frame)
            encoder = pipe.result
    finally:
        scene.objects = original_objects
        for inst in original_objects:
            pos, tr = rest[id(inst)]
            inst.position, inst.transform = pos.copy(), tr.copy()
    restored = scene.objects == original_objects and all(
        bool((inst.position == rest[id(inst)][0]).all())
        and bool((inst.transform == rest[id(inst)][1]).all())
        for inst in original_objects)
    total_s = time.perf_counter() - t0
    probe = encoder_pipe.probe_video(str(out_path), count_frames=True)
    if (probe["width"], probe["height"], probe["nb_frames"]) != \
            (width, height, frames):
        raise Wave33VideoError(
            f"encoded file probes as {probe['width']}x"
            f"{probe['height']} x{probe['nb_frames']} frames, expected "
            f"{width}x{height} x{frames}; not claiming success.")
    diff = None
    if first_frame is not None and last_frame is not None \
            and len(capture) >= 2:
        delta = np.abs(first_frame.astype(np.int16)
                       - last_frame.astype(np.int16))
        diff = {
            "frames": [capture[0], capture[-1]],
            "mean_abs_diff": round(float(delta.mean()), 3),
            "changed_pixel_fraction": round(
                float((delta.max(axis=2) > 8).mean()), 4),
            "max_abs_diff": int(delta.max()),
        }
    steady = frame_s[1:] or frame_s
    mean_steady = sum(steady) / len(steady)
    return {
        "ok": True,
        "path": "EasyScene/(scene,camera) + ObjectAnimation tracks -> "
                "instance position/transform per frame -> Ashen Core "
                "Renderer -> encoder_pipe.FfmpegPipe (ffmpeg libx264)",
        "golden_make_video_note": "not used: camera-only, capped "
                                  "1280x720/900 frames",
        "out": str(out_path), "width": width, "height": height,
        "frames": frames, "fps": fps,
        "duration_s": round(frames / fps, 4),
        "samples": samples, "shadow_size": shadow_size,
        "camera": "animated via camera_at" if camera_at else "fixed",
        "absolute_location": bool(absolute_location),
        "animated_objects": [label for label, _, _ in tracks],
        "object_positions_first_last": {
            label: [rows[0], rows[-1]]
            for label, rows in positions.items()},
        "device": device, "plan": plan,
        "first_frame_s": round(frame_s[0], 3),
        "steady_frame_s_mean": round(mean_steady, 3),
        "steady_frame_s_min": round(min(steady), 3),
        "steady_frame_s_max": round(max(steady), 3),
        "render_total_s": round(sum(frame_s), 2),
        "total_wall_s": round(total_s, 2),
        "render_fps_measured": round(1.0 / mean_steady, 2),
        "realtime_at_container_fps": mean_steady <= 1.0 / fps,
        "rss_peak_mb": round(_rss_mb(), 1),
        "rss_peak_delta_mb": round(_rss_mb() - rss_before, 1),
        "file_bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
        "captured_frames": [captured[i] for i in capture],
        "captured_diff": diff,
        "encoder": encoder, "probe": probe,
        "scene_state_restored": restored,
    }


def describe() -> dict[str, Any]:
    """Catalogue for AI/human discovery."""
    return {
        "functions": ["plan_animated_video", "render_animated_video",
                      "sample_track"],
        "closes_gap": "golden.make_video is camera-only and capped "
                      "1280x720/900 frames; this loop animates objects "
                      "(ObjectAnimation tracks) at any even size / "
                      "frame count, camera fixed by default",
        "example_plan_1080p": plan_animated_video(),
        "limits": "offline render (measured, not realtime); no audio/"
                  "motion-blur/shape-key keying; location is an offset "
                  "from rest unless absolute_location=True",
    }


def cheat_sheet() -> str:
    return (
        "from ashen_easy.wave33_video import (plan_animated_video,\n"
        "                                    render_animated_video)\n"
        "plan_animated_video(width=1920, height=1080, frames=1800)\n"
        "#   ^ accepted: no 720p/900 cap (golden.make_video rejects it)\n"
        "hero = ObjectAnimation('Hero')\n"
        "hero.key_location(0, (0,0,0)).key_location(2, (5,0,1.2))\n"
        "hero.key_rotation_euler(0, (0,0,0))"
        ".key_rotation_euler(2, (0,0,180))\n"
        "render_animated_video(shot, {'Hero': hero}, 'film.mp4',\n"
        "                      frames=48, fps=24, width=1920, height=1080,\n"
        "                      capture_frames=(0, 24, 47))  # fixed camera\n"
        "# headless Linux: xvfb-run -a python ... (moderngl + ffmpeg)")
