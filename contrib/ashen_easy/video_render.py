"""ashen_easy.video_render -- really execute a VSE timeline, via ffmpeg.

``timeline.py`` describes the edit; ``audio_render.py`` executes its sound.
This module executes the picture: movie/image/color/text strips are trimmed,
speed-adjusted, scaled/padded to the timeline canvas, composited bottom
channel first (higher channel on top) at their exact frame positions, and
encoded; crossfade/gamma_cross transitions ramp the incoming strip's alpha
over the outgoing strip during their overlap. Sound strips (mix + ducking +
loudnorm) are rendered by ``audio_render`` and muxed in; markers become
container chapters. Everything in the returned report is measured back from
the written file with ffprobe, not claimed from the spec.

    tl = (Timeline(fps=30, width=1280, height=720)
          .video("intro.mp4", seconds=4).crossfade(seconds=0.5)
          .video("main.mp4", seconds=6)
          .text("Chapter 1", seconds=3, at_seconds=4)
          .voice("vo.wav", seconds=9.5).loudnorm("youtube")
          .marker("Intro", at_seconds=0).marker("Main", at_seconds=4))
    report = tl.render_video("edit.mp4")     # or render_timeline_video(tl, ...)
    print(report["duration_s"], report["frames"], report["chapters"])

Executed depth: every blend mode (add/subtract/multiply/screen/darken/
lighten/overlay in RGB via ffmpeg ``blend``, alpha_under under the
composite so far), crossfade/gamma_cross/wipe transitions (wipe direction
= direction the edge travels, feathered; gamma ramps alpha with a
1/2.2-power curve), strip transform (scale/offset/rotation -- picture in
picture) and colour modifiers (brightness/contrast/saturation/hue),
frame-range renders, h264/h265/vp9/prores codecs, still-frame export,
transparent-background (alpha) renders -- ProRes 4444 / VP9 alpha, the
background plate is skipped instead of flattening alpha away -- plus
container metadata, BT.709 colour tags and audio-bitrate control
(wave26; alpha used to be silently destroyed by the final
background overlay + yuv420p).

Honest limits (raised before encoding, never silently approximated):
effect-strip transition kinds (glow/transform/speed/color/blur/text),
adjustment/meta strips, wipe/gamma into a text strip, gamma into a
blend-mode strip, and rotated/colour-modified text are spec-only for now;
a ``scene`` strip renders only when its source is an existing rendered
file. Blend-mode strips composite in RGB over the canvas-sized composite,
so their transform is baked into a neutral-filled canvas plate (the
neutral element of the blend mode outside the strip).
Stdlib + ffmpeg/ffprobe binaries only.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

try:  # package import (contrib.ashen_easy.video_render)
    from .timeline import Strip, Timeline, TimelineError
except ImportError:  # flat import (proof scripts put this dir on sys.path)
    from timeline import Strip, Timeline, TimelineError  # type: ignore

__all__ = [
    "VideoRenderError", "render_timeline_video", "render_video",
    "build_video_filter_complex", "probe_video", "export_frame",
    "describe", "cheat_sheet",
    "EXECUTED_TRANSITIONS", "EXECUTED_BLENDS", "EXECUTED_KINDS",
]

PathLike = Union[str, os.PathLike]
EXECUTED_TRANSITIONS = ("crossfade", "gamma_cross", "wipe")
EXECUTED_BLENDS = ("replace", "alpha_over", "alpha_under", "add",
                   "subtract", "multiply", "screen", "darken", "lighten",
                   "overlay")
EXECUTED_KINDS = ("movie", "image", "color", "text", "scene")
_CONTAINERS = {".mp4": ["-movflags", "+faststart"], ".mov": [], ".mkv": [],
               ".webm": []}
# Blend modes executed with ffmpeg blend in RGB (gbrp): strip blend name ->
# (ffmpeg mode, neutral element hex: blending with it changes nothing).
_BLEND_FFMPEG = {
    "add": ("addition", "0x000000"), "subtract": ("subtract", "0x000000"),
    "multiply": ("multiply", "0xFFFFFF"), "screen": ("screen", "0x000000"),
    "darken": ("darken", "0xFFFFFF"), "lighten": ("lighten", "0x000000"),
    "overlay": ("overlay", "0x808080"),
}
_CODECS = {  # codec -> (video args, audio codec, containers)
    "h264": (["-c:v", "libx264"], "aac", {".mp4", ".mov", ".mkv"}),
    "h265": (["-c:v", "libx265", "-tag:v", "hvc1"], "aac",
             {".mp4", ".mov", ".mkv"}),
    "vp9": (["-c:v", "libvpx-vp9", "-b:v", "0"], "libopus",
            {".webm", ".mkv"}),
    "prores": (["-c:v", "prores_ks", "-profile:v", "3"], "pcm_s16le",
               {".mov", ".mkv"}),
}
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
)


class VideoRenderError(TimelineError):
    """Video could not be rendered/probed; message carries the fix."""


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise VideoRenderError(
            "ffmpeg not found on PATH; install it (e.g. `apt install "
            "ffmpeg`) -- VSE strips are composited by ffmpeg, there is no "
            "pure-Python fallback.")
    return path


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise VideoRenderError(
            f"ffmpeg failed ({proc.returncode}): {' '.join(cmd[:3])} ...\n{tail}")
    return proc.stderr


def _fmt(value: float) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".") or "0"


def _canvas(tl: Timeline, width: Optional[int],
            height: Optional[int]) -> tuple[int, int]:
    w = width if width is not None else (tl.width or 1280)
    h = height if height is not None else (tl.height or 720)
    for label, v in (("width", w), ("height", h)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 16 or v % 2:
            raise VideoRenderError(
                f"{label} must be an even int >= 16 for yuv420p, got {v!r}; "
                "set Timeline(width=1280, height=720) or pass width=/height=.")
    return w, h


def _visual_strips(tl: Timeline) -> list[Strip]:
    """Picture strips in composite order: channel asc, then start asc, so a
    later same-channel strip (the crossfade's incoming side) lands on top."""
    return sorted((s for s in tl.strips if not s.is_audio),
                  key=lambda s: (s.channel, s.frame_start))


def _preflight(tl: Timeline) -> list[Strip]:
    tl.check()  # validate(): overlaps, dangling transitions, markers, ...
    strips = _visual_strips(tl)
    if not strips:
        raise VideoRenderError(
            "Timeline has no picture strips to render; add one with "
            ".video('clip.mp4', seconds=4), .image(...), .color(...) or "
            ".text(...). (Sound-only timelines: use tl.render_audio(...).)")
    for s in strips:
        if s.kind not in EXECUTED_KINDS:
            raise VideoRenderError(
                f"Strip {s.name!r} kind {s.kind!r} is spec-only in "
                f"render_video; executed kinds: {', '.join(EXECUTED_KINDS)}. "
                "Render adjustment/meta content to a file and add it as "
                ".video(...).")
        if s.blend not in EXECUTED_BLENDS:
            raise VideoRenderError(
                f"Strip {s.name!r} blend {s.blend!r} is spec-only in "
                f"render_video; executed blends: {', '.join(EXECUTED_BLENDS)}.")
        if s.kind in ("movie", "image", "scene"):
            if not s.source or not Path(s.source).is_file():
                fix = ("render the scene to a file first, then point the "
                       "strip at it" if s.kind == "scene"
                       else "check the path on the strip")
                raise VideoRenderError(
                    f"Strip {s.name!r} source {s.source!r} is not a file; {fix}.")
        if s.kind == "color":
            _ffmpeg_color(s.source or "#000000", s.name)  # validates
        if s.kind == "text" and not str(s.source or "").strip():
            raise VideoRenderError(f"Text strip {s.name!r} has no text.")
        if s.kind == "text" and (s.rotation_deg or s.brightness
                                 or s.contrast != 1 or s.saturation != 1
                                 or s.hue_deg):
            raise VideoRenderError(
                f"Text strip {s.name!r}: rotation/colour modifiers are "
                "spec-only for text in render_video (drawtext cannot); "
                "scale/offset/opacity/blend do execute. Drop the modifier "
                "or render the title to an image strip.")
        if s.kind == "text" and s.blend in _BLEND_FFMPEG:
            raise VideoRenderError(
                f"Text strip {s.name!r}: blend mode {s.blend!r} is "
                "spec-only for text in render_video; use alpha_over or "
                "render the title to an image strip.")
    by_name = {s.name: s for s in strips}
    for t in tl.transitions:
        if t.kind not in EXECUTED_TRANSITIONS:
            raise VideoRenderError(
                f"Transition {t.name!r} kind {t.kind!r} is spec-only in "
                f"render_video; executed: {', '.join(EXECUTED_TRANSITIONS)}. "
                "Use .crossfade(...) or drop the transition.")
        target = by_name.get(t.strip_b)
        if target is None:
            continue
        if target.kind == "text" and t.kind == "wipe":
            raise VideoRenderError(
                f"Transition {t.name!r}: wipe into a text strip is "
                "spec-only in render_video; use crossfade/gamma_cross.")
        if target.blend in _BLEND_FFMPEG and t.kind == "gamma_cross":
            raise VideoRenderError(
                f"Transition {t.name!r}: gamma_cross into blend-mode strip "
                f"{target.name!r} ({target.blend}) is spec-only in "
                "render_video; use crossfade (fades from the blend's "
                "neutral element) or wipe.")
    return strips


def _ffmpeg_color(value: str, strip_name: str = "?") -> str:
    v = str(value).strip()
    m = re.fullmatch(r"#([0-9a-fA-F]{6})", v)
    if m:
        return "0x" + m.group(1).upper()
    if re.fullmatch(r"[A-Za-z]+(@[0-9.]+)?", v):
        return v
    raise VideoRenderError(
        f"Color strip {strip_name!r} source {value!r} is not '#RRGGBB' or "
        "an ffmpeg colour name like 'red'.")


def _escape_drawtext(text: str) -> str:
    return (text.replace("\\", "\\\\").replace(":", "\\:")
            .replace("'", "\\'").replace("%", "\\%")
            .replace("\n", " "))


def _find_font(font: Optional[str]) -> Optional[str]:
    if font:
        if not Path(font).is_file():
            raise VideoRenderError(f"font {font!r} is not a file; pass a "
                                   ".ttf path or omit font=.")
        return font
    return next((f for f in _FONT_CANDIDATES if Path(f).is_file()), None)


def _wipe_distance(direction: str, dur: float) -> str:
    """Signed distance (px) from the wipe edge at strip-local time T:
    positive = already revealed. ``direction`` is where the edge travels."""
    p = f"min(1,T/{_fmt(dur)})"
    return {
        "right": f"W*{p}-X",
        "left": f"X-W+W*{p}",
        "down": f"H*{p}-Y",
        "up": f"Y-H+H*{p}",
        "diagonal": f"(W+H)*{p}-(X+Y)",
    }[direction]


def _colour_filters(s: Strip) -> str:
    out = ""
    if s.brightness or s.contrast != 1 or s.saturation != 1:
        out += (f",eq=brightness={_fmt(s.brightness)}"
                f":contrast={_fmt(s.contrast)}"
                f":saturation={_fmt(s.saturation)}")
    if s.hue_deg:
        out += f",hue=h={_fmt(s.hue_deg)}"
    return out


def build_video_filter_complex(
        tl: Timeline, *, width: Optional[int] = None,
        height: Optional[int] = None, background: str = "#000000",
        font: Optional[str] = None,
        transparent_background: bool = False) -> dict[str, Any]:
    """Plan the render without running it: ffmpeg input arg-lists (canvas
    first, then one per picture strip in composite order) + filter graph
    ending in ``[vout]``. Raises the same preflight errors as rendering."""
    strips = _preflight(tl)
    if transparent_background and any(s.kind == "text" for s in strips):
        raise VideoRenderError(
            "transparent_background with a text strip is spec-only: "
            "drawtext destroys plate alpha; render text over a colour "
            "plate or composite it afterwards.")
    w, h = _canvas(tl, width, height)
    fps, total = tl.fps, tl.duration_seconds
    fontfile = _find_font(font)
    # Incoming transition per strip name (longest wins if several).
    trans_in: dict[str, Any] = {}
    for t in tl.transitions:
        cur = trans_in.get(t.strip_b)
        if cur is None or t.duration_frames > cur.duration_frames:
            trans_in[t.strip_b] = t

    inputs: list[list[str]] = [["-f", "lavfi", "-i",
        f"color=c={_ffmpeg_color(background, 'background')}:s={w}x{h}"
        f":r={_fmt(fps)}:d={_fmt(total)}"]]
    # Composite starts transparent over the background plate, so an
    # alpha_under strip can show through semi-transparent strips above it;
    # the background is applied last.
    if transparent_background:
        graph: list[str] = ["[0:v]format=yuva420p,"
                            "colorchannelmixer=aa=0[base0]"]
    else:
        graph = ["[0:v]split=2[bg][base0raw]",
                 "[base0raw]format=yuva420p,"
                 "colorchannelmixer=aa=0[base0]"]
    current, input_idx = "base0", 0
    for i, s in enumerate(strips, start=1):
        dur, start = tl.seconds(s.duration_frames), tl.seconds(s.frame_start)
        end = start + dur
        enable = f"enable='between(t,{_fmt(start)},{_fmt(end - 0.5 / fps)})'"
        trans = trans_in.get(s.name)
        trans_dur = tl.seconds(trans.duration_frames) if trans else 0.0
        if s.kind == "text":
            # drawtext destroys plate alpha, so text draws straight onto
            # the composite at its channel position, gated by enable=.
            font_arg = f"fontfile={fontfile}:" if fontfile else ""
            alpha = _fmt(s.opacity)
            if trans is not None and trans.kind == "crossfade":
                alpha = (f"'{_fmt(s.opacity)}*min(1,max(0,"
                         f"(t-{_fmt(start)})/{_fmt(trans_dur)}))'")
            elif trans is not None and trans.kind == "gamma_cross":
                alpha = (f"'{_fmt(s.opacity)}*pow(min(1,max(0,"
                         f"(t-{_fmt(start)})/{_fmt(trans_dur)})),0.454545)'")
            graph.append(
                f"[{current}]drawtext={font_arg}"
                f"text='{_escape_drawtext(str(s.source))}'"
                f":fontsize={max(8, int(h // 12 * s.scale))}"
                f":fontcolor=white"
                f":borderw=2:bordercolor=black:alpha={alpha}"
                f":x=(w-text_w)/2+{s.offset_x}:y=h*0.82+{s.offset_y}"
                f":{enable}"
                f"[base{i}]")
            current = f"base{i}"
            continue
        input_idx += 1
        if s.kind in ("movie", "scene"):
            inputs.append(["-i", str(s.source)])
            trim0 = tl.seconds(s.trim_start_frames)
            chain = (f"trim=start={_fmt(trim0)}:end={_fmt(trim0 + dur * s.speed)},"
                     f"setpts=(PTS-STARTPTS)/{_fmt(s.speed)},fps={_fmt(fps)},")
        elif s.kind == "image":
            inputs.append(["-loop", "1", "-framerate", _fmt(fps),
                           "-t", _fmt(dur), "-i", str(s.source)])
            chain = f"fps={_fmt(fps)},"
        else:  # color plate, already canvas-sized
            inputs.append(["-f", "lavfi", "-i",
                f"color=c={_ffmpeg_color(s.source or '#000000', s.name)}"
                f":s={w}x{h}:r={_fmt(fps)}:d={_fmt(dur)}"])
            chain = ""
        blend_mode = _BLEND_FFMPEG.get(s.blend)
        transformed = (s.scale != 1 or s.offset_x or s.offset_y
                       or s.rotation_deg)
        fit_w = max(2, int(round(w * s.scale)) // 2 * 2)
        fit_h = max(2, int(round(h * s.scale)) // 2 * 2)
        if s.kind in ("movie", "scene", "image"):
            if transformed or blend_mode or s.blend == "alpha_under":
                chain += (f"scale={fit_w}:{fit_h}"
                          f":force_original_aspect_ratio=decrease,")
            else:
                chain += (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,")
        elif s.scale != 1:  # color plate scaled for PiP / blend plate
            chain += f"scale={fit_w}:{fit_h},"
        chain = chain.rstrip(",")
        colour = _colour_filters(s)
        if colour:
            chain = chain + colour if chain else colour.lstrip(",")
        if blend_mode:
            mode, neutral = blend_mode
            chain += ("," if chain else "") + "setsar=1,format=gbrp"
            if s.rotation_deg:
                chain += (f",rotate={_fmt(s.rotation_deg * 3.14159265 / 180)}"
                          f":ow=rotw(iw):oh=roth(ih):c={neutral}")
            # Bake transform into a canvas plate filled with the blend
            # mode's neutral element, so blending outside the strip
            # rectangle changes nothing.
            chain += (f",crop='min(iw,{w})':'min(ih,{h})'"
                      f":'max(0,(iw-ow)/2-{s.offset_x})'"
                      f":'max(0,(ih-oh)/2-{s.offset_y})'"
                      f",pad={w}:{h}:'max(0,(ow-iw)/2+{s.offset_x})'"
                      f":'max(0,(oh-ih)/2+{s.offset_y})':color={neutral}")
            if trans is not None and trans.kind == "crossfade":
                chain += f",fade=t=in:st=0:d={_fmt(trans_dur)}:c={neutral}"
            elif trans is not None and trans.kind == "wipe":
                dist = _wipe_distance(trans.direction or "right", trans_dur)
                nv = int(neutral[2:], 16)
                comps = [(nv >> 16) & 255, (nv >> 8) & 255, nv & 255]
                # enable= limits per-pixel geq to the transition window;
                # after it the plate is just the strip colour.
                chain += ",geq=" + ":".join(
                    f"{c}='{n}+({c}(X,Y)-{n})*clip(({dist})/6+0.5,0,1)'"
                    for c, n in zip("rgb", comps)) \
                    + f":enable='lt(t,{_fmt(trans_dur)})'"
            chain += f",setpts=PTS+{_fmt(start)}/TB"
            graph.append(f"[{input_idx}:v]{chain}[s{i}]")
            graph.append(f"[{current}]split=2[cur{i}][curb{i}]")
            graph.append(f"[curb{i}]format=gbrp[curg{i}]")
            # ffmpeg blend subtract is top-bottom; VSE subtract is
            # below-minus-strip, so swap inputs for that one mode. (The
            # other modes are commutative or, for overlay, already have
            # the composite as the base/bottom input.)
            top, bottom = (f"curg{i}", f"s{i}") if s.blend == "subtract" \
                else (f"s{i}", f"curg{i}")
            # Blend at full opacity, then alpha-mix the *blend result*
            # over the composite by strip opacity. (ffmpeg blend's
            # all_opacity instead mixes the top colour in, so a 50%
            # multiply plate lightened the frame -- measured 2026-12-28.)
            graph.append(
                f"[{top}][{bottom}]blend=all_mode={mode}:all_opacity=1"
                f",format=yuva420p,colorchannelmixer=aa={_fmt(s.opacity)}"
                f"[bl{i}]")
            graph.append(
                f"[cur{i}][bl{i}]overlay=0:0:eof_action=pass:shortest=0"
                f":{enable}[base{i}]")
            current = f"base{i}"
            continue
        chain += ("," if chain else "") + "setsar=1,format=yuva420p"
        if s.rotation_deg:
            chain += (f",rotate={_fmt(s.rotation_deg * 3.14159265 / 180)}"
                      f":ow=rotw(iw):oh=roth(ih):c=none")
        if s.opacity < 1:
            chain += f",colorchannelmixer=aa={_fmt(s.opacity)}"
        if trans is not None:
            if trans.kind == "crossfade":
                chain += f",fade=t=in:st=0:d={_fmt(trans_dur)}:alpha=1"
            elif trans.kind in ("gamma_cross", "wipe"):
                # Per-pixel geq only during the transition window
                # (enable=); at opacity 1 the strip is opaque after it,
                # so skipping geq changes nothing and cuts most of the
                # transition cost on long strips. Opacity < 1 keeps
                # full-length geq (its alpha must hold after the window).
                gate = (f":enable='lt(t,{_fmt(trans_dur)})'"
                        if s.opacity == 1 else "")
                if trans.kind == "gamma_cross":
                    alpha = (f"{_fmt(s.opacity)}*255*pow("
                             f"clip(T/{_fmt(trans_dur)},0,1),0.454545)")
                else:
                    dist = _wipe_distance(trans.direction or "right",
                                          trans_dur)
                    alpha = f"{_fmt(s.opacity)}*255*clip(({dist})/6+0.5,0,1)"
                chain += (",geq=lum='p(X,Y)':cb='p(X,Y)':cr='p(X,Y)'"
                          f":a='{alpha}'{gate}")
        if s.blend != "alpha_under":
            chain += f",setpts=PTS+{_fmt(start)}/TB"
        graph.append(f"[{input_idx}:v]{chain}[s{i}]")
        if s.blend == "alpha_under":
            # Strip goes under the composite so far: pad it (transparent)
            # to canvas, then overlay the composite over it.
            graph.append(
                f"[s{i}]crop='min(iw,{w})':'min(ih,{h})'"
                f":'max(0,(iw-ow)/2-{s.offset_x})'"
                f":'max(0,(ih-oh)/2-{s.offset_y})'"
                f",pad={w}:{h}:'max(0,(ow-iw)/2+{s.offset_x})'"
                f":'max(0,(oh-ih)/2+{s.offset_y})':color=0x00000000"
                f",tpad=start_duration={_fmt(start)}:start_mode=add"
                f":color=0x00000000:stop_duration={_fmt(max(0.0, total - end))}"
                f":stop_mode=add[su{i}]")
            graph.append(
                f"[su{i}][{current}]overlay=0:0:eof_action=pass:shortest=0"
                f"[base{i}]")
        else:
            graph.append(
                f"[{current}][s{i}]overlay='(W-w)/2+{s.offset_x}'"
                f":'(H-h)/2+{s.offset_y}':eof_action=pass:shortest=0"
                f":{enable}[base{i}]")
        current = f"base{i}"
    if transparent_background:
        graph.append(f"[{current}]format=yuva420p[vout]")
    else:
        graph.append(
            f"[bg][{current}]overlay=0:0:eof_action=pass:shortest=0"
            f",format=yuv420p[vout]")
    return {"inputs": inputs, "filter_complex": ";".join(graph),
            "width": w, "height": h, "fps": fps, "duration_s": total,
            "strips": [s.name for s in strips]}



def probe_video(path: PathLike) -> dict[str, Any]:
    """Measured facts about a rendered file (ffprobe): size, fps, frames,
    duration, audio presence, chapter titles."""
    p = Path(path)
    if not p.is_file():
        raise VideoRenderError(f"No such video file: {p}.")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise VideoRenderError("ffprobe not found on PATH; install ffmpeg "
                               "to measure rendered video.")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format",
         "-show_chapters", "-of", "json", str(p)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise VideoRenderError(f"ffprobe failed on {p}: "
                               f"{proc.stderr.strip()[-300:]}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fps = None
    if video.get("avg_frame_rate") and "/" in video["avg_frame_rate"]:
        num, den = video["avg_frame_rate"].split("/")
        fps = float(num) / float(den) if float(den) else None
    frames = int(video["nb_frames"]) if video.get("nb_frames") else None
    if frames is None and video:  # e.g. mkv carries no nb_frames: count
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-count_frames", "-select_streams",
             "v:0", "-show_entries", "stream=nb_read_frames",
             "-of", "json", str(p)], capture_output=True, text=True)
        try:
            frames = int(json.loads(proc.stdout)["streams"][0]
                         ["nb_read_frames"])
        except (KeyError, IndexError, TypeError, ValueError):
            frames = None
    return {
        "path": str(p), "bytes": p.stat().st_size,
        "duration_s": float(data.get("format", {}).get("duration") or 0),
        "width": video.get("width"), "height": video.get("height"),
        "fps": fps, "video_codec": video.get("codec_name"),
        "frames": frames,
        "has_audio": audio is not None,
        "audio_codec": audio.get("codec_name") if audio else None,
        "chapters": [c.get("tags", {}).get("title")
                     for c in data.get("chapters", [])],
        "pix_fmt": video.get("pix_fmt"),
        "has_alpha": "a" in (video.get("pix_fmt") or "").split("p")[0][-2:]
                     or (video.get("pix_fmt") or "").startswith("yuva")
                     or (video.get("pix_fmt") or "").startswith("rgba")
                     or (video.get("pix_fmt") or "").startswith("bgra")
                     or video.get("tags", {}).get("alpha_mode") == "1",
        "color_space": video.get("color_space"),
        "metadata": data.get("format", {}).get("tags", {}),
    }


def _chapters_ffmetadata(tl: Timeline, start_s: float,
                         end_s: float) -> Optional[str]:
    """Marker chapters shifted into a [start_s, end_s) render range."""
    lines = [";FFMETADATA1"]
    kept = 0
    for i, m in enumerate(tl.markers):
        m_start = tl.seconds(m.frame)
        m_end = tl.seconds(tl.markers[i + 1].frame
                           if i + 1 < len(tl.markers)
                           else tl.duration_frames)
        if m_end <= start_s or m_start >= end_s:
            continue
        lines += ["[CHAPTER]", "TIMEBASE=1/1000",
                  f"START={int(round(max(0.0, m_start - start_s) * 1000))}",
                  f"END={int(round((min(m_end, end_s) - start_s) * 1000))}",
                  f"title={m.name}"]
        kept += 1
    return "\n".join(lines) + "\n" if kept else None


def render_timeline_video(tl: Timeline, out: PathLike, *,
                          width: Optional[int] = None,
                          height: Optional[int] = None,
                          background: str = "#000000",
                          font: Optional[str] = None,
                          audio: bool = True,
                          crf: int = 18, preset: str = "veryfast",
                          codec: Optional[str] = None,
                          start_frame: int = 0,
                          end_frame: Optional[int] = None,
                          transparent_background: bool = False,
                          metadata: Optional[dict] = None,
                          audio_bitrate: str = "192k",
                          color_tags: bool = True
                          ) -> dict[str, Any]:
    """Execute ``tl`` to ``out`` and return the measured report. Sound
    strips are mixed/ducked/loudnormed by audio_render and muxed
    (``audio=False`` renders silent); markers become chapters.

    ``codec``: h264 (default; mp4/mov/mkv), h265, vp9 (webm/mkv, opus
    audio), prores (mov/mkv, PCM audio); .webm defaults to vp9.
    ``start_frame``/``end_frame`` render only that frame range (chapters
    and audio shift with it).  ``transparent_background=True`` keeps
    alpha: ProRes 4444 (yuva444p10le, .mov/.mkv) or VP9 alpha
    (yuva420p, .webm/.mkv); h264/h265 have no alpha and raise.
    ``metadata`` writes container tags, ``color_tags`` stamps BT.709,
    ``audio_bitrate`` is like ``"128k"``."""
    out_p = Path(out)
    ext = out_p.suffix.lower()
    if ext not in _CONTAINERS:
        raise VideoRenderError(
            f"Unknown video extension {out_p.suffix!r} for {out_p}; use one "
            f"of: {', '.join(sorted(_CONTAINERS))}.")
    if isinstance(crf, bool) or not isinstance(crf, int) or not 0 <= crf <= 51:
        raise VideoRenderError(f"crf must be an int 0..51, got {crf!r}.")
    codec = codec or ("vp9" if ext == ".webm" else "h264")
    if codec not in _CODECS:
        raise VideoRenderError(
            f"Unknown codec {codec!r}; use one of: {', '.join(_CODECS)}.")
    if codec in ("h264", "h265") and preset not in (
            "ultrafast", "superfast", "veryfast", "faster", "fast",
            "medium", "slow", "slower", "veryslow", "placebo"):
        raise VideoRenderError(
            f"Unknown preset {preset!r}; use an x264/x265 preset name "
            f"(ultrafast..placebo).")
    if not re.fullmatch(r"\d+k", str(audio_bitrate)):
        raise VideoRenderError(
            f"audio_bitrate must look like '192k', got {audio_bitrate!r}.")
    if metadata is not None:
        if not isinstance(metadata, dict) or any(
                not re.fullmatch(r"[A-Za-z0-9_-]+", str(k))
                for k in metadata):
            raise VideoRenderError(
                "metadata must be a dict with simple tag names "
                "(letters/digits/_/-), e.g. {'title': 'Hero'}.")
    if transparent_background and codec in ("h264", "h265"):
        raise VideoRenderError(
            f"codec {codec!r} has no alpha channel; use codec='prores' "
            f"(.mov, 4444) or codec='vp9' (.webm) for "
            f"transparent_background.")
    video_args, audio_codec, containers = _CODECS[codec]
    video_args = list(video_args)
    pix_fmt = "yuv420p"
    if transparent_background and codec == "prores":
        video_args = ["-c:v", "prores_ks", "-profile:v", "4"]
        pix_fmt = "yuva444p10le"
    elif transparent_background and codec == "vp9":
        video_args = [*video_args, "-auto-alt-ref", "0"]
        pix_fmt = "yuva420p"
    if ext not in containers:
        raise VideoRenderError(
            f"codec {codec!r} does not go in {ext}; use "
            f"{' or '.join(sorted(containers))} for {codec}.")
    if end_frame is None:
        end_frame = tl.duration_frames
    if (isinstance(start_frame, bool) or not isinstance(start_frame, int)
            or isinstance(end_frame, bool) or not isinstance(end_frame, int)
            or not 0 <= start_frame < end_frame <= tl.duration_frames):
        raise VideoRenderError(
            f"frame range must satisfy 0 <= start_frame < end_frame <= "
            f"{tl.duration_frames} (timeline length), got "
            f"start_frame={start_frame!r}, end_frame={end_frame!r}.")
    start_s, end_s = tl.seconds(start_frame), tl.seconds(end_frame)
    plan = build_video_filter_complex(
        tl, width=width, height=height, background=background, font=font,
        transparent_background=transparent_background)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tmp_paths: list[Path] = []
    audio_report = None
    try:
        inputs = [list(args) for args in plan["inputs"]]
        audio_idx = chapter_idx = None
        if audio and tl.audio_strips():
            try:
                from .audio_render import render_timeline_audio
            except ImportError:
                from audio_render import render_timeline_audio  # type: ignore
            fd, name = tempfile.mkstemp(suffix=".wav", prefix="ashen_vse_")
            os.close(fd)
            tmp_paths.append(Path(name))
            audio_report = render_timeline_audio(
                tl, name, duration_seconds=tl.duration_seconds)
            audio_idx = len(inputs)
            inputs.append(["-i", name])
        chapters = _chapters_ffmetadata(tl, start_s, end_s) \
            if tl.markers else None
        if chapters:
            fd, name = tempfile.mkstemp(suffix=".ffmetadata",
                                        prefix="ashen_vse_")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(chapters)
            tmp_paths.append(Path(name))
            chapter_idx = len(inputs)
            inputs.append(["-f", "ffmetadata", "-i", name])

        cmd = [_ffmpeg(), "-hide_banner", "-y"]
        for args in inputs:
            cmd += args
        cmd += ["-filter_complex", plan["filter_complex"],
                "-map", "[vout]"]
        if audio_idx is not None:
            cmd += ["-map", f"{audio_idx}:a", "-c:a", audio_codec]
            if audio_codec != "pcm_s16le":
                cmd += ["-b:a", audio_bitrate]
        if chapter_idx is not None:
            cmd += ["-map_metadata", str(chapter_idx),
                    "-map_chapters", str(chapter_idx)]
        cmd += [*video_args]
        if codec in ("h264", "h265"):
            cmd += ["-preset", preset, "-crf", str(crf)]
        elif codec == "vp9":
            cmd += ["-crf", str(crf), "-deadline", "realtime",
                    "-cpu-used", "8"]
        cmd += ["-pix_fmt", pix_fmt, "-r", _fmt(plan["fps"])]
        if color_tags and not transparent_background:
            cmd += ["-color_primaries", "bt709", "-color_trc", "bt709",
                    "-colorspace", "bt709"]
        for key, value in (metadata or {}).items():
            cmd += ["-metadata", f"{key}={value}"]
        if start_frame:
            cmd += ["-ss", _fmt(start_s)]
        cmd += ["-t", _fmt(end_s - start_s),
                *_CONTAINERS[ext], str(out_p)]
        _run(cmd)
    finally:
        for tmp in tmp_paths:
            tmp.unlink(missing_ok=True)

    report = probe_video(out_p)
    report.update({
        "out": str(out_p), "codec": codec,
        "frame_range": [start_frame, end_frame],
        "requested": {"width": plan["width"], "height": plan["height"],
                      "fps": plan["fps"], "duration_s": end_s - start_s,
                      "frames": end_frame - start_frame},
        "strips_rendered": plan["strips"],
        "transitions_executed": [t.name for t in tl.transitions],
        "audio": ({"strips": [s["name"] for s in audio_report["strips"]],
                   "loudnorm": audio_report["loudnorm"]}
                  if audio_report else None),
        "filter_complex": plan["filter_complex"],
        "transparent_background": transparent_background,
        "pix_fmt_requested": pix_fmt,
        "metadata_requested": dict(metadata or {}),
    })
    return report


# One-call alias matching Timeline.render_video's name.
render_video = render_timeline_video


def export_frame(tl: Timeline, out: PathLike, *,
                 frame: Optional[int] = None,
                 at_seconds: Optional[float] = None,
                 width: Optional[int] = None,
                 height: Optional[int] = None,
                 background: str = "#000000",
                 font: Optional[str] = None) -> dict[str, Any]:
    """Render one timeline frame to a still (.png/.jpg/.webp) -- the VSE
    preview frame, composited exactly as render_video would."""
    out_p = Path(out)
    if out_p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        raise VideoRenderError(
            f"export_frame wants .png/.jpg/.webp, got {out_p.suffix!r}.")
    if (frame is None) == (at_seconds is None):
        raise VideoRenderError("export_frame needs exactly one of frame= "
                               "or at_seconds=.")
    frame = frame if frame is not None else tl.frames(at_seconds)
    if isinstance(frame, bool) or not isinstance(frame, int) \
            or not 0 <= frame < tl.duration_frames:
        raise VideoRenderError(
            f"frame must be 0..{tl.duration_frames - 1} for this timeline, "
            f"got {frame!r}.")
    plan = build_video_filter_complex(tl, width=width, height=height,
                                      background=background, font=font)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_ffmpeg(), "-hide_banner", "-y"]
    for args in plan["inputs"]:
        cmd += args
    cmd += ["-filter_complex", plan["filter_complex"], "-map", "[vout]",
            "-ss", _fmt(tl.seconds(frame) + 0.5 / tl.fps),
            "-frames:v", "1", str(out_p)]
    _run(cmd)
    info = probe_video(out_p)
    return {"out": str(out_p), "frame": frame,
            "seconds": tl.seconds(frame), "width": info["width"],
            "height": info["height"], "bytes": info["bytes"]}


def describe() -> dict[str, Any]:
    return {"executed_kinds": list(EXECUTED_KINDS),
            "executed_transitions": list(EXECUTED_TRANSITIONS),
            "executed_blends": list(EXECUTED_BLENDS),
            "containers": sorted(_CONTAINERS),
            "codecs": sorted(_CODECS),
            "strip_transform": "scale/offset_x/offset_y/rotation_deg",
            "strip_colour": "brightness/contrast/saturation/hue_deg",
            "codec": "h264/h265/vp9/prores + AAC/opus/PCM "
                     "(sound strips via audio_render)",
            "alpha": "transparent_background: prores4444/vp9 alpha; "
                     "h264/h265 raise (no alpha)",
            "metadata": "container tags + BT.709 colour tags + "
                        "audio_bitrate",
            "spec_only": "glow/transform/speed/color/blur/text effect "
                         "strips, adjustment/meta strips, alpha+text"}


def cheat_sheet() -> str:
    return ("tl.render_video('edit.mp4')  # executes picture+sound+chapters\n"
            "render_timeline_video(tl, 'edit.webm')  # vp9+opus; "
            "codec='prores' for .mov\n"
            "tl.render_video('part.mp4', start_frame=30, end_frame=90)\n"
            "export_frame(tl, 'preview.png', at_seconds=2.5)\n"
            ".video('pip.mp4', seconds=4, scale=0.5, offset_x=160, "
            "blend='multiply', saturation=0)\n"
            "tl.transition('wipe', seconds=0.5, direction='right')\n"
            "build_video_filter_complex(tl)  # plan only, no encode\n"
            "probe_video('edit.mp4')  # measured w/h/fps/frames/chapters")
