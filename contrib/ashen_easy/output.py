"""ashen_easy.output -- easy, AI-friendly output planning for Ashen films.

Stdlib only. No GUI, no 2D, no modelling: this module only decides *how a
finished render leaves the machine* -- output presets (9:16 Shorts, 16:9
film), safe areas, compositing looks (glow / vignette / grade), an ffmpeg
mux command builder, and a resumable batch queue with a JSON manifest.

Everything is callable with plain strings/dicts so an AI agent (or a human)
needs no ceremony::

    from contrib.ashen_easy.output import plan, BatchQueue

    p = plan(frames="frames/%06d.png", audio="voice.wav",
             out="short.mp4", preset="shorts_4k", look="soft_glow",
             duration_s=30)
    print(p["command_str"])          # ffmpeg argv, ready to run
    print(p["safe_area"], p["caption_area"])

    q = BatchQueue("renders/manifest.json")
    q.add(frames="frames/%06d.png", out="short.mp4", preset="shorts")
    q.resume()                       # crash recovery: running -> pending
    q.run_all()                      # renders pending jobs, skips done ones

Call :func:`describe` for a JSON-serialisable catalogue of every preset,
look and safe-area kind.
"""

from __future__ import annotations

import hashlib
import json
import struct
import math
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

__all__ = [
    "OutputPreset", "Rect", "SafeArea", "Look", "BatchJob", "BatchQueue",
    "PRESETS", "LOOKS", "SAFE_AREA_KINDS",
    "list_presets", "get_preset", "custom_preset",
    "safe_area", "caption_area", "clamp_rect_to_safe",
    "list_looks", "get_look", "filter_complex",
    "mux_command", "mux_command_str", "run_mux",
    "plan", "describe",
    "frame_path", "frame_sequence", "stamp_text", "stamp_filter",
    "aspect_fit", "RenderSettings", "CONTAINER_CODECS",
    "container_codecs",
    "write_exr", "read_exr", "write_exr_sequence", "read_exr_sequence",
    "exr_sequence_to_video",
]

PathLike = Union[str, os.PathLike]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt_num(value: float) -> str:
    """60.0 -> '60', 23.976 -> '23.976' (ffmpeg-friendly)."""
    if float(value) == int(value):
        return str(int(value))
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------
# Output presets
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class OutputPreset:
    """One delivery format: frame size, frame rate and encoder defaults."""

    name: str
    width: int
    height: int
    fps: float
    crf: int = 18
    video_codec: str = "libx264"
    pix_fmt: str = "yuv420p"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    container: str = "mp4"
    description: str = ""

    def __post_init__(self) -> None:
        if self.width < 16 or self.height < 16:
            raise ValueError(f"preset {self.name!r}: width/height must be >= 16, "
                             f"got {self.width}x{self.height}")
        if self.pix_fmt == "yuv420p" and (self.width % 2 or self.height % 2):
            raise ValueError(f"preset {self.name!r}: yuv420p needs even "
                             f"dimensions, got {self.width}x{self.height}")
        if not 1 <= self.fps <= 240:
            raise ValueError(f"preset {self.name!r}: fps must be 1..240, got {self.fps}")
        if not 0 <= self.crf <= 51:
            raise ValueError(f"preset {self.name!r}: crf must be 0..51, got {self.crf}")

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def aspect_label(self) -> str:
        g = math.gcd(self.width, self.height)
        return f"{self.width // g}:{self.height // g}"

    @property
    def orientation(self) -> str:
        if self.height > self.width:
            return "portrait"
        if self.width > self.height:
            return "landscape"
        return "square"

    @property
    def megapixels(self) -> float:
        return round(self.width * self.height / 1_000_000, 3)

    def frames_for(self, duration_s: float) -> int:
        """Whole frames needed for a duration at this preset's fps."""
        if duration_s <= 0:
            raise ValueError(f"duration_s must be > 0, got {duration_s}")
        return int(round(duration_s * self.fps))

    def duration_for(self, frames: int) -> float:
        if frames < 0:
            raise ValueError(f"frames must be >= 0, got {frames}")
        return frames / self.fps

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(aspect=self.aspect_label, orientation=self.orientation,
                 megapixels=self.megapixels)
        return d


PRESETS: dict[str, OutputPreset] = {
    p.name: p for p in [
        OutputPreset("shorts", 1080, 1920, 60, crf=18,
                     description="9:16 Shorts/Reels/TikTok, 1080x1920 @ 60fps"),
        OutputPreset("shorts_4k", 2160, 3840, 60, crf=18,
                     description="9:16 Shorts master, 2160x3840 @ 60fps "
                                 "(upload master; platforms downscale)"),
        OutputPreset("film", 1920, 1080, 24, crf=16,
                     description="16:9 film, 1920x1080 @ 24fps"),
        OutputPreset("film_4k", 3840, 2160, 24, crf=16,
                     description="16:9 film master, 3840x2160 @ 24fps"),
        OutputPreset("film_60", 1920, 1080, 60, crf=18,
                     description="16:9 smooth/YouTube, 1920x1080 @ 60fps"),
        OutputPreset("square", 1080, 1080, 30, crf=18,
                     description="1:1 feed post, 1080x1080 @ 30fps"),
    ]
}

_PRESET_ALIASES = {
    "shorts_1080": "shorts", "short": "shorts", "vertical": "shorts",
    "9:16": "shorts", "reels": "shorts", "tiktok": "shorts",
    "shorts_2160": "shorts_4k", "vertical_4k": "shorts_4k",
    "film_1080": "film", "16:9": "film", "youtube": "film_60",
    "uhd": "film_4k", "4k": "film_4k",
}


def list_presets() -> list[dict[str, Any]]:
    return [p.to_dict() for p in PRESETS.values()]


def custom_preset(width: int, height: int, fps: float = 30,
                  name: str = "custom", **kw: Any) -> OutputPreset:
    return OutputPreset(name=name, width=int(width), height=int(height),
                        fps=float(fps), **kw)


def get_preset(preset: Union[str, Mapping[str, Any], OutputPreset, None] = "shorts"
               ) -> OutputPreset:
    """Resolve a preset name/alias, a ``{width,height,fps}`` dict, or a preset."""
    if preset is None:
        preset = "shorts"
    if isinstance(preset, OutputPreset):
        return preset
    if isinstance(preset, Mapping):
        data = dict(preset)
        # to_dict() output round-trips: drop the computed keys.
        for computed in ("aspect", "orientation", "megapixels"):
            data.pop(computed, None)
        if "width" not in data or "height" not in data:
            raise ValueError(f"preset dict needs width and height, got {sorted(data)}")
        data.setdefault("name", "custom")
        data.setdefault("fps", 30)
        return OutputPreset(**data)
    key = str(preset).strip().lower()
    key = _PRESET_ALIASES.get(key, key)
    if key not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from "
                         f"{sorted(PRESETS)} or aliases {sorted(_PRESET_ALIASES)}")
    return PRESETS[key]


# --------------------------------------------------------------------------
# Safe areas
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)

    def contains_point(self, x: float, y: float) -> bool:
        return self.x <= x < self.right and self.y <= y < self.bottom

    def contains_rect(self, other: "Rect") -> bool:
        return (self.x <= other.x and self.y <= other.y
                and other.right <= self.right and other.bottom <= self.bottom)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class SafeArea:
    """A rectangle (in output pixels) that stays clear of platform UI."""

    kind: str
    preset: str
    frame_width: int
    frame_height: int
    rect: Rect
    margins: dict[str, int]          # left / top / right / bottom, pixels
    note: str = ""

    def contains_point(self, x: float, y: float) -> bool:
        return self.rect.contains_point(x, y)

    def contains_rect(self, rect: Rect) -> bool:
        return self.rect.contains_rect(rect)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "preset": self.preset,
                "frame": [self.frame_width, self.frame_height],
                "rect": self.rect.to_dict(), "margins": dict(self.margins),
                "note": self.note}


# Margin fractions (left, top, right, bottom) of frame size.
# action/title are the classic broadcast safe areas; shorts_ui is a
# conservative estimate of the Shorts/Reels/TikTok overlay (top bar, right
# action rail, bottom title/channel block) -- platforms do not publish exact
# numbers, so keep important content inside it, not on its edge.
_SAFE_FRACTIONS: dict[str, tuple[float, float, float, float, str]] = {
    "action": (0.035, 0.035, 0.035, 0.035,
               "Broadcast action-safe (93% of frame)."),
    "title": (0.05, 0.05, 0.05, 0.05,
              "Broadcast title/graphics-safe (90% of frame)."),
    "shorts_ui": (0.04, 0.07, 0.15, 0.20,
                  "Conservative Shorts/Reels/TikTok UI overlay estimate: "
                  "top bar, right action rail, bottom title block."),
}
_SAFE_ALIASES = {"graphics": "title", "ui": "shorts_ui", "shorts": "shorts_ui"}
SAFE_AREA_KINDS = sorted([*_SAFE_FRACTIONS, "captions"])


def safe_area(preset: Union[str, Mapping[str, Any], OutputPreset, None] = "shorts",
              kind: str = "shorts_ui") -> SafeArea:
    """Safe rectangle for a preset. Kinds: action, title, shorts_ui, captions."""
    p = get_preset(preset)
    kind = _SAFE_ALIASES.get(str(kind).strip().lower(), str(kind).strip().lower())
    if kind == "captions":
        return caption_area(p)
    if kind not in _SAFE_FRACTIONS:
        raise ValueError(f"unknown safe-area kind {kind!r}; choose from {SAFE_AREA_KINDS}")
    lf, tf, rf, bf, note = _SAFE_FRACTIONS[kind]
    margins = {"left": round(p.width * lf), "top": round(p.height * tf),
               "right": round(p.width * rf), "bottom": round(p.height * bf)}
    rect = Rect(margins["left"], margins["top"],
                p.width - margins["left"] - margins["right"],
                p.height - margins["top"] - margins["bottom"])
    return SafeArea(kind, p.name, p.width, p.height, rect, margins, note)


def caption_area(preset: Union[str, Mapping[str, Any], OutputPreset, None] = "shorts"
                 ) -> SafeArea:
    """Band where burned-in captions stay readable and clear of platform UI.

    Portrait: lower-middle band above the Shorts title block, left of the
    action rail. Landscape: classic lower-third band.
    """
    p = get_preset(preset)
    if p.orientation == "portrait":
        rect = Rect(round(p.width * 0.06), round(p.height * 0.62),
                    round(p.width * 0.79), round(p.height * 0.13))
        note = "Caption band above the Shorts bottom UI, left of the action rail."
    else:
        rect = Rect(round(p.width * 0.10), round(p.height * 0.78),
                    round(p.width * 0.80), round(p.height * 0.14))
        note = "Caption band in the lower third."
    margins = {"left": rect.x, "top": rect.y,
               "right": p.width - rect.right, "bottom": p.height - rect.bottom}
    return SafeArea("captions", p.name, p.width, p.height, rect, margins, note)


def clamp_rect_to_safe(rect: Union[Rect, Mapping[str, int], Sequence[int]],
                       area: SafeArea) -> Rect:
    """Move/shrink ``rect`` (x, y, w, h) so it lies fully inside ``area``."""
    if isinstance(rect, Mapping):
        r = Rect(int(rect["x"]), int(rect["y"]), int(rect["width"]), int(rect["height"]))
    elif isinstance(rect, Rect):
        r = rect
    else:
        x, y, w, h = (int(v) for v in rect)
        r = Rect(x, y, w, h)
    s = area.rect
    w, h = min(r.width, s.width), min(r.height, s.height)
    x = min(max(r.x, s.x), s.right - w)
    y = min(max(r.y, s.y), s.bottom - h)
    return Rect(x, y, w, h)


# --------------------------------------------------------------------------
# Compositing looks (glow / vignette / grade) as plain parameters
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Look:
    """Compositing look parameters. All strengths are 0..1 unless noted.

    ``glow_radius_px`` is measured on a 1080-wide frame and scaled to the
    output width by :func:`filter_complex`, so a look survives a preset
    change (1080x1920 -> 2160x3840 doubles the blur sigma).
    """

    name: str = "custom"
    glow_strength: float = 0.0       # screen-blend opacity of the blurred copy
    glow_radius_px: float = 24.0     # gaussian sigma at 1080px frame width
    glow_threshold: float = 0.35     # luminance below this does not glow
    vignette_strength: float = 0.0   # 0 = none, 1 = strong corner falloff
    saturation: float = 1.0          # 0..3
    contrast: float = 1.0            # 0.5..2
    brightness: float = 0.0          # -0.5..0.5
    grain: float = 0.0               # film grain amount

    def __post_init__(self) -> None:
        for name in ("glow_strength", "glow_threshold", "vignette_strength", "grain"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"look {self.name!r}: {name} must be 0..1, got {v}")
        if not 0 < self.glow_radius_px <= 500:
            raise ValueError(f"look {self.name!r}: glow_radius_px must be 0..500, "
                             f"got {self.glow_radius_px}")
        if not 0.0 <= self.saturation <= 3.0:
            raise ValueError(f"look {self.name!r}: saturation must be 0..3, got {self.saturation}")
        if not 0.5 <= self.contrast <= 2.0:
            raise ValueError(f"look {self.name!r}: contrast must be 0.5..2, got {self.contrast}")
        if not -0.5 <= self.brightness <= 0.5:
            raise ValueError(f"look {self.name!r}: brightness must be -0.5..0.5, got {self.brightness}")

    @property
    def is_identity(self) -> bool:
        return (self.glow_strength == 0 and self.vignette_strength == 0
                and self.saturation == 1 and self.contrast == 1
                and self.brightness == 0 and self.grain == 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LOOKS: dict[str, Look] = {
    look.name: look for look in [
        Look("clean"),
        Look("soft_glow", glow_strength=0.35, glow_radius_px=28,
             glow_threshold=0.40, vignette_strength=0.25, saturation=1.05),
        Look("glow", glow_strength=0.55, glow_radius_px=36,
             glow_threshold=0.30, vignette_strength=0.35, saturation=1.12,
             contrast=1.05),
        Look("neon_glow", glow_strength=0.80, glow_radius_px=48,
             glow_threshold=0.20, vignette_strength=0.45, saturation=1.25,
             contrast=1.08),
        Look("cinematic", glow_strength=0.15, glow_radius_px=20,
             glow_threshold=0.55, vignette_strength=0.55, saturation=0.92,
             contrast=1.08, grain=0.18),
        Look("vignette", vignette_strength=0.6),
    ]
}


def list_looks() -> list[dict[str, Any]]:
    return [look.to_dict() for look in LOOKS.values()]


def get_look(look: Union[str, Mapping[str, Any], Look, None] = None,
             **overrides: Any) -> Look:
    """Resolve a look name, a parameter dict, or a Look; apply overrides."""
    if look is None:
        base = LOOKS["clean"]
    elif isinstance(look, Look):
        base = look
    elif isinstance(look, Mapping):
        data = dict(look)
        name = data.pop("name", "custom")
        if set(data) <= set(Look.__dataclass_fields__) - {"name"} and name in LOOKS \
                and not data:
            base = LOOKS[name]
        else:
            base = Look(name=name, **data) if data or name not in LOOKS else LOOKS[name]
    else:
        key = str(look).strip().lower()
        if key not in LOOKS:
            raise ValueError(f"unknown look {look!r}; choose from {sorted(LOOKS)} "
                             f"or pass a parameter dict")
        base = LOOKS[key]
    if overrides:
        base = replace(base, **overrides)
    return base


def _grade_filters(look: Look, preset: OutputPreset) -> list[str]:
    """Single-input filters applied after any glow composite, before format."""
    parts: list[str] = []
    if look.vignette_strength > 0:
        angle = round(look.vignette_strength * 1.1, 4)  # ffmpeg range 0..PI/2
        parts.append(f"vignette=angle={angle}")
    if (look.saturation, look.contrast, look.brightness) != (1.0, 1.0, 0.0):
        parts.append("eq=saturation={}:contrast={}:brightness={}".format(
            _fmt_num(look.saturation), _fmt_num(look.contrast),
            _fmt_num(look.brightness)))
    if look.grain > 0:
        parts.append(f"noise=alls={max(1, round(look.grain * 40))}:allf=t")
    return parts


def filter_complex(preset: Union[str, Mapping[str, Any], OutputPreset, None] = "shorts",
                   look: Union[str, Mapping[str, Any], Look, None] = None,
                   *, input_label: str = "0:v", output_label: str = "vout",
                   fit: str = "pad") -> str:
    """ffmpeg ``-filter_complex`` graph: fit to preset, apply look, tag format.

    Glow is a real composite: split, threshold the bright parts (curves),
    gaussian-blur them, screen-blend back at ``glow_strength`` opacity.
    ``fit`` is ``pad`` (letterbox, default), ``crop`` (fill, centre-crop)
    or ``stretch``.
    """
    p = get_preset(preset)
    lk = get_look(look)
    if fit == "pad":
        fit_chain = (f"scale={p.width}:{p.height}:force_original_aspect_ratio=decrease,"
                     f"pad={p.width}:{p.height}:(ow-iw)/2:(oh-ih)/2")
    elif fit == "crop":
        fit_chain = (f"scale={p.width}:{p.height}:force_original_aspect_ratio=increase,"
                     f"crop={p.width}:{p.height}")
    elif fit == "stretch":
        fit_chain = f"scale={p.width}:{p.height}"
    else:
        raise ValueError(f"fit must be 'pad', 'crop' or 'stretch', got {fit!r}")
    tail = ",".join([fit_chain, "setsar=1", f"fps={_fmt_num(p.fps)}",
                     *_grade_filters(lk, p), f"format={p.pix_fmt}"])
    if lk.glow_strength <= 0:
        return f"[{input_label}]{tail}[{output_label}]"
    sigma = max(0.1, lk.glow_radius_px * p.width / 1080.0)
    threshold = _fmt_num(round(lk.glow_threshold, 4))
    return (
        f"[{input_label}]split=2[ashen_base][ashen_glow_src];"
        f"[ashen_glow_src]format=rgb24,"
        f"curves=all='0/0 {threshold}/0 1/1',gblur=sigma={_fmt_num(round(sigma, 3))}"
        f"[ashen_glow];"
        f"[ashen_base]format=rgb24[ashen_base_rgb];"
        f"[ashen_base_rgb][ashen_glow]blend=all_mode=screen:"
        f"all_opacity={_fmt_num(round(lk.glow_strength, 4))}[ashen_comp];"
        f"[ashen_comp]{tail}[{output_label}]"
    )


# --------------------------------------------------------------------------
# ffmpeg mux command builder
# --------------------------------------------------------------------------

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr"}
_PATTERN_RE = re.compile(r"%0?\d*d")


# container -> (default video codec, default audio codec). Blender
# Output > Encoding: MP4/MOV = H.264+AAC, WebM = VP9+Opus, MKV = either.
CONTAINER_CODECS: dict[str, tuple[str, str]] = {
    ".mp4": ("libx264", "aac"), ".m4v": ("libx264", "aac"),
    ".mov": ("libx264", "aac"), ".webm": ("libvpx-vp9", "libopus"),
    ".mkv": ("libx264", "aac"),
}
_LEGAL_VIDEO = {".mp4": {"libx264", "libx265"}, ".m4v": {"libx264", "libx265"},
                ".mov": {"libx264", "libx265", "prores_ks"},
                ".webm": {"libvpx-vp9", "libvpx"},
                ".mkv": {"libx264", "libx265", "libvpx-vp9", "libvpx"}}
_LEGAL_AUDIO = {".mp4": {"aac", "libmp3lame"}, ".m4v": {"aac"},
                ".mov": {"aac", "pcm_s16le"},
                ".webm": {"libopus", "libvorbis"},
                ".mkv": {"aac", "libopus", "libvorbis", "flac"}}


def container_codecs(out: PathLike) -> dict[str, Any]:
    """Legal/default codecs for an output container (.mp4/.mov/.webm/...)."""
    ext = Path(str(out)).suffix.lower()
    if ext not in CONTAINER_CODECS:
        raise ValueError(f"unknown container {ext!r}; "
                         f"choose from {sorted(CONTAINER_CODECS)}")
    dv, da = CONTAINER_CODECS[ext]
    return {"container": ext[1:], "video_codec": dv, "audio_codec": da,
            "legal_video": sorted(_LEGAL_VIDEO[ext]),
            "legal_audio": sorted(_LEGAL_AUDIO[ext])}


def mux_command(*, frames: PathLike, out: PathLike,
                preset: Union[str, Mapping[str, Any], OutputPreset, None] = "shorts",
                audio: Optional[PathLike] = None,
                look: Union[str, Mapping[str, Any], Look, None] = None,
                duration_s: Optional[float] = None,
                start_number: int = 1, fit: str = "pad",
                crf: Optional[int] = None, overwrite: bool = False,
                normalize_audio: bool = False,
                video_codec: Optional[str] = None,
                audio_codec: Optional[str] = None,
                ffmpeg: str = "ffmpeg") -> list[str]:
    """Build an ffmpeg argv (list, no shell) that muxes frames + audio to ``out``.

    ``frames`` may be an image-sequence pattern (``frames/%06d.png``), a
    video file, or a single still image (then ``duration_s`` is required).
    Audio is optional; ``normalize_audio`` adds YouTube-style loudnorm
    (-14 LUFS). The output is scaled/padded (or cropped) to the preset,
    tagged bt709, and given ``+faststart`` for mp4/mov.
    """
    p = get_preset(preset)
    frames_s, out_s = str(frames), str(out)
    if duration_s is not None and duration_s <= 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    if isinstance(start_number, bool) or not isinstance(start_number, int) \
            or start_number < 0:
        raise ValueError(f"start_number must be an int >= 0, "
                         f"got {start_number!r}")
    if crf is not None and (isinstance(crf, bool)
                            or not isinstance(crf, int)
                            or not 0 <= crf <= 51):
        raise ValueError(f"crf must be an int 0..51, got {crf!r}")
    if not frames_s.strip() or not out_s.strip():
        raise ValueError("frames and out must be non-empty paths")
    out_ext = Path(out_s).suffix.lower()
    if out_ext not in CONTAINER_CODECS:
        raise ValueError(f"out must end in .mp4/.mov/.mkv/.webm/.m4v, got {out_s!r}")
    # Container decides legal codecs: .webm cannot carry libx264/AAC.
    _dv, _da = CONTAINER_CODECS[out_ext]
    vcodec = video_codec or (p.video_codec if _dv == "libx264" else _dv)
    acodec = audio_codec or (p.audio_codec if _da == "aac" else _da)
    if vcodec not in _LEGAL_VIDEO[out_ext]:
        raise ValueError(f"video codec {vcodec!r} not legal in {out_ext}; "
                         f"choose from {sorted(_LEGAL_VIDEO[out_ext])}")
    if acodec not in _LEGAL_AUDIO[out_ext]:
        raise ValueError(f"audio codec {acodec!r} not legal in {out_ext}; "
                         f"choose from {sorted(_LEGAL_AUDIO[out_ext])}")

    cmd = [ffmpeg, "-hide_banner", "-y" if overwrite else "-n"]
    frames_ext = Path(_PATTERN_RE.sub("000000", frames_s)).suffix.lower()
    if _PATTERN_RE.search(frames_s):
        if frames_ext not in _IMAGE_EXTS:
            raise ValueError(f"frame pattern should end in an image extension, got {frames_s!r}")
        cmd += ["-framerate", _fmt_num(p.fps), "-start_number", str(start_number),
                "-i", frames_s]
    elif frames_ext in _VIDEO_EXTS:
        cmd += ["-i", frames_s]
    elif frames_ext in _IMAGE_EXTS:
        if duration_s is None:
            raise ValueError("a single still image needs duration_s")
        cmd += ["-loop", "1", "-framerate", _fmt_num(p.fps), "-i", frames_s]
    else:
        raise ValueError(f"frames must be a %06d-style image pattern, a video, "
                         f"or a still image; got {frames_s!r}")
    if audio is not None:
        cmd += ["-i", str(audio)]

    cmd += ["-filter_complex", filter_complex(p, look, fit=fit),
            "-map", "[vout]"]
    if audio is not None:
        cmd += ["-map", "1:a:0"]
        if normalize_audio:
            cmd += ["-af", "loudnorm=I=-14:TP=-1:LRA=11"]
        cmd += ["-c:a", acodec, "-b:a", p.audio_bitrate, "-ar", "48000"]
    if duration_s is not None:
        cmd += ["-t", _fmt_num(duration_s)]
    elif audio is not None and frames_ext in _VIDEO_EXTS:
        cmd += ["-shortest"]
    cmd += ["-c:v", vcodec]
    if vcodec in {"libx264", "libx265"}:
        cmd += ["-preset", "medium"]
    cmd += ["-crf", str(p.crf if crf is None else crf),
            "-pix_fmt", p.pix_fmt, "-r", _fmt_num(p.fps),
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-colorspace", "bt709"]
    if out_ext in {".mp4", ".mov", ".m4v"}:
        cmd += ["-movflags", "+faststart"]
    cmd.append(out_s)
    return cmd


def mux_command_str(**kw: Any) -> str:
    """Shell-quoted form of :func:`mux_command`, for display/logging only."""
    return shlex.join(mux_command(**kw))


def run_mux(*, timeout_s: Optional[float] = None, **kw: Any) -> dict[str, Any]:
    """Run :func:`mux_command` and report the result (never raises on ffmpeg failure)."""
    cmd = mux_command(**kw)
    if shutil.which(cmd[0]) is None:
        return {"ok": False, "returncode": None, "command": cmd,
                "out": str(kw["out"]), "error": f"{cmd[0]} not found on PATH"}
    Path(str(kw["out"])).parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": None, "command": cmd,
                "out": str(kw["out"]), "error": f"ffmpeg timed out after {timeout_s}s"}
    result: dict[str, Any] = {"ok": proc.returncode == 0,
                              "returncode": proc.returncode, "command": cmd,
                              "out": str(kw["out"])}
    if proc.returncode != 0:
        result["error"] = (proc.stderr or proc.stdout or "").strip()[-2000:]
    elif Path(str(kw["out"])).exists():
        result["output_bytes"] = Path(str(kw["out"])).stat().st_size
    return result


# --------------------------------------------------------------------------
# One-call plan + catalogue (the easy AI surface)
# --------------------------------------------------------------------------

def plan(*, frames: PathLike, out: PathLike,
         preset: Union[str, Mapping[str, Any], OutputPreset, None] = "shorts",
         audio: Optional[PathLike] = None,
         look: Union[str, Mapping[str, Any], Look, None] = None,
         duration_s: Optional[float] = None, **mux_kw: Any) -> dict[str, Any]:
    """Everything needed to render one output, as one JSON-serialisable dict."""
    p, lk = get_preset(preset), get_look(look)
    cmd = mux_command(frames=frames, out=out, preset=p, audio=audio, look=lk,
                      duration_s=duration_s, **mux_kw)
    return {
        "preset": p.to_dict(),
        "look": lk.to_dict(),
        "safe_area": safe_area(p, "shorts_ui" if p.orientation == "portrait"
                               else "title").to_dict(),
        "caption_area": caption_area(p).to_dict(),
        "duration_s": duration_s,
        "frame_count": p.frames_for(duration_s) if duration_s else None,
        "command": cmd,
        "command_str": shlex.join(cmd),
        "out": str(out),
    }


def describe() -> dict[str, Any]:
    """Catalogue of presets, looks and safe areas, for AI/human discovery."""
    return {
        "presets": list_presets(),
        "preset_aliases": dict(_PRESET_ALIASES),
        "looks": list_looks(),
        "safe_area_kinds": SAFE_AREA_KINDS,
        "functions": ["plan", "mux_command", "run_mux", "safe_area",
                      "caption_area", "filter_complex", "BatchQueue",
                      "frame_path", "frame_sequence", "stamp_text",
                      "stamp_filter", "aspect_fit",
                      "write_exr", "read_exr", "write_exr_sequence",
                      "read_exr_sequence", "exr_sequence_to_video"],
    }


# --------------------------------------------------------------------------
# Batch queue with resume manifest
# --------------------------------------------------------------------------

_JOB_STATUSES = ("pending", "running", "done", "failed", "skipped")
_MANIFEST_VERSION = 1


@dataclass
class BatchJob:
    id: str
    frames: str
    out: str
    preset: Any = "shorts"              # preset name, or dict for a custom size
    audio: Optional[str] = None
    look: Any = None                    # look name or parameter dict
    duration_s: Optional[float] = None
    status: str = "pending"
    attempts: int = 0
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    error: Optional[str] = None
    output_bytes: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)  # mux kwargs: fit, crf...

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BatchJob":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    def command(self) -> list[str]:
        return mux_command(frames=self.frames, out=self.out, preset=self.preset,
                           audio=self.audio, look=self.look,
                           duration_s=self.duration_s, overwrite=True, **self.extra)


def _job_id(spec: Mapping[str, Any]) -> str:
    """Deterministic id: re-adding the same job is a no-op (resume-safe)."""
    slug = re.sub(r"[^a-z0-9]+", "-", Path(str(spec["out"])).stem.lower()).strip("-")
    digest = hashlib.sha1(json.dumps(spec, sort_keys=True, default=str)
                          .encode()).hexdigest()[:8]
    return f"{slug or 'job'}-{digest}"


class BatchQueue:
    """A render queue persisted as a JSON manifest next to the outputs.

    The manifest is rewritten atomically after every state change, so a
    crash mid-render loses nothing: call :meth:`resume` on restart and
    ``running`` jobs go back to ``pending``, ``done`` jobs whose output
    file vanished are re-queued, and finished work is never re-rendered.
    """

    def __init__(self, manifest_path: PathLike):
        self.path = Path(manifest_path)
        self.jobs: list[BatchJob] = []
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"manifest {self.path} is not valid JSON: {exc}") from exc
            if data.get("version") != _MANIFEST_VERSION:
                raise ValueError(f"manifest {self.path}: unsupported version "
                                 f"{data.get('version')!r} (expected {_MANIFEST_VERSION})")
            self.jobs = [BatchJob.from_dict(j) for j in data.get("jobs", [])]

    # -- persistence -------------------------------------------------------
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": _MANIFEST_VERSION, "updated_at": _now(),
                   "jobs": [j.to_dict() for j in self.jobs]}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)      # atomic: never a half-written manifest

    # -- queueing ----------------------------------------------------------
    def add(self, *, frames: PathLike, out: PathLike,
            preset: Union[str, Mapping[str, Any], OutputPreset] = "shorts",
            audio: Optional[PathLike] = None,
            look: Union[str, Mapping[str, Any], Look, None] = None,
            duration_s: Optional[float] = None, **extra: Any) -> BatchJob:
        """Queue one job. Adding the identical job again returns the existing one."""
        resolved = get_preset(preset)
        # Named presets store by name; a custom size must store its dimensions
        # or the manifest could not rebuild the command after a restart.
        preset_name: Any = (resolved.name if PRESETS.get(resolved.name) == resolved
                            else resolved.to_dict())
        look_value = look.to_dict() if isinstance(look, Look) else look
        spec = {"frames": str(frames), "out": str(out), "preset": preset_name,
                "audio": str(audio) if audio is not None else None,
                "look": look_value, "duration_s": duration_s, "extra": extra}
        job_id = _job_id(spec)
        for job in self.jobs:
            if job.id == job_id:
                return job
            if job.out == spec["out"] and job.status not in ("failed", "skipped"):
                raise ValueError(f"output {spec['out']!r} is already queued by job "
                                 f"{job.id!r} with different inputs; refusing to "
                                 f"overwrite it silently")
        job = BatchJob(id=job_id, frames=spec["frames"], out=spec["out"],
                       preset=preset_name, audio=spec["audio"], look=look_value,
                       duration_s=duration_s, extra=extra)
        job.command()                   # validate now, not at render time
        self.jobs.append(job)
        self.save()
        return job

    def add_many(self, specs: Iterable[Mapping[str, Any]]) -> list[BatchJob]:
        return [self.add(**dict(spec)) for spec in specs]

    def get(self, job_id: str) -> BatchJob:
        for job in self.jobs:
            if job.id == job_id:
                return job
        raise KeyError(f"no job {job_id!r} in {self.path}")

    def pending(self) -> list[BatchJob]:
        return [j for j in self.jobs if j.status == "pending"]

    def next_pending(self) -> Optional[BatchJob]:
        pending = self.pending()
        return pending[0] if pending else None

    def summary(self) -> dict[str, int]:
        counts = {status: 0 for status in _JOB_STATUSES}
        for job in self.jobs:
            counts[job.status] = counts.get(job.status, 0) + 1
        counts["total"] = len(self.jobs)
        return counts

    # -- state transitions (each persists immediately) ---------------------
    def _set(self, job_id: str, status: str, error: Optional[str] = None) -> BatchJob:
        if status not in _JOB_STATUSES:
            raise ValueError(f"status must be one of {_JOB_STATUSES}, got {status!r}")
        job = self.get(job_id)
        job.status, job.error, job.updated_at = status, error, _now()
        if status == "running":
            job.attempts += 1
        if status == "done" and Path(job.out).exists():
            job.output_bytes = Path(job.out).stat().st_size
        self.save()
        return job

    def mark_running(self, job_id: str) -> BatchJob:
        return self._set(job_id, "running")

    def mark_done(self, job_id: str) -> BatchJob:
        return self._set(job_id, "done")

    def mark_failed(self, job_id: str, error: str) -> BatchJob:
        return self._set(job_id, "failed", error=str(error)[-2000:])

    def mark_skipped(self, job_id: str) -> BatchJob:
        return self._set(job_id, "skipped")

    # -- resume ------------------------------------------------------------
    def resume(self, *, check_outputs: bool = True,
               retry_failed: bool = False) -> list[BatchJob]:
        """Recover after a crash/interruption; returns the jobs now pending.

        ``running`` -> ``pending`` (it never finished); with
        ``check_outputs``, ``done`` jobs whose file is gone -> ``pending``;
        ``failed`` jobs only retry when ``retry_failed`` is set.
        """
        changed = False
        for job in self.jobs:
            if job.status == "running":
                job.status, changed = "pending", True
            elif job.status == "done" and check_outputs and not Path(job.out).exists():
                job.status, job.output_bytes, changed = "pending", None, True
            elif job.status == "failed" and retry_failed:
                job.status, job.error, changed = "pending", None, True
            if changed:
                job.updated_at = _now()
        if changed:
            self.save()
        return self.pending()

    # -- running -----------------------------------------------------------
    def run_all(self, *, limit: Optional[int] = None,
                runner: Optional[Callable[[BatchJob], Any]] = None,
                stop_on_error: bool = False) -> dict[str, Any]:
        """Render pending jobs in order; done/skipped/failed jobs are untouched.

        ``runner(job)`` defaults to running the job's ffmpeg command; it may
        raise or return ``{"ok": False, "error": ...}`` to fail the job.
        Returns the queue summary plus the ids rendered/failed this call.
        """
        rendered: list[str] = []
        failed: list[str] = []
        for job in self.pending()[:limit]:
            self.mark_running(job.id)
            try:
                if runner is not None:
                    result = runner(job)
                else:
                    result = run_mux(frames=job.frames, out=job.out,
                                     preset=job.preset, audio=job.audio,
                                     look=job.look, duration_s=job.duration_s,
                                     overwrite=True, **job.extra)
                if isinstance(result, Mapping) and result.get("ok") is False:
                    raise RuntimeError(result.get("error") or "render failed")
            except Exception as exc:    # one bad job must not kill the batch
                self.mark_failed(job.id, str(exc))
                failed.append(job.id)
                if stop_on_error:
                    break
            else:
                self.mark_done(job.id)
                rendered.append(job.id)
        return {**self.summary(), "rendered": rendered, "failed_now": failed}


# ------------------------------------------------- frame naming / stamp / fit
def frame_path(template: str, frame: int) -> str:
    """Blender-style frame placeholder: ``render_####.png`` + 42 ->
    ``render_0042.png``. Also accepts printf ``%04d``. A template with
    neither placeholder raises (it would overwrite one file per frame).
    Negative frames keep their sign inside the padding width.
    """
    if not isinstance(frame, int) or isinstance(frame, bool):
        raise ValueError(f"frame must be an int, got {frame!r}")
    m = re.search(r"#+", template)
    if m:
        width = len(m.group(0))
        return template[:m.start()] + f"{frame:0{width}d}" + template[m.end():]
    if re.search(r"%\d*d", template):
        return template % frame
    raise ValueError(f"template {template!r} has no #### or %04d placeholder; "
                     "every frame would write the same file")


def frame_sequence(template: str, start: int, end: int,
                   step: int = 1) -> list[str]:
    """All output paths for a frame range (Blender Frame Range + Step).

    Inclusive of ``end`` when it lands on the step grid; ``step`` may be
    negative for reverse renders. Empty range raises instead of
    silently planning a render of nothing.
    """
    if step == 0:
        raise ValueError("step must not be 0")
    frames = list(range(start, end + (1 if step > 0 else -1), step))
    if not frames:
        raise ValueError(f"empty frame range start={start} end={end} step={step}")
    return [frame_path(template, f) for f in frames]


def stamp_text(*, frame: int, fps: float = 24, scene: str = "",
               camera: str = "", note: str = "") -> str:
    """Metadata stamp line (Blender Output > Metadata / burn-in text).

    ``stamp_text(frame=42, fps=24, scene='hero')`` ->
    ``'hero  frame 42  00:00:01:18'`` (timecode HH:MM:SS:FF).
    """
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    total = int(frame)
    sign = "-" if total < 0 else ""
    total = abs(total)
    ff = total % int(round(fps)) if fps == int(fps) else int((total / fps % 1) * fps)
    secs = int(total / fps)
    tc = f"{sign}{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}:{ff:02d}"
    parts = [p for p in (scene, camera) if p]
    parts += [f"frame {frame}", tc]
    if note:
        parts.append(note)
    return "  ".join(parts)


def stamp_filter(text: str, *, fontsize: int = 28, margin: int = 24,
                 position: str = "bottom_left") -> str:
    """ffmpeg ``drawtext`` filter burning a stamp into the frame.

    Text is escaped for drawtext (``:``, ``'``, ``\\``, ``%``); position
    is one of bottom_left/bottom_right/top_left/top_right. Chain it
    after scale in a filter_complex. Needs a fontconfig font on the
    render box (ffmpeg default); no font file is bundled.
    """
    if position not in ("bottom_left", "bottom_right", "top_left", "top_right"):
        raise ValueError(f"unknown stamp position {position!r}")
    if fontsize < 8 or margin < 0:
        raise ValueError("fontsize >= 8 and margin >= 0 required")
    esc = (text.replace("\\", "\\\\").replace(":", "\\:")
           .replace("'", "\\'").replace("%", "\\%"))
    x = str(margin) if position.endswith("left") else f"w-tw-{margin}"
    y = str(margin) if position.startswith("top") else f"h-th-{margin}"
    return (f"drawtext=text='{esc}':fontsize={fontsize}:fontcolor=white:"
            f"box=1:boxcolor=black@0.45:boxborderw=8:x={x}:y={y}")


def aspect_fit(src_w: int, src_h: int, preset: Any = "shorts",
               mode: str = "fit") -> dict[str, Any]:
    """Fit a source frame into an output preset (letterbox / crop math).

    ``mode='fit'`` scales inside with bars, ``'fill'`` scales to cover
    and centre-crops, ``'stretch'`` distorts. Returns scaled size, bar
    sizes or crop rect, scale factor and the ffmpeg filter fragment.
    """
    if src_w < 1 or src_h < 1:
        raise ValueError(f"source size must be positive, got {src_w}x{src_h}")
    if mode not in ("fit", "fill", "stretch"):
        raise ValueError(f"mode must be fit/fill/stretch, got {mode!r}")
    p = get_preset(preset)
    if mode == "stretch":
        return {"mode": mode, "preset": p.name, "scale": None,
                "scaled": (p.width, p.height), "bars": (0, 0, 0, 0),
                "crop": None,
                "filter": f"scale={p.width}:{p.height},setsar=1"}
    scale = (min if mode == "fit" else max)(p.width / src_w, p.height / src_h)
    sw = max(2, int(round(src_w * scale / 2)) * 2)
    sh = max(2, int(round(src_h * scale / 2)) * 2)
    if mode == "fit":
        left, top = (p.width - sw) // 2, (p.height - sh) // 2
        return {"mode": mode, "preset": p.name, "scale": round(scale, 6),
                "scaled": (sw, sh),
                "bars": (left, top, p.width - sw - left, p.height - sh - top),
                "crop": None,
                "filter": (f"scale={sw}:{sh},pad={p.width}:{p.height}:"
                           f"{left}:{top},setsar=1")}
    cx, cy = (sw - p.width) // 2, (sh - p.height) // 2
    return {"mode": mode, "preset": p.name, "scale": round(scale, 6),
            "scaled": (sw, sh), "bars": (0, 0, 0, 0),
            "crop": (cx, cy, p.width, p.height),
            "filter": (f"scale={sw}:{sh},crop={p.width}:{p.height}:"
                       f"{cx}:{cy},setsar=1")}


# ------------------------------------------------------- render settings
@dataclass(frozen=True)
class RenderSettings:
    """Blender Output Properties in one wired object (wave25).

    Resolution preset (or explicit size) + fps + frame range/step +
    output path pattern (``####`` or ``%04d``) + overwrite flag +
    render region crop. ``frame_paths()`` expands the range,
    ``region_filter()`` is the ffmpeg crop for the region, and
    ``mux_kwargs()`` feeds :func:`mux_command` directly.
    """

    preset: Union[str, Mapping[str, Any], OutputPreset, None] = "film"
    fps: Optional[float] = None
    frame_start: int = 1
    frame_end: int = 250
    frame_step: int = 1
    output_path: str = "render_####.png"
    overwrite: bool = False
    region: Optional[Rect] = None  # render region crop, output pixels

    def __post_init__(self) -> None:
        p = get_preset(self.preset)
        object.__setattr__(self, "preset", p)
        fps = p.fps if self.fps is None else float(self.fps)
        if not 1 <= fps <= 240:
            raise ValueError(f"fps must be 1..240, got {fps}")
        object.__setattr__(self, "fps", fps)
        if self.frame_step == 0:
            raise ValueError("frame_step must not be 0")
        if (self.frame_end - self.frame_start) * self.frame_step < 0:
            raise ValueError(f"empty frame range {self.frame_start}.."
                             f"{self.frame_end} step {self.frame_step}")
        frame_path(self.output_path, self.frame_start)  # pattern must vary
        if self.region is not None:
            r = self.region
            if (r.x < 0 or r.y < 0 or r.width < 2 or r.height < 2
                    or r.right > p.width or r.bottom > p.height):
                raise ValueError(
                    f"region {r} outside {p.width}x{p.height} frame")

    @property
    def width(self) -> int:
        return self.region.width if self.region else self.preset.width

    @property
    def height(self) -> int:
        return self.region.height if self.region else self.preset.height

    @property
    def orientation(self) -> str:
        return ("portrait" if self.height > self.width else
                "landscape" if self.width > self.height else "square")

    @property
    def frame_count(self) -> int:
        return len(range(self.frame_start,
                         self.frame_end + (1 if self.frame_step > 0 else -1),
                         self.frame_step))

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps

    def frame_paths(self) -> list[str]:
        return frame_sequence(self.output_path, self.frame_start,
                              self.frame_end, self.frame_step)

    def region_filter(self) -> Optional[str]:
        if self.region is None:
            return None
        r = self.region
        return f"crop={r.width}:{r.height}:{r.x}:{r.y}"

    def crop_frame(self, image):
        """Crop a rendered frame (numpy HxWx3 or PIL) to the region."""
        if self.region is None:
            return image
        r = self.region
        if hasattr(image, "crop"):  # PIL
            return image.crop((r.x, r.y, r.right, r.bottom))
        return image[r.y:r.bottom, r.x:r.right]

    def mux_kwargs(self, out: PathLike, **kw: Any) -> dict[str, Any]:
        """kwargs for mux_command/run_mux honouring fps/overwrite/region size."""
        preset = replace(self.preset, width=self.width,
                         height=self.height, fps=self.fps)
        frames = re.sub(r"#+", lambda m: f"%0{len(m.group(0))}d",
                        self.output_path)
        return {"frames": frames, "out": out, "preset": preset,
                "start_number": self.frame_start,
                "overwrite": self.overwrite, **kw}

    def to_dict(self) -> dict[str, Any]:
        return {"preset": self.preset.name, "width": self.width,
                "height": self.height, "fps": self.fps,
                "frame_start": self.frame_start, "frame_end": self.frame_end,
                "frame_step": self.frame_step,
                "frame_count": self.frame_count,
                "duration_s": round(self.duration_s, 4),
                "output_path": self.output_path,
                "overwrite": self.overwrite,
                "region": self.region.to_dict() if self.region else None,
                "orientation": self.orientation}


# ------------------------------------------------- OpenEXR sequence (wave26)
# Real scanline EXR encode + decode (not a mux-command string): HDR float
# pixels survive a roundtrip, and ffmpeg's own EXR decoder reads the files
# we write (cross-checked in proof).  Supports HALF/FLOAT channels,
# none/ZIP/ZIPS compression, arbitrary channel names (R/G/B/A, Z, ...).
# Tiled/deep/PIZ/DWAA files raise with the fix instead of faking pixels.

_EXR_MAGIC = b"\x76\x2f\x31\x01"
# EXR spec compression codes: 0 none, 1 RLE, 2 ZIPS (1 scanline/chunk),
# 3 ZIP (16 scanlines/chunk), 4 PIZ, 8 DWAA -- only 0/2/3 supported.
_EXR_COMPRESSION = {"none": 0, "zips": 2, "zip": 3}
_EXR_LINES = {0: 1, 2: 1, 3: 16}
_EXR_TYPES = {"uint": 0, "half": 1, "float": 2}
_EXR_TYPE_SIZE = {0: 4, 1: 2, 2: 4}
_EXR_TYPE_FMT = {0: "I", 1: "e", 2: "f"}


def _exr_attr(name: str, atype: str, value: bytes) -> bytes:
    return (name.encode() + b"\0" + atype.encode() + b"\0"
            + struct.pack("<I", len(value)) + value)


def _exr_zip_encode(raw: bytes) -> bytes:
    """OpenEXR ZIP chunk packing: split even/odd, predictor, zlib.

    Inverse of the spec decode (predictor undo + interleave).  If the
    compressed form is not smaller, the raw bytes are stored as-is --
    the reader tells them apart by chunk size == raw size (spec rule).
    """
    import zlib
    packed = bytearray(raw[0::2] + raw[1::2])
    for i in range(len(packed) - 1, 0, -1):
        packed[i] = (packed[i] - packed[i - 1] + 128) & 0xFF
    comp = zlib.compress(bytes(packed), 6)
    return comp if len(comp) < len(raw) else raw


def _exr_zip_decode(blob: bytes, raw_size: int) -> bytes:
    import zlib
    if len(blob) == raw_size:
        return blob                      # stored uncompressed (spec)
    data = bytearray(zlib.decompress(blob))
    for i in range(1, len(data)):
        data[i] = (data[i - 1] + data[i] - 128) & 0xFF
    half = (len(data) + 1) // 2
    out = bytearray(len(data))
    out[0::2] = data[:half]
    out[1::2] = data[half:]
    return bytes(out)


def write_exr(path: PathLike, channels: Mapping[str, Sequence[float]],
              width: int, height: int, *, pixel_type: str = "half",
              compression: str = "zip") -> dict[str, Any]:
    """Write one scanline OpenEXR image from per-channel float planes.

    ``channels`` maps names (``R``/``G``/``B``/``A``/``Z``/...) to flat
    row-major sequences of ``width*height`` floats -- HDR values > 1.0
    are preserved (that is the point of EXR).  ``pixel_type`` is
    ``half`` (Blender default) or ``float``; ``compression`` is
    ``zip``/``zips``/``none``.  Returns a JSON-able receipt.
    """
    if width < 1 or height < 1:
        raise ValueError(f"width/height must be >= 1, got {width}x{height}")
    if pixel_type not in ("half", "float"):
        raise ValueError(f"pixel_type must be 'half' or 'float', "
                         f"got {pixel_type!r}")
    if compression not in _EXR_COMPRESSION:
        raise ValueError(f"compression must be one of "
                         f"{sorted(_EXR_COMPRESSION)}, got {compression!r}")
    if not channels:
        raise ValueError("channels must not be empty (e.g. {'R':...,"
                         "'G':..., 'B':...})")
    names = sorted(channels)             # EXR: channels alphabetical
    planes: dict[str, list[float]] = {}
    for name in names:
        if not name or not all(32 < ord(c) < 127 for c in name):
            raise ValueError(f"bad EXR channel name {name!r}")
        vals = channels[name]
        if len(vals) != width * height:
            raise ValueError(f"channel {name!r} has {len(vals)} values, "
                             f"need width*height={width * height}")
        planes[name] = vals
    ptype = _EXR_TYPES[pixel_type]
    comp = _EXR_COMPRESSION[compression]
    chan_list = b"".join(
        n.encode() + b"\0" + struct.pack("<iB3xii", ptype, 0, 1, 1)
        for n in names) + b"\0"
    header = _EXR_MAGIC + struct.pack("<I", 2)
    header += _exr_attr("channels", "chlist", chan_list)
    header += _exr_attr("compression", "compression", bytes([comp]))
    header += _exr_attr("dataWindow", "box2i",
                        struct.pack("<iiii", 0, 0, width - 1, height - 1))
    header += _exr_attr("displayWindow", "box2i",
                        struct.pack("<iiii", 0, 0, width - 1, height - 1))
    header += _exr_attr("lineOrder", "lineOrder", b"\0")
    header += _exr_attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += _exr_attr("screenWindowCenter", "v2f",
                        struct.pack("<ff", 0.0, 0.0))
    header += _exr_attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += b"\0"
    fmt = "<" + _EXR_TYPE_FMT[ptype] * width
    lines_per_chunk = _EXR_LINES[comp]
    chunks: list[bytes] = []
    for y0 in range(0, height, lines_per_chunk):
        raw = bytearray()
        for y in range(y0, min(y0 + lines_per_chunk, height)):
            for name in names:
                row = planes[name][y * width:(y + 1) * width]
                if hasattr(row, "tolist"):
                    row = row.tolist()
                raw += struct.pack(fmt, *row)
        blob = bytes(raw) if comp == 0 else _exr_zip_encode(bytes(raw))
        chunks.append(struct.pack("<iI", y0, len(blob)) + blob)
    offset = len(header) + 8 * len(chunks)
    offsets = []
    for chunk in chunks:
        offsets.append(offset)
        offset += len(chunk)
    out = Path(str(path))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(header + struct.pack(f"<{len(chunks)}Q", *offsets)
                    + b"".join(chunks))
    return {"path": str(out), "width": width, "height": height,
            "channels": names, "pixel_type": pixel_type,
            "compression": compression, "bytes": out.stat().st_size}


def read_exr(path: PathLike) -> dict[str, Any]:
    """Decode a scanline OpenEXR image to per-channel float planes.

    Returns ``{width, height, channels: {name: [floats]}, pixel_type,
    compression}`` with HDR values intact.  Supports none/ZIP/ZIPS and
    HALF/FLOAT/UINT channels (Blender's default output); tiled, deep,
    PIZ or DWAA files raise ValueError with the fix, never fake pixels.
    """
    data = Path(str(path)).read_bytes()
    if data[:4] != _EXR_MAGIC:
        raise ValueError(f"{path} is not an EXR file (bad magic)")
    version = struct.unpack("<I", data[4:8])[0]
    if version & 0x200:
        raise ValueError("tiled EXR not supported; save scanline EXR "
                         "(Blender: File Format OpenEXR, ZIP)")
    pos, attrs = 8, {}
    while pos < len(data) and data[pos] != 0:
        end = data.index(b"\0", pos)
        name = data[pos:end].decode("ascii", "replace"); pos = end + 1
        end = data.index(b"\0", pos)
        atype = data[pos:end].decode("ascii", "replace"); pos = end + 1
        size = struct.unpack("<I", data[pos:pos + 4])[0]; pos += 4
        attrs[name] = (atype, data[pos:pos + size]); pos += size
    pos += 1
    if "channels" not in attrs or "dataWindow" not in attrs:
        raise ValueError("EXR missing channels/dataWindow header")
    raw, channels, p = attrs["channels"][1], [], 0
    while raw[p] != 0:
        end = raw.index(b"\0", p)
        cname = raw[p:end].decode("ascii", "replace"); p = end + 1
        ptype, _plin, xs, ys = struct.unpack("<iB3xii", raw[p:p + 16])
        p += 16
        if xs != 1 or ys != 1:
            raise ValueError(f"EXR channel {cname!r} subsampling "
                             f"{xs}x{ys} not supported (use 1x1)")
        channels.append((cname, ptype))
    xmin, ymin, xmax, ymax = struct.unpack("<iiii", attrs["dataWindow"][1])
    width, height = xmax - xmin + 1, ymax - ymin + 1
    comp = attrs.get("compression", ("", b"\0"))[1][0]
    if comp not in _EXR_LINES:
        raise ValueError(f"EXR compression code {comp} not supported "
                         f"(use none/ZIP/ZIPS; PIZ/DWAA are refused, "
                         f"not faked)")
    lines_per_chunk = _EXR_LINES[comp]
    n_chunks = (height + lines_per_chunk - 1) // lines_per_chunk
    offsets = struct.unpack(f"<{n_chunks}Q", data[pos:pos + 8 * n_chunks])
    planes: dict[str, list[float]] = {n: [0.0] * (width * height)
                                      for n, _ in channels}
    for off in offsets:
        y0, packed = struct.unpack("<iI", data[off:off + 8])
        blob = data[off + 8:off + 8 + packed]
        n_lines = min(lines_per_chunk, height - (y0 - ymin))
        raw_size = n_lines * width * sum(_EXR_TYPE_SIZE[t]
                                         for _, t in channels)
        if comp != 0:
            blob = _exr_zip_decode(blob, raw_size)
        if len(blob) != raw_size:
            raise ValueError(f"EXR chunk at y={y0} decoded to "
                             f"{len(blob)} bytes, expected {raw_size}")
        cursor = 0
        for li in range(n_lines):
            y = y0 - ymin + li
            for cname, ptype in channels:
                fmt = "<" + _EXR_TYPE_FMT[ptype] * width
                vals = struct.unpack(fmt, blob[cursor:cursor + struct.calcsize(fmt)])
                cursor += struct.calcsize(fmt)
                if ptype == 0:           # UINT -> 0..1
                    vals = tuple(v / 4294967295.0 for v in vals)
                planes[cname][y * width:(y + 1) * width] = vals
    type_names = {v: k for k, v in _EXR_TYPES.items()}
    return {"width": width, "height": height, "channels": planes,
            "channel_types": {n: type_names[t] for n, t in channels},
            "compression": {v: k for k, v in _EXR_COMPRESSION.items()}[comp]}


def write_exr_sequence(frames: Iterable[Mapping[str, Sequence[float]]],
                       template: str, width: int, height: int, *,
                       start: int = 1, **kw: Any) -> list[dict[str, Any]]:
    """Write an EXR image sequence (``render_####.exr`` / ``%04d``).

    ``frames`` is an iterable of channel-plane dicts (see write_exr);
    frame numbers run from ``start``.  Returns one receipt per frame.
    Pair with mux_command(frames='render_%04d.exr', ...) or
    exr_sequence_to_video() to encode the sequence to a movie.
    """
    receipts = []
    for i, frame in enumerate(frames):
        receipts.append(write_exr(frame_path(template, start + i),
                                  frame, width, height, **kw))
    if not receipts:
        raise ValueError("frames is empty; nothing to write")
    return receipts


def read_exr_sequence(template: str, start: int, end: int) -> list[dict[str, Any]]:
    """Decode EXR frames ``start..end`` (inclusive) from a template."""
    return [read_exr(frame_path(template, f)) for f in range(start, end + 1)]


def exr_sequence_to_video(template: str, out: PathLike, *,
                          preset: Union[str, Mapping[str, Any],
                                        OutputPreset, None] = "film",
                          start: int = 1, audio: Optional[PathLike] = None,
                          overwrite: bool = True,
                          timeout_s: Optional[float] = None) -> dict[str, Any]:
    """Encode a real EXR sequence on disk to a movie via ffmpeg.

    The template may use ``####`` (converted to ``%04d`` for ffmpeg).
    ffmpeg decodes the EXR frames itself -- this is the encode half of
    the EXR-sequence row, verified by ffprobe frame count in proof.
    """
    frames = re.sub(r"#+", lambda m: f"%0{len(m.group(0))}d", template)
    if not frames.lower().endswith(".exr"):
        raise ValueError(f"EXR sequence template must end .exr, got {template!r}")
    return run_mux(frames=frames, out=out, preset=preset, audio=audio,
                   start_number=start, overwrite=overwrite,
                   timeout_s=timeout_s)
