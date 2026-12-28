"""ashen_easy.timeline -- a Blender-VSE-like timeline spec, the easy way.

Stdlib only, spec/planning: this module describes an edit (channels,
strips, transitions, audio strips, ducking, loudnorm, markers) and validates
it frame-accurately, handing you a JSON-serialisable plan plus ready-made
ffmpeg filter strings. Both halves execute for real: audio via ``ashen_easy.audio_render``
(strip mix + sidechain ducking + two-pass loudnorm, measured) with
``tl.render_audio('soundtrack.wav')``, and picture+sound+chapters via
``ashen_easy.video_render`` with ``tl.render_video('edit.mp4')``.

    from contrib.ashen_easy.timeline import Timeline

    tl = (Timeline(fps=30, width=1920, height=1080)
          .video("intro.mp4", seconds=4, channel=2)
          .crossfade(seconds=0.5)                      # into the next strip
          .video("main.mp4", seconds=20, channel=2)
          .text("Chapter 1", seconds=3, channel=3)
          .voice("vo.wav", seconds=24, channel=1)
          .music("bed.mp3", seconds=24, volume_db=-18)  # ch.4, parallel to voice
          .duck_music_under_voice(reduction_db=-12)
          .loudnorm("youtube")
          .marker("Intro", at_seconds=0)
          .marker("Main", at_seconds=4))
    print(tl.duration_seconds, tl.validate())          # [] == clean edit
    plan = tl.to_dict()                                # JSON-ready

Conventions (Blender VSE-like): channels are 1-based and higher channels sit
on top; ``frame_start`` is the first frame a strip occupies and the end is
exclusive (``end_frame == frame_start + duration_frames``); a transition
needs its two strips to actually overlap by at least the transition length
(the ``crossfade()`` helper arranges that when appending). Audio levels are
in dB, pan is -1 (left) .. +1 (right). Every mistake raises
:class:`TimelineError` with the fix written into the message.
"""
from __future__ import annotations

import difflib
import json
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

__all__ = [
    "TimelineError", "Timeline", "Strip", "Transition", "Marker",
    "AudioStripSpec", "DuckingSpec", "LoudnormSpec",
    "STRIP_KINDS", "TRANSITION_KINDS", "TRANSITION_ALIASES",
    "resolve_transition_kind", "BLEND_MODES", "AUDIO_ROLES",
    "LOUDNORM_PRESETS", "MARKER_COLORS",
    "make_timeline", "audio_strip", "loudnorm_preset", "ducking",
    "seconds_to_frames", "frames_to_seconds", "format_timecode",
    "parse_timecode", "describe", "cheat_sheet",
]

PathLike = Union[str, os.PathLike]


class TimelineError(ValueError):
    """A mistake with the fix written into the message."""


# --------------------------------------------------------------------------
# Catalogues
# --------------------------------------------------------------------------
STRIP_KINDS = ("movie", "image", "scene", "mask", "color", "text",
               "sound", "adjustment", "meta", "multicam")
# Blender VSE effect-strip names, normalised to snake_case.
TRANSITION_KINDS = ("crossfade", "gamma_cross", "wipe", "glow", "transform",
                    "speed", "color", "blur", "gaussian_blur", "text",
                    "multicam", "adjustment")
BLEND_MODES = ("replace", "alpha_over", "alpha_under", "add", "subtract",
               "multiply", "screen", "darken", "lighten", "overlay")
AUDIO_ROLES = ("voice", "music", "sfx", "ambience", "mix")
MARKER_COLORS = ("red", "orange", "yellow", "green", "blue", "purple",
                 "pink", "white", "black", "grey")

# Integrated loudness targets. I = LUFS, TP = true-peak dBTP, LRA = LU.
LOUDNORM_PRESETS: dict[str, dict[str, float]] = {
    "youtube":   dict(integrated=-14.0, true_peak=-1.0, range=11.0),
    "streaming": dict(integrated=-14.0, true_peak=-1.0, range=11.0),
    "podcast":   dict(integrated=-16.0, true_peak=-1.0, range=11.0),
    "social":    dict(integrated=-14.0, true_peak=-1.0, range=9.0),
    "broadcast": dict(integrated=-23.0, true_peak=-1.0, range=7.0),   # EBU R128
    "atsc":      dict(integrated=-24.0, true_peak=-2.0, range=7.0),   # ATSC A/85
    "film":      dict(integrated=-24.0, true_peak=-2.0, range=20.0),
    "quiet":     dict(integrated=-18.0, true_peak=-1.5, range=11.0),
}

_ALIASES = {
    "video": "movie", "clip": "movie", "film": "movie",
    "picture": "image", "still": "image", "photo": "image",
    "audio": "sound", "music": "sound", "voice": "sound", "sfx": "sound",
    "title": "text", "caption": "text", "subtitle": "text",
    "solid": "color", "colour": "color",
    "dissolve": "crossfade", "fade": "crossfade", "xfade": "crossfade",
    "cross": "crossfade", "cross_fade": "crossfade",
    "alpha_cross": "crossfade",
    "gamma": "gamma_cross", "gamma_crossfade": "gamma_cross",
    "gamma_dissolve": "gamma_cross", "slide": "wipe",
    "over": "alpha_over", "under": "alpha_under",
    "dialogue": "voice", "dialog": "voice", "narration": "voice", "vo": "voice",
    "bed": "music", "score": "music", "background": "ambience",
    "gray": "grey",
}


# Wave26: transition aliases are a public, documented surface (Blender
# VSE names + common synonyms), not a private accident.  Every alias
# resolves through the same _resolve path Transition/Timeline use.
TRANSITION_ALIASES = {k: _ALIASES[k] for k in (
    "dissolve", "fade", "xfade", "cross", "cross_fade", "alpha_cross",
    "gamma", "gamma_crossfade", "gamma_dissolve", "slide")}


def resolve_transition_kind(value: Any) -> str:
    """Canonical transition kind for a name/alias (``'dissolve'`` ->
    ``'crossfade'``, ``'Gamma Cross'`` -> ``'gamma_cross'``).

    Raises TimelineError naming the legal kinds for anything else --
    an unknown alias is never silently mapped to a default."""
    return _resolve(value, TRANSITION_KINDS, "transition kind")


def _resolve(value: Any, allowed: Sequence[str], what: str) -> str:
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in allowed:  # exact match wins: 'voice' is a role, not 'sound'
        key = _ALIASES.get(key, key)
    if key in allowed:
        return key
    close = difflib.get_close_matches(key, list(allowed), n=3)
    hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
    raise TimelineError(
        f"Unknown {what} {value!r}.{hint} Use one of: {', '.join(allowed)}.")


def _num(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TimelineError(f"{what} must be a number, got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        raise TimelineError(f"{what} must be finite, got {value!r}.")
    return out


def _fmt_num(value: float) -> str:
    """-14.0 -> '-14', 0.0316 -> '0.0316' (ffmpeg-friendly)."""
    if float(value) == int(value):
        return str(int(value))
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------
# Time helpers
# --------------------------------------------------------------------------
def _check_fps(fps: Any) -> float:
    fps = _num(fps, "fps")
    if not 1 <= fps <= 240:
        raise TimelineError(f"fps must be 1..240, got {fps:g}. "
                            "Common values: 24, 25, 30, 50, 60.")
    return fps


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Whole frames for a duration (round-half-up, never negative)."""
    fps = _check_fps(fps)
    seconds = _num(seconds, "seconds")
    if seconds < 0:
        raise TimelineError(f"seconds must be >= 0, got {seconds:g}.")
    return int(math.floor(seconds * fps + 0.5))


def frames_to_seconds(frames: int, fps: float) -> float:
    fps = _check_fps(fps)
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
        raise TimelineError(f"frames must be an int >= 0, got {frames!r}.")
    return frames / fps


def format_timecode(frame: int, fps: float) -> str:
    """Non-drop-frame ``HH:MM:SS:FF`` for a frame number."""
    fps = _check_fps(fps)
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise TimelineError(f"frame must be an int >= 0, got {frame!r}.")
    whole = int(round(fps))
    ff = frame % whole
    total_s = frame // whole
    return (f"{total_s // 3600:02d}:{total_s // 60 % 60:02d}:"
            f"{total_s % 60:02d}:{ff:02d}")


def parse_timecode(text: str, fps: float) -> int:
    """``'HH:MM:SS:FF'`` (or ``MM:SS:FF`` / ``SS:FF``) -> frame number."""
    fps = _check_fps(fps)
    parts = str(text).strip().replace(";", ":").split(":")
    if not 2 <= len(parts) <= 4 or not all(p.isdigit() for p in parts):
        raise TimelineError(
            f"Bad timecode {text!r}. Use 'HH:MM:SS:FF', e.g. '00:01:30:12'.")
    nums = [int(p) for p in parts]
    ff = nums.pop()
    if ff >= int(round(fps)):
        raise TimelineError(
            f"Timecode {text!r}: frame part {ff} must be < fps {fps:g}.")
    seconds = 0
    for n in nums:
        seconds = seconds * 60 + n
    return seconds_to_frames(seconds, fps) + ff


# --------------------------------------------------------------------------
# Audio specs: per-strip levels, ducking, loudnorm
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AudioStripSpec:
    """Levels for one sound strip (also usable standalone via audio_strip())."""

    role: str = "mix"                 # voice | music | sfx | ambience | mix
    volume_db: float = 0.0            # gain applied to the strip
    pan: float = 0.0                  # -1 left .. 0 centre .. +1 right
    fade_in_frames: int = 0
    fade_out_frames: int = 0
    mute: bool = False
    sample_rate: int = 48000
    channels: int = 2                 # 1 mono, 2 stereo
    bass_db: float = 0.0              # low shelf gain (ffmpeg bass)
    treble_db: float = 0.0            # high shelf gain (ffmpeg treble)
    reverb: float = 0.0               # 0 dry .. 1 wet (aecho tail)
    pitch_semitones: float = 0.0      # pitch shift, tempo kept (rubberband)
    # Volume automation: ((frame, volume_db), ...) strip-local frames,
    # linearly interpolated in dB; overrides volume_db when non-empty.
    volume_keyframes: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "role",
                           _resolve(self.role, AUDIO_ROLES, "audio role"))
        volume = _num(self.volume_db, "volume_db")
        if not -60 <= volume <= 24:
            raise TimelineError(
                f"volume_db must be -60..+24, got {volume:g}. "
                "Music beds usually sit at -24..-12 under voice.")
        object.__setattr__(self, "volume_db", volume)
        pan = _num(self.pan, "pan")
        if not -1 <= pan <= 1:
            raise TimelineError(f"pan must be -1 (left) .. +1 (right), got {pan:g}.")
        object.__setattr__(self, "pan", pan)
        for name in ("fade_in_frames", "fade_out_frames"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise TimelineError(f"{name} must be an int >= 0, got {v!r}.")
        if self.sample_rate not in (8000, 16000, 22050, 32000, 44100, 48000,
                                    88200, 96000):
            raise TimelineError(
                f"sample_rate {self.sample_rate!r} is unusual; use 48000 "
                "(video standard) or 44100.")
        if self.channels not in (1, 2):
            raise TimelineError(f"channels must be 1 (mono) or 2 (stereo), "
                                f"got {self.channels!r}.")
        for name, lo, hi in (("bass_db", -20, 20), ("treble_db", -20, 20),
                             ("reverb", 0, 1), ("pitch_semitones", -12, 12)):
            v = _num(getattr(self, name), name)
            if not lo <= v <= hi:
                raise TimelineError(f"{name} must be {lo}..{hi}, got {v:g}.")
            object.__setattr__(self, name, v)
        keys: list[tuple[int, float]] = []
        for item in self.volume_keyframes or ():
            try:
                frame, db = item
            except (TypeError, ValueError) as exc:
                raise TimelineError(
                    "volume_keyframes are (frame, volume_db) pairs, e.g. "
                    f"volume_keyframes=((0, 0), (60, -24)); got {item!r}.") from exc
            if isinstance(frame, bool) or not isinstance(frame, int) \
                    or frame < 0:
                raise TimelineError("volume keyframe frame must be an int "
                                    f">= 0, got {frame!r}.")
            db = _num(db, "volume keyframe dB")
            if not -60 <= db <= 24:
                raise TimelineError(
                    f"volume keyframe dB must be -60..+24, got {db:g}.")
            keys.append((frame, db))
        keys.sort()
        if len({f for f, _ in keys}) != len(keys):
            raise TimelineError("volume_keyframes has two keys on one frame; "
                                "keep one dB value per frame.")
        object.__setattr__(self, "volume_keyframes", tuple(keys))

    @property
    def volume_linear(self) -> float:
        return 10 ** (self.volume_db / 20.0)

    def _keyframe_volume_filter(self, fps: float) -> str:
        """Per-frame volume expression interpolating the keyframes in dB
        (strip-local time ``t``; holds the end values outside the keys)."""
        pts = [(frames_to_seconds(f, fps), db)
               for f, db in self.volume_keyframes]
        expr = _fmt_num(pts[-1][1])
        for (t0, d0), (t1, d1) in reversed(list(zip(pts, pts[1:]))):
            expr = (f"if(lt(t,{_fmt_num(t1)}),{_fmt_num(d0)}"
                    f"+({_fmt_num(d1)}-{_fmt_num(d0)})"
                    f"*(t-{_fmt_num(t0)})/{_fmt_num(t1 - t0)},{expr})")
        if pts[0][0] > 0:
            expr = (f"if(lt(t,{_fmt_num(pts[0][0])}),"
                    f"{_fmt_num(pts[0][1])},{expr})")
        return f"volume='pow(10,({expr})/20)':eval=frame"

    def ffmpeg_filters(self, fps: float = 30.0,
                       duration_frames: Optional[int] = None) -> list[str]:
        """ffmpeg audio filter chain for this strip: pitch/EQ, volume (or
        keyframed volume), pan, fades, reverb -- in that order."""
        out: list[str] = []
        if self.mute:
            return ["volume=0"]
        if self.pitch_semitones:
            out.append("rubberband=pitch="
                       + _fmt_num(2 ** (self.pitch_semitones / 12.0)))
        if self.bass_db:
            out.append(f"bass=g={_fmt_num(self.bass_db)}:f=100")
        if self.treble_db:
            out.append(f"treble=g={_fmt_num(self.treble_db)}:f=3000")
        if self.volume_keyframes:
            out.append(self._keyframe_volume_filter(fps))
        elif self.volume_db:
            out.append(f"volume={_fmt_num(self.volume_db)}dB")
        if self.pan and self.channels == 2:
            left = math.sqrt((1 - self.pan) / 2)
            right = math.sqrt((1 + self.pan) / 2)
            out.append(f"pan=stereo|c0={left:.4f}*c0|c1={right:.4f}*c1")
        if self.fade_in_frames:
            out.append("afade=t=in:st=0:d="
                       + _fmt_num(frames_to_seconds(self.fade_in_frames, fps)))
        if self.fade_out_frames:
            if duration_frames is None:
                raise TimelineError(
                    "fade_out needs the strip duration: pass duration_frames= "
                    "so the fade start can be computed.")
            start = frames_to_seconds(
                max(0, duration_frames - self.fade_out_frames), fps)
            out.append("afade=t=out:st=" + _fmt_num(start) + ":d="
                       + _fmt_num(frames_to_seconds(self.fade_out_frames, fps)))
        if self.reverb:
            # Three-tap echo tail; decays scale with wetness. The tail is
            # only heard while the strip runs -- leave the strip longer
            # than the source if you want it to ring out.
            d = 0.55 * self.reverb
            out.append(f"aecho=0.8:0.9:60|120|240:"
                       f"{d:.3f}|{d * 0.6:.3f}|{d * 0.36:.3f}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "volume_db": self.volume_db, "pan": self.pan,
                "fade_in_frames": self.fade_in_frames,
                "fade_out_frames": self.fade_out_frames, "mute": self.mute,
                "sample_rate": self.sample_rate, "channels": self.channels,
                "bass_db": self.bass_db, "treble_db": self.treble_db,
                "reverb": self.reverb,
                "pitch_semitones": self.pitch_semitones,
                "volume_keyframes": [list(k) for k in self.volume_keyframes]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AudioStripSpec":
        return cls(**{k: v for k, v in dict(data).items()
                      if k in cls.__dataclass_fields__})


def audio_strip(role: str = "mix", *, volume_db: float = 0.0, pan: float = 0.0,
                fade_in_frames: int = 0, fade_out_frames: int = 0,
                mute: bool = False, sample_rate: int = 48000,
                channels: int = 2, **kw: Any) -> AudioStripSpec:
    """One-call audio strip spec: ``audio_strip('music', volume_db=-18)``.
    Extra kwargs: bass_db/treble_db/reverb/pitch_semitones/volume_keyframes."""
    return AudioStripSpec(role=role, volume_db=volume_db, pan=pan,
                          fade_in_frames=fade_in_frames,
                          fade_out_frames=fade_out_frames, mute=mute,
                          sample_rate=sample_rate, channels=channels, **kw)


@dataclass(frozen=True)
class DuckingSpec:
    """Sidechain ducking: lower ``target_role`` whenever ``trigger_role``
    (usually voice) is present. ``reduction_db`` is the intended dip."""

    trigger_role: str = "voice"
    target_role: str = "music"
    reduction_db: float = -12.0
    threshold_db: float = -24.0       # trigger level that starts the dip
    ratio: float = 8.0                # sidechain compressor ratio
    attack_ms: float = 20.0
    release_ms: float = 300.0
    makeup_db: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "trigger_role",
                           _resolve(self.trigger_role, AUDIO_ROLES, "audio role"))
        object.__setattr__(self, "target_role",
                           _resolve(self.target_role, AUDIO_ROLES, "audio role"))
        if self.trigger_role == self.target_role:
            raise TimelineError(
                f"Ducking trigger and target are both {self.trigger_role!r}; "
                "duck e.g. target 'music' under trigger 'voice'.")
        for name, lo, hi in (("reduction_db", -36, 0), ("threshold_db", -60, 0),
                             ("ratio", 1, 20), ("attack_ms", 0.01, 2000),
                             ("release_ms", 0.01, 9000), ("makeup_db", 0, 24)):
            v = _num(getattr(self, name), name)
            if not lo <= v <= hi:
                raise TimelineError(f"{name} must be {lo}..{hi}, got {v:g}.")
            object.__setattr__(self, name, v)

    @property
    def threshold_linear(self) -> float:
        return 10 ** (self.threshold_db / 20.0)

    def ffmpeg_filter(self) -> str:
        """ffmpeg ``sidechaincompress`` filter (apply to target, feed trigger
        as the sidechain input)."""
        return ("sidechaincompress="
                f"threshold={self.threshold_linear:.6f}"
                f":ratio={_fmt_num(self.ratio)}"
                f":attack={_fmt_num(self.attack_ms)}"
                f":release={_fmt_num(self.release_ms)}"
                f":makeup={10 ** (self.makeup_db / 20.0):.6f}"
                ":link=average:detection=rms:knee=1")

    def to_dict(self) -> dict[str, Any]:
        return {"trigger_role": self.trigger_role,
                "target_role": self.target_role,
                "reduction_db": self.reduction_db,
                "threshold_db": self.threshold_db, "ratio": self.ratio,
                "attack_ms": self.attack_ms, "release_ms": self.release_ms,
                "makeup_db": self.makeup_db,
                "ffmpeg_filter": self.ffmpeg_filter()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DuckingSpec":
        return cls(**{k: v for k, v in dict(data).items()
                      if k in cls.__dataclass_fields__})


def ducking(trigger: str = "voice", target: str = "music", *,
            reduction_db: float = -12.0, **kw: Any) -> DuckingSpec:
    """One-call ducking spec: ``ducking('voice', 'music', reduction_db=-12)``."""
    return DuckingSpec(trigger_role=trigger, target_role=target,
                       reduction_db=reduction_db, **kw)


@dataclass(frozen=True)
class LoudnormSpec:
    """ffmpeg ``loudnorm`` parameters (EBU R128). Ranges are ffmpeg's own:
    I -70..-5 LUFS, TP -9..0 dBTP, LRA 1..20 LU. Fill the ``measured_*``
    fields from a first-pass analysis for an accurate linear second pass."""

    integrated: float = -14.0         # I, LUFS
    true_peak: float = -1.0           # TP, dBTP
    range: float = 11.0               # LRA, LU
    dual_mono: bool = False
    linear: bool = True               # second pass only; needs measured_*
    measured_integrated: Optional[float] = None
    measured_true_peak: Optional[float] = None
    measured_range: Optional[float] = None
    measured_threshold: Optional[float] = None
    offset: Optional[float] = None
    preset: Optional[str] = None

    def __post_init__(self) -> None:
        for name, lo, hi in (("integrated", -70, -5), ("true_peak", -9, 0),
                             ("range", 1, 20)):
            v = _num(getattr(self, name), f"loudnorm {name}")
            if not lo <= v <= hi:
                raise TimelineError(
                    f"loudnorm {name} must be {lo}..{hi}, got {v:g}. "
                    "Presets: " + ", ".join(LOUDNORM_PRESETS) + ".")
            object.__setattr__(self, name, v)
        measured = (self.measured_integrated, self.measured_true_peak,
                    self.measured_range, self.measured_threshold, self.offset)
        if any(m is not None for m in measured) and not all(
                m is not None for m in measured):
            raise TimelineError(
                "Two-pass loudnorm needs ALL measured_* fields plus offset "
                "(from the first-pass JSON), or none of them for one pass.")

    @property
    def two_pass_ready(self) -> bool:
        return self.measured_integrated is not None

    def ffmpeg_filter(self) -> str:
        parts = [f"I={_fmt_num(self.integrated)}",
                 f"TP={_fmt_num(self.true_peak)}",
                 f"LRA={_fmt_num(self.range)}"]
        if self.dual_mono:
            parts.append("dual_mono=true")
        if self.two_pass_ready:
            parts += [f"measured_I={_fmt_num(self.measured_integrated)}",
                      f"measured_TP={_fmt_num(self.measured_true_peak)}",
                      f"measured_LRA={_fmt_num(self.measured_range)}",
                      f"measured_thresh={_fmt_num(self.measured_threshold)}",
                      f"offset={_fmt_num(self.offset)}",
                      f"linear={'true' if self.linear else 'false'}"]
        return "loudnorm=" + ":".join(parts)

    def analysis_filter(self) -> str:
        """First-pass filter: run this, read its JSON, fill measured_*."""
        return (f"loudnorm=I={_fmt_num(self.integrated)}"
                f":TP={_fmt_num(self.true_peak)}"
                f":LRA={_fmt_num(self.range)}:print_format=json")

    def with_measured(self, measured: Mapping[str, Any]) -> "LoudnormSpec":
        """Second-pass spec from first-pass JSON (ffmpeg's key names)."""
        try:
            return replace(
                self,
                measured_integrated=float(measured["input_i"]),
                measured_true_peak=float(measured["input_tp"]),
                measured_range=float(measured["input_lra"]),
                measured_threshold=float(measured["input_thresh"]),
                offset=float(measured["target_offset"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise TimelineError(
                "measured loudnorm data needs ffmpeg first-pass keys "
                "input_i/input_tp/input_lra/input_thresh/target_offset; "
                f"got keys {sorted(measured) if isinstance(measured, Mapping) else measured!r}.") from exc

    def to_dict(self) -> dict[str, Any]:
        return {"preset": self.preset, "integrated": self.integrated,
                "true_peak": self.true_peak, "range": self.range,
                "dual_mono": self.dual_mono, "linear": self.linear,
                "measured_integrated": self.measured_integrated,
                "measured_true_peak": self.measured_true_peak,
                "measured_range": self.measured_range,
                "measured_threshold": self.measured_threshold,
                "offset": self.offset, "ffmpeg_filter": self.ffmpeg_filter()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LoudnormSpec":
        return cls(**{k: v for k, v in dict(data).items()
                      if k in cls.__dataclass_fields__})


def loudnorm_preset(name: Union[str, Mapping[str, Any], LoudnormSpec, None]
                    = "youtube", **overrides: Any) -> LoudnormSpec:
    """Resolve a preset name / dict / spec: ``loudnorm_preset('podcast')``."""
    if isinstance(name, LoudnormSpec):
        return replace(name, **overrides) if overrides else name
    if isinstance(name, Mapping):
        data = dict(name)
        data.pop("ffmpeg_filter", None)
        data.update(overrides)
        return LoudnormSpec.from_dict(data)
    if name is None:
        return LoudnormSpec(**overrides)
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in LOUDNORM_PRESETS:
        close = difflib.get_close_matches(key, list(LOUDNORM_PRESETS), n=3)
        hint = f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""
        raise TimelineError(f"Unknown loudnorm preset {name!r}.{hint} Use one "
                            f"of: {', '.join(LOUDNORM_PRESETS)}, or pass "
                            "integrated=/true_peak=/range= numbers.")
    return LoudnormSpec(**{**LOUDNORM_PRESETS[key], **overrides}, preset=key)


# --------------------------------------------------------------------------
# Strips, transitions, markers
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Strip:
    """One VSE-like strip. ``duration_frames`` is its length *on the
    timeline*; with ``speed`` != 1 it consumes ``duration * speed`` source
    frames after ``trim_start_frames``."""

    name: str
    kind: str = "movie"
    channel: int = 1
    frame_start: int = 0
    duration_frames: int = 1
    source: Optional[str] = None      # file path, scene name, text, hex colour
    trim_start_frames: int = 0
    source_duration_frames: Optional[int] = None
    speed: float = 1.0
    opacity: float = 1.0
    blend: str = "alpha_over"
    mute: bool = False
    locked: bool = False
    audio: Optional[AudioStripSpec] = None
    # VSE strip transform + colour modifiers (executed by video_render):
    offset_x: int = 0                 # px right of canvas centre
    offset_y: int = 0                 # px below canvas centre
    scale: float = 1.0                # 0.5 = picture-in-picture half size
    rotation_deg: float = 0.0         # clockwise degrees
    brightness: float = 0.0           # -1..1 (ffmpeg eq)
    contrast: float = 1.0             # 0..3, 1 = unchanged
    saturation: float = 1.0           # 0..3, 0 = greyscale
    hue_deg: float = 0.0              # hue rotation, degrees
    camera: Optional[str] = None      # camera bound to this strip
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise TimelineError("A strip needs a name, e.g. name='intro'.")
        object.__setattr__(self, "kind",
                           _resolve(self.kind, STRIP_KINDS, "strip kind"))
        object.__setattr__(self, "blend",
                           _resolve(self.blend, BLEND_MODES, "blend mode"))
        if isinstance(self.channel, bool) or not isinstance(self.channel, int) \
                or self.channel < 1:
            raise TimelineError(
                f"channel must be an int >= 1 (higher = on top), "
                f"got {self.channel!r}.")
        for name, lo in (("frame_start", 0), ("duration_frames", 1),
                         ("trim_start_frames", 0)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise TimelineError(f"{name} must be an int >= {lo}, got {v!r}.")
        if self.source_duration_frames is not None and (
                isinstance(self.source_duration_frames, bool)
                or not isinstance(self.source_duration_frames, int)
                or self.source_duration_frames < 1):
            raise TimelineError("source_duration_frames must be an int >= 1 or "
                                f"None, got {self.source_duration_frames!r}.")
        speed = _num(self.speed, "speed")
        if not 0 < speed <= 100:
            raise TimelineError(f"speed must be > 0 (1 = normal, 0.5 = half, "
                                f"2 = double), got {speed:g}.")
        object.__setattr__(self, "speed", speed)
        opacity = _num(self.opacity, "opacity")
        if not 0 <= opacity <= 1:
            raise TimelineError(f"opacity must be 0..1, got {opacity:g}.")
        object.__setattr__(self, "opacity", opacity)
        for name in ("offset_x", "offset_y"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int):
                raise TimelineError(f"{name} must be an int (pixels from "
                                    f"canvas centre), got {v!r}.")
        for name, lo, hi in (("scale", 0.05, 8), ("rotation_deg", -360, 360),
                             ("brightness", -1, 1), ("contrast", 0, 3),
                             ("saturation", 0, 3), ("hue_deg", -360, 360)):
            v = _num(getattr(self, name), name)
            if not lo <= v <= hi:
                raise TimelineError(f"{name} must be {lo}..{hi}, got {v:g}.")
            object.__setattr__(self, name, v)
        if self.kind == "sound" and self.audio is None:
            object.__setattr__(self, "audio", AudioStripSpec())
        if self.audio is not None and not isinstance(self.audio, AudioStripSpec):
            object.__setattr__(self, "audio",
                               AudioStripSpec.from_dict(self.audio))
        object.__setattr__(self, "meta", dict(self.meta))

    @property
    def end_frame(self) -> int:
        """Exclusive end: first frame *after* the strip."""
        return self.frame_start + self.duration_frames

    @property
    def frame_end_inclusive(self) -> int:
        return self.end_frame - 1

    @property
    def is_audio(self) -> bool:
        return self.kind == "sound"

    @property
    def source_frames_needed(self) -> float:
        return self.trim_start_frames + self.duration_frames * self.speed

    def covers(self, frame: int) -> bool:
        return self.frame_start <= frame < self.end_frame

    def overlap_frames(self, other: "Strip") -> int:
        return max(0, min(self.end_frame, other.end_frame)
                   - max(self.frame_start, other.frame_start))

    def duration_seconds(self, fps: float) -> float:
        return frames_to_seconds(self.duration_frames, fps)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "channel": self.channel,
                "frame_start": self.frame_start,
                "duration_frames": self.duration_frames,
                "end_frame": self.end_frame, "source": self.source,
                "trim_start_frames": self.trim_start_frames,
                "source_duration_frames": self.source_duration_frames,
                "speed": self.speed, "opacity": self.opacity,
                "blend": self.blend, "mute": self.mute, "locked": self.locked,
                "audio": self.audio.to_dict() if self.audio else None,
                "offset_x": self.offset_x, "offset_y": self.offset_y,
                "scale": self.scale, "rotation_deg": self.rotation_deg,
                "brightness": self.brightness, "contrast": self.contrast,
                "saturation": self.saturation, "hue_deg": self.hue_deg,
                "camera": self.camera, "meta": dict(self.meta)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Strip":
        data = {k: v for k, v in dict(data).items()
                if k in cls.__dataclass_fields__}
        if isinstance(data.get("audio"), Mapping):
            data["audio"] = AudioStripSpec.from_dict(data["audio"])
        return cls(**data)


@dataclass(frozen=True)
class Transition:
    """An effect strip joining two strips that overlap on the timeline."""

    strip_a: str                      # outgoing strip name
    strip_b: str                      # incoming strip name
    kind: str = "crossfade"
    duration_frames: int = 15
    name: Optional[str] = None
    direction: Optional[str] = None   # wipe: left/right/up/down/diagonal
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind",
                           _resolve(self.kind, TRANSITION_KINDS,
                                    "transition kind"))
        if self.strip_a == self.strip_b:
            raise TimelineError(
                f"A transition needs two different strips, got "
                f"{self.strip_a!r} twice.")
        if isinstance(self.duration_frames, bool) \
                or not isinstance(self.duration_frames, int) \
                or self.duration_frames < 1:
            raise TimelineError("transition duration_frames must be an int "
                                f">= 1, got {self.duration_frames!r}.")
        if self.direction is not None:
            direction = str(self.direction).strip().lower()
            if direction not in ("left", "right", "up", "down", "diagonal"):
                raise TimelineError(
                    f"wipe direction must be left/right/up/down/diagonal, "
                    f"got {self.direction!r}.")
            object.__setattr__(self, "direction", direction)
        if self.name is None:
            object.__setattr__(self, "name",
                               f"{self.kind}:{self.strip_a}->{self.strip_b}")
        object.__setattr__(self, "meta", dict(self.meta))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind,
                "strip_a": self.strip_a, "strip_b": self.strip_b,
                "duration_frames": self.duration_frames,
                "direction": self.direction, "meta": dict(self.meta)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Transition":
        return cls(**{k: v for k, v in dict(data).items()
                      if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class Marker:
    """A timeline marker / chapter point."""

    name: str
    frame: int
    color: str = "white"
    note: str = ""
    camera: Optional[str] = None   # Bind Camera to Marker

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise TimelineError("A marker needs a name, e.g. name='Intro'.")
        if isinstance(self.frame, bool) or not isinstance(self.frame, int) \
                or self.frame < 0:
            raise TimelineError(f"marker frame must be an int >= 0, "
                                f"got {self.frame!r}.")
        object.__setattr__(self, "color",
                           _resolve(self.color, MARKER_COLORS, "marker colour"))

    def timestamp(self, fps: float) -> str:
        """YouTube-style ``MM:SS`` (or ``HH:MM:SS`` past an hour)."""
        total = int(frames_to_seconds(self.frame, fps))
        if total >= 3600:
            return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"
        return f"{total // 60:02d}:{total % 60:02d}"

    def to_dict(self, fps: Optional[float] = None) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "frame": self.frame,
                               "color": self.color, "note": self.note,
                               "camera": self.camera}
        if fps is not None:
            out["seconds"] = frames_to_seconds(self.frame, fps)
            out["timecode"] = format_timecode(self.frame, fps)
            out["timestamp"] = self.timestamp(fps)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Marker":
        return cls(**{k: v for k, v in dict(data).items()
                      if k in cls.__dataclass_fields__})


# --------------------------------------------------------------------------
# The timeline
# --------------------------------------------------------------------------
class Timeline:
    """Chainable easy builder + validator. See the module docstring."""

    def __init__(self, fps: float = 30.0, width: Optional[int] = None,
                 height: Optional[int] = None, name: str = "timeline"):
        self.fps = _check_fps(fps)
        for label, v in (("width", width), ("height", height)):
            if v is not None and (isinstance(v, bool)
                                  or not isinstance(v, int) or v < 16):
                raise TimelineError(f"{label} must be an int >= 16 or None, "
                                    f"got {v!r}.")
        self.width, self.height, self.name = width, height, str(name)
        self.strips: list[Strip] = []
        self.transitions: list[Transition] = []
        self.markers: list[Marker] = []
        self.ducking_specs: list[DuckingSpec] = []
        self.loudnorm_spec: Optional[LoudnormSpec] = None
        self._pending_transition: Optional[dict[str, Any]] = None
        self.preview_range: Optional[tuple[int, int]] = None
        self.channel_locked: set[int] = set()
        self.channel_muted: set[int] = set()
        self.cameras: dict[str, dict[str, Any]] = {}
        self._active_camera: Optional[str] = None

    # -- frame/second conversion bound to this timeline --------------------
    def frames(self, seconds: float) -> int:
        return seconds_to_frames(seconds, self.fps)

    def seconds(self, frames: int) -> float:
        return frames_to_seconds(frames, self.fps)

    def _duration(self, frames: Optional[int], seconds: Optional[float],
                  what: str = "strip") -> int:
        if (frames is None) == (seconds is None):
            raise TimelineError(
                f"Give exactly one of frames= or seconds= for the {what} "
                f"length, e.g. seconds=4.")
        out = frames if frames is not None else self.frames(seconds)
        if isinstance(out, bool) or not isinstance(out, int) or out < 1:
            raise TimelineError(f"{what} length must be >= 1 frame, got "
                                f"{out!r} (seconds={seconds!r}).")
        return out

    def _start(self, at_frame: Optional[int], at_seconds: Optional[float],
               channel: int) -> int:
        if at_frame is not None and at_seconds is not None:
            raise TimelineError("Give at_frame= or at_seconds=, not both.")
        if at_seconds is not None:
            return self.frames(at_seconds)
        if at_frame is not None:
            if isinstance(at_frame, bool) or not isinstance(at_frame, int) \
                    or at_frame < 0:
                raise TimelineError(f"at_frame must be an int >= 0, "
                                    f"got {at_frame!r}.")
            return at_frame
        # Append after the last strip on this channel (minus a pending
        # transition's overlap, which is how a VSE crossfade is laid out).
        ends = [s.end_frame for s in self.strips if s.channel == channel]
        start = max(ends) if ends else 0
        if self._pending_transition and ends:
            start = max(0, start - self._pending_transition["duration_frames"])
        return start

    # -- adding strips -------------------------------------------------------
    def add(self, strip: Union[Strip, Mapping[str, Any]]) -> "Timeline":
        strip = Strip.from_dict(strip) if isinstance(strip, Mapping) else strip
        if not isinstance(strip, Strip):
            raise TimelineError(f"add() takes a Strip or dict, got {strip!r}.")
        if any(s.name == strip.name for s in self.strips):
            raise TimelineError(
                f"Duplicate strip name {strip.name!r}; names must be unique "
                "so transitions can reference them. Rename one.")
        self.strips.append(strip)
        return self

    def _add_easy(self, kind: str, source: Optional[str], *,
                  name: Optional[str], channel: int,
                  frames: Optional[int], seconds: Optional[float],
                  at_frame: Optional[int], at_seconds: Optional[float],
                  **kw: Any) -> "Timeline":
        duration = self._duration(frames, seconds, kind)
        start = self._start(at_frame, at_seconds, channel)
        if name is None:
            base = (Path(str(source)).stem if source and kind in
                    ("movie", "image", "sound") else kind)
            name, n = base, 2
            while any(s.name == name for s in self.strips):
                name, n = f"{base}_{n}", n + 1
        previous = None
        if self._pending_transition:
            same = [s for s in self.strips if s.channel == channel]
            previous = max(same, key=lambda s: s.end_frame) if same else None
            if previous is None:
                raise TimelineError(
                    "crossfade()/transition() was queued but there is no "
                    f"earlier strip on channel {channel} to transition from. "
                    "Add a strip first, then queue the transition.")
        self.add(Strip(name=name, kind=kind, channel=channel,
                       frame_start=start, duration_frames=duration,
                       source=source, **kw))
        if self._pending_transition:
            pending, self._pending_transition = self._pending_transition, None
            self.transitions.append(Transition(
                strip_a=previous.name, strip_b=name, **pending))
        return self

    def video(self, source: str, *, seconds: Optional[float] = None,
              frames: Optional[int] = None, channel: int = 2,
              name: Optional[str] = None, at_frame: Optional[int] = None,
              at_seconds: Optional[float] = None, **kw: Any) -> "Timeline":
        """Append a movie strip (after the last strip on its channel)."""
        return self._add_easy("movie", source, name=name, channel=channel,
                              frames=frames, seconds=seconds,
                              at_frame=at_frame, at_seconds=at_seconds, **kw)

    def image(self, source: str, *, seconds: Optional[float] = None,
              frames: Optional[int] = None, channel: int = 2,
              name: Optional[str] = None, at_frame: Optional[int] = None,
              at_seconds: Optional[float] = None, **kw: Any) -> "Timeline":
        return self._add_easy("image", source, name=name, channel=channel,
                              frames=frames, seconds=seconds,
                              at_frame=at_frame, at_seconds=at_seconds, **kw)

    def scene(self, source: str, *, seconds: Optional[float] = None,
              frames: Optional[int] = None, channel: int = 2,
              name: Optional[str] = None, at_frame: Optional[int] = None,
              at_seconds: Optional[float] = None, **kw: Any) -> "Timeline":
        """Append a rendered-scene strip (source = scene/shot name)."""
        return self._add_easy("scene", source, name=name, channel=channel,
                              frames=frames, seconds=seconds,
                              at_frame=at_frame, at_seconds=at_seconds, **kw)

    def color(self, colour: str = "#000000", *, seconds: Optional[float] = None,
              frames: Optional[int] = None, channel: int = 2,
              name: Optional[str] = None, at_frame: Optional[int] = None,
              at_seconds: Optional[float] = None, **kw: Any) -> "Timeline":
        return self._add_easy("color", colour, name=name, channel=channel,
                              frames=frames, seconds=seconds,
                              at_frame=at_frame, at_seconds=at_seconds, **kw)

    def text(self, text: str, *, seconds: Optional[float] = None,
             frames: Optional[int] = None, channel: int = 3,
             name: Optional[str] = None, at_frame: Optional[int] = None,
             at_seconds: Optional[float] = None, **kw: Any) -> "Timeline":
        return self._add_easy("text", text, name=name, channel=channel,
                              frames=frames, seconds=seconds,
                              at_frame=at_frame, at_seconds=at_seconds, **kw)

    def sound(self, source: str, *, role: str = "mix",
              volume_db: float = 0.0, pan: float = 0.0,
              fade_in_seconds: float = 0.0, fade_out_seconds: float = 0.0,
              bass_db: float = 0.0, treble_db: float = 0.0,
              reverb: float = 0.0, pitch_semitones: float = 0.0,
              volume_keyframes: Any = (),
              seconds: Optional[float] = None, frames: Optional[int] = None,
              channel: int = 1, name: Optional[str] = None,
              at_frame: Optional[int] = None,
              at_seconds: Optional[float] = None,
              audio: Optional[AudioStripSpec] = None,
              **kw: Any) -> "Timeline":
        """Append a sound strip with its audio spec (role/level/pan/fades,
        EQ bass_db/treble_db, reverb 0..1, pitch_semitones, and
        volume_keyframes=((frame, db), ...) automation)."""
        if audio is None:
            audio = AudioStripSpec(
                role=role, volume_db=volume_db, pan=pan,
                fade_in_frames=self.frames(fade_in_seconds),
                fade_out_frames=self.frames(fade_out_seconds),
                bass_db=bass_db, treble_db=treble_db, reverb=reverb,
                pitch_semitones=pitch_semitones,
                volume_keyframes=volume_keyframes)
        return self._add_easy("sound", source, name=name, channel=channel,
                              frames=frames, seconds=seconds,
                              at_frame=at_frame, at_seconds=at_seconds,
                              audio=audio, **kw)

    def voice(self, source: str, **kw: Any) -> "Timeline":
        kw.setdefault("role", "voice")
        return self.sound(source, **kw)

    def music(self, source: str, **kw: Any) -> "Timeline":
        # Default channels: 1 voice, 2 video, 3 text, 4 music -- so a music
        # bed runs parallel to voice instead of appending after it (two
        # strips may not overlap on one channel without a transition).
        kw.setdefault("channel", 4)
        kw.setdefault("role", "music")
        kw.setdefault("volume_db", -18.0)
        return self.sound(source, **kw)

    # -- transitions ---------------------------------------------------------
    def transition(self, kind: str = "crossfade", *,
                   seconds: Optional[float] = None,
                   frames: Optional[int] = None,
                   direction: Optional[str] = None) -> "Timeline":
        """Queue a transition into the *next* appended strip on that channel;
        the next strip is pulled back so the two overlap by its length."""
        duration = self._duration(frames, seconds, "transition")
        self._pending_transition = {
            "kind": _resolve(kind, TRANSITION_KINDS, "transition kind"),
            "duration_frames": duration, "direction": direction}
        return self

    def crossfade(self, *, seconds: Optional[float] = None,
                  frames: Optional[int] = None) -> "Timeline":
        return self.transition("crossfade", seconds=seconds, frames=frames)

    def add_transition(self, strip_a: str, strip_b: str,
                       kind: str = "crossfade", *,
                       seconds: Optional[float] = None,
                       frames: Optional[int] = None,
                       direction: Optional[str] = None) -> "Timeline":
        """Attach a transition to two existing (already overlapping) strips."""
        for n in (strip_a, strip_b):
            if not any(s.name == n for s in self.strips):
                raise TimelineError(
                    f"No strip named {n!r}. Strips: "
                    f"{[s.name for s in self.strips]}.")
        self.transitions.append(Transition(
            strip_a=strip_a, strip_b=strip_b, kind=kind,
            duration_frames=self._duration(frames, seconds, "transition"),
            direction=direction))
        return self

    # -- editing operations (Blender VSE cut/ripple/duplicate/slip) ----------
    def _unique_name(self, base: str) -> str:
        name, n = base, 2
        while any(s.name == name for s in self.strips):
            name, n = f"{base}_{n}", n + 1
        return name

    def _replace_strip(self, old: Strip, new: Strip) -> Strip:
        self.strips[self.strips.index(old)] = new
        return new

    def split(self, name: str, *, at_frame: Optional[int] = None,
              at_seconds: Optional[float] = None) -> tuple[str, str]:
        """Cut a strip in two at a frame inside it (VSE ``K``). The first
        part keeps the name; returns ``(first_name, second_name)``. Source
        trim/speed carry over so playback is seamless; fades stay on the
        outer edges; a transition into the strip stays with the first part,
        a transition out of it moves to the second."""
        s = self.strip(name)
        if (at_frame is None) == (at_seconds is None):
            raise TimelineError("split() needs exactly one of at_frame= or "
                                "at_seconds=, e.g. tl.split('main', "
                                "at_seconds=4).")
        at = at_frame if at_frame is not None else self.frames(at_seconds)
        if not s.frame_start < at < s.end_frame:
            raise TimelineError(
                f"split point frame {at} is not inside strip {name!r} "
                f"(frames {s.frame_start}..{s.frame_end_inclusive}); pick a "
                "frame strictly between its start and end.")
        first_len = at - s.frame_start
        audio_a = audio_b = s.audio
        if s.audio is not None:
            keys = s.audio.volume_keyframes
            if keys:  # keep the automation continuous across the cut
                db_at = keys[-1][1]
                for (f0, d0), (f1, d1) in zip(keys, keys[1:]):
                    if f0 <= first_len <= f1:
                        db_at = d0 + (d1 - d0) * (first_len - f0) / (f1 - f0)
                        break
                if first_len < keys[0][0]:
                    db_at = keys[0][1]
                keys_a = tuple(k for k in keys if k[0] < first_len) \
                    + ((first_len, db_at),)
                keys_b = ((0, db_at),) + tuple(
                    (f - first_len, db) for f, db in keys if f > first_len)
            else:
                keys_a = keys_b = ()
            audio_a = replace(s.audio, fade_out_frames=0,
                              volume_keyframes=keys_a)
            audio_b = replace(s.audio, fade_in_frames=0,
                              volume_keyframes=keys_b)
        first = replace(s, duration_frames=first_len, audio=audio_a)
        second = replace(
            s, name=self._unique_name(f"{name}_2"), frame_start=at,
            duration_frames=s.end_frame - at, audio=audio_b,
            trim_start_frames=s.trim_start_frames
            + int(round(first_len * s.speed)))
        idx = self.strips.index(s)
        self.strips[idx:idx + 1] = [first, second]
        self.transitions = [
            replace(t, strip_a=second.name) if t.strip_a == name else t
            for t in self.transitions]
        return first.name, second.name

    def remove(self, name: str) -> Strip:
        """Delete a strip, leaving a gap; its transitions go too."""
        s = self.strip(name)
        self.strips.remove(s)
        self.transitions = [t for t in self.transitions
                            if name not in (t.strip_a, t.strip_b)]
        return s

    def ripple_delete(self, name: str) -> Strip:
        """Delete a strip and pull later strips on its channel (and later
        markers) earlier by its duration, closing the gap (VSE ripple)."""
        s = self.remove(name)
        # A strip crossfading out of the deleted one starts before its end;
        # pull it to the deleted strip's start instead of past it.
        self.strips = [
            replace(x, frame_start=x.frame_start - min(
                s.duration_frames, x.frame_start - s.frame_start))
            if x.channel == s.channel and x.frame_start > s.frame_start
            else x for x in self.strips]
        # Markers after the strip shift with it; markers strictly inside
        # the deleted strip go with it (their moment no longer exists).
        self.markers = sorted(
            (replace(m, frame=m.frame - s.duration_frames)
             if m.frame >= s.end_frame else m
             for m in self.markers
             if not s.frame_start < m.frame < s.end_frame),
            key=lambda m: m.frame)
        return s

    def duplicate(self, name: str, *, at_frame: Optional[int] = None,
                  at_seconds: Optional[float] = None,
                  channel: Optional[int] = None,
                  new_name: Optional[str] = None) -> str:
        """Copy a strip (default: appended after the last strip on its
        channel); returns the copy's name."""
        s = self.strip(name)
        ch = s.channel if channel is None else channel
        start = self._start(at_frame, at_seconds, ch)
        copy = replace(s, name=new_name or self._unique_name(f"{name}_copy"),
                       channel=ch, frame_start=start)
        self.add(copy)
        return copy.name

    def slip(self, name: str, frames: int) -> Strip:
        """Shift the source window under a strip without moving it on the
        timeline (VSE slip): ``trim_start_frames += frames``."""
        s = self.strip(name)
        if isinstance(frames, bool) or not isinstance(frames, int):
            raise TimelineError(f"slip frames must be an int, got {frames!r}.")
        if s.trim_start_frames + frames < 0:
            raise TimelineError(
                f"slip({name!r}, {frames}) would move the source window "
                f"before frame 0 (trim is {s.trim_start_frames}); slip by "
                f"at most {-s.trim_start_frames}.")
        return self._replace_strip(
            s, replace(s, trim_start_frames=s.trim_start_frames + frames))

    def move(self, name: str, *, at_frame: Optional[int] = None,
             at_seconds: Optional[float] = None,
             channel: Optional[int] = None) -> Strip:
        """Move a strip to a new start frame and/or channel."""
        s = self.strip(name)
        if at_frame is None and at_seconds is None and channel is None:
            raise TimelineError("move() needs at_frame=, at_seconds= and/or "
                                "channel=, e.g. tl.move('title', channel=5).")
        start = s.frame_start
        if at_frame is not None or at_seconds is not None:
            start = self._start(at_frame, at_seconds, s.channel)
        return self._replace_strip(
            s, replace(s, frame_start=start,
                       channel=s.channel if channel is None else channel))


    # -- breadth: VSE edit ops ---------------------------------------------
    def mask(self, source: str, *, seconds=None, frames=None,
             channel: int = 3, name=None, at_frame=None,
             at_seconds=None, **kw) -> "Timeline":
        """Append a mask strip (Blender Mask strip)."""
        return self._add_easy("mask", source,
                              name=name or Path(str(source)).stem, channel=channel,
                              frames=frames, seconds=seconds,
                              at_frame=at_frame, at_seconds=at_seconds, **kw)

    def multicam(self, source: str, *, seconds=None, frames=None,
                 channel: int = 3, name=None, at_frame=None,
                 at_seconds=None, **kw) -> "Timeline":
        """Append a multicam selector strip; ``source`` names the angle
        channel it selects (stored in meta['angle'] too)."""
        kw.setdefault("meta", {})["angle"] = source
        return self._add_easy("multicam", source, name=name or source,
                              channel=channel, frames=frames,
                              seconds=seconds, at_frame=at_frame,
                              at_seconds=at_seconds, **kw)

    def set_preview_range(self, start_frame: int, end_frame: int):
        """Preview range (Blender Use Preview Range): playback/render
        window inside the full timeline."""
        if not (0 <= start_frame < end_frame):
            raise TimelineError("preview range needs 0 <= start < end")
        self.preview_range = (int(start_frame), int(end_frame))
        return self

    def lock_channel(self, channel: int, locked: bool = True):
        (self.channel_locked.add if locked
         else self.channel_locked.discard)(int(channel))
        return self

    def mute_channel(self, channel: int, muted: bool = True):
        (self.channel_muted.add if muted
         else self.channel_muted.discard)(int(channel))
        return self

    def top_strip_at(self, frame: int):
        """Highest visible (unmuted strip + channel) strip at ``frame``,
        or None -- what the preview shows."""
        visible = [s for s in self.strips_at(frame) if not s.mute
                   and s.channel not in self.channel_muted]
        return visible[-1] if visible else None

    def bind_camera(self, marker_name: str, camera: str):
        """Bind Camera to Marker: from that marker on, ``camera`` is
        active until the next bound marker."""
        for i, m in enumerate(self.markers):
            if m.name == marker_name:
                self.markers[i] = replace(m, camera=str(camera))
                return self
        raise TimelineError(f"No marker named {marker_name!r}; markers: "
                            f"{[m.name for m in self.markers]}")

    def camera_at(self, frame: int):
        """Active bound camera at ``frame`` (last bound marker <= frame)."""
        active = None
        for m in sorted(self.markers, key=lambda m: m.frame):
            if m.frame <= frame and m.camera:
                active = m.camera
        return active

    # -- multiple cameras / active select / camera per strip -------------
    def add_camera(self, name: str, eye=(4, -7, 3), target=(0, 0, 0.7),
                   fov: float = 40.0) -> "Timeline":
        """Register a named camera (eye/target in metres, fov degrees).
        The first camera added becomes the active camera."""
        name = str(name).strip()
        if not name:
            raise TimelineError("A camera needs a name, e.g. 'CamWide'.")
        if name in self.cameras:
            raise TimelineError(f"Duplicate camera {name!r}; cameras: "
                                f"{sorted(self.cameras)}.")
        def _p(v, what):
            try:
                out = [float(x) for x in v]
            except (TypeError, ValueError):
                raise TimelineError(f"camera {what} must be [x, y, z], "
                                    f"got {v!r}.") from None
            if len(out) != 3:
                raise TimelineError(f"camera {what} must be [x, y, z], "
                                    f"got {v!r}.")
            return out
        eye, target = _p(eye, "eye"), _p(target, "target")
        if eye == target:
            raise TimelineError("camera eye and target must differ.")
        fov = _num(fov, "fov")
        if not 1 < fov < 175:
            raise TimelineError(f"camera fov must be 1..175 degrees, "
                                f"got {fov:g}.")
        self.cameras[name] = {"eye": eye, "target": target, "fov": fov}
        if self._active_camera is None:
            self._active_camera = name
        return self

    def set_active_camera(self, name: str) -> "Timeline":
        """Select the active camera (Blender's active camera). Marker
        binds still switch at their frame in camera_at/resolve_camera."""
        if name not in self.cameras:
            raise TimelineError(f"No camera named {name!r}; cameras: "
                                f"{sorted(self.cameras) or 'none yet'}. "
                                "Add one with add_camera().")
        self._active_camera = name
        return self

    @property
    def active_camera(self) -> Optional[str]:
        """Name of the manually selected active camera, or None."""
        return self._active_camera

    def set_strip_camera(self, strip_name: str, camera: str) -> "Timeline":
        """Bind a camera to one strip (camera per strip)."""
        if camera not in self.cameras:
            raise TimelineError(f"No camera named {camera!r}; cameras: "
                                f"{sorted(self.cameras) or 'none yet'}.")
        strip = self.strip(strip_name)
        self._replace_strip(strip, replace(strip, camera=camera))
        return self

    def camera_for_strip(self, strip_name: str) -> Optional[str]:
        return self.strip(strip_name).camera

    def resolve_camera(self, frame: int) -> Optional[str]:
        """Camera that renders ``frame``: top strip's bound camera if
        any, else the marker-bound camera at that frame (camera
        switch at marker), else the active camera."""
        top = self.top_strip_at(frame)
        if top is not None and top.camera:
            return top.camera
        return self.camera_at(frame) or self._active_camera

    def roll_edit(self, name_a: str, name_b: str, frames: int):
        """Roll edit: move the cut between adjacent strips A|B by
        ``frames`` (A grows/shrinks, B's start+trim follow, total and
        B's end unchanged)."""
        a, b = self.strip(name_a), self.strip(name_b)
        if a.channel != b.channel or b.frame_start < a.frame_start:
            raise TimelineError("roll_edit needs A before B on one channel")
        new_a_len = a.duration_frames + frames
        new_b_start = b.frame_start + frames
        if new_a_len < 1 or b.end_frame - new_b_start < 1:
            raise TimelineError("roll would shrink a strip below 1 frame")
        if b.trim_start_frames + frames < 0:
            raise TimelineError("roll would need source before frame 0")
        self._replace_strip(a, replace(a, duration_frames=new_a_len))
        self._replace_strip(b, replace(
            b, frame_start=new_b_start,
            duration_frames=b.end_frame - new_b_start,
            trim_start_frames=b.trim_start_frames + int(round(
                frames * b.speed))))
        return self

    def ripple_trim(self, name: str, frames: int):
        """Ripple trim: change a strip's length by ``frames`` and shift
        every later strip on the channel (and later markers) with it."""
        s = self.strip(name)
        if s.duration_frames + frames < 1:
            raise TimelineError("ripple trim would shrink below 1 frame")
        self._replace_strip(s, replace(
            s, duration_frames=s.duration_frames + frames))
        self.strips = [
            replace(x, frame_start=x.frame_start + frames)
            if x.channel == s.channel and x.frame_start >= s.end_frame
            else x for x in self.strips]
        self.markers = sorted(
            (replace(m, frame=m.frame + frames)
             if m.frame >= s.end_frame else m for m in self.markers),
            key=lambda m: m.frame)
        return self

    def slide(self, name: str, frames: int):
        """Slide edit: move a strip by ``frames``; neighbours on the
        channel trim/extend to fill (their far ends stay put)."""
        s = self.strip(name)
        if s.frame_start + frames < 0:
            raise TimelineError("slide would move the strip before frame 0")
        same = sorted((x for x in self.strips
                       if x.channel == s.channel and x.name != name),
                      key=lambda x: x.frame_start)
        prev = [x for x in same if x.end_frame <= s.frame_start]
        nxt = [x for x in same if x.frame_start >= s.end_frame]
        if prev:
            p = prev[-1]
            if p.duration_frames + frames < 1:
                raise TimelineError("slide would crush the previous strip")
            self._replace_strip(p, replace(
                p, duration_frames=p.duration_frames + frames))
        if nxt:
            n = nxt[0]
            if n.duration_frames - frames < 1 or \
                    n.trim_start_frames + frames < 0:
                raise TimelineError("slide would crush the next strip")
            self._replace_strip(n, replace(
                n, frame_start=n.frame_start + frames,
                duration_frames=n.duration_frames - frames,
                trim_start_frames=n.trim_start_frames + int(round(
                    frames * n.speed))))
        self._replace_strip(s, replace(s, frame_start=s.frame_start + frames))
        return self

    def swap(self, name_a: str, name_b: str):
        """Swap two strips' timeline positions (channels kept)."""
        a, b = self.strip(name_a), self.strip(name_b)
        self._replace_strip(a, replace(a, frame_start=b.frame_start))
        self._replace_strip(b, replace(b, frame_start=a.frame_start))
        return self

    def to_edl(self, title: str = "ASHEN") -> str:
        """CMX3600 EDL export: one event per picture strip, source and
        record timecodes at the timeline fps."""
        lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
        events = sorted((s for s in self.strips if not s.is_audio),
                        key=lambda s: (s.frame_start, s.channel))
        for i, s in enumerate(events, 1):
            src_in = s.trim_start_frames
            src_out = src_in + int(round(s.duration_frames * s.speed))
            lines.append(
                f"{i:03d}  AX       V     C        "
                f"{format_timecode(src_in, self.fps)} "
                f"{format_timecode(src_out, self.fps)} "
                f"{format_timecode(s.frame_start, self.fps)} "
                f"{format_timecode(s.end_frame, self.fps)}")
            lines.append(f"* FROM CLIP NAME: {s.source or s.name}")
        return "\n".join(lines) + "\n"

    # -- markers, ducking, loudnorm -------------------------------------------
    def marker(self, name: str, *, at_frame: Optional[int] = None,
               at_seconds: Optional[float] = None, color: str = "white",
               note: str = "", camera: Optional[str] = None) -> "Timeline":
        if (at_frame is None) == (at_seconds is None):
            raise TimelineError("Give exactly one of at_frame= or at_seconds= "
                                "for the marker, e.g. at_seconds=4.")
        frame = at_frame if at_frame is not None else self.frames(at_seconds)
        self.markers.append(Marker(name=name, frame=frame, color=color,
                                   note=note, camera=camera))
        self.markers.sort(key=lambda m: m.frame)
        return self

    def duck(self, trigger: str = "voice", target: str = "music", *,
             reduction_db: float = -12.0, **kw: Any) -> "Timeline":
        self.ducking_specs.append(ducking(trigger, target,
                                          reduction_db=reduction_db, **kw))
        return self

    def duck_music_under_voice(self, reduction_db: float = -12.0,
                               **kw: Any) -> "Timeline":
        return self.duck("voice", "music", reduction_db=reduction_db, **kw)

    def loudnorm(self, preset: Union[str, Mapping[str, Any], LoudnormSpec,
                                     None] = "youtube",
                 **overrides: Any) -> "Timeline":
        self.loudnorm_spec = loudnorm_preset(preset, **overrides)
        return self

    def render_audio(self, out: PathLike, **kw: Any) -> dict[str, Any]:
        """Really render the sound strips (mix + ducking + loudnorm) to
        ``out`` via ffmpeg; returns the measured report. See
        ashen_easy.audio_render.render_timeline_audio for options."""
        try:
            from .audio_render import render_timeline_audio
        except ImportError:
            from audio_render import render_timeline_audio  # type: ignore
        return render_timeline_audio(self, out, **kw)

    def render_video(self, out: PathLike, **kw: Any) -> dict[str, Any]:
        """Really render the edit (picture strips composited by channel,
        crossfades, sound mix, marker chapters) to ``out`` via ffmpeg;
        returns the ffprobe-measured report. See
        ashen_easy.video_render.render_timeline_video for options/limits."""
        try:
            from .video_render import render_timeline_video
        except ImportError:
            from video_render import render_timeline_video  # type: ignore
        return render_timeline_video(self, out, **kw)

    # -- queries ---------------------------------------------------------------
    @property
    def duration_frames(self) -> int:
        return max((s.end_frame for s in self.strips), default=0)

    @property
    def duration_seconds(self) -> float:
        return self.seconds(self.duration_frames)

    @property
    def channels(self) -> list[int]:
        return sorted({s.channel for s in self.strips})

    def strip(self, name: str) -> Strip:
        for s in self.strips:
            if s.name == name:
                return s
        raise TimelineError(f"No strip named {name!r}. Strips: "
                            f"{[s.name for s in self.strips]}.")

    def strips_at(self, frame: int) -> list[Strip]:
        """Strips covering ``frame``, bottom channel first (top last)."""
        return sorted((s for s in self.strips if s.covers(frame)),
                      key=lambda s: s.channel)

    def audio_strips(self, role: Optional[str] = None) -> list[Strip]:
        out = [s for s in self.strips if s.is_audio]
        if role is not None:
            role = _resolve(role, AUDIO_ROLES, "audio role")
            out = [s for s in out if s.audio and s.audio.role == role]
        return out

    def gaps(self, channel: Optional[int] = None) -> list[dict[str, Any]]:
        """Empty ranges between strips, per channel (transition overlaps
        are not gaps)."""
        out: list[dict[str, Any]] = []
        for ch in ([channel] if channel is not None else self.channels):
            cursor = 0
            for s in sorted((s for s in self.strips if s.channel == ch),
                            key=lambda s: s.frame_start):
                if s.frame_start > cursor:
                    out.append({"channel": ch, "frame_start": cursor,
                                "end_frame": s.frame_start,
                                "duration_frames": s.frame_start - cursor})
                cursor = max(cursor, s.end_frame)
        return out

    # -- validation --------------------------------------------------------------
    def validate(self) -> list[str]:
        """All problems with this edit as fix-it strings; [] == clean."""
        issues: list[str] = []
        if not self.strips:
            issues.append("Timeline has no strips; add one, e.g. "
                          ".video('clip.mp4', seconds=4).")
        covered: set[tuple[str, str]] = set()
        for t in self.transitions:
            names = {s.name for s in self.strips}
            if t.strip_a not in names or t.strip_b not in names:
                issues.append(f"Transition {t.name!r} references a missing "
                              "strip; check strip names.")
                continue
            a, b = self.strip(t.strip_a), self.strip(t.strip_b)
            covered.add((a.name, b.name))
            covered.add((b.name, a.name))
            overlap = a.overlap_frames(b)
            if overlap < t.duration_frames:
                issues.append(
                    f"Transition {t.name!r} is {t.duration_frames} frames but "
                    f"{a.name!r}/{b.name!r} overlap by only {overlap}; move "
                    f"{b.name!r} earlier or shorten the transition.")
            if t.duration_frames > min(a.duration_frames, b.duration_frames):
                issues.append(
                    f"Transition {t.name!r} ({t.duration_frames}f) is longer "
                    f"than its shorter strip ({min(a.duration_frames, b.duration_frames)}f).")
        for i, a in enumerate(self.strips):
            if a.source_duration_frames is not None \
                    and a.source_frames_needed > a.source_duration_frames:
                issues.append(
                    f"Strip {a.name!r} needs {a.source_frames_needed:g} source "
                    f"frames (trim + duration x speed) but its source is only "
                    f"{a.source_duration_frames}; shorten it, lower speed, or "
                    "reduce trim_start_frames.")
            if a.audio and a.audio.fade_in_frames + a.audio.fade_out_frames \
                    > a.duration_frames:
                issues.append(
                    f"Strip {a.name!r}: fade_in + fade_out exceed its "
                    f"{a.duration_frames}-frame duration.")
            if a.audio and a.audio.volume_keyframes and \
                    a.audio.volume_keyframes[-1][0] > a.duration_frames:
                issues.append(
                    f"Strip {a.name!r}: last volume keyframe at frame "
                    f"{a.audio.volume_keyframes[-1][0]} is past its "
                    f"{a.duration_frames}-frame duration.")
            for b in self.strips[i + 1:]:
                if a.channel == b.channel and a.overlap_frames(b) \
                        and (a.name, b.name) not in covered:
                    issues.append(
                        f"Strips {a.name!r} and {b.name!r} overlap by "
                        f"{a.overlap_frames(b)} frames on channel {a.channel} "
                        "with no transition; move one, change channel, or add "
                        "a crossfade.")
        for spec in self.ducking_specs:
            for role in (spec.trigger_role, spec.target_role):
                if not self.audio_strips(role):
                    issues.append(
                        f"Ducking {spec.target_role!r} under "
                        f"{spec.trigger_role!r} but there is no {role!r} audio "
                        f"strip; add one with .sound(..., role={role!r}).")
        seen_frames: set[int] = set()
        for m in self.markers:
            if m.frame > self.duration_frames and self.strips:
                issues.append(f"Marker {m.name!r} at frame {m.frame} is past "
                              f"the end ({self.duration_frames}).")
            if m.frame in seen_frames:
                issues.append(f"Two markers share frame {m.frame}; chapters "
                              "need distinct times.")
            seen_frames.add(m.frame)
        if self._pending_transition:
            issues.append("A transition was queued with crossfade()/transition() "
                          "but no strip followed it; append the next strip.")
        return issues

    def check(self) -> "Timeline":
        """Raise TimelineError listing every validate() problem, else self."""
        issues = self.validate()
        if issues:
            raise TimelineError("Timeline is not clean:\n- "
                                + "\n- ".join(issues))
        return self

    # -- chapters / serialisation ---------------------------------------------
    def chapters_youtube(self) -> str:
        """``MM:SS Name`` lines. YouTube needs the first at 00:00 and >=3."""
        return "\n".join(f"{m.timestamp(self.fps)} {m.name}"
                         for m in self.markers)

    def chapters_ffmetadata(self) -> str:
        """ffmpeg ffmetadata chapter blocks (millisecond timebase)."""
        lines = [";FFMETADATA1"]
        for i, m in enumerate(self.markers):
            end = (self.markers[i + 1].frame if i + 1 < len(self.markers)
                   else self.duration_frames)
            lines += ["[CHAPTER]", "TIMEBASE=1/1000",
                      f"START={int(round(self.seconds(m.frame) * 1000))}",
                      f"END={int(round(self.seconds(end) * 1000))}",
                      f"title={m.name}"]
        return "\n".join(lines) + "\n"

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "fps": self.fps, "width": self.width,
                "height": self.height, "strips": len(self.strips),
                "channels": self.channels,
                "transitions": len(self.transitions),
                "markers": len(self.markers),
                "cameras": sorted(self.cameras),
                "active_camera": self._active_camera,
                "duration_frames": self.duration_frames,
                "duration_seconds": self.duration_seconds,
                "duration_timecode": format_timecode(self.duration_frames,
                                                     self.fps),
                "issues": self.validate()}

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-serialisable render plan (spec only, nothing rendered)."""
        return {"name": self.name, "fps": self.fps, "width": self.width,
                "height": self.height,
                "duration_frames": self.duration_frames,
                "duration_seconds": self.duration_seconds,
                "strips": [s.to_dict() for s in
                           sorted(self.strips,
                                  key=lambda s: (s.channel, s.frame_start))],
                "transitions": [t.to_dict() for t in self.transitions],
                "markers": [m.to_dict(self.fps) for m in self.markers],
                "ducking": [d.to_dict() for d in self.ducking_specs],
                "loudnorm": (self.loudnorm_spec.to_dict()
                             if self.loudnorm_spec else None),
                "cameras": {k: dict(v) for k, v in self.cameras.items()},
                "active_camera": self._active_camera}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Timeline":
        tl = cls(fps=data.get("fps", 30.0), width=data.get("width"),
                 height=data.get("height"), name=data.get("name", "timeline"))
        for s in data.get("strips", []):
            tl.add(Strip.from_dict(s))
        tl.transitions = [Transition.from_dict(t)
                          for t in data.get("transitions", [])]
        tl.markers = sorted((Marker.from_dict(m)
                             for m in data.get("markers", [])),
                            key=lambda m: m.frame)
        tl.ducking_specs = [DuckingSpec.from_dict(d)
                            for d in data.get("ducking", [])]
        if data.get("loudnorm"):
            tl.loudnorm_spec = LoudnormSpec.from_dict(data["loudnorm"])
        for cam_name, pose in (data.get("cameras") or {}).items():
            tl.add_camera(cam_name, eye=pose.get("eye", (4, -7, 3)),
                          target=pose.get("target", (0, 0, 0.7)),
                          fov=pose.get("fov", 40.0))
        if data.get("active_camera") in tl.cameras:
            tl.set_active_camera(data["active_camera"])
        return tl

    def save(self, path: PathLike) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n",
                        encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: PathLike) -> "Timeline":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self) -> str:
        return (f"Timeline({self.name!r}, fps={self.fps:g}, "
                f"strips={len(self.strips)}, "
                f"duration={self.duration_seconds:.3f}s)")


# --------------------------------------------------------------------------
# One-call construction + catalogue
# --------------------------------------------------------------------------
def make_timeline(spec: Union[Sequence[Mapping[str, Any]],
                              Mapping[str, Any]],
                  fps: float = 30.0, **kw: Any) -> Timeline:
    """Build from plain dicts. A list appends sequentially::

        make_timeline([
            {"kind": "video", "source": "a.mp4", "seconds": 4},
            {"transition": "crossfade", "seconds": 0.5},
            {"kind": "video", "source": "b.mp4", "seconds": 6},
            {"kind": "voice", "source": "vo.wav", "seconds": 10},
            {"marker": "Intro", "at_seconds": 0},
        ], fps=30)

    A dict is a full :meth:`Timeline.to_dict` plan (round-trips).
    """
    if isinstance(spec, Mapping):
        return Timeline.from_dict(spec)
    tl = Timeline(fps=fps, **kw)
    builders = {"movie": tl.video, "image": tl.image, "scene": tl.scene,
                "color": tl.color, "text": tl.text, "sound": tl.sound}
    for i, item in enumerate(spec):
        if not isinstance(item, Mapping):
            raise TimelineError(f"spec[{i}] must be a dict, got {item!r}.")
        item = dict(item)
        if "transition" in item:
            tl.transition(item.pop("transition"),
                          seconds=item.pop("seconds", None),
                          frames=item.pop("frames", None),
                          direction=item.pop("direction", None))
            continue
        if "marker" in item:
            tl.marker(item.pop("marker"), **item)
            continue
        if "ducking" in item:
            tl.duck(**(item.pop("ducking") or {}))
            continue
        if "loudnorm" in item:
            tl.loudnorm(item.pop("loudnorm"), **item)
            continue
        kind = _resolve(item.pop("kind", "movie"),
                        STRIP_KINDS + ("voice", "music"), "strip kind")
        source = item.pop("source", None)
        if kind == "voice":
            tl.voice(source, **item)
        elif kind == "music":
            tl.music(source, **item)
        elif kind in builders:
            builders[kind](source, **item)
        else:  # adjustment/meta: plain strip, explicit placement
            tl.add(Strip(kind=kind, source=source, **item))
    return tl


def describe() -> dict[str, Any]:
    """JSON-serialisable catalogue of everything this module accepts."""
    return {"strip_kinds": list(STRIP_KINDS),
            "transition_kinds": list(TRANSITION_KINDS),
            "blend_modes": list(BLEND_MODES),
            "audio_roles": list(AUDIO_ROLES),
            "marker_colors": list(MARKER_COLORS),
            "loudnorm_presets": {k: dict(v)
                                 for k, v in LOUDNORM_PRESETS.items()},
            "aliases": dict(_ALIASES),
            "transition_aliases": dict(TRANSITION_ALIASES)}


def cheat_sheet() -> str:
    return (
        "Timeline(fps=30).video('a.mp4', seconds=4)      # append on ch.2\n"
        "  .crossfade(seconds=0.5).video('b.mp4', seconds=6)\n"
        "  .text('Title', seconds=3)                     # ch.3, on top\n"
        "  .voice('vo.wav', seconds=10)                  # ch.1\n"
        "  .music('bed.mp3', seconds=10, volume_db=-18)  # ch.4, parallel\n"
        "  .duck_music_under_voice(reduction_db=-12)\n"
        "  .loudnorm('youtube'|'podcast'|'broadcast')\n"
        "  .marker('Intro', at_seconds=0)\n"
        "tl.validate() -> [] clean; tl.to_dict() -> JSON plan; "
        "tl.chapters_youtube(); tl.render_video('edit.mp4') executes it\\n"
        "edit: tl.split('main', at_seconds=4); tl.ripple_delete('intro'); "
        "tl.duplicate('title'); tl.slip('main', 15); tl.move('title', channel=5)\\n"
        "strip look: .video(..., scale=0.5, offset_x=160, rotation_deg=5, "
        "saturation=0, blend='multiply')\\n"
        "sound: .voice(..., bass_db=3, reverb=0.3, pitch_semitones=2, "
        "volume_keyframes=((0,0),(90,-24)))")
