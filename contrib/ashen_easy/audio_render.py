"""ashen_easy.audio_render -- really apply timeline audio, via ffmpeg.

``timeline.py`` is spec-only (filter strings, nothing executed). This module
executes that spec for real: every sound strip is trimmed, speed-adjusted,
levelled/panned/faded, delayed to its timeline position and mixed by role;
ducking runs an actual ``sidechaincompress`` (music dips under voice);
loudnorm runs the real two-pass EBU R128 flow (analyse the mix, then apply
with the measured values, linear when possible). Everything returned is
measured from the written file, not claimed from the spec.

    from ashen_easy.audio_render import mix_audio, apply_loudnorm

    report = mix_audio("mix.wav", voice="vo.wav", music="bed.mp3",
                       music_db=-18, duck_db=-12, loudnorm="youtube")
    print(report["loudnorm"]["output_lufs"], report["peak_db"])

    # or from a Timeline built with timeline.py:
    tl.voice("vo.wav", seconds=24).music("bed.mp3", seconds=24) \\
      .duck_music_under_voice(-12).loudnorm("youtube")
    report = tl.render_audio("soundtrack.wav")

Ducking calibration: ``sidechaincompress`` gain reduction is
``(trigger_rms - threshold) * (1 - 1/ratio)``, so ``reduction_db`` alone
does not fix a ratio. By default the ratio is derived from the requested
reduction assuming the trigger sits at ``assumed_trigger_rms_db`` (-9 dBFS,
a normally-recorded voice); the effective ratio is reported, and the dip
can be measured on the result with :func:`measure_level` (band-pass the
music frequency). Pass ``calibrate_ducking=False`` to use the spec's raw
ratio instead. Stdlib + ffmpeg/ffprobe binaries only.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

try:  # package import (contrib.ashen_easy.audio_render)
    from .timeline import (DuckingSpec, LoudnormSpec, Strip, Timeline,
                           TimelineError, loudnorm_preset)
except ImportError:  # flat import (proof scripts put this dir on sys.path)
    from timeline import (DuckingSpec, LoudnormSpec, Strip, Timeline,  # type: ignore
                          TimelineError, loudnorm_preset)

__all__ = [
    "AudioRenderError", "render_timeline_audio", "mix_audio", "duck_audio",
    "apply_loudnorm", "measure_loudness", "measure_level", "probe_duration",
    "build_filter_complex", "effective_ducking_ratio", "ffmpeg_path",
    "describe", "cheat_sheet",
    "fade_filters", "pan_gains", "pan_filter", "trim_filter",
]

PathLike = Union[str, os.PathLike]
_ENCODERS = {".wav": ["-c:a", "pcm_s16le"], ".flac": ["-c:a", "flac"],
             ".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
             ".m4a": ["-c:a", "aac", "-b:a", "192k"],
             ".aac": ["-c:a", "aac", "-b:a", "192k"],
             ".ogg": ["-c:a", "libvorbis", "-q:a", "5"]}


class AudioRenderError(TimelineError):
    """Audio could not be rendered/measured; message carries the fix."""


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise AudioRenderError(
            "ffmpeg not found on PATH; install it (e.g. `apt install "
            "ffmpeg`) -- audio strips/ducking/loudnorm are applied by "
            "ffmpeg, there is no pure-Python fallback.")
    return path


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-6:])
        raise AudioRenderError(
            f"ffmpeg failed ({proc.returncode}): {' '.join(cmd[:3])} ...\n"
            f"{tail}")
    return proc.stderr


def _encoder_args(out: Path) -> list[str]:
    try:
        return _ENCODERS[out.suffix.lower()]
    except KeyError:
        raise AudioRenderError(
            f"Unknown audio extension {out.suffix!r} for {out}; use one "
            f"of: {', '.join(sorted(_ENCODERS))}.")


def probe_duration(path: PathLike) -> float:
    """Seconds of media in ``path`` (ffprobe; falls back to ffmpeg -i)."""
    p = Path(path)
    if not p.is_file():
        raise AudioRenderError(f"No such audio file: {p}. Check the path "
                               "on the strip / argument.")
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "json", str(p)], capture_output=True, text=True)
        if proc.returncode == 0:
            try:
                return float(json.loads(proc.stdout)["format"]["duration"])
            except (KeyError, TypeError, ValueError):
                pass
    proc = subprocess.run([ffmpeg_path(), "-i", str(p)],
                          capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", proc.stderr)
    if not m:
        raise AudioRenderError(f"Could not read duration of {p}; is it a "
                               "valid audio file ffmpeg can decode?")
    h, mnt, s = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(s)


# --------------------------------------------------------------------------
# Measurement (from the actual file, never from the spec)
# --------------------------------------------------------------------------
def measure_loudness(path: PathLike,
                     preset: Union[str, Mapping[str, Any], LoudnormSpec,
                                   None] = "youtube") -> dict[str, Any]:
    """EBU R128 analysis of a file: integrated LUFS, true peak, LRA."""
    spec = loudnorm_preset(preset)
    stderr = _run([ffmpeg_path(), "-hide_banner", "-i", str(path),
                   "-vn", "-af", spec.analysis_filter(), "-f", "null", "-"])
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.S)
    if not blocks:
        raise AudioRenderError(
            f"loudnorm analysis of {path} produced no measurement; the "
            "file may have no audio stream.")
    raw = json.loads(blocks[-1])

    def num(key: str) -> float:
        return float(raw[key])  # ffmpeg writes "-inf" for silence

    return {"integrated_lufs": num("input_i"), "true_peak_dbtp": num("input_tp"),
            "range_lu": num("input_lra"), "threshold_lufs": num("input_thresh"),
            "target_offset_db": num("target_offset"), "raw": raw}


def measure_level(path: PathLike, start: float = 0.0,
                  duration: Optional[float] = None, *,
                  extra_filter: Optional[str] = None) -> dict[str, float]:
    """RMS-ish mean + peak dBFS of a window (ffmpeg volumedetect).

    ``extra_filter`` runs first, e.g. ``bandpass=f=220:width_type=o:w=1``
    to measure one element of a mix, or ``pan=mono|c0=c1`` for one channel.
    Silence reports -120 dB rather than -inf so numbers stay JSON-safe.
    """
    cmd = [ffmpeg_path(), "-hide_banner"]
    if start:
        cmd += ["-ss", f"{start:g}"]
    if duration is not None:
        cmd += ["-t", f"{duration:g}"]
    af = (extra_filter + "," if extra_filter else "") + "volumedetect"
    stderr = _run(cmd + ["-i", str(path), "-vn", "-af", af, "-f", "null", "-"])

    def grab(label: str) -> float:
        m = re.search(label + r":\s*(-?[\d.]+|-inf) dB", stderr)
        if not m or m.group(1) == "-inf":
            return -120.0
        return float(m.group(1))

    return {"mean_db": grab("mean_volume"), "max_db": grab("max_volume")}


# --------------------------------------------------------------------------
# Filter-graph construction (pure; testable without running ffmpeg)
# --------------------------------------------------------------------------
def effective_ducking_ratio(spec: DuckingSpec,
                            assumed_trigger_rms_db: float = -9.0) -> float:
    """Ratio that yields ``spec.reduction_db`` of gain reduction when the
    trigger RMS sits at ``assumed_trigger_rms_db`` (see module docstring)."""
    excess = assumed_trigger_rms_db - spec.threshold_db
    if excess <= 0 or spec.reduction_db >= 0:
        return spec.ratio
    frac = min(0.95, abs(spec.reduction_db) / excess)
    return max(1.0, min(20.0, 1.0 / (1.0 - frac)))


def _ducking_filter(spec: DuckingSpec, calibrate: bool,
                    assumed_trigger_rms_db: float) -> tuple[str, float]:
    ratio = (effective_ducking_ratio(spec, assumed_trigger_rms_db)
             if calibrate else spec.ratio)
    return ("sidechaincompress="
            f"threshold={spec.threshold_linear:.6f}:ratio={ratio:.4f}"
            f":attack={spec.attack_ms:g}:release={spec.release_ms:g}"
            f":makeup={10 ** (spec.makeup_db / 20.0):.6f}"
            ":link=average:detection=rms:knee=1"), ratio


def _atempo_chain(speed: float) -> list[str]:
    out = []
    while speed > 2.0:
        out.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        out.append("atempo=0.5")
        speed /= 0.5
    if abs(speed - 1.0) > 1e-9:
        out.append(f"atempo={speed:.6f}")
    return out


def build_filter_complex(tl: Timeline, *, duration_seconds: float,
                         calibrate_ducking: bool = True,
                         assumed_trigger_rms_db: float = -9.0,
                         sample_rate: int = 48000,
                         limiter: bool = False
                         ) -> tuple[list[str], str, list[dict[str, Any]]]:
    """(input paths, filter_complex, ducking report) for the timeline's
    sound strips: trim/speed/level/pan/fades/delay per strip, mix by role,
    sidechain-duck, final mix. Loudnorm is applied as a separate pass."""
    strips = [s for s in tl.audio_strips()]
    if not strips:
        raise AudioRenderError(
            "Timeline has no sound strips to render; add one with "
            ".voice('vo.wav', seconds=...) or .music('bed.mp3', ...).")
    inputs: list[str] = []
    chains: list[str] = []
    role_labels: dict[str, list[str]] = {}
    for i, s in enumerate(strips):
        if not s.source or not Path(s.source).is_file():
            raise AudioRenderError(
                f"Sound strip {s.name!r} source {s.source!r} is not a "
                "file; point it at a real audio file before rendering.")
        inputs.append(str(s.source))
        dur = tl.seconds(s.duration_frames)
        trim_start = tl.seconds(s.trim_start_frames)
        filters = [f"atrim=start={trim_start:g}:end={trim_start + dur * s.speed:g}",
                   "asetpts=PTS-STARTPTS"]
        filters += _atempo_chain(s.speed)
        # Normalise format before pan/fades: stereo, common rate.
        filters.append(f"aresample={sample_rate}")
        filters.append("aformat=sample_fmts=fltp:channel_layouts=stereo")
        spec_filters = (["volume=0"] if s.mute else
                        s.audio.ffmpeg_filters(tl.fps, s.duration_frames))
        filters += spec_filters
        delay_ms = int(round(tl.seconds(s.frame_start) * 1000))
        if delay_ms:
            filters.append(f"adelay={delay_ms}|{delay_ms}")
        filters.append(f"apad=whole_dur={duration_seconds:g}")
        chains.append(f"[{i}:a]{','.join(filters)}[s{i}]")
        role_labels.setdefault(s.audio.role, []).append(f"s{i}")

    buses: dict[str, str] = {}
    for role, labels in role_labels.items():
        if len(labels) == 1:
            chains.append(f"[{labels[0]}]anull[role_{role}]")
        else:
            joined = "".join(f"[{label}]" for label in labels)
            chains.append(f"{joined}amix=inputs={len(labels)}"
                          f":duration=longest:normalize=0[role_{role}]")
        buses[role] = f"role_{role}"

    ducking_report: list[dict[str, Any]] = []
    for n, spec in enumerate(tl.ducking_specs):
        for role in (spec.trigger_role, spec.target_role):
            if role not in buses:
                raise AudioRenderError(
                    f"Ducking {spec.target_role!r} under "
                    f"{spec.trigger_role!r} but there is no {role!r} "
                    f"sound strip; add .sound(..., role={role!r}).")
        filt, ratio = _ducking_filter(spec, calibrate_ducking,
                                      assumed_trigger_rms_db)
        trig, target = buses[spec.trigger_role], buses[spec.target_role]
        chains.append(f"[{trig}]asplit=2[trig{n}][sc{n}]")
        chains.append(f"[{target}][sc{n}]{filt}[ducked{n}]")
        buses[spec.trigger_role] = f"trig{n}"
        buses[spec.target_role] = f"ducked{n}"
        ducking_report.append({
            "trigger_role": spec.trigger_role, "target_role": spec.target_role,
            "reduction_db": spec.reduction_db, "threshold_db": spec.threshold_db,
            "effective_ratio": round(ratio, 4), "calibrated": calibrate_ducking,
            "assumed_trigger_rms_db": assumed_trigger_rms_db,
            "attack_ms": spec.attack_ms, "release_ms": spec.release_ms,
            "ffmpeg_filter": filt})

    labels = list(buses.values())
    if len(labels) == 1:
        chains.append(f"[{labels[0]}]anull[mix0]")
    else:
        joined = "".join(f"[{label}]" for label in labels)
        chains.append(f"{joined}amix=inputs={len(labels)}"
                      ":duration=longest:normalize=0[mix0]")
    tail = [f"atrim=0:{duration_seconds:g}", "asetpts=PTS-STARTPTS"]
    if limiter:
        tail.append("alimiter=limit=0.95")
    chains.append(f"[mix0]{','.join(tail)}[mix]")
    return inputs, ";".join(chains), ducking_report


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def _loudnorm_pass(src: Path, out: Path, spec: LoudnormSpec, *,
                   two_pass: bool, sample_rate: int) -> dict[str, Any]:
    before = measure_loudness(src, spec)
    if not math.isfinite(before["integrated_lufs"]):
        raise AudioRenderError(
            "Loudnorm cannot normalise silence: the mix measures -inf "
            "LUFS. Check strip sources/levels/mute before loudnorm.")
    applied = spec.with_measured(before["raw"]) if two_pass else spec
    stderr = _run([ffmpeg_path(), "-hide_banner", "-y", "-i", str(src),
                   "-vn", "-af",
                   applied.ffmpeg_filter() + ":print_format=json"
                   + f",aresample={sample_rate}",
                   *_encoder_args(out), str(out)])
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.S)
    norm_type = None
    if blocks:
        norm_type = json.loads(blocks[-1]).get("normalization_type")
    after = measure_loudness(out, spec)
    return {"preset": spec.preset, "target_lufs": spec.integrated,
            "target_true_peak_dbtp": spec.true_peak, "two_pass": two_pass,
            "normalization_type": norm_type,
            "measured_before": {k: before[k] for k in
                                ("integrated_lufs", "true_peak_dbtp",
                                 "range_lu", "threshold_lufs",
                                 "target_offset_db")},
            "output_lufs": after["integrated_lufs"],
            "output_true_peak_dbtp": after["true_peak_dbtp"],
            "ffmpeg_filter": applied.ffmpeg_filter()}


def apply_loudnorm(src: PathLike, out: PathLike,
                   preset: Union[str, Mapping[str, Any], LoudnormSpec,
                                 None] = "youtube", *,
                   two_pass: bool = True,
                   sample_rate: int = 48000) -> dict[str, Any]:
    """Really loudnorm one file (two-pass measured by default) and report
    the before/after LUFS + true peak measured from the files. ffmpeg
    decides linear vs dynamic (constant-level LRA-0 audio falls back to
    dynamic); the report's ``normalization_type`` says which happened."""
    src_p, out_p = Path(src), Path(out)
    if not src_p.is_file():
        raise AudioRenderError(f"No such audio file: {src_p}.")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = _loudnorm_pass(src_p, out_p, loudnorm_preset(preset),
                            two_pass=two_pass, sample_rate=sample_rate)
    report.update({"out": str(out_p), "duration_s": probe_duration(out_p),
                   **measure_level(out_p)})
    return report


def render_timeline_audio(tl: Timeline, out: PathLike, *,
                          loudnorm: Union[str, Mapping[str, Any],
                                          LoudnormSpec, None, bool] = None,
                          two_pass: bool = True,
                          duration_seconds: Optional[float] = None,
                          calibrate_ducking: bool = True,
                          assumed_trigger_rms_db: float = -9.0,
                          sample_rate: int = 48000,
                          limiter: bool = False) -> dict[str, Any]:
    """Render a timeline's sound strips to ``out`` for real.

    ``loudnorm=None`` uses the timeline's own loudnorm spec (if any);
    pass a preset name/spec to force one, or ``False`` to skip. Duration
    defaults to the last sound strip's end (pass ``duration_seconds`` --
    e.g. ``tl.duration_seconds`` -- for a full-length soundtrack).
    """
    out_p = Path(out)
    _encoder_args(out_p)  # fail early on a bad extension
    strips = tl.audio_strips()
    if not strips:
        raise AudioRenderError(
            "Timeline has no sound strips to render; add one with "
            ".voice('vo.wav', seconds=...) or .music('bed.mp3', ...).")
    duration = (duration_seconds if duration_seconds is not None
                else max(tl.seconds(s.end_frame) for s in strips))
    if duration <= 0:
        raise AudioRenderError(f"duration_seconds must be > 0, got {duration}.")
    spec: Optional[LoudnormSpec]
    if loudnorm is False:
        spec = None
    elif loudnorm is None:
        spec = tl.loudnorm_spec
    else:
        spec = loudnorm_preset(loudnorm)  # type: ignore[arg-type]

    inputs, graph, ducking_report = build_filter_complex(
        tl, duration_seconds=duration, calibrate_ducking=calibrate_ducking,
        assumed_trigger_rms_db=assumed_trigger_rms_db,
        sample_rate=sample_rate, limiter=limiter)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mix_target = out_p
    tmp: Optional[Path] = None
    if spec is not None:
        fd, name = tempfile.mkstemp(suffix=".wav", prefix="ashen_mix_")
        os.close(fd)
        tmp = mix_target = Path(name)
    cmd = [ffmpeg_path(), "-hide_banner", "-y"]
    for path in inputs:
        cmd += ["-i", path]
    cmd += ["-filter_complex", graph, "-map", "[mix]",
            "-ar", str(sample_rate), *_encoder_args(mix_target),
            str(mix_target)]
    try:
        _run(cmd)
        loudnorm_report = (_loudnorm_pass(mix_target, out_p, spec,
                                          two_pass=two_pass,
                                          sample_rate=sample_rate)
                           if spec is not None else None)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    level = measure_level(out_p)
    return {"out": str(out_p), "duration_s": probe_duration(out_p),
            "requested_duration_s": duration, "sample_rate": sample_rate,
            "strips": [{"name": s.name, "role": s.audio.role,
                        "source": s.source,
                        "start_s": tl.seconds(s.frame_start),
                        "duration_s": tl.seconds(s.duration_frames),
                        "volume_db": s.audio.volume_db, "pan": s.audio.pan,
                        "mute": bool(s.mute or s.audio.mute)}
                       for s in strips],
            "ducking": ducking_report, "loudnorm": loudnorm_report,
            "mean_db": level["mean_db"], "peak_db": level["max_db"],
            "filter_complex": graph}


# --------------------------------------------------------------------------
# One-call easy API
# --------------------------------------------------------------------------
def _as_entries(value: Any) -> list[tuple[str, Optional[float]]]:
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [(str(value), None)]
    if isinstance(value, tuple) and len(value) == 2 \
            and isinstance(value[0], (str, os.PathLike)):
        return [(str(value[0]), float(value[1]))]
    entries = []
    for item in value:  # list of paths / (path, db)
        entries += _as_entries(item)
    return entries


def mix_audio(out: PathLike, *, voice: Any = None, music: Any = None,
              sfx: Any = None, ambience: Any = None,
              seconds: Optional[float] = None, voice_db: float = 0.0,
              music_db: float = -18.0, duck_db: Optional[float] = -12.0,
              loudnorm: Union[str, Mapping[str, Any], LoudnormSpec,
                              None, bool] = "youtube",
              music_fade_in_seconds: float = 0.0,
              music_fade_out_seconds: float = 0.0,
              **render_kw: Any) -> dict[str, Any]:
    """One call: voice + music (+sfx/ambience) -> ducked, loudnormed mix.

    Each role takes a path, ``(path, volume_db)``, or a list of those.
    Length defaults to the longest input. ``duck_db=None`` disables
    ducking; ``loudnorm=None``/``False`` skips loudnorm.
    """
    roles = {"voice": (voice, voice_db), "music": (music, music_db),
             "sfx": (sfx, 0.0), "ambience": (ambience, -24.0)}
    entries = {role: _as_entries(v) for role, (v, _db) in roles.items()}
    if not any(entries.values()):
        raise AudioRenderError(
            "mix_audio needs at least one input, e.g. "
            "mix_audio('mix.wav', voice='vo.wav', music='bed.mp3').")
    if seconds is None:
        seconds = max(probe_duration(p) for es in entries.values()
                      for p, _db in es)
    tl = Timeline(fps=30, name="mix_audio")
    channel = 1
    for role, es in entries.items():
        for path, db in es:
            kw: dict[str, Any] = {}
            if role == "music":
                kw = {"fade_in_seconds": music_fade_in_seconds,
                      "fade_out_seconds": music_fade_out_seconds}
            tl.sound(path, role=role, seconds=seconds, channel=channel,
                     at_seconds=0,
                     volume_db=roles[role][1] if db is None else db, **kw)
            channel += 1
    if duck_db is not None and entries["voice"] and entries["music"]:
        tl.duck_music_under_voice(reduction_db=duck_db)
    return render_timeline_audio(
        tl, out, loudnorm=False if loudnorm is None else loudnorm,
        duration_seconds=seconds, **render_kw)


def duck_audio(voice: PathLike, music: PathLike, out: PathLike, *,
               reduction_db: float = -12.0, music_db: float = 0.0,
               voice_db: float = 0.0, loudnorm: Any = None,
               **render_kw: Any) -> dict[str, Any]:
    """Duck one music file under one voice file; report includes the
    calibrated ratio (measure the dip with measure_level + bandpass)."""
    return mix_audio(out, voice=voice, music=music, voice_db=voice_db,
                     music_db=music_db, duck_db=reduction_db,
                     loudnorm=loudnorm, **render_kw)


def describe() -> dict[str, Any]:
    return {"module": "ashen_easy.audio_render",
            "applies": ["audio strips (trim/speed/level/pan/fades/delay)",
                        "per-strip EQ (bass/treble), reverb, pitch shift, "
                        "volume keyframe automation",
                        "role mixing (amix normalize=0)",
                        "sidechain ducking (calibrated ratio)",
                        "two-pass loudnorm (measured, linear when possible)",
                        "fade_filters / pan_filter (constant-power) / "
                        "trim_filter strip helpers"],
            "outputs": sorted(_ENCODERS),
            "ffmpeg": shutil.which("ffmpeg")}


def cheat_sheet() -> str:
    return ("mix_audio('mix.wav', voice='vo.wav', music='bed.mp3', "
            "music_db=-18, duck_db=-12, loudnorm='youtube')\n"
            "tl.render_audio('soundtrack.wav')  # timeline strips+duck+loudnorm\n"
            "apply_loudnorm('in.wav', 'out.wav', 'podcast')\n"
            ".voice('vo.wav', seconds=10, bass_db=3, reverb=0.3, "
            "pitch_semitones=2, volume_keyframes=((0,0),(150,-24)))\n"
            "measure_loudness('mix.wav')  # LUFS/true-peak from the file\n"
            "measure_level('mix.wav', start=2, duration=1, "
            "extra_filter='bandpass=f=220:width_type=o:w=1')")


# ------------------------------------------------- strip helpers (fade/pan/trim)
_FADE_CURVES = ("tri", "qsin", "hsin", "esin", "log", "ipar", "qua",
                "cub", "squ", "cbr", "par", "exp", "iqsin", "ihsin",
                "dese", "desi", "losi", "sinc", "isinc", "quat", "quatr",
                "qsin2", "hsin2")


def fade_filters(duration_s: float, *, fade_in_s: float = 0.0,
                 fade_out_s: float = 0.0, curve: str = "qsin") -> list[str]:
    """ffmpeg afade chain for a strip of known duration (Blender fades).

    Fade-out starts at ``duration_s - fade_out_s``; fades longer than
    the strip raise instead of silently swallowing the whole sound.
    Default curve ``qsin`` (quarter-sine) is the smooth music fade.
    """
    if duration_s <= 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    if curve not in _FADE_CURVES:
        raise ValueError(f"curve must be one of {_FADE_CURVES}, got {curve!r}")
    out = []
    for label, secs in (("in", fade_in_s), ("out", fade_out_s)):
        if secs < 0 or secs > duration_s:
            raise ValueError(f"fade_{label}_s {secs} outside 0..{duration_s}")
        if secs:
            start = 0.0 if label == "in" else duration_s - secs
            out.append(f"afade=t={label}:st={start:.3f}:d={secs:.3f}:curve={curve}")
    return out


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power stereo gains for pan -1 (hard left) .. +1 (right).

    Centre gives (0.707, 0.707) so a panned sound keeps its loudness;
    hard pan gives (1, 0). This is the law Blender/DAWs use, not the
    linear law that dips 3 dB in the middle.
    """
    if not -1.0 <= pan <= 1.0:
        raise ValueError(f"pan must be -1..1, got {pan}")
    angle = (pan + 1.0) * math.pi / 4.0
    return (round(math.cos(angle), 6), round(math.sin(angle), 6))


def pan_filter(pan: float) -> str:
    """ffmpeg filter panning a mono strip to stereo, constant-power law.

    Gains come from :func:`pan_gains` so measured L/R levels match the
    math exactly. (Stereo balance is a different operation; downmix to
    mono first if a true pan of a stereo strip is wanted.)
    """
    left, right = pan_gains(pan)
    return (f"pan=stereo|c0={left}*c0|c1={right}*c0")


def trim_filter(start_s: float = 0.0, end_s: Optional[float] = None,
                *, reverse: bool = False) -> str:
    """ffmpeg atrim chain cutting [start, end) and resetting timestamps.

    ``reverse=True`` appends ``areverse`` (Blender strip Reverse); note
    areverse buffers the trimmed clip, so keep trims short. A zero or
    negative-length trim raises.
    """
    if start_s < 0:
        raise ValueError(f"start_s must be >= 0, got {start_s}")
    if end_s is not None and end_s <= start_s:
        raise ValueError(f"end_s {end_s} must be > start_s {start_s}")
    chain = f"atrim=start={start_s:.3f}"
    if end_s is not None:
        chain += f":end={end_s:.3f}"
    chain += ",asetpts=PTS-STARTPTS"
    if reverse:
        chain += ",areverse"
    return chain
