"""ashen_easy.encoder_pipe -- pipe rendered frames straight into ffmpeg.

The PNG-sequence path (Ashen Core ``save_png`` + ``output.mux_command``)
pays, per frame: PNG compress + disk write, then ffmpeg PNG decode.
This module removes both: each ``H x W x 3`` uint8 frame (exactly what
``Renderer.render`` returns) is written as raw ``rgb24`` to ffmpeg's
stdin while rendering continues, so encoding overlaps the next render
instead of starting after the last PNG lands.

    from encoder_pipe import render_sequence_pipe
    result = render_sequence_pipe(renderer, frame_scene, "short.mp4",
                                  count=1800, fps=60)
    # {"out": ..., "frames": 1800, "bytes": ..., "elapsed_ms": ...}

    from encoder_pipe import FfmpegPipe
    with FfmpegPipe("short.mp4", 1080, 1920, fps=60) as pipe:
        for frame in frames:            # numpy HxWx3 uint8, or raw bytes
            pipe.write_frame(frame)

Light by design (RAM is the constraint): stdlib only, numpy is never
imported (frames are consumed through the buffer protocol), one frame
in flight, ffmpeg stderr goes to a temp file instead of RAM. The
encoder subprocess is the only extra memory, and ``threads`` can cap it.

Quality: default ``libx264 crf=18 preset=medium pix_fmt=yuv420p``
matches ``output.mux_command`` exactly, so switching paths does not
change the delivered encode settings. ``lossless=True`` switches to
``libx264rgb crf=0`` (RGB, pixel-exact; use .mkv/.mp4) for masters /
pixel checks. Audio is out of scope: mux it afterwards.

Resumable batch (``encode_resumable`` / ``encode_batch_resumable`` /
``encode_preset_resumable``): frames are piped in chunks, each chunk a
finished segment file recorded (size + sha256) in an atomic JSON
manifest. A crash loses at most the in-flight chunk; rerunning the
same call re-renders only missing/corrupt chunks -- ``frame_at(i)``
is never called for a verified chunk -- then stream-copy concatenates
the segments (no re-encode). A completed output whose sha256 still
matches the manifest is a no-op, so a whole batch can be rerun safely.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Union

__all__ = ["FfmpegPipe", "EncoderPipeError", "pipe_command",
           "input_frame_bytes",
           "render_sequence_pipe", "encode_frames", "describe",
           "probe_video", "encode_resumable", "encode_batch_resumable",
           "encode_preset_resumable", "resume_status",
           "REALTIME_X264_PARAMS", "realtime_encode_kwargs",
           "encode_frames_parallel", "HW_ENCODERS", "hw_encode_kwargs",
           "probe_hw_encoders",
           "estimate_file_size", "bitrate_for_target_size",
           "gif_commands", "thumbnail_command"]

PathLike = Union[str, os.PathLike]

_CODECS = {"libx264", "libx264rgb", "libx265", "libvpx-vp9", "ffv1",
           "h264_vaapi", "h264_nvenc", "h264_qsv",
           "hevc_vaapi", "hevc_nvenc", "hevc_qsv"}
# Wave36 (A18-4): hardware encoders.  They are listed by this cell's
# ffmpeg but every one fails to open here (no /dev/dri, no libcuda,
# QSV MFX session error -- proof/wave36_a18.json), so they cannot flip
# A18-4 on this machine; the kwargs/probe below make the path real on
# hardware that has one (e.g. QSV on Heitik's N3060) instead of
# rediscovering the flags per call site.
HW_ENCODERS = ("h264_vaapi", "h264_nvenc", "h264_qsv",
               "hevc_vaapi", "hevc_nvenc", "hevc_qsv")
_X264_PRESETS = {"ultrafast", "superfast", "veryfast", "faster", "fast",
                 "medium", "slow", "slower", "veryslow", "placebo"}
_X264_TUNES = {"film", "animation", "grain", "stillimage", "psnr",
               "ssim", "fastdecode", "zerolatency"}
_OUT_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


class EncoderPipeError(RuntimeError):
    """ffmpeg missing/failed, or a frame did not fit the pipe.

    Carries ``code``/``what``/``fix`` like the rest of ashen_easy so an
    agent can self-fix without parsing prose.
    """

    def __init__(self, what: str, *, code: str = "encoder_pipe",
                 fix: str = "", stderr_tail: str = ""):
        super().__init__(what + (f"\nffmpeg: {stderr_tail}" if stderr_tail else ""))
        self.code, self.what, self.fix = code, what, fix
        self.stderr_tail = stderr_tail

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "what": self.what, "fix": self.fix,
                "stderr_tail": self.stderr_tail}


def _fmt_num(value: float) -> str:
    if float(value) == int(value):
        return str(int(value))
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def _validate(width: int, height: int, fps: float, crf: int,
              codec: str, preset: Optional[str], pix_fmt: str,
              out: str) -> None:
    if not isinstance(width, int) or not isinstance(height, int) \
            or width < 16 or height < 16:
        raise ValueError(f"width/height must be ints >= 16, got {width}x{height}")
    if pix_fmt in ("yuv420p", "yuvj420p") and (width % 2 or height % 2):
        raise ValueError(f"{pix_fmt} needs even dimensions, got {width}x{height}; "
                         f"use pix_fmt='yuv444p'/'rgb24' or even size")
    if not math.isfinite(fps) or not 1 <= fps <= 240:
        raise ValueError(f"fps must be 1..240, got {fps}")
    if codec not in _CODECS:
        raise ValueError(f"codec must be one of {sorted(_CODECS)}, got {codec!r}")
    if codec in HW_ENCODERS and not 0 <= crf <= 51:
        raise ValueError(f"quality (crf arg) must be 0..51, got {crf}")
    if codec in ("libx264", "libx264rgb", "libx265") and not 0 <= crf <= 51:
        raise ValueError(f"crf must be 0..51, got {crf}")
    if preset is not None and codec.startswith("libx26") \
            and preset not in _X264_PRESETS:
        raise ValueError(f"preset must be one of {sorted(_X264_PRESETS)}, "
                         f"got {preset!r}")
    if Path(out).suffix.lower() not in _OUT_EXTS:
        raise ValueError(f"out must end in {sorted(_OUT_EXTS)}, got {out!r}")


_INPUT_PIX_FMTS = {"rgb24": 3, "yuv420p": None, "nv12": None}
# x264-params keys allowed through the easy API (speed/quality knobs;
# anything else is refused so a typo cannot silently change the encode).
_X264_PARAM_KEYS = {"sliced-threads", "rc-lookahead", "bframes", "ref",
                    "subme", "trellis", "weightp", "mbtree", "aq-mode",
                    "cabac", "deblock", "no-deblock", "keyint", "min-keyint",
                    "scenecut", "threads", "lookahead-threads",
                    "sync-lookahead", "psy-rd", "psy", "me", "merange",
                    "partitions", "8x8dct", "fast-pskip", "mixed-refs",
                    "aud", "ssim", "direct", "thread-input", "chroma-me", "qp",
                    "slices", "deadzone-intra", "deadzone-inter", "b-adapt"}

# Wave35 (A18-4): fastest measured crf28 libx264 parameter set for
# native-4K realtime encode.  Two wave33/34 mistakes are fixed here:
# ``deblock=0`` does NOT disable the deblock filter -- x264 parses it
# as alpha=0 and re-enables deblocking (options line showed
# ``deblock=1:0:0``) that the ultrafast preset had off; the correct
# spelling is ``no-deblock=1`` (``deblock=0:0:0``).  ``chroma-me=0``
# skips chroma motion search (luma ME still runs).  Everything else
# is the wave33/34 "fast" stack: no lookahead/B-frames/RD/psy/AQ/
# cabac/partitions, dia ME range 4, ref=1, scenecut off, long GOP.
REALTIME_X264_PARAMS = (
    "rc-lookahead=0:bframes=0:subme=0:ref=1:me=dia:merange=4:trellis=0:"
    "aq-mode=0:mbtree=0:sync-lookahead=0:scenecut=0:keyint=600:cabac=0:"
    "no-deblock=1:partitions=none:8x8dct=0:weightp=0:psy=0:"
    "thread-input=1:lookahead-threads=1:fast-pskip=1:mixed-refs=0:"
    "aud=0:ssim=0:direct=spatial:chroma-me=0")


def realtime_encode_kwargs(*, threads: int = 4, crf: int = 28,
                           slices: Optional[int] = None,
                           sliced_threads: bool = False,
                           qp: Optional[int] = None) -> dict[str, Any]:
    """Kwargs for :class:`FfmpegPipe`/:func:`pipe_command`: realtime encode.

    Ultrafast preset + :data:`REALTIME_X264_PARAMS`, yuv420p in/out
    (caller converts RGB->YUV420p, halving pipe bytes vs rgb24) and
    ``faststart=False`` (no moov-rewrite pass at close).  ``slices``
    optionally splits each frame into N slices in ONE standard h264
    stream (unlike strip-parallel encodes, which cannot merge).
    Quality is crf-matched to the wave33/34 headline config; this is
    a speed profile, not a quality cut -- see proof/wave35_a18.json
    for measured fps/PSNR on the GPU-less cell (still < 60fps at
    native 3840x2160 there; no HW encoder).

    Wave36: ``qp=24, sliced_threads=True, slices=6, threads=6`` is the fastest
    measured quality-matched variant -- constant-QP rate control
    skips CRF's per-MB QP adaptation.  On the wave33-36 scene qp24
    scored PSNR 49.68-49.70 vs crf28's 49.455 at +5% KiB/frame with
    ~0.70x the encode CPU-seconds (paired, proof/wave36_a18.json).
    qp<->crf equivalence is content-dependent, so qp is opt-in and
    crf stays the default; verify PSNR on new content before
    treating qp24 as "crf28 quality" there.

    Wave38: under ``sliced_threads=True`` the ``slices`` value is
    IGNORED by x264 -- one slice per thread, so ``threads`` sets the
    slice count (slices=3/5/8/12 at threads=6 produced bit-identical
    output to slices=6; threads=3/5/8 changed the bitstream).
    ``slices`` only bites without sliced-threads.  Also measured
    paired vs the qp24/slices6/t6 control (PSNR-gated, native 4K):
    merange=1/2 bit-identical with no CPU gain, input
    probesize/analyzeduration + fps_mode passthrough +
    filter_threads=1 within noise, nv12 input +16% CPU (deinterleave),
    thread_queue_size rejected by ffmpeg 9 on stdin.  No counted
    encode gain beyond noise; A18-4 stays NO on the quota-shared
    GPU-less cell (proof/wave38_a18.json).

    Wave39: the remaining routes were measured paired PSNR-gated
    (proof/wave39_a18.json, 3 sessions): lookahead-threads=0 is
    PSNR/size-identical and suggestive (paired CPU 0.92-1.00
    encode-only, 0.93-0.94 e2e) but inside the bit-identical noise
    floor, so NOT shipped as a proven gain; thread-input=0,
    low_delay, threads=4/12 and frame-threading give nothing
    counted; -fflags nobuffer corrupts frame alignment (PSNR
    40.4, rejected); segment-parallel is 1.15-1.30x CPU / slower
    wall on the quota cell (spin contention -- it remains a
    multi-core-machine option via encode_frames_parallel);
    all-intra keyint=1 is +4.6x KiB/frame (diagnostic only);
    file-input vs stdin pipe bounds pipe-copy cost at ~0-6% CPU,
    so a direct-libx264-FFI path cannot close the 1.203x gap
    either; alt codecs at matched-or-better PSNR are all slower
    (SVT-AV1 p13 4.3-4.6x CPU, VP9 realtime 3.1-3.2x, x265
    ultrafast 5.1-5.5x, mpeg4 q3 1.04-1.06x at 1.9x size, mjpeg
    1.45-1.63x at 5.8x size).  A18-4 stays NO: HW encoder, more
    CPU quota, or an accepted quality tradeoff."""
    if not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a positive int, got {threads!r}")
    if slices is not None and (not isinstance(slices, int) or slices < 1):
        raise ValueError(f"slices must be a positive int or None, got {slices!r}")
    if qp is not None and (not isinstance(qp, int) or not 0 <= qp <= 51):
        raise ValueError(f"qp must be an int 0..51 or None, got {qp!r}")
    params = REALTIME_X264_PARAMS
    if slices is not None:
        params += f":slices={slices}"
    if sliced_threads:
        params += ":sliced-threads=1"
    kw: dict[str, Any] = {"codec": "libx264", "preset": "ultrafast",
                          "crf": crf, "threads": threads,
                          "input_pix_fmt": "yuv420p",
                          "pix_fmt": "yuv420p", "faststart": False,
                          "x264_params": params}
    if qp is not None:
        kw["qp"] = qp
    return kw


def hw_encode_kwargs(encoder: str, *, quality: int = 28,
                     vaapi_device: str = "/dev/dri/renderD128"
                     ) -> dict[str, Any]:
    """Kwargs for :class:`FfmpegPipe`/:func:`pipe_command`: HW encode.

    ``encoder`` is one of :data:`HW_ENCODERS`; ``quality`` is the
    encoder's constant-quality knob (nvenc ``-cq``, vaapi ``-qp``,
    qsv ``-global_quality``), roughly crf-scale, fastest preset each.
    Input stays yuv420p (caller converts as for realtime); vaapi
    additionally needs the hwupload filter + device, carried in the
    returned ``video_filter``/``hw_device`` kwargs.  Whether the
    encoder can actually open is a runtime fact -- check with
    :func:`probe_hw_encoders` first; on a GPU-less cell every entry
    reports unavailable with ffmpeg's reason (wave36)."""
    if encoder not in HW_ENCODERS:
        raise ValueError(f"encoder must be one of {list(HW_ENCODERS)}, "
                         f"got {encoder!r}")
    if not isinstance(quality, int) or not 0 <= quality <= 51:
        raise ValueError(f"quality must be an int 0..51, got {quality!r}")
    kw: dict[str, Any] = {"codec": encoder, "crf": quality,
                          "input_pix_fmt": "yuv420p",
                          "faststart": False}
    if encoder.endswith("_vaapi"):
        kw.update(pix_fmt="vaapi", video_filter="format=nv12,hwupload",
                  hw_device=vaapi_device)
    elif encoder.endswith("_qsv"):
        kw.update(pix_fmt="nv12")
    else:  # nvenc takes system-memory yuv420p directly
        kw.update(pix_fmt="yuv420p")
    return kw


def probe_hw_encoders(ffmpeg: str = "ffmpeg",
                      vaapi_device: str = "/dev/dri/renderD128",
                      timeout_s: float = 20.0) -> dict[str, Any]:
    """Actually open each HW encoder on a 3-frame 320x240 clip.

    ``ffmpeg -encoders`` listing an encoder proves nothing (this
    cell lists vaapi/nvenc/qsv and none can open).  Returns
    ``{encoder: {"available": bool, "error": last stderr line}}``;
    never raises for a missing device/driver."""
    if shutil.which(ffmpeg) is None:
        return {e: {"available": False, "error": f"{ffmpeg} not on PATH"}
                for e in HW_ENCODERS}
    out: dict[str, Any] = {}
    for encoder in HW_ENCODERS:
        kw = hw_encode_kwargs(encoder, vaapi_device=vaapi_device)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        if kw.get("hw_device"):
            cmd += ["-vaapi_device", kw["hw_device"]]
        cmd += ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=30",
                "-frames:v", "3", "-an"]
        if kw.get("video_filter"):
            cmd += ["-vf", kw["video_filter"]]
        cmd += ["-c:v", encoder, "-pix_fmt", kw["pix_fmt"],
                "-f", "null", "-"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=timeout_s)
            err = proc.stderr.strip().splitlines()
            out[encoder] = {"available": proc.returncode == 0,
                            "error": "" if proc.returncode == 0
                            else (err[-1][:300] if err else
                                  f"exit {proc.returncode}")}
        except (OSError, subprocess.TimeoutExpired) as exc:
            out[encoder] = {"available": False, "error": str(exc)[:300]}
    return out


def input_frame_bytes(width: int, height: int, input_pix_fmt: str) -> int:
    """Bytes per raw frame for an input pixel format (yuv420p/nv12 are
    half the pipe traffic of rgb24 at the same size -- wave26 4K path)."""
    if input_pix_fmt == "rgb24":
        return width * height * 3
    if input_pix_fmt in ("yuv420p", "nv12"):
        if width % 2 or height % 2:
            raise ValueError(f"{input_pix_fmt} needs even dimensions, "
                             f"got {width}x{height}")
        return width * height * 3 // 2
    raise ValueError(f"input_pix_fmt must be one of "
                     f"{sorted(_INPUT_PIX_FMTS)}, got {input_pix_fmt!r}")


def pipe_command(out: PathLike, width: int, height: int, *,
                 fps: float = 30, codec: str = "libx264", crf: int = 18,
                 preset: Optional[str] = "medium", pix_fmt: str = "yuv420p",
                 lossless: bool = False, threads: Optional[int] = None,
                 gop: Optional[int] = None, tune: Optional[str] = None,
                 overwrite: bool = True, ffmpeg: str = "ffmpeg",
                 input_pix_fmt: str = "rgb24",
                 x264_params: Optional[str] = None,
                 qp: Optional[int] = None,
                 video_filter: Optional[str] = None,
                 hw_device: Optional[str] = None,
                 faststart: bool = True,
                 audio: Optional[PathLike] = None,
                 audio_codec: str = "aac") -> list[str]:
    """ffmpeg argv reading raw frames from stdin (list, no shell).

    ``input_pix_fmt='yuv420p'`` (wave26) halves pipe bytes vs rgb24 and
    skips ffmpeg's rgb->yuv conversion when the caller converts (e.g.
    the Rust kernel in wave26_4k60); colour is tagged bt709 either way,
    so the converter must produce bt709 limited-range YUV.  The default
    rgb24 path is unchanged.  ``x264_params`` is a validated
    ``key=value:key=value`` string; ``faststart=False`` skips the moov
    rewrite pass (faster finish, not streamable until downloaded)."""
    out_s = str(out)
    if lossless:
        codec, crf, pix_fmt = "libx264rgb", 0, "rgb24"
    _validate(width, height, fps, crf, codec, preset, pix_fmt, out_s)
    if threads is not None and (not isinstance(threads, int) or threads < 1):
        raise ValueError(f"threads must be a positive int or None, got {threads!r}")
    if tune is not None:
        if codec not in ("libx264", "libx264rgb", "libx265"):
            raise ValueError(f"tune needs libx264/libx265, got codec={codec!r}")
        if tune not in _X264_TUNES:
            raise ValueError(f"tune must be one of {sorted(_X264_TUNES)}, "
                             f"got {tune!r}")
    if gop is not None and (not isinstance(gop, int) or gop < 1):
        raise ValueError(f"gop must be a positive int or None, got {gop!r}")
    input_frame_bytes(width, height, input_pix_fmt)   # validates fmt
    if lossless and input_pix_fmt != "rgb24":
        raise ValueError("lossless=True is rgb24-only (libx264rgb); "
                         "drop input_pix_fmt or lossless")
    if qp is not None:
        if codec not in ("libx264", "libx264rgb"):
            raise ValueError(f"qp (constant-QP) needs libx264, got {codec!r}")
        if not isinstance(qp, int) or not 0 <= qp <= 51:
            raise ValueError(f"qp must be an int 0..51, got {qp!r}")
    if video_filter is not None and (not isinstance(video_filter, str)
                                     or not video_filter
                                     or ";" in video_filter):
        raise ValueError("video_filter must be a single filterchain string")
    if x264_params is not None:
        if codec not in ("libx264", "libx264rgb"):
            raise ValueError(f"x264_params needs libx264, got {codec!r}")
        for part in x264_params.split(":"):
            key, eq, val = part.partition("=")
            if not eq or key not in _X264_PARAM_KEYS or not val:
                raise ValueError(
                    f"bad x264_params entry {part!r}; keys allowed: "
                    f"{sorted(_X264_PARAM_KEYS)}")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error",
           "-y" if overwrite else "-n"]
    if hw_device is not None:
        cmd += ["-vaapi_device", str(hw_device)]
    cmd += [
           "-f", "rawvideo", "-pix_fmt", input_pix_fmt,
           "-s", f"{width}x{height}", "-r", _fmt_num(fps),
           "-i", "-"]
    if audio is not None:
        # Second input: a finished audio file (e.g. audio_render mix),
        # muxed in the same encode; -shortest bounds it to the video.
        cmd += ["-i", str(audio), "-c:a", audio_codec, "-shortest"]
    else:
        cmd += ["-an"]
    if video_filter is not None:
        cmd += ["-vf", video_filter]
    cmd += ["-c:v", codec]
    if codec in HW_ENCODERS:
        # Fastest preset + constant quality (crf arg carries it);
        # flags per encoder family, see hw_encode_kwargs.
        if codec.endswith("_nvenc"):
            cmd += ["-preset", "p1", "-rc", "vbr", "-cq", str(crf),
                    "-b:v", "0"]
        elif codec.endswith("_qsv"):
            cmd += ["-preset", "veryfast", "-global_quality", str(crf)]
        else:  # vaapi
            cmd += ["-qp", str(crf)]
    elif codec in ("libx264", "libx264rgb", "libx265"):
        if preset is not None:
            cmd += ["-preset", preset]
        if tune is not None:
            cmd += ["-tune", tune]
        # qp (wave36 constant-QP) replaces -crf: emitting both would
        # leave x264 in cqp anyway, but the argv should say one thing.
        cmd += ["-qp", str(qp)] if qp is not None else ["-crf", str(crf)]
        if x264_params is not None:
            cmd += ["-x264-params", x264_params]
    elif codec == "libvpx-vp9":
        cmd += ["-b:v", "0", "-crf", str(crf)]
    if gop is not None:
        # Fixed GOP, keyframe at every segment start: stream-copy concat
        # of resumable chunks is only clean when segments start on IDR.
        cmd += ["-g", str(gop)]
        if codec.startswith("libx26"):
            cmd += ["-keyint_min", str(gop), "-sc_threshold", "0"]
    if threads is not None:
        cmd += ["-threads", str(threads)]
    cmd += ["-pix_fmt", pix_fmt, "-r", _fmt_num(fps),
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-colorspace", "bt709"]
    if faststart and Path(out_s).suffix.lower() in (".mp4", ".mov", ".m4v"):
        cmd += ["-movflags", "+faststart"]
    cmd.append(out_s)
    return cmd


class FfmpegPipe:
    """One ffmpeg encoder fed frame-by-frame. Use as a context manager.

    ``write_frame`` accepts a numpy ``H x W x 3`` uint8 array (buffer
    protocol, no numpy import, no copy when contiguous) or a bytes-like
    of exactly ``width*height*3`` bytes. A wrong-size frame raises
    before anything is written, so the stream is never desynchronised
    by a partial frame. On any failure the child is killed and reaped;
    a half-written output file is left for the caller to inspect/delete
    (never silently presented as success: ``close`` raises).
    """

    def __init__(self, out: PathLike, width: int, height: int, **kw: Any):
        self.out = str(out)
        self.width, self.height = width, height
        self.input_pix_fmt = kw.get("input_pix_fmt", "rgb24")
        self.frame_bytes = input_frame_bytes(width, height,
                                             self.input_pix_fmt)
        self.command = pipe_command(out, width, height, **kw)
        self.frames = 0
        self._proc: Optional[subprocess.Popen] = None
        self._stderr = None
        self._started = 0.0
        self._closed = False
        self.result: Optional[dict[str, Any]] = None

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "FfmpegPipe":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    def open(self) -> "FfmpegPipe":
        if self._proc is not None:
            raise EncoderPipeError("pipe already open", code="already_open",
                                   fix="create a new FfmpegPipe per output")
        if shutil.which(self.command[0]) is None:
            raise EncoderPipeError(
                f"{self.command[0]} not found on PATH", code="ffmpeg_missing",
                fix="install ffmpeg, or pass ffmpeg='/path/to/ffmpeg'")
        Path(self.out).parent.mkdir(parents=True, exist_ok=True)
        # stderr to a temp file: no RAM, no pipe-buffer deadlock.
        self._stderr = tempfile.TemporaryFile(prefix="ashen-ffmpeg-")
        self._started = time.perf_counter()
        try:
            # bufsize=0 (wave38): raw unbuffered stdin.  The default
            # buffered writer copies each frame (12.4 MB at 4K yuv420p)
            # through Python's buffer before the pipe write; paired
            # 30f 4K measurement: raw/os.write 0.89-0.92x child CPU,
            # 1.10x wall fps vs buffered+flush, bit-identical output
            # (proof/wave38_a18.json write_path_30f).
            self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                                          stdout=subprocess.DEVNULL,
                                          stderr=self._stderr, bufsize=0)
            # wave18: a 64 KiB default pipe forces ~380 write/read
            # handoffs per 4K frame (24.9 MB); 1 MiB (the usual
            # /proc/sys/fs/pipe-max-size) cuts that to ~24. Best
            # effort: non-Linux / capped systems keep the default.
            try:
                import fcntl
                fcntl.fcntl(self._proc.stdin.fileno(),
                            getattr(fcntl, "F_SETPIPE_SZ", 1031), 1 << 20)
            except (OSError, ValueError, AttributeError):
                pass
        except OSError as exc:
            self._stderr.close()
            raise EncoderPipeError(f"could not start ffmpeg: {exc}",
                                   code="ffmpeg_start_failed") from exc
        return self

    def _stderr_tail(self, limit: int = 2000) -> str:
        if self._stderr is None:
            return ""
        try:
            self._stderr.flush()
            size = self._stderr.seek(0, os.SEEK_END)
            self._stderr.seek(max(0, size - limit))
            return self._stderr.read().decode("utf-8", "replace").strip()
        except (OSError, ValueError):
            return ""

    def abort(self) -> None:
        """Kill the encoder without finishing the file (error paths)."""
        if self._proc is not None and self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            self._proc.kill()
            self._proc.wait()
        self._closed = True
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None

    def close(self) -> dict[str, Any]:
        """Finish encoding; raise EncoderPipeError if ffmpeg failed."""
        if self.result is not None:
            return self.result
        if self._proc is None:
            raise EncoderPipeError("pipe was never opened", code="not_open",
                                   fix="use `with FfmpegPipe(...) as pipe:`")
        if self._closed:
            raise EncoderPipeError("pipe was aborted", code="aborted")
        tail = ""
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.close()
            returncode = self._proc.wait()
            tail = self._stderr_tail()
        finally:
            self._closed = True
            if self._stderr is not None:
                self._stderr.close()
                self._stderr = None
        elapsed_ms = (time.perf_counter() - self._started) * 1000.0
        if returncode != 0:
            raise EncoderPipeError(
                f"ffmpeg exited {returncode} after {self.frames} frames",
                code="ffmpeg_failed",
                fix="check codec/container combination and output path",
                stderr_tail=tail)
        if self.frames == 0:
            raise EncoderPipeError("no frames were written", code="no_frames",
                                   fix="write at least one frame before close()",
                                   stderr_tail=tail)
        out_path = Path(self.out)
        self.result = {"ok": True, "out": self.out, "frames": self.frames,
                       "width": self.width, "height": self.height,
                       "bytes": out_path.stat().st_size if out_path.exists() else 0,
                       "elapsed_ms": round(elapsed_ms, 3),
                       "ms_per_frame": round(elapsed_ms / self.frames, 3),
                       "command": self.command}
        return self.result

    # -- frames ------------------------------------------------------------
    def _frame_view(self, frame: Any) -> memoryview:
        shape = getattr(frame, "shape", None)
        if shape is not None and self.input_pix_fmt == "rgb24":
            if tuple(shape) != (self.height, self.width, 3):
                raise EncoderPipeError(
                    f"frame shape {tuple(shape)} != "
                    f"({self.height}, {self.width}, 3)",
                    code="frame_shape",
                    fix="render at the pipe's width/height, HxWx3 uint8")
            dtype = str(getattr(frame, "dtype", "uint8"))
            if dtype != "uint8":
                raise EncoderPipeError(
                    f"frame dtype {dtype} != uint8", code="frame_dtype",
                    fix="convert/clip to uint8 before writing")
        try:
            view = memoryview(frame)
        except TypeError:
            tobytes = getattr(frame, "tobytes", None)
            if tobytes is None:
                raise EncoderPipeError(
                    f"frame of type {type(frame).__name__} is not bytes-like",
                    code="frame_type",
                    fix="pass a numpy HxWx3 uint8 array or raw rgb24 bytes")
            view = memoryview(tobytes())
        if view.nbytes != self.frame_bytes:
            raise EncoderPipeError(
                f"frame is {view.nbytes} bytes, pipe needs "
                f"{self.frame_bytes} ({self.width}x{self.height} "
                f"{self.input_pix_fmt})",
                code="frame_size",
                fix="check width/height match the rendered frame")
        if not view.c_contiguous:
            # e.g. a flipped/sliced numpy view: one copy, only then.
            view = memoryview(view.tobytes())
        return view.cast("B") if view.format != "B" else view

    def write_frame(self, frame: Any) -> int:
        """Write one frame; returns total frames written so far."""
        if self._proc is None or self._closed:
            raise EncoderPipeError("pipe is not open", code="not_open",
                                   fix="use `with FfmpegPipe(...) as pipe:`")
        view = self._frame_view(frame)
        try:
            assert self._proc.stdin is not None
            # os.write loop on the raw fd (wave38, see open()): no
            # buffered-writer copy, partial writes handled, and the
            # encoder starts on the frame as soon as the pipe drains
            # (overlaps the next render; no flush needed unbuffered).
            fd = self._proc.stdin.fileno()
            while view:
                view = view[os.write(fd, view):]
        except (BrokenPipeError, OSError) as exc:
            tail = self._stderr_tail()
            self.abort()
            raise EncoderPipeError(
                f"ffmpeg pipe broke at frame {self.frames}: {exc}",
                code="broken_pipe", stderr_tail=tail) from exc
        self.frames += 1
        return self.frames

    def write_frames(self, frames: Iterable[Any]) -> int:
        for frame in frames:
            self.write_frame(frame)
        return self.frames


def encode_frames(frames: Iterable[Any], out: PathLike, width: int,
                  height: int, **kw: Any) -> dict[str, Any]:
    """Encode an iterable of frames in one call (streaming, low RAM)."""
    with FfmpegPipe(out, width, height, **kw) as pipe:
        pipe.write_frames(frames)
    assert pipe.result is not None
    return pipe.result


def render_sequence_pipe(renderer: Any, frame_scene: Callable[[float], Any],
                         out: PathLike, count: int, *, fps: float = 24,
                         async_writer: bool = False,
                         queue_frames: int = 2,
                         frame_convert: Optional[Callable[[Any], Any]] = None,
                         **kw: Any) -> dict[str, Any]:
    """Pipe counterpart of Ashen Core ``render_sequence`` (no PNG files).

    ``frame_scene(t_seconds) -> (scene, camera)`` and
    ``renderer.render(scene, camera) -> HxWx3 uint8`` are the exact
    core contracts. Frame size is taken from the first rendered frame,
    so only that one frame is ever held before the encoder starts.

    ``async_writer=True`` (wave18): a writer thread owns the pipe, so
    rendering frame N+1 overlaps ffmpeg consuming/encoding frame N
    instead of the renderer blocking on a full pipe (at 3840x2160 a
    frame is 24.9 MB; the serial write serialises render+encode).
    The queue is bounded (``queue_frames`` frames in flight, i.e.
    ``queue_frames * width*height*3`` bytes -- 49.8 MB at 4K with the
    default 2), so RAM stays capped and a slow encoder back-pressures
    the renderer instead of accumulating frames. Encode settings and
    frame order are unchanged, so the output is the same encode; the
    win is wall time only, and only where render and encode can
    actually run concurrently (separate CPU/GPU resources).

    ``frame_convert(frame) -> bytes`` (wave26) runs on the writer
    thread in async mode, so e.g. Rust rgb24->yuv420p conversion
    overlaps the next render instead of serialising after it; pair
    with ``input_pix_fmt='yuv420p'``.
    """
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive int, got {count!r}")
    if not isinstance(queue_frames, int) or queue_frames < 1:
        raise ValueError(
            f"queue_frames must be a positive int, got {queue_frames!r}")
    scene, camera = frame_scene(0.0)
    first = renderer.render(scene, camera)
    shape = getattr(first, "shape", None)
    if shape is None or len(shape) != 3 or shape[2] != 3:
        raise EncoderPipeError(
            f"renderer returned shape {shape}, need HxWx3 uint8",
            code="frame_shape", fix="check renderer.render output")
    height, width = int(shape[0]), int(shape[1])
    convert = frame_convert or (lambda f: f)
    if not async_writer:
        with FfmpegPipe(out, width, height, fps=fps, **kw) as pipe:
            pipe.write_frame(convert(first))
            del first
            for i in range(1, count):
                scene, camera = frame_scene(i / fps)
                pipe.write_frame(convert(renderer.render(scene, camera)))
        assert pipe.result is not None
        return pipe.result

    pipe = FfmpegPipe(out, width, height, fps=fps, **kw)
    frames_q: "queue.Queue[Any]" = queue.Queue(maxsize=queue_frames)
    failure: list[BaseException] = []

    def writer() -> None:
        try:
            with pipe:
                while True:
                    frame = frames_q.get()
                    if frame is None:
                        break
                    pipe.write_frame(convert(frame))
        except BaseException as exc:  # surfaced on the render thread
            failure.append(exc)
            # Drain so a blocked producer can observe the failure.
            while True:
                try:
                    if frames_q.get(timeout=0.05) is None:
                        break
                except queue.Empty:
                    if failure:
                        break

    thread = threading.Thread(target=writer, name="ashen-encoder-writer",
                              daemon=True)
    thread.start()

    def push(frame: Any) -> None:
        while True:
            if failure:
                raise failure[0]
            try:
                frames_q.put(frame, timeout=0.05)
                return
            except queue.Full:
                continue

    try:
        push(first)
        del first
        for i in range(1, count):
            scene, camera = frame_scene(i / fps)
            push(renderer.render(scene, camera))
    except BaseException:
        # Stop the writer without masking the original failure:
        # keep offering the sentinel as the writer drains the queue.
        deadline = time.perf_counter() + 10
        while thread.is_alive() and time.perf_counter() < deadline:
            try:
                frames_q.put(None, timeout=0.05)
                break
            except queue.Full:
                continue
        thread.join(timeout=10)
        if thread.is_alive():
            pipe.abort()
            thread.join(timeout=10)
        raise
    push(None)
    thread.join()
    if failure:
        raise failure[0]
    assert pipe.result is not None
    result = dict(pipe.result)
    result["async_writer"] = True
    result["queue_frames"] = queue_frames
    result["queue_ram_mb"] = round(
        queue_frames * width * height * 3 / (1024 * 1024), 1)
    result["input_pix_fmt"] = kw.get("input_pix_fmt", "rgb24")
    return result


def describe() -> dict[str, Any]:
    """Catalogue for AI/human discovery."""
    return {"functions": ["FfmpegPipe", "pipe_command", "encode_frames",
                          "render_sequence_pipe", "estimate_file_size",
                          "bitrate_for_target_size", "gif_commands",
                          "thumbnail_command", "realtime_encode_kwargs",
                          "encode_frames_parallel"],
            "codecs": sorted(_CODECS), "x264_presets": sorted(_X264_PRESETS),
            "default": {"codec": "libx264", "crf": 18, "preset": "medium",
                        "pix_fmt": "yuv420p"},
            "lossless": "lossless=True -> libx264rgb crf=0 rgb24, pixel-exact",
            "input": "HxWx3 uint8 frames (Renderer.render output) or rgb24 bytes",
            "realtime": "realtime_encode_kwargs(threads=4, crf=28) -> "
                        "FfmpegPipe kwargs (ultrafast, no-deblock, "
                        "chroma-me=0, yuv420p in/out); fastest "
                        "quality-matched variant qp=24, "
                        "sliced_threads=True, slices=6, threads=6 "
                        "(wave36, "
                        "PSNR-verified on the proof scene, +5% size); "
                        "encode_frames_parallel(frame_at, out, count=..., "
                        "workers=2, chunk_frames=30) segment-parallel",
            "hw": "probe_hw_encoders() -> {encoder: available/error} "
                  "(really opens each); hw_encode_kwargs('h264_qsv') "
                  "-> FfmpegPipe kwargs for vaapi/nvenc/qsv where "
                  "hardware exists",
            "resumable": "encode_resumable(frame_at, out, count=..., "
                         "chunk_frames=60) / encode_batch_resumable(jobs) / "
                         "encode_preset_resumable(frame_at, out, count, "
                         "preset='shorts')  # 1080x1920@60"}


# --------------------------------------------------------------------------
# Resumable chunked pipe + batch
# --------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: PathLike, *, count_frames: bool = False,
                ffprobe: str = "ffprobe") -> dict[str, Any]:
    """ffprobe facts for a finished file: size, fps, frames, duration.

    ``nb_frames`` comes from the container header when present;
    ``count_frames=True`` decodes-counts packets instead (exact even
    for .mkv, slower). Raises EncoderPipeError if ffprobe/file fails.
    """
    if shutil.which(ffprobe) is None:
        raise EncoderPipeError(f"{ffprobe} not found on PATH",
                               code="ffprobe_missing",
                               fix="install ffmpeg (includes ffprobe)")
    cmd = [ffprobe, "-hide_banner", "-loglevel", "error",
           "-select_streams", "v:0",
           "-show_entries",
           "stream=codec_name,width,height,pix_fmt,r_frame_rate,"
           "avg_frame_rate,nb_frames,duration",
           "-show_entries", "format=duration,size",
           "-of", "json"]
    if count_frames:
        cmd.insert(4, "-count_frames")
        cmd[cmd.index("stream=codec_name,width,height,pix_fmt,r_frame_rate,"
                      "avg_frame_rate,nb_frames,duration")] += \
            ",nb_read_frames"
    cmd.append(str(path))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise EncoderPipeError(f"ffprobe failed for {path}",
                               code="probe_failed",
                               stderr_tail=proc.stderr.strip()[-2000:])
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise EncoderPipeError(f"no video stream in {path}",
                               code="probe_no_stream")
    st, fmt = streams[0], data.get("format") or {}

    def _rate(value: Any) -> Optional[float]:
        try:
            num, _, den = str(value).partition("/")
            return float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            return None

    def _int(value: Any) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    return {"path": str(path), "codec": st.get("codec_name"),
            "width": _int(st.get("width")), "height": _int(st.get("height")),
            "pix_fmt": st.get("pix_fmt"),
            "fps": _rate(st.get("avg_frame_rate")) or _rate(st.get("r_frame_rate")),
            "r_frame_rate": st.get("r_frame_rate"),
            "nb_frames": _int(st.get("nb_read_frames") or st.get("nb_frames")),
            "duration_s": float(fmt["duration"]) if fmt.get("duration")
            else (float(st["duration"]) if st.get("duration") else None),
            "bytes": _int(fmt.get("size"))}


def _default_work_dir(out: Path) -> Path:
    return out.parent / (out.stem + ".ashen_chunks")


def resume_status(out: PathLike, work_dir: Optional[PathLike] = None
                  ) -> Optional[dict[str, Any]]:
    """Manifest summary for ``out`` (None if no resumable job exists)."""
    out_p = Path(out)
    manifest = (Path(work_dir) if work_dir else _default_work_dir(out_p)) \
        / "manifest.json"
    if not manifest.exists():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    chunks = data.get("chunks", {})
    return {"out": str(out_p), "manifest": str(manifest),
            "status": data.get("status"), "spec": data.get("spec"),
            "chunks_done": sum(1 for c in chunks.values()
                               if c.get("status") == "done"),
            "chunks_total": data.get("chunks_total"),
            "final_sha256": data.get("final_sha256")}


def encode_resumable(frame_at: Callable[[int], Any], out: PathLike, *,
                     count: int, width: int, height: int,
                     fps: float = 60, chunk_frames: int = 60,
                     work_dir: Optional[PathLike] = None,
                     resume: bool = True, keep_segments: bool = False,
                     **encode_kw: Any) -> dict[str, Any]:
    """Encode ``count`` frames via the pipe, resumable after any crash.

    ``frame_at(i) -> HxWx3 uint8`` is called only for frames in chunks
    that are not already verified on disk, so an expensive render is
    never repeated for finished chunks. Segments live in ``work_dir``
    (default ``<out-stem>.ashen_chunks/`` beside ``out``) with an
    atomic ``manifest.json``; each segment is sha256-verified before
    being trusted. Final assembly is a stream-copy concat (segments
    share codec/params and start on a keyframe via ``gop=chunk``), so
    resume costs no re-encode and no quality loss vs the direct pipe
    at the same settings. ``resume=False`` discards prior segments.
    Extra kwargs go to :func:`pipe_command` (codec/crf/preset/...);
    ``gop`` defaults to ``chunk_frames``.
    """
    if not callable(frame_at):
        raise ValueError("frame_at must be callable: frame_at(i) -> frame")
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive int, got {count!r}")
    if not isinstance(chunk_frames, int) or chunk_frames < 1:
        raise ValueError(f"chunk_frames must be a positive int, "
                         f"got {chunk_frames!r}")
    out_p = Path(out)
    encode_kw.setdefault("gop", chunk_frames)
    pipe_command(out_p, width, height, fps=fps, **encode_kw)  # validate now
    work = Path(work_dir) if work_dir else _default_work_dir(out_p)
    work.mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    spec = {"out_name": out_p.name, "width": width, "height": height,
            "fps": fps, "count": count, "chunk_frames": chunk_frames,
            "encode": {k: encode_kw[k] for k in sorted(encode_kw)}}
    fingerprint = hashlib.sha1(
        json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()
    manifest_path = work / "manifest.json"
    ext = out_p.suffix.lower()
    chunks_total = math.ceil(count / chunk_frames)
    started = time.perf_counter()

    def segment_path(idx: int) -> Path:
        return work / f"chunk_{idx:06d}{ext}"

    if not resume:
        for stale in work.glob("chunk_*"):
            stale.unlink()
        manifest_path.unlink(missing_ok=True)
    manifest: dict[str, Any] = {"version": 1, "spec": spec,
                                "fingerprint": fingerprint,
                                "chunks_total": chunks_total,
                                "status": "running", "chunks": {}}
    if manifest_path.exists():
        try:
            prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise EncoderPipeError(
                f"resume manifest {manifest_path} is not valid JSON: {exc}",
                code="resume_manifest_corrupt",
                fix="delete the work_dir to restart, or restore the manifest"
            ) from exc
        if prior.get("fingerprint") != fingerprint:
            raise EncoderPipeError(
                "resume manifest spec does not match this call "
                f"(manifest {prior.get('spec')} vs requested {spec})",
                code="resume_spec_mismatch",
                fix="use the original settings, a different out/work_dir, "
                    "or resume=False to discard prior segments")
        manifest = prior
        manifest["status"] = "running"

    def save() -> None:
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, manifest_path)  # atomic: crash never half-writes

    # Fast path: finished earlier and the delivered file is untouched.
    if manifest.get("final_sha256") and out_p.exists() \
            and _sha256(out_p) == manifest["final_sha256"]:
        manifest["status"] = "complete"
        save()
        return {"ok": True, "out": str(out_p), "frames": count,
                "width": width, "height": height, "fps": fps,
                "bytes": out_p.stat().st_size, "chunks_total": chunks_total,
                "chunks_rendered": 0, "chunks_resumed": chunks_total,
                "frames_rendered": 0, "frames_skipped": count,
                "resumed": True, "already_complete": True,
                "manifest": str(manifest_path),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}

    rendered = resumed = frames_rendered = frames_skipped = 0
    for idx in range(chunks_total):
        first = idx * chunk_frames
        n = min(chunk_frames, count - first)
        seg = segment_path(idx)
        entry = manifest["chunks"].get(str(idx), {})
        if entry.get("status") == "done" and seg.exists() \
                and seg.stat().st_size == entry.get("bytes") \
                and _sha256(seg) == entry.get("sha256"):
            resumed += 1
            frames_skipped += n
            continue
        part = work / f"chunk_{idx:06d}.part{ext}"
        part.unlink(missing_ok=True)
        try:
            with FfmpegPipe(part, width, height, fps=fps,
                            **encode_kw) as pipe:
                for i in range(first, first + n):
                    pipe.write_frame(frame_at(i))
        except BaseException:
            part.unlink(missing_ok=True)  # never trust a partial segment
            manifest["status"] = "interrupted"
            save()
            raise
        os.replace(part, seg)
        manifest["chunks"][str(idx)] = {
            "status": "done", "first_frame": first, "frames": n,
            "bytes": seg.stat().st_size, "sha256": _sha256(seg)}
        save()  # checkpoint after every chunk: crash loses <= 1 chunk
        rendered += 1
        frames_rendered += n

    # Stream-copy concat (no re-encode) into a temp file, then replace.
    list_path = work / "concat.txt"
    list_path.write_text(
        "".join(f"file '{segment_path(i).resolve()}'\n"
                for i in range(chunks_total)), encoding="utf-8")
    ffmpeg = encode_kw.get("ffmpeg", "ffmpeg")
    final_part = out_p.with_name(out_p.stem + ".part" + ext)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
           "-f", "concat", "-safe", "0", "-i", str(list_path),
           "-c", "copy"]
    if ext in (".mp4", ".mov", ".m4v"):
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(final_part))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        final_part.unlink(missing_ok=True)
        manifest["status"] = "interrupted"
        save()
        raise EncoderPipeError(
            f"segment concat failed ({proc.returncode}); segments kept "
            f"in {work} for resume", code="concat_failed",
            fix="check segment codec/container combination",
            stderr_tail=proc.stderr.strip()[-2000:])
    os.replace(final_part, out_p)
    manifest["status"] = "complete"
    manifest["final_sha256"] = _sha256(out_p)
    manifest["final_bytes"] = out_p.stat().st_size
    save()
    if not keep_segments:
        for idx in range(chunks_total):
            segment_path(idx).unlink(missing_ok=True)
        list_path.unlink(missing_ok=True)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {"ok": True, "out": str(out_p), "frames": count,
            "width": width, "height": height, "fps": fps,
            "bytes": out_p.stat().st_size, "chunks_total": chunks_total,
            "chunks_rendered": rendered, "chunks_resumed": resumed,
            "frames_rendered": frames_rendered,
            "frames_skipped": frames_skipped,
            "resumed": resumed > 0, "already_complete": False,
            "manifest": str(manifest_path),
            "elapsed_ms": round(elapsed_ms, 3),
            "ms_per_frame_rendered": round(elapsed_ms / frames_rendered, 3)
            if frames_rendered else 0.0}


def encode_batch_resumable(jobs: Iterable[Mapping[str, Any]], *,
                           stop_on_error: bool = False) -> dict[str, Any]:
    """Run resumable encode jobs in order; rerunning the batch is safe.

    Each job is a dict of :func:`encode_resumable` arguments
    (``frame_at``, ``out``, ``count``, ``width``, ``height``, ...).
    One job failing (crash in its renderer, bad frame) does not kill
    the batch unless ``stop_on_error``; finished jobs are skipped on
    rerun via their manifests, interrupted jobs resume mid-video.
    """
    results: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for job in jobs:
        job = dict(job)
        try:
            results.append(encode_resumable(**job))
        except Exception as exc:  # one bad job must not kill the batch
            entry = {"out": str(job.get("out")), "ok": False,
                     "error": str(exc),
                     "code": getattr(exc, "code", type(exc).__name__)}
            failed.append(entry)
            results.append(entry)
            if stop_on_error:
                break
    done = [r for r in results if r.get("ok")]
    return {"ok": not failed, "jobs": len(results), "done": len(done),
            "failed": failed, "results": results,
            "frames_rendered": sum(r.get("frames_rendered", 0) for r in done),
            "frames_skipped": sum(r.get("frames_skipped", 0) for r in done)}


def encode_preset_resumable(frame_at: Callable[[int], Any], out: PathLike,
                            count: int, *, preset: Any = "shorts",
                            chunk_frames: int = 60,
                            **kw: Any) -> dict[str, Any]:
    """Resumable pipe at an ``output`` preset (default 9:16 1080x1920@60).

    Width/height/fps/crf/codec/pix_fmt come from the preset, so the
    delivered file matches ``output.plan``/``mux_command`` settings.
    Explicit kwargs override preset values.
    """
    try:
        from .output import get_preset
    except ImportError:  # flat sys.path import (tests, scripts)
        from output import get_preset  # type: ignore[no-redef]
    p = get_preset(preset)
    kw.setdefault("crf", p.crf)
    kw.setdefault("codec", p.video_codec)
    kw.setdefault("pix_fmt", p.pix_fmt)
    result = encode_resumable(frame_at, out, count=count, width=p.width,
                              height=p.height, fps=p.fps,
                              chunk_frames=chunk_frames, **kw)
    result["preset"] = p.to_dict()
    return result


# ------------------------------------------------- size planning / gif / thumb
def estimate_file_size(duration_s: float, *, video_kbps: float,
                       audio_kbps: float = 0.0,
                       overhead_pct: float = 1.0) -> dict[str, Any]:
    """Predicted container size for a bitrate encode (upload planning).

    ``bytes = (video+audio kbps) * duration / 8`` plus container
    overhead. CRF encodes vary with content -- use
    :func:`bitrate_for_target_size` when a hard cap (e.g. 25 MB) rules.
    """
    if duration_s <= 0 or video_kbps <= 0 or audio_kbps < 0:
        raise ValueError("duration_s/video_kbps must be > 0, audio_kbps >= 0")
    if not 0 <= overhead_pct <= 20:
        raise ValueError(f"overhead_pct must be 0..20, got {overhead_pct}")
    raw = (video_kbps + audio_kbps) * 1000.0 * duration_s / 8.0
    total = raw * (1.0 + overhead_pct / 100.0)
    return {"bytes": int(round(total)), "mb": round(total / 1e6, 3),
            "duration_s": duration_s, "video_kbps": video_kbps,
            "audio_kbps": audio_kbps, "overhead_pct": overhead_pct}


def bitrate_for_target_size(duration_s: float, target_mb: float, *,
                            audio_kbps: float = 128.0,
                            overhead_pct: float = 1.0) -> dict[str, Any]:
    """Video kbps that lands a file at ``target_mb`` (decimal MB).

    Inverse of :func:`estimate_file_size`; raises when audio alone
    already busts the target, so the agent picks a bigger cap or
    shorter cut instead of getting a negative bitrate.
    """
    if duration_s <= 0 or target_mb <= 0:
        raise ValueError("duration_s and target_mb must be > 0")
    budget_kbps = target_mb * 1e6 * 8.0 / duration_s / 1000.0
    budget_kbps /= (1.0 + overhead_pct / 100.0)
    video = budget_kbps - audio_kbps
    if video <= 0:
        raise ValueError(
            f"audio at {audio_kbps} kbps alone exceeds {target_mb} MB for "
            f"{duration_s}s; raise target_mb or lower audio_kbps")
    return {"video_kbps": round(video, 1), "audio_kbps": audio_kbps,
            "target_mb": target_mb, "duration_s": duration_s,
            "ffmpeg_args": ["-b:v", f"{int(round(video))}k",
                            "-maxrate", f"{int(round(video * 1.5))}k",
                            "-bufsize", f"{int(round(video * 3))}k"]}


def gif_commands(src: PathLike, out: PathLike, *, fps: float = 12,
                 width: int = 480, start_s: float = 0.0,
                 duration_s: Optional[float] = None,
                 palette: Optional[PathLike] = None) -> list[list[str]]:
    """Two ffmpeg argv lists for a quality GIF (palettegen -> paletteuse).

    The single-pass GIF encoder's fixed palette bands badly; generating
    a per-clip 256-colour palette first is the standard fix. Run both
    commands in order; the palette PNG is left for reuse/inspection.
    """
    if not 1 <= fps <= 50 or width < 16 or start_s < 0:
        raise ValueError("fps 1..50, width >= 16, start_s >= 0 required")
    if Path(str(out)).suffix.lower() != ".gif":
        raise ValueError(f"out must end .gif, got {out!r}")
    pal = str(palette) if palette else str(out) + ".palette.png"
    seek = (["-ss", _fmt_num(start_s)] if start_s else []) + \
           (["-t", _fmt_num(duration_s)] if duration_s else [])
    vf = f"fps={_fmt_num(fps)},scale={width}:-1:flags=lanczos"
    return [
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *seek,
         "-i", str(src), "-vf", vf + ",palettegen=stats_mode=diff", pal],
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *seek,
         "-i", str(src), "-i", pal, "-lavfi",
         vf + " [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=5",
         str(out)],
    ]


def thumbnail_command(src: PathLike, out: PathLike, *,
                      at_s: float = 1.0, width: int = 640) -> list[str]:
    """ffmpeg argv extracting one poster frame (fast input seek).

    ``-ss`` before ``-i`` seeks by keyframe then decodes accurately to
    ``at_s``; width keeps aspect (even height for encoders). Output
    must be .png/.jpg/.webp.
    """
    if at_s < 0 or width < 16:
        raise ValueError("at_s >= 0 and width >= 16 required")
    if Path(str(out)).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError(f"out must be .png/.jpg/.webp, got {out!r}")
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", _fmt_num(at_s), "-i", str(src), "-frames:v", "1",
            "-vf", f"scale={width}:-2", str(out)]


# --------------------------------------------------------------------------
# Segment-parallel encode (wave35, A18-4)
# --------------------------------------------------------------------------

def encode_frames_parallel(frame_at: Callable[[int], Any], out: PathLike,
                           width: int, height: int, *, count: int,
                           fps: float = 60, workers: int = 2,
                           chunk_frames: int = 30,
                           **encode_kw: Any) -> dict[str, Any]:
    """Encode ``count`` frames segment-parallel, concat into one file.

    The frame range is split into ``chunk_frames``-sized chunks;
    ``workers`` threads each render+encode chunks through their own
    :class:`FfmpegPipe` (own ffmpeg/libx264), then segments are
    stream-copy concatenated (no re-encode; concat time included in
    ``elapsed_ms``).  This productises the wave34 segment config --
    the fastest crf28 e2e measured then -- which previously existed
    only in proof code.  Tradeoffs, stated: latency is one chunk
    (throughput, not low-latency streaming) and each chunk starts on
    an IDR, raising KiB/frame a few percent.  ``frame_at(i)`` is
    called concurrently from worker threads and MUST be thread-safe
    (pure function of ``i``, or internally locked).  Extra kwargs go
    to :func:`pipe_command` per segment; pair with
    :func:`realtime_encode_kwargs` (split its ``threads`` across
    workers, e.g. workers=2 + threads=2 on 4 CPUs)."""
    if not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive int, got {count!r}")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive int, got {workers!r}")
    if not isinstance(chunk_frames, int) or chunk_frames < 1:
        raise ValueError(
            f"chunk_frames must be a positive int, got {chunk_frames!r}")
    out_p = Path(str(out))
    pipe_command(out_p, width, height, fps=fps, **encode_kw)  # validate now
    chunks = [(i, min(chunk_frames, count - i))
              for i in range(0, count, chunk_frames)]
    started = time.perf_counter()
    if workers == 1 or len(chunks) == 1:
        with FfmpegPipe(out_p, width, height, fps=fps, **encode_kw) as pipe:
            for i in range(count):
                pipe.write_frame(frame_at(i))
        elapsed = time.perf_counter() - started
        return {"ok": True, "out": str(out_p), "frames": count,
                "width": width, "height": height, "fps": fps,
                "bytes": out_p.stat().st_size, "workers": 1,
                "chunks": 1, "chunk_frames": chunk_frames,
                "elapsed_ms": round(elapsed * 1000, 3),
                "wall_fps": round(count / elapsed, 3)}
    ext = out_p.suffix.lower() or ".mp4"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    errors: list[BaseException] = []
    with tempfile.TemporaryDirectory(prefix="ashen-seg-") as td:
        work = Path(td)
        segments = [work / f"seg_{idx:06d}{ext}" for idx in range(len(chunks))]
        todo: "queue.Queue[int]" = queue.Queue()
        for idx in range(len(chunks)):
            todo.put(idx)

        def worker() -> None:
            while True:
                try:
                    idx = todo.get_nowait()
                except queue.Empty:
                    return
                first, n = chunks[idx]
                try:
                    with FfmpegPipe(segments[idx], width, height, fps=fps,
                                    **encode_kw) as pipe:
                        for i in range(first, first + n):
                            pipe.write_frame(frame_at(i))
                except BaseException as exc:  # surfaced after join
                    errors.append(exc)
                    return

        threads = [threading.Thread(target=worker, daemon=True)
                   for _ in range(min(workers, len(chunks)))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        list_path = work / "concat.txt"
        list_path.write_text(
            "".join(f"file '{seg.resolve()}'\n" for seg in segments),
            encoding="utf-8")
        ffmpeg = encode_kw.get("ffmpeg", "ffmpeg")
        final_part = out_p.with_name(out_p.stem + ".part" + ext)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "concat", "-safe", "0", "-i", str(list_path),
               "-c", "copy", str(final_part)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            final_part.unlink(missing_ok=True)
            raise EncoderPipeError(
                f"segment concat failed ({proc.returncode})",
                code="concat_failed",
                fix="check segment codec/container combination",
                stderr_tail=proc.stderr.strip()[-2000:])
        os.replace(final_part, out_p)
    elapsed = time.perf_counter() - started
    return {"ok": True, "out": str(out_p), "frames": count,
            "width": width, "height": height, "fps": fps,
            "bytes": out_p.stat().st_size, "workers": workers,
            "chunks": len(chunks), "chunk_frames": chunk_frames,
            "elapsed_ms": round(elapsed * 1000, 3),
            "wall_fps": round(count / elapsed, 3),
            "latency_tradeoff": f"first chunk ready after ~{chunk_frames} "
                                "frames of encode; throughput config"}
