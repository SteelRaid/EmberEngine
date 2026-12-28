"""ashen_easy.wave16_a18_vse -- VSE proxies + effect strips + compose.

Wave 16 / A18. Three things the earlier VSE waves left spec-only, executed
for real here without touching the shared modules:

1. **Proxies** (Blender VSE proxy workflow): build 25/50/75/100% (or any
   5..100%) proxy files for movie/image strips with ffmpeg, cached in a
   JSON manifest keyed by a source fingerprint (path+size+mtime+spec, or a
   full content hash with ``content_hash=True``). Stale proxies (source
   changed since build) are detected and rebuilt; ``proxy_timeline()``
   returns a clone of the edit pointing at the proxies, original untouched;
   ``render_preview()`` renders that clone at proxy resolution.

2. **Effect-strip transitions**: ``glow`` / ``transform`` / ``speed`` /
   ``color`` / ``blur`` / ``text`` -- the six ``TRANSITION_KINDS`` that
   ``video_render`` raises on as spec-only. Here they execute as Blender
   effect strips do: an effect over the composite of the two strips during
   their overlap window, strength enveloped ``sin(pi*p)`` (0 at both ends,
   peak mid-transition), ``speed`` remapping frame indices inside the
   window with endpoints pinned so total frame count never changes.
   Standalone windows (adjustment-strip style) are also supported.

3. **Timeline + compositor + audio compose**: ``render_compose()`` renders
   the timeline (picture strips, blends, crossfade/gamma/wipe, markers ->
   chapters, sound strips mixed/ducked/loudnormed by ``audio_render`` and
   muxed), then streams frames through the effect strips and a
   ``compositor.comp()`` node chain, re-encoding with the audio copied
   through. Every number in the report is measured back from the written
   file / process (ffprobe, frame counters, wall clock, ``ru_maxrss``),
   and optional wall-time / RSS budgets are enforced, not just reported.

    from contrib.ashen_easy.timeline import Timeline
    from contrib.ashen_easy import wave16_a18_vse as w16

    tl = (Timeline(fps=24, width=1280, height=720)
          .video("a.mp4", seconds=2).transition("glow", seconds=0.5)
          .video("b.mp4", seconds=2)
          .voice("vo.wav", seconds=3.5).music("bed.mp3", seconds=3.5)
          .duck_music_under_voice().loudnorm("youtube"))
    manifest = w16.build_proxies(tl, "proxies/", percent=50)
    report = w16.render_compose(
        tl, "edit.mp4", proxy_manifest=manifest,   # picture from proxies
        compositor_nodes=[{"type": "vignette", "strength": 0.35}],
        budget_seconds=300, budget_rss_mb=2048)
    print(report["width"], report["duration_s"], report["frames_written"],
          report["wall_s"], report["peak_rss_mb"])

Effect parameters ride in ``Transition.meta`` (e.g.
``Transition(a, b, kind="blur", duration_frames=12, meta={"sigma": 18})``)
or as explicit :class:`EffectStrip` objects. Honest limits: effect strips
operate on the already-composited a+b picture (that is what a Blender
effect strip over those strips sees), the compose pass is one extra encode
generation (crf=18 default), and proxy fingerprints trust size+mtime
unless ``content_hash=True``. Stdlib + ffmpeg/ffprobe + numpy/Pillow
(frame effects); numpy/Pillow are only needed when effects/compositor run.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

try:  # package import (contrib.ashen_easy.wave16_a18_vse)
    from .timeline import Strip, Timeline, TimelineError, Transition
    from .video_render import probe_video, render_timeline_video
except ImportError:  # flat import (proof scripts put this dir on sys.path)
    from timeline import Strip, Timeline, TimelineError, Transition  # type: ignore
    from video_render import probe_video, render_timeline_video  # type: ignore

__all__ = [
    "Wave16Error", "Wave16BudgetError",
    "ProxySpec", "build_proxies", "proxy_timeline", "resolve_proxy",
    "proxy_status", "cleanup_proxies", "estimate_proxy_bytes",
    "EffectStrip", "EFFECT_KINDS", "effect_from_transition",
    "effects_from_timeline", "apply_effect", "easing", "speed_warp",
    "render_compose", "render_preview", "describe", "cheat_sheet",
    "MANIFEST_NAME",
]

PathLike = Union[str, os.PathLike]
MANIFEST_NAME = "wave16_a18_proxy_manifest.json"
EFFECT_KINDS = ("glow", "transform", "speed", "color", "blur", "text")
_EASINGS = ("linear", "smoothstep", "ease_in", "ease_out")
_ENVELOPES = ("transition", "hold", "in_out")
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
)


class Wave16Error(TimelineError):
    """Proxy/effect/compose mistake, with the fix in the message."""


class Wave16BudgetError(Wave16Error):
    """A wall-time / RSS / byte budget was exceeded (measured, not guessed)."""


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise Wave16Error("ffmpeg not found on PATH; install it (e.g. "
                          "`apt install ffmpeg`) -- proxies and compose "
                          "render through ffmpeg.")
    return path


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise Wave16Error(f"ffmpeg failed ({proc.returncode}): "
                          f"{' '.join(cmd[:3])} ...\n{tail}")
    return proc.stderr


def _rss_mb() -> dict[str, float]:
    """Peak RSS so far: this process and its largest waited-for child."""
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"self": round(self_kb / 1024, 1),
            "children": round(child_kb / 1024, 1)}


def _num(value: Any, what: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(float(value)):
        raise Wave16Error(f"{what} must be a finite number, got {value!r}.")
    out = float(value)
    if not lo <= out <= hi:
        raise Wave16Error(f"{what} must be {lo}..{hi}, got {out:g}.")
    return out


# --------------------------------------------------------------------------
# 1. Proxies
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ProxySpec:
    """How to build proxies. ``percent`` 25/50/75/100 are Blender's sizes;
    any 5..100 works. ``all_intra`` = every frame a keyframe (scrubbing),
    bigger files. Proxies never carry audio (Blender proxies don't)."""

    percent: float = 50.0
    crf: int = 23
    preset: str = "veryfast"
    all_intra: bool = False
    content_hash: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "percent",
                           _num(self.percent, "proxy percent", 5, 100))
        if isinstance(self.crf, bool) or not isinstance(self.crf, int) \
                or not 0 <= self.crf <= 51:
            raise Wave16Error(f"proxy crf must be an int 0..51, "
                              f"got {self.crf!r}.")
        if self.preset not in ("ultrafast", "superfast", "veryfast",
                               "faster", "fast", "medium", "slow"):
            raise Wave16Error(f"proxy preset {self.preset!r} is not an "
                              "x264 preset (veryfast is a good default).")

    def dims(self, width: int, height: int) -> tuple[int, int]:
        """Even proxy dimensions for a source frame (yuv420p-safe)."""
        w = max(16, int(round(width * self.percent / 100)) // 2 * 2)
        h = max(16, int(round(height * self.percent / 100)) // 2 * 2)
        return w, h

    def to_dict(self) -> dict[str, Any]:
        return {"percent": self.percent, "crf": self.crf,
                "preset": self.preset, "all_intra": self.all_intra,
                "content_hash": self.content_hash}


def estimate_proxy_bytes(source_bytes: int, percent: float,
                         crf: int = 23) -> int:
    """Rough pre-build size guess: pixels scale with percent^2, crf 23 is
    the reference (each +6 crf ~ halves bitrate). A guess, labelled one --
    the manifest reports measured bytes after building."""
    scale = (percent / 100.0) ** 2 * 2 ** ((23 - crf) / 6.0)
    return max(1, int(source_bytes * scale))


def _fingerprint(path: Path, spec: ProxySpec) -> str:
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|"
             f"{spec.percent}|{spec.crf}|{spec.all_intra}".encode())
    if spec.content_hash:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def _proxy_sources(source: Any) -> list[dict[str, Any]]:
    """Normalise Timeline | [paths] | path -> [{strip, kind, source}]."""
    if isinstance(source, Timeline):
        seen: dict[str, dict[str, Any]] = {}
        for s in source.strips:
            if s.kind in ("movie", "scene", "image") and s.source:
                key = str(Path(s.source).resolve())
                seen.setdefault(key, {"strip": s.name, "kind": s.kind,
                                      "source": s.source})
        return list(seen.values())
    if isinstance(source, (str, os.PathLike)):
        source = [source]
    out = []
    for p in source:
        p = Path(p)
        kind = "image" if p.suffix.lower() in (
            ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff") \
            else "movie"
        out.append({"strip": p.stem, "kind": kind, "source": str(p)})
    return out


def _load_manifest(proxy_dir: Path) -> dict[str, Any]:
    path = proxy_dir / MANIFEST_NAME
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), list):
                return data
        except (ValueError, OSError):
            pass  # corrupt manifest: rebuild from scratch, never crash
    return {"entries": []}


def build_proxies(source: Any, proxy_dir: PathLike, *,
                  percent: float = 50.0, spec: Optional[ProxySpec] = None,
                  force: bool = False,
                  max_total_bytes: Optional[int] = None,
                  strict_budget: bool = False) -> dict[str, Any]:
    """Build (or reuse cached) proxies for every movie/image source in a
    Timeline (or a list of paths). Returns the manifest dict, also written
    to ``<proxy_dir>/wave16_a18_proxy_manifest.json``.

    Cache hit = same fingerprint (source size+mtime+spec) and the proxy
    file still probes at the expected dimensions. A changed source is
    ``stale`` and rebuilt. ``max_total_bytes`` is reported against measured
    totals; with ``strict_budget=True`` exceeding it raises
    :class:`Wave16BudgetError` after the manifest is written."""
    spec = spec or ProxySpec(percent=percent)
    proxy_dir = Path(proxy_dir)
    proxy_dir.mkdir(parents=True, exist_ok=True)
    old = {e.get("source_resolved"): e
           for e in _load_manifest(proxy_dir)["entries"]}
    t0 = time.monotonic()
    entries: list[dict[str, Any]] = []
    for item in _proxy_sources(source):
        src = Path(item["source"])
        if not src.is_file():
            raise Wave16Error(
                f"Proxy source for strip {item['strip']!r} is not a file: "
                f"{src}. Fix the strip source or drop it from the timeline.")
        info = probe_video(src)
        sw, sh = info["width"], info["height"]
        if not sw or not sh:
            raise Wave16Error(f"ffprobe found no picture in {src}; "
                              "proxies need a movie/image source.")
        pw, ph = spec.dims(sw, sh)
        fp = _fingerprint(src, spec)
        is_image = item["kind"] == "image"
        ext = ".png" if is_image else ".mp4"
        proxy = proxy_dir / f"{src.stem}.proxy{int(spec.percent)}{ext}"
        prev = old.get(str(src.resolve()))
        status = "built"
        if not force and prev and prev.get("fingerprint") == fp \
                and proxy.is_file():
            pinfo = probe_video(proxy)
            if (pinfo["width"], pinfo["height"]) == (pw, ph):
                status = "cached"
        elif prev and prev.get("fingerprint") != fp and proxy.is_file():
            status = "rebuilt_stale"
        if status != "cached":
            if is_image:
                cmd = [_ffmpeg(), "-hide_banner", "-y", "-i", str(src),
                       "-vf", f"scale={pw}:{ph}:flags=bilinear",
                       "-frames:v", "1", str(proxy)]
            else:
                cmd = [_ffmpeg(), "-hide_banner", "-y", "-i", str(src),
                       "-vf", f"scale={pw}:{ph}:flags=bilinear",
                       "-an", "-c:v", "libx264", "-preset", spec.preset,
                       "-crf", str(spec.crf),
                       "-g", "1" if spec.all_intra else "12",
                       "-pix_fmt", "yuv420p", str(proxy)]
            _run(cmd)
        pinfo = probe_video(proxy)
        entries.append({
            "strip": item["strip"], "kind": item["kind"],
            "source": str(src), "source_resolved": str(src.resolve()),
            "proxy": str(proxy), "status": status, "fingerprint": fp,
            "source_bytes": src.stat().st_size,
            "proxy_bytes": proxy.stat().st_size,
            "source_width": sw, "source_height": sh,
            "proxy_width": pinfo["width"], "proxy_height": pinfo["height"],
            "fps": info["fps"], "duration_s": info["duration_s"],
            "frames": info["frames"],
            "estimated_bytes": estimate_proxy_bytes(
                src.stat().st_size, spec.percent, spec.crf),
        })
    totals = {
        "sources": len(entries),
        "built": sum(1 for e in entries if e["status"] != "cached"),
        "cached": sum(1 for e in entries if e["status"] == "cached"),
        "source_bytes": sum(e["source_bytes"] for e in entries),
        "proxy_bytes": sum(e["proxy_bytes"] for e in entries),
    }
    totals["byte_ratio"] = (round(totals["proxy_bytes"]
                                  / totals["source_bytes"], 4)
                            if totals["source_bytes"] else None)
    totals["pixel_ratio"] = round((spec.percent / 100) ** 2, 4)
    over = (max_total_bytes is not None
            and totals["proxy_bytes"] > max_total_bytes)
    manifest = {
        "version": 1, "wave": "wave16_a18", "spec": spec.to_dict(),
        "proxy_dir": str(proxy_dir), "entries": entries, "totals": totals,
        "budget": {"max_total_bytes": max_total_bytes,
                   "within": not over},
        "wall_s": round(time.monotonic() - t0, 3),
        "peak_rss_mb": _rss_mb(),
    }
    (proxy_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if over and strict_budget:
        raise Wave16BudgetError(
            f"Proxies total {totals['proxy_bytes']} bytes, over the "
            f"{max_total_bytes}-byte budget (manifest written to "
            f"{proxy_dir / MANIFEST_NAME}). Lower percent, raise crf, or "
            "cleanup_proxies() the ones you don't need.")
    return manifest


def resolve_proxy(manifest: Mapping[str, Any], source: PathLike
                  ) -> Optional[str]:
    """Proxy path for a source path in a manifest, or None."""
    key = str(Path(source).resolve())
    for e in manifest.get("entries", []):
        if e.get("source_resolved") == key:
            return e["proxy"]
    return None


def proxy_status(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per-entry freshness right now: fresh | stale | missing_proxy |
    missing_source. Recomputes fingerprints from the manifest's spec."""
    spec = ProxySpec(**{k: v for k, v in manifest.get("spec", {}).items()
                        if k in ProxySpec.__dataclass_fields__})
    out = []
    for e in manifest.get("entries", []):
        src, proxy = Path(e["source"]), Path(e["proxy"])
        if not src.is_file():
            state = "missing_source"
        elif not proxy.is_file():
            state = "missing_proxy"
        elif _fingerprint(src, spec) != e["fingerprint"]:
            state = "stale"
        else:
            state = "fresh"
        out.append({"strip": e["strip"], "source": e["source"],
                    "proxy": e["proxy"], "state": state})
    return out


def cleanup_proxies(manifest: Mapping[str, Any], *, dry_run: bool = False
                    ) -> dict[str, Any]:
    """Delete proxy files (+ manifest). ``dry_run`` only measures."""
    freed, removed = 0, []
    for e in manifest.get("entries", []):
        p = Path(e["proxy"])
        if p.is_file():
            freed += p.stat().st_size
            removed.append(str(p))
            if not dry_run:
                p.unlink()
    mpath = Path(manifest.get("proxy_dir", ".")) / MANIFEST_NAME
    if mpath.is_file() and not dry_run:
        mpath.unlink()
    return {"removed": removed, "bytes_freed": freed, "dry_run": dry_run}


def proxy_timeline(tl: Timeline, manifest: Mapping[str, Any], *,
                   missing: str = "keep") -> Timeline:
    """Clone ``tl`` with movie/image/scene sources swapped for proxies.
    The original is untouched. ``missing='error'`` raises listing picture
    strips with no proxy; ``'keep'`` leaves them at full resolution."""
    if missing not in ("keep", "error"):
        raise Wave16Error("missing must be 'keep' or 'error'.")
    clone = Timeline.from_dict(tl.to_dict())
    swapped, unproxied = [], []
    new_strips = []
    for s in clone.strips:
        proxy = (resolve_proxy(manifest, s.source)
                 if s.kind in ("movie", "scene", "image") and s.source
                 else None)
        if proxy:
            meta = dict(s.meta)
            meta["wave16_a18_proxy"] = {"full_source": s.source,
                                        "proxy": proxy}
            new_strips.append(replace(s, source=proxy, meta=meta))
            swapped.append(s.name)
        else:
            if s.kind in ("movie", "scene", "image"):
                unproxied.append(s.name)
            new_strips.append(s)
    if missing == "error" and unproxied:
        raise Wave16Error(
            f"No proxy for picture strips {unproxied}; run build_proxies() "
            "on this timeline first, or missing='keep'.")
    clone.strips = new_strips
    clone._wave16_a18_swapped = swapped  # type: ignore[attr-defined]
    return clone


# --------------------------------------------------------------------------
# 2. Effect strips
# --------------------------------------------------------------------------
_EFFECT_PARAMS: dict[str, dict[str, tuple[float, float, float]]] = {
    # kind -> param -> (default, lo, hi); values are the PEAK (envelope=1)
    "glow": {"threshold": (0.55, 0.0, 1.0), "radius": (18.0, 1.0, 64.0),
             "strength": (0.9, 0.0, 2.0)},
    "blur": {"sigma": (14.0, 0.0, 32.0)},
    "color": {"brightness": (0.08, -1.0, 1.0), "contrast": (1.25, 0.0, 3.0),
              "saturation": (1.6, 0.0, 3.0), "hue_deg": (25.0, -180.0, 180.0)},
    "transform": {"scale_peak": (1.18, 0.1, 4.0),
                  "offset_x": (0.0, -4096.0, 4096.0),
                  "offset_y": (0.0, -4096.0, 4096.0),
                  "rotation_deg": (0.0, -180.0, 180.0)},
    "speed": {"speed_from": (0.35, 0.1, 8.0), "speed_to": (1.8, 0.1, 8.0)},
    "text": {"size": (54.0, 8.0, 400.0), "y_frac": (0.82, 0.0, 1.0),
             "slide_px": (60.0, 0.0, 4096.0)},
}


@dataclass(frozen=True)
class EffectStrip:
    """One executed effect strip over ``[start_frame, +duration_frames)``.

    ``envelope='transition'``: strength ``sin(pi*p)`` (peak mid-window).
    ``'hold'``: full strength throughout. ``'in_out'``: ramp up first
    quarter, hold, ramp down last quarter. ``text`` params also accept
    ``text=`` (the string) and ``color='#RRGGBB'`` via ``params``.
    """

    kind: str
    start_frame: int
    duration_frames: int
    params: Mapping[str, Any] = field(default_factory=dict)
    easing_name: str = "smoothstep"
    envelope: str = "transition"
    name: Optional[str] = None

    def __post_init__(self) -> None:
        kind = str(self.kind).strip().lower().replace("-", "_")
        if kind not in EFFECT_KINDS:
            raise Wave16Error(
                f"Unknown effect kind {self.kind!r}; executed effect "
                f"strips: {', '.join(EFFECT_KINDS)} (crossfade/gamma_cross/"
                "wipe already execute in video_render).")
        object.__setattr__(self, "kind", kind)
        for label, v, lo in (("start_frame", self.start_frame, 0),
                             ("duration_frames", self.duration_frames, 1)):
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise Wave16Error(f"effect {label} must be an int >= {lo}, "
                                  f"got {v!r}.")
        if self.easing_name not in _EASINGS:
            raise Wave16Error(f"easing must be one of {_EASINGS}, "
                              f"got {self.easing_name!r}.")
        if self.envelope not in _ENVELOPES:
            raise Wave16Error(f"envelope must be one of {_ENVELOPES}, "
                              f"got {self.envelope!r}.")
        params = dict(self.params)
        allowed = set(_EFFECT_PARAMS[kind]) | (
            {"text", "color"} if kind == "text" else set())
        unknown = set(params) - allowed
        if unknown:
            raise Wave16Error(
                f"{kind} effect got unknown params {sorted(unknown)}; "
                f"allowed: {sorted(allowed)}.")
        for key, (default, lo, hi) in _EFFECT_PARAMS[kind].items():
            params[key] = _num(params.get(key, default),
                               f"{kind} {key}", lo, hi)
        if kind == "text":
            params["text"] = str(params.get("text") or "Title")
            color = str(params.get("color") or "#FFFFFF")
            if len(color) != 7 or not color.startswith("#"):
                raise Wave16Error("text color must be '#RRGGBB', "
                                  f"got {color!r}.")
            try:
                int(color[1:], 16)
            except ValueError:
                raise Wave16Error("text color must be '#RRGGBB', "
                                  f"got {color!r}.") from None
            params["color"] = color
        object.__setattr__(self, "params", params)
        if self.name is None:
            object.__setattr__(
                self, "name",
                f"{kind}@{self.start_frame}+{self.duration_frames}f")

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.duration_frames

    def covers(self, frame: int) -> bool:
        return self.start_frame <= frame < self.end_frame

    def progress(self, frame: int) -> float:
        """Eased 0..1 progress at a timeline frame (clamped)."""
        if self.duration_frames == 1:
            raw = 0.5
        else:
            raw = (frame - self.start_frame) / (self.duration_frames - 1)
        return easing(min(1.0, max(0.0, raw)), self.easing_name)

    def strength(self, frame: int) -> float:
        """Envelope strength 0..1 at a timeline frame."""
        if not self.covers(frame):
            return 0.0
        p = self.progress(frame)
        if self.envelope == "hold":
            return 1.0
        if self.envelope == "in_out":
            return min(1.0, p / 0.25, (1.0 - p) / 0.25) if 0 < p < 1 else 0.0
        return math.sin(math.pi * p)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind,
                "start_frame": self.start_frame,
                "duration_frames": self.duration_frames,
                "end_frame": self.end_frame, "params": dict(self.params),
                "easing": self.easing_name, "envelope": self.envelope}


def easing(p: float, name: str = "smoothstep") -> float:
    p = min(1.0, max(0.0, float(p)))
    if name == "linear":
        return p
    if name == "smoothstep":
        return p * p * (3 - 2 * p)
    if name == "ease_in":
        return p * p
    if name == "ease_out":
        return 1 - (1 - p) ** 2
    raise Wave16Error(f"Unknown easing {name!r}; use one of {_EASINGS}.")


def speed_warp(p: float, speed_from: float, speed_to: float) -> float:
    """Warped progress for a speed-ramp window: playback speed lerps
    ``speed_from -> speed_to`` across the window, integrated and
    normalised so q(0)=0 and q(1)=1 (frame count is preserved)."""
    a, b = float(speed_from), float(speed_to)
    if a <= 0 or b <= 0:
        raise Wave16Error("speed_from/speed_to must be > 0.")
    p = min(1.0, max(0.0, float(p)))
    return min(1.0, max(0.0,
                        (a * p + (b - a) * p * p / 2.0) / ((a + b) / 2.0)))


def effect_from_transition(tl: Timeline, t: Transition) -> EffectStrip:
    """The EffectStrip for an effect-kind Transition: window = the strips'
    overlap start + transition length; params from ``t.meta``."""
    if t.kind not in EFFECT_KINDS:
        raise Wave16Error(f"Transition {t.name!r} kind {t.kind!r} is not "
                          f"an effect strip ({', '.join(EFFECT_KINDS)}); "
                          "crossfade/gamma_cross/wipe execute in "
                          "video_render already.")
    a, b = tl.strip(t.strip_a), tl.strip(t.strip_b)
    start = max(a.frame_start, b.frame_start)
    if start + t.duration_frames > min(a.end_frame, b.end_frame):
        raise Wave16Error(
            f"Transition {t.name!r} ({t.duration_frames}f) exceeds the "
            f"overlap of {a.name!r}/{b.name!r}; shorten it or overlap the "
            "strips more.")
    params = {k: v for k, v in dict(t.meta).items()
              if k not in ("easing", "envelope")}
    return EffectStrip(kind=t.kind, start_frame=start,
                       duration_frames=t.duration_frames, params=params,
                       easing_name=str(t.meta.get("easing", "smoothstep")),
                       envelope=str(t.meta.get("envelope", "transition")),
                       name=t.name)


def effects_from_timeline(tl: Timeline) -> list[EffectStrip]:
    return [effect_from_transition(tl, t) for t in tl.transitions
            if t.kind in EFFECT_KINDS]


def _pil():
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont
    except ImportError:
        raise Wave16Error("Effect strips need Pillow (pip install "
                          "Pillow); proxies/direct renders do not.") from None
    return Image, ImageDraw, ImageFilter, ImageFont


def _np():
    try:
        import numpy as np
    except ImportError:
        raise Wave16Error("Effect strips need numpy (pip install numpy); "
                          "proxies/direct renders do not.") from None
    return np


def apply_effect(frame: Any, effect: EffectStrip, timeline_frame: int):
    """Apply one effect to one uint8 HxWx3 frame at a timeline frame.
    ``speed`` is a window remap, not a per-frame filter: it returns the
    frame unchanged here and is executed by render_compose's frame
    buffer (see speed_warp)."""
    np = _np()
    strength = effect.strength(timeline_frame)
    if strength <= 0.001 or effect.kind == "speed":
        return frame
    p = effect.params
    img = np.asarray(frame)
    if effect.kind == "blur":
        Image, _, ImageFilter, _ = _pil()
        radius = p["sigma"] * strength
        if radius < 0.1:
            return frame
        return np.asarray(Image.fromarray(img).filter(
            ImageFilter.GaussianBlur(radius)))
    if effect.kind == "glow":
        Image, _, ImageFilter, _ = _pil()
        f = img.astype(np.float32) / 255.0
        bright = np.clip((f - p["threshold"])
                         / max(1e-6, 1.0 - p["threshold"]), 0, 1) * f
        small = Image.fromarray((bright * 255).astype(np.uint8))
        w, h = small.size
        glow = small.resize((max(8, w // 4), max(8, h // 4)),
                            Image.BILINEAR).filter(
            ImageFilter.GaussianBlur(max(1.0, p["radius"] / 4 * strength)))
        glow = np.asarray(glow.resize((w, h), Image.BILINEAR),
                          dtype=np.float32) / 255.0
        amount = p["strength"] * strength
        out = 1.0 - (1.0 - f) * (1.0 - np.clip(glow * amount, 0, 1))
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)
    if effect.kind == "color":
        f = img.astype(np.float32) / 255.0
        bright = p["brightness"] * strength
        contrast = 1.0 + (p["contrast"] - 1.0) * strength
        sat = 1.0 + (p["saturation"] - 1.0) * strength
        f = (f - 0.5) * contrast + 0.5 + bright
        luma = (0.2126 * f[..., 0] + 0.7152 * f[..., 1]
                + 0.0722 * f[..., 2])[..., None]
        f = luma + (f - luma) * sat
        hue = math.radians(p["hue_deg"] * strength)
        if abs(hue) > 1e-4:  # standard hue-rotation matrix
            c, s = math.cos(hue), math.sin(hue)
            m = np.array([
                [0.213 + c * 0.787 - s * 0.213,
                 0.715 - c * 0.715 - s * 0.715,
                 0.072 - c * 0.072 + s * 0.928],
                [0.213 - c * 0.213 + s * 0.143,
                 0.715 + c * 0.285 + s * 0.140,
                 0.072 - c * 0.072 - s * 0.283],
                [0.213 - c * 0.213 - s * 0.787,
                 0.715 - c * 0.715 + s * 0.715,
                 0.072 + c * 0.928 + s * 0.072]], dtype=np.float32)
            f = f @ m.T
        return (np.clip(f, 0, 1) * 255).astype(np.uint8)
    if effect.kind == "transform":
        Image, _, _, _ = _pil()
        scale = 1.0 + (p["scale_peak"] - 1.0) * strength
        rot = p["rotation_deg"] * strength
        ox, oy = p["offset_x"] * strength, p["offset_y"] * strength
        if abs(scale - 1) < 1e-3 and abs(rot) < 0.01 \
                and abs(ox) < 0.5 and abs(oy) < 0.5:
            return frame
        pil = Image.fromarray(img)
        w, h = pil.size
        if rot:
            pil = pil.rotate(-rot, resample=Image.BICUBIC, expand=False,
                             fillcolor=(0, 0, 0))
        nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
        scaled = pil.resize((nw, nh), Image.BICUBIC)
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        canvas.paste(scaled, (int(round((w - nw) / 2 + ox)),
                              int(round((h - nh) / 2 + oy))))
        return np.asarray(canvas)
    if effect.kind == "text":
        Image, ImageDraw, _, ImageFont = _pil()
        pil = Image.fromarray(img).convert("RGBA")
        overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font_path = next((f for f in _FONT_CANDIDATES
                          if Path(f).is_file()), None)
        size = int(p["size"])
        font = (ImageFont.truetype(font_path, size) if font_path
                else ImageFont.load_default())
        text = p["text"]
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        prog = effect.progress(timeline_frame)
        x = (pil.size[0] - tw) / 2 - p["slide_px"] * (1.0 - prog)
        y = pil.size[1] * p["y_frac"] - th / 2
        rgb = tuple(int(p["color"][i:i + 2], 16) for i in (1, 3, 5))
        alpha = int(255 * strength)
        draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0, alpha))
        draw.text((x, y), text, font=font, fill=(*rgb, alpha))
        return np.asarray(Image.alpha_composite(pil, overlay).convert("RGB"))
    return frame


# --------------------------------------------------------------------------
# 3. Timeline + compositor + audio compose
# --------------------------------------------------------------------------
def _check_budget(t0: float, budget_seconds: Optional[float],
                  budget_rss_mb: Optional[float], stage: str) -> None:
    if budget_seconds is not None:
        elapsed = time.monotonic() - t0
        if elapsed > budget_seconds:
            raise Wave16BudgetError(
                f"Compose exceeded its {budget_seconds:g}s wall budget at "
                f"{stage} ({elapsed:.2f}s elapsed, measured). Raise "
                "budget_seconds, use proxies / a lower canvas, or fewer "
                "compositor nodes.")
    if budget_rss_mb is not None:
        rss = _rss_mb()
        peak = max(rss["self"], rss["children"])
        if peak > budget_rss_mb:
            raise Wave16BudgetError(
                f"Compose peak RSS {peak:.0f}MB exceeded its "
                f"{budget_rss_mb:g}MB budget at {stage} (self "
                f"{rss['self']:.0f}MB, children {rss['children']:.0f}MB, "
                "measured ru_maxrss). Lower the canvas or raise "
                "budget_rss_mb.")


def render_compose(tl: Timeline, out: PathLike, *,
                   proxy_manifest: Optional[Mapping[str, Any]] = None,
                   proxy_dir: Optional[PathLike] = None,
                   proxy_percent: float = 50.0,
                   effects: Union[str, Sequence[EffectStrip], None] = "auto",
                   compositor_nodes: Any = None,
                   audio: bool = True,
                   width: Optional[int] = None,
                   height: Optional[int] = None,
                   crf: int = 18, preset: str = "veryfast",
                   budget_seconds: Optional[float] = None,
                   budget_rss_mb: Optional[float] = None,
                   max_speed_buffer_mb: float = 256.0) -> dict[str, Any]:
    """Execute timeline + effect strips + compositor chain + audio.

    ``effects='auto'`` (default) executes the timeline's effect-kind
    transitions; pass a list of :class:`EffectStrip` to use those instead,
    or ``[]`` for none (effect transitions then render as plain
    crossfades, reported). ``proxy_manifest`` / ``proxy_dir`` render the
    picture from proxies, upscaled to the canvas. ``compositor_nodes`` is
    anything ``compositor.comp()`` accepts (node objects, dict specs, a
    preset name). Budgets are enforced during the render; exceeding one
    raises :class:`Wave16BudgetError` and removes the partial output."""
    t0 = time.monotonic()
    out_p = Path(out)
    if out_p.suffix.lower() not in (".mp4", ".mov", ".mkv"):
        raise Wave16Error(f"render_compose wants .mp4/.mov/.mkv, got "
                          f"{out_p.suffix!r} (audio copy-through needs a "
                          "container that carries AAC).")
    tl.check()
    _check_budget(t0, budget_seconds, budget_rss_mb, "preflight")

    if effects == "auto":
        effect_list = effects_from_timeline(tl)
    elif effects is None:
        effect_list = []
    else:
        effect_list = list(effects)  # type: ignore[arg-type]
    for e in effect_list:
        if not isinstance(e, EffectStrip):
            raise Wave16Error(f"effects must be EffectStrip objects, got "
                              f"{e!r}; build them or use effects='auto'.")
        if e.end_frame > tl.duration_frames:
            raise Wave16Error(
                f"Effect {e.name!r} ends at frame {e.end_frame}, past the "
                f"timeline ({tl.duration_frames} frames); shorten it.")
    speed_windows = [e for e in effect_list if e.kind == "speed"]
    for i, a in enumerate(speed_windows):
        for b in speed_windows[i + 1:]:
            if a.start_frame < b.end_frame and b.start_frame < a.end_frame:
                raise Wave16Error(
                    f"Speed effects {a.name!r} and {b.name!r} overlap; "
                    "frame remaps cannot nest -- merge them into one.")

    manifest = proxy_manifest
    if manifest is None and proxy_dir is not None:
        manifest = build_proxies(tl, proxy_dir, percent=proxy_percent)
    work = proxy_timeline(tl, manifest) if manifest else \
        Timeline.from_dict(tl.to_dict())
    swapped = getattr(work, "_wave16_a18_swapped", [])
    replaced = []
    new_transitions = []
    for t in work.transitions:
        if t.kind in EFFECT_KINDS:
            replaced.append(t.name)
            new_transitions.append(replace(t, kind="crossfade",
                                           name=f"crossfade:{t.strip_a}"
                                                f"->{t.strip_b}"))
        else:
            new_transitions.append(t)
    work.transitions = new_transitions

    canvas_w = width or tl.width or 1280
    canvas_h = height or tl.height or 720
    frame_bytes = canvas_w * canvas_h * 3
    for e in speed_windows:
        need_mb = e.duration_frames * frame_bytes / 1e6
        if need_mb > max_speed_buffer_mb:
            raise Wave16Error(
                f"Speed effect {e.name!r} buffers {e.duration_frames} "
                f"frames at {canvas_w}x{canvas_h} = {need_mb:.0f}MB, over "
                f"max_speed_buffer_mb={max_speed_buffer_mb:g}. Shorten "
                "the window, lower the canvas, or raise the cap.")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not effect_list and not compositor_nodes:
        report = render_timeline_video(
            work, out_p, width=width, height=height, audio=audio,
            crf=crf, preset=preset)
        report.update({
            "mode": "direct", "effects": [], "compositor": None,
            "proxy": _proxy_report(manifest, swapped),
            "transitions_replaced_with_crossfade": replaced,
            "frames_written": report.get("frames"),
            "wall_s": round(time.monotonic() - t0, 3),
            "peak_rss_mb": _rss_mb(),
            "budget": {"seconds": budget_seconds, "rss_mb": budget_rss_mb,
                       "within": True}})
        _check_budget(t0, budget_seconds, budget_rss_mb, "direct render")
        return report

    np = _np()
    comp_fn = None
    node_desc: Any = None
    if compositor_nodes:
        try:
            from .compositor import comp as comp_fn  # type: ignore
        except ImportError:
            from compositor import comp as comp_fn  # type: ignore
        node_desc = (compositor_nodes if isinstance(
            compositor_nodes, (str, list)) else
            [getattr(n, "type_name", type(n).__name__)
             for n in (compositor_nodes
                       if isinstance(compositor_nodes, (list, tuple))
                       else [compositor_nodes])])

    fd, base_name = tempfile.mkstemp(suffix=".mp4", prefix="wave16_a18_")
    os.close(fd)
    base_path = Path(base_name)
    applied = {e.name: 0 for e in effect_list}
    comp_frames = 0
    frames_read = frames_written = 0
    try:
        base_report = render_timeline_video(
            work, base_path, width=width, height=height, audio=audio,
            crf=min(crf, 16), preset=preset)
        _check_budget(t0, budget_seconds, budget_rss_mb, "base render")
        w, h = base_report["width"], base_report["height"]
        fps = base_report["fps"] or tl.fps
        frame_bytes = w * h * 3
        has_audio = bool(base_report.get("has_audio"))

        decoder = subprocess.Popen(
            [_ffmpeg(), "-v", "error", "-i", str(base_path),
             "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        enc_cmd = [_ffmpeg(), "-hide_banner", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
                   "-i", str(base_path),
                   "-map", "0:v"]
        if has_audio:
            enc_cmd += ["-map", "1:a", "-c:a", "copy"]
        enc_cmd += ["-map_metadata", "1", "-map_chapters", "1",
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                    "-pix_fmt", "yuv420p", "-r", f"{fps:g}",
                    "-movflags", "+faststart", str(out_p)]
        encoder = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        assert decoder.stdout and encoder.stdin

        def emit(frame: Any, out_index: int) -> None:
            nonlocal comp_frames, frames_written
            for e in effect_list:
                if e.kind != "speed" and e.covers(out_index) \
                        and e.strength(out_index) > 0.001:
                    frame = apply_effect(frame, e, out_index)
                    applied[e.name] += 1
            if comp_fn is not None:
                graded = comp_fn(np.ascontiguousarray(frame),
                                 compositor_nodes)
                graded = np.asarray(graded)
                if graded.dtype != np.uint8:
                    graded = (np.clip(graded, 0, 1) * 255).astype(np.uint8)
                frame = graded[..., :3]
                comp_frames += 1
            encoder.stdin.write(
                np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            frames_written += 1
            if frames_written % 8 == 0:
                _check_budget(t0, budget_seconds, budget_rss_mb,
                              f"frame {frames_written}")

        # Stream, buffering only inside speed windows (frame remap).
        buffer: list[Any] = []
        buffer_effect: Optional[EffectStrip] = None
        try:
            while True:
                raw = decoder.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                idx = frames_read
                frames_read += 1
                active = next((e for e in speed_windows
                               if e.covers(idx)), None)
                if active is not None:
                    if buffer_effect is not active:
                        buffer, buffer_effect = [], active
                    buffer.append(frame.copy())
                    if idx == active.end_frame - 1:
                        n = len(buffer)
                        for j in range(n):
                            q = speed_warp(
                                j / max(1, n - 1),
                                active.params["speed_from"],
                                active.params["speed_to"])
                            src_idx = min(n - 1, int(round(q * (n - 1))))
                            emit(buffer[src_idx], active.start_frame + j)
                        applied[active.name] += n
                        buffer, buffer_effect = [], None
                else:
                    if buffer:  # window cut short by stream end: flush raw
                        for j, bf in enumerate(buffer):
                            emit(bf, buffer_effect.start_frame + j)  # type: ignore[union-attr]
                        buffer, buffer_effect = [], None
                    emit(frame, idx)
            if buffer:
                for j, bf in enumerate(buffer):
                    emit(bf, buffer_effect.start_frame + j)  # type: ignore[union-attr]
        except BaseException:
            decoder.kill()
            encoder.kill()
            out_p.unlink(missing_ok=True)
            raise
        decoder.stdout.close()
        enc_err = encoder.communicate()[1].decode(errors="replace")
        dec_err = decoder.stderr.read().decode(errors="replace") \
            if decoder.stderr else ""
        decoder.wait()
        for pipe in (decoder.stderr, encoder.stdout, encoder.stderr):
            if pipe:
                pipe.close()
        if encoder.returncode != 0 or frames_written == 0:
            out_p.unlink(missing_ok=True)
            raise Wave16Error(
                f"Compose encode failed ({encoder.returncode}); "
                f"frames_written={frames_written}. "
                f"{enc_err.strip().splitlines()[-3:] if enc_err else dec_err}")
    finally:
        base_path.unlink(missing_ok=True)

    _check_budget(t0, budget_seconds, budget_rss_mb, "final probe")
    report = probe_video(out_p)
    report.update({
        "out": str(out_p), "mode": "compose",
        "effects": [{**e.to_dict(), "frames_applied": applied[e.name]}
                    for e in effect_list],
        "compositor": ({"nodes": node_desc, "frames_applied": comp_frames}
                       if comp_fn is not None else None),
        "proxy": _proxy_report(manifest, swapped),
        "transitions_replaced_with_crossfade": replaced,
        "base": {"bytes": base_report["bytes"],
                 "audio": base_report.get("audio"),
                 "chapters": base_report.get("chapters")},
        "frames_read": frames_read, "frames_written": frames_written,
        "requested": {"width": canvas_w, "height": canvas_h, "fps": tl.fps,
                      "duration_s": tl.duration_seconds,
                      "frames": tl.duration_frames},
        "wall_s": round(time.monotonic() - t0, 3),
        "peak_rss_mb": _rss_mb(),
        "budget": {"seconds": budget_seconds, "rss_mb": budget_rss_mb,
                   "within": True},
    })
    return report


def _proxy_report(manifest: Optional[Mapping[str, Any]],
                  swapped: Sequence[str]) -> Optional[dict[str, Any]]:
    if not manifest:
        return None
    return {"used": bool(swapped), "strips_swapped": list(swapped),
            "spec": manifest.get("spec"),
            "totals": manifest.get("totals")}


def render_preview(tl: Timeline, out: PathLike, *,
                   proxy_dir: PathLike, percent: float = 50.0,
                   effects: Union[str, Sequence[EffectStrip], None] = "auto",
                   audio: bool = True, crf: int = 20,
                   budget_seconds: Optional[float] = None
                   ) -> dict[str, Any]:
    """The proxy workflow end to end: build/reuse proxies, render the edit
    at proxy resolution from them (effects included, no compositor grade).
    Returns the compose report with the proxy manifest attached."""
    manifest = build_proxies(tl, proxy_dir, percent=percent)
    w = max(16, int(round((tl.width or 1280) * percent / 100)) // 2 * 2)
    h = max(16, int(round((tl.height or 720) * percent / 100)) // 2 * 2)
    report = render_compose(tl, out, proxy_manifest=manifest,
                            effects=effects, audio=audio, width=w, height=h,
                            crf=crf, budget_seconds=budget_seconds)
    report["preview"] = {"percent": percent, "width": w, "height": h}
    report["proxy_manifest"] = manifest
    return report


def describe() -> dict[str, Any]:
    return {
        "proxies": "build_proxies(tl, dir, percent=25|50|75|100) -> "
                   "manifest; proxy_timeline(tl, manifest); "
                   "render_preview(tl, out, proxy_dir=...)",
        "effect_kinds": list(EFFECT_KINDS),
        "effect_params": {k: {p: v[0] for p, v in params.items()}
                          for k, params in _EFFECT_PARAMS.items()},
        "easings": list(_EASINGS), "envelopes": list(_ENVELOPES),
        "compose": "render_compose(tl, out, proxy_manifest=, "
                   "effects='auto', compositor_nodes=[...], audio=True, "
                   "budget_seconds=, budget_rss_mb=) -> measured report",
        "limits": "effects act on the composited a+b picture; one extra "
                  "encode generation; proxy fingerprint = size+mtime+spec "
                  "unless content_hash=True",
    }


def cheat_sheet() -> str:
    return (
        "manifest = build_proxies(tl, 'proxies/', percent=50)  # cached\n"
        "preview = render_preview(tl, 'prev.mp4', proxy_dir='proxies/')\n"
        "tl.transition('glow', seconds=0.5)  # + transform/speed/color/\n"
        "                                    #   blur/text effect strips\n"
        "report = render_compose(tl, 'edit.mp4', proxy_manifest=manifest,\n"
        "    compositor_nodes=[{'type': 'vignette', 'strength': 0.35}],\n"
        "    budget_seconds=300, budget_rss_mb=2048)\n"
        "EffectStrip('text', start_frame=24, duration_frames=48,\n"
        "            params={'text': 'Chapter 1'})\n"
        "proxy_status(manifest); cleanup_proxies(manifest, dry_run=True)")
