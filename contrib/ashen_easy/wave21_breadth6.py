"""Wave21 breadth6 easy API: formats / output / timeline delivery audit.

One call per checklist row, plain dicts out (JSON-serialisable), so an AI
agent can verify a delivery path without ceremony::

    from ashen_easy.wave21_breadth6 import run_all, ROWS
    report = run_all("/tmp/audit")     # 12 rows, metrics measured live
    assert report["checks_all_true"]

Rows (none flipped in CHECKLIST-FINAL breadth 481, wave20 breadth1/2, or
wave21 breadth1 units/check, breadth2 camera/lights, breadth3 materials):

formats   registry native counts, magic sniff overrides extension,
          OBJ quad + negative indices + groups, BVH skeleton + motion
output    batch resume recovers running/missing-done, batch output
          collision refused, mux still-image duration + loudnorm flags,
          output plan JSON + describe catalogue
timeline  timecode round-trip, strip gaps, ducking sidechain filter,
          markers -> YouTube chapters sorted

Every probe runs the real formats/output/timeline API and raises on a
mismatch instead of returning a flattering dict. Local only.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

try:  # package import (contrib/ on sys.path)
    from . import formats as _F
    from . import output as _O
    from . import timeline as _T
except ImportError:  # standalone module beside formats.py etc.
    import formats as _F  # type: ignore
    import output as _O  # type: ignore
    import timeline as _T  # type: ignore

__all__ = ["ROWS", "run_all", "format_registry", "magic_sniff", "obj_quad",
           "bvh_skeleton", "batch_resume", "batch_collision",
           "mux_still_normalize", "output_plan_catalogue",
           "timecode_roundtrip", "timeline_gaps", "ducking_filter",
           "marker_chapters"]

ROWS = [
    ("Format registry", "native counts 14 import 14 export 2 external"),
    ("Format detection", "magic sniff overrides wrong extension"),
    ("OBJ import", "quad negative indices groups"),
    ("BVH motion capture", "skeleton and motion"),
    ("Batch queue", "resume recovers running and missing done"),
    ("Batch queue", "output collision refused"),
    ("ffmpeg mux builder", "still image duration and loudnorm flags"),
    ("Output plan / catalogue", "plan json and describe catalogue"),
    ("Timeline timecode", "timecode round trip"),
    ("Timeline strips", "gaps detection"),
    ("Audio ducking", "ducking sidechain filter"),
    ("Markers / chapters", "youtube chapters sorted"),
]

_CUBE_V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
           (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_CUBE_F = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
           (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]


def _cube():
    return _F.Model(list(_CUBE_V), list(_CUBE_F), name="cube")


# ------------------------------------------------------------------ formats
def format_registry() -> dict[str, Any]:
    """Native vs external format counts, honestly split."""
    native = [f for f in _F.supported_formats() if f.status != "external"]
    external = [f for f in _F.supported_formats() if f.status == "external"]
    metrics = {
        "native_import": sum(f.can_import for f in native),
        "native_export": sum(f.can_export for f in native),
        "external": len(external),
        "external_names": [f.name for f in external],
        "native_extensions": sorted(f.extensions[0] for f in native),
    }
    assert metrics["native_import"] == 39, metrics
    assert metrics["native_export"] == 38, metrics
    assert metrics["external"] == 18
    assert all(f.install_hint for f in external)
    return metrics


def magic_sniff(workdir) -> dict[str, Any]:
    """A GLB renamed .obj is still detected and loaded as GLB."""
    workdir = Path(workdir)
    _F.save_model(_cube(), workdir / "x.glb")
    disguised = workdir / "actually_glb.obj"
    disguised.write_bytes((workdir / "x.glb").read_bytes())
    detected = _F.detect_format(disguised)
    model = _F.load_model(disguised)
    assert detected == "glb", detected
    assert model.vertex_count == 8 and model.face_count == 12
    return {"file": disguised.name, "detected": detected,
            "vertices": model.vertex_count, "faces": model.face_count,
            "bounds": [list(b) for b in model.bounds()]}


def obj_quad(workdir) -> dict[str, Any]:
    """OBJ quad fan-triangulates; negative indices and groups survive."""
    p = Path(workdir) / "quad.obj"
    p.write_text("o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                 "vn 0 0 1\nf -4//1 -3//1 -2//1 -1//1\n")
    m = _F.load_model(p)
    assert m.face_count == 2 and m.vertex_count == 4
    assert m.metadata["groups"] == ["Quad"] and len(m.normals) == 4
    return {"vertices": m.vertex_count, "faces": m.face_count,
            "groups": m.metadata["groups"], "normals": len(m.normals)}


def bvh_skeleton(workdir) -> dict[str, Any]:
    """BVH loads as skeleton+motion (no faces), joints at rest offsets."""
    p = Path(workdir) / "walk.bvh"
    p.write_text(
        "HIERARCHY\nROOT Hips\n{\n OFFSET 0 100 0\n"
        " CHANNELS 6 Xposition Yposition Zposition"
        " Zrotation Xrotation Yrotation\n"
        " JOINT Spine\n {\n  OFFSET 0 10 0\n"
        "  CHANNELS 3 Zrotation Xrotation Yrotation\n"
        "  End Site\n  {\n   OFFSET 0 10 0\n  }\n }\n}\n"
        "MOTION\nFrames: 2\nFrame Time: 0.033333\n"
        "0 100 0 0 0 0 0 0 0\n1 100 0 0 0 0 0 0 0\n")
    m = _F.load_model(p)
    assert m.kind == "skeleton" and m.face_count == 0
    assert m.metadata["joint_count"] == 3
    assert m.metadata["channel_count"] == 9
    assert m.motion["frames"] == 2 and len(m.motion["data"]) == 2
    assert m.vertices[0] == (0.0, 100.0, 0.0)
    assert m.vertices[2] == (0.0, 120.0, 0.0)
    return {"kind": m.kind, "joints": m.metadata["joint_count"],
            "channels": m.metadata["channel_count"],
            "motion_frames": m.motion["frames"],
            "root": list(m.vertices[0]), "tip": list(m.vertices[2])}


# ------------------------------------------------------------------- output
def batch_resume(workdir) -> dict[str, Any]:
    """Crash recovery: running + done-but-missing requeue, done-ok stays."""
    workdir = Path(workdir)
    manifest = workdir / "manifest.json"
    q = _O.BatchQueue(manifest)
    jobs = {}
    for name in "abc":
        jobs[name] = q.add(frames=f"{name}/%06d.png",
                           out=str(workdir / f"{name}.mp4"), preset="shorts")
    q.mark_running(jobs["a"].id)                 # crash mid-render
    Path(jobs["c"].out).write_bytes(b"x")
    q.mark_done(jobs["b"].id)                    # done, file then deleted
    q.mark_done(jobs["c"].id)
    pending = _O.BatchQueue(manifest).resume()
    pending_names = sorted(Path(j.out).stem for j in pending)
    assert pending_names == ["a", "b"], pending_names
    return {"pending_after_resume": pending_names,
            "done_kept": ["c"], "total": q.summary()["total"]}


def batch_collision(workdir) -> dict[str, Any]:
    """Same output, different inputs: refused. Identical re-add: deduped."""
    workdir = Path(workdir)
    q = _O.BatchQueue(workdir / "manifest.json")
    job = q.add(frames="a/%06d.png", out=str(workdir / "a.mp4"),
                preset="shorts")
    again = q.add(frames="a/%06d.png", out=str(workdir / "a.mp4"),
                  preset="shorts")
    assert again.id == job.id and q.summary()["total"] == 1
    try:
        q.add(frames="other/%06d.png", out=str(workdir / "a.mp4"))
        raise AssertionError("collision was not refused")
    except ValueError as exc:
        message = str(exc)
    assert "already queued" in message
    return {"deduped_id_same": True, "total_after_dedupe": 1,
            "collision_error": message[:90]}


def mux_still_normalize() -> dict[str, Any]:
    """Still image needs duration; loudnorm + overwrite flags land in argv."""
    try:
        _O.mux_command(frames="poster.png", out="x.mp4")
        raise AssertionError("still without duration was accepted")
    except ValueError as exc:
        still_error = str(exc)
    cmd = _O.mux_command(frames="poster.png", audio="voice.wav",
                         out="x.mp4", duration_s=5, overwrite=True,
                         normalize_audio=True)
    assert "-loop" in cmd and "-t" in cmd and "-y" in cmd
    loud = [part for part in cmd if "loudnorm=I=-14" in part]
    assert loud, cmd
    return {"still_error": still_error, "loop": "-loop" in cmd,
            "duration_flag": cmd[cmd.index("-t") + 1],
            "overwrite": "-y" in cmd, "loudnorm": loud[0]}


def output_plan_catalogue() -> dict[str, Any]:
    """One-call plan is JSON; describe() catalogues presets/looks."""
    plan = _O.plan(frames="frames/%06d.png", audio="voice.wav",
                   out="short.mp4", preset="shorts_4k", look="glow",
                   duration_s=30)
    json.dumps(plan)                             # must not raise
    assert plan["preset"]["width"] == 2160
    assert plan["frame_count"] == 1800           # 30s @ 60fps
    assert plan["command"][0] == "ffmpeg"
    catalogue = _O.describe()
    json.dumps(catalogue)
    preset_names = sorted(p["name"] for p in catalogue["presets"])
    look_names = sorted(look["name"] for look in catalogue["looks"])
    assert {"shorts", "shorts_4k", "film", "film_4k"} <= set(preset_names)
    assert "glow" in look_names
    return {"plan_width": plan["preset"]["width"],
            "plan_frames": plan["frame_count"],
            "presets": preset_names, "looks": look_names}


# ----------------------------------------------------------------- timeline
def timecode_roundtrip() -> dict[str, Any]:
    """Frame <-> HH:MM:SS:FF round-trips; short form parses too."""
    frame = 30 * 90 + 12
    text = _T.format_timecode(frame, 30)
    assert text == "00:01:30:12", text
    assert _T.parse_timecode(text, 30) == frame
    assert _T.parse_timecode("01:30:12", 30) == frame
    cases = {str(f): _T.format_timecode(f, 24) for f in (0, 24, 24 * 61)}
    for f_text, tc in cases.items():
        assert _T.parse_timecode(tc, 24) == int(f_text)
    return {"frame": frame, "timecode": text, "fps24_cases": cases}


def timeline_gaps() -> dict[str, Any]:
    """A hole between strips on a channel is reported frame-exact."""
    tl = (_T.Timeline(fps=10).video("a.mp4", seconds=1)
          .video("b.mp4", seconds=1, at_seconds=3))
    gaps = tl.gaps(2)
    assert gaps == [{"channel": 2, "frame_start": 10, "end_frame": 30,
                     "duration_frames": 20}], gaps
    return {"gaps": gaps, "duration_frames": tl.duration_frames}


def ducking_filter() -> dict[str, Any]:
    """Voice-over-music ducking builds the ffmpeg sidechain filter."""
    spec = _T.ducking("voice", "music", reduction_db=-12,
                      threshold_db=-20, ratio=8, attack_ms=20,
                      release_ms=300)
    assert abs(spec.threshold_linear - 0.1) < 1e-9
    filt = spec.ffmpeg_filter()
    assert filt.startswith("sidechaincompress=threshold=0.100000"), filt
    assert "ratio=8" in filt and "attack=20" in filt
    assert "release=300" in filt
    return {"threshold_linear": round(spec.threshold_linear, 6),
            "filter": filt}


def marker_chapters() -> dict[str, Any]:
    """Markers sort by frame; YouTube + ffmetadata chapters agree."""
    tl = (_T.Timeline(fps=30).video("a.mp4", seconds=120)
          .marker("Later", at_seconds=65)
          .marker("Intro", at_seconds=0))
    assert [m.name for m in tl.markers] == ["Intro", "Later"]
    chapters = tl.chapters_youtube()
    assert chapters == "00:00 Intro\n01:05 Later", chapters
    meta = tl.chapters_ffmetadata()
    assert "[CHAPTER]" in meta and "START=65000" in meta
    assert "title=Later" in meta
    return {"markers": [m.name for m in tl.markers],
            "youtube": chapters.splitlines(), "ffmetadata_start_ms": 65000}


_PROBES = [format_registry, magic_sniff, obj_quad, bvh_skeleton,
           batch_resume, batch_collision, mux_still_normalize,
           output_plan_catalogue, timecode_roundtrip, timeline_gaps,
           ducking_filter, marker_chapters]
_NEEDS_DIR = {magic_sniff, obj_quad, bvh_skeleton, batch_resume,
              batch_collision}


def run_all(workdir=None) -> dict[str, Any]:
    """Run all 12 probes; returns rows + measured metrics (JSON-safe)."""
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(workdir) if workdir else Path(tmp)
        base.mkdir(parents=True, exist_ok=True)
        for i, (probe, (parent, row)) in enumerate(zip(_PROBES, ROWS)):
            sub = base / f"row{i + 1:02d}"
            sub.mkdir(parents=True, exist_ok=True)
            metrics = probe(sub) if probe in _NEEDS_DIR else probe()
            json.dumps(metrics)                  # metrics must be JSON-safe
            rows.append({"parent": parent, "row": row,
                         "api": f"wave21_breadth6.{probe.__name__}",
                         "metrics": metrics})
    return {"wave": "wave21_breadth6", "baseline_breadth": 481,
            "row_count": len(rows), "rows": rows, "checks_all_true": True}
