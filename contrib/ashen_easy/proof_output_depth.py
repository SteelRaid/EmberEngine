"""Proof: resumable encoder pipe at 9:16 60fps + real depth pass output.

    python3 contrib/ashen_easy/proof_output_depth.py

Part A: 1080x1920@60 (output preset "shorts"), 120 frames in 4 chunks
of 30, simulated crash at frame 75, resume. Verified by ffprobe
(count_frames) and by decoding every frame's embedded binary index
strip -- frame order/count exact after resume, done chunks not
re-rendered (frame_at call log).
Part B: real Ashen scene via passes.render_passes (color+depth+
position) at 270x480 (9:16), 60 frames @60fps, colour and depth
visualisation piped simultaneously. Depth float stats + position
consistency (|position-eye| == depth on hits) checked per frame.

Writes proof/output_depth_proof.json + the mp4s + a contact sheet.
Exits non-zero if any check fails. Local only, no upload.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import encoder_pipe as ep  # noqa: E402

PROOF = HERE / "proof"
CHECKS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


# ---------------------------------------------------------------- Part A
def part_a() -> dict:
    width, height, count, chunk = 1080, 1920, 120, 30
    out = PROOF / "shorts_1080x1920_60_resumed.mp4"
    shutil.rmtree(PROOF / "shorts_1080x1920_60_resumed.ashen_chunks",
                  ignore_errors=True)
    out.unlink(missing_ok=True)

    grad = np.linspace(30, 170, height, dtype=np.uint8)[:, None, None]
    base = np.repeat(np.repeat(grad, width, axis=1), 3, axis=2).copy()
    base[:, :, 2] = np.linspace(60, 200, width, dtype=np.uint8)[None, :]
    calls: list[int] = []
    state = {"crash": True}

    def frame_at(i: int):
        calls.append(i)
        if i == 75 and state["crash"]:
            state["crash"] = False
            raise RuntimeError("simulated crash at frame 75")
        frame = base.copy()
        x = 100 + (i * 6) % 700
        y = 500 + (i * 9) % 900
        frame[y:y + 260, x:x + 260] = (245, 220, 180)
        for bit in range(8):  # binary frame index, 100px blocks, top row
            frame[20:120, 20 + bit * 120:120 + bit * 120] = \
                (255, 255, 255) if (i >> bit) & 1 else (0, 0, 0)
        return frame

    t0 = time.perf_counter()
    try:
        ep.encode_preset_resumable(frame_at, out, count, preset="shorts",
                                   chunk_frames=chunk)
        check("A crash raised", False, "no exception")
    except RuntimeError:
        check("A crash raised, no output file", not out.exists())
    status = ep.resume_status(out)
    check("A manifest after crash: 2/4 chunks done",
          status["chunks_done"] == 2 and status["chunks_total"] == 4,
          str(status["status"]))
    result = ep.encode_preset_resumable(frame_at, out, count,
                                        preset="shorts", chunk_frames=chunk)
    elapsed = time.perf_counter() - t0
    check("A resume rendered only crashed+remaining chunks",
          (result["chunks_resumed"], result["chunks_rendered"],
           result["frames_skipped"], result["frames_rendered"])
          == (2, 2, 60, 60), json.dumps(
              {k: result[k] for k in ("chunks_resumed", "chunks_rendered",
                                      "frames_skipped", "frames_rendered")}))
    check("A done-chunk frames never regenerated",
          calls[:76] == list(range(76)) and calls[76:] == list(range(60, 120)),
          f"{len(calls)} frame_at calls for 120 frames + 15 lost in crash")
    probe = ep.probe_video(out, count_frames=True)
    check("A ffprobe 1080x1920 60fps 120 frames 2.0s h264",
          (probe["width"], probe["height"], probe["fps"],
           probe["nb_frames"], probe["codec"]) == (1080, 1920, 60.0, 120,
                                                   "h264")
          and abs(probe["duration_s"] - 2.0) < 0.05, json.dumps(probe))

    # Decode every frame, read back the binary index strip.
    proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(out),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    frame_bytes = width * height * 3
    indices = []
    assert proc.stdout is not None
    while True:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        strip = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        value = 0
        for bit in range(8):
            block = strip[40:100, 40 + bit * 120:100 + bit * 120]
            if block.mean() > 128:
                value |= 1 << bit
        indices.append(value)
    proc.stdout.close()
    proc.wait()
    check("A decoded frame indices exactly 0..119 in order",
          indices == list(range(120)),
          f"first={indices[:3]} last={indices[-3:]} n={len(indices)}")

    again = ep.encode_preset_resumable(frame_at, out, count,
                                       preset="shorts", chunk_frames=chunk)
    check("A rerun is a no-op (already_complete, 0 rendered)",
          again["already_complete"] and again["frames_rendered"] == 0)
    return {"out": str(out), "bytes": result["bytes"],
            "probe": probe, "elapsed_s_incl_crash": round(elapsed, 2),
            "frame_at_calls": len(calls)}


# ---------------------------------------------------------------- Part B
def part_b() -> dict:
    from passes import render_passes
    from scene_easy import make_scene

    width, height, count = 270, 480, 60
    color_out = PROOF / "depth_scene_color_270x480_60.mp4"
    depth_out = PROOF / "depth_scene_depth_270x480_60.mp4"
    stats = []
    t0 = time.perf_counter()
    with ep.FfmpegPipe(color_out, width, height, fps=60) as color_pipe, \
            ep.FfmpegPipe(depth_out, width, height, fps=60) as depth_pipe:
        for i in range(count):
            scene, camera = make_scene([
                {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
                 "at": [-1.2 + i * 0.04, 0, 0.5]},
                {"shape": "sphere", "radius": 0.6, "at": [1, 0, 1],
                 "color": "teal"},
                {"shape": "cylinder", "radius": 0.3, "height": 1.6,
                 "at": [2.2, 0, 0], "color": "gold"},
            ])
            result = render_passes((scene, camera), width=width,
                                   height=height,
                                   passes=("color", "depth", "position"))
            depth = result.depth
            far = float(result.metadata.get("far", depth.max()))
            hit = depth < far
            eye = np.asarray(camera.eye, dtype=np.float64) \
                if hasattr(camera, "eye") else None
            pos_err = None
            if eye is not None and result.position is not None:
                dist = np.linalg.norm(
                    result.position[hit].astype(np.float64) - eye, axis=1)
                pos_err = float(np.abs(dist - depth[hit]).max())
            stats.append({
                "frame": i, "near_m": round(float(depth[hit].min()), 3),
                "far_hit_m": round(float(depth[hit].max()), 3),
                "far_plane_m": far,
                "sky_frac": round(float((~hit).mean()), 4),
                "position_depth_max_err_m": pos_err})
            color_pipe.write_frame(result.preview("color"))
            depth_pipe.write_frame(result.preview("depth"))
            if i == 30:
                result.contact_sheet(str(PROOF / "depth_contact_sheet.png"))
    elapsed = time.perf_counter() - t0
    near = [s["near_m"] for s in stats]
    errs = [s["position_depth_max_err_m"] for s in stats
            if s["position_depth_max_err_m"] is not None]
    check("B depth float sane every frame (0<near<far_hit<far_plane, sky>0)",
          all(0 < s["near_m"] < s["far_hit_m"] < s["far_plane_m"]
              and s["sky_frac"] > 0 for s in stats),
          f"near {min(near)}..{max(near)} m, sky_frac "
          f"{stats[0]['sky_frac']}")
    check("B |position-eye| == depth on hits (max err < 1cm)",
          bool(errs) and max(errs) < 0.01,
          f"max err {max(errs):.5f} m over {len(errs)} frames"
          if errs else "camera.eye unavailable")
    probes = {}
    for label, path in (("color", color_out), ("depth", depth_out)):
        probe = ep.probe_video(path, count_frames=True)
        probes[label] = probe
        check(f"B {label} mp4 270x480 (9:16) 60fps 60 frames",
              (probe["width"], probe["height"], probe["fps"],
               probe["nb_frames"]) == (270, 480, 60.0, 60),
              json.dumps(probe))
    return {"color_out": str(color_out), "depth_out": str(depth_out),
            "probes": probes, "frames": count,
            "render_encode_s": round(elapsed, 2),
            "s_per_frame": round(elapsed / count, 3),
            "depth_first": stats[0], "depth_last": stats[-1]}


def main() -> int:
    PROOF.mkdir(exist_ok=True)
    report = {"part_a_shorts_resume": part_a(), "part_b_depth": part_b(),
              "checks": CHECKS}
    report["ok"] = all(c["ok"] for c in CHECKS)
    out = PROOF / "output_depth_proof.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "checks": len(CHECKS),
                      "passed": sum(c["ok"] for c in CHECKS),
                      "json": str(out)}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
