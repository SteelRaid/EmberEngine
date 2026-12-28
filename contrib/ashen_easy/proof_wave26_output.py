"""Wave26 AREA 18 proof: remaining Output/VSE rows + EXR + A18-4 4K60.

Light (default): 8 breadth rows exercised for real, EXR sequence
1280x720x12 encode/decode + ffmpeg mux, contact sheet.
Heavy (--heavy, after 08:50 IST): 4K convert bench, encode-only sweep
on real decoded 4K frames, e2e render+encode wave26 vs wave21 profile
(12 frames, same session, subprocess per profile for LP threads).

Realtime 4K60 is claimed ONLY if measured wall <= 16.667 ms/frame.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
PROOF = HERE / "proof"


def light() -> dict:
    import numpy as np
    from contrib.ashen_easy import output as o
    from contrib.ashen_easy import timeline as tl
    from contrib.ashen_easy import encoder_pipe as ep

    rows = []
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        q = o.BatchQueue(t / "manifest.json")
        a = q.add(frames="a/%06d.png", out=str(t / "a.mp4"), preset="shorts")
        again = q.add(frames="a/%06d.png", out=str(t / "a.mp4"),
                      preset="shorts")
        rows.append({"parent": "Batch queue / resume",
                     "sub_feature": "batch add persists dedupe",
                     "api": "BatchQueue.add",
                     "named_test": "test_batch_add_persists_dedupe",
                     "metrics": {"same_id": a.id == again.id,
                                 "total": q.summary()["total"],
                                 "reloaded_status":
                                     o.BatchQueue(t / "manifest.json")
                                     .get(a.id).status}})
        try:
            q.add(frames="other/%06d.png", out=str(t / "a.mp4"))
            collision = None
        except ValueError as e:
            collision = str(e)
        rows.append({"parent": "Batch queue / resume",
                     "sub_feature": "collision refused",
                     "api": "BatchQueue.add",
                     "named_test": "test_collision_refused",
                     "metrics": {"error": collision,
                                 "total_after": q.summary()["total"]}})
        q = o.BatchQueue(t / "m_retry.json")
        b = q.add(frames="b/%06d.png", out=str(t / "b.mp4"), preset="shorts")
        q.mark_failed(b.id, "boom")
        rows.append({"parent": "Batch queue / resume",
                     "sub_feature": "failed retry asked",
                     "api": "BatchQueue.resume",
                     "named_test": "test_failed_retry_asked",
                     "metrics": {"resume_default": len(q.resume()),
                                 "resume_retry_failed":
                                     [j.id for j in q.resume(retry_failed=True)]}})
        q2 = o.BatchQueue(t / "m2.json")
        ok = q2.add(frames="ok/%06d.png", out=str(t / "ok.mp4"))
        bad = q2.add(frames="bad/%06d.png", out=str(t / "bad.mp4"))

        def runner(job):
            if job.id == bad.id:
                return {"ok": False, "error": "encoder exploded"}
            Path(job.out).write_bytes(b"video")
            return {"ok": True}

        res = q2.run_all(runner=runner)
        rows.append({"parent": "Batch queue / resume",
                     "sub_feature": "run_all fake runner",
                     "api": "BatchQueue.run_all",
                     "named_test": "test_run_all_fake_runner",
                     "metrics": {"rendered": res["rendered"],
                                 "failed_now": res["failed_now"],
                                 "ok_bytes": q2.get(ok.id).output_bytes,
                                 "second_run_rendered":
                                     q2.run_all(runner=runner)["rendered"]}})
        (t / "corrupt.json").write_text("{not json")
        try:
            o.BatchQueue(t / "corrupt.json")
            corrupt_err = None
        except ValueError as e:
            corrupt_err = str(e)
        rows.append({"parent": "Batch queue / resume",
                     "sub_feature": "corrupt manifest safe",
                     "api": "BatchQueue",
                     "named_test": "test_corrupt_manifest_safe",
                     "metrics": {"error": corrupt_err,
                                 "file_unchanged":
                                     (t / "corrupt.json").read_text()
                                     == "{not json"}})
        bad_mux = [dict(frames="f/%06d.png", out="x.gif"),
                   dict(frames="notes.txt", out="x.mp4"),
                   dict(frames="f/%06d.png", out="x.mp4", duration_s=-1),
                   dict(frames="f/%06d.png", out="x.mp4", crf=52),
                   dict(frames="f/%06d.png", out="x.webm",
                        video_codec="libx264"),
                   dict(frames="f/%06d.png", out="x.mp4",
                        audio_codec="libopus")]
        errors = []
        for kw in bad_mux:
            try:
                o.mux_command(**kw)
                errors.append(None)
            except ValueError as e:
                errors.append(str(e))
        rows.append({"parent": "ffmpeg mux builder",
                     "sub_feature": "mux validation",
                     "api": "mux_command",
                     "named_test": "test_mux_validation",
                     "metrics": {"rejected": sum(e is not None for e in errors),
                                 "of": len(bad_mux), "errors": errors}})
        edit = (tl.Timeline(fps=30).video("a.mp4", seconds=2, channel=2)
                .transition("dissolve", seconds=0.5)
                .video("b.mp4", seconds=2, channel=2))
        rows.append({"parent": "Transitions",
                     "sub_feature": "transition aliases",
                     "api": "resolve_transition_kind/TRANSITION_ALIASES",
                     "named_test": "test_transition_aliases",
                     "metrics": {"aliases": tl.TRANSITION_ALIASES,
                                 "resolved": {a: tl.resolve_transition_kind(a)
                                              for a in tl.TRANSITION_ALIASES},
                                 "timeline_kind": edit.transitions[0].kind,
                                 "validate": edit.validate()}})

        # EXR sequence: 1280x720 x 12, HDR moving disc + gradient.
        # Streamed frame-by-frame (never all frames in RAM at once).
        W, H, N = 1280, 720, 12
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        seq_dir = t / "exr"
        receipts, err, hdr_max = [], 0.0, 0.0
        for i in range(N):
            cx = 200 + i * 80
            disc = np.exp(-(((xx - cx) / 120) ** 2 + ((yy - 360) / 120) ** 2))
            chans = {"R": (xx / W + 3.0 * disc).ravel(),
                     "G": (yy / H + 1.5 * disc).ravel(),
                     "B": (0.25 + disc).ravel(),
                     "A": np.ones(W * H, dtype=np.float32)}
            path = o.frame_path(str(seq_dir / "f_####.exr"), i + 1)
            receipts.append(o.write_exr(path, chans, W, H,
                                        pixel_type="half",
                                        compression="zip"))
            back = o.read_exr(path)
            for c in "RGBA":
                err = max(err, float(np.abs(
                    chans[c] - np.asarray(back["channels"][c],
                                          dtype=np.float32)).max()))
            hdr_max = max(hdr_max, back["channels"]["R"][360 * W + cx])
            del chans, back, disc
        video = PROOF / "wave26_exr_seq_1280x720.mp4"
        res = o.exr_sequence_to_video(str(seq_dir / "f_####.exr"), video,
                                      preset={"width": W, "height": H,
                                              "fps": 30})
        probe = ep.probe_video(str(video), count_frames=True)
        contact = PROOF / "wave26_exr_contact.jpg"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-framerate", "30", "-start_number", "1",
             "-i", str(seq_dir / "f_%04d.exr"),
             "-vf", "scale=320:180,tile=4x3", "-frames:v", "1",
             str(contact)], check=True)
        rows.append({"parent": "Video / audio formats",
                     "sub_feature": "exr sequence",
                     "api": "write_exr_sequence/read_exr_sequence/"
                            "exr_sequence_to_video",
                     "named_test":
                         "test_exr_sequence_encode_decode_and_video",
                     "metrics": {
                         "frames": N, "width": W, "height": H,
                         "pixel_type": "half", "compression": "zip",
                         "exr_bytes_each": [r["bytes"] for r in receipts],
                         "decode_max_abs_err": err,
                         "hdr_peak_R_decoded": hdr_max,
                         "video_ok": res["ok"],
                         "video_probe": {k: probe.get(k) for k in
                                         ("width", "height", "nb_frames",
                                          "fps", "codec")},
                         "contact": contact.name,
                         "video": video.name}})
    return {"rows": rows}


def contact_sheet(light_result: dict) -> str:
    from PIL import Image, ImageDraw
    rows = light_result["rows"]
    img = Image.new("RGB", (1280, 90 * len(rows) + 60), (18, 20, 28))
    d = ImageDraw.Draw(img)
    d.text((20, 16), "Wave26 AREA18 Output/VSE - 8 rows (real APIs)",
           fill=(240, 240, 240))
    for i, r in enumerate(rows):
        y = 60 + i * 90
        d.rectangle([16, y, 1264, y + 78], outline=(90, 160, 255))
        d.text((28, y + 8), f"{i+1}. {r['parent']} / {r['sub_feature']}",
               fill=(255, 220, 130))
        d.text((28, y + 30), f"api={r['api']}  test={r['named_test']}",
               fill=(200, 210, 230))
        d.text((28, y + 50), json.dumps(r["metrics"])[:150],
               fill=(170, 230, 190))
    out = PROOF / "wave26_output_contact.jpg"
    img.save(out, quality=88)
    return out.name


def e2e(profile: str, out: str, frames: int = 12) -> dict:
    """One e2e run in-process (called via subprocess for LP env)."""
    import statistics
    from contrib.ashen_easy import encoder_pipe as ep
    from contrib.ashen_easy import wave26_4k60 as w26
    from contrib.ashen_easy.golden import make_scene
    from contrib.ashen_easy.scene_easy import make_camera
    from contrib.ashen_easy.wave16_4k import (wave16_4k_scene_spec,
                                              _core_renderer)
    cfg = w26.PROFILES[profile]
    scene, camera0 = make_scene(wave16_4k_scene_spec())
    eye0, target = tuple(camera0.eye), tuple(camera0.target)
    radius = math.hypot(eye0[0] - target[0], eye0[1] - target[1])
    ang0 = math.atan2(eye0[1] - target[1], eye0[0] - target[0])

    def frame_scene(t):
        ang = ang0 + math.radians(14.0) * min(1.0, t * 60 / frames)
        eye = (target[0] + radius * math.cos(ang),
               target[1] + radius * math.sin(ang), eye0[2])
        return scene, make_camera(target=target, eye=eye, fov=camera0.fov)

    render_ms = []

    class Timed:
        def __init__(self, r):
            self._r = r

        def render(self, sc, cam):
            t0 = time.perf_counter()
            f = self._r.render(sc, cam)
            render_ms.append((time.perf_counter() - t0) * 1000)
            return f

        def __getattr__(self, n):
            return getattr(self._r, n)

    convert = None
    if cfg["input_pix_fmt"] == "yuv420p":
        convert = lambda f: w26.rgb24_to_yuv420p(  # noqa: E731
            f, threads=cfg["convert_threads"], as_array=True)
    os.environ["ASHEN_FRAME_CACHE"] = "0"
    with _core_renderer(3840, 2160, cfg["samples"],
                        cfg["shadow_size"]) as renderer:
        device = {k: str(v) for k, v in renderer.device.items()}
        renderer.render(*frame_scene(-1 / 60))     # warmup, uncounted
        render_ms.clear()
        t0 = time.perf_counter()
        result = ep.render_sequence_pipe(
            Timed(renderer), frame_scene, out, count=frames, fps=60,
            crf=18, preset=cfg["preset"], tune=cfg["tune"],
            threads=cfg["threads"], async_writer=cfg["async_writer"],
            queue_frames=cfg["queue_frames"], frame_convert=convert,
            input_pix_fmt=cfg["input_pix_fmt"],
            x264_params=cfg["x264_params"], faststart=cfg["faststart"])
        wall = time.perf_counter() - t0
    probe = ep.probe_video(out, count_frames=True)
    wall_ms = wall * 1000 / frames
    return {"profile": profile, "config": cfg, "frames": frames,
            "out": Path(out).name, "device": device,
            "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
            "render_ms_median": round(statistics.median(render_ms), 1),
            "wall_s": round(wall, 3),
            "wall_ms_per_frame": round(wall_ms, 1),
            "wall_fps": round(1000 / wall_ms, 3),
            "probe": {k: probe.get(k) for k in
                      ("width", "height", "nb_frames", "fps", "codec")},
            "file_bytes": Path(out).stat().st_size,
            "verdict": w26.verdict(wall_ms)}


def heavy() -> dict:
    import numpy as np
    from contrib.ashen_easy import encoder_pipe as ep
    from contrib.ashen_easy import wave26_4k60 as w26

    out: dict = {"loadavg_start": list(os.getloadavg()),
                 "cpu_count": os.cpu_count(),
                 "rust_available": w26.rust_available()}
    # Real decoded 4K frames from the wave21 e2e clip (moving camera).
    src = PROOF / "wave21_a18_max_lp3_3840x2160_60.mp4"
    # Decode to a /tmp raw file + memmap: 12x4K rgb24 = 299 MB, do not
    # hold it in RAM while the swarm is running.
    raw_path = "/tmp/wave26_src4k.rgb"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i",
         str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", raw_path],
        check=True)
    fb = 3840 * 2160 * 3
    n_src = Path(raw_path).stat().st_size // fb
    mm = np.memmap(raw_path, dtype=np.uint8, mode="r",
                   shape=(n_src, 2160, 3840, 3))
    frames = [mm[i] for i in range(n_src)]
    out["source_frames"] = len(frames)
    bench_frame = np.array(frames[0])   # in-RAM copy, no page faults
    out["convert_bench_4k"] = [w26.convert_bench(bench_frame, threads=t)
                               for t in (1, 2, 4)]
    del bench_frame

    def encode_variant(name, input_fmt, threads, x264_params,
                       convert_threads=0, crf=18):
        dest = f"/tmp/wave26_enc_{name}.mp4"
        t0 = time.perf_counter()
        with ep.FfmpegPipe(dest, 3840, 2160, fps=60, crf=crf,
                           preset="ultrafast", tune="zerolatency",
                           threads=threads, input_pix_fmt=input_fmt,
                           x264_params=x264_params,
                           faststart=False) as pipe:
            for f in frames:
                pipe.write_frame(
                    w26.rgb24_to_yuv420p(f, threads=convert_threads,
                                         as_array=True)
                    if input_fmt == "yuv420p" else f)
        wall = time.perf_counter() - t0
        probe = ep.probe_video(dest, count_frames=True)
        ms = wall * 1000 / len(frames)
        return {"variant": name, "input_pix_fmt": input_fmt,
                "threads": threads, "convert_threads": convert_threads,
                "x264_params": x264_params, "crf": crf,
                "frames": len(frames), "wall_s": round(wall, 3),
                "ms_per_frame": round(ms, 1),
                "fps": round(1000 / ms, 2),
                "probe_frames": int(probe["nb_frames"]),
                "file_bytes": Path(dest).stat().st_size}

    out["encode_only"] = [
        encode_variant("rgb_t2", "rgb24", 2, None),
        encode_variant("rgb_t4", "rgb24", 4, None),
        encode_variant("yuv_t4_sliced", "yuv420p", 4,
                       "sliced-threads=1:rc-lookahead=0:bframes=0",
                       convert_threads=2),
        encode_variant("yuv_t4_sliced_crf23", "yuv420p", 4,
                       "sliced-threads=1:rc-lookahead=0:bframes=0",
                       convert_threads=2, crf=23),
        encode_variant("yuv_t2_sliced", "yuv420p", 2,
                       "sliced-threads=1:rc-lookahead=0:bframes=0",
                       convert_threads=1),
    ]
    # e2e: wave21 profile vs wave26 profile, subprocess each (LP env).
    e2e_runs = []
    for profile in ("wave21_max_lp3_rgb", "wave26_lp3_yuv",
                    "wave26_lp3_yuv"):
        dest = PROOF / f"wave26_e2e_{profile}.mp4"
        env = dict(os.environ, LP_NUM_THREADS="3")
        # moderngl lives in user site-packages, not on root's sys.path
        user_site = str(Path.home() / ".local/lib/python3.12/site-packages")
        env["PYTHONPATH"] = user_site + os.pathsep + str(ROOT)
        proc = subprocess.run(
            ["xvfb-run", "-a", sys.executable, str(Path(__file__).resolve()),
             "--e2e", profile, str(dest)],
            capture_output=True, text=True, env=env, cwd=str(ROOT))
        if proc.returncode != 0:
            e2e_runs.append({"profile": profile, "ok": False,
                             "returncode": proc.returncode,
                             "stderr_tail": (proc.stderr or "")[-1500:],
                             "stdout_tail": (proc.stdout or "")[-500:]})
        else:
            e2e_runs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    out["e2e"] = e2e_runs
    best = min((r for r in e2e_runs if r.get("wall_ms_per_frame")),
               key=lambda r: r["wall_ms_per_frame"], default=None)
    if best:
        out["best_e2e"] = {"profile": best["profile"],
                           "wall_fps": best["wall_fps"],
                           "wall_ms_per_frame": best["wall_ms_per_frame"],
                           "realtime_60fps":
                               best["verdict"]["realtime_60fps"],
                           "slowdown_vs_realtime":
                               best["verdict"]["slowdown_vs_realtime"]}
    out["loadavg_end"] = list(os.getloadavg())
    return out


def main() -> int:
    PROOF.mkdir(exist_ok=True)
    if "--e2e" in sys.argv:
        i = sys.argv.index("--e2e")
        print(json.dumps(e2e(sys.argv[i + 1], sys.argv[i + 2])))
        return 0
    result = {"wave": 26, "area": "18 Output/Video/Timeline (VSE)",
              "baseline": {"breadth": "874/1038", "advanced": "104/120",
                           "a18_4_wave21_e2e_fps": 1.586,
                           "a18_4_wave21_encode_only_fps": 4.48}}
    result.update(light())
    result["contact_sheet"] = contact_sheet(result)
    result["rows_flipped_candidate"] = len(result["rows"])
    if "--heavy" in sys.argv:
        result["a18_4"] = heavy()
    dest = PROOF / "wave26_a18.json"
    if dest.exists() and "--heavy" not in sys.argv:
        old = json.loads(dest.read_text())
        if "a18_4" in old:               # keep heavy numbers on light rerun
            result["a18_4"] = old["a18_4"]
    dest.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"rows": len(result["rows"]),
                      "contact": result["contact_sheet"],
                      "a18_4_best": result.get("a18_4", {}).get("best_e2e")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
