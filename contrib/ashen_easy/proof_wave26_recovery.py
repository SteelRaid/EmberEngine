"""Wave26 EXTRA proof: automatic error detection/recovery + crash
recovery (recovery.py).  Beyond the frozen 1038 count, reported
separately.  Light (small images/sims, no GPU needed -- the render
backend failure here is real: moderngl is absent in this Python, so
the ladder honestly ends at the labelled software preview; on a box
with moderngl the primary would succeed and used_fallback="").

Scenarios, all wired to the real subsystems:
 1 spec typos -> golden.check detection + fix_spec repair + make_scene
 2 render -> scene_easy.render_png ladder, PNG verified non-blank
 3 sim bake worker SIGKILLed mid-bake -> checkpoint resume, final
   frame bit-identical to an uninterrupted reference bake
 4 numeric blow-up (position -> inf) -> rollback + dt halving
 5 format save .step (unavailable) -> .glb fallback verified by
   reload; corrupt .obj -> same-stem .stl sibling load
 6 corrupt checkpoint primary -> backup generation; BatchQueue
   running/done-missing/failed -> resume requeues all
 7 append-only JSONL recovery log incl. a torn final line

Run: python3 proof_wave26_recovery.py   (from contrib/ashen_easy)
Outputs: proof/wave26_recovery.json + proof/wave26_recovery.png
(contact sheet, visually inspected) + proof/wave26_recovery_scratch/
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from PIL import Image, ImageDraw, ImageFont          # noqa: E402

from ashen_easy import formats, golden, output, physics   # noqa: E402
from ashen_easy import recovery as R                      # noqa: E402

OUT = HERE / "proof"
SCRATCH = OUT / "wave26_recovery_scratch"
SCRATCH.mkdir(parents=True, exist_ok=True)
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
SMALL = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)


def world_factory():
    w = physics.World()
    w.ball((0, 0, 2.0), radius=0.4, name="ball")
    w.box((1.5, 0, 1.0), size=(0.8, 0.8, 0.8), name="crate")
    return w


def main():
    started = time.time()
    checks, detail = {}, {}
    log = R.RecoveryLog(SCRATCH / "recovery.jsonl")
    if log.path.exists():
        log.path.unlink()
        log = R.RecoveryLog(SCRATCH / "recovery.jsonl")

    # 1. Spec detection + auto-repair ----------------------------------
    typo = {"lighting": "sunsett", "items": [
        {"shape": "box", "size": [2.4, 2.4, 0.5], "colour": "stone"},
        {"shape": "sphre", "radius": 0.6, "at": [0, 0, 1.1],
         "color": "gold"},
        {"shape": "cylinder", "radius": 0.35, "height": 1.4,
         "at": [1.6, 0.4, 0.5], "color": "teal"}]}
    repaired = R.check_and_repair_spec(typo, log=log)
    scene, _camera = golden.make_scene(repaired["spec"])
    detail["spec"] = {"repairs": repaired["applied"],
                      "scene_objects": len(scene.objects)}
    checks["spec_typos_detected_and_repaired"] = (
        repaired["ok"] and len(repaired["applied"]) == 3
        and len(scene.objects) == 4)

    # 2. Render ladder (real backend attempt first) --------------------
    render = R.render_with_recovery(repaired["spec"],
                                    SCRATCH / "shot.png",
                                    width=640, height=360, log=log)
    detail["render"] = {k: render[k] for k in
                        ("path", "width", "height", "used_fallback",
                         "attempts", "bytes")}
    detail["render"]["report_categories"] = [
        r["category"] for r in render["reports"]]
    checks["render_produced_verified_png"] = (
        render["ok"] and R.inspect_output_image(
            render["path"], expect_size=(640, 360)) is None)

    # 3. SIGKILL crash -> checkpoint resume ----------------------------
    worker = SCRATCH / "sim_worker.py"
    worker.write_text(
        "import sys, time\n"
        f"sys.path.insert(0, {str(HERE.parent)!r})\n"
        "from ashen_easy import physics, recovery as R\n"
        "def factory():\n"
        "    w = physics.World()\n"
        "    w.ball((0,0,2.0), radius=0.4, name='ball')\n"
        "    w.box((1.5,0,1.0), size=(0.8,0.8,0.8), name='crate')\n"
        "    return w\n"
        f"R.bake_sim_checkpointed(factory, 49, "
        f"checkpoint_dir={str(SCRATCH / 'sim_ck')!r}, "
        "checkpoint_every=4, on_frame=lambda i, w: time.sleep(0.05))\n")
    proc = subprocess.Popen([sys.executable, str(worker)])
    ckpt = SCRATCH / "sim_ck" / "sim.json"
    deadline = time.time() + 30
    killed_at = None
    while time.time() < deadline:
        if ckpt.exists():
            try:
                nxt = json.loads(ckpt.read_text())["state"]["next_frame"]
                if nxt >= 12:
                    killed_at = nxt
                    break
            except (ValueError, KeyError):
                pass
        time.sleep(0.02)
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=10)
    reference = R.bake_sim_checkpointed(world_factory, 49)
    resumed = R.bake_sim_checkpointed(
        world_factory, 49, checkpoint_dir=SCRATCH / "sim_ck",
        checkpoint_every=4, log=log)
    detail["crash_resume"] = {
        "worker_returncode": proc.returncode,
        "checkpoint_next_frame_at_kill": killed_at,
        "resumed_from_frame": resumed["resumed_from_frame"],
        "frames": len(resumed["frames"]),
        "final_frame": resumed["frames"][-1],
        "reference_final_frame": reference["frames"][-1]}
    checks["sigkill_resume_bit_identical"] = (
        proc.returncode == -signal.SIGKILL
        and 12 <= resumed["resumed_from_frame"] < 49
        and len(resumed["frames"]) == 49
        and resumed["frames"][-1] == reference["frames"][-1])

    # 4. Numeric blow-up rollback --------------------------------------
    def fast_factory():
        w = physics.World(gravity=(8e307, 0, 0), ground_z=None)
        w.ball((0, 0, 0), radius=0.4, name="fast")
        return w
    blow = R.bake_sim_checkpointed(fast_factory, 2, dt=2.0, log=log)
    detail["numeric"] = {"recoveries": blow["recoveries"],
                         "final_x": blow["frames"][-1]["bodies"]["fast"][0]}
    checks["numeric_blowup_rolled_back"] = (
        blow["complete"] and len(blow["recoveries"]) == 2
        and abs(detail["numeric"]["final_x"]) < float("inf"))

    # 5. Format fallbacks ----------------------------------------------
    tet = formats.Model(
        vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
        faces=[(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)], name="tet")
    saved = R.save_model_recovery(tet, SCRATCH / "tet.step", log=log)
    (SCRATCH / "hero.obj").write_text("garbage\nv x y z\n")
    formats.save_model(tet, str(SCRATCH / "hero.stl"))
    model, loaded = R.load_model_recovery(SCRATCH / "hero.obj", log=log)
    detail["format"] = {"save": {k: saved[k] for k in
                                 ("requested", "written",
                                  "used_fallback", "verified_by_reload")},
                        "load": loaded}
    checks["format_save_fallback_verified"] = (
        saved["used_fallback"] == "format:glb"
        and saved["verified_by_reload"]
        and Path(saved["written"]).exists())
    checks["format_load_sibling_fallback"] = (
        loaded["used_fallback"] == "sibling:stl"
        and model.face_count == 4)

    # 6. Checkpoint backup + batch queue --------------------------------
    store = R.CheckpointStore(SCRATCH / "spec_ck", log=log)
    R.checkpoint_spec(repaired["spec"], store)
    store.save("scene_spec", {"spec": {"items": [{"shape": "box"}]}})
    (SCRATCH / "spec_ck" / "scene_spec.json").write_text("{torn")
    resumed_spec = R.resume_spec(store)
    queue = output.BatchQueue(str(SCRATCH / "manifest.json"))
    for name in ("a", "b", "c"):
        if not any(j.out.endswith(f"{name}.mp4") for j in queue.jobs):
            queue.add(frames="f/%06d.png",
                      out=str(SCRATCH / f"{name}.mp4"), preset="shorts")
    jobs = {Path(j.out).stem: j for j in queue.jobs}
    queue.mark_running(jobs["a"].id)
    queue.mark_done(jobs["b"].id)          # output file does not exist
    queue.mark_failed(jobs["c"].id, "ffmpeg timed out")
    _q, batch = R.recover_batch_queue(SCRATCH / "manifest.json", log=log)
    detail["checkpoint"] = resumed_spec["checkpoint"]
    detail["batch"] = batch
    checks["checkpoint_backup_recovery"] = (
        resumed_spec["ok"]
        and resumed_spec["checkpoint"]["source"] == "backup"
        and resumed_spec["spec"]["lighting"] == "sunset")
    checks["batch_queue_recovery"] = (
        batch["after"]["pending"] == 3
        and batch["failed_reports"][0]["category"] == "io_transient")

    # 7. Recovery log (+ torn final line) -------------------------------
    with open(log.path, "a") as fh:
        fh.write('{"seq": 999, "event": "crash_mid_wri')
    summary = log.summary()
    detail["log"] = summary
    checks["recovery_log_complete"] = (
        summary["entries"] >= 15 and summary["torn_lines"] == 1
        and summary["by_event"].get("fallback_used", 0) >= 1
        and summary["by_event"].get("sim_resumed", 0) >= 1)

    # Contact sheet ------------------------------------------------------
    sheet = Image.new("RGB", (1280, 720), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    shot = Image.open(render["path"]).convert("RGB").resize((620, 310))
    sheet.paste(shot, (10, 40))
    draw.text((10, 12), f"1 render ladder -> {render['used_fallback'] or 'primary'} "
                        f"{render['width']}x{render['height']} verified",
              fill=(255, 220, 150), font=FONT)
    # Sim trajectory panel
    x0, y0, w, h = 650, 40, 620, 310
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(28, 32, 42))
    zs = [f["bodies"]["ball"][2] for f in resumed["frames"]]
    pts = [(x0 + 20 + i * (w - 40) / (len(zs) - 1),
            y0 + h - 30 - (z / 2.2) * (h - 60)) for i, z in enumerate(zs)]
    draw.line(pts, fill=(120, 220, 255), width=3)
    rx = x0 + 20 + resumed["resumed_from_frame"] * (w - 40) / (len(zs) - 1)
    draw.line([(rx, y0 + 10), (rx, y0 + h - 10)], fill=(255, 120, 120),
              width=2)
    draw.text((650, 12), f"2 SIGKILL at ckpt frame {killed_at} -> resume "
                         f"{resumed['resumed_from_frame']}/49, ball z(t)",
              fill=(255, 220, 150), font=FONT)
    draw.text((rx + 6, y0 + 14), "resume", fill=(255, 150, 150), font=SMALL)
    # Format panel: wireframe of the fallback-loaded model
    x0, y0 = 10, 400
    draw.rectangle([x0, y0, x0 + 620, y0 + 300], fill=(28, 32, 42))
    verts = model.vertices
    def proj(v):
        return (x0 + 310 + (v[0] - v[1] * 0.5) * 220,
                y0 + 240 - v[2] * 200 - v[1] * 60)
    for face in model.faces:
        pts = [proj(verts[i]) for i in face]
        draw.polygon(pts, outline=(140, 255, 170), width=2)
    draw.text((10, 372), "3 format: .step->.glb verified, corrupt .obj->.stl "
                         f"sibling ({model.vertex_count}v/{model.face_count}f)",
              fill=(255, 220, 150), font=FONT)
    # Log panel
    x0, y0 = 650, 400
    draw.rectangle([x0, y0, x0 + 620, y0 + 300], fill=(28, 32, 42))
    lines = [f"entries {summary['entries']}  torn {summary['torn_lines']}"]
    lines += [f"{k}: {v}" for k, v in sorted(summary["by_event"].items())]
    lines += ["categories: " + ", ".join(
        f"{k}={v}" for k, v in sorted(summary["by_category"].items()))]
    for i, line in enumerate(lines[:13]):
        draw.text((x0 + 16, y0 + 14 + i * 21), line,
                  fill=(220, 230, 240), font=SMALL)
    draw.text((650, 372), "4 recovery log (JSONL, fsync, torn-line tolerant)",
              fill=(255, 220, 150), font=FONT)
    sheet.save(OUT / "wave26_recovery.png")

    report = {
        "wave": "26 EXTRA (beyond frozen 1038, counted separately)",
        "topic": "automatic error detection/recovery + crash recovery",
        "module": "contrib/ashen_easy/recovery.py",
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "detail": detail,
        "seconds": round(time.time() - started, 2),
        "honest_limits": [
            "software_preview is a labelled silhouette preview, not "
            "the Ashen render; used only when the backend fails",
            "cpu_pbr_raster fallback is opt-in (slow, ~25s at 480x270 "
            "measured wave26) and not exercised in this light proof",
            "checkpoint state must be JSON-serialisable; sim resume "
            "needs the same world_factory/body names",
            "single-writer checkpoints/log (no inter-process lock)"],
    }
    (OUT / "wave26_recovery.json").write_text(
        json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({"checks": checks,
                      "all_checks_pass": report["all_checks_pass"],
                      "seconds": report["seconds"],
                      "render_fallback": render["used_fallback"],
                      "resumed_from": resumed["resumed_from_frame"],
                      "log": summary}, indent=1))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
