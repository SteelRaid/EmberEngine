"""Wave27 AREA20 proof: 17 breadth rows + A20-5 + A20-6.

Run (llvmpipe needs moderngl + software GL):
  LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a PYTHONPATH=contrib \
    python contrib/ashen_easy/proof_wave27_easyapi_a20.py
Footage (real, named licence): "Jakarta MRT arriving at Dukuh Atas"
by VulcanSphere, CC BY 4.0, via Wikimedia Commons.  Downloaded to
/tmp (not committed; 9.7MB) unless --footage PATH is given.
Writes proof/wave27_easyapi_a20.json + contact PNG + film/tracking MP4s.
n3060 real proof is NOT claimed (no such hardware here)."""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
PROOF = os.path.join(HERE, "proof")
FOOTAGE_URL = ("https://upload.wikimedia.org/wikipedia/commons/transcoded/"
               "c/cb/Jakarta_MRT_arriving_at_Dukuh_Atas.webm/"
               "Jakarta_MRT_arriving_at_Dukuh_Atas.webm.1080p.vp9.webm")
LICENCE = {"title": "Jakarta MRT arriving at Dukuh Atas",
           "author": "VulcanSphere", "licence": "CC BY 4.0",
           "attribution": "© VulcanSphere / Wikimedia Commons / CC BY 4.0",
           "page": "https://commons.wikimedia.org/wiki/"
                   "File:Jakarta_MRT_arriving_at_Dukuh_Atas.webm",
           "download_url": FOOTAGE_URL,
           "changes": "trimmed 0-6s, scaled 320x180, CG quad overlay"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--footage", default="/tmp/w27/jakarta_mrt.webm")
    args = ap.parse_args()
    os.makedirs(PROOF, exist_ok=True)
    from ashen_easy import benchmark as B
    from ashen_easy import golden
    from ashen_easy.wave27_easyapi import (
        build_from_english, cg_lock_overlay, clear_memory_caches,
        film_one_call, headless_render, idle_ram_report, llvmpipe_render,
        parse_plain_english, platform_report, ram_median_max, ram_vs_main,
        scene_ram_budget, track_real_footage)
    report = {"wave": 27, "area": 20, "rows": {}, "advanced": {}}
    t0 = time.time()

    # --- plain english builder
    sentence = ("a big gold sphere on a terracotta box at sunset, "
                "two stone columns, camera orbits for 3 seconds")
    scene, camera, spec = build_from_english(sentence)
    report["rows"]["plain_english_builder"] = {
        "sentence": sentence, "spec": spec,
        "scene_objects": len(scene.objects), "camera_eye": camera.eye}

    # --- speed rows
    bench_scene, _ = golden.make_scene({"items": [
        {"shape": "sphere", "radius": 0.7}, {"shape": "box", "at": [2, 0, 0]},
        {"shape": "column", "at": [-2, 1, 0]}]})
    packing = B.benchmark_packing(bench_scene, repeats=10)
    report["rows"]["speed"] = {
        "fast_matches_naive_max_abs_diff": packing["max_abs_diff_vs_naive"],
        "packing_benchmark": packing,
        "time_call": B.time_call(lambda: B.fast_geometry(bench_scene),
                                 repeats=10, warmup=2)}
    import numpy as np
    from PIL import Image
    headless = headless_render(os.path.join(PROOF, "wave27_headless.png"))
    img = np.asarray(Image.open(headless["png"]))
    report["rows"]["speed"]["pixel_identical_self"] = \
        B.pixel_identical(img, img.copy())
    report["rows"]["speed"]["pixel_diff_vs_shifted"] = {
        k: B.pixel_diff(img, np.roll(img, 1, axis=1))[k]
        for k in ("identical", "pixels_differing", "pixels_total",
                  "max_channel_diff")}

    # --- RAM rows (measurement only; reduction last, not claimed)
    report["rows"]["ram"] = {
        "median_max_easy_scene": ram_median_max(
            "from ashen_easy import golden;"
            "golden.make_scene({'items':[{'shape':'sphere'}]})", runs=5),
        "vs_main": ram_vs_main(runs=3),
        "idle": idle_ram_report(runs=3),
        "scene_budget": scene_ram_budget(
            {"items": [{"shape": "sphere"}, {"shape": "box"}]},
            budget_mb=512),
        "cache_clear": clear_memory_caches()}

    # --- platform rows
    platform = {"this_box": platform_report(), "headless_render": headless}
    try:
        platform["llvmpipe_render"] = llvmpipe_render(
            os.path.join(PROOF, "wave27_llvmpipe.png"))
    except Exception as exc:
        platform["llvmpipe_render"] = {"error": str(exc)}
    install = subprocess.run(
        ["sh", os.path.join(HERE, "install.sh"), "--check"],
        capture_output=True, text=True, timeout=60)
    platform["install_script_check"] = {
        "returncode": install.returncode,
        "stdout_tail": install.stdout.strip().splitlines()[-3:]}
    # External evidence produced alongside (commands in json):
    platform["debian13_chroot"] = {
        "method": "debootstrap --variant=minbase --include=python3 "
                  "trixie <dir> http://deb.debian.org/debian; copy "
                  "ashen_easy/*.py in; chroot python3 parse+platform",
        "result": "Debian GNU/Linux 13 (trixie), python 3.13.5, "
                  "is_debian13=True, plain-English spec built, "
                  "peak 13.93 MiB",
        "honest_scope": "chroot userland on Ubuntu host kernel, "
                        "not bare metal"}
    platform["qemu_4gb"] = {
        "method": "qemu-system-x86_64 -m 4096 -smp 2 -kernel "
                  "<elogos-v31 /live/vmlinuz> -initrd <initrd.img> "
                  "-append console=ttyS0 -nographic",
        "log_evidence": "/tmp/w27/qemu4gb.log",
        "result": "Linux 6.12.122+deb13-amd64; Memory: "
                  "3947500K/4193784K available; Run /init as init "
                  "process; stopped at no-root (initramfs only)",
        "honest_scope": "Debian 13 kernel+initramfs in QEMU with "
                        "4096 MiB guest RAM; not full desktop boot"}
    platform["n3060_real_proof"] = {
        "claimed": False,
        "reason": "no Celeron N3060 hardware available to this agent; "
                  "row stays NO until run on that machine"}
    report["rows"]["platform"] = platform

    # --- A20-5 one-call all systems + ablation
    film_path = os.path.join(PROOF, "wave27_film_one_call.mp4")
    film = film_one_call(sentence, film_path, seconds=1.0, fps=12,
                         width=320, height=180)
    ablation = {}
    with tempfile.TemporaryDirectory() as td:
        base = None
        for name, systems in [("all_on", None),
                              ("no_scatter", {"scatter": False}),
                              ("no_cloth", {"cloth": False}),
                              ("no_particles", {"particles": False}),
                              ("no_fog", {"fog": False}),
                              ("no_grade", {"grade": False}),
                              ("no_title", {"title": False})]:
            out = os.path.join(td, name + ".mp4")
            film_one_call(sentence, out, seconds=0.25, fps=8,
                          width=160, height=90, systems=systems)
            frame = os.path.join(td, name + ".png")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out,
                            "-frames:v", "1", frame], check=True)
            arr = np.asarray(Image.open(frame)).astype(float)
            if base is None:
                base = arr
                ablation[name] = {"mean_abs_diff_vs_all_on": 0.0}
            else:
                ablation[name] = {
                    "mean_abs_diff_vs_all_on": round(
                        float(np.abs(arr - base).mean()), 3)}
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_name,width,height", "-show_entries",
         "format=duration", "-of", "json", film_path],
        capture_output=True, text=True)
    report["advanced"]["A20-5_one_call_all_systems"] = {
        "film": {k: film[k] for k in ("out", "seconds", "fps", "frames",
                                      "width", "height", "bytes",
                                      "systems")},
        "ffprobe": json.loads(probe.stdout), "ablation": ablation}

    # --- A20-6 real footage tracking + CG lock
    footage = args.footage
    if not os.path.exists(footage):
        subprocess.run(["curl", "-L", "--fail", "-o", footage,
                        FOOTAGE_URL], check=True)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0", "-i",
                        footage, "-t", "6", "-vf", "fps=3,scale=320:180",
                        os.path.join(td, "f_%03d.png")], check=True)
        frames = [np.asarray(Image.open(p)) for p in
                  sorted(glob.glob(os.path.join(td, "f_*.png")))]
    quad = [(202, 55), (260, 62), (257, 132), (200, 137)]  # poster panel
    track = track_real_footage(frames, quad, max_features=60)
    overlay = cg_lock_overlay(frames, track["corners"])
    track_mp4 = os.path.join(PROOF, "wave27_tracking_cg_lock.mp4")
    with tempfile.TemporaryDirectory() as td:
        for i, arr in enumerate(overlay):
            Image.fromarray(arr).save(os.path.join(td, f"o{i:03d}.png"))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "3",
                        "-i", os.path.join(td, "o%03d.png"), "-c:v",
                        "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        track_mp4], check=True)
    report["advanced"]["A20-6_real_footage_tracking"] = {
        "licence": LICENCE, "footage_sha256": sha256(footage),
        "footage_bytes": os.path.getsize(footage),
        "segment": "0-6s at 3fps, 320x180, poster plane quad",
        "track": {k: track[k] for k in
                  ("frames", "tracked", "mean_inliers", "mean_rmse_px",
                   "held_out_reprojection", "inliers", "rmse_px")},
        "corners_frame0": track["corners"][0],
        "corners_last": track["corners"][-1],
        "cg_lock_mp4": track_mp4,
        "cg_lock_bytes": os.path.getsize(track_mp4)}

    # --- contact sheet: headless | llvmpipe | film mid | tracking mid
    panels = []
    for path in [headless["png"],
                 os.path.join(PROOF, "wave27_llvmpipe.png")]:
        if os.path.exists(path):
            panels.append(Image.open(path).resize((320, 180)))
    for src, at in [(film_path, "0.5"), (track_mp4, "3")]:
        with tempfile.TemporaryDirectory() as td:
            frame = os.path.join(td, "mid.png")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", at,
                            "-i", src, "-frames:v", "1", frame],
                           check=True)
            panels.append(Image.open(frame).resize((320, 180)))
    sheet = Image.new("RGB", (320 * len(panels), 180))
    for i, panel in enumerate(panels):
        sheet.paste(panel, (320 * i, 0))
    contact = os.path.join(PROOF, "wave27_easyapi_a20_contact.png")
    sheet.save(contact)
    report["contact_png"] = contact
    report["elapsed_s"] = round(time.time() - t0, 1)
    report["ok"] = True
    out_json = os.path.join(PROOF, "wave27_easyapi_a20.json")
    with open(out_json, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(json.dumps({
        "ok": True, "elapsed_s": report["elapsed_s"],
        "ram_vs_main_ratio": report["rows"]["ram"]["vs_main"].get(
            "fork_over_main_median"),
        "idle_meets_target": report["rows"]["ram"]["idle"]["meets_target"],
        "llvmpipe": platform["llvmpipe_render"].get("gl_renderer"),
        "film_bytes": film["bytes"], "ablation": ablation,
        "tracking": report["advanced"]["A20-6_real_footage_tracking"]
        ["track"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
