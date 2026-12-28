"""Wave17 A15 sub3: Cycles-class sampling -- high-spp reference PSNR.

Fills the honest-limit gap in proof_pathtrace_a15_720p.py ("no independent
high-spp reference, so no PSNR-vs-reference claim"). Same unseen dusk
glass-pavilion scene/camera, Rust backend explicit (fallback raises).

Method (stated crop + hero):
  * PSNR ladder on a stated 640x360 crop-equivalent frame (half-linear /
    quarter-area of the 1280x720 hero, same camera/scene -- render() has
    no sub-rectangle crop, so this is a same-framing smaller frame, NOT a
    pixel crop of the hero; PSNR numbers apply to 640x360 only).
  * Reference = average of two independent 256-spp fixed renders
    (seeds 777001/777002, disjoint from every candidate seed) = 512 spp.
    Split-half difference estimates the reference's own noise floor:
    Var(full512) = Var(halfA-halfB)/4, reported as a PSNR ceiling so
    candidate scores near it are read as reference-limited.
  * Candidates (seed 20261228): fixed 8/16/64 spp, adaptive cap64
    (thr 0.02, min 8 -- the hero settings), adaptive cap128 (thr 0.01,
    min 8); each scored raw and after 'high' a-trous denoise with
    albedo/normal/depth AOVs. Metrics vs reference: linear PSNR (peak =
    reference 99.9th-pct luminance), clipped-[0,1] PSNR (peak 1), RMSE,
    SSIM (clipped), mean bias.
  * Hero: fresh full 1280x720 adaptive cap64 + denoise (timing/RSS only;
    no 720p PSNR is claimed -- there is no 720p reference).

PREDECLARED BUDGET (before any wave17 render; basis: prior 720p hero
171.5 s at mean 53.56 spp, denoise 27.2 s, AOVs 6.2 s, peak RSS 537 MiB):
  crop ref 512spp ~410 s, crop candidates+denoises ~280 s, hero ~205 s
  => ladder <= 1000 s, hero <= 360 s, script <= 1500 s, peak RSS <= 1024 MiB.
Reported pass/fail as declared; not adjusted after seeing results.

Outputs (proof/): wave17_a15psnr_reference.png/.npy (linear float32),
wave17_a15psnr_fixed16_raw.png, wave17_a15psnr_fixed16_denoised.png,
wave17_a15psnr_adaptive64_raw.png, wave17_a15psnr_adaptive64_denoised.png,
wave17_a15psnr_hero720p.png, wave17_a15psnr_hero720p_raw.png,
wave17_a15psnr_contact.png, wave17_a15psnr.json

    python proof_wave17_a15psnr.py
"""
import gc
import json
import math
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathtrace as pt  # noqa: E402
import denoiser as den  # noqa: E402
from proof_pathtrace_a15_720p import CAMERA, unseen_scene  # noqa: E402

BUDGET = {
    "declared_before_render": True,
    "basis": "prior 720p hero 171.5s @ mean53.56spp, denoise 27.2s, "
             "AOV 6.2s, RSS 537MiB (pathtrace_a15_720p.json); crop=1/4px",
    "ladder_wall_s_max": 1000.0,
    "hero_wall_s_max": 360.0,
    "script_wall_s_max": 1500.0,
    "peak_rss_mib_max": 1024.0,
    "crop_width": 640, "crop_height": 360,
    "hero_width": 1280, "hero_height": 720,
    "reference_spp_total": 512, "reference_half_spp": 256,
    "reference_seeds": [777001, 777002],
    "candidate_seed": 20261228,
    "max_depth": 6, "clamp": 8.0, "threads": 4, "backend": "rust",
    "denoiser": "high",
}
CANDIDATES = [
    # name, spp(cap), adaptive, threshold, min_spp
    ("fixed8", 8, False, None, None),
    ("fixed16", 16, False, None, None),
    ("fixed64", 64, False, None, None),
    ("adaptive_cap64_thr0.02", 64, True, 0.02, 8),
    ("adaptive_cap128_thr0.01", 128, True, 0.01, 8),
]


# --- pure metric helpers (unit-tested in tests/test_wave17_a15psnr.py) ---
def mse(a, b):
    import numpy as np
    return float(np.mean((np.asarray(a, dtype=np.float64)
                          - np.asarray(b, dtype=np.float64)) ** 2))


def psnr_from_mse(mse_value, peak):
    if mse_value == 0.0:
        return float("inf")
    return 10.0 * math.log10(peak * peak / mse_value)


def split_half_reference_mse(half_a, half_b):
    """Estimated MSE of the averaged reference vs the true image.

    half_a/half_b: independent equal-spp estimates, each variance v per
    channel. Var(a-b) = 2v; Var((a+b)/2) = v/2 = Var(a-b)/4.
    """
    return mse(half_a, half_b) / 4.0


def score(candidate, reference, peak):
    """All metrics of candidate vs reference (linear HDR arrays)."""
    import numpy as np
    cand = np.asarray(candidate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    m = mse(cand, ref)
    clipped_mse = mse(np.clip(cand, 0, 1), np.clip(ref, 0, 1))
    return {
        "psnr_linear_db": round(psnr_from_mse(m, peak), 3),
        "psnr_clipped01_db": round(psnr_from_mse(clipped_mse, 1.0), 3),
        "rmse_linear": round(math.sqrt(m), 6),
        "ssim_clipped01": round(den.ssim(cand, ref), 5),
        "mean_bias_rgb": [round(float(v), 6)
                          for v in (cand - ref).mean(axis=(0, 1))],
        "finite": bool(np.all(np.isfinite(cand))),
    }


def peak_rss_mib():
    vals = [resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0]
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    vals.append(int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(max(vals), 1)


def render_arr(scene, width, height, spp, seed, adaptive=False,
               threshold=0.02, min_spp=8):
    """One Rust render -> (float32 HxWx3 array, info dict)."""
    import numpy as np
    t0 = time.perf_counter()
    img = pt.render(scene, CAMERA, width=width, height=height, spp=spp,
                    max_depth=BUDGET["max_depth"], seed=seed,
                    adaptive=adaptive, adaptive_threshold=threshold,
                    adaptive_min_spp=min_spp, clamp=BUDGET["clamp"],
                    backend="rust", threads=BUDGET["threads"])
    wall = time.perf_counter() - t0
    assert img.backend == "rust", img.backend
    arr = np.asarray(img.pixels, dtype=np.float32).reshape(height, width, 3)
    counts = np.asarray(img.sample_counts, dtype=np.float64)
    info = {
        "wall_s": round(wall, 2), "rays": img.rays,
        "rays_per_second": round(img.rays / wall) if wall else None,
        "mean_spp": round(float(counts.mean()), 2),
        "spp_min_p50_p95_max": [int(counts.min()),
                                int(np.median(counts)),
                                int(np.percentile(counts, 95)),
                                int(counts.max())],
        "pixels_at_cap_pct": round(float((counts >= spp).mean() * 100), 2),
    }
    del img
    gc.collect()
    return arr, info


def aovs_arr(scene, width, height):
    import numpy as np
    t0 = time.perf_counter()
    aovs = pt.render_aovs(scene, CAMERA, width, height, backend="rust",
                          threads=BUDGET["threads"])
    out = {k: np.asarray(aovs[k], dtype=np.float64).reshape(
        (height, width, 3) if k != "depth" else (height, width))
        for k in ("albedo", "normal", "depth")}
    del aovs
    gc.collect()
    return out, round(time.perf_counter() - t0, 2)


def save_arr_png(arr, path):
    h, w = arr.shape[:2]
    import numpy as np
    img = pt.Image(w, h, [tuple(p) for p in
                          arr.reshape(-1, 3).astype(np.float64)],
                   backend="rust")
    pt.save_png(img, path)
    del img
    gc.collect()


def main():
    import argparse
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-reference", action="store_true",
                    help="load proof/wave17_a15psnr_reference.npy + "
                         "wave17_a15psnr_reference.json checkpoint "
                         "(written after the reference halves render) "
                         "instead of re-rendering the 512spp reference")
    args = ap.parse_args()
    print(f"PREDECLARED BUDGET {json.dumps(BUDGET)}", flush=True)
    script_t0 = time.perf_counter()
    proof_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "proof")
    os.makedirs(proof_dir, exist_ok=True)
    scene = unseen_scene()
    cw, ch = BUDGET["crop_width"], BUDGET["crop_height"]
    report = {
        "area": "A15 wave17 Cycles-class sampling PSNR",
        "scene": "same unseen dusk glass pavilion as "
                 "proof_pathtrace_a15_720p.py (imported, not rebuilt)",
        "budget_predeclared": BUDGET,
        "backend_info": pt.backend_info(),
        "counts": {"spheres": len(scene.spheres),
                   "meshes": len(scene.meshes),
                   "triangles": len(scene.triangles),
                   "primitives": len(scene.primitives),
                   "mis_lights": len(scene.lights)},
        "rss_mib_at_start": peak_rss_mib(),
        "method": {
            "crop": f"{cw}x{ch} same-framing quarter-area frame "
                    "(no sub-rectangle crop in render()); PSNR is "
                    "640x360-only, hero720p has no PSNR claim",
            "reference": "mean of 2 independent fixed 256spp renders, "
                          "seeds disjoint from candidates = 512spp",
            "candidate_seed_shared": "candidates share one seed "
                                     "(correlated with each other, "
                                     "independent of reference)",
            "psnr_linear_peak": "reference 99.9th-pct luminance",
        },
    }

    # ---- reference: two independent halves (or checkpoint resume) ----
    ladder_t0 = time.perf_counter()
    ref_npy = os.path.join(proof_dir, "wave17_a15psnr_reference.npy")
    ref_sidecar = os.path.join(proof_dir,
                               "wave17_a15psnr_reference.json")
    resumed_ref_wall = 0.0
    if args.resume_reference:
        with open(ref_sidecar) as fh:
            saved = json.load(fh)
        reference = np.load(ref_npy).astype(np.float64)
        assert reference.shape == (ch, cw, 3), reference.shape
        report["reference"] = saved["reference"]
        report["reference"]["resumed_from_checkpoint"] = saved.get(
            "provenance", "checkpoint sidecar")
        resumed_ref_wall = saved["reference_wall_s"]
        peak = report["reference"]["psnr_peak_p999_luminance"]
        print(f"reference resumed from checkpoint "
              f"(original wall {resumed_ref_wall}s) "
              f"{report['reference']}", flush=True)
        ref32 = reference.astype(np.float32)
        halves = None
    else:
        halves, half_infos = [], []
        for seed in BUDGET["reference_seeds"]:
            arr, info = render_arr(scene, cw, ch,
                                   BUDGET["reference_half_spp"], seed)
            info["seed"] = seed
            halves.append(arr)
            half_infos.append(info)
            print(f"ref half seed={seed} {info}", flush=True)
        reference = ((halves[0].astype(np.float64)
                      + halves[1].astype(np.float64)) / 2.0)
        peak = float(np.percentile(reference.mean(axis=2), 99.9))
        ref_mse_est = split_half_reference_mse(halves[0], halves[1])
        report["reference"] = {
            "size": [cw, ch], "spp_total": BUDGET["reference_spp_total"],
            "halves": half_infos,
            "psnr_peak_p999_luminance": round(peak, 4),
            "half_vs_half_psnr_linear_db": round(
                psnr_from_mse(mse(halves[0], halves[1]), peak), 3),
            "estimated_reference_mse": ref_mse_est,
            "estimated_reference_psnr_ceiling_db": round(
                psnr_from_mse(ref_mse_est, peak), 3),
            "mean_rgb": [round(float(c), 4)
                         for c in reference.mean(axis=(0, 1))],
            "finite": bool(np.all(np.isfinite(reference))),
        }
        print(f"reference {report['reference']}", flush=True)
        ref32 = reference.astype(np.float32)
        np.save(os.path.join(proof_dir, "wave17_a15psnr_reference.npy"), ref32)
        save_arr_png(ref32, os.path.join(
            proof_dir, "wave17_a15psnr_reference.png"))
        with open(ref_sidecar, "w") as fh:
            json.dump({"reference": report["reference"],
                       "reference_wall_s": round(
                           sum(h["wall_s"] for h in half_infos), 2),
                       "provenance": "checkpoint written by "
                                     "proof_wave17_a15psnr.py after "
                                     "rendering both halves"},
                      fh, indent=2)
        del halves
        gc.collect()

    # ---- crop AOVs once, shared by every denoised candidate ----
    aovs, aov_s = aovs_arr(scene, cw, ch)
    report["crop_aovs_wall_s"] = aov_s

    # ---- candidate ladder ----
    ladder = {}
    keep = {}  # arrays retained for contact sheet / PNGs
    for name, spp, adaptive, thr, min_spp in CANDIDATES:
        arr, info = render_arr(
            scene, cw, ch, spp, BUDGET["candidate_seed"],
            adaptive=adaptive, threshold=thr or 0.02,
            min_spp=min_spp or 8)
        raw = score(arr, reference, peak)
        t0 = time.perf_counter()
        clean = den.denoise(arr.astype(np.float64), albedo=aovs["albedo"],
                            normal=aovs["normal"], depth=aovs["depth"],
                            quality=BUDGET["denoiser"])
        denoise_s = round(time.perf_counter() - t0, 2)
        denoised = score(clean, reference, peak)
        entry = {
            "spp_cap": spp, "adaptive": adaptive,
            "adaptive_threshold": thr, "adaptive_min_spp": min_spp,
            "render": info, "denoise_wall_s": denoise_s,
            "raw": raw, "denoised": denoised,
            "denoise_psnr_gain_db": round(
                denoised["psnr_linear_db"] - raw["psnr_linear_db"], 3),
            "denoised_psnr_per_mean_spp": round(
                denoised["psnr_linear_db"] / info["mean_spp"], 4),
        }
        ladder[name] = entry
        print(f"{name}: mean_spp={info['mean_spp']} wall={info['wall_s']}s "
              f"raw={raw['psnr_linear_db']}dB "
              f"denoised={denoised['psnr_linear_db']}dB "
              f"gain={entry['denoise_psnr_gain_db']}dB", flush=True)
        if name in ("fixed16", "adaptive_cap64_thr0.02"):
            keep[name + "_raw"] = arr
            keep[name + "_denoised"] = clean.astype(np.float32)
        del arr, clean
        gc.collect()
    del aovs
    gc.collect()
    report["ladder"] = ladder
    ladder_wall = (time.perf_counter() - ladder_t0) + resumed_ref_wall
    report["ladder_wall_s"] = round(ladder_wall, 2)
    report["ladder_wall_note"] = (
        "includes original reference-halves wall from checkpoint"
        if resumed_ref_wall else "single uninterrupted run")

    # Adaptive efficiency, stated as spend-vs-quality deltas.
    f64 = ladder["fixed64"]
    a64 = ladder["adaptive_cap64_thr0.02"]
    a128 = ladder["adaptive_cap128_thr0.01"]
    report["adaptive_efficiency"] = {
        "adaptive_cap64_vs_fixed64": {
            "mean_spp": [a64["render"]["mean_spp"],
                         f64["render"]["mean_spp"]],
            "spp_saving_pct": round(100 * (1 - a64["render"]["mean_spp"]
                                           / f64["render"]["mean_spp"]), 1),
            "wall_s": [a64["render"]["wall_s"], f64["render"]["wall_s"]],
            "raw_psnr_delta_db": round(
                a64["raw"]["psnr_linear_db"]
                - f64["raw"]["psnr_linear_db"], 3),
            "denoised_psnr_delta_db": round(
                a64["denoised"]["psnr_linear_db"]
                - f64["denoised"]["psnr_linear_db"], 3),
        },
        "adaptive_cap128_vs_fixed64": {
            "mean_spp": [a128["render"]["mean_spp"],
                         f64["render"]["mean_spp"]],
            "wall_s": [a128["render"]["wall_s"], f64["render"]["wall_s"]],
            "raw_psnr_delta_db": round(
                a128["raw"]["psnr_linear_db"]
                - f64["raw"]["psnr_linear_db"], 3),
            "denoised_psnr_delta_db": round(
                a128["denoised"]["psnr_linear_db"]
                - f64["denoised"]["psnr_linear_db"], 3),
        },
        "fixed16_denoised_vs_fixed64_raw_psnr_delta_db": round(
            ladder["fixed16"]["denoised"]["psnr_linear_db"]
            - f64["raw"]["psnr_linear_db"], 3),
    }

    for key, fname in (("fixed16_raw", "wave17_a15psnr_fixed16_raw.png"),
                       ("fixed16_denoised",
                        "wave17_a15psnr_fixed16_denoised.png"),
                       ("adaptive_cap64_thr0.02_raw",
                        "wave17_a15psnr_adaptive64_raw.png"),
                       ("adaptive_cap64_thr0.02_denoised",
                        "wave17_a15psnr_adaptive64_denoised.png")):
        save_arr_png(keep[key], os.path.join(proof_dir, fname))

    # ---- hero 1280x720 adaptive cap64 + denoise (no PSNR claim) ----
    hw, hh = BUDGET["hero_width"], BUDGET["hero_height"]
    hero_t0 = time.perf_counter()
    hero_raw, hero_info = render_arr(
        scene, hw, hh, 64, BUDGET["candidate_seed"], adaptive=True,
        threshold=0.02, min_spp=8)
    save_arr_png(hero_raw, os.path.join(
        proof_dir, "wave17_a15psnr_hero720p_raw.png"))
    hero_aovs, hero_aov_s = aovs_arr(scene, hw, hh)
    t0 = time.perf_counter()
    hero_clean = den.denoise(hero_raw.astype(np.float64),
                             albedo=hero_aovs["albedo"],
                             normal=hero_aovs["normal"],
                             depth=hero_aovs["depth"],
                             quality=BUDGET["denoiser"])
    hero_denoise_s = round(time.perf_counter() - t0, 2)
    del hero_aovs, hero_raw
    gc.collect()
    save_arr_png(hero_clean.astype(np.float32), os.path.join(
        proof_dir, "wave17_a15psnr_hero720p.png"))
    hero_wall = time.perf_counter() - hero_t0
    report["hero720p"] = {
        "size": [hw, hh], "render": hero_info,
        "aovs_wall_s": hero_aov_s, "denoise_wall_s": hero_denoise_s,
        "wall_s_total": round(hero_wall, 2),
        "finite": bool(np.all(np.isfinite(hero_clean))),
        "mean_rgb": [round(float(c), 4)
                     for c in hero_clean.mean(axis=(0, 1))],
        "psnr": None,
        "psnr_note": "no 720p reference rendered; PSNR ladder is "
                     "640x360 only",
    }
    print(f"hero720p {report['hero720p']}", flush=True)
    del hero_clean
    gc.collect()

    # ---- contact sheet: reference | fixed16 raw/denoised |
    #      adaptive64 denoised | amplified |error| of adaptive64 denoised
    contact = None
    try:
        from PIL import Image, ImageDraw
        err = np.abs(keep["adaptive_cap64_thr0.02_denoised"]
                     .astype(np.float64) - reference)
        err_img = pt.Image(cw, ch, [tuple(p) for p in
                                    (err * 6.0).reshape(-1, 3)],
                           backend="rust")
        err_path = os.path.join(proof_dir,
                                "wave17_a15psnr_error_x6.png")
        pt.save_png(err_img, err_path)
        del err, err_img
        panels = [
            (f"reference 512spp ({cw}x{ch})",
             "wave17_a15psnr_reference.png"),
            (f"fixed16 raw {ladder['fixed16']['raw']['psnr_linear_db']}dB",
             "wave17_a15psnr_fixed16_raw.png"),
            ("fixed16 denoised "
             f"{ladder['fixed16']['denoised']['psnr_linear_db']}dB",
             "wave17_a15psnr_fixed16_denoised.png"),
            ("adaptive cap64 denoised "
             f"mean{a64['render']['mean_spp']}spp "
             f"{a64['denoised']['psnr_linear_db']}dB",
             "wave17_a15psnr_adaptive64_denoised.png"),
            ("|adaptive64 denoised - ref| x6",
             "wave17_a15psnr_error_x6.png"),
            (f"hero 1280x720 adaptive cap64 denoised "
             f"mean{hero_info['mean_spp']}spp (no PSNR)",
             "wave17_a15psnr_hero720p.png"),
        ]
        pw, ph, cols = 426, 240, 3
        rows = math.ceil(len(panels) / cols)
        sheet = Image.new("RGB", (cols * pw, rows * (ph + 22)),
                          (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for i, (label, fname) in enumerate(panels):
            x, y = (i % cols) * pw, (i // cols) * (ph + 22)
            panel = Image.open(os.path.join(proof_dir, fname)).resize(
                (pw, ph), Image.LANCZOS)
            sheet.paste(panel, (x, y + 22))
            draw.text((x + 8, y + 5), label, fill=(240, 240, 240))
        contact = "wave17_a15psnr_contact.png"
        sheet.save(os.path.join(proof_dir, contact))
    except ImportError:
        pass
    del keep, reference, ref32
    gc.collect()

    script_wall = (time.perf_counter() - script_t0) + resumed_ref_wall
    report["script_wall_s"] = round(script_wall, 2)
    report["peak_rss_mib"] = peak_rss_mib()
    report["files"] = {
        "reference_png": "wave17_a15psnr_reference.png",
        "reference_npy": "wave17_a15psnr_reference.npy",
        "fixed16_raw": "wave17_a15psnr_fixed16_raw.png",
        "fixed16_denoised": "wave17_a15psnr_fixed16_denoised.png",
        "adaptive64_raw": "wave17_a15psnr_adaptive64_raw.png",
        "adaptive64_denoised": "wave17_a15psnr_adaptive64_denoised.png",
        "error_x6": "wave17_a15psnr_error_x6.png",
        "hero720p": "wave17_a15psnr_hero720p.png",
        "hero720p_raw": "wave17_a15psnr_hero720p_raw.png",
        "contact": contact,
    }
    report["checks"] = {
        "reference_finite_512spp": report["reference"]["finite"],
        "reference_ceiling_above_best_candidate": (
            report["reference"]["estimated_reference_psnr_ceiling_db"]
            > max(e["denoised"]["psnr_linear_db"]
                  for e in ladder.values())),
        "denoise_gain_positive_low_spp_fixed8_16": (
            ladder["fixed8"]["denoise_psnr_gain_db"] > 0
            and ladder["fixed16"]["denoise_psnr_gain_db"] > 0),
        "denoise_bias_plateau_documented_high_spp": (
            # Measured, not a pass/fail quality gate: 'high' a-trous
            # denoised PSNR plateaus ~37.6-37.8dB regardless of spp, so
            # at 64spp-class raw quality it is a net PSNR loss. This
            # check records that the proof measured and reported it.
            ladder["fixed64"]["denoise_psnr_gain_db"] < 0
            and a64["denoise_psnr_gain_db"] < 0),
        "psnr_monotonic_fixed_raw_8_16_64": (
            ladder["fixed8"]["raw"]["psnr_linear_db"]
            < ladder["fixed16"]["raw"]["psnr_linear_db"]
            < ladder["fixed64"]["raw"]["psnr_linear_db"]),
        "adaptive_mean_spp_below_cap": (
            a64["render"]["mean_spp"] < 64
            and a128["render"]["mean_spp"] < 128),
        "hero_1280x720_finite": report["hero720p"]["finite"],
        "ladder_within_budget": ladder_wall
        <= BUDGET["ladder_wall_s_max"],
        "hero_within_budget": hero_wall <= BUDGET["hero_wall_s_max"],
        "script_within_budget": script_wall
        <= BUDGET["script_wall_s_max"],
        "peak_rss_within_budget": report["peak_rss_mib"]
        <= BUDGET["peak_rss_mib_max"],
    }
    report["honest_limits"] = [
        "PSNR ladder is 640x360 same-framing, not a pixel crop of and "
        "not transferable as a number to the 1280x720 hero (no 720p "
        "reference; hero is timing/RSS/visual only).",
        "Reference is 512spp, not ground truth: its own estimated "
        "PSNR ceiling is reported; candidate scores approaching it "
        "are reference-noise-limited. Clamp=8.0 biases every render "
        "including the reference the same way (firefly clamp).",
        "Denoiser bias plateau: 'high' a-trous denoised PSNR is "
        "~37.6-37.8dB at every spp tested, so it gains at 8/16spp but "
        "LOSES ~3-3.8dB vs raw at 64spp-class quality (albedo-demod/"
        "log-domain bias dominates once noise is low). Recommendation: "
        "denoise only low-spp (<=16) renders, or add spp-aware "
        "strength/blend; the 720p hero denoised PNG is smoother but, "
        "by this ladder, likely lower-PSNR than its raw twin.",
        "Denoiser is classical a-trous + AOVs, not OIDN/neural; "
        "adaptive stop is luminance-stderr only (Cycles also uses "
        "per-pixel noise estimation with denoiser-aware passes).",
        "Candidates share one seed; timings on a shared VM with "
        "threads=4, RSS is this process peak only.",
    ]
    out = os.path.join(proof_dir, "wave17_a15psnr.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
