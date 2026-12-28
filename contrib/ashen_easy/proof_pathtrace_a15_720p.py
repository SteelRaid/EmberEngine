"""A15 advanced proof: Rust path trace, 1280x720 denoised hero, unseen scene.

Scene (built only here, not default_scene/advanced_scene/the 320x180
proof_pathtrace_rust scene): a dusk "glass pavilion" -- copper torus mesh
(3,136 tris) framing a glass sphere, gold UV-sphere mesh, tinted glass
box, SSS/coat/sheen/thin-film spheres, two emissive MIS lamp spheres,
columns + stepped plinths + backdrop panel, ~90 scattered small spheres,
checker floor, bounded fog medium, warm sun disc + dusk sky gradient.
All of it renders through the Rust backend (backend="rust" is explicit;
a Python fallback would raise, not silently pass). Textures/HDRI are
deliberately absent: they force the Python loop (see
pathtrace._rust_render_blocker), so this hero does not claim them.

PREDECLARED BUDGET (written before the first 720p render of this scene;
basis: proof/pathtrace_rust.json at 320x180 -- adaptive cap-64 denoised
8.6 s, and 720p is 16x the pixels => ~138 s, plus margin for a heavier
scene and a shared/throttled CPU):
  * hero wall (Rust render + Rust AOVs + 'high' a-trous denoise) <= 300 s
  * peak RSS of this process (ru_maxrss / VmHWM)                 <= 768 MiB
  * whole script                                                 <= 420 s
The JSON reports pass/fail against these numbers as declared; they are
not adjusted after seeing the result.

Outputs (proof/): pathtrace_a15_720p.png (denoised hero, 1280x720),
pathtrace_a15_720p_noisy.png (same samples, denoiser off),
pathtrace_a15_720p_contact.png (noisy | denoised side by side),
pathtrace_a15_720p.json (budget, timings, peak RSS, rays, spp spend,
noise-residual and image stats, checks).

    python proof_pathtrace_a15_720p.py [--preview]

--preview renders 320x180 with the same settings for framing only;
it does not write the hero outputs or claim the budget.
"""
import argparse
import gc
import json
import math
import os
import random
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathtrace as pt  # noqa: E402
import denoiser as den  # noqa: E402

BUDGET = {
    "declared_before_hero_render": True,
    "basis": "320x180 adaptive cap64 denoised 8.6s (pathtrace_rust.json) "
             "x16 pixels = ~138s, + margin for heavier scene/shared CPU",
    "hero_wall_s_max": 300.0,
    "peak_rss_mib_max": 768.0,
    "script_wall_s_max": 420.0,
    "width": 1280, "height": 720,
    "spp_cap": 64, "adaptive": True, "adaptive_threshold": 0.02,
    "adaptive_min_spp": 8, "max_depth": 6, "clamp": 8.0,
    "seed": 20261228, "denoiser": "high", "backend": "rust",
    "threads": 4,
}
CAMERA = pt.Camera(eye=(4.7, -6.4, 3.1), target=(-0.1, 0.35, 1.1),
                   fov_deg=39)


def peak_rss_mib():
    """Peak RSS so far: max(ru_maxrss, VmHWM), MiB (Linux)."""
    vals = [resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0]
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    vals.append(int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(max(vals), 1)


def torus_mesh(center, ring_r, tube_r, material, seg=56, sides=28):
    """Torus facing the camera (ring in the XZ plane, axis = Y),
    smooth normals. seg*sides*2 triangles."""
    verts, normals, faces = [], [], []
    for i in range(seg):
        u = math.tau * i / seg
        for j in range(sides):
            v = math.tau * j / sides
            ring = ring_r + tube_r * math.cos(v)
            verts.append((center[0] + ring * math.cos(u),
                          center[1] + tube_r * math.sin(v),
                          center[2] + ring * math.sin(u)))
            normals.append((math.cos(v) * math.cos(u), math.sin(v),
                            math.cos(v) * math.sin(u)))
    for i in range(seg):
        for j in range(sides):
            a = i * sides + j
            b = ((i + 1) % seg) * sides + j
            c = ((i + 1) % seg) * sides + (j + 1) % sides
            d = i * sides + (j + 1) % sides
            faces.append((a, b, c, d))
    return pt.TriangleMesh(tuple(verts), tuple(faces), material,
                           normals=tuple(normals), name="torus")


def unseen_scene():
    spheres = [
        # Glass sphere framed by the torus; frosted + tinted companions.
        pt.Sphere((-0.2, 0.9, 2.05), 0.72,
                  pt.Material.glass("#e8f2ee", ior=1.5, roughness=0.02)),
        pt.Sphere((1.35, 1.55, 0.5), 0.5,
                  pt.Material.glass("#bcd8e8", ior=1.33, roughness=0.18,
                                    absorption=(0.25, 0.08, 0.02))),
        # Principled lobes in final pixels (Rust carries all of these).
        pt.Sphere((-2.15, -0.95, 0.78), 0.72,
                  pt.Material("#d98a6a", roughness=0.55, subsurface=0.85,
                              subsurface_color=(0.9, 0.4, 0.25))),
        pt.Sphere((-0.95, -1.55, 0.52), 0.5,
                  pt.Material("#8e1f2f", roughness=0.35, coat=1.0,
                              coat_roughness=0.06)),
        pt.Sphere((0.35, -1.75, 0.46), 0.44,
                  pt.Material("#4a3a7a", roughness=0.8, sheen=1.0,
                              sheen_color=(0.7, 0.6, 1.0))),
        pt.Sphere((1.45, -1.6, 0.4), 0.38,
                  pt.Material("#2a2e35", roughness=0.25, metallic=0.6,
                              thin_film=0.9, thin_film_thickness_nm=520)),
        pt.Sphere((3.05, -0.55, 0.62), 0.6,
                  pt.Material("#274156", roughness=0.45, metallic=0.25,
                              anisotropy=0.7)),
        # Two emissive MIS area lights (warm key, cool rim).
        pt.Sphere((-2.45, -1.25, 2.65), 0.2,
                  pt.Material("#ffffff", roughness=1.0,
                              emission=(14.0, 8.5, 3.5))),
        pt.Sphere((2.55, -1.05, 2.45), 0.16,
                  pt.Material("#ffffff", roughness=1.0,
                              emission=(3.0, 7.0, 13.0))),
    ]
    # Scattered small spheres: back rows + deterministic floor pebbles.
    palette = ("#b03a2e", "#2e6f8e", "#c9a227", "#4a7a4f", "#6b4a8e",
               "#c46a3a")
    for ix in range(13):
        for iy in range(2):
            spheres.append(pt.Sphere(
                (-3.0 + ix * 0.5, 2.75 + iy * 0.45, 0.14), 0.14,
                pt.Material(palette[(ix + 2 * iy) % len(palette)],
                            roughness=0.7)))
    rng = random.Random(15)
    for _ in range(64):
        r = rng.uniform(0.05, 0.11)
        spheres.append(pt.Sphere(
            (rng.uniform(-3.6, 3.6), rng.uniform(-2.6, 2.2), r), r,
            pt.Material(palette[rng.randrange(len(palette))],
                        roughness=rng.uniform(0.3, 0.9),
                        metallic=rng.choice((0.0, 0.0, 0.85)))))
    meshes = [
        torus_mesh((-0.2, 0.9, 2.05), 1.28, 0.32,
                   pt.Material("#c97a3e", roughness=0.3, metallic=0.35)),
        pt.uv_sphere_mesh((2.05, -0.75, 0.95), 0.88, segments=64,
                          rings=32,
                          material=pt.Material("#e0b83a", roughness=0.22,
                                               metallic=0.9)),
        pt.box_mesh((-1.55, 1.35, 0.62), (1.15, 1.15, 1.15),
                    pt.Material.glass("#cfe8d8", ior=1.52, roughness=0.04,
                                      absorption=(0.3, 0.08, 0.18))),
        # Backdrop panel, columns + capitals, stepped plinth, side blocks.
        pt.box_mesh((0, 4.1, 2.0), (11.0, 0.3, 4.0),
                    pt.Material("#3d6a72", roughness=0.9)),
        pt.box_mesh((0, 0.55, 0.14), (4.6, 2.6, 0.28),
                    pt.Material("#8a7f6d", roughness=0.85)),
        pt.box_mesh((0, 0.55, 0.36), (3.8, 2.0, 0.18),
                    pt.Material("#9c8f78", roughness=0.8)),
        pt.box_mesh((-3.35, 1.9, 0.45), (1.0, 1.0, 0.9),
                    pt.Material("#6d6252", roughness=0.9)),
        pt.box_mesh((3.35, 1.9, 0.45), (1.0, 1.0, 0.9),
                    pt.Material("#6d6252", roughness=0.9)),
    ]
    for x in (-3.35, 3.35):
        for y in (0.4, 2.6):
            meshes.append(pt.box_mesh(
                (x, y, 1.7), (0.42, 0.42, 3.4),
                pt.Material("#cfc4ae", roughness=0.75)))
            meshes.append(pt.box_mesh(
                (x, y, 3.52), (0.66, 0.66, 0.24),
                pt.Material("#b8a888", roughness=0.7)))
    return pt.Scene(
        spheres=spheres, meshes=meshes,
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material("#b5ab98", roughness=0.9),
                         checker=("#3a4048", 0.55))],
        sky_horizon=(0.92, 0.68, 0.5), sky_zenith=(0.22, 0.42, 0.75),
        sun_direction=(-0.5, -0.45, 0.75), sun_colour=(1.0, 0.82, 0.62),
        sun_power=3.4, sun_angle_deg=2.2,
        medium=pt.Medium(density=0.012, anisotropy=0.35,
                         box=((-5.5, -4.0, 0.0), (5.5, 5.0, 4.5))),
        backend="rust")


def image_stats(arr):
    """arr: (H,W,3) linear float. Noise proxy = median |neighbour diff|
    in log domain (falls when denoised; edges are a minority of pixels)."""
    import numpy as np
    lum = arr.mean(axis=2)
    log = np.log1p(np.maximum(arr, 0.0))
    dx = np.abs(np.diff(log, axis=1)).mean(axis=2)
    dy = np.abs(np.diff(log, axis=0)).mean(axis=2)
    q = np.clip((arr ** (1 / 2.2)) * 255, 0, 255).astype(np.uint8)
    return {
        "finite": bool(np.all(np.isfinite(arr))),
        "mean_rgb": [round(float(c), 4) for c in arr.mean(axis=(0, 1))],
        "luminance_p1_p50_p99": [round(float(v), 4) for v in
                                 np.percentile(lum, [1, 50, 99])],
        "clipped_pct_any_channel_gt1": round(
            float((arr > 1.0).any(axis=2).mean() * 100), 2),
        "unique_colours_gamma_quantised": int(
            len(np.unique(q.reshape(-1, 3), axis=0))),
        "noise_residual_median_abs_log_diff": round(
            float(np.median(np.concatenate([dx.ravel(), dy.ravel()]))), 5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    import numpy as np
    width, height = ((320, 180) if args.preview
                     else (BUDGET["width"], BUDGET["height"]))
    print(f"PREDECLARED BUDGET {json.dumps(BUDGET)}", flush=True)
    script_t0 = time.perf_counter()
    rss_start = peak_rss_mib()
    scene = unseen_scene()
    proof_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "proof")
    os.makedirs(proof_dir, exist_ok=True)
    report = {
        "area": "A15 pathtrace advanced",
        "scene": "unseen dusk glass pavilion: copper torus mesh + glass "
                 "sphere/box, gold mesh sphere, SSS/coat/sheen/thin-film/"
                 "anisotropy spheres, 2 emissive MIS lamps, columns/"
                 "steps/backdrop, 90 scattered spheres, checker, fog",
        "preview": args.preview, "size": [width, height],
        "budget_predeclared": BUDGET,
        "backend_info": pt.backend_info(),
        "bvh_stats": scene.bvh_stats(),
        "counts": {"spheres": len(scene.spheres),
                   "meshes": len(scene.meshes),
                   "triangles": len(scene.triangles),
                   "primitives": len(scene.primitives),
                   "planes": len(scene.planes),
                   "mis_lights": len(scene.lights)},
        "rss_mib_at_start": rss_start,
    }
    print(f"scene counts {report['counts']} bvh {report['bvh_stats']}",
          flush=True)

    hero_t0 = time.perf_counter()
    noisy = pt.render(scene, CAMERA, width=width, height=height,
                      spp=BUDGET["spp_cap"], max_depth=BUDGET["max_depth"],
                      seed=BUDGET["seed"], adaptive=True,
                      adaptive_threshold=BUDGET["adaptive_threshold"],
                      adaptive_min_spp=BUDGET["adaptive_min_spp"],
                      clamp=BUDGET["clamp"], backend="rust",
                      threads=BUDGET["threads"])
    render_s = time.perf_counter() - hero_t0
    assert noisy.backend == "rust", noisy.backend
    counts = np.asarray(noisy.sample_counts, dtype=np.float64)
    report["render"] = {
        "backend": noisy.backend, "threads": noisy.threads,
        "wall_s": round(render_s, 2),
        "elapsed_ms_reported": round(noisy.elapsed_ms),
        "rays": noisy.rays,
        "rays_per_second": round(noisy.rays / render_s),
        "mean_spp": round(float(counts.mean()), 2),
        "spp_min_p50_max": [int(counts.min()), int(np.median(counts)),
                            int(counts.max())],
        "pixels_at_cap_pct": round(
            float((counts >= BUDGET["spp_cap"]).mean() * 100), 2),
        "rss_mib_after_render": peak_rss_mib(),
    }
    print(f"render {report['render']}", flush=True)
    noisy_arr = np.asarray(noisy.pixels, dtype=np.float64).reshape(
        height, width, 3)
    report["noisy_stats"] = image_stats(noisy_arr)
    noisy_path = os.path.join(proof_dir, "pathtrace_a15_720p_noisy.png"
                              if not args.preview
                              else "pathtrace_a15_preview_noisy.png")
    pt.save_png(noisy, noisy_path)
    del noisy
    gc.collect()

    aov_t0 = time.perf_counter()
    aovs = pt.render_aovs(scene, CAMERA, width, height, backend="rust",
                          threads=BUDGET["threads"])
    albedo = np.asarray(aovs["albedo"], dtype=np.float64).reshape(
        height, width, 3)
    normal = np.asarray(aovs["normal"], dtype=np.float64).reshape(
        height, width, 3)
    depth = np.asarray(aovs["depth"], dtype=np.float64).reshape(
        height, width)
    del aovs
    gc.collect()
    aov_s = time.perf_counter() - aov_t0
    report["aovs"] = {
        "wall_s": round(aov_s, 2), "backend": "rust",
        "depth_finite_pct": round(
            float(np.isfinite(depth).mean() * 100), 2),
        "rss_mib_after_aovs": peak_rss_mib(),
    }

    den_t0 = time.perf_counter()
    clean_arr = den.denoise(noisy_arr, albedo=albedo, normal=normal,
                            depth=depth, quality=BUDGET["denoiser"])
    denoise_s = time.perf_counter() - den_t0
    del albedo, normal, depth
    gc.collect()
    hero_wall = time.perf_counter() - hero_t0
    report["denoise"] = {"quality": BUDGET["denoiser"],
                         "wall_s": round(denoise_s, 2),
                         "rss_mib_after_denoise": peak_rss_mib()}
    report["denoised_stats"] = image_stats(clean_arr)
    report["noise_residual_reduction_pct"] = round(
        100 * (1 - report["denoised_stats"]
               ["noise_residual_median_abs_log_diff"]
               / report["noisy_stats"]
               ["noise_residual_median_abs_log_diff"]), 1)

    hero = pt.Image(width, height,
                    [tuple(p) for p in clean_arr.reshape(-1, 3)],
                    backend="rust", denoiser=BUDGET["denoiser"])
    hero_path = os.path.join(proof_dir, "pathtrace_a15_720p.png"
                             if not args.preview
                             else "pathtrace_a15_preview.png")
    pt.save_png(hero, hero_path)
    del hero, clean_arr, noisy_arr
    gc.collect()

    # Contact: denoiser off | on, same samples, labelled.
    contact_path = None
    try:
        from PIL import Image, ImageDraw
        pw, ph = width // 2, height // 2
        sheet = Image.new("RGB", (2 * pw, ph + 22), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for i, (label, path) in enumerate((
                (f"noisy adaptive cap{BUDGET['spp_cap']} "
                 f"mean {report['render']['mean_spp']} spp", noisy_path),
                (f"denoised '{BUDGET['denoiser']}' a-trous + AOVs",
                 hero_path))):
            panel = Image.open(path).resize((pw, ph), Image.LANCZOS)
            sheet.paste(panel, (i * pw, 22))
            draw.text((i * pw + 8, 5), label, fill=(240, 240, 240))
        contact_path = os.path.join(
            proof_dir, "pathtrace_a15_720p_contact.png"
            if not args.preview else "pathtrace_a15_preview_contact.png")
        sheet.save(contact_path)
    except ImportError:
        pass

    script_wall = time.perf_counter() - script_t0
    report["hero_wall_s_render_plus_aov_plus_denoise"] = round(hero_wall, 2)
    report["script_wall_s"] = round(script_wall, 2)
    report["peak_rss_mib"] = peak_rss_mib()
    report["files"] = {"hero": os.path.basename(hero_path),
                       "noisy": os.path.basename(noisy_path),
                       "contact": (os.path.basename(contact_path)
                                   if contact_path else None)}
    report["checks"] = {
        "size_1280x720": [width, height] == [1280, 720],
        "backend_rust": report["render"]["backend"] == "rust",
        "hero_wall_within_budget":
            hero_wall <= BUDGET["hero_wall_s_max"],
        "peak_rss_within_budget":
            report["peak_rss_mib"] <= BUDGET["peak_rss_mib_max"],
        "script_wall_within_budget":
            script_wall <= BUDGET["script_wall_s_max"],
        "denoised_finite": report["denoised_stats"]["finite"],
        "noise_residual_reduced":
            report["noise_residual_reduction_pct"] > 0,
        "mean_spp_below_cap_adaptive_working":
            report["render"]["mean_spp"] < BUDGET["spp_cap"],
    }
    report["honest_limits"] = [
        "No independent high-spp 720p reference, so no PSNR-vs-reference "
        "claim at 720p (prior 320x180 ladder: denoised 8spp 23.66 dB, "
        "adaptive cap64 23.84 dB vs 384spp reference).",
        "No texture/HDRI/shader-graph materials: they force the Python "
        "loop, so a Rust hero cannot claim them.",
        "Denoiser is classical a-trous + AOVs, not OIDN/neural; "
        "caustics are plain path tracing at cap 64 spp.",
        "RAM is measured, not reduced (RAM phase is last); budget is "
        "for this process on this shared VM.",
    ]
    if not args.preview:
        out = os.path.join(proof_dir, "pathtrace_a15_720p.json")
        with open(out, "w") as fh:
            json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
