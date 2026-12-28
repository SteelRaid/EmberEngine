"""Wave16 A15 proof: pathtrace passes + compositor compose + external
HDRI/texture hero at 1280x720.

Closes the A15-720p hero's stated gap ("No texture/HDRI: they force
the Python loop"): this hero is Python-path *because* it loads an
external Radiance .hdr environment and external PNG albedo/roughness
textures from disk (authored deterministically by this script into
proof/, then loaded back through textures.load_environment /
load_texture -- local only, no downloads; sha256 recorded). It renders
same-sample light passes (diffuse/glossy/transmission/volume/emission/
environment, sum == beauty exactly), composes them through real
compositor Blend(add) nodes (identity + a relight), and finishes with
compositor Denoise(AOV guides) -> Glare -> ColorBalance -> Vignette.
A small ablation (env_strength=0 / textures removed) proves the
external files actually drive pixels, not just load.

PREDECLARED BUDGET (before the first 720p render; basis: 320x180
preview of this scene at cap6/depth5 took 123 s render on this shared
VM (load ~4 from parallel waves); final settings cap4/threshold0.06/
min2/depth4 + leaner geometry target ~0.35x that per pixel, x16
pixels for 720p, plus Python AOVs, compositor denoise/glare, EXR):
  * hero wall (render+AOVs+compose/grade) <= 900 s
  * peak RSS parent process               <= 1024 MiB
  * whole script                          <= 1080 s
Reported pass/fail as declared, not adjusted after the result.

Outputs (proof/): wave16_a15_env.hdr, wave16_a15_floor.png,
wave16_a15_sphere.png, wave16_a15_rough.png (external assets),
wave16_a15_hero.png (graded compose), wave16_a15_beauty_raw.png,
wave16_a15_relight.png, wave16_a15_passes_contact.png,
wave16_a15_passes.exr, wave16_a15.json.

    python proof_wave16_a15_passes_hero.py [--preview]
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pathtrace as pt  # noqa: E402
import textures as tx  # noqa: E402
import wave16_a15_pathtrace_passes as w16  # noqa: E402
from proof_pathtrace_a15_720p import torus_mesh, image_stats  # noqa: E402

BUDGET = {
    "declared_before_hero_render": True,
    "basis": "320x180 cap6/depth5 preview render 123s shared VM; "
             "cap4/thr0.06/depth4 leaner ~0.35x/px, x16 px + comp",
    "hero_wall_s_max": 900.0,
    "peak_rss_mib_max": 1024.0,
    "script_wall_s_max": 1080.0,
    "width": 1280, "height": 720,
    "spp_cap": 4, "adaptive": True, "adaptive_threshold": 0.06,
    "adaptive_min_spp": 2, "max_depth": 4, "clamp": 8.0,
    "seed": 20261228, "workers": 4, "denoise_quality": "high",
}
CAMERA = pt.Camera(eye=(4.7, -6.4, 3.1), target=(-0.1, 0.35, 1.1),
                   fov_deg=39)
HERE = os.path.dirname(os.path.abspath(__file__))
PROOF = os.path.join(HERE, "proof")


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


def children_peak_rss_mib():
    return round(resource.getrusage(
        resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 1)


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ---------------------------------------------------------------- assets
def author_assets():
    """Write external .hdr/PNG assets, then load them back from disk."""
    os.makedirs(PROOF, exist_ok=True)
    # Equirect HDRI 512x256: dusk gradient, HDR sun disc (~18x),
    # warm/cool window panels (reflections + env NEE directionality).
    w, h = 512, 256
    px = []
    sun = tx._uv_to_dir(0.30, 0.62)
    for y in range(h):
        v = 1.0 - (y + 0.5) / h
        lat = (v - 0.5) * math.pi
        t = min(1.0, max(0.0, 0.5 + 0.5 * math.sin(lat))) ** 0.7
        for x in range(w):
            u = (x + 0.5) / w
            d = tx._uv_to_dir(u, v)
            if d[2] >= 0:
                rgb = [0.95 + (0.18 - 0.95) * t,
                       0.55 + (0.32 - 0.55) * t,
                       0.30 + (0.72 - 0.30) * t]
            else:
                rgb = [0.16, 0.13, 0.11]
            if 0.58 < u < 0.74 and 0.55 < v < 0.88:      # warm panel
                rgb = [c + a for c, a in zip(rgb, (3.2, 1.4, 0.4))]
            if 0.86 < u < 0.97 and 0.45 < v < 0.80:      # cool panel
                rgb = [c + a for c, a in zip(rgb, (0.3, 0.9, 2.6))]
            cosang = sum(d[c] * sun[c] for c in range(3))
            if cosang > math.cos(math.radians(4.0)):
                f = ((cosang - math.cos(math.radians(4.0)))
                     / (1.0 - math.cos(math.radians(4.0)))) ** 2
                rgb = [rgb[0] + 18.0 * f, rgb[1] + 11.0 * f,
                       rgb[2] + 5.0 * f]
            px.append(tuple(rgb))
    hdr_path = os.path.join(PROOF, "wave16_a15_env.hdr")
    tx.EnvironmentTexture(w, h, px, name="wave16_a15_env").save_hdr(hdr_path)

    rng = np.random.default_rng(16)
    # Floor albedo 512x512: terracotta/teal diamond tiles + grout.
    yy, xx = np.mgrid[0:512, 0:512]
    diamond = ((xx // 64 + yy // 64) % 2).astype(bool)
    grout = (xx % 64 < 3) | (yy % 64 < 3)
    floor = np.zeros((512, 512, 3), dtype=np.uint8)
    floor[diamond] = (176, 92, 62)
    floor[~diamond] = (52, 104, 110)
    floor[grout] = (216, 204, 184)
    floor = np.clip(floor.astype(int)
                    + rng.integers(-14, 15, floor.shape), 0, 255
                    ).astype(np.uint8)
    floor_path = os.path.join(PROOF, "wave16_a15_floor.png")
    tx.Texture.from_numpy(floor).save(floor_path)
    # Hero sphere albedo 512x256: cream bands + teal dots; rough map.
    yy, xx = np.mgrid[0:256, 0:512]
    band = ((yy // 32) % 2).astype(bool)
    dots = ((xx % 64 - 32) ** 2 + (yy % 64 - 32) ** 2) < 18 ** 2
    sphere = np.zeros((256, 512, 3), dtype=np.uint8)
    sphere[band] = (232, 220, 196)
    sphere[~band] = (148, 52, 64)
    sphere[dots] = (38, 120, 128)
    sphere = np.clip(sphere.astype(int)
                     + rng.integers(-10, 11, sphere.shape), 0, 255
                     ).astype(np.uint8)
    sphere_path = os.path.join(PROOF, "wave16_a15_sphere.png")
    tx.Texture.from_numpy(sphere).save(sphere_path)
    rough = np.where(band, 90, 210).astype(np.uint8)
    rough_path = os.path.join(PROOF, "wave16_a15_rough.png")
    tx.Texture.from_numpy(rough[:, :, None].repeat(3, axis=2)).save(rough_path)

    env = tx.load_environment(hdr_path)
    floor_tex = tx.load_texture(floor_path)
    sphere_tex = tx.load_texture(sphere_path)
    rough_tex = tx.load_texture(rough_path, role="roughness")
    assets = {}
    for label, path, obj in (("env_hdr", hdr_path, env),
                             ("floor_png", floor_path, floor_tex),
                             ("sphere_png", sphere_path, sphere_tex),
                             ("rough_png", rough_path, rough_tex)):
        assets[label] = {"file": os.path.basename(path),
                         "bytes": os.path.getsize(path),
                         "sha256": sha256(path),
                         "size": [obj.width, obj.height],
                         "source_is_disk_path": obj.source == path}
    assets["env_hdr"]["max_radiance"] = round(env.max_radiance, 3)
    return env, floor_tex, sphere_tex, rough_tex, assets


def hero_scene(env, floor_tex, sphere_tex, rough_tex, *,
               use_env=True, use_textures=True):
    ft = floor_tex if use_textures else None
    st = sphere_tex if use_textures else None
    rt = rough_tex if use_textures else None
    spheres = [
        pt.Sphere((-0.2, 0.9, 2.05), 0.72,
                  pt.Material.glass("#e8f2ee", ior=1.5, roughness=0.02)),
        pt.Sphere((1.35, 1.55, 0.5), 0.5,
                  pt.Material.glass("#bcd8e8", ior=1.33, roughness=0.18,
                                    absorption=(0.25, 0.08, 0.02))),
        # Textured hero sphere (external albedo + roughness maps).
        pt.Sphere((-2.0, -1.0, 0.85), 0.85,
                  pt.Material("#ffffff", roughness=0.9, texture=st,
                              roughness_texture=rt)),
        pt.Sphere((0.35, -1.75, 0.46), 0.44,
                  pt.Material("#4a3a7a", roughness=0.8, sheen=1.0,
                              sheen_color=(0.7, 0.6, 1.0))),
        pt.Sphere((1.45, -1.6, 0.4), 0.38,
                  pt.Material("#2a2e35", roughness=0.25, metallic=0.6,
                              thin_film=0.9, thin_film_thickness_nm=520)),
        pt.Sphere((-2.45, -1.25, 2.65), 0.2,
                  pt.Material("#ffffff", roughness=1.0,
                              emission=(14.0, 8.5, 3.5))),
        pt.Sphere((2.55, -1.05, 2.45), 0.16,
                  pt.Material("#ffffff", roughness=1.0,
                              emission=(3.0, 7.0, 13.0))),
    ]
    palette = ("#b03a2e", "#2e6f8e", "#c9a227", "#4a7a4f", "#6b4a8e",
               "#c46a3a")
    rng = random.Random(16)
    for _ in range(20):
        r = rng.uniform(0.05, 0.11)
        spheres.append(pt.Sphere(
            (rng.uniform(-3.6, 3.6), rng.uniform(-2.6, 2.2), r), r,
            pt.Material(palette[rng.randrange(len(palette))],
                        roughness=rng.uniform(0.3, 0.9),
                        metallic=rng.choice((0.0, 0.0, 0.85)))))
    meshes = [
        torus_mesh((-0.2, 0.9, 2.05), 1.28, 0.32,
                   pt.Material("#c97a3e", roughness=0.3, metallic=0.35),
                   seg=40, sides=20),
        # Gold mesh sphere: HDRI reflection showcase.
        pt.uv_sphere_mesh((2.05, -0.75, 0.95), 0.88, segments=36,
                          rings=18,
                          material=pt.Material("#e0b83a", roughness=0.18,
                                               metallic=0.95)),
        pt.box_mesh((0, 0.55, 0.14), (4.6, 2.6, 0.28),
                    pt.Material("#8a7f6d", roughness=0.85)),
        # Finite backdrop wall: HDRI sky stays visible above/around.
        pt.box_mesh((0, 4.2, 1.35), (10.0, 0.3, 2.7),
                    pt.Material("#3d6a72", roughness=0.9)),
        pt.box_mesh((-3.35, 1.9, 0.45), (1.0, 1.0, 0.9),
                    pt.Material("#6d6252", roughness=0.9)),
        pt.box_mesh((3.35, 1.9, 0.45), (1.0, 1.0, 0.9),
                    pt.Material("#6d6252", roughness=0.9)),
    ]
    for x in (-3.35, 3.35):
        meshes.append(pt.box_mesh((x, 1.4, 1.7), (0.42, 0.42, 3.4),
                                  pt.Material("#cfc4ae", roughness=0.75)))
    return pt.Scene(
        spheres=spheres, meshes=meshes,
        planes=[
            pt.Plane((0, 0, 0), (0, 0, 1),
                     pt.Material("#ffffff", roughness=0.85, texture=ft),
                     uv_scale=0.35),
            # (No infinite backdrop plane: it would cover the HDRI
            # sky entirely and zero the environment pass.)
        ],
        environment=env if use_env else None,
        env_strength=1.25 if use_env else 0.0, env_rotation_deg=25.0,
        sky_horizon=(0.92, 0.68, 0.5), sky_zenith=(0.22, 0.42, 0.75),
        sun_direction=(-0.5, -0.45, 0.75), sun_colour=(1.0, 0.82, 0.62),
        sun_power=2.6, sun_angle_deg=2.2,
        medium=pt.Medium(density=0.007, anisotropy=0.35,
                         box=((-5.5, -4.0, 0.0), (5.5, 5.0, 4.5))),
        backend="auto")


def save_arr_png(arr, path):
    """ACES-ish tonemap + gamma (same curve as pathtrace.save_png),
    vectorised -- a 720p list-of-tuples Image costs ~120 MB."""
    from PIL import Image
    v = np.maximum(arr, 0.0)
    mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)
    out = np.clip(np.round(255.0 * np.minimum(1.0, mapped) ** (1 / 2.2)),
                  0, 255).astype(np.uint8)
    Image.fromarray(out).save(path)


def contact_sheet(bundle, path):
    from PIL import Image, ImageDraw
    panels = []
    for name in w16.PASS_NAMES:
        arr = bundle.passes[name]
        mean = float(arr.mean())
        exposure = 1.0 if mean >= 0.08 else min(40.0, 0.08 / max(mean, 1e-9))
        panels.append((f"{name} x{exposure:.1f}", arr * exposure))
    panels.append(("albedo", bundle.albedo))
    normal_vis = np.where(np.isfinite(bundle.depth)[..., None],
                          bundle.normal * 0.5 + 0.5, 0.0)
    panels.append(("normal", normal_vis))
    depth_vis = np.where(np.isfinite(bundle.depth),
                         1.0 - np.clip(bundle.depth / 14.0, 0, 1), 0.0)
    panels.append(("depth", np.repeat(depth_vis[..., None], 3, axis=2)))
    pw, ph = bundle.width // 3, bundle.height // 3
    sheet = Image.new("RGB", (3 * pw, 3 * (ph + 20)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    tmp = os.path.join(PROOF, "wave16_a15_panel_tmp.png")
    for i, (label, arr) in enumerate(panels):
        save_arr_png(np.maximum(arr, 0.0), tmp)
        panel = Image.open(tmp).resize((pw, ph), Image.LANCZOS)
        x0, y0 = (i % 3) * pw, (i // 3) * (ph + 20)
        sheet.paste(panel, (x0, y0 + 20))
        draw.text((x0 + 8, y0 + 5), label, fill=(240, 240, 240))
    sheet.save(path)
    os.remove(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    width, height = ((320, 180) if args.preview
                     else (BUDGET["width"], BUDGET["height"]))
    print(f"PREDECLARED BUDGET {json.dumps(BUDGET)}", flush=True)
    script_t0 = time.perf_counter()
    env, floor_tex, sphere_tex, rough_tex, assets = author_assets()
    print(f"assets {json.dumps(assets)}", flush=True)
    scene = hero_scene(env, floor_tex, sphere_tex, rough_tex)
    report = {
        "area": "A15 wave16 pathtrace passes + compositor + external "
                "HDRI/texture hero",
        "preview": args.preview, "size": [width, height],
        "budget_predeclared": BUDGET, "external_assets": assets,
        "counts": {"spheres": len(scene.spheres),
                   "meshes": len(scene.meshes),
                   "triangles": len(scene.triangles),
                   "primitives": len(scene.primitives),
                   "planes": len(scene.planes),
                   "mis_lights": len(scene.lights)},
        "rss_mib_at_start": peak_rss_mib(),
    }

    hero_t0 = time.perf_counter()
    bundle = w16.render_pass_bundle(
        scene, CAMERA, width, height, spp=BUDGET["spp_cap"],
        max_depth=BUDGET["max_depth"], seed=BUDGET["seed"],
        adaptive=True, adaptive_threshold=BUDGET["adaptive_threshold"],
        adaptive_min_spp=BUDGET["adaptive_min_spp"],
        clamp=BUDGET["clamp"], workers=BUDGET["workers"])
    render_s = time.perf_counter() - hero_t0
    report["render"] = {**bundle.meta, "wall_s_incl_aovs": round(render_s, 2),
                        "rss_mib_after_render": peak_rss_mib(),
                        "children_peak_rss_mib": children_peak_rss_mib()}
    report["reconstruction"] = bundle.reconstruction_error()
    report["pass_stats"] = bundle.pass_stats()
    print(f"render {report['render']}", flush=True)
    print(f"recon {report['reconstruction']}", flush=True)
    print(f"passes {json.dumps(report['pass_stats'])}", flush=True)

    comp_t0 = time.perf_counter()
    raw = w16.compose(bundle)
    compose_identity_err = float(np.abs(raw - bundle.beauty).max())
    gains = {"glossy": 1.8, "transmission": 1.6, "environment": 0.55,
             "emission": 1.3}
    hero = w16.compose(bundle, gains={"glossy": 1.25}, grade=True,
                       denoise_quality=BUDGET["denoise_quality"])
    relight = w16.compose(bundle, gains=gains, grade=True,
                          denoise_quality="balanced")
    comp_s = time.perf_counter() - comp_t0
    hero_wall = time.perf_counter() - hero_t0
    report["compose"] = {
        "identity_max_abs_err": compose_identity_err,
        "relight_gains": gains, "wall_s": round(comp_s, 2),
        "nodes": w16.describe()["compositor_nodes_used"],
        "rss_mib_after_compose": peak_rss_mib(),
    }
    report["raw_stats"] = image_stats(raw)
    report["hero_stats"] = image_stats(hero)
    report["noise_residual_reduction_pct"] = round(
        100 * (1 - report["hero_stats"]
               ["noise_residual_median_abs_log_diff"]
               / report["raw_stats"]
               ["noise_residual_median_abs_log_diff"]), 1)

    suffix = "_preview" if args.preview else ""
    paths = {k: os.path.join(PROOF, f"wave16_a15_{k}{suffix}.png")
             for k in ("hero", "beauty_raw", "relight")}
    save_arr_png(hero, paths["hero"])
    save_arr_png(raw, paths["beauty_raw"])
    save_arr_png(relight, paths["relight"])
    del hero, relight, raw
    gc.collect()
    contact_path = os.path.join(PROOF,
                                f"wave16_a15_passes_contact{suffix}.png")
    contact_sheet(bundle, contact_path)
    exr_path = os.path.join(PROOF, f"wave16_a15_passes{suffix}.exr")
    w16.save_exr(bundle, exr_path)
    import passes as _passes
    channels = _passes.read_exr(exr_path)
    exr_recon = float(np.abs(
        sum(channels[f"{n}.R"] for n in w16.PASS_NAMES)
        - channels["beauty.R"]).max())
    report["exr"] = {"file": os.path.basename(exr_path),
                     "bytes": os.path.getsize(exr_path),
                     "channels": len(channels),
                     "reconstruction_max_abs_err_R_float32": exr_recon}
    backend = bundle.meta["backend"]
    del channels, bundle, scene
    gc.collect()

    # Ablation at small size: external files must move pixels.
    abl = {}
    for label, kw in (("full", {}),
                      ("no_env", {"use_env": False}),
                      ("no_textures", {"use_textures": False})):
        b = w16.render_pass_bundle(
            hero_scene(env, floor_tex, sphere_tex, rough_tex, **kw),
            CAMERA, 160, 90, spp=3, max_depth=4, seed=7, workers=4)
        abl[label] = {"mean_rgb": [round(float(c), 4)
                                   for c in b.beauty.mean(axis=(0, 1))],
                      "albedo_std": round(float(b.albedo.std()), 4),
                      "environment_pass_mean": round(
                          float(b.passes["environment"].mean()), 5)}
        if label == "full":
            full_beauty = b.beauty
        else:
            abl[label]["mean_abs_diff_vs_full"] = round(
                float(np.abs(b.beauty - full_beauty).mean()), 4)
    report["ablation_160x90_spp3"] = abl
    print(f"ablation {json.dumps(abl)}", flush=True)

    script_wall = time.perf_counter() - script_t0
    report["hero_wall_s_render_aov_compose"] = round(hero_wall, 2)
    report["script_wall_s"] = round(script_wall, 2)
    report["peak_rss_mib"] = peak_rss_mib()
    report["children_peak_rss_mib"] = children_peak_rss_mib()
    report["files"] = {k: os.path.basename(v) for k, v in paths.items()}
    report["files"]["contact"] = os.path.basename(contact_path)
    report["files"]["exr"] = os.path.basename(exr_path)
    report["checks"] = {
        "size_1280x720": [width, height] == [1280, 720],
        "backend_python_hdri_texture": backend == "python",
        "passes_sum_to_beauty_1e-9":
            report["reconstruction"]["max_abs"] < 1e-9,
        "compose_identity_1e-9": compose_identity_err < 1e-9,
        "all_six_passes_nonzero": all(
            s["nonzero_pct"] > 0 and s["energy_share_pct"] > 0
            for s in report["pass_stats"].values()),
        "external_hdr_hdr_range": assets["env_hdr"]["max_radiance"] > 4.0,
        "external_sources_are_disk_paths": all(
            a["source_is_disk_path"] for a in assets.values()),
        "ablation_env_moves_pixels":
            abl["no_env"]["mean_abs_diff_vs_full"] > 0.01,
        "ablation_textures_move_pixels":
            abl["no_textures"]["mean_abs_diff_vs_full"] > 0.01
            and abs(abl["full"]["albedo_std"]
                    - abl["no_textures"]["albedo_std"]) > 0.02,
        "exr_reconstructs_float32": exr_recon < 1e-4,
        "hero_finite": report["hero_stats"]["finite"],
        "noise_residual_reduced":
            report["noise_residual_reduction_pct"] > 0,
        "hero_wall_within_budget": hero_wall <= BUDGET["hero_wall_s_max"],
        "peak_rss_within_budget":
            report["peak_rss_mib"] <= BUDGET["peak_rss_mib_max"],
        "script_wall_within_budget":
            script_wall <= BUDGET["script_wall_s_max"],
    }
    report["honest_limits"] = [
        "External assets are authored deterministically by this script "
        "and loaded from disk (local only, no downloaded HDRI/texture); "
        "the file-format/load/sample path is the real one.",
        "HDRI/texture/passes force the Python path: no Rust speed claim "
        "for this hero; adaptive cap4 spp + denoise, not a clean "
        "high-spp reference, so no PSNR claim.",
        "Pass attribution is Cycles-collapsed first-lobe; no "
        "direct/indirect split, per-light groups or cryptomatte.",
        "Denoise/glare are classical compositor nodes, not OIDN; "
        "caustics are plain path tracing at cap4 spp.",
        "RSS is parent peak + max terminated child (workers); RAM "
        "measured, not reduced (RAM phase last).",
    ]
    if not args.preview:
        with open(os.path.join(PROOF, "wave16_a15.json"), "w") as fh:
            json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
