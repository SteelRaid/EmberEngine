"""Wave16 A12 liquid refraction hero: >=720p on/off + param sweeps.

Closes the A12 recorded limit ("pbr_raster has no
refraction/transmission, water does not bend light") for the raster
path: a real FLIP splash (viscosity param on) with marching-cubes
surface, rendered twice at 1280x720 from one camera -- refraction
OFF (liquid as glossy opaque PBR, the old A12 look) vs ON
(``wave16_a12liquid`` Snell screen-space refraction over the
background render, measured front-to-back thickness Beer-Lambert,
exact dielectric Fresnel, depth guard).  Striped backdrop + coloured
spheres behind the splash make the bend visible and measurable;
identical bloom/ACES is applied to both after compositing.

PREDECLARED BUDGET (declared here before any run; JSON reports
pass/fail against exactly these numbers):
    resolution      1280x720 both frames    wall time  <= 240 s
    peak RSS        <= 1536 MiB             liquid     >= 10000 particles
    liquid mask     >= 8% of frame          mean bend  >= 3 px
    on-vs-off       mean |diff| in mask >= 0.03 (0..1 scale)
                    mean |diff| outside mask <= 0.01

Sweeps (small renders / small sims, same code paths): thickness and
IOR vs mean bend, attenuation distance vs transmittance, pressure
ambient vs +10 MPa vs IOR_eff (physical, tiny), viscosity vs dam
front/kinetic energy.

Run:  python3 proof_wave16_a12liquid.py
Out:  proof/wave16_a12liquid_on.png / _off.png / _contact.png / .json
"""
from __future__ import annotations

import json
import math
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from .liquid_surface import FoamSpray, surface_mesh
    from .pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                             PBRMaterial, Scene, aces_tonemap, bloom_pass,
                             box, linear_to_srgb, render, save_png, sphere)
    from .wave16_a12liquid import (WAVE16_A12LIQUID_LIMITS,
                                   LiquidRefractionParams,
                                   apply_wave16_refraction,
                                   make_wave16_liquid, particle_pressure,
                                   rasterize_wave16_liquid)
except ImportError:
    from liquid_surface import FoamSpray, surface_mesh
    from pbr_raster import (Camera, DirectionalLight, Environment, Mesh,
                            PBRMaterial, Scene, aces_tonemap, bloom_pass,
                            box, linear_to_srgb, render, save_png, sphere)
    from wave16_a12liquid import (WAVE16_A12LIQUID_LIMITS,
                                  LiquidRefractionParams,
                                  apply_wave16_refraction,
                                  make_wave16_liquid, particle_pressure,
                                  rasterize_wave16_liquid)

HERE = Path(__file__).parent
PROOF = HERE / "proof"

BUDGET = {"width": 1280, "height": 720, "max_wall_s": 240.0,
          "max_peak_rss_mib": 1536.0, "min_liquid_particles": 10000,
          "min_mask_fraction": 0.08, "min_mean_offset_px": 3.0,
          "min_on_off_mask_diff": 0.03, "max_on_off_outside_diff": 0.01}

# Shot-scale viscosity (water is 1e-6 m^2/s; 0.004 is exaggerated
# for visible splash damping, labelled as such in the JSON).
PARAMS = LiquidRefractionParams(
    ior=1.333, thickness=0.22, attenuation_color="#8fd0dd",
    attenuation_distance=2.2, roughness=0.05, dispersion=0.04,
    pressure_pa=101325.0, viscosity=0.004)
SUN = (-0.45, 0.75, 0.55)
CAMERA = Camera(position=(0.0, 1.02, 3.5), look_at=(0.0, 0.58, 0.0),
                fov_deg=42.0)


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def zup_to_yup(points):
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.stack([p[:, 0] - 1.1, p[:, 2] + 0.12, -p[:, 1] + 0.75],
                    axis=1)


def largest_component(mesh):
    faces = [tuple(f) for f in mesh.faces]
    parent = list(range(len(mesh.vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in faces:
        for x, y in ((a, b), (b, c)):
            ra, rb = find(x), find(y)
            if ra != rb:
                parent[ra] = rb
    from collections import Counter
    keep_root = Counter(find(a) for a, _, _ in faces).most_common(1)[0][0]
    kept = [f for f in faces if find(f[0]) == keep_root]
    used = sorted({i for f in kept for i in f})
    remap = {old: new for new, old in enumerate(used)}
    from liquid_surface import Mesh as SurfMesh
    out = SurfMesh([mesh.vertices[i] for i in used],
                   [tuple(remap[i] for i in f) for f in kept],
                   [mesh.normals[i] for i in used])
    out.dropped_faces = len(faces) - len(kept)
    return out


def simulate():
    sim = make_wave16_liquid(PARAMS, size=(2.2, 1.5, 1.35),
                             resolution=(44, 30, 27), seed=5)
    sim.fill_box((0.02, 0.02, 0.02), (2.18, 1.48, 0.26), spacing=0.045)
    sim.fill_sphere((1.10, 0.75, 1.02), radius=0.40, spacing=0.045)
    foam = FoamSpray(amount=0.9, seed=5)
    for _ in range(18):
        sim.step(1 / 24)
        foam.spawn_from(sim, 1 / 24)
        foam.step(1 / 24, sim)
    mesh = largest_component(surface_mesh(
        sim, resolution=(52, 36, 32), taubin=1))
    return sim, foam, mesh


def background_scene(env):
    scene = Scene(env=env)
    scene.light = DirectionalLight(direction=SUN, intensity=3.0)
    # Striped backdrop: the bend gauge behind the splash.
    scene.add(box((5.6, 3.4, 0.1)),
              PBRMaterial("#e8e2d4", roughness=0.85),
              position=(0.0, 1.55, -1.80))
    for x in np.arange(-2.64, 2.65, 0.44):
        scene.add(box((0.22, 3.4, 0.06)),
                  PBRMaterial("#1d5f6e", roughness=0.85),
                  position=(float(x), 1.55, -1.72))
    # Coloured spheres behind/inside the splash silhouette.
    for x, colour in ((-1.05, "#c93b2e"), (0.0, "#e08a1e"),
                      (1.05, "#5b3ea8")):
        scene.add(sphere(0.38, segments=40, rings=28),
                  PBRMaterial(colour, roughness=0.35),
                  position=(x, 0.58, -1.05))
    # Checker floor.
    for ix, x in enumerate(np.arange(-2.7, 2.71, 0.9)):
        for iz, z in enumerate(np.arange(-1.35, 2.26, 0.9)):
            colour = "#3a4149" if (ix + iz) % 2 == 0 else "#c9c2b2"
            scene.add(box((0.9, 0.06, 0.9)),
                      PBRMaterial(colour, roughness=0.6),
                      position=(float(x), -0.15, float(z)))
    # Basin + low walls (front wall occludes the pool base: the
    # depth-test/guard has real work to do).
    stone = PBRMaterial("#565d66", roughness=0.9)
    scene.add(box((2.56, 0.24, 1.86)), stone, position=(0, 0.0, 0))
    scene.add(box((2.56, 0.22, 0.09)), stone, position=(0, 0.11, 0.885))
    scene.add(box((2.56, 0.36, 0.09)), stone, position=(0, 0.18, -0.885))
    scene.add(box((0.09, 0.36, 1.86)), stone, position=(-1.235, 0.18, 0))
    scene.add(box((0.09, 0.36, 1.86)), stone, position=(1.235, 0.18, 0))
    return scene


def tonemap(hdr):
    final = hdr + bloom_pass(hdr, 1.0, 0.55)
    return (linear_to_srgb(aces_tonemap(final)) * 255 + 0.5) \
        .astype(np.uint8)


def splat_foam(image, foam, buffers, width, height):
    """White foam/spray dots, depth-tested, identical on/off."""
    positions = foam.positions("foam") + foam.positions("spray")
    if not positions:
        return image, 0
    pts = zup_to_yup(positions)
    eye, right, up, fwd = (buffers["eye"], buffers["right"],
                           buffers["up"], buffers["fwd"])
    rel = pts - eye
    vz = rel @ fwd
    ok = vz > 0.1
    pts, vz = pts[ok], vz[ok]
    tan_half, aspect = buffers["tan_half"], width / height
    sx = ((rel[ok] @ right) / (vz * tan_half * aspect) * 0.5 + 0.5) * width
    sy = (0.5 - (rel[ok] @ up) / (vz * tan_half) * 0.5) * height
    drawn = 0
    front = buffers["front_depth"]
    for x, y, z in zip(sx, sy, vz):
        ix, iy = int(x), int(y)
        if 0 <= ix < width and 0 <= iy < height \
                and z < front[iy, ix] + 0.06:
            image[iy, ix] = np.maximum(
                image[iy, ix],
                np.array([225, 240, 248], dtype=np.uint8))
            drawn += 1
    return image, drawn


def main():
    PROOF.mkdir(exist_ok=True)
    t_start = time.time()
    timings = {}
    width, height = BUDGET["width"], BUDGET["height"]

    t = time.time()
    sim, foam, mesh = simulate()
    timings["sim_surface_s"] = time.time() - t
    pressure = particle_pressure(sim, PARAMS)
    liquid_pos = zup_to_yup(mesh.vertices)
    liquid_nor = np.stack([np.asarray(mesh.normals)[:, 0],
                           np.asarray(mesh.normals)[:, 2],
                           -np.asarray(mesh.normals)[:, 1]], axis=1)
    liquid_idx = np.asarray(mesh.faces, dtype=int)

    env = Environment.procedural_sky(sun_dir=SUN)
    t = time.time()
    bg = render(background_scene(env), CAMERA, width=width,
                height=height, bloom=False, ssr=False)
    timings["bg_render_s"] = time.time() - t
    bg_hdr = bg["passes"]["hdr_pre_bloom"]
    bg_depth = bg["passes"]["depth"]

    t = time.time()
    buffers = rasterize_wave16_liquid(liquid_pos, liquid_nor,
                                      liquid_idx, CAMERA, width, height)
    hdr_on, stats, passes = apply_wave16_refraction(
        bg_hdr, bg_depth, buffers, CAMERA, PARAMS, env=env,
        sun_dir=SUN)
    timings["refraction_pass_s"] = time.time() - t
    image_on = tonemap(hdr_on)

    # OFF: same scene + liquid as glossy opaque PBR (the A12 look).
    t = time.time()
    off_scene = background_scene(env)
    off_scene.add(Mesh(liquid_pos, liquid_nor, liquid_idx),
                  PBRMaterial("#2e7fa8", roughness=0.08))
    off = render(off_scene, CAMERA, width=width, height=height,
                 bloom=False)
    timings["off_render_s"] = time.time() - t
    image_off = tonemap(off["passes"]["hdr_pre_bloom"])

    image_on, foam_drawn = splat_foam(image_on, foam, buffers,
                                      width, height)
    image_off, _ = splat_foam(image_off, foam, buffers, width, height)
    save_png(image_on, PROOF / "wave16_a12liquid_on.png")
    save_png(image_off, PROOF / "wave16_a12liquid_off.png")

    mask = buffers["mask"] & np.isfinite(buffers["front_depth"])
    diff = np.abs(image_on.astype(float)
                  - image_off.astype(float)) / 255.0
    mask_diff = float(diff[mask].mean())
    outside_diff = float(diff[~mask].mean())

    # ---- sweeps at 320x180 on the same buffers/scene geometry
    t = time.time()
    small_w, small_h = 320, 180
    small_bg = render(background_scene(env), CAMERA, width=small_w,
                      height=small_h, bloom=False, ssr=False)
    small_buffers = rasterize_wave16_liquid(
        liquid_pos, liquid_nor, liquid_idx, CAMERA, small_w, small_h)
    sweeps = {}
    for name, variants in (
            ("thickness_m", [dict(thickness=v)
                             for v in (0.0, 0.3, 0.9)]),
            ("ior", [dict(ior=v) for v in (1.1, 1.333, 1.6)]),
            ("attenuation_distance_m",
             [dict(attenuation_distance=v)
              for v in (float("inf"), 1.1, 0.35)]),
            ("pressure_pa", [dict(pressure_pa=v)
                             for v in (101325.0, 101325.0 + 10e6)])):
        rows = []
        for variant in variants:
            params = LiquidRefractionParams(
                **_params_with(PARAMS, variant))
            _, s, _ = apply_wave16_refraction(
                small_bg["passes"]["hdr_pre_bloom"],
                small_bg["passes"]["depth"], small_buffers, CAMERA,
                params, env=env, sun_dir=SUN)
            key = list(variant)[0]
            rows.append({key: variant[key],
                         "mean_offset_px": s["mean_offset_px"],
                         "mean_transmittance": s["mean_transmittance"],
                         "mean_ior_eff": s["mean_ior_eff"]})
        sweeps[name] = rows
    timings["sweeps_render_s"] = time.time() - t

    t = time.time()
    viscosity_rows = []
    for nu in (0.0, 0.02, 0.08):
        dam = make_wave16_liquid(
            LiquidRefractionParams(viscosity=nu),
            size=(1.2, 0.6, 0.9), resolution=(24, 12, 18),
            transfer="pic")
        dam.fill_box((0.02, 0.02, 0.02), (0.42, 0.58, 0.675))
        for _ in range(8):
            dam.step(1 / 24)
        viscosity_rows.append({
            "viscosity_m2_s": nu,
            "front_x_m": dam.stats().bbox_max[0],
            "kinetic_energy_j": dam.stats().kinetic_energy})
    sweeps["viscosity_dam_frame8"] = viscosity_rows
    timings["viscosity_sweep_s"] = time.time() - t

    wall = time.time() - t_start
    rss = peak_rss_mib()
    checks = {
        "resolution_720p": [width, height] == [1280, 720],
        "wall_s": wall <= BUDGET["max_wall_s"],
        "peak_rss_mib": rss <= BUDGET["max_peak_rss_mib"],
        "liquid_particles": len(sim) >= BUDGET["min_liquid_particles"],
        "mask_fraction": stats["mask_fraction"]
            >= BUDGET["min_mask_fraction"],
        "mean_offset_px": stats["mean_offset_px"]
            >= BUDGET["min_mean_offset_px"],
        "on_off_mask_diff": mask_diff >= BUDGET["min_on_off_mask_diff"],
        "on_off_outside_diff": outside_diff
            <= BUDGET["max_on_off_outside_diff"],
    }
    out = {
        "budget_predeclared": BUDGET,
        "budget_checks": checks,
        "budget_pass": all(checks.values()),
        "resolution": [width, height],
        "wall_s": wall, "peak_rss_mib": rss, "timings": timings,
        "params": PARAMS.to_dict(),
        "params_note": "viscosity 0.004 m2/s is shot-scale "
                       "exaggerated (water 1e-6); pressure ambient",
        "liquid": {
            "particles": len(sim), "sim_s": sim.time,
            "divergence_rms": sim.stats().divergence_rms,
            "max_speed_m_s": sim.stats().max_speed,
            "surface_vertices": len(mesh.vertices),
            "surface_faces": len(mesh.faces),
            "surface_dropped_faces": mesh.dropped_faces,
            "surface_watertight": mesh.is_watertight(),
            "foam": foam.stats(), "foam_drawn_px": foam_drawn,
            "particle_pressure_pa": {
                "min": float(pressure.min()),
                "mean": float(pressure.mean()),
                "max": float(pressure.max())},
        },
        "refraction": stats,
        "on_off": {"mask_mean_abs_diff": mask_diff,
                   "outside_mean_abs_diff": outside_diff},
        "sweeps_320x180": sweeps,
        "candidate_flips": [
            "A12 liquid refraction: MISSING (opaque glossy PBR, "
            "recorded limit) -> PRESENT in raster path (Snell + "
            "Fresnel + measured-thickness Beer-Lambert), if "
            "budget_pass and hero visually bends the backdrop",
            "thickness param: absent -> present (slab travel + "
            "fallback path; measured path reported separately)",
            "pressure param/field: internal-only -> present "
            "(ambient + hydrostatic particle/pixel field, "
            "pressure->IOR physical and negligible at ambient)",
            "viscosity param: solver-specific flip_viscosity / SPH "
            "mu -> one kinematic viscosity mapped to both "
            "(solver effect itself pre-existed)",
        ],
        "limits": WAVE16_A12LIQUID_LIMITS,
    }
    (PROOF / "wave16_a12liquid.json").write_text(
        json.dumps(out, indent=2, default=str))

    # Contact sheet: ON / OFF / thickness+offset passes.
    contact = Image.new("RGB", (1280, 720 + 360 + 28), (13, 18, 28))
    draw = ImageDraw.Draw(contact)
    draw.text((12, 6), "Wave16 A12 liquid refraction ON (1280x720) "
              "- stripes/spheres bend through the splash",
              fill=(240, 246, 255))
    contact.paste(Image.fromarray(image_on), (0, 28))
    small_off = Image.fromarray(image_off).resize((640, 360))
    contact.paste(small_off, (0, 28 + 720))
    thick = passes["thickness"]
    thick_img = np.zeros((height, width, 3), dtype=np.uint8)
    norm = np.clip(thick / max(np.percentile(thick[mask], 99), 1e-9),
                   0, 1)
    thick_img[..., 2] = (norm * 255).astype(np.uint8)
    thick_img[..., 1] = (np.clip(passes["offset_px"] / 40, 0, 1)
                         * 255).astype(np.uint8)
    contact.paste(Image.fromarray(thick_img).resize((640, 360)),
                  (640, 28 + 720))
    draw.text((12, 28 + 720 + 6), "OFF: opaque glossy PBR (A12 look)",
              fill=(240, 246, 255))
    draw.text((652, 28 + 720 + 6),
              "passes: blue=measured thickness, green=bend px",
              fill=(240, 246, 255))
    contact.save(PROOF / "wave16_a12liquid_contact.png")
    print(json.dumps({"budget_pass": out["budget_pass"],
                      "checks": checks, "wall_s": round(wall, 1),
                      "rss_mib": round(rss, 1),
                      "particles": len(sim),
                      "mask_fraction": stats["mask_fraction"],
                      "mean_offset_px": stats["mean_offset_px"],
                      "mask_diff": mask_diff,
                      "outside_diff": outside_diff}, indent=2))


def _params_with(base, variant):
    fields = {name: getattr(base, name) for name in (
        "enabled", "ior", "thickness", "attenuation_color",
        "attenuation_distance", "roughness", "dispersion",
        "pressure_pa", "pressure_ior_coeff", "density", "viscosity",
        "surface_tension")}
    fields.update(variant)
    return fields


if __name__ == "__main__":
    main()
