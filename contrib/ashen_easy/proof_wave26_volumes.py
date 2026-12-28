"""Wave26 A13 proof: pressure projection + production grid + external VDB.

A13-3: MAC staggered-grid solver (fluid_volume.PressureFluid) --
analytic source-flow divergence before/after, projection on/off pair,
buoyancy sweep rendered in pixels, 2 s production sim stability.
A13-4: production grid 128^3 = 2,097,152 cells, 48 steps (2 s at
24 fps), hero 1280x720 from that grid (no downscale: GridField holds
the full 128^3 density+temperature, bake_resolution=None), scaling
table 32/64/96/128.
A13-6: real third-party .vdb files -- OpenVDB sample models
(Houdini-written, Blosc + active-mask + half-float), source
AcademySoftwareFoundation/openvdb-website download/models, licence
CC BY-SA 4.0 (OpenVDB sample-model collection; attribution in JSON +
contact sheet, files cached in /tmp, NOT redistributed in repo).
smoke.vdb density, fire.vdb density+temperature, smoke2.vdb
density+velocity(v). Active counts/bboxes checked against file
metadata; fire rendered 1280x720 with volume-off ablation.

PREDECLARED BUDGET (asserted in JSON):
  production 128^3 sim 48 steps     <= 600 s
  each 1280x720 hero render         <= 240 s
  external VDB reads (3 files)      <= 300 s
  peak RSS                          <= 1536 MiB
  total wall                        <= 1800 s
Heavy: run only outside the BistroClips slot window.
Run: PYTHONDONTWRITEBYTECODE=1 python3 proof_wave26_volumes.py
"""
import hashlib
import json
import math
import resource
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vdb_io
import volumetrics as V
from fluid_volume import PressureFluid, estimate_memory_bytes, production_smoke

OUT = HERE / "proof"
PREFIX = "wave26_volumes_"
W, H = 1280, 720
IST = timezone(timedelta(hours=5, minutes=30))
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
BUDGET = {"production_sim_s": 600.0, "hero_render_s": 240.0,
          "external_read_s": 300.0, "rss_mib": 1536.0, "total_s": 1800.0}
EXTERNAL = {
    "smoke.vdb": "735c22eecf8b498aa0c0c7a4098ea4f2c4ad1f63bf601c278094020301093ac9",
    "fire.vdb": "0fffcc216941448ce2811a9096e973b6f604fa986c6a3222640312400c9bf7fc",
    "smoke2.vdb": "6a907d37d31fe42c9357ba05b0cb2d515ead477b78d46fe846146e1c148c9291",
}
EXTERNAL_BASE = ("https://media.githubusercontent.com/media/"
                 "AcademySoftwareFoundation/openvdb-website/master/"
                 "download/models/")
CACHE = Path("/tmp/wave26vdb")

CAMERA = V.Camera((1.6, -5.6, 2.0), (0.0, 0.0, 1.75), fov_deg=52)
RENDER_KW = dict(
    sun_dir=(-0.85, -0.25, 0.35), sun_color=(0.95, 0.62, 0.34),
    ambient=(0.05, 0.07, 0.12), background_top=(0.015, 0.03, 0.08),
    background_bottom=(0.24, 0.13, 0.07), ground_color=(0.07, 0.06, 0.05),
    ground_checker=0.0, bake_resolution=None, seed=26)
MATERIAL = V.fire_material(color=(0.20, 0.19, 0.19), density=2.8,
                           absorption_color=(0.42, 0.38, 0.34),
                           blackbody_intensity=2.4, anisotropy=0.35,
                           density_power=0.90, multiple_scattering=0.10)


def occluders():
    occ = [V.Sphere((1.05 * math.cos(a), 1.05 * math.sin(a), 0.16), 0.24,
                    color=(0.22, 0.21, 0.20))
           for a in (i * math.tau / 10 for i in range(10))]
    occ += [V.Box((-0.75, -0.14, 0.02), (0.75, 0.14, 0.20),
                  color=(0.16, 0.09, 0.04)),
            V.Box((-0.14, -0.75, 0.02), (0.14, 0.75, 0.18),
                  color=(0.13, 0.07, 0.03))]
    return occ


def render(field, width, height, steps=36, material=MATERIAL):
    return V.render(field, material, CAMERA, width=width, height=height,
                    occluders=occluders(), steps=steps, shadow_steps=8,
                    **RENDER_KW)


def frame_stats(img):
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "unique_colours": int(len(np.unique(img.reshape(-1, 3),
                                                axis=0))),
            "mean": round(float(img.mean()), 2),
            "std": round(float(img.std()), 2),
            "clipped_frac": round(float((img.max(axis=2) >= 254).mean()), 4),
            "black_frac": round(float((img.max(axis=2) <= 4).mean()), 4)}


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4),
            "mean_abs_diff": round(float(d.mean()), 3)}


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(mib, 1)


def centroid_z(sim):
    z = (np.arange(sim.resolution[2]) + 0.5) * sim.h
    total = float(sim.density.sum())
    return float((sim.density.sum(axis=(1, 2)) * z).sum() / total) \
        if total else 0.0


def analytic_projection():
    n = 64
    sim = PressureFluid(resolution=(n, n, n), size=(4, 4, 4))
    xs = ((np.arange(n + 1) - n / 2) / n).astype(np.float32)
    sim.set_velocity(
        u=np.broadcast_to(xs, (n, n, n + 1)).copy(),
        v=np.broadcast_to(xs[None, :, None], (n, n + 1, n)).copy(),
        w=np.broadcast_to(xs[:, None, None], (n + 1, n, n)).copy())
    t0 = time.perf_counter()
    out = sim.project(1 / 24)
    out["wall_s"] = round(time.perf_counter() - t0, 3)
    out["grid"] = [n, n, n]
    return out


def scaling_table():
    rows = []
    for n in (32, 64, 96):
        sim = production_smoke(resolution=(n, n, n))
        sim.step(1 / 24)
        t0 = time.perf_counter()
        for _ in range(2):
            r = sim.step(1 / 24)
        rows.append({"resolution": [n, n, n], "cells": n ** 3,
                     "step_s_mean": round((time.perf_counter() - t0) / 2, 3),
                     "divergence_max_after": r["divergence_max_after"],
                     "multigrid_cycles": r["multigrid_cycles"]})
        del sim
    return rows


def buoyancy_sweep():
    """48^3, buoyancy 0 / 1.6 / 3.2, 36 steps, rendered 426x240."""
    panels, data = {}, {}
    for buoy in (0.0, 1.6, 3.2):
        sim = PressureFluid(resolution=(48, 48, 48), size=(4, 4, 4),
                            buoyancy=buoy, dissipation=0.015, cooling=0.30,
                            seed=26)
        sim.add_emitter((0, 0, 0.35), radius=0.50, rate=5.0,
                        temperature=1000.0, velocity=(0, 0, 0.55))
        for _ in range(36):
            r = sim.step(1 / 24)
        img = render(sim.to_grid_field(), 426, 240, steps=28).to_uint8(1.35)
        panels[buoy] = img
        data[str(buoy)] = {"centroid_z_m": round(centroid_z(sim), 3),
                           "density_sum": round(r["density_sum"], 1),
                           "temperature_max_k": round(
                               r["temperature_max_k"], 1),
                           "divergence_max_after":
                               r["divergence_max_after"]}
        del sim
    return panels, data


def projection_pair():
    """64^3 on/off, 48 steps: divergence + rendered pixel difference."""
    imgs, data = {}, {}
    for label, project in (("on", True), ("off", False)):
        sim = production_smoke(resolution=(64, 64, 64))
        divs = []
        for _ in range(48):
            r = sim.step(1 / 24, project=project)
            divs.append(r["divergence_max_after"])
        imgs[label] = render(sim.to_grid_field(), 640, 360,
                             steps=32).to_uint8(1.35)
        data[label] = {"divergence_max_after_final": divs[-1],
                       "divergence_max_after_mean": float(np.mean(divs)),
                       "density_sum": round(r["density_sum"], 1),
                       "centroid_z_m": round(centroid_z(sim), 3)}
        del sim
    return imgs, data


def production_run():
    sim = production_smoke()  # 128^3
    history = []
    snapshot_1s = None
    t0 = time.perf_counter()
    for frame in range(48):
        r = sim.step(1 / 24)
        history.append({k: r[k] for k in (
            "divergence_max_before", "divergence_max_after",
            "divergence_rms_after", "multigrid_cycles",
            "poisson_rel_residual", "density_sum", "temperature_max_k",
            "speed_max", "wall_s")})
        if frame == 23:
            snapshot_1s = (sim.density.copy(), sim.temperature.copy())
    sim_s = time.perf_counter() - t0
    field = sim.to_grid_field()
    t0 = time.perf_counter()
    hero = render(field, W, H, steps=40)
    hero_s = time.perf_counter() - t0
    hero_img = hero.to_uint8(1.35)
    # 1 s frame + volume-off controls at 640x360.
    field_1s = V.GridField(snapshot_1s[0].astype(np.float64), sim.bounds(),
                           snapshot_1s[1].astype(np.float64))
    img_1s = render(field_1s, 640, 360, steps=32).to_uint8(1.35)
    empty = V.UniformField(bounds=sim.bounds(), density=0.0)
    img_off = render(empty, 640, 360, steps=32).to_uint8(1.35)
    img_on_small = render(field, 640, 360, steps=32).to_uint8(1.35)
    data = {
        "resolution": list(sim.resolution), "cells": int(sim.density.size),
        "steps": 48, "sim_seconds": 2.0, "fps": 24,
        "sim_wall_s": round(sim_s, 2),
        "step_wall_s_mean": round(sim_s / 48, 3),
        "hero_render_s": round(hero_s, 2),
        "memory_estimate_bytes": estimate_memory_bytes(sim.resolution),
        "divergence_max_before_mean": float(np.mean(
            [h["divergence_max_before"] for h in history])),
        "divergence_max_after_max": float(np.max(
            [h["divergence_max_after"] for h in history])),
        "divergence_rms_after_max": float(np.max(
            [h["divergence_rms_after"] for h in history])),
        "multigrid_cycles_mean": float(np.mean(
            [h["multigrid_cycles"] for h in history])),
        "poisson_rel_residual_max": float(np.max(
            [h["poisson_rel_residual"] for h in history])),
        "density_sum_final": history[-1]["density_sum"],
        "temperature_max_k_final": history[-1]["temperature_max_k"],
        "centroid_z_m_final": round(centroid_z(sim), 3),
        "history_every_12": [history[i] for i in (0, 11, 23, 35, 47)],
        "hero_stats": frame_stats(hero_img),
        "diff_volume_on_off_640": diff_stats(img_on_small, img_off),
        "diff_t1s_t2s_640": diff_stats(img_on_small, img_1s),
    }
    return hero_img, img_1s, img_off, data


def ensure_external():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, want_hash in EXTERNAL.items():
        path = CACHE / name
        if not path.exists():
            urllib.request.urlretrieve(EXTERNAL_BASE + name, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != want_hash:
            raise RuntimeError(f"{name} sha256 {digest} != {want_hash}")
    return CACHE


def grid_summary(grid):
    vals = grid.voxels.values()  # view, not list: external grids are M-voxel
    meta = {k: v for k, v in grid.metadata.items()
            if not isinstance(v, bytes)}
    summary = {"name": grid.name, "value_type": grid.value_type,
               "grid_class": grid.grid_class, "active_voxels": len(grid),
               "bbox": [list(b) for b in grid.bbox()],
               "voxel_size": grid.voxel_size,
               "background": grid.background if not isinstance(
                   grid.background, tuple) else list(grid.background),
               "metadata": {k: (list(v) if isinstance(v, tuple) else v)
                            for k, v in meta.items()}}
    if len(grid) and isinstance(next(iter(vals)), tuple):
        def mag():
            return (math.sqrt(sum(c * c for c in v)) for v in vals)
        summary.update({"magnitude_min": min(mag()),
                        "magnitude_max": max(mag()),
                        "magnitude_mean": sum(mag()) / len(grid)})
    elif len(grid):
        summary.update({"value_min": float(min(vals)),
                        "value_max": float(max(vals)),
                        "value_sum": float(sum(vals))})
    # Cross-check against the file's own metadata where present.
    if "file_voxel_count" in meta:
        summary["active_matches_file_voxel_count"] = (
            len(grid) == meta["file_voxel_count"])
    if "file_bbox_min" in meta:
        summary["bbox_matches_file_metadata"] = (
            tuple(grid.bbox()[0]) == tuple(meta["file_bbox_min"])
            and tuple(grid.bbox()[1]) == tuple(meta["file_bbox_max"]))
    return summary


def dense_zup(density_grid, temperature_grid=None, height_m=4.2):
    """Sparse Houdini Y-up grids -> dense Z-up GridField.

    File coords (x, y=up, z) become renderer (x, z, y): array axes
    (y_file, z_file, x_file). Bounds scaled so plume height is
    ``height_m``; temperature normalised 0..1 is mapped to kelvin
    (293 + 1250*T) for blackbody, stated in JSON."""
    density, box, shape = dense_density_zup(density_grid)
    temperature, temp_note = dense_temperature_zup(
        temperature_grid, box, shape)
    return field_zup(density, temperature, height_m), temp_note, shape


def dense_density_zup(density_grid):
    (x0, y0, z0), (x1, y1, z1) = density_grid.bbox()
    shape = (y1 - y0 + 1, z1 - z0 + 1, x1 - x0 + 1)  # (z_up, y, x)
    density = np.zeros(shape, dtype=np.float32)
    for (x, y, z), v in density_grid.voxels.items():
        density[y - y0, z - z0, x - x0] = v
    return density, ((x0, y0, z0), (x1, y1, z1)), shape


def dense_temperature_zup(temperature_grid, box, shape):
    (x0, y0, z0), (x1, y1, z1) = box
    if temperature_grid is None:
        return np.full(shape, 293.15), "no temperature grid; ambient"
    raw = np.zeros(shape, dtype=np.float32)
    for (x, y, z), v in temperature_grid.voxels.items():
        if x0 <= x <= x1 and y0 <= y <= y1 and z0 <= z <= z1:
            raw[y - y0, z - z0, x - x0] = v
    tmax = float(raw.max())
    if tmax <= 2.0:
        return (293.15 + 1250.0 * np.clip(raw, 0.0, 1.5),
                f"normalised temperature (max {tmax:.3f}) -> 293+1250*T K")
    if tmax < 200.0:
        # fire.vdb temperature max is 45.5 (Houdini arbitrary units,
        # not kelvin): scale by file max to a 293..1593 K ramp,
        # stated here and in JSON, not presented as file kelvin.
        return (293.15 + 1300.0 * np.clip(raw / tmax, 0.0, 1.0),
                f"temperature arbitrary units (max {tmax:.1f}) -> "
                "293+1300*T/Tmax K")
    return (np.maximum(raw, 293.15),
            f"temperature already kelvin (max {tmax:.1f})")


def field_zup(density, temperature, height_m=4.2):
    shape = density.shape
    scale = height_m / shape[0]
    width = shape[2] * scale
    depth = shape[1] * scale
    bounds = ((-width / 2, -depth / 2, 0.0), (width / 2, depth / 2, height_m))
    return V.GridField(density, bounds, temperature)


def external_run():
    ensure_external()
    t0 = time.perf_counter()
    files = {}
    fire_density = fire_temp = None
    fire_box = fire_shape = None
    for name in EXTERNAL:
        header = vdb_io.read_vdb_header(CACHE / name)
        summaries = {}
        # One grid at a time (selective read + free): fire density +
        # temperature sparse dicts together peak >2 GiB; sequential
        # keeps the predeclared 1536 MiB RSS budget honest.
        for gdesc in header["grids"]:
            gname = gdesc["name"]
            grid = vdb_io.read_vdb(CACHE / name, only=[gname])[gname]
            summaries[gname] = grid_summary(grid)
            if name == "fire.vdb" and gname == "density":
                fire_density, fire_box, fire_shape = \
                    dense_density_zup(grid)
            elif name == "fire.vdb" and gname == "temperature":
                fire_temp, temp_note = dense_temperature_zup(
                    grid, fire_box, fire_shape)
            del grid
        files[name] = {
            "sha256": EXTERNAL[name],
            "bytes": (CACHE / name).stat().st_size,
            "file_version": header["file_version"],
            "library_version": list(header["library_version"]),
            "creator": header["metadata"].get("creator"),
            "grids": summaries,
        }
    read_s = time.perf_counter() - t0
    shape = fire_shape
    if fire_temp is None:
        fire_temp, temp_note = dense_temperature_zup(
            None, fire_box, fire_shape)
    field = field_zup(fire_density, fire_temp)
    del fire_density, fire_temp
    # External density values are small (max 1.34, active mean 0.09):
    # stronger material than the production preset, stated in JSON.
    ext_material = V.fire_material(
        color=(0.20, 0.19, 0.19), density=9.0,
        absorption_color=(0.42, 0.38, 0.34), blackbody_intensity=3.2,
        anisotropy=0.35, density_power=0.75, multiple_scattering=0.10)
    t0 = time.perf_counter()
    hero = render(field, W, H, steps=40, material=ext_material)
    hero_s = time.perf_counter() - t0
    hero_img = hero.to_uint8(1.35)
    empty = V.UniformField(bounds=field.bounds, density=0.0)
    img_off = render(empty, 640, 360, steps=32,
                     material=ext_material).to_uint8(1.35)
    img_on_small = render(field, 640, 360, steps=32,
                          material=ext_material).to_uint8(1.35)
    data = {"source": EXTERNAL_BASE + "{smoke,fire,smoke2}.vdb",
            "licence": "CC BY-SA 4.0 (OpenVDB sample-model collection)",
            "attribution": "OpenVDB sample models, Academy Software "
                           "Foundation; Houdini-written files",
            "cached_not_redistributed": str(CACHE),
            "read_wall_s": round(read_s, 2),
            "files": files,
            "fire_dense_shape_zup": list(shape),
            "fire_temperature_note": temp_note,
            "fire_material_note": "density=9.0 density_power=0.75 "
                                  "blackbody=3.2 (file density max "
                                  "1.34, active mean 0.09)",
            "fire_hero_render_s": round(hero_s, 2),
            "fire_hero_stats": frame_stats(hero_img),
            "diff_fire_on_off_640": diff_stats(img_on_small, img_off)}
    return hero_img, img_off, data


def contact_sheet(panels):
    """panels: [(label, img)] -> 3-col sheet."""
    tile_w, tile_h, label_h = 426, 240, 26
    cols = 3
    rows = math.ceil(len(panels) / cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)),
                      (16, 16, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(panels):
        x, y = (i % cols) * tile_w, (i // cols) * (tile_h + label_h)
        tile = Image.fromarray(img).resize((tile_w, tile_h))
        sheet.paste(tile, (x, y + label_h))
        draw.text((x + 8, y + 5), label, fill=(240, 240, 240), font=FONT)
    return sheet


def main():
    OUT.mkdir(exist_ok=True)
    started = datetime.now(IST)
    t_wall = time.perf_counter()
    analytic = analytic_projection()
    print("analytic", analytic, flush=True)
    scaling = scaling_table()
    print("scaling", scaling, flush=True)
    sweep_panels, sweep = buoyancy_sweep()
    print("sweep", sweep, flush=True)
    pair_imgs, pair = projection_pair()
    print("pair", pair, flush=True)
    hero_img, img_1s, img_off, production = production_run()
    Image.fromarray(hero_img).save(
        OUT / (PREFIX + "production_hero_720p.png"))
    print("production", {k: production[k] for k in (
        "sim_wall_s", "hero_render_s", "divergence_max_after_max")},
        flush=True)
    fire_img, fire_off, external = external_run()
    print("external read_s", external["read_wall_s"], flush=True)

    Image.fromarray(hero_img).save(OUT / (PREFIX + "production_hero_720p.png"))
    Image.fromarray(fire_img).save(OUT / (PREFIX + "external_fire_hero_720p.png"))
    sheet = contact_sheet([
        ("PRODUCTION 128^3 t=2.0s HERO", hero_img),
        ("PRODUCTION t=1.0s", img_1s),
        ("VOLUME OFF", img_off),
        ("PROJECTION ON 64^3", pair_imgs["on"]),
        ("PROJECTION OFF 64^3", pair_imgs["off"]),
        ("BUOYANCY 0", sweep_panels[0.0]),
        ("BUOYANCY 1.6", sweep_panels[1.6]),
        ("BUOYANCY 3.2", sweep_panels[3.2]),
        ("EXTERNAL fire.vdb (CC BY-SA)", fire_img),
        ("EXTERNAL VOLUME OFF", fire_off),
    ])
    sheet.save(OUT / (PREFIX + "contact.png"))

    total_s = time.perf_counter() - t_wall
    rss = peak_rss_mib()
    checks = {
        "analytic_divergence_killed": (
            analytic["divergence_max_before"] > 1.0
            and analytic["divergence_max_after"] < 1e-4),
        "production_divergence_near_zero_every_step": (
            production["divergence_max_after_max"] < 1e-3
            and production["divergence_max_before_mean"] > 0.5),
        "projection_off_divergence_far_larger": (
            pair["off"]["divergence_max_after_mean"]
            > 100 * pair["on"]["divergence_max_after_mean"]),
        "projection_moves_pixels": diff_stats(
            pair_imgs["on"], pair_imgs["off"])["changed_frac_gt8"] > 0.01,
        "buoyancy_raises_centroid": (
            sweep["3.2"]["centroid_z_m"] > sweep["0.0"]["centroid_z_m"] + 0.15
            and sweep["1.6"]["centroid_z_m"] >= sweep["0.0"]["centroid_z_m"]),
        "production_grid_is_128_cubed": production["cells"] == 128 ** 3,
        "production_hero_720p_rich": (
            production["hero_stats"]["size"] == [W, H]
            and production["hero_stats"]["unique_colours"] > 5000
            and production["hero_stats"]["black_frac"] < 0.2),
        "production_volume_on_off_moves_pixels": (
            production["diff_volume_on_off_640"]["changed_frac_gt8"] > 0.05),
        "motion_t1_to_t2_moves_pixels": (
            production["diff_t1s_t2s_640"]["changed_frac_gt8"] > 0.02),
        "external_grids_present": (
            set(external["files"]["smoke.vdb"]["grids"]) == {"density"}
            and set(external["files"]["fire.vdb"]["grids"])
            == {"density", "temperature"}
            and set(external["files"]["smoke2.vdb"]["grids"])
            == {"density", "v"}),
        "external_active_counts_match_metadata": all(
            g.get("active_matches_file_voxel_count", True)
            for f in external["files"].values() for g in f["grids"].values()),
        "external_bboxes_match_metadata": all(
            g.get("bbox_matches_file_metadata", True)
            for f in external["files"].values() for g in f["grids"].values()),
        "external_fire_hero_720p_rich": (
            external["fire_hero_stats"]["size"] == [W, H]
            and external["fire_hero_stats"]["unique_colours"] > 5000),
        "external_volume_on_off_moves_pixels": (
            external["diff_fire_on_off_640"]["changed_frac_gt8"] > 0.05),
        "budget_production_sim": production["sim_wall_s"]
            <= BUDGET["production_sim_s"],
        "budget_hero_renders": (
            production["hero_render_s"] <= BUDGET["hero_render_s"]
            and external["fire_hero_render_s"] <= BUDGET["hero_render_s"]),
        "budget_external_read": external["read_wall_s"]
            <= BUDGET["external_read_s"],
        "budget_rss": rss <= BUDGET["rss_mib"],
        "budget_total": total_s <= BUDGET["total_s"],
    }
    report = {
        "wave": "wave26 A13 volumes: pressure projection, production "
                "grid, external VDB",
        "started_ist": started.isoformat(),
        "budget_predeclared": BUDGET,
        "total_wall_s": round(total_s, 2),
        "peak_rss_mib": rss,
        "analytic_projection_64": analytic,
        "scaling": scaling,
        "buoyancy_sweep_48": sweep,
        "projection_pair_64": pair,
        "projection_pair_pixel_diff": diff_stats(pair_imgs["on"],
                                                 pair_imgs["off"]),
        "production_128": production,
        "external_vdb": external,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "honest_limits": [
            "closed box, Neumann pressure; no internal colliders, "
            "no vorticity confinement, semi-Lagrangian dissipation",
            "external licence is CC BY-SA 4.0, not CC0; files cached "
            "in /tmp and not redistributed in the repo",
            "ashen-written .vdb cross-tool open in Blender/Houdini "
            "still unverified; external read direction is verified",
        ],
    }
    (OUT / (PREFIX + "proof.json")).write_text(
        json.dumps(report, indent=1, default=str))
    print(json.dumps({"checks": checks, "total_s": round(total_s, 1),
                      "rss_mib": rss}, indent=1))
    if not all(checks.values()):
        raise SystemExit("wave26 volume checks FAILED: "
                         + str([k for k, v in checks.items() if not v]))


if __name__ == "__main__":
    main()
