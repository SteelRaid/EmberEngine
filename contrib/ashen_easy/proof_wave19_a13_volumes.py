"""Wave19 A13 proof: simulated smoke + fire volumes, VDB round-trip, hero.

Scene (new, not a prior proof): "forge yard at dusk" -- a campfire
(volumes.campfire, simulated 3.0 s) left, a cabin chimney with a
simulated smoke column (volumes.smoke, 4.0 s) right, stone ring, logs,
path slabs, pines, hedge. Both density+temperature fields are written
to ONE .vdb (4 grids: fire/smoke x density/temperature,
zip+active_mask) via vdb_io, read back, reconstructed to dense grids,
and the 1280x720 HERO is rendered from the VDB-read fields (not the
in-memory sim) through volumetrics.render: dual-lobe phase, blackbody
emission from the temperature attribute, self-shadow march, volume
shadow on the ground.

Controls (512x288, same camera/material unless named): direct-sim
(no VDB), volume-off, fire-only, smoke-only, blackbody-off,
density-half. Every toggle must move pixels/AOVs in the expected
direction; VDB-vs-direct must stay small (only sub-threshold wisps
are dropped by the sparse write).

PREDECLARED BUDGET (declared here before running, asserted below):
  sim prewarm (fire 3 s + smoke 4 s)        <= 30 s
  hero frame (1280x720, steps=32, CPU)      <= 240 s
  total wall (sim + VDB + hero + 6 ctrls)   <= 900 s
  peak RSS (ru_maxrss / VmHWM)              <= 900 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: PYTHONDONTWRITEBYTECODE=1 python3 \
  contrib/ashen_easy/proof_wave19_a13_volumes.py
Smoke (512x288 hero only, /tmp): add --smoke
"""
import hashlib
import json
import math
import resource
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vdb_io
import volumes
import volumetrics as V

OUT = HERE / "proof"
PREFIX = "wave19_a13_"
W, H = 1280, 720
CW, CH = 512, 288
BUDGET_SIM_S = 30.0
BUDGET_HERO_S = 240.0
BUDGET_WALL_S = 900.0
BUDGET_RSS_MIB = 900.0
IST = timezone(timedelta(hours=5, minutes=30))
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
AMBIENT_K = 293.15
DENSITY_THRESHOLD = 0.005
TEMP_THRESHOLD = 300.0     # ambient cells stay inactive in the VDB
EXPOSURE = 1.25

MATERIAL = V.fire_material(
    color=(0.17, 0.15, 0.14), density=2.6,
    absorption_color=(0.42, 0.38, 0.34), blackbody_intensity=5.5,
    anisotropy=0.35, density_power=0.85)
CAMERA = V.Camera((0.3, -8.8, 2.35), (0.1, 0, 2.85), fov_deg=50)
RENDER_KW = dict(
    sun_dir=(-0.85, -0.25, 0.35), sun_color=(0.62, 0.42, 0.26),
    ambient=(0.055, 0.08, 0.14), background_top=(0.012, 0.03, 0.10),
    background_bottom=(0.22, 0.11, 0.06), ground_color=(0.055, 0.05, 0.045),
    bake_resolution=None, seed=19)


def occluders():
    occ = [V.Sphere((-1.7 + 1.05 * math.cos(a), 1.05 * math.sin(a), 0.18),
                    0.27, color=(0.20, 0.19, 0.18))
           for a in (i * math.tau / 10 for i in range(10))]
    occ += [
        V.Box((-2.45, -0.16, 0.02), (-0.95, 0.16, 0.24),
              color=(0.14, 0.08, 0.04)),                       # logs
        V.Box((-1.86, -0.75, 0.02), (-1.54, 0.75, 0.20),
              color=(0.11, 0.06, 0.03)),
        V.Box((1.35, -0.7, 0), (3.7, 1.5, 1.9), color=(0.23, 0.15, 0.10)),
        V.Box((1.2, -0.85, 1.9), (3.85, 1.65, 2.12),
              color=(0.10, 0.09, 0.10)),                       # roof
        V.Box((2.15, 0.05, 2.1), (2.9, 0.8, 3.05),
              color=(0.36, 0.17, 0.12)),                       # chimney
        V.Box((2.02, -0.08, 3.02), (3.03, 0.93, 3.18),
              color=(0.18, 0.17, 0.16)),
        V.Box((-7, 3.6, 0), (7, 3.9, 1.1), color=(0.07, 0.09, 0.08)),
    ]
    for x, s in ((-5.2, 1.2), (-3.9, 0.9), (4.9, 1.25), (6.1, 0.95),
                 (0.2, 0.8)):                                  # pines
        occ.append(V.Box((x - 0.10 * s, 4.4, 0), (x + 0.10 * s, 4.7, 1.4 * s),
                         color=(0.05, 0.04, 0.03)))
        for zz, rr in ((1.5, 0.95), (2.15, 0.72), (2.75, 0.48)):
            occ.append(V.Sphere((x, 4.55, zz * s), rr * s,
                                color=(0.03, 0.07, 0.05)))
    for i in range(5):                                         # path slabs
        occ.append(V.Box((-0.55 + 0.12 * i, -4.6 + 0.85 * i, 0.0),
                         (0.35 + 0.12 * i, -3.95 + 0.85 * i, 0.07),
                         color=(0.16, 0.15, 0.14)))
    for x, y, r in ((-4.3, -2.6, 0.55), (-3.4, -3.4, 0.4), (4.6, -2.8, 0.6),
                    (3.7, -3.8, 0.42), (-5.4, -1.2, 0.7)):     # bushes
        occ.append(V.Sphere((x, y, r * 0.75), r, color=(0.04, 0.09, 0.05)))
    for x, y, r in ((-2.9, -2.2, 0.22), (1.1, -2.9, 0.28), (4.9, -1.4, 0.24)):
        occ.append(V.Sphere((x, y, r * 0.7), r, color=(0.18, 0.17, 0.16)))
    return occ


def simulate():
    fire = volumes.campfire(
        size=(3.6, 3.6, 5.2), resolution=(36, 36, 52),
        position=(-1.7, 0, 0.3), radius=0.8, rate=7.5, temperature=1450,
        origin=(-3.5, -1.8, 0), seed=19, wind=(0.35, 0, 0))
    fire.turbulence = 0.55
    fire.prewarm(3.0, fps=24)
    smoke = volumes.smoke(
        size=(4.4, 4.0, 6.0), resolution=(36, 32, 48),
        position=(2.5, 0.4, 2.7), origin=(0.5, -1.6, 2.4),
        radius=0.5, rate=7.0, temperature=620, wind=(0.55, 0, 0), seed=13)
    smoke.turbulence = 0.42
    smoke.prewarm(4.0, fps=24)
    return fire, smoke


def grid_field(vol):
    return V.GridField.from_flat(
        vol.density, vol.resolution, vol.size, origin=vol.origin,
        temperature=vol.temperature)


def write_vdb(fire, smoke, path):
    grids = [
        vdb_io.grid_from_volume(fire, name="fire_density",
                                threshold=DENSITY_THRESHOLD),
        vdb_io.grid_from_volume(fire, name="fire_temperature",
                                threshold=TEMP_THRESHOLD,
                                field="temperature"),
        vdb_io.grid_from_volume(smoke, name="smoke_density",
                                threshold=DENSITY_THRESHOLD),
        vdb_io.grid_from_volume(smoke, name="smoke_temperature",
                                threshold=TEMP_THRESHOLD,
                                field="temperature"),
    ]
    vdb_io.write_vdb(path, grids, compression="zip+active_mask",
                     file_metadata={"creator": "ashen_easy wave19 A13",
                                    "scene": "forge yard at dusk"})
    return grids


def dense_from_grid(grid, resolution, fill):
    """Place a sparse VDB grid's active crop into a full (nz,ny,nx) array."""
    nx, ny, nz = resolution
    arr = np.full((nz, ny, nx), fill, dtype=np.float64)
    crop, lo = grid.to_dense()
    if crop.size:
        arr[lo[2]:lo[2] + crop.shape[0], lo[1]:lo[1] + crop.shape[1],
            lo[0]:lo[0] + crop.shape[2]] = crop
    return arr


def field_from_vdb(grids, vol, prefix):
    density = dense_from_grid(grids[prefix + "_density"],
                              vol.resolution, 0.0)
    temperature = dense_from_grid(grids[prefix + "_temperature"],
                                  vol.resolution, AMBIENT_K)
    bounds = (vol.origin, tuple(vol.origin[a] + vol.size[a]
                                 for a in range(3)))
    return V.GridField(density, bounds, temperature)


def baked_composite(fields):
    return V.bake_field(V.CompositeField(fields), resolution=(84, 42, 84))


def render(field, material, width, height, steps):
    return V.render(field, material, CAMERA, width=width, height=height,
                    occluders=occluders(), steps=steps, shadow_steps=8,
                    **RENDER_KW)


def frame_stats(img):
    return {
        "size": [int(img.shape[1]), int(img.shape[0])],
        "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
        "mean_rgb": [round(float(v), 1) for v in img.reshape(-1, 3).mean(0)],
        "mean": round(float(img.mean()), 2),
        "std": round(float(img.std()), 2),
        "clipped_frac": round(float((img.max(axis=2) >= 254).mean()), 4),
        "black_frac": round(float((img.max(axis=2) <= 4).mean()), 4),
    }


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_px_gt8": int((d.max(axis=2) > 8).sum()),
            "mean_abs_diff": round(float(d.mean()), 3)}


def roi_mean(arr, x0, x1, y0, y1):
    h, w = arr.shape[:2]
    crop = arr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return round(float(crop.mean()), 5)


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                mib = max(mib, int(line.split()[1]) / 1024.0)
    except OSError:
        pass
    return round(mib, 1)


def vol_stats(vol):
    s = vol.stats()
    return {"resolution": list(vol.resolution), "size": list(vol.size),
            "origin": list(vol.origin), "cells": s.cells,
            "filled_gt_0.01": s.filled,
            "total_density": round(s.total_density, 2),
            "max_density": round(s.max_density, 4),
            "max_temperature_k": round(s.max_temperature, 1),
            "centroid": [round(v, 3) for v in s.centroid],
            "sim_time_s": vol.time}


def main():
    smoke_mode = "--smoke" in sys.argv
    OUT.mkdir(exist_ok=True)
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()

    t0 = time.perf_counter()
    fire, smoke = simulate()
    sim_s = time.perf_counter() - t0

    vdb_path = OUT / (PREFIX + "forge_yard.vdb")
    t0 = time.perf_counter()
    written = write_vdb(fire, smoke, vdb_path)
    header = vdb_io.read_vdb_header(vdb_path)
    grids = vdb_io.read_vdb(vdb_path)
    vdb_s = time.perf_counter() - t0

    # Round-trip verification against the sim fields.
    expected = {}
    for vol, prefix in ((fire, "fire"), (smoke, "smoke")):
        expected[prefix + "_density"] = sum(
            1 for v in vol.density if abs(v) > DENSITY_THRESHOLD)
        expected[prefix + "_temperature"] = sum(
            1 for v in vol.temperature if abs(v) > TEMP_THRESHOLD)
    roundtrip = {}
    for grid in written:
        back = grids[grid.name]
        err = max((abs(back.voxels[c] - v) for c, v in grid.voxels.items()),
                  default=0.0)
        roundtrip[grid.name] = {
            "active_written": len(grid), "active_read": len(back),
            "active_expected_from_sim": expected[grid.name],
            "max_abs_value_err": float(err),
            "bbox_read": [list(b) for b in back.bbox()] if back.bbox()
            else None,
            "voxel_size_read": round(back.voxel_size, 5),
        }

    fire_vdb = field_from_vdb(grids, fire, "fire")
    smoke_vdb = field_from_vdb(grids, smoke, "smoke")
    hero_field = baked_composite([fire_vdb, smoke_vdb])

    if smoke_mode:
        r = render(hero_field, MATERIAL, CW, CH, steps=48)
        Image.fromarray(r.to_uint8(EXPOSURE)).save("/tmp/wave19_a13_smoke.png")
        print("smoke", r.stats, "sim_s", round(sim_s, 2),
              "vdb", {k: v["active_read"] for k, v in roundtrip.items()})
        return

    t0 = time.perf_counter()
    hero = render(hero_field, MATERIAL, W, H, steps=32)
    hero_s = time.perf_counter() - t0
    hero_img = hero.to_uint8(EXPOSURE)

    direct_field = baked_composite([grid_field(fire), grid_field(smoke)])
    empty = V.UniformField(bounds=hero_field.bounds, density=0.0)
    controls = {
        "vdb": render(hero_field, MATERIAL, CW, CH, steps=48),
        "direct": render(direct_field, MATERIAL, CW, CH, steps=48),
        "vol_off": render(empty, MATERIAL, CW, CH, steps=48),
        "fire_only": render(baked_composite([fire_vdb]), MATERIAL,
                            CW, CH, steps=48),
        "smoke_only": render(baked_composite([smoke_vdb]), MATERIAL,
                             CW, CH, steps=48),
        "blackbody_off": render(
            hero_field,
            V.fire_material(**{**MATERIAL.to_dict(),
                               "blackbody_intensity": 0.0}),
            CW, CH, steps=48),
        "density_half": render(
            hero_field,
            V.fire_material(**{**MATERIAL.to_dict(),
                               "density": MATERIAL.density / 2}),
            CW, CH, steps=48),
    }
    finished_ist = datetime.now(IST)
    imgs = {k: r.to_uint8(EXPOSURE) for k, r in controls.items()}

    Image.fromarray(hero_img).save(OUT / (PREFIX + "hero_720p.png"))
    for name in ("vol_off", "fire_only", "smoke_only"):
        Image.fromarray(imgs[name]).save(
            OUT / (PREFIX + name + "_512x288.png"))
    emit = hero.emission
    Image.fromarray((np.clip(emit / max(emit.max(), 1e-9), 0, 1)
                     ** 0.45 * 255).astype(np.uint8)).save(
        OUT / (PREFIX + "hero_emission_aov.png"))
    Image.fromarray((np.clip(hero.transmittance, 0, 1)
                     * 255).astype(np.uint8)).save(
        OUT / (PREFIX + "hero_transmittance_aov.png"))

    panels = [("HERO 720p: FIRE+SMOKE FROM VDB", hero_img),
              ("VOLUME OFF", imgs["vol_off"]),
              ("FIRE ONLY (VDB)", imgs["fire_only"]),
              ("SMOKE ONLY (VDB)", imgs["smoke_only"]),
              ("BLACKBODY OFF", imgs["blackbody_off"]),
              ("DENSITY HALF", imgs["density_half"])]
    tile_w, tile_h, label_h = 512, 288, 26
    sheet = Image.new("RGB", (3 * tile_w, 2 * (tile_h + label_h)),
                      (14, 16, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(panels):
        x0, y0 = (i % 3) * tile_w, (i // 3) * (tile_h + label_h)
        sheet.paste(Image.fromarray(img).resize((tile_w, tile_h)), (x0, y0))
        draw.text((x0 + 8, y0 + tile_h + 4), label, font=FONT,
                  fill=(235, 240, 250))
    sheet.save(OUT / (PREFIX + "contact.png"))

    fire_roi = dict(x0=0.16, x1=0.40, y0=0.42, y1=0.88)
    smoke_roi = dict(x0=0.60, x1=0.88, y0=0.02, y1=0.45)
    metrics = {
        "emission_roi_fire": {
            k: roi_mean(controls[k].emission, **fire_roi)
            for k in ("vdb", "fire_only", "smoke_only", "blackbody_off",
                      "vol_off")},
        "opacity_roi_smoke": {
            k: round(1.0 - roi_mean(controls[k].transmittance, **smoke_roi), 5)
            for k in ("vdb", "smoke_only", "fire_only", "vol_off",
                      "density_half")},
        "mean_transmittance": {
            k: round(float(controls[k].transmittance.mean()), 5)
            for k in controls},
        "hero_mean_opacity": round(1.0 - float(hero.transmittance.mean()), 5),
        "hero_max_emission": round(float(hero.emission.max()), 4),
    }
    hero_stats = frame_stats(hero_img)
    d_vol = diff_stats(imgs["vdb"], imgs["vol_off"])
    d_vdb_direct = diff_stats(imgs["vdb"], imgs["direct"])
    d_bb = diff_stats(imgs["vdb"], imgs["blackbody_off"])
    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    freeze_ok = finished_ist.hour < 8 or started_ist.hour >= 8
    checks = {
        "hero_1280x720": hero_img.shape == (H, W, 3),
        "hero_rich_not_black": hero_stats["unique_colours"] > 8000
            and hero_stats["black_frac"] < 0.10,
        "hero_not_blown_out": hero_stats["clipped_frac"] < 0.05,
        "fire_sim_hot_and_filled": fire.stats().max_temperature > 1100
            and fire.stats().filled > 8000,
        "smoke_sim_cool_and_filled": 500 < smoke.stats().max_temperature < 700
            and smoke.stats().filled > 3000,
        "vdb_4_grids_header": header["grid_count"] == 4
            and [g["name"] for g in header["grids"]] == [
                "fire_density", "fire_temperature", "smoke_density",
                "smoke_temperature"],
        "vdb_roundtrip_counts_exact": all(
            v["active_written"] == v["active_read"]
            == v["active_expected_from_sim"] and v["active_read"] > 1000
            for v in roundtrip.values()),
        "vdb_roundtrip_values_float32": all(
            v["max_abs_value_err"] < 1e-4 for v in roundtrip.values()),
        "vdb_render_matches_direct_sim": d_vdb_direct["mean_abs_diff"] < 2.0
            and d_vdb_direct["changed_px_gt8"] < 0.05 * CW * CH,
        "volume_on_off_moves_pixels": d_vol["changed_px_gt8"] > 15000
            and d_vol["mean_abs_diff"] > 2.0,
        "fire_emits_smoke_does_not":
            metrics["emission_roi_fire"]["fire_only"] > 0.02
            and metrics["emission_roi_fire"]["smoke_only"]
            < 0.25 * metrics["emission_roi_fire"]["fire_only"],
        "blackbody_off_kills_emission":
            metrics["emission_roi_fire"]["blackbody_off"] < 1e-6
            and d_bb["changed_px_gt8"] > 3000,
        "smoke_occludes_chimney_roi":
            metrics["opacity_roi_smoke"]["smoke_only"] > 0.05
            and metrics["opacity_roi_smoke"]["vol_off"] < 0.005,
        "density_half_raises_transmittance":
            metrics["mean_transmittance"]["density_half"]
            > metrics["mean_transmittance"]["vdb"] + 0.01,
        "sim_within_budget": sim_s <= BUDGET_SIM_S,
        "hero_within_budget": hero_s <= BUDGET_HERO_S,
        "wall_within_budget": wall_s <= BUDGET_WALL_S,
        "peak_rss_within_budget": rss_mib <= BUDGET_RSS_MIB,
        "freeze_heavy_before_0800_ist": bool(freeze_ok),
    }
    report = {
        "wave": "wave19 A13 volumes smoke+fire VDB hero",
        "scene": "unseen forge yard at dusk: simulated campfire + cabin "
                 "chimney smoke, stone ring, logs, path, pines, hedge; "
                 "hero rendered from VDB-read density+temperature grids",
        "fire_sim": vol_stats(fire), "smoke_sim": vol_stats(smoke),
        "material": MATERIAL.to_dict(),
        "camera": {"position": list(CAMERA.position),
                   "look_at": list(CAMERA.look_at),
                   "fov_deg": CAMERA.fov_deg},
        "vdb_file": str(vdb_path),
        "vdb_bytes": vdb_path.stat().st_size,
        "vdb_sha256": hashlib.sha256(vdb_path.read_bytes()).hexdigest(),
        "vdb_header": {k: header[k] for k in
                       ("file_version", "grid_count", "file_size")
                       if k in header},
        "vdb_roundtrip": roundtrip,
        "thresholds": {"density": DENSITY_THRESHOLD,
                       "temperature_k": TEMP_THRESHOLD},
        "budget_predeclared": {
            "sim_s_max": BUDGET_SIM_S, "hero_s_max": BUDGET_HERO_S,
            "wall_s_max": BUDGET_WALL_S, "peak_rss_mib_max": BUDGET_RSS_MIB,
            "freeze_heavy_before": "08:00 IST"},
        "measured": {
            "sim_s": round(sim_s, 2), "vdb_write_read_s": round(vdb_s, 2),
            "hero_s": round(hero_s, 2),
            "control_render_s": {k: round(r.stats["render_seconds"], 2)
                                 for k, r in controls.items()},
            "wall_s": round(wall_s, 1), "peak_rss_mib": rss_mib,
            "started_ist": started_ist.isoformat(timespec="seconds"),
            "finished_ist": finished_ist.isoformat(timespec="seconds")},
        "hero": hero_stats,
        "hero_render_stats": {k: round(float(v), 5) if isinstance(v, float)
                              else v for k, v in hero.stats.items()},
        "diff_vdb_vs_vol_off": d_vol,
        "diff_vdb_vs_direct_sim": d_vdb_direct,
        "diff_vdb_vs_blackbody_off": d_bb,
        "metrics": metrics,
        "honest_limits": [
            "volumes sim has no pressure projection/vorticity confinement; "
            "velocity is analytic (wind+buoyancy+seeded turbulence)",
            "one combined density field per volume; fire cools into smoke "
            "by temperature, no separate fuel/soot chemistry",
            "single material for fire+smoke composite; smoke stays grey "
            "only because its temperature is below the blackbody gate",
            "VDB write drops density<=0.005 and temperature<=300K cells "
            "(sparse); hero therefore differs slightly from direct sim",
            "VDB is ashen_easy vdb_io subset (Tree_float_5_4_3, "
            "zip+active_mask), not validated against OpenVDB/Blender here",
            "single scattering + ambient multiple-scattering term; "
            "no Monte-Carlo volume path tracing",
            "occluders are lambert sphere/box solids, not the GL renderer"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / (PREFIX + "proof.json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
