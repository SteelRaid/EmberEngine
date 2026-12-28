"""Wave26 Area11+12 proof: destruction (break on impact, constraint
break force, cluster fracture) + smoke/fire/fog + unified sim cache.
9-panel contact PNG + JSON checks/data/candidate_rows (15 rows).
Run: python3 proof_wave26_rigid_soft.py
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw

from destruction import (Destructible, break_on_impact, cluster_fracture,
                         constraint_break_force, detach_cluster)
from physics import World
from volumes import SimCache, Volume, explosion, fire, mist, smoke

PROOF = Path(__file__).resolve().parent / "proof"
W, H = 460, 320
checks, data, timings = {}, {}, {}
COLOURS = [(240, 120, 60), (80, 180, 240), (120, 220, 120),
           (230, 200, 80), (200, 120, 230), (240, 240, 240)]


def panel(draw, idx, title):
    ox, oy = (idx % 3) * W, (idx // 3) * H
    draw.rectangle([ox, oy, ox + W - 1, oy + H - 1], outline=(90, 90, 90))
    draw.text((ox + 10, oy + 8), title, fill=(255, 255, 255))
    return ox, oy


def chunks_xz(draw, ox, oy, obj, colour_of, xr=(-2.2, 2.2), zr=(-0.2, 3.4)):
    for c in obj.chunks:
        x0 = ox + 20 + (c.minimum[0] - xr[0]) / (xr[1] - xr[0]) * (W - 40)
        x1 = ox + 20 + (c.maximum[0] - xr[0]) / (xr[1] - xr[0]) * (W - 40)
        z0 = oy + H - 30 - (c.maximum[2] - zr[0]) / (zr[1] - zr[0]) * (H - 80)
        z1 = oy + H - 30 - (c.minimum[2] - zr[0]) / (zr[1] - zr[0]) * (H - 80)
        draw.rectangle([x0, z0, x1, z1], fill=colour_of(c),
                       outline=(20, 20, 20))


def points_xz(draw, ox, oy, vol, xr=(-3, 3), zr=(0, 6), hot=False):
    for x, y, z, d, t in vol.points(threshold=0.03, max_points=900):
        px = ox + 20 + (x - xr[0]) / (xr[1] - xr[0]) * (W - 40)
        py = oy + H - 30 - (z - zr[0]) / (zr[1] - zr[0]) * (H - 80)
        if hot:
            heat = max(0.0, min(1.0, (t - 650) / 850))
            colour = (int(150 + 105 * heat), int(110 + 90 * heat * heat),
                      int(90 - 60 * heat))
        else:
            v = int(130 + 120 * min(1.0, d))
            colour = (v, v, v + 10)
        r = 3 + int(4 * min(1.0, d))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=colour)


def bars(draw, ox, oy, values, labels, colour=(240, 150, 60)):
    top = max(values) or 1.0
    bw = (W - 60) / max(1, len(values))
    for i, (v, label) in enumerate(zip(values, labels)):
        bh = (H - 130) * v / top
        x = ox + 30 + i * bw
        draw.rectangle([x, oy + H - 55 - bh, x + bw - 8, oy + H - 55],
                       fill=colour)
        draw.text((x, oy + H - 45), label, fill=(220, 220, 220))
        draw.text((x, oy + H - 68 - bh), f"{v:.3g}", fill=(255, 255, 255))


def note(draw, ox, oy, text):
    draw.text((ox + 10, oy + H - 22), text, fill=(180, 230, 180))


def main():
    img = Image.new("RGB", (3 * W, 3 * H), (18, 20, 26))
    d = ImageDraw.Draw(img)
    t_all = time.perf_counter()

    # 0 break on impact -------------------------------------------------
    t0 = time.perf_counter()
    soft = Destructible(center=(0, 0, 1), size=(2, 2, 2), health=200,
                        name="crate").fracture(24, seed=7, bond_strength=20)
    r_soft = break_on_impact(soft, 2.0, impact_mass=2, point=(1, 0, 1))
    obj, world = Destructible(center=(0, 0, 1), size=(2, 2, 2), health=200,
                              name="crate").fracture(24, seed=7,
                                                    bond_strength=20), World()
    r = break_on_impact(obj, 6.0, impact_mass=2, point=(1, 0, 1),
                        world=world)
    timings["break_on_impact_s"] = round(time.perf_counter() - t0, 3)
    data["break_on_impact"] = {"at_threshold_detached": r_soft["detached"],
                               "at_6ms_detached": r["detached"],
                               "energy": r["energy"], "damage": r["damage"],
                               "integrity": r["integrity"],
                               "bodies": len(world.bodies)}
    checks["break_on_impact"] = (not r_soft["broke"] and r["broke"]
                                 and len(world.bodies) == len(r["detached"])
                                 and not r["destroyed"])
    ox, oy = panel(d, 0, "11 break on impact: 2m/s intact, 6m/s red chunks off")
    chunks_xz(d, ox, oy, obj,
              lambda c: (150, 150, 150) if c.attached else (240, 70, 50))
    note(d, ox, oy, f"detached {r['detached']} integrity {r['integrity']:.2f}")

    # 1 constraint break force -------------------------------------------
    t0 = time.perf_counter()
    wall = Destructible(center=(0, 0, 1.5), size=(4, 0.4, 3), health=500,
                        name="wall").fracture(27, seed=1, pattern="grid",
                                              bond_strength=30)
    strengths = sorted(b.strength for b in wall.bonds)
    r_low = constraint_break_force(wall, strengths[0] - 0.1)
    wall2, world2 = Destructible(center=(0, 0, 1.5), size=(4, 0.4, 3),
                                 health=500, name="wall").fracture(
                                     27, seed=1, pattern="grid",
                                     bond_strength=30), World()
    r_force = constraint_break_force(wall2, strengths[-1] + 10,
                                     world=world2)
    timings["constraint_break_force_s"] = round(time.perf_counter() - t0, 3)
    data["constraint_break_force"] = {
        "bonds": len(strengths), "strength_min": strengths[0],
        "strength_max": strengths[-1],
        "below_min_broken": r_low["broken_count"],
        "above_max_broken": r_force["broken_count"],
        "collapsed_detached": r_force["detached"]}
    checks["constraint_break_force"] = (
        r_low["broken_count"] == 0
        and r_force["broken_count"] == len(strengths)
        and len(r_force["detached"]) > 0)
    ox, oy = panel(d, 1, "11 constraint break force: all bonds snap, top falls")
    chunks_xz(d, ox, oy, wall2,
              lambda c: (150, 150, 150) if c.attached else (240, 140, 50),
              xr=(-2.4, 2.4), zr=(-0.2, 3.4))
    note(d, ox, oy, f"bonds {len(strengths)} broken {r_force['broken_count']} "
                    f"collapsed {len(r_force['detached'])}")

    # 2 cluster fracture ---------------------------------------------------
    t0 = time.perf_counter()
    block = Destructible(center=(0, 0, 1), size=(3, 2, 2),
                         health=200).fracture(32, seed=3, bond_strength=10)
    clusters = cluster_fracture(block, 4, seed=1)
    owner = {i: c["cluster"] for c in clusters for i in c["chunk_indices"]}
    world3 = World()
    detached = detach_cluster(block, clusters[0], world=world3, impulse=2.0)
    timings["cluster_fracture_s"] = round(time.perf_counter() - t0, 3)
    data["cluster_fracture"] = {
        "clusters": [{"indices": c["chunk_indices"], "mass": c["mass"],
                      "volume": c["volume"]} for c in clusters],
        "mass_sum": sum(c["mass"] for c in clusters),
        "volume_sum": sum(c["volume"] for c in clusters),
        "detached_cluster0": detached,
        "shared_velocity": len({b.velocity for b in world3.bodies}) == 1}
    checks["cluster_fracture"] = (
        sorted(owner) == list(range(32))
        and abs(data["cluster_fracture"]["mass_sum"] - block.mass) < 1e-9
        and abs(data["cluster_fracture"]["volume_sum"] - 12.0) < 1e-9
        and data["cluster_fracture"]["shared_velocity"])
    ox, oy = panel(d, 2, "11 cluster fracture: 4 connected lumps, exact partition")
    chunks_xz(d, ox, oy, block, lambda c: COLOURS[owner[c.index] % 6],
              xr=(-2.0, 2.0), zr=(-0.2, 2.6))
    note(d, ox, oy, "sizes " + "/".join(str(len(c["chunk_indices"]))
                                        for c in clusters)
         + f" mass {data['cluster_fracture']['mass_sum']:.1f}")

    # 3 smoke emitter fills prewarm ---------------------------------------
    t0 = time.perf_counter()
    vol = smoke(size=(4, 4, 5), resolution=(14, 14, 18), seed=3)
    filled0 = vol.stats().filled
    vol.prewarm(1.0)
    timings["smoke_prewarm_s"] = round(time.perf_counter() - t0, 3)
    data["emitter_fills_prewarm"] = {"filled_before": filled0,
                                     "filled_after": vol.stats().filled,
                                     "total_density": vol.stats().total_density,
                                     "centroid_z": vol.stats().centroid[2]}
    checks["emitter_fills_prewarm"] = (filled0 == 0
                                       and vol.stats().filled > 50)
    ox, oy = panel(d, 3, "12 smoke emitter fills prewarm (1s before frame 1)")
    points_xz(d, ox, oy, vol, xr=(-2.5, 2.5), zr=(0, 5))
    note(d, ox, oy, f"filled 0 -> {vol.stats().filled} cells")

    # 4 explosion hot cools -------------------------------------------------
    t0 = time.perf_counter()
    boom = explosion(size=(5, 5, 5), resolution=(16, 16, 16), seed=2)
    temps = [boom.stats().max_temperature]
    for _ in range(3):
        boom.prewarm(0.5)
        temps.append(boom.stats().max_temperature)
    timings["explosion_cools_s"] = round(time.perf_counter() - t0, 3)
    data["explosion_hot_cools"] = {"max_temp_K": temps}
    checks["explosion_hot_cools"] = (temps[0] > 1500 and temps[-1] < 600
                                     and all(a > b for a, b in
                                             zip(temps, temps[1:])))
    ox, oy = panel(d, 4, "12 explosion hot cools: max temperature K over 1.5s")
    bars(d, ox, oy, temps, ["0s", "0.5s", "1s", "1.5s"],
         colour=(240, 110, 50))
    note(d, ox, oy, f"{temps[0]:.0f}K -> {temps[-1]:.0f}K")

    # 5 temperature field + buoyancy ---------------------------------------
    t0 = time.perf_counter()
    flame = fire(size=(3, 3, 4), resolution=(14, 14, 18), seed=1)
    flame.prewarm(0.75)
    t_base = flame.temperature_at((0, 0, 0.4))
    t_top = flame.temperature_at((0, 0, 3.5))

    def puff_z(temperature, buoyancy):
        v = Volume(size=(4, 4, 6), resolution=(12, 12, 18),
                   buoyancy=buoyancy, turbulence=0.0, wind=(0, 0, 0),
                   diffusion=0.005, dissipation=0.01, cooling=0.2, seed=1)
        v.puff((0, 0, 1.0), radius=0.7, density=1.5,
               temperature=temperature)
        z0 = v.stats().centroid[2]
        v.prewarm(1.5)
        return z0, v.stats().centroid[2], v
    z0, hot_z, hot_vol = puff_z(1200.0, 3.0)
    _, cold_z, _ = puff_z(293.15, 3.0)
    _, nobuoy_z, _ = puff_z(1200.0, 0.0)
    timings["temperature_buoyancy_s"] = round(time.perf_counter() - t0, 3)
    data["temperature_field"] = {"base_K": t_base, "top_K": t_top,
                                 "outside_K": flame.temperature_at((99, 0, 0))}
    data["buoyancy_hot_rises"] = {"z0": z0, "hot_z": hot_z,
                                  "cold_z": cold_z, "no_buoyancy_z": nobuoy_z}
    checks["temperature_field"] = t_base > 900 and t_top < t_base - 400
    checks["buoyancy_hot_rises"] = (hot_z > z0 + 1.0
                                    and abs(cold_z - z0) < 0.05
                                    and abs(nobuoy_z - z0) < 0.05)
    ox, oy = panel(d, 5, "12 temperature field + buoyancy: hot puff rises")
    points_xz(d, ox, oy, hot_vol, xr=(-2.5, 2.5), zr=(0, 6), hot=True)
    note(d, ox, oy, f"base {t_base:.0f}K top {t_top:.0f}K hot z {z0:.1f}->{hot_z:.1f} cold {cold_z:.1f}")

    # 6 mist preset + fog density sample ------------------------------------
    t0 = time.perf_counter()
    haze = mist(size=(20, 20, 6), resolution=(16, 16, 10), seed=1)
    low = haze.density_at((0, 0, 0.5))
    high = haze.density_at((0, 0, 5.0))
    timings["mist_sample_s"] = round(time.perf_counter() - t0, 3)
    data["mist_preset"] = {"filled": haze.stats().filled,
                           "max_density": haze.stats().max_density}
    data["fog_density_sample"] = {"low_z0.5": low, "high_z5": high}
    checks["mist_preset"] = (haze.stats().filled > 0
                             and haze.stats().max_density < 0.6)
    checks["fog_density_sample"] = low > high > 0
    ox, oy = panel(d, 6, "12 mist preset + fog density sample (low vs high)")
    points_xz(d, ox, oy, haze, xr=(-10, 10), zr=(0, 6))
    note(d, ox, oy, f"density z0.5 {low:.3f} > z5 {high:.3f}")

    # 7 sim cache bake / roundtrip / deterministic --------------------------
    t0 = time.perf_counter()
    def small(seed):
        return smoke(size=(4, 4, 5), resolution=(12, 12, 14), seed=seed)
    cache = SimCache(small(5))
    frames = cache.bake_frames(0.5, fps=12)
    back = SimCache.from_dict(json.loads(json.dumps(cache.to_dict())))
    same = SimCache(small(5)).bake_frames(0.5, fps=12)
    diff = SimCache(small(6)).bake_frames(0.5, fps=12)
    timings["simcache_bake_s"] = round(time.perf_counter() - t0, 3)
    data["bake_frames_dict"] = {
        "frames": sorted(frames),
        "filled": [frames[i]["stats"]["filled"] for i in sorted(frames)]}
    data["dict_roundtrip_volume"] = {
        "frames_back": sorted(back.frames),
        "density_equal": back.frames[6]["volume"]["density"]
        == frames[6]["volume"]["density"]}
    data["deterministic_seed"] = {
        "same_seed_equal": same[6]["volume"]["density"]
        == frames[6]["volume"]["density"],
        "diff_seed_differs": diff[6]["volume"]["density"]
        != frames[6]["volume"]["density"]}
    checks["bake_frames_dict"] = (sorted(frames) == list(range(7))
                                  and frames[0]["stats"]["filled"] == 0
                                  and frames[6]["stats"]["filled"] > 0)
    checks["dict_roundtrip_volume"] = data["dict_roundtrip_volume"]["density_equal"]
    checks["deterministic_seed"] = all(data["deterministic_seed"].values())
    ox, oy = panel(d, 7, "12 sim cache bake frames dict: filled cells per frame")
    bars(d, ox, oy, data["bake_frames_dict"]["filled"],
         [str(i) for i in range(7)], colour=(90, 180, 240))
    note(d, ox, oy, "dict roundtrip + same-seed identical, diff-seed differs")

    # 8 clear/reset, large step capped, compression -------------------------
    t0 = time.perf_counter()
    comp = cache.compression_stats()
    restored = SimCache.decompress(cache.compress())
    step = cache.step(30.0)
    cache.clear()
    cleared = {"frames": cache.frames, "time": cache.volume.time,
               "filled": cache.volume.stats().filled}
    timings["simcache_misc_s"] = round(time.perf_counter() - t0, 3)
    data["cache_compression"] = comp
    data["large_step_stable_capped"] = step
    data["clear_reset"] = cleared
    checks["cache_compression"] = (comp["ratio"] < 0.25
                                   and sorted(restored.frames) == list(range(7)))
    checks["large_step_stable_capped"] = (step["capped"] and step["finite"]
                                          and step["simulated_dt"] == 1.0
                                          and step["substeps"] >= 20)
    checks["clear_reset"] = (cleared["frames"] == {} and cleared["time"] == 0.0
                             and cleared["filled"] == 0)
    ox, oy = panel(d, 8, "12 cache compression raw vs zlib bytes; step capped")
    bars(d, ox, oy, [comp["raw_bytes"], comp["compressed_bytes"]],
         ["raw", "zlib"], colour=(140, 220, 140))
    note(d, ox, oy, f"ratio {comp['ratio']:.3f}  dt30->{step['simulated_dt']}s "
                    f"clear filled {cleared['filled']}")

    PROOF.mkdir(exist_ok=True)
    img.save(PROOF / "wave26_rigid_soft.png")
    out = {"wave": "wave26_rigid_soft", "checks": checks,
           "all_checks": all(checks.values()) and len(checks) == 15,
           "data": data, "timings_s": timings,
           "total_s": round(time.perf_counter() - t_all, 3),
           "candidate_rows": [
               "Destruction / fracture / break on impact",
               "Destruction / fracture / constraint break force",
               "Destruction / fracture / cluster fracture",
               "Smoke simulation / emitter fills prewarm",
               "Fire simulation / explosion hot cools",
               "Fire simulation / temperature field",
               "Fire simulation / buoyancy hot rises",
               "Fog / atmosphere volume / mist preset",
               "Fog / atmosphere volume / fog density sample",
               "Sim cache unified / bake frames dict",
               "Sim cache unified / dict roundtrip volume",
               "Sim cache unified / clear reset",
               "Sim cache unified / deterministic seed",
               "Sim cache unified / large step stable capped",
               "Sim cache unified / cache compression"]}
    (PROOF / "wave26_rigid_soft.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"all_checks": out["all_checks"], "checks": checks,
                      "total_s": out["total_s"]}, indent=2))


if __name__ == "__main__":
    main()
