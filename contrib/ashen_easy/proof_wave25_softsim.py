"""Wave25 SOFTSIM proof: cloth thickness/bake cache, liquid
emitter/viscosity/inflow-outflow/bake. Small sims, 6-panel contact
PNG + JSON checks/timings + on-disk caches under proof/.
Run: python3 proof_wave25_softsim.py
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw

from cloth import Cloth, load_cloth_cache_frame, solidify_positions
from liquid import Liquid, load_cache_frame
from liquid_surface import surface_mesh

PROOF = Path(__file__).resolve().parent / "proof"
W, H = 420, 300
timings, checks, data = {}, {}, {}


def panel(draw, idx, title, pts_list, xr, zr):
    ox, oy = (idx % 3) * W, (idx // 3) * H
    draw.rectangle([ox, oy, ox + W - 1, oy + H - 1], outline=(90, 90, 90))
    draw.text((ox + 10, oy + 8), title, fill=(255, 255, 255))
    for pts, colour, r in pts_list:
        for x, z in pts:
            px = ox + 20 + (x - xr[0]) / (xr[1] - xr[0]) * (W - 40)
            py = oy + H - 25 - (z - zr[0]) / (zr[1] - zr[0]) * (H - 70)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=colour)


def xz(positions):
    return [(p[0], p[2]) for p in positions]


def settle(thickness):
    c = Cloth(width=0.8, height=0.8, cols=9, rows=9, at=(0, 0, 0.35),
              orientation="horizontal", thickness=thickness, ripple=0.01)
    for _ in range(24):
        c.step(1 / 24, substeps=10)
    return c


def dam(flip_viscosity):
    sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16),
                 flip_viscosity=flip_viscosity)
    sim.fill_box((0.05, 0.05, 0.05), (0.4, 0.45, 0.5))
    for _ in range(8):
        sim.step(1 / 24)
    return sim


def main():
    img = Image.new("RGB", (3 * W, 2 * H), (18, 20, 26))
    d = ImageDraw.Draw(img)

    t0 = time.perf_counter()
    thin, thick = settle(0.0), settle(0.08)
    front, back = solidify_positions(thick, 0.08)
    timings["cloth_thickness_s"] = round(time.perf_counter() - t0, 3)
    data["cloth_min_z"] = {"thickness_0": min(p[2] for p in thin.positions),
                           "thickness_0.08": min(p[2] for p in thick.positions)}
    data["solidify_separation"] = math.dist(front[40], back[40])
    checks["cloth_thickness_rest_height"] = (
        abs(data["cloth_min_z"]["thickness_0"]) < 1e-6
        and abs(data["cloth_min_z"]["thickness_0.08"] - 0.08) < 1e-6)
    checks["cloth_thickness_solidify"] = abs(
        data["solidify_separation"] - 0.08) < 1e-9
    panel(d, 0, "cloth thickness: rest z 0 (grey) vs 0.08 (orange)",
          [(xz(thin.positions), (160, 160, 160), 3),
           (xz(thick.positions), (255, 150, 40), 3)],
          (-0.6, 0.6), (-0.05, 0.35))

    t0 = time.perf_counter()
    c = Cloth(width=1.0, height=0.8, cols=9, rows=7, at=(0, 0, 1.6),
              orientation="horizontal", thickness=0.03, ripple=0.02)
    cache = PROOF / "wave25_softsim_cloth_cache"
    manifest = c.bake_to_cache(cache, duration=1.0, fps=12, substeps=8)
    frames = [load_cloth_cache_frame(cache, i) for i in (0, 6, 12)]
    timings["cloth_bake_cache_s"] = round(time.perf_counter() - t0, 3)
    moved = max(math.dist(a, b) for a, b in
                zip(frames[0]["positions"], frames[2]["positions"]))
    data["cloth_cache"] = {"frames": len(manifest["frames"]),
                           "max_vertex_move_m": moved,
                           "dir": cache.name}
    checks["cloth_bake_cache"] = len(manifest["frames"]) == 13 and moved > 0.05
    panel(d, 1, "cloth bake cache frames 0/6/12 falling drape (disk)",
          [(xz(f["positions"]), col, 3) for f, col in
           zip(frames, [(120, 120, 200), (80, 200, 120), (255, 220, 80)])],
          (-0.7, 0.7), (-0.1, 1.8))

    t0 = time.perf_counter()
    sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16))
    sim.add_emitter((0.4, 0.15, 0.65), (0.6, 0.35, 0.75),
                    velocity=(0, 0, -1.0), rate=480, stop=0.5)
    for _ in range(18):
        sim.step(1 / 24)
    timings["liquid_emitter_s"] = round(time.perf_counter() - t0, 3)
    data["emitter"] = {"emitted": sim.stats().emitted_particles,
                       "alive": len(sim)}
    checks["liquid_emitter"] = 150 < sim.stats().emitted_particles < 300
    panel(d, 2, f"liquid emitter pour (emitted={len(sim)}, stop=0.5s)",
          [(xz(sim.positions()), (70, 170, 255), 2)],
          (0, 1.0), (0, 0.85))

    t0 = time.perf_counter()
    thin_l, thick_l = dam(0.0), dam(0.08)
    timings["liquid_viscosity_pair_s"] = round(time.perf_counter() - t0, 3)
    data["viscosity"] = {
        "centroid_x_nu0": thin_l.stats().centroid[0],
        "centroid_x_nu0.08": thick_l.stats().centroid[0],
        "ke_nu0": thin_l.stats().kinetic_energy,
        "ke_nu0.08": thick_l.stats().kinetic_energy}
    checks["liquid_viscosity"] = (
        thick_l.stats().centroid[0] < thin_l.stats().centroid[0] - 0.02
        and thick_l.stats().kinetic_energy < thin_l.stats().kinetic_energy)
    panel(d, 3, "liquid viscosity: nu=0 (blue) vs nu=0.08 (orange)",
          [(xz(thin_l.positions()[::6]), (70, 170, 255), 2),
           (xz(thick_l.positions()[::6]), (255, 150, 40), 2)],
          (0, 1.0), (0, 0.85))

    t0 = time.perf_counter()
    sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16),
                 flip_viscosity=0.02)
    sim.fill_box((0.05, 0.05, 0.05), (0.55, 0.45, 0.35))
    sim.add_inflow((0.1, 0.15, 0.65), (0.3, 0.35, 0.75),
                   velocity=(0, 0, -1.5), rate=480)
    sim.add_outflow((0.85, 0, 0), (1.0, 0.5, 0.08))
    lcache = PROOF / "wave25_softsim_liquid_cache"
    lmanifest = sim.bake_to_cache(lcache, duration=0.5, fps=12)
    frame = load_cache_frame(lcache, 6)
    mesh = surface_mesh(sim)
    timings["liquid_bake_cache_s"] = round(time.perf_counter() - t0, 3)
    data["liquid_cache"] = {
        "frames": len(lmanifest["frames"]),
        "frame6_particles": len(frame["positions"]),
        "surface_faces": len(mesh.faces),
        "surface_watertight": bool(mesh.is_watertight()),
        "dir": lcache.name}
    checks["liquid_bake"] = (
        len(lmanifest["frames"]) == 7
        and len(frame["positions"]) == lmanifest["frames"][6]["particles"]
        and len(mesh.faces) > 0)
    panel(d, 4, "liquid bake cache f6 + surface_mesh faces="
          f"{len(mesh.faces)}",
          [(xz(frame["positions"]), (70, 220, 200), 2)],
          (0, 1.0), (0, 0.85))

    t0 = time.perf_counter()
    sim = Liquid(size=(1.0, 0.5, 0.8), resolution=(20, 10, 16))
    sim.add_inflow((0.1, 0.15, 0.65), (0.3, 0.35, 0.75),
                   velocity=(0, 0, -1.5), rate=600)
    sim.add_outflow((0, 0, 0), (1.0, 0.5, 0.08))
    for _ in range(24):
        sim.step(1 / 24)
    timings["liquid_inflow_outflow_s"] = round(time.perf_counter() - t0, 3)
    st = sim.stats()
    data["inflow_outflow"] = {"emitted": st.emitted_particles,
                              "removed": st.removed_particles,
                              "alive": len(sim)}
    checks["liquid_inflow_outflow"] = (
        st.emitted_particles > 400 and st.removed_particles > 100
        and len(sim) == st.emitted_particles - st.removed_particles)
    d.rectangle([2 * W + 20, H + H - 25 - 0.08 / 0.85 * (H - 70),
                 3 * W - 20, H + H - 25], outline=(255, 80, 80))
    panel(d, 5, "inflow/outflow: emitted"
          f"={st.emitted_particles} removed={st.removed_particles} "
          f"alive={len(sim)} (red=sink)",
          [(xz(sim.positions()), (120, 255, 140), 2)],
          (0, 1.0), (0, 0.85))

    PROOF.mkdir(exist_ok=True)
    img.save(PROOF / "wave25_softsim.png")
    out = {"wave": "wave25_softsim", "checks": checks,
           "all_checks": all(checks.values()), "data": data,
           "timings_s": timings,
           "candidate_rows": [
               "Cloth simulation / cloth thickness",
               "Cloth simulation / cloth bake cache",
               "Liquid fluid (SPH/grid) / liquid emitter",
               "Liquid fluid (SPH/grid) / liquid viscosity",
               "Liquid fluid (SPH/grid) / liquid bake",
               "Liquid fluid (SPH/grid) / liquid inflow outflow"]}
    (PROOF / "wave25_softsim.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
