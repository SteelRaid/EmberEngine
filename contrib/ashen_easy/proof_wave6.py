"""Wave6 proof: marching-cubes liquid surface + foam/spray.

Ground truth first (analytic sphere volume/area, watertight edge
check), then a real FLIP dam break: smooth surface mesh at three
times with foam (white) and spray (cyan) secondaries spawned from
churn/crest potential.  Writes proof/wave6_*.png/json/obj/ply.
Run: python proof_wave6.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from liquid import dam_break
from liquid_surface import FoamSpray, marching_cubes, surface_mesh

HERE = Path(__file__).parent
PROOF = HERE / "proof"


def main():
    PROOF.mkdir(exist_ok=True)
    # --- analytic sphere ground truth
    n, radius = 41, 0.63
    ax = np.linspace(-1, 1, n)
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    field = radius - np.sqrt((xx - 0.013) ** 2 + (yy + 0.007) ** 2
                             + (zz - 0.021) ** 2)
    sphere = marching_cubes(field, iso=0.0, origin=(-1, -1, -1),
                            spacing=(2 / (n - 1),) * 3)
    exact_v = 4 / 3 * math.pi * radius ** 3
    exact_a = 4 * math.pi * radius ** 2
    sphere_stats = {
        **sphere.stats(),
        "volume_error_pct": 100 * abs(sphere.volume() - exact_v) / exact_v,
        "area_error_pct": 100 * abs(sphere.area() - exact_a) / exact_a,
    }
    print("sphere:", sphere_stats)

    # --- FLIP dam break with foam/spray, surface at 3 times
    sim = dam_break(size=(1.6, 0.8, 1.0), resolution=(32, 16, 20))
    foam = FoamSpray()
    snapshots = []
    t0 = time.time()
    for frame in range(37):
        if frame in (12, 24, 36):
            mesh = surface_mesh(sim)
            snapshots.append({
                "frame": frame, "time": sim.time, "mesh": mesh,
                "foam": foam.positions("foam"),
                "spray": foam.positions("spray"),
                "particle_volume": sim.stats().particles
                * sim._spacing ** 3,
                "foam_stats": foam.stats(),
            })
            print(f"frame {frame}: mesh {mesh.stats()} "
                  f"foam {foam.stats()}")
        if frame < 36:
            sim.step(1 / 24)
            foam.spawn_from(sim, 1 / 24)
            foam.step(1 / 24, sim)
    sim_seconds = time.time() - t0

    final = snapshots[-1]
    final["mesh"].save_obj(PROOF / "wave6_liquid_surface.obj")
    foam.save_ply(PROOF / "wave6_liquid_foam_spray.ply")

    # --- render: projected shaded surface triangles + foam/spray
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    light = np.array([-0.4, -0.6, 0.7])
    light = light / np.linalg.norm(light)
    for ax, snap in zip(axes, snapshots):
        mesh = snap["mesh"]
        v = np.array(mesh.vertices)
        f = np.array(mesh.faces)
        tri = v[f]                                   # (faces, 3, 3)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1,
                                             keepdims=True), 1e-12)
        shade = 0.3 + 0.7 * np.clip(normals @ light, 0, 1)
        order = np.argsort(-tri[:, :, 1].mean(axis=1))   # far first
        colours = np.stack([0.10 * shade, 0.42 * shade, 0.85 * shade,
                            np.ones_like(shade)], axis=1)
        ax.add_collection(PolyCollection(
            tri[order][:, :, [0, 2]], facecolors=colours[order],
            edgecolors="none"))
        for points, colour, size in ((snap["foam"], "white", 5),
                                     (snap["spray"], "cyan", 9)):
            if points:
                p = np.array(points)
                ax.scatter(p[:, 0], p[:, 2], c=colour, s=size,
                           edgecolors="none")
        ax.set_xlim(0, 1.6); ax.set_ylim(0, 1.0)
        ax.set_aspect("equal")
        ax.set_facecolor("#10141c")
        ax.set_title(f"t={snap['time']:.2f}s faces={len(mesh.faces)} "
                     f"foam={len(snap['foam'])} spray={len(snap['spray'])}")
    fig.tight_layout()
    fig.savefig(PROOF / "wave6_liquid_surface.png", dpi=110)

    report = {
        "sphere": sphere_stats,
        "dam_break": {
            "particles": sim.stats().particles,
            "sim_seconds_36_frames": sim_seconds,
            "snapshots": [{
                "frame": s["frame"], "time": s["time"],
                "mesh": s["mesh"].stats(),
                "particle_volume": s["particle_volume"],
                "volume_ratio_mesh_over_particles":
                    s["mesh"].volume() / s["particle_volume"],
                "foam_stats": s["foam_stats"],
            } for s in snapshots],
        },
        "limits": [
            "surface resolution = voxel grid; 96^3 hero grid takes "
            "seconds in Python",
            "foam/spray are points, visual only, no feedback into "
            "the FLIP solve; no bubbles yet",
            "spray collides with domain box + liquid surface, not "
            "obstacles",
        ],
    }
    (PROOF / "wave6_liquid_surface.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report["dam_break"]["snapshots"][-1], indent=2,
                     default=str))
    print("wrote proof/wave6_liquid_surface.png/.json, "
          "wave6_liquid_surface.obj, wave6_liquid_foam_spray.ply")


if __name__ == "__main__":
    main()
