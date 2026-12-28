"""Wave9 proof: view layers + data passes (mist/UV/vector/position).

Real Ashen scene via passes.render_passes(passes="all"): ground, static
box, sphere moving +x (velocity), emissive lamp. Two view layers
(bg = ground+box, fg = sphere+lamp) composite back to the full render.
Ground truths asserted, not eyeballed: mist is the exact clip of depth,
|position-eye| == depth, vector is 0 on static objects and matches a
previous/next-frame render, composite == full colour. Writes
proof/wave9_data_passes.png/.json + wave9_view_layers.exr (multilayer).
Run: python proof_wave9.py
"""
import json
import time
from pathlib import Path

import numpy as np

from passes import (composite_view_layers, read_exr_header, render_passes,
                    render_view_layers, save_view_layers_exr)
from scene_easy import make_scene

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 480, 270
NAMES = ["ground", "box", "sphere", "lamp"]
KW = dict(names=NAMES, emission={3: ("#ffb347", 3.0)},
          velocities={"sphere": (0.25, 0.0, 0.0)},
          mist_start=5.0, mist_end=20.0)


def demo_scene(sphere_x=0.3):
    return make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "at": [-1.7, 0, 0]},
        {"shape": "sphere", "radius": 0.7, "at": [sphere_x, 0, 0],
         "color": "teal", "sides": 24},
        {"shape": "cylinder", "radius": 0.32, "height": 1.7,
         "at": [2.0, 0, 0], "color": "gold", "sides": 24},
    ], lighting="studio", camera="hero", distance=9)


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    r = render_passes(demo_scene(), width=W, height=H, passes="all", **KW)
    all_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    render_passes(demo_scene(), width=W, height=H, names=NAMES,
                  emission=KW["emission"])
    five_s = time.perf_counter() - t0

    layers = render_view_layers(
        demo_scene(),
        {"bg": {"objects": ["ground", "box"]},
         "fg": {"objects": ["sphere", "lamp"], "background": False}},
        width=W, height=H, passes="all", **KW)
    comp = composite_view_layers(layers)
    exr_path = save_view_layers_exr(layers, PROOF / "wave9_view_layers.exr",
                                    half=True)  # light: half float channels
    header = read_exr_header(exr_path)

    # --- ground truths
    hit, sky = r.object_id > 0, r.object_id == 0
    eye = np.asarray(r.metadata["eye"])
    mist_err = float(np.abs(
        r.mist[hit] - np.clip((r.depth[hit] - 5.0) / 15.0, 0, 1)).max())
    pos_err = float(np.abs(
        np.linalg.norm(r.position[hit] - eye, axis=-1) - r.depth[hit]).max())
    prev_next = render_passes(
        demo_scene(), width=W, height=H, names=NAMES,
        passes=["vector", "object_id"],
        previous_source=demo_scene(0.05), next_source=demo_scene(0.55))
    sphere = r.object_id == 3
    vec_med = np.median(r.vector[sphere], axis=0)
    vec_pn_med = np.median(prev_next.vector[sphere], axis=0)
    static_max = float(np.abs(r.vector[hit & ~sphere]).max())
    comp_err = float(np.abs(comp - r.color).max())
    assert mist_err < 1e-6 and pos_err < 1e-4, (mist_err, pos_err)
    assert static_max == 0.0 and vec_med[0] > 5 and vec_med[2] > 5
    assert np.abs(vec_med - vec_pn_med).max() < 0.5
    assert comp_err < 1e-6
    assert (r.mist[sky] == 1).all() and (r.vector[sky] == 0).all()
    assert (r.uv[sky] == 0).all() and (r.position[sky] == 0).all()

    per_object = {}
    for i, name in enumerate(NAMES, start=1):
        m = r.object_id == i
        per_object[name] = {
            "pixels": int(m.sum()),
            "depth_median_m": float(np.median(r.depth[m])),
            "mist_median": float(np.median(r.mist[m])),
            "uv_median": [float(v) for v in np.median(r.uv[m], axis=0)],
            "vector_median_px": [float(v) for v in np.median(r.vector[m], axis=0)],
            "position_mean": [float(v) for v in r.position[m].mean(0)],
        }
        print(name, per_object[name]["pixels"], "px depth",
              round(per_object[name]["depth_median_m"], 2), "mist",
              round(per_object[name]["mist_median"], 3), "vec",
              np.round(per_object[name]["vector_median_px"], 2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 5.6))
    panels = [
        (r.preview("color"), "colour (all 9 passes, one render)"),
        (r.preview("mist"), "mist 5-20m (near black, sky white)"),
        (r.preview("uv"), "UV (U red, V green)"),
        (r.preview("vector"), "vector flow (hue=dir, sphere +x)"),
        (r.preview("position"), "position world XYZ -> RGB"),
        (layers["fg"].preview("color"),
         "view layer fg only (sphere+lamp)"),
    ]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img); ax.set_title(title, fontsize=10); ax.axis("off")
    fig.tight_layout()
    fig.savefig(PROOF / "wave9_data_passes.png", dpi=110)
    plt.close(fig)

    report = {
        "scene": {"size": [W, H], "passes": r.names(),
                  "mist_start_m": 5.0, "mist_end_m": 20.0,
                  "sphere_velocity_world_per_frame": [0.25, 0.0, 0.0],
                  "view_layers": {k: sorted(np.unique(v.object_id).tolist())
                                  for k, v in layers.items()}},
        "per_object": per_object,
        "ground_truth": {
            "mist_vs_depth_formula_max_err": mist_err,
            "position_vs_depth_max_err_m": pos_err,
            "static_vector_max_px": static_max,
            "sphere_vector_median_px": [float(v) for v in vec_med],
            "sphere_vector_prev_next_median_px": [float(v) for v in vec_pn_med],
            "composite_vs_full_max_err": comp_err,
            "sky_mist": 1.0, "sky_uv_vector_position": 0.0,
            "uv_range_hits": [float(r.uv[hit].min()), float(r.uv[hit].max())],
            "multilayer_exr_channels": len(header["channels"]),
            "multilayer_exr_layers": header["metadata"].get("view_layers"),
        },
        "stats": {n: r.stats()[n] for n in ("mist", "uv", "vector",
                                            "position")},
        "timing_s": {"all_9_passes_480x270": all_s,
                     "default_5_passes_480x270": five_s},
        "limits": [
            "vector needs matching object/vertex order in prev/next "
            "sources (topology change raises PassError); velocities are "
            "constant per object per frame",
            "UV is the mesh UV layer as-is (0 where a mesh has none, "
            "counted in metadata uv_missing_objects)",
            "mist is a depth ramp (Blender mist pass), not volumetric "
            "scattering; sky = 1",
            "holdout keeps depth/object_id/data but alpha 0; composite "
            "is straight-alpha over, upper layers need background=False",
        ],
    }
    (PROOF / "wave9_data_passes.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["ground_truth"], indent=2))
    print("timing", {k: round(v, 3) for k, v in report["timing_s"].items()})
    print("wrote proof/wave9_data_passes.png/.json + wave9_view_layers.exr")


if __name__ == "__main__":
    main()
