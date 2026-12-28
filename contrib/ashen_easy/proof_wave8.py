"""Wave8 proof: motion blur + DOF/bokeh from real depth.

Real Ashen scene via passes.render_passes (colour + depth metres +
object_id): five spheres on a depth diagonal, focus on the middle one.
Plus analytic ground truths (constant invariance, impulse streak/disc,
CoC table) and timings.  Writes proof/wave8_camera_effects.png/.json.
Run: python proof_wave8.py
"""
import json
import time
from pathlib import Path

import numpy as np

from camera_effects import (bokeh_kernel, circle_of_confusion, dof_limits,
                            depth_of_field, motion_blur, motion_blur_frames)
from passes import render_passes
from scene_easy import make_scene

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 480, 270


def display(img):
    x = np.clip(img[..., :3], 0, None)
    return np.clip((x / (1 + x)) ** (1 / 2.2) * 1.15, 0, 1)


def main():
    PROOF.mkdir(exist_ok=True)
    items = [{"shape": "sphere", "radius": 0.55, "at": [x, y, 0.55],
              "color": c}
             for x, y, c in [(-2.8, 3.4, "red"), (-1.4, 1.4, "gold"),
                             (0, 0, "teal"), (1.4, -1.4, "blue"),
                             (2.8, -3.2, "purple")]]
    scene, camera = make_scene(items, camera="hero", distance=9)
    r = render_passes((scene, camera), width=W, height=H)
    color = r.color[..., :3].astype(np.float64)
    depth = np.minimum(r.depth.astype(np.float64), 60.0)   # clamp sky
    sphere_ids = [2, 3, 4, 5, 6]
    medians = {i: float(np.median(r.depth[r.object_id == i]))
               for i in sphere_ids}
    focus = medians[4]                                     # teal, middle
    print("sphere median depths:", {k: round(v, 2) for k, v in medians.items()},
          "focus", round(focus, 2))

    t0 = time.perf_counter()
    dof = depth_of_field(color, depth, focus_distance=focus, f_stop=1.4,
                         focal_length_mm=135, blades=6, max_radius_px=18,
                         edge_brightness=0.4)
    dof_s = time.perf_counter() - t0

    velocity = np.zeros((H, W, 2))
    velocity[r.object_id == 6] = (60.0, 0.0)               # near sphere moves
    t0 = time.perf_counter()
    motion = motion_blur(color, velocity, shutter=0.5, depth=depth)
    motion_s = time.perf_counter() - t0
    both = motion_blur(dof, velocity, shutter=0.5, depth=depth)

    # --- analytic ground truths
    const = np.tile([0.3, 0.5, 0.9], (60, 90, 1))
    rng = np.random.default_rng(1)
    const_err = float(np.abs(depth_of_field(
        const, rng.uniform(1.5, 40, (60, 90)), focus_distance=6.0,
        f_stop=1.4, focal_length_mm=85, blades=6) - const).max())
    impulse = np.zeros((41, 81, 3)); impulse[20, 40] = 1.0
    streak = motion_blur(impulse, (20.0, 0.0), shutter=0.5)[20, :, 0]
    lit = np.nonzero(streak > 0.005)[0]
    frames_err = float(np.abs(motion_blur_frames(
        [np.zeros((4, 4, 3)), np.ones((4, 4, 3))]) - 0.5).max())

    # --- synthetic HDR highlights -> hex bokeh discs
    hi = np.zeros((H, W, 3))
    cols = [(1, .3, .2), (1, .8, .3), (.3, 1, .8), (.4, .6, 1), (1, .4, 1)]
    for i, c in enumerate(cols):
        for j in range(3):
            hi[45 + j * 90, 55 + i * 95] = np.array(c) * 60.0
    bokeh = depth_of_field(hi, np.full((H, W), 20.0), focus_distance=3.0,
                           f_stop=1.4, focal_length_mm=135, blades=6,
                           max_radius_px=22, edge_brightness=0.6)

    sharp = {str(i): {"depth_m": medians[i],
                      "coc_radius_px": float(circle_of_confusion(
                          medians[i], focus_distance=focus, f_stop=1.4,
                          focal_length_mm=135, image_width_px=W)) / 2}
             for i in sphere_ids}
    for i in sphere_ids:
        s = sharp[str(i)]
        print(f"object {i} depth {s['depth_m']:.2f}m "
              f"CoC radius {s['coc_radius_px']:.1f}px")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 5.6))
    depth_vis = plt.cm.turbo(np.clip(1 - np.log(depth / 4) / np.log(15), 0, 1))
    panels = [
        (display(color), "sharp (passes colour)"),
        (depth_vis[..., :3], "real depth pass (near=red)"),
        (display(dof), f"DOF f/1.4 135mm focus {focus:.1f}m, 6 blades"),
        (display(motion), "motion blur: near sphere 60px/f, shutter 0.5"),
        (display(both), "DOF + motion blur"),
        (display(bokeh), "HDR highlights -> hex bokeh (rim)"),
    ]
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img); ax.set_title(title, fontsize=10); ax.axis("off")
    fig.tight_layout()
    fig.savefig(PROOF / "wave8_camera_effects.png", dpi=110)

    report = {
        "scene": {"size": [W, H], "focus_m": focus,
                  "sphere_median_depth_m": medians, "spheres": sharp},
        "coc_px_at_480w_f1.4_135mm": {
            str(d): float(circle_of_confusion(
                d, focus_distance=focus, f_stop=1.4, focal_length_mm=135,
                image_width_px=W)) for d in (3, 5, 8.46, 12, 30, 60)},
        "dof_limits": dof_limits(focus_distance=focus, f_stop=1.4,
                                 focal_length_mm=135),
        "ground_truth": {
            "constant_image_max_err": const_err,
            "impulse_streak_px": int(lit.max() - lit.min() + 1),
            "impulse_energy": float(streak.sum()),
            "frames_average_max_err": frames_err,
            "bokeh_kernel_sum": float(bokeh_kernel(9, blades=6).sum()),
        },
        "timing_s": {"dof_480x270": dof_s, "motion_480x270": motion_s},
        "limits": [
            "DOF single depth layer: no disocclusion reconstruction "
            "behind blurred foreground (coverage-normalised scatter)",
            "velocity motion blur assumes linear motion; "
            "motion_blur_frames is the rotation/deformation reference",
            "sky depth clamped to 60m for DOF in this proof",
        ],
    }
    (PROOF / "wave8_camera_effects.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["ground_truth"], indent=2))
    print("timing", report["timing_s"])
    print("wrote proof/wave8_camera_effects.png/.json")


if __name__ == "__main__":
    main()
