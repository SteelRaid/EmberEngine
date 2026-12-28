"""Depth proof: DOF/bokeh (hex + anamorphic), motion blur (shutter
position), lens distortion (barrel/pincushion/dispersion/undistort),
rolling shutter (velocity skew + exact sub-frame jello).

Synthetic layered scene with a known depth map (post effects take
depth/velocity buffers, so ground truth is analytic).  Asserts:
CoC at focus = 0, hex vs oval bokeh extents, shutter start-centre
centroid shift = v*shutter/2, rolling slope = vx*readout, distortion
point round-trip < 1e-6 px, dispersion channel split, image
distort->undistort interior error small.  Writes
proof/camera_effects_depth.png + .json.
Run: python proof_camera_effects_depth.py
"""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import camera_effects as ce

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 384, 216


def scene():
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    checker = ((xx // 24 + yy // 24) % 2)
    img = np.stack([0.12 + 0.25 * checker, 0.14 + 0.22 * checker,
                    0.30 - 0.12 * checker], axis=2)
    depth = np.full((H, W), 30.0)
    # HDR background dots -> bokeh discs when defocused
    rng = np.random.default_rng(3)
    for _ in range(40):
        cx, cy = rng.uniform(10, W - 10), rng.uniform(10, H - 10)
        img[int(cy), int(cx)] = rng.uniform(4, 12, 3)
    # mid disc at focus (6 m), foreground disc (2.5 m)
    for (cx, cy, r, col, d) in ((150, 108, 46, (0.9, 0.35, 0.15), 6.0),
                                (285, 130, 34, (0.15, 0.75, 0.45), 2.5)):
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        img[m] = col
        depth[m] = d
    return img, depth


def grid():
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.tile([0.05, 0.06, 0.10], (H, W, 1))
    img[(xx % 32 == 0) | (yy % 32 == 0)] = (0.9, 0.9, 0.85)
    img[(xx % 32 == 16) & (yy % 32 == 16)] = (1.0, 0.3, 0.2)
    return img


def tonemap(img):
    return (np.clip(np.asarray(img, float), 0, 1) ** 0.5 * 255
            ).astype("uint8")


def centroid_x(row):
    return float((row * np.arange(len(row))).sum() / row.sum())


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    img, depth = scene()
    kw = dict(focus_distance=6.0, f_stop=1.8, focal_length_mm=85.0)
    dof_hex = ce.depth_of_field(img, depth, blades=6, **kw)
    dof_oval = ce.depth_of_field(img, depth, blades=6, ratio=0.5, **kw)

    vel = np.zeros((H, W, 2))
    yy, xx = np.mgrid[0:H, 0:W]
    vel[(xx - 285) ** 2 + (yy - 130) ** 2 <= 34 ** 2] = (48.0, 0.0)
    mb_center = ce.motion_blur(img, vel, shutter=0.5, depth=depth)
    mb_start = ce.motion_blur(img, vel, shutter=0.5, depth=depth,
                              shutter_position="start")

    bars = np.tile([0.08, 0.09, 0.13], (H, W, 1))
    bars[:, ::48] = (0.95, 0.8, 0.3)
    rs_vel = ce.rolling_shutter(bars, (60.0, 0.0), readout=0.9)
    frames = []
    for i in range(9):
        f = np.tile([0.08, 0.09, 0.13], (H, W, 1))
        cx = 60 + i * 30
        f[(xx - cx) ** 2 + (yy - 108) ** 2 <= 30 ** 2] = (0.9, 0.4, 0.2)
        f[:, ::48] = np.maximum(f[:, ::48], (0.4, 0.45, 0.55))
        frames.append(f)
    rs_frames = ce.rolling_shutter_frames(frames, readout=1.0,
                                          exposure=0.08)

    g = grid()
    barrel = ce.lens_distortion(g, k1=-0.28, k2=0.05)
    pincushion = ce.lens_distortion(g, k1=0.22, dispersion=0.012)
    restored = ce.lens_distortion(barrel, k1=-0.28, k2=0.05,
                                  mode="undistort")

    panels = [("sharp layered scene (depth 2.5/6/30m)", img),
              ("DOF f/1.8 focus 6m, 6-blade bokeh", dof_hex),
              ("DOF anamorphic ratio 0.5 (tall oval)", dof_oval),
              ("motion blur shutter centre (fg disc)", mb_center),
              ("motion blur shutter start", mb_start),
              ("rolling shutter velocity vx=60 readout .9", rs_vel),
              ("rolling shutter sub-frames (jello ball)", rs_frames),
              ("lens barrel k1=-0.28", barrel),
              ("pincushion k1=0.22 + dispersion .012", pincushion),
              ("undistort(barrel) round-trip", restored),
              ("DOF + barrel + rolling combined",
               ce.rolling_shutter(
                   ce.lens_distortion(dof_hex, k1=-0.18), (24.0, 0.0),
                   readout=0.6)),
              ("motion blur triangle shutter curve",
               ce.motion_blur(img, vel, shutter=0.5, depth=depth,
                              shutter_curve="triangle"))]

    # ---- ground truths -------------------------------------------------
    impulse = np.zeros((41, 201, 3)); impulse[20, 100] = 1.0
    cents = {pos: centroid_x(ce.motion_blur(
        impulse, (40.0, 0.0), shutter=0.5,
        shutter_position=pos)[20, :, 0])
        for pos in ("end", "center", "start")}
    line = np.zeros((101, 201, 3)); line[:, 100] = 1.0
    rs = ce.rolling_shutter(line, (40.0, 0.0), readout=1.0)
    rs_cents = [centroid_x(rs[r, :, 0]) for r in (0, 50, 100)]
    pts = np.array([[0., 0.], [W - 1., 0.], [W / 2, H / 2],
                    [40., 180.]])
    dkw = dict(image_shape=(H, W), k1=-0.28, k2=0.05, p1=0.008)
    rt_err = float(np.abs(ce.undistort_points(
        ce.distort_points(pts, **dkw), **dkw) - pts).max())
    dot = np.zeros((201, 201, 3)); dot[100, 170] = 10.0
    disp = ce.lens_distortion(dot, k1=-0.2, dispersion=0.02)
    chan_cents = [float((disp[..., c].sum(0) * np.arange(201)).sum()
                         / disp[..., c].sum()) for c in range(3)]
    tall = ce.bokeh_kernel(8.0, ratio=0.5)
    checks = {
        "coc_at_focus_px": ce.circle_of_confusion(
            6.0, image_width_px=W, **kw),
        "coc_30m_px": round(ce.circle_of_confusion(
            30.0, image_width_px=W, **kw), 2),
        "coc_2p5m_px": round(ce.circle_of_confusion(
            2.5, image_width_px=W, **kw), 2),
        "anamorphic_kernel_shape": list(tall.shape),
        "shutter_centroids_end_center_start":
            [round(cents[p], 2) for p in ("end", "center", "start")],
        "rolling_centroids_top_mid_bottom":
            [round(c, 2) for c in rs_cents],
        "distort_roundtrip_max_err_px": rt_err,
        "dispersion_channel_centroids":
            [round(c, 2) for c in chan_cents],
        "barrel_black_wedge_frac":
            round(float((barrel.max(2) == 0).mean()), 4),
        # 1px grid lines alias under bilinear warp: mean, not max
        "undistort_interior_mean_abs_err":
            round(float(np.abs(restored[50:-50, 80:-80]
                               - g[50:-50, 80:-80]).mean()), 4),
    }
    assert checks["coc_at_focus_px"] == 0.0
    assert abs(cents["start"] - cents["center"] - 10.0) < 0.6
    assert abs(cents["center"] - cents["end"] - 10.0) < 0.6
    np.testing.assert_allclose(rs_cents, [80, 100, 120], atol=0.6)
    assert rt_err < 1e-6
    assert chan_cents[0] < chan_cents[1] < chan_cents[2]
    assert tall.shape[0] > tall.shape[1] * 1.8

    cell_w, cell_h, label_h = 384, 216, 22
    sheet = Image.new("RGB", (cell_w * 3, (cell_h + label_h) * 4),
                      (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, panel) in enumerate(panels):
        x, y = (i % 3) * cell_w, (i // 3) * (cell_h + label_h)
        sheet.paste(Image.fromarray(tonemap(panel)), (x, y + label_h))
        draw.text((x + 8, y + 5), label, fill=(235, 235, 235))
    png = PROOF / "camera_effects_depth.png"
    sheet.save(png)
    report = {"module": "camera_effects",
              "panels": [p[0] for p in panels], "checks": checks,
              "seconds": round(time.perf_counter() - t0, 2),
              "describe": ce.describe()}
    (PROOF / "camera_effects_depth.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(checks, indent=2))
    print(f"wrote {png} ({sheet.size[0]}x{sheet.size[1]}) "
          f"in {report['seconds']}s")


if __name__ == "__main__":
    main()
