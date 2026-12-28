"""Wave11 proof: panoramic / stereo / shift cameras (camera_projection.py).

One scene, coloured emissive spheres on all four sides of the camera
(front red, right green, behind blue, left magenta) + checker floor.
Panels: perspective, shift_y=+0.22 (view up, camera unmoved), ortho,
equirectangular 360, fisheye equidistant 220, fisheye equisolid 220,
mirrorball 360, stereo side-by-side (off-axis), stereo anaglyph.
Ground truths asserted: blue behind-sphere only in 360 panels, equirect
seam continuity, shift centroid delta = 0.25*width, stereo disparity
zero at convergence / positive nearer, ortho size depth-independent.
Writes proof/wave11_camera.png + .json.  Run: python proof_wave11_camera.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import camera_projection as cp
import pathtrace as pt

HERE = Path(__file__).parent
PROOF = HERE / "proof"
EYE, TGT = (0.0, 0.0, 1.2), (0.0, 6.0, 1.2)


def scene():
    def ball(pos, colour, emit):
        return pt.Sphere(pos, 0.9, pt.Material(colour, roughness=0.85,
                                               emission=emit))
    return pt.Scene(
        spheres=[ball((0, 6, 1.2), "#ff2020", (1.6, 0.1, 0.1)),      # front
                 ball((6, 0, 1.2), "#20ff20", (0.1, 1.6, 0.1)),      # right
                 ball((0, -6, 1.2), "#2020ff", (0.1, 0.1, 1.8)),     # behind
                 ball((-6, 0, 1.2), "#ff20ff", (1.4, 0.1, 1.4)),     # left
                 ball((2.2, 4.0, 0.7), "#ffd040", (0.8, 0.6, 0.1))],  # near
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material("#cfc8ba", roughness=0.9),
                         checker=("#3a3f46", 1.0))],
        sky_horizon=(0.10, 0.12, 0.16), sky_zenith=(0.05, 0.08, 0.18),
        sun_power=1.2)


def tonemap(img):
    img = np.clip(np.asarray(img, float), 0, None)
    return (np.clip(img / (1.0 + img), 0, 1) ** (1 / 2.2) * 255).astype("uint8")


def centroid_x(img, channel, other):
    w = np.clip(img[..., channel] - img[..., other], 0, None)
    return float((w.sum(0) * np.arange(img.shape[1])).sum() / w.sum())


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    sc = scene()
    W, H, SPP = 256, 144, 3
    kw = dict(eye=EYE, target=TGT, spp=SPP, seed=7)
    panels = []
    persp = cp.render_camera(sc, cp.CameraSpec(fov_deg=55), W, H, **kw)
    panels.append(("perspective 55deg (front red only)", persp))
    shifted = cp.render_camera(sc, cp.CameraSpec(fov_deg=55, shift_y=0.22),
                               W, H, **kw)
    panels.append(("shift_y=+0.22 view up, camera unmoved", shifted))
    panels.append(("orthographic scale=11m",
                   cp.render_camera(sc, cp.CameraSpec(
                       type="orthographic", ortho_scale=11), W, H, **kw)))
    pano = cp.render_camera(sc, cp.CameraSpec(type="panoramic"),
                            512, 256, **kw)
    panels.append(("equirectangular 360 (blue behind at seam)", pano))
    for pano_type, fov in (("fisheye_equidistant", 220),
                           ("fisheye_equisolid", 220),
                           ("mirrorball", 360)):
        img = cp.render_camera(sc, cp.CameraSpec(
            type="panoramic", panoramic_type=pano_type, fov_deg=fov),
            216, 216, **kw)
        panels.append((f"{pano_type} {fov}deg", img))
    sbs = cp.render_stereo(sc, cp.CameraSpec(fov_deg=55), 160, 144,
                           eye=EYE, target=TGT, interocular=0.35,
                           convergence_distance=6.0, spp=SPP, seed=7)
    panels.append(("stereo off-axis side-by-side iod=0.35m", sbs))
    ana = cp.render_stereo(sc, cp.CameraSpec(fov_deg=55), W, H,
                           eye=EYE, target=TGT, interocular=0.35,
                           convergence_distance=6.0, mode="anaglyph",
                           spp=SPP, seed=7)
    panels.append(("stereo anaglyph (red L / cyan R)", ana))

    # ---- ground truths -------------------------------------------------
    shift_img = cp.render_camera(sc, cp.CameraSpec(fov_deg=55, shift_x=0.25),
                                 W, H, **kw)
    shift_delta = centroid_x(persp, 0, 1) - centroid_x(shift_img, 0, 1)
    seam = float(np.abs(pano[:, 0] - pano[:, -1]).mean())
    mid = float(np.abs(pano[:, 255] - pano[:, 256]).mean())
    left, right = cp.stereo_pair(cp.CameraSpec(fov_deg=55), EYE, TGT,
                                 interocular=0.35, convergence_distance=6.0,
                                 aspect=W / H)
    disp_conv = cp.disparity_px(left, right, (0, 6, 1.2), W, H)
    disp_near = cp.disparity_px(left, right, (2.2, 4.0, 0.7), W, H)
    ortho = cp.CameraSpec(type="orthographic", ortho_scale=11)
    ortho_w = []
    for depth in (3.0, 30.0):
        a = cp.project(ortho, (-1, depth, 1.2), W, H, eye=EYE, target=TGT)
        b = cp.project(ortho, (1, depth, 1.2), W, H, eye=EYE, target=TGT)
        ortho_w.append(b["px"] - a["px"])
    checks = {
        "blue_behind_only_in_360": bool(
            pano[..., 2].max() > 1.8 * persp[..., 2].max()),
        "equirect_seam_continuous": bool(seam < 0.25),
        "shift_centroid_delta_px": round(shift_delta, 2),
        "shift_expected_px": 0.25 * W,
        "shift_ok": bool(abs(shift_delta - 0.25 * W) < 4),
        "stereo_disparity_at_convergence_px": round(disp_conv, 6),
        "stereo_disparity_near_px": round(disp_near, 2),
        "stereo_ok": bool(abs(disp_conv) < 1e-6 and disp_near > 1),
        "ortho_width_3m_vs_30m_px": [round(w, 3) for w in ortho_w],
        "ortho_ok": bool(abs(ortho_w[0] - ortho_w[1]) < 1e-9),
        "fisheye_corners_black": bool((panels[4][1][0, 0] == 0).all()),
    }
    assert all(v for k, v in checks.items() if k.endswith("_ok")
               or k in ("blue_behind_only_in_360",
                        "equirect_seam_continuous",
                        "fisheye_corners_black")), checks

    # ---- sheet ---------------------------------------------------------
    cell_w, cell_h, label_h = 384, 216, 22
    sheet = Image.new("RGB", (cell_w * 3, (cell_h + label_h) * 3),
                      (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(panels):
        tile = Image.fromarray(tonemap(img))
        tile.thumbnail((cell_w, cell_h))          # keep aspect (fisheye)
        x, y = (i % 3) * cell_w, (i // 3) * (cell_h + label_h)
        sheet.paste(tile, (x + (cell_w - tile.width) // 2,
                           y + label_h + (cell_h - tile.height) // 2))
        draw.text((x + 8, y + 5), label, fill=(235, 235, 235))
    png = PROOF / "wave11_camera.png"
    sheet.save(png)
    report = {"module": "camera_projection", "panels": [p[0] for p in panels],
              "checks": checks, "seam_mean_abs_diff": round(seam, 4),
              "mid_mean_abs_diff": round(mid, 4),
              "render": {"panel": f"{W}x{H}", "spp": SPP,
                         "seconds": round(time.perf_counter() - t0, 1)},
              "describe": cp.describe()}
    (PROOF / "wave11_camera.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(checks, indent=2))
    print(f"wrote {png} ({sheet.size[0]}x{sheet.size[1]}) in "
          f"{report['render']['seconds']}s")


if __name__ == "__main__":
    main()
