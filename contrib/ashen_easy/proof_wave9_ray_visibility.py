"""Wave9 proof: ray visibility + light-path bounce caps (pathtrace).

12 same-seed panels (48x27, 48spp, Python path), left-to-right,
top-to-bottom in proof/wave9_ray_visibility.png:
  row1 red sphere: base | camera=False (gone, shadow+bleed stay) |
       shadow=False (left-floor shadow gone) | diffuse=False (bleed down)
  row2 bounce caps: LightPath(diffuse=0) | diffuse=1 | direct_only() |
       mirror base (red emitter behind camera, seen in reflection)
  row3 mirror glossy=False | LightPath(glossy=0) |
       glass base (red sphere through glass) | transmission=False
Metrics + assertions in proof/wave9_ray_visibility.json.
Run: python proof_wave9_ray_visibility.py
"""
import json
import time
from pathlib import Path

import pathtrace as pt

HERE = Path(__file__).parent
PROOF = HERE / "proof"
CAM = pt.Camera(eye=(0, -6, 2.5), target=(0, 0, 0.5))
W, H, SPP, SEED = 48, 27, 48, 3


def region(img, box):
    x0, y0, x1, y1 = box
    ps = [img.pixel(x, y) for y in range(y0, y1) for x in range(x0, x1)]
    return [round(sum(p[c] for p in ps) / len(ps), 4) for c in range(3)]


def red_scene(vis=None):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1,
                           pt.Material((0.9, 0.05, 0.05), roughness=1.0),
                           ray_visibility=vis)],
        planes=[pt.Plane(material=pt.Material((0.9, 0.9, 0.9),
                                              roughness=1.0))],
        sky_horizon=(0, 0, 0), sky_zenith=(0, 0, 0),
        sun_direction=(0.9, -0.3, 1.0), sun_power=3.0, backend="python")


def mirror_scene(vis=None):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1,
                           pt.Material((1, 1, 1), roughness=0.05,
                                       metallic=1.0)),
                 pt.Sphere((0, -9, 2.5), 2.0,
                           pt.Material((0.9, 0.05, 0.05), roughness=1.0,
                                       emission=(2, 0, 0)),
                           ray_visibility=vis)],
        planes=[pt.Plane(material=pt.Material((0.5, 0.5, 0.5),
                                              roughness=1.0))],
        sky_horizon=(0.05, 0.05, 0.05), sky_zenith=(0.05, 0.05, 0.05),
        sun_power=0.5, backend="python")


def glass_scene(vis=None):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1,
                           pt.Material((1, 1, 1), transmission=1.0,
                                       ior=1.5, roughness=0.0)),
                 pt.Sphere((0, 2.5, 1), 1,
                           pt.Material((0.9, 0.05, 0.05), roughness=1.0,
                                       emission=(1.5, 0, 0)),
                           ray_visibility=vis)],
        planes=[pt.Plane(material=pt.Material((0.5, 0.5, 0.5),
                                              roughness=1.0))],
        sun_power=1.0, backend="python")


PANELS = [
    ("base", red_scene(), {}),
    ("camera=False", red_scene({"camera": False}), {}),
    ("shadow=False", red_scene({"shadow": False}), {}),
    ("diffuse=False", red_scene({"diffuse": False}), {}),
    ("diffuse_cap0", red_scene(), {"light_path": pt.LightPath(diffuse=0)}),
    ("diffuse_cap1", red_scene(), {"light_path": pt.LightPath(diffuse=1)}),
    ("direct_only", red_scene(),
     {"light_path": pt.LightPath.direct_only()}),
    ("mirror_base", mirror_scene(), {}),
    ("mirror_glossy=False", mirror_scene({"glossy": False}), {}),
    ("mirror_glossy_cap0", mirror_scene(),
     {"light_path": pt.LightPath(glossy=0)}),
    ("glass_base", glass_scene(), {}),
    ("glass_transmission=False", glass_scene({"transmission": False}), {}),
]


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    images, metrics = {}, {}
    for name, scene, kw in PANELS:
        img = pt.render(scene, CAM, width=W, height=H, spp=SPP, seed=SEED,
                        **kw)
        images[name] = img
        metrics[name] = {
            "centre_rgb": region(img, (20, 10, 28, 17)),
            "left_floor_rgb": region(img, (2, 16, 18, 26)),
            "floor_rgb": region(img, (4, 20, 44, 26)),
            "mirror_rgb": region(img, (20, 8, 28, 16)),
            "rays": img.rays, "backend": img.backend}
        print(name, metrics[name])
    m = metrics
    bleed = lambda n: m[n]["floor_rgb"][0] - m[n]["floor_rgb"][1]
    checks = {
        "camera_off_sphere_gone_centre_green_up":
            m["camera=False"]["centre_rgb"][1]
            > m["base"]["centre_rgb"][1] + 0.15,
        "camera_off_shadow_and_bleed_identical_floor":
            m["camera=False"]["floor_rgb"] == m["base"]["floor_rgb"],
        "shadow_off_left_floor_brighter":
            sum(m["shadow=False"]["left_floor_rgb"])
            > sum(m["base"]["left_floor_rgb"]) + 0.05,
        "diffuse_vis_off_bleed_down": bleed("diffuse=False") < bleed("base"),
        "diffuse_cap_bleed_monotonic":
            bleed("diffuse_cap0") < bleed("diffuse_cap1") < bleed("base"),
        "direct_only_fewer_rays":
            m["direct_only"]["rays"] < m["base"]["rays"],
        "glossy_vis_off_mirror_red_down":
            m["mirror_glossy=False"]["mirror_rgb"][0]
            < m["mirror_base"]["mirror_rgb"][0] - 0.03,
        "glossy_cap0_mirror_dark":
            m["mirror_glossy_cap0"]["mirror_rgb"][0]
            < m["mirror_base"]["mirror_rgb"][0] - 0.05,
        "transmission_vis_off_glass_red_gone":
            m["glass_transmission=False"]["centre_rgb"][0]
            < m["glass_base"]["centre_rgb"][0] - 0.05,
    }
    # contact sheet: 4x3 panels, 4x nearest upscale
    scale, cols = 4, 4
    rows = (len(PANELS) + cols - 1) // cols
    sheet_w, sheet_h = W * scale * cols, H * scale * rows
    pixels = [(0.0, 0.0, 0.0)] * (sheet_w * sheet_h)
    for i, (name, _scene, _kw) in enumerate(PANELS):
        img = images[name]
        ox, oy = (i % cols) * W * scale, (i // cols) * H * scale
        for y in range(H * scale):
            for x in range(W * scale):
                pixels[(oy + y) * sheet_w + ox + x] = \
                    img.pixel(x // scale, y // scale)
    pt.save_png(pt.Image(sheet_w, sheet_h, pixels),
                str(PROOF / "wave9_ray_visibility.png"))
    report = {"panels": [n for n, _s, _k in PANELS], "width": W,
              "height": H, "spp": SPP, "seed": SEED,
              "elapsed_s": round(time.perf_counter() - t0, 2),
              "metrics": metrics, "checks": checks,
              "all_checks_pass": all(checks.values())}
    (PROOF / "wave9_ray_visibility.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(checks, indent=2))
    print("ALL PASS" if report["all_checks_pass"] else "FAIL",
          report["elapsed_s"], "s")
    assert report["all_checks_pass"]


if __name__ == "__main__":
    main()
