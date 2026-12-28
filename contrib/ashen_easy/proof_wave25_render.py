"""Wave25 RENDER proof (light: 192x108 spp4 python renders + plates).

BSDF library wired into _trace (burley/oren diffuse, GGX-VNDF specular
+ Smith G, anisotropic_ggx, clearcoat_lobe, sheen_lobe, thin_film_rgb,
conductor_fresnel, pick_light portals) + 5 frozen candidate rows:
ambient occlusion bounce, light portals, color balance params,
temporal denoise, oidn external (bridge; no OIDN binary on this box,
fallback labelled honestly). Writes proof/wave25_render_contact.png
+ proof/wave25_render.json. CHECKLIST-FINAL NOT edited, no push.
Run: python3 proof_wave25_render.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compositor as c  # noqa: E402
import denoiser as dn  # noqa: E402
import pathtrace as pt  # noqa: E402

HERE = Path(__file__).parent
W, H, SPP = 192, 108, 4
ROWS = [
    ("Sky / environment lighting", "ambient occlusion bounce",
     "Scene(ao_bounce=, ao_distance=)",
     "test_ambient_occlusion_bounce_darkens_corner"),
    ("Caustics / volumetrics PT", "light portals",
     "Scene(light_portals=[LightPortal(...)]) MIS",
     "test_light_portals_mis_unbiased"),
    ("Color balance / grade", "color balance params",
     "color_balance_params()/ColorBalance.from_params",
     "test_color_balance_params_roundtrip"),
    ("Denoise compositor", "temporal denoise",
     "compositor.temporal_denoise(history=, motion=, alpha=)",
     "test_temporal_denoise_node"),
    ("Denoise compositor", "oidn external",
     "denoiser.oidn_external()/compositor.oidn_external()",
     "test_oidn_external_subprocess_pfm"),
]


def mean_rgb(img):
    n = len(img.pixels)
    return [round(sum(px[i] for px in img.pixels) / n, 4)
            for i in range(3)]


def tile_from_pixels(pixels, w=W, h=H):
    arr = np.asarray(pixels, dtype=np.float64).reshape(h, w, 3)
    arr = np.clip(arr / (arr + 0.6) * 1.6, 0, 1)  # soft tonemap
    return Image.fromarray((arr * 255).astype(np.uint8))


def sphere_scene(mat, **kw):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0, 1), 1, mat),
                 pt.Sphere((-1.6, 0.4, 0.5), 0.5,
                           pt.Material(albedo=(0.2, 0.5, 0.8),
                                       roughness=0.3,
                                       diffuse_model=mat.diffuse_model,
                                       specular_model=mat.specular_model))],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material(albedo=(0.7, 0.7, 0.7),
                                     diffuse_model=mat.diffuse_model))],
        **kw)


def corner(**kw):
    return pt.Scene(
        spheres=[pt.Sphere((0, 0.4, 0.5), 0.5,
                           pt.Material(albedo=(0.8, 0.3, 0.3)))],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material(albedo=(0.85, 0.85, 0.85))),
                pt.Plane((0, 1.2, 0), (0, -1, 0),
                         pt.Material(albedo=(0.85, 0.85, 0.85)))],
        sun_power=0.0, **kw)


def main():
    t0 = time.time()
    tiles, metrics = [], {}
    mats = [
        ("legacy lambert+jitter", pt.Material(albedo=(0.8, 0.2, 0.2),
                                              roughness=0.4)),
        ("burley + ggx_vndf", pt.Material(
            albedo=(0.8, 0.2, 0.2), roughness=0.4,
            diffuse_model="burley", specular_model="ggx_vndf")),
        ("oren + conductor gold", pt.Material(
            albedo=(1.0, 0.7, 0.3), roughness=0.35, metallic=1.0,
            diffuse_model="oren_nayar", specular_model="ggx_vndf",
            conductor_eta=(0.17, 0.35, 1.5),
            conductor_k=(3.1, 2.4, 1.9))),
        ("coat+sheen+film+aniso", pt.Material(
            albedo=(0.3, 0.3, 0.8), roughness=0.5, coat=1.0, sheen=1.0,
            thin_film=1.0, anisotropy=0.8, specular_model="ggx_vndf")),
    ]
    for label, mat in mats:
        img = pt.render(sphere_scene(mat), pt.Camera(), W, H, spp=SPP,
                        seed=2, backend="python")
        tiles.append((label, tile_from_pixels(img.pixels)))
        metrics[label] = {"mean_rgb": mean_rgb(img), "rays": img.rays,
                          "ms": round(img.elapsed_ms, 1)}
    base = pt.render(corner(), pt.Camera(), W, H, spp=SPP, seed=3,
                     backend="python")
    ao = pt.render(corner(ao_bounce=1.0, ao_distance=3.0), pt.Camera(),
                   W, H, spp=SPP, seed=3, backend="python")
    portal = pt.render(corner(light_portals=[pt.LightPortal(
        center=(0, -3, 2), normal=(0, 1, -0.3), width=3, height=2)]),
        pt.Camera(), W, H, spp=SPP, seed=3, backend="python")
    tiles += [("corner base (sky only)", tile_from_pixels(base.pixels)),
              ("ao_bounce=1", tile_from_pixels(ao.pixels)),
              ("light portal MIS", tile_from_pixels(portal.pixels))]
    metrics["ao"] = {"base_mean": mean_rgb(base),
                     "ao_mean": mean_rgb(ao),
                     "darkening": round(
                         1 - sum(mean_rgb(ao)) / sum(mean_rgb(base)), 4),
                     "rays_base": base.rays, "rays_ao": ao.rays}
    metrics["portal"] = {"mean_ratio_vs_base": round(
        sum(mean_rgb(portal)) / sum(mean_rgb(base)), 4),
        "rays": portal.rays}
    # Compositor plates from the burley render (linear -> array).
    arr = np.asarray(tiles[1][1], dtype=np.float64) / 255.0
    rng = np.random.default_rng(1)
    noisy = arr + rng.normal(0, 0.08, arr.shape)
    hist = arr + rng.normal(0, 0.08, arr.shape)
    temporal = c.comp(noisy, [c.temporal_denoise(history=hist,
                                                 alpha=0.25)])
    graded = c.comp(arr, [c.ColorBalance.from_params(
        c.color_balance_params(temperature=0.4, saturation=1.3,
                               lift=(0.02, 0.0, 0.0)))])
    oidn_node = c.oidn_external(fallback=True)
    oidn_out = c.comp(noisy, [oidn_node])
    for label, plate in [("temporal denoise", temporal),
                         ("color balance params", graded),
                         (f"oidn ext ({oidn_node.last_backend})",
                          oidn_out)]:
        tiles.append((label, Image.fromarray(
            (np.clip(plate, 0, 1) * 255).astype(np.uint8))))
    metrics["temporal"] = {
        "mse_noisy": round(float(((noisy - arr) ** 2).mean()), 6),
        "mse_temporal": round(float(((temporal - arr) ** 2).mean()), 6)}
    metrics["oidn"] = {"binary": dn.find_oidn_binary(),
                       "backend_used": oidn_node.last_backend,
                       "mse_out": round(
                           float(((oidn_out - arr) ** 2).mean()), 6)}
    metrics["color_balance_params"] = c.color_balance_params(
        temperature=0.4, saturation=1.3, lift=(0.02, 0.0, 0.0))
    # Contact sheet 3 cols.
    cols, label_h = 3, 22
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * (H + label_h)),
                      (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, tile) in enumerate(tiles):
        x, y = (i % cols) * W, (i // cols) * (H + label_h)
        sheet.paste(tile, (x, y + label_h))
        draw.text((x + 6, y + 5), label, fill=(240, 240, 240))
    out_png = HERE / "proof" / "wave25_render_contact.png"
    sheet.save(out_png)
    checks = {
        "bsdf_tiles_differ": metrics["legacy lambert+jitter"]["mean_rgb"]
        != metrics["burley + ggx_vndf"]["mean_rgb"],
        "ao_darkens": metrics["ao"]["darkening"] > 0,
        "portal_unbiased": 0.85 < metrics["portal"]["mean_ratio_vs_base"]
        < 1.15,
        "temporal_mse_down": metrics["temporal"]["mse_temporal"]
        < metrics["temporal"]["mse_noisy"],
        "oidn_honest": metrics["oidn"]["backend_used"] in (
            "oidn-external", "internal-fallback"),
    }
    report = {
        "wave": 25, "area": "RENDER pathtrace/passes/compositor",
        "light_only": f"{W}x{H} spp{SPP} python renders + plates",
        "baseline": "breadth 740/1038 advanced 104/120",
        "candidate_rows": [
            {"parent": p, "sub_feature": s, "api": a, "test": t}
            for p, s, a, t in ROWS],
        "candidate_count": len(ROWS),
        "bsdf_wiring_no_new_row": "BSDF shading already 6/6; library "
        "now used in _trace (opt-in models, legacy default parity)",
        "checks": checks, "checks_all_true": all(checks.values()),
        "metrics": metrics, "contact_png": str(out_png),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = HERE / "proof" / "wave25_render.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps({"checks": checks, "metrics": metrics,
                      "elapsed_s": report["elapsed_s"]}, indent=2))
    assert all(checks.values()), checks
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
