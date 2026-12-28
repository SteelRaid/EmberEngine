"""Proof render for pbr_raster: GGX / IBL split-sum / ACES / bloom / SSAO / SSR.

Run: python3 contrib/ashen_easy/proof/pbr_raster_proof.py
Writes proof/pbr_raster.png (contact sheet) + proof/pbr_raster.json (stats).
"""
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from pbr_raster import (Camera, DirectionalLight, Environment, PBRMaterial,
                        PointLight, Scene, box, cylinder, linear_to_srgb,
                        plane, render, save_png, sphere)

HERE = pathlib.Path(__file__).resolve().parent


def build_scene():
    sun = (0.55, 0.75, 0.35)
    scene = Scene(env=Environment.procedural_sky(sun_dir=sun, sun_intensity=22.0),
                  ibl_intensity=0.85)
    scene.light = DirectionalLight(direction=sun, intensity=3.2)
    scene.point_lights = [PointLight(position=(-2.6, 1.8, 1.6),
                                     color=(0.45, 0.6, 1.0), intensity=7.0)]
    # glossy dark floor -> SSR + GGX sun streak
    scene.add(plane(40), PBRMaterial("#0d0f13", roughness=0.3, metallic=0.0))
    for ix in range(-4, 4):                  # glossy checker tiles -> SSR reads
        for iz in range(-2, 3):
            tone = "#1b1e26" if (ix + iz) % 2 == 0 else "#12141a"
            scene.add(box((1.58, 0.04, 1.58)),
                      PBRMaterial(tone, roughness=0.09, metallic=0.0),
                      position=(ix * 1.6 + 0.8, 0.02, iz * 1.6 - 0.4))
    # back row: gold metal, roughness gradient 0.05 -> 0.9 (GGX + IBL prefilter)
    scene.add(box((6.6, 0.55, 0.95)), PBRMaterial("#23262d", roughness=0.6),
              position=(0, 0.315, -1.55))
    for i, r in enumerate([0.05, 0.2, 0.35, 0.55, 0.75, 0.95]):
        scene.add(sphere(0.42, 36, 24),
                  PBRMaterial("#d4a24a", roughness=r, metallic=1.0),
                  position=(-2.5 + i * 1.0, 1.01, -1.55))
    # front row: dielectrics (red glossy, blue satin, white matte, chrome)
    scene.add(sphere(0.5, 36, 24), PBRMaterial("#b81f24", roughness=0.12),
              position=(-1.9, 0.54, 0.55))
    scene.add(sphere(0.5, 36, 24), PBRMaterial("#1d4f9c", roughness=0.38),
              position=(-0.65, 0.54, 0.75))
    scene.add(sphere(0.5, 36, 24), PBRMaterial("#e8e6e1", roughness=0.85),
              position=(0.6, 0.54, 0.75))
    scene.add(sphere(0.5, 36, 24),
              PBRMaterial("#f2f2f2", roughness=0.04, metallic=1.0),
              position=(1.85, 0.54, 0.55))
    # emissive bar + orb -> bloom; boxes/cylinder -> SSAO contact + shadows
    scene.add(box((3.6, 0.09, 0.09)),
              PBRMaterial("#000000", roughness=0.4, emissive="#ffb45e",
                          emissive_strength=14.0),
              position=(0, 2.1, -2.3))
    scene.add(sphere(0.22, 40, 28),
              PBRMaterial("#000000", roughness=0.4, emissive="#57c8ff",
                          emissive_strength=10.0),
              position=(2.75, 0.95, -0.7))
    scene.add(cylinder(0.16, 0.95), PBRMaterial("#3a3f47", roughness=0.5,
                                                metallic=0.6),
              position=(2.75, 0.475, -0.7))
    scene.add(box((0.8, 0.8, 0.8)), PBRMaterial("#7a4a2b", roughness=0.7),
              position=(-3.0, 0.4, -0.35), rotate_y=0.5)
    scene.add(box((0.55, 0.55, 0.55)), PBRMaterial("#2e6e5e", roughness=0.45),
              position=(-2.95, 1.08, -0.35), rotate_y=0.95)
    return scene


def panel(arr_linear, label_h=26):
    img = (linear_to_srgb(np.clip(arr_linear, 0, 1)) * 255).astype(np.uint8)
    return img


def main():
    scene = build_scene()
    cam = Camera(position=(0.2, 1.95, 5.6), look_at=(0, 0.6, -0.4), fov_deg=42)
    t0 = time.time()
    print("render beauty...", flush=True)
    out = render(scene, cam, width=768, height=432, exposure=0.95,
                 bloom_strength=0.35, bloom_threshold=1.2, fog_density=0.010, ssao_strength=1.5, ssao_radius=0.5)
    t_beauty = time.time() - t0
    # comparison renders (same scene): no ACES, no bloom/ssao/ssr
    print("render comparisons...", flush=True)
    raw = render(scene, cam, width=384, height=216, exposure=0.95,
                 tonemap="none")
    plain = render(scene, cam, width=384, height=216, exposure=0.95,
                   bloom=False, ssao=False, ssr=False)
    p = out["passes"]
    ssao_small = np.repeat(np.repeat(p["ssao"][::2, ::2, None], 3, axis=2), 1, 0)
    ssr_small = panel(np.clip(p["ssr"][::2, ::2] * p["ssr_weight"][::2, ::2, None]
                              * 2.5, 0, 1))
    # contact sheet: beauty on top, 4 half-size panels below
    bottom = np.concatenate([
        np.concatenate([raw["image"], plain["image"]], axis=1),
        np.concatenate([(ssao_small * 255).astype(np.uint8), ssr_small], axis=1),
    ], axis=0)
    sheet = np.concatenate([out["image"], bottom], axis=0)
    save_png(sheet, HERE / "pbr_raster.png")
    save_png(out["image"], HERE / "pbr_raster_beauty.png")
    stats = {
        "beauty_render_s": round(t_beauty, 2),
        "resolution": [768, 432],
        "hdr_max": float(out["hdr"].max()),
        "bloom_max": float(p["bloom"].max()),
        "bloom_pixels_above_0.05": int((p["bloom"].max(2) > 0.05).sum()),
        "ssao_min": float(p["ssao"].min()),
        "ssao_pixels_below_0.85": int((p["ssao"] < 0.85).sum()),
        "ssr_hit_pixels": int((p["ssr_weight"] > 0.02).sum()),
        "ssr_weight_max": float(p["ssr_weight"].max()),
        "shadow_pixels_partial": int(((p["shadow"] > 0.05)
                                      & (p["shadow"] < 0.95)).sum()),
        "panels": ["beauty ACES+bloom+SSAO+SSR (top)",
                   "no tonemap (bottom-left)", "ACES no bloom/SSAO/SSR",
                   "SSAO pass", "SSR contribution"],
    }
    (HERE / "pbr_raster.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
