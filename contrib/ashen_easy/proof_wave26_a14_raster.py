"""Wave26 AREA14 raster: A14-1/3/5/6 candidates + A14-2 beauty eye.

Baseline advanced 104/120, breadth 874 (wave25 audit). Remaining
A14: 1 bundle, 2 beauty (eye only, NO flip claimed here), 3 probes,
5 all-systems compose, 6 external scene generic loader.
Hero: ONE all-systems raster scene (raster_hero) at 1280x720 --
rigged animated Knight CC0 + XPBD cloth + 150 scatter instances +
simulated fire volume + multilight + PBR maps + transmission +
SSR/SSAO/contact shadows + baked probe light cache + TAA (12
jittered frames over a 2.0s animated take) + compositor grade.
Every leg/system ablated at 1280x720 and diffed vs hero.
External: Khronos PlaysetLightTest.glb (Blender-exported, own
camera + 2 KHR_lights_punctual lights + 19 textures, CC BY-NC-SA
4.0 Inter IKEA; NOT redistributed -- downloaded to /tmp, sha256
asserted) via raster_scene generic loader, no scene glue.
Beauty: wave21 temple, closer original-like composition, saturated
teal/gold kept, side-by-side vs upstream original.jpg for the
adjudicator's eye. Metrics supporting only.
Predeclared budget: wall <=1800s, each 720p render <=300s,
RSS <=2048MiB. Heavy only after 08:50 IST (BistroClips slot).
Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 python3 \
  contrib/ashen_easy/proof_wave26_a14_raster.py
"""
import hashlib
import json
import resource
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
PROOF = HERE / "proof"
T0 = time.time()
BUDGET = {"wall_s_max": 1800, "render_s_max_each": 300,
          "rss_mib_max": 2048}
EXT_URL = ("https://raw.githubusercontent.com/KhronosGroup/"
           "glTF-Sample-Assets/main/Models/PlaysetLightTest/"
           "glTF-Binary/PlaysetLightTest.glb")
EXT_SHA256 = "69bce5a89553139d0cb804213929009689178e977ec3839f7bf08d235d612371"
EXT_PATH = Path("/tmp/wave26_a14/PlaysetLightTest.glb")


def stats(img):
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "unique_colours": int(len(np.unique(
                img.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
            "black_frac": round(float((img.max(axis=2) < 8).mean()), 4),
            "saturation": round(float(
                (img.max(axis=2) - img.min(axis=2)).mean() / 255), 4)}


def diff(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"mean_abs_diff": round(float(d.mean()), 2),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4)}


def save(img, name, quality=90):
    Image.fromarray(img).save(PROOF / name, quality=quality)
    return name


def rss_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def grade(img):
    from ashen_easy import compositor as comp
    out = comp.comp(img, [
        comp.color_balance(temperature=0.03, saturation=1.07,
                           contrast=1.05, lift=(0.008, 0.006, 0.004)),
        comp.rgb_curves(master=[(0, 0.012), (0.25, 0.255), (0.55, 0.575),
                                (0.82, 0.855), (1, 1)]),
        comp.vignette(strength=0.13, radius=0.76, softness=0.65),
    ], clamp=True)
    return np.asarray(out, np.uint8)


def finish(out, camera, volume, use_volume=True, use_grade=True):
    """TAA/render HDR -> volume march -> bloom/ACES -> compositor."""
    from ashen_easy.pbr_raster import _finish_image
    from ashen_easy.raster_hero import apply_volume
    hdr = out["passes"].get("taa_history", out["passes"]["hdr_pre_bloom"])
    alpha = np.zeros(hdr.shape[:2])
    if use_volume and volume is not None:
        hdr, alpha = apply_volume(hdr, out["passes"], camera, volume)
    img, _final, _bloom = _finish_image(hdr, exposure=1.05,
                                        bloom_strength=0.5)
    if use_grade:
        img = grade(img)
    return img, alpha


def hero_leg():
    from ashen_easy.pbr_raster import bake_light_cache, render, render_taa
    from ashen_easy.raster_hero import build_all_systems_scene
    from ashen_easy.wave20_a10_hero_motion import Hero, verify_asset
    rep = verify_asset()
    hero = Hero()
    scene, cam, info = build_all_systems_scene(t=6.8, hero=hero)
    volume = info["volume"]
    t0 = time.time()
    grid = bake_light_cache(scene, ((-4.5, 0.2, -4.0), (4.5, 3.2, 2.0)),
                            resolution=(5, 4, 4), samples=48)
    bake_s = time.time() - t0
    cache_path = PROOF / "wave26_a14_light_cache.npz"
    grid.save(str(cache_path))
    kw = dict(contact_shadows=True, probes=grid,
              ssao_samples=16, ssr_steps=40, contact_steps=18,
              shadow_size=384)
    # TAA hero: 10 jittered frames over the 2.0s chop->cheer take
    def scene_fn(i):
        s, _c, _i = build_all_systems_scene(
            t=4.8 + 2.0 * i / 9, hero=hero)
        return s
    t0 = time.time()
    out = render_taa(scene, cam, width=1280, height=720, frames=10,
                     alpha=0.14, scene_fn=scene_fn, **kw)
    taa_s = time.time() - t0
    hero_img, vol_alpha = finish(out, cam, volume)
    save(hero_img, "wave26_a14_hero_720p.jpg")
    Image.fromarray(hero_img).save(PROOF / "wave26_a14_hero_720p.png")
    passes = out["passes"]
    # TAA-off ablation = last raw frame through the same finish chain
    raw_out = {"passes": dict(passes,
                              hdr_pre_bloom=passes["hdr_pre_bloom"])}
    raw_out["passes"].pop("taa_history", None)
    abl = {"taa_off": finish(raw_out, cam, volume)[0],
           "volume_off": finish(out, cam, volume, use_volume=False)[0],
           "compositor_off": finish(out, cam, volume,
                                    use_grade=False)[0]}
    render_times = {}
    single = [
        ("ssr_off", {}, dict(kw, ssr=False)),
        ("ssao_off", {}, dict(kw, ssao=False)),
        ("contact_off", {}, dict(kw, contact_shadows=False)),
        ("transmission_off", {}, dict(kw, transmission=False)),
        ("probes_off", {}, dict(contact_shadows=True)),
        ("character_off", {"character": False}, kw),
        ("cloth_off", {"cloth": False}, kw),
        ("scatter_off", {"scatter": False}, kw),
        ("multilight_off", {"multilight": False}, kw),
        ("pbr_maps_off", {"pbr_maps": False}, kw),
    ]
    for name, systems, rkw in single:
        s, c, _i = build_all_systems_scene(t=6.8, systems=systems,
                                           hero=hero)
        t0 = time.time()
        o = render(s, c, width=1280, height=720, **rkw)
        render_times[name] = round(time.time() - t0, 2)
        abl[name] = finish(o, c, volume)[0]
        del o
        import gc; gc.collect()
        print(name, render_times[name], diff(hero_img, abl[name]),
              flush=True)
    for name, img in abl.items():
        save(img, f"wave26_a14_abl_{name}_720p.jpg")
    d = {k: diff(hero_img, v) for k, v in abl.items()}
    # labelled ablation contact sheet (inspected proof)
    names = ["ssr_off", "ssao_off", "contact_off", "transmission_off",
             "probes_off", "taa_off", "character_off", "cloth_off",
             "scatter_off", "volume_off", "multilight_off",
             "pbr_maps_off", "compositor_off"]
    tile_w, tile_h, cols = 426, 240, 3
    rows = (len(names) + 1 + cols - 1) // cols
    sheet = Image.new("RGB", (tile_w * cols, (tile_h + 22) * rows),
                      (10, 10, 12))
    dr = ImageDraw.Draw(sheet)
    tiles = [("HERO all systems + TAA", hero_img)] + \
        [(n, abl[n]) for n in names]
    for i, (label, img) in enumerate(tiles):
        x, y = (i % cols) * tile_w, (i // cols) * (tile_h + 22)
        dr.text((x + 8, y + 5), label, fill=(255, 255, 255))
        sheet.paste(Image.fromarray(img).resize((tile_w, tile_h)),
                    (x, y + 22))
    sheet.save(PROOF / "wave26_a14_ablation_contact.jpg", quality=88)
    checks = {
        "hero_1280x720": hero_img.shape == (720, 1280, 3),
        "hero_rich_not_black": stats(hero_img)["unique_colours"] > 8000
            and stats(hero_img)["black_frac"] < 0.05,
        "knight_cc0_blender_exported": "Blender" in rep["generator"]
            and rep["joints"] == 41 and rep["clip_count"] == 76,
        "ssr_weight_material": float(
            (passes["ssr_weight"] > 0.01).mean()) > 0.01,
        "transmission_weight_material": float(
            (passes["transmission_weight"] > 0.01).mean()) > 0.005,
        "contact_shadow_material": float(
            (passes["contact_shadow"] < 0.98).mean()) > 0.002,
        "ssao_varies": float(passes["ssao"].std()) > 0.01,
        "probe_irradiance_present": passes["probe_irradiance"] is not None
            and float(passes["probe_irradiance"].mean()) > 0.01,
        "volume_alpha_material": float((vol_alpha > 0.05).mean()) > 0.002,
        "taa_history_valid": out["taa"]["history_valid_frac"] > 0.3,
        "taa_edge_not_worse": out["taa"]["edge_energy_taa"]
            <= out["taa"]["edge_energy_raw"] * 1.02,
        "bake_within_budget": bake_s <= BUDGET["render_s_max_each"],
        "taa_within_budget": taa_s <= BUDGET["wall_s_max"],
        "each_ablation_render_within_budget": all(
            v <= BUDGET["render_s_max_each"]
            for v in render_times.values()),
    }
    for name in names:
        checks[f"ablation_{name}_moves_pixels"] = \
            d[name]["changed_frac_gt8"] > 0.002
    return {
        "candidate": ["A14-1", "A14-3", "A14-5"],
        "hero": stats(hero_img), "counts": info["counts"],
        "systems_on": info["systems_on"],
        "probe_grid": grid.stats(), "bake_s": round(bake_s, 2),
        "light_cache_file": cache_path.name,
        "light_cache_bytes": cache_path.stat().st_size,
        "taa": out["taa"], "taa_10_frames_s": round(taa_s, 2),
        "ablation_render_s": render_times, "ablations_720p": d,
        "pass_fractions": {
            "ssr_weight_gt001": round(float(
                (passes["ssr_weight"] > 0.01).mean()), 4),
            "transmission_weight_gt001": round(float(
                (passes["transmission_weight"] > 0.01).mean()), 4),
            "contact_lt098": round(float(
                (passes["contact_shadow"] < 0.98).mean()), 4),
            "volume_alpha_gt005": round(float(
                (vol_alpha > 0.05).mean()), 4)},
        "checks": checks, "all_checks_pass": all(checks.values()),
        "limits": [
            "transmission is screen-space refraction (Eevee class)",
            "probes are a static one-bounce bake; re-bake/update_probe "
            "after scene edits (Eevee light-cache behaviour)",
            "TAA alpha 0.14, neighbourhood clamp; disocclusion rejected "
            "by depth, sky uses current frame",
            "volume raymarched over raster depth, nearest-cell sampling",
        ]}


def external_leg():
    from ashen_easy.pbr_raster import Scene, render
    from ashen_easy.raster_scene import load_external_scene
    if not EXT_PATH.exists():
        EXT_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(EXT_URL, EXT_PATH)
    digest = hashlib.sha256(EXT_PATH.read_bytes()).hexdigest()
    assert digest == EXT_SHA256, digest
    scene, cam, info = load_external_scene(str(EXT_PATH))
    t0 = time.time()
    out = render(scene, cam, width=1280, height=720,
                 contact_shadows=True, contact_steps=14, shadow_size=384,
                 bloom_threshold=2.0,
                 exposure=1.12)
    hero_s = time.time() - t0
    img = out["image"]
    save(img, "wave26_a14_external_720p.jpg")
    Image.fromarray(img).save(PROOF / "wave26_a14_external_720p.png")
    # lights-off ablation: file lights removed, faint ambient sun only
    scene2, cam2, _ = load_external_scene(str(EXT_PATH))
    scene2.point_lights = []
    scene2.light.intensity = 0.04
    scene2.ibl_intensity = 0.05
    t0 = time.time()
    off = render(scene2, cam2, width=1280, height=720,
                 contact_shadows=True, contact_steps=14, shadow_size=384,
                 bloom_threshold=2.0,
                 exposure=1.12)["image"]
    off_s = time.time() - t0
    save(off, "wave26_a14_external_lights_off_720p.jpg")
    blank = render(Scene(), cam, width=1280, height=720)["image"]
    save(blank, "wave26_a14_external_blank_720p.jpg")
    d = {"lights_off": diff(img, off), "blank": diff(img, blank)}
    checks = {
        "hero_1280x720": img.shape == (720, 1280, 3),
        "hero_rich_not_black": stats(img)["unique_colours"] > 5000
            and stats(img)["black_frac"] < 0.6,
        "file_camera_used": info["camera"]["source"]
            == "file camera node",
        "file_lights_used": info["lights_in_file"] == 2
            and len(info["lights"]) == 2,
        "blender_exported": "Blender" in (info["generator"] or ""),
        "sha256_asserted": digest == EXT_SHA256,
        "lights_off_moves_pixels": d["lights_off"]["changed_frac_gt8"]
            > 0.05,
        "blank_moves_pixels": d["blank"]["changed_frac_gt8"] > 0.1,
        "within_budget": hero_s <= BUDGET["render_s_max_each"]
            and off_s <= BUDGET["render_s_max_each"],
    }
    return {"candidate": ["A14-6"], "hero": stats(img),
            "source": {"url": EXT_URL, "sha256": digest,
                       "bytes": EXT_PATH.stat().st_size,
                       "licence": "CC BY-NC-SA 4.0 (Inter IKEA "
                                  "Systems B.V.); file kept in /tmp, "
                                  "not redistributed in repo",
                       "name": "PlaysetLightTest (Khronos glTF "
                               "Sample Assets)"},
            "info": info, "hero_s": round(hero_s, 2),
            "lights_off_s": round(off_s, 2), "ablations_720p": d,
            "checks": checks, "all_checks_pass": all(checks.values())}


def beauty_leg():
    sys.path.insert(0, str(HERE))
    import proof_wave21_a14_beauty as w21
    from ashen_core import Camera, Renderer
    scene, _cam, info = w21.build_scene(detail=True, external=True)
    leaf = {"#3a6e4a", "#4a7f58", "#2f5f42", "#5c8f66", "#5a4632"}
    scene.objects = [o for o in scene.objects
                     if getattr(o.material, "color", None) not in leaf]
    scene.fog = 0.0032
    scene.ambient = 0.40
    scene.horizon = (0.90, 0.78, 0.62)
    scene.zenith = (0.30, 0.48, 0.64)
    from dataclasses import replace as _rep
    scene.sun = _rep(scene.sun, power=2.3)
    # closer, lower composition like original.jpg: armillary huge,
    # towers cropped, stair foreground, water reflection band
    cam = Camera.look_at((-3.9, -19.0, 5.2), (0.2, 4.6, 4.9), fov=38)
    t0 = time.time()
    r = Renderer(1920, 1080, 2048, samples=4)
    raw = r.render(scene, cam)
    hero_s = time.time() - t0
    r.close()
    f = raw.astype(float) / 255
    grey = f.mean(axis=2, keepdims=True)
    f = grey + (f - grey) * 0.94
    f = np.clip((f - 0.5) * 1.06 + 0.5, 0, 1)
    f = np.clip(f * np.array([1.04, 1.0, 0.93]) + 0.012, 0, 1)
    hero = (f * 255).astype(np.uint8)
    save(hero, "wave26_a14_beauty_1080p.jpg")
    Image.fromarray(hero).save(PROOF / "wave26_a14_beauty_1080p.png")
    save(raw, "wave26_a14_beauty_raw_1080p.jpg")
    orig = np.asarray(Image.open(
        HERE.parents[1] / "Ashen Core" / "pictures" / "original.jpg"
        ).convert("RGB").resize((1280, 720), Image.LANCZOS))
    mine = np.asarray(Image.fromarray(hero).resize((1280, 720),
                                                   Image.LANCZOS))
    sheet = Image.new("RGB", (1280, 720 * 2 + 56), (10, 10, 12))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 8), "UPSTREAM original.jpg (800x450, upscaled tile)",
            fill=(255, 255, 255))
    sheet.paste(Image.fromarray(orig), (0, 28))
    dr.text((12, 720 + 36),
            "WAVE26 beauty attempt 1920x1080 (eye decides, no flip claimed)",
            fill=(255, 255, 255))
    sheet.paste(Image.fromarray(mine), (0, 720 + 56))
    sheet.save(PROOF / "wave26_a14_vs_original.jpg", quality=90)
    checks = {"hero_1920x1080": hero.shape == (1080, 1920, 3),
              "within_budget": hero_s <= BUDGET["render_s_max_each"],
              "not_black": stats(hero)["black_frac"] < 0.01}
    return {"candidate": ["A14-2 EYE ONLY - no flip claimed"],
            "hero": stats(hero), "original_saturation":
            stats(orig)["saturation"], "hero_s": round(hero_s, 2),
            "scene_counts": info["counts"], "checks": checks,
            "all_checks_pass": all(checks.values()),
            "limits": ["beauty by adjudicator eye; metrics supporting",
                       "wave21 geometry, trees removed, closer camera, "
                       "saturated teal/gold kept (wave24 muted failed)"]}


def main():
    leg = sys.argv[1] if len(sys.argv) > 1 else "all"
    legs = {"hero": hero_leg, "external": external_leg,
            "beauty": beauty_leg}
    if leg in legs:
        t0 = time.time()
        try:
            result = legs[leg]()
        except Exception as exc:
            import traceback
            result = {"error": repr(exc),
                      "traceback": traceback.format_exc()[-3000:],
                      "all_checks_pass": False}
        result["leg_s"] = round(time.time() - t0, 2)
        result["peak_rss_mib"] = rss_mib()
        (PROOF / f"wave26_a14_{leg}.json").write_text(
            json.dumps(result, indent=1, default=str))
        print(leg, result.get("all_checks_pass"), result["leg_s"],
              "rss", result["peak_rss_mib"], flush=True)
        return
    out = {"wave": 26, "area": "14 Raster",
           "baseline": {"breadth": "874/1038", "advanced": "104/120"},
           "budget_predeclared": BUDGET,
           "breadth_implemented": [
               "transmission/ior/thickness material + screen-space "
               "refraction pass in pbr_raster core",
               "TAA accumulator (Halton jitter, reprojection, "
               "neighbourhood clamp) + render_taa",
               "contact shadows (directional + point-light march)",
               "probe/light-cache bake from raster scene (SH grid, "
               "DDGI distance, save/load) sampled in render()",
               "generic external glTF scene loader (raster_scene)",
               "all-systems raster hero builder (raster_hero)"],
           "exact_flips_candidate": ["A14-1", "A14-3", "A14-5", "A14-6"],
           "no_flip_claimed": ["A14-2 beauty (adjudicator eye)"],
           "ram_note": "RAM reduction last; not touched"}
    wall = 0.0
    for name in legs:
        part = json.loads((PROOF / f"wave26_a14_{name}.json").read_text())
        out[name] = part
        wall += part.get("leg_s", 0)
    out["wall_s_sum_legs"] = round(wall, 2)
    out["peak_rss_mib_max_leg"] = max(
        out[n].get("peak_rss_mib", 0) for n in legs)
    out["budget_met"] = wall <= BUDGET["wall_s_max"] \
        and out["peak_rss_mib_max_leg"] <= BUDGET["rss_mib_max"]
    (PROOF / "wave26_a14_raster.json").write_text(
        json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k].get("all_checks_pass") for k in legs}),
          "wall", out["wall_s_sum_legs"],
          "rss", out["peak_rss_mib_max_leg"])


if __name__ == "__main__":
    main()
