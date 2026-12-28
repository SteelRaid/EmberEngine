"""Wave29 adjudication supplement: ISOLATED A14 leg/system ablations.

Wave26 hero ablations diffed single-frame renders vs a TAA hero
accumulated over a 2.0s animated take (confounded by motion/TAA), and
probes_off also dropped quality settings. Here every off-variant is
the same scene, same frame (t=6.8), same settings, no TAA except the
TAA leg itself, at 384x216 (light). Base = all legs on.
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ashen_easy.pbr_raster import bake_light_cache, render, render_taa, _finish_image
from ashen_easy.raster_hero import build_all_systems_scene, apply_volume
from ashen_easy.wave20_a10_hero_motion import Hero
from PIL import Image, ImageDraw

W, H = 384, 216
PROOF = Path(__file__).parent

def diff(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_frac_gt8": round(float((d.max(2) > 8).mean()), 4),
            "mean_abs_diff": round(float(d.mean()), 3)}

def main():
    t0 = time.time()
    hero = Hero()
    scene, cam, info = build_all_systems_scene(t=6.8, hero=hero)
    volume = info["volume"]
    grid = bake_light_cache(scene, ((-4.5, 0.2, -4.0), (4.5, 3.2, 2.0)),
                            resolution=(5, 4, 4), samples=32)
    kw = dict(contact_shadows=True, probes=grid, ssao_samples=16,
              ssr_steps=40, contact_steps=18, shadow_size=384)
    base_out = render(scene, cam, width=W, height=H, **kw)
    # base with volume through same finish chain as wave26 (no grade:
    # grade is common-mode; compositor leg already clean in wave26)
    def finish(out, use_volume=True):
        hdr = out["passes"].get("taa_history", out["passes"]["hdr_pre_bloom"])
        alpha = np.zeros(hdr.shape[:2])
        if use_volume and volume is not None:
            hdr, alpha = apply_volume(hdr, out["passes"], cam, volume)
        img, _, _ = _finish_image(hdr, exposure=1.05, bloom_strength=0.5)
        return img, alpha
    base, vol_alpha = finish(base_out)
    imgs = {"base_all_on": base}
    variants = {
        "ssr_off": ({}, dict(kw, ssr=False)),
        "ssao_off": ({}, dict(kw, ssao=False)),
        "contact_off": ({}, dict(kw, contact_shadows=False)),
        "transmission_off": ({}, dict(kw, transmission=False)),
        "probes_off": ({}, {k: v for k, v in kw.items() if k != "probes"}),
        "pbr_maps_off": ({"pbr_maps": False}, kw),
        "character_off": ({"character": False}, kw),
        "cloth_off": ({"cloth": False}, kw),
        "scatter_off": ({"scatter": False}, kw),
        "multilight_off": ({"multilight": False}, kw),
    }
    for name, (systems, rkw) in variants.items():
        s, c, _ = (scene, cam, None) if not systems else \
            build_all_systems_scene(t=6.8, systems=systems, hero=hero)
        o = render(s, c, width=W, height=H, **rkw)
        imgs[name] = finish(o)[0]
        print(name, diff(base, imgs[name]), flush=True)
    imgs["volume_off"] = finish(base_out, use_volume=False)[0]
    taa = render_taa(scene, cam, width=W, height=H, frames=6,
                     alpha=0.14, **kw)
    imgs["taa_on_static"] = finish(taa)[0]
    # TAA-off comparator: last raw jittered frame, same finish chain
    raw = {"passes": {k: v for k, v in taa["passes"].items()
                      if k != "taa_history"}}
    imgs["taa_off_raw"] = finish(raw)[0]
    res = {
        "purpose": "isolated same-frame/same-settings ablations curing "
                   "wave26 TAA-motion confound; 384x216 light proof, "
                   "720p hero remains wave26_a14_hero_720p.png",
        "size": [W, H], "wall_s": round(time.time() - t0, 1),
        "probe_grid": grid.stats(),
        "volume_alpha_gt005_frac": round(float((vol_alpha > 0.05).mean()), 4),
        "pass_fractions_base": {
            "ssr_weight_gt001": round(float((base_out["passes"]["ssr_weight"] > 0.01).mean()), 4),
            "transmission_weight_gt001": round(float((base_out["passes"]["transmission_weight"] > 0.01).mean()), 4),
            "contact_lt098": round(float((base_out["passes"]["contact_shadow"] < 0.98).mean()), 4),
            "ssao_lt098": round(float((base_out["passes"]["ssao"] < 0.98).mean()), 4),
        },
        "taa": taa["taa"],
        "ablations_vs_base": {k: diff(base, v) for k, v in imgs.items()
                              if k not in ("base_all_on", "taa_on_static",
                                           "taa_off_raw")},
        "taa_on_vs_raw": diff(imgs["taa_on_static"], imgs["taa_off_raw"]),
        "counts": info["counts"], "systems_on": info["systems_on"],
    }
    (PROOF / "wave29_adv_a13a14.json").write_text(json.dumps(res, indent=1))
    names = list(imgs)
    cols, tw, th = 4, W // 2, H // 2
    rows = (len(names) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, (th + 18) * rows), (10, 10, 12))
    dr = ImageDraw.Draw(sheet)
    for i, n in enumerate(names):
        x, y = (i % cols) * tw, (i // cols) * (th + 18)
        dr.text((x + 4, y + 3), n, fill=(255, 255, 255))
        sheet.paste(Image.fromarray(imgs[n]).resize((tw, th)), (x, y + 18))
    sheet.save(PROOF / "wave29_adv_a13a14_contact.jpg", quality=88)
    print(json.dumps(res["ablations_vs_base"], indent=1))
    print("taa", res["taa"], res["taa_on_vs_raw"], "wall", res["wall_s"])

if __name__ == "__main__":
    main()
