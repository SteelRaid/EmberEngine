"""Depth proof: light linking + light passes + ray visibility together.

Scene: grey hero sphere (warm key linked ONLY to it), backdrop (cool
fill excluded), red blocker, ground; ungrouped sun. Renders beauty +
diffuse/glossy lobes + raw light-group passes (warm/cool/ungrouped/
environment) with real BVH shadow rays, plus camera-hidden-blocker
and shadow-unlinked variants and a relit-from-passes beauty.
Asserts exact reconstruction, linking isolation, shadow linking and
camera-visibility semantics. Writes proof/light_depth.png (contact
sheet) + .json + .exr. Run: python3 proof_light_depth.py
"""
import json
import time
from pathlib import Path

import numpy as np

import passes as p
from tests.test_light_depth import NAMES, demo_rig, demo_scene, mask

HERE = Path(__file__).parent
PROOF = HERE / "proof"
W, H = 320, 180


def render(**kw):
    return p.render_passes(demo_scene(), width=W, height=H, names=NAMES,
                           passes="color depth object_id emission light",
                           **kw)


def tonemap(arr):
    rgb = 1.0 - np.exp(-np.maximum(arr.astype("float64"), 0))
    return np.rint(np.clip(rgb, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    base = render(linked_rig=demo_rig())
    hidden = render(linked_rig=demo_rig(),
                    ray_visibility={"blocker": {"camera": False}})
    unlinked = render(linked_rig=demo_rig(
        shadow_unlink=("blocker", "hero")))
    hit = base.color[..., 3] > 0
    recon_err = float(np.abs(base.relight_light_groups()
                             - base.color[..., :3])[hit].max())
    lobe_err = float(np.abs(base.diffuse + base.glossy
                            + base.transmission + base.volume
                            - base.color[..., :3])[hit].max())
    per_object = {}
    for name in NAMES:
        m = mask(base, name)
        per_object[name] = {
            "pixels": int(m.sum()),
            **{f"group_{g}": round(float(base.light_groups[g][m].mean()), 4)
               for g in sorted(base.light_groups)},
            "diffuse": round(float(base.diffuse[m].mean()), 4),
            "glossy": round(float(base.glossy[m].mean()), 4),
        }
    ground = mask(base, "ground")
    checks = {
        "group_reconstruction_exact": recon_err < 2e-6,
        "lobe_reconstruction_exact": lobe_err < 2e-6,
        "warm_only_on_hero": all(
            per_object[n]["group_warm"] == 0.0
            for n in NAMES if n != "hero")
            and per_object["hero"]["group_warm"] > 0.1,
        "cool_excluded_from_backdrop":
            per_object["backdrop"]["group_cool"] == 0.0,
        "camera_hidden_blocker_gone_but_shadows":
            int(mask(hidden, "blocker").sum()) == 0
            and float(hidden.color[mask(hidden, "ground")].mean())
            < float(unlinked.color[ground].mean()),
        "shadow_unlink_brightens_ground":
            float(unlinked.color[ground].mean())
            > float(base.color[ground].mean()) + 0.001,
        "relight_warm_off_darkens_hero":
            float(base.relight_light_groups({"warm": 0.0})
                  [mask(base, "hero")].mean())
            < float(base.color[mask(base, "hero")].mean()) - 0.05,
    }
    assert all(checks.values()), checks

    relit = base.relight_light_groups({"warm": 2.5, "cool": 0.4})
    panels = [
        ("BEAUTY", base.preview("color")),
        ("WARM GROUP", base.preview("lightgroup.warm")),
        ("COOL GROUP", base.preview("lightgroup.cool")),
        ("UNGROUPED SUN", base.preview("lightgroup.ungrouped")),
        ("ENVIRONMENT", base.preview("lightgroup.environment")),
        ("DIFFUSE", base.preview("diffuse")),
        ("GLOSSY", base.preview("glossy")),
        ("CAMERA HIDDEN BLOCKER", hidden.preview("color")),
        ("SHADOW UNLINKED", unlinked.preview("color")),
        ("RELIT WARM UP COOL DOWN", tonemap(relit)),
    ]
    cols, label_h, gap = 3, 14, 6
    rows = (len(panels) + cols - 1) // cols
    sheet = np.full((rows * (H + label_h + gap) + gap,
                     cols * (W + gap) + gap, 3), 24, dtype=np.uint8)
    for i, (label, img) in enumerate(panels):
        y0 = gap + (i // cols) * (H + label_h + gap)
        x0 = gap + (i % cols) * (W + gap)
        p._draw_label(sheet, label, x0 + 2, y0 + 3)
        sheet[y0 + label_h:y0 + label_h + H, x0:x0 + W] = img
    png = PROOF / "light_depth.png"
    exr = PROOF / "light_depth.exr"
    p._write_png(str(png), sheet)
    base.save_exr(str(exr))
    loaded = p.load_exr(str(exr))
    assert sorted(loaded.light_groups) == sorted(base.light_groups)
    assert all(np.array_equal(loaded.light_groups[g], base.light_groups[g])
               for g in base.light_groups)

    report = {
        "feature": "light linking + light passes + ray visibility (depth)",
        "resolution": [W, H],
        "groups": sorted(base.light_groups),
        "group_reconstruction": "color.rgb = environment + "
                                "sum(raw_group * intensity * tint)",
        "group_reconstruction_max_err": recon_err,
        "lobe_reconstruction_max_err": lobe_err,
        "per_object_mean": per_object,
        "ground_mean_beauty": round(float(base.color[ground].mean()), 4),
        "ground_mean_shadow_unlinked":
            round(float(unlinked.color[ground].mean()), 4),
        "ground_mean_camera_hidden_blocker":
            round(float(hidden.color[mask(hidden, "ground")].mean()), 4),
        "checks": checks,
        "exr_channels": sorted(p.read_exr_header(str(exr))["channels"]),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (PROOF / "light_depth.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("proof:", png, exr)


if __name__ == "__main__":
    main()
