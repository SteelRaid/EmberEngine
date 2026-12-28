"""Wave11 proof: light-pass decomposition diffuse/glossy/transmission/volume.

Scene: matte box, gold sphere (glossy highlight), glass sphere
(transmission=0.9), emissive lamp, ground -- noon sun/fog. Asserts the
exact reconstruction color = diffuse+glossy+transmission+volume
+ emission*exp(-fog*depth) on hits, lobe dominance per object, volume
growing with depth, and beauty conservation under the transmission
split. Writes proof/wave11_light_passes.png (contact sheet: color +
4 light passes) + .json + .exr. Run: python proof_wave11_light_passes.py
"""
import json
import time
from pathlib import Path

import numpy as np

import passes as p
from tests.test_wave11_light_passes import NAMES, demo_scene, mask, render

HERE = Path(__file__).parent
PROOF = HERE / "proof"


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    r = render(passes="color depth object_id emission light")
    hit = r.color[..., 3] > 0
    recon = (r.diffuse + r.glossy + r.transmission + r.volume
             + r.emission * np.exp(-r.metadata["fog"] * r.depth)[..., None])
    recon_err = float(np.abs(recon - r.color[..., :3])[hit].max())

    plain = render(fog=0.0, transmission=None,
                   passes="color object_id light")
    split = render(fog=0.0, passes="color object_id light")
    beauty_delta = float(np.abs(plain.color - split.color).max())

    foggy = render(fog=0.08, passes="depth object_id light")
    fhit = foggy.object_id > 0
    depth, vol = foggy.depth[fhit], foggy.volume[fhit].mean(axis=1)
    vol_near = float(vol[depth < np.percentile(depth, 25)].mean())
    vol_far = float(vol[depth > np.percentile(depth, 75)].mean())

    per_object = {}
    for name in NAMES:
        m = mask(r, name)
        per_object[name] = {
            "pixels": int(m.sum()),
            **{k: round(float(getattr(r, k)[m].mean()), 4)
               for k in p.LIGHT_PASS_NAMES},
            "glossy_max": round(float(r.glossy[m].max()), 4),
        }
    checks = {
        "reconstruction_err_lt_2e-6": recon_err < 2e-6,
        "sky_light_zero": all(float(getattr(r, n)[~hit].max()) == 0.0
                              for n in p.LIGHT_PASS_NAMES),
        "matte_diffuse_dominant": (
            per_object["matte"]["diffuse"]
            > 50 * max(per_object["matte"]["glossy"], 1e-6)),
        "gold_glossy_highlight": per_object["gold"]["glossy_max"] > 0.8,
        "glass_transmission_dominant": (
            per_object["glass"]["transmission"]
            > 5 * per_object["glass"]["diffuse"]),
        "transmission_only_on_glass": all(
            per_object[n]["transmission"] == 0.0
            for n in NAMES if n != "glass"),
        "beauty_conserved_by_split": beauty_delta == 0.0,
        "volume_grows_with_depth": vol_far > vol_near + 0.05,
    }
    assert all(checks.values()), checks

    png = PROOF / "wave11_light_passes.png"
    exr = PROOF / "wave11_light_passes.exr"
    r.contact_sheet(str(png), panel_width=320)
    r.save_exr(str(exr))
    loaded = p.load_exr(str(exr))
    assert all(np.array_equal(getattr(loaded, n), getattr(r, n))
               for n in p.LIGHT_PASS_NAMES)

    report = {
        "wave": 11, "feature": "light pass decomposition",
        "passes": list(p.LIGHT_PASS_NAMES),
        "resolution": [r.width, r.height],
        "fog": r.metadata["fog"],
        "reconstruction": "color.rgb = diffuse+glossy+transmission+volume"
                          " + emission*exp(-fog*depth) on alpha>0 hits",
        "reconstruction_max_err": recon_err,
        "beauty_delta_transmission_split": beauty_delta,
        "volume_mean_near_quartile_fog0.08": vol_near,
        "volume_mean_far_quartile_fog0.08": vol_far,
        "per_object_mean_rgb": per_object,
        "checks": checks,
        "exr_channels": sorted(p.read_exr_header(str(exr))["channels"]),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (PROOF / "wave11_light_passes.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("proof:", png, exr)


if __name__ == "__main__":
    main()
