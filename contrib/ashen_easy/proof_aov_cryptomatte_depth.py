"""Proof: Cycles AOV/passes + cryptomatte depth + EXR zip.

Renders one real scene with all 20 passes + per-object custom AOVs,
a supersampled (AA) object cryptomatte and a material cryptomatte,
writes ZIP EXRs, reloads them, and asserts the numbers in the JSON.

Outputs (proof/): aov_cryptomatte_depth.png (labelled panels),
aov_cryptomatte_depth.exr (20 passes + heat/tint AOVs, zip),
aov_cryptomatte_depth_crypto.exr (CryptoObject + CryptoMaterial, zip),
aov_cryptomatte_depth.json (exact stats + reload errors).

Run: PYTHONDONTWRITEBYTECODE=1 python3 proof_aov_cryptomatte_depth.py
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from ashen_easy.scene_easy import make_scene  # noqa: E402
import cryptomatte as cm  # noqa: E402
import passes as p  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
NAMES = ["ground", "matte", "gold", "glass", "lamp"]
LABELS = {"ground": "stone", "matte": "clay", "gold": "metal",
          "glass": "glass", "lamp": "metal"}


def scene():
    return make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta",
         "material": "matte", "at": [-2.2, 0, 0]},
        {"shape": "sphere", "radius": 0.75, "at": [-0.6, 0, 0],
         "material": "gold", "sides": 24},
        {"shape": "sphere", "radius": 0.75, "at": [1.1, 0, 0],
         "color": "#cfe8ff", "material": "glossy", "sides": 24},
        {"shape": "cylinder", "radius": 0.3, "height": 1.6,
         "at": [2.5, 0, 0], "color": "#ffb347", "sides": 20},
    ], lighting="noon", camera="hero", distance=9)


def panel_sheet(result, crypto, material_crypto, path):
    def grey(arr):
        return np.repeat(np.rint(np.clip(arr, 0, 1) * 255)
                         .astype(np.uint8)[..., None], 3, -1)

    def rgb(arr):
        return np.rint(np.clip(arr, 0, 1) ** (1 / 2.2) * 255) \
            .astype(np.uint8)

    # cryptomatte panels are 320x180 too (supersampled render size)
    panels = [
        ("COLOR", result.preview("color")),
        ("AO", result.preview("ao")),
        ("SHADOW", result.preview("shadow")),
        ("ENVIRONMENT", result.preview("environment")),
        ("MATERIAL ID", result.preview("material_id")),
        ("ALBEDO", result.preview("albedo")),
        ("DIFFUSE COLOR", result.preview("diffuse_color")),
        ("GLOSSY COLOR", result.preview("glossy_color")),
        ("AOV HEAT", grey(result.extra_aovs["heat"])),
        ("AOV TINT", rgb(result.extra_aovs["tint"].astype("float64"))),
        ("CRYPTO OBJECT", crypto.preview()),
        ("MATTE GOLD AA", grey(crypto.matte("gold"))),
        ("CRYPTO MATERIAL", material_crypto.preview()),
        ("MATTE METAL AA", grey(material_crypto.matte("metal"))),
        ("DEPTH", result.preview("depth")),
        ("NORMAL", result.preview("normal")),
    ]
    pw, ph, label_h, gap, cols = 320, 180, 14, 6, 4
    rows = (len(panels) + cols - 1) // cols
    sheet = np.full((rows * (ph + label_h + gap) + gap,
                     cols * (pw + gap) + gap, 3), 24, dtype=np.uint8)
    for i, (label, img) in enumerate(panels):
        y0 = gap + (i // cols) * (ph + label_h + gap)
        x0 = gap + (i % cols) * (pw + gap)
        p._draw_label(sheet, label, x0 + 2, y0 + 3)
        sheet[y0 + label_h:y0 + label_h + ph, x0:x0 + pw] = img
    p._write_png(path, sheet)
    return [label for label, _ in panels]


def main():
    PROOF.mkdir(exist_ok=True)
    t0 = time.time()
    result = p.render_passes(
        scene(), width=320, height=180, passes="full", names=NAMES,
        emission={"lamp": ("#ffb347", 3.0)},
        transmission={"glass": 0.9}, material_labels=LABELS,
        aov_values={"heat": {"gold": 0.9, "glass": 0.2, "lamp": 0.6},
                    "tint": {"gold": (1.0, 0.0, 0.0),
                             "matte": (0.0, 0.5, 0.0),
                             "glass": (0.0, 0.0, 1.0)}})
    crypto = cm.cryptomatte_supersampled(scene(), width=320, height=180,
                                         samples=2, names=NAMES)
    material_crypto = cm.cryptomatte_supersampled(
        scene(), width=320, height=180, samples=2, names=NAMES,
        kind="material", labels=LABELS)
    render_s = time.time() - t0

    exr_path = PROOF / "aov_cryptomatte_depth.exr"
    crypto_path = PROOF / "aov_cryptomatte_depth_crypto.exr"
    png_path = PROOF / "aov_cryptomatte_depth.png"
    result.save_exr(exr_path, compression="zip",
                    metadata={"shot": "aov_depth", "frame": 12,
                               "fps": 24.0})
    channels = {**crypto.channels(), **material_crypto.channels()}
    meta = {**crypto.metadata(), **material_crypto.metadata()}
    p.write_exr(crypto_path, channels, metadata=meta, compression="zip")
    with tempfile.TemporaryDirectory() as d:
        plain = os.path.join(d, "plain.exr")
        result.save_exr(plain)
        plain_bytes = os.path.getsize(plain)
    labels = panel_sheet(result, crypto, material_crypto, png_path)

    # reload everything and measure exact errors
    back = p.load_exr(exr_path)
    loaded_crypto = cm.load_cryptomatte_exr(crypto_path,
                                            layer_name="CryptoObject")
    loaded_material = cm.load_cryptomatte_exr(crypto_path,
                                              layer_name="CryptoMaterial")
    sky, hit = result.object_id == 0, result.object_id > 0
    fog = result.metadata["fog"]
    recon = (result.diffuse + result.glossy + result.transmission
             + result.volume
             + result.emission * np.exp(-fog * result.depth)[..., None])
    gold = result.object_id == 3
    stats = {
        "render_seconds": round(render_s, 2),
        "resolution": [320, 180],
        "passes": result.names(),
        "pass_count": len(result.names()),
        "aov_types": result.metadata["aov_types"],
        "materials": result.metadata["materials"],
        "ao": {"min": float(result.ao.min()),
               "ground_mean": float(result.ao[result.object_id == 1]
                                    .mean()),
               "ground_min": float(result.ao[result.object_id == 1].min()),
               "sky_is_1": bool((result.ao[sky] == 1).all())},
        "shadow": {"rays": result.metadata["shadow_rays"],
                   "shadowed_hit_pixels":
                       int(((result.shadow < 0.5) & hit).sum()),
                   "ground_lit_fraction":
                       float((result.shadow[result.object_id == 1] > 0.5)
                             .mean())},
        "environment_sky_max_error":
            float(np.abs(result.environment[sky]
                         - result.color[sky, :3]).max()),
        "environment_hit_max": float(result.environment[hit].max()),
        "light_reconstruction_max_error_on_hits":
            float(np.abs(recon[hit] - result.color[hit, :3]).max()),
        "aov_heat_gold_mean":
            float(result.extra_aovs["heat"][gold].mean()),
        "cryptomatte_object": {
            name: {"coverage_px": float(crypto.matte(name).sum()),
                   "partial_px": int(((crypto.matte(name) > 0)
                                      & (crypto.matte(name) < 1)).sum())}
            for name in crypto.names},
        "cryptomatte_material_names": material_crypto.names,
        "cryptomatte_metal_coverage_px":
            float(material_crypto.matte("metal").sum()),
        "cryptomatte_total_coverage_px":
            float(sum(crypto.matte(n).sum() for n in crypto.names)),
        "exr": {"zip_bytes": os.path.getsize(exr_path),
                "uncompressed_bytes": plain_bytes,
                "crypto_zip_bytes": os.path.getsize(crypto_path),
                "channels": len(p.read_exr_header(exr_path)["channels"]),
                "reload_passes": back.names(),
                "reload_ao_max_error":
                    float(np.abs(back.ao - result.ao).max()),
                "reload_material_id_exact":
                    bool((back.material_id == result.material_id).all()),
                "reload_heat_max_error":
                    float(np.abs(back.extra_aovs["heat"]
                                 - result.extra_aovs["heat"]).max()),
                "reload_crypto_gold_max_error":
                    float(np.abs(loaded_crypto.matte("gold")
                                 - crypto.matte("gold")).max()),
                "reload_material_metal_max_error":
                    float(np.abs(loaded_material.matte("metal")
                                 - material_crypto.matte("metal")).max())},
        "png_panels": labels,
        "png_bytes": os.path.getsize(png_path),
    }
    assert stats["pass_count"] == 20
    assert stats["ao"]["ground_min"] < 0.9
    assert stats["shadow"]["shadowed_hit_pixels"] > 100
    assert stats["environment_sky_max_error"] == 0.0
    assert stats["cryptomatte_object"]["gold"]["partial_px"] > 20
    assert stats["exr"]["zip_bytes"] < stats["exr"]["uncompressed_bytes"]
    assert stats["exr"]["reload_ao_max_error"] == 0.0
    assert stats["exr"]["reload_crypto_gold_max_error"] == 0.0
    out = PROOF / "aov_cryptomatte_depth.json"
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("wrote", png_path, exr_path, crypto_path, out)


if __name__ == "__main__":
    main()
