"""Wave16 A16 hero proof: linear framebuffer AgX core + AOV/crypto graph.

1280x720 hero (HDR sky/sun, fog towers, transmission glass over emissive
core, mirror floor, alpha panel) through ONE graph:
core_linear (GL RGBA16F) + passes_aov_crypto (same scene/camera) ->
alignment -> matte/AOV grade in linear -> HDR bloom in linear -> one AgX.

PREDECLARED BUDGET (declared here before running, asserted by the graph):
  wall time (whole graph)   <= 90 s
  peak RSS                  <= 900 MiB
  retained graph buffers    <= 256 MiB

Writes proof/wave16_a16_{hero,linear_preview,contact}.png,
proof/wave16_a16_graph.exr (linear beauty + depth + heat AOV +
CryptoObject00/01 with manifest, zip) and proof/wave16_a16_graph.json.
Run: xvfb-run -a python3 proof_wave16_a16_linear_graph.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE))

import passes as passes_mod  # noqa: E402
import wave16_a16_linear_graph as w  # noqa: E402

OUT = HERE / "proof"
WIDTH, HEIGHT = 1280, 720
BUDGET = w.Budget(wall_s=90.0, rss_mib=900.0, buffer_mib=256.0)


def panel(img, label, pw=640, ph=360):
    sheet = Image.new("RGB", (pw, ph + 26), (16, 16, 20))
    sheet.paste(Image.fromarray(img).resize((pw, ph)), (0, 26))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 5), label, fill=(255, 255, 255), font=font)
    return sheet


def main():
    OUT.mkdir(exist_ok=True)
    scene, camera, names, labels, aovs, em, tr = w.hero_scene()
    # emissive_core sits inside transmission glass: visible in GL beauty,
    # correctly occluded in the CPU object_id/cryptomatte node.
    result = w.run_a16_graph(scene, camera, names, labels, aovs, em, tr,
                             width=WIDTH, height=HEIGHT, budget=BUDGET,
                             allow_occluded=["emissive_core"])
    stats = result.stats()

    # Linear preview: false-colour-ish log view so HDR >1 is visible as
    # data, plus the graded AgX hero and AOV/crypto panels.
    lin = result.linear.astype(np.float64)
    log_view = np.clip(np.log2(np.maximum(lin, 1e-4)) / 4.0 + 0.5, 0, 1)
    linear_preview = (log_view * 255).round().astype(np.uint8)
    heat = result.aovs["heat"].astype(np.float64)
    heat_img = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    heat_img[..., 0] = np.clip(heat, 0, 1) * 255
    heat_img[..., 1] = np.clip(heat, 0, 1) ** 2 * 160
    matte = result.crypto_object.matte(["glass_orb"])
    matte_img = np.repeat(
        (np.clip(matte, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
    crypto_img = result.crypto_object.preview()

    Image.fromarray(result.display).save(OUT / "wave16_a16_hero.png")
    Image.fromarray(linear_preview).save(
        OUT / "wave16_a16_linear_preview.png")
    panels = [panel(result.display, "AgX ONCE (linear graph hero)"),
              panel(linear_preview, "LINEAR BEAUTY log2 view (HDR>1 kept)"),
              panel(heat_img, "CUSTOM AOV heat"),
              panel(matte_img, "CRYPTOMATTE glass_orb"),
              panel(crypto_img, "CRYPTOMATTE object preview"),
              panel(result.passes.preview("object_id"),
                    "OBJECT ID (AOV node)")]
    contact = Image.new("RGB", (640 * 3, (360 + 26) * 2), (16, 16, 20))
    for i, p in enumerate(panels):
        contact.paste(p, ((i % 3) * 640, (i // 3) * (360 + 26)))
    contact.save(OUT / "wave16_a16_contact.png")

    # One EXR: linear beauty + depth + heat AOV + cryptomatte + manifest.
    channels = {
        "beauty.R": result.linear[..., 0], "beauty.G": result.linear[..., 1],
        "beauty.B": result.linear[..., 2],
        "depth.Z": result.passes.depth,
        "heat.Y": result.aovs["heat"].astype(np.float32),
        **result.crypto_object.channels(),
    }
    metadata = {**result.crypto_object.metadata(),
                "wave": "wave16_a16", "view": "AgX (applied after graph)",
                "frame": 16, "fps": 24.0}
    exr_path = OUT / "wave16_a16_graph.exr"
    passes_mod.write_exr(exr_path, channels, compression="zip",
                         metadata=metadata)
    back = passes_mod.read_exr(exr_path)
    exr_beauty_err = float(np.abs(
        back["beauty.R"].astype(np.float64)
        - result.linear[..., 0].astype(np.float64)).max())
    import cryptomatte as crypto_mod
    loaded = crypto_mod.load_cryptomatte_exr(exr_path)
    matte_err = float(np.abs(loaded.matte("glass_orb")
                             - result.crypto_object.matte("glass_orb")).max())

    graded = result.graded_linear
    checks = {
        "hero_1280x720_ge_720p": result.display.shape == (HEIGHT, WIDTH, 3),
        "linear_hdr_over_1": stats["linear_hdr_pixels_over_1"] > 1000,
        "linear_max_over_2": max(stats["linear_max_rgb"]) > 2.0,
        "mirror_capture_linear_nonempty": stats["mirror_capture_max"] > 0.1,
        "scene_capture_linear_hdr": stats["scene_capture_max"] > 1.0,
        "custom_aovs_present": set(result.aovs)
        == {"heat", "tint", "roughness_proxy"},
        "crypto_object_names": set(result.crypto_object.names)
        == set(names) - {"emissive_core"},  # occluded by glass, declared
        "crypto_material_names": set(result.crypto_material.names)
        == set(labels.values()),
        "alignment_all_pass": result.alignment["all_checks_pass"],
        "graph_order": result.graph_report["order"] == [
            "core_linear", "passes_aov_crypto", "alignment",
            "matte_aov_grade", "linear_bloom", "agx_display"],
        "budget_all_pass": all(
            result.graph_report["budget_checks"].values()),
        "graded_differs_from_linear": float(
            np.abs(graded - lin).mean()) > 0.001,
        "display_rich_not_black": stats["display_unique_colours"] > 15000
        and stats["display_black_frac"] < 0.05,
        "display_clipped_low": stats["display_clipped_frac"] < 0.02,
        "exr_roundtrip_beauty_exact": exr_beauty_err == 0.0,
        "exr_crypto_matte_roundtrip": matte_err == 0.0,
    }
    report = {
        "wave16_a16": "linear framebuffer AgX core (sky/fog/transmission/"
                      "mirror) + custom AOV/cryptomatte in one graph",
        "scene": "mirror floor, fog towers, transmission glass over "
                 "emissive core, cyan ring, emissive bars, gold/red orbs, "
                 "alpha panel; HDR sun disc in linear sky",
        "objects": names, "material_labels": labels,
        "custom_aov_specs": {k: sorted(v) for k, v in aovs.items()},
        "stats": stats,
        "exr": {"path": "proof/wave16_a16_graph.exr",
                "channels": sorted(channels),
                "bytes": exr_path.stat().st_size,
                "beauty_roundtrip_max_err": exr_beauty_err,
                "crypto_matte_roundtrip_max_err": matte_err},
        "limits": "AOV/cryptomatte node = CPU raster of same scene/camera "
                  "(Core vertex format has no object id); alignment "
                  "validated numerically. GL beauty samples=1. "
                  "Horizon/zenith/fog treated as scene-linear radiance.",
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave16_a16_graph.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
