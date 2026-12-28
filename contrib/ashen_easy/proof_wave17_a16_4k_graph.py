"""Wave17 A16 sub4+sub5 hero proof: 4K EXR + passes/denoise/grade graph.

3840x2160, same hero scene/camera as wave16, ONE graph:
passes_tiled (9x 1280x720 shifted-frustum tiles -> slim depth/normal/
albedo/ids/custom AOVs) -> core_linear (GL RGBA16F) -> alignment ->
denoise_guided (seeded synthetic noise, real albedo/normal/depth
guides, PSNR vs clean) -> matte_aov_grade -> linear_bloom ->
agx_display (once) -> exr_write (streaming ZIP multilayer) ->
exr_verify (streaming per-channel max error).

PREDECLARED BUDGET (declared here before running, asserted by graph):
  wall time (whole graph incl. EXR write+verify) <= 360 s
  peak RSS                                       <= 1280 MiB
  retained graph buffers                         <= 400 MiB
(Wave16 at 720p measured 32.2s / 754.5 MiB / 164 MiB; naive 9x-pixel
scaling of that code exceeds all three and cannot run passes at 4K.)

Writes proof/wave17_a16_hero_3840x2160.png, wave17_a16_contact.png,
wave17_a16_graph.exr, wave17_a16_graph.json.
Run: xvfb-run -a python3 proof_wave17_a16_4k_graph.py
(renderer python: moderngl + Pillow + numpy)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
sys.path.insert(0, str(HERE))

import wave16_a16_linear_graph as w16  # noqa: E402
import wave17_a16_4k_graph as w17  # noqa: E402

OUT = HERE / "proof"
WIDTH, HEIGHT = 3840, 2160
BUDGET = w16.Budget(wall_s=360.0, rss_mib=1280.0, buffer_mib=400.0)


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
    scene, camera, names, labels, aovs, em, tr = w16.hero_scene()
    exr_path = OUT / "wave17_a16_graph.exr"
    result = w17.run_wave17_graph(
        scene, camera, names, labels, aovs, em, tr,
        width=WIDTH, height=HEIGHT, budget=BUDGET, exr_path=exr_path,
        allow_occluded=["emissive_core"])
    stats = result.stats()

    Image.fromarray(result.display).save(
        OUT / "wave17_a16_hero_3840x2160.png")
    # Contact panels from 3x-downsampled views (post-graph, light RAM).
    step = 3
    lin = result.linear[::step, ::step].astype(np.float32)
    log_view = (np.clip(np.log2(np.maximum(lin, 1e-4)) / 4.0 + 0.5, 0, 1)
                * 255).round().astype(np.uint8)
    heat = result.slim.extra_aovs["heat"][::step, ::step] \
        .astype(np.float32)
    heat_img = np.zeros(heat.shape + (3,), np.uint8)
    heat_img[..., 0] = np.clip(heat, 0, 1) * 255
    heat_img[..., 1] = np.clip(heat, 0, 1) ** 2 * 160
    glass_id = names.index("glass_orb") + 1
    matte = (result.slim.object_id[::step, ::step] == glass_id)
    matte_img = np.repeat((matte * 255).astype(np.uint8)[..., None], 3,
                          axis=2)
    normal_img = ((result.slim.normal[::step, ::step].astype(np.float32)
                   * 0.5 + 0.5) * 255).round().astype(np.uint8)
    albedo_img = (np.clip(result.slim.albedo[::step, ::step]
                          .astype(np.float32) ** (1 / 2.2), 0, 1)
                  * 255).round().astype(np.uint8)
    panels = [panel(result.display[::step, ::step],
                    "AgX ONCE 3840x2160 (denoised+graded linear graph)"),
              panel(log_view, "LINEAR BEAUTY log2 view (HDR>1 kept)"),
              panel(heat_img, "CUSTOM AOV heat (tiled passes)"),
              panel(matte_img, "CRYPTOMATTE glass_orb matte"),
              panel(normal_img, "NORMAL pass (denoise guide)"),
              panel(albedo_img, "ALBEDO pass (denoise guide)")]
    contact = Image.new("RGB", (640 * 3, (360 + 26) * 2), (16, 16, 20))
    for i, p in enumerate(panels):
        contact.paste(p, ((i % 3) * 640, (i // 3) * (360 + 26)))
    contact.save(OUT / "wave17_a16_contact.png")

    errs = result.exr_verify["max_abs_err_per_channel"]
    exact_expected = ["beauty.R", "beauty.G", "beauty.B", "depth.Z",
                      "object_id.ID", "material_id.ID",
                      "CryptoObject00.R", "CryptoObject00.G",
                      "CryptoObject01.R", "CryptoMaterial00.R",
                      "CryptoMaterial00.G"]
    checks = {
        "hero_3840x2160": result.display.shape == (HEIGHT, WIDTH, 3),
        "linear_hdr_over_1": stats["linear_hdr_pixels_over_1"] > 10000,
        "linear_max_over_2": max(stats["linear_max_rgb"]) > 2.0,
        "mirror_capture_crop_nonempty":
            stats["core"]["mirror_capture_crop_max"] > 0.1,
        "scene_capture_crop_hdr":
            stats["core"]["scene_capture_crop_max"] > 1.0,
        "custom_aovs_present": set(result.slim.extra_aovs)
        == {"heat", "tint", "roughness_proxy"},
        "passes_tiles_3x3": len(result.slim.tile_report) == 9,
        "alignment_all_pass": result.alignment["all_checks_pass"],
        "denoise_psnr_gain_over_3db":
            result.denoise_stats["psnr_gain_db"] > 3.0,
        "grade_matte_pixels": result.grade_stats["matte_pixels"] > 10000,
        "graph_order": result.graph_report["order"] == [
            "passes_tiled", "core_linear", "alignment", "denoise_guided",
            "matte_aov_grade", "linear_bloom", "agx_display",
            "exr_write", "exr_verify"],
        "budget_all_pass": all(
            result.graph_report["budget_checks"].values()),
        "display_rich_not_black": stats["display_unique_colours"] > 30000
        and stats["display_black_frac"] < 0.05,
        "display_clipped_low": stats["display_clipped_frac"] < 0.02,
        "exr_4k_channels": result.exr["width"] == WIDTH
        and result.exr["height"] == HEIGHT
        and len(result.exr["channels"]) >= 25,
        "exr_float32_uint_exact": all(errs[c] == 0.0
                                      for c in exact_expected),
        "exr_half_err_small": all(
            errs[c] < 0.002 for c in errs if c not in exact_expected
            and not c.startswith("Crypto")),
        "exr_crypto_exact": all(
            errs[c] == 0.0 for c in errs if c.startswith("Crypto")),
    }
    report = {
        "wave17_a16": "sub4 4K streaming multilayer EXR + sub5 tiled "
                      "passes/guided denoise/matte-AOV grade/bloom/AgX "
                      "in one graph at 3840x2160",
        "scene": "wave16 hero: mirror floor, fog towers, transmission "
                 "glass over emissive core, cyan ring, emissive bars, "
                 "gold/red orbs, alpha panel; HDR sun disc in linear sky",
        "objects": names, "material_labels": labels,
        "custom_aov_specs": {k: sorted(v) for k, v in aovs.items()},
        "budget_predeclared": BUDGET.to_dict(),
        "stats": stats,
        "tile_report": result.slim.tile_report,
        "limits": "GL samples=1; mirror/scene stats centre crops (full "
                  "captures not retained at 4K); denoise input is seeded "
                  "synthetic noise on clean GL beauty, guides real "
                  "passes; CPU passes shadows=False (no CPU colour/"
                  "shadow pass requested, beauty is GL); half EXR "
                  "channels quantise, max error per channel in "
                  "exr_verify; cryptomatte level1 all-zero by "
                  "single-sample raster (exact, tested vs "
                  "encode_cryptomatte).",
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / "wave17_a16_graph.json").write_text(json.dumps(report,
                                                          indent=2))
    print(json.dumps({k: report[k] for k in
                      ("wave17_a16", "budget_predeclared", "checks",
                       "all_checks_pass")}, indent=2))
    print("measured:", json.dumps(result.graph_report["measured"]))
    print("nodes:", json.dumps([(n["node"], n["ms"], n["buffer_mib"])
                                 for n in result.graph_report["nodes"]]))
    print("denoise:", json.dumps(result.denoise_stats))
    print("exr:", result.exr["bytes"], "bytes sha256",
          result.exr["sha256"][:16], len(result.exr["channels"]),
          "channels")
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
