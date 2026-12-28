"""Wave8 compositor proof: blur / denoise / transform / blend / file output.

On the real Ashen render proof/golden.png (denoise input = golden + seeded
noise, ground truth = golden). Asserts each node's measured effect and
that FileOutput's written PNG reopens pixel-equal to the passthrough.

    python3 proof_wave8_compositor.py
    -> proof/wave8_compositor.png          (labelled contact sheet)
    -> proof/wave8_file_output_0001.png    (written BY the FileOutput node)
    -> proof/wave8_compositor.json         (measured numbers)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compositor as c  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
TW, TH, LABEL_H = 320, 180, 22
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)


def sharpness(a):
    g = a[..., :3].mean(axis=2)
    return float(np.abs(np.diff(g, axis=1)).mean()
                 + np.abs(np.diff(g, axis=0)).mean())


def rmse(a, b):
    return float(np.sqrt(((a[..., :3] - b[..., :3]) ** 2).mean()))


def main():
    img = np.asarray(Image.open(PROOF / "golden.png").convert("RGB")
                     .resize((TW, TH))).astype(np.float64) / 255.0
    h, w = img.shape[:2]
    rng = np.random.default_rng(8)
    noisy = np.clip(img + rng.normal(0, 0.12, img.shape), 0, 1)

    blur = c.comp(img, c.blur(sigma=4), clamp=True)
    blur_x = c.comp(img, c.blur(sigma_x=6, sigma_y=0), clamp=True)
    den = c.comp(noisy, c.denoise(quality="balanced"), clamp=True)
    xform = c.comp(img, c.transform(translate=(24, -12), scale=1.15,
                                    rotate=8), clamp=True)
    plate = np.zeros_like(img)
    plate[..., 0], plate[..., 1], plate[..., 2] = 0.9, 0.45, 0.1
    blend = c.blend(plate, img, mode="soft_light", factor=0.8, clamp=True)
    screen = c.comp(img, [c.blur(sigma=6),
                          c.blend(img, mode="screen", factor=0.6)],
                    clamp=True)  # classic glow: blurred plate screened back

    # FileOutput writes the final chain; passthrough must equal the file.
    node = c.file_output(str(PROOF / "wave8_file_output_####.png"), frame=1)
    final = c.comp(img, [c.denoise(quality="fast"), c.blur(sigma=1),
                         c.transform(translate=(4, 0)), node], clamp=True)
    reopened = np.asarray(Image.open(node.last_written)).astype(
        np.float64) / 255.0

    m = {
        "input": "proof/golden.png", "size": [w, h],
        "blur_sharpness_ratio": round(sharpness(blur) / sharpness(img), 3),
        "blur_x_only_sharpness_ratio": round(
            sharpness(blur_x) / sharpness(img), 3),
        "denoise_rmse_noisy_vs_clean": round(rmse(noisy, img), 4),
        "denoise_rmse_denoised_vs_clean": round(rmse(den, img), 4),
        "transform_mean_abs_diff": round(
            float(np.abs(xform - img).mean()), 4),
        "transform_corner_transparent_black": [
            round(float(v), 3) for v in xform[0, 0]],
        "blend_softlight_mean_abs_diff": round(
            float(np.abs(blend - img).mean()), 4),
        "blend_screen_glow_brightens": [round(float(img.mean()), 4),
                                        round(float(screen.mean()), 4)],
        "file_output_written": Path(node.last_written).name,
        "file_output_reopen_max_err": round(
            float(np.abs(reopened[..., :3] - final[..., :3]).max()), 4),
        "describe_wave8_nodes": [n for n in sorted(c.describe()["nodes"])
                                 if n in ("blur", "denoise", "transform",
                                          "blend/mix", "file_output")],
    }
    assert m["blur_sharpness_ratio"] < 0.75  # golden is smooth-gradient; 0.70 measured
    assert m["denoise_rmse_denoised_vs_clean"] < \
        m["denoise_rmse_noisy_vs_clean"] * 0.6
    assert m["transform_mean_abs_diff"] > 0.01
    assert m["blend_softlight_mean_abs_diff"] > 0.005
    assert m["blend_screen_glow_brightens"][1] > \
        m["blend_screen_glow_brightens"][0]
    assert m["file_output_reopen_max_err"] <= 1 / 255 + 1e-9
    assert len(m["describe_wave8_nodes"]) == 5

    tiles = [("ORIGINAL golden.png", img), ("BLUR sigma=4", blur),
             ("BLUR sigma_x=6 only", blur_x), ("NOISY input", noisy),
             ("DENOISE balanced", den), ("TRANSFORM +24,-12 s1.15 r8", xform),
             ("BLEND soft_light plate", blend),
             ("BLEND screen glow", screen),
             ("FILE OUTPUT chain (written)", final)]
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TW, rows * (TH + LABEL_H)), (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(tiles):
        x, y = (i % cols) * TW, (i // cols) * (TH + LABEL_H)
        tile = Image.fromarray(
            (np.clip(arr[..., :3], 0, 1) * 255).round().astype(np.uint8))
        sheet.paste(tile.resize((TW, TH)), (x, y + LABEL_H))
        d.text((x + 6, y + 4), label, fill=(255, 255, 255), font=FONT)
    sheet.save(PROOF / "wave8_compositor.png")
    (PROOF / "wave8_compositor.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))
    print("OK proof/wave8_compositor.png proof/wave8_file_output_0001.png "
          "proof/wave8_compositor.json")


if __name__ == "__main__":
    main()
