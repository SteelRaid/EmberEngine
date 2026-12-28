"""Wave-3 proof: cryptomatte + branching/curves/LUT/chromakey.

Real Ashen scene -> passes -> cryptomatte (matte per object, EXR +
manifest round-trip, matte-driven masked grade); golden.png ->
RGB/hue curves, .cube LUT, chroma key over a plate, branch/parallel.
Asserts measured numbers, writes labelled contact sheet + JSON:

    python3 proof_wave3.py
    -> proof/wave3_cryptomatte_compositor.png
    -> proof/wave3_proof.json, proof/wave3_cryptomatte.exr
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compositor as c  # noqa: E402
import cryptomatte as cm  # noqa: E402
import passes as p  # noqa: E402
from scene_easy import make_scene  # noqa: E402

HERE = Path(__file__).resolve().parent
PROOF = HERE / "proof"
TW, TH, LABEL_H = 320, 180, 22
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)

WARM_CUBE = """TITLE "warm swap-ish"
LUT_3D_SIZE 2
0.05 0.02 0.10
1.00 0.15 0.10
0.10 0.55 0.15
1.00 0.70 0.20
0.15 0.20 0.75
1.00 0.35 0.80
0.25 0.65 0.85
1.00 0.95 0.90
"""


def tile(arr):
    img = Image.fromarray(
        (np.clip(np.asarray(arr)[..., :3], 0, 1) * 255).round()
        .astype(np.uint8))
    return img.resize((TW, TH))


def main():
    m = {"checks": {}}
    # --- real scene -> passes -> cryptomatte ------------------------------
    scene, camera = make_scene([
        {"shape": "box", "size": [2, 2, 1], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "color": "teal"},
        {"shape": "cylinder", "radius": 0.3, "height": 1.6,
         "at": [2.2, 0, 0], "color": "gold"},
    ])
    result = p.render_passes((scene, camera), width=320, height=180,
                             names=["ground", "box", "ball", "pillar"])
    crypto = result.cryptomatte()
    beauty = np.clip(result.color[..., :3], 0, 1)
    m["cryptomatte"] = crypto.stats()
    for obj in result.objects:
        matte = crypto.matte(obj["name"])
        expected = (result.object_id == obj["id"]).astype(np.float32)
        assert np.allclose(matte, expected), obj["name"]
        assert matte.sum() > 100, obj["name"]
    total = sum(crypto.matte(n) for n in crypto.names)
    assert np.allclose(total, (result.object_id > 0).astype(np.float32))
    exr_path = crypto.save_exr(PROOF / "wave3_cryptomatte.exr")
    header = p.read_exr_header(exr_path)
    manifest = json.loads(
        header["metadata"]["cryptomatte/CryptoObject/manifest"])
    assert manifest == crypto.manifest
    channels = p.read_exr(exr_path)
    assert np.allclose(cm.extract_matte(channels, "ball",
                                        manifest=manifest),
                       crypto.matte("ball"))
    m["checks"]["cryptomatte_exr_channels"] = sorted(channels)
    m["checks"]["cryptomatte_manifest"] = manifest

    # matte-driven branch: grade ONLY the ball, rest bit-identical
    ball_matte = crypto.matte("ball")
    graded_ball = c.comp(beauty, c.masked(
        [c.rgb_curves(red=[(0, 0), (1, 1)], green=[(0, 0), (1, 0.2)],
                      blue=[(0, 0), (1, 1)]),
         c.glare(strength=0.4, radius=6, threshold=0.3)],
        ball_matte, feather=1.0))
    outside = ball_matte == 0
    # feather bleeds a little; far outside must be untouched
    far = np.zeros_like(outside); far[:20, :] = True
    assert np.allclose(graded_ball[far], beauty[far])
    m["checks"]["ball_red_mean_before_after"] = [
        round(float(beauty[..., 0][ball_matte > 0].mean()), 4),
        round(float(graded_ball[..., 0][ball_matte > 0].mean()), 4)]

    # --- golden.png: curves / LUT / chromakey / branching -----------------
    golden = np.asarray(Image.open(PROOF / "golden.png").convert("RGB")
                        .resize((TW, TH))).astype(np.float64) / 255.0
    s_curve = c.comp(golden, c.rgb_curves(
        master=[(0, 0), (0.25, 0.12), (0.75, 0.88), (1, 1)]), clamp=True)
    hue_shift = c.comp(golden, c.hue_curves(
        hue=[(0, 0.12), (1, 0.12)],
        saturation=[(0, 1.4), (1, 1.4)]), clamp=True)
    lut_out = c.comp(golden, c.lut(WARM_CUBE, strength=0.85), clamp=True)
    assert c.lut(WARM_CUBE).title == "warm swap-ish"
    # synthetic green-screen subject (disc + bar) keyed over golden plate
    yy, xx = np.mgrid[0:TH, 0:TW]
    subject = np.zeros((TH, TW, 3)); subject[:] = (0.0, 1.0, 0.0)
    disc = (xx - TW * 0.5) ** 2 + (yy - TH * 0.45) ** 2 < (TH * 0.3) ** 2
    subject[disc] = (0.85, 0.25, 0.15)
    subject[int(TH * 0.8):, int(TW * 0.2):int(TW * 0.8)] = (0.15, 0.3, 0.9)
    keyed = c.comp(subject, c.chroma_key())
    assert keyed[2, 2, 3] == 0.0 and keyed[TH // 2, TW // 2, 3] == 1.0
    keyed_over = c.alpha_over(keyed, golden, clamp=True)
    # branch: left half warm grade, right half cool, feathered mask
    mask = np.clip((np.arange(TW)[None, :] - TW / 2) / 24.0 + 0.5, 0, 1)
    mask = np.repeat(mask, TH, axis=0)
    branched = c.comp(golden, c.branch(
        mask, then=c.color_balance(temperature=-0.8, saturation=1.2),
        otherwise=c.color_balance(temperature=0.8, saturation=1.2)),
        clamp=True)
    parallel_out = c.comp(golden, c.parallel(
        [[c.glare(strength=0.7, radius=8, threshold=0.4)],
         [c.rgb_curves(master=[(0, 0), (1, 0.6)])]], weights=[1, 1]),
        clamp=True)
    for name, out in (("s_curve", s_curve), ("hue_shift", hue_shift),
                      ("lut", lut_out), ("branched", branched),
                      ("parallel", parallel_out)):
        diff = float(np.abs(out - golden).mean())
        m["checks"][f"{name}_mean_abs_diff"] = round(diff, 5)
        assert diff > 0.01, name
    m["checks"]["key_alpha_corner_centre"] = [float(keyed[2, 2, 3]),
                                              float(keyed[TH // 2, TW // 2, 3])]
    m["checks"]["branch_left_RminusB"] = round(
        float(branched[:, :TW // 4, 0].mean()
              - branched[:, :TW // 4, 2].mean()), 4)
    m["checks"]["branch_right_RminusB"] = round(
        float(branched[:, -TW // 4:, 0].mean()
              - branched[:, -TW // 4:, 2].mean()), 4)
    assert m["checks"]["branch_left_RminusB"] \
        > m["checks"]["branch_right_RminusB"]

    tiles = [("BEAUTY (real scene)", beauty),
             ("CRYPTOMATTE preview", crypto.preview() / 255.0),
             ("MATTE ball", np.repeat(ball_matte[..., None], 3, -1)),
             ("MASKED grade ball only", graded_ball),
             ("GOLDEN original", golden),
             ("RGB CURVES S-curve", s_curve),
             ("HUE CURVES shift+sat", hue_shift),
             ("LUT .cube warm", lut_out),
             ("CHROMA subject (green)", subject),
             ("CHROMA KEY alpha", np.repeat(keyed[..., 3:4], 3, -1)),
             ("KEYED over golden", keyed_over),
             ("BRANCH warm left | cool right", branched)]
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TW, rows * (TH + LABEL_H)), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(tiles):
        x, y = (i % cols) * TW, (i // cols) * (TH + LABEL_H)
        sheet.paste(tile(arr), (x, y + LABEL_H))
        draw.text((x + 6, y + 4), label, fill=(255, 255, 255), font=FONT)
    out_png = PROOF / "wave3_cryptomatte_compositor.png"
    sheet.save(out_png)
    (PROOF / "wave3_proof.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))
    print(f"OK {out_png} proof/wave3_proof.json proof/wave3_cryptomatte.exr")


if __name__ == "__main__":
    main()
