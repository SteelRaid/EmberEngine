"""Compositor proof: every node/op + every preset on a real Ashen render.

Input is proof/golden.png (an actual Ashen render, not a synthetic chart),
except alpha-over foreground and the defocus depth map, which are built
here. Writes labelled contact sheets + a metrics JSON, and asserts the
directional effect of each op so the proof fails loudly if an op breaks:

    python3 proof_compositor.py
    -> proof/compositor_nodes.png    (12 tiles: orig + each op + chain)
    -> proof/compositor_presets.png  (8 tiles: every preset)
    -> proof/compositor_proof.json   (measured numbers behind the tiles)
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
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)


def sheet(tiles, cols, path):
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * TW, rows * (TH + LABEL_H)), (18, 18, 22))
    d = ImageDraw.Draw(img)
    for i, (label, arr) in enumerate(tiles):
        x, y = (i % cols) * TW, (i // cols) * (TH + LABEL_H)
        tile = Image.fromarray(
            (np.clip(arr[..., :3], 0, 1) * 255).round().astype(np.uint8))
        img.paste(tile.resize((TW, TH)), (x, y + LABEL_H))
        d.text((x + 6, y + 4), label, fill=(255, 255, 255), font=FONT)
    img.save(path)
    return path


def sharpness(a):  # mean gradient energy; blur must lower it
    g = a[..., :3].mean(axis=2)
    return float(np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean())


def main():
    base_u8 = np.asarray(Image.open(PROOF / "golden.png").convert("RGB")
                         .resize((TW, TH)))  # tile size; keeps proof light
    img = base_u8.astype(np.float64) / 255.0
    h, w = img.shape[:2]
    before = img.copy()
    m = {"input": "proof/golden.png", "size": [w, h], "ops": {}}

    def diff(name, out):
        m["ops"][name] = {"mean_abs_diff_vs_orig":
                          round(float(np.abs(out[..., :3] - img).mean()), 5)}
        return out

    # --- individual nodes -------------------------------------------------
    glare = diff("glare", c.comp(img, [c.glare(strength=0.9, radius=10,
                                               threshold=0.45)], clamp=True))
    warm = diff("color_balance_warm", c.comp(
        img, [c.color_balance(temperature=0.8, saturation=1.3,
                              lift=(0.04, 0.01, 0.0), gain=(1.1, 1.0, 0.85))],
        clamp=True))
    cool = diff("color_balance_cool_mono", c.comp(
        img, [c.color_balance(temperature=-0.8, saturation=0.15,
                              contrast=1.15)], clamp=True))
    vig = diff("vignette", c.comp(img, [c.vignette(strength=0.85)], clamp=True))
    defocus_u = diff("defocus_uniform", c.comp(
        img, [c.defocus(radius=6, amount=0.9)], clamp=True))
    depth = np.tile(np.linspace(0, 2, w), (h, 1))  # left in focus, right far
    defocus_d = diff("defocus_depth", c.comp(
        img, [c.defocus(radius=6, amount=1.0, depth=depth, focus=0.0,
                        focus_range=1.0)], clamp=True))

    # alpha-over: RGBA foreground disc + bar, soft edge, offset + clipped
    fg = np.zeros((h, w, 4))
    yy, xx = np.mgrid[0:h, 0:w]
    disc = ((xx - w * 0.72) ** 2 + (yy - h * 0.38) ** 2) < (h * 0.26) ** 2
    fg[disc] = (1.0, 0.25, 0.1, 0.85)
    fg[int(h * 0.78):int(h * 0.9), int(w * 0.05):int(w * 0.6)] = (0.1, 0.9, 0.4, 0.6)
    over = diff("alpha_over", c.alpha_over(fg, img, clamp=True))

    # --- composition surfaces: chain / Pipeline / dict spec / presets -----
    chain = diff("chain_glare+grade+vignette", c.comp(img, [
        c.glare(strength=0.6, radius=9, threshold=0.5),
        c.color_balance(temperature=0.25, saturation=1.15, contrast=1.08),
        c.vignette(strength=0.55)], clamp=True))
    pipe = c.Pipeline().glare(strength=0.6, radius=9, threshold=0.5) \
        .color_balance(temperature=0.25, saturation=1.15, contrast=1.08) \
        .vignette(0.55)(img, clamp=True)
    dictspec = c.comp(img, [{"type": "glare", "strength": 0.6, "radius": 9,
                             "threshold": 0.5},
                            {"color_balance": {"temperature": 0.25,
                                               "saturation": 1.15,
                                               "contrast": 1.08}},
                            {"type": "vignette", "strength": 0.55}], clamp=True)
    presets = {name: c.comp(img, name, clamp=True) for name in c.list_presets()}
    for name, out in presets.items():
        m["ops"][f"preset_{name}"] = {
            "mean_abs_diff_vs_orig": round(float(np.abs(out - img).mean()), 5)}

    # --- measured assertions (the numbers behind the pictures) ------------
    corner = vig[:h // 8, :w // 8].mean() / max(img[:h // 8, :w // 8].mean(), 1e-9)
    centre = vig[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10].mean() / \
        max(img[h // 2 - 10:h // 2 + 10, w // 2 - 10:w // 2 + 10].mean(), 1e-9)
    m["checks"] = {
        "input_not_mutated": bool(np.array_equal(img, before)),
        "uint8_roundtrip_identity": bool(np.array_equal(
            c.comp(base_u8, "clean"), base_u8)),
        "pipeline_equals_chain_max_err": float(np.abs(pipe - chain).max()),
        "dict_spec_equals_chain_max_err": float(np.abs(dictspec - chain).max()),
        "preset_clean_is_identity": bool(np.array_equal(presets["clean"], img)),
        "glare_brightens_mean": [round(float(img.mean()), 4),
                                 round(float(glare.mean()), 4)],
        "warm_raises_R_minus_B": [round(float(img[..., 0].mean()
                                              - img[..., 2].mean()), 4),
                                  round(float(warm[..., 0].mean()
                                              - warm[..., 2].mean()), 4)],
        "cool_mono_cuts_saturation_std": [
            round(float(img.std(axis=2).mean()), 4),
            round(float(cool.std(axis=2).mean()), 4)],
        "vignette_corner_ratio": round(float(corner), 3),
        "vignette_centre_ratio": round(float(centre), 3),
        # per-region ratio vs orig (regions differ in content, raw compare
        # across regions would be meaningless)
        "sharpness_ratio_uniform_depthL_depthR": [
            round(sharpness(defocus_u) / sharpness(img), 3),
            round(sharpness(defocus_d[:, :w // 4])
                  / sharpness(img[:, :w // 4]), 3),
            round(sharpness(defocus_d[:, -w // 4:])
                  / sharpness(img[:, -w // 4:]), 3)],
        "alpha_over_disc_pixel": [round(float(v), 3)
                                  for v in over[int(h * 0.38), int(w * 0.72)]],
        "describe_nodes": sorted(c.describe()["nodes"]),
        "describe_presets": c.list_presets(),
    }
    chk = m["checks"]
    assert chk["input_not_mutated"] and chk["uint8_roundtrip_identity"]
    assert chk["pipeline_equals_chain_max_err"] == 0.0
    assert chk["dict_spec_equals_chain_max_err"] == 0.0
    assert chk["preset_clean_is_identity"]
    assert chk["glare_brightens_mean"][1] > chk["glare_brightens_mean"][0]
    assert chk["warm_raises_R_minus_B"][1] > chk["warm_raises_R_minus_B"][0]
    assert chk["cool_mono_cuts_saturation_std"][1] < \
        chk["cool_mono_cuts_saturation_std"][0]
    assert chk["vignette_corner_ratio"] < 0.75 < chk["vignette_centre_ratio"]
    s = chk["sharpness_ratio_uniform_depthL_depthR"]
    assert s[0] < 0.8 and s[2] < s[1] <= 1.0  # blur; depth right softer
    assert chk["alpha_over_disc_pixel"][0] > 0.8  # fg red dominates disc
    for name, op in m["ops"].items():
        if name != "preset_clean":
            assert op["mean_abs_diff_vs_orig"] > 0.001, name

    sheet([("ORIGINAL golden.png", img), ("GLARE/BLOOM", glare),
           ("COLOR BALANCE warm", warm), ("COLOR BALANCE cool+desat", cool),
           ("VIGNETTE", vig), ("DEFOCUS uniform", defocus_u),
           ("DEFOCUS depth L-sharp R-blur", defocus_d),
           ("ALPHA OVER fg disc+bar", over),
           ("CHAIN glare+grade+vignette", chain),
           ("PRESET cinematic", presets["cinematic"]),
           ("PRESET neon_glow", presets["neon_glow"]),
           ("PRESET dreamy", presets["dreamy"])],
          4, PROOF / "compositor_nodes.png")
    sheet([(f"PRESET {n}", presets[n]) for n in c.list_presets()],
          4, PROOF / "compositor_presets.png")
    (PROOF / "compositor_proof.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))
    print("OK proof/compositor_nodes.png proof/compositor_presets.png "
          "proof/compositor_proof.json")


if __name__ == "__main__":
    main()
