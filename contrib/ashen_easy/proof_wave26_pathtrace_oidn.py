"""Wave26 proof: AREA15 pathtrace verify (0 remaining) + AREA16 last row
'Denoise compositor / oidn external' with REAL Intel OIDN binary.

Install (not vendored, 107MB extracted > repo cap): official RenderKit
oidn-2.5.1.x86_64.linux.tar.gz -> ~/workspace/tools/oidn-2.5.1.x86_64.linux
sha256 743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6
Run: python3 proof_wave26_pathtrace_oidn.py
Writes proof/wave26_pathtrace_oidn.json + .png (contact sheet).
"""
import json
import os
import time

import numpy as np

import compositor as c
import denoiser as dn
import pathtrace as pt

HERE = os.path.dirname(os.path.abspath(__file__))


def tonemap(a):
    a = np.clip(a, 0, None)
    return np.clip(a / (1.0 + a) * 1.6, 0, 1)


def main():
    info = dn.oidn_info()
    checks, facts = {}, {"oidn_info": info}
    checks["oidn_binary_real"] = bool(info["available"] and info["binary"]
                                      and os.path.isfile(info["library"]))
    if not checks["oidn_binary_real"]:
        raise SystemExit(f"OIDN not available: {info}")

    # --- synthetic truth: PSNR gain of real OIDN vs noisy/internal ---
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[0:96, 0:128]
    truth = np.stack([xx / 128, yy / 96, (xx > 64) * 0.8], axis=2)
    truth[24:72, 32:96] = (0.85, 0.35, 0.15)  # hard-edged block
    noisy = np.clip(truth + rng.normal(0, 0.15, truth.shape), 0, None)
    normal = np.zeros_like(truth); normal[..., 2] = 1.0
    t0 = time.time()
    oidn_out = dn.oidn_external(noisy, albedo=truth, normal=normal,
                                quality="balanced", clean_aux=True)
    oidn_sec = time.time() - t0
    internal = dn.denoise(noisy, albedo=truth, normal=normal)
    p_noisy = dn.psnr(noisy, truth, peak=1.0)
    p_oidn = dn.psnr(oidn_out, truth, peak=1.0)
    p_int = dn.psnr(internal, truth, peak=1.0)
    checks["oidn_psnr_gain_gt_5db"] = bool(p_oidn > p_noisy + 5)
    checks["oidn_finite_shape"] = bool(oidn_out.shape == truth.shape
                                       and np.isfinite(oidn_out).all())
    facts["synthetic"] = {"psnr_noisy_db": round(p_noisy, 2),
                          "psnr_oidn_db": round(p_oidn, 2),
                          "psnr_internal_db": round(p_int, 2),
                          "oidn_gain_db": round(p_oidn - p_noisy, 2),
                          "oidn_sec_128x96": round(oidn_sec, 3),
                          "note": "internal beats OIDN on this synthetic "
                                  "gradient; OIDN claim is real-binary "
                                  "execution + gain, not superiority"}

    # --- compositor node: backend must say oidn-external, alpha kept ---
    rgba = np.dstack([noisy, np.full(noisy.shape[:2], 0.7)])
    node = c.oidn_external(albedo=truth, normal=normal, quality="fast")
    comp_out = c.comp(rgba, [node])
    checks["compositor_node_oidn_backend"] = bool(
        node.last_backend == "oidn-external"
        and np.allclose(comp_out[..., 3], 0.7)
        and node.to_dict()["quality"] == "fast")
    # labelled fallback only when binary explicitly missing
    fb = c.oidn_external(binary="/nonexistent/oidnDenoise", fallback=True)
    c.comp(rgba, [fb])
    checks["fallback_labelled_not_oidn"] = bool(
        fb.last_backend == "internal-fallback")

    # --- AREA15 pathtrace verify: real render + AOVs + OIDN on it ---
    scene, cam = pt.default_scene(), pt.Camera()
    t0 = time.time()
    img = pt.render(scene, cam, width=96, height=54, spp=4, seed=3)
    render_sec = time.time() - t0
    ref = pt.render(scene, cam, width=96, height=54, spp=48, seed=9)
    noisy_px = np.asarray(img.pixels, float).reshape(54, 96, 3)
    ref_px = np.asarray(ref.pixels, float).reshape(54, 96, 3)
    aovs = dn.render_aovs(scene, cam, 96, 54)
    t0 = time.time()
    clean_px = dn.oidn_external(noisy_px, albedo=aovs["albedo"],
                                normal=aovs["normal"])
    pt_oidn_sec = time.time() - t0
    peak = float(max(ref_px.max(), 1.0))
    pp_noisy = dn.psnr(noisy_px, ref_px, peak=peak)
    pp_oidn = dn.psnr(clean_px, ref_px, peak=peak)
    checks["pathtrace_render_finite"] = bool(
        np.isfinite(noisy_px).all() and img.rays > 0)
    checks["pathtrace_oidn_psnr_gain"] = bool(pp_oidn > pp_noisy)
    facts["pathtrace"] = {"size": "96x54", "spp": 4, "ref_spp": 48,
                          "rays": int(img.rays),
                          "backend": getattr(img, "backend", None),
                          "render_sec": round(render_sec, 3),
                          "oidn_sec": round(pt_oidn_sec, 3),
                          "psnr_noisy_db": round(pp_noisy, 2),
                          "psnr_oidn_db": round(pp_oidn, 2),
                          "oidn_gain_db": round(pp_oidn - pp_noisy, 2)}

    # --- contact sheet: truth|noisy|oidn|internal / pt noisy|pt oidn|ref
    from PIL import Image, ImageDraw
    tiles = [("truth", truth), ("noisy", noisy), ("OIDN real", oidn_out),
             ("internal", internal)]
    W, H = 256, 192
    sheet = Image.new("RGB", (W * 4, H + 28 + 162), (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    for i, (label, a) in enumerate(tiles):
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8"))
        sheet.paste(im.resize((W, H), Image.NEAREST), (i * W, 28))
        d.text((i * W + 8, 8), label, fill=(255, 255, 255))
    for i, (label, a) in enumerate([("pt 4spp", noisy_px),
                                    ("pt+OIDN", clean_px),
                                    ("pt ref 48spp", ref_px)]):
        im = Image.fromarray((tonemap(a) * 255).astype("uint8"))
        sheet.paste(im.resize((341, 192), Image.NEAREST),
                    (i * 341, H + 28))
        d.text((i * 341 + 8, H + 34), label, fill=(255, 255, 0))
    png = os.path.join(HERE, "proof", "wave26_pathtrace_oidn.png")
    sheet.save(png)

    out = {"wave": 26,
           "area": "15 Path Tracing (verify, 0 remaining) + "
                   "16 Passes/Compositor/Color (1 row)",
           "candidate_rows": ["Denoise compositor / oidn external"],
           "checks": checks, "all_pass": all(checks.values()),
           "facts": facts, "contact_sheet": "proof/wave26_pathtrace_oidn.png"}
    with open(os.path.join(HERE, "proof",
                           "wave26_pathtrace_oidn.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    assert out["all_pass"], checks


if __name__ == "__main__":
    main()
