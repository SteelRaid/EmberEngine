"""High-spp proof for advanced pathtrace: MIS / adaptive / caustics /
glass-IOR / volumetrics, PSNR against an independent-seed reference.

    python proof_pathtrace_advanced.py            # full ladder (~6-8 min)
    python proof_pathtrace_advanced.py --quick    # smoke ladder

Writes proof/pathtrace_advanced.png (the reference),
proof/pathtrace_advanced_contact.png (labelled panels, if Pillow is
present) and proof/pathtrace_advanced.json (PSNR / mean-spp / rays /
timings for every render). Reference uses a different seed from every
candidate, so PSNR is not inflated by shared samples.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathtrace as pt  # noqa: E402

CAMERA = pt.Camera(eye=(3.0, -4.8, 2.2), target=(0, 0, 0.85), fov_deg=42)


def run(label, scene, width, height, spp, seed, **kw):
    img = pt.render(scene, CAMERA, width=width, height=height, spp=spp,
                    max_depth=6, seed=seed, workers=4, clamp=8.0,
                    backend="python", **kw)
    print(f"{label:22s} spp={spp:4d} mean_spp={img.mean_spp:7.1f} "
          f"{img.elapsed_ms / 1000:7.1f}s rays={img.rays}", flush=True)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    width, height = (64, 36) if args.quick else (80, 45)
    ref_spp = 128 if args.quick else 512
    ladder = (8, 24, 64) if args.quick else (16, 64, 256)
    scene = pt.advanced_scene()
    proof_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "proof")
    os.makedirs(proof_dir, exist_ok=True)

    reference = run(f"reference {ref_spp}spp", scene, width, height,
                    ref_spp, seed=99)
    pt.save_png(reference, os.path.join(proof_dir, "pathtrace_advanced.png"))

    report = {
        "scene": "advanced_scene: glass sphere+box (IOR 1.5), tinted "
                 "absorbing glass, gold, matte red, emissive MIS lamp, "
                 "bounded fog medium (density 0.022, g=0.35), sun disc",
        "size": [width, height], "max_depth": 6, "clamp": 8.0, "backend": "python",
        "clamp_note": "per-sample firefly clamp; unclamped PSNR saturates ~23dB from caustic/GGX sparkle",
        "reference": {"spp": ref_spp, "seed": 99,
                      "elapsed_ms": round(reference.elapsed_ms),
                      "rays": reference.rays},
        "renders": {},
    }
    panels = [(f"reference {ref_spp} spp", reference)]
    for spp in ladder:
        img = run(f"ladder {spp}spp", scene, width, height, spp, seed=7)
        report["renders"][f"spp_{spp}"] = {
            "spp": spp, "seed": 7, "psnr_db": round(pt.psnr(img, reference), 2),
            "elapsed_ms": round(img.elapsed_ms), "rays": img.rays}
        panels.append((f"{spp} spp  PSNR {pt.psnr(img, reference):.1f} dB",
                       img))
    adaptive = run("adaptive cap256", scene, width, height, ladder[-1],
                   seed=11, adaptive=True, adaptive_threshold=0.02)
    report["renders"]["adaptive"] = {
        "spp_cap": ladder[-1], "seed": 11, "threshold": 0.02,
        "mean_spp": round(adaptive.mean_spp, 1),
        "min_spp": min(adaptive.sample_counts),
        "max_spp": max(adaptive.sample_counts),
        "psnr_db": round(pt.psnr(adaptive, reference), 2),
        "elapsed_ms": round(adaptive.elapsed_ms), "rays": adaptive.rays}
    panels.append((f"adaptive mean {adaptive.mean_spp:.0f} spp  "
                   f"PSNR {pt.psnr(adaptive, reference):.1f} dB", adaptive))
    for label, kw in (("mis_off", {"mis": False}),
                      ("caustics_off", {"caustics": False})):
        img = run(label, scene, width, height, ladder[1], seed=7, **kw)
        report["renders"][label] = {
            "spp": ladder[1], "seed": 7,
            "psnr_db": round(pt.psnr(img, reference), 2),
            "elapsed_ms": round(img.elapsed_ms), "rays": img.rays}
        panels.append((f"{label} {ladder[1]} spp  "
                       f"PSNR {pt.psnr(img, reference):.1f} dB", img))

    # Floor-region brightness: caustics on (ladder mid) vs off.
    def floor_mean(img):
        vals = [sum(img.pixel(x, y)) for y in range(height * 2 // 3, height)
                for x in range(width)]
        return sum(vals) / len(vals)
    report["floor_mean_luminance"] = {
        "reference": round(floor_mean(reference), 4)}

    try:
        from PIL import Image, ImageDraw
        scale = 5
        cols = 3
        rows = (len(panels) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * width * scale,
                                  rows * (height * scale + 18)),
                          (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for i, (label, img) in enumerate(panels):
            path = os.path.join(proof_dir, f"_panel_{i}.png")
            pt.save_png(img, path)
            panel = Image.open(path).resize(
                (width * scale, height * scale), Image.NEAREST)
            os.remove(path)
            x0 = (i % cols) * width * scale
            y0 = (i // cols) * (height * scale + 18)
            sheet.paste(panel, (x0, y0 + 18))
            draw.text((x0 + 6, y0 + 4), label, fill=(240, 240, 240))
        contact = os.path.join(proof_dir, "pathtrace_advanced_contact.png")
        sheet.save(contact)
        report["contact_sheet"] = contact
    except ImportError:
        report["contact_sheet"] = None

    out = os.path.join(proof_dir, "pathtrace_advanced.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
