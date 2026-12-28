"""Unseen-scene proof for the Rust pathtrace advanced integration:
SAH BVH + batched intersect, cone-MIS area lights, Rust clamp/AOVs,
denoiser hook. The scene is built only here (not default/advanced):
a copper UV-sphere mesh, glass box, small bright MIS lamp, a 12x8
grid of small spheres (BVH fodder), checker floor, fog medium.

    python proof_pathtrace_rust.py [--quick]

Writes proof/pathtrace_rust.png (denoised hero), 
proof/pathtrace_rust_contact.png (noisy / denoised / MIS-off /
reference panels) and proof/pathtrace_rust.json (PSNR vs an
independent-seed reference, BVH + Rust-vs-Python + upstream-raster
benchmarks). Upstream = Ashen Core GL Renderer at the same
resolution if a GL context is available; it is a 1-sample rasteriser,
so ms/frame is reported for scale, not as an apples-to-apples race.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathtrace as pt  # noqa: E402

CAMERA = pt.Camera(eye=(4.6, -5.6, 3.1), target=(0.1, 0.2, 0.8),
                   fov_deg=40)


def unseen_scene():
    spheres = [
        pt.Sphere((-2.3, 1.1, 0.55), 0.55,
                  pt.Material("#7a4a21", roughness=0.35, metallic=0.85)),
        pt.Sphere((2.2, 0.9, 0.7), 0.7,
                  pt.Material("#274156", roughness=0.6)),
        pt.Sphere((0.4, 1.9, 2.5), 0.22,
                  pt.Material("#ffffff", roughness=1.0,
                              emission=(9.0, 7.5, 5.5))),  # MIS lamp
        pt.Sphere((-0.9, -1.5, 0.42), 0.42,
                  pt.Material.glass("#cfe8d8", ior=1.52,
                                    absorption=(0.4, 0.1, 0.25))),
    ]
    # Grid of small matte spheres: many prims, clustered -> SAH test.
    palette = ("#b03a2e", "#2e6f8e", "#c9a227", "#4a7a4f", "#6b4a8e")
    for ix in range(12):
        for iy in range(8):
            spheres.append(pt.Sphere(
                (-2.75 + ix * 0.5, 2.6 + iy * 0.42, 0.16), 0.16,
                pt.Material(palette[(ix + iy) % len(palette)],
                            roughness=0.75)))
    return pt.Scene(
        spheres=spheres,
        meshes=[
            pt.uv_sphere_mesh((0.9, -0.3, 1.05), 1.05, segments=40,
                              rings=20,
                              material=pt.Material("#b87333",
                                                   roughness=0.22,
                                                   metallic=0.95)),
            pt.box_mesh((-1.7, -0.7, 0.55), (1.1, 1.1, 1.1),
                        pt.Material.glass(ior=1.5, roughness=0.04)),
        ],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1),
                         pt.Material("#d8d2c4", roughness=0.9),
                         checker=("#33383f", 0.6))],
        sky_horizon=(0.6, 0.68, 0.78), sky_zenith=(0.14, 0.32, 0.62),
        sun_direction=(-0.5, 0.4, 1.0), sun_power=2.4,
        medium=pt.Medium(density=0.015, anisotropy=0.3,
                         box=((-5.0, -4.0, 0.0), (5.0, 5.0, 4.5))),
    )


def upstream_raster_ms(width, height):
    """Ashen Core (upstream main) GL rasteriser, same resolution.
    Returns dict or {'available': False, 'error': ...} -- headless
    GL may legitimately be unavailable; never faked."""
    try:
        core = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "..", "Ashen Core", "src")
        sys.path.insert(0, os.path.abspath(core))
        from ashen_core.renderer import Renderer
        from ashen_core.scene import Camera as CoreCamera, Scene as CoreScene
        from ashen_core.geometry import sphere as core_sphere
        from ashen_core.scene import Instance, Material as CoreMaterial
        scene = CoreScene(instances=[
            Instance(core_sphere(1.0, segments=40, rings=20),
                     position=(0.9, -0.3, 1.05),
                     material=CoreMaterial(albedo=(0.72, 0.45, 0.2),
                                           metallic=0.95, roughness=0.22)),
            Instance(core_sphere(0.7, segments=32, rings=16),
                     position=(2.2, 0.9, 0.7),
                     material=CoreMaterial(albedo=(0.15, 0.25, 0.34))),
        ])
        camera = CoreCamera(position=CAMERA.eye, target=CAMERA.target)
        with Renderer(width=width, height=height, samples=4) as renderer:
            renderer.render(scene, camera)  # warm-up / buffer upload
            started = time.perf_counter()
            frame = renderer.render(scene, camera)
            ms = (time.perf_counter() - started) * 1000.0
        return {"available": True, "ms_per_frame": round(ms, 2),
                "frame_shape": list(frame.shape),
                "note": "1-sample GL raster (4x MSAA), 2 spheres only; "
                        "scale reference, not same image/quality"}
    except Exception as exc:  # GL context, API drift, ...
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    width, height = (160, 90) if args.quick else (320, 180)
    ref_spp = 128 if args.quick else 384
    scene = unseen_scene()
    proof_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "proof")
    os.makedirs(proof_dir, exist_ok=True)
    report = {"scene": "unseen: copper mesh sphere, glass box+sphere, "
                       "MIS lamp, 96-sphere grid, checker, fog",
              "size": [width, height],
              "backend_info": pt.backend_info(),
              "bvh_stats": scene.bvh_stats(), "renders": {}}

    def run(label, **kw):
        img = pt.render(scene, CAMERA, width=width, height=height,
                        max_depth=6, clamp=8.0, **kw)
        print(f"{label:24s} backend={img.backend} "
              f"{img.elapsed_ms:8.0f}ms rays={img.rays}", flush=True)
        return img

    reference = run(f"reference {ref_spp}spp", spp=ref_spp, seed=99,
                    backend="rust")
    report["reference"] = {"spp": ref_spp, "seed": 99,
                           "elapsed_ms": round(reference.elapsed_ms),
                           "rays": reference.rays}
    panels = []
    for label, kw in (
            ("noisy_8spp", dict(spp=8, seed=7, backend="rust")),
            ("denoised_8spp", dict(spp=8, seed=7, backend="rust",
                                   denoiser="balanced")),
            ("mis_off_8spp", dict(spp=8, seed=7, backend="rust",
                                  mis=False)),
            ("adaptive_cap64", dict(spp=64, seed=11, backend="rust",
                                    adaptive=True,
                                    adaptive_threshold=0.02,
                                    denoiser="balanced"))):
        img = run(label, **kw)
        report["renders"][label] = {
            "psnr_db": round(pt.psnr(img, reference), 2),
            "elapsed_ms": round(img.elapsed_ms), "rays": img.rays,
            "mean_spp": (round(img.mean_spp, 1)
                         if img.mean_spp else kw["spp"]),
            "denoiser": img.denoiser, "backend": img.backend}
        panels.append((f"{label} PSNR {pt.psnr(img, reference):.1f} dB",
                       img))
    hero = panels[1][1]
    pt.save_png(hero, os.path.join(proof_dir, "pathtrace_rust.png"))
    panels.append((f"reference {ref_spp} spp", reference))

    # Same-seed Rust/Python parity on the unseen scene (small).
    small_py = pt.render(scene, CAMERA, width=48, height=27, spp=8,
                         seed=5, max_depth=6, backend="python")
    small_rs = pt.render(scene, CAMERA, width=48, height=27, spp=8,
                         seed=5, max_depth=6, backend="rust", threads=1)
    diffs = sorted(max(abs(a[c] - b[c]) for c in range(3))
                   for a, b in zip(small_py.pixels, small_rs.pixels))
    report["rust_python_parity"] = {
        "rays_python": small_py.rays, "rays_rust": small_rs.rays,
        "median_pixel_diff": diffs[len(diffs) // 2],
        "p99_pixel_diff": diffs[int(len(diffs) * 0.99)]}

    report["benchmark_bvh_rust"] = pt.benchmark_bvh(
        scene, ray_count=20000, repeats=3, backend="rust")
    report["benchmark_rust_vs_python"] = pt.benchmark_rust_vs_python(
        scene, CAMERA, width=96, height=54, spp=4, max_depth=6,
        ray_count=5000)
    report["upstream_raster"] = upstream_raster_ms(width, height)

    try:
        from PIL import Image, ImageDraw
        scale = 2
        cols = 2
        rows = (len(panels) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * width * scale,
                                  rows * (height * scale + 18)),
                          (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for i, (label, img) in enumerate(panels):
            path = os.path.join(proof_dir, f"_rust_panel_{i}.png")
            pt.save_png(img, path)
            panel = Image.open(path).resize(
                (width * scale, height * scale), Image.NEAREST)
            os.remove(path)
            x0 = (i % cols) * width * scale
            y0 = (i // cols) * (height * scale + 18)
            sheet.paste(panel, (x0, y0 + 18))
            draw.text((x0 + 6, y0 + 4), label, fill=(240, 240, 240))
        sheet.save(os.path.join(proof_dir,
                                "pathtrace_rust_contact.png"))
        report["contact_sheet"] = "proof/pathtrace_rust_contact.png"
    except ImportError:
        report["contact_sheet"] = None

    out = os.path.join(proof_dir, "pathtrace_rust.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
