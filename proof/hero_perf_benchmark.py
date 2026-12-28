"""Hero benchmark: persistent buffers + draw batching + instancing.

One mixed hero scene exercising all three paths at once, rendered by
three modes on identical moving cameras:

* ``core``       -- ashen_core.Renderer (rebuild + re-upload per frame)
* ``instanced``  -- InstancedRenderer(batching=False)
* ``hybrid``     -- InstancedRenderer(batching=True)  (the integration)

Scene: 6,000 instanced forest objects (2 meshes, camera sees a slice
-> frustum culling), 700 unique-mesh city blocks (draw batching),
120 transparent/transmissive glass panes (sorted path + transmission
capture), emissive accents, reflective ground (mirror pass), shadows.

Method: warmup frame per mode, then interleaved rounds with rotating
mode order (ABC, CBA, ...) on a slowly orbiting camera, so machine
drift hits every mode; medians reported. Pixel diff vs core is
measured, not assumed. Steady-state allocations/upload bytes/draw
calls come from the hybrid renderer's own stats.

Run from repo root:
  LP_NUM_THREADS=2 xvfb-run -a python \
      contrib/ashen_easy/proof/hero_perf_benchmark.py [--rounds 6]
Writes proof/hero_perf_benchmark.json + proof/hero_perf_benchmark.png.
Absolute ms on llvmpipe (software GL) say nothing about a real GPU;
ratios, draw calls and upload bytes are the portable result.
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "contrib"))
sys.path.insert(0, os.path.join(ROOT, "Ashen Core", "src"))

import ashen_core  # noqa: E402
from ashen_core import Scene, Camera, Material  # noqa: E402
from ashen_core.geometry import box, cylinder  # noqa: E402
from ashen_easy.instancing import InstancedRenderer, compile_scene  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTH, HEIGHT = 640, 360


def hero_scene():
    scene = Scene(reflection_z=0.0)
    rng = np.random.default_rng(27)
    # Instanced forest: 2 meshes x 3,000, spread over 140x140 so the
    # camera frustum culls most of it each frame.
    trunk = cylinder(0.18, 1.6, 10)
    canopy = box(1.4, 1.4, 1.8)
    greens = [Material("#4a7a3d", roughness=0.9),
              Material("#5d8a45", roughness=0.85),
              Material("#3d6b35", roughness=0.95)]
    bark = Material("#6b4a2f", roughness=0.95)
    for i in range(3000):
        x, y = rng.uniform(-70, 70, 2)
        if abs(x) < 16 and abs(y) < 16:
            continue  # keep the city clearing open
        h = rng.uniform(0.7, 1.6)
        scene.add(trunk, bark, position=(x, y, 0), scale=(1, 1, h))
        scene.add(canopy, greens[i % 3], position=(x, y, 1.6 * h),
                  rotation=(0, 0, float(rng.uniform(0, 45))),
                  scale=(h, h, h))
    # Unique-mesh city: 700 blocks, every mesh distinct -> batching.
    city_mats = [Material("#b8b0a4", roughness=0.8),
                 Material("#9aa4ae", roughness=0.6, metallic=0.2),
                 Material("#c4a484", roughness=0.85),
                 Material("#8a94a0", roughness=0.5, metallic=0.4)]
    for i in range(700):
        gx, gy = i % 28, i // 28
        w = 0.7 + (i % 7) * 0.09
        d = 0.7 + (i % 5) * 0.11
        h = 0.8 + ((i * 37) % 23) * 0.22
        scene.add(box(w, d, h), city_mats[i % 4],
                  position=(gx * 1.15 - 16, gy * 1.15 - 14, 0),
                  rotation=(0, 0, (i % 4) * 90))
    # Emissive accents (instanced, PBR row path).
    lamp = box(0.22, 0.22, 0.22)
    lamp_mat = Material("#fff2cc", emissive="#ffca66",
                        emissive_strength=2.0)
    for i in range(200):
        scene.add(lamp, lamp_mat,
                  position=(rng.uniform(-15, 15), rng.uniform(-13, 13),
                            rng.uniform(1.5, 4.5)), casts_shadow=False)
    # Transparent + transmissive glass panes (sorted path).
    glass = box(1.6, 0.06, 2.4)
    glass_mat = Material("#aaccff", alpha=0.35, alpha_mode="blend",
                         transmission=0.55, roughness=0.15)
    for i in range(120):
        scene.add(glass, glass_mat,
                  position=(i % 20 * 1.6 - 15, -12 + (i // 20) * 4.5, 1.2),
                  rotation=(0, 0, (i % 6) * 15), casts_shadow=False)
    scene.add(box(160, 160, 0.1), Material("#6b6f66", roughness=0.9),
              position=(0, 0, -0.1))
    cameras = [Camera.orbit((0, 0, 1.5), 34, 24 + 0.7 * k, 26)
               for k in range(64)]
    return scene, cameras


def timing(samples):
    return {"median_ms": round(statistics.median(samples), 2),
            "min_ms": round(min(samples), 2),
            "mean_ms": round(statistics.mean(samples), 2),
            "samples_ms": [round(s, 2) for s in samples]}


def pixel_diff(ref, out):
    diff = np.abs(ref.astype(int) - out.astype(int))
    return {"max_channel": int(diff.max()),
            "pixels_over_2": int((diff.max(axis=2) > 2).sum()),
            "pixels_total": int(ref.shape[0] * ref.shape[1])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=6,
                        help="timed frames per mode")
    args = parser.parse_args()
    scene, cameras = hero_scene()
    compiled = compile_scene(scene)
    scene_stats = {
        "objects": compiled.objects,
        "groups": len(compiled.groups),
        "vertices_expanded": compiled.vertices,
        "transparent_instances": sum(len(g) for g in compiled.groups
                                     if g.transparent),
        "core_upload_bytes_per_frame_estimate":
            compiled.vertices * 30 * 4,
    }
    print("hero scene:", scene_stats, flush=True)

    # moderngl has one current context per thread: several standalone
    # contexts alive together corrupt each other's renders (core panel
    # renders black). Share one context between all modes so the
    # interleaving is valid; renderers are not closed (closing would
    # release the shared context) -- the process exits.
    import moderngl as gl
    shared = gl.create_standalone_context(require=330)
    gl.create_standalone_context = lambda **kw: shared
    renderers = {
        "core": ashen_core.Renderer(WIDTH, HEIGHT),
        "instanced": InstancedRenderer(WIDTH, HEIGHT, batching=False),
        "hybrid": InstancedRenderer(WIDTH, HEIGHT, batching=True),
    }
    samples = {name: [] for name in renderers}
    frames = {}
    try:
        # Warmup (shader compile, buffer allocation) on camera 0.
        for name, renderer in renderers.items():
            frames[name] = renderer.render(scene, cameras[0])
            print(f"warmup {name}: done", flush=True)
        order = list(renderers)
        for round_index in range(args.rounds):
            camera = cameras[1 + round_index]
            sequence = order if round_index % 2 == 0 else order[::-1]
            for name in sequence:
                started = time.perf_counter()
                frames[name] = renderers[name].render(scene, camera)
                samples[name].append((time.perf_counter() - started) * 1000)
            print(f"round {round_index + 1}/{args.rounds}: " + ", ".join(
                f"{n} {samples[n][-1]:.0f}ms" for n in order), flush=True)
        # Steady-state stats on one more camera move.
        renderers["hybrid"].render(scene, cameras[1 + args.rounds])
        hybrid_stats = dict(renderers["hybrid"].last_stats)
        renderers["instanced"].render(scene, cameras[1 + args.rounds])
        instanced_stats = dict(renderers["instanced"].last_stats)
        device = renderers["hybrid"].device
    finally:
        pass  # shared context: see above, do not close

    result = {
        "method": "interleaved rotating order, moving camera, median",
        "width": WIDTH, "height": HEIGHT,
        "rounds_per_mode": args.rounds,
        "device": device,
        "scene": scene_stats,
        "modes": {name: timing(samples[name]) for name in samples},
        "speedup_vs_core": {
            name: round(statistics.median(samples["core"])
                        / statistics.median(samples[name]), 3)
            for name in ("instanced", "hybrid")},
        "pixel_diff_vs_core": {
            name: pixel_diff(frames["core"], frames[name])
            for name in ("instanced", "hybrid")},
        "steady_state": {
            "hybrid": hybrid_stats,
            "instanced_only": instanced_stats,
        },
    }
    with open(os.path.join(HERE, "hero_perf_benchmark.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    try:
        from PIL import Image, ImageDraw
        panels = []
        for name in ("core", "instanced", "hybrid"):
            img = Image.fromarray(frames[name])
            draw = ImageDraw.Draw(img)
            label = (f"{name}  {result['modes'][name]['median_ms']:.0f}ms"
                     + ("" if name == "core" else
                        f"  {result['speedup_vs_core'][name]:.2f}x"))
            draw.rectangle([0, 0, 230, 22], fill=(0, 0, 0))
            draw.text((6, 5), label, fill=(255, 255, 255))
            panels.append(img)
        strip = Image.new("RGB", (WIDTH * 3, HEIGHT))
        for i, img in enumerate(panels):
            strip.paste(img, (i * WIDTH, 0))
        strip.save(os.path.join(HERE, "hero_perf_benchmark.png"))
    except Exception as exc:  # PNG is evidence, JSON is the record
        print("png skipped:", exc)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
