"""Wave 4 proof: instancing + culling + persistent buffers vs Ashen main.

Same scene, same camera sequence, same resolution/shadow/MSAA for both
renderers. Timing is ABBA interleaved -- round r renders
main(cam 2r), fast(cam 2r), fast(cam 2r+1), main(cam 2r+1) -- so
machine drift hits both modes; medians are reported. Cameras move
slightly each step (film case: main rebuilds+reuploads everything,
fast reuses persistent buffers).

Run from repo root:
  LP_NUM_THREADS=2 xvfb-run -a python contrib/ashen_easy/proof/wave4_instancing_proof.py
Writes proof/wave4_instancing.json + proof/wave4_instancing.png.
"""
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
from ashen_core.examples import SCENES  # noqa: E402
from ashen_easy.instancing import InstancedRenderer, compile_scene  # noqa: E402
from ashen_easy.benchmark import naive_geometry, scene_stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def scatter_scene():
    """2500 instanced boxes+cylinders over 100x100; camera sees a slice."""
    scene = Scene()
    b, c = box(1, 1, 1), cylinder(0.35, 2.2, 20)
    mats = [Material("#cb7545"), Material("#3a6ea5", roughness=0.4),
            Material("#7a9a4d"), Material("#b0b0b0", metallic=0.6,
                                         roughness=0.35)]
    rng = np.random.default_rng(4)
    for i in range(50):
        for j in range(50):
            x, y = i * 2 - 50, j * 2 - 50
            h = 0.6 + 2.4 * abs(np.sin(i * 0.35) * np.cos(j * 0.3))
            if (i + j) % 5 == 0:
                scene.add(c, mats[(i + j) % 4], position=(x, y, 0),
                          scale=(1, 1, h / 2.2))
            else:
                scene.add(b, mats[(i * 7 + j) % 4], position=(x, y, 0),
                          rotation=(0, 0, float(rng.uniform(0, 45))),
                          scale=(1, 1, h))
    scene.add(box(110, 110, 0.1), Material("#6b6f66"), position=(0, 0, -0.1))
    cameras = [Camera.orbit((0, 0, 1), 30, 20 + 0.6 * k, 28)
               for k in range(16)]
    return scene, cameras


def dense_scene():
    """1600 boxes, camera far enough to see every instance (no culling win)."""
    scene = Scene()
    b = box(1, 1, 1)
    mats = [Material("#cb7545"), Material("#3a6ea5")]
    for i in range(40):
        for j in range(40):
            scene.add(b, mats[(i + j) % 2],
                      position=(i * 1.3 - 26, j * 1.3 - 26, 0),
                      rotation=(0, 0, (i * j) % 40),
                      scale=(1, 1, 0.5 + ((i * 13 + j * 7) % 10) / 4))
    scene.add(box(60, 60, 0.1), Material("#6b6f66"), position=(0, 0, -0.1))
    cameras = [Camera.orbit((0, 0, 1), 58, 25 + 0.6 * k, 32)
               for k in range(16)]
    return scene, cameras


def stats(samples):
    return {"median_ms": round(statistics.median(samples), 2),
            "min_ms": round(min(samples), 2),
            "mean_ms": round(statistics.mean(samples), 2),
            "samples_ms": [round(s, 2) for s in samples]}


def abba(name, scene, cameras, width, height, rounds):
    # moderngl has one current context per thread: two standalone
    # contexts alive together corrupt each other's renders. Share one
    # context between both renderers (identical targets/shaders either
    # way) so ABBA interleaving is valid. Renderers are not closed --
    # closing would release the shared context; the process exits.
    import moderngl as gl
    shared = gl.create_standalone_context(require=330)
    gl.create_standalone_context = lambda **kw: shared
    if True:
        main_r = ashen_core.Renderer(width, height)
        fast_r = InstancedRenderer(width, height)
        device = main_r.device
        ref = main_r.render(scene, cameras[0])          # warmup + reference
        out = fast_r.render(scene, cameras[0])
        main_r.render(scene, cameras[1])
        fast_r.render(scene, cameras[1])
        samples = {"main": [], "fast": []}
        for r in range(rounds):
            order = [("main", main_r, cameras[2 * r]),
                     ("fast", fast_r, cameras[2 * r]),
                     ("fast", fast_r, cameras[2 * r + 1]),
                     ("main", main_r, cameras[2 * r + 1])]
            for mode, renderer, camera in order:
                start = time.perf_counter()
                renderer.render(scene, camera)
                samples[mode].append((time.perf_counter() - start) * 1000)
        fast_stats = dict(fast_r.last_stats)
    diff = np.abs(ref.astype(int) - out.astype(int))
    scene_info = scene_stats(scene)
    main_upload = (scene_info["vertex_bytes"] + scene_info["caster_bytes"])
    result = {
        "scene": name, "width": width, "height": height,
        "rounds_abba": rounds, "samples_per_mode": 2 * rounds,
        "device": device, "scene_stats": scene_info,
        "main": stats(samples["main"]), "fast": stats(samples["fast"]),
        "speedup_median": round(statistics.median(samples["main"])
                                / statistics.median(samples["fast"]), 3),
        "pixel_diff": {"max_channel": int(diff.max()),
                       "pixels_differing": int((diff.max(axis=2) > 0).sum()),
                       "pixels_total": int(width * height)},
        "main_upload_bytes_per_frame": main_upload,
        "fast_steady_stats": fast_stats,
    }
    print(f"{name} {width}x{height}: {scene_info['objects']} obj, "
          f"{scene_info['triangles']} tris")
    print(f"  main median {result['main']['median_ms']} ms | "
          f"fast median {result['fast']['median_ms']} ms | "
          f"{result['speedup_median']}x")
    print(f"  culled_main {fast_stats['culled_main']}/"
          f"{fast_stats['instances_total']} | fast upload "
          f"{fast_stats['upload_bytes']} B vs main {main_upload} B/frame | "
          f"alloc {fast_stats['allocations']} | draw calls "
          f"{fast_stats['draw_calls']}")
    print(f"  pixel diff max {result['pixel_diff']['max_channel']}, "
          f"{result['pixel_diff']['pixels_differing']} px differ")
    return result, ref, out


def main():
    results = []
    scene, cameras = scatter_scene()
    result, ref, out = abba("scatter_culling", scene, cameras, 640, 360, 6)
    # CPU packing comparison on the same scene.
    for label, fn in (("main_naive_pack", lambda: naive_geometry(scene)),
                      ("fast_compile_uncached", lambda: compile_scene(scene))):
        fn()
        times = []
        for _ in range(10):
            start = time.perf_counter()
            fn()
            times.append((time.perf_counter() - start) * 1000)
        result[label] = stats(times)
        print(f"  {label} median {result[label]['median_ms']} ms")
    results.append(result)

    scene, cameras = dense_scene()
    result, _ref, _out = abba("dense_all_visible", scene, cameras,
                              640, 360, 6)
    results.append(result)

    scene, camera = SCENES["meridian"](2.5)
    cameras = [SCENES["meridian"](2.5 + 0.04 * k)[1] for k in range(16)]
    result, _ref, _out = abba("meridian", scene, cameras, 1280, 720, 4)
    results.append(result)

    report = {"method": "ABBA interleaved, moving camera, median reported",
              "results": results}
    with open(os.path.join(HERE, "wave4_instancing.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    try:
        from PIL import Image
        diff = np.clip(np.abs(ref.astype(int) - out.astype(int)) * 8,
                       0, 255).astype("u1")
        Image.fromarray(np.hstack([ref, out, diff])).save(
            os.path.join(HERE, "wave4_instancing.png"))
        print("proof: wave4_instancing.json + .png (main | fast | diff x8)")
    except ImportError:
        print("proof: wave4_instancing.json (Pillow missing, no PNG)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
