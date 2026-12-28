"""PIXEL compat ABBA proof: fork Renderer(pixel_compat=True) vs upstream.

Upstream is pristine git HEAD extracted by benchmark_abba.load_upstream
(git archive HEAD; only the package name is patched). Identical
Scene/Camera objects feed both renderers. Blocks run A B B A
(A=upstream, B=fork compat) with a fresh Renderer per block (two live
moderngl contexts corrupt each other on Mesa). Every frame is
pixdiffed; PASS only if max channel diff is 0 and zero pixels differ
in every case -- anything else is NO, exit 1.

Hostile ASHEN_* speed toggles are forced on for the whole run
(parity, early-out, shader resolve, depth prepass, backface cull,
all caches, Rust pack): pixel_compat must override every one.
Default (pixel_compat=False) colonnade is also rendered as a sanity
control and must differ from upstream.

Run: LP_NUM_THREADS=2 PYTHONPATH=contrib:$HOME/.local/lib/python3.12/site-packages \\
    xvfb-run -a python3 contrib/ashen_easy/proof_pixel_compat.py
Writes proof/pixel_compat_abba.json + .md.
"""
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "Ashen Core" / "src"))

HOSTILE_ENV = {
    "ASHEN_SHADOW_PARITY": "1",
    "ASHEN_SHADOW_EARLYOUT": "1",
    "ASHEN_SHADER_RESOLVE": "1",
    "ASHEN_DEPTH_PREPASS": "1",
    "ASHEN_BACKFACE_CULL": "1",
    "ASHEN_FRAME_CACHE": "1",
    "ASHEN_GEOMETRY_CACHE": "1",
    "ASHEN_GPU_CACHE": "1",
    "ASHEN_SHADOW_CACHE": "1",
    "ASHEN_SHADOW_REGION": "1",
    "ASHEN_SHADOW_SCISSOR": "1",
    "ASHEN_RUST_PACK": "1",
    "ASHEN_LIT_FASTPATH": "1",
}
os.environ.update(HOSTILE_ENV)

import numpy as np  # noqa: E402
import ashen_core as fork  # noqa: E402
from ashen_core import Camera, Scene  # noqa: E402
from ashen_core.examples import SCENES  # noqa: E402
from ashen_easy import benchmark_abba  # noqa: E402


def pixdiff(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {
        "max_channel_diff": int(d.max()),
        "pixels_differing": int((d.max(axis=2) > 0).sum()),
        "pixels_total": int(a.shape[0] * a.shape[1]),
        "mean_abs_diff": float(d.mean()),
        "sha256_a": hashlib.sha256(a.tobytes()).hexdigest(),
        "sha256_b": hashlib.sha256(b.tobytes()).hexdigest(),
    }


def block(module, width, height, shadow, samples, frames, compat, shadows):
    kwargs = {"pixel_compat": True} if compat else {}
    images, samples_ms = [], []
    with module.Renderer(width, height, shadow, samples=samples,
                         **kwargs) as renderer:
        for scene, camera in frames:
            start = time.perf_counter()
            images.append(renderer.render(scene, camera, shadows=shadows))
            samples_ms.append((time.perf_counter() - start) * 1000.0)
        stats = getattr(renderer, "stats", None)
    return images, samples_ms, stats


def abba_case(upstream, label, width, height, shadow, samples, frames,
              shadows=True):
    arms = {"upstream": [], "compat": []}
    times = {"upstream": [], "compat": []}
    stats = None
    order = []
    for name, module, compat in (("upstream", upstream, False),
                                 ("compat", fork, True),
                                 ("compat", fork, True),
                                 ("upstream", upstream, False)):
        order.append(name)
        images, ms, block_stats = block(module, width, height, shadow,
                                        samples, frames, compat, shadows)
        arms[name].append(images)
        times[name].extend(ms)
        if compat:
            stats = block_stats
    # Every compat frame vs the matching upstream frame, both ABBA
    # repetitions (also proves each side deterministic vs itself).
    diffs = []
    for rep in range(2):
        for i in range(len(frames)):
            diffs.append(pixdiff(arms["upstream"][rep][i],
                                 arms["compat"][rep][i]))
    for arm in arms.values():
        for i in range(len(frames)):
            self_diff = pixdiff(arm[0][i], arm[1][i])
            assert self_diff["max_channel_diff"] == 0, (label, self_diff)
    case = {
        "label": label, "width": width, "height": height,
        "shadow_size": shadow, "samples": samples, "shadows": shadows,
        "frames": len(frames), "abba_order": order,
        "pixdiff_max": max(d["max_channel_diff"] for d in diffs),
        "pixdiff_n_max": max(d["pixels_differing"] for d in diffs),
        "pixdiff_mean_max": max(d["mean_abs_diff"] for d in diffs),
        "pixels_total": diffs[0]["pixels_total"],
        "sha256_upstream": diffs[0]["sha256_a"],
        "sha256_compat": diffs[0]["sha256_b"],
        "upstream_median_ms": round(statistics.median(times["upstream"]), 2),
        "compat_median_ms": round(statistics.median(times["compat"]), 2),
        "compat_stats_last_block": stats,
    }
    case["compat_over_upstream_ms"] = round(
        case["compat_median_ms"] / case["upstream_median_ms"], 3)
    print(f"{label}: pixdiff max {case['pixdiff_max']} "
          f"n {case['pixdiff_n_max']}/{case['pixels_total']} "
          f"mean {case['pixdiff_mean_max']:.6f} | upstream med "
          f"{case['upstream_median_ms']} ms compat med "
          f"{case['compat_median_ms']} ms "
          f"({case['compat_over_upstream_ms']}x)")
    return case


def main():
    upstream = benchmark_abba.load_upstream()
    cases = []
    for name in ("colonnade", "courtyard", "mobile", "meridian"):
        frames = [SCENES[name](2.5), SCENES[name](2.5 + 1 / 24)]
        cases.append(abba_case(upstream, f"{name} 640x360 s4 shadow1536",
                               640, 360, 1536, 4, frames))
    frames = [SCENES["colonnade"](2.5), SCENES["colonnade"](2.5 + 1 / 24)]
    cases.append(abba_case(
        upstream, "colonnade 1280x720 s4 shadow1536 (wave26 settings)",
        1280, 720, 1536, 4, frames))
    cases.append(abba_case(upstream, "colonnade 640x360 s1 shadow1024",
                           640, 360, 1024, 1, frames))
    cases.append(abba_case(upstream, "colonnade 640x360 s2 shadow1024",
                           640, 360, 1024, 2, frames))
    cases.append(abba_case(upstream, "colonnade shadows=False 640x360 s4",
                           640, 360, 1536, 4, frames, shadows=False))
    sky = [(Scene(), Camera.look_at((0, -5, 2), (0, 0, 1), 43))]
    cases.append(abba_case(upstream, "sky-only 640x360 s4",
                           640, 360, 1536, 4, sky))
    # Sanity control: default flag off must still differ (wave30).
    scene, camera = frames[0]
    with upstream.Renderer(640, 360, 1536, samples=4) as renderer:
        up = renderer.render(scene, camera)
    with fork.Renderer(640, 360, 1536, samples=4) as renderer:
        default = renderer.render(scene, camera)
        assert renderer.pixel_compat is False
    control = pixdiff(up, default)
    print(f"control default-off colonnade: pixdiff max "
          f"{control['max_channel_diff']} n {control['pixels_differing']}")
    passed = all(c["pixdiff_max"] == 0 and c["pixdiff_n_max"] == 0
                 for c in cases) and control["max_channel_diff"] > 0
    report = {
        "task": "PIXEL compat retry: Renderer(pixel_compat=True) vs "
                "upstream git HEAD, ABBA pixdiff",
        "verdict": "PASS" if passed else "NO",
        "pass_rule": "max channel diff 0 and 0 differing pixels in "
                     "every case, else NO",
        "upstream": "git archive HEAD (benchmark_abba.load_upstream)",
        "hostile_env_forced": HOSTILE_ENV,
        "cases": cases,
        "control_default_off": control,
    }
    proof = HERE / "proof"
    (proof / "pixel_compat_abba.json").write_text(
        json.dumps(report, indent=2) + "\n")
    lines = [
        "# Pixel compat ABBA (fork pixel_compat=True vs upstream HEAD)",
        "",
        f"Verdict: **{report['verdict']}** (PASS only at pixdiff max 0 "
        "in every case).",
        "",
        "Upstream: pristine `git archive HEAD` via "
        "`benchmark_abba.load_upstream`; identical Scene/Camera objects; "
        "fresh Renderer per ABBA block (A B B A); every frame diffed; "
        "hostile ASHEN_* speed toggles forced on (parity/early-out/"
        "shader-resolve/prepass/cull/caches/Rust) and overridden by "
        "the flag.",
        "",
        "| case | pixdiff max | differing px | upstream med ms | "
        "compat med ms | compat/upstream |",
        "|---|---|---|---|---|---|",
    ]
    for c in cases:
        lines.append(
            f"| {c['label']} | {c['pixdiff_max']} | "
            f"{c['pixdiff_n_max']}/{c['pixels_total']} | "
            f"{c['upstream_median_ms']} | {c['compat_median_ms']} | "
            f"{c['compat_over_upstream_ms']}x |")
    lines += [
        "",
        f"Control (default pixel_compat=False, colonnade 640x360): "
        f"pixdiff max {control['max_channel_diff']}, "
        f"n {control['pixels_differing']} -- flag off still differs, "
        "as wave30 recorded.",
        "",
        "Compat mode: exact pow tonemap/shine/rim, upstream grain, "
        "3x3 box PCF + derivative gradient, exact sky, blit resolve "
        "into RGBA, full-range shadows, scene draw order, no "
        "early-out/plain/prepass/cull/Rust/caches (frame/geometry/"
        "GPU/shadow/light/uniform). Fork-only material features are "
        "ignored in compat mode, as upstream ignores them.",
    ]
    (proof / "pixel_compat_abba.md").write_text("\n".join(lines) + "\n")
    print(report["verdict"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
