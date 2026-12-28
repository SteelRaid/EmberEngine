"""Wave30 AREA20 speed/RAM: the two rows wave29 adjudication rejected.

1. PIXEL IDENTICAL CHECK -- honest REJECT, root-caused by ablation.
   WAVE26-SPEED: "Pixdiff vs upstream nonzero max 52-87 (fork PBR
   differs), not pixel-identical."  No existing settings/shader mode
   restores upstream pixels: the fork surface/plain/sky shaders
   deliberately approximate upstream math for speed --
     * tonemap gamma pow(x,1/2.2) -> polynomial (max err ~1 LSB;
       alone: grain=0 + shadows off still differs, max 1, ~half the
       pixels),
     * grain hash float-reassociated (grain>0 adds max ~11 with
       shadows off; built-in scenes use grain 0.42-0.9),
     * shadow visibility 3x3 box PCF -> 2x2 bilinear PCF (penumbra
       pixels differ by up to ~23 in the ablation scene),
     * sky gradient pow(z,.58) -> polynomial + sun pow(sun,24)
       expanded (sky-only: 2 px, max 1 at 640x360),
     * shine pow -> exp2/log2 with ndh<=0.05 cutoff, rim pow(x,3)
       -> x*x*x, normalize -> inversesqrt (sub-LSB, folded into the
       max-1 floor above).
   The pixel_identical/pixel_diff check itself is sound: each side
   is deterministic against itself, and the check correctly reports
   fork != upstream on real renders (named test
   test_wave30_speed_ram.TestPixelIdenticalWave30).  Making the
   fork pixel-identical would mean reverting those shader speedups
   behind a compat mode; not done here -- the row stays REJECT and
   the speed rows keep their faster shaders.

2. RAM VS MAIN COMPARE -- fixed API, measurement only (RAM last).
   ram_vs_main now extracts upstream Ashen main verbatim from
   git archive HEAD and runs byte-identical child code (package
   name aside) building the identical scene in fresh subprocesses,
   ABBA, peak VmHWM -- precompiled and cold-bytecode legs, plus a
   same-scene render leg here (640x360, samples=1, shadow 1024).
   Numbers reported whichever way they fall; a below-main claim
   needs ratio<=0.98 AND fork max < upstream min (no thin-margin
   claim), and is scoped to the leg that earned it.

Run:
  PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:contrib:Ashen Core/src" \
    xvfb-run -a python3 contrib/ashen_easy/proof_wave30_speed_ram.py
Writes proof/wave30_speed_ram.json/.md/_contact.png.
Exit 0 iff the RAM comparison ran truly vs upstream and the pixel
check correctly detected the upstream difference (the pixel ROW
itself is REJECT -- exit 0 means the proof is honest, not that
pixels match).
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROOF = HERE / "proof"
sys.path.insert(0, str(ROOT / "contrib"))
sys.path.insert(0, str(ROOT / "Ashen Core" / "src"))
# moderngl lives in ~/.local on this box, not system python.
try:
    import moderngl  # noqa: F401
except ImportError:
    local = Path.home() / ".local/lib/python3.12/site-packages"
    if local.is_dir():
        sys.path.insert(0, str(local))


def ensure_display():
    if os.environ.get("DISPLAY"):
        return
    import shutil
    if shutil.which("xvfb-run"):
        env = dict(os.environ, LP_NUM_THREADS="2")
        proc = subprocess.run(
            ["xvfb-run", "-a", sys.executable, str(Path(__file__).resolve())],
            env=env)
        raise SystemExit(proc.returncode)
    raise SystemExit("no DISPLAY and no xvfb-run: GL proof cannot run")


# ---------------------------------------------------------------- pixel
def pixel_leg():
    import numpy as np
    import ashen_core as fork
    from ashen_core import Camera, Material, Scene, Sun
    from ashen_core.examples import SCENES
    from ashen_core.geometry import box, cylinder
    from ashen_easy import benchmark_abba
    from ashen_easy.benchmark import pixel_diff, pixel_identical
    upstream = benchmark_abba.load_upstream()

    def render(mod, scene, camera, shadows=True, w=640, h=360,
               samples=1, shadow=1024):
        with mod.Renderer(w, h, shadow, samples=samples) as renderer:
            first = renderer.render(scene, camera, shadows=shadows)
            second = renderer.render(scene, camera, shadows=shadows)
        return first, second

    def compare(name, scene, camera, **kw):
        up, up2 = render(upstream, scene, camera, **kw)
        fk, fk2 = render(fork, scene, camera, **kw)
        diff = pixel_diff(up, fk)
        hist = {}
        for value, count in zip(*np.unique(
                np.abs(up.astype(int) - fk.astype(int)),
                return_counts=True)):
            if value <= 5:
                hist[str(int(value))] = int(count)
        row = {
            "identical": diff["identical"],
            "pixel_identical_check": pixel_identical(up, fk),
            "max_channel_diff": diff["max_channel_diff"],
            "mean_abs_diff": round(diff["mean_abs_diff"], 6),
            "pixels_differing": diff["pixels_differing"],
            "pixels_total": diff["pixels_total"],
            "pct_differing": round(100 * diff["pixels_differing"]
                                   / diff["pixels_total"], 2),
            "channel_diff_histogram_le5": hist,
            "upstream_self_identical": bool((up == up2).all()),
            "fork_self_identical": bool((fk == fk2).all()),
            "sha256_upstream": diff["sha256_a"],
            "sha256_fork": diff["sha256_b"],
        }
        print(f"{name:44s} identical={row['identical']} "
              f"max={row['max_channel_diff']:.0f} "
              f"differing={row['pixels_differing']}/{row['pixels_total']} "
              f"({row['pct_differing']}%) mean={row['mean_abs_diff']}")
        return row, up, fk

    cases = {}
    contact = None
    for name in ("meridian", "colonnade", "mobile", "courtyard"):
        scene, camera = SCENES[name](2.5)
        row, up, fk = compare(f"builtin {name} 640x360 s1", scene, camera)
        cases[f"builtin_{name}_640x360_samples1_shadow1024"] = row
        if name == "colonnade":
            contact = (up, fk)
    # Wave26 settings exactly, one scene: ties to max 52 there.
    scene, camera = SCENES["colonnade"](2.5)
    row, _, _ = compare("builtin colonnade 1280x720 s4 (wave26)",
                        scene, camera, w=1280, h=720, samples=4,
                        shadow=1536)
    cases["builtin_colonnade_1280x720_samples4_shadow1536_wave26"] = row

    # Every exact-ish env switch off/on together: still not identical.
    exact_env = {
        "ASHEN_GEOMETRY_CACHE": "0", "ASHEN_GPU_CACHE": "0",
        "ASHEN_SHADOW_CACHE": "0", "ASHEN_FRAME_CACHE": "0",
        "ASHEN_SHADER_RESOLVE": "0", "ASHEN_LIT_FASTPATH": "0",
        "ASHEN_SHADOW_EARLYOUT": "0", "ASHEN_DEPTH_PREPASS": "0",
        "ASHEN_RUST_PACK": "0"}
    saved = {k: os.environ.get(k) for k in exact_env}
    os.environ.update(exact_env)
    try:
        scene, camera = SCENES["colonnade"](2.5)
        row, _, _ = compare("colonnade all-exact-env-off", scene, camera)
        cases["builtin_colonnade_all_exact_env_off"] = row
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def ablation_scene(grain=0.0, metallic=0.0, fog=0.0):
        scene = Scene(sun=Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)),
                      ambient=0.3, fog=fog, horizon=(0.95, 0.62, 0.42),
                      zenith=(0.18, 0.22, 0.42))
        scene.add(box(24, 24, 0.2),
                  Material("#8a9a8b", roughness=0.9, grain=grain),
                  (0, 0, -0.2), casts_shadow=False)
        scene.add(box(3, 3, 0.4),
                  Material("#bc552c", roughness=0.6, grain=grain,
                           metallic=metallic), (0, 0, 0.2))
        scene.add(cylinder(0.45, 1.8, 48),
                  Material("#448380", roughness=0.6, grain=grain,
                           metallic=metallic), (1.3, 0.4, 0.4))
        return scene, Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40)

    ablation = {}
    for name, kwargs, shadows in (
            ("grain0_shadows_on", {}, True),
            ("grain0.5_shadows_on", {"grain": 0.5}, True),
            ("grain0_shadows_off", {}, False),
            ("grain0.5_shadows_off", {"grain": 0.5}, False),
            ("grain0_shadows_off_fog_metal",
             {"fog": 0.012, "metallic": 0.8}, False)):
        scene, camera = ablation_scene(**kwargs)
        row, _, _ = compare(f"ablation {name}", scene, camera,
                            shadows=shadows)
        ablation[name] = row
    sky = Scene(sun=Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)),
                ambient=0.3, fog=0.0, horizon=(0.95, 0.62, 0.42),
                zenith=(0.18, 0.22, 0.42))
    row, _, _ = compare("ablation sky_only", sky,
                        Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40),
                        shadows=False)
    ablation["sky_only"] = row

    if contact is not None:
        from PIL import Image
        up, fk = contact
        amplified = np.clip(
            np.abs(up.astype(int) - fk.astype(int)) * 8, 0, 255
        ).astype("uint8")
        sheet = Image.new("RGB", (640, 360 * 3))
        sheet.paste(Image.fromarray(up), (0, 0))
        sheet.paste(Image.fromarray(fk), (0, 360))
        sheet.paste(Image.fromarray(amplified), (0, 720))
        sheet.save(PROOF / "wave30_speed_ram_contact.png")

    return {
        "verdict": "REJECT -- fork renders are NOT pixel-identical "
                   "to upstream Ashen main, in any existing "
                   "settings/shader mode; the check correctly "
                   "reports the difference on real renders",
        "method": "identical fork-built Scene/Camera objects fed to "
                  "both renderers (upstream = git archive HEAD as "
                  "ashen_upstream, benchmark_abba.load_upstream); "
                  "llvmpipe software GL, LP_NUM_THREADS=2; each "
                  "case rendered twice per side for determinism",
        "causes": [
            "tonemap gamma pow(x,1/2.2) -> polynomial approx "
            "(surface.frag/plain.frag): alone gives max 1 with "
            "~half the pixels differing (grain0_shadows_off)",
            "grain hash float-reassociated (comment in shader: "
            "'float reassociation can shift individual hash "
            "values'): grain=0.5 shadows-off max 11 vs grain=0 max 1",
            "shadow visibility 3x3 box PCF (upstream sum/9) -> "
            "2x2 bilinear PCF: shadows-on max 23-24 vs off max 1-11 "
            "in the ablation scene; penumbra pixels",
            "sky gradient pow(z,.58) -> polynomial and sun "
            "pow(sun,24) expanded: sky-only 2 px max 1",
            "shine pow -> exp2/log2 + ndh<=0.05 cutoff, rim "
            "pow(x,3) -> x*x*x, normalize -> inversesqrt: sub-LSB, "
            "inside the max-1 floor",
            "built-in scenes combine grain 0.42-0.9 + shadows + "
            "metallic/reflection, hence wave26 max 52-87 at "
            "1280x720 samples=4; reproduced here at wave26 "
            "settings for colonnade"],
        "no_identical_mode": "no env/settings combination restores "
                             "upstream math (all-exact-env-off case "
                             "still differs); there is no compat/"
                             "exact shader define in surface/plain/"
                             "sky.frag. Identical pixels would "
                             "require reverting the shader speedups "
                             "behind a new compat mode -- not done, "
                             "speed rows keep the faster shaders.",
        "cases": cases,
        "ablation_640x360_samples1_shadow1024": ablation,
        "contact_png": "proof/wave30_speed_ram_contact.png "
                       "(upstream / fork / |diff| x8, colonnade "
                       "640x360)",
    }


# ------------------------------------------------------------------ RAM
_RENDER_CHILD = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
pkg = __import__(sys.argv[2])
Scene, Material, Sun, Camera = pkg.Scene, pkg.Material, pkg.Sun, pkg.Camera
box, cylinder = pkg.box, pkg.cylinder
s = Scene(sun=Sun((-1.0, 0.25, 0.28), 1.9, (1, 0.62, 0.38)), ambient=0.3,
          fog=0.012, horizon=(0.95, 0.62, 0.42), zenith=(0.18, 0.22, 0.42))
s.add(box(24, 24, 0.2), Material("#8a9a8b", roughness=0.9, grain=0.4),
      (0, 0, -0.2), casts_shadow=False)
m = Material("#cb7545", roughness=0.6, metallic=0.2, grain=0.3)
for i in range(8):
    s.add(box(1, 1, 1), m, position=(i * 1.5, 0, 0))
for i in range(8):
    s.add(cylinder(0.5, 1, 48), m, position=(i * 1.5, 0, 1))
cam = Camera.look_at((6.4, -6.4, 4.2), (0, 0, 0.7), 40)
with pkg.Renderer(640, 360, 1024, samples=1) as renderer:
    image = renderer.render(s, cam)
peak = None
for line in open("/proc/self/status"):
    if line.startswith("VmHWM:"):
        peak = int(line.split()[1]) / 1024
print(json.dumps({"peak_mb": round(peak, 2), "objects": len(s.objects),
                  "shape": list(image.shape),
                  "mean_rgb": [round(float(v), 2) for v in
                               image.reshape(-1, 3).mean(axis=0)],
                  "sha256": hashlib.sha256(image.tobytes()).hexdigest()}))
"""


def render_ram_leg(runs=3):
    """Same scene + same render, fork vs upstream, fresh subprocesses."""
    import shutil
    import tarfile
    import tempfile
    from io import BytesIO
    tmp = Path(tempfile.mkdtemp(prefix="wave30-render-ram-"))
    try:
        archive = subprocess.run(
            ["git", "-C", str(ROOT), "archive", "HEAD",
             "Ashen Core/src/ashen_core"],
            capture_output=True, timeout=60, check=True).stdout
        with tarfile.open(fileobj=BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        up_root = tmp / "up_pkg"
        up_root.mkdir()
        (tmp / "Ashen Core/src/ashen_core").rename(
            up_root / "ashen_upstream")
        renderer = up_root / "ashen_upstream/renderer.py"
        renderer.write_text(renderer.read_text().replace(
            'files("ashen_core")', 'files("ashen_upstream")'))
        sides = {"upstream_main": (str(up_root), "ashen_upstream"),
                 "fork": (str(ROOT / "Ashen Core/src"), "ashen_core")}
        env = dict(os.environ, LP_NUM_THREADS="2",
                   PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = str(
            Path.home() / ".local/lib/python3.12/site-packages")
        rows = {"upstream_main": [], "fork": []}
        for i in range(runs):
            order = (("upstream_main", "fork") if i % 2 == 0
                     else ("fork", "upstream_main"))
            for side in order:
                pkg_root, pkg = sides[side]
                proc = subprocess.run(
                    [sys.executable, "-c", _RENDER_CHILD, pkg_root, pkg],
                    capture_output=True, text=True, timeout=300, env=env)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"{side} render child failed: "
                        f"{proc.stderr[-800:]}")
                rows[side].append(
                    json.loads(proc.stdout.strip().splitlines()[-1]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    summary = {}
    for side, samples in rows.items():
        peaks = [r["peak_mb"] for r in samples]
        summary[side] = {
            "samples_peak_mb": peaks,
            "median_peak_mb": round(statistics.median(peaks), 2),
            "max_peak_mb": round(max(peaks), 2),
            "min_peak_mb": round(min(peaks), 2),
            "objects": samples[0]["objects"],
            "shape": samples[0]["shape"],
            "mean_rgb": samples[0]["mean_rgb"],
            "sha256": samples[0]["sha256"]}
    ratio = round(summary["fork"]["median_peak_mb"]
                  / summary["upstream_main"]["median_peak_mb"], 4)
    claimed = bool(ratio <= 0.98
                   and summary["fork"]["max_peak_mb"]
                   < summary["upstream_main"]["min_peak_mb"])
    print(f"render RAM fork {summary['fork']['median_peak_mb']} vs "
          f"upstream {summary['upstream_main']['median_peak_mb']} MiB "
          f"ratio {ratio} claimed={claimed}")
    return {
        "scene": "identical 17-object scene as ram_vs_main, "
                 "Renderer(640,360,1024,samples=1), one render, "
                 "fresh subprocess ABBA, peak VmHWM, llvmpipe "
                 "LP_NUM_THREADS=2; fork from working tree (its "
                 "pycache as shipped), upstream extracted verbatim",
        "upstream_main": summary["upstream_main"],
        "fork": summary["fork"],
        "fork_over_main_median": ratio,
        "fork_below_main_measured": ratio < 1.0,
        "below_main_claimed": claimed,
        "note": "render RAM is llvmpipe-dominated; no below-main "
                "claim unless the strict criteria above pass"}


def ram_leg():
    from ashen_easy.wave27_easyapi import ram_vs_main
    legs = {}
    for bytecode in ("precompiled", "cold"):
        report = ram_vs_main(runs=5, bytecode=bytecode)
        legs[f"scene_build_{bytecode}"] = report
        if report["ok"]:
            print(f"scene-build {bytecode} RAM fork "
                  f"{report['fork']['median_peak_mb']} vs upstream "
                  f"{report['upstream_main']['median_peak_mb']} MiB "
                  f"ratio {report['fork_over_main_median']} "
                  f"claimed={report['below_main_claimed']}")
    legs["render_640x360"] = render_ram_leg(runs=3)
    return legs


def main():
    ensure_display()
    PROOF.mkdir(exist_ok=True)
    report = {
        "wave": 30,
        "rows": "AREA20 pixel identical check + ram vs main compare "
                "(wave29 adjudication REJECTs)",
        "load_average_at_start": [round(v, 2) for v in os.getloadavg()],
        "pixel_identical_check": pixel_leg(),
        "ram_vs_main": ram_leg(),
    }
    ram = report["ram_vs_main"]
    report["verdict"] = {
        "pixel_identical_check": "REJECT (honest): not "
                                 "pixel-identical vs upstream, "
                                 "root-caused above; check itself "
                                 "sound and now tied to real "
                                 "upstream renders by named test",
        "ram_vs_main_compare": "API fixed to truly compare fork vs "
                               "upstream main, same scene/method, "
                               "named test; numbers per leg in "
                               "ram_vs_main, claims scoped per leg "
                               "under strict criteria, RAM "
                               "reduction still last",
    }
    out = PROOF / "wave30_speed_ram.json"
    out.write_text(json.dumps(report, indent=2) + "\n")

    def ram_line(label, leg):
        if not leg.get("ok", True):
            return f"| {label} | FAILED: {leg.get('error')} |"
        return (f"| {label} | fork {leg['fork']['median_peak_mb']} "
                f"({leg['fork']['min_peak_mb']}-{leg['fork']['max_peak_mb']}) "
                f"| upstream {leg['upstream_main']['median_peak_mb']} "
                f"({leg['upstream_main']['min_peak_mb']}-"
                f"{leg['upstream_main']['max_peak_mb']}) "
                f"| {leg['fork_over_main_median']} "
                f"| {leg['below_main_claimed']} |")

    pix = report["pixel_identical_check"]
    lines = [
        "# Wave30 AREA20 speed/RAM (wave29 REJECTs)",
        "",
        "## Pixel identical check: REJECT (honest, root-caused)",
        "",
        "Fork renders are not pixel-identical to upstream Ashen main "
        "in any existing settings/shader mode. Causes: tonemap gamma "
        "polynomial (max 1 alone), grain-hash reassociation, shadow "
        "3x3 box PCF -> 2x2 bilinear PCF, sky polynomial. The check "
        "is sound (both sides self-deterministic) and now tied to "
        "real upstream renders by "
        "`test_wave30_speed_ram.TestPixelIdenticalWave30`.",
        "",
        "| case | max diff | differing px | % |",
        "|---|---|---|---|",
    ]
    for name, row in {**pix["cases"],
                      **pix["ablation_640x360_samples1_shadow1024"]}.items():
        lines.append(f"| {name} | {row['max_channel_diff']:.0f} | "
                     f"{row['pixels_differing']}/{row['pixels_total']} "
                     f"| {row['pct_differing']} |")
    lines += [
        "",
        "Contact sheet: `wave30_speed_ram_contact.png` "
        "(upstream / fork / |diff| x8).",
        "",
        "## RAM vs main compare: API fixed, measurement only",
        "",
        "Fork Ashen Core vs upstream Ashen main (git archive HEAD), "
        "identical scene + child code, fresh subprocesses ABBA, "
        "peak VmHWM MiB. Below-main claimed only if ratio<=0.98 "
        "and fork max < upstream min, scoped per leg. RAM "
        "reduction is last; no general below-main claim.",
        "",
        "| leg | fork median (min-max) | upstream median (min-max) "
        "| ratio | below claimed |",
        "|---|---|---|---|---|",
        ram_line("scene-build precompiled",
                 ram["scene_build_precompiled"]),
        ram_line("scene-build cold bytecode", ram["scene_build_cold"]),
        ram_line("render 640x360 samples1", ram["render_640x360"]),
        "",
        "Named test: `test_wave30_speed_ram."
        "TestRamVsMainWave30.test_ram_vs_main_fork_vs_upstream_same_scene`.",
        "",
    ]
    (PROOF / "wave30_speed_ram.md").write_text("\n".join(lines))
    print("JSON:", out)
    print("MD:", PROOF / "wave30_speed_ram.md")
    ok = (ram["scene_build_precompiled"].get("ok")
          and ram["scene_build_cold"].get("ok")
          and not pix["cases"][
              "builtin_colonnade_640x360_samples1_shadow1024"]
          ["identical"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
