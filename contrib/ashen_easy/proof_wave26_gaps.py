"""Wave26 GAPS proof: object animation, video pipeline, formats verify,
RAM profiling (measure only -- reduction LAST per Heitik), A14-2 beauty
hero improvement attempt (side-by-side, EYE verdict only, no self-flip).

Light legs run any time; the heavy 1080p hero leg refuses to start
before 08:50 IST (BistroClips slot guard from the wave26 brief).
Run light:  python3 contrib/ashen_easy/proof_wave26_gaps.py
Run hero:   xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src:$HOME/workspace/.w26gaps/pylibs" \
              python3 contrib/ashen_easy/proof_wave26_gaps.py --hero
Outputs: proof/wave26_gaps.json (+ hero PNGs with --hero).
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))
PROOF = HERE / "proof"
IST = timezone(timedelta(hours=5, minutes=30))
# Wave26 hero camera: low, close, offset like upstream original.jpg
# (wave24 was frontal/far/washed). Chosen from 640x360 previews.
HERO_CAM_POS = (-6.0, -16.0, 3.2)
HERO_CAM_LOOK = (0.5, 4.0, 5.6)
HERO_FOV = 44


def anim_leg():
    from ashen_easy.object_animation import ObjectAnimation
    a = ObjectAnimation("Hero", rotation_mode="quaternion")
    a.key_location(0, (0, 0, 0)).key_location(2, (4, 0, 1))
    a.key_delta_location(0, (0, 0, 0.5))
    a.key_rotation_quaternion(0, (1, 0, 0, 0))
    a.key_rotation_quaternion(2, (math.cos(math.pi / 4), 0, 0,
                                  math.sin(math.pi / 4)))
    a.key_hide_render(1.5, True)
    a.key_custom("charge", 0, 0, easing="ease_in")
    a.key_custom("charge", 2, 10)
    s = a.sample(1.0)
    rt = ObjectAnimation.from_dict(
        json.loads(json.dumps(a.to_dict()))).sample(1.0)
    checks = {
        "delta_composed_location": s["location"] == (2.0, 0.0, 1.0),
        "quaternion_slerp_45deg":
            abs(s["rotation_euler"][2] - 45.0) < 1e-5,
        "hide_stepped": (not a.sample(1.49)["hide_render"]
                         and a.sample(1.5)["hide_render"]),
        "custom_eased_below_linear": s["custom"]["charge"] < 5.0,
        "serialization_exact": rt == s,
        "matrix_basis_translation":
            a.matrix_basis(1.0)[0][3] == 2.0,
    }
    return {"checks": checks, "sample_t1": {
        k: s[k] for k in ("location", "rotation_euler", "scale",
                          "hide_render", "custom")},
        "gaps_closed": ["delta transforms", "quaternion slerp",
                        "axis-angle", "hide_render/viewport keying",
                        "custom property keying", "matrix_basis/world",
                        "serialization round-trip"],
        "still_no": ["Euler orders other than XYZ",
                     "constraint-stack evaluation in this module",
                     "shape-key / material-node keying"]}


def video_leg(tmp):
    from ashen_easy.timeline import Timeline
    from ashen_easy.video_render import (VideoRenderError,
                                         render_timeline_video)
    tl = Timeline(fps=10, width=160, height=90).color(
        "#ff0000", seconds=0.5, scale=0.5)
    prores = render_timeline_video(
        tl, tmp / "alpha.mov", codec="prores",
        transparent_background=True, metadata={"title": "Wave26 Alpha"})
    vp9 = render_timeline_video(tl, tmp / "alpha.webm", codec="vp9",
                                transparent_background=True)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(tmp / "alpha.mov"), "-frames:v", "1",
                    str(tmp / "alpha.png")], check=True)
    from PIL import Image
    im = Image.open(tmp / "alpha.png").convert("RGBA")
    meta = render_timeline_video(
        Timeline(fps=10, width=160, height=90).color("#204060",
                                                     seconds=0.5),
        tmp / "meta.mp4", metadata={"title": "Wave26 Hero"})
    h264_alpha_raises = False
    try:
        render_timeline_video(tl, tmp / "x.mp4",
                              transparent_background=True)
    except VideoRenderError:
        h264_alpha_raises = True
    checks = {
        "prores4444_alpha": prores["has_alpha"],
        "prores_corner_alpha_0": im.getpixel((2, 2))[3] == 0,
        "prores_center_alpha_255": im.getpixel((80, 45))[3] == 255,
        "vp9_alpha_mode": vp9["has_alpha"],
        "metadata_title": meta["metadata"].get("title") == "Wave26 Hero",
        "bt709_tagged": meta["color_space"] == "bt709",
        "h264_alpha_raises_honest": h264_alpha_raises,
    }
    return {"checks": checks,
            "prores_pix_fmt": prores["pix_fmt"],
            "gaps_closed": ["alpha/transparent background (was silently "
                            "flattened)", "container metadata",
                            "BT.709 colour tags", "audio_bitrate",
                            "preset validation"],
            "still_no": ["alpha + text strip (drawtext kills alpha)",
                         "subtitle burn-in/mux in video_render",
                         "two-pass / target-filesize encode",
                         "HDR10 metadata"]}


def formats_leg(tmp):
    import importlib.util as u
    from ashen_easy import formats as F
    cube = ("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\n"
            "v 1 1 1\nv 0 1 1\nf 1 2 3 4\nf 5 8 7 6\nf 1 5 6 2\n"
            "f 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n")
    src = tmp / "cube.obj"
    src.write_text(cube)
    model = F.load_model(src)
    roundtrips = {}
    for name in ("cube.fbx", "cube.usda", "cube.usdz"):
        F.save_model(model, tmp / name)
        back = F.load_model(tmp / name)
        roundtrips[name] = [len(back.vertices), len(back.faces)]
    from ashen_easy.fbx_io import read_fbx, write_fbx
    write_fbx(read_fbx(tmp / "cube.fbx"), tmp / "cube_ascii.fbx",
              ascii=True)
    status = {}
    for ext, blob in (("blend", b"BLENDER-v405" + b"\0" * 512),
                      ("usdc", b"PXR-USDC" + b"\0" * 64)):
        info = F.format_info(ext)
        p = tmp / f"x.{ext}"
        p.write_bytes(blob)
        err = None
        try:
            F.load_model(p)
        except Exception as e:  # noqa: BLE001 - recording honesty
            err = f"{type(e).__name__}: {str(e)[:160]}"
        status[ext] = {"status": info.status, "library": info.library,
                       "can_export": info.can_export,
                       "detect": F.detect_format(p), "load_error": err}
    checks = {
        "fbx_usda_usdz_roundtrip_8v_12f":
            all(v == [8, 12] for v in roundtrips.values()),
        "fbx_ascii_roundtrip":
            len(read_fbx(tmp / "cube_ascii.fbx")["vertices"]) == 8,
        "blend_external_no_export":
            status["blend"]["status"] == "external"
            and not status["blend"]["can_export"],
        "usdc_external_no_export":
            status["usdc"]["status"] == "external"
            and not status["usdc"]["can_export"],
    }
    return {"checks": checks, "roundtrips": roundtrips, "status": status,
            "env_libraries": {m: bool(u.find_spec(m)) for m in
                              ("pxr", "pyassimp", "trimesh")},
            "formats_worker_proof": _formats_worker_status(),
            "verdict": "FBX native binary+ASCII YES; Blend/USDC import "
                       "external-only (assimp/pxr absent in this env, "
                       "present in formats worker proof), export NO"}


def _formats_worker_status():
    """Cross-check proof/wave26_formats.json (formats worker): real
    external Blend/USDC/FBX files through assimp/pxr."""
    path = PROOF / "wave26_formats.json"
    if not path.exists():
        return {"present": False}
    d = json.loads(path.read_text())
    checks = d.get("checks", {})
    assimp = checks.get("assimp", {})
    return {"present": True,
            "libraries": d.get("libraries"),
            "blend_suzanne_verts":
                assimp.get("suzanne_blend", {}).get("verts"),
            "fbx_spider_verts": assimp.get("spider", {}).get("verts"),
            "usdc_elephant_verts":
                checks.get("pxr_usdc", {}).get("verts"),
            "candidate_flips_breadth":
                d.get("candidate_flips_breadth")}


def _ram_child(code, env_extra=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(HERE.parent), str(HERE.parents[1] / "Ashen Core" / "src"),
         str(Path.home() / "workspace/.w26gaps/pylibs")])
    env.update(env_extra or {})
    # VmHWM (mm hiwater) resets on exec; ru_maxrss does NOT (it is
    # kept in signal_struct), so it would report the parent's peak.
    wrapped = ("import json\n" + code +
               "\n_s=open('/proc/self/status').read()\n"
               "_h=[l for l in _s.splitlines() "
               "if l.startswith('VmHWM')][0]\n"
               "print(json.dumps({'peak_rss_mib': round("
               "int(_h.split()[1])/1024,1)}))\n")
    out = subprocess.run([sys.executable, "-c", wrapped], env=env,
                         capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        return {"error": out.stderr.strip()[-300:]}
    return json.loads(out.stdout.strip().splitlines()[-1])


def ram_leg():
    """Profiling ONLY (reduction last): peak RSS per workload."""
    legs = {
        "bare_python": "",
        "import_animation": "from ashen_easy import animation",
        "import_object_animation":
            "from ashen_easy import object_animation",
        "import_formats": "from ashen_easy import formats",
        "import_ashen_easy_package": "import ashen_easy",
        "import_animation_flat_no_package_init": (
            "import sys;sys.path.insert(0,"
            f"{str(HERE)!r});import animation"),
        "import_object_animation_flat": (
            "import sys;sys.path.insert(0,"
            f"{str(HERE)!r});import object_animation"),
        "import_ashen_core_main": "import ashen_core",
        "object_anim_bake_10k_frames": (
            "from ashen_easy.object_animation import ObjectAnimation\n"
            "a=ObjectAnimation('H',rotation_mode='quaternion')\n"
            "a.key_location(0,(0,0,0));a.key_location(100,(10,0,5))\n"
            "a.key_rotation_quaternion(100,(0.7,0,0,0.7))\n"
            "frames=a.bake_to_frames(fps=100)\nassert len(frames)>10000"),
        "formats_cube_fbx_roundtrip": (
            "from ashen_easy import formats as F\n"
            "import tempfile,pathlib\n"
            "d=pathlib.Path(tempfile.mkdtemp())\n"
            "(d/'c.obj').write_text('v 0 0 0\\nv 1 0 0\\nv 0 1 0\\n"
            "f 1 2 3\\n')\n"
            "m=F.load_model(d/'c.obj');F.save_model(m,d/'c.fbx')\n"
            "F.load_model(d/'c.fbx')"),
    }
    results = {}
    for name, code in legs.items():   # median of 3: one 69MiB outlier
        runs = [_ram_child(code) for _ in range(3)]  # seen under load
        peaks = sorted(r["peak_rss_mib"] for r in runs
                       if "peak_rss_mib" in r)
        results[name] = ({"peak_rss_mib": peaks[1], "runs_mib": peaks}
                         if len(peaks) == 3 else runs[0])
    base = results.get("bare_python", {}).get("peak_rss_mib")
    for r in results.values():
        if base and "peak_rss_mib" in r:
            r["over_bare_mib"] = round(r["peak_rss_mib"] - base, 1)
    return {"method": "child peak RSS (VmHWM), median of 3 processes per leg",
            "results": results,
            "finding": "package __init__ (golden path) costs most of "
                       "the import RSS; flat submodule import avoids it",
            "note": "measure only; no RAM optimization this wave "
                    "(reduction LAST per Heitik)"}


def _stats(img):
    import numpy as np
    f = img.astype(float)
    grey = f.mean(axis=2)
    return {"mean_rgb": [round(float(f[..., i].mean()), 1)
                         for i in range(3)],
            "saturation": round(float((f.max(axis=2)
                                       - f.min(axis=2)).mean()), 2),
            "black_frac": round(float((grey < 8).mean()), 4),
            "lum_p5_p50_p95": [round(float(x), 1) for x in
                               np.percentile(grey, [5, 50, 95])]}


def hero_leg():
    now = datetime.now(IST)
    gate = now.replace(hour=8, minute=50, second=0, microsecond=0)
    if now < gate:
        raise SystemExit(f"hero leg gated until 08:50 IST (now "
                         f"{now:%H:%M:%S} IST) -- light legs only")
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(HERE))
    import proof_wave21_a14_beauty as w21
    from ashen_core import Camera, Renderer
    scene, _cam, info = w21.build_scene(detail=True, external=True)
    mute = {"#d99a35": "#b08d4f", "#b57e24": "#9a7c46",
            "#177e8a": "#4d7d82", "#0d4a55": "#33555c",
            "#146b78": "#4a6d70", "#3d8b96": "#6d8f8f"}
    leaf = {"#3a6e4a", "#4a7f58", "#2f5f42", "#5c8f66", "#5a4632"}
    kept = []
    for o in scene.objects:
        c = getattr(o.material, "color", None)
        if c in leaf:
            continue
        if c in mute:
            from dataclasses import replace
            o.material = replace(o.material, color=mute[c])
        kept.append(o)
    scene.objects = kept
    # Wave26 vs wave24: restore contrast (ambient .44->.32, sun up,
    # fog down, deeper zenith) -- wave24 read washed/flat.
    scene.fog = 0.0015
    scene.ambient = 0.28
    scene.horizon = (0.92, 0.78, 0.60)
    scene.zenith = (0.25, 0.42, 0.58)
    from dataclasses import replace as _rep
    scene.sun = _rep(scene.sun, power=2.6)
    cam = Camera.look_at(HERO_CAM_POS, HERO_CAM_LOOK, fov=HERO_FOV)
    t0 = time.time()
    r = Renderer(1920, 1080, 2048, samples=4)
    raw = r.render(scene, cam)
    hero_s = time.time() - t0
    r.close()
    f = raw.astype(float) / 255
    grey = f.mean(axis=2, keepdims=True)
    f = grey + (f - grey) * 0.85                      # gentler desat
    f = np.clip((f - 0.5) * 1.08 + 0.5, 0, 1)        # mild S contrast
    f = np.clip(f * np.array([1.04, 1.0, 0.93]), 0, 1)
    hero = (f * 255).astype(np.uint8)
    Image.fromarray(hero).save(PROOF / "wave26_gaps_a14_hero_1080p.png")
    Image.fromarray(raw).save(PROOF / "wave26_gaps_a14_raw_1080p.png")
    orig = np.asarray(Image.open(
        HERE.parents[1] / "Ashen Core" / "pictures" / "original.jpg"
        ).convert("RGB").resize((960, 540)))
    mine = np.asarray(Image.fromarray(hero).resize((960, 540)))
    w24 = np.asarray(Image.open(
        PROOF / "wave24_a14_beauty_1080p.png").convert("RGB")
        .resize((960, 540)))
    sheet = Image.new("RGB", (960, 540 * 3 + 84), (10, 10, 12))
    dr = ImageDraw.Draw(sheet)
    for i, (label, panel) in enumerate((
            ("UPSTREAM original.jpg", orig),
            ("WAVE24 muted beauty (frontal/washed)", w24),
            ("WAVE26 gaps beauty attempt 1920x1080 "
             "(low close offset cam, contrast restored)", mine))):
        y = i * (540 + 28)
        dr.text((12, y + 8), label, fill=(255, 255, 255))
        sheet.paste(Image.fromarray(panel), (0, y + 28))
    sheet.save(PROOF / "wave26_gaps_a14_vs_original.png")
    import resource
    checks = {"hero_1920x1080": hero.shape == (1080, 1920, 3),
              "not_black": _stats(hero)["black_frac"] < 0.01,
              "contrast_p95_p5_over_wave24":
                  (_stats(hero)["lum_p5_p50_p95"][2]
                   - _stats(hero)["lum_p5_p50_p95"][0])
                  > (_stats(w24)["lum_p5_p50_p95"][2]
                     - _stats(w24)["lum_p5_p50_p95"][0])}
    return {"candidate": ["A14-2 EYE ONLY - no flip claimed"],
            "camera": {"pos": HERO_CAM_POS, "look": HERO_CAM_LOOK,
                       "fov": HERO_FOV},
            "hero": _stats(hero), "original": _stats(orig),
            "wave24": _stats(w24), "hero_s": round(hero_s, 2),
            "peak_rss_mib": round(int([l for l in
                open("/proc/self/status").read().splitlines()
                if l.startswith("VmHWM")][0].split()[1]) / 1024, 1),
            "scene_counts": info["counts"], "checks": checks,
            "limits": ["beauty by eye; metrics supporting only",
                       "same wave21 geometry; camera/palette/grade "
                       "changed, trees removed"]}


def main():
    hero = "--hero" in sys.argv
    out_path = PROOF / "wave26_gaps.json"
    data = {}
    if hero and out_path.exists():
        data = json.loads(out_path.read_text())
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        if not hero:
            data = {"wave": "wave26_gaps",
                    "started_ist": datetime.now(IST).isoformat(),
                    "object_animation": anim_leg(),
                    "video": video_leg(tmp),
                    "formats_verify": formats_leg(tmp),
                    "ram_profile_only": ram_leg()}
        else:
            data["a14_2_beauty_attempt"] = hero_leg()
    data["finished_ist"] = datetime.now(IST).isoformat()
    legs = [v for v in data.values() if isinstance(v, dict)]
    data["all_checks_pass"] = all(
        all(v["checks"].values()) for v in legs if "checks" in v)
    out_path.write_text(json.dumps(data, indent=1, default=str))
    print(json.dumps({k: (v.get("checks") if isinstance(v, dict)
                          else v) for k, v in data.items()}, indent=1,
                     default=str))
    print("all_checks_pass:", data["all_checks_pass"], "->", out_path)


if __name__ == "__main__":
    main()
