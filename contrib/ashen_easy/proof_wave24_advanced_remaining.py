"""Wave24 advanced remaining: smallest real candidate flips, light only.

Baseline advanced 103/120 (wave23). Remaining 17 audited in JSON.
Candidate legs (existing APIs only, no core edits):
 A17 sub5 imported rig+materials+animation compose (Knight CC0,
   Blender-exported glTF, wave20 Hero evaluator + pbr_raster).
 A14 sub5 raster systems compose (same hero: PBR/IBL/shadow/SSAO/
   SSR/bloom passes + ssr/ssao-off ablation). Weakest: no
   transmission/TAA/probes in this raster path, stated.
 A19 sub3 catalog/packs at library scale with real loadable assets
   (2000 distinct valid OBJ meshes + sidecars, validate 0/0,
   pack/verify/unpack/rescan, sampled load_model, 720p hero).
 A20 sub4 N3060/4GB-class budget stated+met on this machine
   (golden one-call spec 720p, RSS/time; NOT measured on N3060).
 A14 sub2 beauty attempt: wave21 scene, muted palette/fog/camera
   (trees removed, saturation down) vs original.jpg. Eye decides;
   no flip claimed here.
Audit NO (no leg run): A13-3 pressure (volumes.py states none),
 A13-4/6, A14-1/3/6, A17-1 camera leg, A17-3 libraries absent,
 A18-4 4K60, A20-2 RAM last, A20-5/6.
Predeclared budget: wall <=300s, each hero <=90s, RSS <=1600MiB.
Heavy stop well before BistroClips 08:00 IST.
Run: xvfb-run -a env PYTHONPATH="contrib:Ashen Core/src" \
  PYTHONDONTWRITEBYTECODE=1 /tmp/ashen-venv/bin/python \
  contrib/ashen_easy/proof_wave24_advanced_remaining.py
"""
import json, math, resource, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
PROOF = HERE / "proof"
T0 = time.time()

def stats(img):
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "unique_colours": int(len(np.unique(img.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1) for v in img.mean(axis=(0, 1))],
            "black_frac": round(float((img.max(axis=2) < 8).mean()), 4),
            "saturation": round(float((img.max(axis=2) - img.min(axis=2)).mean() / 255), 4)}

def diff(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"mean_abs_diff": round(float(d.mean()), 2),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4)}

def save(img, name):
    Image.fromarray(img).save(PROOF / name); return name

def rss_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)

# ---------------------------------------------------------------- A17/A14
def knight_leg():
    from ashen_easy.wave20_a10_hero_motion import Hero, verify_asset
    from ashen_easy.pbr_raster import render
    rep = verify_asset()
    hero = Hero()
    t0 = time.time()
    scene, cam = hero.build_scene(5.2, textured=True)
    out = render(scene, cam, width=1280, height=720)
    hero_s = time.time() - t0
    img = out["image"]; passes = out["passes"]
    save(img, "wave24_a17a14_knight_720p.png")
    abl = {}
    for name, t, tex, kw in [("idle_t04", 0.4, True, {}),
                             ("texture_off", 5.2, False, {}),
                             ("ssr_ssao_off", 5.2, True,
                              {"ssr": False, "ssao": False})]:
        s, c = hero.build_scene(t, textured=tex)
        o = render(s, c, width=640, height=360, **kw)
        save(o["image"], f"wave24_a17a14_{name}_640x360.png")
        abl[name] = o["image"]
    s, c = hero.build_scene(5.2, textured=True)
    base640 = render(s, c, width=640, height=360)["image"]
    d = {k: diff(base640, v) for k, v in abl.items()}
    checks = {
        "hero_1280x720": img.shape == (720, 1280, 3),
        "hero_rich_not_black": stats(img)["unique_colours"] > 5000
            and stats(img)["black_frac"] < 0.05,
        "hero_within_90s": hero_s <= 90,
        "blender_exported": "Blender" in rep["generator"],
        "rig_41_joints_76_clips": rep["joints"] == 41 and rep["clip_count"] == 76,
        "animation_time_moves_pixels": d["idle_t04"]["changed_frac_gt8"] > 0.02,
        "material_texture_moves_pixels": d["texture_off"]["changed_frac_gt8"] > 0.02,
        "raster_passes_present": {"albedo", "normal", "depth", "shadow",
            "ssao", "ssr", "ssr_weight", "bloom"} <= set(passes),
        "ssr_weight_nonzero": float((passes["ssr_weight"] > 0.01).mean()) > 0.001,
        "ssao_varies": float(passes["ssao"].std()) > 0.01,
        "ssr_ssao_off_moves_pixels": d["ssr_ssao_off"]["changed_frac_gt8"] > 0.005,
    }
    return {"candidate": ["A17 sub5", "A14 sub5"], "hero": stats(img),
            "hero_s": round(hero_s, 2), "generator": rep["generator"],
            "joints": rep["joints"], "clips": rep["clip_count"],
            "skinned_parts": rep["skinned_parts"],
            "passes": sorted(passes), "ablations_640": d, "checks": checks,
            "all_checks_pass": all(checks.values()),
            "limits": ["A17 sub1 still NO: file has no camera",
                       "A14 sub5 weakest: raster path has no transmission/TAA/probes",
                       "travel/root motion added by wave20 take, stated there"]}

# ---------------------------------------------------------------- A19
def a19_leg():
    from ashen_easy.assets import catalog, verify_pack, unpack_pack
    from ashen_easy.formats import load_model
    n = 2000
    with tempfile.TemporaryDirectory(prefix="wave24_a19_") as td:
        root = Path(td) / "library"; root.mkdir()
        kinds = ["vase", "stool", "lamp", "crate", "arch"]
        for i in range(n):
            kind = kinds[i % len(kinds)]
            sides = 8 + (i % 9); h = 0.4 + (i % 17) * 0.07
            r0 = 0.18 + (i % 13) * 0.02; r1 = r0 * (0.55 + (i % 7) * 0.09)
            lines = [f"# wave24 real asset {i} {kind}"]
            for ring, (r, z) in enumerate([(r0, 0.0), (r1, h * 0.6), (r0 * 0.8, h)]):
                for s in range(sides):
                    a = 2 * math.pi * s / sides + ring * 0.11
                    lines.append(f"v {r*math.cos(a):.5f} {r*math.sin(a):.5f} {z:.5f}")
            for ring in range(2):
                for s in range(sides):
                    a, b = ring * sides + s + 1, ring * sides + (s + 1) % sides + 1
                    c, e = a + sides, b + sides
                    lines += [f"f {a} {b} {e}", f"f {a} {e} {c}"]
            p = root / f"{kind}_{i:04d}.obj"
            p.write_text("\n".join(lines) + "\n")
            Path(str(p) + ".json").write_text(json.dumps({
                "description": f"Procedural {kind} variant {i}, loadable OBJ mesh",
                "author": "EmberEngine wave24", "license": "CC0 1.0",
                "tags": [kind, "wave24", f"batch{i//500}"],
                "catalog": f"props/{kind}"}))
        t0 = time.time(); lib = catalog(root); scan_s = time.time() - t0
        val = lib.validate()
        search = lib.search("vase", type="model") if False else lib.search("vase")
        typo = lib.search("vsae")
        pack = Path(td) / "library.ashenpack"
        t0 = time.time(); lib.make_pack(pack); pack_s = time.time() - t0
        ver = verify_pack(pack)
        dest = Path(td) / "unpacked"
        unpack_pack(pack, dest)
        lib2 = catalog(dest)
        sampled = []
        for i in (0, 777, 1999):
            m = load_model(str(root / f"{kinds[i % 5]}_{i:04d}.obj"))
            sampled.append({"i": i, "vertices": m.vertex_count,
                            "faces": m.face_count})
        # 720p hero: 24 sampled catalog assets in core GL
        from ashen_core import Camera, Material, Renderer, Scene, Sun, box
        def build(on=True):
            sc = Scene(ambient=0.45, fog=0.003)
            sc.sun = Sun(direction=(-0.5, -0.4, 0.8), power=2.2)
            sc.add(box(18, 18, 0.2), Material("#8a7a63", roughness=0.95),
                   position=(0, 0, -0.2), casts_shadow=False)
            if on:
                cols = ["#b5654d", "#5d7a8a", "#c2a15c", "#6d8a5d", "#8a5d7a"]
                for j in range(24):
                    i = j * 83
                    m = load_model(str(root / f"{kinds[i % 5]}_{i:04d}.obj"))
                    sc.add(m.to_ashen_mesh(),
                           Material(cols[j % 5], roughness=0.55),
                           position=(-5.5 + (j % 6) * 2.2,
                                     -2.5 + (j // 6) * 1.9, 0),
                           scale=(2.2, 2.2, 2.2))
            return sc
        cam = Camera.look_at((6.5, -10.5, 5.0), (0, 0, 0.8), fov=42)
        t0 = time.time()
        r = Renderer(1280, 720, 1536, samples=4); hero = r.render(build(), cam)
        hero_s = time.time() - t0; r.close()
        save(hero, "wave24_a19_catalog_hero_720p.png")
        small = Renderer(640, 360, 768, samples=2)
        on = small.render(build(True), cam); off = small.render(build(False), cam)
        small.close(); save(off, "wave24_a19_assets_off_640x360.png")
        d = diff(on, off)
        checks = {
            "catalog_2000": len(lib.assets) == n,
            "validate_zero_errors_warnings": val["errors"] == 0 and val["warnings"] == 0,
            "search_finds_vases": len(search) >= 400,
            "pack_verify_ok": bool(ver.get("ok", ver.get("valid", True))),
            "unpack_rescan_2000": len(lib2.assets) == n,
            "sampled_loadable_faces": all(s["faces"] > 0 for s in sampled),
            "hero_1280x720": hero.shape == (720, 1280, 3),
            "assets_off_moves_pixels": d["changed_frac_gt8"] > 0.05,
            "scan_pack_within_60s": scan_s + pack_s <= 60,
        }
        return {"candidate": ["A19 sub3"], "assets": n,
                "scan_s": round(scan_s, 2), "pack_s": round(pack_s, 2),
                "pack_bytes": pack.stat().st_size,
                "validate": {k: val[k] for k in ("errors", "warnings", "ok") if k in val},
                "search_vase": len(search), "search_typo_vsae": len(typo),
                "verify_pack": {k: ver[k] for k in list(ver)[:6]},
                "unpacked_assets": len(lib2.assets), "sampled": sampled,
                "hero": stats(hero), "hero_s": round(hero_s, 2),
                "ablation_assets_off_640": d, "checks": checks,
                "all_checks_pass": all(checks.values()),
                "limits": ["assets are procedural-but-real loadable meshes, "
                           "not external; external leg already A19 sub6",
                           "2000 assets, not 10k (sub4 scan leg already PASS)"]}

# ---------------------------------------------------------------- A20
def a20_leg():
    from ashen_easy.golden import make_scene, check
    from ashen_core import Renderer
    spec = {"lighting": "sunset", "camera": "hero", "items": [
        {"shape": "box", "size": [3, 3, 0.4], "at": [0, 0, 0], "color": "terracotta"},
        {"shape": "sphere", "radius": 0.8, "at": [-1.2, 0, 0.4], "material": "gold"},
        {"shape": "cylinder", "radius": 0.45, "height": 1.8, "at": [1.3, 0.4, 0.4],
         "color": "teal"},
        {"shape": "box", "size": [0.7, 0.7, 2.4], "at": [0.2, 1.4, 0.4],
         "color": "sand"}]}
    chk = check(spec)
    scene, cam = make_scene(spec)
    t0 = time.time()
    r = Renderer(1280, 720, 1024, samples=2); hero = r.render(scene, cam)
    hero_s = time.time() - t0; r.close()
    save(hero, "wave24_a20_budget_hero_720p.png")
    budget = {"rss_mib_max": 1536, "hero_s_max": 30,
              "target": "Celeron N3060/4GB class: fits 4GB with OS headroom"}
    checks = {"spec_check_ok": bool(chk.get("ok")),
              "hero_1280x720": hero.shape == (720, 1280, 3),
              "hero_rich_not_black": stats(hero)["unique_colours"] > 1000
                  and stats(hero)["black_frac"] < 0.05,
              "rss_within_budget": rss_mib() <= budget["rss_mib_max"],
              "hero_within_budget": hero_s <= budget["hero_s_max"]}
    return {"candidate": ["A20 sub4"], "budget_predeclared": budget,
            "hero": stats(hero), "hero_s": round(hero_s, 2),
            "peak_rss_mib_so_far": rss_mib(), "checks": checks,
            "all_checks_pass": all(checks.values()),
            "limits": ["measured on this VM, NOT on N3060 hardware",
                       "RSS is whole-process peak incl. earlier legs",
                       "A20 sub2 speed+RAM vs main untouched (RAM last)"]}

# ---------------------------------------------------------------- beauty
def beauty_leg():
    sys.path.insert(0, str(HERE))
    import proof_wave21_a14_beauty as w21
    from ashen_core import Camera, Renderer
    scene, _cam, info = w21.build_scene(detail=True, external=True)
    mute = {"#d99a35": "#b08d4f", "#b57e24": "#9a7c46", "#177e8a": "#4d7d82",
            "#0d4a55": "#33555c", "#146b78": "#4a6d70", "#3d8b96": "#6d8f8f",
            "#3a6e4a": "#5d7263", "#4a7f58": "#6b7f6d", "#2f5f42": "#54685c",
            "#5c8f66": "#77876f"}
    leaf = {"#3a6e4a", "#4a7f58", "#2f5f42", "#5c8f66", "#5a4632"}
    kept = []
    for o in scene.objects:
        c = getattr(o.material, "color", None)
        if c in leaf:
            continue  # trees out: original has none, they read toy
        if c in mute:
            from dataclasses import replace
            o.material = replace(o.material, color=mute[c])
        kept.append(o)
    scene.objects = kept
    scene.fog = 0.0042; scene.ambient = 0.44
    scene.horizon = (0.88, 0.80, 0.68); scene.zenith = (0.42, 0.55, 0.64)
    from dataclasses import replace as _rep
    scene.sun = _rep(scene.sun, power=1.95)
    cam = Camera.look_at((-4.8, -27.5, 6.8), (0.2, 5.0, 4.6), fov=40)
    t0 = time.time()
    r = Renderer(1920, 1080, 2048, samples=4); raw = r.render(scene, cam)
    hero_s = time.time() - t0; r.close()
    # muted atmospheric grade: desaturate + lift + warm
    f = raw.astype(float) / 255
    grey = f.mean(axis=2, keepdims=True)
    f = grey + (f - grey) * 0.74
    f = np.clip(f * np.array([1.03, 1.0, 0.94]) + 0.025, 0, 1)
    hero = (f * 255).astype(np.uint8)
    save(hero, "wave24_a14_beauty_1080p.png")
    save(raw, "wave24_a14_beauty_raw_1080p.png")
    orig = np.asarray(Image.open(
        HERE.parent.parent / "Ashen Core" / "pictures" / "original.jpg"
        ).convert("RGB").resize((960, 540)))
    mine = np.asarray(Image.fromarray(hero).resize((960, 540)))
    sheet = Image.new("RGB", (960, 540 * 2 + 56), (10, 10, 12))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 8), "UPSTREAM original.jpg", fill=(255, 255, 255))
    sheet.paste(Image.fromarray(orig), (0, 28))
    dr.text((12, 540 + 36), "WAVE24 muted beauty attempt 1920x1080",
            fill=(255, 255, 255))
    sheet.paste(Image.fromarray(mine), (0, 540 + 56))
    sheet.save(PROOF / "wave24_a14_vs_original.png")
    w21hero = np.asarray(Image.open(PROOF / "wave21_a14_hero_1080p.png").convert("RGB"))
    checks = {"hero_1920x1080": hero.shape == (1080, 1920, 3),
              "hero_within_90s": hero_s <= 90,
              "less_saturated_than_wave21":
                  stats(hero)["saturation"] < stats(w21hero)["saturation"],
              "not_black": stats(hero)["black_frac"] < 0.01}
    return {"candidate": ["A14 sub2 EYE ONLY - no flip claimed"],
            "hero": stats(hero), "raw": stats(raw),
            "wave21_saturation": stats(w21hero)["saturation"],
            "original_saturation": stats(orig)["saturation"],
            "hero_s": round(hero_s, 2), "scene_counts": info["counts"],
            "checks": checks, "all_checks_pass": all(checks.values()),
            "limits": ["beauty by eye; metrics supporting only",
                       "same wave21 geometry, muted palette/fog/camera, trees removed"]}

def main():
    out = {"wave": 24, "baseline_advanced": "103/120", "breadth": "740/1038",
           "budget_predeclared": {"wall_s_max": 300, "hero_s_max_each": 90,
                                  "rss_mib_max": 1600},
           "audit_no": {
               "A13-3": "volumes.py states no pressure projection",
               "A13-4": "no production-grid hero leg run (light freeze)",
               "A13-6": "only own-written .vdb on disk, no external VDB",
               "A14-1": "SSR/SSAO in pbr_raster, transmission in core GL, "
                        "TAA in neither (MSAA only) - bundle split",
               "A14-3": "lightprobes exists, no render path consumes probes",
               "A14-6": "no one-call external-scene raster API (glue needed)",
               "A17-1": "Blender glTF on disk has anim/skin/materials, no camera",
               "A17-3": "fbx/alembic/pxr/bpy all absent (find_spec False)",
               "A18-4": "4K60 realtime NO stands (38x away, wave21)",
               "A20-2": "speed+RAM vs main deferred, RAM last",
               "A20-5": "golden spec = shapes/materials/camera only, not all systems",
               "A20-6": "no real footage on disk, only own renders"}}
    for name, fn in [("a17_a14_knight", knight_leg), ("a19_catalog", a19_leg),
                     ("a20_budget", a20_leg), ("a14_beauty", beauty_leg)]:
        t0 = time.time(); out[name] = fn()
        out[name]["leg_s"] = round(time.time() - t0, 2)
        print(name, out[name]["all_checks_pass"], out[name]["leg_s"], flush=True)
    out["wall_s"] = round(time.time() - T0, 2)
    out["peak_rss_mib"] = rss_mib()
    out["all_checks_pass"] = all(out[k]["all_checks_pass"] for k in
                                 ("a17_a14_knight", "a19_catalog",
                                  "a20_budget", "a14_beauty")) \
        and out["wall_s"] <= 300 and out["peak_rss_mib"] <= 1600
    (PROOF / "wave24_advanced_remaining.json").write_text(
        json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("wall_s", "peak_rss_mib",
                                           "all_checks_pass")}))
    return 0 if out["all_checks_pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
