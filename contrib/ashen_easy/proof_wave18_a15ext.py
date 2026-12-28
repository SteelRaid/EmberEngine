"""Wave18 A15 sub6: external CC0 texture/model hero pathtrace proof.

Wave17 proved an external HDRI only (geometry/materials local, stated
as its limit). This closes that gap with truly external assets, all
Poly Haven CC0 1.0, downloaded 2026-12-28, full record + hashes in
proof/wave18_a15ext_LICENSE.md:

  * MODEL   Ceramic Vase 01 by James Ray Cock -- glTF 1K bundle
    (.gltf + .bin + diffuse/normal/rough/arm JPGs). Loaded with
    formats.load_model(), Y-up glTF rotated to Ashen Z-up, scaled x4
    (0.40 m -> 1.60 m hero), pathtraced as a TriangleMesh with its
    own per-vertex normals/UVs and its own diffuse + normal_gl +
    roughness maps sampled through Material texture slots.
  * TEXTURE Brick Floor diffuse 1K by Rob Tuytel -- sampled as the
    floor plane albedo (world-space UV, uv_scale tiles/metre).

Local Ashen only: plinth box, chrome/copper spheres, sky + sun.
The packed ARM map is in the bundle for completeness, not sampled
(separate Rough map sampled instead; ceramic metallic = 0).
The on-disk .gltf differs from upstream only in 4 URI strings
(prefixed flat filenames); asserted by hash below + licence record.

Hero 1280x720 spp4 + denoise, CPU Python path (textured materials
render there by design; no GL claim). Ablations at 320x180 spp2,
same seed: (a) textures off -- same external model, plain grey
material + plain floor; (b) model removed -- brick floor remains.
Both must move pixels vs the same-size external base render.

PREDECLARED BUDGET (declared here before running, asserted below):
  hero 1280x720 spp4 wall           <= 1200 s
  total wall (hero + 3 ablations)   <= 1800 s
  peak RSS                          <= 1200 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
  python contrib/ashen_easy/proof_wave18_a15ext.py
"""
import hashlib
import json
import resource
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                       # contrib/
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_easy import pathtrace as pt
from ashen_easy.formats import load_model
from ashen_easy.textures import load_texture

OUT = HERE / "proof"
P = "wave18_a15ext_"
# filename -> (bytes, sha256 on disk) ; licence record has upstream
# URLs/MD5s/authors. .gltf hash is the URI-rewritten on-disk copy.
ASSETS = {
    P + "ceramic_vase_01_1k.gltf": (2735,  # upstream 2706, URI rewrite
        "c744a4c37c9a73e1dbf69d5c70e768995369861d24fb70e7160c60ad4a64c0e5"),
    P + "ceramic_vase_01.bin": (272656,
        "56ffadcafff3f56538d04b0b43c06c9704baeec2ac3ec286ef01c313c82906f0"),
    P + "ceramic_vase_01_diff_1k.jpg": (32351,
        "5f7d22178b74a59fe92aa0ccc958b897e2fb80df514eb28b97000097c0e71beb"),
    P + "ceramic_vase_01_nor_gl_1k.jpg": (36504,
        "c35b59d15e0f08db44b0bc8a5870bc65ae781819e5abf0447996d0faf05b7722"),
    P + "ceramic_vase_01_rough_1k.jpg": (54396,
        "2f6e631a389ef2c751e089ae033a5b8dc4d4c370afee3f0b4868cc3b8da49f6b"),
    P + "ceramic_vase_01_arm_1k.jpg": (74240,
        "121469880a7900513717685e9035dfc1b04613f85c778ab4e9dba98c1675d660"),
    P + "brick_floor_diff_1k.jpg": (469580,
        "9c783b294d5a3127d7c5f5e52df67bbd418aebc90ec05696da5aac2bba834058"),
}
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
IST = timezone(timedelta(hours=5, minutes=30))
CAMERA = pt.Camera(eye=(0, -3.9, 1.85), target=(0, 0, 0.85), fov_deg=40)
PLINTH_TOP = 0.18
SCALE = 4.0


def load_vase(textured=True):
    """External glTF -> Z-up TriangleMesh on the plinth."""
    model = load_model(str(OUT / (P + "ceramic_vase_01_1k.gltf")))
    # glTF Y-up -> Ashen Z-up: rotate +90 deg about X, (x,y,z)->(x,-z,y)
    verts = [(x * SCALE, -z * SCALE, y * SCALE)
             for x, y, z in model.vertices]
    lo_z = min(v[2] for v in verts)
    verts = [(x, y, z - lo_z + PLINTH_TOP) for x, y, z in verts]
    normals = [(x, -z, y) for x, y, z in model.normals]
    if textured:
        mat = pt.Material(
            "#ffffff", roughness=1.0, metallic=0.0, coat=0.35,
            coat_roughness=0.25,
            texture=load_texture(
                str(OUT / (P + "ceramic_vase_01_diff_1k.jpg")),
                role="albedo"),
            normal_texture=load_texture(
                str(OUT / (P + "ceramic_vase_01_nor_gl_1k.jpg")),
                role="normal"),
            roughness_texture=load_texture(
                str(OUT / (P + "ceramic_vase_01_rough_1k.jpg")),
                role="roughness"))
    else:
        mat = pt.Material("#9aa0a8", roughness=0.55, metallic=0.0)
    mesh = pt.TriangleMesh(verts, model.faces, material=mat,
                           normals=normals, uvs=model.uvs,
                           name="ceramic_vase_01 (external CC0)")
    return model, mesh


def build_scene(textured=True, with_model=True):
    _, vase = load_vase(textured=textured)
    floor_mat = pt.Material(
        "#ffffff" if textured else "#6b7078", roughness=0.92,
        texture=load_texture(str(OUT / (P + "brick_floor_diff_1k.jpg")),
                             role="albedo") if textured else None)
    return pt.Scene(
        spheres=[
            pt.Sphere((-1.35, -0.65, 0.42), 0.45,
                      pt.Material("#f2f4f6", roughness=0.06, metallic=1.0)),
            pt.Sphere((1.35, -0.65, 0.42), 0.45,
                      pt.Material("#c97a3e", roughness=0.28, metallic=0.95)),
        ],
        meshes=([vase] if with_model else []) + [
            pt.box_mesh((0, 0, PLINTH_TOP / 2), (1.5, 1.5, PLINTH_TOP),
                        pt.Material("#3c4148", roughness=0.8))],
        planes=[pt.Plane((0, 0, 0), (0, 0, 1), floor_mat, uv_scale=0.35)],
        sky_horizon=(0.82, 0.84, 0.86), sky_zenith=(0.22, 0.42, 0.68),
        sun_direction=(-0.45, -0.35, 1.0), sun_power=2.6,
        sun_angle_deg=0.0,  # no visible disc: disc glints firefly
        backend="python")


def tonemapped(img):
    v = np.maximum(np.asarray(img.pixels, dtype=np.float64), 0.0)
    mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)
    out = np.clip(np.round(255.0 * np.minimum(1.0, mapped) ** (1 / 2.2)),
                  0, 255).astype(np.uint8)
    return out.reshape(img.height, img.width, 3)


def frame_stats(arr):
    return {"size": [int(arr.shape[1]), int(arr.shape[0])],
            "unique_colours": int(len(np.unique(arr.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1)
                         for v in arr.reshape(-1, 3).mean(0)],
            "clipped_frac": round(float((arr.max(axis=2) >= 254).mean()), 4),
            "black_frac": round(float((arr.max(axis=2) <= 4).mean()), 4)}


def diff_stats(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"changed_px_gt8": int((d.max(axis=2) > 8).sum()),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4),
            "mean_abs_diff": round(float(d.mean()), 2)}


def peak_rss_mib():
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return round(max(mib, kids), 1)


def render(scene, width, height, spp):
    t0 = time.perf_counter()
    img = pt.render(scene, CAMERA, width=width, height=height, spp=spp,
                    max_depth=2, seed=18, workers=4, clamp=3.0,
                    backend="python", denoise_image=True)
    return img, time.perf_counter() - t0


def main():
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()
    for name, (nbytes, sha) in ASSETS.items():
        raw = (OUT / name).read_bytes()
        assert len(raw) == nbytes and \
            hashlib.sha256(raw).hexdigest() == sha, \
            f"external asset {name} does not match the licence record"
    model, vase = load_vase(textured=True)
    lo, hi = vase.bounds
    print(f"vase verts={len(model.vertices)} faces={len(model.faces)} "
          f"bounds lo={lo} hi={hi}", flush=True)

    hero_img, hero_s = render(build_scene(), 1280, 720, spp=4)
    Image.fromarray(tonemapped(hero_img)).save(
        OUT / (P + "hero_720p.png"))  # checkpoint
    print(f"hero done {hero_s:.1f}s", flush=True)
    small_img, small_s = render(build_scene(), 320, 180, spp=2)
    notex_img, notex_s = render(build_scene(textured=False), 320, 180, spp=2)
    nomodel_img, nomodel_s = render(build_scene(with_model=False),
                                    320, 180, spp=2)
    finished_ist = datetime.now(IST)

    hero, small = tonemapped(hero_img), tonemapped(small_img)
    notex, nomodel = tonemapped(notex_img), tonemapped(nomodel_img)
    Image.fromarray(hero).save(OUT / (P + "hero_720p.png"))
    Image.fromarray(notex).save(OUT / (P + "textures_off_320x180.png"))
    Image.fromarray(nomodel).save(OUT / (P + "model_removed_320x180.png"))
    panels = [("HERO 720p: EXTERNAL CC0 VASE + BRICK FLOOR", hero),
              ("TEXTURES OFF 320x180 (same external model)", notex),
              ("MODEL REMOVED 320x180 (brick floor stays)", nomodel),
              ("EXTERNAL BASE 320x180 (ablation base)", small)]
    sheet = Image.new("RGB", (1280, 2 * (360 + 30)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(panels):
        x0, y0 = (i % 2) * 640, (i // 2) * 390
        sheet.paste(Image.fromarray(arr).resize((640, 360)), (x0, y0))
        draw.text((x0 + 8, y0 + 364), label, font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / (P + "contact.png"))

    hero_stats = frame_stats(hero)
    d_notex = diff_stats(small, notex)
    d_nomodel = diff_stats(small, nomodel)
    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    checks = {
        "asset_hashes_match_licence_record": True,  # asserted above
        "model_counts_6590v_10296f": len(model.vertices) == 6590
            and len(model.faces) == 10296,
        "model_uvs_and_normals_carried": len(model.uvs) == 6590
            and len(model.normals) == 6590 and vase.uvs is not None,
        "hero_1280x720": hero.shape == (720, 1280, 3),
        "hero_backend_python_textured": hero_img.backend == "python",
        "hero_rich_not_black": hero_stats["unique_colours"] > 15000
            and hero_stats["black_frac"] < 0.05,
        "hero_not_blown_out": hero_stats["clipped_frac"] < 0.08,
        "textures_off_moves_pixels": d_notex["changed_frac_gt8"] > 0.25
            and d_notex["mean_abs_diff"] > 3.0,
        "model_removed_moves_pixels": d_nomodel["changed_frac_gt8"] > 0.05
            and d_nomodel["mean_abs_diff"] > 1.0,
        "hero_within_budget": hero_s <= 1200.0,
        "wall_within_budget": wall_s <= 1800.0,
        "peak_rss_within_budget": rss_mib <= 1200.0,
        "freeze_heavy_before_0800_ist": finished_ist.hour < 8,
    }
    report = {
        "wave": "wave18 A15 sub6 external CC0 texture/model hero",
        "external_assets": {
            "model": "Ceramic Vase 01 glTF 1K bundle, James Ray Cock, "
                     "Poly Haven, CC0 1.0",
            "texture": "Brick Floor diffuse 1K, Rob Tuytel, Poly Haven, "
                       "CC0 1.0",
            "licence": "CC0 1.0 (public domain, no attribution required)",
            "licence_url": "https://polyhaven.com/license",
            "licence_record": "proof/wave18_a15ext_LICENSE.md",
            "files": {k: {"bytes": v[0], "sha256": v[1]}
                      for k, v in ASSETS.items()},
            "downloaded": "2026-12-28 ~04:11 IST",
            "external": True, "procedural": False,
            "gltf_note": "on-disk .gltf differs from upstream only in "
                         "4 URI strings (prefixed flat filenames); "
                         "upstream hash in licence record",
            "arm_note": "packed ARM map in bundle, not sampled; "
                        "separate Rough map sampled, metallic=0",
        },
        "model_measured": {
            "vertices": len(model.vertices), "faces": len(model.faces),
            "normals": len(model.normals), "uvs": len(model.uvs),
            "hero_size_m_scaled_x4": [round(hi[i] - lo[i], 4) for i in range(3)],
            "scale": SCALE, "hero_height_m": round(hi[2] - lo[2], 3),
            "textures_sampled": ["ceramic_vase_01_diff_1k (albedo)",
                                 "ceramic_vase_01_nor_gl_1k (normal)",
                                 "ceramic_vase_01_rough_1k (roughness)",
                                 "brick_floor_diff_1k (floor albedo)"],
            "texture_dims": [1024, 1024],
        },
        "scene": "external CC0 vase (diffuse+normal+roughness maps) on "
                 "local plinth, external CC0 brick floor, local chrome/"
                 "copper spheres, sky + sun (disc off)",
        "budget_predeclared": {"hero_s_max": 1200.0, "wall_s_max": 1800.0,
                               "peak_rss_mib_max": 1200.0,
                               "freeze_heavy_before": "08:00 IST"},
        "measured": {"hero_s": round(hero_s, 1),
                     "ablation_s": {"base_320": round(small_s, 1),
                                    "textures_off": round(notex_s, 1),
                                    "model_removed": round(nomodel_s, 1)},
                     "wall_s": round(wall_s, 1), "peak_rss_mib": rss_mib,
                     "hero_rays": hero_img.rays,
                     "started_ist": started_ist.isoformat(timespec="seconds"),
                     "finished_ist":
                         finished_ist.isoformat(timespec="seconds")},
        "hero": hero_stats, "base_320": frame_stats(small),
        "textures_off_320": frame_stats(notex),
        "model_removed_320": frame_stats(nomodel),
        "diff_base_vs_textures_off": d_notex,
        "diff_base_vs_model_removed": d_nomodel,
        "honest_limits": [
            "1K maps (1024x1024): vase/floor texture softens at 720p "
            "close-up; external-asset truth is the point, not 4K detail",
            "CPU pathtrace spp4 hero / spp2 ablations + denoise: visible noise remains, not "
            "a clean high-spp reference; textured materials render on "
            "the Python path by design, no GL/Rust claim",
            "vase scaled x4 for hero framing (0.40 m native -> 1.60 m); "
            "geometry/UVs/normals otherwise untouched, Y-up->Z-up "
            "rotation only",
            "plinth, spheres, sky and sun are local Ashen; only the "
            "vase model+its maps and the brick floor texture are "
            "external"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / (P + "proof.json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert report["all_checks_pass"], checks


if __name__ == "__main__":
    main()
