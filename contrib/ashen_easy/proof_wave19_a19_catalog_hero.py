"""Wave19 A19: assets library on a real external CC0 catalog + hero.

Gap closed: the asset library was only ever proved on local fixtures
(wave10/catalogs). Here a truly external CC0 library (Poly Haven,
downloaded 2026-12-28, record in proof/wave19_a19_LICENSE.md) is
cataloged end to end and then DRIVES the render: every hero input path
(models, maps, marble floor, HDRI) is resolved through catalog
search/get, placements come from lib.instantiate() transforms, and
the pack/unpack round trip must yield a library whose glTF models
still load.

  * Brass Pot 01 (Rico Cilliers) + Wooden Stool 02 (Kuutti Siitonen),
    glTF 1K bundles (.gltf + .bin + diff/nor_gl/arm JPGs)
  * Marble 01 floor maps (Rob Tuytel), Autumn Field HDRI (Sergej
    Majboroda) -- all CC0 1.0, bytes unmodified.
  * Sidecar .json beside each asset is local catalog metadata
    (author/licence/tags/source URL), not an upstream file.
  * ARM maps are cataloged/packed, not sampled (packed AO/Rough/Metal;
    scalar metallic/roughness used instead, stated in the JSON).

Bug found+fixed here (assets.py): make_pack(include_dependencies=True)
dropped uncataloged dependency files (a glTF .bin), so an unpacked
pack's model could not load. Manifest now carries existing external
dependency files as dependency_file entries; wave10 pack count 2 -> 3.

Hero 1280x720 spp4 + denoise, CPU Python pathtrace (textured/HDRI
materials render there by design; no GL claim). Ablations 320x180
spp2 same seed: HDRI env off (sky gradient), textures off, models
removed -- each must move pixels vs the same-size catalog base.

PREDECLARED BUDGET (declared here before running, asserted below):
  hero 1280x720 spp4 wall           <= 2400 s
  total wall (catalog+hero+abl.)    <= 3600 s
  (320x180 spp2 preflight measured 51-104 s under swarm CPU
  contention, load >8 on 4 cores; hero is 32x that work)
  peak RSS                          <= 1200 MiB
Freeze: heavy work must finish before 08:00 IST (recorded in JSON).

Run: PYTHONPATH="contrib:Ashen Core/src" PYTHONDONTWRITEBYTECODE=1 \
  python contrib/ashen_easy/proof_wave19_a19_catalog_hero.py
"""
import hashlib
import json
import math
import resource
import shutil
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "Ashen Core" / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ashen_easy import assets as A
from ashen_easy import pathtrace as pt
from ashen_easy.formats import load_model
from ashen_easy.textures import load_environment, load_texture

OUT = HERE / "proof"
P = "wave19_a19_"
LIB = OUT / "wave19_a19_library"
# rel path -> (bytes, sha256); full URLs/MD5/authors in the licence record
FILES = {
    "models/brass_pot_01/brass_pot_01_1k.gltf": [
        2681,
        "972fa20a81e322159a79cadf3812e1513a0001424198c7d9b423ced4cbf84473"
    ],
    "models/brass_pot_01/brass_pot_01.bin": [
        94560,
        "ffa78e52e5138d37b3184ceb5b2f95459f7a7a251bb645b12f935715fa58c654"
    ],
    "models/brass_pot_01/textures/brass_pot_01_diff_1k.jpg": [
        648842,
        "6694da42ed8df023265a8245e125fb5048ea6ff998fdc8fc0ece6d61ca359780"
    ],
    "models/brass_pot_01/textures/brass_pot_01_nor_gl_1k.jpg": [
        313819,
        "1de8554794d82812bd35b68655c38d81bea1554736d3cba4b1b28bdd911c6c5f"
    ],
    "models/brass_pot_01/textures/brass_pot_01_arm_1k.jpg": [
        463572,
        "c99e0f27b65919eb1f378bcbce897114f3907d2f6175a120466b119bfa3825e6"
    ],
    "models/wooden_stool_02/wooden_stool_02_1k.gltf": [
        4077,
        "8bb8bc3e420db0f69cee3d2ee74eccad7cabd1110a864a7d945549684e6f32cf"
    ],
    "models/wooden_stool_02/wooden_stool_02.bin": [
        268448,
        "6b277259e77b8359fa6bd97a2b09d2b59ec615dd78f301f9ef63d25013d257b8"
    ],
    "models/wooden_stool_02/textures/wooden_stool_02_diff_1k.jpg": [
        829284,
        "591d92444c37bc2e7ba106e4f4e267f55d43cea517ac8ea6f54cd5bfadd5cbca"
    ],
    "models/wooden_stool_02/textures/wooden_stool_02_nor_gl_1k.jpg": [
        854910,
        "463af01cee188aaaeb2b89298b6f3b814ef3991315fafa5ea2e66c2e8402c570"
    ],
    "models/wooden_stool_02/textures/wooden_stool_02_arm_1k.jpg": [
        699298,
        "dc346290637bc0ae074e8662b62b00a70d0852f2b1857bc03a751998ad69cf2c"
    ],
    "textures/marble_01/marble_01_diff_1k.jpg": [
        305029,
        "b10dabea976d68baa976a0d4e8dac58789df8d26a1b50697f320106f1b00a229"
    ],
    "textures/marble_01/marble_01_nor_gl_1k.jpg": [
        110230,
        "77c2a9b549a6a408659f8197be91945aeb0abc33e697f1dd2ce24ee8dc7c2bc0"
    ],
    "textures/marble_01/marble_01_rough_1k.jpg": [
        91848,
        "a3e9f373d22aebc449af73f6a18c9817e2146f17e567a083609ba8fbb62a72f5"
    ],
    "hdri/autumn_field_1k.hdr": [
        1550713,
        "449f471f638fb26452e4384653884e2f7898270dfb00b832ad31e5e6b1e85b5b"
    ]
}
FONT = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
IST = timezone(timedelta(hours=5, minutes=30))
CAMERA = pt.Camera(eye=(0, -2.15, 1.02), target=(0, 0.05, 0.36), fov_deg=40)


def catalog_phase():
    """Catalog the external library; return (lib, report dict)."""
    for rel, (nbytes, sha) in FILES.items():
        raw = (LIB / rel).read_bytes()
        assert len(raw) == nbytes and hashlib.sha256(raw).hexdigest() == sha, rel
    lib = A.catalog(LIB, hash_files=True)
    stats = lib.stats()
    # sidecars carry author/licence/description -> validate is clean
    val = lib.validate()
    # editable catalog tree, independent of folders
    lib.create_catalog("Hero/Models", description="wave19 A19 hero models")
    lib.create_catalog("Hero/Surfaces")
    lib.create_catalog("Hero/Environment")
    lib.assign_catalog(["brass_pot_01_1k", "wooden_stool_02_1k"], "Hero/Models")
    lib.assign_catalog([a.id for a in lib.search("marble")], "Hero/Surfaces")
    lib.assign_catalog(["autumn_field_1k"], "Hero/Environment")
    lib.save_collection("CC0 hero set", tags=["cc0", "external"])
    typo = [a.name for a in lib.search("bras pot", type="model")]
    deps = {name: lib.dependencies(name, recursive=True)
            for name in ("brass_pot_01_1k", "wooden_stool_02_1k")}
    # placements: instantiate drives the hero transforms
    pot = lib.instantiate("brass_pot_01_1k", at=(-0.55, 0, 0),
                          rotation=(0, 0, 20), scale=3.0, load=True,
                          collection="Hero")
    stool = lib.instantiate("wooden_stool_02_1k", at=(0.72, 0.18, 0),
                            rotation=(0, 0, -18), scale=3.2, load=True,
                            collection="Hero")
    lib.save()
    reloaded = A.AssetLibrary.load(LIB)
    # thumbnails + catalog contact sheet (real texture thumbs)
    thumbs = lib.thumbnails(size=128, overwrite=True)
    sheet = lib.contact_sheet(OUT / (P + "catalog_sheet.png"),
                              columns=6, thumb=128)
    # pack everything with dependencies -> verify -> unpack -> reload
    pack_path = OUT / (P + "cc0_library.ashenpack")
    pack = lib.make_pack(pack_path, include_dependencies=True,
                         name="Wave19 A19 CC0 Library", license="CC0 1.0")
    verify = A.verify_pack(pack_path)
    with tempfile.TemporaryDirectory() as d:
        unpacked = A.import_pack(pack_path, Path(d) / "unpacked")
        up_models = {}
        for name in ("brass_pot_01_1k", "wooden_stool_02_1k"):
            a = unpacked.get(name)
            m = load_model(str(a.abspath(unpacked.root)))
            up_models[name] = {"vertices": len(m.vertices),
                               "faces": len(m.faces)}
        up_count = len(unpacked)
    # relink: move one texture away in a copy, auto_relink finds it
    with tempfile.TemporaryDirectory() as d:
        copy_root = Path(d) / "lib"
        shutil.copytree(LIB, copy_root,
                        ignore=shutil.ignore_patterns(".ashen-thumbs"))
        moved = copy_root / "textures/marble_01/marble_01_diff_1k.jpg"
        stash = Path(d) / "stash"; stash.mkdir()
        shutil.move(str(moved), stash / moved.name)
        lib2 = A.AssetLibrary.load(copy_root)
        missing_before = [a.name for a in lib2.missing()]
        relink = lib2.auto_relink([stash])
        missing_after = [a.name for a in lib2.missing()]
    report = {
        "assets": len(lib), "by_type": stats["by_type"],
        "total_size": stats["total_size"],
        "tree_text": lib.tree_text(by="catalog"),
        "validate": {"ok": val["ok"], "errors": val["errors"],
                     "warnings": val["warnings"], "counts": val["counts"]},
        "search_typo_bras_pot_model": typo,
        "collection_cc0_hero_set": [a.name for a in
                                    lib.collection_assets("CC0 hero set")],
        "catalog_hero_models": [a.name for a in
                                lib.catalog_assets("Hero/Models")],
        "dependencies": {k: {"closure": v["closure"],
                             "external": v["external"],
                             "all_missing": v["all_missing"]}
                         for k, v in deps.items()},
        "instances": [pot.to_dict(), stool.to_dict()],
        "reloaded_instances": [i.name for i in reloaded.instances],
        "thumbnails": thumbs, "catalog_sheet": sheet,
        "pack": {"path": pack_path.name, "asset_count": pack["asset_count"],
                 "total_size": pack["total_size"],
                 "dependency_files": [e["source_path"] for e in
                                      pack["manifest"]["assets"]
                                      if e["metadata"].get("dependency_file")]},
        "verify_pack": verify, "unpacked_assets": up_count,
        "unpacked_models_load": up_models,
        "relink": {"missing_before": missing_before,
                   "missing_after": missing_after, "report": relink},
    }
    return lib, pot, stool, report


def placed_mesh(lib, inst, textured=True):
    """Catalog instance -> Z-up TriangleMesh at the instance transform."""
    asset = lib.get(inst.asset_id)
    model = load_model(str(asset.abspath(lib.root)))
    stem = asset.name.replace("_1k", "")
    sx, sy, sz = inst.scale
    # glTF Y-up -> Ashen Z-up: (x,y,z)->(x,-z,y), then scale, rotZ, move
    verts = [(x * sx, -z * sy, y * sz) for x, y, z in model.vertices]
    lo_z = min(v[2] for v in verts)
    ang = math.radians(inst.rotation[2])
    ca, sa = math.cos(ang), math.sin(ang)
    lx, ly, lz = inst.location
    verts = [(x * ca - y * sa + lx, x * sa + y * ca + ly, z - lo_z + lz)
             for x, y, z in verts]
    normals = [(x * ca + z * sa, x * sa - z * ca, y)
               for x, y, z in model.normals]
    if textured:
        diff = lib.get(stem + "_diff_1k")
        nor = lib.get(stem + "_nor_gl_1k")
        brass = "brass" in stem
        mat = pt.Material(
            "#ffffff", roughness=0.5 if brass else 0.85,
            metallic=0.9 if brass else 0.0,
            texture=load_texture(str(diff.abspath(lib.root)),
                                 role="albedo"),
            normal_texture=load_texture(str(nor.abspath(lib.root)),
                                        role="normal"))
    else:
        mat = pt.Material("#9aa0a8", roughness=0.6)
    mesh = pt.TriangleMesh(verts, model.faces, material=mat,
                           normals=normals, uvs=model.uvs,
                           name=stem + " (external CC0, catalog instance)")
    return model, mesh


def build_scene(lib, pot, stool, textured=True, with_models=True,
                with_env=True):
    meshes = []
    if with_models:
        meshes = [placed_mesh(lib, pot, textured)[1],
                  placed_mesh(lib, stool, textured)[1]]
    if textured:
        floor_mat = pt.Material(
            "#ffffff", roughness=1.0,
            texture=load_texture(
                str(lib.get("marble_01_diff_1k").abspath(lib.root)),
                role="albedo"),
            normal_texture=load_texture(
                str(lib.get("marble_01_nor_gl_1k").abspath(lib.root)),
                role="normal"),
            roughness_texture=load_texture(
                str(lib.get("marble_01_rough_1k").abspath(lib.root)),
                role="roughness"))
    else:
        floor_mat = pt.Material("#6b7078", roughness=0.92)
    env = None
    if with_env:
        env = load_environment(
            str(lib.get("autumn_field_1k").abspath(lib.root)))
    return pt.Scene(
        meshes=meshes,
        planes=[pt.Plane((0, 0, 0), (0, 0, 1), floor_mat, uv_scale=0.28)],
        sky_horizon=(0.82, 0.84, 0.86), sky_zenith=(0.22, 0.42, 0.68),
        environment=env, env_strength=1.0,
        sun_direction=(-0.45, -0.35, 1.0),
        sun_power=1.2 if with_env else 2.6,
        sun_angle_deg=0.0, backend="python")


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
                    max_depth=2, seed=19, workers=4, clamp=3.0,
                    backend="python", denoise_image=True)
    return img, time.perf_counter() - t0


def main():
    started_ist = datetime.now(IST)
    t_wall = time.perf_counter()
    lib, pot, stool, cat = catalog_phase()
    print(cat["tree_text"], flush=True)
    print(f"catalog {cat['assets']} assets, pack {cat['pack']}, "
          f"validate {cat['validate']}", flush=True)

    hero_img, hero_s = render(build_scene(lib, pot, stool), 1280, 720, spp=4)
    Image.fromarray(tonemapped(hero_img)).save(OUT / (P + "hero_720p.png"))
    print(f"hero done {hero_s:.1f}s", flush=True)
    small_img, small_s = render(build_scene(lib, pot, stool), 320, 180, spp=2)
    noenv_img, noenv_s = render(build_scene(lib, pot, stool, with_env=False),
                                320, 180, spp=2)
    notex_img, notex_s = render(build_scene(lib, pot, stool, textured=False),
                                320, 180, spp=2)
    nomod_img, nomod_s = render(build_scene(lib, pot, stool,
                                            with_models=False), 320, 180, spp=2)
    finished_ist = datetime.now(IST)

    hero, small = tonemapped(hero_img), tonemapped(small_img)
    noenv, notex, nomod = (tonemapped(noenv_img), tonemapped(notex_img),
                           tonemapped(nomod_img))
    Image.fromarray(hero).save(OUT / (P + "hero_720p.png"))
    Image.fromarray(noenv).save(OUT / (P + "env_off_320x180.png"))
    Image.fromarray(notex).save(OUT / (P + "textures_off_320x180.png"))
    Image.fromarray(nomod).save(OUT / (P + "models_removed_320x180.png"))
    panels = [("HERO 720p: CC0 CATALOG (POT+STOOL+MARBLE+HDRI)", hero),
              ("HDRI ENV OFF 320x180", noenv),
              ("TEXTURES OFF 320x180", notex),
              ("MODELS REMOVED 320x180 (marble+HDRI stay)", nomod)]
    sheet = Image.new("RGB", (1280, 2 * (360 + 30)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, arr) in enumerate(panels):
        x0, y0 = (i % 2) * 640, (i // 2) * 390
        sheet.paste(Image.fromarray(arr).resize((640, 360)), (x0, y0))
        draw.text((x0 + 8, y0 + 364), label, font=FONT, fill=(235, 240, 250))
    sheet.save(OUT / (P + "contact.png"))

    hero_stats = frame_stats(hero)
    d_env = diff_stats(small, noenv)
    d_tex = diff_stats(small, notex)
    d_mod = diff_stats(small, nomod)
    wall_s = time.perf_counter() - t_wall
    rss_mib = peak_rss_mib()
    checks = {
        "asset_hashes_match_licence_record": True,   # asserted in catalog_phase
        "catalog_12_assets_2model_9texture_1env":
            cat["assets"] == 12
            and cat["by_type"]["model"]["count"] == 2
            and cat["by_type"]["texture"]["count"] == 9
            and cat["by_type"]["environment"]["count"] == 1,
        "validate_clean_via_sidecars":
            cat["validate"]["ok"] and cat["validate"]["warnings"] == 0,
        "typo_search_finds_brass_pot":
            cat["search_typo_bras_pot_model"] == ["brass_pot_01_1k"],
        "smart_collection_all_12": len(cat["collection_cc0_hero_set"]) == 12,
        "catalog_tree_hero_models_2": len(cat["catalog_hero_models"]) == 2,
        "deps_no_missing_bin_external":
            all(not v["all_missing"] and len(v["external"]) == 1
                and v["external"][0].endswith(".bin")
                for v in cat["dependencies"].values()),
        "instances_loaded_and_reloaded":
            pot.summary["faces"] == 3760 and stool.summary["faces"] == 11146
            and cat["reloaded_instances"] == ["brass_pot_01_1k",
                                              "wooden_stool_02_1k"],
        "pack_14_incl_2_bin_dep_files":
            cat["pack"]["asset_count"] == 14
            and len(cat["pack"]["dependency_files"]) == 2
            and all(p.endswith(".bin")
                    for p in cat["pack"]["dependency_files"]),
        "verify_pack_ok": cat["verify_pack"]["ok"]
            and not cat["verify_pack"]["extra"],
        "unpacked_models_still_load":
            cat["unpacked_models_load"]["brass_pot_01_1k"]["faces"] == 3760
            and cat["unpacked_models_load"]["wooden_stool_02_1k"]["faces"]
            == 11146,
        "relink_finds_moved_marble":
            cat["relink"]["missing_before"] == ["marble_01_diff_1k"]
            and cat["relink"]["missing_after"] == [],
        "hero_1280x720": hero.shape == (720, 1280, 3),
        "hero_backend_python": hero_img.backend == "python",
        "hero_rich_not_black": hero_stats["unique_colours"] > 15000
            and hero_stats["black_frac"] < 0.05,
        "hero_not_blown_out": hero_stats["clipped_frac"] < 0.08,
        "env_off_moves_pixels": d_env["changed_frac_gt8"] > 0.15
            and d_env["mean_abs_diff"] > 2.0,
        "textures_off_moves_pixels": d_tex["changed_frac_gt8"] > 0.25
            and d_tex["mean_abs_diff"] > 3.0,
        "models_removed_moves_pixels": d_mod["changed_frac_gt8"] > 0.05
            and d_mod["mean_abs_diff"] > 1.0,
        "hero_within_budget": hero_s <= 2400.0,
        "wall_within_budget": wall_s <= 3600.0,
        "peak_rss_within_budget": rss_mib <= 1200.0,
        "freeze_heavy_before_0800_ist": finished_ist.hour < 8,
    }
    report = {
        "wave": "wave19 A19 assets library external CC0 catalog hero",
        "external_assets": {
            "models": ["Brass Pot 01 glTF 1K, Rico Cilliers",
                       "Wooden Stool 02 glTF 1K, Kuutti Siitonen"],
            "texture": "Marble 01 diff/nor_gl/rough 1K, Rob Tuytel",
            "hdri": "Autumn Field 1K, Sergej Majboroda",
            "source": "Poly Haven", "licence": "CC0 1.0 (public domain, "
                      "no attribution required)",
            "licence_url": "https://polyhaven.com/license",
            "licence_record": "proof/wave19_a19_LICENSE.md",
            "library": "proof/wave19_a19_library/",
            "files": {k: {"bytes": v[0], "sha256": v[1]}
                      for k, v in FILES.items()},
            "downloaded": "2026-12-28 ~04:45 IST",
            "external": True, "procedural": False,
            "arm_note": "packed ARM maps cataloged/packed, not sampled; "
                        "scalar metallic/roughness used",
            "sidecar_note": "sidecar .json files are local catalog "
                            "metadata, not upstream files"},
        "bug_fixed": "make_pack(include_dependencies=True) dropped "
                     "uncataloged dependency files (glTF .bin); unpacked "
                     "packs could not load their models. Manifest now "
                     "carries existing external dependency files "
                     "(metadata.dependency_file); wave10 pack count 2->3.",
        "catalog": cat,
        "scene": "catalog-instantiated external CC0 brass pot (x3) + "
                 "wooden stool (x3.2) on external CC0 marble floor, "
                 "external CC0 Autumn Field HDRI + sun (disc off); "
                 "all paths resolved through the catalog",
        "budget_predeclared": {"hero_s_max": 2400.0, "wall_s_max": 3600.0,
                               "peak_rss_mib_max": 1200.0,
                               "freeze_heavy_before": "08:00 IST"},
        "measured": {"hero_s": round(hero_s, 1),
                     "ablation_s": {"base_320": round(small_s, 1),
                                    "env_off": round(noenv_s, 1),
                                    "textures_off": round(notex_s, 1),
                                    "models_removed": round(nomod_s, 1)},
                     "wall_s": round(wall_s, 1), "peak_rss_mib": rss_mib,
                     "hero_rays": hero_img.rays,
                     "started_ist": started_ist.isoformat(timespec="seconds"),
                     "finished_ist":
                         finished_ist.isoformat(timespec="seconds")},
        "hero": hero_stats, "base_320": frame_stats(small),
        "env_off_320": frame_stats(noenv),
        "textures_off_320": frame_stats(notex),
        "models_removed_320": frame_stats(nomod),
        "diff_base_vs_env_off": d_env,
        "diff_base_vs_textures_off": d_tex,
        "diff_base_vs_models_removed": d_mod,
        "honest_limits": [
            "1K maps/HDRI: texture and environment soften at 720p; "
            "external-catalog truth is the point, not 4K detail",
            "CPU pathtrace spp4 hero / spp2 ablations + denoise: visible "
            "noise remains; textured/HDRI materials render on the Python "
            "path by design, no GL/Rust claim",
            "models scaled x3/x3.2 for hero framing (pot 0.29 m, stool "
            "0.18 m native); geometry/UVs/normals otherwise untouched, "
            "Y-up->Z-up rotation only",
            "ARM maps not sampled (see arm_note); sun + tonemap are "
            "local Ashen, every model/map/HDRI is external CC0",
            ".bin buffers stay uncataloged assets (type other, excluded "
            "from scan); they are dependency files in packs, not "
            "searchable catalog entries"],
        "checks": checks, "all_checks_pass": all(checks.values()),
    }
    (OUT / (P + "proof.json")).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in
                      ("measured", "hero", "diff_base_vs_env_off",
                       "diff_base_vs_textures_off",
                       "diff_base_vs_models_removed", "checks",
                       "all_checks_pass")}, indent=2))
    assert report["all_checks_pass"], checks
    print("PASS proof_wave19_a19_catalog_hero")


if __name__ == "__main__":
    main()
