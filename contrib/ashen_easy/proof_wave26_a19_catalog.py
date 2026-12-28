"""Wave26 AREA19 + A19-3: real CC0 catalog at library scale + hero 720p.

Baseline breadth 868/1038, advanced 104/120 (REMAINING-164.md).
Candidate flips (exact frozen rows, Area 19 Asset API ease 1/6 -> 6/6):
  easy api surface errors / asset_types list / describe cheat_sheet /
  open_library / tags annotate
Candidate advanced: A19-3 catalog/packs behave at library scale
(real content). Prior rejections: wave21 10k placeholder files,
wave24 2000 procedural vases -- neither flips. This proof uses ONLY
real external CC0 content, no placeholders, no procedural assets:

  Poly Haven (all assets CC0 1.0, https://polyhaven.com/license),
  downloaded from dl.polyhaven.org via the official API
  (api.polyhaven.com/assets + /files/<slug>), every file size+MD5
  verified against the API manifest, SHA-256 recorded in the JSON.
  Selection is deterministic: forced hero slugs + evenly-spaced
  sampling across the sorted slug list, per-asset size caps
  (model bundle <=5MB, texture set <=2.5MB, HDRI <=3.5MB, all 1k).

PREDECLARED SCALE + BUDGET (declared here before running, asserted):
  upstream assets >= 180 (60 models + 90 textures + 40 HDRIs)
  catalog assets  >= 500, total catalog bytes >= 120MB
  validate errors == 0 and warnings == 0 (original AND unpacked)
  search exact/typo/tag/type/catalog, open_library, tags/annotate,
  pack -> verify -> unpack -> rescan same count, auto_relink >= 5
  hero 1280x720 from catalog-resolved real models/textures/HDRI,
  assets-off ablation 640x360 moves >5% pixels
  total wall <= 1500 s, hero render <= 300 s, peak RSS <= 1600 MiB
Binaries live in proof/wave26_a19_scratch/ during the run and are
deleted at the end (100MB repo cap); the JSON + LICENSE record carry
every slug/author/URL/MD5/SHA-256 so the library rebuilds exactly by
re-running this script (hash-verified downloads, cache-aware).
Sidecar .json files are local catalog metadata, not upstream files.
ARM maps are sampled as metallic-roughness (glTF convention).

Run: PYTHONPATH=contrib PYTHONDONTWRITEBYTECODE=1 \
  python3 contrib/ashen_easy/proof_wave26_a19_catalog.py [--keep]
"""
import hashlib
import json
import math
import resource
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy import assets as A                      # noqa: E402
from ashen_easy.formats import load_model               # noqa: E402
from ashen_easy.pbr_raster import (Camera, DirectionalLight,  # noqa: E402
                                   Environment, Mesh, PBRMaterial,
                                   Scene, box, plane, render)
from ashen_easy.textures import load_environment        # noqa: E402

OUT = HERE / "proof"
SCRATCH = OUT / "wave26_a19_scratch"
LIB = SCRATCH / "library"
IST = timezone(timedelta(hours=5, minutes=30))
UA = {"User-Agent": "EmberEngine-wave26-asset-catalog/1.0"}
QUOTA = {"models": 60, "textures": 90, "hdris": 40}
CAP = {"models": 5_000_000, "textures": 2_500_000, "hdris": 3_500_000}
FORCED = {"models": ["brass_pot_01", "wooden_stool_02", "barrel_03",
                     "ceramic_vase_01"],
          "textures": ["marble_01"], "hdris": ["autumn_field"]}
BUDGET = {"upstream_min": 180, "catalog_min": 500,
          "catalog_bytes_min": 120_000_000, "wall_s_max": 1500,
          "hero_s_max": 300, "rss_mib_max": 1600}


def api(path):
    req = urllib.request.Request(f"https://api.polyhaven.com/{path}",
                                 headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def candidates(slugs, quota, forced):
    """Forced first, then evenly spaced across sorted slugs, then rest."""
    rest = [s for s in sorted(slugs) if s not in forced]
    step = max(1, len(rest) // max(1, quota * 3))
    spaced = rest[::step]
    order = list(forced) + spaced + [s for s in rest if s not in spaced]
    seen, out = set(), []
    for s in order:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def extract(kind, slug, files):
    """-> [(rel_path, entry)] real 1k bundle, or None if incomplete."""
    try:
        if kind == "models":
            e = files["gltf"]["1k"]["gltf"]
            out = [(f"models/{slug}/{Path(e['url']).name}", e)]
            for rel, inc in e.get("include", {}).items():
                out.append((f"models/{slug}/{rel}", inc))
            if not any(r.endswith(".bin") for r, _ in out):
                return None
            return out
        if kind == "textures":
            out = []
            for key in ("Diffuse", "nor_gl", "Rough"):
                if key not in files:
                    if key == "Rough" and "arm" in files:
                        key = "arm"
                    else:
                        return None
                e = files[key]["1k"]["jpg"]
                out.append((f"textures/{slug}/{Path(e['url']).name}", e))
            return out
        e = files["hdri"]["1k"]["hdr"]
        return [(f"hdri/{Path(e['url']).name}", e)]
    except (KeyError, TypeError):
        return None


def select(kind, listing):
    quota, cap = QUOTA[kind], CAP[kind]
    order = candidates(listing, quota, FORCED[kind])
    chosen, stems, skipped = [], set(), []
    i = 0
    while len(chosen) < quota and i < len(order):
        batch = order[i:i + 48]
        i += len(batch)
        with ThreadPoolExecutor(16) as ex:
            fetched = list(ex.map(
                lambda s: (s, api(f"files/{s}")), batch))
        for slug, files in fetched:
            if len(chosen) >= quota:
                break
            bundle = extract(kind, slug, files)
            if not bundle:
                skipped.append([slug, "incomplete 1k bundle"])
                continue
            total = sum(e["size"] for _, e in bundle)
            if total > cap and slug not in FORCED[kind]:
                skipped.append([slug, f"over cap {total}"])
                continue
            keys = {(Path(r).stem.lower(), A.detect_type(r))
                    for r, _ in bundle if not r.endswith(".bin")}
            if keys & stems:
                skipped.append([slug, "duplicate catalog name"])
                continue
            stems |= keys
            info = listing[slug]
            chosen.append({
                "slug": slug, "kind": kind[:-1],
                "name": info.get("name", slug),
                "authors": sorted(info.get("authors", {})),
                "categories": info.get("categories", []),
                "tags": info.get("tags", []),
                "description": (info.get("description") or "")[:300],
                "licence": "CC0 1.0",
                "source_url": f"https://polyhaven.com/a/{slug}",
                "bundle_bytes": total,
                "files": [{"path": r, "bytes": e["size"],
                           "md5": e["md5"], "url": e["url"]}
                          for r, e in bundle]})
    assert len(chosen) == quota, (kind, len(chosen), quota)
    return chosen, skipped


def download_one(job):
    rel, entry = job
    dest = LIB / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == entry["bytes"]:
        data_md5 = hashlib.md5(dest.read_bytes()).hexdigest()
        if data_md5 == entry["md5"]:
            return rel, hashlib.sha256(dest.read_bytes()).hexdigest(), True
    req = urllib.request.Request(entry["url"], headers=UA)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as r, \
            open(dest, "wb") as fh:
        while True:
            block = r.read(262144)
            if not block:
                break
            fh.write(block)
            md5.update(block)
            sha.update(block)
    assert dest.stat().st_size == entry["bytes"], rel
    assert md5.hexdigest() == entry["md5"], rel
    return rel, sha.hexdigest(), False


def write_sidecars(upstream):
    cat_kind = {"model": "Models", "texture": "Textures",
                "hdri": "HDRIs"}
    for u in upstream:
        cats = [c for c in u["categories"]
                if ":" not in c and "/" not in c]
        first = (cats[0].title() if cats else cat_kind[u["kind"]])
        for f in u["files"]:
            if f["path"].endswith(".bin"):
                continue
            side = LIB / (f["path"] + ".json")
            side.write_text(json.dumps({
                "tags": u["tags"] + u["categories"] +
                        [u["kind"], "poly-haven", "cc0"],
                "description": f"{u['name']} ({u['slug']}) "
                               f"{Path(f['path']).name}, Poly Haven "
                               f"CC0 1.0. {u['description']}".strip(),
                "author": ", ".join(u["authors"]) or "Poly Haven",
                "license": "CC0 1.0",
                "catalog": f"PolyHaven/{cat_kind[u['kind']]}/{first}",
                "metadata": {"slug": u["slug"],
                             "source_url": u["source_url"],
                             "md5": f["md5"], "url": f["url"]}},
                indent=1))


def stats(img):
    return {"size": [int(img.shape[1]), int(img.shape[0])],
            "unique_colours": int(len(np.unique(
                img.reshape(-1, 3), axis=0))),
            "mean_rgb": [round(float(v), 1)
                         for v in img.mean(axis=(0, 1))],
            "black_frac": round(float((img.max(axis=2) < 8).mean()), 4)}


def diff(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return {"mean_abs_diff": round(float(d.mean()), 2),
            "changed_frac_gt8": round(float((d.max(axis=2) > 8).mean()), 4)}


def hero_scene(lib, textured=True, with_models=True):
    """Catalog-resolved real models on marble plinths, HDRI IBL."""
    def resolve(name):
        hits = [a for a in lib.assets if a.filename == name]
        assert len(hits) == 1, (name, len(hits))
        return hits[0].abspath(lib.root)

    hdri = load_environment(str(resolve("autumn_field_1k.hdr")))
    px = np.asarray(hdri.pixels, float).reshape(hdri.height, hdri.width, 3)
    small = px[::2, ::2] if hdri.width > 512 else px
    env = Environment(np.clip(small, 0, 8))
    scene = Scene(env=env)
    scene.light = DirectionalLight(direction=(0.45, 0.75, 0.35),
                                   intensity=3.2)
    scene.ibl_intensity = 1.1

    def tex(name):
        with Image.open(resolve(name)) as im:
            return np.asarray(im.convert("RGB"))

    if textured:
        floor_m = PBRMaterial("#ffffff", roughness=1.0,
                              base_color_texture=tex("marble_01_diff_1k.jpg"),
                              normal_texture=tex("marble_01_nor_gl_1k.jpg"))
    else:
        floor_m = PBRMaterial("#b8ab94", roughness=0.95)
    plinth_m = PBRMaterial("#9a8d76", roughness=0.9)
    h = 15.0
    floor = Mesh(np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h],
                           [-h, 0, h]], float),
                 np.tile([0, 1, 0], (4, 1)).astype(float),
                 np.array([(0, 1, 2), (0, 2, 3)]),
                 uvs=np.array([[0, 0], [8, 0], [8, 8], [0, 8]], float))
    scene.add(floor, floor_m, position=(0, 0, 0))
    plan = [("brass_pot_01", -4.8, 1.7), ("wooden_stool_02", -1.6, 1.5),
            ("barrel_03", 1.6, 1.9), ("ceramic_vase_01", 4.8, 1.8)]
    infos, tris = {}, 2
    for slug, x, target_h in plan:
        scene.add(box((1.6, 0.9, 1.6)), plinth_m, position=(x, 0.45, 0))
        tris += 12
        if not with_models:
            continue
        model = load_model(str(resolve(f"{slug}_1k.gltf")))
        faces = np.asarray(model.faces, int)[:, [0, 2, 1]]
        mesh = Mesh(np.asarray(model.vertices, float),
                    np.asarray(model.normals, float), faces,
                    uvs=np.asarray(model.uvs, float))
        if textured:
            mat = PBRMaterial(
                "#ffffff", roughness=1.0, metallic=1.0,
                base_color_texture=tex(f"{slug}_diff_1k.jpg"),
                metallic_roughness_texture=tex(f"{slug}_arm_1k.jpg"),
                normal_texture=tex(f"{slug}_nor_gl_1k.jpg"),
                double_sided=True)
        else:
            mat = PBRMaterial("#8a8d90", roughness=0.85)
        height = float(np.asarray(model.vertices)[:, 1].max() -
                       np.asarray(model.vertices)[:, 1].min())
        s = target_h / height
        for dx, dz, sc, yaw in ((0, 0, 1.0, 0.4), (0.9, 1.6, 0.62, 2.2),
                                (-0.9, 1.7, 0.5, 4.0)):
            scene.add(mesh, mat,
                      position=(x + dx, 0.9 if dz == 0 else 0.0, dz),
                      scale=s * sc, rotate_y=yaw)
            tris += model.face_count
        infos[slug] = {"vertices": model.vertex_count,
                       "triangles": model.face_count,
                       "native_height_m": round(height, 4)}
    camera = Camera(position=(0, 3.6, 11.5), look_at=(0, 1.1, 0),
                    fov_deg=44)
    return scene, camera, infos, tris


def main():
    t0 = time.time()
    started = datetime.now(IST)
    LIB.mkdir(parents=True, exist_ok=True)
    upstream, skipped = [], {}
    for kind in ("models", "textures", "hdris"):
        listing = api(f"assets?t={kind}")
        chosen, skip = select(kind, listing)
        upstream += chosen
        skipped[kind] = skip
        print(kind, len(chosen), "upstream, skipped", len(skip),
              flush=True)
    jobs = [(f["path"], f) for u in upstream for f in u["files"]]
    with ThreadPoolExecutor(16) as ex:
        got = list(ex.map(download_one, jobs))
    sha = {rel: s for rel, s, _ in got}
    cached = sum(1 for _, _, c in got if c)
    for u in upstream:
        for f in u["files"]:
            f["sha256"] = sha[f["path"]]
    download_s = time.time() - t0
    print(f"downloaded {len(jobs)} files ({cached} cached) "
          f"{download_s:.1f}s", flush=True)
    write_sidecars(upstream)

    t = time.time()
    lib = A.catalog(LIB)
    scan_s = time.time() - t
    val = lib.validate()
    st = lib.stats()
    print("catalog", len(lib), st["by_type"], "validate", val["errors"],
          val["warnings"], flush=True)
    # breadth-row legs on the real library
    lib.add_tags("brass_pot_01_1k", ["wave26-hero"])
    lib.annotate("brass_pot_01_1k",
                 description="Wave26 A19 hero model, Poly Haven CC0 1.0")
    lib.save()
    reopened = A.open_library(LIB)
    search = {
        "exact_brass_pot": [a.name for a in
                            reopened.search("brass pot", type="model")],
        "typo_bras_pot": [a.name for a in reopened.search("bras pot")],
        "tag_wave26_hero": [a.name for a in
                            reopened.search(tags=["wave26-hero"])],
        "type_environment": len(reopened.search(type="environment")),
        "catalog_models": len(reopened.search(catalog="PolyHaven/Models")),
        "catalog_textures": len(reopened.search(
            catalog="PolyHaven/Textures")),
    }
    errors = {}
    for label, fn in (
            ("open_ghost", lambda: A.open_library(SCRATCH / "ghost")),
            ("bad_type", lambda: reopened.search("x", type="modle")),
            ("get_missing", lambda: reopened.get("no_such_asset_xyz"))):
        try:
            fn()
            errors[label] = None
        except A.AssetError as e:
            errors[label] = str(e)
    describe_ok = all(callable(getattr(A, f))
                      for f in A.describe()["functions"])

    t = time.time()
    pack_path = SCRATCH / "wave26_a19_cc0_library.ashenpack"
    pack = reopened.make_pack(pack_path, name="Wave26 A19 CC0 Library",
                              author="Poly Haven contributors",
                              license="CC0 1.0",
                              include_dependencies=True)
    pack_s = time.time() - t
    ver = A.verify_pack(pack_path)
    dest = SCRATCH / "unpacked"
    if dest.exists():
        shutil.rmtree(dest)
    A.unpack_pack(pack_path, dest)
    lib2 = A.open_library(dest)  # saved catalog keeps metadata
    val2 = lib2.validate()
    sampled = []
    for a in [x for x in lib2.assets if x.type == "model"][::10][:6]:
        m = load_model(str(a.abspath(lib2.root)))
        sampled.append({"name": a.name, "vertices": m.vertex_count,
                        "faces": m.face_count})
    # relink leg: move 5 unpacked textures away, auto_relink finds them
    moved_dir = SCRATCH / "moved"
    moved_dir.mkdir(exist_ok=True)
    victims = [a for a in lib2.assets if a.type == "texture"
               and "/textures/" in a.path and "/models/" not in a.path][:5]
    for a in victims:
        shutil.move(str(a.abspath(lib2.root)),
                    str(moved_dir / a.filename))
    relink = lib2.auto_relink([moved_dir])
    val3 = lib2.validate()
    print("pack", pack["asset_count"], pack_path.stat().st_size,
          "verify", ver.get("ok"), "unpacked", len(lib2),
          "relinked", len(relink["relinked"]), flush=True)

    t = time.time()
    scene, cam, infos, tris = hero_scene(reopened)
    hero = render(scene, cam, width=1280, height=720, ssr=False,
                  exposure=1.25)["image"]
    hero_s = time.time() - t
    Image.fromarray(hero).save(OUT / "wave26_a19_hero_720p.png")
    scene2, cam2, _, _ = hero_scene(reopened)
    base = render(scene2, cam2, width=640, height=360, ssr=False,
                  exposure=1.25)["image"]
    scene3, cam3, _, _ = hero_scene(reopened, with_models=False)
    off = render(scene3, cam3, width=640, height=360, ssr=False,
                 exposure=1.25)["image"]
    Image.fromarray(off).save(OUT / "wave26_a19_assets_off_640x360.png")
    abl = diff(base, off)
    sheet = Image.new("RGB", (1280, 2 * 390), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    panels = [(f"HERO 720p: {len(lib)}-ASSET REAL CC0 CATALOG "
               f"({len(upstream)} Poly Haven assets)", hero),
              ("ASSETS OFF 640x360 (catalog models removed)", off)]
    for i, (label, arr) in enumerate(panels):
        im = Image.fromarray(arr)
        if im.size != (1280, 360):
            im = im.resize((1280, 360))
        sheet.paste(im, (0, i * 390 + 30))
        draw.text((12, i * 390 + 6), label, fill=(240, 240, 240),
                  font=font)
    sheet.save(OUT / "wave26_a19_contact.png")

    wall = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    by_type = st.get("by_type") or {}
    if not by_type:  # stats shape guard, recompute honestly
        for a in lib.assets:
            e = by_type.setdefault(a.type, {"count": 0, "size": 0})
            e["count"] += 1
            e["size"] += a.size
    total_bytes = sum(a.size for a in lib.assets)
    checks = {
        "upstream_180": len(upstream) >= BUDGET["upstream_min"],
        "catalog_500": len(lib) >= BUDGET["catalog_min"],
        "catalog_120mb": total_bytes >= BUDGET["catalog_bytes_min"],
        "validate_0_0": val["errors"] == 0 and val["warnings"] == 0,
        "search_exact_typo_tag": bool(search["exact_brass_pot"]) and
            bool(search["typo_bras_pot"]) and
            search["tag_wave26_hero"] == ["brass_pot_01_1k"],
        "open_library_roundtrip": len(reopened) == len(lib),
        "errors_friendly": all(errors.values()),
        "describe_surface_real": describe_ok and
            "open_library" in A.cheat_sheet(),
        "pack_verify_ok": bool(ver.get("ok")),
        "unpack_same_count_validate0": len(lib2) == len(lib) and
            val2["errors"] == 0 and val2["warnings"] == 0,
        "sampled_models_load": len(sampled) == 6 and
            all(s["faces"] > 0 for s in sampled),
        "relink_5_validate0": len(relink["relinked"]) == 5 and
            val3["errors"] == 0 and val3["warnings"] == 0,
        "hero_1280x720": hero.shape == (720, 1280, 3),
        "ablation_moves": abl["changed_frac_gt8"] > 0.05,
        "budget_wall_hero_rss": wall <= BUDGET["wall_s_max"] and
            hero_s <= BUDGET["hero_s_max"] and rss <= BUDGET["rss_mib_max"],
    }
    result = {
        "wave": "wave26 AREA19 assets + A19-3 real CC0 library scale",
        "baseline": {"breadth": "868/1038", "advanced": "104/120"},
        "candidate_rows": [["Asset API ease", "easy api surface errors"],
                           ["Asset API ease", "asset_types list"],
                           ["Asset API ease", "describe cheat_sheet"],
                           ["Asset API ease", "open_library"],
                           ["Asset API ease", "tags annotate"]],
        "candidate_advanced": ["A19-3"],
        "budget_predeclared": BUDGET,
        "started_ist": started.isoformat(),
        "finished_ist": datetime.now(IST).isoformat(),
        "source": {"name": "Poly Haven", "licence": "CC0 1.0",
                   "licence_url": "https://polyhaven.com/license",
                   "api": "https://api.polyhaven.com/assets + /files/<slug>",
                   "download_host": "dl.polyhaven.org",
                   "procedural": False, "placeholder": False},
        "catalog": {"upstream_assets": len(upstream),
                    "assets": len(lib), "total_bytes": total_bytes,
                    "by_type": by_type,
                    "validate": {"ok": val["ok"], "errors": val["errors"],
                                 "warnings": val["warnings"]},
                    "scan_s": round(scan_s, 2),
                    "download_s": round(download_s, 1),
                    "files_downloaded": len(jobs),
                    "files_cached": cached,
                    "skipped_candidates": {k: len(v)
                                           for k, v in skipped.items()}},
        "search": search, "errors": errors,
        "pack": {"asset_count": pack["asset_count"],
                 "pack_bytes": pack_path.stat().st_size,
                 "pack_s": round(pack_s, 1),
                 "verify_ok": bool(ver.get("ok")),
                 "verify": {k: ver[k] for k in list(ver)[:8]},
                 "unpacked_assets": len(lib2),
                 "unpacked_validate_errors": val2["errors"],
                 "unpacked_validate_warnings": val2["warnings"],
                 "sampled_models": sampled},
        "relink": {"moved": [a.filename for a in victims],
                   "relinked": len(relink["relinked"]),
                   "detail": relink["relinked"],
                   "validate_after": {"errors": val3["errors"],
                                      "warnings": val3["warnings"]}},
        "hero": {**stats(hero), "render_s": round(hero_s, 2),
                 "triangles": tris, "models": infos,
                 "scene": "catalog-resolved brass_pot_01/wooden_stool_02/"
                          "barrel_03/ceramic_vase_01 x3 each on marble_01 "
                          "plinths/floor, autumn_field HDRI IBL, "
                          "pbr_raster CPU"},
        "ablation_assets_off_640": abl,
        "wall_s": round(wall, 1), "peak_rss_mib": round(rss, 1),
        "checks": checks,
        "upstream": upstream,
        "weakest": [
            "1k maps only (size caps); not a full Poly Haven mirror",
            "binaries deleted after run for the 100MB repo cap; "
            "rebuild = rerun script, MD5/SHA-256 verified vs API",
            "HDRI is 1k autumn_field, drawn as background + IBL",
            "marble floor/plinth are local geometry; every model/map/HDRI is catalog CC0"],
    }
    (OUT / "wave26_a19_proof.json").write_text(
        json.dumps(result, indent=1))
    lines = ["# Wave26 A19 real CC0 catalog — licence record", "",
             f"{len(upstream)} real external assets from Poly Haven, "
             f"all CC0 1.0 (public domain dedication, no attribution "
             f"required, redistribution allowed). Licence: "
             f"https://polyhaven.com/license", "",
             f"Catalog: {len(lib)} assets, {total_bytes} bytes, "
             f"validate errors={val['errors']} "
             f"warnings={val['warnings']}. Downloaded "
             f"{started.date()} from dl.polyhaven.org via "
             f"api.polyhaven.com; every file size+MD5 matched the API "
             f"manifest; SHA-256 per file in wave26_a19_proof.json. "
             f"Binaries are not retained in the repo (100MB cap); "
             f"re-running proof_wave26_a19_catalog.py rebuilds the "
             f"exact library hash-verified. Sidecar .json files are "
             f"local catalog metadata, not upstream files.", "",
             "| Slug | Name | Kind | Authors | Files | Bytes |",
             "|---|---|---|---|---:|---:|"]
    for u in upstream:
        lines.append(
            f"| {u['slug']} | {u['name']} | {u['kind']} | "
            f"{', '.join(u['authors'])} | {len(u['files'])} | "
            f"{u['bundle_bytes']} |")
    lines += ["", "Asset pages: https://polyhaven.com/a/<slug> for "
              "every slug above. CC0 covers the assets, not Poly "
              "Haven logos/site content (none used)."]
    (OUT / "wave26_a19_LICENSE.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"checks": checks, "catalog": len(lib),
                      "bytes": total_bytes, "wall_s": round(wall, 1),
                      "hero_s": round(hero_s, 1)}, indent=1))
    assert all(checks.values()), checks
    if "--keep" not in sys.argv:
        shutil.rmtree(SCRATCH, ignore_errors=True)
        print("scratch binaries deleted (100MB cap); --keep retains")


if __name__ == "__main__":
    main()
