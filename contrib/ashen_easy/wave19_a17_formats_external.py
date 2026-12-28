"""Wave19 A17: formats external fidelity (real CC0 models, no fixtures).

Ground truth is NOT Ashen's own writer: two truly external Poly Haven
CC0 glTF bundles already on disk (downloaded 2026-12-28, licence
records proof/wave18_a15ext_LICENSE.md + proof/wave18_a06ext_LICENSE.md,
both exported by Khronos glTF Blender I/O v1.6.16):

  * Ceramic Vase 01 (James Ray Cock)  6590 verts / 10296 faces
  * Barrel 03       (Serhii Khromov)  1126 verts /  1473 faces

Method, all measured in the run:
  1. Independent decode: this file parses the .gltf JSON + .bin
     accessors with numpy/struct only (no formats.py code) and
     compares positions/UVs/indices against formats.load_model() --
     float32-exact, face order exact, accessor min/max == loaded
     bounds, hashes == licence records. Normals are the exception:
     import renormalises them (measured: vase max 3.6e-05, barrel
     1.1e-07; raw lengths 0.99995..1.0), so that error is reported,
     not asserted away.
  2. Round-trip BOTH models through all 16 native mesh export
     variants (13 extensions; STL/PLY binary+ascii, FBX binary+ascii;
     BVH is skeleton-only and excluded, stated). Per variant:
     file bytes, verts/faces, canonical triangle-soup max coordinate
     diff vs the external original (order-independent, so OBJ/DAE/FBX
     vertex reordering and STL corner expansion are not counted as
     geometry loss), bounds/area/signed-volume error, sorted-channel
     normal/UV max error where preserved, and an explicit loss table
     (normals / UVs / materials / face-materials / texture images).
  3. Cross-format chain glTF->OBJ->GLB->USDA->FBX->PLY(binary)->DAE
     on the vase: cumulative soup drift must stay at text precision.
  4. Refusals: .blend / USDC / HDF5-Alembic still raise
     FormatUnavailable (never faked); no Blender/pxr/trimesh here.

Known losses this proof quantifies instead of hiding (asserted as the
measured table, so a regression OR a silent change fails):
  * Texture images (3 per bundle: diffuse/normal/ARM) are dropped by
    EVERY re-export, glTF/GLB included (images 3 -> 0,
    has_base_color_texture True -> False). formats.py counts image
    URIs on import; it does not write them back.
  * DAE export writes no materials at all (import supports them);
    PLY/ABC/X3D/OFF/STL/3DS likewise carry no material here.
  * STL (both) + 3DS drop normals+UVs; OFF keeps normals, drops UVs
    (NOFF chosen over STOFF); STL expands to corner soup.
  * FBX keeps the material but metallic 1.0 -> 0.0 (Phong has no
    metallic channel in this subset); glTF/OBJ/USDA keep 1.0.
  * Text variants (OBJ/STL-ascii/PLY-ascii/DAE/X3D/USDA/USDZ/OFF)
    quantise to ~9-10 significant digits: soup diff <= ~5e-10 m.
    Binary variants + FBX-ascii are soup-exact (diff 0.0).
  * glTF/ABC normals are renormalised on write: max err ~3.7e-8.

PREDECLARED BUDGET (declared here before running, asserted in JSON):
  wall <= 180 s, peak RSS <= 700 MiB, heavy work before 08:00 IST.

Run: PYTHONDONTWRITEBYTECODE=1 python3 \
  contrib/ashen_easy/wave19_a17_formats_external.py
Writes proof/wave19_a17_proof.json + proof/wave19_a17_contact.png
(2 rows = vase/barrel, 8 representative variants; panels coloured by
UV where UVs survive, grey where they do not -- loss is visible).
"""
import hashlib
import json
import resource
import struct
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import formats as F  # noqa: E402

OUT = HERE / "proof"
P = "wave19_a17_"
IST = timezone(timedelta(hours=5, minutes=30))

# filename -> (bytes, sha256) from the wave18 licence records.
MODELS = {
    "ceramic_vase_01": {
        "gltf": OUT / "wave18_a15ext_ceramic_vase_01_1k.gltf",
        "bin": OUT / "wave18_a15ext_ceramic_vase_01.bin",
        "licence": "proof/wave18_a15ext_LICENSE.md",
        "author": "James Ray Cock, Poly Haven, CC0 1.0",
        "hashes": {
            "wave18_a15ext_ceramic_vase_01_1k.gltf": (2735,
                "c744a4c37c9a73e1dbf69d5c70e768995369861d24fb70e7160c60ad4a64c0e5"),
            "wave18_a15ext_ceramic_vase_01.bin": (272656,
                "56ffadcafff3f56538d04b0b43c06c9704baeec2ac3ec286ef01c313c82906f0"),
        },
        "verts": 6590, "faces": 10296,
    },
    "barrel_03": {
        "gltf": OUT / "wave18_a06ext_assets/barrel_03_1k.gltf",
        "bin": OUT / "wave18_a06ext_assets/barrel_03.bin",
        "licence": "proof/wave18_a06ext_LICENSE.md",
        "author": "Serhii Khromov, Poly Haven, CC0 1.0",
        "hashes": {
            "barrel_03_1k.gltf": (2638,
                "80e2faf48b7423bb522b573e459d99c5656a16763285ec8268e957fc7d41f9b8"),
            "barrel_03.bin": (44872,
                "10f3202e9ac9acf8dd896f1562c64db58311ffef89efb402d8433e03ad486427"),
        },
        "verts": 1126, "faces": 1473,
    },
}

# (tag, ext, save kwargs, soup-exact?) -- all 16 native mesh variants
VARIANTS = [
    ("gltf", "gltf", {}, True), ("glb", "glb", {}, True),
    ("obj", "obj", {}, False),
    ("stl-binary", "stl", {"binary": True}, True),
    ("stl-ascii", "stl", {"binary": False}, False),
    ("ply-ascii", "ply", {"binary": False}, False),
    ("ply-binary", "ply", {"binary": True}, True),
    ("dae", "dae", {}, False), ("3ds", "3ds", {}, True),
    ("x3d", "x3d", {}, False), ("usda", "usda", {}, False),
    ("usdz", "usdz", {}, False), ("off", "off", {}, False),
    ("fbx-binary", "fbx", {"ascii": False}, True),
    ("fbx-ascii", "fbx", {"ascii": True}, True),
    ("abc", "abc", {}, True),
]
# measured channel preservation (normals, uvs, materials, face_mats)
PRESERVED = {
    "gltf": (1, 1, 1, 1), "glb": (1, 1, 1, 1), "obj": (1, 1, 1, 1),
    "stl-binary": (0, 0, 0, 0), "stl-ascii": (0, 0, 0, 0),
    "ply-ascii": (1, 1, 0, 0), "ply-binary": (1, 1, 0, 0),
    # wave38: DAE export now writes materials+face_mats (was (1,1,0,0))
    "dae": (1, 1, 1, 1), "3ds": (0, 0, 0, 0), "x3d": (1, 1, 0, 0),
    "usda": (1, 1, 1, 1), "usdz": (1, 1, 1, 1), "off": (1, 0, 0, 0),
    "fbx-binary": (1, 1, 1, 1), "fbx-ascii": (1, 1, 1, 1),
    "abc": (1, 1, 0, 0),
}
PANEL_TAGS = ["gltf", "obj", "stl-binary", "ply-binary",
              "dae", "3ds", "usda", "fbx-binary"]


def independent_truth(gltf_path):
    """Decode POSITION/NORMAL/TEXCOORD_0/indices without formats.py."""
    doc = json.loads(Path(gltf_path).read_text())
    blob = (Path(gltf_path).parent / doc["buffers"][0]["uri"]).read_bytes()
    assert len(blob) == doc["buffers"][0]["byteLength"]
    comp = {5126: ("f", 4), 5123: ("H", 2), 5125: ("I", 4)}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}

    def accessor(i):
        acc = doc["accessors"][i]
        view = doc["bufferViews"][acc["bufferView"]]
        fmt, size = comp[acc["componentType"]]
        n = ncomp[acc["type"]]
        off = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", size * n)
        rows = [struct.unpack_from("<" + fmt * n, blob, off + r * stride)
                for r in range(acc["count"])]
        return acc, rows

    prim = doc["meshes"][0]["primitives"][0]
    assert len(doc["meshes"]) == 1 and len(doc["meshes"][0]["primitives"]) == 1
    pos_acc, pos = accessor(prim["attributes"]["POSITION"])
    _, nor = accessor(prim["attributes"]["NORMAL"])
    _, uv = accessor(prim["attributes"]["TEXCOORD_0"])
    _, idx = accessor(prim["indices"])
    faces = [tuple(idx[i][0] for i in range(j, j + 3))
             for j in range(0, len(idx), 3)]
    return {"doc": doc, "positions": pos, "normals": nor, "uvs": uv,
            "faces": faces, "pos_min": pos_acc["min"],
            "pos_max": pos_acc["max"],
            "generator": doc["asset"]["generator"],
            "images": [im.get("uri") for im in doc.get("images", [])],
            "materials": doc.get("materials", [])}


def soup(model):
    """Canonical sorted triangle soup (float64), order-independent."""
    v = np.asarray(model.vertices, dtype=np.float64)
    f = np.asarray(model.faces, dtype=np.int64)
    tris = v[f]                                   # (faces, 3, 3)
    tris = np.sort(tris, axis=1)                  # sort corners per tri
    order = np.lexsort(tris.reshape(len(tris), 9).T[::-1])
    return tris[order]


def area_volume(model):
    v = np.asarray(model.vertices, dtype=np.float64)
    f = np.asarray(model.faces, dtype=np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    return float(area), float(vol)


def corner_rows(model):
    """All face corners as (pos3, normal3, uv2) rows, lex-sorted.

    Per-corner (not per-vertex sorted tuples): seam vertices share a
    position but differ in normal/UV, and lexicographic pairing of
    near-duplicate normals alone flips pairs (barrel false err 1.94).
    Missing channels are NaN rows."""
    v = np.asarray(model.vertices, dtype=np.float64)
    f = np.asarray(model.faces, dtype=np.int64).ravel()
    pos = v[f]
    nor = (np.asarray(model.normals, dtype=np.float64)[f]
           if len(model.normals) == len(model.vertices)
           else np.full_like(pos, np.nan))
    uv = (np.asarray(model.uvs, dtype=np.float64)[f]
          if len(model.uvs) == len(model.vertices)
          else np.full((len(f), 2), np.nan))
    rows = np.hstack([pos, nor, uv])
    return rows[np.lexsort(rows.T[::-1])]


def corner_channel_errs(base_rows, model):
    rows = corner_rows(model)
    if rows.shape != base_rows.shape:
        return None, None
    d = np.abs(rows - base_rows)
    nor = None if np.isnan(d[:, 3:6]).all() else float(np.nanmax(d[:, 3:6]))
    uv = None if np.isnan(d[:, 6:8]).all() else float(np.nanmax(d[:, 6:8]))
    return nor, uv


def roundtrip(model, base_soup, base_corners, base_area, base_vol, directory):
    rows = {}
    for tag, ext, kwargs, exact in VARIANTS:
        path = Path(directory) / f"{tag}.{ext}"
        t0 = time.perf_counter()
        F.save_model(model, path, **kwargs)
        back = F.load_model(path)
        secs = time.perf_counter() - t0
        s = soup(back)
        soup_diff = (float(np.abs(s - base_soup).max())
                     if s.shape == base_soup.shape else None)
        area, vol = area_volume(back)
        _nerr, _uerr = corner_channel_errs(base_corners, back)
        lo, hi = back.bounds()
        blo, bhi = model.bounds()
        rows[tag] = {
            "file_bytes": path.stat().st_size,
            "roundtrip_s": round(secs, 3),
            "vertices": back.vertex_count, "faces": back.face_count,
            "soup_max_diff_m": soup_diff, "soup_exact_expected": exact,
            "bounds_max_err_m": float(max(
                max(abs(lo[i] - blo[i]), abs(hi[i] - bhi[i]))
                for i in range(3))),
            "area_rel_err": abs(area - base_area) / base_area,
            "volume_rel_err": abs(vol - base_vol) / abs(base_vol),
            "normal_max_err": _nerr, "uv_max_err": _uerr,
            "preserved": [int(bool(back.normals)), int(bool(back.uvs)),
                          int(bool(back.materials)),
                          int(bool(back.face_materials))],
            "materials": len(back.materials),
            "material0": ({"name": back.materials[0].get("name"),
                           "metallic": back.materials[0].get("metallic"),
                           "roughness": back.materials[0].get("roughness"),
                           "has_base_color_texture": back.materials[0].get(
                               "has_base_color_texture")}
                          if back.materials else None),
            "images_after": back.metadata.get("images"),
            "_model": back,
        }
    return rows


def audit():
    started = datetime.now(IST)
    t_wall = time.perf_counter()
    report = {"wave": "wave19 A17 formats external fidelity",
              "budget_predeclared": {"wall_s_max": 180.0,
                                     "peak_rss_mib_max": 700.0,
                                     "freeze_heavy_before": "08:00 IST"},
              "models": {}, "checks": {}}
    panels = {}
    with tempfile.TemporaryDirectory() as td:
        for name, spec in MODELS.items():
            hashes_ok = True
            for fname, (nbytes, sha) in spec["hashes"].items():
                raw = (spec["gltf"].parent / fname).read_bytes()
                hashes_ok &= (len(raw) == nbytes
                              and hashlib.sha256(raw).hexdigest() == sha)
            truth = independent_truth(spec["gltf"])
            model = F.load_model(spec["gltf"])
            raw_n = np.asarray(truth["normals"], dtype=np.float64)
            got_n = np.asarray(model.normals, dtype=np.float64)
            exact = {
                "positions": [tuple(v) for v in model.vertices]
                             == [tuple(v) for v in truth["positions"]],
                "uvs": [tuple(v) for v in model.uvs]
                       == [tuple(v) for v in truth["uvs"]],
                "faces_order": [tuple(f) for f in model.faces]
                               == truth["faces"],
                "bounds_eq_accessor_minmax":
                    list(model.bounds()[0]) == truth["pos_min"]
                    and list(model.bounds()[1]) == truth["pos_max"],
                # import renormalises normals: measured, not exact
                "normal_import_renorm_max_err":
                    float(np.abs(raw_n - got_n).max()),
                "raw_normal_len_min": float(np.linalg.norm(raw_n, axis=1).min()),
                "raw_normal_len_max": float(np.linalg.norm(raw_n, axis=1).max()),
                "loaded_normal_len_err_max": float(np.abs(
                    np.linalg.norm(got_n, axis=1) - 1.0).max()),
            }
            base_soup = soup(model)
            base_area, base_vol = area_volume(model)
            sub = Path(td) / name
            sub.mkdir()
            rows = roundtrip(model, base_soup, corner_rows(model),
                             base_area, base_vol, sub)
            panels[name] = {tag: rows[tag].pop("_model")
                            for tag in PANEL_TAGS}
            for tag in rows:
                rows[tag].pop("_model", None)
            report["models"][name] = {
                "author_licence": spec["author"],
                "licence_record": spec["licence"],
                "generator": truth["generator"],
                "hashes_match_licence_record": bool(hashes_ok),
                "vertices": model.vertex_count, "faces": model.face_count,
                "expected": [spec["verts"], spec["faces"]],
                "bounds_m": model.bounds(),
                "area_m2": base_area, "signed_volume_m3": base_vol,
                "images_in_bundle": truth["images"],
                "material0_in": model.materials[0],
                "independent_decode_exact": exact,
                "roundtrips": rows,
            }
        # cross-format chain on the vase
        vase = F.load_model(MODELS["ceramic_vase_01"]["gltf"])
        base = soup(vase)
        cur, chain = vase, []
        for ext, kwargs in [("obj", {}), ("glb", {}), ("usda", {}),
                            ("fbx", {}), ("ply", {"binary": True}),
                            ("dae", {})]:
            p = Path(td) / f"chain.{ext}"
            F.save_model(cur, p, **kwargs)
            cur = F.load_model(p)
            chain.append({"step": ext, "vertices": cur.vertex_count,
                          "faces": cur.face_count,
                          "soup_max_diff_vs_external_m":
                              float(np.abs(soup(cur) - base).max())})
        report["chain_vase_obj_glb_usda_fbx_plybin_dae"] = chain
        refusals = []
        for fname, blob in (("x.blend", b"BLENDER-v405" + b"\0" * 256),
                            ("x.usdc", b"PXR-USDC" + b"\0" * 64),
                            ("x.abc", b"\x89HDF\r\n\x1a\n" + b"\0" * 64)):
            p = Path(td) / fname
            p.write_bytes(blob)
            try:
                F.load_model(p)
                refusals.append({"file": fname, "result": "LOADED?!"})
            except F.FormatUnavailable as e:
                refusals.append({"file": fname,
                                 "result": "FormatUnavailable",
                                 "message": str(e)[:100]})
        report["refusals"] = refusals

    checks = {}
    for name, m in report["models"].items():
        rows = m["roundtrips"]
        checks[f"{name}_hashes"] = m["hashes_match_licence_record"]
        checks[f"{name}_counts"] = [m["vertices"], m["faces"]] == m["expected"]
        ex = m["independent_decode_exact"]
        checks[f"{name}_independent_decode_exact"] = (
            ex["positions"] and ex["uvs"] and ex["faces_order"]
            and ex["bounds_eq_accessor_minmax"]
            and ex["normal_import_renorm_max_err"] <= 1e-4
            and ex["loaded_normal_len_err_max"] <= 1e-6)
        checks[f"{name}_all16_faces_kept"] = all(
            r["faces"] == m["faces"] for r in rows.values())
        checks[f"{name}_binary_soup_exact"] = all(
            r["soup_max_diff_m"] == 0.0 for r in rows.values()
            if r["soup_exact_expected"])
        checks[f"{name}_text_soup_le_1e-8m"] = all(
            r["soup_max_diff_m"] <= 1e-8 for r in rows.values()
            if not r["soup_exact_expected"])
        checks[f"{name}_area_volume_rel_le_1e-6"] = all(
            r["area_rel_err"] <= 1e-6 and r["volume_rel_err"] <= 1e-6
            for r in rows.values())
        checks[f"{name}_preserved_table_as_measured"] = all(
            tuple(rows[tag]["preserved"]) == PRESERVED[tag]
            for tag in PRESERVED)
        checks[f"{name}_normal_uv_err_le_1e-6_where_kept"] = all(
            (r["normal_max_err"] is None or r["normal_max_err"] <= 1e-6)
            and (r["uv_max_err"] is None or r["uv_max_err"] <= 1e-6)
            for r in rows.values())
        checks[f"{name}_texture_images_dropped_everywhere"] = all(
            (r["images_after"] in (None, 0)) for r in rows.values())
    checks["chain_drift_le_1e-8m"] = all(
        s["soup_max_diff_vs_external_m"] <= 1e-8
        for s in report["chain_vase_obj_glb_usda_fbx_plybin_dae"])
    checks["refusals_all_format_unavailable"] = all(
        r["result"] == "FormatUnavailable" for r in report["refusals"])
    wall = time.perf_counter() - t_wall
    rss = round(max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
                / 1024.0, 1)
    finished = datetime.now(IST)
    checks["wall_within_budget"] = wall <= 180.0
    checks["peak_rss_within_budget"] = rss <= 700.0
    checks["freeze_heavy_before_0800_ist"] = finished.hour < 8
    report["measured"] = {"wall_s": round(wall, 2), "peak_rss_mib": rss,
                          "started_ist": started.isoformat(timespec="seconds"),
                          "finished_ist": finished.isoformat(timespec="seconds")}
    report["checks"] = checks
    report["all_checks_pass"] = all(checks.values())
    report["honest_limits"] = [
        "External truth = 2 Poly Haven CC0 glTF bundles (Blender-exported); "
        "no Blender/pxr/trimesh/assimp binary here, so re-exported files "
        "are verified by Ashen's own reader + canonical soup maths, not "
        "by a third-party importer. FBX/Alembic SDK interop unverified.",
        "Texture images (diffuse/normal/ARM, 3 per bundle) dropped by "
        "every re-export incl. glTF/GLB; material factors only.",
        "DAE/PLY/ABC/X3D/OFF/STL/3DS carry no material in this subset; "
        "STL+3DS drop normals+UVs; OFF drops UVs; FBX metallic 1->0.",
        "BVH excluded (skeleton-only, these are meshes); .blend/USDC/"
        "HDF5-Alembic refused, never faked.",
        "Soup diff is order-independent geometry only; vertex order / "
        "index identity legitimately changes in OBJ/DAE/FBX/STL.",
    ]
    return report, panels


def contact_sheet(panels, report):
    """Numpy vertex splat (far->near), colour = UV, grey = UV lost."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    small = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    pw, ph = 320, 360
    sheet = Image.new("RGB", (pw * 8, ph * 2 + 44), (16, 18, 24))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), "Wave19 A17 external fidelity: colour = UV (grey = "
            "UV lost)   N/UV/M = normals/UVs/material kept",
            font=font, fill=(235, 240, 250))
    for row, (name, by_tag) in enumerate(panels.items()):
        for col, tag in enumerate(PANEL_TAGS):
            m = by_tag[tag]
            ox, oy = col * pw, 44 + row * ph
            v = np.asarray(m.vertices, dtype=np.float64)
            lo, hi = v.min(0), v.max(0)
            sc = min((pw - 40) / max(hi[0] - lo[0], 1e-9),
                     (ph - 95) / max(hi[1] - lo[1], 1e-9))
            px = (pw / 2 + (v[:, 0] - (lo[0] + hi[0]) / 2) * sc).astype(int)
            py = (ph - 55 - (v[:, 1] - lo[1]) * sc).astype(int)
            if m.uvs and len(m.uvs) == len(m.vertices):
                uv = np.clip(np.asarray(m.uvs), 0, 1)
                cols = np.stack([uv[:, 0] * 255, np.full(len(v), 90.0),
                                 uv[:, 1] * 255], axis=1).astype(np.uint8)
            else:
                cols = np.tile(np.array([120, 125, 135], np.uint8),
                               (len(v), 1))
            if len(m.faces) < 3000:
                # sparse ring topology (barrel): filled faces, far first
                f = np.asarray(m.faces)
                for fi in np.argsort(v[f][:, :, 2].mean(1)):
                    idx = f[fi]
                    c = tuple(int(x) for x in cols[idx].mean(0))
                    dr.polygon([(ox + int(px[i]), oy + int(py[i]))
                                for i in idx], fill=c)
            else:
                img = np.tile(np.array([16, 18, 24], np.uint8), (ph, pw, 1))
                order = np.argsort(v[:, 2])           # far first
                px, py, cols = px[order], py[order], cols[order]
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        x = np.clip(px + dx, 0, pw - 1)
                        y = np.clip(py + dy, 0, ph - 1)
                        img[y, x] = cols
                sheet.paste(Image.fromarray(img), (ox, oy))
            dr.rectangle([ox + 3, oy + 3, ox + pw - 4, oy + ph - 4],
                         outline=(90, 95, 115))
            r = report["models"][name]["roundtrips"][tag]
            keep = "".join(k if r["preserved"][i] else "-"
                           for i, k in enumerate("NUM"))
            dr.text((ox + 10, oy + 8), f"{name} {tag}", font=font,
                    fill=(235, 240, 250))
            dr.text((ox + 10, oy + 30),
                    f"v={r['vertices']} f={r['faces']} keep={keep} "
                    f"soup={r['soup_max_diff_m']:.0e}m",
                    font=small, fill=(170, 200, 255))
    sheet.save(OUT / (P + "contact.png"))


def main():
    report, panels = audit()
    contact_sheet(panels, report)
    (OUT / (P + "proof.json")).write_text(json.dumps(report, indent=2) + "\n")
    for name, m in report["models"].items():
        print(f"{name}: {m['vertices']}v/{m['faces']}f exact="
              f"{m['independent_decode_exact']['positions']} "
              f"area={m['area_m2']:.6f} vol={m['signed_volume_m3']:.6f}")
        for tag, r in m["roundtrips"].items():
            print(f"  {tag:11} {r['file_bytes']:8}B v={r['vertices']:6} "
                  f"soup={r['soup_max_diff_m']:.2e} keep={r['preserved']} "
                  f"nerr={r['normal_max_err']} uverr={r['uv_max_err']}")
    print("chain:", [(s["step"], s["soup_max_diff_vs_external_m"])
                      for s in report["chain_vase_obj_glb_usda_fbx_plybin_dae"]])
    print(json.dumps({"measured": report["measured"],
                      "checks": report["checks"],
                      "all_checks_pass": report["all_checks_pass"]},
                     indent=2))
    assert report["all_checks_pass"], report["checks"]


if __name__ == "__main__":
    main()
