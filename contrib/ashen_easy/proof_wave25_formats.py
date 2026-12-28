"""Wave25 FORMATS proof (LIGHT, 640x360 contact + JSON).

Closes, with real asserts first and drawn output second:
- detect magic (binary + text signatures override wrong extension)
- unknown / missing / bad-export / corrupt errors (never faked)
- glTF+GLB materials+textures, OBJ quad/groups, USD materials+anim
- asset relink/search across folders (ambiguous never guessed)
- IO timing (20k-tri grid, median of 3, save+load per format)

Candidate rows = frozen CHECKLIST-FINAL rows not claimed by any
earlier proof/*.json (checked 2026-12-28); already-claimed rows are
re-verified and listed separately, never double-counted.
Writes proof/wave25_formats.png + proof/wave25_formats.json.
Run: python3 proof_wave25_formats.py
"""
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw  # noqa: E402

import assets as A  # noqa: E402
import formats as F  # noqa: E402
import usd_abc  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
     (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FC = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
      (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
MAT_COLS = [(230, 60, 50), (60, 90, 230), (120, 120, 120)]


def cube():
    m = F.Model(list(V), list(FC), name="cube")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    m.materials = [
        {"name": "RedMetal", "base_color": [1, 0, 0, 1], "metallic": 0.9,
         "roughness": 0.25, "base_color_texture": "textures/red.png",
         "normal_texture": "textures/red_n.png"},
        {"name": "BlueMatte", "base_color": [0, 0, 1, 1], "metallic": 0.0,
         "roughness": 0.8}]
    m.face_materials = [0] * 6 + [1] * 5 + [None]  # last face unassigned
    return m


def err(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - proof records real errors
        return f"{type(e).__name__}: {e}"
    raise AssertionError("expected an error, got success (faked?)")


def draw_cube(d, model, box):
    pts2 = [(v[0] + v[2] * 0.45, v[1] + v[2] * 0.3) for v in model.vertices]
    xs = [p[0] for p in pts2]; ys = [p[1] for p in pts2]
    x0, y0, x1, y1 = box
    s = min((x1 - x0) / (max(xs) - min(xs)), (y1 - y0) / (max(ys) - min(ys)))
    pts = [(x0 + (p[0] - min(xs)) * s, y1 - (p[1] - min(ys)) * s)
           for p in pts2]
    order = sorted(range(len(model.faces)),
                   key=lambda i: sum(model.vertices[j][2]
                                     for j in model.faces[i]))
    for i in order:
        f = model.faces[i]
        slot = model.face_materials[i] if model.face_materials else None
        col = MAT_COLS[slot] if slot is not None else MAT_COLS[2]
        d.polygon([pts[f[0]], pts[f[1]], pts[f[2]]], fill=col,
                  outline=(240, 240, 240))


def main():
    t0 = time.time()
    checks = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = cube()

        # --- glTF/GLB materials+textures+slots roundtrip -------------
        rt = {}
        for ext in ("gltf", "glb", "usda", "usdz", "obj"):
            F.save_model(m, d / f"cube.{ext}")
            r = F.load_model(d / f"cube.{ext}")
            assert (r.vertex_count, r.face_count) == (8, 12), ext
            assert [x["name"] for x in r.materials] == ["RedMetal", "BlueMatte"], ext
            assert r.materials[0]["base_color_texture"] == "textures/red.png", ext
            assert r.face_materials == [0] * 6 + [1] * 5 + [None], (ext, r.face_materials)
            rt[ext] = r
        assert rt["gltf"].materials[0]["normal_texture"] == "textures/red_n.png"
        assert rt["gltf"].materials[0]["metallic"] == 0.9
        assert rt["usda"].materials[0]["shader"] == "UsdPreviewSurface"
        doc = json.loads((d / "cube.gltf").read_text())
        assert doc["images"][0]["uri"] == "textures/red.png"
        assert doc["textures"] and doc["samplers"]
        usda_text = (d / "cube.usda").read_text()
        assert "UsdUVTexture" in usda_text and "@textures/red.png@" in usda_text
        checks["materials_textures_slots"] = {
            ext: {"materials": [x["name"] for x in r.materials],
                  "tex0": r.materials[0].get("base_color_texture"),
                  "face_materials": r.face_materials}
            for ext, r in rt.items()}

        # --- detect magic: binary + text override wrong extension ----
        (d / "actually_glb.obj").write_bytes((d / "cube.glb").read_bytes())
        (d / "actually_gltf.obj").write_bytes((d / "cube.gltf").read_bytes())
        (d / "actually_usda.txt").write_bytes((d / "cube.usda").read_bytes())
        (d / "noext").write_bytes((d / "cube.glb").read_bytes())
        detect = {n: F.detect_format(d / n) for n in
                  ("actually_glb.obj", "actually_gltf.obj",
                   "actually_usda.txt", "noext")}
        assert detect == {"actually_glb.obj": "glb",
                          "actually_gltf.obj": "gltf",
                          "actually_usda.txt": "usda", "noext": "glb"}, detect
        assert F.load_model(d / "actually_glb.obj").face_count == 12
        checks["detect_magic"] = detect

        # --- OBJ quad / negative indices / groups ---------------------
        (d / "quad.obj").write_text(
            "o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\n"
            "g top\nf -4//1 -3//1 -2//1 -1//1\n"
            "g side\nf -4//1 -1//1 -2//1\n")
        q = F.load_model(d / "quad.obj")
        assert q.face_count == 3 and q.vertex_count == 4  # quad fan = 2 tris
        assert q.metadata["groups"] == ["Quad", "top", "side"], q.metadata
        checks["obj_quad_groups"] = {"faces": q.face_count,
                                     "groups": q.metadata["groups"]}

        # --- USD animation: timeSamples interpolate + clamp -----------
        spec = {"name": "Hero", "type": "Mesh",
                "points": [(0, 0, 0), (1, 0, 0), (1, 1, 0)],
                "counts": [3], "indices": [0, 1, 2],
                "time_samples": {"xformOp:translate":
                                 {1: (0, 0, 0), 13: (12, 0, 0)}}}
        (d / "anim.usda").write_text(usd_abc.build_usda(spec))
        xs = {}
        for t in (1, 7, 13, 99):
            mm = F.load_model(d / "anim.usda", time=t)
            xs[t] = round(mm.bounds()[0][0], 6)
        assert xs == {1: 0.0, 7: 6.0, 13: 12.0, 99: 12.0}, xs  # clamp at end
        checks["usd_animation_time_samples_x"] = xs

        # --- errors: unknown / missing / bad export / corrupt ---------
        (d / "mystery.qqzz").write_bytes(b"hello world, not a model")
        (d / "bad.glb").write_bytes(b"glTFjunkjunk")
        errors = {
            "unknown_format": err(lambda: F.load_model(d / "mystery.qqzz")),
            "unknown_detect": err(lambda: F.detect_format(d / "mystery.qqzz")),
            "missing_file": err(lambda: F.load_model(d / "nope.obj")),
            "bad_export": err(lambda: F.save_model(m, d / "x.qqzz")),
            "corrupt_glb": err(lambda: F.load_model(d / "bad.glb")),
        }
        assert "unknown 3D format" in errors["unknown_format"]
        assert "not found" in errors["missing_file"]
        assert "unknown export" in errors["bad_export"]
        checks["errors"] = {k: v[:110] for k, v in errors.items()}

        # --- assets: search + relink across folders -------------------
        lib_dir, bak1, bak2 = d / "lib", d / "bak1", d / "bak2"
        (lib_dir / "furniture").mkdir(parents=True)
        (bak1 / "deep").mkdir(parents=True); (bak2).mkdir()
        (lib_dir / "furniture" / "red_chair.obj").write_text("chair mesh v1")
        (lib_dir / "furniture" / "blue_table.glb").write_bytes(b"glTF table")
        (lib_dir / "wood.png").write_bytes(b"\x89PNG wood")
        lib = A.catalog(lib_dir)
        lib.add_tags("red_chair", ["hero", "interior"])
        found = A.find_assets(lib_dir, "red chiar")  # typo-tolerant
        assert [a.name for a in found] == ["red_chair"], found
        assert [a.name for a in lib.search(type="model")] == \
            ["blue_table", "red_chair"]
        # move chair into bak1/deep, duplicate table name into both baks
        shutil.move(str(lib_dir / "furniture" / "red_chair.obj"),
                    str(bak1 / "deep" / "red_chair.obj"))
        shutil.move(str(lib_dir / "furniture" / "blue_table.glb"),
                    str(bak1 / "blue_table.glb"))
        (bak2 / "blue_table.glb").write_bytes(b"XXXX table")  # same size: ambiguous
        report = lib.auto_relink(search_in=[bak1, bak2])
        assert [r["id"] for r in report["relinked"]] == \
            [lib.get("red_chair").id], report
        assert len(report["ambiguous"]) == 1  # table: never guessed
        assert lib.get("red_chair").exists(lib_dir)
        assert not lib.get("blue_table").exists(lib_dir)
        checks["assets"] = {
            "find_assets_typo": [a.name for a in found],
            "search_models": [a.name for a in lib.search(type="model")],
            "relinked": report["relinked"],
            "ambiguous": [a["path"] for a in report["ambiguous"]],
            "still_missing": report["still_missing"]}

        # --- IO timing: 20k-tri grid, median of 3 ----------------------
        n = 100
        verts = [(x / n, y / n, 0.0) for y in range(n + 1)
                 for x in range(n + 1)]
        faces = []
        for y in range(n):
            for x in range(n):
                a = y * (n + 1) + x; b = a + 1; c = a + n + 1; e = c + 1
                faces += [(a, b, e), (a, e, c)]
        grid = F.Model(verts, faces, name="grid20k")
        grid.normals = grid.computed_normals()
        grid.uvs = [(v[0], v[1]) for v in verts]
        timing = {}
        for ext in ("obj", "glb", "gltf", "usda", "fbx", "stl", "ply"):
            saves, loads = [], []
            for _ in range(3):
                p = d / f"grid.{ext}"
                t = time.perf_counter(); F.save_model(grid, p)
                saves.append(time.perf_counter() - t)
                t = time.perf_counter(); r = F.load_model(p)
                loads.append(time.perf_counter() - t)
            assert r.face_count == len(faces), (ext, r.face_count)
            timing[ext] = {"save_ms": round(statistics.median(saves) * 1e3, 2),
                           "load_ms": round(statistics.median(loads) * 1e3, 2),
                           "bytes": (d / f"grid.{ext}").stat().st_size}
        checks["io_timing_20k_tri_median3"] = timing

    # --- contact sheet 640x360 -----------------------------------------
    img = Image.new("RGB", (640, 360), (16, 18, 24))
    dr = ImageDraw.Draw(img)
    dr.text((12, 8), "Wave25 FORMATS  glTF/USD/OBJ materials+textures+slots",
            fill=(240, 240, 240))
    draw_cube(dr, rt["glb"], (12, 36, 200, 210))
    dr.text((12, 216), "GLB: red0 blue1 grey=None",
            fill=(150, 155, 165))
    draw_cube(dr, rt["usda"], (220, 36, 408, 210))
    dr.text((220, 216), "USDA: same slots+tex",
            fill=(150, 155, 165))
    lines = [
        f"detect: {detect}",
        f"obj quad fan faces={q.face_count} groups={q.metadata['groups']}",
        f"usd anim x@t1/7/13/99 = {list(xs.values())}",
        "errors: unknown/missing/bad-export/corrupt all raise",
        f"find_assets('red chiar') -> {[a.name for a in found]}",
        f"relink: 1 sure, {len(report['ambiguous'])} ambiguous (not guessed)",
    ]
    for i, ln in enumerate(lines):
        dr.text((12, 240 + i * 18), ln[:104], fill=(110, 230, 140))
    # timing bars (load ms, log-ish scale capped)
    dr.text((428, 36), "IO 20k tri load ms", fill=(240, 240, 240))
    ymax = max(v["load_ms"] for v in timing.values()) or 1
    for i, (ext, v) in enumerate(timing.items()):
        y = 58 + i * 22
        w = max(2, int(120 * v["load_ms"] / ymax))
        dr.rectangle([428, y, 428 + w, y + 12], fill=(80, 200, 255))
        dr.text((552, y), f"{ext} {v['load_ms']}", fill=(240, 240, 240))
    PROOF.mkdir(exist_ok=True)
    img.save(PROOF / "wave25_formats.png")

    candidates = [
        ("Format registry / detect", "unknown format error", "GAP"),
        ("glTF / GLB", "gltf materials textures", "GAP"),
        ("USD / USDA / USDZ", "usd materials", "GAP"),
        ("Native export roundtrip", "missing file error", "GAP"),
        ("Material slots & assignment", "unassigned default", "GAP"),
        ("Material slots & assignment", "slot on import", "GAP"),
        ("Material slots & assignment", "slot on export", "GAP"),
        ("Relink / fix missing", "search folders", "API+TEST, NO INSPECTED PROOF"),
        ("Asset API ease", "find_assets search", "API+TEST, NO INSPECTED PROOF"),
    ]
    out = {
        "wave": 25, "area": "formats+assets",
        "baseline_breadth": "740/1038", "baseline_advanced": "104/120",
        "proof_png": "wave25_formats.png", "checks": checks,
        "checks_all_true": True,
        "candidate_rows": [{"parent": p, "sub_feature": s,
                            "checklist_status_before": b,
                            "named_test": "tests/test_wave25_formats.py",
                            "proof_png": "wave25_formats.png"}
                           for p, s, b in candidates],
        "candidate_count": len(candidates),
        "reverified_not_double_counted": [
            "Format registry / detect | detect magic sniff (wave23)",
            "OBJ / STL / PLY | obj quad negative indices (wave23)",
            "OBJ / STL / PLY | obj groups (wave23)",
            "USD / USDA / USDZ | usd animation (already PASS)",
            "Native export roundtrip | bad export error (wave23)",
            "Relink / fix missing | relink manual auto (wave22)",
            "Relink / fix missing | ambiguous never guessed (wave22)",
            "Asset catalog scan | search ranking typos (wave22)"],
        "honest_limits": [
            "glTF/USD texture image bytes stay external (uri preserved, "
            "not embedded or decoded); bufferView: refs not re-emitted",
            "USD diffuseColor is replaced by the texture connection on "
            "export, so base_color reads white on re-import",
            "FBX/Alembic/Blend: native-basic subsets only, SDK interop "
            "unverified here; never faked"],
        "seconds": round(time.time() - t0, 2),
    }
    (PROOF / "wave25_formats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"candidates": len(candidates), "timing": timing,
                      "seconds": out["seconds"]}, indent=1))


if __name__ == "__main__":
    main()
