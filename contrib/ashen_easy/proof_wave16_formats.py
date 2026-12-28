"""Wave16 formats proof: hero -> glTF/GLB/OBJ+MTL/USDA/USDZ ->
re-import -> render each re-import + measured fidelity.

Run: python3 contrib/ashen_easy/proof_wave16_formats.py
Outputs proof/wave16_formats_hero.png, wave16_formats.json,
wave16_formats.md.  Every number measured in this run.

Honesty: no Blender, pxr (USD), trimesh or assimp in this
environment (probed below and recorded), so no file here was
exported/validated by those tools; fixtures are spec/exporter-layout
hand-authored and the writers are checked against the format specs
(glTF 2.0 alignment/extensions, USDZ 64-byte alignment, USDA
subdivisionScheme, OBJ/MTL).  FBX/.blend are never faked.
"""
import importlib.util
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import formats as F                       # noqa: E402
from PIL import Image, ImageDraw         # noqa: E402


def _add(v, f, fm, nv, nf, mat):
    base = len(v)
    v.extend(nv)
    f.extend(tuple(i + base for i in face) for face in nf)
    fm.extend([mat] * len(nf))


def _cyl(r0, r1, y0, y1, seg=28):
    v, f = [], []
    for y, r in ((y0, r0), (y1, r1)):
        v += [(r * math.cos(2 * math.pi * i / seg), y,
               r * math.sin(2 * math.pi * i / seg)) for i in range(seg)]
    for i in range(seg):
        j = (i + 1) % seg
        f += [(i, seg + i, seg + j), (i, seg + j, j)]
    cb, ct = len(v), len(v) + 1
    v += [(0, y0, 0), (0, y1, 0)]
    for i in range(seg):
        j = (i + 1) % seg
        f += [(cb, j, i), (ct, seg + i, seg + j)]
    return v, f


def _cone(r, y0, y1, seg=28):
    v = [(r * math.cos(2 * math.pi * i / seg), y0,
          r * math.sin(2 * math.pi * i / seg)) for i in range(seg)]
    apex, cb = len(v), len(v) + 1
    v += [(0, y1, 0), (0, y0, 0)]
    f = []
    for i in range(seg):
        j = (i + 1) % seg
        f += [(i, apex, j), (cb, j, i)]
    return v, f


def _sphere(c, r, seg=20, rings=12):
    v, f = [], []
    for ri in range(rings + 1):
        phi = math.pi * ri / rings
        for si in range(seg):
            th = 2 * math.pi * si / seg
            v.append((c[0] + r * math.sin(phi) * math.cos(th),
                      c[1] + r * math.cos(phi),
                      c[2] + r * math.sin(phi) * math.sin(th)))
    for ri in range(rings):
        for si in range(seg):
            a, b = ri * seg + si, ri * seg + (si + 1) % seg
            f += [(a, a + seg, b + seg), (a, b + seg, b)]
    return v, f


def _box(cx, cy, cz, sx, sy, sz, rot_y=0.0):
    raw = [(x, y, z) for x in (-sx/2, sx/2) for y in (-sy/2, sy/2)
           for z in (-sz/2, sz/2)]
    co, si = math.cos(rot_y), math.sin(rot_y)
    v = [(cx + x * co + z * si, cy + y, cz - x * si + z * co)
         for x, y, z in raw]
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v, f


def hero():
    v, f, fm = [], [], []
    _add(v, f, fm, *_cyl(0.55, 0.42, -1.1, 0.9), 0)        # body
    _add(v, f, fm, *_cone(0.42, 0.9, 1.85), 1)             # nose
    _add(v, f, fm, *_sphere((0, 0.45, 0.48), 0.26), 2)     # window
    _add(v, f, fm, *_cyl(0.22, 0.42, -1.55, -1.1), 3)      # bell
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.5
        _add(v, f, fm, *_box(0.72 * math.cos(a), -0.95, 0.72 * math.sin(a),
                             0.55, 0.95, 0.09, rot_y=-a), 1)  # fins
    m = F.Model(v, f, name="wave16_hero", face_materials=fm, materials=[
        {"name": "Hull White", "base_color": [0.85, 0.87, 0.9, 1],
         "metallic": 0.1, "roughness": 0.35},
        {"name": "Signal Red", "base_color": [0.8, 0.08, 0.06, 1],
         "metallic": 0.0, "roughness": 0.45, "alpha_mode": "MASK",
         "alpha_cutoff": 0.33, "double_sided": True},
        {"name": "Window Glow", "base_color": [0.1, 0.35, 0.7, 0.85],
         "metallic": 0.4, "roughness": 0.15, "emissive": [0.05, 0.2, 0.5],
         "emissive_strength": 2.5},
        {"name": "Bell Steel", "base_color": [0.35, 0.37, 0.4, 1],
         "metallic": 0.9, "roughness": 0.3}])
    m.normals = m.computed_normals()
    m.uvs = [((x + 1.2) / 2.4, (y + 1.6) / 3.5) for x, y, z in v]
    m.colors = [(0.75 + 0.25 * math.sin(y * 2), 0.85, 1.0, 1.0)
                for x, y, z in v]
    return m


def render(model, w=420, h=420):
    """Painter's-algorithm shaded render of the model as imported:
    material base colour x vertex colour x NdotL + emissive."""
    img = Image.new("RGB", (w, h), (16, 18, 24))
    dr = ImageDraw.Draw(img)
    ay, ax = 0.65, 0.32
    cy, sy, cx, sx = math.cos(ay), math.sin(ay), math.cos(ax), math.sin(ax)

    def proj(p):
        x, y, z = p
        x, z = x * cy + z * sy, -x * sy + z * cy
        y, z = y * cx - z * sx, y * sx + z * cx
        s = min(w, h) / 4.4
        return (w / 2 + x * s, h / 2 - y * s, z)

    light = (0.45, 0.75, 0.55)
    tris = []
    for fi, (a, b, c) in enumerate(model.faces):
        pa, pb, pc = (proj(model.vertices[i]) for i in (a, b, c))
        depth = (pa[2] + pb[2] + pc[2]) / 3
        n = model.normals[a] if model.normals else (0, 0, 1)
        nx, nz = n[0] * cy + n[2] * sy, -n[0] * sy + n[2] * cy
        ny, nz = n[1] * cx - nz * sx, n[1] * sx + nz * cx
        diff = max(0.0, nx * light[0] + ny * light[1] + nz * light[2])
        mat = (model.materials[model.face_materials[fi]]
               if model.face_materials
               and model.face_materials[fi] is not None else {})
        bc = (list(mat.get("base_color", [0.8, 0.8, 0.8])) + [1])[:3]
        em = (list(mat.get("emissive", [0, 0, 0])) + [0, 0, 0])[:3]
        es = float(mat.get("emissive_strength", 1.0))
        vc = model.colors[a][:3] if model.colors else (1, 1, 1)
        col = tuple(min(255, int(255 * (bc[k] * vc[k]
                                        * (0.32 + 0.78 * diff)
                                        + em[k] * es * 0.35)))
                    for k in range(3))
        tris.append((depth, [pa[:2], pb[:2], pc[:2]], col))
    for _, pts, col in sorted(tris, key=lambda t: t[0]):
        dr.polygon(pts, fill=col)
    return img


def main():
    env = {name: bool(importlib.util.find_spec(name))
           for name in ("pxr", "trimesh", "assimp", "pyassimp")}
    env["blender_binary"] = shutil.which("blender")
    env["usdcat_binary"] = shutil.which("usdcat")
    src = hero()
    panels = [("original", src)]
    rows = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for ext in ("gltf", "glb", "obj", "usda", "usdz"):
            p = d / f"wave16_hero.{ext}"
            F.save_model(src, p)
            back = F.load_model(p)
            panels.append((f"{ext} re-import", back))
            rep = F.fidelity_report(src, back)
            rows[ext] = {
                "file_bytes": p.stat().st_size,
                "sidecar_mtl_bytes": ((d / "wave16_hero.mtl").stat().st_size
                                      if ext == "obj" else None),
                "vertices": back.vertex_count, "faces": back.face_count,
                "materials": [m["name"] for m in back.materials],
                "position_max_error": rep["positions"]["max_error"],
                "normal_max_error": rep["normals"]["max_error"],
                "uv_max_error": rep["uvs"]["max_error"],
                "color_max_error": rep["colors"]["max_error"],
                "area_error": rep["area_error"],
                "volume_error": rep["volume_error"],
                "face_material_agreement": rep["face_material_agreement"],
                "emissive_strength_window": back.materials[2].get(
                    "emissive_strength", 1.0),
                "alpha_cutoff_red": back.materials[1].get(
                    "alpha_cutoff"),
                "material_base_color_max_error": max(
                    (m.get("base_color_max_error", 0)
                     for m in rep["materials"]), default=None)}
        # cross-format chain: glTF -> OBJ -> USDA, fidelity vs original
        chain = F.load_model(d / "wave16_hero.gltf")
        F.save_model(chain, d / "chain.obj")
        chain = F.load_model(d / "chain.obj")
        F.save_model(chain, d / "chain.usda")
        chain = F.load_model(d / "chain.usda")
        crep = F.fidelity_report(src, chain)
        rows["chain_gltf_obj_usda"] = {
            "vertices": chain.vertex_count, "faces": chain.face_count,
            "position_max_error": crep["positions"]["max_error"],
            "area_error": crep["area_error"],
            "face_material_agreement": crep["face_material_agreement"],
            "materials": [m["name"] for m in chain.materials]}
        refusals = {}
        for fname, blob in (("x.blend", b"BLENDER-v405" + b"\0" * 256),
                            ("x.usdc", b"PXR-USDC" + b"\0" * 64)):
            (d / fname).write_bytes(blob)
            try:
                F.load_model(d / fname)
                refusals[fname] = "LOADED (fake!)"
            except F.FormatUnavailable as e:
                refusals[fname] = f"FormatUnavailable: {e}"
    # contact sheet, 3x2
    pw, ph = 420, 460
    sheet = Image.new("RGB", (pw * 3, ph * 2), (16, 18, 24))
    dr = ImageDraw.Draw(sheet)
    for i, (label, model) in enumerate(panels):
        ox, oy = (i % 3) * pw, (i // 3) * ph
        sheet.paste(render(model), (ox, oy + 40))
        dr.text((ox + 14, oy + 12), label, fill=(235, 240, 255))
        dr.text((ox + 14, oy + ph - 22),
                f"v={model.vertex_count} f={model.face_count} "
                f"mats={len(model.materials)} cols={len(model.colors)}",
                fill=(160, 175, 200))
    proof = HERE / "proof"
    proof.mkdir(exist_ok=True)
    sheet.save(proof / "wave16_formats_hero.png")
    out = {"hero": {"vertices": src.vertex_count, "faces": src.face_count,
                    "materials": [m["name"] for m in src.materials]},
           "environment": env,
           "limits": [
               "No Blender/pxr/trimesh/assimp here: nothing was "
               "exported or validated by them; writers checked "
               "against the glTF 2.0 / USD / USDZ / OBJ-MTL specs "
               "and hand-authored exporter-layout fixtures.",
               "OBJ vertex colours are RGB-only (alpha not carried); "
               "USD material names are identifier-normalised "
               "(spaces -> _); glTF groups faces per material "
               "primitive (face order changes, assignment kept).",
               ".blend/USDC refuse (FormatUnavailable), never faked; "
               "FBX untouched this wave.",
               "Emissive strength (2.5) and alphaCutoff (0.33) are "
               "glTF-only here: OBJ/MTL and UsdPreviewSurface have "
               "no standard field, so those panels render the "
               "window darker (measured in roundtrips rows)."],
           "roundtrips": rows, "refusals": refusals,
           "contact_sheet": "proof/wave16_formats_hero.png"}
    (proof / "wave16_formats.json").write_text(json.dumps(out, indent=2) + "\n")
    md = ["# Wave16 formats — glTF/USD/OBJ fidelity", "",
          f"Hero: {src.vertex_count} verts, {src.face_count} faces, "
          f"{len(src.materials)} materials. Environment: "
          + ", ".join(f"{k}={v}" for k, v in env.items()) + ".", "",
          "| format | bytes | v/f | pos err | colour err | area err | "
          "face-mat agree |", "|---|---|---|---|---|---|---|"]
    for ext, r in rows.items():
        md.append(f"| {ext} | {r.get('file_bytes', '-')} | "
                  f"{r['vertices']}/{r['faces']} | "
                  f"{r['position_max_error']:.3g} | "
                  f"{r.get('color_max_error', float('nan')):.3g} | "
                  f"{r['area_error']:.3g} | "
                  f"{r['face_material_agreement']:.3f} |")
    md += ["", "Limits:"] + [f"- {x}" for x in out["limits"]] + [
        "", "Refusals:"] + [f"- {k}: {v}" for k, v in refusals.items()]
    (proof / "wave16_formats.md").write_text("\n".join(md) + "\n")
    print(json.dumps(out, indent=2))
    for ext in ("gltf", "glb", "obj", "usda", "usdz"):
        r = rows[ext]
        assert r["position_max_error"] < 1e-5, (ext, r)
        assert r["face_material_agreement"] == 1.0, (ext, r)
        assert r["faces"] == src.face_count, (ext, r)


if __name__ == "__main__":
    main()
