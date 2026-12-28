"""Formats external-truth proof: Blender-style fixtures vs known values.

Run: python3 contrib/ashen_easy/proof_formats_external.py
Writes proof/formats_external.json + proof/formats_external_contact.png
(8 panels: each imported model rasterised in XY with its material /
vertex colours; every number measured in this run).

Honesty: no Blender binary in this environment.  Fixtures are
hand-authored to Blender exporter layouts with analytic ground truth
(tests/test_formats_blender_style.py), not files exported by Blender
itself; Alembic Ogawa container encoding is ours from a hand spec.
.blend/USDC/HDF5-Alembic refuse (FormatUnavailable), never faked.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import formats as F                       # noqa: E402
import test_formats_blender_style as T    # noqa: E402


def area(m):
    total = 0.0
    for a, b, c in m.faces:
        pa, pb, pc = m.vertices[a], m.vertices[b], m.vertices[c]
        u = [pb[i] - pa[i] for i in range(3)]
        v = [pc[i] - pa[i] for i in range(3)]
        total += 0.5 * math.sqrt((u[1]*v[2]-u[2]*v[1])**2
                                 + (u[2]*v[0]-u[0]*v[2])**2
                                 + (u[0]*v[1]-u[1]*v[0])**2)
    return total


def load_all(d):
    out = {}
    out["gltf"] = F.load_model(T.write_blender_gltf(d))
    (d / "hero.obj").write_text(T.BLENDER_OBJ)
    (d / "hero.mtl").write_text(T.BLENDER_MTL)
    out["obj+mtl"] = F.load_model(d / "hero.obj")
    (d / "hero.usda").write_text(T.BLENDER_USDA)
    out["usda"] = F.load_model(d / "hero.usda")
    (d / "hero.fbx").write_text(T.BLENDER_FBX_ASCII)
    out["fbx-ascii"] = F.load_model(d / "hero.fbx")
    (d / "hero.dae").write_text(T.BLENDER_DAE)
    out["dae"] = F.load_model(d / "hero.dae")
    (d / "hero.stl").write_text(T.BLENDER_STL)
    out["stl"] = F.load_model(d / "hero.stl")
    # PLY + ABC via their test bodies' construction paths
    import struct
    import usd_abc as U
    header = (b"ply\nformat binary_little_endian 1.0\n"
              b"comment Created in Blender (style fixture)\n"
              b"element vertex 4\n"
              b"property float x\nproperty float y\nproperty float z\n"
              b"property float nx\nproperty float ny\nproperty float nz\n"
              b"property float s\nproperty float t\n"
              b"property uchar red\nproperty uchar green\n"
              b"property uchar blue\nproperty uchar alpha\n"
              b"element face 1\n"
              b"property list uchar uint vertex_indices\nend_header\n")
    verts = [((0, 0, 0), (0, 0), (255, 128, 0, 128)),
             ((2, 0, 0), (1, 0), (0, 255, 0, 255)),
             ((2, 1, 0), (1, 1), (0, 0, 255, 255)),
             ((0, 1, 0), (0, 1), (255, 255, 0, 255))]
    body = b"".join(struct.pack("<8f4B", *v, 0, 0, 1, *uv, *c)
                    for v, uv, c in verts)
    body += struct.pack("<B4I", 4, 0, 1, 2, 3)
    (d / "hero.ply").write_bytes(header + body)
    out["ply"] = F.load_model(d / "hero.ply")
    spec = [{"name": "Cube", "properties": [
        {"name": ".xform", "kind": "compound", "children": [
            {"name": "matrix", "kind": "array", "pod": "float64",
             "extent": 16,
             "samples": [[(0, 1, 0, 0, -1, 0, 0, 0,
                            0, 0, 1, 0, 0, 0, 3, 1)]]}]},
        {"name": ".geom", "kind": "compound", "children": [
            {"name": "P", "kind": "array", "pod": "float32", "extent": 3,
             "samples": [[(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)]]},
            {"name": "faceIndices", "kind": "array", "pod": "int32",
             "samples": [[0, 1, 2, 3]]},
            {"name": "faceCounts", "kind": "array", "pod": "int32",
             "samples": [[4]]},
            {"name": "N", "kind": "compound", "children": [
                {"name": "vals", "kind": "array", "pod": "float32",
                 "extent": 3, "samples": [[(1, 0, 0), (0, 1, 0)]]},
                {"name": "indices", "kind": "array", "pod": "int32",
                 "samples": [[0, 0, 1, 1]]}]},
            {"name": "uv", "kind": "compound", "children": [
                {"name": "vals", "kind": "array", "pod": "float32",
                 "extent": 2, "samples": [[(0, 0), (1, 0), (1, 1), (0, 1)]]},
                {"name": "indices", "kind": "array", "pod": "int32",
                 "samples": [[0, 1, 2, 3]]}]}]}]}]
    (d / "hero.abc").write_bytes(U.write_abc(None, spec))
    out["abc"] = F.load_model(d / "hero.abc")
    return out


# analytic expectations: (vertex[1], normal[0], material0 base or None, area)
EXPECTED = {
    "gltf": ((10, 2, 0), (0, 1, 0), [0.8, 0.1, 0.1, 1], 4.0),  # 1x1 quad, scale2
    "obj+mtl": ((2, 0, 0), (0, 0, 1), [0.8, 0.1, 0.1, 1], 3.0),
    "usda": ((5, 2, 0), (0, 1, 0), [0.8, 0.1, 0.1, 0.75], 2.0),
    "abc": ((0, 2, 3), (0, 1, 0), None, 2.0),
    "fbx-ascii": ((1, 4, 3), (0, 1, 0), [0.8, 0.1, 0.1, 0.75], 2.0),
    "ply": ((2, 0, 0), (0, 0, 1), None, 2.0),
    "dae": ((5, 2, 0), (0, 1, 0), [0.8, 0.1, 0.1, 0.75], 2.0),
    "stl": (None, None, None, 2.0),
}


def main():
    from PIL import Image, ImageDraw
    with tempfile.TemporaryDirectory() as td:
        models = load_all(Path(td))
        rows, checks = [], {}
        for name, m in models.items():
            ev, en, em, ea = EXPECTED[name]
            row = {"format": name, "vertices": m.vertex_count,
                   "faces": m.face_count, "area": round(area(m), 6),
                   "vertex1": [round(x, 6) for x in m.vertices[1]],
                   "normal0": ([round(x, 6) for x in m.normals[0]]
                               if m.normals else None),
                   "materials": [x["name"] for x in m.materials],
                   "face_materials": m.face_materials,
                   "colors": len(m.colors), "uvs": len(m.uvs)}
            rows.append(row)
            checks[name] = {
                "vertex1": ev is None or T.close(m.vertices[1], ev),
                "normal0": en is None or T.close(m.normals[0], en),
                "material0": em is None or T.close(
                    m.materials[0]["base_color"], em),
                "area": abs(area(m) - ea) < 1e-5}
        refusals = []
        d = Path(td)
        for fname, blob in (("hero.blend", b"BLENDER-v405" + b"\0" * 256),
                            ("x.usdc", b"PXR-USDC" + b"\0" * 64),
                            ("x.abc", b"\x89HDF\r\n\x1a\n" + b"\0" * 64)):
            p = d / fname
            p.write_bytes(blob)
            try:
                F.load_model(p)
                refusals.append({"file": fname, "result": "LOADED?!"})
            except F.FormatUnavailable as e:
                refusals.append({"file": fname,
                                 "result": "FormatUnavailable",
                                 "message": str(e)[:120]})
        # contact sheet: XY raster per imported model
        pw, ph, cols = 340, 280, 4
        names = list(models)
        sheet = Image.new("RGB", (pw * cols, ph * 2), (18, 18, 22))
        dr = ImageDraw.Draw(sheet)
        for i, name in enumerate(names):
            m = models[name]
            ox, oy = (i % cols) * pw, (i // cols) * ph
            dr.rectangle([ox + 4, oy + 4, ox + pw - 5, oy + ph - 5],
                         outline=(90, 90, 110))
            xs = [v[0] for v in m.vertices]; ys = [v[1] for v in m.vertices]
            sc = min((pw - 70) / max(max(xs) - min(xs), 1e-6),
                     (ph - 110) / max(max(ys) - min(ys), 1e-6))
            def px(v):
                return (ox + 35 + (v[0] - min(xs)) * sc,
                        oy + ph - 45 - (v[1] - min(ys)) * sc)
            for fi, (a, b, c) in enumerate(m.faces):
                col = (200, 200, 200)
                if m.face_materials and m.face_materials[fi] is not None:
                    bc = m.materials[m.face_materials[fi]]["base_color"]
                    col = tuple(int(255 * x) for x in bc[:3])
                elif m.colors:
                    col = tuple(int(255 * x) for x in m.colors[a][:3])
                dr.polygon([px(m.vertices[a]), px(m.vertices[b]),
                            px(m.vertices[c])], fill=col,
                           outline=(240, 240, 240))
            ok = all(checks[name].values())
            dr.text((ox + 12, oy + 10), f"{name}  {'OK' if ok else 'FAIL'}",
                    fill=(120, 255, 140) if ok else (255, 90, 90))
            dr.text((ox + 12, oy + 26),
                    f"v={m.vertex_count} f={m.face_count} "
                    f"area={area(m):.2f} mats={len(m.materials)} "
                    f"cols={len(m.colors)}", fill=(220, 220, 220))
            dr.text((ox + 12, oy + ph - 24),
                    f"v1={tuple(round(x,2) for x in m.vertices[1])}",
                    fill=(170, 200, 255))
        proof = HERE / "proof"
        proof.mkdir(exist_ok=True)
        sheet.save(proof / "formats_external_contact.png")
        out = {"fixtures": "Blender-exporter-style, hand-authored "
                           "(no Blender binary here); analytic ground truth",
               "rows": rows, "checks": checks, "refusals": refusals,
               "all_checks_pass": all(all(c.values())
                                      for c in checks.values()),
               "contact_sheet": "proof/formats_external_contact.png",
               "limits": [
                   "Not files exported by Blender itself; exporter-layout "
                   "fixtures only. Alembic Ogawa container encoding is "
                   "ours from a hand spec; C++ SDK interop unverified.",
                   "FBX: ASCII fixture here + binary subset in depth "
                   "tests; Autodesk SDK interop unverified.",
                   ".blend/USDC/HDF5-Alembic: refused, never faked."]}
        (proof / "formats_external.json").write_text(
            json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        assert out["all_checks_pass"]


if __name__ == "__main__":
    main()
