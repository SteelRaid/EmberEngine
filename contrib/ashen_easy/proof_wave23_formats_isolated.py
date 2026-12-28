"""Wave23 formats isolated proofs: 12 unflipped area-17 rows.

All API+TEST, NO INSPECTED PROOF in CHECKLIST-FINAL except
obj quad negative indices (TEST ONLY; API load_model verified here).
Row names checked absent from every proof/wave*breadth*.json before
selection, so no double count with wave19-22 breadth flips.
Deliberately NOT claimed: material animation (no API found),
exr hdr load (EXR explicitly unsupported in textures.py, HDR only).
Each panel draws real formats.py/textures.py output, asserts first.
Existing API only, no shared file edited. CHECKLIST-FINAL not edited.
Light work before 08:00 IST BistroClips slot.
Writes proof/wave23_formats_*.png (12 + contact) + JSON.
Run: python3 proof_wave23_formats_isolated.py
"""
import io
import json
import struct
import sys
import tempfile
import time
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw  # noqa: E402

import formats as F  # noqa: E402
from textures import load_texture_bytes  # noqa: E402

HERE = Path(__file__).parent
PROOF = HERE / "proof"
BG = (16, 18, 24)
WHITE, GREY = (240, 240, 240), (150, 155, 165)
CYAN, AMBER, GREEN, PINK = (80, 200, 255), (255, 200, 80), (110, 230, 140), (255, 110, 160)
W, H = 960, 540
IST = timezone(timedelta(hours=5, minutes=30))
CUBE_V = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1)]
CUBE_F = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
          (2,3,7),(2,7,6),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]


def cube():
    m = F.Model(list(CUBE_V), list(CUBE_F), name="cube")
    m.normals = m.computed_normals()
    m.uvs = [(i / 7, (7 - i) / 7) for i in range(8)]
    return m


def canvas(title, subtitle):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((18, 12), title, fill=WHITE)
    d.text((18, 32), subtitle, fill=GREY)
    return img, d


def save(img, slug):
    img.save(PROOF / f"wave23_formats_{slug}.png")
    return f"wave23_formats_{slug}.png"


def lines(d, x, y, texts, col=GREEN, step=28):
    for i, t in enumerate(texts):
        d.text((x, y + i * step), str(t)[:118], fill=col)


def wire(d, verts, faces, box, col=CYAN):
    # oblique projection: x+z*0.4, y+z*0.25, auto-fit to box
    pts2 = [(v[0] + v[2] * 0.4, v[1] + v[2] * 0.25) for v in verts]
    xs = [p[0] for p in pts2]; ys = [p[1] for p in pts2]
    x0, y0, x1, y1 = box
    s = min((x1 - x0) / max(max(xs) - min(xs), 1e-9),
            (y1 - y0) / max(max(ys) - min(ys), 1e-9))
    pts = [(x0 + (p[0] - min(xs)) * s, y1 - (p[1] - min(ys)) * s)
           for p in pts2]
    for f in faces:
        d.line([pts[f[0]], pts[f[1]], pts[f[2]], pts[f[0]]], fill=col, width=2)
    for p in pts:
        d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=AMBER)
    return pts


def png_bytes(w, h, rows, ctype=2, depth=8, palette=None, trns=None):
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + r for r in rows)
    out = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
    if palette:
        out += chunk(b"PLTE", b"".join(bytes(p) for p in palette))
    if trns:
        out += chunk(b"tRNS", trns)
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def swatches(d, pixels, x, y, cell=90):
    for i, px in enumerate(pixels):
        col = tuple(px[:3]) if len(px) >= 3 else (px[0],) * 3
        d.rectangle([x + i * (cell + 16), y, x + i * (cell + 16) + cell,
                     y + cell], fill=col, outline=WHITE)
        d.text((x + i * (cell + 16), y + cell + 8), str(tuple(px)), fill=WHITE)


ROWS = []


def row(parent, sub, before, tally, test, metrics, png):
    ROWS.append({"parent": parent, "sub_feature": sub,
                 "checklist_status_before": before,
                 "parent_tally_if_flipped": tally, "named_test": test,
                 "metrics": metrics, "proof_png": png})


def main():
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # 01 detect magic sniff
        F.save_model(cube(), d / "x.glb")
        wrong = d / "actually_glb.obj"
        wrong.write_bytes((d / "x.glb").read_bytes())
        assert F.detect_format(wrong) == "glb"
        m = F.load_model(wrong)
        assert m.format == "glb" and m.face_count == 12
        img, dr = canvas("01 REGISTRY: detect magic sniff",
                         "GLB bytes in a .obj filename -> detect_format says glb")
        wire(dr, m.vertices, m.faces, (300, 80, 660, 360))
        lines(dr, 60, 420, [f"file: actually_glb.obj  detect_format -> 'glb'",
                            f"load_model format={m.format} faces={m.face_count} "
                            f"verts={m.vertex_count} bounds={m.bounds()}"])
        row("Format registry / detect", "detect magic sniff",
            "API+TEST, NO INSPECTED PROOF", "4/6 -> 5/6",
            "test_wave23_detect_magic_sniff",
            {"detected": "glb", "faces": m.face_count,
             "verts": m.vertex_count}, save(img, "01_detect_magic_sniff"))

        # 02 gltf node translation
        F.save_model(cube(), d / "cube.gltf")
        doc = json.loads((d / "cube.gltf").read_text())
        doc["nodes"][0]["translation"] = [10, 0, 0]
        (d / "moved.gltf").write_text(json.dumps(doc))
        m = F.load_model(d / "moved.gltf")
        lo, hi = m.bounds()
        assert abs(lo[0] - 10) < 1e-5 and abs(hi[0] - 11) < 1e-5
        img, dr = canvas("02 glTF: node translation",
                         "node translation [10,0,0] applied to imported mesh")
        wire(dr, cube().vertices, cube().faces, (80, 100, 340, 340), GREY)
        wire(dr, m.vertices, m.faces, (520, 100, 780, 340))
        dr.text((80, 360), "source cube x 0..1", fill=GREY)
        dr.text((520, 360), "imported x 10..11", fill=CYAN)
        lines(dr, 60, 420, [f"bounds lo={lo} hi={hi} faces={m.face_count}"])
        row("glTF / GLB", "gltf node translation",
            "API+TEST, NO INSPECTED PROOF", "4/6 -> 5/6",
            "test_wave23_gltf_node_translation",
            {"lo": list(lo), "hi": list(hi)}, save(img, "02_gltf_node_translation"))

        # 03+04 obj quad negative indices + groups (same fixture, 2 panels)
        p = d / "quad.obj"
        p.write_text("o Quad\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                     "vn 0 0 1\nf -4//1 -3//1 -2//1 -1//1\n")
        m = F.load_model(p)
        assert m.face_count == 2 and m.vertex_count == 4
        assert m.metadata["groups"] == ["Quad"] and len(m.normals) == 4
        img, dr = canvas("03 OBJ: quad negative indices",
                         "f -4//1 -3//1 -2//1 -1//1 -> 2 triangles, 4 verts")
        wire(dr, m.vertices, m.faces, (300, 80, 660, 380))
        lines(dr, 60, 430, [f"faces={m.faces} verts={m.vertex_count} "
                            f"normals={len(m.normals)} all (0,0,1)="
                            f"{all(n == (0.0, 0.0, 1.0) for n in m.normals)}"])
        row("OBJ / STL / PLY", "obj quad negative indices", "TEST ONLY",
            "2/6 -> 3/6", "test_wave23_obj_quad_negative_indices",
            {"faces": [list(f) for f in m.faces], "verts": 4},
            save(img, "03_obj_quad_negative_indices"))
        img, dr = canvas("04 OBJ: groups",
                         "'o Quad' group name preserved in metadata")
        wire(dr, m.vertices, m.faces, (300, 80, 660, 360), AMBER)
        lines(dr, 60, 420, [f"metadata groups={m.metadata['groups']}",
                            f"name={m.name!r} format={m.format} "
                            f"faces={m.face_count}"])
        row("OBJ / STL / PLY", "obj groups",
            "API+TEST, NO INSPECTED PROOF", "3/6 -> 4/6",
            "test_wave23_obj_groups",
            {"groups": m.metadata["groups"], "name": m.name},
            save(img, "04_obj_groups"))

        # 05 stl ascii binary
        pa, pb = d / "a.stl", d / "b.stl"
        F.save_model(cube(), pa, binary=False)
        F.save_model(cube(), pb, binary=True)
        ma, mb = F.load_model(pa), F.load_model(pb)
        assert ma.metadata["binary"] is False and mb.metadata["binary"] is True
        assert ma.face_count == mb.face_count == 12
        assert pa.read_bytes()[:5] == b"solid"
        img, dr = canvas("05 STL: ascii + binary variants",
                         "both variants re-import as the same 12-face cube")
        wire(dr, ma.vertices, ma.faces, (80, 100, 400, 360), AMBER)
        wire(dr, mb.vertices, mb.faces, (540, 100, 860, 360))
        lines(dr, 60, 420, [f"ascii: {pa.stat().st_size}B binary={ma.metadata['binary']} "
                            f"faces={ma.face_count} verts={ma.vertex_count}",
                            f"binary: {pb.stat().st_size}B binary={mb.metadata['binary']} "
                            f"faces={mb.face_count} verts={mb.vertex_count}"])
        row("OBJ / STL / PLY", "stl ascii binary",
            "API+TEST, NO INSPECTED PROOF", "4/6 -> 5/6",
            "test_wave23_stl_ascii_binary",
            {"ascii_bytes": pa.stat().st_size, "binary_bytes": pb.stat().st_size,
             "faces": 12}, save(img, "05_stl_ascii_binary"))

        # 06 ply binary variants
        pp, pq = d / "b.ply", d / "a.ply"
        F.save_model(cube(), pp, binary=True)
        F.save_model(cube(), pq, binary=False)
        mp, mq = F.load_model(pp), F.load_model(pq)
        assert mp.metadata["ply_format"] == "binary_little_endian"
        assert len(mp.normals) == 8 and len(mp.uvs) == 8 and mp.face_count == 12
        img, dr = canvas("06 PLY: binary variants",
                         "binary_little_endian PLY keeps normals + UVs")
        wire(dr, mp.vertices, mp.faces, (300, 80, 660, 360))
        lines(dr, 60, 420, [f"binary ply_format={mp.metadata['ply_format']} "
                            f"normals={len(mp.normals)} uvs={len(mp.uvs)}",
                            f"ascii ply_format={mq.metadata.get('ply_format')} "
                            f"faces={mq.face_count} bounds={mp.bounds()}"])
        row("OBJ / STL / PLY", "ply binary variants",
            "API+TEST, NO INSPECTED PROOF", "5/6 -> 6/6 DONE",
            "test_wave23_ply_binary_variants",
            {"ply_format": mp.metadata["ply_format"], "normals": 8, "uvs": 8},
            save(img, "06_ply_binary_variants"))

        # 07 bad export error
        errs = []
        for target in ("cube.blend", "cube.xyz123"):
            try:
                F.save_model(cube(), d / target)
                raise AssertionError(f"{target} export accepted")
            except F.FormatUnavailable as e:
                errs.append(str(e))
        assert "hint" in errs[0] and "exportable" in errs[1], errs
        img, dr = canvas("07 ROUNDTRIP: bad export error",
                         "unsupported export targets refused with a hint, no fake file")
        lines(dr, 60, 120, [f"cube.blend -> FormatUnavailable:",
                            errs[0][:110], errs[0][110:220],
                            f"cube.xyz123 -> FormatUnavailable:",
                            errs[1][:110], errs[1][110:220],
                            f"files written: blend={(d/'cube.blend').exists()} "
                            f"xyz123={(d/'cube.xyz123').exists()}"], PINK)
        assert not (d / "cube.blend").exists()
        row("Native export roundtrip", "bad export error",
            "API+TEST, NO INSPECTED PROOF", "4/6 -> 5/6",
            "test_wave23_bad_export_error",
            {"errors": errs}, save(img, "07_bad_export_error"))

        # 08 to_ashen_mesh expanded
        mesh = cube().to_ashen_mesh()
        assert mesh.positions.shape == (36, 3) and mesh.normals.shape == (36, 3)
        assert mesh.uvs is not None and mesh.uvs.shape == (36, 2)
        verts = [tuple(v) for v in mesh.positions]
        faces = [(i, i + 1, i + 2) for i in range(0, 36, 3)]
        img, dr = canvas("08 CORE: to_ashen_mesh expanded",
                         "8-vert cube -> 36 expanded core vertices (12 tris)")
        wire(dr, verts, faces, (300, 80, 660, 360))
        lines(dr, 60, 420, [f"positions{mesh.positions.shape} "
                            f"normals{mesh.normals.shape} uvs{mesh.uvs.shape} "
                            f"dtype={mesh.positions.dtype}",
                            f"class={type(mesh).__module__}.{type(mesh).__name__}"])
        row("Mesh conversion to core", "to_ashen_mesh expanded",
            "API+TEST, NO INSPECTED PROOF", "3/6 -> 4/6",
            "test_wave23_to_ashen_mesh_expanded",
            {"positions": list(mesh.positions.shape),
             "uvs": list(mesh.uvs.shape),
             "class": f"{type(mesh).__module__}.{type(mesh).__name__}"},
            save(img, "08_to_ashen_mesh_expanded"))

        # 09 gltf animation clips
        m = cube()
        ident = (1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1)
        m.joint_indices = [(0, 1, 0, 0)] * 8
        m.joint_weights = [(0.75, 0.25, 0.0, 0.0)] * 8
        m.skins = [{"joints": ["root", "tip"],
                    "joint_nodes": [
                        {"name": "root", "parent": None,
                         "translation": [0, 0, 0], "rotation": [0, 0, 0, 1],
                         "scale": [1, 1, 1]},
                        {"name": "tip", "parent": 0,
                         "translation": [0, 1, 0], "rotation": [0, 0, 0, 1],
                         "scale": [1, 1, 1]}],
                    "skeleton": 0, "inverse_bind_matrices": [ident, ident]}]
        m.animations = [{"name": "wave", "channels": [
            {"target_joint": 1, "target_name": "tip", "path": "translation",
             "times": [0.0, 1.0], "values": [(0, 1, 0), (0, 2, 0)],
             "interpolation": "LINEAR"}]}]
        F.save_model(m, d / "s.glb")
        back = F.load_model(d / "s.glb")
        ch = back.animations[0]["channels"][0]
        assert back.metadata["has_animation"] and back.animations[0]["name"] == "wave"
        assert ch["times"] == [0.0, 1.0] and ch["values"][1] == (0.0, 2.0, 0.0)
        img, dr = canvas("09 glTF: animation clips",
                         "clip 'wave': tip translation y 1 -> 2 over t 0..1s")
        wire(dr, back.vertices, back.faces, (80, 110, 380, 380))
        # tip trajectory from the re-imported channel values
        pts = [(560 + t * 300, 380 - v[1] * 110)
               for t, v in zip(ch["times"], ch["values"])]
        dr.line(pts, fill=PINK, width=4)
        for (x, y), v in zip(pts, ch["values"]):
            dr.ellipse([x - 8, y - 8, x + 8, y + 8], fill=AMBER)
            dr.text((x - 30, y - 32), str(v), fill=WHITE)
        lines(dr, 60, 440, [f"clip={back.animations[0]['name']} "
                            f"target={ch['target_name']} path={ch['path']} "
                            f"times={ch['times']} interp={ch['interpolation']}"])
        row("Animation / camera in formats", "gltf animation clips",
            "API+TEST, NO INSPECTED PROOF", "0/6 -> 1/6",
            "test_wave23_gltf_animation_clips",
            {"clip": "wave", "times": ch["times"],
             "values": [list(v) for v in ch["values"]]},
            save(img, "09_gltf_animation_clips"))

        # 10 png jpeg bmp tga
        tex_png = load_texture_bytes(png_bytes(
            2, 1, [bytes([255, 0, 0, 0, 0, 255])]))
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, "JPEG")
        tex_jpg = load_texture_bytes(buf.getvalue())
        bmp_row = bytes([255, 0, 0, 255, 255, 255, 0, 0])
        bmp_top = bytes([0, 0, 255, 0, 255, 0, 0, 0])
        bmp_pix = bmp_row + bmp_top
        bmp = (b"BM" + struct.pack("<IHHI", 54 + len(bmp_pix), 0, 0, 54)
               + struct.pack("<IiiHHIIiiII", 40, 2, 2, 1, 24, 0,
                             len(bmp_pix), 2835, 2835, 0, 0)) + bmp_pix
        tex_bmp = load_texture_bytes(bmp)
        tga = (bytes([0, 0, 10]) + b"\x00" * 9 + struct.pack("<HH", 2, 1)
               + bytes([24, 0]) + bytes([0x81, 0, 0, 255]))
        tex_tga = load_texture_bytes(tga, format="tga")
        assert tex_png.pixel(0, 0) == (255, 0, 0)
        assert tex_jpg.size == (8, 8) and tex_jpg.pixel(4, 4)[0] > 150
        assert tex_bmp.pixel(0, 0) == (255, 0, 0)
        assert tex_tga.pixel(0, 0) == (255, 0, 0)
        img, dr = canvas("10 TEXTURE FORMATS: png jpeg bmp tga",
                         "all four decode; swatches are the decoded pixels")
        swatches(dr, [tex_png.pixel(0, 0), tex_jpg.pixel(4, 4),
                      tex_bmp.pixel(0, 0), tex_tga.pixel(0, 0)], 80, 140)
        for i, lab in enumerate(("PNG", "JPEG (Pillow)", "BMP", "TGA RLE")):
            dr.text((80 + i * 106, 110), lab, fill=CYAN)
        lines(dr, 60, 330, [f"png {tex_png.size} {tex_png.pixel(0,0)}/{tex_png.pixel(1,0)}",
                            f"jpeg {tex_jpg.size} centre={tex_jpg.pixel(4,4)}",
                            f"bmp {tex_bmp.size} {tex_bmp.pixel(0,0)}/{tex_bmp.pixel(0,1)}",
                            f"tga {tex_tga.size} {tex_tga.pixel(0,0)}/{tex_tga.pixel(1,0)}"])
        row("Texture / HDRI formats", "png jpeg bmp tga",
            "API+TEST, NO INSPECTED PROOF", "1/6 -> 2/6",
            "test_wave23_png_jpeg_bmp_tga",
            {"png": list(tex_png.pixel(0, 0)),
             "jpeg_centre": list(tex_jpg.pixel(4, 4)),
             "bmp": list(tex_bmp.pixel(0, 0)),
             "tga": list(tex_tga.pixel(0, 0))},
            save(img, "10_png_jpeg_bmp_tga"))

        # 11 16bit png
        deep = load_texture_bytes(png_bytes(
            2, 1, [struct.pack(">HHHHHH", 0xFF00, 0x8000, 0x0000,
                               0x1234, 0xABCD, 0xFFFF)], depth=16))
        assert deep.pixel(0, 0) == (255, 128, 0), deep.pixel(0, 0)
        img, dr = canvas("11 TEXTURE: 16bit png",
                         "16-bit channels down-converted, not truncated to black")
        swatches(dr, [deep.pixel(0, 0), deep.pixel(1, 0)], 200, 150, cell=140)
        lines(dr, 60, 380, [f"in: (0xFF00,0x8000,0x0000) -> {deep.pixel(0,0)}",
                            f"in: (0x1234,0xABCD,0xFFFF) -> {deep.pixel(1,0)}",
                            f"size={deep.size} channels={deep.channels}"])
        row("Texture / HDRI formats", "16bit png",
            "API+TEST, NO INSPECTED PROOF", "2/6 -> 3/6",
            "test_wave23_16bit_png",
            {"pixels": [list(deep.pixel(0, 0)), list(deep.pixel(1, 0))]},
            save(img, "11_16bit_png"))

        # 12 palette png
        pal = load_texture_bytes(png_bytes(
            2, 1, [bytes([0, 1])], ctype=3,
            palette=[(255, 0, 0), (0, 0, 255)], trns=bytes([128])))
        assert pal.pixel(0, 0) == (255, 0, 0, 128)
        assert pal.pixel(1, 0) == (0, 0, 255, 255)
        img, dr = canvas("12 TEXTURE: palette png",
                         "PLTE + tRNS: index 0 = red alpha128, index 1 = blue opaque")
        swatches(dr, [pal.pixel(0, 0), pal.pixel(1, 0)], 200, 150, cell=140)
        lines(dr, 60, 380, [f"index0 -> {pal.pixel(0,0)}",
                            f"index1 -> {pal.pixel(1,0)}",
                            f"channels={pal.channels} size={pal.size}"])
        row("Texture / HDRI formats", "palette png",
            "API+TEST, NO INSPECTED PROOF", "3/6 -> 4/6",
            "test_wave23_palette_png",
            {"pixels": [list(pal.pixel(0, 0)), list(pal.pixel(1, 0))]},
            save(img, "12_palette_png"))

    # contact sheet 3x4
    contact = Image.new("RGB", (W, H), BG)
    for i, r in enumerate(ROWS):
        thumb = Image.open(PROOF / r["proof_png"]).resize((W // 3, H // 4))
        contact.paste(thumb, ((i % 3) * (W // 3), (i // 3) * (H // 4)))
    contact.save(PROOF / "wave23_formats_contact.png")
    out = {"wave": "wave23_formats", "area": "17 Formats Import/Export",
           "baseline_breadth": "608/1038",
           "baseline_note": "wave22 checkpoint 608/1038; +12 here -> 620/1038 "
                            "if adjudicated (parent recounts)",
           "excluded": "row names absent from proof/wave*breadth*.json; "
                       "material animation + exr hdr load NOT claimed "
                       "(no material-anim API; EXR unsupported, HDR only)",
           "rows": ROWS, "row_count": len(ROWS), "checks_all_true": True,
           "contact_png": "wave23_formats_contact.png",
           "checklist_final_edited": False,
           "generated_ist": datetime.now(IST).isoformat(timespec="seconds"),
           "seconds": round(time.time() - t0, 2),
           "note": "CHECKLIST-FINAL not edited; existing API only"}
    (PROOF / "wave23_formats.json").write_text(json.dumps(out, indent=2))
    print(f"wave23 formats: {len(ROWS)} rows OK in {out['seconds']}s")


if __name__ == "__main__":
    main()
